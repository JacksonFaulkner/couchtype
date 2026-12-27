//! The hands as seen from above, over a keyboard, in place of the camera picture. A drawing, not a measurement: one camera
//! cannot tell how far away a fingertip is. Sideways and up-down movement in the picture moves the fingers around the home row,
//! and a letter the net reads pulls the finger that normally types it onto its key.
//! Unit: one key. x to the right, y towards the player, (0, 0) = top left corner of Q.
use crate::{anatomy, Hands};

pub type Point = [f64; 2];
pub const ROWS: [(&str, f64); 3] = [("qwertyuiop", 0.0), ("asdfghjkl", 0.25), ("zxcvbnm", 0.75)]; // letters, how far the row is pushed right
pub const SPACE: (f64, f64, f64) = (2.75, 3.0, 5.0); // left, top, width
/// Left, top, width of the keys without a letter, so that it looks like a keyboard
pub const BLANK: [(f64, f64, f64); 14] = [(-1.5, 0.0, 1.5), (10.0, 0.0, 1.5), (-1.5, 1.0, 1.75), (9.25, 1.0, 1.0), (10.25, 1.0, 1.25), (-1.5, 2.0, 2.25), (7.75, 2.0, 1.0),
    (8.75, 2.0, 1.0), (9.75, 2.0, 1.75), (-1.5, 3.0, 1.25), (-0.25, 3.0, 1.5), (1.25, 3.0, 1.5), (7.75, 3.0, 1.5), (9.25, 3.0, 2.25)];
pub const LAPTOP: (f64, f64, f64, f64) = (-2.0, -0.45, 14.0, 8.5); // left, top, width, height
pub const TRACKPAD: (f64, f64, f64, f64) = (3.0, 4.5, 4.5, 3.0);
pub const VIEW: (f64, f64, f64, f64) = (-2.5, -0.7, 15.0, 9.5); // left, top, width, height of the drawing; the arms run out at the bottom

const TIPS: [usize; 5] = [4, 8, 12, 16, 20]; // thumb to little finger
const HOME: [Point; 5] = [[3.95, 3.5], [3.72, 1.55], [2.86, 1.38], [1.97, 1.45], [1.03, 1.7]]; // left hand; the right one is its mirror image. Relaxed fingers lie closer together than the keys.
const MIRROR: f64 = 10.5;
const KEYS_A_PALM: Point = [3.4, 4.0]; // a palm (index to little knuckle) is about 3.4 keys; a row shows smaller than it is
/// The camera only nudges the drawing: trembling points looked alive in the wrong way. Movement smaller than STILL keys is ignored, a share
/// of the rest is shown, and never more than NUDGE keys. The letters do the real moving.
const STILL: f64 = 0.45;
const SHARE: f64 = 0.4;
const NUDGE: f64 = 0.4;
/// How fast things get where they go (a spring without overshoot, 1/s): a finger to its key, the hand behind it, a nudge
const FINGER: f64 = 42.0;
const HAND: f64 = 22.0;
const DRIFT: f64 = 9.0;
const LOST_MS: f64 = 600.0; // hands that the camera loses for a moment stay in the drawing
const REST_KEYS_S: (f64, f64) = (6.0, 0.6); // how fast the resting place may move: just after the hands appear / later
const HOLD_MS: f64 = 110.0; // a read letter keeps its finger on the key, then lets go
/// Pointing: the right hand goes down to the trackpad and slides there as far as the real one moves, times this (sideways, to and fro)
const SLIDE: Point = [0.6, 0.9];
const PAD_EDGE: f64 = 0.6; // the finger stays this far inside the trackpad
const PAD_STILL: f64 = 0.06; // smaller movement is trembling
const PRESS_MS: f64 = 330.0;
const GLOW_MS: f64 = 350.0;

pub fn key(letter: char) -> Option<Point> {
    if letter == ' ' {
        return Some([SPACE.0 + SPACE.2 / 2.0, SPACE.1 + 0.5]);
    }
    ROWS.iter().enumerate().find_map(|(r, (row, shift))| row.find(letter).map(|c| [c as f64 + shift + 0.5, r as f64 + 0.5]))
}

/// The finger that normally types a letter: (hand, finger from the thumb)
fn finger(letter: char) -> Option<(usize, usize)> {
    [" ", "rtfgvb", "edc", "wsx", "qaz"].iter().position(|k| k.contains(letter)).filter(|f| *f > 0).map(|f| (0, f))
        .or_else(|| [" ", "yuhjnm", "ik", "ol", "p"].iter().position(|k| k.contains(letter)).map(|f| (1, f)))
}

#[derive(Clone, PartialEq, Debug)]
pub struct Hand {
    pub wrist: Point,
    pub elbow: Point,
    pub ahead: Point, // the way the palm points
    pub fingers: [[Point; 4]; 5], // thumb first; knuckle, middle joint, end joint, tip
}

#[derive(Clone, PartialEq, Debug)]
pub struct Pose {
    pub hands: [Hand; 2],
    pub glow: Vec<(char, f64)>, // keys just read, 1 fading to 0
    pub touch: Vec<Point>, // fingertips on the trackpad
}

impl Hand {
    fn mirror(self) -> Self {
        let flip = |p: Point| [MIRROR - p[0], p[1]];
        Hand { wrist: flip(self.wrist), elbow: flip(self.elbow), ahead: [-self.ahead[0], self.ahead[1]], fingers: self.fingers.map(|f| f.map(flip)) }
    }
}

impl Hand {
    fn shift(self, by: Point) -> Self {
        let go = |p: Point| [p[0] + by[0], p[1] + by[1]];
        Hand { wrist: go(self.wrist), elbow: go(self.elbow), ahead: self.ahead, fingers: self.fingers.map(|f| f.map(go)) }
    }
}

/// A value that glides to its goal: it speeds up, slows down and does not overshoot, however uneven the frames
#[derive(Clone, Copy, Default)]
struct Glide {
    at: f64,
    speed: f64,
}

impl Glide {
    fn to(&mut self, goal: f64, rate: f64, s: f64) {
        let (away, fade) = (self.at - goal, (-rate * s).exp());
        let push = self.speed + rate * away;
        self.at = goal + (away + push * s) * fade;
        self.speed = (self.speed - rate * push * s) * fade;
    }
}

/// A hand as last drawn, both as left hands: turn and heel of the palm, then the tips
type Drawn = ([Glide; 3], [[Glide; 2]; 5]);

#[derive(Default)]
pub struct TopView {
    rest: Option<[[Point; 6]; 2]>, // usual place of the tips around the palm, and of the palm, in keys
    shown: [[[Glide; 2]; 6]; 2],   // how far the camera nudges them away from home
    drawn: Option<[Drawn; 2]>,
    seen: f64,
    palm: [f64; 2], // width of each palm in the picture, followed slowly: everything is measured in it, so its noise would shake the whole hand
    since: f64,
    last: f64,
    read: Vec<(char, f64)>,
    pointing: Option<usize>, // Some: the right hand is at the trackpad, with so many fingers down
    spot: Point,             // where its index finger belongs, from the middle of the trackpad
    slide: [Glide; 2],       // how far the right hand is drawn from the keys
    was: Option<Point>,      // its palm in the last picture
}

impl TopView {
    /// The net read this letter just now.
    pub fn press(&mut self, letter: char, t: f64) {
        self.read.retain(|(l, _)| *l != letter);
        self.read.push((letter, t));
    }

    /// The right hand steers the pointer with so many fingers on the trackpad (0: above it), or None: it is at the keys.
    pub fn point(&mut self, fingers: Option<usize>) {
        if self.pointing.is_none() {
            self.spot = [0.0; 2]; // every visit starts in the middle
        }
        self.pointing = fingers;
    }

    /// One camera frame. None: hands not seen, or not for long enough to say where they rest.
    pub fn push(&mut self, t: f64, hands: Option<&Hands>) -> Option<Pose> {
        let hands = hands.filter(|h| h.iter().flatten().flatten().all(|v| v.is_finite()));
        let gap = t - self.last;
        if gap < 0.0 || t - self.seen > 1000.0 {
            (self.rest, self.drawn) = (None, None);
        }
        if hands.is_none() && (self.drawn.is_none() || t - self.seen > LOST_MS) {
            return None;
        }
        self.last = t;
        let s = (gap / 1000.0).clamp(0.0, 0.1);
        self.read.retain(|(_, at)| t - at < GLOW_MS.max(PRESS_MS));
        if let Some(hands) = hands {
            self.seen = t;
            self.nudge(t, s, hands);
            self.steer(&hands[1]);
        } else {
            self.was = None; // it may come back anywhere
        }
        Some(self.draw(t, s))
    }

    fn nudge(&mut self, t: f64, s: f64, hands: &Hands) {
        let fresh = self.rest.is_none();
        let now: [[Point; 6]; 2] = std::array::from_fn(|h| {
            let p = &hands[h];
            let mid = [0, 1].map(|a| [5, 9, 13, 17].iter().map(|&j| p[j][a]).sum::<f64>() / 4.0);
            let wide = (p[5][0] - p[17][0]).hypot(p[5][1] - p[17][1]).max(1.0);
            let share = if fresh { 1.0 } else { s };
            self.palm[h] += (wide - self.palm[h]) * share;
            let palm = self.palm[h];
            // The camera faces the player: its right is their left, and lower in the picture is further away from them.
            let keys = |v: Point| [-v[0] / palm * KEYS_A_PALM[0], -v[1] / palm * KEYS_A_PALM[1]];
            std::array::from_fn(|f| if f < 5 { keys([p[TIPS[f]][0] - mid[0], p[TIPS[f]][1] - mid[1]]) } else { keys(mid) })
        });
        if self.rest.is_none() {
            (self.rest, self.shown, self.since) = (Some(now), Default::default(), t);
        }
        let step = s * if t - self.since < 1000.0 { REST_KEYS_S.0 } else { REST_KEYS_S.1 };
        let rest = self.rest.as_mut().unwrap();
        for h in 0..2 {
            for f in 0..6 {
                for a in 0..2 {
                    let away = now[h][f][a] - rest[h][f][a];
                    rest[h][f][a] += away.clamp(-step, step); // small steps to the usual place, like a running median: one tap hardly moves it
                    let to = away.signum() * ((away.abs() - STILL).max(0.0) * SHARE).min(NUDGE);
                    self.shown[h][f][a].to(to, DRIFT, s);
                }
            }
        }
    }

    fn steer(&mut self, p: &[Point; 21]) {
        let now = [0, 1].map(|a| [5, 9, 13, 17].iter().map(|&j| p[j][a]).sum::<f64>() / 4.0);
        let was = *self.was.get_or_insert(now);
        // In pixels first: the noise in the palm's width would shake a hand far from the picture's corner
        let moved = [0, 1].map(|a| -(now[a] - was[a]) / self.palm[1] * KEYS_A_PALM[a] * SLIDE[a]);
        if moved[0].hypot(moved[1]) < PAD_STILL {
            return;
        }
        self.was = Some(now);
        for (a, size) in [TRACKPAD.2, TRACKPAD.3].into_iter().enumerate() {
            let room = size / 2.0 - PAD_EDGE;
            self.spot[a] = (self.spot[a] + moved[a]).clamp(-room, room);
        }
    }

    fn draw(&mut self, t: f64, s: f64) -> Pose {
        let before = self.drawn;
        let drawn: [Drawn; 2] = std::array::from_fn(|h| {
            let side = if h == 0 { 1.0 } else { -1.0 };
            let moved = self.shown[h].map(|v| [side * v[0].at, v[1].at]);
            let palm = moved[5].map(|v| v * 0.6);
            // Thumbs lie on the space bar whatever the camera says, and move for a space only
            let mut tips: [Point; 5] = std::array::from_fn(|f| [0, 1].map(|a| HOME[f][a] + if f == 0 { 0.0 } else { moved[f][a] + palm[a] }));
            let mut pull = [0.1; 5];
            for (letter, at) in &self.read {
                if let (Some((hand, f)), Some(k)) = (finger(*letter), key(*letter)) {
                    if hand == h {
                        let much = (1.0 - (t - at - HOLD_MS) / (PRESS_MS - HOLD_MS)).clamp(0.0, 1.0);
                        let k = [if h == 0 { k[0] } else { MIRROR - k[0] }, k[1]];
                        let k = if f == 0 { [HOME[0][0] - 0.1, HOME[0][1] + 0.3] } else { k };
                        tips[f] = [0, 1].map(|a| tips[f][a] + (k[a] - tips[f][a]) * much);
                        pull[f] += (1.0 - pull[f]) * much;
                    }
                }
            }
            let rest = anatomy::Palm { heel: [0, 1].map(|a| anatomy::REST.heel[a] + palm[a] * 0.5), ..anatomy::REST };
            let to = anatomy::follow(rest, &tips, &pull);
            for f in 1..5 {
                let along = anatomy::carried(&rest, &to, f);
                tips[f] = [0, 1].map(|a| tips[f][a] + along[a] * 0.8 * (1.0 - pull[f]) / 0.9);
            }
            let goals = [to.turn, to.heel[0], to.heel[1]];
            let Some(mut now) = before.map(|b| b[h]) else {
                let still = |at: f64| Glide { at, speed: 0.0 };
                return (goals.map(still), tips.map(|p| p.map(still)));
            };
            (0..3).for_each(|i| now.0[i].to(goals[i], HAND, s));
            (0..10).for_each(|i| now.1[i / 2][i % 2].to(tips[i / 2][i % 2], FINGER, s));
            now
        });
        self.drawn = Some(drawn);
        let home = [MIRROR - HOME[1][0], HOME[1][1]];
        let middle = [TRACKPAD.0 + TRACKPAD.2 / 2.0, TRACKPAD.1 + TRACKPAD.3 / 2.0];
        for a in 0..2 {
            let to = if self.pointing.is_some() { middle[a] + self.spot[a] - home[a] } else { 0.0 };
            self.slide[a].to(to, HAND, s);
        }
        let slide = self.slide.map(|g| g.at);
        let hands = [0, 1].map(|h| {
            let ([turn, x, y], tips) = drawn[h];
            let hand = anatomy::pose(&anatomy::Palm { turn: turn.at, heel: [x.at, y.at] }, &tips.map(|p| p.map(|v| v.at)));
            if h == 0 { hand } else { hand.mirror().shift(slide) }
        });
        let (left, top, wide, tall) = TRACKPAD;
        let on_pad = |p: &Point| (left..left + wide).contains(&p[0]) && (top..top + tall).contains(&p[1]);
        let touch = (1..=self.pointing.unwrap_or(0).min(4)).map(|f| hands[1].fingers[f][3]).filter(on_pad).collect();
        Pose { hands, touch, glow: self.read.iter().filter(|(_, at)| t - at < GLOW_MS).map(|(l, at)| (*l, 1.0 - ((t - at) / GLOW_MS).clamp(0.0, 1.0))).collect() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both hands 100 px wide as the camera sees them: the player's left hand on the right, tips below the knuckles.
    fn seen() -> Hands {
        std::array::from_fn(|h| {
            let side = if h == 0 { 1.0 } else { -1.0 };
            let mut p = [[if h == 0 { 900.0 } else { 300.0 }, 400.0]; 21];
            for (f, j) in [5, 9, 13, 17].into_iter().enumerate() {
                p[j][0] += side * f as f64 * 100.0 / 3.0;
                p[j + 3] = [p[j][0], 480.0];
            }
            p
        })
    }

    fn settle(v: &mut TopView, hands: &Hands) -> (f64, Pose) {
        let mut out = None;
        for i in 0..60 {
            out = v.push(1000.0 + i as f64 * 33.0, Some(hands));
        }
        (1000.0 + 59.0 * 33.0, out.unwrap())
    }

    #[test]
    fn still_hands_rest_on_the_home_row() {
        let (_, pose) = settle(&mut TopView::default(), &seen());
        for (h, keys) in ["fdsa", "jkl"].iter().enumerate() {
            for (f, k) in keys.chars().enumerate() {
                let (tip, key) = (pose.hands[h].fingers[f + 1][3], key(k).unwrap());
                assert!((tip[0] - key[0]).abs() < 0.3 && (tip[1] - key[1]).abs() < 0.3, "{k}: {tip:?} {key:?}");
            }
        }
    }

    #[test]
    fn camera_right_is_the_players_left_and_nearer_the_camera_is_the_top_row() {
        let (mut v, mut hands) = (TopView::default(), seen());
        let (t, before) = settle(&mut v, &hands);
        hands[0][8][0] += 25.0;
        hands[0][8][1] += 20.0;
        let mut after = before.clone();
        for i in 1..15 {
            after = v.push(t + i as f64 * 33.0, Some(&hands)).unwrap();
        }
        let (a, b) = (before.hands[0].fingers[1][3], after.hands[0].fingers[1][3]);
        assert!(b[0] < a[0] - 0.05 && b[1] < a[1] - 0.05, "{a:?} {b:?}");
        assert_eq!(before.hands[1].fingers, after.hands[1].fingers);
    }

    #[test]
    fn a_read_letter_puts_its_finger_on_the_key_and_lets_go() {
        let (mut v, hands) = (TopView::default(), seen());
        let (t, before) = settle(&mut v, &hands);
        for letter in ('a'..='z').chain([' ']) {
            assert!(finger(letter).is_some() && key(letter).is_some(), "{letter}");
        }
        v.press('t', t + 33.0);
        assert_eq!(v.push(t + 33.0, Some(&hands)).unwrap().glow, [('t', 1.0)]);
        let pose = (2..5).map(|i| v.push(t + i as f64 * 33.0, Some(&hands)).unwrap()).last().unwrap();
        let (tip, to) = (pose.hands[0].fingers[1][3], key('t').unwrap());
        assert!((tip[0] - to[0]).hypot(tip[1] - to[1]) < 0.35, "{tip:?} {to:?}");
        let mut last = pose;
        for i in 5..40 {
            last = v.push(t + i as f64 * 33.0, Some(&hands)).unwrap();
        }
        assert!(last.glow.is_empty() && (last.hands[0].fingers[1][3][0] - before.hands[0].fingers[1][3][0]).abs() < 0.05);
    }

    #[test]
    fn trembling_points_do_not_move_the_hands() {
        let (mut v, hands) = (TopView::default(), seen());
        let (t, before) = settle(&mut v, &hands);
        for i in 1..60 {
            let shaky = hands.map(|h| std::array::from_fn(|j| [h[j][0] + 3.0 * (i as f64 * 2.1 + j as f64).sin(), h[j][1] + 3.0 * (i as f64 * 1.7 + j as f64).cos()]));
            assert_eq!(v.push(t + i as f64 * 33.0, Some(&shaky)).unwrap().hands, before.hands);
        }
        assert_eq!(v.push(t + 60.0 * 33.0, None).unwrap().hands, before.hands); // a short loss does not show either
        assert!(v.push(t + 60.0 * 33.0 + 700.0, None).is_none());
    }

    #[test]
    fn only_the_right_hand_goes_to_the_trackpad_and_follows_the_real_one() {
        let (mut v, mut hands) = (TopView::default(), seen());
        let (t, keys) = settle(&mut v, &hands);
        let run = |v: &mut TopView, hands: &Hands, from: usize| (from..from + 30).map(|i| v.push(t + i as f64 * 33.0, Some(hands)).unwrap()).last().unwrap();
        v.point(Some(1));
        let there = run(&mut v, &hands, 1);
        let tip = there.hands[1].fingers[1][3];
        assert!((tip[0] - 5.25).abs() < 0.4 && (tip[1] - 6.0).abs() < 0.4, "{tip:?}");
        assert_eq!((there.touch.len(), &there.hands[0]), (1, &keys.hands[0]));
        // To the player's right and towards them: left and up in the picture
        hands[1].iter_mut().for_each(|p| *p = [p[0] - 40.0, p[1] - 30.0]);
        let moved = run(&mut v, &hands, 31).hands[1].fingers[1][3];
        assert!(moved[0] > tip[0] + 0.4 && moved[1] > tip[1] + 0.4, "{tip:?} {moved:?}");
        hands[1].iter_mut().for_each(|p| p[0] -= 900.0);
        let far = run(&mut v, &hands, 61);
        assert!(far.touch.len() == 1 && far.hands[1].fingers[1][3][0] < TRACKPAD.0 + TRACKPAD.2, "stays on the trackpad");
        v.point(None);
        let back = run(&mut v, &hands, 91);
        assert!(back.touch.is_empty() && (back.hands[1].fingers[1][3][1] - keys.hands[1].fingers[1][3][1]).abs() < 0.5);
    }

    #[test]
    fn lost_hands_are_not_drawn() {
        let (mut v, mut hands) = (TopView::default(), seen());
        assert!(v.push(0.0, None).is_none());
        hands[1][8][0] = f64::NAN;
        assert!(v.push(33.0, Some(&hands)).is_none());
    }
}
