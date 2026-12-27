//! A left hand that can only move like a hand (the right one is its mirror image). The heel of the palm rests on the laptop on its little
//! finger side, so the hand is rolled a little, thumb side up, and curling fingers come inwards by themselves. Middle and end joints are
//! hinges: they curl and nothing else. A finger moves sideways only at its knuckle, and not far. What the fingers cannot reach in comfort
//! is made up further back: the hand turns on its heel first, then the heel slides.
//! Unit: one key (19 mm). x towards the thumb side, y towards the player, z up from the keys. Angles in radians.
use crate::topview::{Hand, Point};

type P3 = [f64; 3];

const ROLL: f64 = 0.16;
const PITCH: f64 = 0.16;
const HEEL_HIGH: f64 = 0.35;
/// From the heel: forwards, towards the thumb. Thumb first; the knuckles make an arc, highest at the middle finger.
const KNUCKLES: [Point; 5] = [[1.6, 2.62], [3.2, 2.6], [3.35, 1.84], [3.2, 1.1], [2.85, 0.42]];
const WRIST: Point = [0.0, 1.05];
const ELBOW: Point = [-1.7, 12.2]; // stays where it is
/// 64, 71, 66 and 53 mm, split into bones as measured. The thumb has two.
const BONES: [P3; 5] = [[1.45, 1.1, 0.0], [1.65, 0.98, 0.74], [1.83, 1.08, 0.83], [1.69, 1.0, 0.76], [1.37, 0.81, 0.62]];
const FAN: [f64; 5] = [0.0, 0.05, 0.0, -0.05, -0.12]; // which way a relaxed finger points, + towards the thumb
const TIP_HIGH: f64 = 0.12;

/// How far joints go: sideways either way at the knuckle, knuckle up/down, middle joint. The end joint bends 2/3 as much as the middle one.
struct Limits {
    side: f64,
    knuckle: (f64, f64),
    middle: (f64, f64),
}
const CAN: Limits = Limits { side: 0.3, knuckle: (-0.45, 1.3), middle: (0.08, 1.7) };
const COMFORT: Limits = Limits { side: 0.16, knuckle: (-0.2, 0.9), middle: (0.4, 1.15) };

/// Where the hand is: turned inwards by so much, heel at x, y
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Palm {
    pub turn: f64,
    pub heel: Point,
}
pub const REST: Palm = Palm { turn: 0.2, heel: [-0.55, 6.35] };

fn dot(a: P3, b: P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Forwards, towards the thumb, out of the palm's underside
fn axes(turn: f64) -> [P3; 3] {
    let (ahead, across) = ([turn.sin(), -turn.cos()], [turn.cos(), turn.sin()]);
    let (sp, cp, sr, cr) = (PITCH.sin(), PITCH.cos(), ROLL.sin(), ROLL.cos());
    let up = [-ahead[0] * sp, -ahead[1] * sp, cp];
    [
        [ahead[0] * cp, ahead[1] * cp, sp],
        [across[0] * cr + up[0] * sr, across[1] * cr + up[1] * sr, up[2] * sr],
        [across[0] * sr - up[0] * cr, across[1] * sr - up[1] * cr, -up[2] * cr],
    ]
}

fn on_palm(palm: &Palm, at: Point) -> P3 {
    let [f, s, _] = axes(palm.turn);
    let o = [palm.heel[0], palm.heel[1], HEEL_HIGH];
    std::array::from_fn(|i| o[i] + f[i] * at[0] + s[i] * at[1])
}

/// Joint positions of a finger, along its own plane: (forwards, down)
fn chain(f: usize, knuckle: f64, middle: f64) -> [Point; 3] {
    let mut at = [0.0, 0.0];
    let angles = [knuckle, knuckle + middle, knuckle + middle * 5.0 / 3.0];
    std::array::from_fn(|i| {
        at = [at[0] + BONES[f][i] * angles[i].cos(), at[1] + BONES[f][i] * angles[i].sin()];
        at
    })
}

/// Knuckle, middle joint, end joint and tip of finger 1 to 4, the tip as near to `tip` as the limits allow
fn reach(palm: &Palm, f: usize, tip: Point, limits: &Limits) -> [P3; 4] {
    let [ahead, across, down] = axes(palm.turn);
    let k = on_palm(palm, KNUCKLES[f]);
    let v = [tip[0] - k[0], tip[1] - k[1], TIP_HIGH - k[2]];
    let (x, y, z) = (dot(v, ahead), dot(v, across), dot(v, down));
    let side = y.atan2(x.max(0.01)).clamp(FAN[f] - limits.side, FAN[f] + limits.side);
    let x = x * side.cos() + y * side.sin();
    let far = x.hypot(z);
    let (mut low, mut high) = limits.middle; // more curl always brings the tip nearer
    for _ in 0..20 {
        let mid = (low + high) / 2.0;
        let t = chain(f, 0.0, mid)[2];
        if t[0].hypot(t[1]) > far { low = mid } else { high = mid }
    }
    let t = chain(f, 0.0, low)[2];
    let knuckle = (z.atan2(x) - t[1].atan2(t[0])).clamp(limits.knuckle.0, limits.knuckle.1);
    let joints = chain(f, knuckle, low);
    let out = |p: Point| std::array::from_fn(|i| k[i] + (ahead[i] * side.cos() + across[i] * side.sin()) * p[0] + down[i] * p[1]);
    [k, out(joints[0]), out(joints[1]), out(joints[2])]
}

/// How far a knuckle has gone with the palm: a finger that has nothing to do goes along
pub fn carried(from: &Palm, to: &Palm, f: usize) -> Point {
    let (a, b) = (on_palm(from, KNUCKLES[f]), on_palm(to, KNUCKLES[f]));
    [b[0] - a[0], b[1] - a[1]]
}

/// The palm that lets the fingers reach their tips in comfort, moving no more than it must. `pull`: how much each finger matters.
pub fn follow(rest: Palm, tips: &[Point; 5], pull: &[f64; 5]) -> Palm {
    const STIFF: [f64; 3] = [0.5, 0.28, 0.28]; // turning on the heel costs less than sliding it: a fingertip is 5 keys away from it
    let palm = |q: P3| Palm { turn: rest.turn + q[0], heel: [rest.heel[0] + q[1], rest.heel[1] + q[2]] };
    let miss = |q: P3| -> [f64; 11] {
        let mut out = [0.0; 11];
        for f in 1..5 {
            let tip = reach(&palm(q), f, tips[f], &COMFORT)[3];
            for a in 0..2 {
                out[2 * (f - 1) + a] = pull[f] * (tips[f][a] - tip[a]);
            }
        }
        for i in 0..3 {
            out[8 + i] = STIFF[i] * q[i];
        }
        out
    };
    let mut q = [0.0; 3];
    for _ in 0..6 {
        let now = miss(q);
        let slope: [[f64; 11]; 3] = std::array::from_fn(|i| {
            let mut p = q;
            p[i] += 1e-3;
            let then = miss(p);
            std::array::from_fn(|n| (then[n] - now[n]) / 1e-3)
        });
        let sum = |a: &[f64; 11], b: &[f64; 11]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let m: [P3; 3] = std::array::from_fn(|i| std::array::from_fn(|j| sum(&slope[i], &slope[j]) + if i == j { 0.02 } else { 0.0 }));
        let b: P3 = std::array::from_fn(|i| -sum(&slope[i], &now));
        let det = |m: &[P3; 3]| dot(m[0], [m[1][1] * m[2][2] - m[1][2] * m[2][1], m[1][2] * m[2][0] - m[1][0] * m[2][2], m[1][0] * m[2][1] - m[1][1] * m[2][0]]);
        let d = det(&m);
        for i in 0..3 {
            let mut c = m;
            c[i] = b; // the matrix is symmetric: a row does for a column
            q[i] += det(&c) / d;
        }
        q = [q[0].clamp(-0.3, 0.3), q[1].clamp(-1.2, 1.2), q[2].clamp(-1.5, 1.5)];
    }
    palm(q)
}

/// The hand from above
pub fn pose(palm: &Palm, tips: &[Point; 5]) -> Hand {
    let flat = |p: P3| [p[0], p[1]];
    let [ahead, ..] = axes(palm.turn);
    let long = ahead[0].hypot(ahead[1]);
    Hand {
        wrist: flat(on_palm(palm, WRIST)),
        elbow: ELBOW,
        ahead: [ahead[0] / long, ahead[1] / long],
        fingers: std::array::from_fn(|f| if f == 0 { thumb(palm, tips[0]) } else { reach(palm, f, tips[f], &CAN).map(flat) }),
    }
}

/// The thumb lies on its side, so its one hinge bends in the picture: outwards at the joint, the tip coming back to the fingers
fn thumb(palm: &Palm, tip: Point) -> [Point; 4] {
    let k = on_palm(palm, KNUCKLES[0]);
    let (a, b) = (BONES[0][0], BONES[0][1]);
    let point = palm.turn + 0.42; // from straight ahead, inwards
    let v = [tip[0] - k[0], tip[1] - k[1]];
    let far = v[0].hypot(v[1]).clamp(0.93 * (a + b), 0.99 * (a + b));
    let out = ((a * a + far * far - b * b) / (2.0 * a * far)).clamp(-1.0, 1.0).acos();
    let way = v[0].atan2(-v[1]).clamp(point - 0.35, point + 0.35);
    let to = |angle: f64, r: f64| [k[0] + r * angle.sin(), k[1] - r * angle.cos()];
    [[k[0], k[1]], to(way + out, a * 0.55), to(way + out, a), to(way, far)]
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOME: [Point; 5] = [[4.4, 3.5], [3.75, 1.5], [2.75, 1.45], [1.75, 1.5], [0.75, 1.6]];

    #[test]
    fn hands_keep_their_bones_and_their_hinges() {
        for x in 0..12 {
            for y in 0..12 {
                for f in 1..5 {
                    let mut tips = HOME;
                    tips[f] = [x as f64 * 0.5, y as f64 * 0.3];
                    let palm = follow(REST, &tips, &[1.0; 5]);
                    let j = reach(&palm, f, tips[f], &CAN);
                    let bone: [P3; 3] = std::array::from_fn(|i| std::array::from_fn(|a| j[i + 1][a] - j[i][a]));
                    for i in 0..3 {
                        assert!((dot(bone[i], bone[i]).sqrt() - BONES[f][i]).abs() < 1e-9);
                    }
                    // All bones in one plane that holds the palm's down direction: no sideways bend past the knuckle
                    let down = axes(palm.turn)[2];
                    let cross = |a: P3, b: P3| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
                    let hinge = cross(down, bone[0]);
                    assert!(bone.iter().all(|b| dot(*b, hinge).abs() < 1e-9));
                }
            }
        }
    }

    #[test]
    fn every_key_is_in_reach_of_its_finger_and_the_heel_stays_down() {
        for (f, keys) in [(1, "rtfgvb"), (2, "edc"), (3, "wsx"), (4, "qaz")] {
            for k in keys.chars() {
                let (mut tips, mut pull) = (HOME, [0.12; 5]);
                (tips[f], pull[f]) = (crate::topview::key(k).unwrap(), 1.0);
                let palm = follow(REST, &tips, &pull);
                let tip = reach(&palm, f, tips[f], &CAN)[3];
                let off = (tip[0] - tips[f][0]).hypot(tip[1] - tips[f][1]);
                let slid = (palm.heel[0] - REST.heel[0]).hypot(palm.heel[1] - REST.heel[1]);
                println!("{k} off {off:.2} turned {:.2} heel slid {slid:.2}", palm.turn - REST.turn);
                assert!(off < 0.3 && slid < 1.3, "{k}: off {off}, heel slid {slid}");
            }
        }
    }
}
