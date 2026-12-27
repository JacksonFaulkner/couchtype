//! Draws a hand the way a cel animator would, with as few lines as will do: one clean outline, flat skin, one hard shadow.
//! Wrinkles, veins and nails were tried and only got in the way. Out come SVG paths in keys, bottom layer first; colours: style.css.
use crate::topview::{Hand, Point};
use std::fmt::Write;

pub struct Layer {
    pub class: &'static str,
    pub path: String,
}

const THICK: [f64; 5] = [1.0, 1.0, 1.02, 0.99, 0.88];
const PAD: f64 = 0.24; // the fingertip goes on past the point that touches the key

fn add(a: Point, b: Point, k: f64) -> Point {
    [a[0] + b[0] * k, a[1] + b[1] * k]
}

fn unit(a: Point, b: Point) -> Point {
    let (x, y) = (b[0] - a[0], b[1] - a[1]);
    let n = x.hypot(y).max(1e-6);
    [x / n, y / n]
}

fn line(points: &[Point], closed: bool) -> String {
    let mut s = String::with_capacity(points.len() * 12);
    for (i, p) in points.iter().enumerate() {
        let _ = write!(s, "{}{:.3} {:.3}", if i == 0 { 'M' } else { 'L' }, p[0], p[1]);
    }
    if closed {
        s.push('Z');
    }
    s
}

/// Smooth curve through the points (Catmull-Rom)
fn curve(p: &[Point], closed: bool, steps: usize) -> Vec<Point> {
    let n = p.len() as isize;
    let at = |i: isize| if closed { p[i.rem_euclid(n) as usize] } else { p[i.clamp(0, n - 1) as usize] };
    let mut out = vec![];
    for i in 0..if closed { n } else { n - 1 } {
        let (a, b, c, d) = (at(i - 1), at(i), at(i + 1), at(i + 2));
        for k in 0..steps {
            let t = k as f64 / steps as f64;
            out.push([0, 1].map(|x| 0.5 * (2.0 * b[x] + (c[x] - a[x]) * t + (2.0 * a[x] - 5.0 * b[x] + 4.0 * c[x] - d[x]) * t * t + (3.0 * b[x] - a[x] - 3.0 * c[x] + d[x]) * t * t * t)));
        }
    }
    if !closed {
        out.push(at(n - 1));
    }
    out
}

/// Half the width of a finger: 0 knuckle, 3 tip
fn width(f: usize, s: f64) -> f64 {
    let at = if f == 0 { [0.6, 0.45, 0.4, 0.345] } else { [0.42, 0.42, 0.385, 0.32] };
    let i = (s as usize).min(2);
    let t = s - i as f64;
    THICK[f] * (at[i] + (at[i + 1] - at[i]) * t * t * (3.0 - 2.0 * t))
}

struct Finger {
    mid: Vec<Point>,    // centre line, knuckle to tip
    across: Vec<Point>, // to the right of the way it points
    half: Vec<f64>,
}

impl Finger {
    const STEPS: usize = 20; // points a third of the finger

    fn new(f: usize, j: &[Point; 4]) -> Self {
        // From above the end joint hardly shows: a bone that points down at the table is a dot. One smooth arc through the middle joint.
        let mid = curve(&[j[0], j[if f == 0 { 2 } else { 1 }], add(j[3], unit(j[0], j[3]), PAD)], false, Self::STEPS * 3 / 2);
        let n = mid.len();
        let across = (0..n).map(|i| {
            let u = unit(mid[i.saturating_sub(1)], mid[(i + 1).min(n - 1)]);
            [-u[1], u[0]]
        }).collect();
        let mut to_end = 0.0;
        let mut half = vec![0.0; n];
        for i in (0..n - 1).rev() {
            to_end += (mid[i + 1][0] - mid[i][0]).hypot(mid[i + 1][1] - mid[i][1]);
            let w = width(f, i as f64 / Self::STEPS as f64);
            half[i] = w * (1.0 - (1.0 - to_end / w).max(0.0).powi(2)).sqrt(); // a round tip
        }
        Self { mid, across, half }
    }

    /// Up the left side from `left` on, round the tip, down the right side to `right` (0 knuckle, 3 tip)
    fn edges(&self, left: f64, right: f64, wide: f64) -> Vec<Point> {
        let edge = |s: f64, k: f64| ((s * Self::STEPS as f64) as usize..self.mid.len()).map(move |i| add(self.mid[i], self.across[i], self.half[i] * k));
        edge(left, -wide).chain(edge(right, wide).rev()).collect()
    }

    /// The side away from the light, running out to nothing at the knuckle
    fn shadow(&self) -> Vec<Point> {
        let n = self.mid.len();
        let from = Self::STEPS / 4;
        let edge = |k: &dyn Fn(usize) -> f64, i: usize| add(self.mid[i], self.across[i], self.half[i] * k(i));
        let inner = |i: usize| 1.0 - 0.62 * ((i - from) as f64 / Self::STEPS as f64 * 1.6).min(1.0);
        (from..n).map(|i| edge(&inner, i)).chain((from..n).rev().map(|i| edge(&|_| 1.0, i))).collect()
    }
}

/// `left`: the player's left hand. The light comes from the upper left for both.
pub fn hand(h: &Hand, left: bool) -> Vec<Layer> {
    let side = if left { 1.0 } else { -1.0 }; // towards the thumb
    // x towards the thumb, y back towards the wrist, turning with the hand
    let ahead = h.ahead;
    let off = |p: Point, x: f64, y: f64| add(add(p, [-ahead[1] * side, ahead[0] * side], x), ahead, -y);
    let fingers: Vec<Finger> = h.fingers.iter().enumerate().map(|(f, j)| Finger::new(f, j)).collect();
    let [thumb, index, middle, ring, little] = h.fingers.map(|j| j[0]);
    let web = |a: Point, b: Point, y: f64| off([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0], 0.0, -y);
    // Hand and arm in one: narrow at the wrist, the arm leaving at an angle
    let arm = unit(h.wrist, h.elbow);
    let across = [arm[1] * side, -arm[0] * side]; // towards the thumb
    let on_arm = |s: f64, k: f64| add(add(h.wrist, arm, s), across, k);
    let ball = |i: usize| add(fingers[0].mid[i], fingers[0].across[i], fingers[0].half[i] * side); // outer edge of the thumb, which runs on into the wrist
    let palm = curve(&[
        on_arm(5.0, -1.45), on_arm(1.6, -1.12), off(h.wrist, -1.02, 0.1), off(little, -0.42, 1.5), off(little, -0.36, 0.5), off(little, -0.24, -0.1),
        web(little, ring, 0.3), web(ring, middle, 0.35), web(middle, index, 0.35),
        off(index, 0.27, 0.0), off(index, 0.33, 0.6), off(thumb, 0.3, -0.6), ball(14), ball(0), off(h.wrist, 1.12, -0.05), on_arm(1.6, 1.08), on_arm(5.0, 1.45),
    ], true, 7);
    // Outline of everything first, skin over its inner half: one clean silhouette, no seams where fingers join the hand.
    // Each shape is a path of its own: mirrored ones run the other way round and would cut holes into each other.
    let round = |g: &Finger| (0..16).map(|i| (i as f64 * std::f64::consts::TAU / 16.0).sin_cos()).map(|(y, x)| add(g.mid[0], [x, y], g.half[0].min(0.42))).collect::<Vec<_>>();
    let mut shapes = vec![line(&palm, true)];
    shapes.extend(fingers.iter().flat_map(|g| [line(&round(g), true), line(&g.edges(0.0, 0.0, 1.0), true)]));
    // Skin between thumb and index finger
    shapes.push(line(&[index, fingers[0].mid[9], thumb, h.wrist, middle], true));
    let mut out = vec![];
    let mut put = |class, path| out.push(Layer { class, path });
    for class in ["cast", "outline", "skin"] {
        shapes.iter().for_each(|d| put(class, d.clone()));
    }
    for f in [0, 4, 3, 2, 1] {
        let g = &fingers[f];
// Again on its own, for fingers that cross. Not at the base of the side that the next finger lies on.
        let (near, far) = if f == 0 { (1.3, 2.0) } else { (1.0, 0.3) };
        put("ink", line(&if left { g.edges(far, near, 1.0) } else { g.edges(near, far, 1.0) }, false));
        put("skin", line(&g.edges(0.2, 0.2, 0.9), true));
        put("shade", line(&g.shadow(), true));
    }
    // One shadow plane down the side away from the light
    let edge = if left { [ball(14), ball(0), off(h.wrist, 1.12, -0.05), on_arm(1.6, 1.08), on_arm(5.0, 1.45)] }
        else { [off(little, -0.36, 0.5), off(little, -0.42, 1.5), off(h.wrist, -1.02, 0.1), on_arm(1.6, -1.12), on_arm(5.0, -1.45)] };
    let outer = curve(&edge, false, 7);
    let n = outer.len() as f64;
    let inner = outer.iter().enumerate().rev().map(|(i, p)| [p[0] - 0.4 * (i as f64 / n * 3.0).min(1.0), p[1]]);
    put("shade", line(&outer.iter().copied().chain(inner).collect::<Vec<_>>(), true));
    out
}
