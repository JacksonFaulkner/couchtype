//! Hand points to 80 numbers, 30 times a second. Port of live/follow.py (`Long`) on top of live/live_features.py; race/check.py compares them.
use std::collections::VecDeque;

use crate::Hands;

const STEP: f64 = 1000.0 / 30.0;
const EARLY_MS: f64 = 16.0;
const JOINTS: [usize; 9] = [4, 8, 12, 16, 20, 6, 10, 14, 18];
const N: usize = 450; // frames remembered: 15 s
const REST: usize = 30; // this many still frames end a line
const SOON: usize = 45;
const TOL: (f64, f64, f64) = (0.15, 4.0, 0.05); // hand widths, degrees, size

/// 40 positions, 2 hand widths, 2 palm directions
type Raw = [f64; 46];
pub type Frame = [f32; 80];

fn raw(hands: &Hands) -> Raw {
    let mut r = [0.0; 46];
    for (h, p) in hands.iter().enumerate() {
        let mid = [0, 1].map(|a| [5, 9, 13, 17].iter().map(|&j| p[j][a]).sum::<f64>() / 4.0);
        for (k, &j) in JOINTS.iter().enumerate() {
            for a in 0..2 {
                r[20 * h + 2 * k + a] = p[j][a] - mid[a];
            }
        }
        for a in 0..2 {
            r[20 * h + 18 + a] = mid[a];
            r[42 + 2 * h + a] = p[17][a] - p[5][a];
        }
        r[40 + h] = (p[5][0] - p[17][0]).hypot(p[5][1] - p[17][1]);
    }
    r
}

/// Median of every column, as numpy: the mean of the middle two when the count is even.
fn medians(rows: &[Raw]) -> Raw {
    let (mut out, mut col) = ([0.0; 46], Vec::with_capacity(rows.len()));
    for (c, o) in out.iter_mut().enumerate() {
        col.clear();
        col.extend(rows.iter().map(|r| r[c]));
        let half = col.len() / 2;
        let (low, mid, _) = col.select_nth_unstable_by(half, f64::total_cmp);
        *o = if rows.len() % 2 == 1 { *mid } else { (*mid + low.iter().copied().fold(f64::MIN, f64::max)) / 2.0 };
    }
    out
}

fn last(rows: &mut Vec<Raw>, keep: usize) {
    if rows.len() > keep {
        rows.drain(..rows.len() - keep);
    }
}

pub struct Features {
    next: Option<f64>,
    newest: Option<(f64, Raw)>,
    prev: Option<Raw>,
    old: Vec<Raw>,
    line: Vec<Raw>,
    quiet: usize,
    idle: VecDeque<Raw>,
}

impl Default for Features {
    fn default() -> Self {
        Self { next: None, newest: None, prev: None, old: vec![], line: vec![], quiet: REST, idle: VecDeque::new() }
    }
}

impl Features {
    /// A camera frame at any rate -> the 30 fps frames it completes, each with its video time.
    pub fn push(&mut self, t: f64, hands: &Hands) -> Vec<(f64, Frame)> {
        let mut now = raw(hands);
        if let Some((before, _)) = self.newest {
            if t <= before {
                return vec![];
            }
            if t - before > 1000.0 {
                (self.next, self.newest, self.prev) = (None, None, None);
            }
        }
        for c in 0..46 {
            if !now[c].is_finite() {
                match self.newest {
                    Some((_, held)) => now[c] = held[c], // a lost hand holds its last place
                    None => return vec![],
                }
            }
        }
        let mut next = self.next.unwrap_or(t);
        let mut out = vec![];
        while next <= t + EARLY_MS {
            let v = match self.newest {
                Some((before, held)) if next < t => {
                    let w = ((next - before) / (t - before)).max(0.0);
                    std::array::from_fn(|c| held[c] * (1.0 - w) + now[c] * w)
                }
                _ => now,
            };
            out.push((next, self.frame(v)));
            next += STEP;
        }
        self.next = Some(next);
        self.newest = Some((t, now));
        out
    }

    fn frame(&mut self, raw: Raw) -> Frame {
        let step: [f64; 40] = match self.prev {
            Some(p) => std::array::from_fn(|c| raw[c] - p[c]),
            None => [0.0; 40],
        };
        self.prev = Some(raw);
        let fastest = step.iter().fold(0.0, |m: f64, s| m.max(s.abs()));
        self.quiet = if fastest > 0.06 * (raw[40] + raw[41]) / 2.0 { 0 } else { self.quiet + 1 };
        if self.quiet < REST {
            self.line.push(raw);
            last(&mut self.line, N);
        } else {
            if self.line.len() > REST {
                // line over: remember it, without the still second at its end
                self.old.extend_from_slice(&self.line[..self.line.len() + 1 - REST]);
                last(&mut self.old, N);
            }
            self.line.clear();
            self.idle.push_back(raw);
            if self.idle.len() > 60 {
                self.idle.pop_front();
            }
        }
        let now = if self.line.is_empty() { vec![raw] } else { self.line.clone() };
        let mut rows = if self.old.len() < SOON && now.len() < SOON {
            self.old.iter().chain(&self.idle).copied().collect()
        } else {
            self.aligned(&now)
        };
        let early = self.old.len() < SOON && now.len() < SOON;
        rows.extend(now);
        if !early {
            last(&mut rows, N);
        }
        let mid = medians(&rows);
        std::array::from_fn(|i| {
            let c = i % 40;
            let scale = mid[40 + c / 20].max(1e-3);
            if i < 40 {
                (((raw[c] - mid[c]) / scale).clamp(-2.0, 2.0) * 3.0) as f32
            } else {
                ((step[c] / scale).clamp(-0.5, 0.5) * 10.0) as f32
            }
        })
    }

    /// Old typing frames, moved to where the hands are now.
    fn aligned(&self, now: &[Raw]) -> Vec<Raw> {
        let mut out = self.old.clone();
        if out.is_empty() {
            return out;
        }
        let (a, b) = (medians(&self.old), medians(now));
        for h in 0..2 {
            let (i, m, v) = (20 * h, 20 * h + 18, 42 + 2 * h);
            let (ax, ay, bx, by) = (a[v], a[v + 1], b[v], b[v + 1]);
            let size = ax * ax + ay * ay;
            let (zx, zy) = ((bx * ax + by * ay) / size, (by * ax - bx * ay) / size); // the turn and growth from old to now
            let (dx, dy, grown) = (b[m] - a[m], b[m + 1] - a[m + 1], zx.hypot(zy));
            if dx.hypot(dy) > TOL.0 * size.sqrt() || zy.atan2(zx).to_degrees().abs() > TOL.1 || (grown - 1.0).abs() > TOL.2 {
                for (row, old) in out.iter_mut().zip(&self.old) {
                    for k in (i..i + 18).step_by(2) {
                        row[k] = old[k] * zx - old[k + 1] * zy;
                        row[k + 1] = old[k] * zy + old[k + 1] * zx;
                    }
                    row[m] = old[m] + dx;
                    row[m + 1] = old[m + 1] + dy;
                    row[40 + h] = old[40 + h] * grown;
                }
            }
        }
        out
    }
}
