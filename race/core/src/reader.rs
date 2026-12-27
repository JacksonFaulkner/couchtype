//! Hand points to letter odds, with resting hands typing nothing: the part of `Engine.step` in live/app.py that a line of typing needs.
use crate::{features::Features, net::{Net, Odds}, Hands};

const MOVING: f32 = 0.3; // fastest fingertip, in feature units
const QUIET_MS: f64 = 700.0; // letters are ignored once the hands have been still this long

pub struct Output {
    pub t: f64, // camera time of the motion this answers for
    pub odds: Odds,
}

pub struct Reader {
    net: Net,
    features: Features,
    times: Vec<f64>, // of every frame since the net was reset
    moved: Option<f64>,
    still: Option<f64>,
    lifted: bool,
}

impl Reader {
    pub fn new(net: Net) -> Self {
        Self { net, features: Features::default(), times: vec![], moved: None, still: None, lifted: false }
    }

    pub fn push(&mut self, t: f64, hands: &Hands, lifted: bool) -> Vec<Output> {
        if self.lifted && !lifted {
            // back on the surface: find the hand centre anew, air frames in it hide the first letters
            self.features = Features::default();
            self.net.reset();
            self.times.clear();
            (self.moved, self.still) = (None, None);
        }
        self.lifted = lifted;
        let mut out = vec![];
        for (at, x) in self.features.push(t, hands) {
            let tips = (40..50).chain(60..70).map(|i| x[i].abs()).fold(0.0, f32::max);
            if tips > MOVING || lifted {
                self.still = None;
            } else if self.still.is_none() {
                self.still = Some(t);
            }
            if tips > MOVING && !lifted {
                self.moved = Some(t);
            }
            self.times.push(at);
            if let Some((i, mut odds)) = self.net.push(&x) {
                if lifted || self.moved.map_or(true, |m| t - m > QUIET_MS) {
                    odds = [-12.0; 29];
                    odds[0] = 0.0;
                }
                out.push(Output { t: self.times[i], odds });
            }
        }
        out
    }

    /// How long the fingers have been resting on the surface, ms
    pub fn resting(&self, t: f64) -> f64 {
        self.still.map_or(0.0, |s| t - s)
    }
}
