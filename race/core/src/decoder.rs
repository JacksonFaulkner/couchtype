//! Letter odds to words of one short list. Port of live/live_decoder.py with a flat list in place of its language tables: every word
//! is as likely as any other, whatever the test asks for. Letters that fit no word stay as they are, at a price, and count as a miss.
use std::collections::{HashMap, HashSet};

use crate::net::Odds;

const BEAM: usize = 200;
const LIST_WEIGHT: f64 = 0.85;
const SOFTEN: f64 = 0.5;
const SPREAD: f64 = 0.1;
const BLANK_SCALE: f64 = 0.5;
const MIN_P: f64 = 1e-3;
const COMMIT: f64 = 0.95;
const MAX_OPEN: usize = 4;

/// Price of letters that are no word: to start, and per letter. The typing decoder's (14, 2) turned 137 of 155 words that are not on
/// the list into one that is, so sloppy typing passed; this turns 49, and reads 116 of 139 listed words right, not 118 (race/check.py,
/// 2026-12-26, 33 held-out clips).
pub const STRAY: (f64, f64) = (8.0, 1.0);

#[derive(Clone)]
struct Path {
    blank: f64,  // chance, ending in a blank
    letter: f64, // chance, ending in its last letter
    list: f64,   // factor for how well it fits the word list
    done: f64,   // log of that for its finished words
}

pub struct Decoder {
    words: HashSet<String>,
    starts: HashSet<String>,
    each: f64,
    stray: (f64, f64),
    near: [[f64; 26]; 26],
    committed: Vec<String>,
    paths: HashMap<String, Path>, // text since the last committed word
    rank: Vec<(f64, String)>,
}

/// How much of a tap on one key could have meant the other: touching keys only.
fn neighbours() -> [[f64; 26]; 26] {
    let mut at = [(0.0, 0.0); 26];
    for (i, (row, shift)) in [("qwertyuiop", 0.0), ("asdfghjkl", 0.25), ("zxcvbnm", 0.75)].iter().enumerate() {
        for (j, c) in row.bytes().enumerate() {
            at[(c - b'a') as usize] = (j as f64 + shift, i as f64);
        }
    }
    let mut m = [[0.0; 26]; 26];
    for a in 0..26 {
        for b in 0..26 {
            let d2 = (at[a].0 - at[b].0).powi(2) + (at[a].1 - at[b].1).powi(2);
            if d2 > 0.0 && d2 < 2.3 {
                m[a][b] = (-d2 / (2.0 * 0.6 * 0.6)).exp();
            }
        }
        let all: f64 = m[a].iter().sum();
        m[a].iter_mut().for_each(|v| *v /= all);
    }
    m
}

impl Decoder {
    pub fn new<S: AsRef<str>>(list: &[S], stray: (f64, f64)) -> Self {
        let words: HashSet<String> = list.iter().map(|w| w.as_ref().to_lowercase()).collect();
        let starts = words.iter().flat_map(|w| (1..=w.len()).map(|n| w[..n].to_string())).collect();
        let each = -(words.len() as f64).ln();
        let mut d = Self { words, starts, each, stray, near: neighbours(), committed: vec![], paths: HashMap::new(), rank: vec![] };
        d.reset();
        d
    }

    pub fn reset(&mut self) {
        self.committed.clear();
        self.paths = HashMap::from([(String::new(), Path { blank: 1.0, letter: 0.0, list: 1.0, done: 0.0 })]);
        self.rank = vec![(1.0, String::new())];
    }

    fn no_word(&self, w: &str) -> f64 {
        -self.stray.0 - self.stray.1 * w.len() as f64
    }
    fn word(&self, w: &str) -> f64 {
        if self.words.contains(w) { self.each } else { self.no_word(w) }
    }

    /// `text` is `from` with the letter `c` added
    fn grown(&self, from: &Path, text: &str, c: char) -> Path {
        let mut done = from.done;
        let mut open = 0.0;
        if c == ' ' {
            done += self.word(text[..text.len() - 1].rsplit(' ').next().unwrap());
        } else {
            let part = text.rsplit(' ').next().unwrap();
            open = if self.starts.contains(part) { self.each.max(self.no_word(part)) } else { self.no_word(part) };
        }
        Path { blank: 0.0, letter: 0.0, list: (LIST_WEIGHT * (done + open)).exp(), done }
    }

    pub fn push(&mut self, odds: &Odds) {
        let mut p: [f64; 29] = std::array::from_fn(|i| (SOFTEN * odds[i] as f64).exp());
        let scale = |p: &mut [f64; 29]| {
            let all: f64 = p.iter().sum();
            p.iter_mut().for_each(|v| *v /= all);
        };
        scale(&mut p);
        p[0] *= BLANK_SCALE;
        scale(&mut p);
        let sharp = p;
        for b in 0..26 {
            let near: f64 = (0..26).map(|a| sharp[1 + a] * self.near[a][b]).sum();
            p[1 + b] = (1.0 - SPREAD) * sharp[1 + b] + SPREAD * near;
        }
        let letters: Vec<(char, f64)> = (1..28).filter(|&i| p[i] > MIN_P).map(|i| (if i == 27 { ' ' } else { (b'a' + i as u8 - 1) as char }, p[i])).collect();
        let nothing = p[0].max(1e-6);

        let mut new: HashMap<String, Path> = HashMap::with_capacity(self.paths.len() * 4);
        for (text, e) in &self.paths {
            let (all, end) = (e.blank + e.letter, text.chars().last());
            let n = new.entry(text.clone()).or_insert_with(|| Path { blank: 0.0, letter: 0.0, ..*e });
            n.blank += all * nothing;
            if let Some(&(_, q)) = letters.iter().find(|(c, _)| Some(*c) == end) {
                n.letter += e.letter * q;
            }
            for &(c, q) in &letters {
                let q = q * if Some(c) == end { e.blank } else { all };
                if q == 0.0 || (c == ' ' && matches!(end, None | Some(' '))) {
                    continue;
                }
                let mut more = String::with_capacity(text.len() + 1);
                more.push_str(text);
                more.push(c);
                if let Some(n) = new.get_mut(&more) {
                    n.letter += q;
                } else {
                    let mut n = self.grown(e, &more, c);
                    n.letter = q;
                    new.insert(more, n);
                }
            }
        }
        let mut best: Vec<(f64, String)> = new.iter().map(|(k, v)| ((v.blank + v.letter) * v.list, k.clone())).collect();
        best.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        best.truncate(BEAM);
        let up = 1.0 / best[0].0;
        best.retain(|(s, _)| s * up >= 1e-9);
        self.paths = best.iter().map(|(_, k)| {
            let v = new.remove(k).unwrap();
            (k.clone(), Path { blank: v.blank * up, letter: v.letter * up, ..v })
        }).collect();
        self.rank = best.into_iter().map(|(s, k)| (s * up, k)).collect();
        self.commit();
    }

    /// Settle the first open word while nearly all paths agree on it and the word after it has begun.
    fn commit(&mut self) {
        loop {
            let lead = &self.rank[0].1;
            let Some(i) = lead.find(' ') else { return };
            if i + 1 >= lead.len() {
                return;
            }
            let head = lead[..=i].to_string();
            let agree: f64 = self.rank.iter().filter(|(_, k)| k.starts_with(&head) && k.len() > head.len()).map(|r| r.0).sum();
            let all: f64 = self.rank.iter().map(|r| r.0).sum();
            if agree < COMMIT * all && lead.matches(' ').count() <= MAX_OPEN {
                return;
            }
            let word = &head[..i];
            let price = self.word(word);
            let f = (-LIST_WEIGHT * price).exp();
            self.rank.retain(|(_, k)| k.starts_with(&head));
            self.rank.iter_mut().for_each(|(_, k)| *k = k[head.len()..].to_string());
            self.paths = self.paths.drain().filter(|(k, _)| k.starts_with(&head))
                .map(|(k, v)| (k[head.len()..].to_string(), Path { blank: v.blank / f, letter: v.letter / f, list: v.list * f, done: v.done - price })).collect();
            self.committed.push(word.to_string());
        }
    }

    /// Finished words, and the one still being typed ("" between words). Recent ones may still change.
    pub fn read(&self) -> (Vec<String>, String) {
        let mut words = self.committed.clone();
        let mut open: Vec<&str> = self.rank[0].1.split(' ').collect();
        let part = open.pop().unwrap_or("").to_string();
        words.extend(open.into_iter().map(str::to_string));
        (words, part)
    }
}
