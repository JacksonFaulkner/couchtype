//! One timed round after another: which words to type, when the clock runs, what counts.
use crate::{decoder::{Decoder, STRAY}, net::Net, reader::{Output, Reader}, Hands};

const LIST: &str = include_str!("../../../words/english.json");
const REST_FIRST_MS: f64 = 1000.0; // hands rest this long before the first round, so their centre is known
const REST_MS: f64 = 300.0; // and before later ones, so the restart pinch types nothing
const FALSE_START_MS: f64 = 1500.0; // one lone letter with nothing after it was a twitch: the clock goes back
const LATE_MS: f64 = 700.0; // after time is up, wait this long for the net's last answers
const PROMPT: usize = 400; // words, more than anyone types in a minute

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Stage {
    Rest,
    Ready,
    Running,
    Done,
}

#[derive(Clone, PartialEq, Debug)]
pub enum Mark {
    Right,
    Wrong(String), // what was read
    Skipped,
}

#[derive(Clone, PartialEq, Debug, Default)]
pub struct Score {
    pub wpm: f64,
    pub right: usize,
    pub wrong: usize, // misread, skipped and extra words
}

impl Score {
    pub fn accuracy(&self) -> f64 {
        if self.right == 0 { 0.0 } else { self.right as f64 / (self.right + self.wrong) as f64 }
    }
}

/// The word list as the page and the decoder use it
pub fn words() -> Vec<String> {
    let body = LIST.split_once("\"words\"").and_then(|(_, b)| b.split_once('[')).and_then(|(_, b)| b.split_once(']')).expect("words/english.json has a words list").0;
    let mut list: Vec<String> = body.split(',').map(|w| w.trim().trim_matches('"').to_lowercase()).filter(|w| !w.is_empty() && w.bytes().all(|b| b.is_ascii_lowercase())).collect();
    list.sort();
    list.dedup();
    list
}

/// The words read, lined up with the words asked for
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Aligned {
    pub marks: Vec<Mark>,  // one for every asked word passed
    pub at: Vec<usize>,    // for each mark, which read word it goes with, or came before if skipped
    pub extra: Vec<usize>, // read words that belong to no asked word
}

/// So lined up that one missed space or skipped word does not turn the rest red.
pub fn align(asked: &[String], read: &[String]) -> Aligned {
    let (n, m) = (read.len(), asked.len().min(read.len() * 2 + 5));
    let mut cost = vec![vec![0usize; m + 1]; n + 1];
    for i in 0..=n {
        for j in 0..=m {
            cost[i][j] = match (i, j) {
                (0, _) => j,
                (_, 0) => i,
                _ => (cost[i - 1][j - 1] + (read[i - 1] != asked[j - 1]) as usize).min(cost[i - 1][j] + 1).min(cost[i][j - 1] + 1),
            };
        }
    }
    let mut j = (0..=m).min_by_key(|&j| (cost[n][j], j.abs_diff(n))).unwrap();
    let (mut i, mut out) = (n, Aligned::default());
    while i > 0 || j > 0 {
        if i > 0 && j > 0 && cost[i][j] == cost[i - 1][j - 1] + (read[i - 1] != asked[j - 1]) as usize {
            (i, j) = (i - 1, j - 1);
            out.marks.push(if read[i] == asked[j] { Mark::Right } else { Mark::Wrong(read[i].clone()) });
            out.at.push(i);
        } else if i > 0 && cost[i][j] == cost[i - 1][j] + 1 {
            i -= 1;
            out.extra.push(i);
        } else {
            j -= 1;
            out.marks.push(Mark::Skipped);
            out.at.push(i);
        }
    }
    out.marks.reverse();
    out.at.reverse();
    out.extra.reverse();
    out
}

/// Letters of one misread word: [right, wrong, extra, missed]
fn letters(asked: &str, read: &str) -> [usize; 4] {
    let (a, r) = (asked.as_bytes(), read.as_bytes());
    let mut best = vec![vec![(0usize, [0usize; 4]); r.len() + 1]; a.len() + 1];
    for i in 0..=a.len() {
        for j in 0..=r.len() {
            let step = |(cost, mut n): (usize, [usize; 4]), kind: usize| {
                n[kind] += 1;
                (cost + (kind > 0) as usize, n)
            };
            best[i][j] = match (i, j) {
                (0, 0) => continue,
                (0, _) => step(best[0][j - 1], 2),
                (_, 0) => step(best[i - 1][0], 3),
                _ => [step(best[i - 1][j - 1], (a[i - 1] != r[j - 1]) as usize), step(best[i][j - 1], 2), step(best[i - 1][j], 3)].into_iter().min_by_key(|b| b.0).unwrap(),
            };
        }
    }
    best[a.len()][r.len()].1
}

/// One second of a round
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Second {
    pub wpm: f64,      // right words so far
    pub raw: f64,      // everything typed so far, right or wrong
    pub burst: f64,    // everything typed around this second only
    pub errors: usize, // words finished in this second and wrong
}

/// The end screen
#[derive(Clone, PartialEq, Debug)]
pub struct Summary {
    pub score: Score,
    pub raw: f64,
    pub letters: [usize; 4], // right, wrong, extra, missed
    pub consistency: f64,    // 0 to 1, how even the pace was
    pub seconds: Vec<Second>,
    pub misses: Vec<(String, String)>, // asked, read
}

/// 1 for a steady pace, towards 0 the more it varies for its size (Monkeytype's measure)
fn consistency(pace: &[f64]) -> f64 {
    let mean = pace.iter().sum::<f64>() / pace.len().max(1) as f64;
    if mean <= 0.0 {
        return 0.0;
    }
    let v = (pace.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / pace.len() as f64).sqrt() / mean;
    1.0 - (v + v.powi(3) / 3.0 + v.powi(5) / 5.0).tanh()
}

fn typed(read: &[String], part: &str) -> usize {
    read.iter().map(|w| w.len() + 1).sum::<usize>() + part.len()
}

fn per_minute(letters: usize, ms: f64) -> f64 {
    letters as f64 / 5.0 / (ms / 60_000.0).max(1e-9)
}

/// `part`: the unfinished last word. Its right letters count, but it is never a miss: time may have cut it off.
pub fn score(asked: &[String], read: &[String], part: &str, ms: f64) -> Score {
    let Aligned { marks, extra, .. } = align(asked, read);
    let right = marks.iter().filter(|m| **m == Mark::Right).count();
    let mut letters: usize = marks.iter().zip(asked).filter(|(m, _)| **m == Mark::Right).map(|(_, w)| w.len() + 1).sum();
    if asked.get(marks.len()).is_some_and(|w| w.starts_with(part)) {
        letters += part.len();
    }
    Score { wpm: per_minute(letters, ms), right, wrong: marks.len() - right + extra.len() }
}

/// Everything the page draws
#[derive(Clone, PartialEq)]
pub struct View {
    pub stage: Stage,
    pub seconds_left: u32,
    pub marks: Vec<Mark>,
    pub part: String,
    pub score: Score,
}

pub struct Game {
    reader: Reader,
    decoder: Decoder,
    list: Vec<String>,
    seed: u64,
    pub asked: Vec<String>,
    pub seconds: u32,
    pub stage: Stage,
    pub start: Option<f64>, // camera time of the first letter
    pub repeated: bool,     // the same words once more: practice, not a record
    pace: Vec<(f64, usize)>, // once a second: words a minute so far, letters typed so far
    ends: Vec<f64>,          // camera time at which each read word was finished
    now: f64,
    rounds: usize,
    recent: Vec<Output>, // just before the first letter
    last: usize,         // best class of the newest output
    onsets: usize,       // letters seen since the clock started, up to 2
    pub heard: Vec<char>, // letters the net gave since the page last looked, before the decoder makes words of them
}

impl Game {
    pub fn new(net: Net, seconds: u32, seed: u64) -> Self {
        let list = words();
        let mut g = Self { reader: Reader::new(net), decoder: Decoder::new(&list, STRAY), list, seed: seed | 1, asked: vec![], seconds, stage: Stage::Rest,
            start: None, repeated: false, pace: vec![], ends: vec![], now: 0.0, rounds: 0, recent: vec![], last: 0, onsets: 0, heard: vec![] };
        g.restart(seconds);
        g
    }

    fn random(&mut self, n: usize) -> usize {
        self.seed ^= self.seed << 13; // xorshift
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        (self.seed >> 11) as usize % n
    }

    /// New words, clock back to the start
    pub fn restart(&mut self, seconds: u32) {
        self.seconds = seconds;
        self.asked.clear();
        while self.asked.len() < PROMPT {
            let i = self.random(self.list.len());
            if self.asked.last() != Some(&self.list[i]) {
                self.asked.push(self.list[i].clone());
            }
        }
        self.repeated = false;
        self.stage = Stage::Rest;
        self.unstart();
    }

    /// The same words once more
    pub fn repeat(&mut self) {
        self.repeated = true;
        self.stage = Stage::Rest;
        self.unstart();
    }

    fn unstart(&mut self) {
        self.decoder.reset();
        self.recent.clear();
        self.pace.clear();
        self.ends.clear();
        (self.start, self.onsets, self.last) = (None, 0, 0);
    }

    /// One camera frame. lifted: the hands are off the surface.
    pub fn frame(&mut self, t: f64, hands: Option<&Hands>, lifted: bool) {
        self.now = t;
        for o in hands.map_or(vec![], |h| self.reader.push(t, h, lifted)) {
            self.output(o);
        }
        match self.stage {
            Stage::Rest if self.reader.resting(t) >= if self.rounds == 0 { REST_FIRST_MS } else { REST_MS } => {
                self.stage = Stage::Ready;
                self.rounds += 1;
            }
            Stage::Running => {
                let gone = t - self.start.unwrap_or(t);
                if self.onsets < 2 && gone > FALSE_START_MS {
                    self.stage = Stage::Ready;
                    return self.unstart();
                }
                self.note(t, gone);
                if gone > 1000.0 * self.seconds as f64 + LATE_MS {
                    self.stage = Stage::Done;
                }
            }
            _ => {}
        }
        if self.stage == Stage::Done {
            self.note(t, f64::MAX);
        }
    }

    /// Write down the pace of every second that is over, and when words ended
    fn note(&mut self, t: f64, gone: f64) {
        let (read, part) = self.read();
        self.ends.resize(read.len(), t); // words may also be taken back while they are not settled
        while self.pace.len() < self.seconds as usize && gone >= 1000.0 * (self.pace.len() + 1) as f64 {
            self.pace.push((self.score(1000.0 * (self.pace.len() + 1) as f64).wpm, typed(&read, &part)));
        }
    }

    pub fn summary(&self) -> Summary {
        let (read, part) = self.read();
        let (all, n) = (1000.0 * self.seconds as f64, self.pace.len());
        let Aligned { marks, at, extra } = align(&self.asked, &read);
        let (mut sum, mut misses, mut wrong) = ([0; 4], vec![], extra.clone());
        for ((mark, word), at) in marks.iter().zip(&self.asked).zip(&at) {
            let (add, got) = match mark {
                Mark::Right => ([word.len() + 1, 0, 0, 0], None),
                Mark::Wrong(got) => (letters(word, got), Some(got.clone())),
                Mark::Skipped => ([0, 0, 0, word.len()], Some(String::new())),
            };
            sum = std::array::from_fn(|k| sum[k] + add[k]);
            if let Some(got) = got {
                misses.push((word.clone(), got));
                wrong.push(*at);
            }
        }
        sum[2] += extra.iter().map(|&i| read[i].len()).sum::<usize>();
        if self.asked.get(marks.len()).is_some_and(|w| w.starts_with(&part)) {
            sum[0] += part.len();
        }
        let so_far = |k: usize| if k == 0 { 0 } else { self.pace[k - 1].1 };
        let mut seconds: Vec<Second> = (0..n).map(|k| {
            let (from, to) = (k.saturating_sub(1), (k + 2).min(n)); // three seconds wide: one second is only a few letters
            Second { wpm: self.pace[k].0, raw: per_minute(so_far(k + 1), 1000.0 * (k + 1) as f64), burst: per_minute(so_far(to).saturating_sub(so_far(from)), 1000.0 * (to - from) as f64), errors: 0 }
        }).collect();
        for i in wrong {
            let end = self.ends.get(i).or(self.ends.last()).copied().unwrap_or(0.0) - self.start.unwrap_or(0.0);
            if n > 0 {
                seconds[((end / 1000.0).max(0.0) as usize).min(n - 1)].errors += 1;
            }
        }
        let pace: Vec<f64> = seconds.iter().map(|s| s.burst).collect();
        Summary { score: self.score(all), raw: per_minute(typed(&read, &part), all), letters: sum, consistency: consistency(&pace), seconds, misses }
    }

    fn output(&mut self, o: Output) {
        if !matches!(self.stage, Stage::Ready | Stage::Running) {
            return;
        }
        let top = (0..28).max_by(|&a, &b| o.odds[a].total_cmp(&o.odds[b])).unwrap();
        let onset = top != 0 && top != self.last;
        self.last = top;
        if onset {
            self.onsets = (self.onsets + 1).min(2);
            self.heard.push(if top == 27 { ' ' } else { (b'a' + top as u8 - 1) as char });
        }
        match self.start {
            None if onset => {
                self.start = Some(o.t);
                self.stage = Stage::Running;
                for r in std::mem::take(&mut self.recent) {
                    self.decoder.push(&r.odds);
                }
                self.decoder.push(&o.odds);
            }
            None => {
                self.recent.push(o);
                if self.recent.len() > 3 {
                    self.recent.remove(0);
                }
            }
            Some(s) if o.t > s + 1000.0 * self.seconds as f64 => self.stage = Stage::Done,
            Some(_) => self.decoder.push(&o.odds),
        }
    }

    pub fn read(&self) -> (Vec<String>, String) {
        self.decoder.read()
    }

    fn score(&self, ms: f64) -> Score {
        let (read, part) = self.read();
        score(&self.asked, &read, &part, ms)
    }

    pub fn view(&self) -> View {
        let (read, part) = self.read();
        let all = 1000.0 * self.seconds as f64;
        let gone = match self.stage {
            Stage::Done => all,
            _ => self.start.map_or(0.0, |s| (self.now - s).clamp(0.0, all)),
        };
        View {
            stage: self.stage,
            seconds_left: ((all - gone) / 1000.0).ceil() as u32,
            marks: align(&self.asked, &read).marks,
            part,
            score: if gone > 0.0 { self.score(gone) } else { Score::default() },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_string).collect()
    }

    #[test]
    fn list_is_clean() {
        assert!(words().len() > 190);
    }

    #[test]
    fn one_slip_stays_one_slip() {
        let asked = w("the cat will find some more water");
        assert_eq!(align(&asked, &w("the cat will")), Aligned { marks: vec![Mark::Right; 3], at: vec![0, 1, 2], extra: vec![] });
        assert_eq!(align(&asked, &w("the will find some")).marks, [Mark::Right, Mark::Skipped, Mark::Right, Mark::Right, Mark::Right]);
        let a = align(&asked, &w("the cat an will find"));
        assert_eq!((a.marks, a.extra), (vec![Mark::Right; 4], vec![2]));
        assert_eq!(align(&asked, &w("the car will")).marks[1], Mark::Wrong("car".into()));
        assert_eq!(align(&asked, &[]), Aligned::default());
    }

    #[test]
    fn letter_counts() {
        assert_eq!(letters("hold", "old"), [3, 0, 0, 1]);
        assert_eq!(letters("see", "we"), [1, 1, 0, 1]);
        assert_eq!(letters("to", "too"), [2, 0, 1, 0]);
    }

    #[test]
    fn scoring() {
        // "the cat " + "wi" = 10 letters in 6 s = 20 words a minute
        let s = score(&w("the cat will find"), &w("the cat"), "wi", 6000.0);
        assert!((s.wpm - 20.0).abs() < 1e-9 && s.right == 2 && s.wrong == 0);
        // an unfinished word that does not fit earns nothing and costs nothing
        let s = score(&w("the cat will find"), &w("the car"), "xx", 6000.0);
        assert!((s.wpm - 8.0).abs() < 1e-9 && s.right == 1 && s.wrong == 1);
        assert_eq!(s.accuracy(), 0.5);
    }

    fn ready(seconds: u32) -> Game {
        let w = 8usize;
        let floats = (5 * 80 * w + w) + 3 * (2 * w + 5 * w * w + w) + 2 * w * w + w + 29 * w + 29;
        let mut net: Vec<u8> = [80u32, 8, 29, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        net.resize(16 + 4 * floats, 0);
        let mut g = Game::new(Net::load(&net).unwrap(), seconds, 7);
        g.stage = Stage::Ready;
        g
    }

    /// The net being sure of each letter in turn, a blank after each: one letter every 133 ms
    fn type_out(g: &mut Game, mut t: f64, text: &str) -> f64 {
        for c in text.bytes() {
            for class in [if c == b' ' { 27 } else { (c - b'a') as usize + 1 }, 0] {
                let mut odds = [-12.0; 29];
                odds[class] = 0.0;
                g.output(Output { t, odds });
                g.frame(t, None, false);
                t += 1000.0 / 15.0;
            }
        }
        t
    }

    #[test]
    fn a_round_typed_right() {
        let mut g = ready(15);
        let text = g.asked[..60].join(" ");
        type_out(&mut g, 5000.0, &text);
        let v = g.view();
        assert_eq!((g.stage, g.start, v.seconds_left, v.score.wrong), (Stage::Done, Some(5000.0), 0, 0));
        // 7.5 letters a second = 90 words a minute; the word cut off by the clock counts by its letters
        assert!((v.score.wpm - 90.0).abs() < 2.0, "{}", v.score.wpm);
        assert!(v.score.right > 10);
        let s = g.summary();
        assert_eq!((s.score.clone(), s.seconds.len(), &s.letters[1..], s.misses.len()), (v.score, 15, &[0, 0, 0][..], 0));
        assert!((s.raw - s.score.wpm).abs() < 0.5 && s.consistency > 0.9, "{s:?}");
    }

    #[test]
    fn a_twitch_does_not_start_the_clock() {
        let mut g = ready(15);
        type_out(&mut g, 1000.0, "f");
        assert_eq!(g.stage, Stage::Running);
        g.frame(2700.0, None, false);
        assert_eq!((g.stage, g.start, g.read()), (Stage::Ready, None, (vec![], String::new())));
        type_out(&mut g, 4000.0, "th");
        assert_eq!((g.stage, g.start), (Stage::Running, Some(4000.0)));
    }
}
