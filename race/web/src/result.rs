//! The end screen, laid out like Monkeytype's.
use leptos::prelude::*;
use race_core::game::Summary;

#[derive(Clone, PartialEq)]
pub struct Finished {
    pub summary: Summary,
    pub length: u32,
    pub best: Option<f64>, // before this round
    pub record: bool,
    pub repeated: bool,
    pub today: f64, // seconds
}

const W: f64 = 1200.0;
const H: f64 = 330.0;
const LEFT: f64 = 74.0;
const RIGHT: f64 = W - 60.0;
const TOP: f64 = 16.0;
const BOTTOM: f64 = H - 36.0;

/// A curve through all points that never swings past them (monotone cubic)
fn curve(p: &[(f64, f64)]) -> String {
    let Some(first) = p.first() else { return String::new() };
    let slope: Vec<f64> = p.windows(2).map(|w| (w[1].1 - w[0].1) / (w[1].0 - w[0].0)).collect();
    let lean = |i: usize| match (i.checked_sub(1).map(|k| slope[k]), slope.get(i)) {
        (Some(a), Some(&b)) if a * b > 0.0 => 2.0 * a * b / (a + b),
        (None, Some(&b)) => b,
        (Some(a), None) => a,
        _ => 0.0,
    };
    let mut d = format!("M{:.1} {:.1}", first.0, first.1);
    for (i, w) in p.windows(2).enumerate() {
        let third = (w[1].0 - w[0].0) / 3.0;
        d += &format!("C{:.1} {:.1} {:.1} {:.1} {:.1} {:.1}", w[0].0 + third, w[0].1 + third * lean(i), w[1].0 - third, w[1].1 - third * lean(i + 1), w[1].0, w[1].1);
    }
    d
}

fn graph(f: &Finished) -> impl IntoView {
    let s = &f.summary.seconds;
    let n = s.len();
    let most = s.iter().flat_map(|s| [s.wpm, s.raw, s.burst]).chain(f.best).fold(20.0, f64::max);
    let gap = [10.0, 20.0, 40.0, 50.0, 100.0].into_iter().find(|g| most / g <= 4.5).unwrap_or(200.0);
    let top = most * 1.05;
    let errors = s.iter().map(|s| s.errors).max().unwrap_or(0).max(2) as f64;
    let x = move |k: usize| LEFT + (RIGHT - LEFT) * k as f64 / (n.max(2) - 1) as f64;
    let y = move |v: f64| BOTTOM - (BOTTOM - TOP) * v / top;
    let ey = move |v: f64| BOTTOM - (BOTTOM - TOP) * 0.9 * v / errors;
    let line = |get: fn(&race_core::game::Second) -> f64| -> Vec<(f64, f64)> { s.iter().enumerate().map(|(k, s)| (x(k), y(get(s)))).collect() };
    let (wpm, raw, burst) = (line(|s| s.wpm), line(|s| s.raw), line(|s| s.burst));
    let dots = |p: &[(f64, f64)], class: &'static str| p.iter().map(|&(x, y)| view! { <circle class=class cx=x cy=y r="4"/> }).collect_view();
    let every = if n > 30 { 5 } else { 1 };
    let columns = (0..n).filter(|k| (k + 1) % every == 0 || *k == 0).map(|k| view! {
        <line class="grid" x1=x(k) x2=x(k) y1=TOP y2=BOTTOM/><text x=x(k) y=BOTTOM + 25.0 text-anchor="middle">{k + 1}</text>
    }).collect_view();
    let rows = (0..).map(|i| i as f64 * gap).take_while(|v| *v <= top).map(|v| view! {
        <line class="grid" x1=LEFT x2=RIGHT y1=y(v) y2=y(v)/><text x=LEFT - 12.0 y=y(v) + 5.0 text-anchor="end">{v}</text>
    }).collect_view();
    let step = (errors / 2.0).ceil() as usize;
    let counts = (0..=errors as usize).step_by(step).map(|v| view! { <text x=RIGHT + 14.0 y=ey(v as f64) + 5.0>{v}</text> }).collect_view();
    let misses = s.iter().enumerate().filter(|(_, s)| s.errors > 0).map(|(k, s)| {
        let (x, y) = (x(k), ey(s.errors as f64));
        view! { <path class="miss" d=format!("M{} {}l10 10m0 -10l-10 10", x - 5.0, y - 5.0)/> }
    }).collect_view();
    let best = f.best.map(|b| view! {
        <line class="best" x1=LEFT x2=RIGHT y1=y(b) y2=y(b)/>
        <rect class="tag" x=(LEFT + RIGHT) / 2.0 - 48.0 y=y(b) - 13.0 width="96" height="26" rx="4"/>
        <text class="tagged" x=(LEFT + RIGHT) / 2.0 y=y(b) + 5.0 text-anchor="middle">{format!("best {b:.0}")}</text>
    });
    let wide = (RIGHT - LEFT) / (n.max(2) - 1) as f64;
    let hits = s.iter().enumerate().map(|(k, s)| view! {
        <rect class="hit" x=x(k) - wide / 2.0 y=TOP width=wide height=BOTTOM - TOP>
            <title>{format!("second {}\nwpm {:.0}\nraw {:.0}\npace here {:.0}\nwrong words {}", k + 1, s.wpm, s.raw, s.burst, s.errors)}</title>
        </rect>
    }).collect_view();
    view! {
        <svg class="graph" viewBox=format!("0 0 {W} {H}")>
            {columns}{rows}{counts}
            <text transform=format!("translate(18 {}) rotate(-90)", (TOP + BOTTOM) / 2.0) text-anchor="middle">"words per minute"</text>
            <text transform=format!("translate({} {}) rotate(90)", W - 14.0, (TOP + BOTTOM) / 2.0) text-anchor="middle">"wrong words"</text>
            <path class="burst" d=curve(&burst)/>{dots(&burst, "bdot")}
            <path class="raw" d=curve(&raw)/>
            <path class="wpm" d=curve(&wpm)/>{dots(&wpm, "dot")}
            {best}{misses}{hits}
        </svg>
    }
}

fn clock(seconds: f64) -> String {
    let s = seconds as u32;
    format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

pub fn screen(f: Finished, again: impl Fn() + Copy + 'static, repeat: impl Fn() + Copy + 'static) -> impl IntoView {
    let s = &f.summary;
    let note = match f.best {
        _ if f.repeated => "same words: no record".to_string(),
        Some(b) if f.record => format!("new best, +{:.1}", s.score.wpm - b),
        None if f.record => "first score".into(),
        _ => String::new(),
    };
    let fact = |label: &'static str, value: String, note: String| view! {
        <div><div class="label">{label}</div><div class="value">{value}</div><div class="note">{note}</div></div>
    };
    let misses = s.misses.iter().map(|(w, got)| {
        let got = if got.is_empty() { "nothing".to_string() } else { got.clone() };
        view! { <span><b>{w.clone()}</b>" → "<i>{got}</i></span> }
    }).collect_view();
    view! {
        <div class="result">
            <div class="hero">
                <div class="label">"wpm"</div><div class="value">{format!("{:.0}", s.score.wpm)}</div>
                <div class="label">"acc"</div><div class="value">{format!("{:.0}%", 100.0 * s.score.accuracy())}</div>
                <div class="note">{note}</div>
            </div>
            {graph(&f)}
            <div class="facts">
                <div><div class="label">"test type"</div><div class="value two">{format!("time {}", f.length)}<br/>"english"</div></div>
                {fact("raw", format!("{:.0}", s.raw), String::new())}
                {fact("words", format!("{}/{}", s.score.right, s.score.wrong), "right / wrong".into())}
                {fact("characters", s.letters.map(|n| n.to_string()).join("/"), "right / wrong / extra / missed".into())}
                {fact("consistency", format!("{:.0}%", 100.0 * s.consistency), String::new())}
                {fact("time", format!("{}s", f.length), format!("{} today", clock(f.today)))}
            </div>
            <div class="misses">{misses}</div>
            <div class="next">
                <button class="on" on:mousedown=move |e| { e.prevent_default(); again() }>"next test"</button>
                <button on:mousedown=move |e| { e.prevent_default(); repeat() }>"same words again"</button>
                <span class="label">"or pinch both middle fingers for the next test"</span>
            </div>
        </div>
    }
}
