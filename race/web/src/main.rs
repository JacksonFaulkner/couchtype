//! The timed test's page: 15, 30 or 60 seconds of common words, typed on the couch.
mod board;
mod camera;
mod result;

use std::{cell::RefCell, rc::Rc};

use leptos::{ev, html, prelude::*};
use race_core::{game::{Game, Mark, Stage, View}, topview::{Pose, TopView}};
use result::Finished;
use wasm_bindgen_futures::spawn_local;

const LENGTHS: [u32; 3] = [15, 30, 60];
const LINE: usize = 46; // letters
const TIPS: [(usize, &str); 5] = [(4, "#e0c000"), (8, "#00a000"), (12, "#d000d0"), (16, "#0070ff"), (20, "#ff5000")];

type Shared = Rc<RefCell<Option<Game>>>;

fn storage() -> Option<web_sys::Storage> {
    window().local_storage().ok().flatten()
}

fn stored(key: &str) -> Option<f64> {
    storage()?.get_item(key).ok()??.parse().ok()
}

fn store(key: &str, value: f64) {
    if let Some(s) = storage() {
        let _ = s.set_item(key, &value.to_string());
    }
}

/// The round is over: compare with the best one, and let the app keep the hand points with what was asked and read.
fn finish(game: &Game) -> Finished {
    let summary = game.summary();
    let score = &summary.score;
    let key = format!("raceBest{}", game.seconds);
    let best = stored(&key).filter(|b| *b > 0.0);
    let record = !game.repeated && score.wpm > best.unwrap_or(0.0);
    if record {
        store(&key, score.wpm);
    }
    let day = format!("raceToday {}", String::from(js_sys::Date::new_0().to_date_string()));
    let today = stored(&day).unwrap_or(0.0) + game.seconds as f64;
    store(&day, today);
    let (read, part) = game.read();
    let start = game.start.unwrap_or(0.0);
    let asked = &game.asked[..(score.right + score.wrong + 1).min(game.asked.len())];
    let result = serde_json::json!({"asked": asked, "read": read, "part": part, "seconds": game.seconds, "start": start, "end": start + 1000.0 * game.seconds as f64,
        "wpm": score.wpm, "right": score.right, "wrong": score.wrong, "repeated": game.repeated});
    spawn_local(async move {
        if let Err(e) = camera::post("/race-save", Some(&result.to_string())).await {
            leptos::logging::warn!("round not saved: {}", camera::explain(&e));
        }
    });
    Finished { summary, length: game.seconds, best, record, repeated: game.repeated, today }
}

/// The prompt cut into lines: (place of the first word, words)
fn lines(asked: &[String]) -> Vec<(usize, Vec<String>)> {
    let mut out: Vec<(usize, Vec<String>)> = vec![];
    let mut long = LINE;
    for (i, w) in asked.iter().enumerate() {
        if long + w.len() + 1 > LINE {
            out.push((i, vec![]));
            long = 0;
        }
        long += w.len() + 1;
        out.last_mut().unwrap().1.push(w.clone());
    }
    out
}

fn word(i: usize, w: String, view: &View) -> AnyView {
    match view.marks.get(i) {
        Some(Mark::Right) => view! { <span class="w right">{w}</span> }.into_any(),
        Some(Mark::Wrong(got)) => view! { <span class="w wrong" title=format!("read as {got}")>{w}</span> }.into_any(),
        Some(Mark::Skipped) => view! { <span class="w skipped">{w}</span> }.into_any(),
        None if i == view.marks.len() => {
            let typed: Vec<char> = view.part.chars().collect();
            let asked: Vec<char> = w.chars().collect();
            let done = typed.iter().enumerate().map(|(k, c)| match asked.get(k) {
                Some(a) => view! { <span class=if a == c { "ok" } else { "no" }>{a.to_string()}</span> },
                None => view! { <span class="no">{c.to_string()}</span> },
            }).collect_view();
            let rest: String = asked.iter().skip(typed.len()).collect();
            view! { <span class="w now">{done}<span class="caret"></span>{rest}</span> }.into_any()
        }
        None => view! { <span class="w">{w}</span> }.into_any(),
    }
}

#[component]
fn App() -> impl IntoView {
    let game: Shared = Default::default();
    let game = StoredValue::new_local(game);
    let seconds = RwSignal::new(stored("raceSeconds").map(|s| s as u32).filter(|s| LENGTHS.contains(s)).unwrap_or(30));
    let view = RwSignal::new(None::<View>);
    let prompt = RwSignal::new(vec![]);
    let finished = RwSignal::new(None::<Finished>);
    let problem = RwSignal::new(Some("Turning the camera on...".to_string()));
    let hands = RwSignal::new(None::<Vec<(f64, f64, &'static str)>>);
    let pose = RwSignal::new(None::<Pose>);
    let video = NodeRef::<html::Video>::new();

    let restart = move |length: u32| {
        seconds.set(length);
        store("raceSeconds", length as f64);
        if let Some(g) = game.get_value().borrow_mut().as_mut() {
            g.restart(length);
            prompt.set(lines(&g.asked));
            finished.set(None);
            view.set(Some(g.view()));
        }
    };

    let repeat = move || {
        if let Some(g) = game.get_value().borrow_mut().as_mut() {
            g.repeat();
            finished.set(None);
            view.set(Some(g.view()));
        }
    };

    let step = move |seen: camera::Seen, w: f64, h: f64, pinches: &mut Option<u32>, above: &mut TopView| {
        pose.set(above.push(seen.t, seen.xy.as_ref().filter(|_| !seen.lifted)));
        hands.set(seen.xy.as_ref().map(|xy| xy.iter().flat_map(|p| TIPS.map(|(j, c)| (p[j][0] / w * 640.0, p[j][1] / h * 360.0, c))).collect()));
        if pinches.replace(seen.pinch).is_some_and(|p| p != seen.pinch) {
            return restart(seconds.get_untracked());
        }
        let shared = game.get_value();
        let mut g = shared.borrow_mut();
        let Some(g) = g.as_mut().filter(|g| g.stage != Stage::Done) else { return };
        g.frame(seen.t, seen.xy.as_ref(), seen.lifted);
        g.heard.drain(..).for_each(|letter| above.press(letter, seen.t));
        let now = g.view();
        if now.stage == Stage::Done {
            finished.set(Some(finish(g)));
        }
        if view.with_untracked(|v| v.as_ref() != Some(&now)) {
            view.set(Some(now));
        }
    };

    let start = move |video: web_sys::HtmlVideoElement| async move {
        let stream = camera::open(&video).await.map_err(|e| format!("No camera: {}", camera::explain(&e)))?;
        let net = camera::post("/race-on", None).await.map_err(|e| format!("The app does not answer ({}). Run make restart, then reload", camera::explain(&e)))?;
        let net = race_core::net::Net::load(&net)?;
        *game.get_value().borrow_mut() = Some(Game::new(net, seconds.get_untracked(), js_sys::Date::now() as u64));
        restart(seconds.get_untracked());
        problem.set(None);
        let (mut pinches, mut above) = (None, TopView::default());
        camera::run(&stream, move |r| match r {
            Ok((Some(seen), w, h)) => {
                if problem.with_untracked(Option::is_some) {
                    problem.set(None);
                }
                step(seen, w, h, &mut pinches, &mut above);
            }
            Ok((None, ..)) => problem.set(Some("Another page of the app took over. Reload this one to go on".into())),
            Err(e) => problem.set(Some(format!("The app does not answer: {}", camera::explain(&e)))),
        }).await.map_err(|e| format!("The camera stopped: {}. This page needs Chrome", camera::explain(&e)))?;
        Err::<(), String>("The camera stopped. Reload to go on".into())
    };
    Effect::new(move |_| {
        if let Some(v) = video.get() {
            spawn_local(async move {
                if let Err(e) = start(v).await {
                    problem.set(Some(e));
                }
            });
        }
    });

    let keys = window_event_listener(ev::keydown, move |e| {
        if e.meta_key() || e.ctrl_key() || e.alt_key() || e.repeat() {
            return;
        }
        match e.key().as_str() {
            "Tab" | "Enter" => restart(seconds.get_untracked()),
            "r" => repeat(),
            "1" => restart(LENGTHS[0]),
            "2" => restart(LENGTHS[1]),
            "3" => restart(LENGTHS[2]),
            _ => return,
        }
        e.prevent_default();
    });
    on_cleanup(move || keys.remove());

    let stage = Memo::new(move |_| view.with(|v| v.as_ref().map(|v| v.stage)));
    let status = move || problem.get().unwrap_or_else(|| {
        match (stage.get(), hands.with(Option::is_some)) {
            (Some(Stage::Done), _) => "Pinch both middle fingers to go again",
            (_, false) => "Cannot see both hands",
            (Some(Stage::Rest), _) => "Rest your hands on the cushion...",
            (Some(Stage::Ready), _) => "Type. The clock starts with your first letter",
            _ => "",
        }.to_string()
    });
    let words = move || view.with(|v| {
        let v = v.as_ref()?;
        Some(prompt.with(|all: &Vec<(usize, Vec<String>)>| {
            let at = all.iter().rposition(|(first, _)| *first <= v.marks.len()).unwrap_or(0);
            all.iter().skip(at.saturating_sub(1)).take(3)
                .map(|(first, line)| view! { <div class="line">{line.iter().enumerate().map(|(k, w)| word(first + k, w.clone(), v)).collect_view()}</div> }).collect_view()
        }))
    });
    let clock = move || view.with(|v| v.as_ref().map_or(String::new(), |v| v.seconds_left.to_string()));
    let pace = move || view.with(|v| v.as_ref().filter(|v| v.stage == Stage::Running && v.score.right > 0).map_or(String::new(), |v| format!("{:.0} wpm", v.score.wpm)));

    view! {
        <div class="page">
            <header>
                <h1>"timed test"</h1>
                {LENGTHS.map(|s| view! { <button class:on=move || seconds.get() == s on:mousedown=move |e| { e.prevent_default(); restart(s) }>{format!("{s} s")}</button> }).collect_view()}
                <a href="/">"back to couch typing"</a>
            </header>
            <main>
                <div class="status" class:tucked=move || finished.with(Option::is_some)>{status}</div>
                {move || match finished.get() {
                    Some(f) => result::screen(f, move || restart(seconds.get_untracked()), repeat).into_any(),
                    None => view! { <div class="live"><span>{clock}</span><span>{pace}</span></div><div class="words">{words}</div> }.into_any(),
                }}
            </main>
            <footer>
                <div class="cam">
                    <video node_ref=video autoplay=true muted=true prop:muted=true playsinline=true></video>
                    <svg viewBox="0 0 640 360">{move || hands.get().map(|h| h.into_iter().map(|(x, y, c)| view! { <circle cx=x cy=y r="9" fill=c/> }).collect_view())}</svg>
                </div>
                {board::view(pose)}
                <div class="help">
                <span>"New words: both middle fingers on their thumbs, or "<kbd>"tab"</kbd>"   Same words: "<kbd>"r"</kbd></span>
                <span><kbd>"1"</kbd>" 15 s  "<kbd>"2"</kbd>" 30 s  "<kbd>"3"</kbd>" 60 s"</span>
                </div>
            </footer>
        </div>
    }
}

fn main() {
    console_error_panic_hook::set_once();
    leptos::mount::mount_to_body(App);
}
