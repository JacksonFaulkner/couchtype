//! The hands from above for live/index.html: hand points in, SVG text out. No wasm-bindgen, so that plain cargo builds it (make hands).
//! The page writes 84 numbers (hand, joint, x y) at input(), calls frame(), and reads the text at output(), length bytes long.
use race_core::{drawing, topview::{key, TopView, BLANK, LAPTOP, ROWS, SPACE, TRACKPAD}, Hands};
use std::{cell::RefCell, fmt::Write};

#[derive(Default)]
struct State {
    view: TopView,
    hands: Hands,
    out: String,
}

thread_local!(static STATE: RefCell<State> = RefCell::default());

fn with<T>(f: impl FnOnce(&mut State) -> T) -> T {
    STATE.with(|s| f(&mut s.borrow_mut()))
}

#[no_mangle]
pub extern "C" fn input() -> *mut f64 {
    with(|s| s.hands.as_mut_ptr().cast())
}

#[no_mangle]
pub extern "C" fn output() -> *const u8 {
    with(|s| s.out.as_ptr())
}

/// A letter was read just now
#[no_mangle]
pub extern "C" fn press(letter: u32, t: f64) {
    if let Some(c) = char::from_u32(letter).filter(|c| key(*c).is_some()) {
        with(|s| s.view.press(c, t));
    }
}

/// Fingers of the right hand on the trackpad (0: above it); below 0: it is at the keys
#[no_mangle]
pub extern "C" fn point(fingers: i32) {
    with(|s| s.view.point(usize::try_from(fingers).ok()));
}

fn rect(out: &mut String, class: &str, (x, y, wide, tall): (f64, f64, f64, f64), round: f64, more: &str) {
    let _ = write!(out, r#"<rect class="{class}" x="{x:.3}" y="{y:.3}" width="{wide:.3}" height="{tall:.3}" rx="{round}"{more}/>"#);
}

/// The part that never changes. Returns the length of the text.
#[no_mangle]
pub extern "C" fn keyboard() -> usize {
    with(|s| {
        let out = &mut s.out;
        out.clear();
        rect(out, "deep", (LAPTOP.0, LAPTOP.1 + 0.2, LAPTOP.2, LAPTOP.3), 0.5, "");
        rect(out, "body", LAPTOP, 0.5, "");
        rect(out, "trackpad", TRACKPAD, 0.25, "");
        let mut cap = |class, x: f64, y: f64, wide: f64| {
            rect(out, "side", (x + 0.05, y + 0.1, wide - 0.1, 0.88), 0.13, "");
            rect(out, class, (x + 0.05, y + 0.03, wide - 0.1, 0.85), 0.13, "");
        };
        BLANK.iter().for_each(|&(x, y, wide)| cap("blank", x, y, wide));
        cap("space", SPACE.0, SPACE.1, SPACE.2);
        let letters = || ROWS.iter().flat_map(|(row, _)| row.chars()).filter_map(|c| Some((c, key(c)?)));
        letters().for_each(|(_, [x, y])| cap("key", x - 0.5, y - 0.5, 1.0));
        for (c, [x, y]) in letters() {
            let _ = write!(out, r#"<text x="{x}" y="{:.2}">{c}</text>"#, y - 0.04);
        }
        out.len()
    })
}

/// Lit keys and both hands for one camera frame. Returns the length of the text.
#[no_mangle]
pub extern "C" fn frame(t: f64, seen: u32) -> usize {
    with(|s| {
        let State { view, hands, out } = s;
        out.clear();
        let Some(pose) = view.push(t, (seen != 0).then_some(&*hands)) else {
            out.push_str(r#"<text class="lost" x="5.25" y="5.7">cannot see</text><text class="lost" x="5.25" y="6.3">both hands</text>"#);
            return out.len();
        };
        for (c, much) in &pose.glow {
            if let Some([x, y]) = key(*c) {
                let wide = if *c == ' ' { SPACE.2 } else { 1.0 };
                rect(out, "glow", (x - wide / 2.0 + 0.05, y - 0.47, wide - 0.1, 0.85), 0.13, &format!(r#" opacity="{much:.2}""#));
            }
        }
        for [x, y] in &pose.touch {
            let _ = write!(out, r#"<circle class="glow" cx="{x:.3}" cy="{y:.3}" r=".62"/>"#);
        }
        for (h, hand) in pose.hands.iter().enumerate() {
            out.push_str(r#"<g class="hand">"#);
            for l in drawing::hand(hand, h == 0) {
                let _ = write!(out, r#"<path class="{}" d="{}"/>"#, l.class, l.path);
            }
            out.push_str("</g>");
        }
        out.len()
    })
}
