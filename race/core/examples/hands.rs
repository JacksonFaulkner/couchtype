//! Prints an SVG of typing hands: `cargo run -p race-core --example hands -- "" t v p > hands.svg`, one picture per argument, that letter pressed.
use race_core::{drawing, topview::*, Hands};
fn main() {
    let css = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../web/style.css")).unwrap();
    let seen: Hands = std::array::from_fn(|h| {
        let side = if h == 0 { 1.0 } else { -1.0 };
        let mut p = [[if h == 0 { 900.0 } else { 300.0 }, 400.0]; 21];
        for (f, j) in [5, 9, 13, 17].into_iter().enumerate() {
            p[j][0] += side * f as f64 * 33.3;
            p[j + 3] = [p[j][0], 480.0];
        }
        p
    });
    let shots: Vec<String> = std::env::args().skip(1).collect();
    let (left, top, w, tall) = VIEW;
    let down = shots.len().div_ceil(2) as f64;
    println!("<svg xmlns='http://www.w3.org/2000/svg' width='1600' height='{}' viewBox='0 0 {} {}'><style>{css}</style>", 800.0 * tall / w * down, 2.0 * w, tall * down);
    let cap = |class: &str, x: f64, y: f64, wide: f64| println!("<rect class='side' x='{0}' y='{1}' width='{2}' height='.88' rx='.13'/><rect class='{class}' x='{0}' y='{3}' width='{2}' height='.85' rx='.13'/>", x + 0.05, y + 0.1, wide - 0.1, y + 0.03);
    for (n, shot) in shots.iter().enumerate() {
        let mut v = TopView::default();
        v.push(0.0, Some(&seen));
        for l in shot.chars() { v.press(l, 33.0); }
        for i in 1..5 { v.push(33.0 * i as f64, Some(&seen)); }
        let pose = v.push(165.0, Some(&seen)).unwrap();
        println!("<svg x='{}' y='{}' width='{w}' height='{tall}' viewBox='{left} {top} {w} {tall}'><g class='board'><rect class='body' x='-2' y='-.45' width='14' height='8.5' rx='.5'/><rect class='trackpad' x='3' y='4.5' width='4.5' height='3' rx='.25'/>", w * (n % 2) as f64, tall * (n / 2) as f64);
        BLANK.iter().for_each(|&(x, y, wide)| cap("blank", x, y, wide));
        for c in ROWS.iter().flat_map(|r| r.0.chars()) { let [x, y] = key(c).unwrap(); cap("key", x - 0.5, y - 0.5, 1.0); println!("<text x='{x}' y='{}'>{c}</text>", y - 0.04); }
        cap("space", SPACE.0, SPACE.1, SPACE.2);
        for (h, hand) in pose.hands.iter().enumerate() {
            println!("<g class='hand'>");
            for l in drawing::hand(hand, h == 0) { println!("<path class='{}' d='{}'/>", l.class, l.path); }
            println!("</g>");
        }
        println!("</g></svg>");
    }
    println!("</svg>");
}
