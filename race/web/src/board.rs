//! The keyboard with the player's hands from above, next to the camera picture.
use leptos::prelude::*;
use race_core::{drawing, topview::{key, Hand, Pose, BLANK, LAPTOP, ROWS, SPACE, TRACKPAD, VIEW}};

fn hand(h: &Hand, left: bool) -> impl IntoView {
    let layers = drawing::hand(h, left).into_iter().map(|l| view! { <path class=l.class d=l.path/> }).collect_view();
    view! { <g class="hand">{layers}</g> }
}

/// A key with its front edge showing below
fn cap(class: &'static str, x: f64, y: f64, wide: f64) -> impl IntoView {
    view! {
        <rect class="side" x=x + 0.05 y=y + 0.1 width=wide - 0.1 height=".88" rx=".13"/>
        <rect class=class x=x + 0.05 y=y + 0.03 width=wide - 0.1 height=".85" rx=".13"/>
    }
}

pub fn view(pose: RwSignal<Option<Pose>>) -> impl IntoView {
    let blanks = BLANK.iter().map(|&(x, y, wide)| cap("blank", x, y, wide)).collect_view();
    let caps = ROWS.iter().flat_map(|(row, _)| row.chars()).map(|c| {
        let [x, y] = key(c).unwrap();
        view! { {cap("key", x - 0.5, y - 0.5, 1.0)}<text x=x y=y - 0.04>{c.to_string()}</text> }
    }).collect_view();
    let glow = move || pose.with(|p| p.as_ref().map(|p| p.glow.iter().map(|(c, much)| {
        let [x, y] = key(*c).unwrap();
        let wide = if *c == ' ' { SPACE.2 } else { 1.0 };
        view! { <rect class="glow" x=x - wide / 2.0 + 0.05 y=y - 0.47 width=wide - 0.1 height=".85" rx=".13" opacity=*much/> }
    }).collect_view()));
    let (left, top, wide, tall) = VIEW;
    view! {
        <svg class="board" viewBox=format!("{left} {top} {wide} {tall}")>
            <rect class="deep" x=LAPTOP.0 y=LAPTOP.1 + 0.2 width=LAPTOP.2 height=LAPTOP.3 rx=".5"/>
            <rect class="body" x=LAPTOP.0 y=LAPTOP.1 width=LAPTOP.2 height=LAPTOP.3 rx=".5"/>
            <rect class="trackpad" x=TRACKPAD.0 y=TRACKPAD.1 width=TRACKPAD.2 height=TRACKPAD.3 rx=".25"/>
            {blanks}
            {caps}
            {cap("space", SPACE.0, SPACE.1, SPACE.2)}
            {glow}
            {move || pose.with(|p| match p {
                Some(p) => view! { {hand(&p.hands[0], true)}{hand(&p.hands[1], false)} }.into_any(),
                None => view! { <text class="lost" x="5" y="6">"hands not on the table"</text> }.into_any(),
            })}
        </svg>
    }
}
