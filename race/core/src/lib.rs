//! The timed typing test without its page: hand points in, words and a score out. No browser or OS calls in here.
pub mod anatomy;
pub mod decoder;
pub mod drawing;
pub mod features;
pub mod game;
pub mod net;
pub mod reader;
pub mod topview;

/// Left hand first: [hand][joint][x, y] in picture pixels.
pub type Hands = [[[f64; 2]; 21]; 2];
