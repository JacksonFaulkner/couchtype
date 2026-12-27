//! Used by race/check.py: runs saved clips through the Rust copy and prints what it got as JSON.
use race_core::{decoder::Decoder, features::Features, net::Net, Hands};
use serde_json::{json, Value};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data: Value = serde_json::from_slice(&std::fs::read(&args[2]).unwrap()).unwrap();
    let mut net = Net::load(&std::fs::read(&args[1]).unwrap()).unwrap();
    let list: Vec<String> = serde_json::from_value(data["list"].clone()).unwrap();
    let mut out = vec![];
    for clip in data["clips"].as_array().unwrap() {
        let mut features = vec![];
        if let Some(raw) = clip["raw_xy"].as_array() {
            let mut f = Features::default();
            for (t, xy) in clip["raw_t"].as_array().unwrap().iter().zip(raw) {
                let hands: Hands = serde_json::from_value(xy.clone()).unwrap();
                features.extend(f.push(t.as_f64().unwrap(), &hands).into_iter().map(|(_, x)| x.to_vec()));
            }
        }
        net.reset();
        let x: Vec<Vec<f32>> = serde_json::from_value(clip["x"].clone()).unwrap();
        let odds: Vec<_> = x.iter().filter_map(|x| net.push(x)).map(|(_, o)| o).collect();
        let reads: Vec<String> = data["stray"].as_array().unwrap().iter().map(|s| {
            let mut d = Decoder::new(&list, (s[0].as_f64().unwrap(), s[1].as_f64().unwrap()));
            odds.iter().for_each(|o| d.push(o));
            let (mut words, part) = d.read();
            words.push(part);
            words.join(" ").trim().to_string()
        }).collect();
        out.push(json!({"features": features, "odds": odds.iter().map(|o| o.to_vec()).collect::<Vec<_>>(), "reads": reads}));
    }
    println!("{}", json!(out));
}
