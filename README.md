# couchtype

A typing test with no keyboard. A webcam watches your hands, you tap your fingers on a couch cushion as if a keyboard were there, and the words show up on screen.

![A 15-second round at 99 words per minute, every word right](docs/99wpm.gif)

*My best round so far: 99 wpm with every word right, recorded off the screen. [Sharper video](docs/99wpm.mp4).*

![A 15-second round at 97 words per minute](docs/demo.gif)

*Another real 15-second round, at 97 wpm, replayed at its original speed. The app saves hand points instead of video, so the dark panel shows those where the camera picture would be. The hands on the keyboard are drawn from the same points.*

My best 15-second round is 99 wpm. A typical one is slower: over my first 45, the median was 78 wpm with 88% of words right (ones that were abandoned or failed outright are left out). On a real keyboard my best is 133.

## How it works

1. **Hand tracker.** An off-the-shelf model finds 21 points on each hand in every camera frame.
2. **Letter net.** A small convolutional net reads how the points move and gives the odds of each letter and of a space, 15 times a second. It is trained with CTC on my own recordings: hands on a cushion, typing known sentences.
3. **Decoder.** A beam search turns the odds into words from a list of 200 common ones. Letters that fit no word stay as they are and count as a miss, so sloppy typing does not pass.

The timed test runs in Rust, compiled to WebAssembly: net, decoder, scoring, page and the drawn bird's-eye hands. The hand tracker is still a local Python process that the page sends its camera frames to. Training is in Python too.

## What does not work yet

- **Other people.** The net has only ever learned from my typing. The first other person to try it, a good touch typist, got almost nothing right. Tests on my own altered recordings suggest that about 20 practice sentences each would help a lot, but not enough by themselves.
- **Any word at all.** The timed test uses 200 words. Free typing works, with clearly more mistakes.
- **Phones.** A smaller tracker and training on phone clips look promising. The game does not run there yet.

## Privacy

The typing test and the rest of the app run on your own computer, and camera frames never leave it. Rounds you play are saved locally as hand points, not video. Practice and recording modes can also save video, also locally.

The one exception is `make phone`, a tool for recording training clips: it sends them from the phone to the computer through an ngrok tunnel.

## Run it

You need a Mac, Chrome, [uv](https://docs.astral.sh/uv/), [rustup](https://rustup.rs) with the `wasm32-unknown-unknown` target, and [trunk](https://trunkrs.dev).

The trained weights are **not in this repo**, because the files also contain the recordings they were trained on. Without `live/model.pt` the app does not start.

```sh
make race      # build the timed test
make hands     # build the drawn hands for the sticky board
make restart   # start the app
```

Then open http://localhost:8766/race. Sit so the camera sees both hands, rest them for a second, and type.

| Command | What it does |
|---|---|
| `make race-check` | Tests, and compares the Rust reader with the Python one |
| `make mac` | Builds the helper for "whole Mac" mode |
| `make mac-check` | Tests that helper in TextEdit |
| `make stop`, `make log` | Stops the app, shows its log |

## Beyond the typing test

http://localhost:8766 has the rest: free typing, and an air mouse in which touching a finger to your thumb moves the pointer, clicks, scrolls or sends a shortcut. "Whole Mac" mode types into whatever text field has the focus. It refuses password fields and terminals, and never presses Enter. It is new, and so far only tested in TextEdit.

## Layout

| Folder | Contents |
|---|---|
| `race/core` | Net, decoder, scoring and hand drawing in Rust, no browser code |
| `race/hands` | The drawn hands for the other pages, as a small WebAssembly file |
| `race/web` | The page, in Leptos |
| `race/mac` | Types into other Mac apps |
| `race/train` | Training on phone clips |
| `live` | Tracker, free typing, air mouse and training, in Python |
| `phone`, `speed` | Phone clip recorder and tracker speed test |

[FINDINGS.md](FINDINGS.md) lists what was measured, including what failed.
