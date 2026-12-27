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

```mermaid
flowchart LR
    cam["Webcam<br/>in Chrome"] -- "frames, local<br/>WebSocket" --> track

    subgraph py["Local Python process"]
        track["Hand tracker<br/>21 points per hand"]
        live["Letter net,<br/>20,000 words,<br/>second reading"]
        pinch["Pinch reader"]
        track --> live
        track --> pinch
    end

    subgraph wasm["Timed test: Rust in the page (WebAssembly)"]
        feat["Features<br/>30 a second"] --> net["Letter net<br/>15 a second"] --> beam["Beam search<br/>200 words"] --> score["Score and<br/>drawn hands"]
    end

    track -- "hand points" --> feat
    live --> text["Free typing,<br/>other Mac apps"]
    pinch --> mouse["Air mouse"]
```

Both letter nets use the same weights, trained with CTC in Python on my recordings.

The timed test runs in Rust, compiled to WebAssembly: net, decoder, scoring, page and the drawn bird's-eye hands. The hand tracker is a local Python process that the page sends its camera frames to. Free typing and the air mouse run in that process as well.

## Technical highlights

- **A streaming net that loses nothing by streaming.** The letter net has 711,000 weights and looks only two camera frames (67 ms) ahead. It takes one frame at a time, and its answers equal those of a pass over the whole clip.
- **Inference in Rust without an ML library.** Features, convolutions and beam search are written by hand in `race/core`; its only dependency is `libm`. On 36 held-out practice clips it reads the same text as the Python version every time, with letter odds within 0.000001. `make race-check` repeats that comparison on your own practice clips.
- **Real time on a laptop.** The tracker takes about 10 ms a frame on an M4 Pro, using a half-precision copy of the model on the Neural Engine.
- **A decoder that does not flatter.** With the first settings, 137 of 155 words outside the list were read as a word on it, so sloppy typing scored well. Making stray letters cheaper brought that to 49, and cost 2 of 118 correctly read words.
- **A second reading of finished lines.** Two bidirectional nets reread each line of free typing once its end is known. On 12 sentences no net had seen, wrong letters fell from 131 to 93 of 436.
- **A smaller tracker for phones, not in the app yet.** Taught by a slow 10-view version of the tracker and 12 times lighter than the one in use, it cut wrong letters from 47% to 27% on 9 low-angle phone clips it had never seen.
- **Careful typing into other apps.** The Mac helper deletes only letters it typed itself: it reads the text at the caret first, and leaves it alone if anything differs.

These are small tests on one person's hands. [FINDINGS.md](FINDINGS.md) has the details, including what failed.

## What does not work yet

- **Other people.** The net has only ever learned from my typing. The first other person to try it, a good touch typist, got almost nothing right. Tests on my own altered recordings suggest that about 20 practice sentences each would help a lot, but not enough by themselves.
- **Any word at all.** The timed test uses 200 words. Free typing works, with clearly more mistakes.
- **Phones.** A smaller tracker and training on phone clips look promising. The game does not run there yet.

## Privacy

The typing test and the rest of the app run on your own computer, and camera frames never leave it. Rounds you play are saved locally as hand points, not video. Practice and recording modes can also save video, also locally.

The one exception is `make phone`, a tool for recording training clips: it sends them from the phone to the computer through an ngrok tunnel.

## Run it

You need a Mac, Chrome, [uv](https://docs.astral.sh/uv/), [rustup](https://rustup.rs) with the `wasm32-unknown-unknown` target, and [trunk](https://trunkrs.dev).

```sh
make weights   # download the trained weights (22 MB)
make race      # build the timed test
make hands     # build the drawn hands for the sticky board
make run       # start the app; ctrl+C stops it
```

The first start takes a few minutes: it downloads the Python packages and the hand tracker (63 MB). When it says `Open http://localhost:8766`, open http://localhost:8766/race. Sit so the camera sees both hands, rest them for a second, and type.

**Expect it to read your hands badly.** The weights know only mine; see [What does not work yet](#what-does-not-work-yet). To adapt them, type about 20 sentences under "practice" on http://localhost:8766 and press Enter to learn from them. That lasts until the app restarts.

The weights are a [release](https://github.com/JacksonFaulkner/couchtype/releases/tag/weights-v1), not part of the repo. They hold no recordings: `live/export_weights.py` copies only the numbers of the nets and checks the result. `make weights` compares the download with the checksum in this repo.

| Command | What it does |
|---|---|
| `make race-check` | Tests, and compares the Rust reader with the Python one |
| `make mac` | Builds the helper for "whole Mac" mode |
| `make mac-check` | Tests that helper in TextEdit |
| `make restart`, `make stop`, `make log` | Starts the app in the background, stops it, shows its log |
| `make weights-export` | Packs your own trained weights without the recordings |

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
