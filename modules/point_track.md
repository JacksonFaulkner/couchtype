# point_track

Fingertip, middle-joint and knuckle tracks over a whole clip. CoTracker3 (offline) starts from up to 8 MediaPipe
frames per hand, drops starts that disagree, and merges the rest. Run command: top of `point_track.py`.
`track_clip(clip, landmarks=None, anchors=8)` -> dict: `t_ms`, `tips/pips/knuckles [T,10,2]`, `conf`, `spread`,
`hand [T,2,2]`, `finger` (tip minus hand), `solo` (minus the other fingers too), `kept`.

**Status: draft.** The module ran once, on clip 0007. Automatic finger names were not checked by eye. Work then stopped (overload).

## Measured (session 20261219025653, shared and busy machine)
- Module, 1 clip: median travel in 300 ms while still 0.2-3.0 px per finger, while typing 1.4-17 px (p90 3-68 px).
  Right middle is weakest (3.0 still, 11 typing). Travel is not per-tap size, and "still" may include real motion.
- Weak spot, same clip: only 2 of 8 starts agreed on the right hand. Right thumb and index differ by 8 px (median) from
  a hand-seeded run after removing a fixed offset, the other fingers by 0.9-3.5 px.
- Hand-seeded CoTracker3, 2 clips (0000, 0007): all 10 tips on the right finger in the 2 frames of 0007 viewed. 0000 not viewed.
- Chained Lucas-Kanade and DIS, 4 clips: less frame jitter than CoTracker3 (about 0.1 against 0.2 px, median second
  difference), but they slide off: by the end of 0007 several points sat on cushion or the wrong part of the finger.
- MediaPipe per frame (upright, video mode): second difference about 2-45 px on the same still frames.
- Speed: 257 frames 42 s, 692 frames 154 s with 20 GB GPU memory. Torch 2.3 was unusable on MPS, >=2.9 plus two patches works.

## Methods (accuracy from papers is on their data, not ours)
| Method | Sub-pixel | Skin, occlusion, drift | Online / Mac | Size, licence |
|---|---|---|---|---|
| CoTracker3 | not reported (finest threshold 1 px at 256x256) | joint tracking helps occluded points | online version exists; offline ran here | 25 M, 102 MB, CC-BY-NC |
| TAPNext++ | not reported | best re-detection in its own paper | per frame, 5 ms on H100; Mac untested | 2.5 GB, Apache 2.0 |
| AllTracker | not reported | gains from higher resolution | streams; 32 frames ran here, not scored | 16 M, 66 MB, MIT |
| Track-On2 | not reported | authors: jitter and drift on textureless areas | per frame, A100 only | 52 M, MIT, DINOv3 gated |
| BootsTAPIR | not reported | no joint tracking | online version; 32 frames ran here, not scored | 219 MB, Apache 2.0 |
| Lucas-Kanade / DIS | fine when textured | drifts, no occlusion handling | yes, CPU | OpenCV, Apache 2.0 |
| Phase-based | ~0.01 px at strong edges, 2000 fps lab camera | nothing on textureless areas, fails on large motion | CPU possible | check code and patents |

## Plan
1. CoTracker3 for identity and long range, then a short Lucas-Kanade fit on the nail/outline against a reference patch, not chained.
2. Cushion dent: the weave has the texture skin lacks, so track small cushion patches just below each tip, minus far-cushion motion.
   No paper found tests this on a cushion. Webcam denoising smears the weave near moving fingers, which could fake a dent.
3. Skip motion magnification: it is for tiny, smooth motion, and typing moves many pixels.
