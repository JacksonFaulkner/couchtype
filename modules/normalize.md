# normalize: remove lighting jumps, keep finger motion

`normalized_frames(path, live=False)` yields `(t_ms, uint8 BGR)`. `LiveNormalizer()(bgr)` is the causal version.
`light_fields(path)` gives the gain maps and a per-frame weight; weight > 0 flags a light jump.
CLI: `uv run --no-project --python 3.12 --with opencv-python-headless python modules/normalize.py clip.mp4 [--live] [--out x.mp4]`

## What is in the footage (8 clips, session 20261219025653, one sitting)
| Nuisance | Measured | Handled |
|---|---|---|
| Sudden cool light on/off, 1-2 frames, strongest on the wall (probably a TV; not confirmed) | up to 23 grey levels on the cushion, 36 on the wall; strong in clips 0, 4, 5 | yes |
| Slow brightness/colour drift | 5-14 levels on the cushion in clips without big jumps | halved offline, not live |
| Lamp flicker / row banding | none seen (wall row banding about 0.03 levels on typical frames) | not needed |
| Encoder + sensor noise on cushion texture | 1.2-1.5 levels sd per frame | no, see below |
| Camera movement | sofa moves about 0.1 px sd; clip 0 right side up to 2 px, probably the body pushing the sofa | not needed |
| Cushion movement | 5-15 px range, 20-30 px in clip 0 | no, see below |

## Method
Light multiplies pixels by a smooth gain. The median log change per 60 px tile between neighbouring frames measures it and
ignores finger edges. Only frames where the typical tile changes are corrected. Live leaks the correction away over 8 s.
Offline also removes drift slower than about 1 s, read from still tiles.

## Results
- Largest one-frame cushion jump, left end, before -> offline / live: clip 0 17.1 -> 1.9 / 2.0, clip 4 22.7 -> 1.9 / 2.1, clip 5 5.9 -> 1.9 / 1.9.
- Cushion-left range: clip 0 34.7 -> 9.1 / 26.4, clip 4 27.8 -> 13.6 / 17.7. Quiet clips 2, 3: about 5.4 -> 3.3 / unchanged.
- Finger motion on real quiet frames: optical flow changes by a median of at most 0.013 px (natural motion 0.25-0.84 px per frame).
- Truth test (live): clips 2 and 3 relit with light measured in clips 0 and 4. On jump frames flow error fell from 0.13-0.30 px to
  0.02-0.05 px, and changed hand-area pixels went from 7.4% back to 5.9% (truth 5.9%) in clip 3 with clip 4's light.
  The relighting uses the same smooth-gain model, so this test is kind to the method.

## Limits
- Wall jumps that barely reach the cushion are missed (up to 17 levels left on the wall in clip 4).
- Slow-drift removal could hide real brightness change slower than 1 s under the hands. Use `live=True` if that matters.
- No cushion warp: subtracting slow cushion-end motion reduced slow hand wobble in some clips and increased it in others.
  Use hand-relative coordinates or a high-pass on the tracks.
- No denoiser built in. On clip 2 a Gaussian blur (sigma 1.2) halved cushion noise and kept 89% of hand-edge change.
- Thresholds were tuned on these same clips. The CLI boxes (`BOXES`) fit this camera position only.
