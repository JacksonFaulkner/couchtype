# align

Places each key of a known text in time, and tests whether that text fits the finger motion better than wrong texts.

    python modules/align.py clip.mp4 [--text ...] [--tracks motion.npz] [--save-motion out.npz] [--decoys 500]
    vel, info = extract_motion(clip)                  # (T,10,2) px/frame, hand motion removed
    r = align_text(vel, text, t_ms, remap={"b": 6})   # key_ms, fingers, key_score, score
    null_test(vel, text, n=500)                       # p and z against three kinds of wrong text
    vel = tracks_to_motion(tips, knuckles)            # use better tracks instead

## Method (nothing is trained)
1. MediaPipe on every 5th frame, one hand at a time with the other painted out; implausible layouts are dropped.
   It only says where each finger is. Motion is dense optical flow (DIS) at the fingertip minus flow at the knuckles.
2. Evidence for finger f at frame t: its smoothed speed, and its ratio to the rest of the hand. Space = either thumb.
3. Viterbi places the keys in order, 2-60 frames apart, with a log-normal prior on the gaps.
4. Wrong texts have the same length and number of spaces: `words` (the recorder's own generator),
   `order` (same words, new order), `letters` (same letters shuffled, so letter frequency is identical).

## Result: the true text wins. Clips with p < 0.05 (1000 wrong texts per clip and kind)
| sessions | clips | words | order | letters | mean z (words) |
|---|---|---|---|---|---|
| far, `025653` + `030722` (method settled here) | 23 | 21 | 20 | 21 | 4.2 |
| close-up, `031934` (held out) | 9 | 9 | 8 | 8 | 5.7 |
| close-up, `033037` (held out) | 5 | 5 | 5 | 5 | 6.1 |

- Held-out clips were run once with the file unchanged (checksum compared). True text ranked 1st of 1001 in 11 of 14 (`words`).
- Controls (200 wrong texts): hands swapped 1 of 37 clips, another clip's motion 1 of 37. Chance is about 2.
- Weak clips: `025653/0001`, `025653/0007` (the fastest there), and `031934/0003`, which passes `words` only. Cause not checked.
- Motion source matters: frame-to-frame MediaPipe positions instead of flow gave mean z 1.1 and 2 of 8 clips
  on `025653`, against 3.0 and 6 of 8 with flow. A null result from raw landmarks is not "no signal".
- A trained finger classifier (leave one clip out) was no better than the fixed formula on those 8 clips.

## Limits
- This ranks known texts. It does not read unknown text, and fingers alone cannot tell R from T.
- `key_ms` is the centre of a movement, not a contact time, and has no ground truth. Of the spaces `space_detect` found
  blind, 49-76% per session have an aligned space within 200 ms (27-44% with wrong texts). Expect many keys to be off.
- One person, one evening. Assumes an unmirrored view with both hands visible. Typos are not modelled.
- `remap` is there but no remap was tested. Speed: 9-87 s per clip.
