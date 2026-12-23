# space_detect
Finds thumb taps (= space) from the outline of the thumbs. No pose tracker, no model download.
This person uses the **right** thumb, on the **left** of the image (not mirrored). `thumb="auto"` is unreliable.

## Method
`locate` (skin mask, gap between thumbs) -> `thumb_edges` (top and bottom edge per frame) -> `dip_signal` (dips under
1 s, both edges) -> `candidates` (dip size + tip reaching the clip's usual contact level). `conf` is hand-set, not calibrated.
`blind` = conf >= 0.5. `assisted` = N best; its extra picks are mostly noise. Pass `window_ms=(onset_ms, last_move_ms)`.

## Results (blind, 7 spaces expected per clip; typing mistakes are possible)
"Order test": percentile of the true word order among shuffled orders, 0.5 = chance, lower is better.
| clips | code | found | order test |
|---|---|---|---|
| 025653, 8 far, thresholds set here | original | 43/56 | 0.24, p = 0.004 |
| 030722, 15 far, **held out** | original, frozen | 88/105 | 0.21, p = 0.00003 |
| 031934, 9 close, **held out** | original, frozen | 27/63 | 0.51, chance: **failed** |
| 031934 clips 4-8, after fix | fixed on clips 0-3 | 22/35 | 0.43 (4 clips), chance |

"Found" counts detections, right or wrong. In far clip 0, 5 of 6 were hands settling, not taps.
By-eye check, clear presses only: frozen far 26/34 found, 5 extra (6 clips). After the fix, close clips 5 and 8: 8/13, 0 extra.

## Change at 22:39 (thresholds unchanged)
- `locate` moves its search area up when hands cross the 45% line. Before, close-up thumbs were cropped out.
- Dips are dropped if the thumb edge touches the top of the crop within 0.5 s (hand still being placed).
- Still broken: close clip 4 finds the wrong gap (x 1018, others 895-931) and returns 0 taps.

## Why presses are missed
Most misses I could see are NOT low motion. In close clips 5 and 8 the tip drops 50+ units, but the thumb then stays down
or starts low, so a "dip that comes back" never forms. In far clip 0 the settling movements corrupt the contact level.
Some spaces are invisible to me as well: 34 clear presses seen where 42 were expected in those 6 far clips.

## Next ideas, in order (none built)
1. Score the downward movement (onset), not the full dip. Pilot on saved traces, 9 clips, 54 presses: 50 found with 16 extra,
   against 43 with 4 extra now. Same clips used to look and to score, so this needs fresh clips.
2. Pass all weak candidates with scores to the decoder; allow missed and extra spaces; add a word-duration prior there only.
3. Small network on thumb crops, trained on space counts or on labelled presses. Needs more clips.
Keep the order test for evaluation only. Once durations help choose spaces, it is circular; use hand-labelled held-out clips.
