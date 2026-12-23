# tap_detect
Fingertip tracks -> taps (`t_ms`, `finger` 0-9, `conf`, `strength` px). `conf` is a hand-set score, not a probability.

    tap_events(path, tracks=None, **params)       # tracks = (tips (T,10,2) px, t_ms[, seen (T,10)])
    detect_taps(tips, t_ms, seen=None, **params)  # thumbs=() turns thumbs off; use space_detect for spaces

**Method.** MediaPipe on 180-degree-rotated crops names fingers (unrotated crops often shift the right hand by one finger);
optical flow smooths; the skin edge (Lab a*) measures each tip. A tap is the end of a fast downward move, minus the
hand's shared motion; the strongest finger in a hand wins within 70 ms. Image left = the person's right hand.

## Measured (session 20261219025653 only)
| Set | hand labels | found within 100 ms | and right finger | extra taps |
|---|---|---|---|---|
| clips 3, 5, 7 (method and settings tuned on these) | 33 | 27 | 26 | 9 |
| clip 4 (labelled after settings were fixed) | 12 | 11 | 8 | 1 |

Non-thumb taps / letters, clips 0-7: 47/39, 31/44, 25/37, 41/40, 47/38, 44/45, 36/35, 19/39. Mean error 21%; total 290/317.
Totals hide errors: right index 86 taps for 58 letters, right ring 17 for 38, right pinky 10 for 19.

**Labels (frame numbers).** One pass by Claude from stills, knowing the text, so finger choices are biased towards it.
No second labeller. Likely good to 1-2 frames. Right ring/pinky, double taps and thumb-versus-index are doubtful;
14 unclear events were left out of the misses and extras, which flatters the scores.
- 3: RT106 RM142 RI151 LR172 LI177 RI192 RI217 LM229 RI235. 4: LM155 RT163 RI170 RM175 RI183 LI192 RT201 LM207 RR209 LM216 LM228 RT239
- 5: RR67 LM92 RR92 LM107 LI120 LM131 LR137 LI146 RI159 RT172 RM179
- 7: LR59 RT70 RI78 LM78 LP86 LI89 RT103 LI107 LM110 LP123 LR130 RR137 RI142

**Not verified.** The CLI never finished a full run (killed in the crash); its stages ran separately. No other session was
tried. Three MediaPipe passes per frame make it slow. Colour and pixel thresholds fit this shirt, cushion and 1080p.

## Papers (CER = character error rate, LM = language model)
- [Yang 2023](https://usenix.org/system/files/usenixsecurity23-yang-zhuolin.pdf): front phone, 60 fps, 16 users, ~500 words each, no labels. LM + spellcheck: 6.8% CER. Tracks alone: 22.5%, 26.3% (2 users).
- [Richardson 2020](https://research.facebook.com/file/456120199154190/Decoding-Surface-Touch-Typing-from-Hand-Tracking.pdf): glove mocap, 60 Hz, 20 users, one model each (~6,650 characters), prompt labels + CTC. LM: 2.38% error.
- [StegoType 2024](https://keithv.com/pub/stegotype/richardson_stegotype.pdf): headset, 30 Hz, 606 typists, touchpad labels, no LM: 7.0% CER on 11 new users.
- [TouchInsight 2024](https://arxiv.org/html/2410.05940v1): headset, 30 Hz, 376 training users, touchpad labels. 9 new users: 14.8% without LM, 8.5% with.
- [Fu & Xi 2023](https://arxiv.org/pdf/2309.00174v2): head camera, 30 fps, 130 min, real keyboard. 91% per class, held-out recordings; user count not found.
- [TypeNet 2022](https://mlanthology.org/wacv/2022/maman2022wacv-typenet/): front camera, flat surface; abstract only (PDF blocked). 93.5% known, 85.7% new users, with language correction.
