# Findings, 2026-12-24

Pulled from two Claude sessions that were started in `../finlarp` but worked on this repo.
Scripts, raw results, watcher ideas and pre-change backups: `experiments/swarm_20261224/` (gitignored; paths inside the scripts still point at the old scratch folder).

## Direction
- Typing, pointer movement and leader pinches must work together as one system. Judge a change by a real end-to-end task, not by one metric in one mode.
- No shortcut decoder or language-model tweaks this early (word pairs, boosted names, bonuses). Improve the net, features, training and data.
- After a model or `live/*.py` change: restart the app (`sh live/run.sh`, :8766). `index.html` changes need only a reload.

## Sweep result (2026-12-24): the leads below did not hold up
8 variants x 3 seeds, six sittings held out together (5,283 letters). Mean letters wrong:

| Net | Plain | mix_vel |
|---|---|---|
| base (in the app) | 25.1% | 25.2% |
| c192 | 25.6% | 25.4% |
| c256 | not run | 25.7% |
| g192 | 25.6% | 25.2% |
| g256 | not run | 24.5% |

Seeds of one variant differ by up to 1.6 points, and g256 + mix_vel beats base on 3 of 6 sittings only: no clear winner, so the app keeps base.
Bigger nets and glued clips do not fix the letters. Next: labelled words typed alone. Files: `experiments/sweep_20261224/results.jsonl`.

## Leads: older, from before the sweep
Three typing agents were stopped before they reported. These numbers come from their result files. Letters wrong, on a sitting left out of training.

**1. GRU net (`g192`): the biggest drop, on the least data.**

| Net (seed 0) | 174606 (113 letters) | 165305 (764 letters) |
|---|---|---|
| base | 23.9% | 32.5% |
| c192 (causal conv, same size) | 27.4% | **26.8%** |
| c256 | 20.4% | not run |
| g128 | 21.2% | not run |
| g192 | **15.0%** | not run |

17 wrong against 27, one seed, one tiny sitting: promising, not proven. c192 won on one sitting and lost on the other.
g192 only looks 2 frames ahead, so it can run live, but `live/live_net.py` supports only the conv net and would need a GRU path.
Next: g192, c192, c256 and base on 165305, 114751 and 163344, two seeds each.

**2. Training on two clips glued together (`mix_vel`).** Pooled over 190525, 114751 and 165305 (8,418 letters), seed 0:

| Augmentation | Letters wrong |
|---|---|
| base | 28.9% |
| **mix_vel** (glue clips + recompute speed from positions) | **26.5%** |
| vel (recompute speed only) | 27.4% |
| geom_vel (rotate and scale hands) | 27.7% |
| drop_vel (tracker hiccups) | 27.7% |
| geom_vel_drop_mix | 27.6% |
| warp_vel (uneven speed) | 32.8%, clearly worse |
| all of them, with warp | 33.0%, clearly worse |

Caution: base moved about 1 point between seeds. On the two sittings run twice, base got 27.7% and 26.7%, mix_vel 25.3% (one seed).
Next: mix_vel with seeds 1 and 2.

**3. Fingertip-to-joint distances as extra features:** 21.9% against 22.6% (2 seeds). Under the 1-point noise bar; retest only with more seeds.

## In the working tree (uncommitted)
- **Typing model:** 4 sittings (60 sentences) folded into `model.pt` / `quick.pt`; old ones are `live/*.20261224174756.pt`. In-app tuning is lost at every restart until folded in.
- **Honest scoring:** `words/sentences_test.json` (49 sentences) is served 1 clip in 3 and never trained on.
- **Bad labels:** `fold_in.py` skips clips whose read is more than one word longer than the prompt (words retyped inside the clip).
- **Raw hand points:** practice clips now save `raw_t`, `raw_xy`, `raw_conf`, `raw_wh`. Needed for hand-rotation correction; about 30-40 sentences are wanted before trying it.
- **Pinch model** retrained with clear double-middle frames: middle read as middle 86-87% -> 93-96%, typing ghosts unchanged, drill holds 83.3 -> 82.1%. Old: `live/pinch_model.20261224pre-switch.npz`.
- **Switch** arms once both middles are off for 100 ms (`ARM_MS`): 4 of 64 refused holds now fire, no bounces in replay.
- **Click rewind** 120 -> 80 ms (`FIXED_REWIND_MS`): replayed misses 14.1 -> 12.9% (10 fixed, 2 broken). Borderline; needs live proof.
- **Switch stall:** rescoring and saving moved off the frame lock. Some 256-266 ms stalls remain, unexplained.
- **UI:** drag rounds in the aim trainer (`z`), Sticky Board game, form instructions removed.
- **Under review:** `words/names.json` puts the names in the decoder vocabulary, which may break the no-shortcut rule. Never decided.

## Hands off the surface do not type (evening of 2026-12-24, in the app)
The user types only on a surface, so `live/lift.py` ignores letters while the hands are off it, and there left pinky + right pinky deletes.
- **Signal:** on the cushion the fingertips hang about 1.0-1.2 palm widths below the knuckles; in the air or on the laptop keyboard, near 0.
- **Replay:** 0 letters blocked of 4,335 (Dec 19), 1,470 (long stints of Dec 24) and 165 (practice). Blocked: 274 of 274 typed on what looks like the laptop keyboard, 145 of 187 in stints with pinky deletes, 27 of 44 air typing.
- **Weak spot:** the camera place of Dec 22. One real answer there loses about half its letters.
- **Rejected:** wrist tilt alone (blocked 233 of 372 real letters in one old sitting); palm height against the usual place (no gain, blocked a whole real clip).
- Replay script: `experiments/sweep_20261224/lift3.py`. Off switch: `COUCH_LIFT=0`.
- Clip `data_live/20261224215010/0000` has 17 s of air typing after its sentence; `fold_in.py` skips it (read much longer than prompt).

## Left pinky read as ring (2026-12-24, in the app)
- **Cause:** left-pinky drills came from one sitting, with the pinky tip below the ring's in 10% of frames. In use it is below in 79-94%.
- **Fix:** `pinch.used()` adds pinky holds from real use to every retrain. Held-out days: 18 -> 30 of 32 holds right; ring, drills and false pinches about the same. Old model: `live/pinch_model.20261224pre-pinky.npz`.
- `pinch.used()` also keeps the double-middle frames, which the next in-app retrain would have dropped.
- Delete and switch while typing now use the same left-pinky correction as mouse mode.
- **Rejected:** also adding ring holds: 32 of 32, but more false pinches (0.36 -> 0.52% on one day).
- Test: `experiments/sweep_20261224/pinky_fit.py`.

## One word in a field, and typing after a delete (2026-12-24, in the app)
- **After a delete in the air** the raised hands stayed in the hand centre and hid the next letters. The centre now starts fresh when the hands come back down (`Engine.back_down`): letters wrong 37.0 -> 32.6%, first letter right 4 -> 8 of 11 (11 labelled clips with real air frames spliced in, `centre.py`; model.pt may have trained on some of them).
- **One word alone** was wrong 31% of the time against 17% of words in sentences: both language models judged it as the start of a sentence. The first word now counts half as "any word" (`LiveDecoder.alone`), and an answer of one word skips the sentence model. About 69 -> 73% on held-out sittings (`oneword2.py`, `oneword3.py`; words cut out of sentences, not typed alone).
- **Rejected:** keeping the hand centre from one note to the next (first letter right 4 of 9), and the "any word" share in the sentence model too (sentence words wrong 16.9 -> 17.7%).
- **Still the main limit:** the net's letters. Next need: single words typed in the form or board, with the word known.

## Phantom "t" at the start of a note (2026-12-24, in the app)
- **Cause:** after the click the hands rest a moment, which passed for the landing; the way to the cushion then read as "t". It also bent the real first letter.
- **Fix:** `lift.Settle`: both hands travelling together (0.3 palm widths in 0.4 s) in the first 2.5 s, before two letters, starts the note over. Real engine on 31 recorded notes: 11 -> 4 begin with "t"; "strange so" -> "orange so" (`settle_app.py`).
- **Rejected:** also starting over when one hand alone comes down (wrist tips up 0.3). It removed three of the five "t" left, but lost "ticket" whole and made "river" into "over"; typing tips a hand that much in 8 of 13 clips.
- **Left:** a "t" when only the clicking hand still has to come down ("triver", "tiitchenh"). Wants labelled starts for the net, not another rule.
- **Rejected:** no language model on the first letter. On 469 held-out words the net alone gets it right 333 times, the finished decoder 380; without it the letter shown for m/a got worse, 30 -> 26 of 39 (`flat.py`).

## Deleting with both pinkies (2026-12-24, in the app)
- **Causes:** the right hand goes from the index to the pinky without opening, and the app went on steering for seconds while the left pinky command-clicked; a second tap within 250 ms was dropped as a flicker; a misread right pinky pasted or copied in the middle of deleting.
- **Fix (`mouse.py`):** both pinkies for 80 ms delete, also out of steering; a left pinky that has deleted does nothing else until it lets go; taps 90 ms apart count; command-click waits 250 ms.
- Replay of 138 mouse stints: pinky holds that delete 69 -> 85 of 86, command-clicks 42 -> 28, clicks 169 -> 171 (`dels2.py`). More letters go per hold too: not yet felt live.

## Sticky Board rounds (2026-12-24)
- A round was saved only when every note was solved; the first one played for data was lost. Events now go to `data_gestures/board/<day>/<round>.jsonl` as they happen; hand points are in the switch stints of the same time.
- That round showed `lift.Settle` eating real letters ("paper" -> "er"). It now acts only in the first 0.9 s and before the first letter, which keeps them but stops fewer phantom "t". The 11 -> 4 above was the looser setting.

## Why the first letter is hard (2026-12-24, late)
- First labelled board round: when the net's letters were close the decoder fixed them ("trtivber" -> river, "toctor" -> doctor); the failed tries were garbage before the decoder ("oee", "ott" for coffee).
- On 139 held-out lines, wrong first letters of words are on the right finger 70 of 129 times, against 126 of 329 inside words: the finger is right, the row is not ("oamp" for lamp). The row is read from the distance to the hand's centre, which is barely known after a click.
- **Rejected:** doubt between the keys of one finger in the decoder (`mates.py`): words alone 73.1 -> 73.1% and 73.7 -> 74.5% at best, sentences no better.
- **In the app since 2026-12-25:** training on starts (`cold.py settle`, SHARE=.3, 5000 steps, all 659 clips): 30% of the examples are words cut out of clips with the centre forgotten, most with a real journey to the cushion in front, labelled as nothing. Old net -> new, both on all data: notes starting with "t" 12 -> 4 of 45, 13 real tries 7 -> 8 words right and 28 -> 21 of 70 letters wrong, two sittings unseen by both 160 -> 131 of 436 letters wrong. One seed. Half the examples instead of 30% cost 2 points on sentences. The words of 6 of the 13 tries were inferred, partly from the old net's own reading.
- **Preview net too** (`quick.pt`, same training, peek 0): notes whose first flashed letter is "t" 15 -> 2 of 45; the two unseen sittings 159 -> 151 of 436 letters wrong.
- **Rejected on real tries:** reading a word again with the hand centre known at its end. Cut-out words: first letter 42.8 -> 52.9%. Real tries: no more words right with any net (8 -> 7 with the new one), also when the centre leaves out the journey (`experiments/swarm25/work/00-lead/final.py`).
- **The held-out score was too harsh:** 15 of 96 held-out lines have words typed twice but labelled once, and so do about 34 of the training clips; the player's name is in 39 of the 96. Without the bad lines the plain net has 23.9% wrong, not 27.9. Believe a gain on whole lines from 2.3 points (one seed) or 1.3 (three) (`experiments/swarm25/results/23-hardsittings.md`, `48-audit.md`).
- **Rejected:** a separate tap-or-not detector (`34-phantom.md`), averaging weights within a run (`01-ema.md`).

## Delete and type in one mode (2026-12-24, late, in the app)
- Both pinkies deleted while typing only if the hands counted as lifted. In 344 s of practice typing both pinkies never read as pinched; in the form they were held 40+ times and ignored, and the junk letters of the way there stayed. This was part of the failed "lamp" and "water" tries.
- Now both pinkies delete wherever the hands are, and the letters read while the pinch closed go too (`Lift.backspace`, `Engine.erase`). A fix note on the board goes straight to typing: delete, then type.
- **Open:** typing on after deleting only part of a word puts a space in between ("wate r").

## Tried and rejected
| Idea | Result |
|---|---|
| Rescale features per sitting | 16.8 -> 19.8% letters wrong |
| Re-centre hands per sitting | 22.6 -> 23.35% |
| Hand acceleration channels | 22.55%, no change |
| More training steps (1500-9000) | flat, about 9% after correction |
| Live-data share .25 / .5 / .75 in warm-up | 7.95 / 7.7 / 7.4% after correction, under 0.5 point |
| Live share 0.5 in full training | 22.0 -> 23.9%, worse (seed 0) |
| Weight averaging (`ema25`) | 22.0 -> 22.5%, no gain (seed 0) |
| Decoder `blank_scale` .3 / .4 / .6 | 8 / 9 / 9% words wrong; .5 gives 7% |
| Rescorer `PER_WORD` 2 / 1 / .5 | no change |
| Lower pinch `TOUCH` to .35 | 3 points fewer ghosts, 10 points of real pinches lost |
| Thumb confidence from tip, or fixed at 1 | ghosts 32.2 -> 31.4%, but quick reopens 183 -> 220 |
| Typing frames labelled "not a pinch" | up to 26% fewer ghosts, drills 10 points worse on one day |
| Click rewind 180 / 240+ ms | 19% / about 30% misses |

## What the numbers say
- **Clicks:** the pointer moves about 5 px during a pinch. Misses come from aim that was already off.
- **Pinches:** 94-100% of real ones are caught, about 25 ms before the thumb visibly touches. Onset is not the problem.
- **Typing errors:** wrong words are mostly too short or pulled to a more common word, which points at missed taps.

## Data still missing
- Sticky Board rounds: none recorded yet (`data_gestures/board/` holds no files).
- Drag rounds: none in the recordings when the click agent ran.
- Exact moment of an intended pinch while typing: without it, false pinches can only be estimated.

## Open
- Mouse is dead for about 1 s after leaving form typing: resting hands read as pinched.
- Leader chords do not work while typing, so fixing a word needs a mode switch.
- Left middle sometimes reads as index, so switches are missed (3 in about 15 min, before the pinch retrain; not rechecked).
- 11% of left pinches start within 70 ms of the last one ending. Untested fix: require 2 open frames before release.
- The first sentence of a sitting has an unsettled hand centre. Untested fix: seed it from the last sitting.
- 0.7-0.9 s freezes while typing, probably the rescorer.

## Deleting with both index fingers (2026-12-25, in the app)

- Asked for: deleting with both pinkies was very frustrating. In the drills the right pinky is read right in 67% of frames and the left in 84%; right index 98%, left index 94%. In that day's board rounds held pinkies kept reading as ring or open.
- Now both index fingers held 160 ms delete too while typing, repeating after 450 ms. Pinkies still work. In mouse mode nothing changed: left index + right index is the down arrow there.
- By accident both index fingers read as held 160 ms in 0 of 6.6 min of practice and 17 times in 37 min of form and board typing (30 times at 100 ms), most in the first 1.3 s. The pair counts only once it has been seen apart, as the click that starts typing is an index pinch.
- First live round: closing a note (both middles) could read as both index fingers first and deleted the last letters ("planet" -> "plane" twice, "kitchen" -> "kitch"). In all 5 such recordings the middles closed within 150 ms of the index pinch; after deletes that were meant, never sooner than 2.5 s. A close within 200 ms now puts back what that pinch deleted (`Engine.restore`). Replay: all three words right, no other recorded try changed. A delete followed at once by a close, hands never opened, is undone too.

## Reading a finished word again, both ways (2026-12-25, in the app)

- `live/two_way.py`: two nets that see a finished word or line whole, averaged half and half with the live net, before the decoder (about 22 ms). Letters shown while typing are unchanged.
- 12 sentences no net saw: letters wrong 131 -> 93 of 436, words wrong 12 -> 9 of 88 (small sample). Single words on the board: 22 of 35 right with and without, so no gain there. The two-way nets alone lose single words ("button" -> "to burn") and gain no finished words.
- Not kept: remembered hand shapes (no gain on real tries). Of the 25-agent logs: half the clips gives 33.8% letters wrong against 27.8%, so more recordings help; the Mac GPU trains about 7 times faster at batch 32. Both unverified.

## Timed test, browser and phone (2026-12-26)
- **Timed test** at `/race`: Rust copy of features, net and decoder (`race/`), same text as Python on 33 of 33 held-out clips. First four live rounds: 107 of 120 words right, 54-71 wpm.
- **Tracker in a browser** (`speed/`): Mac 16.5 ms a frame on the graphics chip, 98 ms for the net on the CPU. iPhone 78 ms for the net on the graphics chip, 344-425 ms on the CPU: too slow. MediaPipe on the iPhone 24 ms.
- **MediaPipe is no way out at a low angle:** both hands in 60-82% of frames, often with fingers mixed up; our tracker 93-100% on the same clips (first 8). The iPhone needs a smaller copy of our tracker.
- **Low-angle phone clips** (`data_phone/`, recorder `make phone`): 40 clips, three angles. iPhone video carries a rotation tag of 180: OpenCV here does not apply it by itself.

4-fold, no net saw the clip (but `model.pt` had met laptop clips of the 33 practice sentences, found later: new sentences read about 4 points worse), tuned from `model.pt` (`experiments/phone_20261226/`):

| Net | Letters wrong | Words wrong |
|---|---|---|
| untrained | 58% | 59% |
| tuned, 8 clips | 49% | 54% |
| tuned, 16 clips | 45% | 46% |
| tuned, about 26 clips | 43% | 48% |

- Tap-timing loss hurts here (51-52% with it, 44-45% without): the teacher that marks the taps only knows the laptop's view.
- Straight on 39%, side B 47%, side A 52% (4 clips only). A list of the 222 words used did not help: 51% of words wrong.
- An angle never trained on: straight -> side B 54%, side B -> straight 42%.
- The app's nets were not touched.

### 25 agents on the phone (2026-12-26, reports in `experiments/phone25/results/`, second round still running)
All on 33 clips of one person and one day. Baseline 45.9% letters wrong.
- **The tracker was the main problem, not the letter net.** Its crop cut off fingertips at the low angle. Slow 10-view tracker: 24.7% with the same tuned net (one seed).
- **Small tracker taught by the slow one** (`small224slow`, 12 times lighter): 27.2% against 47.3% for today's tracker, on the 9 clips it never saw (3 seeds). iPhone speed not measured, estimate 19-40 ms.
- Reading changes that helped alone, 3 seeds, old tracks, not yet combined: scaling the features to the laptop's spread 41.4, camera warps in training 43.6, simulated low camera 42.9, freezing the back of the net 43.5.
- No gain: extra features, tap timing, joint training in place of tuning.
- Rows are 4-6 times smaller in the picture than on the laptop. Raising the camera to 12-15 cm should help (geometry, not tested in reading).
- 3 of the 33 clips are faulty: sentence typed twice, words retyped, phone moved.
- Licence question before selling: the tracker's training data (FreiHAND, RHD, COCO-WholeBody) forbids commercial use; whether that reaches the weights is unclear.
