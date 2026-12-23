# evaluate

Flags bad clips, scores predicted text, and gives no-video baselines. It only suggests; it never edits `data/`.

    python modules/evaluate.py <clip.mp4 | folder>     # ok, repair, review or reject, with reasons
    python modules/evaluate.py --baselines | --power | --score preds.json     # {"<session>/<clip>": "text"}

Clip checks need ffmpeg, opencv and mediapipe 0.10.21; the rest needs NumPy. Limits are in `LIMITS`, set on these clips.
Main calls: `check_clip(path) -> (verdict, reasons, measurements)`, `score(refs, hyps, sessions, baseline)`,
`splits(clips)`, `Baselines().predict(refs)`, `clean_times(frames_ms, n_video)`.

## Scoring rules
- Hold out whole sessions. `splits` drops training prompts that share half their words with a test prompt.
- Beat `word_lengths`: it knows every word's length but no letters (CER 0.65, WER 1.00). Quote the paired interval,
  the wrong-prompt control, and the score without a word list.
- Plan for 72+ held-out prompts to detect a 0.05 CER gain, 20+ for 0.10, spread over sessions. More if clips in a session are alike.
- With fewer than 6 sessions the interval resamples prompts and is too narrow.

## Finding mistyped prompts (proposal, not built)
1. Ask first. Right after each prompt, before any model output: "clean", "slipped on word N", or "not sure". Redo if unsure.
2. Score each clip with models that never trained on its session. For each word compare the CTC likelihood of the
   prompt with the same prompt where that word may have a letter swapped, dropped, added, or be anything.
   Use vision scores only: a word list turns typos back into real words.
3. Rank by that margin, compared with other words of the same length and letters, so hard letters are not all flagged.
   Flag only where two differently trained models agree.
4. Review blind. Mix flagged words with at least as many random unflagged ones, in random order. Show the clip and the
   prompt word; ask "as prompted, different, or can't tell" and what was typed. Show the model's guess only afterwards.
5. Keep three fields: prompt, what the person confirmed, who said so. "Can't tell" means mask or drop the word, never relabel it.
6. Retrain with confirmed labels only. Keep a test set reviewed without any model; never clean it using the model under test.
7. Track how often flagged and random words are really wrong. If the rates match, the flags are useless: stop.

## Backspace prompts (proposal)
- Scripted: show the exact keys, such as `hous<<use`, with `<` as its own symbol. This gives known labels. Vary the letter before it, the
  run length (1-4) and the place in the word, and include clean prompts so `<` is not predictable.
- Free: "fix slips as you notice them". Labels are uncertain, so use these for testing review, not as training truth.
- Decide and record which finger presses backspace (normally right pinky, also used for p). The decoder has no backspace symbol yet.
- Score the key stream with `<` counted as a key (main score), then the final text after applying `<`. Also give backspace
  precision and recall, false backspaces per 100 clean keys, and corrected and uncorrected error rates. Final text alone
  hides a missed typo plus its missed backspace.
