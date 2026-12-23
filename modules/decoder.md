# decoder

Turns noisy vision output into an n-best list of texts. Needs only NumPy (`wordfreq` is optional).

    from decoder import decode_ctc, decode_taps, rescore, greedy_ctc, best_fingers
    hyps = decode_ctc(logp)                     # frames x 28: 0 blank, 1-26 a-z, 27 space
    hyps = decode_ctc(logp, language="none")    # vision alone (also greedy_ctc)
    hyps = decode_taps(finger_probs)            # taps x 10 probabilities, or ids + confidence
    hyps = decode_taps(finger_probs, real_prob=p, p_miss=0.03, key_logp=K, finger_of={"c": 3})
    hyps[0].text, .vision, .language, .total, .llm

- `vision` is the exact score summed over all alignments, not the beam's estimate. `total = vision + language_weight * language`.
  Compare scores only within one clip.
- `language`: `"none"`; `"wordlist"` (uniform over `words`, which is right for random prompts); `"prompt"` (adds the
  recorder's rare-letter bias); `"english"` (normal word frequency, open vocabulary); or your own `WordPrior`.
- `oov=0` allows only listed words, so mistyped words get "corrected". `oov=0.02` can spell other words.
- Ignores word order by design. To use context, subclass `WordPrior` and override `word(w, history)`.
- `decode_taps` handles wrong fingers, false taps (`real_prob` < 1) and missed taps (`p_miss`). Fingers alone
  cannot pick letters, so `language="none"` needs `key_logp` (taps x 27 evidence from hand position). Without it, use `best_fingers`.
- `words_for_fingers([3, 6, 6])` lists the words for a finger sequence: run, fun, buy, gun.

LLM hook: `rescore(hyps, scorer, weight)`, where `scorer(list_of_texts)` returns one summed token log-probability
per text. Nothing is loaded or called here. Prompts are random words, so an LLM has little context to use.

CLI:

    python modules/decoder.py --ambiguity
    python modules/decoder.py clip.mp4 --logits logits.npy --language none
    python modules/decoder.py clip.mp4 --taps taps.npz        # fingers, confidence, real_prob, key_logp

The module does not read video; the clip only supplies the true text from its `.json`.

Always report `greedy_ctc` or `language="none"` beside any word-list result: the list alone makes weak vision
look better, and it prints real words even when the input has no signal.

`synth_ctc` and `synth_taps` make test input. Their noise is invented, not fitted to footage.

Licences: code here is original. wordfreq's word data is CC BY-SA 4.0 according to its README.
