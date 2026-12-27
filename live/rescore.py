"""Second opinion on a finished line: a small language model picks among the decoder's best guesses.

  r = Rescorer()                 # loads SmolLM2-135M from the local Hugging Face cache in the background
  text = r(logps)                # logps: what the decoder was pushed for this line; None while loading or if unavailable

The decoder only knows words, pairs and triples. Here a wider beam keeps every reading open to the end of the line, and the
50 best whole lines are scored again. 2026-12-22, weights set on 74 sentences of 2026-12-20 and tested on 163 of 2026-12-22:
words wrong 24.4% -> 22.5% on model.pt (82 lines) and 22.1% -> 17.3% on a net tuned that day (59). It takes about 0.35 s a line;
beam 400 is a little better and twice as slow, beam 100 is no better than nothing. Larger models (360M, Qwen3-0.6B) gained no more.
Nothing leaves the machine. COUCH_RESCORE=0 turns it off.
"""
import math
import os
import threading
import time

from live_decoder import LiveDecoder

MODEL = "HuggingFaceTB/SmolLM2-135M"
def _names():
    import json
    from pathlib import Path
    f = Path(__file__).resolve().parent.parent / "words" / "names.json"
    return json.loads(f.read_text())["words"] if f.exists() else 20000


NGRAM, NEURAL, PER_WORD = 0.6, 0.45, 2.0
KEEP = 50
ALONE = 0.5  # LiveDecoder.alone, for fields that hold one word


class Rescorer:
    def __init__(self, wait=False, beam=200):
        self.decoder = LiveDecoder(vocab=_names(), beam=beam, commit_mass=2.0, max_open_words=999)  # never commits before the end
        self.single = LiveDecoder(vocab=_names(), alone=ALONE)
        self.score, self.ms = None, 0.0
        if os.environ.get("COUCH_RESCORE") == "0":
            return
        thread = threading.Thread(target=self._load, daemon=True)
        thread.start()
        if wait:
            thread.join()

    def _load(self):
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            import mlx.core as mx
            from mlx_lm import load
            model, tok = load(MODEL)
            start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id

            def score(lines):
                """log p of each line, end of line included"""
                ids = [[start] + tok.encode(t + "\n", add_special_tokens=False) for t in lines]
                n = -(-max(map(len, ids)) // 8) * 8
                x = mx.array([i + [0] * (n - len(i)) for i in ids])
                logp = model(x)[:, :-1].astype(mx.float32)
                logp = logp - mx.logsumexp(logp, -1, keepdims=True)
                each = mx.take_along_axis(logp, x[:, 1:, None], -1)[..., 0]
                real = mx.array([[float(j < len(i) - 1) for j in range(n - 1)] for i in ids])
                return (each * real).sum(1).tolist()

            score(["warm up"] * KEEP)
            self.score = score
        except Exception as e:  # typing works without it
            print(f"no second opinion on finished lines: {type(e).__name__}: {e}", flush=True)

    def candidates(self, logps):
        """-> [(log p of the taps, log p of the words, line)], best first"""
        d = self.decoder
        d.reset()
        for logp in logps:
            d.push(logp)
        lines = {}
        for k, e in d.b.items():
            words = e[3] + (d._word(e[4], e[5]) if e[5] else 0.0)
            taps, k = math.log(max(e[0] + e[1], 1e-300)), k.strip()
            if k and (k not in lines or taps > lines[k][0]):
                lines[k] = taps, words
        return sorted(((a, w, k) for k, (a, w) in lines.items()), key=lambda c: -(c[0] + d.w * c[1]))[:KEEP]

    def __call__(self, logps):
        if self.score is None or not len(logps):
            return None
        t = time.perf_counter()
        lines = self.candidates(logps)
        if not lines:
            return None
        neural = self.score([k for *_, k in lines])
        best = max(range(len(lines)), key=lambda i: lines[i][0] + NGRAM * lines[i][1] + NEURAL * neural[i] + PER_WORD * len(lines[i][2].split()))
        best = lines[best][2]
        if len(best.split()) <= 2:  # maybe one word: both models here judge whole sentences, which a word alone is not
            self.single.reset()
            for logp in logps:
                self.single.push(logp)
            word = self.single.finish().strip()
            best = word if word and " " not in word else best
        self.ms = 1e3 * (time.perf_counter() - t)
        return best
