"""Streaming CTC prefix beam search with scores for words, word pairs and three words in a row. numpy/stdlib only.

    dec = LiveDecoder(vocab=20000)          # or a list of extra words (names) on top of 20000
    committed, tentative = dec.push(logp)   # logp[29]: 0 blank, then a-z, space, '<'
    text = dec.finish()                     # end of line: the whole final text, one string
    dec.reset()
Screen text = committed + tentative. committed only ever grows and never ends in a space;
tentative starts with the space that joins them.
"""
import math, os, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CHARS = "abcdefghijklmnopqrstuvwxyz <"


ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
STAGGER = (0., .25, .75)  # how far each row sits to the right of the one above, in keys


def neighbours(reach=.6):
    """[26, 26] a-z: how much of a tap on one key could have meant the other, by distance on a real keyboard.
    A key hit with an unexpected finger (b with the right index) still reads as its own finger's keys, which sit next to it."""
    at = {c: (j + STAGGER[i], i) for i, row in enumerate(ROWS) for j, c in enumerate(row)}
    xy = np.array([at[c] for c in "abcdefghijklmnopqrstuvwxyz"])
    d2 = ((xy[:, None] - xy[None]) ** 2).sum(-1)
    m = np.exp(-d2 / (2 * reach ** 2)) * (d2 > 0) * (d2 < 2.3)  # touching keys only
    return m / m.sum(1, keepdims=True)


def tables(size, cache=HERE):
    """(word -> log p, beginning of word -> best log p, 'a b' -> log p(b|a), 'a b c' -> log p(c|a b)), up to 20000 words.
    Everyday sentences (Tatoeba, CC BY 2.0 FR) mixed with web counts; ' b' and ' b c' are the start of a line."""
    with open(os.path.join(cache, "lm_everyday.pkl"), "rb") as f: uni, pre, bi, tri = pickle.load(f)
    return uni, pre, bi, tri


class LiveDecoder:
    def __init__(self, vocab=20000, beam=200, lm_weight=.85, oov_start=14., oov_letter=2., backoff=.4, soften=.5,
                 floor=0., spread=float(os.environ.get("COUCH_SPREAD", .1)), min_p=1e-3, commit_mass=.95, max_open_words=4, allow_backspace=False, blank_scale=.5, alone=0., cache=HERE):
        # 2026-12-20 swarm, checked on day-2 sentences: trust the net's letters more. blank 1 -> .5, lm 1.1 -> .85, beam 100 -> 200:
        # cold letters wrong 31.3% -> 26.1% (50+ wpm 42% -> 33%). Slow typing gets slightly more extra letters.
        self.blank_scale = blank_scale
        # alone: share of the first word's chance that is "any word at all" instead of "a word that starts a sentence". Fields often
        # hold one word, and "lamp" starts no sentence. .5: words alone right 69 -> 73%, sentences the same (2026-12-24, two nets)
        self.alone = alone
        extra = [] if isinstance(vocab, int) else [w.lower() for w in vocab]
        self.uni, self.pre, self.bi, self.tri = tables(vocab if isinstance(vocab, int) else 20000, cache)
        for w in extra:                                    # names etc. score like a fairly common word
            self.uni[w] = max(self.uni.get(w, -99.), -11.)
            for i in range(1, len(w) + 1): self.pre[w[:i]] = max(self.pre.get(w[:i], -99.), -11.)
        self.soften, self.floor, self.spread, self.near = soften, floor, spread, neighbours()
        self.beam, self.w, self.o0, self.o1 = beam, lm_weight, oov_start, oov_letter
        self.back, self.min_p = math.log(backoff), min_p
        self.mass, self.max_open, self.bs = commit_mass, max_open_words, allow_backspace
        self.reset()

    def reset(self):
        self.committed, self.prev0 = "", ""
        # text since the commit point -> [p ending blank, p ending letter, lm factor, log p of finished words,
        #                                 last two finished words, unfinished word]. '<' suffix = last symbol was backspace
        self.b, self._rank = {"": [1., 0., 1., 0., "", ""]}, [(1., "")]

    def _word(self, prev, w):
        u = self.uni.get(w)
        if u is None: return -self.o0 - self.o1 * len(w)
        x = self.tri.get(prev + " " + w)                   # prev: the last two words, "a b"
        if x is None: x = self.bi.get(prev.rpartition(" ")[2] + " " + w)
        x = x if x is not None else self.back + u
        if self.alone and not prev: x = math.log((1 - self.alone) * math.exp(x) + self.alone * math.exp(u))
        return x

    def _partial(self, prev, w):
        oov = -self.o0 - self.o1 * len(w)
        u = self.pre.get(w)
        if u is None: return oov
        return max(u, oov)

    def _state(self, text):
        """Language state of any text from scratch (used only after a backspace)."""
        ws = text.split(" "); prev, done = self.prev0, 0.
        for w in ws[:-1]: done += self._word(prev, w); prev = prev.rpartition(" ")[2] + " " + w
        part = ws[-1]
        return [0., 0., math.exp(self.w * (done + (self._partial(prev, part) if part else 0.))), done, prev, part]

    def _extend(self, e, c):
        _, _, _, done, prev, part = e
        if c == " ":
            done += self._word(prev, part); prev, part = prev.rpartition(" ")[2] + " " + part, ""; cur = 0.
        else:
            part += c; cur = self._partial(prev, part)
        return [0., 0., math.exp(self.w * (done + cur)), done, prev, part]

    def push(self, logp):
        p = np.exp(self.soften * np.asarray(logp, dtype=float)); p /= p.sum()
        if self.blank_scale != 1.: p[0] *= self.blank_scale; p /= p.sum()  # fast taps were being swallowed by blank
        if self.floor: p[1:27] += self.floor * (1 - p[0])
        if self.spread: p[1:27] = (1 - self.spread) * p[1:27] + self.spread * (p[1:27] @ self.near)
        p = p.tolist(); cut = self.min_p
        sym = [(CHARS[i - 1], p[i]) for i in range(1, 29 if self.bs else 28) if p[i] > cut]
        P = {c: q for c, q in sym}; p0 = max(p[0], 1e-6)
        new = {}
        for t, e in self.b.items():
            pb, pn = e[0], e[1]; tot = pb + pn; last = t[-1:]
            n = new.get(t)
            if n is None: n = new[t] = [0., 0., *e[2:]]
            n[0] += tot * p0
            if pn and last in P: n[1] += pn * P[last]
            undone = t[:-1] if last == "<" else t
            for c, q in sym:
                q *= pb if c == last else tot
                if not q: continue
                if c == " " and (undone == "" or undone[-1] == " "): continue
                if c == "<":
                    if not undone: continue
                    k = undone[:-1] + "<"
                else: k = undone + c
                n = new.get(k)
                if n is None:
                    old = self.b.get(k)
                    if old: n = [0., 0., *old[2:]]
                    elif c == "<": n = self._state(k[:-1])
                    else: n = self._extend(e, c)
                    new[k] = n
                n[1] += q
        best = sorted(((v[0] + v[1]) * v[2], k) for k, v in new.items())[:-self.beam - 1:-1]
        scale = 1. / best[0][0]
        self.b = {}
        for s, k in best:
            if s * scale < 1e-9: break
            v = new[k]; v[0] *= scale; v[1] *= scale; self.b[k] = v
        self._rank = [(s * scale, k) for s, k in best[:len(self.b)]]
        self._commit()
        return self.text()

    def _commit(self):
        """Commit the first open word while nearly all beam weight agrees on it and the word after it has begun."""
        while True:
            lead = self._rank[0][1].rstrip("<"); i = lead.find(" ")
            if i < 0 or i + 1 >= len(lead): return
            head = lead[:i + 1]; n = len(head)
            agree = sum(s for s, k in self._rank if k[:n] == head and len(k) > n)
            if agree < self.mass * sum(s for s, _ in self._rank) and lead.count(" ") <= self.max_open: return
            self._cut(head)

    def _cut(self, head):
        n = len(head); w = head[:-1]; lm = self._word(self.prev0, w); f = math.exp(-self.w * lm)
        self._rank = [(s, k[n:]) for s, k in self._rank if k[:n] == head]
        self.b = {k[n:]: [v[0], v[1], v[2] * f, v[3] - lm, *v[4:]] for k, v in self.b.items() if k[:n] == head}
        # linear weights shrink as words pile up; the factor moves back into the probabilities here
        for v in self.b.values(): v[0] /= f; v[1] /= f
        self.committed += head; self.prev0 = self.prev0.rpartition(" ")[2] + " " + w

    def text(self):
        c = self.committed.rstrip(); t = self._rank[0][1].rstrip("<")
        return c, (" " + t if c and t else t)

    def finish(self):
        """Score the unfinished word as a whole word, pick the best line and commit all of it."""
        def whole(e):
            return (e[0] + e[1]) * math.exp(self.w * (e[3] + (self._word(e[4], e[5]) if e[5] else 0.)))
        k = max(self.b, key=lambda k: whole(self.b[k]))
        self.committed = (self.committed + k.rstrip("<")).rstrip(); self.b = {"": [1., 0., 1., 0., "", ""]}; self._rank = [(1., "")]
        return self.committed
