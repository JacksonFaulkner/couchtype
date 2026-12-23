"""Decode noisy character log-probabilities or finger taps into an n-best list of texts.

Two inputs:  decode_ctc(logp)            frames x 28 (0 = CTC blank, 1-26 = a-z, 27 = space)
             decode_taps(finger_probs)   taps x 10 finger probabilities, or finger ids + confidences
Every hypothesis keeps `vision` and `language` apart; total = vision + weight*language (+ llm_weight*llm).
language="none" switches all language help off.  See decoder.md.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LETTERS = "abcdefghijklmnopqrstuvwxyz"
CHARS = LETTERS + " "                      # CTC class = index + 1; class 0 is blank
CHAR_ID = {c: i for i, c in enumerate(CHARS)}
FINGERS = ["L pinky", "L ring", "L middle", "L index", "L thumb",
           "R thumb", "R index", "R middle", "R ring", "R pinky"]
QWERTY = {0: "qaz", 1: "wsx", 2: "edc", 3: "rfvtgb", 6: "yhnujm", 7: "ik", 8: "ol", 9: "p"}
FINGER_OF = {c: f for f, keys in QWERTY.items() for c in keys}
ROW_OF = {c: r for r, keys in enumerate(("qwertyuiop", "asdfghjkl", "zxcvbnm")) for c in keys}
NEG = -math.inf


def _add(a: float, b: float) -> float:
    """log(exp(a) + exp(b))"""
    if a < b:
        a, b = b, a
    return a if b == NEG else a + math.log1p(math.exp(b - a))


# ---------------------------------------------------------------- word lists and language priors

def load_words(name: str = "english_1k") -> list[str]:
    """Words as the recorder uses them (lower case, a-z only), without duplicates, in file order."""
    path = Path(name) if str(name).endswith(".json") else ROOT / "words" / f"{name}.json"
    raw = json.loads(path.read_text())["words"]
    return list(dict.fromkeys(w.lower() for w in raw if w.isascii() and w.isalpha()))


def prompt_weights(words: Sequence[str], rare: str = "qzxjkvbpyg") -> np.ndarray:
    """Word probabilities of index.html's makePrompt: half uniform, half "most rare letters of 4 draws"."""
    n = len(words)
    r = np.array([sum(c in rare for c in w) for w in words])
    best = np.zeros(n)
    for k in np.unique(r):
        best[r == k] = (np.mean(r <= k) ** 4 - np.mean(r < k) ** 4) / np.sum(r == k)
    return 0.5 / n + 0.5 * best


class WordPrior:
    """Unigram prior over words, independent of context: P(w) = (1-oov)*weight(w) + oov*P_char(w).

    oov=0 allows only listed words. oov>0 lets a character n-gram (trained on the same words) spell others.
    Subclass and override `word(w, history)` to use context.
    """

    def __init__(self, words: Sequence[str], weights=None, oov: float = 0.0, name: str = "words", order: int = 5):
        w = np.ones(len(words)) if weights is None else np.asarray(weights, float)
        w = w / w.sum()
        self.name, self.oov, self.order = name, oov, order
        self.p = defaultdict(float)
        self.mass = defaultdict(float)       # P(word starts with prefix): exact look-ahead for the beam
        for word, q in zip(words, w):
            self.p[word] += q
            for i in range(len(word) + 1):
                self.mass[word[:i]] += q
        self.p, self.mass = dict(self.p), dict(self.mass)
        self._char_cache: dict[str, float] = {"": 0.0}
        self._next: dict[str, dict[str, float]] = {}
        if oov:
            # Witten-Bell smoothed character n-gram. Weights are scaled to pseudo-counts.
            counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
            for word, q in zip(words, w):
                s = "^" + word + "$"
                for i in range(1, len(s)):
                    for k in range(order):
                        if i - k >= 0:
                            counts[s[i - k:i]][s[i]] += q * len(words)
            self._next = {h: dict(d) for h, d in counts.items()}

    def _char(self, h: str, c: str) -> float:
        p = 1 / 27                             # a-z and end of word
        for k in range(min(self.order - 1, len(h)) + 1):
            d = self._next.get(h[len(h) - k:])
            if d is None:
                break
            n, t = sum(d.values()), len(d)
            p = (d.get(c, 0.0) + t * p) / (n + t)
        return p

    def _spell(self, prefix: str) -> float:
        got = self._char_cache.get(prefix)
        if got is None:
            got = self._spell(prefix[:-1]) + math.log(self._char("^" + prefix[:-1], prefix[-1]))
            self._char_cache[prefix] = got
        return got

    def partial(self, prefix: str) -> float:
        """log P(word starts with prefix); -inf when no allowed word does."""
        p = (1 - self.oov) * self.mass.get(prefix, 0.0)
        if self.oov:
            p += self.oov * math.exp(self._spell(prefix))
        return math.log(p) if p > 0 else NEG

    def word(self, w: str, history: Sequence[str] = ()) -> float:
        """log P(w | history). This class ignores history because prompts are random words."""
        p = (1 - self.oov) * self.p.get(w, 0.0)
        if self.oov and w:
            p += self.oov * math.exp(self._spell(w)) * self._char("^" + w, "$")
        return math.log(p) if p > 0 else NEG

    def text(self, text: str) -> float:
        """log P of a whole text (no prior on the number of words)."""
        words = text.split(" ")
        if words[-1] == "" and len(words) > 1:  # one trailing space is fine
            words.pop()
        return sum(self.word(w, words[:i]) for i, w in enumerate(words))


def make_prior(language="wordlist", words="english_1k", oov: float | None = None) -> WordPrior | None:
    """Named priors, kept separate on purpose:

    "none"      no language help
    "wordlist"  uniform over the prompt list (oov=0: hard limit; oov>0: allows misspelt words)
    "prompt"    like "wordlist" but with the recorder's rare-letter bias
    "english"   normal-English word frequency, open vocabulary (wordfreq if installed, else english_5k rank)
    Or pass your own WordPrior.
    """
    if language is None or language == "none":
        return None
    if not isinstance(language, str):
        return language
    vocab = load_words(words) if isinstance(words, str) else list(words)
    if language == "wordlist":
        return WordPrior(vocab, None, oov or 0.0, "wordlist")
    if language == "prompt":
        return WordPrior(vocab, prompt_weights(vocab), oov or 0.0, "prompt")
    if language == "english":
        oov = 0.02 if oov is None else oov
        try:
            from wordfreq import top_n_list, word_frequency
            vocab = [w for w in top_n_list("en", 50000) if w.isascii() and w.isalpha()]
            return WordPrior(vocab, [word_frequency(w, "en") for w in vocab], oov, "english:wordfreq")
        except ImportError:
            vocab = load_words("english_5k")
            return WordPrior(vocab, 1 / (np.arange(len(vocab)) + 2.7), oov, "english:5k-rank")
    raise ValueError(f"unknown language {language!r}")


# ---------------------------------------------------------------- results

@dataclass(frozen=True)
class Hypothesis:
    """`vision`: log P(text | video), all alignments summed (CTC), or log-likelihood ratio against
    background taps (taps). `language`: unweighted log prior, 0 when off. `llm`: None until rescored.
    Compare scores only between hypotheses of the same clip."""
    text: str
    vision: float
    language: float
    total: float
    llm: float | None = None


class _Language:
    """Incremental prior for beam prefixes: finished words + look-ahead mass of the open word."""

    def __init__(self, prior: WordPrior | None, weight: float, word_bonus: float):
        self.prior, self.weight, self.bonus = prior, weight, word_bonus
        self.done = {"": 0.0}
        self.cache = {"": 0.0}

    def _finished(self, closed: str) -> float:
        """Prior of text whose last word is complete (closed has no trailing space)."""
        got = self.done.get(closed)
        if got is None:
            head, _, w = closed.rpartition(" ")
            got = self._finished(head) if head else 0.0
            if got > NEG:
                got += self.prior.word(w, head.split(" ") if head else ())
            self.done[closed] = got
        return got

    def prefix(self, s: str) -> float:
        """Weighted score used while searching; -inf forbids the prefix."""
        got = self.cache.get(s)
        if got is None:
            if self.prior is None:
                got = 0.0
            elif s[-1] == " ":
                got = NEG if len(s) == 1 or s[-2] == " " else self.weight * self._finished(s[:-1])
            else:
                head, _, w = s.rpartition(" ")
                got = self.weight * ((self._finished(head) if head else 0.0) + self.prior.partial(w))
            if self.bonus and got > NEG:
                got += self.bonus * len(s.split())
            self.cache[s] = got
        return got

    def final(self, s: str) -> float:
        """Unweighted prior of a finished text."""
        if self.prior is None:
            return 0.0
        s = s[:-1] if s.endswith(" ") else s
        return self._finished(s) if s and not s.endswith(" ") else (0.0 if not s else NEG)


def _finish(texts, score, lang: _Language, n_best: int) -> list[Hypothesis]:
    """Rescore candidate texts exactly (the beam's own vision scores are lower bounds) and sort."""
    texts = [t for t in dict.fromkeys(texts) if lang.final(t) > NEG]
    out = []
    for t, v in zip(texts, score(texts)):
        if v > NEG:
            la = lang.final(t)
            out.append(Hypothesis(t, float(v), la, float(v) + lang.weight * la + lang.bonus * len(t.split())))
    out.sort(key=lambda h: -h.total)
    if lang.prior is not None:                 # "a b" and "a b " are one answer: keep the better one
        out = list({h.text.strip(): h for h in reversed(out)}.values())
        out.sort(key=lambda h: -h.total)
    return out[:n_best]


# ---------------------------------------------------------------- CTC

def greedy_ctc(logp: np.ndarray) -> str:
    """Best class per frame, repeats merged, blanks dropped."""
    best = np.asarray(logp).argmax(1)
    keep = best[np.insert(best[1:] != best[:-1], 0, True)]
    return "".join(CHARS[i - 1] for i in keep if i)


def ctc_score(logp: np.ndarray, texts: Sequence[str]) -> np.ndarray:
    """Exact log P(text | logp) for each text, summed over every CTC alignment."""
    logp = np.asarray(logp, float)
    out = np.full(len(texts), NEG)
    for n, text in enumerate(texts):
        ids = np.array([CHAR_ID[c] + 1 for c in text], int)
        z = np.zeros(2 * len(ids) + 1, int)
        z[1::2] = ids
        skip = np.zeros(len(z), bool)          # may jump over the blank between different letters
        skip[2:] = (z[2:] != 0) & (z[2:] != z[:-2])
        a = np.full(len(z), NEG)
        a[:2] = logp[0, z[:2]]
        for row in logp[1:]:
            b = a.copy()
            b[1:] = np.logaddexp(b[1:], a[:-1])
            b[2:] = np.where(skip[2:], np.logaddexp(b[2:], a[:-2]), b[2:])
            a = b + row[z]
        out[n] = np.logaddexp.reduce(a[-2:])
    return out


def decode_ctc(logp: np.ndarray, language="wordlist", words="english_1k", *, oov: float | None = None,
               language_weight: float = 1.0, word_bonus: float = 0.0, beam: int = 100, n_best: int = 10,
               min_logp: float = -9.0, beam_drop: float = 25.0) -> list[Hypothesis]:
    """CTC prefix beam search with an optional word prior applied letter by letter.

    logp: frames x 28 log-probabilities (renormalised here). min_logp: ignore characters below this in a
    frame. beam_drop: drop prefixes this far behind the best. Returns hypotheses, best first; empty if
    no allowed text survived (raise beam / lower min_logp).
    """
    logp = np.asarray(logp, float)
    if logp.ndim != 2 or logp.shape[1] != 28 or not len(logp) or np.isnan(logp).any():
        raise ValueError(f"need a non-empty frames x 28 array without NaN, got {logp.shape}")
    logp = logp - np.logaddexp.reduce(logp, axis=1, keepdims=True)
    lang = _Language(make_prior(language, words, oov), language_weight, word_bonus)
    beams = {"": (0.0, NEG)}                   # prefix -> (log P ending in blank, ending in its last char)
    for row in logp:
        blank = float(row[0])
        chars = [(CHARS[i - 1], float(row[i])) for i in range(1, 28) if row[i] > min_logp]
        new: dict[str, list[float]] = {}
        stay = []
        for s, (pb, pc) in beams.items():      # no new letter: blank, or the last letter held
            held = pc + float(row[CHAR_ID[s[-1]] + 1]) if s else NEG
            new[s] = [_add(pb, pc) + blank, held]
            stay.append(_add(*new[s]) + lang.prefix(s))
        # Extensions that cannot enter the next beam are skipped. This only loses tiny merged mass,
        # which the exact rescoring at the end restores.
        floor = max(stay) - beam_drop
        if len(stay) >= beam:
            floor = max(floor, min(stay))
        for s, (pb, pc) in beams.items():
            last, both, prior = s[-1:], _add(pb, pc), lang.prefix(s)
            for c, p in chars:
                src = pb if c == last else both  # a double letter needs a blank in between
                if src + p + prior + max(word_bonus, 0.0) < floor:
                    continue
                t = s + c
                if src + p + lang.prefix(t) < floor:
                    continue
                e = new.setdefault(t, [NEG, NEG])
                e[1] = _add(e[1], src + p)
        ranked = sorted(((_add(*v) + lang.prefix(s), s) for s, v in new.items()), reverse=True)[:beam]
        floor = ranked[0][0] - beam_drop
        beams = {s: tuple(new[s]) for q, s in ranked if q >= floor}
    return _finish(beams, lambda ts: ctc_score(logp, ts), lang, n_best)


# ---------------------------------------------------------------- finger taps

def finger_matrix(finger_of: dict | None = None) -> np.ndarray:
    """10 x 27 matrix P(finger | character). Space is split over both thumbs.

    finger_of overrides keys for one typist, e.g. {"c": 3} or {"b": {3: 0.5, 6: 0.5}}.
    """
    m = np.zeros((10, 27))
    for c, f in {**FINGER_OF, **(finger_of or {})}.items():
        for k, p in (f.items() if isinstance(f, dict) else [(f, 1.0)]):
            m[k, CHAR_ID[c]] = p
    m[[4, 5], 26] = 0.5
    return m / m.sum(0)


def tap_emissions(fingers, confidence=None, key_logp=None, finger_of=None) -> np.ndarray:
    """taps x 27 log-likelihood ratios log[P(tap | char) / P(tap | background)].

    fingers: taps x 10 probabilities, or a vector of finger ids with `confidence` (default 0.95) as the
    chance each id is right. key_logp: optional taps x 27 extra log evidence about which key (from hand
    position, say); it must not already contain the finger evidence. Both thumbs mean space, so a
    left/right thumb mix-up costs nothing.
    """
    f = np.asarray(fingers)
    if f.ndim == 1:
        ids = f.astype(int)
        if len(ids) and (ids.min() < 0 or ids.max() > 9):
            raise ValueError("finger ids must be 0-9")
        c = np.broadcast_to(0.95 if confidence is None else np.asarray(confidence, float), ids.shape)
        c = np.clip(c, 0.1, 1.0)
        probs = np.repeat(((1 - c) / 9)[:, None], 10, 1)
        probs[np.arange(len(ids)), ids] = c
    else:
        if f.ndim != 2 or f.shape[1] != 10:
            raise ValueError(f"need taps x 10 finger probabilities, got {f.shape}")
        probs = f / f.sum(1, keepdims=True)
    m = finger_matrix(finger_of)
    thumbs = probs[:, 4] + probs[:, 5]
    probs = probs.copy()
    probs[:, 4] = probs[:, 5] = thumbs
    with np.errstate(divide="ignore"):
        em = np.log(10 * probs @ m)
    if key_logp is not None:
        key_logp = np.asarray(key_logp, float)
        if key_logp.shape != em.shape:
            raise ValueError(f"key_logp must be {em.shape}, got {key_logp.shape}")
        em = em + key_logp - np.logaddexp.reduce(key_logp, axis=1, keepdims=True) + math.log(27)
    return em


def tap_score(em: np.ndarray, real: np.ndarray, p_miss: float, texts: Sequence[str]) -> np.ndarray:
    """Exact log-likelihood ratio of each text, summed over which taps are false and which keys were missed."""
    with np.errstate(divide="ignore"):
        lr, lf = np.log(real), np.log1p(-real)
    miss = math.log(p_miss) if p_miss else NEG
    hit = math.log1p(-p_miss)
    out = np.empty(len(texts))
    for n, text in enumerate(texts):
        ids = [CHAR_ID[c] for c in text]
        a = np.array([k * miss if k else 0.0 for k in range(len(ids) + 1)])
        for t in range(len(em)):
            b = a + lf[t]
            b[1:] = np.logaddexp(b[1:], a[:-1] + lr[t] + hit + em[t, ids])
            if p_miss:
                for k in range(1, len(b)):
                    b[k] = _add(b[k], b[k - 1] + miss)
            a = b
        out[n] = a[-1]
    return out


def decode_taps(fingers, confidence=None, language="wordlist", words="english_1k", *, real_prob=1.0,
                p_miss: float = 0.0, key_logp=None, finger_of=None, oov: float | None = None,
                language_weight: float = 1.0, word_bonus: float = 0.0, beam: int = 1000,
                beam_drop: float = 18.0, n_best: int = 10) -> list[Hypothesis]:
    """Text from a tap sequence (noisy channel: wrong finger, false tap, missed tap).

    fingers/confidence/key_logp/finger_of: see tap_emissions. real_prob: chance each tap is a real
    keypress (scalar or one per tap); below 1 a tap may be ignored. p_miss: chance a keypress made no tap.
    With language="none" fingers alone cannot choose letters, so key_logp is then required
    (use best_fingers to measure finger accuracy).
    """
    prior = make_prior(language, words, oov)
    if prior is None and key_logp is None:
        raise ValueError("fingers alone do not determine letters: pass key_logp, or use best_fingers()")
    if not 0 <= p_miss < 1:
        raise ValueError("p_miss must be in [0, 1)")
    em = tap_emissions(fingers, confidence, key_logp, finger_of)
    real = np.broadcast_to(np.asarray(real_prob, float), (len(em),))
    if ((real < 0) | (real > 1)).any():
        raise ValueError("real_prob must be in [0, 1]")
    lang = _Language(prior, language_weight, word_bonus)
    miss = math.log(p_miss) if p_miss else NEG
    hit = math.log1p(-p_miss)

    def prune(d):
        return dict(sorted(d.items(), key=lambda kv: -(kv[1] + lang.prefix(kv[0])))[:beam])

    def with_misses(d):
        # Up to two missed keys in a row; more is rare and the beam would drown.
        if not p_miss:
            return d
        totals = [p + lang.prefix(s) for s, p in d.items()]
        floor = max(totals) - beam_drop        # skip what cannot enter the next beam
        if len(d) >= beam:
            floor = max(floor, min(totals))
        d, layer = dict(d), d
        for _ in range(2):
            nxt: dict[str, float] = {}
            for s, p in layer.items():
                if p + miss + lang.prefix(s) + max(word_bonus, 0.0) < floor:
                    continue
                for c in CHARS:
                    if p + miss + lang.prefix(s + c) >= floor:
                        nxt[s + c] = p + miss
            for s, p in nxt.items():
                d[s] = _add(d.get(s, NEG), p)
            layer = prune(nxt)
        return prune(d)

    beams = with_misses({"": 0.0})
    for row, r in zip(em, real):
        lr = math.log(r) if r > 0 else NEG
        lf = math.log1p(-r) if r < 1 else NEG
        chars = sorted(((lr + hit + float(v), CHARS[i]) for i, v in enumerate(row) if v > NEG), reverse=True)
        new: dict[str, float] = {}
        top = NEG                              # best total so far; far worse extensions are skipped
        for s, p in beams.items():             # already sorted, best first
            prior = lang.prefix(s)
            if lf > NEG:
                new[s] = _add(new.get(s, NEG), p + lf)
                top = max(top, new[s] + prior)
            for e, c in chars:
                if p + e + prior + max(word_bonus, 0.0) < top - beam_drop:
                    break                      # chars are sorted too
                t = s + c
                la = lang.prefix(t)
                if la > NEG:
                    new[t] = _add(new.get(t, NEG), p + e)
                    top = max(top, new[t] + la)
        beams = with_misses(prune(new))
    return _finish(beams, lambda ts: tap_score(em, real, p_miss, ts), lang, n_best)


def best_fingers(finger_probs: np.ndarray) -> np.ndarray:
    """Most likely finger per tap with no language help (thumbs pooled and reported as 4)."""
    p = np.array(finger_probs, float)
    p[:, 4] += p[:, 5]
    p[:, 5] = 0
    return p.argmax(1)


def to_fingers(text: str) -> np.ndarray:
    """Finger ids a standard touch typist uses for text (space = 4)."""
    return np.array([FINGER_OF.get(c, 4) for c in text], int)


# ---------------------------------------------------------------- ambiguity of the word lists

KEYINGS: dict[str, Callable[[str], tuple]] = {
    "finger": lambda w: tuple(FINGER_OF[c] for c in w),
    "finger+row": lambda w: tuple((FINGER_OF[c], ROW_OF[c]) for c in w),
    "hand": lambda w: tuple(FINGER_OF[c] > 4 for c in w),
    "length": lambda w: (len(w),),
}


def word_classes(words: Sequence[str], keying: str = "finger") -> dict[tuple, list[str]]:
    """Group words that look the same when only `keying` is known (perfect taps, known word breaks)."""
    out = defaultdict(list)
    for w in words:
        out[KEYINGS[keying](w)].append(w)
    return dict(out)


def words_for_fingers(fingers: Sequence[int], words="english_1k") -> list[str]:
    """Listed words typed with exactly this finger sequence."""
    vocab = load_words(words) if isinstance(words, str) else words
    key = tuple(int(f) for f in fingers)
    return [w for w in vocab if KEYINGS["finger"](w) == key]


def ambiguity(words: Sequence[str], keying: str = "finger", weights=None) -> dict:
    """How far `keying` alone identifies a word. best_guess = top-1 word accuracy of an ideal guesser."""
    p = np.ones(len(words)) if weights is None else np.asarray(weights, float)
    p = dict(zip(words, p / p.sum()))
    groups = list(word_classes(words, keying).values())
    mass = [sum(p[w] for w in g) for g in groups]
    return {
        "words": len(words), "classes": len(groups),
        "unique_share": sum(m for g, m in zip(groups, mass) if len(g) == 1),
        "best_guess": sum(max(p[w] for w in g) for g in groups),
        "top3": sum(sum(sorted((p[w] for w in g), reverse=True)[:3]) for g in groups),
        "mean_candidates": sum(m * len(g) for g, m in zip(groups, mass)),
        "max_candidates": max(map(len, groups)),
        "bits_left": sum(m * math.log2(m) for m in mass) - sum(q * math.log2(q) for q in p.values()),
    }


# ---------------------------------------------------------------- optional LLM rescoring

LLMScorer = Callable[[list[str]], Sequence[float]]
"""Takes texts, returns one natural-log probability per text (sum over tokens, not the mean)."""


def rescore(nbest: Sequence[Hypothesis], scorer: LLMScorer, weight: float = 0.3,
            keep_language: bool = True) -> list[Hypothesis]:
    """Re-rank an n-best list with any local LLM. This module never loads or calls one itself.

    total += weight*llm. keep_language=False replaces total by vision + weight*llm. The scorer can only
    reorder texts, never add one. Prompts are random words, so check on real clips that it helps at all.
    """
    if not nbest:
        return []
    scores = [float(s) for s in scorer([h.text for h in nbest])]
    if len(scores) != len(nbest) or any(math.isnan(s) for s in scores):
        raise ValueError("scorer must return one number per text")
    out = [replace(h, llm=s, total=(h.total if keep_language else h.vision) + weight * s)
           for h, s in zip(nbest, scores)]
    return sorted(out, key=lambda h: -h.total)


# ---------------------------------------------------------------- evaluation

def edit_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance; pass strings for characters or lists for words."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def error_rates(truth: str, guess: str) -> tuple[float, float]:
    """(character error rate, word error rate)"""
    t, g = truth.split(), guess.split()
    return edit_distance(truth.strip(), guess.strip()) / max(len(truth.strip()), 1), edit_distance(t, g) / max(len(t), 1)


def synth_ctc(text: str, rng: np.random.Generator, noise: float, frames_per_char: float = 6.0) -> np.ndarray:
    """Fake 30 fps CTC output (made-up noise, not fitted to footage). noise 0 = clean, 1 = almost no signal.

    Each key gets one 1-3 frame peak. Noise weakens peaks, leaks evidence to same-finger and neighbouring
    keys, drops keys, adds false peaks, and jitters every logit.
    """
    gaps = np.maximum(2, rng.normal(frames_per_char, frames_per_char / 4, len(text) + 1)).astype(int)
    at = np.cumsum(gaps)
    z = rng.normal(0, 0.3 + 1.2 * noise, (at[-1] + 8, 28))
    z[:, 0] += 6
    rows = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
    pos = {c: (x + 0.4 * y, y) for y, r in enumerate(rows) for x, c in enumerate(r)}

    def peak(t, c, strength):
        near = np.zeros(28)
        for d in LETTERS:
            if c != " ":
                dist = math.dist(pos[c], pos[d])
                near[CHAR_ID[d] + 1] = 5 * (FINGER_OF[c] == FINGER_OF[d]) + 4 * (dist < 1.5)
        near[CHAR_ID[c] + 1] = 0
        near = near * noise + rng.normal(0, 4 * noise, 28) * (near > 0)
        for u in range(t, t + rng.integers(1, 4)):
            z[u, 1:] += near[1:]
            z[u, CHAR_ID[c] + 1] += strength
            z[u, 0] -= 3

    for t, c in zip(at, text):
        if rng.random() > 0.15 * noise:
            peak(t, c, max(0.0, rng.normal(12 - 5 * noise, 4 * noise)))
    for _ in range(rng.poisson(0.15 * noise * len(text))):
        peak(int(rng.integers(0, len(z) - 4)), CHARS[rng.integers(27)], 8 - 3 * noise)
    return z - np.logaddexp.reduce(z, axis=1, keepdims=True)


def synth_taps(text: str, rng: np.random.Generator, p_wrong=0.0, p_miss=0.0, p_false=0.0):
    """Fake taps: (finger probabilities taps x 10, real_prob per tap). Wrong fingers are mostly neighbours."""
    probs, real = [], []
    top = 1 - p_wrong

    def add(f, is_real):
        g = f
        if rng.random() < p_wrong:
            g = int(np.clip(f + rng.choice([-1, 1]), 0, 9)) if rng.random() < 0.7 else int(rng.integers(10))
        row = np.full(10, 0.003 + 0.03 * p_wrong)
        for k in (g - 1, g + 1):
            if 0 <= k < 10:
                row[k] += 0.35 * p_wrong
        row[g] += top
        probs.append(row / row.sum())
        real.append(np.clip(rng.normal(0.9, 0.08) if is_real else rng.normal(0.45, 0.2), 0.05, 0.99))

    for f in to_fingers(text):
        if rng.random() < p_false:
            add(int(rng.integers(10)), False)
        if rng.random() >= p_miss:
            add(int(f), True)
    real = np.array(real) if p_false else np.ones(len(real))
    return np.array(probs).reshape(-1, 10), real


def print_ambiguity(names=("english", "english_1k", "english_5k")) -> None:
    """Table for the word lists, assuming perfect finger taps and known word breaks."""
    print(f"{'list':11}{'known':12}{'classes':>8}{'unique':>8}{'guess':>8}{'top3':>7}{'cands':>7}{'max':>5}{'bits':>6}"
          f"{'8 words':>9}{'biased':>8}")
    for name in names:
        words = load_words(name)
        for k in KEYINGS:
            a, b = ambiguity(words, k), ambiguity(words, k, prompt_weights(words))
            print(f"{name:11}{k:12}{a['classes']:8}{a['unique_share']:8.1%}{a['best_guess']:8.1%}{a['top3']:7.1%}"
                  f"{a['mean_candidates']:7.1f}{a['max_candidates']:5}{a['bits_left']:6.2f}{a['best_guess'] ** 8:9.1%}"
                  f"{b['best_guess']:8.1%}")
        for g in sorted(word_classes(words).values(), key=len, reverse=True)[:3]:
            print("   same fingers:", " ".join(g[:12]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", nargs="?", help="clip .mp4 (its .json supplies the true text for scoring)")
    ap.add_argument("--logits", help=".npy with frames x 28 log-probabilities from a vision model")
    ap.add_argument("--taps", help=".npz with `fingers` (n x 10 or ids), optional confidence, real_prob, key_logp")
    ap.add_argument("--language", default="wordlist", choices=["none", "wordlist", "prompt", "english"])
    ap.add_argument("--words", default="english_1k")
    ap.add_argument("--oov", type=float, help="probability of a word outside the list")
    ap.add_argument("--p-miss", type=float, default=0.0)
    ap.add_argument("--ambiguity", action="store_true", help="print how ambiguous finger sequences are")
    a = ap.parse_args()
    if a.ambiguity:
        return print_ambiguity()
    if bool(a.logits) == bool(a.taps):
        ap.error("this module does not read video: give --logits or --taps from a vision module (or --ambiguity)")
    if a.logits:
        logp = np.load(a.logits)
        print("greedy:", greedy_ctc(logp))
        hyps = decode_ctc(logp, a.language, a.words, oov=a.oov)
    else:
        z = np.load(a.taps)
        extra = {k: z[k] for k in ("confidence", "real_prob", "key_logp") if k in z}
        hyps = decode_taps(z["fingers"], language=a.language, words=a.words, oov=a.oov, p_miss=a.p_miss, **extra)
    meta = Path(a.clip).with_suffix(".json") if a.clip else None
    truth = json.loads(meta.read_text())["text"] if meta and meta.exists() else None
    print(f"{'total':>9}{'vision':>9}{'lang':>9}  text")
    for h in hyps:
        cer = f"  [CER {error_rates(truth, h.text)[0]:.0%}]" if truth else ""
        print(f"{h.total:9.2f}{h.vision:9.2f}{h.language:9.2f}  {h.text}{cer}")


if __name__ == "__main__":
    main()
