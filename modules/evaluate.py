"""Check couch typing clips and score text predictions.

  python modules/evaluate.py data/<session>/<clip>.mp4 [...]   check clips (folders work too)
  python modules/evaluate.py --baselines [--list english_1k]   no-video baselines
  python modules/evaluate.py --power                           held-out prompts needed
  python modules/evaluate.py --score preds.json                {"<session>/<clip>": "predicted text"}

Checks need opencv and mediapipe==0.10.21. Scoring needs only numpy. Nothing here writes to data/.
"""
import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W, H = 320, 180            # working size for motion
HAND_FPS = 5               # MediaPipe sampling rate

RARE = set("qzxjkvbpyg")   # same as makePrompt() in index.html

# ---------------------------------------------------------------- clip checks

LIMITS = dict(
    hands_min=0.85,      # share of sampled frames with two hands
    hands_gap_ms=600,    # longest run without two hands
    scene_max=0.12,      # share of non-hand pixels that differ from the clip's median frame in one check
    bad_n=2,             # checks with a moved view or a changed scene before it counts
    start_ms=150,        # quiet time wanted at the start
    wpm=(18, 110),       # brief says 25-80; margin because onset and end are estimates
    gap_ms=150,          # longest jump between frame times
)


def video_info(path):
    """Return (frame count, frame times in ms) from the video packets."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pts_time",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    t = np.array(sorted(float(x.strip(",")) for x in out.split() if x.strip(",") not in ("", "N/A"))) * 1000
    return len(t), t - (t[0] if len(t) else 0)


def clean_times(frames_ms, n_video):
    """Remove repeated times. Return (times matched to the video or None, note).

    The recorder logs one callback more than the video holds (seen in 15 of 17 clips), and some sessions
    log each time two or three times. Which end the extra time belongs to is not known: error is one frame.
    """
    t = np.unique(np.asarray(frames_ms, float))
    note = f"{len(frames_ms)} times, {len(t)} distinct, {n_video} video frames"
    return (t[:n_video] if 0 <= len(t) - n_video <= 2 else None), note


def _frames(path, w, h, fmt, fps=None):
    ch = 1 if fmt == "gray" else 3
    vf = (f"fps={fps}," if fps else "") + f"scale={w}:{h}:flags=area"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-vf", vf, "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", fmt, "-"], stdout=subprocess.PIPE)
    size = w * h * ch
    while len(buf := p.stdout.read(size)) == size:
        yield np.frombuffer(buf, np.uint8).reshape((h, w) if ch == 1 else (h, w, 3))
    p.wait()


def _match_light(img, ref):
    """Scale img to ref's median and spread, so exposure steps do not count as change."""
    a, b = np.median(img), np.median(ref)
    sa, sb = np.mean(np.abs(img - a)) + 1e-3, np.mean(np.abs(ref - b)) + 1e-3
    return (img - a) * (sb / sa) + b


def _views(f):
    """Ways to show a 1280x720 frame to MediaPipe, with the (x, y, w, h) of each view in frame units.

    No single view finds the hands in every session: small hands need the crop, large hands near the top
    edge need a border added.
    """
    import cv2
    yield f[180:, 160:1120], (.125, .25, .75, .75)
    yield f, (0, 0, 1, 1)
    yield cv2.copyMakeBorder(f, 300, 100, 200, 200, cv2.BORDER_REPLICATE), (-200 / 1280, -300 / 720, 1680 / 1280, 1120 / 720)
    yield cv2.copyMakeBorder(f[:500, 100:1180], 200, 0, 0, 0, cv2.BORDER_REPLICATE), (100 / 1280, -200 / 720, 1080 / 1280, 700 / 720)


def find_hands(path, fps=HAND_FPS):
    """MediaPipe on sampled frames. Return (hand count per frame, boxes [n,2,4] as 0-1 x0 y0 x1 y1, NaN if missing)."""
    os.environ.setdefault("GLOG_minloglevel", "3")
    import mediapipe as mp
    count, boxes = [], []
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.2) as det:
        for f in _frames(path, 1280, 720, "rgb24", fps):
            best = (0, np.full((2, 4), np.nan))
            for view, (x, y, w, h) in _views(f):
                hands = det.process(np.ascontiguousarray(view)).multi_hand_landmarks or []
                b = np.full((2, 4), np.nan)
                for i, hand in enumerate(hands[:2]):
                    xy = np.array([(p.x, p.y) for p in hand.landmark]) * (w, h) + (x, y)
                    b[i] = [*xy.min(0), *xy.max(0)]
                # Two detections on the same hand count as one.
                same = len(hands) == 2 and np.linalg.norm((b[0, :2] + b[0, 2:] - b[1, :2] - b[1, 2:]) / 2) < 0.05
                k = 1 if same else len(hands)
                if k > best[0]:
                    best = (k, b)
                if k == 2:
                    break
            count.append(best[0])
            boxes.append(best[1])
    return np.array(count), np.array(boxes).reshape(-1, 2, 4)


# Patch corners at 640x360, each 90x60: three down the left edge and three down the right edge.
PATCHES = [(x, y) for y in (5, 80, 290) for x in (5, 545)]


def view_moved(path, fps=2):
    """Per check (fps a second): True when 80% of the edge patches are over 6 px (at 1080p) from their usual place.

    The usual place is the clip's median frame. Flat patches are ignored. Needs most patches to agree, because
    a person, pet or cushion can move some of them.
    """
    import cv2
    big = np.array(list(_frames(path, 640, 360, "gray", fps)))
    ref = np.median(big, 0).astype(np.uint8)
    votes = []
    for x, y in PATCHES:
        t = ref[y:y + 60, x:x + 90]
        if t.std() < 4:
            continue
        row = []
        for f in big:
            area = np.pad(f, 30, mode="edge")[y:y + 120, x:x + 150]
            _, v, _, at = cv2.minMaxLoc(cv2.matchTemplate(area, t, cv2.TM_CCOEFF_NORMED))
            row.append(v < 0.5 or np.hypot(at[0] - 30, at[1] - 30) * 3 > 6)
        votes.append(row)
    return np.mean(votes, 0) >= 0.8 if len(votes) >= 3 else np.zeros(len(big), bool)


def measure_clip(path):
    """Measure one clip. Returns a dict of numbers used by check_clip (slow part)."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    n, vt = video_info(path)
    times, note = clean_times(meta["frames_ms"], n)
    t = times if times is not None else vt
    raw = np.unique(meta["frames_ms"])
    count, boxes = find_hands(path)
    two = count >= 2

    # Hand region: union of typical boxes, or the lower middle when hands were not found.
    if two.sum() >= 3:
        lo, hi = np.nanpercentile(boxes[two][:, :, :2], 10, (0, 1)), np.nanpercentile(boxes[two][:, :, 2:], 90, (0, 1))
        box = np.clip([lo[0] - .04, lo[1] - .06, hi[0] + .04, hi[1] + .06], 0, 1)
    else:
        box = np.array([.25, .45, .8, .95])
    x0, y0, x1, y1 = (box * [W, H, W, H]).astype(int)

    # Motion of the hand region, after removing light changes. Compared over 2 frames (about 67 ms).
    hist, motion, sampled = [], [], []
    step = max(1, round(n / max(len(count), 1)))
    for i, f in enumerate(_frames(path, W, H, "gray")):
        crop = f[y0:y1, x0:x1].astype(np.float32)
        hist = (hist + [crop])[-3:]
        motion.append(np.mean(np.abs(_match_light(crop, hist[0]) - hist[0]) > 12) if i else 0.0)
        if i % step == 0:
            sampled.append(f[::2, ::2].astype(np.float32))
    motion = np.array(motion)

    # Change of everything except the hands against the median frame (people, pets, leaning in).
    ref = np.median(sampled, 0)
    keep = np.ones(ref.shape, bool)
    keep[max(0, y0 // 2 - 5):y1 // 2 + 5, max(0, x0 // 2 - 5):x1 // 2 + 5] = False
    scene = np.array([np.mean(np.abs(_match_light(s, ref) - ref)[keep] > 30) for s in sampled])

    # Setting up at the start (moving the laptop or cushion) is common, so find where the view settles.
    # Trouble in the first 45% of the clip moves trim_ms; trouble after that counts against the clip.
    cam = view_moved(path)
    total = float(t[-1])
    cam_ms, scene_ms = np.flatnonzero(cam) * 500.0, np.flatnonzero(scene > LIMITS["scene_max"]) * total / len(scene)
    early = [x for x in (cam_ms, scene_ms) if len(x) >= 2]
    early = np.concatenate([x[x < 0.45 * total] for x in early]) if early else np.array([])
    trim = float(early.max()) + 500 if len(early) else 0.0
    cam_ms, scene_ms = cam_ms[cam_ms > trim], scene_ms[scene_ms > trim]
    after = two[int(trim / 1000 * HAND_FPS):]
    gap = run = 0
    for ok in after:
        run = 0 if ok else run + 1
        gap = max(gap, run)

    # Typing start and end: smoothed motion over a level tied to this clip's own quiet level.
    m = np.convolve(np.pad(motion, 2, "edge"), np.ones(5) / 5, "valid")
    level = max(0.008, 0.2 * np.percentile(m, 90))
    act = np.flatnonzero(m > level)
    t = t[:len(m)]
    act = act[act < len(t)]
    act = act[t[act] >= trim]
    moving = len(act) == 0 or np.median(m[-15:]) > level    # median, so one twitch or light step does not count
    start, end = (float(t[act[0]]), float(t[act[-1]])) if len(act) else (np.nan, np.nan)
    chars = len(meta["text"])
    return dict(clip=f"{path.parent.name}/{path.stem}", discarded=bool(meta.get("discarded")), chars=chars,
                n_video=n, n_json=len(meta["frames_ms"]), n_distinct=len(raw), times_ok=times is not None,
                times_note=note, gap_ms=float(np.diff(raw).max()) if len(raw) > 1 else 0.0,
                duration_ms=float(t[-1]), hands=float(after.mean()) if len(after) else 0.0,
                hands_gap_ms=gap * 1000 / HAND_FPS, scene=float(np.percentile(scene, 95)), trim_ms=trim,
                camera_bad_ms=cam_ms.tolist(), scene_bad_ms=scene_ms.tolist(),
                start_ms=start, end_ms=end,
                moving_at_end=bool(moving), still_ms=float(t[-1]) - end, wpm=chars / 5 / max(end - start, 1) * 60000,
                json_onset_ms=meta.get("onset_ms"), json_last_ms=meta.get("last_move_ms"))


def judge(m, lim=LIMITS):
    """Turn measurements into [(level, reason)]. Levels: reject, review, repair."""
    out = []
    add = lambda level, why: out.append((level, why))
    if m["hands"] < lim["hands_min"] or m["hands_gap_ms"] > lim["hands_gap_ms"]:
        add("reject", f"hands missing: both seen in {m['hands']:.0%} of frames, longest gap {m['hands_gap_ms']:.0f} ms")
    for key, what in (("camera_bad_ms", "camera or whole view moved"), ("scene_bad_ms", "a person, pet or object moved in the picture")):
        if len(at := m[key]) >= lim["bad_n"]:
            add("reject", f"{what} around {at[0] / 1000:.1f}-{at[-1] / 1000:.1f} s")
    if m["trim_ms"]:
        add("review", f"set-up movement at the start: typing may only begin after {m['trim_ms'] / 1000:.1f} s")
    if m["moving_at_end"]:
        add("reject", "cut off: hands still moving in the last half second")
    if not lim["wpm"][0] <= m["wpm"] <= lim["wpm"][1]:
        add("reject", f"typing speed {m['wpm']:.0f} wpm for the full prompt is not plausible")
    if not m["trim_ms"] and m["start_ms"] < lim["start_ms"]:
        add("review", "hands already moving at the first frame: the first key may be lost")
    if m["gap_ms"] > lim["gap_ms"]:
        add("review", f"frame times jump by {m['gap_ms']:.0f} ms")
    if not m["times_ok"]:
        add("review", f"frame counts disagree: {m['times_note']}; use the video's own times")
    elif m["n_json"] != m["n_distinct"]:
        add("repair", f"frame times repeated: {m['times_note']}; use clean_times()")
    return out


def check_clip(path):
    """Return (verdict, reasons, measurements). verdict is ok, repair, review or reject. Only a suggestion."""
    m = measure_clip(path)
    why = judge(m)
    levels = [x for x, _ in why]
    return next((v for v in ("reject", "review", "repair") if v in levels), "ok"), why, m


# ---------------------------------------------------------------- scoring

def edit_distance(a, b):
    """Levenshtein distance between two sequences (strings or word lists)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_counts(refs, hyps):
    """Per prompt [char errors, chars, word errors, words]. Whitespace and case are normalised."""
    rows = []
    for r, h in zip(refs, hyps, strict=True):
        r, h = " ".join(r.lower().split()), " ".join(h.lower().split())
        rows.append([edit_distance(h, r), len(r), edit_distance(h.split(), r.split()), len(r.split())])
    return np.array(rows, float).reshape(-1, 4)


def rates(c):
    """Pooled (CER, WER): total errors over total length, so long prompts weigh more."""
    s = np.asarray(c).sum(0)
    return s[0] / s[1], s[2] / s[3]


def _resample(groups, n_boot, seed):
    """Bootstrap index sets. Whole sessions when there are 6 or more, else single prompts."""
    rng = np.random.default_rng(seed)
    ids = [np.flatnonzero(np.asarray(groups) == g) for g in sorted(set(groups))]
    if len(ids) >= 6:
        return "session", [np.concatenate([ids[k] for k in rng.integers(len(ids), size=len(ids))]) for _ in range(n_boot)]
    n = len(groups)
    return "prompt (too few sessions, interval is too narrow)", list(rng.integers(n, size=(n_boot, n)))


def score(refs, hyps, sessions, baseline=None, n_boot=5000, seed=0):
    """CER and WER with 95% intervals. With baseline predictions, also the paired difference (model - baseline).

    beats_baseline is True only when the whole CER difference interval is below zero.
    """
    c = error_counts(refs, hyps)
    unit, picks = _resample(sessions, n_boot, seed)
    ci = lambda x: np.percentile(x, [2.5, 97.5], axis=0)
    b = ci([rates(c[p]) for p in picks])
    out = dict(n=len(c), unit=unit, cer=rates(c)[0], cer_ci=b[:, 0], wer=rates(c)[1], wer_ci=b[:, 1])
    if baseline is not None:
        d = error_counts(refs, baseline)
        diff = ci([np.subtract(rates(c[p]), rates(d[p])) for p in picks])
        out.update(base_cer=rates(d)[0], base_wer=rates(d)[1], dcer=rates(c)[0] - rates(d)[0], dcer_ci=diff[:, 0],
                   dwer=rates(c)[1] - rates(d)[1], dwer_ci=diff[:, 1], beats_baseline=bool(diff[1, 0] < 0))
    return out


def shuffled_control(refs, hyps, n=200, seed=0):
    """(CER, WER) when predictions are paired with the wrong prompts. A real reader must do far better than this."""
    rng, m = np.random.default_rng(seed), len(refs)
    if m < 2:
        return np.array([np.nan, np.nan])
    return np.mean([rates(error_counts(refs, [hyps[(i + k) % m] for i in range(m)]))
                    for k in rng.integers(1, m, size=min(n, m - 1))], 0)


def splits(clips, near=0.5):
    """Leave-one-session-out splits. clips: [(session, clip, text)]. Yields (session, train ids, test ids, info).

    A training clip is dropped when its prompt shares at least `near` of its words with any test prompt, which
    covers redone prompts. Single words still recur across sessions, so info gives the share of test words seen.
    """
    words = [set(t.lower().split()) for _, _, t in clips]
    for s in sorted({c[0] for c in clips}):
        test = [i for i, c in enumerate(clips) if c[0] == s]
        other = [i for i, c in enumerate(clips) if c[0] != s]
        train = [i for i in other if all(len(words[i] & words[j]) < near * min(len(words[i]), len(words[j])) for j in test)]
        seen = set().union(*(words[i] for i in train)) if train else set()
        tw = [w for i in test for w in clips[i][2].lower().split()]
        yield s, train, test, dict(dropped=len(other) - len(train), words_seen=float(np.mean([w in seen for w in tw])))


def load_clips(data=ROOT / "data", discarded=False):
    """[(session, clip, text)] from the JSON files, without discarded clips unless asked."""
    rows = []
    for p in sorted(Path(data).glob("*/*.json")):
        m = json.loads(p.read_text())
        if discarded or not m.get("discarded"):
            rows.append((p.parent.name, p.stem, m["text"]))
    return rows


# ---------------------------------------------------------------- baselines without video

def word_probs(name="english_1k"):
    """Exact chance of each word under makePrompt(): half uniform, half the rarest-lettered of 4 draws."""
    raw = [w.lower() for w in json.loads((ROOT / "words" / f"{name}.json").read_text())["words"]]
    n = Counter(w for w in raw if w.isascii() and w.isalpha())
    words = list(n)
    u = np.array([n[w] for w in words], float)
    u /= u.sum()
    rare = np.array([sum(c in RARE for c in w) for w in words])
    best = np.zeros(len(words))
    for r in set(rare):
        here = rare == r
        best[here] = u[here] / u[here].sum() * (u[rare <= r].sum() ** 4 - u[rare < r].sum() ** 4)
    return words, (u + best) / 2


def sample_prompts(n, count=8, name="english_1k", seed=0):
    """Random prompts like the recorder's."""
    rng = np.random.default_rng(seed)
    words, p = word_probs(name)
    out = []
    while len(out) < n:
        w = rng.choice(len(words), count, p=p)
        if (np.diff(w) != 0).all():
            out.append(" ".join(words[i] for i in w))
    return out


def _mean_errors(guess, refs, lens, weight):
    """Weighted mean edit distance from one string to many (refs is a padded code array)."""
    d = np.broadcast_to(np.arange(refs.shape[1] + 1), (len(refs), refs.shape[1] + 1)).astype(np.int32)
    j = np.arange(refs.shape[1] + 1)
    for i, c in enumerate(guess, 1):
        e = np.empty_like(d)
        e[:, 0] = i
        e[:, 1:] = np.minimum(d[:, 1:] + 1, d[:, :-1] + (refs != ord(c)))
        d = np.minimum.accumulate(e - j, 1) + j
    return float(d[np.arange(len(refs)), lens] @ weight)


def _pack(texts):
    lens = np.array([len(t) for t in texts])
    a = np.zeros((len(texts), lens.max()), np.int32)
    for i, t in enumerate(texts):
        a[i, :len(t)] = [ord(c) for c in t]
    return a, lens


def _climb(starts, refs, weight, steps, seed=0):
    """Random edits kept when they lower the expected edit distance."""
    rng = np.random.default_rng(seed)
    a, lens = _pack(refs)
    weight = np.asarray(weight) / np.sum(weight)
    letters = Counter("".join(refs))
    abc = list(letters)
    p = np.array([letters[c] for c in abc], float) / sum(letters.values())
    best, err = min(((s, _mean_errors(s, a, lens, weight)) for s in starts), key=lambda x: x[1])
    for _ in range(steps):
        i, c, kind = rng.integers(len(best) + 1), rng.choice(abc, p=p), rng.integers(3)
        new = best[:i] + (c if kind else "") + best[i + (kind != 1):]
        e = _mean_errors(new, a, lens, weight)
        if e < err:
            best, err = new, e
    return best


class Baselines:
    """Guesses that never look at the hands. Fitted on the word list and recorder rules only.

    constant: one fixed text. length: knows the true character count.
    word_lengths: knows the true length of every word, i.e. what perfect tap and space detection would give
    with no idea of which finger moved. This is the one a model has to beat.
    """

    def __init__(self, name="english_1k", count=8, steps=1500):
        self.name, self.steps = name, steps
        words, p = word_probs(name)
        self.words, self.p = words, p
        self.by_len, self.likely = {}, {}
        for n in sorted({len(w) for w in words}):
            ix = [i for i, w in enumerate(words) if len(w) == n]
            top = sorted(ix, key=lambda i: -p[i])[:40]
            self.likely[n] = words[top[0]]
            self.by_len[n] = _climb([words[i] for i in top] + ["e" * n], [words[i] for i in ix], p[ix], 300)
        self.pool = sample_prompts(4000, count, name, seed=1)
        self.constant = self._fit(self.pool[:300])
        self._cache = {}

    def _fit(self, refs):
        n = int(np.median([len(r) for r in refs]))
        return _climb([("e" * 40)[:n], ("ere " * 20)[:n].strip(), *refs[:30]], refs, np.ones(len(refs)), self.steps)

    def length(self, n):
        """Best fixed text for prompts of about n characters."""
        if n not in self._cache:
            near = sorted(self.pool, key=lambda r: abs(len(r) - n))[:200]
            self._cache[n] = self._fit(near)
        return self._cache[n]

    def word_lengths(self, text, exact_words=False):
        """Guess each word from its length. exact_words=True gives real words (lower WER, higher CER)."""
        table = self.likely if exact_words else self.by_len
        return " ".join(table.get(len(w)) or "e" * len(w) for w in text.split())

    def predict(self, refs):
        """{name: predictions}. True lengths are read from refs on purpose: these baselines are generous."""
        return {"empty": [""] * len(refs), "constant": [self.constant] * len(refs),
                "length": [self.length(len(r)) for r in refs],
                "word_lengths": [self.word_lengths(r) for r in refs],
                "word_lengths_real": [self.word_lengths(r, True) for r in refs]}


FINGER = {c: f for f, ks in enumerate(("qaz", "wsx", "edc", "rfvtgb", "yhnujm", "ik", "ol", "p")) for c in ks}


def finger_ceiling(refs, name="english_1k"):
    """Best guess per word when every finger (not key) is read perfectly and the word list is known."""
    best = {}
    words, p = word_probs(name)
    for i in np.argsort(p):
        best[tuple(FINGER[c] for c in words[i])] = words[i]
    return [" ".join(best.get(tuple(FINGER[c] for c in w), w) for w in r.split()) for r in refs]


def prompts_needed(b, gains=(.02, .05, .10, .20), name="english_1k", n_sim=1500, seed=3):
    """Held-out prompts for 80% and 90% power against word_lengths (paired, two-sided 5%).

    Simulated model: each word is read correctly with chance q. Otherwise it outputs the baseline's guess
    ("copies") or a random real word of the same length ("own errors", more like a real model and noisier).
    Returns [(kind, CER gain, q, sd of per-prompt difference, n80, n90)], assuming independent prompts.
    """
    rng = np.random.default_rng(seed)
    refs = sample_prompts(n_sim, name=name, seed=seed)
    base = [b.word_lengths(r) for r in refs]
    words, p = word_probs(name)
    pools = {n: ([words[i] for i in ix], p[ix] / p[ix].sum()) for n in b.by_len
             for ix in [np.array([i for i, w in enumerate(words) if len(w) == n])]}
    wild = [" ".join(rng.choice(pools[len(w)][0], p=pools[len(w)][1]) for w in r.split()) for r in refs]
    e0 = error_counts(refs, base)
    rows = []
    for kind, miss in (("copies", base), ("own errors", wild)):
        own = rates(error_counts(refs, miss))[0]
        for g in gains:
            q = 1 - (rates(e0)[0] - g) / own
            hyp = [" ".join(w if rng.random() < q else x for w, x in zip(r.split(), h.split())) for r, h in zip(refs, miss)]
            d = (e0[:, 0] - error_counts(refs, hyp)[:, 0]) / e0[:, 1].mean()
            rows.append((kind, g, q, float(d.std()), *(int(np.ceil((z * d.std() / g) ** 2)) for z in (2.802, 3.242))))
    return rows


# ---------------------------------------------------------------- command line

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--json", action="store_true", help="print measurements as JSON lines")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--power", action="store_true")
    ap.add_argument("--score", metavar="PREDS")
    ap.add_argument("--list", default="english_1k", choices=["english", "english_1k", "english_5k"])
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    paths = [q for p in map(Path, a.paths) for q in (sorted(p.rglob("*.mp4")) if p.is_dir() else [p])]
    if paths:
        with ProcessPoolExecutor(min(a.jobs, len(paths))) as ex:
            for verdict, why, m in ex.map(check_clip, paths):
                if a.json:
                    print(json.dumps(dict(m, verdict=verdict, reasons=why)))
                    continue
                print(f"{m['clip']}  {verdict.upper()}{'  (already discarded)' if m['discarded'] else ''}")
                for level, reason in why:
                    print(f"    {level}: {reason}")
    if a.baselines or a.power or a.score:
        b = Baselines(a.list)
    if a.baselines:
        refs = sample_prompts(1000, name=a.list, seed=2)
        real = [c[2] for c in load_clips()]
        print(f"constant guess: {b.constant!r}\n{'':20}{'CER sim':>9}{'WER sim':>9}{'CER real':>10}{'WER real':>10}  ({len(real)} real prompts)")
        ps, pr = b.predict(refs), b.predict(real)
        ps["finger_ceiling"], pr["finger_ceiling"] = finger_ceiling(refs, a.list), finger_ceiling(real, a.list)
        for k in ps:
            print(f"{k:20}{rates(error_counts(refs, ps[k]))[0]:9.3f}{rates(error_counts(refs, ps[k]))[1]:9.3f}"
                  f"{rates(error_counts(real, pr[k]))[0]:10.3f}{rates(error_counts(real, pr[k]))[1]:10.3f}")
    if a.power:
        print("model        CER gain  words read   sd/prompt   n (80%)   n (90%)")
        for kind, g, q, sd, n8, n9 in prompts_needed(b, name=a.list):
            print(f"{kind:12}{g:9.2f}{q:12.2f}{sd:12.3f}{n8:10d}{n9:10d}")
    if a.score:
        preds = json.loads(Path(a.score).read_text())
        rows = [c for c in load_clips() if f"{c[0]}/{c[1]}" in preds]
        if not rows:
            sys.exit("no prediction matches a kept clip")
        refs, hyps = [r[2] for r in rows], [preds[f"{r[0]}/{r[1]}"] for r in rows]
        missing = len(load_clips()) - len(rows)
        if missing:
            print(f"warning: {missing} kept clips have no prediction")
        for k, v in score(refs, hyps, [r[0] for r in rows], b.predict(refs)["word_lengths"]).items():
            print(f"{k:15}{np.round(v, 3) if not isinstance(v, (str, bool)) else v}")
        print("wrong-prompt control (CER, WER)", np.round(shuffled_control(refs, hyps), 3))


if __name__ == "__main__":
    main()
