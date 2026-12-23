"""Force-align a prompt to per-finger motion, and test whether the true text fits better than wrong texts.

    uv run --no-project --python 3.12 --with mediapipe==0.10.21 --with scipy \
        python modules/align.py data/<session>/<clip>.mp4 [--tracks motion.npz] [--decoys 500]

Nothing here is trained. Finger order everywhere: L pinky, ring, middle, index, thumb, R thumb, index, middle, ring, pinky.
"""
import argparse
import json
import os
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FINGERS = ["L pinky", "L ring", "L middle", "L index", "L thumb",
           "R thumb", "R index", "R middle", "R ring", "R pinky"]
KEYS = ["qaz", "wsx", "edc", "rfvtgb", " ", "", "yhnujm", "ik,", "ol.", "p;/'"]
SPACE = 4  # a space is scored on whichever thumb fits better; it is stored as finger 4
TIPS = [20, 16, 12, 8, 4]  # MediaPipe landmark ids, pinky to thumb


def text_to_fingers(text, remap=None):
    """Text -> expected finger ids (N,). `remap` overrides keys, e.g. {"b": 6} for B with the right index."""
    table = {c: i for i, keys in enumerate(KEYS) for c in keys}
    table.update(remap or {})
    return np.array([table[c] for c in text.lower()])


# ---------- motion source ----------

def _frames(path, step=1):
    """Yield (index, frame) for every `step`-th frame."""
    import cv2
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    i = 0
    while cap.grab():
        if i % step == 0:
            yield i, cap.retrieve()[1]
        i += 1


def _layout_ok(p, side):
    """Reject MediaPipe hands whose four fingertips are out of order, bunched, or above the knuckles."""
    sign = -1 if side == 0 else 1
    return (np.diff(p[[8, 12, 16, 20], 0]) * sign).min() > 25 and \
        (p[[8, 12, 16], 1] - p[[5, 9, 13], 1]).min() > 20


def _landmarks(path, step=5):
    """Every `step`-th frame: landmarks (T/step,2,21,2) in px per image side, NaN where no plausible hand was found."""
    import cv2
    import mediapipe as mp
    rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    find = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=.3)
    seen = []
    for _, f in _frames(path, 15):
        hands = find.process(rgb(f)).multi_hand_landmarks
        if hands and len(hands) == 2:
            h, w = f.shape[:2]
            seen.append(sorted(([[q.x * w, q.y * h] for q in m.landmark] for m in hands),
                               key=lambda a: np.mean(a, 0)[0]))
    if not seen:
        raise ValueError("no frame with two hands")
    med = np.median(np.array(seen), 0)
    mid = int((med[0][4, 0] + med[1][4, 0]) / 2)  # between the thumbs
    one = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=.2)
    out = []
    for _, f in _frames(path, step):
        row = np.full((2, 21, 2), np.nan)
        for s in (0, 1):
            (x0, y0), (x1, y1) = med[s].min(0) - 260, med[s].max(0) + 260
            x0, x1 = (x0, min(x1, mid + 175)) if s == 0 else (max(x0, mid - 175), x1)
            x0, y0 = int(max(0, x0)), int(max(0, y0))
            g = f.copy()
            if s == 0:
                g[:, mid + 15:] = 110  # hide the other hand
            else:
                g[:, :mid - 15] = 110
            crop = g[y0:int(y1), x0:int(x1)]
            h, w = crop.shape[:2]
            for turned in (False, True):  # some frames only work upside down
                r = one.process(rgb(np.ascontiguousarray(crop[::-1, ::-1] if turned else crop)))
                if not r.multi_hand_landmarks:
                    continue
                p = np.array([[q.x * w, q.y * h] for q in r.multi_hand_landmarks[0].landmark])
                p = ([w, h] - p if turned else p) + [x0, y0]
                if _layout_ok(p, s):
                    row[s] = p
                    break
        out.append(row)
    return np.array(out)


def extract_motion(path, half_window=15, step=5):
    """Clip -> (vel, info). vel is (T,10,2): fingertip px/frame with the hand's own motion removed.

    MediaPipe only says where each finger is (median over nearby good frames). The motion itself is dense
    optical flow, so landmark jitter does not turn into fake taps. Assumes the recorder's unmirrored view:
    image right is the person's left hand. x is flipped on the right hand so both hands share a sign.
    """
    import cv2
    raw = _landmarks(path, step)
    n = _count(path)
    pos = np.stack([_nanmedian(raw[max(0, -(-(t - half_window) // step)):(t + half_window) // step + 1])
                    for t in range(n)])
    flat, t = pos.reshape(n, -1), np.arange(n)
    for j in range(flat.shape[1]):
        ok = np.isfinite(flat[:, j])
        if not ok.any():
            raise ValueError("one hand was never found")
        flat[:, j] = np.interp(t, t[ok], flat[ok, j])
    pos = flat.reshape(pos.shape)
    lo = np.maximum(pos.min((0, 1, 2)) - 60, 0).astype(int)
    hi = (pos.max((0, 1, 2)) + 60).astype(int)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    tip, knuckle = np.zeros((n, 2, 5, 2)), np.zeros((n, 2, 4, 2))
    prev = None

    def flow_at(flow, points):
        got = []
        for x, y in (points - lo).astype(int):
            got.append(flow[max(0, y - 9):max(0, y + 10), max(0, x - 9):max(0, x + 10)].reshape(-1, 2))
        got = np.concatenate(got)
        return np.median(got, 0) if len(got) else np.zeros(2)

    for i, f in _frames(path):
        gray = cv2.cvtColor(f[lo[1]:hi[1], lo[0]:hi[0]], cv2.COLOR_BGR2GRAY)
        if prev is not None:
            flow = dis.calc(prev, gray, None)
            for s in (0, 1):
                p = pos[i - 1, s]
                for k, a in enumerate(TIPS):
                    tip[i, s, k] = flow_at(flow, np.array([p[a] + (p[a - 1] - p[a]) * u for u in (0, .33, .66)]))
                    if k < 4:
                        knuckle[i, s, k] = flow_at(flow, p[a - 3][None])
        prev = gray
    vel = tip - np.median(knuckle, 2)[:, :, None]
    vel[:, 0, :, 0] *= -1
    vel = np.concatenate([vel[:, 1], vel[:, 0, ::-1]], 1)
    return vel, {"hand_found": {"left": float(np.isfinite(raw[:, 1, 0, 0]).mean()),
                                "right": float(np.isfinite(raw[:, 0, 0, 0]).mean())}}


def _count(path):
    import cv2
    cap, n = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2]), 0
    while cap.grab():
        n += 1
    return n


def _nanmedian(a):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, 0)


def tracks_to_motion(tips, knuckles=None):
    """Fingertip tracks (T,10,2) px, optional knuckle tracks (T,10,2) -> velocity for `emissions`."""
    vel = np.diff(tips, axis=0, prepend=tips[:1])
    if knuckles is not None:
        base = np.diff(knuckles, axis=0, prepend=knuckles[:1])
        for hand, four in ((slice(0, 5), slice(0, 4)), (slice(5, 10), slice(6, 10))):
            vel[:, hand] -= np.median(base[:, four], 1)[:, None]
    return np.nan_to_num(vel)


# ---------- aligner ----------

def emissions(vel):
    """(T,10,2) velocity -> (T,10) evidence that finger f is typing at frame t. Fixed formula, no training:
    the finger's smoothed speed, and its ratio to the other fingers of the same hand."""
    s = np.abs(vel).sum(-1)
    s = s / (s.mean(0) + .2)
    p = np.pad(s, ((2, 2), (0, 0)))
    s = sum(p[i:i + len(vel)] for i in range(5)) / 5
    rest = np.zeros_like(s)
    for hand in (slice(0, 5), slice(5, 10)):
        rest[:, hand] = (s[:, hand].sum(1, keepdims=True) - s[:, hand]) / 4
    e = 2 * np.log((s + .2) / (rest + .2)) + np.log(s + .2)
    e[:, SPACE] = np.logaddexp(e[:, 4], e[:, 5])
    e[:, 5] = -30
    return e


def mean_gap(vel, n_keys):
    """Average frames per key over the moving part of the clip."""
    m = np.abs(vel).sum((1, 2))
    active = np.where(m > np.percentile(m, 10) * 3 + 1)[0]
    span = active[-1] - active[0] if len(active) > n_keys else len(m)
    return max(2.5, span / n_keys)


def viterbi(e, fingers, gap, sd=.55, gmin=2, gmax=60):
    """Best monotonic placement of key sequences. e (T,10), fingers (B,N) -> scores (B,), frames (B,N).
    Keys are gmin..gmax frames apart, with a log-normal prior around `gap`."""
    fingers = np.atleast_2d(fingers)
    (b, n), t = fingers.shape, len(e)
    if (n - 1) * gmin >= t:
        raise ValueError("clip too short for this text")
    gaps = np.arange(gmin, min(gmax, t - 1) + 1)
    prior = -np.log(gaps / gap) ** 2 / (2 * sd ** 2) - np.log(gaps / gap)
    score, back = e[:, fingers[:, 0]].T.copy(), np.zeros((b, n, t), np.int16)
    for i in range(1, n):
        c = np.full((len(gaps), b, t), -1e9)
        for j, g in enumerate(gaps):
            c[j, :, g:] = score[:, :t - g] + prior[j]
        best = c.argmax(0)
        back[:, i] = gaps[best]
        score = np.take_along_axis(c, best[None], 0)[0] + e[:, fingers[:, i]].T
    at = np.zeros((b, n), int)
    at[:, -1] = score.argmax(1)
    for i in range(n - 1, 0, -1):
        at[:, i - 1] = at[:, i] - back[np.arange(b), i, at[:, i]]
    return score.max(1), at


# ---------- wrong texts ----------

def _generator_word(words, rng):
    """One word drawn the way index.html does it, including its bias to rare letters."""
    if rng.random() < .5:
        return words[rng.integers(len(words))]
    return max((words[i] for i in rng.integers(len(words), size=4)),
               key=lambda w: sum(c in "qzxjkvbpyg" for c in w))


def decoys(text, n, kind, rng, word_list="english_1k"):
    """Wrong texts with the same number of characters and spaces.
    kind: "words" (new prompt), "order" (same words reordered), "letters" (same letters shuffled)."""
    own, out = text.split(), []
    if kind == "words":
        words = json.loads((ROOT / "words" / f"{word_list}.json").read_text())["words"]
        words = [w.lower() for w in words if w.isalpha() and w.isascii()]
    for _ in range(n * 2000):
        if len(out) == n:
            break
        if kind == "letters":
            pool = iter(rng.permutation([c for c in text if c != " "]))
            new = "".join(c if c == " " else next(pool) for c in text)
        elif kind == "order":
            new = " ".join(rng.permutation(own))
        else:
            new = " ".join(_generator_word(words, rng) for _ in own)
        if len(new) == len(text) and new != text:
            out.append(new)
    return out


def null_test(vel, text, n=500, remap=None, seed=0, other_prompts=()):
    """Compare the true text with wrong ones. Returns {kind: {"p", "z", "better"}}; smallest p is 1/(n+1).
    `other_prompts` have other lengths, so they are compared by score per key (a weaker control)."""
    rng = np.random.default_rng([seed, zlib.crc32(text.encode())])
    e, gap = emissions(vel), mean_gap(vel, len(text))
    true = viterbi(e, text_to_fingers(text, remap), gap)[0][0]
    res = {}
    for kind in ("words", "order", "letters"):
        wrong = decoys(text, n, kind, rng)
        if len(wrong) < 20:
            continue
        s = np.concatenate([viterbi(e, np.array([text_to_fingers(w, remap) for w in wrong[i:i + 50]]), gap)[0]
                            for i in range(0, len(wrong), 50)])
        res[kind] = {"p": float((1 + (s >= true).sum()) / (1 + len(s))),
                     "z": float((true - s.mean()) / (s.std() + 1e-9)), "better": int((s >= true).sum())}
    per_key = [viterbi(e, text_to_fingers(o, remap), mean_gap(vel, len(o)))[0][0] / len(o)
               for o in other_prompts if o != text]
    if per_key:
        res["other_prompts"] = {"rank": int(1 + (np.array(per_key) >= true / len(text)).sum()), "of": len(per_key) + 1}
    return res


def align_text(vel, text, t_ms=None, remap=None):
    """Align text to motion. Returns key_ms (N,), fingers (N,), key_score (N,) and score (total per key).
    key_ms is the centre of the finger's movement, not a measured contact time."""
    f, e = text_to_fingers(text, remap), emissions(vel)
    score, at = viterbi(e, f, mean_gap(vel, len(f)))
    t_ms = np.arange(len(vel)) * 1000 / 30 if t_ms is None else np.asarray(t_ms)
    return {"key_ms": t_ms[at[0]], "fingers": f, "key_score": e[at[0], f], "score": float(score[0] / len(f))}


def frame_times(clip, n):
    """Frame times in ms from the clip's .json, or 30 fps if it has none or the counts disagree."""
    meta = Path(clip).with_suffix(".json")
    ms = json.loads(meta.read_text()).get("frames_ms", []) if meta.exists() else []
    return np.array(ms[:n]) if 0 <= len(ms) - n <= 3 else np.arange(n) * 1000 / 30


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clip")
    ap.add_argument("--text", help="default: the clip's .json")
    ap.add_argument("--tracks", help=".npz with tips (T,10,2), optional knuckles (T,10,2), or vel (T,10,2)")
    ap.add_argument("--save-motion", help="write vel to this .npz")
    ap.add_argument("--decoys", type=int, default=500)
    a = ap.parse_args()
    clip = Path(a.clip)
    text = a.text or json.loads(clip.with_suffix(".json").read_text())["text"]
    if a.tracks:
        z = np.load(a.tracks)
        vel = z["vel"] if "vel" in z else tracks_to_motion(z["tips"], z["knuckles"] if "knuckles" in z else None)
    else:
        vel, info = extract_motion(clip)
        print("hand found in frames:", info["hand_found"])
    if a.save_motion:
        np.savez(a.save_motion, vel=vel)
    r = align_text(vel, text, frame_times(clip, len(vel)))
    for c, ms, f, s in zip(text, r["key_ms"], r["fingers"], r["key_score"]):
        print(f"{ms:8.0f} ms  {c if c != ' ' else '_'}  {'thumb' if f == SPACE else FINGERS[f]:8s} {s:5.1f}")
    print(f"score per key {r['score']:.2f}")
    others = [m["text"] for p in clip.parent.glob("*.json") for m in [json.loads(p.read_text())] if p.stem != clip.stem]
    print(json.dumps(null_test(vel, text, a.decoys, other_prompts=others)))


if __name__ == "__main__":
    os.environ.setdefault("GLOG_minloglevel", "2")
    main()
