"""Detect thumb taps (= space) in a couch-typing clip from the thumb outline, without a pose tracker.

A space is a short dip of the whole thumb: its top edge (against the shirt) and its bottom edge
(against the cushion) both drop. An index finger passing in front only disturbs the bottom edge.

CLI:  python modules/space_detect.py <clip.mp4> [--n-spaces 7] [--min-conf 0.5] [--json]
Needs: numpy, scipy, opencv-python-headless
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, white_tophat
from scipy.signal import find_peaks

# Lengths are in "units": full-frame px / 2 for hands spanning 850 px, scaled by the measured span.
REF_SPAN = 850.0
THUMBS = ("R", "L")  # person's right thumb is image-left when the video is not mirrored


def _skin_channel(bgr):
    """Lab a* (red-green): skin is redder than a neutral cushion or shirt."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 1]


def locate(path, samples=60):
    """Find the gap between the two thumbs. Returns dict(gap_x, top_y, scale, thresh) in full-frame px."""
    cap = cv2.VideoCapture(str(path))
    n, h = int(cap.get(7)), int(cap.get(4))
    y0, frames = int(.45 * h), []
    for k in np.linspace(0, max(n - 2, 0), samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, f = cap.read()
        if ok:
            frames.append(_skin_channel(f))
    cap.release()
    if not frames:
        raise ValueError(f"no frames in {path}")
    a = np.array(frames)
    del frames
    thresh, _ = cv2.threshold(a[:, y0:].reshape(-1, 1), 0, 255, cv2.THRESH_OTSU)
    # start below the face; if that line cuts through the hands (close camera), move up past them
    wide = np.median((a > thresh).sum(2), axis=0) > .02 * a.shape[2]
    while y0 > 0 and wide[y0]:
        y0 -= 1
    a = a[:, y0:]
    occ = (a > thresh).mean(0)
    cols = np.convolve(occ.sum(0), np.ones(9) / 9, "same")
    on = np.where(cols > .25 * np.percentile(cols, 95))[0]
    left, right = np.percentile(on, [1, 99])
    span = right - left
    mid = np.arange(int(left + .35 * span), int(left + .65 * span))
    # thumbs often touch: use the frames where they part (low percentile), not the average
    thick = np.percentile((a > thresh).sum(1), 8, axis=0)
    thick = np.convolve(thick, np.ones(15) / 15, "same")
    gap = int(np.median(mid[thick[mid] <= thick[mid].min() + 1]))
    near = occ[:, gap - int(.04 * span):gap + int(.04 * span)].mean(1)
    top = y0 + int(np.argmax(near > .5 * near.max()))
    return dict(gap_x=gap, top_y=top, scale=float(span / REF_SPAN), thresh=float(thresh))


def thumb_edges(path, loc=None):
    """Per-frame thumb outline. Returns {"R","L"}: (n,2) array of (top, bottom) edge height in units, down = +."""
    loc = loc or locate(path)
    s = loc["scale"]
    x0, x1 = int(loc["gap_x"] - 70 * s), int(loc["gap_x"] + 70 * s)
    y0, y1 = max(0, int(loc["top_y"] - 90 * s)), int(loc["top_y"] + 210 * s)
    cap, out = cv2.VideoCapture(str(path)), {t: [] for t in THUMBS}
    limit = 130  # deeper than this is a fingertip in front, not a thumb
    while True:
        ok, f = cap.read()
        if not ok:
            break
        a = _skin_channel(cv2.resize(f[y0:y1, x0:x1], (70, 150), interpolation=cv2.INTER_AREA))
        m = a > loc["thresh"]
        top = np.argmax(m, 0)
        below = ~m & (np.arange(150)[:, None] > top)
        bot = np.where(below.any(0), np.argmax(below, 0), 150).astype(float)
        top = np.where(m.any(0), top, np.nan).astype(float)
        bot[np.isnan(top) | (bot > limit)] = np.nan
        for t, w in (("R", slice(7, 31)), ("L", slice(39, 63))):
            tt, bb = top[w], bot[w]
            out[t].append((np.nanmedian(tt) if np.isfinite(tt).any() else np.nan,
                           np.nanpercentile(bb, 85) if np.isfinite(bb).any() else np.nan))
    cap.release()
    res = {}
    for t, v in out.items():
        v = np.array(v, float).reshape(-1, 2)
        for c in range(2):
            good = np.isfinite(v[:, c])
            v[:, c] = np.interp(np.arange(len(v)), np.where(good)[0], v[good, c]) if good.any() else 0
        res[t] = median_filter(v, size=(3, 1))
    return res


def dip_signal(edges, fps=30.0, max_s=1.0):
    """(n,) dip size in units: drop of the thumb that comes back up within max_s (a slow drift gives 0)."""
    win = int(round(max_s * fps)) | 1
    top, bot = (white_tophat(edges[:, c], size=win, mode="nearest") for c in (0, 1))
    sig = top * np.clip(bot / 10, 0, 1)  # both edges must move; the top edge sets the size
    return gaussian_filter1d(sig, .05 * fps)


def candidates(sig, edges, t_ms, floor=3.0):
    """All dips, weak ones included: list of dict(t_ms, peak_ms, dip, reach, conf).

    dip = size in units. reach = thumb tip height against this clip's four biggest dips (0 = same contact
    level, negative = stopped short). t_ms is when the dip gets to 80% of its size, peak_ms its lowest point.
    """
    fps = 1000 / np.median(np.diff(t_ms))
    pk, pr = find_peaks(sig, height=floor, prominence=floor, distance=max(1, int(.3 * fps)))
    # thumb edge at the top of the crop within 0.5 s: the hand is still being placed, not tapping
    half, top, bottom = int(.5 * fps), edges[:, 0], edges[:, 1]
    placed = np.array([top[max(0, p - half):p + half + 1].min() >= 8 for p in pk], bool)
    pk, pr = pk[placed], {"prominences": pr["prominences"][placed]}
    if not len(pk):
        return []
    low = np.array([bottom[max(0, p - 3):p + 4].max() for p in pk])
    prom = pr["prominences"]
    reach = low - np.median(low[np.argsort(-prom)[:4]])
    # hand-set on 8 clips of one person: size 5+ needed at full reach, more when the tip stops short
    logit = .75 * (np.minimum(prom, 12) - 5) + .35 * np.clip(reach, -20, 0)
    out = []
    for p, d, r, z in zip(pk, prom, reach, logit):
        k = p
        while k > 0 and sig[k - 1] >= .8 * sig[p] and p - k < .3 * fps:
            k -= 1
        out.append(dict(t_ms=float(t_ms[k]), peak_ms=float(t_ms[p]), dip=float(d), reach=float(r),
                        conf=float(1 / (1 + np.exp(-z)))))
    return out


def detect_spaces(path, t_ms=None, n_spaces=None, min_conf=.5, window_ms=None, loc=None, thumb="R"):
    """Space times for one clip.

    t_ms: frame times (default: the clip's .json, else the video fps). window_ms: (onset, last_move).
    thumb: "R" (this person's), "L" or "auto".
    Returns dict(thumb, blind=[...], assisted=[...]|None, candidates=[...], signal={"R","L"}, t_ms, loc).
    `blind` never uses n_spaces. `assisted` is the n_spaces most confident dips.
    """
    loc = loc or locate(path)
    edges = thumb_edges(path, loc)
    n = len(edges["R"])
    side = Path(path).with_suffix(".json")
    if t_ms is None and side.exists():
        t_ms = json.loads(side.read_text()).get("frames_ms")
    if t_ms is None or len(t_ms) < n:
        cap = cv2.VideoCapture(str(path))
        t_ms = np.arange(n) * 1000 / (cap.get(5) or 30)
    t_ms = np.asarray(t_ms, float)[:n]
    fps = 1000 / np.median(np.diff(t_ms))
    sig = {t: dip_signal(edges[t], fps) for t in THUMBS}
    cand = {t: candidates(sig[t], edges[t], t_ms) for t in THUMBS}
    if window_ms:
        cand = {t: [c for c in v if window_ms[0] <= c["t_ms"] <= window_ms[1]] for t, v in cand.items()}
    if thumb == "auto":  # unreliable when a clip has few taps
        thumb = max(THUMBS, key=lambda t: sum(c["conf"] for c in cand[t]))
    c = cand[thumb]
    best = None
    if n_spaces is not None:
        best = sorted(sorted(c, key=lambda q: -q["conf"])[:n_spaces], key=lambda q: q["t_ms"])
    return dict(thumb=thumb, blind=[q for q in c if q["conf"] >= min_conf], assisted=best,
                candidates=c, all_candidates=cand, signal=sig, edges=edges, t_ms=t_ms, loc=loc)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clip")
    ap.add_argument("--n-spaces", type=int)
    ap.add_argument("--min-conf", type=float, default=.5)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    r = detect_spaces(a.clip, n_spaces=a.n_spaces, min_conf=a.min_conf)
    keep = {k: r[k] for k in ("thumb", "blind", "assisted", "loc")}
    if a.json:
        print(json.dumps(keep))
        return
    print(f"thumb {r['thumb']}  blind: {len(r['blind'])} spaces")
    for name in ("blind", "assisted"):
        for q in keep[name] or []:
            print(f"  {name:8s} {q['t_ms']:8.0f} ms  conf {q['conf']:.2f}  dip {q['dip']:.1f}")


if __name__ == "__main__":
    main()
