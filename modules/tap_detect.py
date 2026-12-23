"""Tap events (time, finger, confidence) from webcam footage of typing on a cushion.

Finger order everywhere: 0-4 L pinky, ring, middle, index, thumb; 5-9 R thumb, index, middle, ring, pinky.
The camera faces the typist and is not mirrored, so the typist's RIGHT hand is on the image LEFT.

    uv run --no-project --python 3.12 --with mediapipe==0.10.21 --with scipy python modules/tap_detect.py clip.mp4
"""
import argparse
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

FINGERS = ["L_pinky", "L_ring", "L_middle", "L_index", "L_thumb",
           "R_thumb", "R_index", "R_middle", "R_ring", "R_pinky"]
THUMBS = (4, 5)
_TIP_LM = [20, 16, 12, 8, 4]
_IMG = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]  # finger index by image position, left to right


def read_times(path, n=None):
    """Frame times in ms from clip start: `frames_ms` of the sidecar JSON if its length fits, else container times."""
    import cv2
    side = os.path.splitext(path)[0] + ".json"
    if n is not None and os.path.exists(side):
        t = np.asarray(json.load(open(side)).get("frames_ms", []), float)
        if 0 <= len(t) - n <= 2:
            return t[:n]
    cap, t = cv2.VideoCapture(path), []
    while cap.grab():
        t.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    return np.asarray(t)


def _fill(v):
    i, g = np.arange(len(v)), np.isfinite(v)
    return np.interp(i, i[g], v[g]) if g.any() else np.zeros(len(v))


def hand_candidates(path):
    """Run MediaPipe on three 180-degree-rotated crops per frame (hands then point up, as it expects).

    Returns a list per frame of (21,2) landmark arrays in full-frame px. Finger names in it are NOT reliable.
    """
    import cv2
    import mediapipe as mp
    cap = cv2.VideoCapture(path)
    W, H = cap.get(3), cap.get(4)
    boxes = [(.20, .40, .83, 1.0), (.23, .40, .52, .92), (.50, .40, .79, .92)]
    boxes = [(int(a * W), int(b * H), int(c * W), int(d * H)) for a, b, c, d in boxes]
    mk = lambda n: mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=n, min_detection_confidence=.2)
    nets, out = [mk(2), mk(1), mk(1)], []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        cand = []
        for (x0, y0, x1, y1), net in zip(boxes, nets):
            c = cv2.cvtColor(cv2.rotate(f[y0:y1, x0:x1], cv2.ROTATE_180), cv2.COLOR_BGR2RGB)
            for h in net.process(c).multi_hand_landmarks or []:
                cand.append((1 - np.array([[q.x, q.y] for q in h.landmark])) * [x1 - x0, y1 - y0] + [x0, y0])
        out.append(cand)


def resolve_fingers(cands, width=1920):
    """Give every frame's landmarks a stable finger order. Returns raw tips (T,10,2) with NaN where missing.

    MediaPipe mirrors a hand or shifts it by one finger in many frames. Non-thumb tips are sorted by x, then a
    shift of -1/0/+1 is chosen to agree with the clip median and, in later passes, with a running median.
    """
    T = len(cands)
    mid = np.median([h[:, 0].mean() for c in cands for h in c if len(c) >= 2] or [width / 2])
    hyp = [[[], []] for _ in range(T)]
    for t, c in enumerate(cands):
        for h in c:
            side = 0 if h[:, 0].mean() < mid else 1           # 0 = image left = right hand
            four = h[[8, 12, 16, 20]]
            four = four[np.argsort(four[:, 0])]
            if side == 0:
                four = four[::-1]                               # index first, pinky last
            if np.min(np.abs(np.diff(four[:, 0]))) < .010 * width:
                continue                                        # two fingers collapsed onto one
            for sh in (0, -1, 1):
                q = np.full((5, 2), np.nan)                     # thumb, index .. pinky
                for j in range(4):
                    if 0 <= j + sh < 4:
                        q[1 + j + sh] = four[j]
                if sh == 0:
                    q[0] = h[4]
                hyp[t][side].append((q, abs(sh)))
    raw = np.full((T, 10, 2), np.nan)
    for side in (0, 1):
        z = [q for t in range(T) for q, s in hyp[t][side] if s == 0]
        if not z:
            continue
        ref = np.repeat(np.nanmedian(z, 0)[None], T, 0)
        for it in range(5):
            got = np.full((T, 5, 2), np.nan)
            for t in range(T):
                best = None
                for q, s in hyp[t][side]:
                    d = np.linalg.norm(q[1:] - ref[t, 1:], axis=1)
                    cost = np.nanmean(np.minimum(d, 90)) + 12 * s
                    if best is None or cost < best[0]:
                        best = (cost, q)
                if best is not None and best[0] < 75:
                    got[t] = best[1]
                    th = [q[0] for q, s in hyp[t][side] if s == 0]
                    th = min(th, key=lambda p: np.linalg.norm(p - ref[t, 0]))
                    got[t, 0] = th if np.linalg.norm(th - ref[t, 0]) < 90 else np.nan
            for j in range(5):
                for a in (0, 1):
                    if np.isfinite(got[:, j, a]).sum() > 5:
                        m = median_filter(_fill(got[:, j, a]), 31)
                        ref[:, j, a] = m if it else .5 * m + .5 * np.nanmedian(got[:, j, a])
        idx = [5, 6, 7, 8, 9] if side == 0 else [4, 3, 2, 1, 0]
        raw[:, idx] = got
    return raw


def scan_hands(path):
    """One pass over the hand area at half size. Returns (flow (T,h,w,2) px/frame, redness (T,h2,w2) uint8, (x0,y0)).

    Flow cells are 4 px, redness (Lab a*) cells are 2 px. Skin separates from this cushion and shirt in a*.
    """
    import cv2
    cap = cv2.VideoCapture(path)
    W, H = int(cap.get(3)), int(cap.get(4))
    x0, y0, x1 = int(.2 * W), int(.40 * H), int(.83 * W)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    out, red, prev = [], [], None
    while True:
        ok, f = cap.read()
        if not ok:
            return np.array(out), np.array(red), (x0, y0)
        c = cv2.resize(f[y0:, x0:x1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        red.append(cv2.GaussianBlur(cv2.cvtColor(c, cv2.COLOR_BGR2LAB)[:, :, 1], (3, 3), 0))
        g = cv2.GaussianBlur(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        F = np.zeros(g.shape + (2,), np.float32) if prev is None else dis.calc(prev, g, None) * 2
        h, w = g.shape[0] // 2 * 2, g.shape[1] // 2 * 2
        out.append(F[:h, :w].reshape(h // 2, 2, w // 2, 2, 2).mean((1, 3)).astype(np.float16))
        prev = g


def skin_tips(red, tips, origin, strip=(50, 116)):
    """Measure each fingertip on the lower edge of the skin mask. Returns tips (T,10,2) px.

    `tips` only says which finger is roughly where. The lower skin edge is cut at the valley between neighbours
    and each finger gets the lowest point of its piece, to sub-pixel. NaN where a finger has no piece of its own.
    """
    import cv2
    T, h, w = red.shape
    th = np.array([cv2.threshold(r, 0, 255, cv2.THRESH_OTSU)[0] for r in red])
    th = gaussian_filter1d(median_filter(th, 15), 5)
    out = np.full((T, 10, 2), np.nan)
    rows = np.arange(h)[:, None]
    for t in range(T):
        m = cv2.morphologyEx((red[t] > th[t]).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        m = np.isin(lab, [i for i in range(1, n) if st[i, 4] > 1500])
        e = np.where(m.any(0), (rows * m).max(0), 0)
        lo, hi = e.astype(int), np.minimum(e.astype(int) + 1, h - 1)
        A, B = red[t][lo, np.arange(w)].astype(float), red[t][hi, np.arange(w)].astype(float)
        edge = np.where(e > 0, e + np.clip((A - th[t]) / np.maximum(A - B, 1), 0, 1), 0)
        edge = median_filter(edge, 5)
        u = np.clip((tips[t, _IMG, 0] - origin[0]) / 2, 0, w - 1).astype(int)
        u = np.maximum.accumulate(u)
        cut = [0] + [u[i] + int(np.argmin(edge[u[i]:u[i + 1] + 1])) for i in range(9)] + [w]
        for i, k in enumerate(_IMG):
            seg = edge[cut[i]:cut[i + 1]]
            if len(seg) >= 8 and seg.max() > 0:
                top = seg >= seg.max() - 2
                out[t, k] = [(cut[i] + np.flatnonzero(top).mean()) * 2 + origin[0], seg[top].mean() * 2 + origin[1]]
        # thumbs hide behind the index finger: read the skin edge in a strip just inside each index fingertip
        for th_k, ix_k, d in ((5, 6, 1), (4, 3, -1)):
            c = (out[t, ix_k, 0] - origin[0]) / 2
            if np.isfinite(c):
                a, b = sorted((int(c + d * strip[0] / 2), int(c + d * strip[1] / 2)))
                a = max(a, 0)
                seg = edge[a:max(b, 1)]
                seg = np.where(seg < (out[t, ix_k, 1] - origin[1]) / 2 - 17, seg, 0)   # drop the index finger itself
                out[t, th_k] = np.nan if not len(seg) or seg.max() <= 0 else \
                    [(a + int(np.argmax(seg))) * 2 + origin[0], seg.max() * 2 + origin[1]]
    return out


def refine_with_flow(raw, flow, origin, cell, gain=.12, iters=3):
    """Integrate optical flow inside each fingertip, pulled to the MediaPipe position `raw` by `gain` per frame."""
    T = len(raw)
    base = np.stack([[median_filter(_fill(raw[:, k, a]), 5) for a in (0, 1)] for k in range(10)]).transpose(2, 0, 1)
    ok = np.isfinite(raw[:, :, :1])
    g = np.where(ok, gain, .03)
    pos = base.copy()
    for _ in range(iters):
        d = np.zeros((T, 10, 2))
        for t in range(1, T):
            for k in range(10):
                u, v = (pos[t - 1, k] - origin) / cell
                a, b = int(np.clip(v - 5, 0, flow.shape[1] - 8)), int(np.clip(u - 3, 0, flow.shape[2] - 7))
                d[t, k] = np.median(flow[t, a:a + 7, b:b + 7].reshape(-1, 2).astype(float), 0)
        fw, bw = base.copy(), base.copy()
        for t in range(1, T):
            fw[t] = (1 - g[t]) * (fw[t - 1] + d[t]) + g[t] * base[t]
        for t in range(T - 2, -1, -1):
            bw[t] = (1 - g[t]) * (bw[t + 1] - d[t + 1]) + g[t] * base[t]
        pos = (fw + bw) / 2
    return pos


def track_tips(path):
    """Built-in motion source. Returns (tips (T,10,2) px, t_ms (T,), seen (T,10) bool).

    MediaPipe names the fingers, optical flow smooths that, the skin edge measures the tip position.
    """
    raw = resolve_fingers(hand_candidates(path))
    flow, red, origin = scan_hands(path)
    rough = refine_with_flow(raw, flow, origin, 4)
    edge = skin_tips(red, rough, origin)
    return clean_edges(edge), read_times(path, len(raw)), np.isfinite(raw[:, :, 0]) & np.isfinite(edge[:, :, 0])


def clean_edges(edge):
    """Fill gaps in skin-edge tips and remove one-frame spikes."""
    return np.stack([[median_filter(_fill(edge[:, k, a]), 3) for a in (0, 1)] for k in range(10)]).transpose(2, 0, 1)


DEFAULTS = dict(win_ms=130.0, common=0.6, level=0.4, refractory_ms=200.0, hand_ms=70.0, thr=20.0,
                thumb_thr=20.0, thumbs=(5,), thumb_competes=True)


def tap_scores(tips, t_ms, win_ms=130.0, common=0.6, level=0.4, **_):
    """Press strength (px) per frame and finger: downward image travel over the last `win_ms`,
    minus `common` x the median travel of the hand's other fingers (fingers of a hand move together),
    plus `level` x how far the tip is below its own 2 s running median (a finger returning home scores less).
    Returns (strength (T,10), y_smooth (T,10), dt_ms).
    """
    dt = float(np.median(np.diff(t_ms)))
    y = gaussian_filter1d(np.asarray(tips, float)[:, :, 1], .6, axis=0)
    n = max(2, int(round(win_ms / dt)))
    past = np.stack([np.concatenate([np.repeat(y[:1], j, 0), y[:len(y) - j]]) for j in range(1, n + 1)])
    travel = y - past.min(0)
    below = np.clip(y - median_filter(y, (int(2000 / dt) | 1, 1)), -60, 60)
    out = np.zeros_like(travel)
    for hand in (range(0, 5), range(5, 10)):
        four = [k for k in hand if k not in THUMBS]
        for k in hand:
            rest = np.median(travel[:, [j for j in four if j != k]], 1)
            if k in THUMBS:
                out[:, k] = travel[:, k] - .5 * rest
            else:
                out[:, k] = travel[:, k] - common * rest + level * below[:, k]
    return out, y, dt


def detect_taps(tips, t_ms, seen=None, **params):
    """Turn fingertip tracks into taps.

    tips (T,10,2) px in the module finger order, t_ms (T,), seen optional (T,10) bool.
    Returns a structured array sorted by time with fields t_ms, finger (0-9), conf (0-1), strength (px).
    A tap is the moment a finger's downward travel ends. Competing fingers of one hand within `hand_ms` are
    reduced to the strongest one. `thr` is the minimum strength; lower it for recall. Pixel values assume 1080p.
    """
    P = {**DEFAULTS, **params}
    s, y, dt = tap_scores(tips, t_ms, **P)
    vy = np.gradient(y, axis=0)
    ev = []
    for k in range(10):
        if k in THUMBS and k not in P["thumbs"]:
            continue
        thr = P["thumb_thr"] if k in THUMBS else P["thr"]
        pk, _ = find_peaks(s[:, k], height=thr, distance=max(1, int(P["refractory_ms"] / dt)), prominence=.5 * thr)
        for p in pk:
            a = max(0, p - int(P["win_ms"] / dt) - 1)
            m = a + int(np.argmax(vy[a:p + 1, k]))     # fastest descent, then the frame where it has mostly stopped
            q = m
            while q < p and vy[q, k] > .4 * vy[m, k]:
                q += 1
            good = 1.0 if seen is None else float(np.mean(seen[max(0, m - 4):q + 2, k]))
            if good >= .5:
                ev.append((t_ms[q], k, s[p, k], s[p, k] / thr, good))
    ev.sort(key=lambda e: -e[3])
    keep = []
    for e in ev:
        if all(abs(e[0] - o[0]) > P["hand_ms"] or (e[1] < 5) != (o[1] < 5)
               or (not P["thumb_competes"] and (e[1] in THUMBS) != (o[1] in THUMBS)) for o in keep):
            keep.append(e)
    keep.sort(key=lambda e: e[0])
    out = np.zeros(len(keep), dtype=[("t_ms", float), ("finger", int), ("conf", float), ("strength", float)])
    for i, (t, k, st, r, good) in enumerate(keep):
        out[i] = (t, k, good * r / (r + 1), st)
    return out


def tap_events(path, tracks=None, **params):
    """Taps for one clip. `tracks` may replace the built-in source: (tips (T,10,2) px, t_ms (T,)[, seen (T,10)])."""
    return detect_taps(*(track_tips(path) if tracks is None else tracks), **params)


def main():
    ap = argparse.ArgumentParser(description="Print tap events of a clip.")
    ap.add_argument("clip")
    ap.add_argument("--tracks", help="npz with arrays tips, t_ms and optionally seen, instead of the built-in tracker")
    ap.add_argument("--save-tracks", help="write the tracks used to this npz")
    ap.add_argument("--thr", type=float, default=DEFAULTS["thr"], help="minimum press strength, px at 1080p")
    a = ap.parse_args()
    if a.tracks:
        z = np.load(a.tracks)
        tr = (z["tips"], z["t_ms"], z["seen"] if "seen" in z else None)
    else:
        tr = track_tips(a.clip)
    if a.save_tracks:
        np.savez(a.save_tracks, tips=tr[0], t_ms=tr[1], **({} if tr[2] is None else {"seen": tr[2]}))
    for e in tap_events(a.clip, tr, thr=a.thr):
        print(f"{e['t_ms']:8.0f} ms  {FINGERS[e['finger']]:9s} conf {e['conf']:.2f}  {e['strength']:.0f} px")


if __name__ == "__main__":
    main()
