"""Fixed-size, stabilised crops of the typist's left and right hand.

The crop window does not follow the hand frame by frame. It is constant within a segment, and a new
segment starts only if the hand relocates by about half a palm width for over a second. Finger taps and row
reaches therefore stay visible as motion inside the crop. One scale per clip maps the palm width
(index to pinky knuckle) to PALM_PX, which is what absorbs camera distance.

    r = crop_hands("clip.mp4")
    r["crops"][1]                   # user's right hand, (frames, H, W) uint8 grey
    to_crop(xy, r["M"][1])          # (frames, ..., 2) image pixels -> crop pixels
    to_frame(uv, r["M"][1])         # and back

CLI: python modules/hand_crop.py <clip.mp4> [more.mp4 ...] [--cache DIR] [--preview DIR] [--scale 0.75]
--cache writes DIR/<session>_<clip>.npz per clip; read it back with load_cache(path), which returns the
same dict as crop_hands. Discarded clips and clips already in DIR are skipped.
Needs: mediapipe==0.10.21, opencv-python-headless, numpy (Python 3.12).
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

HANDS = ("left", "right")       # the user's own hands; axis 0 of every output
KNUCKLES = [5, 9, 13, 17]       # index..pinky MCP: these move least in a tap
PALM_PX = 160                   # palm width inside the crop
SIZE = (448, 448)               # crop H, W; fits a hand laid flat as well as curled fingers
KNUCKLE_AT = (0.5, 0.22)        # where the knuckle centre sits, as a fraction of W, H
RELOCATE = 0.5                  # palm widths of sustained drift that start a new segment


def _hands(net, rgb, x0=0):
    """One MediaPipe call: ((k,21,2) pixels, (k,) labelled 'Right'), x shifted by x0."""
    r = net.process(np.ascontiguousarray(rgb))
    l = [[(p.x * rgb.shape[1] + x0, p.y * rgb.shape[0]) for p in h.landmark] for h in r.multi_hand_landmarks or []]
    b = [h.classification[0].label == "Right" for h in r.multi_handedness or []]
    return np.array(l, float).reshape(-1, 21, 2), np.array(b, bool)


def detect(path, every=4):
    """Run MediaPipe Hands independently on every n-th frame.

    Returns (idx, lms, labels, t_ms, n): lms is a list of (k,21,2) pixel arrays, labels of (k,) bool
    arrays (True where MediaPipe says 'Right'), t_ms the time of every frame from clip start."""
    import mediapipe as mp
    idx, lms, labels, t_ms, i = [], [], [], [], 0
    cap = cv2.VideoCapture(str(path))
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=4, model_complexity=1,
                                  min_detection_confidence=0.3) as net:
        while cap.grab():
            t_ms.append(cap.get(cv2.CAP_PROP_POS_MSEC))
            if i % every == 0:
                ok, f = cap.retrieve()
                if ok:
                    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                    l, b = _hands(net, rgb)
                    if len(l):                              # a hand missing: look again beside the one we have
                        c, w = l[:, KNUCKLES, 0].mean(1), np.linalg.norm(l[:, 5] - l[:, 17], axis=-1).max()
                        if np.ptp(c) < w:
                            for x0, x1 in ((0, c.min() - 0.9 * w), (c.max() + 0.9 * w, f.shape[1])):
                                x0, x1 = int(max(x0, 0)), int(min(x1, f.shape[1]))
                                if x1 - x0 > 1.5 * w:
                                    l2, b2 = _hands(net, rgb[:, x0:x1], x0)
                                    l, b = np.concatenate([l, l2]), np.concatenate([b, b2])
                    idx.append(i)
                    lms.append(l)
                    labels.append(b)
            i += 1
    cap.release()
    if not i:
        raise ValueError(f"no frames decoded from {path}")
    return np.array(idx), lms, labels, np.array(t_ms) - t_ms[0], i


def assign(lms, labels, mirrored=False):
    """Give each detection to a hand by image position, not by MediaPipe's label.

    In an unmirrored clip of someone facing the camera, the image-left hand is their right hand.
    Returns (tracks, palm): tracks is (samples, 2, 21, 2) with NaN where missing, order left, right."""
    allw = [np.linalg.norm(l[:, 5] - l[:, 17], axis=-1) for l in lms]
    flat = np.concatenate(allw) if allw else np.array([])
    out = np.full((len(lms), 2, 21, 2), np.nan)
    if not len(flat):
        return out, np.nan
    palm = np.percentile(flat, 60)
    cent = [l[:, KNUCKLES].mean(1) for l in lms]
    pairs = np.array([(c[np.argmin(c[:, 0])], c[np.argmax(c[:, 0])]) for c in cent
                      if len(c) > 1 and np.ptp(c[:, 0]) > palm])
    if len(pairs) >= 3:
        ref = np.median(pairs, 0)                            # image-left, image-right
    else:                                                    # one hand only: fall back on the label
        c, lab = np.concatenate(cent), np.concatenate(labels)
        ref = np.full((2, 2), np.inf)
        side = int(np.mean(lab) > 0.5)                       # 'Right' label = image-right when unmirrored
        ref[side] = np.median(c, 0)
    for k, (l, c) in enumerate(zip(lms, cent)):
        if len(c):
            d = np.linalg.norm(c[:, None] - ref[None], axis=-1)
            own = d.argmin(1)
            for s in (0, 1):
                j = np.where((own == s) & (d[:, s] < 2 * palm))[0]
                if len(j):
                    out[k, s] = l[j[d[j, s].argmin()]]
    return (out if mirrored else out[:, ::-1]), palm


def palm_width(tracks):
    """Clip-level palm width in image pixels.

    Per hand it takes the 75th percentile, because bad fits collapse the knuckle row and only ever
    shrink it, then averages the hands."""
    w = np.linalg.norm(tracks[:, :, 5] - tracks[:, :, 17], axis=-1)
    q = [np.nanpercentile(w[:, h], 75) for h in (0, 1) if np.isfinite(w[:, h]).sum() >= 3]
    return float(np.mean(q)) if q else np.nan


def segments(centre, t, palm, win_ms=2000, min_ms=1000):
    """Piecewise-constant anchor for one hand: list of (start_sample, end_sample, (x, y))."""
    good = np.isfinite(centre[:, 0])
    if good.sum() < 3:
        return []
    c = np.stack([np.interp(t, t[good], centre[good, k]) for k in (0, 1)], 1)
    med = np.array([np.median(c[np.abs(t - x) <= win_ms / 2], 0) for x in t])
    segs, a = [], 0
    while a < len(t):
        b, away = a + 1, None
        while b < len(t):
            if np.linalg.norm(med[b] - np.median(med[a:b], 0)) > RELOCATE * palm:
                away = b if away is None else away
                if t[b] - t[away] >= min_ms:
                    break
            else:
                away = None
            b += 1
        end = away if b < len(t) else len(t)
        segs.append((a, end, np.median(c[a:end][good[a:end]] if good[a:end].any() else c[a:end], 0)))
        a = end
    return segs


def transforms(tracks, idx, t_ms, scale=None):
    """Per-frame 2x3 image-to-crop matrices. Returns (M (2,frames,2,3), seg (2,frames), scale)."""
    n = len(t_ms)
    M, seg = np.full((2, n, 2, 3), np.nan), np.full((2, n), -1)
    palm = palm_width(tracks) if scale is None else PALM_PX / scale
    if not np.isfinite(palm):
        return M, seg, np.nan
    s = PALM_PX / palm
    at = np.array([KNUCKLE_AT[0] * SIZE[1], KNUCKLE_AT[1] * SIZE[0]])
    for h in (0, 1):
        cs = segments(tracks[:, h][:, KNUCKLES].mean(1), t_ms[idx], palm)
        for k, (a, b, xy) in enumerate(cs):
            lo, hi = (0 if k == 0 else idx[a]), (idx[b] if k + 1 < len(cs) else n)
            M[h, lo:hi] = np.column_stack([np.eye(2) * s, at - s * xy])
            seg[h, lo:hi] = k
    return M, seg, float(s)


def to_crop(xy, M):
    """Map image points (frames, ..., 2) to crop pixels with M (frames, 2, 3)."""
    xy = np.asarray(xy, float)
    e = (slice(None),) + (None,) * (xy.ndim - 2)
    return np.einsum("f...ij,f...j->f...i", M[:, :, :2][e], xy) + M[:, :, 2][e]


def to_frame(uv, M):
    """Inverse of to_crop."""
    uv = np.asarray(uv, float)
    e = (slice(None),) + (None,) * (uv.ndim - 2)
    return np.einsum("f...ij,f...j->f...i", np.linalg.inv(M[:, :, :2])[e], uv - M[:, :, 2][e])


def render(path, M, color=False):
    """Second pass over the clip: warp every frame. Returns (2, frames, H, W[, 3 BGR]) uint8."""
    n = M.shape[1]
    out = np.zeros((2, n, *SIZE) + ((3,) if color else ()), np.uint8)
    cap = cv2.VideoCapture(str(path))
    for i in range(n):
        ok, f = cap.read()
        if not ok:
            break
        f = f if color else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        s = np.nanmax(M[:, i, 0, 0]) if np.isfinite(M[:, i]).any() else 1
        if s < 0.95:                                         # shrinking: blur first so the weave does not alias
            f = cv2.GaussianBlur(f, (0, 0), 0.5 * np.sqrt(s ** -2 - 1))
        for h in (0, 1):
            m = M[h, i]
            if np.isfinite(m).all():
                out[h, i] = cv2.warpAffine(f, m, SIZE[::-1], flags=cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REPLICATE)
    cap.release()
    return out


def crop_hands(path, scale=None, every=4, color=False, mirrored=False, pixels=True):
    """Find both hands and cut stabilised crops.

    scale: force image-to-crop scale, e.g. the median over a session's clips, so they match exactly.
    Returns a dict; axis 0 of crops, M, seg, ok is the user's (left, right) hand:
      crops (2,F,H,W) uint8 | None      M (2,F,2,3) image->crop     seg (2,F) segment id, -1 = no hand
      ok (2,F) hand detected within 2 samples and inside the crop, thumb tip ignored
      t_ms (F,)     scale     idx, tracks (S,2,21,2): raw MediaPipe samples, finger identity NOT reliable
      warnings: list of strings. Check it: a missing hand gives NaN in M and black crops, not an error."""
    idx, lms, labels, t_ms, n = detect(path, every)
    tracks, _ = assign(lms, labels, mirrored)
    M, seg, s = transforms(tracks, idx, t_ms, scale)
    ok, warn = np.zeros((2, n), bool), []
    for h, name in enumerate(HANDS):
        # The thumb tip is skipped: MediaPipe often puts it on the other hand.
        uv = np.delete(to_crop(tracks[:, h], M[h, idx]), 4, axis=1)
        with np.errstate(invalid="ignore"):
            inside = ((uv >= 0) & (uv < np.array(SIZE[::-1]))).all((1, 2))
        near = np.abs(np.arange(n)[:, None] - idx[None])
        ok[h] = ((near <= 2 * every) & inside[None]).any(1)
        found = np.isfinite(tracks[:, h, 0, 0]).mean()
        if seg[h].max() < 0:
            warn.append(f"{name} hand not found")
        elif found < 0.8:
            warn.append(f"{name} hand found in only {found:.0%} of sampled frames")
        if seg[h].max() > 0:
            warn.append(f"{name} hand relocated: {seg[h].max() + 1} segments, crop jumps between them")
        if seg[h].max() >= 0 and ok[h].mean() < 0.8:
            warn.append(f"{name} hand fully inside its crop in only {ok[h].mean():.0%} of frames")
    return dict(crops=render(path, M, color) if pixels else None, M=M, seg=seg, ok=ok, t_ms=t_ms,
                scale=s, idx=idx, tracks=tracks, warnings=warn)


def save_cache(r, path, quality=95):
    """Write a crop_hands result to one .npz. Crops are stored as JPEGs, so they are slightly lossy."""
    enc = [cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].ravel()
           for hand in r["crops"] for im in hand]
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as fh:                              # rename last, so a killed run leaves no bad file
        np.savez(fh, jpg=np.concatenate(enc), jpg_end=np.cumsum([len(e) for e in enc]),
                 shape=r["crops"].shape, **{k: v for k, v in r.items() if k != "crops"})
    os.replace(tmp, path)


def load_cache(path, pixels=True):
    """Read a save_cache file back into the crop_hands dict (crops is None if pixels=False)."""
    with np.load(path) as z:
        r = {k: z[k] for k in ("M", "seg", "ok", "t_ms", "idx", "tracks")}
        r.update(scale=float(z["scale"]), warnings=[str(w) for w in z["warnings"]], crops=None)
        if pixels:
            jpg, end, shape = z["jpg"], z["jpg_end"], tuple(z["shape"])
            out = np.empty((shape[0] * shape[1], *shape[2:]), np.uint8)
            flag = cv2.IMREAD_COLOR if len(shape) == 5 else cv2.IMREAD_GRAYSCALE
            for i, (a, b) in enumerate(zip(np.r_[0, end[:-1]], end)):
                out[i] = cv2.imdecode(jpg[a:b], flag)
            r["crops"] = out.reshape(shape)
    return r


def preview(r, path, cols=6):
    """Contact sheet: user's right hand (image-left) on the top row, left hand below."""
    f = np.linspace(0, r["crops"].shape[1] - 1, cols).astype(int)
    cv2.imwrite(str(path), np.vstack([np.hstack(r["crops"][h][f]) for h in (1, 0)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--cache", help="folder for one .npz per clip")
    ap.add_argument("--preview", help="folder for one contact sheet per clip")
    ap.add_argument("--scale", type=float)
    ap.add_argument("--color", action="store_true")
    a = ap.parse_args()
    cv2.setNumThreads(2)
    for d in filter(None, (a.cache, a.preview)):
        os.makedirs(d, exist_ok=True)
    for clip in map(Path, a.clips):
        name = f"{clip.resolve().parent.name}_{clip.stem}"
        side = clip.with_suffix(".json")
        dst = a.cache and Path(a.cache) / f"{name}.npz"
        if side.exists() and json.loads(side.read_text()).get("discarded") or dst and dst.exists():
            print(json.dumps(dict(clip=name, skipped=True)), flush=True)
            continue
        t0 = time.time()
        r = crop_hands(clip, scale=a.scale, color=a.color)
        if dst:
            save_cache(r, dst)
        if a.preview:
            preview(r, Path(a.preview) / f"{name}.jpg")
        print(json.dumps(dict(clip=name, frames=len(r["t_ms"]), scale=round(r["scale"], 4),
                              segments=(r["seg"].max(1) + 1).tolist(), ok=r["ok"].mean(1).round(3).tolist(),
                              warnings=r["warnings"], seconds=round(time.time() - t0, 1),
                              cache_mb=round(dst.stat().st_size / 1e6, 1) if dst else None)), flush=True)


if __name__ == "__main__":
    main()
