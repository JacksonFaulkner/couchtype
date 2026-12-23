"""21-point hand tracks from a couch typing clip. See landmarks.md.

  uv run --no-project --python 3.12 --with mediapipe==0.10.21 --with opencv-python-headless \
      --with onnxruntime python modules/landmarks.py <clip.mp4> [--out t.npz] [--overlay o.mp4]
"""
import argparse
import hashlib
import io
import json
import os
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(3)
CACHE = Path(os.environ.get("COUCH_MODELS", Path.home() / ".cache" / "couch_typing"))
MODELS = {  # name: (url, sha256 of the download, member to take out of a zip)
    "rtm": ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
            "rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip",
            "45c9e1aa21b8fe33859973c49bce4647645d312e7a226e398a42f9137d44a56d", "end2end.onnx"),
    "distill": ("https://huggingface.co/tasmulaev/rtmpose-m-distill/resolve/main/onnx/"
                "rtmpose-m-distill-256x256.onnx", "6d50664e566fffee41a090c98f75e893b50846a753b802dbf5e2072a8dfd7784", None),
    "mediapipe": ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
                  "float16/1/hand_landmarker.task", "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1", None),
}
# Hand 0 is the typist's LEFT hand (image RIGHT), hand 1 the typist's RIGHT hand (image LEFT).
WRIST, THUMB, INDEX, MIDDLE, RING, PINKY = 0, 4, 8, 12, 16, 20
TIPS = [(0, PINKY), (0, RING), (0, MIDDLE), (0, INDEX), (0, THUMB),
        (1, THUMB), (1, INDEX), (1, MIDDLE), (1, RING), (1, PINKY)]
BONES = [(0, 1), (1, 2), (2, 3), (3, 4)] + [
    b for k in (5, 9, 13, 17) for b in ((0, k), (k, k + 1), (k + 1, k + 2), (k + 2, k + 3))]
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
VIEWS = [(1.3, 0), (1.5, 0), (1.3, 15), (1.3, -15), (1.3, 180)]  # crop scale, rotation in degrees


def model_path(name):
    """Local path of a model, downloaded once (66 MB for all three) and checked by hash."""
    url, sha, member = MODELS[name]
    path = CACHE / f"{name}{'.onnx' if member else Path(url).suffix}"
    if not path.exists():
        data = urllib.request.urlopen(url, timeout=120).read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise RuntimeError(f"unexpected contents for {url}")
        if member:
            z = zipfile.ZipFile(io.BytesIO(data))
            data = z.read(next(n for n in z.namelist() if n.endswith(member)))
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return str(path)


def frames(clip):
    """Yield BGR frames one at a time."""
    cap = cv2.VideoCapture(str(clip))
    while True:
        ok, img = cap.read()
        if not ok:
            return
        yield img


def frame_times(clip, n):
    """Time of each of n decoded frames in ms. The recorder's list is one longer than the video."""
    meta = Path(clip).with_suffix(".json")
    if meta.exists():
        t = np.array(json.loads(meta.read_text())["frames_ms"], float)
        if n <= len(t) <= n + 2:
            return t[:n]
    cap, t = cv2.VideoCapture(str(clip)), []
    while cap.grab():
        t.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    return np.array(t[:n])


def _running_median(x, r):
    return np.array([np.median(x[max(0, i - r):i + r + 1], axis=0) for i in range(len(x))])


def locate_hands(clip, step=8):
    """Coarse pass with MediaPipe: box[T,2,3] = centre x, centre y, size; inner[T,2] = x of each index finger."""
    import mediapipe as mp
    v = mp.tasks.vision
    det = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path("mediapipe")), num_hands=2,
        min_hand_detection_confidence=0.2, min_hand_presence_confidence=0.2))
    at, rows, n = [], [], 0
    for img in frames(clip):
        n += 1
        if (n - 1) % step:
            continue
        H, W = img.shape[:2]
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        hs = sorted((np.array([[p.x * W, p.y * H] for p in h]) for h in res.hand_landmarks),
                    key=lambda q: -q[:, 0].mean())
        if len(hs) != 2 or hs[0][:, 0].mean() - hs[1][:, 0].mean() < 0.1 * W:
            continue  # missed a hand, or found the same one twice
        row = []
        for h, q in enumerate(hs):
            lo, hi = q.min(0), q.max(0)
            fingers = q[[6, 18], 0]  # MediaPipe sometimes mirrors a hand, so take whichever side is inner
            row.append([*(lo + hi) / 2, max(hi - lo), fingers.min() if h == 0 else fingers.max()])
        at.append(n - 1)
        rows.append(row)
    if not rows:
        raise RuntimeError(f"no frame with two hands in {clip}")
    rows = _running_median(np.array(rows), 2)
    out = np.stack([[np.interp(np.arange(n), at, rows[:, h, k]) for k in range(4)] for h in (0, 1)]).transpose(2, 0, 1)
    out[:, :, 2] = np.median(out[:, :, 2], axis=0) * 1.1  # a fixed size keeps the crop scale from jittering
    return out[:, :, :3], out[:, :, 3]


def seam(img, inner, y0, y1, keep, prior=None):
    """Column of the line that parts the two thumbs, for each image row, by cheapest top-to-bottom path.

    Skin is expensive to cross, dark creases and background are cheap. The line stays `keep` px from each index finger.
    """
    xl, xr = inner[1] + keep, inner[0] - keep  # the notch between a thumb and its own index is also thin
    if xr - xl < 20:
        xl, xr = (xl + xr) / 2 - 10, (xl + xr) / 2 + 10
    xl, xr = int(xl), int(xr)
    y0, y1 = int(max(y0, 0)), int(min(y1, img.shape[0]))
    lab = cv2.cvtColor(cv2.GaussianBlur(img[y0:y1, xl:xr], (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    red, light = lab[..., 1] - 128, lab[..., 0]
    crease = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, np.ones((1, 15), np.uint8))
    skin = np.clip((red - 8) / 12, 0, 1) * np.clip(1 - crease / 25, 0.1, 1)
    x = np.arange(xr - xl)
    mid, width = ((xr - xl) / 2, (xr - xl) / 2) if prior is None else (prior - xl, 30.0)
    cost = skin + 0.02 + 0.15 * np.minimum(((x - mid) / width) ** 2, 4)
    acc, back = cost.copy(), np.zeros(cost.shape, int)
    for r in range(1, len(cost)):
        p = np.pad(acc[r - 1], 1, constant_values=1e9)
        opts = np.stack([p[1:-1], p[:-2] + 0.1, p[2:] + 0.1])
        k = opts.argmin(0)
        back[r] = x + np.array([0, -1, 1])[k]
        acc[r] += opts.min(0)
    path = np.empty(len(cost), int)
    path[-1] = acc[-1].argmin()
    for r in range(len(cost) - 1, 0, -1):
        path[r - 1] = back[r][path[r]]
    full = np.full(img.shape[0], path[0] + xl)
    full[y0:y1], full[y1:] = path + xl, path[-1] + xl
    return full


def _session(name):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    return ort.InferenceSession(model_path(name), opts, providers=[
        ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}), "CPUExecutionProvider"])


def _decode(s):
    """Sub-pixel peak position (crop px) and height of SimCC scores[..., 512]."""
    k = np.clip(s.argmax(-1)[..., None] + np.arange(-6, 7), 0, s.shape[-1] - 1)
    w = np.clip(np.take_along_axis(s, k, -1), 0, None) ** 2 + 1e-12
    return (w * k).sum(-1) / w.sum(-1) / 2, s.max(-1)


def predict_views(clip, log=lambda *_: None):
    """Every model on every view of both hands: P[T,2,V,21,3] (x, y, score) and the seam x[T] at thumb height."""
    box, inner = locate_hands(clip)
    top, bot = box[:, :, 1].mean(1) - 0.33 * box[:, :, 2].mean(1), box[:, :, 1].mean(1) + 0.15 * box[:, :, 2].mean(1)
    keep = 0.13 * box[0, :, 2].mean()
    at = np.arange(0, len(box), 4)
    rough = [np.median(seam(im, inner[i], top[i], bot[i], keep)[int(top[i]):int(bot[i])])
             for i, im in enumerate(frames(clip)) if i % 4 == 0]
    rough = np.interp(np.arange(len(box)), at, _running_median(np.array(rough), 2))
    sess = [_session("rtm"), _session("distill")]
    P, cut = [], []
    for i, img in enumerate(frames(clip)):
        s = seam(img, inner[i], top[i], bot[i], keep, rough[i])
        cut.append(np.median(s[int(top[i]):int(bot[i])]))
        right = np.arange(img.shape[1]) > s[:, None]
        X, Ms = [], []
        for h in (0, 1):
            own = np.where((right if h == 0 else ~right)[..., None], img, np.uint8(110))
            cx, cy, size = box[i, h]
            for scale, deg in VIEWS:
                M = cv2.getRotationMatrix2D((cx, cy), deg, 256 / (size * scale))
                M[:, 2] += 128 - np.array([cx, cy])
                crop = cv2.warpAffine(own, M, (256, 256), flags=cv2.INTER_LINEAR, borderValue=(110, 110, 110))
                X.append(((crop[:, :, ::-1] - MEAN) / STD).transpose(2, 0, 1))
                Ms.append(M)
        X, out = np.array(X, np.float32), []
        for m in sess:
            sx, sy = m.run(None, {"input": X})
            (x, px), (y, py) = _decode(sx), _decode(sy)
            xy = np.stack([(np.stack([x[j], y[j]], 1) - M[:, 2]) @ np.linalg.inv(M[:, :2]).T for j, M in enumerate(Ms)])
            out.append(np.concatenate([xy, np.minimum(px, py)[..., None]], -1).reshape(2, len(VIEWS), 21, 3))
        P.append(np.concatenate(out, 1))
        if i % 100 == 0:
            log(f"{i} frames")
    return np.array(P), np.array(cut)


def misplaced(P, free=0.75, window=15):
    """How far each candidate joint lies outside its usual place on the hand: [T,2,V,21], 0 = plausible.

    The usual place comes from views whose fingers are in anatomical order, so a view that puts the
    little finger on the thumb cannot vote. Units are palm widths beyond `free`, which taps stay inside.
    """
    out = np.zeros(P.shape[:-1])
    for h in (0, 1):
        q = P[:, h, :, :, :2].astype(float)
        x = q[..., 0] * (1 if h == 0 else -1)  # thumb to little finger now runs left to right
        ok = (np.diff(x[..., [5, 9, 13, 17]], axis=-1) > 0).all(-1) & (np.diff(x[..., [4, 8, 12, 16, 20]], axis=-1) > 0).all(-1)
        if ok.any(1).sum() < 30:
            continue
        good = np.where(ok[..., None, None], q, np.nan)
        seen = np.flatnonzero(ok.any(1))
        frame = np.nanmedian(good[seen], axis=1)
        palm = frame[:, [5, 9, 13, 17]]
        size = np.median(np.linalg.norm(palm[:, 0] - palm[:, 3], axis=-1))
        centre = _running_median(palm.mean(1), window)
        usual = np.median(frame - centre[:, None], axis=0)
        at = np.stack([np.interp(np.arange(len(q)), seen, c) for c in centre.T], 1)
        d = np.linalg.norm(q - (at[:, None] + usual)[:, None], axis=-1) / size
        out[:, h] = np.maximum(d - free, 0)
    return out


def fuse(P, sigma=12.0, pull=0.35, reach=40.0, place=15.0):
    """Merge views into xy[T,2,21,2] and agreement[T,2,21] in 0..1.

    Per joint, a best path over time picks which cluster of views to believe, then that cluster is
    averaged within the frame. Positions are never averaged over time, so taps keep their size.
    Candidates far from the joint's usual place cost extra and get little weight (see misplaced).
    """
    X, s = P[..., :2].transpose(0, 1, 3, 2, 4), np.clip(P[..., 2], 0.02, 1).transpose(0, 1, 3, 2)
    off = misplaced(P).transpose(0, 1, 3, 2)
    s = s * np.exp(-place * off) + 1e-9
    d = np.linalg.norm(X[..., :, None, :] - X[..., None, :, :], axis=-1)
    support = (np.exp(-d ** 2 / (2 * sigma ** 2)) * s[..., None, :]).sum(-1) / s.sum(-1, keepdims=True)
    unary = -np.log(support + 1e-3) + place * np.minimum(off, 1)
    acc, back = unary[0], np.zeros(unary.shape, int)
    for t in range(1, len(X)):
        hop = np.linalg.norm(X[t][:, :, :, None] - X[t - 1][:, :, None, :], axis=-1)
        c = acc[:, :, None, :] + pull * np.minimum(hop / reach, 4)
        back[t], acc = c.argmin(-1), c.min(-1) + unary[t]
    k = np.zeros(unary.shape[:-1], int)
    k[-1] = acc.argmin(-1)
    for t in range(len(X) - 1, 0, -1):
        k[t - 1] = np.take_along_axis(back[t], k[t][..., None], -1)[..., 0]
    c = np.take_along_axis(X, k[..., None, None], 3)
    for _ in range(3):
        w = s * np.exp(-np.linalg.norm(X - c, axis=-1) ** 2 / (2 * sigma ** 2))
        c = ((w[..., None] * X).sum(3) / w.sum(3)[..., None])[..., None, :]
    raw = np.clip(P[..., 2], 0.02, 1).transpose(0, 1, 3, 2)
    return c[..., 0, :], w.sum(-1) / raw.sum(-1)  # rejected views still count as disagreement


def repair(xy, conf, jump=35.0, longest=3):
    """Bridge spikes of at most `longest` frames that leave and come back, only where views disagree.

    Returns the repaired track and a bool mask of bridged points, whose confidence should be read as 0.
    """
    xy, fixed = xy.copy(), np.zeros(conf.shape, bool)
    for n in range(1, longest + 1):
        for t in range(1, len(xy) - n):
            a, b, mid = xy[t - 1], xy[t + n], xy[t:t + n]
            line = a + (b - a) * (np.arange(1, n + 1)[:, None, None, None] / (n + 1))
            off = np.linalg.norm(mid - line, axis=-1).min(0)
            bad = (off > jump) & (off > 3 * np.linalg.norm(b - a, axis=-1)) & (conf[t:t + n].max(0) < 0.6)
            mid[:, bad] = line[:, bad]
            fixed[t:t + n][:, bad] = True
    return xy, fixed


def track(clip, log=lambda *_: None):
    """Track both hands. Returns a dict:

    t_ms[T]; xy[T,2,21,2] image px (hand 0 = typist's left); conf[T,2,21] 0..1; fixed[T,2,21] bridged;
    tips[T,10,2] and tip_conf[T,10] in the shared finger order; seam_x[T]; views[T,2,V,21,3].
    """
    P, cut = predict_views(clip, log)
    xy, agree = fuse(P)
    xy, fixed = repair(xy, agree)
    conf = np.where(fixed, 0.0, agree * np.clip(np.median(P[..., 2], axis=2) / 0.6, 0, 1))
    h, j = np.array(TIPS).T
    return dict(t_ms=frame_times(clip, len(P)), xy=xy, conf=conf, fixed=fixed, tips=xy[:, h, j],
                tip_conf=conf[:, h, j], seam_x=cut, views=P.astype(np.float32))


def draw(img, xy, conf=None):
    """Copy of img with both skeletons; tips with confidence under 0.4 are drawn hollow."""
    img = img.copy()
    colours = [(0, 255, 255), (0, 255, 0), (255, 0, 255), (255, 160, 0), (0, 80, 255)]
    for h in (0, 1):
        for a, b in BONES:
            cv2.line(img, *(tuple(int(v) for v in xy[h, k]) for k in (a, b)), colours[(b - 1) // 4], 2, cv2.LINE_AA)
        for f in range(5):
            ok = conf is None or conf[h, 4 * f + 4] >= 0.4
            cv2.circle(img, tuple(int(v) for v in xy[h, 4 * f + 4]), 7, colours[f], -1 if ok else 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--out", help="save the track as .npz")
    ap.add_argument("--overlay", help="save a video with the skeletons drawn on")
    a = ap.parse_args()
    r = track(a.clip, log=print)
    step = np.linalg.norm(np.diff(r["tips"], axis=0), axis=-1)
    print(f"{len(r['t_ms'])} frames, {r['fixed'].any((1, 2)).sum()} with a bridged point")
    for k, name in enumerate("Lp Lr Lm Li Lt Rt Ri Rm Rr Rp".split()):
        print(f"{name}: conf median {np.median(r['tip_conf'][:, k]):.2f}, under 0.4 in "
              f"{(r['tip_conf'][:, k] < 0.4).mean():.1%} of frames, steps over 50 px: {(step[:, k] > 50).sum()}")
    if a.out:
        np.savez_compressed(a.out, **r)
    if a.overlay:
        out = None
        for i, img in enumerate(frames(a.clip)):
            out = out or cv2.VideoWriter(a.overlay, cv2.VideoWriter_fourcc(*"mp4v"), 30, img.shape[1::-1])
            out.write(draw(img, r["xy"][i], r["conf"][i]))
        out.release()


if __name__ == "__main__":
    main()
