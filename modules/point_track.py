"""Long-range point tracks of fingertips and knuckles in a couch typing clip. See point_track.md.

  uv run --no-project --python 3.12 --with 'torch>=2.9' --with mediapipe==0.10.21 --with opencv-python-headless \
      --with certifi --with git+https://github.com/facebookresearch/co-tracker@82e02e8029753ad4ef13cf06be7f4fc5facdda4d \
      python modules/point_track.py <clip.mp4> [--out t.npz] [--overlay o.mp4]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

FINGERS = ["L_pinky", "L_ring", "L_middle", "L_index", "L_thumb",
           "R_thumb", "R_index", "R_middle", "R_ring", "R_pinky"]
# Hand 0 is the typist's LEFT hand (image RIGHT), hand 1 the RIGHT hand (image LEFT).
HAND = np.array([0] * 5 + [1] * 5)
_TIP = [20, 16, 12, 8, 4, 4, 8, 12, 16, 20]  # MediaPipe landmark of each finger's tip
_DIP = [19, 15, 11, 7, 3, 3, 7, 11, 15, 19]
_PIP = [18, 14, 10, 6, 3, 3, 6, 10, 14, 18]
_MCP = [17, 13, 9, 5, 2, 2, 5, 9, 13, 17]
CACHE = Path(os.environ.get("COUCH_MODELS", Path.home() / ".cache" / "couch_typing"))
WEIGHTS = ("https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth",  # 102 MB, CC-BY-NC
           "2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834")
NET_H, NET_W = 384, 512


def frame_times(clip, n):
    """Time in ms of each of n decoded frames (the recorder's list is one longer than the video)."""
    meta = Path(clip).with_suffix(".json")
    if meta.exists():
        t = np.array(json.loads(meta.read_text())["frames_ms"], float)
        if n <= len(t) <= n + 2:
            return t[:n]
    cap, t = cv2.VideoCapture(str(clip)), []
    while cap.grab():
        t.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    return np.array(t[:n])


def _frames(clip):
    cap = cv2.VideoCapture(str(clip))
    while True:
        ok, img = cap.read()
        if not ok:
            return
        yield img


def detect_hands(clip, step=12):
    """MediaPipe on every `step`-th frame, turned 180 degrees because it expects fingers to point up.

    Returns (frame_index[K], landmarks[K,2,21,2] in full-frame px, NaN where a hand is missing).
    """
    import mediapipe as mp
    net = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.3)
    idx, out = [], []
    for k, img in enumerate(_frames(clip)):
        if k % step:
            continue
        H, W = img.shape[:2]
        y0, x0, x1 = int(0.37 * H), int(0.18 * W), int(0.82 * W)
        res = net.process(cv2.cvtColor(cv2.rotate(img[y0:, x0:x1], cv2.ROTATE_180), cv2.COLOR_BGR2RGB))
        hands = [np.array([[x1 - 1 - p.x * (x1 - x0), H - 1 - p.y * (H - y0)] for p in h.landmark])
                 for h in res.multi_hand_landmarks or []]
        hands.sort(key=lambda p: -np.median(p[:, 0]))
        a = np.full((2, 21, 2), np.nan)
        if len(hands) == 2 and np.median(hands[0][:, 0]) - np.median(hands[1][:, 0]) > 0.08 * W:
            a[:] = hands
        idx.append(k)
        out.append(a)
    net.close()
    return np.array(idx), np.array(out)


def _in_order(p, hand):
    """True if the four fingertips and the four middle joints run pinky to index in the right direction."""
    s = 1 if hand else -1  # image x grows from pinky to index on the right hand
    return all(np.all(s * np.diff(p[ids, 0]) > 0) for ids in ([20, 16, 12, 8], [18, 14, 10, 6]))


def pick_anchors(idx, lm, hand, k=8):
    """Up to k well spread detections of one hand with a plausible finger order: (frames[A], landmarks[A,21,2])."""
    good = [i for i in range(len(idx)) if np.isfinite(lm[i, hand]).all() and _in_order(lm[i, hand], hand)]
    if not good:
        raise ValueError(f"no usable hand detection for hand {hand}")
    use = [good[int(j)] for j in np.unique(np.linspace(0, len(good) - 1, k).round())]
    return idx[use], lm[use, hand]


def hand_box(lm, shape):
    """Fixed 4:3 box (x0, y0, x1, y1) around one hand over the whole clip. lm is [K,21,2]."""
    p = lm[np.isfinite(lm[:, 0, 0])].reshape(-1, 2)
    lo, hi = np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)
    w = max((hi[0] - lo[0]) * 1.25, (hi[1] - lo[1]) * 1.3 * 4 / 3, 320)
    w = int(min(w, shape[1], shape[0] * 4 / 3))
    h, c = int(w * 0.75), (lo + hi) / 2
    x0, y0 = int(np.clip(c[0] - w / 2, 0, shape[1] - w)), int(np.clip(c[1] - h / 2, 0, shape[0] - h))
    return x0, y0, x0 + w, y0 + h


def read_crops(clip, boxes):
    """Both hand crops resized to the network size: list of uint8 RGB arrays [T,384,512,3] (0.6 MB a frame)."""
    out = [[] for _ in boxes]
    for img in _frames(clip):
        for o, (x0, y0, x1, y1) in zip(out, boxes):
            o.append(cv2.resize(img[y0:y1, x0:x1], (NET_W, NET_H), interpolation=cv2.INTER_LINEAR)[:, :, ::-1])
    return [np.stack(o) for o in out]


_gs, _es, _NET = None, None, {}


def _grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=None):
    """F.grid_sample, with a fast path for CoTracker's video lookups (always at whole frames).

    The stock 3D version falls back to the CPU in older torch on Apple GPUs, and it needs the features in float32.
    """
    import torch
    if inp.ndim != 5 or padding_mode != "border" or not align_corners:
        return _gs(inp, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)
    B, C, T, H, W = inp.shape
    x, y, t = ((grid.reshape(B, -1, 3)[..., i] + 1) * (n - 1) / 2 for i, n in enumerate((W, H, T)))
    x, y, t = x.clamp(0, W - 1), y.clamp(0, H - 1), t.clamp(0, T - 1).round().long()
    x0, y0 = x.floor(), y.floor()
    fx, fy, x0, y0 = (x - x0)[..., None], (y - y0)[..., None], x0.long(), y0.long()
    x1, y1 = (x0 + 1).clamp(max=W - 1), (y0 + 1).clamp(max=H - 1)
    f, b = inp.permute(0, 2, 3, 4, 1), torch.arange(B, device=inp.device)[:, None]
    o = (f[b, t, y0, x0] * ((1 - fx) * (1 - fy)) + f[b, t, y0, x1] * (fx * (1 - fy))
         + f[b, t, y1, x0] * ((1 - fx) * fy) + f[b, t, y1, x1] * (fx * fy))
    return o.permute(0, 2, 1).reshape(B, C, *grid.shape[1:4])


def _einsum(eq, *a):
    """torch.einsum, with CoTracker's 4D correlation as one matrix product (far faster on Apple GPUs)."""
    import torch
    if eq != "btnhwc,bnijc->btnhwij":
        return _es(eq, *a)
    x, y = a
    B, T, N, h, w, C = x.shape
    i, j = y.shape[2:4]
    r = torch.bmm(x.permute(0, 2, 1, 3, 4, 5).reshape(B * N, T * h * w, C), y.reshape(B * N, i * j, C).transpose(1, 2))
    return r.reshape(B, N, T, h, w, i, j).permute(0, 2, 1, 3, 4, 5, 6).contiguous()


def _weights():
    import certifi
    import ssl
    import urllib.request
    url, sha = WEIGHTS
    path = CACHE / "cotracker3_scaled_offline.pth"
    if not path.exists():
        ctx = ssl.create_default_context(cafile=certifi.where())
        data = urllib.request.urlopen(url, timeout=300, context=ctx).read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise RuntimeError("unexpected hash for the CoTracker3 weights")
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


def _network():
    import torch
    if "net" not in _NET:
        from cotracker.models.build_cotracker import build_cotracker
        dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        net = build_cotracker(None, offline=True, window_len=60, v2=False)
        state = torch.load(_weights(), map_location="cpu", weights_only=True)
        net.load_state_dict(state.get("model", state))
        net = net.to(dev).eval()
        cnn = net.fnet.forward

        def small(x):  # few frames at a time, result in half precision: a third of the memory
            out = []
            for i in range(0, len(x), 8):
                f = cnn(x[i:i + 8].float())
                out.append((f / f.square().sum(1, keepdim=True).clamp_min(1e-12).sqrt()).half())
            return torch.cat(out)
        net.fnet.forward = small
        _NET.update(net=net, dev=dev)
    return _NET["net"], _NET["dev"]


def cotrack(video, points, query_frame):
    """Track points[N,2] (px in the 512x384 crop), each given at its own query_frame[N], over the whole clip.

    video is uint8 RGB [T,384,512,3]. Returns (tracks[T,N,2], confidence[T,N] in 0-1).
    """
    global _gs, _es
    import torch
    import torch.nn.functional as F
    net, dev = _network()
    vid = torch.empty((1, len(video), 3, NET_H, NET_W), dtype=torch.float16, device=dev)
    for i in range(0, len(video), 32):
        vid[0, i:i + 32] = torch.from_numpy(video[i:i + 32]).to(dev).permute(0, 3, 1, 2).half()
    gx, gy = np.meshgrid(np.linspace(8, NET_W - 8, 6), np.linspace(8, NET_H - 8, 6))  # helper points, as upstream
    q = np.concatenate([np.column_stack([query_frame, points]),
                        np.column_stack([np.zeros(36), gx.ravel(), gy.ravel()])]).astype(np.float32)
    _gs, _es = F.grid_sample, torch.einsum
    F.grid_sample, torch.einsum = _grid_sample, _einsum
    try:
        with torch.no_grad():
            tr, vis, conf, *_ = net(video=vid, queries=torch.from_numpy(q)[None].to(dev), iters=6)
    finally:
        F.grid_sample, torch.einsum = _gs, _es
    n = len(points)
    out = tr[0, :, :n].float().cpu().numpy(), (vis * conf)[0, :, :n].float().cpu().numpy()
    del vid, tr, vis, conf
    if dev == "mps":
        torch.mps.empty_cache()
    return out


def fuse_anchors(tr, conf, tol):
    """Merge tracks of the same joints started from A different frames.

    tr[T,A,J,2], conf[T,A,J]; the first 4 joints are the non-thumb tips. An anchor whose fingers were named wrongly
    follows the wrong fingers all clip long, so it disagrees with the rest and is dropped (largest agreeing group
    wins). The others differ by a constant offset per joint (a slightly different spot on the skin): that is removed,
    then the confidence-weighted median per frame rejects anchors that slip.
    Returns (track[T,J,2], conf[T,J], spread[T,J] px, kept anchors).
    """
    A = tr.shape[1]
    d = np.array([[np.median(np.linalg.norm(tr[:, a, :4] - tr[:, b, :4], axis=-1), axis=0).max() for b in range(A)]
                  for a in range(A)])
    ref = int(np.argmax((d < tol).sum(1) - d.mean(1) / 1e4))
    keep = np.flatnonzero(d[ref] < tol)
    x, c = tr[:, keep], conf[:, keep]
    off = np.median(x - tr[:, [ref]], axis=0)  # [A,J,2]
    x = x - off + np.median(off, axis=0)
    w = np.broadcast_to((c + 0.02)[..., None], x.shape)
    o = np.argsort(x, axis=1)
    xs, cw = np.take_along_axis(x, o, 1), np.cumsum(np.take_along_axis(w, o, 1), axis=1)
    # weighted mean of the central half of the weight: less jumpy than a plain median
    lo, hi = 0.25 * cw[:, -1:], 0.75 * cw[:, -1:]
    part = np.clip(np.minimum(cw, hi) - np.maximum(np.concatenate([np.zeros_like(cw[:, :1]), cw[:, :-1]], 1), lo), 0, None)
    track = (part * xs).sum(1) / part.sum(1)
    spread = np.median(np.linalg.norm(x - track[:, None], axis=-1), axis=1)
    return track, np.median(c, axis=1), spread, keep


def split_motion(tips, knuckles):
    """Separate whole-hand from single-finger motion. tips, knuckles: [T,10,2] px.

    Returns hand[T,2,2] (median travel of the four knuckles of each hand), finger[T,10,2] (tip travel minus that
    hand travel) and solo[T,10,2] (finger minus the median of the hand's other non-thumb fingers). All are px from the clip median.
    """
    dk, dt = knuckles - np.median(knuckles, 0), tips - np.median(tips, 0)
    hand = np.stack([np.median(dk[:, [0, 1, 2, 3]], 1), np.median(dk[:, [6, 7, 8, 9]], 1)], 1)
    finger = dt - hand[:, HAND]
    solo = np.empty_like(finger)
    for f in range(10):
        others = [g for g in ((0, 1, 2, 3) if f < 5 else (6, 7, 8, 9)) if g != f]
        solo[:, f] = finger[:, f] - np.median(finger[:, others], 1)
    return hand, finger, solo


def track_clip(clip, landmarks=None, anchors=8):
    """Track ten fingertips, middle joints and knuckles through a clip.

    landmarks: optional [T,2,21,2] full-frame px in MediaPipe joint order, hand 0 = typist's left (image right); only
    used to place the starting points. Without it MediaPipe runs here on every 12th frame.
    Returns a dict: t_ms[T]; tips, pips, knuckles [T,10,2] px; conf[T,10] (0-1, tip); spread[T,10] px (disagreement
    between starting frames, tip); hand[T,2,2], finger[T,10,2], solo[T,10,2] px (see split_motion); kept (anchors used / tried
    per hand).
    """
    if landmarks is None:
        idx, lm = detect_hands(clip)
    else:
        idx = np.arange(0, len(landmarks), 12)
        lm = np.asarray(landmarks, float)[idx]
    shape = next(_frames(clip)).shape
    boxes = [hand_box(lm[:, h], shape) for h in (0, 1)]
    crops = read_crops(clip, boxes)
    T = len(crops[0])
    out = {k: np.full((T, 10, 2), np.nan) for k in ("tips", "pips", "knuckles")}
    out.update(conf=np.zeros((T, 10)), spread=np.zeros((T, 10)), kept=[])
    for h, (x0, y0, x1, y1) in enumerate(boxes):
        fr, p = pick_anchors(idx, lm, h, anchors)
        fs = [0, 1, 2, 3, 4] if h == 0 else [6, 7, 8, 9, 5]  # thumb last
        # start on the nail, not on the outline, where a point can stick to the cushion
        tip = 0.75 * p[:, [_TIP[f] for f in fs]] + 0.25 * p[:, [_DIP[f] for f in fs]]
        pts = np.concatenate([tip, p[:, [_PIP[f] for f in fs]], p[:, [_MCP[f] for f in fs]]], 1)  # [A,15,2]
        s = NET_W / (x1 - x0)
        A = len(fr)
        q = ((pts - [x0, y0] + 0.5) * s - 0.5).reshape(-1, 2)
        tr, cf = cotrack(crops[h], q, np.repeat(fr, 15))
        crops[h] = None
        tr = (tr.reshape(T, A, 15, 2) + 0.5) / s - 0.5 + [x0, y0]
        tr, cf, sp, keep = fuse_anchors(tr, cf.reshape(T, A, 15), tol=0.05 * (x1 - x0))
        for j, name in enumerate(("tips", "pips", "knuckles")):
            out[name][:, fs] = tr[:, 5 * j:5 * j + 5]
        out["conf"][:, fs], out["spread"][:, fs] = cf[:, :5], sp[:, :5]
        out["kept"].append((len(keep), A))
    out["hand"], out["finger"], out["solo"] = split_motion(out["tips"], out["knuckles"])
    out["t_ms"] = frame_times(clip, T)
    out["kept"] = np.array(out["kept"])
    return out


def travel(x, t_ms, win_ms=300.0):
    """Size of the box the point moves through in each window of win_ms (px). x[T,...,2] -> [T-n+1,...]."""
    n = max(2, int(round(win_ms / np.median(np.diff(t_ms)))))
    w = np.lib.stride_tricks.sliding_window_view(x, n, axis=0)
    return np.linalg.norm(w.max(-1) - w.min(-1), axis=-1)


def still_vs_typing(x, t_ms, onset_ms, last_move_ms, settle_ms=300.0, win_ms=300.0):
    """Per finger: median travel in a window while still (after the last move) and the median and 90th percentile while typing."""
    still = t_ms >= last_move_ms + settle_ms
    typing = (t_ms >= onset_ms) & (t_ms <= last_move_ms)
    a, b = travel(x[still], t_ms, win_ms), travel(x[typing], t_ms, win_ms)
    return np.median(a, 0), np.median(b, 0), np.percentile(b, 90, axis=0)


def write_overlay(clip, res, path):
    """Draw the tracks on the hand area (hollow = low confidence)."""
    p = np.concatenate([res["tips"], res["knuckles"]], 1)
    lo, hi = np.nanmin(p, (0, 1)) - 50, np.nanmax(p, (0, 1)) + 50
    x0, y0 = np.maximum(lo, 0).astype(int)
    w, h = (int(v) // 2 * 2 for v in hi - [x0, y0])
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for t, img in enumerate(_frames(clip)):
        c = np.zeros((h, w, 3), np.uint8)
        part = img[y0:y0 + h, x0:x0 + w]
        c[:part.shape[0], :part.shape[1]] = part
        for name, col in (("tips", (0, 255, 0)), ("pips", (255, 160, 0)), ("knuckles", (0, 160, 255))):
            for f in range(10):
                q = res[name][t, f] - [x0, y0]
                cv2.circle(c, (int(q[0]), int(q[1])), 5, col, -1 if res["conf"][t, f] > 0.3 or name != "tips" else 1)
                if name == "tips":
                    cv2.putText(c, str(f), (int(q[0]) + 6, int(q[1])), 0, 0.5, col, 1)
        vw.write(c)
    vw.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--out")
    ap.add_argument("--overlay")
    a = ap.parse_args()
    r = track_clip(a.clip)
    print(f"{a.clip}: {len(r['t_ms'])} frames, anchors kept L {r['kept'][0]} R {r['kept'][1]}")
    meta = Path(a.clip).with_suffix(".json")
    m = json.loads(meta.read_text()) if meta.exists() else {}
    if m.get("last_move_ms") and m["last_move_ms"] + 700 < r["t_ms"][-1]:
        n, md, p90 = still_vs_typing(r["tips"], r["t_ms"], m["onset_ms"], m["last_move_ms"])
        print("finger     still  typing p50  p90   (px travelled in 300 ms)   conf<0.3")
        for f, name in enumerate(FINGERS):
            print(f"{name:9s} {n[f]:6.2f} {md[f]:9.1f} {p90[f]:7.1f} {np.mean(r['conf'][:, f] < 0.3):25.1%}")
    if a.out:
        np.savez_compressed(a.out, **r)
    if a.overlay:
        write_overlay(a.clip, r, a.overlay)
