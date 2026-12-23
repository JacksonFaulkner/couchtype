"""Remove lighting jumps (TV/lamp/auto exposure) from couch typing video, keep finger motion.

Model: light changes multiply pixels by a spatially smooth per-channel gain. The median log change per
tile between neighbouring frames measures that gain and ignores the few pixels crossed by a finger edge.
Frames where most of the picture does not change are passed through untouched.

    for t_ms, bgr in normalized_frames("clip.mp4"): ...      # offline (two passes) or live=True (causal)
    norm = LiveNormalizer(); out = norm(bgr)                 # webcam use, past frames only
CLI: python modules/normalize.py clip.mp4 [--live] [--out out.mp4]   prints before/after numbers as JSON
"""
import argparse
import json

import cv2
import numpy as np

SMALL = (480, 270)   # working size
TILE = 15            # working pixels per tile: 18 x 32 tiles
GATE = (0.004, 0.010)  # log-gain step of the typical tile: below = ignore, above = fully correct


def _log_small(bgr):
    s = cv2.resize(bgr, SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.log(s + 4.0)


def _tile_median(d):
    r, c = d.shape[0] // TILE, d.shape[1] // TILE
    t = d[:r * TILE, :c * TILE].reshape(r, TILE, c, TILE, 3).transpose(0, 2, 1, 3, 4)
    return np.median(t.reshape(r, c, -1, 3), axis=2).astype(np.float32)


def light_step(prev_log, cur_log):
    """Log-gain change between two `_log_small` frames: (18,32,3) field, and its 0..1 gate weight."""
    f = _tile_median(cur_log - prev_log)
    f = cv2.GaussianBlur(cv2.medianBlur(f, 3), (0, 0), 1.0)
    size = float(np.median(np.abs(f).max(2)))
    return f, float(np.clip((size - GATE[0]) / (GATE[1] - GATE[0]), 0, 1))


def apply_gain(bgr, field):
    """Divide a uint8 BGR frame by exp(field), field being a small (rows, cols, 3) log-gain map."""
    if not np.any(np.abs(field) > 1e-3):
        return bgr
    g = cv2.resize(np.exp(-field), (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.multiply(bgr, g, dtype=cv2.CV_8U)


class LiveNormalizer:
    """Causal version. Cancels each light step, then lets the picture drift to the new light over `tau_s`,
    so errors cannot build up and the slow release stays far below one grey level per frame."""

    def __init__(self, fps=30.0, tau_s=8.0):
        self.keep = float(np.exp(-1.0 / (fps * tau_s)))
        self.prev = None
        self.field = None
        self.weight = 0.0    # >0 means a light change happened in this frame

    def __call__(self, bgr):
        cur = _log_small(bgr)
        if self.prev is None:
            self.field = np.zeros((SMALL[1] // TILE, SMALL[0] // TILE, 3), np.float32)
        else:
            f, self.weight = light_step(self.prev, cur)
            self.field = self.field * self.keep + self.weight * f
        self.prev = cur
        return apply_gain(bgr, self.field)


def read_frames(path):
    """Yield (t_ms, bgr) from a clip, one frame in memory at a time."""
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        yield cap.get(cv2.CAP_PROP_POS_MSEC), bgr
    cap.release()


def _smooth_time(x, sigma):
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    y = np.pad(x.reshape(len(x), -1), ((r, r), (0, 0)), "edge")
    n = len(y) + len(k)
    out = np.fft.irfft(np.fft.rfft(y, n, axis=0) * np.fft.rfft(k, n)[:, None], n, axis=0)[2 * r:2 * r + len(x)]
    return out.reshape(x.shape).astype(np.float32)


def _slow_drift(level, sigma=30.0):
    """Slow (about 1 s and longer) log-gain drift, read from still tiles and spread smoothly over moving ones."""
    level = level - np.median(level, axis=0)
    slow = _smooth_time(level, sigma)
    wobble = (level - slow).std(0).max(2)          # tiles crossed by hands or body wobble, background does not
    w = (np.exp(-(wobble / 0.012) ** 2) + 1e-6).astype(np.float32)[..., None]
    norm = cv2.GaussianBlur(w[..., 0], (0, 0), 2.0)[..., None]
    return np.stack([cv2.GaussianBlur(f * w, (0, 0), 2.0) / norm for f in slow])


def light_fields(path):
    """Offline pass 1: (n,18,32,3) log-gain fields relative to the clip's typical light, and (n,) step weights."""
    prev, fields, weights, levels = None, [], [], []
    for _, bgr in read_frames(path):
        cur = _log_small(bgr)
        if prev is None:
            f, w = np.zeros((SMALL[1] // TILE, SMALL[0] // TILE, 3), np.float32), 0.0
        else:
            f, w = light_step(prev, cur)
        fields.append(f * w)
        weights.append(w)
        levels.append(_tile_median(cur))
        prev = cur
    total = np.cumsum(fields, axis=0)
    total = total + _slow_drift(np.array(levels) - total)
    return (total - np.median(total, axis=0)).astype(np.float32), np.array(weights)


def normalized_frames(path, live=False):
    """Yield (t_ms, uint8 BGR) with light jumps removed. live=True uses past frames only."""
    if live:
        norm = LiveNormalizer()
        for t, bgr in read_frames(path):
            yield t, norm(bgr)
        return
    fields, _ = light_fields(path)
    for (t, bgr), f in zip(read_frames(path), fields):
        yield t, apply_gain(bgr, f)


# Background boxes of the current camera setup (x0, y0, x1, y1 as fractions): wall, and both cushion ends.
BOXES = {"wall": (.06, .04, .33, .22), "cushion_left": (.07, .63, .23, .78), "cushion_right": (.77, .63, .91, .78)}


def background_stats(frames):
    """Per box, in grey levels: worst and 99th percentile one-frame jump, and range, of the box mean (worst channel)."""
    series = {k: [] for k in BOXES}
    for _, bgr in frames:
        h, w = bgr.shape[:2]
        for k, (x0, y0, x1, y1) in BOXES.items():
            series[k].append(cv2.mean(bgr[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)])[:3])
    out = {}
    for k, v in series.items():
        v = np.array(v)
        d = np.abs(np.diff(v, axis=0))
        out[k] = {"max_jump": round(float(d.max()), 2), "p99_jump": round(float(np.percentile(d, 99, axis=0).max()), 2),
                  "range": round(float(np.ptp(v, axis=0).max()), 2)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("clip")
    ap.add_argument("--live", action="store_true", help="causal version")
    ap.add_argument("--out", help="also write the result to this mp4")
    a = ap.parse_args()

    def result():
        writer = None
        for t, bgr in normalized_frames(a.clip, a.live):
            if a.out:
                if writer is None:
                    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 30, bgr.shape[1::-1])
                writer.write(bgr)
            yield t, bgr
        if writer is not None:
            writer.release()

    print(json.dumps({"before": background_stats(read_frames(a.clip)), "after": background_stats(result())}, indent=1))


if __name__ == "__main__":
    main()
