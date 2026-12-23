"""Strictly causal version of track_model.features(). Training and the live app run the same class.

  lf = LiveFeatures()                      # one per app run; let the hands rest on the cushion ~2 s first
  for f in lf.push(t_ms, xy): ...          # xy [2,21,2] image pixels, hand 0 = typist's LEFT; f is float32[80]
  lf.emitted_ms                            # video times of the frames that last push returned

Column order and scaling are those of track_model.features: 40 positions * 3, then 40 velocities * 10.
"""
from collections import deque

import numpy as np

STEP = 1000 / 30
JOINTS = [4, 8, 12, 16, 20, 6, 10, 14, 18]
WINDOW_S = 15.0
EARLY_MS = 16.0
FREEZE = False


class LiveFeatures:
    """window_s: centre and hand size are medians over this many past seconds (fewer at the start).
    early_ms: a 30 fps slot may be filled this long before its time with the newest frame, instead of waiting.
    freeze: frames join the median only while a fingertip moved in the last second (the first 2 s always join)."""

    def __init__(self, window_s=None, early_ms=None, freeze=None, origin_ms=None):
        self.n = int(round((WINDOW_S if window_s is None else window_s) * 30))
        self.early = EARLY_MS if early_ms is None else early_ms
        self.freeze = FREEZE if freeze is None else freeze
        self.pos, self.size = np.zeros((self.n, 40)), np.zeros((self.n, 2))  # ring buffers of past frames, in pixels
        self.count = 0
        self.moved = deque(maxlen=30)
        self.emitted_ms = []
        self.restart(origin_ms)

    def restart(self, origin_ms=None):
        """Video stopped and starts again (new clip, camera hiccup): keeps the learned centre and size."""
        self.next = origin_ms
        self.t = self.raw = self.held = self.prev = None

    @staticmethod
    def _raw(xy):
        pos, size = [], []
        for p in np.asarray(xy, float):
            palm = p[[5, 9, 13, 17]]
            mid = palm.mean(0)
            pos += [(p[JOINTS] - mid).ravel(), mid]
            size.append(np.hypot(*(palm[0] - palm[3])))
        return np.r_[np.concatenate(pos), size]  # 40 pixel positions, 2 hand widths

    def push(self, t_ms, xy):
        raw, t = self._raw(xy), float(t_ms)
        self.emitted_ms = []
        if self.raw is not None:
            if t <= self.t:
                return []
            if t - self.t > 1000:  # a long gap would otherwise emit a burst of made-up frames
                self.restart()
        bad = ~np.isfinite(raw)  # a lost hand holds its last place
        if bad.any():
            if self.raw is None:
                return []
            raw = np.where(bad, self.raw, raw)
        if self.next is None:
            self.next = t
        out = []
        while self.next <= t + self.early:
            if self.raw is None or self.next >= t:
                v = raw
            else:
                w = max(0.0, (self.next - self.t) / (t - self.t))  # a slot before the first frame takes that frame
                v = self.raw * (1 - w) + raw * w
            out.append(self._frame(v))
            self.emitted_ms.append(self.next)
            self.next += STEP
        self.t, self.raw = t, raw
        return out

    def _frame(self, raw):
        pos, width = raw[:40], raw[40:]
        step = np.zeros(40) if self.prev is None else pos - self.prev
        self.prev = pos
        self.moved.append(np.abs(step).max() > 0.06 * width.mean())
        if not self.freeze or self.count < 60 or any(self.moved):
            self.pos[self.count % self.n], self.size[self.count % self.n] = pos, width
            self.count += 1
        k = min(self.count, self.n)
        scale = np.repeat(np.maximum(np.median(self.size[:k], 0), 1e-3), 20)
        x = np.clip((pos - np.median(self.pos[:k], 0)) / scale, -2, 2)
        return np.r_[x * 3, np.clip(step / scale, -0.5, 0.5) * 10].astype(np.float32)


def features_causal(track, meta, start_ms, state=None, **options):
    """Drop-in for track_model.features: returns (frames, video time of the first one).
    state: a LiveFeatures that already saw earlier video of the same sitting, as the running app has."""
    t, xy = track["t_ms"].astype(float), track["xy"]
    lo = max(start_ms, meta["onset_ms"] - 300)
    hi = min(t[-1], meta["last_move_ms"] + 300)
    live = state or LiveFeatures(**options)
    live.restart()
    frames, times = [], []
    for ti, p in zip(t, xy):
        if ti < start_ms:
            continue
        frames += live.push(ti, p)
        times += live.emitted_ms
    times = np.array(times)
    keep = (times >= lo) & (times < hi)
    return np.stack(frames)[keep], float(times[keep][0])
