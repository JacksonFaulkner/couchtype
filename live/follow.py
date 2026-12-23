"""Centre and hand size from typing frames only, following hands that moved, turned or came closer between lines."""
from collections import deque
import numpy as np
from live_features import LiveFeatures, JOINTS
REST = 30      # this many still frames end a line
class Follow(LiveFeatures):
    soon, cap = 45, 60
    tol = (0.15, 4.0, 0.05)   # hand widths, degrees, size
    def __init__(s, *a, **k):
        super().__init__(*a, **k)
        s.old, s.line, s.quiet, s.idle = np.zeros((0, 46)), [], REST, deque(maxlen=60)
    @staticmethod
    def _raw(xy):
        xy = np.asarray(xy, float)
        return np.r_[LiveFeatures._raw(xy), (xy[:, 17] - xy[:, 5]).ravel()]  # + palm direction
    def _aligned(s, now):
        """Old typing frames, moved to where the hands are now (median of this line's frames)."""
        old = s.old
        if not len(old): return old
        a, b, hit = np.median(old, 0), np.median(now, 0), False
        out = old.copy()
        for h in (0, 1):
            i, m, v = 20 * h, slice(20 * h + 18, 20 * h + 20), slice(42 + 2 * h, 44 + 2 * h)
            za, zb = complex(*a[v]), complex(*b[v]); z = zb / za; d = b[m] - a[m]
            if np.hypot(*d) > s.tol[0] * abs(za) or abs(np.degrees(np.angle(z))) > s.tol[1] or abs(abs(z) - 1) > s.tol[2]:
                hit = True
                p = old[:, i:i + 18].reshape(-1, 9, 2); c = (p[..., 0] + 1j * p[..., 1]) * z
                out[:, i:i + 18] = np.stack([c.real, c.imag], -1).reshape(-1, 18)
                out[:, m] = old[:, m] + d; out[:, 40 + h] = old[:, 40 + h] * abs(z)
        return out[-s.cap:] if hit else out
    def _frame(s, raw):
        step = np.zeros(40) if s.prev is None else raw[:40] - s.prev
        s.prev = raw[:40]
        s.quiet = 0 if np.abs(step).max() > 0.06 * raw[40:42].mean() else s.quiet + 1
        if s.quiet < REST: s.line = (s.line + [raw])[-s.n:]
        else:
            if len(s.line) > REST:  # line over: remember it, without the still second at its end
                s.old = np.concatenate([s.old, s.line[:-REST + 1]])[-s.n:]
            s.line = []; s.idle.append(raw)
        now = np.array(s.line if s.line else [raw])
        if len(s.old) < s.soon and len(now) < s.soon: use = np.concatenate([s.old, np.array(s.idle).reshape(-1, 46), now])
        else: use = np.concatenate([s._aligned(now), now])[-s.n:]
        mid = np.median(use[:, :42], 0); scale = np.repeat(np.maximum(mid[40:], 1e-3), 20)
        x = np.clip((raw[:40] - mid[:40]) / scale, -2, 2)
        return np.r_[x * 3, np.clip(step / scale, -.5, .5) * 10].astype(np.float32)
class Tight(Follow): tol = (.08, 2., .03); cap = 60
class Long(Follow): cap = 450
class Short(Follow): cap = 20
