"""Learns which way the player's hand really pushes when it wants the pointer to go up, down or sideways, from the move trainer's sprints.

Only the first stretch of a slide counts: it shows what the hand meant, before the eye corrects it. The result is a 2x2 matrix that
mouse.drive applies to every step of the hand. It is used only if it sets off straighter on sprints it did not learn from.
"""
import json
from pathlib import Path

import numpy as np

import gestures
import mouse
import pad

FILE = Path(__file__).with_name("steer.json")
LAUNCH = 0.05          # pad widths of travel that count as setting off
LEAST, SPRINTS = 30, 3  # slides and sprints needed before anything is learned
PULL = 6.0             # how many slides "leave it as it is" counts for
MAX_TILT, MAX_STRETCH = 25.0, 1.6
_seen = {}


def angle(v):
    return np.degrees(np.arctan2(v[..., 0], -v[..., 1]))


def off(a, b):
    return np.abs((angle(a) - angle(b) + 180) % 360 - 180)


def slides(path):
    """One sprint -> [(hand's first stretch, way to the target)], both x right and y down"""
    if path in _seen:
        return _seen[path]
    out = []
    with np.load(path, allow_pickle=False) as d:
        events = [e for e in json.loads(str(d["events"])) if e["kind"] == "slide"]
        if events:
            wall, xy, place, at = d["wall"], d["xy"].astype(float), pad.Pad(), []
            for p in xy[:, 1]:
                at.append(place(p).copy() if np.isfinite(p).all() else np.full(2, np.nan))
            at = np.array(at)
            for e in events:
                a, b = np.searchsorted(wall, [e["wall"], e["wall"] + 2000])
                if b - a < 5:
                    continue
                part = at[a:b] - at[a]
                gone = np.where(np.hypot(*part.T) > LAUNCH)[0]
                if len(gone):
                    out.append((part[gone[0]], np.array([e["dx"], e["dy"]], float)))
    _seen[path] = out
    return out


def fit(pairs):
    """-> matrix, area-preserving, pulled towards no change; every direction counts the same however often it was asked for"""
    raw, need = (np.array(v) / np.hypot(*np.array(v).T)[:, None] for v in zip(*pairs))
    way = np.round(angle(need) / 45).astype(int) % 8
    w = 1 / np.bincount(way, minlength=8)[way]
    w = w * len(w) / w.sum()
    A = raw.T @ (raw * w[:, None]) + PULL * np.eye(2)
    M = np.linalg.solve(A, raw.T @ (need * w[:, None]) + PULL * np.eye(2)).T
    det = np.linalg.det(M)
    return M / np.sqrt(det) if det > 0.05 else np.eye(2)


def sane(M):
    tilt = max(off(M @ np.array([0.0, -1.0]), np.array([0.0, -1.0])), off(M @ np.array([1.0, 0.0]), np.array([1.0, 0.0])))
    s = np.linalg.svd(M, compute_uv=False)
    return tilt <= MAX_TILT and s[0] / s[1] <= MAX_STRETCH ** 2


def crooked(M, pairs):
    return [off(M @ r, n) for r, n in pairs]


def learn():
    """Fit on every sprint so far -> what to tell the player. Saves and switches only when it helps on sprints left out."""
    sets = [s for s in (slides(f) for f in sorted((gestures.FOLDER / "aim").glob("*/*.npz"))) if s]
    n = sum(map(len, sets))
    if n < LEAST or len(sets) < SPRINTS:
        return f"Learning your push: {n} slides in {len(sets)} sprints so far, I need {LEAST} in {SPRINTS}"
    plain, new = [], []
    for k, left_out in enumerate(sets):
        M = fit(sum(sets[:k] + sets[k + 1:], []))
        plain += crooked(np.eye(2), left_out)
        new += crooked(M, left_out)
    M, a, b = fit(sum(sets, [])), float(np.mean(plain)), float(np.mean(new))
    if b > a - 1.5:
        clear()
        return f"Your hand sets off {a:.0f}° crooked. A correction would make it {b:.0f}°: not worth it, pointer left as it is"
    if not sane(M):
        clear()
        return f"Your hand sets off {a:.0f}° crooked, but the correction would bend the pointer too far to trust: left as it is"
    FILE.write_text(json.dumps(dict(matrix=M.tolist(), before=a, after=b, slides=n)))
    mouse.STEER = M
    return f"Pointer now follows your push better: {a:.0f}° crooked before, {b:.0f}° now, on sprints it did not learn from"


def load():
    try:
        mouse.STEER = np.array(json.loads(FILE.read_text())["matrix"], float)
    except (OSError, ValueError, KeyError):
        mouse.STEER = None


def clear():
    FILE.unlink(missing_ok=True)
    mouse.STEER = None
