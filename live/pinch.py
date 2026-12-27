"""Which finger touches the thumb, read from the shape of the rest of the hand: on the cushion the thumb is hidden behind the fingers.

  Reader()(xy, conf) -> [2 hands, 5]: chance of open, index, middle, ring, pinky; None for a lost hand
  COUCH_PINCH=old                 use the older, plain reader (both kinds are always trained)
  python live/pinch.py            score on rounds the model has not seen, then learn from everything and save
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

import gestures

NEW = os.environ.get("COUCH_PINCH") != "old"  # read with the two averaged readers: better on recorded takes and, says the player, live
MODEL = Path(__file__).resolve().parent / "pinch_model.npz"
CACHE = Path(__file__).resolve().parent.parent / "data_cache"  # points of older clips (pinch/) and of plain typing (pinch_typing/)
CLOSING_MS = 150
TOUCH, APART = 0.45, 0.7  # thumb to nearest fingertip, in hand sizes: up to here it can be a pinch / from here on it is none. Real ones are mostly under 0.45, open hands over 0.7
OTHERS = ("1798134718131",)  # recordings of somebody else's hands
KEEP = [0] + list(range(5, 21))  # every joint but the thumb's
# What each hand (left, right) holds in a recorded take: 0 open, 1 index .. 4 pinky. None: it changes during the take.
HOLDS = {"click": (1, 1), "double": (1, None), "drag-left": (1, 1), "drag-right": (1, 1), "right-click": (1, 2), "escape": (1, 3), "new-tab": (1, 4),
         "down": (2, 1), "up": (2, 2), "right": (2, 3), "left": (3, 1), "leader-only": (1, 0), "open-wave": (0, 0), "rest": (0, 0),
         "scroll-up": (0, 2), "scroll-down": (0, 2), **{"move-" + d: (0, 1) for d in ("left", "right", "up", "down")},
         **{"hold-" + f: (None, k) for k, f in enumerate(("open", "index", "middle", "ring", "pinky"))},
         **{f"lead-{l}-{r}": (l + 1, r + 1) for l in range(4) for r in range(4)}}  # leader drill: left finger held, then right finger  # drill: right hand only, moving while it holds


def shape(xy, hand):
    """[..., 21, 2] pixels -> [..., 34]: joints around the knuckles, in hand sizes, left hand mirrored onto the right."""
    p = np.asarray(xy, float) * ([-1, 1] if hand == 0 else [1, 1])
    q = p[..., KEEP, :] - p[..., [5, 9, 13, 17], :].mean(-2, keepdims=True)
    q = q / np.linalg.norm(q, axis=-1).mean(-1)[..., None, None]
    return q.reshape(*q.shape[:-2], -1)


def thumb_gaps(xy):
    """[..., 21, 2] pixels of one hand -> [..., 4]: thumb tip to each fingertip, in hand sizes. About 0.3 to the finger it pinches."""
    p = np.asarray(xy, float)
    size = np.linalg.norm(p[..., KEEP, :] - p[..., [5, 9, 13, 17], :].mean(-2, keepdims=True), axis=-1).mean(-1)
    return np.linalg.norm(p[..., [4], :] - p[..., [8, 12, 16, 20], :], axis=-1) / size[..., None]


def with_thumb(chance, gaps, seen, trust=0.45, near=0.55, width=0.2):
    """Blend the reading of the hand's shape with how close the thumb is to each finger, unless the thumb is hidden."""
    gaps = np.array(gaps)
    # In a middle pinch the thumb looks as close to the index: when it is near both, the shape alone decides between them.
    both = gaps[..., :2].max(-1, keepdims=True) < 0.5
    gaps[..., :2] = np.where(both, gaps[..., :2].min(-1, keepdims=True), gaps[..., :2])
    z = np.exp(-np.concatenate([np.full((*gaps.shape[:-1], 1), near), gaps], -1) / width)
    z /= z.sum(-1, keepdims=True)
    trust = np.where(np.asarray(seen) > 0.5, trust, 0.0)[..., None]
    out = (np.asarray(chance) + 1e-3) ** (1 - trust) * (z + 1e-3) ** trust
    return out / out.sum(-1, keepdims=True)


def soft(z):
    z = np.exp(z - z.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


# Each hand has its own model, as they do not pinch alike. With COUCH_PINCH=old the plain reader: softmax over the shape, blended
# with the thumb by with_thumb. By default two readers that err in different places, averaged:
#   joint: softmax over the shape and the thumb gaps; it learns itself how much the thumb says
#   nets:  five small nets over the shape, blended with the thumb by with_thumb

def thumb_parts(x, gaps, seen, middle, spread):
    """Inputs of the joint reader: a one, the shape, and the thumb gaps, which fade out as the thumb gets less sure."""
    near = np.c_[gaps, np.exp(-gaps / 0.3)]
    gate = np.clip((seen - 0.4) / 0.4, 0, 1)[:, None]
    return np.c_[np.ones(len(x)), x, gate, gate * np.clip((near - middle) / spread, -4, 4)]


def touching(p, gaps, seen):
    """Take the pinch away from a hand whose thumb is in view and not near any fingertip."""
    near = np.clip((APART - gaps.min(-1)) / (APART - TOUCH), 0, 1)
    p = p * np.where(seen > 0.5, near, 1.0)[:, None]
    p[:, 0] += 1 - p.sum(-1)
    return p


def read(model, xy, seen, hand):
    """Points of one hand [n, 21, 2] or [21, 2] and how sure its thumb tip is -> chances [n, 5] or [5]"""
    one = np.ndim(xy) == 2
    xy, seen = np.atleast_3d(xy).reshape(-1, 21, 2), np.atleast_1d(seen).astype(float)
    m, x, gaps = model, shape(xy, hand), thumb_gaps(xy)
    if not NEW:
        p = with_thumb(soft((x - m["plain_mean"]) / m["plain_spread"] @ m["plain"][1:] + m["plain"][0]), gaps, seen)
        p = touching(p, gaps, seen)
        return p[0] if one else p
    joint = soft(thumb_parts((x - m["mean"]) / m["spread"], gaps, seen, m["gap_mean"], m["gap_spread"]) @ m["joint"])
    z = (x - m["net_mean"]) / m["net_spread"]
    nets = np.mean([soft(np.maximum(z @ A + a, 0) @ B + b) for A, a, B, b in zip(m["A"], m["a"], m["B"], m["b"])], 0)
    p = np.sqrt((joint + 1e-3) * (with_thumb(nets, gaps, seen) + 1e-3))
    p = touching(p / p.sum(-1, keepdims=True), gaps, seen)
    return p[0] if one else p


class Reader:
    def __init__(self, path=MODEL):
        self.model = None
        if Path(path).exists():
            with np.load(path) as d:
                self.model = [{k.split("_", 1)[1]: d[k] for k in d.files if k.startswith(hand)} for hand in ("left_", "right_")]

    def __call__(self, xy, conf):
        out = []
        for hand in (0, 1):
            if np.median(conf[hand]) < 0.25 or not np.isfinite(xy[hand]).all():
                out.append(None)
            elif self.model is None:
                out.append(np.eye(5)[0])
            else:
                out.append(read(self.model[hand], xy[hand], conf[hand][4], hand))
        return out


def fit_plain(x, y, seed=0, pull=0.002, steps=400):
    """The plain reader: softmax regression, every finger counted equally, on hands also tilted a little so one sitting does not fix the angle."""
    rng = np.random.default_rng(seed)
    xs = [x]
    for _ in range(3):
        a = rng.normal(0, 0.12, len(x))
        p = x.reshape(len(x), -1, 2) @ np.stack([np.cos(a), -np.sin(a), np.sin(a), np.cos(a)], -1).reshape(-1, 2, 2)
        xs.append((p + rng.normal(0, 0.02, p.shape)).reshape(len(x), -1))
    x, y = np.concatenate(xs), np.tile(y, 4)
    mean, spread = x.mean(0), x.std(0) + 1e-3
    z, want = np.c_[np.ones(len(x)), (x - mean) / spread], np.eye(5)[y]
    share = (1 / np.maximum(np.bincount(y, minlength=5), 1) ** 0.5)[y]
    share /= share.sum()
    w, m, v = np.zeros((z.shape[1], 5)), 0, 0
    for i in range(1, steps + 1):  # Adam
        s = z @ w
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        grad = z.T @ ((p - want) * share[:, None]) + pull * np.r_[np.zeros((1, 5)), w[1:]]
        m, v = 0.9 * m + 0.1 * grad, 0.99 * v + 0.01 * grad ** 2
        w = w - 0.03 * (m / (1 - 0.9 ** i)) / (np.sqrt(v / (1 - 0.99 ** i)) + 1e-8)
    return mean, spread, w


def tilt(x, rng):
    """Shapes of hands tilted a little and shaken, so one sitting does not fix the angle"""
    a = rng.normal(0, 0.12, len(x))
    p = x.reshape(len(x), -1, 2) @ np.stack([np.cos(a), -np.sin(a), np.sin(a), np.cos(a)], -1).reshape(-1, 2, 2)
    return (p + rng.normal(0, 0.02, p.shape)).reshape(len(x), -1)


def adam(params, grads, state, i, rate, slow):
    for j, g in enumerate(grads):
        m, v = state[j]
        state[j] = m, v = 0.9 * m + 0.1 * g, slow * v + (1 - slow) * g * g
        params[j] = params[j] - rate * (m / (1 - 0.9 ** i)) / (np.sqrt(v / (1 - slow ** i)) + 1e-8)


def fit_joint(x, gaps, seen, y, seed=0, pull=0.002, steps=400):
    rng = np.random.default_rng(seed)
    mean, spread = x.mean(0), np.sqrt(x.var(0)) + 1e-3
    x, gaps, seen, y = np.concatenate([x] + [tilt(x, rng) for _ in range(3)]), np.tile(gaps, (4, 1)), np.tile(seen, 4), np.tile(y, 4)
    seen = np.where(rng.random(len(seen)) < 0.3, 0, seen)  # often without the thumb: the shape must do alone too
    near = np.c_[gaps, np.exp(-gaps / 0.3)][seen > 0.6]
    middle, wide = (near.mean(0), near.std(0) + 1e-3) if len(near) else (np.zeros(8), np.ones(8))
    z = thumb_parts((x - mean) / spread, gaps, seen, middle, wide).astype(np.float32)
    share = (1 / np.maximum(np.bincount(y, minlength=5), 1) ** 0.5)[y]
    share, want = (share / share.sum()).astype(np.float32)[:, None], np.eye(5, dtype=np.float32)[y]
    params, state = [np.zeros((z.shape[1], 5), np.float32)], [(0, 0)]
    for i in range(1, steps + 1):
        w = params[0]
        adam(params, [z.T @ ((soft(z @ w) - want) * share) + pull * np.r_[np.zeros((1, 5), np.float32), w[1:]]], state, i, 0.03, 0.99)
    return dict(mean=mean, spread=spread, gap_mean=middle, gap_spread=wide, joint=params[0])


def fit_net(x, y, share, seed, width=24, steps=600, batch=512, drop=0.2, pull=0.005, top=6e-3):
    rng = np.random.default_rng(seed)
    n, mean, spread = x.shape[1], x.mean(0), x.std(0) + 1e-3
    params = [rng.uniform(-1, 1, (n, width)) / n ** 0.5, rng.uniform(-1, 1, width) / n ** 0.5, rng.uniform(-1, 1, (width, 5)) / width ** 0.5, np.zeros(5)]
    state = [(0, 0)] * 4
    for i in range(1, steps + 1):
        k = rng.choice(len(y), batch, p=share)
        z = (np.where(rng.random(batch)[:, None] < 0.75, tilt(x[k], rng), x[k]) - mean) / spread
        a = z @ params[0] + params[1]
        on = (a > 0) * (rng.random(a.shape) > drop) / (1 - drop)
        h = a * on
        d = (soft(h @ params[2] + params[3]) - np.eye(5)[y[k]]) / batch
        e = d @ params[2].T * on
        done = i / steps
        rate = top * (done / 0.3 if done < 0.3 else 0.5 + 0.5 * np.cos(np.pi * (done - 0.3) / 0.7)) + 1e-5
        params = [p * (1 - rate * pull) for p in params]
        adam(params, [z.T @ e, e.sum(0), h.T @ d, d.sum(0)], state, i, rate, 0.999)
    return params


def fit(xy, seen, y, sitting, hand):
    """Labelled points of one hand -> its model"""
    x = shape(xy, hand)
    share = 1 / np.bincount(y, minlength=5)[y]  # every finger counts the same, and so, half way, does every sitting
    _, k = np.unique([f"{s} {f}" for s, f in zip(sitting, y)], return_inverse=True)
    share = share / np.bincount(k)[k] ** 0.5
    nets = [fit_net(x, y, share / share.sum(), i) for i in range(5)]
    plain = dict(zip(("plain_mean", "plain_spread", "plain"), fit_plain(x, y)))
    return dict(plain, **fit_joint(x, thumb_gaps(xy), seen, y), net_mean=x.mean(0), net_spread=x.std(0) + 1e-3,
                **{name: np.array([n[j] for n in nets]) for j, name in enumerate("AaBb")})


def takes():
    """-> list of (round, name, frames) for every recorded take whose points are known"""
    out = []
    for f in sorted(gestures.FOLDER.glob("[0-9]*/*.npz")):
        name, frames = gestures.load(f)
        if frames is None:
            old = CACHE / "pinch" / f.name
            if not old.exists():
                continue
            with np.load(old) as d:
                frames = [(i * 1000 / 30, *(p if np.isfinite(p[0]).all() else (None, None))) for i, p in enumerate(zip(d["xy"], d["conf"]))]
        out.append((f.parent.name, name, frames))
    return out


def held(sitting, name, frames):
    """Points from the middle of a take, when the pinch is being held -> (xy, thumb sure, finger, sitting) per hand, or None"""
    part = [f for f in frames[int(0.35 * len(frames)):int(0.85 * len(frames))] if f[1] is not None]
    return [(np.array([f[1][h] for f in part]), np.array([f[2][h][4] for f in part]), HOLDS[name][h], sitting)
            if part and HOLDS[name][h] is not None else None for h in (0, 1)]


def typing():
    """Hands that only type: never a pinch."""
    out = []
    for f in sorted((CACHE / "pinch_typing").glob("*.npz")):
        with np.load(f) as d:
            ok = np.isfinite(d["xy"]).all((1, 2, 3))
            xy, conf = d["xy"][ok][::4], d["conf"][ok][::4]
        if len(xy):
            out.append([(xy[:, h], conf[:, h, 4], 0, "typing") for h in (0, 1)])
    return out


def true_labels(y, steering, xy, seen, since=None):
    """What one hand really did, where it can be told: y [n] as the game asked for it, -1 for frames to leave out.

    The player only ever steers with the index, whatever the target says. since: ms since the pinch began, where the game
    kept it; a closing hand looks like an index pinch whatever the finger, so the start of a hit is left out."""
    y = np.where(steering, 1, y)
    if since is not None:
        y[(y > 0) & ~steering & (since < CLOSING_MS)] = -1
    gaps = thumb_gaps(xy)
    asked = np.take_along_axis(gaps, np.maximum(y - 1, 0)[:, None], -1)[:, 0]
    seen = seen > 0.5
    index = seen & (gaps[:, 0] < 0.4) & (asked - gaps[:, 0] > 0.25)
    y[(y > 1) & index] = -1
    far = np.array([0, 0.8, 0.8, 0.9, 1.25])[np.maximum(y, 0)]  # the pinky hides the thumb most, so its tip is placed worst
    asked = np.take_along_axis(gaps, np.maximum(y - 1, 0)[:, None], -1)[:, 0]
    y[(y > 0) & seen & (asked > far)] = -1
    y[(y > 0) & seen & (gaps.min(-1) > (TOUCH + APART) / 2)] = -1  # not touching yet, or already let go
    y[(y == 0) & seen & (gaps.min(-1) < 0.35)] = -1  # still pinching when asked for open hands
    return y


def games():
    """Labelled frames from the target game -> like held(), one per round"""
    out = []
    for f in sorted((gestures.FOLDER / "games").glob("*/*.npz")):
        with np.load(f) as d:
            xy, asked, seen = d["xy"].astype(float), d["labels"], d["conf"][..., 4].astype(float)
            since = d["since"] if "since" in d else None
        pair = []
        for h in (0, 1):
            y = true_labels(asked[:, h], (asked[:, 0] == -1) & (h == 1), xy[:, h], seen[:, h], since if h else None)
            pair.append((xy[y >= 0, h], seen[y >= 0, h], y[y >= 0], f.parent.name))
        out.append(pair)
    return out


def used(skip=()):
    """Pinches from real use whose finger the picture names clearly -> like held(). skip: days to leave out, for tests.

    Both hands' middles, from the form's switch pinches. And left pinkies: the drills had them in one sitting only, with the pinky tip
    above the ring's, while in use it is below it in 8 or 9 frames of 10 (2026-12-24), and such a pinch was read as the ring. A hold counts
    whole, also the frames where the ring looks as close. Held-out days: 18 -> 30 of 32 pinky holds read right, the rest unchanged."""
    out = []
    for f in sorted(gestures.FOLDER.glob("switch/*/*.npz")) + sorted(gestures.FOLDER.glob("aim/*/*.npz")):
        day, stint = f.parent.name, f.parent.parent.name == "switch"
        if day in skip or f.stem in OTHERS:
            continue
        with np.load(f) as d:
            xy, conf = d["xy"].astype(float), d["conf"].astype(float)
        ok = np.isfinite(xy).all((1, 2, 3))
        if stint and ok.sum() >= 10:
            pair = []
            for h in (0, 1):
                gaps, seen = thumb_gaps(xy[ok, h]), conf[ok, h, 4]
                clear = (gaps[:, 1] < 0.25) & (gaps[:, 0] > 0.35) & (seen > 0.5)
                pair.append((xy[ok, h][clear], seen[clear], 2, "sw" + day))
            if all(len(q[0]) for q in pair):
                out.append(pair)
        for k in pinky_holds(xy[:, 0], conf[:, 0]):
            out.append([(xy[k[::2], 0], conf[k[::2], 0, 4], 4, "use" + day), None])
    return out


def pinky_holds(xy, conf):
    """One hand's points -> frame numbers of every hold that is a pinky pinch"""
    ok = np.isfinite(xy).all((1, 2)) & (np.median(conf, 1) > 0.6)
    gaps = np.full((len(xy), 4), 9.0)
    gaps[ok] = thumb_gaps(xy[ok])
    near, out = np.flatnonzero(gaps.min(1) < TOUCH), []
    for k in np.split(near, np.flatnonzero(np.diff(near) > 3) + 1):
        if len(k) < 6:
            continue
        two = np.sort(gaps[k], 1)
        clear = (two[:, 0] < 0.3) & (two[:, 1] - two[:, 0] > 0.25) & (conf[k, 4] > 0.5)
        n = np.bincount(gaps[k].argmin(1)[clear], minlength=4)
        if n[3] >= 4 and n[3] >= 0.85 * n.sum() and n[3] >= 0.3 * len(k):
            out.append(k)
    return out


def learn(takes_, quiet, played=()):
    """-> the model of the left and of the right hand"""
    out = []
    for hand in (0, 1):
        parts = [p[hand] for p in [held(*t) for t in takes_] + list(quiet) + list(played) if p[hand] is not None and len(p[hand][0])]
        xy, seen = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        y = np.concatenate([np.broadcast_to(p[2], len(p[0])) for p in parts]).astype(int)
        out.append(fit(xy, seen, y, np.concatenate([[p[3]] * len(p[0]) for p in parts]), hand))
    return out


def share(name, frames, reader):
    """How much of a drill take was read as the finger that was asked for"""
    reads = [reader(f[1], f[2])[1] for f in frames if f[1] is not None]
    return float(np.mean([r is not None and r.argmax() == HOLDS[name][1] for r in reads])) if reads else 0.0


def train():
    """Learn from every take and save. -> number of takes"""
    import coach  # it needs this module
    all_ = takes()
    new = MODEL.with_suffix(".new.npz")
    np.savez(new, **{f"{k}_{part}": v for k, m in zip(("left", "right"), learn(all_, typing(), games() + coach.marks() + used())) for part, v in m.items()})
    new.replace(MODEL)
    return len(all_)


if __name__ == "__main__":
    all_, quiet = takes(), typing()
    for r in sorted({t[0] for t in all_}):
        seen, unseen = [t for t in all_ if t[0] != r], [t for t in all_ if t[0] == r]
        if not seen:
            continue
        model = learn(seen, quiet[::2])
        table, frames = np.zeros((5, 5), int), []
        for _, name, fr in unseen:
            part = [f for f in fr[int(0.35 * len(fr)):int(0.85 * len(fr))] if f[1] is not None]
            for h, k in enumerate(HOLDS[name]):
                if part and k is not None:
                    p = read(model[h], np.array([f[1][h] for f in part]), np.array([f[2][h][4] for f in part]), h)
                    table[k, p.mean(0).argmax()] += 1
                    frames.append((p.argmax(1) == k).mean())
        print(f"round {r}, learned from the others: {np.trace(table)}/{table.sum()} hands right, {100 * np.mean(frames):.0f}% of frames")
        print("  rows: held open/index/middle/ring/pinky, columns: read as\n" + "\n".join("  " + " ".join(f"{n:3d}" for n in row) for row in table))
    if "--score" not in sys.argv:
        t = time.perf_counter()
        print("learned from", train(), "takes in", round(time.perf_counter() - t, 1), "s")
