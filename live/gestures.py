"""Recorded hand gestures: what the page asked for, the hand points seen, and whether the air mouse gets it right.

  python live/gestures.py            score every recording with the current live/mouse.py and pinch model (which learned from them: see pinch.py for unseen ones)
"""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from mouse import Mouse
import pad as pad_module
from pad import Pad

FOLDER = Path(os.environ.get("COUCH_GESTURES", Path(__file__).resolve().parent.parent / "data_gestures"))  # hand points and a camera clip per take; stays on this Mac
NAMES = ["move-left", "move-right", "move-up", "move-down", "scroll-up", "scroll-down", "click", "double", "drag-left", "drag-right",
         "right-click", "escape", "new-tab", "down", "up", "right", "left", "leader-only", "open-wave", "rest",
         "hold-open", "hold-index", "hold-middle", "hold-ring", "hold-pinky"] + [f"lead-{l}-{r}" for l in range(4) for r in range(4)]  # the last row is the drill, scored by pinch.share


class Dry:
    """Pretend pointer: notes what would have happened."""
    size = (1512.0, 982.0)

    def __init__(self):
        self.pos, self.downs, self.dragged, self.wheel, self.path = np.array([756.0, 491.0]), [], np.zeros(2), 0.0, np.zeros(2)
        self.taps = []  # right clicks, new tabs and keys, without repeats

    def allowed(self):
        return True

    def where(self):
        return 756.0, 491.0  # every pinch starts mid-screen, so edges never hide a movement

    def move(self, pos, held):
        step = np.asarray(pos) - self.pos
        self.pos = np.array(pos, float)
        self.path += step
        if held:
            self.dragged += step

    def button(self, down, pos, clicks):
        self.pos = np.array(pos, float)
        if down:
            self.downs.append(clicks)

    def tap(self, name, pos):
        self.taps.append(name)

    def key(self, name, again=False):
        if not again:
            self.taps.append(name)

    def scroll(self, pixels):
        self.wheel += pixels


def towards(v, least=30):
    if np.abs(v).max() < least:
        return ""
    return ("right" if v[0] > 0 else "left") if abs(v[0]) > abs(v[1]) else ("down" if v[1] > 0 else "up")


PINKY_NEAR = 0.45  # left pinky tip this close to the thumb tip, in palms (wrist to middle knuckle): a pinky pinch whatever the reader says.
# The reader had almost no left pinky examples and read it as open (2026-12-20); relaxed, the tips are ~1.6 palms apart, under 0.27 in 1% of frames.


TURNED = np.r_[0:5, 17:21, 13:17, 9:13, 5:9]


def in_order(xy):
    """One hand's points with its four fingers named from the thumb outwards. In left pinky pinches the tracker often names them in
    reverse, thumb right (seen on video, 2026-12-22): the knuckle next to the base of the thumb is the index. With this the measure
    below fires on 56% of held left pinky frames instead of 1%, on 1% of held index and on no other finger, open hand or typing."""
    d = lambda a, b: np.hypot(*(xy[a] - xy[b]))
    return xy[TURNED] if d(2, 17) + d(1, 17) + d(2, 13) < d(2, 5) + d(1, 5) + d(2, 9) else xy


def pinky(xy, chance):
    """Left hand only: a pinky tip touching the thumb, measured, overrides the reader."""
    if chance is None or not np.isfinite(xy).all():
        return chance
    xy = in_order(xy)
    palm = np.hypot(*(xy[9] - xy[0]))
    d = [np.hypot(*(xy[k] - xy[4])) / palm for k in (8, 12, 16, 20)]
    if max(d) > 3:  # broken hand points (tracker glitch), not a hand
        return chance
    if d[3] < PINKY_NEAR and d[3] < 0.7 * min(d[:3]):
        return np.array([0.04, 0.02, 0.02, 0.07, 0.85])
    return chance


def seen(reader, xy, conf, pad, left_pad=None):
    """Tracker points -> what Mouse.step wants. With left_pad, the left hand's place comes too (the scroll anchor)."""
    if xy is None:
        return None
    chances = list(reader(xy, conf))
    if pad_module.FIXES:  # a badly tracked hand says nothing: the pinch stays as it was. Read anyway, it seemed to let go and close again
        chances = [None if np.median(conf[h]) < pad_module.SURE else c for h, c in enumerate(chances)]
    chances[0] = pinky(xy[0], chances[0])
    return [(c, pad(xy[1], np.median(conf[1])) if h else (left_pad(xy[0]) if left_pad is not None and c is not None else None)) for h, c in enumerate(chances)]


def replay(frames, reader):
    """frames: list of (t, xy [2,21,2] or None, conf [2,21] or None) -> name of the gesture the air mouse acted on"""
    out = Dry()
    mouse, pad, left_pad = Mouse(out), Pad(), Pad()
    for t, xy, conf in frames:
        before = mouse.act
        mouse.step(seen(reader, xy, conf, pad, left_pad), t)
        if mouse.act and not before:  # a new pinch starts from the pointer, not from where the last one ended
            out.pos = np.array(out.where())
    mouse.reset()
    total = out.path
    if out.taps:
        return " + ".join(out.taps + ["click"] * len(out.downs))
    if out.downs:
        way = towards(out.dragged)
        return "drag-" + way if way else "double" if max(out.downs) == 2 else "click" if len(out.downs) == 1 else f"{len(out.downs)} clicks"
    if abs(out.wheel) > max(30, np.abs(total).max()):
        return "scroll-up" if out.wheel > 0 else "scroll-down"  # named after the way the hand went
    return "move-" + towards(total) if towards(total) else "nothing"


def right(name, saw):
    if name.startswith("lead-"):  # leader drill: right if it did the bind on that pair
        import mouse
        return str(saw).split(" + ")[0] == mouse.ACTS.get((int(name[5]), int(name[7])), "nothing")  # first thing it did; a held repeat is fine
    return saw == ("nothing" if name in ("leader-only", "open-wave", "rest") else name)


def save(path, name, frames, saw, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, name=name, saw=saw, **extra, t=np.array([f[0] for f in frames]),
                        xy=np.array([np.full((2, 21, 2), np.nan) if f[1] is None else f[1] for f in frames], np.float32),
                        conf=np.array([np.zeros((2, 21)) if f[1] is None else f[2] for f in frames], np.float32))


def board_note(event):
    """One event of the sticky board, with the page's wall time in ms. The hand points of each try are in the switch stint saved at that time."""
    path = FOLDER / "board" / time.strftime("%Y%m%d") / f"{int(event['round'])}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(event) + "\n")


def load(path):
    """-> name, frames; frames is None for takes from before the typing tracker was used (their points are in data_cache)"""
    with np.load(path, allow_pickle=False) as d:
        if "xy" not in d:
            return str(d["name"]), None
        return str(d["name"]), [(float(t), *((xy.astype(float), c.astype(float)) if np.isfinite(xy).all() else (None, None))) for t, xy, c in zip(d["t"], d["xy"], d["conf"])]


if __name__ == "__main__":
    import pinch

    reader = pinch.Reader(sys.argv[1]) if len(sys.argv) > 1 else pinch.Reader()
    tally, wrong = Counter(), Counter()
    for _, name, frames in pinch.takes():
        if name.startswith("hold-"):
            continue
        saw = replay(frames, reader)
        tally[name] += 1
        if not right(name, saw):
            wrong[name, saw] += 1
    for name in NAMES:
        if tally[name]:
            bad = {s: k for (n, s), k in wrong.items() if n == name}
            print(f"{name:12s} {tally[name] - sum(bad.values())}/{tally[name]} right", f"  read as {bad}" if bad else "")
    print(f"all          {sum(tally.values()) - sum(wrong.values())}/{sum(tally.values())} right")
