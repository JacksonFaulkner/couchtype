"""Target game: pinch the right index to steer a dot onto a target, then hit it with the pinch the target names.

The game knows which pinch it asked for, so the player practises and every hit is a labelled example for pinch.py.
Any closed right hand steers and, held long enough, hits: a wrong reading slows the player down but never blocks them.
"""
import random
import time

import numpy as np

import gestures
from mouse import FLOOR, KEEP, LATEST_MS, LOST_MS, Slide
from pad import HIGH

SIZE = 0.05                   # target radius
CLOSED, OPENED = 0.5, 0.3     # chance of any pinch that closes / opens a hand
HOLD_MS, SLOW_MS = 500, 900   # a hit counts after this when read right / when read wrong; a steady hold makes better examples than a tap
GO_MS = 500                   # both hands closed this long starts a round
KINDS = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 0, 0]  # right finger per target of a round; 0: both hands open, no pinch
OPEN_MS, LAND_MS = 3000, 1000  # an open-hands target lasts this long / its first part is not used, the hands may still be opening
STEADY = 0.6                  # share of a stroke's path that must bring the dot closer: a dot gone wild is the tracker, not the player
REACH = 0.08                  # a steering pinch must travel this far (pad widths) to count as an example


class Hand:
    def __init__(self):
        self.closed, self.began, self.seen, self.pinch, self.proof = False, 0.0, -1e9, 0.0, np.zeros(4)

    def step(self, chance, t):
        """-> True on the frame the hand opens"""
        if chance is None:
            if self.closed and t - self.seen > LOST_MS:
                self.closed = False
                return True
            return False
        self.seen, self.pinch = t, 0.35 * self.pinch + 0.65 * (1 - chance[0])
        if self.closed and self.pinch < OPENED:
            self.closed = False
            return True
        if not self.closed and self.pinch > CLOSED:
            self.closed, self.began, self.proof = True, t, np.zeros(4)
        if self.closed:
            self.proof = KEEP * self.proof + np.log(np.asarray(chance[1:]) + FLOOR)  # as the mouse does: later frames count more
        return False

    def finger(self):
        return 1 + int(self.proof.argmax()) if self.proof.any() else 0


class Game:
    def __init__(self, seed=None):
        self.rng, self.round, self.history = random.Random(seed), 0, []
        self.left, self.right, self.dot = Hand(), Hand(), np.array([0.5, HIGH / 2])
        self.stage, self.examples, self.note, self.both = "wait", [], "", None  # wait, steer, hit, open, learn

    def start(self, t):
        self.kinds = self.rng.sample(KINDS, len(KINDS))
        self.round, self.examples, self.hits, self.started = self.round + 1, [], [], t
        self.steer = [0, 0]  # steering frames read as index, all
        self.next(t)

    def next(self, t):
        if len(self.hits) == len(KINDS):
            self.stage = "learn"
            return
        while True:
            spot = np.array([self.rng.uniform(0.1, 0.9), self.rng.uniform(0.1, HIGH - 0.1)])
            if np.hypot(*(spot - self.dot)) > 0.2:
                break
        self.target, self.want, self.since = spot, self.kinds[len(self.hits)], t
        self.stage = "steer" if self.want else "open"
        self.path, self.part, self.hook = [], [], None  # path: frames of finished strokes; part: of the current one

    def skip(self, t):
        """The player gives up on this target: nothing is learned from it."""
        if self.stage in ("steer", "hit", "open"):
            self.hits.append((self.want, -1, t - self.since))
            self.next(t)

    def step(self, hands, xy, conf, t):
        """hands: as for Mouse.step. Call save() when .stage is "learn", then learned()."""
        (left, _), (right, place) = hands or ((None, None), (None, None))
        self.now = t
        self.left.step(left, t)
        opened = self.right.step(right, t)
        L, R = self.left, self.right
        if self.stage == "wait":
            self.both = (self.both if self.both is not None else t) if L.closed and R.closed else None
            if self.both is not None and t - self.both > GO_MS:
                self.both = None
                self.start(t)
        elif self.stage == "steer":
            self.move(opened, right, place, xy, conf, t)
        elif self.stage == "open":
            self.rest(left, right, xy, conf, t)
        elif self.stage == "hit":
            self.hit(opened, right, xy, conf, t)

    def move(self, opened, right, place, xy, conf, t):
        R = self.right
        if opened or not R.closed:  # the left hand does not matter here: misread as pinching, it would block the player
            self.stroke()
            return
        if right is None or place is None:
            return
        if self.hook is None:
            self.hook, self.travel, self.way, self.from_ = Slide(t), 0.0, 0.0, np.hypot(*(self.dot - self.target))
        step = self.hook.step(place, t)
        self.travel, self.way = max(self.travel, self.hook.travel()), self.way + np.hypot(*step)
        self.part.append((xy, conf, -1, 1, right.argmax() == 1))
        self.dot = np.clip(self.dot + step, 0, [1, HIGH])
        if np.hypot(*(self.dot - self.target)) < SIZE:
            self.stroke()
            self.examples += [p[:4] for p in self.path[::3]]
            self.steer = [self.steer[0] + sum(p[4] for p in self.path), self.steer[1] + len(self.path)]
            self.stage, self.arrived, self.part, self.first, self.held, self.last = "hit", t, [], None, 0.0, t

    def rest(self, left, right, xy, conf, t):
        """Both hands open: every frame is an example of no pinch, and any pinch read is a false one."""
        if left is not None and right is not None and t - self.since > LAND_MS:
            self.part.append((xy, conf, 0, 0, right.argmax()))
        if t - self.since > LAND_MS + OPEN_MS:
            reads = np.array([p[4] for p in self.part], int)
            wrong = reads[reads > 0]
            self.examples += [p[:4] for p in self.part[::3]]
            self.hits.append((0, int(np.bincount(wrong).argmax()) if len(wrong) > 0.1 * len(reads) else 0, t - self.since))
            self.next(t)

    def stroke(self):
        """A steering pinch ended: keep it as an example only if the hand really moved and went steadily for the target."""
        closer = self.from_ - np.hypot(*(self.dot - self.target)) if self.hook is not None else 0
        if self.hook is not None and self.travel > REACH and closer > STEADY * self.way:
            self.path += self.part[2:]
        self.part, self.hook = [], None

    def hit(self, opened, right, xy, conf, t):
        L, R = self.left, self.right
        fresh = R.began > self.arrived and L.closed  # let go of the steering pinch first, leader held
        past, self.last = t - self.last, t
        if not (fresh and R.closed):
            self.note = "Open your right hand" if R.closed and R.began <= self.arrived else "Hold the left pinch" if not L.closed else ""
            return
        self.note = ""
        if right is not None:
            self.part.append((xy, conf, 1, self.want, t - R.began))
        self.held += past  # over all tries, so a flicker does not start the wait again
        now, read = t - max(R.began, L.began), R.finger()
        if now >= LATEST_MS and self.first is None:
            self.first = read
        if now >= LATEST_MS and self.held >= (HOLD_MS if read == self.want else SLOW_MS):
            self.score(t)

    def score(self, t):
        first = self.first or self.right.finger()
        self.examples += self.part
        self.hits.append((self.want, first, t - self.since))
        self.next(t)

    def save(self, folder):
        """Store the labelled frames and note the round's scores, read by a model that had not seen them."""
        good = sum(w == f for w, f, _ in self.hits)
        self.history.append(dict(read=round(100 * good / len(self.hits)), steer=round(100 * self.steer[0] / max(self.steer[1], 1)),
                                 seconds=round(float(np.median([s for w, _, s in self.hits if w])) / 1e3, 1),
                                 missed={str(k): sum(w == k != f for w, f, _ in self.hits) for k in range(5)}))
        if self.examples:
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / f"{time.time_ns() // 10 ** 6}.npz", xy=np.array([e[0] for e in self.examples], np.float32),
                                conf=np.array([e[1] for e in self.examples], np.float32), labels=np.array([e[2:4] for e in self.examples]),
                                since=np.array([e[4] if len(e) > 4 else 0 for e in self.examples], np.float32))  # ms since the pinch began, for hits

    def learned(self):
        self.stage, self.both = "wait", None

    def view(self):
        out = dict(stage=self.stage, round=self.round, dot=self.dot.round(4).tolist(), closed=[self.left.closed, self.right.closed],
                   read=self.right.finger() if self.right.closed else 0, note=self.note, history=self.history, size=SIZE)
        if self.stage == "open":
            out.update(share=min((self.now - self.since) / (LAND_MS + OPEN_MS), 1), want=0, done=len(self.hits), of=len(KINDS))
        if self.stage in ("steer", "hit"):
            out.update(target=self.target.round(4).tolist(), want=self.want, done=len(self.hits), of=len(KINDS))
        return out


FOLDER = gestures.FOLDER / "games"
