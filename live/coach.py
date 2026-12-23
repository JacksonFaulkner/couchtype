"""Coach: the page asks for a pinch and shows what the reader thinks, live. The player freezes the picture where it is wrong,
marks the moment and says what the hand really did; the reader learns from every mark (pinch.train reads them through marks()).
"""
import collections
import json
import time

import numpy as np

import gestures
import mouse
import pinch

SHOW_MS = 10000
# A marked pinch needs the thumb near SOME fingertip, never the marked one: the tracker often names the fingers wrongly (in held left middle
# pinches it puts the thumb on the index, 0.05 hand sizes, and the middle 2.3 away). The player knows which finger it was.
NAMES = ("open", *mouse.FINGERS)


def folder():
    return gestures.FOLDER / "coach"


class Coach:
    def __init__(self):
        self.session, self.frames = time.strftime("%Y%m%d%H%M%S"), collections.deque(maxlen=1800)
        self.hands, self.frozen, self.saved, self.last = [mouse.Pinch(), mouse.Pinch()], None, [], None

    @staticmethod
    def chances(reader, xy, conf):
        if xy is None:
            return [None, None]
        out = list(reader(xy, conf))
        out[0] = gestures.pinky(xy[0], out[0])
        return out

    def step(self, reader, xy, conf, t):
        c = self.chances(reader, xy, conf)
        for hand, x in zip(self.hands, c):
            hand.step(x, t)
        if self.frozen is None:
            self.frames.append((t, xy, conf))
        return dict(t=t, p=[None if x is None else np.round(x, 3).tolist() for x in c], app=[h.finger for h in self.hands], tap=[h.ended for h in self.hands])

    def freeze(self, on):
        self.frozen = [f for f in self.frames if f[0] > self.frames[-1][0] - SHOW_MS] if on and self.frames else None
        if not on:
            self.frames.clear()

    def view(self, reader):
        """The frozen seconds, read by the reader in use now"""
        hands, out = [mouse.Pinch(), mouse.Pinch()], []
        for t, xy, conf in self.frozen or []:
            c = self.chances(reader, xy, conf)
            for hand, x in zip(hands, c):
                hand.step(x, t)
            out.append(dict(t=t, p=[None if x is None else np.round(x, 3).tolist() for x in c], app=[h.finger for h in hands]))
        return out

    def sure(self, reader):
        """How sure the reader is of the last mark, on the frames that were kept"""
        if not self.last:
            return None
        got = [(self.chances(reader, xy, conf)[hand], finger) for hand, finger, frames in self.last for _, xy, conf in frames]
        return float(np.mean([0 if g is None else g[finger] for g, finger in got]))

    def mark(self, hand, finger, a, b, asked):
        """Between camera times a and b this hand (0 left, 1 right) really did this (0 open, 1 index .. 4 pinky)."""
        part = [f for f in self.frozen or [] if a <= f[0] <= b]
        seen = [f for f in part if f[1] is not None and np.isfinite(f[1][hand]).all()]
        if not seen:
            return dict(used=0, of=len(part), says="The camera lost your hands there. That is tracking, not training: nothing to learn from it.")
        gaps = pinch.thumb_gaps(np.array([f[1][hand] for f in seen]))
        thumb = np.array([f[2][hand][4] for f in seen]) > 0.5
        # Open is taken at the player's word even where the thumb looks close: seen from the camera a thumb behind the index seems to touch it.
        good = ~(thumb & (gaps.min(1) > pinch.APART)) if finger else np.ones(len(seen), bool)
        kept = [f for f, ok in zip(seen, good) if ok]
        if not kept:
            return dict(used=0, of=len(part), says="The tracked thumb is not near any finger there. The hand points are wrong or the mark is off: not used.")
        self.saved.append([self.save(hand, finger, kept, asked)])
        self.last = [(hand, finger, kept)]
        return dict(used=len(kept), of=len(part), says=f"Marked {('left', 'right')[hand]} {NAMES[finger]}: {len(kept)} of {len(part)} frames used")

    def save(self, hand, finger, kept, asked):
        path = folder() / self.session / f"{time.time_ns() // 10 ** 6}-{hand}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, hand=hand, finger=finger, asked=json.dumps(asked), t=np.array([f[0] for f in kept]),
                            xy=np.array([f[1] for f in kept], np.float32), conf=np.array([f[2] for f in kept], np.float32))
        return path

    def rest(self, reader, a, b):
        """The player kept both hands open between these times: every pinch read there was false. Kept only if there were any."""
        kept = [f for f in self.frames if a <= f[0] <= b and f[1] is not None and np.isfinite(f[1]).all()]
        if len(kept) < 30:
            return dict(used=0, says="Saw too little of your hands to learn from that rest")
        read = np.array([[0 if c is None else int(np.argmax(c)) for c in self.chances(reader, xy, conf)] for _, xy, conf in kept])
        wrong = [h for h in (0, 1) if (read[:, h] > 0).any()]
        if not wrong:
            return dict(used=0, says="Rest: no false pinches")
        self.saved.append([self.save(h, 0, kept, "rest") for h in wrong])
        self.last = [(h, 0, kept) for h in wrong]
        most = lambda h: NAMES[np.bincount(read[read[:, h] > 0, h], minlength=5).argmax()]
        return dict(used=len(kept), says="Rest, false pinches: " + ", ".join(f"{('left', 'right')[h]} {(read[:, h] > 0).mean():.0%} (mostly {most(h)})" for h in wrong))

    def teach(self, reader, asked, a, b):
        """The player held the pinch asked for between these times. asked: finger 0-3 or None for the left and right hand."""
        self_saved, says, last = [], [], []
        for h, k in enumerate(asked):
            if k is None:
                continue
            part = [f for f in self.frames if a <= f[0] <= b and f[1] is not None and np.isfinite(f[1][h]).all()]
            if part:  # let go in between: the thumb is in view and away from every finger
                gaps, thumb = pinch.thumb_gaps(np.array([f[1][h] for f in part])).min(1), np.array([f[2][h][4] for f in part]) > 0.5
                part = [f for f, away in zip(part, thumb & (gaps > pinch.APART)) if not away]
            name = f"{('left', 'right')[h]} {NAMES[k + 1]}"
            if len(part) < 30:
                says.append(f"{name}: saw too little of the pinch")
                continue
            right = np.mean([c is not None and int(np.argmax(c)) == k + 1 for c in (self.chances(reader, xy, conf)[h] for _, xy, conf in part)])
            says.append(f"{name}: read right {right:.0%} of the time")
            self_saved.append(self.save(h, k + 1, part, "teach"))
            last.append((h, k + 1, part))
        if self_saved:
            self.saved.append(self_saved)
            self.last = last
        return dict(used=len(self_saved), says="Taught " + ", ".join(says))

    def undo(self):
        if not self.saved:
            return False
        for path in self.saved.pop():
            path.unlink(missing_ok=True)
        self.last = None
        return True


def pinches_read(reader):
    """Share of the frames in recorded takes, pinches held on purpose, that are read as the right finger: guards against
    learning so much "open" that real pinches vanish."""
    good = []
    for take in pinch.takes():
        for hand, part in enumerate(pinch.held(*take)):
            if part is not None and part[2]:
                good.append((pinch.read(reader.model[hand], part[0], part[1], hand).argmax(1) == part[2]).mean())
    return float(np.mean(good)) if good else 1.0


def marks():
    """Every mark made so far -> like pinch.held(): (xy, thumb sure, finger, sitting) for the marked hand, None for the other"""
    out = []
    for f in sorted(folder().glob("*/*.npz")):
        with np.load(f, allow_pickle=False) as d:
            hand, n = int(d["hand"]), len(d["xy"])
            pair = [None, None]
            pair[hand] = d["xy"][:, hand].astype(float), d["conf"][:, hand, 4].astype(float), np.full(n, int(d["finger"])), "coach-" + f.parent.name
        out.append(pair)
    return out
