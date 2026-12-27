"""Hands off the typing surface: they pinch, they do not type (the user only types on a surface, 2026-12-24).

One camera cannot see height, but it sees the pose. On the cushion the fingertips hang about one palm width below the knuckles;
in the air, or on the laptop's own keyboard, they are level with them. A lifted hand also hangs from the wrist and shows the palm,
so the wrist drops below the knuckles, but some camera places show that while typing too: it only counts along with a small drop.
Replay: experiments/sweep_20261224/lift3.py. COUCH_LIFT=0 turns this off.
"""
import os
from collections import deque

import numpy as np

ON = os.environ.get("COUCH_LIFT", "1") != "0"
LEVEL, HALF, BACK = 0.45, 0.6, 0.1  # fingertips below the knuckles, palm widths, mean of both hands: off the surface under this /
                                    # under this if the wrists hang too / this much more to count as back on it
HANG = 0.1            # wrist below the knuckles, palm widths, both hands
SURE = 0.6            # median confidence of a hand worth reading
LAND_MS = 300         # after coming down, the landing itself still reads as letters
CLOSED, OPEN = 0.5, 0.3  # chance that a pinch is on / off again
DELETERS = {1: 160, 4: 100}  # class of pinch.Reader, the same finger of both hands: held this many ms to delete. Index, asked for 2026-12-25:
# read right 94 and 98% of the time in the drills, against 84 and 67% for the pinkies, which still work. Index-index held 160 ms by accident:
# 0 in 6.6 min of practice, 17 in 37 min of form and board typing, most in the first 1.3 s; at 100 ms 30.
WAIT_MS, EVERY_MS = 450, 90  # a held delete: to its first repeat / between repeats


def tilt(p):
    width = np.linalg.norm(p[5] - p[17])
    return (p[0, 1] - p[[5, 9, 13, 17], 1].mean()) / max(width, 1.0)


def drop(p):
    width = np.linalg.norm(p[5] - p[17])
    return (p[[8, 12, 16, 20], 1].mean() - p[[5, 9, 13, 17], 1].mean()) / max(width, 1.0)


class Lift:
    def __init__(self):
        self.reset()

    def reset(self):
        self.past, self.up, self.came_down = deque(maxlen=5), False, -1e9
        self.since = self.next = None
        self.finger, self.armed = None, set()  # which pair is deleting / pairs seen apart since typing began: the click that began it is an index pinch
        self.pinched = False  # deleting, wherever the hands are

    def step(self, xy, conf, t):
        """-> True while letters should be ignored"""
        if not ON:
            return False
        if np.isfinite(xy).all() and np.median(conf, 1).min() >= SURE:  # a badly seen hand says nothing: stay as it was
            self.past.append((min(tilt(xy[0]), tilt(xy[1])), (drop(xy[0]) + drop(xy[1])) / 2))
            hang, low = np.median(self.past, 0)
            need = (HALF if hang > HANG else LEVEL) + (BACK if self.up else 0)
            if len(self.past) >= 3 and (low < need) != self.up:
                self.up = not self.up
                if not self.up:
                    self.came_down = t
        return self.away() or t - self.came_down < LAND_MS

    def away(self):
        """Not typing: hands in the air, or deleting"""
        return self.up or self.pinched

    def backspace(self, sure, t):
        """sure: smoothed chances of both hands -> True each time the same finger pinched on both hands (DELETERS) deletes a letter.
        The hands need not be lifted: deleting pinches were held up to 3 s in hands that did not count as lifted. Nothing was deleted
        and the way there read as letters."""
        low = {f: min(s[f] for s in sure) for f in DELETERS}
        self.armed |= {f for f in low if low[f] < OPEN}
        if self.finger is not None and low[self.finger] < OPEN:
            if self.pinched:
                self.came_down = t
            self.finger, self.since, self.next, self.pinched = None, None, None, False
        if self.finger is None:
            self.finger = next((f for f in low if f in self.armed and low[f] >= CLOSED), None)
            if self.finger is None:
                return False
            self.since, self.next = t, t + DELETERS[self.finger]
        if t < self.next:
            return False
        self.next = t + (EVERY_MS if self.pinched else WAIT_MS)
        self.pinched = True
        return True


class Settle:
    """The first seconds of a note: hands still travelling from the click to a comfortable place type nothing.

    They rest for a moment where they clicked, which passes for a landing, and the journey after it read as a "t": 9 of 22 notes
    of 2026-12-24 began with one, 2 with this. Typing moves one hand at a time, a journey both. Replay: experiments/sweep_20261224/settle.py"""
    WINDOW_MS, GO, STOP = 400, 0.3, 0.12  # travel of the hand that moved least, over this long, in palm widths: a journey / it is over
    UNTIL_MS, MOST = 900, 1  # only this soon after the landing, and before this many letters; 2500, 2 also ate "pap" of "paper"

    def __init__(self):
        self.past, self.start, self.away = deque(), None, False

    def step(self, xy, t, letters):
        """-> (hands are on their way: ignore letters, they have just arrived: start the note over)"""
        if not np.isfinite(xy).all():
            return self.away, False
        self.start = t if self.start is None else self.start
        self.past.append((t, xy[:, [5, 9, 13, 17]].mean(1), np.linalg.norm(xy[:, 5] - xy[:, 17], axis=1)))
        while self.past[0][0] < t - self.WINDOW_MS:
            self.past.popleft()
        width = np.median([w for *_, w in self.past], 0)
        far = (np.linalg.norm(self.past[-1][1] - self.past[0][1], axis=1) / np.maximum(width, 1.0)).min()
        if self.away and far < self.STOP:
            self.away, self.start = False, t
            return False, True
        if not self.away and far > self.GO and t - self.start < self.UNTIL_MS and letters < self.MOST:
            self.away = True
        return self.away, False
