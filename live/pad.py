"""Hand movement in the picture -> movement on a flat pad, the same everywhere and in every sitting. Nothing to set up.

Away from the player (toward the screen) is up. Distances are measured in hand sizes, so sitting closer changes nothing.
"""
import numpy as np

HIGH = 9 / 16    # height of the screen and of the game field, in widths
REACH = 0.75     # pad widths per knuckle width of movement
WHOLE = False    # the pointer follows the middle of the whole hand too: 15% less shake at rest, aim the same (114 slides, 2026-12-23)
SURE = 0.7       # points less sure than this (middle one of the hand's 21) are a guess: the pad waits for good ones
JUMP = 0.25      # pad widths in one frame: the tracker jumping, not a hand
FIXES = True     # the seven fixes of 2026-12-24, found by replaying recorded rounds; False: everything as before
STRAY = 0.10     # pad widths: a joint stepping this far from the others in one frame is a tracker glitch and does not count
SQUASHED = 0.35  # a hand narrower than this, in knuckle widths, is no hand: the tracker put all points on a line
SETTLE = 0.03    # how fast the measured hand size follows the hand: slow, or turning the wrist would change the speed


STEERING, SHARE = [7, 8, 5, 9, 13, 17], np.array([2, 2, 1, 1, 1, 1]) / 8  # the joints of spot() and their weights


def spot(hand):
    """Where a pinch is, from one hand's points: halfway between the end of the index finger and the knuckles.
    The finger moves as far down as up, the knuckles keep it steady."""
    at = (hand[[7, 8]].mean(0) + hand[[5, 9, 13, 17]].mean(0)) / 2
    return (at + hand.mean(0)) / 2 if WHOLE else at


class Pad:
    def __init__(self):
        self.at, self.last, self.size, self.joints = np.zeros(2), None, None, None

    def __call__(self, hand, sure=1.0):
        """Right hand points [21, 2], any unit, and how sure the tracker is -> running place on the pad; only its changes mean anything"""
        if sure < SURE or FIXES and self.size is not None and np.ptp(hand, 0).min() < SQUASHED * self.size:
            self.last = None
            return self.at
        now, size = spot(hand), np.hypot(*(hand[5] - hand[17]))
        self.size = size if self.size is None else self.size + SETTLE * (size - self.size)
        if self.last is not None:
            step = self.agreed(hand) if FIXES and not WHOLE else (now - self.last) * REACH / self.size
            if np.hypot(*step) <= JUMP:
                self.at = self.at - step  # the camera faces the player: both ways are mirrored
        self.last, self.joints = now, np.array(hand, float)
        return self.at

    def agreed(self, hand):
        """The step of spot(), without joints that fly off on their own."""
        steps = (np.asarray(hand, float) - self.joints)[STEERING] * REACH / self.size
        ok = np.hypot(*(steps - np.median(steps, 0)).T) <= STRAY
        w = SHARE * ok if ok.sum() >= 3 else SHARE
        return (steps * w[:, None]).sum(0) / w.sum()
