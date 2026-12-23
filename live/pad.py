"""Hand movement in the picture -> movement on a flat pad, the same everywhere and in every sitting. Nothing to set up.

Away from the player (toward the screen) is up. Distances are measured in hand sizes, so sitting closer changes nothing.
"""
import numpy as np

HIGH = 9 / 16    # height of the screen and of the game field, in widths
REACH = 0.75     # pad widths per knuckle width of movement
SURE = 0.7       # points less sure than this (middle one of the hand's 21) are a guess: the pad waits for good ones
JUMP = 0.25      # pad widths in one frame: the tracker jumping, not a hand
SETTLE = 0.03    # how fast the measured hand size follows the hand: slow, or turning the wrist would change the speed


def spot(hand):
    """Where a pinch is, from one hand's points: halfway between the end of the index finger and the knuckles.
    The finger moves as far down as up, the knuckles keep it steady."""
    return (hand[[7, 8]].mean(0) + hand[[5, 9, 13, 17]].mean(0)) / 2


class Pad:
    def __init__(self):
        self.at, self.last, self.size = np.zeros(2), None, None

    def __call__(self, hand, sure=1.0):
        """Right hand points [21, 2], any unit, and how sure the tracker is -> running place on the pad; only its changes mean anything"""
        if sure < SURE:
            self.last = None
            return self.at
        now, size = spot(hand), np.hypot(*(hand[5] - hand[17]))
        self.size = size if self.size is None else self.size + SETTLE * (size - self.size)
        if self.last is not None:
            step = (now - self.last) * REACH / self.size
            if np.hypot(*step) <= JUMP:
                self.at = self.at - step  # the camera faces the player: both ways are mirrored
        self.last = now
        return self.at
