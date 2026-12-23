"""Web navigation: single taps become commands. No word model here, so only a few keys count.

Modes: "move" (commands), "pick" (two letters name a link), "type" (normal reading, used for searches and text boxes).
"""
import numpy as np

LETTERS = " abcdefghijklmnopqrstuvwxyz "  # class 0 is the CTC blank
MOVE = "jkhlfo "    # down, up, back, forward, show links, search, page down
PICK = "atnmuhil"   # letters in link labels: the ones read best without word help
SURE = 0.6


class Taps:
    def __init__(self):
        self.mode, self.last, self.picked = "move", 0, ""

    def set(self, mode):
        self.mode, self.picked = mode, ""

    def push(self, logp):
        """One net output -> list of commands: a key of MOVE, "pick:xy" or "cancel"."""
        p = np.exp(np.asarray(logp, float))
        if self.mode == "pick":  # only label letters and space (cancel) are possible
            keep = np.zeros(len(p), bool)
            keep[[0] + [LETTERS.index(c, 1) for c in PICK + " "]] = True
            p = np.where(keep, p, 0)
            p /= max(p.sum(), 1e-9)
        k = int(p.argmax())
        new, self.last = k != self.last and 0 < k < len(LETTERS), k
        if not new or self.mode == "type":
            return []
        if p[k] < SURE:
            self.last = 0  # may still become sure on the next output
            return []
        c = LETTERS[k]
        if self.mode == "move":
            if c not in MOVE:
                return []
            if c in "fo":
                self.set("pick" if c == "f" else "type")
            return [c]
        if c == " ":
            self.set("move")
            return ["cancel"]
        self.picked += c
        if len(self.picked) < 2:
            return ["first:" + c]
        c = self.picked
        self.set("move")
        return ["pick:" + c]
