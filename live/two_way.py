"""Second reading of a finished word or line by nets that see it whole, before and after each tap.

  two = TwoWay()                      # live/two_way*.pt, averaged; two.nets is empty without them
  better = two(line, fed)             # line: the live net's log-probs; fed: what it was fed, [[frames, outputs], ...] between resets

The live net must answer 100 ms after a tap. When a line is over its future is known, and these nets use it, averaged with the live
net's own reading. 2026-12-25, trained on the live net's 659 clips, on 12 sentences none of them saw: letters wrong 131 -> 93 of 436,
words wrong after the decoder 12 -> 9 of 88. Single words on the board: 22 of 35 right either way; without the live net 21.
Outputs that count as resting stay resting.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SHARE = 0.5  # of these nets in the average; the rest is the live net
AFTER = 6  # frames read past the last output that counts: the hand coming up again


class Net(nn.Module):
    def __init__(self, n_in, n_out, width=128, layers=2, drop=0.3):
        super().__init__()
        self.inp = nn.Conv1d(n_in, 192, 5, padding=2)
        self.gru = nn.GRU(192, width, layers, batch_first=True, dropout=drop, bidirectional=True)
        self.pool, self.out = nn.Conv1d(2 * width, 192, 2, stride=2), nn.Conv1d(192, n_out, 1)

    def forward(self, x):
        h = self.gru(F.gelu(self.inp(x.transpose(1, 2))).transpose(1, 2))[0]
        return self.out(F.gelu(self.pool(h.transpose(1, 2)))).permute(2, 0, 1).log_softmax(-1)


def resting(logp):
    """The app's mark for an output that types nothing."""
    return logp[0] == 0 and logp[1] == -12


class TwoWay:
    def __init__(self, folder=HERE):
        self.nets = []
        for f in sorted(Path(folder).glob("two_way*.pt")):
            d = torch.load(f, map_location="cpu", weights_only=True)
            net = Net(d["config"]["n_in"], d["config"]["n_out"], d["config"]["width"], d["config"]["layers"])
            net.load_state_dict(d["state"])
            self.nets.append(net.eval())

    def __call__(self, line, fed):
        """line may be cut at its end (the closing pinch); fed covers the whole of it."""
        if not self.nets or not line or sum(n for _, n in fed) < len(line):
            return line
        out, at = [], 0
        for frames, n in fed:
            part = line[at:at + n]
            at += n
            live = [j for j, p in enumerate(part) if not resting(p)]
            if not live:
                out += part
                continue
            end = min(2 * (live[-1] + 1) + AFTER, len(frames))
            x = torch.from_numpy(np.stack(frames[:end - end % 2]).astype(np.float32))[None]
            with torch.no_grad():
                y = (sum(net(x)[:, 0] for net in self.nets) / len(self.nets)).log_softmax(-1).numpy()
            for j, p in enumerate(part):
                if j < len(y) and not resting(p):
                    p = SHARE * y[j] + (1 - SHARE) * np.asarray(p)
                    p = (p - np.logaddexp.reduce(p)).astype(np.float32)
                out.append(p)
        return out
