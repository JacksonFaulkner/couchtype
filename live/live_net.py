"""Frame-by-frame version of the live net (numpy; torch only loads the .pt and computes erf).

  net = LiveNet("net.pt")
  for x in frames:            # one feature vector every 1/30 s
      logp = net.push(x)      # None, or 29 log-probabilities (0 = blank, then config["letters"])
      # net.frame: centre of that output, in input frames since reset (0 = first frame pushed)
  net.reset()                 # forget history

Output j covers input frames 2j and 2j+1 and comes out when frame 2j+1+peek is pushed.
It equals output j of the whole-clip forward pass from the very first frame: every convolution keeps its own
past, starting from the zeros the whole-clip pass pads with, and the first frame is repeated 16-peek times.
"""
import numpy as np
import torch


def _gelu(x):
    return 0.5 * x * (1 + torch.erf(torch.from_numpy(x * np.float32(0.5 ** 0.5))).numpy())


class _Conv:
    """Conv1d of kernel 5 with dilation d, one frame in, one frame out, 2d frames late."""
    def __init__(self, w, b, d):
        self.w, self.b, self.d, self.n_in = w.transpose(0, 2, 1).reshape(len(w), -1).copy(), b, d, w.shape[1]
        self.reset()

    def reset(self):
        self.ring, self.i = np.zeros((4 * self.d + 1, self.n_in), np.float32), 0

    def push(self, x):
        n = len(self.ring)
        self.ring[self.i % n] = x
        past = self.ring[[(self.i - k * self.d) % n for k in (4, 3, 2, 1, 0)]].ravel()
        self.i += 1
        return self.w @ past + self.b


class LiveNet:
    def __init__(self, path=None, state=None, config=None):
        if state is None:
            d = torch.load(path, map_location="cpu", weights_only=True)
            state, config = d["state"], d["config"]
        s = {k: v.detach().cpu().float().numpy() for k, v in state.items()}
        self.config, self.peek = config, config["peek"]
        assert config["stride"] == 2 and self.peek is not None and 0 <= self.peek < 16
        self.inp = _Conv(s["inp.weight"], s["inp.bias"], 1)
        self.blocks = [(s[f"blocks.{i}.0.weight"], s[f"blocks.{i}.0.bias"], _Conv(s[f"blocks.{i}.2.weight"], s[f"blocks.{i}.2.bias"], d), 2 * d)
                       for i, d in enumerate((1, 2, 4))]
        self.pool0, self.pool1, self.pool_b = s["pool.weight"][..., 0].copy(), s["pool.weight"][..., 1].copy(), s["pool.bias"]
        self.out_w, self.out_b = s["out.weight"][..., 0].copy(), s["out.bias"]
        self.reset()

    def dump(self):
        """The weights alone, for the Rust copy of this net (race/core/src/net.rs). No training clips, unlike the .pt."""
        parts = [self.inp.w, self.inp.b]
        for w, b, conv, _ in self.blocks:
            parts += [w, b, conv.w, conv.b]
        parts += [self.pool0, self.pool1, self.pool_b, self.out_w, self.out_b]
        head = np.array([self.inp.n_in, len(self.inp.b), len(self.out_b), self.peek], "<u4").tobytes()
        return head + b"".join(np.ascontiguousarray(p, "<f4").tobytes() for p in parts)

    def reset(self):
        """Forget history: the next frame starts a new clip."""
        self.inp.reset()
        for _, _, conv, _ in self.blocks:
            conv.reset()
        self.late = [np.zeros((d + 1, self.out_w.shape[1]), np.float32) for *_, d in self.blocks]  # waits for the conv
        self.n = 0  # frames through the stack, repeated ones included
        self.frame = self.even = None

    def _step(self, x):
        """One frame through the stack; gives hidden frame n-16 once there is one."""
        n, self.n = self.n, self.n + 1
        h, delay = self.inp.push(x), 2
        if n < delay:
            return None
        for (w, b, conv, d), late in zip(self.blocks, self.late):
            late[(n - delay) % (d + 1)] = h
            g = h - h.mean()
            y = conv.push(_gelu(g / np.sqrt((g * g).mean() + 1e-5) * w + b))
            delay += d
            if n < delay:
                return None
            h = late[(n - delay) % (d + 1)] + y
        return h

    def push(self, x):
        x = np.asarray(x, np.float32)
        if self.n == 0:
            for _ in range(16 - self.peek):
                self._step(x)
        h = self._step(x)
        t = self.n - 1 - 16  # the input frame this answers for
        if h is None or t < 0:
            return None
        if t % 2 == 0:
            self.even = h
            return None
        z = self.out_w @ _gelu(self.pool0 @ self.even + self.pool1 @ h + self.pool_b) + self.out_b
        self.frame = t - 0.5
        z = z - z.max()
        return z - np.log(np.exp(z).sum())
