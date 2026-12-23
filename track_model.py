"""Small CTC model on fingertip tracks, scored on sessions it never trained on.

  uv run --no-project --python 3.12 --with 'torch>=2.6' --with numpy python track_model.py \
      --target finger|letter [--shuffle] [--seed 0] [--steps 1200]

--shuffle trains on mismatched prompts: the control that shows what chance looks like.
"""
import argparse
import glob
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
TRACKS = ROOT / "data_cache" / "tracks"
LETTERS = "abcdefghijklmnopqrstuvwxyz <"  # < is backspace
VIDEO_LAG_MS = 70  # a key press shows up this much later in the video (light sync clips)
# Standard touch typing. Spaces are always the right thumb for this typist.
FINGERS = ["qaz", "wsx", "edc", "rfvtgb", " ", "yhnujm", "ik", "ol", "p<"]
FINGER_OF = {c: i for i, keys in enumerate(FINGERS) for c in keys}
# Prompt typed two times in one clip: each half alone fits the whole prompt (modules/align.py null test).
TYPED_TWICE = {"20261219031934_0003", "20261219052538_0004", "20261219053034_0002"}
START_MS = {"20261219033037_0000": 10000}  # hands still being placed before this


def encode(text, target):
    """Class ids, 0 is the CTC blank."""
    return [(FINGER_OF[c] if target == "finger" else LETTERS.index(c)) + 1 for c in text]


def features(track, meta, start_ms):
    """Hand-relative fingertip and middle-joint positions plus velocity, resampled to 30 fps."""
    t, xy = track["t_ms"].astype(float), track["xy"].astype(float)  # T, hand, 21, 2
    lo = max(start_ms, meta["onset_ms"] - 300)
    hi = min(t[-1], meta["last_move_ms"] + 300)
    grid = np.arange(lo, hi, 1000 / 30)
    out = []
    for hand in range(2):
        p = xy[:, hand]
        palm = p[:, [5, 9, 13, 17]]
        size = np.median(np.linalg.norm(palm[:, 0] - palm[:, 3], axis=-1))
        rel = (p[:, [4, 8, 12, 16, 20, 6, 10, 14, 18]] - palm.mean(1, keepdims=True)) / size
        wrist = (palm.mean(1) - np.median(palm.mean(1), axis=0)) / size
        out.append(np.concatenate([rel.reshape(len(p), -1), wrist], 1))
    x = np.concatenate(out, 1)
    x = np.stack([np.interp(grid, t, c) for c in x.T], 1)
    x = np.clip(x - np.median(x, 0), -2, 2)
    v = np.gradient(x, axis=0)
    return np.concatenate([x * 3, np.clip(v, -0.5, 0.5) * 10], 1).astype(np.float32), lo


def pressed(meta):
    """What was really pressed on the keyboard, typos and backspaces included, with video times."""
    keys = [(k["key"].lower().replace("backspace", "<"), k["t"] + VIDEO_LAG_MS) for k in meta["keys"] if k["down"] and not k["repeat"]]
    return [(c, t) for c, t in keys if len(c) == 1 and c in LETTERS]


def load(keyboard=False, tracks=TRACKS):
    """Cushion clips, plus real keyboard clips if asked. Keyboard clips carry the frame of every press."""
    clips = []
    for f in sorted(glob.glob(str(Path(tracks) / "*.npz"))):
        name = Path(f).stem
        session, clip = name.split("_")
        meta = json.loads((ROOT / "data" / session / f"{clip}.json").read_text())
        mode = meta.get("mode", "couch")
        if meta.get("discarded") or mode not in (("couch", "keyboard") if keyboard else ("couch",)):
            continue
        x, lo = features(np.load(f), meta, START_MS.get(name, 0))
        clip = dict(name=name, session=session, text=meta["text"], prompt=meta["text"], x=x, mode=mode, frames=None)
        if name in TYPED_TWICE:
            clip["text"] += " " + meta["text"]
        if mode == "keyboard":
            keys = pressed(meta)
            if len(keys) < 10:
                continue
            clip.update(text="".join(c for c, _ in keys), frames=np.array([(t - lo) * 0.03 for _, t in keys]))
        clips.append(clip)
    return clips


class FrameNorm(nn.LayerNorm):
    """Normalises each frame on its own, so nothing leaks in from the future."""
    def forward(self, h):
        return super().forward(h.transpose(1, 2)).transpose(1, 2)


class Net(nn.Module):
    """peek=None sees the whole clip. peek=n is for live use: each output sees at most n frames past its own."""
    def __init__(self, n_in, n_out, width=96, drop=0.3, stride=2, peek=None):
        super().__init__()
        self.peek = peek
        self.inp = nn.Conv1d(n_in, width, 5, padding=2)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.GroupNorm(8, width) if peek is None else FrameNorm(width), nn.GELU(), nn.Conv1d(width, width, 5, padding=2 * d, dilation=d), nn.Dropout(drop))
            for d in (1, 2, 4))
        self.stride = stride
        self.pool = nn.Conv1d(width, width, stride, stride=stride)
        self.out = nn.Conv1d(width, n_out, 1)

    def forward(self, x):  # B, T, C
        h = x.transpose(1, 2)
        if self.peek is not None:
            # Delay the padding-centred stack (reach 2+2+4+8 frames each way) so only `peek` future frames remain.
            h = F.pad(h, (16 - self.peek, 0), mode="replicate")[..., :x.shape[1]] if self.peek < 16 else h
        h = self.inp(h)
        for block in self.blocks:
            h = h + block(h)
        return self.out(F.gelu(self.pool(h))).permute(2, 0, 1).log_softmax(-1)  # T/stride, B, classes


def augment(x, rng, shortest=0.8):
    """shortest: 0.8 plays a clip up to 1.25 times faster, 0.4 up to 2.5 times."""
    n = int(len(x) * np.exp(rng.uniform(np.log(shortest), np.log(1.25))))  # typing speed
    src = np.linspace(0, len(x) - 1, n)
    i = np.minimum(src.astype(int), len(x) - 2)
    w = (src - i)[:, None].astype(np.float32)
    x = x[i] * (1 - w) + x[i + 1] * w
    x = x * rng.uniform(0.8, 1.2) + rng.normal(0, 0.1, (1, x.shape[1]))
    return (x + rng.normal(0, 0.05, x.shape)).astype(np.float32)


def train(clips, target, steps, seed, shuffle, timing=0.3, shortest=0.8, stride=2, width=96, drop=0.3, device="cpu", peek=None, hurry=0.0):
    """hurry: weight of a penalty on waiting, so letters come out as soon as they can be told (StegoType, 2024)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    texts = [c["text"] for c in clips]
    if shuffle:  # every clip gets another clip's prompt
        texts = texts[1:] + texts[:1]
    net = Net(clips[0]["x"].shape[1], (len(FINGERS) if target == "finger" else len(LETTERS)) + 1, width=width, drop=drop, stride=stride, peek=peek).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    net.train()
    for _ in range(steps):
        pick = rng.choice(len(clips), 8, replace=False)
        # A clip may come as several tracks of the same video ("alts", with odds); draw one each time.
        src = [clips[i]["alts"][rng.choice(len(clips[i]["alts"]), p=clips[i]["odds"])] if "alts" in clips[i] else clips[i]["x"] for i in pick]
        xs = [augment(x, rng, shortest) for x in src]
        ys = [encode(texts[i], target) for i in pick]
        # The Mac GPU recompiles for every new length, so round lengths up (4x faster).
        batch = torch.zeros(8, -(-max(map(len, xs)) // 128) * 128, xs[0].shape[1])
        for row, x in zip(batch, xs):
            row[:len(x)] = torch.from_numpy(x)
        logp = net(batch.to(device)).cpu()  # CTC loss is not available on the GPU
        loss = F.ctc_loss(logp, torch.tensor(sum(ys, [])), torch.tensor([len(x) // stride for x in xs]),
                          torch.tensor([len(y) for y in ys]), zero_infinity=True)
        if hurry:
            loss = loss + hurry * (logp[:-1].exp() * (logp[:-1] - logp[1:].detach())).sum(-1).mean()
        # Keyboard clips: also ask for each letter at the moment its key went down.
        at = []
        for row, (i, x) in enumerate(zip(pick, xs)):
            if clips[i]["frames"] is not None and not shuffle:
                pos = clips[i]["frames"] * (len(x) - 1) / (len(clips[i]["x"]) - 1) / stride
                at += [(min(max(round(p), 0), len(x) // stride - 1), row, y) for p, y in zip(pos, ys[row])]
        if at:
            t, b, y = torch.tensor(at).T
            loss = loss - timing * logp[t, b, y].mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    return net.cpu().eval(), loss.item()


def align_text(logp, ids):
    """Best CTC path through a known text: the output step where each letter starts."""
    path = [0] + [c for i in ids for c in (i, 0)]
    em = logp[:, path]
    cost, back = np.full(len(path), -np.inf), np.zeros(em.shape, int)
    cost[:2] = em[0, :2]
    for t in range(1, len(em)):
        stay, step = cost, np.r_[-np.inf, cost[:-1]]
        skip = np.r_[-np.inf, -np.inf, cost[:-2]]
        for k in range(2, len(path)):  # a blank may be skipped only between two different letters
            if path[k] == 0 or path[k] == path[k - 2]:
                skip[k] = -np.inf
        back[t] = np.argmax([stay, step, skip], 0)
        cost = np.max([stay, step, skip], 0) + em[t]
    k = len(path) - 1 if cost[-1] > cost[-2] else len(path) - 2
    first = np.zeros(len(path), int)
    for t in range(len(em) - 1, -1, -1):
        first[k] = t
        k -= back[t, k]
    return first[1::2]


def random_prompts(length, n, rng, count=8):
    """Prompts drawn the way the recorder draws them, matched on total length and word count."""
    words = [w.lower() for w in json.loads((ROOT / "words" / "english_1k.json").read_text())["words"]]
    words = [w for w in words if w.isascii() and w.isalpha()]
    out = []
    tries = 0
    while len(out) < n:
        tries += 1
        if tries % 20000 == 0:  # real sentences use shorter words, so this length may need fewer of them
            count = max(1, count - 1)
        ws = []
        while len(ws) < count:
            picks = rng.choices(words, k=rng.choice((1, 4)))
            w = max(picks, key=lambda w: sum(c in "qzxjkvbpyg" for c in w))
            if not ws or w != ws[-1]:
                ws.append(w)
        if len(" ".join(ws)) == length:
            out.append(" ".join(ws))
    return out


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


@torch.no_grad()
def evaluate(net, clip, target, rng, n_wrong=300):
    logp = net(torch.from_numpy(clip["x"])[None])
    best = logp[:, 0].argmax(-1).tolist()
    hyp = [c for i, c in enumerate(best) if c and (i == 0 or best[i - 1] != c)]
    true = encode(clip["text"], target)
    wrong = random_prompts(len(clip["prompt"].strip()), n_wrong, rng, min(8, round(len(clip["prompt"]) / 6)))
    if clip["name"] in TYPED_TWICE:
        wrong = [f"{t} {t}" for t in wrong]
    texts = [true] + [encode(t, target) for t in wrong]
    n = len(texts)
    loss = F.ctc_loss(logp.expand(-1, n, -1).contiguous(), torch.tensor(sum(texts, [])), torch.full((n,), len(logp)),
                      torch.tensor([len(t) for t in texts]), reduction="none").numpy()
    return dict(name=clip["name"], rank=float((loss[1:] > loss[0]).mean()), errors=edit_distance(hyp, true), length=len(true))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=("finger", "letter"), default="finger")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--keyboard", action="store_true", help="add real keyboard clips to the training set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--out")
    ap.add_argument("--tracks", default=TRACKS, help="folder of fingertip tracks")
    ap.add_argument("--shortest", type=float, default=0.8, help="fastest replay in training: 0.4 is 2.5x speed")
    ap.add_argument("--stride", type=int, default=2, help="1 decides 30 times a second, 2 decides 15")
    ap.add_argument("--timing", type=float, default=0.3, help="weight of the exact key times from keyboard clips")
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--peek", type=int, help="live model: frames of future it may use (30 per second)")
    ap.add_argument("--on-time", action="store_true", help="also ask for cushion letters at the moment of the tap")
    ap.add_argument("--device", default="cpu", help="mps trains on the Mac GPU")
    ap.add_argument("--add", default="", help="clips of the held-out session to train on, comma separated")
    ap.add_argument("--fraction", type=float, default=1.0, help="train on this share of the clips, for data-size curves")
    ap.add_argument("--session", help="hold out only this session, or several at once separated by commas")
    ap.add_argument("--save-logp", help="folder for held-out frame log-probabilities, one .npy per clip")
    a = ap.parse_args()
    torch.set_num_threads(2)
    clips, rows = load(a.keyboard, a.tracks), []
    for session in sorted({c["session"] for c in clips if c["mode"] == "couch"} if not a.session else {a.session}):
        held = session.split(",")
        moved = set(filter(None, a.add.split(",")))  # clips of the held-out session that go to training instead
        test = [c for c in clips if c["session"] in held and c["name"] not in moved]
        # Twins share a prompt across surfaces, so a held-out prompt must not be seen in training either.
        unseen = {c["prompt"] for c in test}
        pool = [c for c in clips if (c["session"] not in held or c["name"] in moved) and c["prompt"] not in unseen]
        random.Random(a.seed).shuffle(pool)
        pool = pool[:max(8, round(len(pool) * a.fraction))]
        if a.on_time:  # a model that sees the whole clip marks the taps, so a live one cannot answer late
            teacher, _ = train(pool, a.target, a.steps, a.seed, False, a.timing, a.shortest, a.stride, a.width, a.drop, a.device)
            with torch.no_grad():
                for c in pool:
                    if c["frames"] is None:
                        steps = align_text(teacher(torch.from_numpy(c["x"])[None])[:, 0].numpy(), encode(c["text"], a.target))
                        c["frames"] = steps * a.stride + (a.stride - 1) / 2
        net, loss = train(pool, a.target, a.steps, a.seed, a.shuffle, a.timing, a.shortest, a.stride, a.width, a.drop, a.device, a.peek)
        fold = [evaluate(net, c, a.target, random.Random(1)) for c in test]
        rows += fold
        if a.save_logp:
            with torch.no_grad():
                for c in test:
                    np.save(Path(a.save_logp) / f"{c['name']}_{a.target}_{a.seed}.npy", net(torch.from_numpy(c["x"])[None])[:, 0].numpy()[:, :28])
        print(f"{a.target} shuffle={a.shuffle} seed={a.seed} trained on {len(pool)} clips, held out {session}: {len(fold)} clips, train loss {loss:.2f}, "
              f"true prompt beats {np.mean([r['rank'] for r in fold]):.1%} of random prompts, "
              f"error rate {sum(r['errors'] for r in fold) / sum(r['length'] for r in fold):.1%}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
