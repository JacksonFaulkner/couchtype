"""Trainable CTC recogniser: hand video and/or motion tracks -> per-frame log-probs over a-z + space.

  RUN="uv run --no-project --python 3.12 --with 'torch>=2.6' --with numpy python modules/ctc_model.py"
  $RUN data/<session>/<clip>.mp4 --ckpt model.pt [--out probs.npz]   # inference
  $RUN data/<session>/<clip>.mp4                                      # no model: show the input it would use
  $RUN --train --data data --out model.pt [--init pre.pt]             # splits by whole session
  $RUN --pretrain --data data --out pre.pt                            # masked prediction, needs no text
  $RUN --overfit --data data --out overfit.pt                         # plumbing check, NOT accuracy
  $RUN --check                                                        # are this machine's GPU gradients right?
  $RUN --synthetic tracks|video --prompts 300                         # learn a made-up task, NOT accuracy

Needs ffmpeg on PATH. Notes and design reasons: ctc_model.md
"""
import argparse
import json
import math
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ALPHABET = "abcdefghijklmnopqrstuvwxyz "  # class i+1; class 0 is the CTC blank
BLANK, N_CLASSES = 0, len(ALPHABET) + 1
FPS = 30.0
CROP = 112  # pixels per hand crop after scaling
BOX = 448   # the same square in 1080p source pixels
PAD_MS = 400  # kept before the onset and after the last movement


# ---------------------------------------------------------------- text
def encode(text):
    """Lower-case text -> class ids. Anything outside a-z and space is dropped."""
    return np.array([ALPHABET.index(c) + 1 for c in text.lower() if c in ALPHABET], np.int64)


def greedy(log_probs):
    """Best-path CTC decode of [T, 28] without a language model."""
    ids = np.asarray(log_probs).argmax(-1)
    keep = (ids != BLANK) & np.r_[True, ids[1:] != ids[:-1]]
    return "".join(ALPHABET[i - 1] for i in ids[keep])


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def cer(refs, hyps):
    """Total edits / total reference characters. An empty guess scores 1.0."""
    return sum(edit_distance(r, h) for r, h in zip(refs, hyps)) / max(1, sum(map(len, refs)))


def blind_cer(train_texts, test_texts):
    """CER of the best fixed answer taken from the training prompts. A model near this has read nothing."""
    return min(cer(test_texts, [g] * len(test_texts)) for g in [*train_texts, "e", ""])


# ---------------------------------------------------------------- video -> hand crops
def _ffmpeg(path, vf, pix, shape):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf, "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", pix, "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, *shape)


def find_hands(path):
    """Two fixed (cx, cy) hand centres as fractions of the frame, image-left hand first.

    Uses skin colour times movement in the lower 55% of the frame. The box is fixed for the whole
    clip so that finger movement is not hidden by a jittering crop.
    """
    w, h = 240, 135
    a = _ffmpeg(path, f"fps=3,scale={w}:{h}:flags=area", "rgb24", (h, w, 3)).astype(np.float32)
    skin = np.clip(np.log((a[..., 0] + 8) / (a[..., 1] + 8)).mean(0) - 0.2, 0, 0.3)
    weight = skin * a.mean(-1).std(0)
    weight[: int(h * 0.45)] = 0
    weight[weight < 0.15 * np.percentile(weight, 99.5)] = 0
    ys, xs = np.nonzero(weight)
    if len(xs) < 20:
        raise ValueError(f"no moving hands found in {path}")
    v = weight[ys, xs]
    c = np.quantile(xs, [0.2, 0.8])
    for _ in range(20):  # weighted 2-means along x
        right = np.abs(xs - c[1]) < np.abs(xs - c[0])
        if right.all() or not right.any():
            break
        c = np.array([np.average(xs[~right], weights=v[~right]), np.average(xs[right], weights=v[right])])
    if right.all() or not right.any():
        raise ValueError(f"could not separate two hands in {path}")
    return [(c[k] / w, np.average(ys[right == k], weights=v[right == k]) / h) for k in (0, 1)]


def load_crops(path, centres=None):
    """Grey hand crops, uint8 [T, 2, CROP, CROP]. Hand 0 is image-left; hand 1 is flipped to match it."""
    centres = centres or find_hands(path)
    parts = []
    for k, (cx, cy) in enumerate(centres):
        x, y = (int(np.clip(c * n - BOX / 2, 0, n - BOX)) for c, n in ((cx, 1920), (cy, 1080)))
        flip = ",hflip" if k else ""
        parts.append(f"[s{k}]crop={BOX}:{BOX}:{x}:{y},scale={CROP}:{CROP}:flags=area{flip}[h{k}]")
    vf = "scale=1920:1080,format=gray,split[s0][s1];" + ";".join(parts) + ";[h0][h1]vstack"
    return _ffmpeg(path, vf, "gray", (2, CROP, CROP))


def adapt_crops(crops):
    """hand_crop.py output, uint8 [2 hands (user's left, right), T, H, W] -> this module's crop layout."""
    c = np.asarray(crops)
    if c.ndim != 4 or c.shape[0] != 2:
        raise ValueError(f"expected grey crops [2,T,H,W], got {c.shape}")
    out = np.empty((c.shape[1], 2, CROP, CROP), np.uint8)
    for k, hand in enumerate((1, 0)):  # image-left is the user's right hand in this unmirrored video
        for a in range(0, len(out), 64):
            x = torch.from_numpy(np.array(c[hand, a : a + 64])).float()[None]
            x = F.interpolate(x, (CROP, CROP), mode="area")[0].round().numpy().astype(np.uint8)
            out[a : a + 64, k] = x[..., ::-1] if k else x
    return out


def _load_array(folder_or_file, meta, keys):
    """Array from a .npy, or from the first of `keys` present in a .npz."""
    p = Path(folder_or_file)
    if p.is_dir():
        p = p / meta.parent.name / meta.stem
        p = next((q for q in (p.with_suffix(".npy"), p.with_suffix(".npz")) if q.exists()), p)
    a = np.load(p)
    return a if isinstance(a, np.ndarray) else a[next(k for k in keys if k in a)]


# ---------------------------------------------------------------- dataset
def load_clip(path, video=True, tracks=None, crops=None, cache=None):
    """One clip as a dict: crops [T,2,H,W] uint8 or None, tracks [T,F] or None, times_ms, text, session.

    `crops` ([T,2,112,112], see adapt_crops) and `tracks` ([T,F] or [T,10,2], NaN allowed) take another
    module's output, one row per video frame. Everything is resampled to a steady 30 fps and cut to the typed part.
    """
    path = Path(path)
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if crops is None and video:
        stat = path.stat()
        tag = zlib.crc32(f"{path.resolve()}{stat.st_size}{stat.st_mtime_ns}{CROP}{BOX}".encode())
        store = Path(cache) / f"{path.parent.name}_{path.stem}_{tag:08x}.npy" if cache else None
        if store and store.exists():
            crops = np.load(store)
        else:
            crops = load_crops(path)
            if store:
                store.parent.mkdir(parents=True, exist_ok=True)
                np.save(store, crops)
    n = len(crops) if crops is not None else len(tracks)
    if tracks is not None:
        tracks = np.asarray(tracks, np.float32).reshape(len(tracks), -1)
        if abs(len(tracks) - n) > 2:
            raise ValueError(f"{path.name}: {len(tracks)} track rows but {n} frames")
    t = np.asarray(meta.get("frames_ms") or np.arange(n) * 1000 / FPS, float)
    n = min(n, len(t), len(tracks) if tracks is not None else n)
    t = t[:n]
    lo = max(t[0], meta.get("onset_ms", t[0]) - PAD_MS)
    hi = min(t[-1], meta.get("last_move_ms", t[-1]) + PAD_MS)
    grid = np.arange(lo, hi, 1000 / FPS)
    right = np.clip(np.searchsorted(t, grid), 1, n - 1)
    idx = np.where(grid - t[right - 1] < t[right] - grid, right - 1, right)
    return dict(name=f"{path.parent.name}/{path.stem}", session=path.parent.name, times_ms=grid,
                text=meta.get("text", "").lower(), crops=None if crops is None else crops[idx],
                tracks=None if tracks is None else tracks[idx])


def load_dataset(root, video=True, tracks_dir=None, cache=None, crops_dir=None):
    """All kept clips under root/<session>/.

    crops_dir / tracks_dir hold <session>/<clip>.npz from hand_crop.py ("crops") / landmarks.py ("tips"),
    or plain .npy files.
    """
    out = []
    for meta in sorted(Path(root).glob("*/*.json")):
        if json.loads(meta.read_text()).get("discarded"):
            continue
        tracks = _load_array(tracks_dir, meta, ("tips", "tracks")) if tracks_dir else None
        crops = adapt_crops(_load_array(crops_dir, meta, ("crops",))) if crops_dir else None
        out.append(load_clip(meta.with_suffix(".mp4"), video, tracks, crops, cache))
    return out


def split_by_session(clips):
    """(train, val, test). Newest session is test, second newest is val. Never splits inside a session.

    With one session there is nothing honest to hold out, so val and test are empty.
    """
    s = sorted({c["session"] for c in clips})
    test = s[-1:] if len(s) >= 2 else []
    val = s[-2:-1] if len(s) >= 3 else []
    pick = lambda names: [c for c in clips if c["session"] in names]
    return pick([x for x in s if x not in test + val]), pick(val), pick(test)


# ---------------------------------------------------------------- input features and augmentation
def video_input(crops, device="cpu"):
    """Array or tensor [T,2,H,W], 0-255 -> float tensor [T,2,2,H,W]: appearance and two-frame change.

    Each frame is centred and scaled to cancel exposure shifts, then the clip's mean image is removed
    so that the cushion weave disappears.
    """
    x = (crops if torch.is_tensor(crops) else torch.from_numpy(np.array(crops))).to(device).float()
    x = (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 4)
    x = x - x.mean(0, keepdim=True)
    d = torch.zeros_like(x)
    d[1:-1] = x[2:] - x[:-2]
    return torch.stack([x, d], 2)


def track_input(tracks):
    """[T,F] -> [T,3F]: robustly scaled position, velocity, and a missing-value flag."""
    x = np.array(tracks, np.float32)
    bad = ~np.isfinite(x)
    for j in range(x.shape[1]):
        good = np.flatnonzero(~bad[:, j])
        x[:, j] = np.interp(np.arange(len(x)), good, x[good, j]) if len(good) else 0
    med = np.median(x, 0)
    x = np.clip((x - med) / (1.48 * np.median(np.abs(x - med), 0) + 1e-3), -8, 8)
    v = np.gradient(x, axis=0) if len(x) > 1 else np.zeros_like(x)
    return torch.from_numpy(np.concatenate([x, v, bad], 1).astype(np.float32))


def augment(clip, rng, device="cpu"):
    """Random speed change, crop shift and zoom, contrast, and track noise. Labels are unchanged.

    Returned crops are a float tensor on `device`.
    """
    out = dict(clip)
    n = len(clip["times_ms"])
    need = len(clip["text"]) + sum(a == b for a, b in zip(clip["text"], clip["text"][1:])) + 2
    knots = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, 6), rng.uniform(0.75, 1.25, 6))
    warp = np.r_[0, np.cumsum(knots[1:])]
    m = max(need, int(warp[-1]) + 1)
    idx = np.clip(np.rint(np.interp(np.linspace(0, warp[-1], m), warp, np.arange(n))).astype(int), 0, n - 1)
    if clip["crops"] is not None:
        dy, dx = rng.uniform(-0.08, 0.08, 2)
        zoom = rng.uniform(0.92, 1.08)
        x = torch.from_numpy(clip["crops"][idx]).to(device).float()
        theta = torch.tensor([[zoom, 0, dx], [0, zoom, dy]], dtype=torch.float32, device=device).expand(m, 2, 3)
        x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border",
                          align_corners=False)
        x = 255 * (x / 255).clamp(0, 1) ** float(rng.uniform(0.75, 1.3))
        out["crops"] = (x + torch.randn_like(x) * float(rng.uniform(0, 4))).clamp(0, 255)
    if clip["tracks"] is not None:
        x = clip["tracks"][idx]
        scale = 1.48 * np.nanmedian(np.abs(x - np.nanmedian(x, 0)), 0)
        out["tracks"] = x + rng.normal(0, 0.15, x.shape).astype(np.float32) * np.nan_to_num(scale)
    out["times_ms"] = np.arange(m) * 1000 / FPS
    return out


def time_mask(n, rng, spans=3, longest=6):
    """Frames to hide, as a bool array. At most 200 ms each, as in emg2qwerty."""
    hide = np.zeros(n, bool)
    for _ in range(rng.integers(0, spans + 1)):
        a = rng.integers(0, n)
        hide[a : a + rng.integers(1, longest + 1)] = True
    return hide


def collate(clips, device, masks=None):
    """Pad clips into one batch on `device`."""
    lens = [len(c["times_ms"]) for c in clips]
    batch = dict(lens=lens, video=None, tracks=None, hide=None)
    pad = nn.utils.rnn.pad_sequence
    if clips[0]["crops"] is not None:
        batch["video"] = pad([video_input(c["crops"], device) for c in clips], True)
    if clips[0]["tracks"] is not None:
        batch["tracks"] = pad([track_input(c["tracks"]) for c in clips], True).to(device)
    if masks is not None:
        batch["hide"] = pad([torch.from_numpy(m) for m in masks], True).to(device)
    return batch


# ---------------------------------------------------------------- network
class HandEncoder(nn.Module):
    """Small 2D CNN shared by both hands (the second is mirrored), so each hand trains the same filters."""

    def __init__(self, dim):
        super().__init__()
        chans = [2, 16, 32, 48, 64]
        layers = []
        for a, b in zip(chans, chans[1:]):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(8, b), nn.GELU()]
        self.cnn = nn.Sequential(*layers)
        self.out = nn.Linear(64 * (CROP // 16) ** 2, dim)  # flattened: where a finger is matters

    def forward(self, x):  # [B,T,2,2,H,W]
        b, t = x.shape[:2]
        return self.out(self.cnn(x.flatten(0, 2)).flatten(1)).view(b, t, -1)


class TemporalBlock(nn.Module):
    """Depthwise convolution over time, then a per-frame MLP (the TDS / ConvNeXt pattern)."""

    def __init__(self, dim, dilation, drop):
        super().__init__()
        # Conv2d of height 1, not Conv1d: on torch 2.3.1 + MPS a Conv1d here gets silently wrong gradients
        self.conv = nn.Conv2d(dim, dim, (1, 5), padding=(0, 2 * dilation), dilation=(1, dilation), groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * dim, dim))
        self.drop = nn.Dropout(drop)

    def forward(self, x, keep):
        y = self.conv((x * keep).transpose(1, 2)[:, :, None])[:, :, 0].transpose(1, 2)
        return x + self.drop(self.mlp(self.norm(y)))


class Recogniser(nn.Module):
    """Frame encoder(s) -> temporal convolutions (about 1 s of context) -> 28 classes per frame."""

    def __init__(self, video=True, n_tracks=0, dim=192, drop=0.2, dilations=(1, 1, 2, 2, 1)):
        super().__init__()
        self.config = dict(video=video, n_tracks=n_tracks, dim=dim, drop=drop, dilations=tuple(dilations))
        if not video and not n_tracks:
            raise ValueError("the model needs video, tracks, or both")
        self.hands = HandEncoder(dim // 2) if video else None
        self.tracks = nn.Linear(3 * n_tracks, dim) if n_tracks else None
        self.hidden_frame = nn.Parameter(torch.zeros(dim))
        self.norm_in = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList(TemporalBlock(dim, d, drop) for d in dilations)
        self.norm_out = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, N_CLASSES)

    def features(self, batch):
        x = 0
        if self.hands is not None:
            x = x + self.hands(batch["video"])
        if self.tracks is not None:
            x = x + self.tracks(batch["tracks"])
        x = self.norm_in(x)
        if batch["hide"] is not None:
            x = torch.where(batch["hide"][..., None], self.hidden_frame, x)
        lens = torch.tensor(batch["lens"], device=x.device)
        keep = (torch.arange(x.shape[1], device=x.device)[None] < lens[:, None])[..., None].to(x.dtype)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x, keep)
        return self.norm_out(x)

    def forward(self, batch):
        return self.head(self.features(batch)).log_softmax(-1)


def pick_device(name=None):
    return torch.device(name or ("mps" if torch.backends.mps.is_available() else "cpu"))


def ctc_loss(log_probs, lens, texts):
    """CTC runs on the CPU: PyTorch has no MPS version. Gradients still flow back to the GPU."""
    targets = [torch.from_numpy(encode(t)) for t in texts]
    return F.ctc_loss(log_probs.float().cpu().transpose(0, 1), torch.cat(targets), torch.tensor(lens),
                      torch.tensor([len(t) for t in targets]), blank=BLANK, zero_infinity=True)


def gradient_check(device=None):
    """Relative difference between GPU and CPU gradients on one synthetic clip. Should be below 0.01."""
    clip = synth_dataset(1, 0, True)[0]
    clip = dict(clip, crops=clip["crops"][:100], times_ms=clip["times_ms"][:100], tracks=clip["crops"][:100, 0, 0, :20])
    grads = []
    for dev in (torch.device("cpu"), pick_device(device)):
        torch.manual_seed(0)
        model = Recogniser(True, 20, drop=0.0).to(dev)
        batch = collate([clip], dev, [time_mask(100, np.random.default_rng(0))])
        ctc_loss(model(batch), batch["lens"], ["apple beat"]).backward()
        grads.append(torch.cat([q.grad.cpu().flatten() for q in model.parameters() if q.grad is not None]))
    return float((grads[0] - grads[1]).norm() / grads[0].norm())


# ---------------------------------------------------------------- training
def save_checkpoint(path, model, **info):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(config=model.config, state=state, info=info, alphabet=ALPHABET), path)


def load_checkpoint(path, device=None):
    """(model in eval mode, info dict)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = Recogniser(**ck["config"])
    model.load_state_dict(ck["state"])
    return model.to(pick_device(device)).eval(), ck["info"]


def infer(model, clips):
    """Per-frame log-probabilities for loaded clips: list of [T, 28] float32 arrays."""
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        return [model(collate([c], device))[0].cpu().numpy() for c in clips]


def evaluate(model, clips):
    hyps = [greedy(p) for p in infer(model, clips)]
    return cer([c["text"] for c in clips], hyps), hyps


def train(clips, val=(), steps=2000, batch=4, lr=1e-3, aug=True, init=None, out=None, kind="real",
          drop=0.2, seed=0, device=None, log_every=100, stop_cer=None):
    """Fit a Recogniser with CTC. Returns (model, history). Keeps the best-on-val weights if val is given.

    Pass whole held-out sessions as `val`. `init` is a checkpoint from pretrain() or an earlier train().
    """
    clips = [c for c in clips if len(encode(c["text"]))]
    if not clips:
        raise ValueError("no labelled clips to train on")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    tr = clips[0]["tracks"]
    model = Recogniser(clips[0]["crops"] is not None, 0 if tr is None else tr.shape[1], drop=drop)
    if init:
        saved = torch.load(init, map_location="cpu", weights_only=True)["state"]
        own = model.state_dict()
        missing = model.load_state_dict({k: v for k, v in saved.items() if k in own and v.shape == own[k].shape},
                                        strict=False).missing_keys
        print(f"loaded {init}; new weights: {missing or 'none'}")
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warm = max(1, min(200, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    history, best, best_state, t0, running = [], math.inf, None, time.time(), []
    order = []
    for step in range(1, steps + 1):
        if len(order) < batch:
            order += list(rng.permutation(len(clips)))
        items = [clips[order.pop(0)] for _ in range(min(batch, len(clips)))]
        masks = None
        if aug:
            items = [augment(c, rng, device) for c in items]
            masks = [time_mask(len(c["times_ms"]), rng) for c in items]
        model.train()
        opt.zero_grad(set_to_none=True)
        # Video goes through one clip at a time (about 2 GB); padding four clips together took 15 GB.
        micro = 1 if items[0]["crops"] is not None else len(items)
        total = 0.0
        for i in range(0, len(items), micro):
            part = items[i : i + micro]
            data = collate(part, device, masks and masks[i : i + micro])
            loss = ctc_loss(model(data), data["lens"], [c["text"] for c in part]) * len(part) / len(items)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss is {loss.item()} at step {step}")
            loss.backward()
            total += loss.item()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(total)
        if device.type == "mps" and step % 10 == 0:
            torch.mps.empty_cache()  # clip lengths differ, so cached blocks pile up
        if step % log_every == 0 or step == steps:
            train_cer = evaluate(model, clips[:8])[0]
            val_cer = evaluate(model, val)[0] if val else None
            history.append(dict(step=step, loss=float(np.mean(running)), train_cer=train_cer, val_cer=val_cer))
            running = []
            shown = "" if val_cer is None else f"  val CER {val_cer:.3f}"
            print(f"step {step:5d}  loss {history[-1]['loss']:.3f}  train CER {train_cer:.3f}{shown}"
                  f"  {time.time() - t0:.0f}s", flush=True)
            if val and val_cer < best:
                best = val_cer
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if stop_cer is not None and train_cer <= stop_cer:
                break
    if best_state:
        model.load_state_dict(best_state)
    if out:
        save_checkpoint(out, model, kind=kind, n_clips=len(clips), sessions=sorted({c["session"] for c in clips}),
                        val_cer=best if val else None, steps=step)
    return model.eval(), history


# ---------------------------------------------------------------- self-supervised pretraining
def pretrain(clips, steps=1000, batch=2, lr=1e-3, k=32, out=None, seed=0, device=None, log_every=100):
    """Hide 1/3-second spans and predict their content (PCA of the input) from the frames around them.

    Needs no text, so any footage of typing works. Returns (model, history); `interp` in the history is
    the score of plain linear interpolation across each gap, which the network must beat to be useful.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    flats = []
    for c in clips:
        parts = []
        if c["crops"] is not None:
            parts.append(F.avg_pool2d(video_input(c["crops"])[:, :, 0], 4).flatten(1))
        if c["tracks"] is not None:
            parts.append(track_input(c["tracks"])[:, : c["tracks"].shape[1]])
        flats.append(torch.cat(parts, 1).numpy())
    allf = np.concatenate(flats)
    mean = allf.mean(0)
    sub = allf[rng.permutation(len(allf))[:4000]] - mean
    basis = np.linalg.svd(sub, full_matrices=False)[2][: min(k, sub.shape[1], len(sub))]
    proj = [(f - mean) @ basis.T for f in flats]
    scale = np.concatenate(proj).std(0) + 1e-6
    targets = [torch.from_numpy((p / scale).astype(np.float32)) for p in proj]
    tr = clips[0]["tracks"]
    model = Recogniser(clips[0]["crops"] is not None, 0 if tr is None else tr.shape[1]).to(device)
    head = nn.Linear(model.config["dim"], basis.shape[0]).to(device)
    opt = torch.optim.AdamW([*model.parameters(), *head.parameters()], lr=lr, weight_decay=0.01)
    history, seen = [], []
    for step in range(1, steps + 1):
        pick = rng.choice(len(clips), min(batch, len(clips)), replace=False)
        items, tgt, masks, guess = [], [], [], []
        for i in pick:
            n = len(targets[i])
            a = rng.integers(0, max(1, n - 300))
            cut = slice(a, min(n, a + 300))
            c = clips[i]
            items.append(dict(times_ms=c["times_ms"][cut], crops=None if c["crops"] is None else c["crops"][cut],
                              tracks=None if c["tracks"] is None else c["tracks"][cut]))
            y = targets[i][cut]
            m = np.zeros(len(y), bool)
            for s in range(int(rng.integers(5, 15)), len(y) - 12, 25):
                m[s : s + 10] = True
            ok = np.flatnonzero(~m)
            guess.append(np.stack([np.interp(np.arange(len(y)), ok, y[ok, j]) for j in range(y.shape[1])], 1)[m])
            tgt.append(y[torch.from_numpy(m)])
            masks.append(m)
        data = collate(items, device, masks)
        # the two-frame difference next to a gap would leak its edge frames
        if data["video"] is not None:
            near = F.max_pool1d(data["hide"].float()[:, None], 3, 1, 1)[:, 0].view(*data["hide"].shape, 1, 1, 1)
            data["video"][:, :, :, 1] *= 1 - near
        if data["tracks"] is not None:
            f = data["tracks"].shape[-1] // 3
            near = F.max_pool1d(data["hide"].float()[:, None], 3, 1, 1)[:, 0, :, None]
            data["tracks"][..., f : 2 * f] *= 1 - near
        model.train()
        y = torch.cat(tgt).to(device)
        loss = F.mse_loss(head(model.features(data))[data["hide"]], y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_([*model.parameters(), *head.parameters()], 1.0)
        opt.step()
        seen.append((loss.item(), float(np.mean((np.concatenate(guess) - torch.cat(tgt).numpy()) ** 2))))
        if step % log_every == 0 or step == steps:
            m = np.mean(seen, 0)
            history.append(dict(step=step, mse=float(m[0]), interp=float(m[1])))
            print(f"pretrain {step:5d}  masked MSE {m[0]:.3f}  (interpolation {m[1]:.3f})", flush=True)
            seen = []
    if out:
        save_checkpoint(out, model, kind="pretrain", n_clips=len(clips))
    return model.eval(), history


# ---------------------------------------------------------------- inference on a file
def recognise(path, ckpt, crops=None, tracks=None, device=None, cache=None):
    """Run a checkpoint on a clip.

    Returns dict(times_ms [T], log_probs [T,28] natural log with blank first, text greedy decode,
    info from training). Read info["kind"]: "overfit" and "synthetic" models say nothing about new clips.
    """
    model, info = load_checkpoint(ckpt, device)
    clip = load_clip(path, model.config["video"], tracks, crops, cache)
    lp = infer(model, [clip])[0]
    return dict(times_ms=clip["times_ms"], log_probs=lp, text=greedy(lp), info=info)


# ---------------------------------------------------------------- synthetic task
_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
_COL_FINGER = (0, 1, 2, 3, 3, 6, 6, 7, 8, 9)  # brief order: L pinky..thumb, R thumb..pinky


def _key(ch):
    """(finger, dx, dy) of a key relative to the finger's home key, in key widths."""
    if ch == " ":
        return None
    for r, row in enumerate(_ROWS):
        if ch in row:
            col = row.index(ch)
            f = _COL_FINGER[col]
            home = {0: 0, 1: 1, 2: 2, 3: 3, 6: 6, 7: 7, 8: 8, 9: 9}[f]
            return f, col - home + (-0.25, 0, 0.5)[r], r - 1


def synth_clip(text, rng, video=False, noise=0.15, session="synthetic"):
    """A made-up typist: every key moves its finger to the key and back, with timing jitter, size
    jitter, sympathetic movement of neighbours, slow drift and noise. Returns a clip like load_clip()."""
    gap = 60 / (rng.uniform(25, 80) * 5)
    t_keys = 0.5 + np.cumsum(gap * rng.lognormal(0, 0.3, len(text)))
    n = int((t_keys[-1] + 0.5) * FPS)
    t = np.arange(n) / FPS
    pos = np.zeros((n, 10, 2), np.float32)
    thumb = int(rng.choice([4, 5]))
    for ch, tk in zip(text, t_keys):
        f, dx, dy = _key(ch) or (thumb, 0, 0)
        width = min(0.09, 0.45 * gap) * rng.uniform(0.8, 1.2)
        reach = np.exp(-0.5 * ((t - tk) / width) ** 2)
        tap = np.exp(-0.5 * ((t - tk) / 0.035) ** 2)
        move = np.stack([dx * reach, dy * reach + 0.5 * tap], 1) * rng.uniform(0.75, 1.25)
        pos[:, f] += move
        for g in (f - 1, f + 1):  # neighbours on the same hand follow a little
            if 0 <= g < 10 and g // 5 == f // 5:
                pos[:, g] += 0.25 * move
    drift = np.cumsum(rng.normal(0, 0.01, (n, 2, 2)), 0)
    pos += np.repeat(drift, 5, 1) + rng.normal(0, noise, pos.shape)
    clip = dict(name=session, session=session, times_ms=t * 1000, text=text, crops=None, tracks=None)
    if not video:
        clip["tracks"] = pos.reshape(n, -1).astype(np.float32)
        return clip
    yy, xx = np.mgrid[:CROP, :CROP].astype(np.float32)
    crops = np.empty((n, 2, CROP, CROP), np.uint8)
    light = 90 + 10 * np.sin(t * rng.uniform(0.2, 1) + rng.uniform(0, 6))
    for h in range(2):
        img = np.zeros((n, CROP, CROP), np.float32)
        for j in range(5):
            f = j if h == 0 else 9 - j  # second hand mirrored, as in load_crops
            cx = 16 + 20 * j + 5 * pos[:, f, 0] * (1 if h == 0 else -1)
            cy = 62 + 5 * pos[:, f, 1]
            dx2 = (xx[None] - cx[:, None, None]) ** 2
            over = np.maximum(0, np.maximum(yy[None] - cy[:, None, None], 30 - yy[None]))
            img = np.maximum(img, np.exp(-(dx2 + over**2) / 50))
        img = light[:, None, None] * (1 + 0.8 * img) + rng.normal(0, 4, img.shape)
        crops[:, h] = np.clip(img, 0, 255)
    clip["crops"] = crops
    return clip


def synth_dataset(n, seed=0, video=False, noise=0.15, words=None):
    """n clips of 6-10 random words each."""
    rng = np.random.default_rng(seed)
    if words is None:
        raw = json.loads((Path(__file__).resolve().parent.parent / "words/english_1k.json").read_text())
        words = raw["words"] if isinstance(raw, dict) else raw
    words = [w for w in words if w.isascii() and w.isalpha() and w.islower()]
    return [synth_clip(" ".join(rng.choice(words, rng.integers(6, 11))), rng, video, noise) for _ in range(n)]


# ---------------------------------------------------------------- command line
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clip", nargs="?")
    mode = p.add_mutually_exclusive_group()
    for m in ("train", "pretrain", "overfit", "check"):
        mode.add_argument(f"--{m}", action="store_true")
    mode.add_argument("--synthetic", choices=["tracks", "video"])
    p.add_argument("--data", default=str(Path(__file__).resolve().parent.parent / "data"))
    p.add_argument("--tracks", help="tracks .npy/.npz (key tips); for training, a folder <session>/<clip>.npz")
    p.add_argument("--crops", help="hand_crop.py .npz; for training, a folder <session>/<clip>.npz")
    p.add_argument("--no-video", action="store_true", help="use tracks only")
    p.add_argument("--ckpt")
    p.add_argument("--init")
    p.add_argument("--out")
    p.add_argument("--cache", help="folder for decoded crops (private footage: keep it local)")
    p.add_argument("--limit", type=int, help="use only the first N clips")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--prompts", type=int, default=300)
    p.add_argument("--noise", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device")
    a = p.parse_args()

    if a.check:
        err = gradient_check(a.device)
        print(f"torch {torch.__version__} on {pick_device(a.device)}: gradient error vs CPU {err:.6f}")
        sys.exit(err > 0.01)
    if a.synthetic:
        video = a.synthetic == "video"
        tr = synth_dataset(a.prompts, 1000 + a.seed, video, a.noise)
        val, te = synth_dataset(12, 1, video, a.noise), synth_dataset(40 if not video else 16, 2, video, a.noise)
        model, _ = train(tr, val, a.steps or 2000, a.batch, out=a.out, kind="synthetic", seed=a.seed,
                         device=a.device, log_every=250)
        score, hyps = evaluate(model, te)
        print(f"SYNTHETIC {a.synthetic}, {a.prompts} prompts, unseen synthetic prompts: CER {score:.3f}")
        print("  true:", te[0]["text"], "\n  read:", hyps[0])
        return
    if a.train or a.pretrain or a.overfit:
        clips = load_dataset(a.data, not a.no_video, a.tracks, a.cache, a.crops)[: a.limit]
        print(f"{len(clips)} clips, {len({c['session'] for c in clips})} session(s)")
        if a.pretrain:
            pretrain(clips, a.steps or 1000, min(a.batch, 2), out=a.out, seed=a.seed, device=a.device)
        elif a.overfit:
            model, _ = train(clips, (), a.steps or 1500, a.batch, aug=False, drop=0.0, out=a.out, init=a.init,
                             kind="overfit", seed=a.seed, device=a.device, stop_cer=0.0)
            score, hyps = evaluate(model, clips)
            for c, h in zip(clips, hyps):
                print(f"  {c['name']}\n    true: {c['text']}\n    read: {h}")
            print(f"CER ON THE TRAINING CLIPS THEMSELVES {score:.3f} (a plumbing check, not accuracy)")
        else:
            tr, val, te = split_by_session(clips)
            print("clips per split (whole sessions): train", len(tr), "val", len(val), "test", len(te))
            model, _ = train(tr, val, a.steps or 3000, a.batch, init=a.init, out=a.out, seed=a.seed, device=a.device)
            if te:
                print(f"CER on unseen session {te[0]['session']}: {evaluate(model, te)[0]:.3f} ({len(te)} clips, greedy, no LM); "
                      f"without looking at the video: {blind_cer([c['text'] for c in tr], [c['text'] for c in te]):.3f}")
            else:
                print("Only one session: no held-out score exists. Record another session to get one.")
        return
    if not a.clip:
        p.error("give a clip, or one of --train --pretrain --overfit --synthetic")
    tracks = _load_array(a.tracks, Path(a.clip), ("tips", "tracks")) if a.tracks else None
    crops = adapt_crops(_load_array(a.crops, Path(a.clip), ("crops",))) if a.crops else None
    if not a.ckpt:
        c = load_clip(a.clip, not a.no_video, tracks, crops, a.cache)
        print(f"{c['name']}: {len(c['times_ms'])} frames from {c['times_ms'][0]:.0f} ms, text {c['text']!r}")
        if c["crops"] is not None and crops is None:
            print(f"hand centres (fraction of frame): {find_hands(a.clip)}; crops {c['crops'].shape}")
        sys.exit("No --ckpt given, so nothing was recognised.")
    r = recognise(a.clip, a.ckpt, crops, tracks, device=a.device, cache=a.cache)
    print(f"model kind: {r['info'].get('kind')}, trained on {r['info'].get('n_clips')} clips\nread: {r['text']}")
    if a.out:
        np.savez(a.out, times_ms=r["times_ms"], log_probs=r["log_probs"], text=r["text"])


if __name__ == "__main__":
    main()
