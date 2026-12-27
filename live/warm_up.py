import os
"""Fine-tune a saved live net on a few fresh clips from this sitting.

  python warm_up.py --base model.pt --out tuned.pt clip1.npz clip2.npz ...

Each npz: x [T,80] (30 fps live features) and text. Half of every batch comes from the training clips stored in the
base, so the few new ones are not simply memorised. --out has the same format, so LiveNet loads it.
Before that, three short tunings each leave out a third of the clips. If those clips are not read better than by the
base, --out is the base itself and the last line printed starts with "kept".
"""
import argparse
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

import train_live as tl

tm = tl.tm


def warm_up(path, fresh, steps=300, lr=1e-3, seed=0, device=None, share=0.5, shortest=0.4, timing=1.0):
    """fresh: dicts with x and text. -> tuned net, teacher, config, all clips"""
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    net, teacher, cfg, old = tl.load(path)
    fresh = [dict(x=np.asarray(c["x"], np.float32), text="".join(k for k in str(c["text"]).lower() if k in tm.LETTERS), frames=c.get("frames"),
                  session=c.get("session", "warm-up")) for c in fresh]
    fresh = [c for c in fresh if c["text"] and len(c["x"]) // 2 > 2 * len(c["text"])]  # long enough to align
    if not fresh:
        raise SystemExit("no usable clips")
    tl.mark_taps(teacher, fresh)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = net.to(device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    k = round(8 * share) if old else 8
    for _ in range(steps):
        pick = [fresh[i] for i in rng.integers(len(fresh), size=k)]
        if k < 8:
            pick += [old[i] for i in rng.integers(len(old), size=8 - k)]
        xs = [tm.augment(c["x"], rng, shortest) for c in pick]
        ys = [tm.encode(c["text"], "letter") for c in pick]
        # The Mac GPU recompiles for every new length, so round lengths up (4x faster).
        batch = torch.zeros(8, -(-max(map(len, xs)) // 128) * 128, cfg["n_in"])
        for row, x in zip(batch, xs):
            row[:len(x)] = torch.from_numpy(x)
        logp = net(batch.to(device)).cpu()
        loss = F.ctc_loss(logp, torch.tensor(sum(ys, [])), torch.tensor([len(x) // 2 for x in xs]),
                          torch.tensor([len(y) for y in ys]), zero_infinity=True)
        at = [(min(max(round(p), 0), len(x) // 2 - 1), row, y) for row, (c, x) in enumerate(zip(pick, xs))
              for p, y in zip(c["frames"] * (len(x) - 1) / (len(c["x"]) - 1) / 2, ys[row])]
        t, b, y = torch.tensor(at).T
        loss = loss - timing * logp[t, b, y].mean()
        if cfg["peek"] == 0:  # the quick model stays quick
            loss = loss + 0.1 * (logp[:-1].exp() * (logp[:-1] - logp[1:].detach())).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    return net.cpu().eval(), teacher, cfg, old + fresh


def unread(net, clips):
    """How badly the net reads clips with known text: CTC loss per letter, averaged over clips."""
    total = 0.0
    with torch.no_grad():
        for c in clips:
            y = tm.encode(c["text"], "letter")
            logp = net(torch.from_numpy(c["x"])[None])
            total += F.ctc_loss(logp, torch.tensor(y), torch.tensor([len(logp)]), torch.tensor([len(y)]), reduction="sum", zero_infinity=True).item() / len(y)
    return total / len(clips)


def helps(path, clips, steps=300, folds=3, **options):
    """Would tuning on these clips help on others of this sitting? -> (loss of the base, loss when tuned on the other clips)"""
    clips = [dict(c, x=np.asarray(c["x"], np.float32), text="".join(k for k in str(c["text"]).lower() if k in tm.LETTERS)) for c in clips]
    clips = [c for c in clips if c["text"] and len(c["x"]) // 2 > 2 * len(c["text"])]
    if len(clips) < folds:
        raise SystemExit("too few usable clips")
    base, tuned = unread(tl.load(path)[0], clips), 0.0
    for k in range(folds):
        net = warm_up(path, [c for i, c in enumerate(clips) if i % folds != k], steps, **options)[0]
        tuned += unread(net, clips[k::folds]) * len(clips[k::folds]) / len(clips)
    return base, tuned


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--share", type=float, default=0.5, help="part of every batch that is fresh (2026-12-21: 0.5 beat 1.0 on 5 of 6 net and sitting pairs; 1.0 forgets the old clips and made folded nets worse)")
    ap.add_argument("--no-check", action="store_true", help="tune without first testing that it helps")
    ap.add_argument("--device")
    ap.add_argument("clips", nargs="+")
    a = ap.parse_args()
    t = time.time()
    torch.set_num_threads(2)
    fresh = []
    for f in a.clips:
        if not os.path.exists(f):  # undone while this ran
            continue
        with np.load(f, allow_pickle=False) as d:
            fresh.append(dict(x=d["x"], text=str(d["text"])))
    if not a.no_check:
        base, tuned = helps(a.base, fresh, lr=a.lr, device=a.device, share=a.share)
        if tuned >= base:
            shutil.copy(a.base, a.out)
            print(f"kept {a.base}: tuning on {len(fresh)} clips does not help here ({base:.2f} -> {tuned:.2f}), {time.time() - t:.1f} s")
            return
    net, teacher, cfg, clips = warm_up(a.base, fresh, a.steps, a.lr, device=a.device, share=a.share)
    tl.save(a.out, net, teacher, cfg, clips)
    print(f"tuned on {len(fresh)} clips, {a.steps} steps, {time.time() - t:.1f} s, saved {a.out}")


if __name__ == "__main__":
    main()
