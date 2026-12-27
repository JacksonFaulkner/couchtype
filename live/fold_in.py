"""Fold every practice sitting in data_live/ into the base nets, so each new day starts better.

  sh live/fold_in.sh            # scores the newest unseen sitting cold, then trains on all unseen sittings
  sh live/fold_in.sh --dry-run  # score and report only

Practice clips are what the live app saves (p mode): live features plus the prompt, no video needed.
A sitting already folded in is recognised by its session name in the model's stored clips, so it is never added twice.
Old nets are kept as model.<time>.pt next to the new ones.
"""
import argparse
import glob
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import train_live as tl
import warm_up as wu

HERE = Path(__file__).resolve().parent
LIVE = HERE.parent / "data_live"


def sittings():
    """-> {session: [clip dicts]}, practice clips only (not the tuned nets saved beside them)."""
    out = {}
    for f in sorted(glob.glob(str(LIVE / "*" / "[0-9]*.npz"))):
        with np.load(f, allow_pickle=False) as d:
            if "read" in d.files and len(str(d["read"]).split()) > len(str(d["text"]).split()) + 1:
                continue  # read far longer than the prompt: words were retyped inside the clip, so the label does not match the hands
            out.setdefault(Path(f).parent.name, []).append(dict(x=d["x"], text=str(d["text"]), session="live-" + Path(f).parent.name))
    return out


def wpm(clips):
    """Words per minute (5 letters a word), from first to last movement of each sentence."""
    letters = sum(len(c["text"]) for c in clips)
    seconds = sum(len(c["x"]) for c in clips) / 30
    return letters / 5 / (seconds / 60) if seconds else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--share", type=float, default=0.5, help="part of every batch from the new sittings")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    bases = [p for p in (HERE / "model.pt", HERE / "quick.pt") if p.exists()]
    net, _, _, old = tl.load(bases[0])
    known = {c["session"] for c in old}
    all_ = sittings()
    for s, clips in all_.items():
        print(f"{s}: {len(clips):3d} sentences, {wpm(clips):4.0f} wpm{'  (in model)' if 'live-' + s in known else ''}")
    new = {s: c for s, c in all_.items() if "live-" + s not in known}
    if not new:
        raise SystemExit("nothing new to fold in")
    newest = max(new)
    w, n = tl.score(net.eval(), new[newest])
    print(f"cold on {newest}: {w / n:.1%} letters wrong ({n} letters) <- the honest number for a new day")
    if a.dry_run:
        return
    test = set(json.loads((HERE.parent / "words" / "sentences_test.json").read_text())["sentences"]) if (HERE.parent / "words" / "sentences_test.json").exists() else set()
    fresh = [c for c in sum(new.values(), []) if c["text"] not in test]  # held-out test sentences stay unseen
    stamp = time.strftime("%Y%m%d%H%M%S")
    for base in bases:
        t = time.time()
        net, teacher, cfg, clips = wu.warm_up(base, fresh, a.steps, share=a.share)
        shutil.copy(base, base.with_name(f"{base.stem}.{stamp}.pt"))
        tl.save(base, net, teacher, cfg, clips)
        print(f"{base.name}: folded in {len(fresh)} sentences from {len(new)} sittings, {time.time() - t:.0f}s (old kept as {base.stem}.{stamp}.pt)")


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
