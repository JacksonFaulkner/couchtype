"""Train the live couch-typing net on all clips and save it.

  python3 T/gate.py gpu live-net -- uv run -q --no-project --python 3.12 --with 'torch>=2.6' --with numpy \
      python train_live.py --out net.pt [--exclude-session 20261219064027] [--features live_features.py --peek 3]

Saved .pt: {"state", "teacher" (whole-clip net, marks the taps), "config", "clips" (training features, for warm_up.py)}.
track_model.features uses np.gradient (central), which reads one frame ahead: the real look-ahead is
peek + 1 frames with it, peek frames with a causal features module.
"""
import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
import track_model as tm  # noqa: E402


class Net(tm.Net):
    """Same weights and same outputs as track_model.Net, except the last 16 frames of a clip.
    The stock net drops the final 16-peek real frames there (it cuts the shifted input), so the last letter or two of
    every clip is answered blind. A live net always gets those frames, so train and score with them."""
    tail_fix = True

    def forward(self, x):
        if self.peek is None or self.peek >= 16 or not self.tail_fix:
            return super().forward(x)
        h = F.pad(x.transpose(1, 2), (16 - self.peek, self.peek), mode="replicate")
        h = self.inp(h)
        for block in self.blocks:
            h = h + block(h)
        h = h[..., :x.shape[1]]
        return self.out(F.gelu(self.pool(h))).permute(2, 0, 1).log_softmax(-1)


def use_features(path):
    """Replace track_model.features by features_causal from a file."""
    if path:
        sys.path.insert(0, str(Path(path).resolve().parent))
        spec = importlib.util.spec_from_file_location("live_features_module", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        tm.features = mod.features_causal


def mark_taps(teacher, clips, stride=2):
    """Give clips without key times the frame of every letter, from the best path through the known text."""
    with torch.no_grad():
        for c in clips:
            if c.get("frames") is None:
                logp = teacher(torch.from_numpy(c["x"])[None])[:, 0].numpy()
                c["frames"] = tm.align_text(logp, tm.encode(c["text"], "letter")) * stride + (stride - 1) / 2


def build(cfg, state, peek="same"):
    net = Net(cfg["n_in"], cfg["n_out"], width=cfg["width"], drop=cfg["drop"], stride=cfg["stride"], peek=cfg["peek"] if peek == "same" else peek)
    net.tail_fix = cfg.get("tail_fix", True)
    net.load_state_dict(state)
    return net.eval()


def view_features(job):
    """Features of one clip seen through each of the 10 stored tracker views (mirrored hands put right) and the fused track."""
    path, features_path, start = job
    use_features(features_path)
    from live_tracker import unflip
    d = np.load(path)
    session, clip = Path(path).stem.split("_")
    meta = json.loads((R / "data" / session / f"{clip}.json").read_text())
    xys = [unflip(d["views"][:, :, v].astype(float))[0][..., :2] for v in range(d["views"].shape[2])] + [d["xy"]]
    return [tm.features(dict(t_ms=d["t_ms"], xy=xy), meta, start)[0] for xy in xys]


def add_views(clips, fused, features_path, live=5):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(str(Path(fused) / f"{c['name']}.npz"), features_path, tm.START_MS.get(c["name"], 0)) for c in clips]
    with ProcessPoolExecutor(4) as pool:
        for c, alts in zip(clips, pool.map(view_features, jobs)):
            assert all(a.shape == c["x"].shape for a in alts), c["name"]
            odds = np.ones(len(alts))
            odds[live], odds[-1] = 5, 3
            c.update(alts=alts, odds=odds / odds.sum(), live=c["x"])


def save(path, net, teacher, cfg, clips):
    Path(path).resolve().parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), teacher=teacher.state_dict(), config=cfg,
                    clips=[dict(x=torch.from_numpy(c["x"]).half(), text=c["text"], frames=torch.tensor(c["frames"], dtype=torch.float32), session=c.get("session", "")) for c in clips]), path)


def load(path):
    """-> live net, teacher net, config, training clips"""
    d = torch.load(path, map_location="cpu", weights_only=True)
    clips = [dict(x=c["x"].float().numpy(), text=c["text"], frames=c["frames"].numpy(), session=c["session"]) for c in d["clips"]]
    return build(d["config"], d["state"]), build(d["config"], d["teacher"], None), d["config"], clips


def score(net, clips):
    """(letters wrong, letters), plain best path."""
    wrong = total = 0
    with torch.no_grad():
        for c in clips:
            best = net(torch.from_numpy(c["x"])[None])[:, 0].argmax(-1).tolist()
            hyp = [k for i, k in enumerate(best) if k and (i == 0 or best[i - 1] != k)]
            true = tm.encode(c["text"], "letter")
            wrong, total = wrong + tm.edit_distance(hyp, true), total + len(true)
    return wrong, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tracks", default=R / "data_cache" / "tracks_fixed")
    ap.add_argument("--features", help="module with features_causal(track, meta, start_ms) -> (x, lo_ms)")
    ap.add_argument("--peek", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--teacher-steps", type=int, help="default: same as --steps")
    ap.add_argument("--teacher-from", help="reuse the teacher in this .pt (same features and exclusions!)")
    ap.add_argument("--fused", help="folder of slow multi-view tracks with 'views': trains on every view of each clip, tests on --tracks")
    ap.add_argument("--hurry", type=float, default=0.0, help="penalty on waiting, for the quick model: 0.1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--shortest", type=float, default=0.4)
    ap.add_argument("--timing", type=float, default=1.0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--exclude-session", default="", help="comma separated; also drops their prompts elsewhere, and scores on them")
    ap.add_argument("--stock-tail", action="store_true", help="train with the stock clip ending (for comparison)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    use_features(a.features)
    Net.tail_fix = not a.stock_tail
    clips = tm.load(True, a.tracks)
    tm.Net = Net  # tm.train builds this one
    held = set(filter(None, a.exclude_session.split(",")))
    test = [c for c in clips if c["session"] in held]
    unseen = {c["prompt"] for c in test}
    tf = R / "words" / "sentences_test.json"
    unseen |= set(json.loads(tf.read_text())["sentences"]) if tf.exists() else set()  # held-out test sentences: never trained on
    pool = [c for c in clips if c["session"] not in held and c["prompt"] not in unseen]
    random.Random(a.seed).shuffle(pool)
    n_in = pool[0]["x"].shape[1]
    print(f"{len(pool)} training clips, {len(test)} held out, input {n_in}", flush=True)
    cfg = dict(n_in=n_in, n_out=len(tm.LETTERS) + 1, width=a.width, stride=2, peek=a.peek, drop=a.drop, tail_fix=not a.stock_tail,
               features=str(Path(a.features).resolve()) if a.features else None, tracks=str(a.tracks), steps=a.steps, seed=a.seed,
               letters=tm.LETTERS, exclude=a.exclude_session)

    def fit(steps, peek):
        t = time.time()
        net, loss = tm.train(pool, "letter", steps, a.seed, False, a.timing, a.shortest, 2, a.width, a.drop, a.device, peek, a.hurry if peek is not None else 0)
        print(f"{'teacher' if peek is None else f'peek {peek}'}: {steps} steps in {time.time() - t:.1f} s, loss {loss:.2f}", flush=True)
        return net

    if a.fused:
        add_views(pool, a.fused, a.features)
        for c in pool:  # the teacher sees the best track only
            c["x"], c["keep"], c["alts"] = c["alts"][-1], c["alts"], [c["alts"][-1]]
            c["odds"], c["keep_odds"] = [1.0], c["odds"]
    if a.teacher_from:
        old = torch.load(a.teacher_from, map_location="cpu", weights_only=True)
        bad = [k for k in ("n_in", "features", "tracks", "exclude", "width") if old["config"][k] != cfg[k]]
        if bad:
            sys.exit(f"teacher was trained differently: {bad}")
        teacher = build(cfg, old["teacher"], None)
    else:
        teacher = fit(a.teacher_steps or a.steps, None)
    mark_taps(teacher, pool)
    if a.fused:
        for c in pool:
            c.update(x=c["live"], alts=c["keep"], odds=c["keep_odds"])
    net = fit(a.steps, a.peek)
    save(a.out, net, teacher, cfg, pool)
    for tail in (True, False) if test else ():
        net.tail_fix = tail
        for s, m in sorted({(c["session"], c["mode"]) for c in test}):
            part = [c for c in test if (c["session"], c["mode"]) == (s, m)]
            w, n = score(net, part)
            print(f"{s} {m} {len(part)} clips, {'full' if tail else 'stock'} clip ending: {w}/{n} = {w / n:.1%} letters wrong", flush=True)
    print("saved", a.out)


if __name__ == "__main__":
    main()
