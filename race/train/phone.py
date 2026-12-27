"""Train the letter net on phone recordings. Everything stays on this Mac.

  make train                 track new clips, score, train the final net
  make train ARGS=--exam     also read the held-out test sentences (rarely: every look makes them less honest)
  make train ARGS=--quick    no scoring, only the final net

data_phone/<session>/<clip>.mp4 + .json   from make phone
  -> out/tracks/*.npz                     hand points by the small phone tracker (tracker.onnx), once per clip
  -> out/runs.jsonl                       scores of every run. Each clip is read by a net that saw neither its session nor its sentence
                                          among the phone clips (the laptop net it starts from may know the sentence)
  -> out/phone.pt, out/phone.bin          the net with its training clips (private) / weights alone, the format race/core reads
The nets in live/ are never touched. Clips to leave out: skip.json, {"session_clip": "why"}.
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT, OUT, CLIPS = HERE.parents[1], HERE / "out", HERE.parents[1] / "data_phone"
sys.path[:0] = [str(ROOT / "live"), str(ROOT)]
CROP = 1.69  # hand box; the laptop's 1.3 cuts fingertips off at this low angle
RECIPE = dict(steps=2000, lr=1e-3, warps=True, freeze=False)
FOLDS = 5


# --- 1. hand points

class Small:
    """The small tracker in the place of LiveTracker's own model: takes its 256 px crops, shrinks them."""
    def __init__(self, ort):
        self.net = ort.InferenceSession(str(HERE / "tracker.onnx"), providers=["CPUExecutionProvider"])
        self.size = self.net.get_inputs()[0].shape[-1]

    def run(self, _, feed):
        import cv2
        small = [cv2.resize(x.transpose(1, 2, 0), (self.size, self.size), interpolation=cv2.INTER_AREA).transpose(2, 0, 1) for x in feed["input"]]
        return self.net.run(None, {"input": np.stack(small)})


def track(job):
    import cv2
    import live_tracker
    meta_path, out = job
    meta = json.loads(Path(meta_path).read_text())
    tracker = live_tracker.LiveTracker(models=("distill",), views=((CROP, 0),), background=False)
    tracker.sess = [Small(live_tracker.ort)]
    cap = cv2.VideoCapture(str(Path(meta_path).with_name(meta["video"])))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)  # iPhone video lies on its side or head, with a note saying so
    turn = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360]
    times, points = [], []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC)
        got = tracker.step(img if turn is None else cv2.rotate(img, turn), t)
        times.append(t)
        points.append(got[0] if got else np.full((2, 21, 2), np.nan))
    points = np.array(points, np.float32)
    part = Path(f"{out}.{os.getpid()}.tmp.npz")
    np.savez_compressed(part, t=np.array(times), xy=points)
    part.replace(out)
    return Path(out).stem, len(times), float(np.isfinite(points).all((1, 2, 3)).mean())


def recordings():
    """[(name, meta path, meta)] of the usable clips, and why others are not"""
    skip = json.loads((HERE / "skip.json").read_text()) if (HERE / "skip.json").exists() else {}
    good, left = [], []
    for f in sorted(CLIPS.glob("*/*.json")):
        name, meta = f"{f.parent.name}_{f.stem}", json.loads(f.read_text())
        flags = {"near", "one_hand"} & set(meta.get("check") or [])
        why = ("deleted" if meta.get("discarded") else skip.get(name) or ("under 4 s" if meta["duration_ms"] < 4000 else None)
               or (f"the recorder warned: {', '.join(sorted(flags))}" if flags else None))
        if why:
            left.append((name, why))
        else:
            good.append((name, f, meta))
    return good, left


def track_all(good, workers):
    (OUT / "tracks").mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(OUT / "tracks" / f"{name}.npz")) for name, f, _ in good if not (OUT / "tracks" / f"{name}.npz").exists()]
    if not jobs:
        return
    t = time.time()
    print(f"tracking {len(jobs)} new clips", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for name, n, seen in pool.map(track, jobs):
            print(f"  {name}  {n} frames, both hands in {seen:.0%}{'   <- look at this one' if seen < 0.9 else ''}", flush=True)
    print(f"  {time.time() - t:.0f} s")


# --- 2. features, as the app makes them live

def features(good):
    from follow import Long
    out, live, last = [], None, None
    for name, _, meta in good:
        session = name.split("_")[0]
        if session != last:
            live, last = Long(), session
        live.restart()
        d, x, at = np.load(OUT / "tracks" / f"{name}.npz"), [], []
        for t, xy in zip(d["t"], d["xy"]):
            if np.isfinite(xy).all():
                x += live.push(t, xy)
                at += live.emitted_ms
        at = np.array(at)
        x = np.array(x, np.float32).reshape(-1, 80)[(at >= meta["onset_ms"] - 300) & (at <= meta["last_move_ms"] + 300)]
        if len(x) // 2 <= len(meta["text"]):
            print(f"  {name}: hands seen too briefly, left out")
            continue
        spot = " ".join(str(meta[k]) for k in ("side", "distance") if meta.get(k)) or "no spot"
        out.append(dict(name=name, session=session, spot=spot, text=meta["text"], test=meta["source"] == "test", x=x))
    return out


# --- 3. training

def warp(x, rng, rot=20, stretch=0.4, shear=0.5, apart=0.4, gain=0.25):
    """The same typing from a slightly different camera place: turn, stretch and slant, each hand a bit on its own, near joints moving more."""
    tip, side = np.array([1, 1, 1, 1, 1, .5, .5, .5, .5, 0]), np.array([-1, -.5, 0, .5, 1, -.5, 0, .5, 1, 0.])  # joints 4 8 12 16 20 6 10 14 18, palm

    def camera(s):
        a, b, c = np.radians(rng.uniform(-rot, rot) * s), rng.uniform(-shear, shear) * s, rng.uniform(-shear, shear) * s
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array([[1, b], [c, 1]]) @ np.diag(np.exp(rng.uniform(-stretch, stretch, 2) * s))
    y = x.reshape(len(x), 2, 2, 10, 2).copy()  # time, position or speed, hand, joint, x y
    both, near, across = camera(1), *rng.uniform(-gain, gain, 2)
    for h in (0, 1):
        y[:, :, h] = (y[:, :, h] @ (camera(apart) @ both).T) * (1 + near * tip + across * side * (1 if h else -1))[:, None]
    return y.reshape(len(x), 80).astype(np.float32)


def fit(clips, seed=0, steps=2000, lr=1e-3, warps=True, freeze=False):
    """Tune the laptop net on phone clips. Half of every batch stays laptop clips: without them it gets worse. No tap-timing loss: it hurt here."""
    import torch
    import torch.nn.functional as F
    import train_live as tl
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net, teacher, cfg, old = tl.load(ROOT / "live" / "model.pt")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = net.to(device).train()
    for part in (net.blocks[1], net.blocks[2], net.pool, net.out) if freeze else ():
        part.requires_grad_(False)
    weights = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(weights, lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        new, known = [clips[i] for i in rng.integers(len(clips), size=4)], [old[i] for i in rng.integers(len(old), size=4)]
        xs = [tl.tm.augment(warp(c["x"], rng) if warps else c["x"], rng, 0.4) for c in new] + [tl.tm.augment(c["x"], rng, 0.4) for c in known]
        ys = [tl.tm.encode(c["text"], "letter") for c in new + known]
        batch = torch.zeros(8, -(-max(map(len, xs)) // 128) * 128, 80)  # the Mac's graphics chip recompiles for every new length
        for row, x in zip(batch, xs):
            row[:len(x)] = torch.from_numpy(x)
        loss = F.ctc_loss(net(batch.to(device)).cpu(), torch.tensor(sum(ys, [])), torch.tensor([len(x) // 2 for x in xs]), torch.tensor([len(y) for y in ys]), zero_infinity=True)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        opt.step()
        sched.step()
    return net.cpu().eval(), teacher, cfg, old


# --- 4. scoring

def read(net, clips):
    import torch
    import train_live as tl
    from live_decoder import LiveDecoder
    read.decoder = getattr(read, "decoder", None) or LiveDecoder(20000)
    rows = []
    for c in clips:
        with torch.no_grad():
            odds = net(torch.from_numpy(c["x"])[None])[:, 0].numpy()
        read.decoder.reset()
        for o in odds:
            read.decoder.push(o)
        best = odds[:, :28].argmax(-1).tolist()
        letters, true = [k for i, k in enumerate(best) if k and (i == 0 or best[i - 1] != k)], tl.tm.encode(c["text"], "letter")
        got, words = read.decoder.finish(), c["text"].split()
        rows.append(dict(name=c["name"], spot=c["spot"], letters_wrong=tl.tm.edit_distance(letters, true), letters=len(true),
                         words_wrong=tl.tm.edit_distance(words, got.split()), words=len(words), text=c["text"], read=got))
    return rows


def share(rows, what):
    return 100 * sum(r[f"{what}_wrong"] for r in rows) / max(1, sum(r[what] for r in rows))


def show(title, rows):
    print(f"\n{title}\n  {'':22}{'clips':>5}{'letters wrong':>15}{'words wrong':>13}")
    for spot in ["all", *sorted({r["spot"] for r in rows})]:
        part = [r for r in rows if spot in ("all", r["spot"])]
        print(f"  {spot:22}{len(part):5}{share(part, 'letters'):14.1f}%{share(part, 'words'):12.1f}%")
    sys.stdout.flush()


def sessions_out(clips):
    """Whole sessions left out in turn, small ones together: how a new sitting would read."""
    names, folds = sorted({c["session"] for c in clips}, key=lambda s: -sum(c["session"] == s for c in clips)), [[] for _ in range(FOLDS)]
    for s in names:
        min(folds, key=lambda f: sum(c["session"] in f for c in clips)).append(s)
    rows = []
    for k, held in enumerate(f for f in folds if f):
        test = [c for c in clips if c["session"] in held]
        texts = {c["text"] for c in test}
        rows += read(fit([c for c in clips if c["session"] not in held and c["text"] not in texts], **RECIPE)[0], test)
        print(f"  round {k + 1}: {len(test)} clips read", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exam", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    good, left = recordings()
    for name, why in left:
        print(f"left out {name}: {why}")
    if not good:
        sys.exit("no clips in data_phone/: record some with  make phone")
    track_all(good, a.workers)
    import torch
    import train_live as tl
    from live_net import LiveNet
    torch.set_num_threads(3)
    clips = features(good)
    train, test = [c for c in clips if not c["test"]], [c for c in clips if c["test"]]
    print(f"{len(train)} clips to train on from {len({c['session'] for c in train})} sessions, {len(test)} test clips kept apart", flush=True)
    run = dict(at=time.strftime("%Y-%m-%d %H:%M"), clips=len(train), recipe=RECIPE)
    log = OUT / "runs.jsonl"
    before = [r for r in map(json.loads, log.read_text().splitlines()) if "letters" in r] if log.exists() else []
    if not a.quick:
        if len({c["session"] for c in train}) < 2:
            print("only one session: nothing to score against yet")
        else:
            rows = sessions_out(train)
            show("Sessions the net never saw", rows)
            run.update(letters=share(rows, "letters"), words=share(rows, "words"), rows=rows)
            if before:
                b = before[-1]
                print(f"  last run ({b['at']}, {b['clips']} clips): {b['letters']:.1f}% / {b['words']:.1f}%")
    net, teacher, cfg, old = fit(train, **RECIPE)
    if a.exam:
        rows = read(net, test)
        show("EXAM: test sentences, never trained on, by the final net (other clips of the same sessions were)", rows)
        for r in rows:
            print(f"    {r['text']}\n      -> {r['read']}")
        run.update(exam_letters=share(rows, "letters"), exam_words=share(rows, "words"))
    new = [dict(x=c["x"], text=c["text"], frames=np.zeros(0), session=c["session"]) for c in train]
    tl.save(OUT / "phone.tmp.pt", net, teacher, cfg, old + new)
    (OUT / "phone.tmp.pt").replace(OUT / "phone.pt")
    (OUT / "phone.bin").write_bytes(LiveNet(OUT / "phone.pt").dump())
    with log.open("a") as f:
        f.write(json.dumps(run) + "\n")
    print(f"\nsaved {OUT / 'phone.bin'} (weights only) and phone.pt (holds private clips, do not share)")


if __name__ == "__main__":
    main()
