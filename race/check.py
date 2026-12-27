"""Does the Rust copy (race/core) do what the Python does? And how well does a short word list read? Uses the held-out practice clips.

  make race-check
"""
import difflib, json, math, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "live"))
from follow import Long
from live_decoder import LiveDecoder
from live_net import LiveNet

STRAY = [(14, 2), (4, 1), (6, 1), (8, 1), (8, 2), (10, 1), (10, 2), (12, 2), (20, 2), (30, 3)]  # the first is the one compared with Python


def flat(words, stray):
    d = LiveDecoder(oov_start=stray[0], oov_letter=stray[1], backoff=1.0)
    p = -math.log(len(words))
    d.uni, d.bi, d.tri = {w: p for w in words}, {}, {}
    d.pre = {w[:i]: p for w in words for i in range(1, len(w) + 1)}
    return d


def pairs(asked, read):
    """[(asked word or None, read word or None)]"""
    out = []
    for op, a, b, c, d in difflib.SequenceMatcher(None, asked, read, autojunk=False).get_opcodes():
        for k in range(max(b - a, d - c)):
            out.append((asked[a + k] if a + k < b else None, read[c + k] if c + k < d else None))
    return out


def main():
    held = set(json.loads((ROOT / "words/sentences_test.json").read_text())["sentences"])
    short = sorted({w.lower() for w in json.loads((ROOT / "words/english.json").read_text())["words"] if w.isalpha()})
    net, clips = LiveNet(str(ROOT / "live/model.pt")), []
    for f in sorted((ROOT / "data_live").glob("*/[0-9]*.npz")):
        with np.load(f, allow_pickle=False) as z:
            if str(z["text"]) not in held:
                continue
            c = dict(text=str(z["text"]).lower(), x=z["x"])
            if "raw_xy" in z and np.isfinite(z["raw_xy"]).all():
                c.update(raw_t=z["raw_t"].astype(float), raw_xy=z["raw_xy"].astype(float))
        net.reset()
        c["odds"] = np.array([o for o in map(net.push, c["x"]) if o is not None])
        clips.append(c)
    full = LiveDecoder(vocab=20000)
    every = sorted(set(short) | {w for c in clips for w in c["text"].split()})
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "net.bin").write_bytes(net.dump())
        for name, words in (("every", every), ("short", short)):
            plain = [{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in c.items() if k != "odds"} for c in clips]
            (tmp / "in.json").write_text(json.dumps(dict(list=words, clips=plain, stray=STRAY)))
            results[name] = json.loads(subprocess.run([sys.argv[1], str(tmp / "net.bin"), str(tmp / "in.json")], check=True, capture_output=True, text=True).stdout)
    # 1. same numbers as Python
    worst_x = worst_o = 0.0
    same = 0
    for c, r in zip(clips, results["every"]):
        if "raw_xy" in c:
            live = Long()
            want = np.array([x for t, xy in zip(c["raw_t"], c["raw_xy"]) for x in live.push(t, xy)])
            worst_x = max(worst_x, np.abs(want - np.array(r["features"])).max())
        worst_o = max(worst_o, np.abs(np.exp(c["odds"]) - np.exp(np.array(r["odds"]))).max())
        d = flat(every, STRAY[0])
        for o in c["odds"]:
            d.push(o)
        same += "".join(d.text()).strip() == r["reads"][0]
    print(f"{len(clips)} held-out clips, {sum('raw_xy' in c for c in clips)} with hand points ({sum(len(r['features']) for r in results['every'])} frames)")
    print(f"largest difference: features {worst_x:.2g}, chances {worst_o:.2g}; same text {same} of {len(clips)}")
    # 2. reading
    total = sum(len(c["text"].split()) for c in clips)
    right = 0
    for c in clips:
        full.reset()
        for o in c["odds"]:
            full.push(o)
        right += sum(a == b for a, b in pairs(c["text"].split(), full.finish().split()))
    print(f"today's decoder, 20,000 words and sentences: {right} of {total} words right")
    for k, s in enumerate(STRAY):
        ok = sum(a == b for c, r in zip(clips, results["every"]) for a, b in pairs(c["text"].split(), r["reads"][k].split()))
        known = hit = other = fake = 0
        for c, r in zip(clips, results["short"]):  # only the 200 words are known: the other words must not turn into one of them
            for a, b in pairs(c["text"].split(), r["reads"][k].split()):
                if a in short:
                    known += 1
                    hit += a == b
                elif a:
                    other += 1
                    fake += b in short
        print(f"stray {s}: flat list of {len(every)}: {ok} of {total} right | list of {len(short)}: {hit} of {known} right, {fake} of {other} other words read as a listed one")


main()
