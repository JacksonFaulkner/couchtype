"""Copy the trained nets without the recordings they were trained on, ready to publish.

  make weights-export                  # -> dist/couchtype-weights.tar.gz, and its checksum in live/weights.sha256

live/model.pt and live/quick.pt also hold every training clip (hand points and the typed text), paths on this Mac and, in the
two-way nets, the names of the recording sessions. Nothing is removed from a copy here: a new file is made from a short list of
what may go in, and then read back and checked. The live files are not touched.
"""
import argparse
import gzip
import hashlib
import io
import pickle
import tarfile
from pathlib import Path

import numpy as np
import torch

from live_net import LiveNet

HERE = Path(__file__).resolve().parent
CONFIG = {"n_in", "n_out", "width", "stride", "peek", "drop", "tail_fix", "letters", "layers", "kind"}  # shapes, and what the outputs mean
NETS = {"model.pt": ("state", "teacher"), "quick.pt": ("state", "teacher"), "two_way_0.pt": ("state",), "two_way_1.pt": ("state",)}
LETTERS = "abcdefghijklmnopqrstuvwxyz <"
NOTICE = """couchtype weights
https://github.com/JacksonFaulkner/couchtype

Unpack into live/ of the repo, or run `make weights` there. No training recordings are included.

model.pt           letter net, looks 2 frames ahead ("state"), and the whole-clip net that marks taps when tuning ("teacher")
quick.pt           the same without looking ahead: shows a letter sooner
two_way_*.pt       two nets that read a finished line again
pinch_model.npz    which finger touches the thumb
lm_everyday.pkl    word, word-pair and word-triple odds for free typing

All nets learned from one person's hands. Expect poor results with anybody else's until tuned on their own practice sentences.

lm_everyday.pkl is a table of counts made from sentences of Tatoeba (https://tatoeba.org, CC BY 2.0 FR), mixed with
the web word counts at https://norvig.com/ngrams/ (from the Google Web Trillion Word Corpus).
The hand tracker is not included: the app downloads it from its publishers on the first start.
"""


def clean(name):
    """Bytes of the net with only its weights and shapes"""
    d = torch.load(HERE / name, map_location="cpu", weights_only=True)
    out = {part: {k: v.detach().clone() for k, v in d[part].items()} for part in NETS[name]}
    out["config"] = {k: v for k, v in d["config"].items() if k in CONFIG}
    if "teacher" in out:
        out["clips"] = []  # train_live.load and warm_up.py expect the list; empty means: tune on the new clips alone
    f = io.BytesIO()
    torch.save(out, f)
    return f.getvalue()


def check(name, data):
    """Stop unless the file holds nothing but float weights and the listed settings, and the weights are the live ones."""
    new = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    old = torch.load(HERE / name, map_location="cpu", weights_only=True)
    parts = NETS[name]
    assert set(new) == {*parts, "config"} | ({"clips"} if "teacher" in parts else set()), f"{name}: unexpected contents {set(new)}"
    assert new.get("clips", []) == [], f"{name}: has clips"
    assert set(new["config"]) <= CONFIG and new["config"]["letters"] == LETTERS, f"{name}: unexpected settings"
    assert all(isinstance(v, (int, float)) for k, v in new["config"].items() if k not in ("letters", "kind")), f"{name}: unexpected settings"
    weights = 0
    for part in parts:
        assert set(new[part]) == set(old[part])
        for k, v in new[part].items():
            assert v.is_floating_point() and torch.equal(v, old[part][k]), f"{name}: {part}.{k} differs"
            weights += v.numel()
    assert len(data) < 4 * weights + 30000, f"{name}: {len(data)} bytes is more than its {weights} weights need"
    if "peek" in new["config"]:
        a, b = LiveNet(str(HERE / name)), LiveNet(state=new["state"], config=new["config"])
        assert a.dump() == b.dump(), f"{name}: the page would get other weights"
        x = np.random.default_rng(0).normal(size=(60, new["config"]["n_in"])).astype(np.float32)
        assert all((p is None and q is None) or np.array_equal(p, q) for p, q in ((a.push(f), b.push(f)) for f in x)), f"{name}: reads differently"
    return weights


def pinches():
    data = (HERE / "pinch_model.npz").read_bytes()
    with np.load(io.BytesIO(data), allow_pickle=False) as d:
        assert all(d[k].dtype.kind == "f" and d[k].size < 5000 for k in d.files), "pinch_model.npz: more than fitted numbers"
    return data


def words():
    data = (HERE / "lm_everyday.pkl").read_bytes()
    tables = pickle.loads(data)  # our own file, made on this Mac
    assert len(tables) == 4 and all(type(k) is str and type(v) is float and len(k.split()) <= 3 for t in tables for k, v in t.items())
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE.parent / "dist" / "couchtype-weights.tar.gz")
    a = ap.parse_args()
    files = {"WEIGHTS.txt": NOTICE.encode()}
    for name in NETS:
        files[name] = clean(name)
        print(f"{name}: {check(name, files[name]):,} weights, {(HERE / name).stat().st_size / 1e6:.1f} -> {len(files[name]) / 1e6:.1f} MB")
    files["pinch_model.npz"], files["lm_everyday.pkl"] = pinches(), words()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tar = io.BytesIO()
    with tarfile.open(fileobj=tar, mode="w") as t:  # no user name, no times: the same nets always give the same file
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o644
            t.addfile(info, io.BytesIO(data))
    data = gzip.compress(tar.getvalue(), mtime=0)
    a.out.write_bytes(data)
    (HERE / "weights.sha256").write_text(f"{hashlib.sha256(data).hexdigest()}  {a.out.name}\n")
    print(f"{a.out}: {len(data) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
