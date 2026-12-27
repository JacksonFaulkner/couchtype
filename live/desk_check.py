"""Replays recorded hands through the whole app into the real TextEdit: camera points -> net -> decoder -> helper -> document.

  FILES: a saved round of the timed test (data_race/), or two stints in a row (data_gestures/switch/): mouse, then typing,
  whose own recorded pinches must start and end the typing. The pointer is a pretend one. TextEdit must be closed.
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import app
import desk
import gestures

files = [Path(f) for f in sys.argv[1:] if f != "--strip"]
stints = "switch" in files[0].parts
if subprocess.run(["pgrep", "-x", "TextEdit"], capture_output=True).returncode == 0:
    sys.exit("TextEdit is open: close it first")
frames = []
for f in files:
    with np.load(f, allow_pickle=False) as d:
        key = (lambda k: d["raw_" + k]) if "raw_t" in d else (lambda k: d[k])
        t, xy, conf = key("t"), key("xy"), key("conf")
        w, h = map(int, d["raw_wh"][0]) if "raw_wh" in d else (1920, 1080)
        asked = json.loads(str(d["result"])) if "result" in d else {}
        frames += [(float(a), b, c) for a, b, c in zip(t, xy, conf)]
E = app.Engine()
img, now = np.zeros((h, w, 3), np.uint8), {}
E.tracker.step = lambda img, t: None if not np.isfinite(now["xy"]).all() else (now["xy"], now["conf"])
E.tracker.reset = lambda: None
E.save_stint = lambda *a, **k: None  # a replay is not a new recording
E.use_mouse(True, pretend=True)
E.desk = desk.Desk(E.pause_mouse, args=("--only", "TextEdit"), sound=False, strip="--strip" in sys.argv)

doc = Path(tempfile.mkdtemp()) / "couchtype-replay.txt"
doc.write_text("")
subprocess.run(["open", "-a", "TextEdit", str(doc)], check=True)
time.sleep(2.5)
AREA = f'value of text area 1 of scroll area 1 of window "{doc.name}" of process "TextEdit"'
read = lambda: subprocess.run(["osascript", "-e", f'tell application "System Events" to get {AREA}'], capture_output=True, text=True, timeout=15).stdout.rstrip("\n")
try:
    if not stints:
        E.desk.flip()
        time.sleep(1)
    slow, log, was = [], [], None
    t0, s0 = time.time(), frames[0][0]
    for t, xy, conf in frames:
        time.sleep(max(0, (t - s0) / 1e3 - (time.time() - t0)))
        now.update(xy=xy, conf=conf)
        a = time.perf_counter()
        r = E.step(img, t)
        slow.append(1e3 * (time.perf_counter() - a))
        v = json.dumps(r["desk"])
        if v != was:
            log.append((round((t - s0) / 1e3, 1), v))
            was = v
    if not stints:
        E.desk.flip("page")
    time.sleep(2)
    print("states:", *log, sep="\n  ")
    if asked:
        print("asked:   ", asked["asked"], "\ngame read:", asked["read"])
    print("TextEdit:", repr(read()))
    print(f"frame time: median {np.median(slow):.0f} ms, worst {max(slow):.0f} ms")
finally:
    E.desk.close()
    subprocess.run(["pkill", "-x", "TextEdit"])
