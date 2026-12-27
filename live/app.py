"""Live couch typing: the page sends camera frames, this process answers with text. Nothing leaves the machine.

  sh live/run.sh     then open http://localhost:8766 in Chrome
"""
import collections
import json


def dlog(*a):  # temporary: debugging the form's insert mode
    with open(Path(__file__).parent / 'form_debug.log', 'a') as f:
        print(time.strftime('%H:%M:%S'), *a, file=f)
import os
import struct
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from live_decoder import LiveDecoder
from rescore import ALONE, Rescorer
from follow import Long as LiveFeatures
from live_net import LiveNet
from two_way import TwoWay
from live_tracker import LiveTracker
import coach
import desk
import gestures
import lift
import game
import pad
import pinch
import mouse
import steer
from mouse import Mac, Mouse
from taps import Taps

PORT = int(os.environ.get("COUCH_PORT", 8766))
BASE = Path(os.environ.get("COUCH_MODEL", HERE / "model.pt"))
QUICK = Path(os.environ.get("COUCH_QUICK", HERE / "quick.pt"))  # optional: no look-ahead, shows a letter sooner, then model.pt corrects it
LETTERS = " abcdefghijklmnopqrstuvwxyz "  # class 0 is the CTC blank
RACE, RACES = ROOT / "race" / "web" / "dist", Path(os.environ.get("COUCH_RACES", ROOT / "data_race"))  # the timed test: its built page / its saved rounds, local like data/
DRAWN = {"/hands.css": (ROOT / "race" / "hands" / "hands.css", "text/css"),  # the drawn hands next to the sticky board
         "/hands.wasm": (ROOT / "race" / "target" / "wasm32-unknown-unknown" / "release" / "race_hands.wasm", "application/wasm")}
PRACTICE = Path(os.environ.get("COUCH_PRACTICE", ROOT / "data_live"))  # practice tracks stay local, like data/
MOVING = float(os.environ.get("COUCH_MOVING", 0.3))  # fastest fingertip, in feature units
QUIET_MS = 700  # letters are ignored once the hands have been still this long
WAIT = 3  # outputs (67 ms each) the main model gets to confirm a quick letter
LAND_STILL_MS, LAND_GIVE_UP_MS = 100, 2000  # form typing starts once the switch pinch is let go and the fingers rest this long / starts anyway
# after. Waiting for both hands to read open opened in 19 of 29 tries on 2026-12-22, this in all of them, typically after 0.6 s
SLID_MS = 200  # both middles closed this soon after both index fingers: one closing pinch read wrong first, not a delete
CLOSING = 4  # outputs of a closing delete pinch
PINCH_TAIL = 9  # outputs (67 ms each) of the closing switch pinch, cut from the end of the line: it read as a stray letter
TYPE_WAIT_MS = 8000  # a search box nobody types in gives up after this
END_MS = 2000  # a practice sentence ends after this much stillness
TIPS = [40 + 20 * h + k for h in (0, 1) for k in range(10)]  # velocity columns of the fingertips


def decode_frame(body, fmt, w, h):
    raw = np.frombuffer(body, np.uint8)
    if fmt == "NV12":
        return cv2.cvtColor(raw[:w * h * 3 // 2].reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV12)
    if fmt == "I420":
        return cv2.cvtColor(raw[:w * h * 3 // 2].reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_I420)
    if fmt in ("RGBA", "RGBX"):
        return cv2.cvtColor(raw.reshape(h, w, 4), cv2.COLOR_RGBA2BGR)
    if fmt in ("BGRA", "BGRX"):
        return cv2.cvtColor(raw.reshape(h, w, 4), cv2.COLOR_BGRA2BGR)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def joints(xy):
    """All 21 points of both hands in picture pixels, for the drawn hands. NaN is not JSON: then none."""
    return None if xy is None or not np.isfinite(xy).all() else np.asarray(xy, float).round(1).tolist()


def typed_share(logps, text):
    """Share of a known text that the hands got through: the prefix whose best CTC path fits the frames best."""
    path = [0] + [c for ch in text for c in (LETTERS.index(ch, 1), 0)]
    em = np.asarray(logps)[:, path]
    blank, cost = np.array(path) == 0, np.full(len(path), -np.inf)
    cost[:2] = em[0, :2]
    skip_ok = ~blank & (np.array(path) != np.r_[-1, -1, path[:-2]])  # a blank may be skipped between different letters
    for e in em[1:]:
        step, skip = np.r_[-np.inf, cost[:-1]], np.r_[-np.inf, -np.inf, cost[:-2]]
        cost = np.maximum(np.maximum(cost, step), np.where(skip_ok, skip, -np.inf)) + e
    ends = np.maximum(cost[1::2], cost[2::2])
    return (int(ends.argmax()) + 1) / len(text)


NAMES = json.loads((ROOT / "words" / "names.json").read_text()) if (ROOT / "words" / "names.json").exists() else {"words": [], "practise": [], "times": 0}


def held_out():
    """Sentences no net ever trains on (words/sentences_test.json): their clips give the honest letter error."""
    f = ROOT / "words" / "sentences_test.json"
    return set(json.loads(f.read_text())["sentences"]) if f.exists() else set()


def least_practised():
    """The practice sentences typed the fewest times so far, in the recorder (data/) or here: new ones always come first."""
    done = collections.Counter()
    for f in (ROOT / "data").glob("*/*.json"):
        clip = json.loads(f.read_text())
        if isinstance(clip, dict) and not clip.get("discarded"):
            done[clip.get("text")] += 1
    for f in PRACTICE.glob("*/[0-9]*.npz"):
        with np.load(f, allow_pickle=False) as d:
            done[str(d["text"])] += 1
    sentences = json.loads((ROOT / "words" / "sentences.json").read_text())["sentences"]
    names = [s for s in NAMES["practise"] if done[s] < NAMES["times"]]  # the person's own name first, until each is typed this often
    if names:
        low = min(done[s] for s in names)
        return [s for s in names if done[s] == low]
    fresh = [s for s in held_out() if not done[s]]  # never-trained sentences, for an honest score: one clip in three
    if fresh and sum(done.values()) % 3 == 2:
        return fresh
    fewest = min(done[s] for s in sentences)
    return [s for s in sentences if done[s] == fewest]


class Engine:
    def __init__(self, model=BASE):
        self.lock = threading.Lock()
        self.tracker, self.decoder = LiveTracker(models=("distill",)), LiveDecoder(vocab=NAMES["words"], alone=ALONE)
        self.net, self.model = LiveNet(str(model)), Path(model).name
        self.quick = LiveNet(str(QUICK)) if QUICK.exists() else None
        self.session, self.clips, self.training = None, [], ""
        self.two, self.fed = TwoWay(), [[[], 0]]  # reads a finished line again, both ways / [frames, outputs] the net got for this line, between resets
        self.rescorer, self.line = Rescorer(), []  # second opinion on finished lines / what the decoder got for this one
        self.tuned = None  # (net, quick, name) from the last tuning, waiting for the line being typed to end
        self.nav, self.nav_since = None, None  # Taps while navigating the web
        self.finish = False  # set by the page: close this line now instead of waiting for still hands
        self.gesture = None  # (name, frames) while one is being recorded
        self.take = None  # file of the last recorded gesture
        self.game = None  # the target game, while it is on
        self.desk = None  # typing into other Mac apps, while it is on
        self.race = None  # the timed test, while it is on: its restart pinch and the hand points of the last rounds
        self.coach, self.coach_says, self.relearn = None, "", False  # the coach page, while it is on
        self.aim, self.aim_take = None, None  # frames of the aim round being played / file of the last one saved
        self.pad = pad.Pad()  # hand movement to pointer movement
        self.left_pad = pad.Pad()  # the resting left hand: anchor for stick scrolling
        self.landing, self.chances = None, None  # features while waiting for the hands to settle in the form / last pinch reading
        self.mouse_paused = False  # the form's typing mode: the mouse stays made but the cushion types
        self.switch, self.stint = mouse.Switch(), collections.deque(maxlen=5400)  # the form's toggle / hand points since the last switch
        self.mouse, self.reader = None, pinch.Reader()  # the air mouse, while it is on
        self.features_time = None  # camera time of the newest frame
        self.lift, self.erased = lift.Lift(), 0  # hands off the surface do not type / letters deleted from text the page already had
        self.restart()

    def restart(self, tracker=True):
        """New camera session: forget where the hands were. tracker=False: same camera, so keep following the hands."""
        if self.mouse:
            self.mouse.reset()
        if tracker:
            self.tracker.reset()
        self.features = LiveFeatures()
        self.lift.reset()
        self.settle = None  # lift.Settle for the first seconds of a note
        self.kept = self.index_end = self.restore = None  # the text before the last index delete / when that pinch ended / to put back at this switch
        self.practice, self.moved, self.began, self.ready = None, None, None, False
        self.clear()

    def clear(self):
        self.forget()
        self.done = []

    def forget(self):
        """Start a new line: nothing typed yet. Freshly tuned nets come in here, never in the middle of a line."""
        if self.tuned:
            (self.net, self.quick, self.model), self.tuned = self.tuned, None
        self.net.reset()
        self.decoder.reset()
        if self.quick:
            self.quick.reset()
        self.text = self.maybe = ""
        self.line, self.fed = [], [[[], 0]]
        self.early, self.late, self.logps = [], [], []  # best class per output of the quick and of the main model

    def back_down(self):
        """Hands are back on the surface: find their centre anew. Air frames in it hid the first letters after a delete
        (2026-12-24: 'orange' typed twice read as nothing; first letter right 4 -> 8 of 11, experiments/sweep_20261224/centre.py)."""
        self.features = LiveFeatures()
        self.net.reset()
        if self.quick:
            self.quick.reset()
        self.fed.append([[], 0])
        self.late += [0] * (len(self.early) - len(self.late))  # the main model never answers for what it had not finished

    def guess(self):
        """Letters the quick model has seen and the main model has neither confirmed nor had time to answer for."""
        def starts(ids):
            return [(i, k) for i, k in enumerate(ids) if 0 < k < 28 and (i == 0 or ids[i - 1] != k)]
        first = max(len(self.late) - WAIT - 8, 0)
        sure, out = [(i + first, k) for i, k in starts(self.late[first:])], ""
        for i, k in starts(self.early[first:]):
            i += first
            if len(self.late) <= i + WAIT and not any(k == k2 and i - 1 <= i2 <= i + WAIT for i2, k2 in sure):
                out += LETTERS[k]
        return out

    RULER_OPEN = 0.9  # index-to-thumb gap, in palms, below which the left hand is not a ruler

    def ruler(self, xy):
        """Left hand as a ruler for up-down: -> (right hand's place, 0 at the left index fingertip .. 1 at the left thumb tip,
        y of that fingertip, y of that thumb tip) in picture pixels, or None. The left hand rests, so its ends are smoothed hard."""
        if xy is None or not np.isfinite(xy).all():
            self.ruler_ends = None
            return None
        ends = np.array([xy[0][8][1], xy[0][4][1]], float)
        prev = getattr(self, "ruler_ends", None)
        if prev is not None and self.mouse and self.mouse.left.sure[0] < 0.8:  # the left hand is closing to click: its fingers move, the ruler must not
            ends = prev
        self.ruler_ends = ends if prev is None else prev + 0.15 * (ends - prev)
        top, bottom = self.ruler_ends
        palm = np.hypot(*(xy[0][9] - xy[0][0]))  # wrist to middle knuckle: the hand's size in the picture
        if bottom - top < self.RULER_OPEN * palm:  # left hand not spread open (index up, thumb down): no ruler, up-down by strokes
            return None
        return float(np.clip((pad.spot(xy[1])[1] - top) / (bottom - top), 0, 1)), top, bottom

    def pad_box(self, xy, w, h):
        """Where the whole screen lies around the right hand in the picture, at slow-move gain, with the pointer at the hand:
        [hand x, hand y, pointer x, pointer y (screen fractions), screen width, screen height (picture fractions)], or None."""
        if xy is None or self.pad.size is None or not np.isfinite(xy[1]).all():
            return None
        sw, sh = self.mouse.out.size
        px, py = self.mouse.out.where()
        width = self.pad.size / pad.REACH / mouse.SPEED  # picture pixels of hand travel for one screen width
        x, y = pad.spot(xy[1])
        box = [x / w, y / h, px / sw, py / sh, width / w, width * sh / sw / h]
        ruler = self.ruler(xy) if mouse.RULER else None
        if ruler:
            box += [ruler[1] / h, ruler[2] / h]  # up-down comes from the left hand: draw its ends as top and bottom
        return [round(float(v), 4) for v in box]

    def step(self, img, t):
        with self.lock:
            t0 = time.perf_counter()
            self.features_time = t
            if self.game:
                xy, conf = self.tracker.step(img, t) or (None, None)
                h, w = img.shape[:2]
                self.game.step(gestures.seen(self.reader, xy, conf, self.pad), xy, conf, t)
                if self.game.stage == "learn" and not self.learning:
                    self.learning = True
                    self.game.save(game.FOLDER / self.gesture_session)
                    threading.Thread(target=self.next_round, args=(self.game,), daemon=True).start()
                return dict(hands=None if xy is None else (xy[:, [4, 8, 12, 16, 20]] / [w, h]).round(4).tolist(), game=self.game.view(),
                            ms=dict(track=1e3 * (time.perf_counter() - t0)))
            if self.race:  # the page (race/, in Rust) reads the letters itself: it only needs the hands
                xy, conf = self.tracker.step(img, t) or (None, None)
                chances = None if xy is None else list(self.reader(xy, conf))
                if chances:
                    chances[0] = gestures.pinky(xy[0], chances[0])
                self.race["pinch"].step(chances, t)
                lifted = xy is None or self.lift.step(xy, conf, t)
                if xy is not None:
                    self.race["frames"].append((t, np.asarray(xy, np.float32), np.asarray(conf, np.float32), img.shape[1], img.shape[0], lifted))
                    if not np.isfinite(xy).all():
                        xy = None  # NaN is not JSON; the page holds the last place
                return dict(race=dict(t=t, xy=None if xy is None else np.asarray(xy, float).round(3).tolist(), lifted=bool(lifted), pinch=self.race["pinch"].count),
                            ms=dict(track=1e3 * (time.perf_counter() - t0)))
            if self.coach:
                xy, conf = self.tracker.step(img, t) or (None, None)
                h, w = img.shape[:2]
                return dict(hands=None if xy is None else (xy[:, [4, 8, 12, 16, 20]] / [w, h]).round(4).tolist(), coach=self.coach.step(self.reader, xy, conf, t),
                            ms=dict(track=1e3 * (time.perf_counter() - t0)))
            if self.mouse and not self.mouse_paused:
                xy, conf = self.tracker.step(img, t) or (None, None)
                h, w = img.shape[:2]
                if self.gesture:
                    self.gesture[1].append((t, xy, conf))
                if self.aim is not None:  # an aim round is on: keep every frame with where the pointer was
                    self.aim.append((time.time() * 1e3, t, xy, conf, self.mouse.out.where()))
                ruler = self.ruler(xy)
                self.mouse.ruler = None if ruler is None else ruler[0]
                state = self.mouse.step(gestures.seen(self.reader, xy, conf, self.pad, self.left_pad), t)
                if self.mouse.did()[0] != self.last_did:  # what each action was read from, to find misread pinches
                    self.last_did = self.mouse.did()[0]
                    dlog("did", self.mouse.did()[1], "left", self.mouse.left.sure.round(2).tolist(), "right", self.mouse.right.sure.round(2).tolist())
                switch = self.toggled(xy, conf, t)
                if self.desk:
                    self.desk.tell(xy is not None, self.mouse.holding())
                return dict(desk=self.desk and self.desk.view(), joints=joints(xy), hands=None if xy is None else (xy[:, [4, 8, 12, 16, 20]] / [w, h]).round(4).tolist(), mouse=state, holding=self.mouse.holding(),
                            allowed=self.mouse.out.allowed(), pad=self.pad_box(xy, w, h), did=self.mouse.did(), switch=switch, stroke=self.mouse.stroke, ms=dict(track=1e3 * (time.perf_counter() - t0)))
            hands = self.tracker.step(img, t)
            t1 = time.perf_counter()
            switch = self.toggled(*(hands or (None, None)), t) if self.mouse else None
            if self.desk:
                self.desk.hands(hands is not None, t)
            if hands is None:
                if self.desk:
                    self.desk.tell(False)
                return dict(desk=self.desk and self.desk.view(), hands=None, switch=switch, ms=dict(track=1e3 * (t1 - t0)))
            xy, conf = hands
            if self.aim is not None:  # a sticky board round also types: keep these frames too (no pointer while typing)
                self.aim.append((time.time() * 1e3, t, xy, conf, (np.nan, np.nan)))
            if self.mouse and self.landing:
                if self.landed(t, xy):
                    self.landing = None  # reading starts on the next frame, centred on where the hands rest now
                    self.settle = lift.Settle()
                h, w = img.shape[:2]
                if self.desk:
                    self.desk.tell(True, self.seeing(), landing=self.landing is not None)
                return dict(joints=joints(xy), hands=(xy[:, [4, 8, 12, 16, 20]] / [w, h]).round(4).tolist(), landing=self.landing is not None, switch=switch, typing=True, desk=self.desk and self.desk.view(), ms=dict(track=1e3 * (t1 - t0)))
            event, cmds, heard = None, [], ""  # heard: letters the net gave on this frame, for the drawn hands
            self.dn = getattr(self, "dn", 0) + 1
            if self.mouse and self.dn % 15 == 0:
                dlog("typing frame ready", self.ready, "practice", self.practice is not None, "text", repr(self.text), "moved", self.moved)
            if self.practice is not None:  # raw landmarks per camera frame, for features not yet invented
                self.practice["raw"].append((t, np.asarray(xy, np.float32), np.asarray(conf, np.float32), img.shape[1], img.shape[0]))
            # In practice too: a clip ended with 17 s of air typing glued to its sentence. Lifted hands now end it like still ones
            was_away = self.lift.away()
            lifted = self.lift.step(xy, conf, t)
            if self.mouse and self.practice is None and self.switch.seen == t:
                first = not self.lift.pinched
                index = self.lift.finger == 1
                if self.lift.backspace(self.switch.sure, t):
                    if first and self.lift.finger == 1:
                        self.kept = list(self.line[:-CLOSING - 1]), list(self.done), [[list(x), n] for x, n in self.fed], self.erased
                    self.erase(first)
                if index and self.lift.finger != 1:
                    self.index_end = t
                elif self.lift.finger == 1:
                    self.index_end = None
                lifted = lifted or self.lift.pinched
            if was_away and not self.lift.away() and self.practice is None:
                self.back_down()
            if self.settle and self.mouse and self.practice is None:
                if self.lift.away() or self.done:  # a delete or a finished line: the note is under way
                    self.settle = None
                else:
                    away, arrived = self.settle.step(xy, t, max(sum(k > 0 and k != last for last, k in zip([0, *ids], ids)) for ids in (self.early, self.late)))
                    lifted = lifted or away
                    if arrived:
                        self.features, self.moved, self.began = LiveFeatures(), None, None
                        self.forget()
            for x in self.features.push(t, xy):
                self.ready = True
                if not lifted and np.abs(x[TIPS]).max() > MOVING:
                    self.began = self.began if self.began is not None else t
                    self.moved = t
                idle = lifted or self.moved is None or t - self.moved > QUIET_MS
                if self.practice is not None:
                    self.practice["x"].append(x)
                    self.practice["t"].append(t)
                early = self.quick.push(x) if self.quick else None
                if early is not None:
                    self.early.append(0 if idle else int(early.argmax()))
                logp = self.net.push(x)
                self.fed[-1][0].append(x)
                if logp is not None:
                    if self.practice is not None:
                        self.logps.append(logp)
                    top = 0 if idle else int(logp.argmax())
                    if 0 < top < len(LETTERS) and top != (self.late[-1] if self.late else 0):
                        heard += LETTERS[top]
                    self.late.append(top)
                    if idle:  # resting hands type nothing
                        logp = np.full(29, -12.0, np.float32)
                        logp[0] = 0
                    if self.nav is None or self.nav.mode == "type" or self.practice is not None:
                        self.line.append(logp)
                        self.fed[-1][1] += 1
                        self.text, self.maybe = self.decoder.push(logp)
                    else:
                        new = self.nav.push(logp)
                        cmds += new
                        if self.nav.mode == "type":
                            self.nav_since = t
                            self.decoder.reset()
                            self.line, self.fed = [], [[[], 0]]
            if self.moved is not None and (t - self.moved > END_MS or self.finish):
                event = self.still()
            self.finish = False
            if self.nav and self.nav.mode == "type" and self.practice is None:
                if event and event["read"]:
                    cmds.append("enter:" + event["read"])
                    self.nav.set("move")
                    self.done = []
                elif self.moved is None and self.nav_since is not None and t - self.nav_since > TYPE_WAIT_MS:
                    cmds.append("cancel")
                    self.nav.set("move")
            t2 = time.perf_counter()
            h, w = img.shape[:2]
            if self.desk and self.mouse_paused:
                self.desk.text("".join(d + " " for d in self.done) + self.text)
                self.desk.tell(True, self.seeing(), "".join(d + " " for d in self.done) + self.text + self.maybe, lifted=bool(lifted))
            return dict(desk=self.desk and self.desk.view(), joints=joints(xy), heard=heard, hands=(xy[:, [4, 8, 12, 16, 20]] / [w, h]).round(4).tolist(), conf=float(np.median(conf)),
                        ready=self.ready, text="".join(d + " " for d in self.done) + self.text, maybe=self.maybe, guess="" if self.nav and self.nav.mode != "type" else self.guess(), event=event,
                        cmds=cmds, switch=switch, lifted=lifted, erased=self.erased, nav=self.nav.mode if self.nav else None,
                        ms=dict(track=1e3 * (t1 - t0), read=1e3 * (t2 - t1)))

    def erase(self, first=False):
        """Backspace while typing: one letter off the end of what was typed, or off the text the page had before (erased counts those).
        first: the pinch just closed, so letters read while it was closing are junk and go with it."""
        if first and len(self.line) <= 200:
            self.decoder.reset()
            for logp in self.line[:-CLOSING - (self.lift.finger == 1)]:  # the index pair is held 60 ms longer, one output more
                self.decoder.push(logp)
        last = self.decoder.finish()
        last = (last if isinstance(last, str) else "".join(last)).strip()
        text = " ".join([*self.done, last]).strip()
        self.moved = self.began = None
        self.forget()
        self.done = [text[:-1].rstrip()] if len(text) > 1 else []
        self.erased += not text

    def still(self):
        """Hands stopped: close the line, and the practice sentence if there is one."""
        began, moved, self.moved, self.began = self.began, self.moved, None, None
        last = self.decoder.finish()
        last = (last if isinstance(last, str) else "".join(last)).strip()
        if last and (self.two.nets or " " in last):
            last = (self.rescorer(self.two(self.line, self.fed)) or last).strip()
        p, again = self.practice, False
        if p is None:
            if last:
                self.done.append(last)
        elif moved - began < 60 * len(p["text"]):  # a twitch, not a sentence
            p["x"], p["t"], p["raw"] = p["x"][-30:], p["t"][-30:], p["raw"][-30:]
        elif typed_share(self.logps, p["text"]) < (0.85 if " " in p["text"].strip() and len(p["text"]) > 12 else 0.7):  # paused midway: saving half a sentence would teach wrong letters
            p["x"], p["t"], p["raw"], again = [], [], [], True
        else:
            t = np.array(p["t"])
            keep = (t >= began - 300) & (t <= moved + 300)
            PRACTICE.joinpath(self.session).mkdir(parents=True, exist_ok=True)
            path = PRACTICE / self.session / f"{len(self.clips):04d}.npz"
            raw = [r for r in p["raw"] if began - 300 <= r[0] <= moved + 300]
            extra = dict(raw_t=np.array([r[0] for r in raw]), raw_xy=np.stack([r[1] for r in raw]), raw_conf=np.stack([r[2] for r in raw]),
                         raw_wh=np.array([r[3:] for r in raw])) if raw else {}
            np.savez_compressed(path, x=np.array(p["x"], np.float32)[keep], text=p["text"], read=last, **extra)
            self.clips.append(path)
            self.practice = None
            if len(self.clips) >= 6 and len(self.clips) % 3 == 0:
                self.learn()  # in the background, practice goes on
        self.forget()
        return dict(read=last, saved=p is not None and self.practice is None, again=again, clips=len(self.clips))

    def start_practice(self, text):
        with self.lock:
            self.session = self.session or time.strftime("%Y%m%d%H%M%S")
            self.practice, self.moved, self.began = dict(text=text, x=[], t=[], raw=[]), None, None
            self.clear()

    def start_gesture(self, name):
        with self.lock:
            self.gesture = (name, [])

    def end_gesture(self, keep):
        with self.lock:
            (name, frames), self.gesture = self.gesture or ("", []), None
        if not keep or len(frames) < 10:
            return dict(saw=None)
        if name.startswith("hold-"):
            part = pinch.share(name, frames, self.reader)
            saw, good = f"{100 * part:.0f}% right", part > 0.8
        else:
            saw = gestures.replay(frames, self.reader)
            good = gestures.right(name, saw)
        self.take = gestures.FOLDER / self.gesture_session / f"{time.time_ns() // 10 ** 6}.npz"
        gestures.save(self.take, name, frames, saw)
        return dict(saw=saw, right=good, take=self.take.stem)

    def gesture_video(self, take, kind, data):
        """The camera clip of the take that was just saved, next to its hand points."""
        if self.take and self.take.stem == take and kind in ("mp4", "webm"):
            self.take.with_suffix("." + kind).write_bytes(data)

    def aim_start(self):
        with self.lock:
            self.aim = []

    def aim_end(self, events, finished=True):
        """Save the round: per frame wall ms, camera ms, hand points, pointer; and the page's targets and clicks (wall ms)."""
        with self.lock:
            frames, self.aim = self.aim or [], None
        if not frames:
            return dict(take=None)
        what = events[0].get("what") if events and isinstance(events[0], dict) else None
        self.aim_take = gestures.FOLDER / ("board" if what == "board" else "aim") / time.strftime("%Y%m%d") / f"{time.time_ns() // 10 ** 6}.npz"
        self.aim_take.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.aim_take, wall=np.array([f[0] for f in frames]), t=np.array([f[1] for f in frames]),
                            xy=np.array([np.full((2, 21, 2), np.nan) if f[2] is None else f[2] for f in frames], np.float32),
                            conf=np.array([np.zeros((2, 21)) if f[2] is None else f[3] for f in frames], np.float32),
                            pointer=np.array([f[4] for f in frames], np.float32), screen=np.array(self.mouse.out.size if self.mouse else (0, 0)),
                            events=json.dumps(events), settings=json.dumps(dict(speed=mouse.SPEED, up=mouse.UP, ruler=mouse.RULER, feel=mouse.FEEL, tall=mouse.TALL, fixes=pad.FIXES, finished=finished)))
        return dict(take=self.aim_take.stem)

    def aim_video(self, take, kind, data):
        if self.aim_take and self.aim_take.stem == take and kind in ("mp4", "webm"):
            self.aim_take.with_suffix("." + kind).write_bytes(data)

    def use_game(self):
        self.use_mouse(False)
        with self.lock:
            self.game, self.learning = game.Game(), False

    def skip_target(self):
        with self.lock:
            if self.game:
                self.game.skip(self.features_time)

    def next_round(self, played):
        """Learn from the round just played, then let the player go on."""
        try:
            self.learn_pinches()
        finally:
            with self.lock:
                self.learning = False
                played.learned()

    def learn_pinches(self):
        """Train the pinch reader on every recorded take and switch to it."""
        n = pinch.train()
        with self.lock:
            self.reader = pinch.Reader()
        return dict(takes=n)

    def use_race(self):
        self.use_mouse(False)
        with self.lock:
            self.lift.reset()
            self.race = dict(pinch=mouse.Switch(), frames=collections.deque(maxlen=6000))
            return self.net.dump()

    def save_race(self, result):
        """Keep a finished round: hand points with the words asked for and read. Nothing trains on these by itself."""
        with self.lock:
            frames = [f for f in self.race["frames"] if result["start"] - 1000 <= f[0] <= result["end"] + 1000] if self.race else []
        if not frames:
            return dict(saved=False)
        path = RACES / time.strftime("%Y%m%d") / f"{time.time_ns() // 10 ** 6}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, raw_t=np.array([f[0] for f in frames]), raw_xy=np.stack([f[1] for f in frames]), raw_conf=np.stack([f[2] for f in frames]),
                            raw_wh=np.array([f[3:5] for f in frames]), lifted=np.array([f[5] for f in frames]), result=json.dumps(result), model=self.model)
        return dict(saved=True)

    def use_coach(self):
        self.use_mouse(False)
        with self.lock:
            self.coach, self.coach_says = coach.Coach(), ""

    def coach_do(self, what, q):
        """One request of the coach page. -> its view of the frozen seconds and what to tell the player"""
        with self.lock:
            c = self.coach
            if not c:
                return dict(says="The coach is off")
            if what in ("freeze", "go"):
                c.freeze(what == "freeze")
                self.coach_says = ""
            changed = False
            if what == "mark":
                r = c.mark(int(q["hand"]), int(q["finger"]), float(q["a"]), float(q["b"]), q.get("asked", ""))
                self.coach_says, changed = r["says"], r["used"] > 0
            elif what == "rest":
                r = c.rest(self.reader, float(q["a"]), float(q["b"]))
                self.coach_says, changed = r["says"], r["used"] > 0
            elif what == "teach":
                r = c.teach(self.reader, [int(q[k]) if q.get(k, "") != "" else None for k in ("l", "r")], float(q["a"]), float(q["b"]))
                self.coach_says, changed = r["says"], r["used"] > 0
            elif what == "undo":
                changed = c.undo()
                self.coach_says = "Last mark removed" if changed else "No mark to remove"
            if changed:
                self.coach_learn()
            busy = self.coach_busy
            return dict(frames=c.view(self.reader) if c.frozen else [], says=self.coach_says, busy=busy, marks=len(c.saved))

    coach_busy, last_did = False, 0

    def coach_learn(self):
        """Learn in the background; marks made meanwhile start another run."""
        if self.coach_busy:
            self.relearn = True
            return
        self.coach_busy = True
        threading.Thread(target=self._coach_learn, daemon=True).start()

    def _coach_learn(self):
        keep = pinch.MODEL.with_name("pinch_model.before-coach.npz")
        if pinch.MODEL.exists() and not keep.exists():
            keep.write_bytes(pinch.MODEL.read_bytes())
        while True:
            with self.lock:
                self.relearn, c = False, self.coach
                before = c.sure(self.reader) if c else None
            try:
                old, real = pinch.MODEL.read_bytes(), coach.pinches_read(self.reader)
                self.learn_pinches()
                now = coach.pinches_read(self.reader)
                said = f"Learned (real pinches in old recordings read right: {real:.0%} before, {now:.0%} now)"
                if now < real - 0.03:
                    pinch.MODEL.write_bytes(old)
                    with self.lock:
                        self.reader = pinch.Reader()
                    said = f"Not kept: real pinches would drop from {real:.0%} to {now:.0%} read right"
            except Exception as e:
                said = f"Learning failed: {type(e).__name__}: {e}"
            with self.lock:
                after = c.sure(self.reader) if c else None
                if before is not None and after is not None:
                    said += f". On your last mark it was {before:.0%} sure, now {after:.0%}"
                self.coach_says = said
                if not self.relearn:
                    self.coach_busy = False
                    return

    def undo_gesture(self):
        """Delete the take that was just recorded, once."""
        if not self.take:
            return dict(dropped=False)
        for kind in (".npz", ".mp4", ".webm"):
            self.take.with_suffix(kind).unlink(missing_ok=True)
        self.take = None
        return dict(dropped=True)

    def pause_mouse(self, typing, pinched=False, why=""):
        """The form switches between typing and mouse. -> what was typed since the last switch"""
        # The rescorer and the stint save take 300-430 ms: done after the lock, so the frame loop does not stall at the switch
        with self.lock:
            closing = self.mouse_paused and not typing
            line, done, fed = list(self.line), list(self.done), [[list(x), n] for x, n in self.fed]
            self.back = 0  # letters of the page's own text to put back
            if closing and pinched and self.restore:
                (line, done, fed, before), pinched = self.restore, False  # its closing letters are cut already
                self.back = self.erased - before
            frames, label = list(self.stint), "typing" if self.mouse_paused else "mouse"
            self.stint.clear()
            self.practice = None
            self.restart(tracker=False)  # fresh typing state, button let go; a tracker reset here read as "hands off" and bounced back to mouse
            self.mouse_paused = typing
            self.landing = dict(features=LiveFeatures(), began=None, still=None) if typing else None
            self.switch.disarm()
            if self.mouse:
                self.mouse.wait_open = not typing  # the pinch that ended typing must not act as Enter
        t0 = time.perf_counter()
        read = self.typed(pinched, line, done, fed) if closing else ""  # the frame loop is in the mouse branch now: it uses neither
        self.save_stint(frames, label, why, typed_ms=round(1e3 * (time.perf_counter() - t0)), line_len=len(line))
        return read

    def typed(self, pinched, line, done, fed=()):
        """Everything typed in this stint, the unfinished line too, without the letters the closing pinch made."""
        line = line[:-PINCH_TAIL] if pinched else line
        last = ""
        if any(int(np.argmax(p)) for p in line):
            line = self.two(line, fed)
            last = self.rescorer(line)
            if last is None:
                self.decoder.reset()
                for p in line:
                    self.decoder.push(p)
                last = self.decoder.finish()
        return " ".join([*done, last.strip()]).strip()

    def landed(self, t, xy):
        """Hands travelling to the cushion read as letters: nothing counts until the switch pinch is let go and the fingers rest."""
        k = self.landing
        k["began"] = t if k["began"] is None else k["began"]
        pinched = self.chances is not None and all(c is not None and c[1 + mouse.SWITCH_FINGER] > 0.5 for c in self.chances)
        for x in k["features"].push(t, xy):
            if pinched or np.abs(x[TIPS]).max() > MOVING:
                k["still"] = None
            elif k["still"] is None:
                k["still"] = t
        return k["still"] is not None and t - k["still"] >= LAND_STILL_MS or t - k["began"] > LAND_GIVE_UP_MS

    def seeing(self):
        """What each hand's pinch reads as while typing, in words"""
        return [("open", *mouse.FINGERS)[int(np.argmax(s))] for s in self.switch.sure]

    def toggled(self, xy, conf, t):
        """Watch for the form's switch pinch. -> [switches so far, the mode the last one was made in]"""
        self.chances = None if xy is None else list(self.reader(xy, conf))
        if self.chances:  # as in mouse mode, or the delete pinch while typing misses pinkies
            self.chances[0] = gestures.pinky(xy[0], self.chances[0])
        fired = self.switch.step(self.chances, t)
        if fired:
            self.switched_in = "typing" if self.mouse_paused else "mouse"
            # On the way to both middles the hands can read as both index fingers: "planet" lost its t, "kitchen" its en (2026-12-25)
            slid = self.index_end is None or self.switch.since - self.index_end <= SLID_MS
            self.restore = self.kept if self.mouse_paused and self.kept and slid else None
            if self.desk:
                self.desk.flip()
        self.stint.append((t, xy, conf, fired))
        return [self.switch.count, getattr(self, "switched_in", None)]

    def save_stint(self, frames, label, why="", **timing):
        """Keep the hand points between two switches: they show missed and false switches, and can train the pinch reader.
        saw = switch fire times; end = what ended the stint (pinch, or the page: enter, click, switch...)."""
        if len(frames) < 10:
            return
        path = gestures.FOLDER / "switch" / time.strftime("%Y%m%d") / f"{time.time_ns() // 10 ** 6}.npz"
        gestures.save(path, label, [f[:3] for f in frames], json.dumps([f[0] for f in frames if f[3]]), end=why or "page", end_t=frames[-1][0], **timing)

    def use_mouse(self, on, pretend=False, desktop=False):
        with self.lock:
            if self.desk:
                self.desk.close()
            self.desk = None
            if self.mouse:
                self.mouse.reset()  # never leave the button down
            self.game = self.coach = self.race = None
            self.stint.clear()
            self.switch.disarm()
            self.mouse = Mouse(gestures.Dry() if pretend else Mac()) if on else None
            self.mouse_paused = False
            if on and desktop:
                self.mouse.out = desk.NoEnter(self.mouse.out)
                self.desk = desk.Desk(self.pause_mouse)
            self.gesture, self.take, self.gesture_session = None, None, time.strftime("%Y%m%d%H%M%S")
            self.practice = None
            self.tracker.reset()
            self.clear()

    def navigate(self, mode):
        with self.lock:
            self.practice = None
            self.clear()
            self.nav = None if mode == "off" else self.nav or Taps()
            if self.nav:
                self.nav.set(mode)
                self.nav_since = self.features_time

    def undo(self):
        with self.lock:
            if self.clips:
                self.clips.pop().unlink(missing_ok=True)

    def learn(self):
        """Fine-tune on this sitting in another process, so reading carries on meanwhile."""
        if self.training.startswith("learning") or not self.clips:
            return
        self.training = f"learning from {len(self.clips)} sentences"
        test = held_out()
        keep = [c for c in self.clips if str(np.load(c)["text"]) not in test]
        if not keep:
            self.training = "only held-out test sentences this sitting: nothing to learn from"
            return
        threading.Thread(target=self._learn, args=(keep,), daemon=True).start()

    def _learn(self, clips):
        t0, jobs = time.time(), []
        for base in [BASE, QUICK] if self.quick else [BASE]:
            out = PRACTICE / self.session / base.name
            jobs.append((out, subprocess.Popen([sys.executable, str(HERE / "warm_up.py"), "--base", str(base), "--out", str(out), *map(str, clips)],
                                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))
        said = [run.communicate() for _, run in jobs]
        if any(run.returncode for _, run in jobs):
            print("\n".join(e[-2000:] for _, e in said), flush=True)
            self.training = "learning failed, see terminal"
            return
        print("".join(o for o, _ in said), end="", flush=True)
        kept = said[0][0].startswith("kept")  # tuning did not help on clips it had not seen: the main net stays as it was
        nets = [LiveNet(str(out)) for out, _ in jobs]
        with self.lock:
            self.tuned = nets[0], nets[1] if len(nets) > 1 else None, BASE.name if kept else f"tuned on {len(clips)}"
            # Swapping mid-sentence wiped the text; the user typed it again and both tries were saved as one sentence.
            if self.moved is None:
                self.forget()
        self.training = f"{'checked' if kept else 'learned'} {len(clips)} sentences in {time.time() - t0:.0f}s{', kept the main net as it was' if kept else ''}"


ENGINE = None
STARTED = time.time()


def status():
    return dict(model=ENGINE.model, training=ENGINE.training, clips=len(ENGINE.clips))


def read_frame(body, fmt, w, h, t):
    t0 = time.perf_counter()
    img = decode_frame(body, fmt, w, h)
    t1 = time.perf_counter()
    out = ENGINE.step(img, t)
    out["ms"]["open"] = 1e3 * (t1 - t0)
    return {**out, **status()}


def frames(ws):
    """Frames come over a WebSocket: Chrome needs 100 ms to POST a raw 1080p frame, and 9 ms to send it here.

    Each message: time (float64), width, height (uint32), pixel format (4 letters), 4 spare bytes, pixels.
    """
    try:
        for m in ws:
            t, w, h, fmt = struct.unpack_from("<dII4s", m)
            ws.send(json.dumps(read_frame(memoryview(m)[24:], fmt.decode(), w, h, t)))
    except ConnectionClosed:  # tab closed or reloaded: normal, not an error
        pass
    finally:  # camera off or page closed: never leave the button down
        with ENGINE.lock:
            if ENGINE.mouse:
                ENGINE.mouse.reset()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def reply(self, code, body=b"{}", ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            return self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/binds":
            return self.reply(200, json.dumps(dict(mouse.table(), old=any(f.stat().st_mtime > STARTED for f in HERE.glob('*.py')))).encode())
        if path == "/sentences":
            return self.reply(200, json.dumps(dict(sentences=least_practised())).encode())
        if path in DRAWN:
            f, kind = DRAWN[path]
            return self.reply(200, f.read_bytes(), kind) if f.is_file() else self.reply(404)
        if path == "/race":
            path = "/race/index.html"
        if path.startswith("/race/"):
            kinds = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".wasm": "application/wasm", ".css": "text/css"}
            f = RACE / Path(path).name  # the name alone: nothing outside the folder can be asked for
            if f.suffix in kinds and f.is_file():
                return self.reply(200, f.read_bytes(), kinds[f.suffix])
            if f.name == "index.html":
                return self.reply(503, b"The timed test is not built yet: run  make race", "text/plain; charset=utf-8")
        self.reply(404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.headers.get("X-Couch") != "1":  # blocks other websites from posting here
            return self.reply(403)
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/frame":
            out = read_frame(body, q["f"], int(q["w"]), int(q["h"]), float(q["t"]))
        elif url.path == "/restart":
            with ENGINE.lock:
                ENGINE.restart()
            out = {}
        elif url.path == "/clear":
            with ENGINE.lock:
                ENGINE.clear()
            out = {}
        elif url.path == "/practice":
            ENGINE.start_practice(q["text"])
            dlog("practice", q["text"][:40], "paused", ENGINE.mouse_paused, "mouse", ENGINE.mouse is not None)
            out = {}
        elif url.path == "/stop-practice":
            with ENGINE.lock:
                ENGINE.practice = None
                ENGINE.clear()
            out = {}
        elif url.path == "/dlog":
            dlog("page", q.get("m", ""))
            out = {}
        elif url.path == "/mouse-pause":
            read = ENGINE.pause_mouse(q.get("on") == "1", q.get("why") == "pinch", q.get("why") or "")
            dlog("mouse-pause", ENGINE.mouse_paused, "why", q.get("why", ""))
            out = dict(read=read, back=ENGINE.back)
        elif url.path == "/mouse":
            if q.get("desk") == "1" and not desk.HELPER.exists():
                return self.reply(503, b'{"error": "run  make mac  first"}')
            ENGINE.use_mouse(q.get("on") == "1", q.get("pretend") == "1", q.get("desk") == "1")
            out = {}
        elif url.path == "/gesture" and q.get("name") in gestures.NAMES:
            ENGINE.start_gesture(q["name"])
            out = {}
        elif url.path == "/gesture-end":
            out = ENGINE.end_gesture(q.get("keep") == "1")
        elif url.path == "/gesture-video":
            ENGINE.gesture_video(q.get("take"), q.get("kind"), body)
            out = {}
        elif url.path == "/calib-save":
            try:
                fit = mouse.fit_calib(json.loads(body))
                mouse.CALIB_FILE.write_text(json.dumps(fit, indent=1))
                mouse.CALIB = fit
                out = fit
            except ValueError as e:
                out = dict(error=str(e))
        elif url.path == "/calib-clear":
            mouse.CALIB_FILE.unlink(missing_ok=True)
            mouse.CALIB = None
            out = {}
        elif url.path == "/board-note":  # kept as it happens: a round given up halfway used to lose its words
            gestures.board_note(json.loads(body))
            out = {}
        elif url.path == "/aim-start":
            ENGINE.aim_start()
            out = {}
        elif url.path == "/aim-end":
            out = ENGINE.aim_end(json.loads(body or b"[]"), q.get("keep") == "1")
            if q.get("learn") == "1" and out["take"]:
                out["says"] = steer.learn()
        elif url.path == "/feel":  # the move trainer's switch between the feels of steering
            with ENGINE.lock:
                mouse.feel({"new": "whole", "whole": "old", "old": "new"}[mouse.FEEL])
                ENGINE.pad.last = ENGINE.left_pad.last = None  # another point on the hand: not a movement
            out = dict(feel=mouse.FEEL)
        elif url.path == "/fixes":  # the aim trainer's switch between the mouse with and without the fixes of 2026-12-24
            with ENGINE.lock:
                if q.get("flip") == "1":
                    pad.FIXES = not pad.FIXES
                    ENGINE.pad.last = ENGINE.left_pad.last = None
            out = dict(fixes=pad.FIXES)
        elif url.path == "/steer-clear":
            steer.clear()
            out = {}
        elif url.path == "/aim-video":
            ENGINE.aim_video(q.get("take"), q.get("kind"), body)
            out = {}
        elif url.path == "/game":
            ENGINE.use_game()
            out = {}
        elif url.path == "/race-on":  # -> the net's weights, for the page
            return self.reply(200, ENGINE.use_race(), "application/octet-stream")
        elif url.path == "/race-save":
            out = ENGINE.save_race(json.loads(body))
        elif url.path == "/coach":
            ENGINE.use_coach()
            out = {}
        elif url.path == "/coach-do" and q.get("what") in ("freeze", "go", "mark", "rest", "teach", "undo", "look"):
            out = ENGINE.coach_do(q["what"], q)
        elif url.path == "/skip-target":
            ENGINE.skip_target()
            out = {}
        elif url.path == "/learn-pinches":
            out = ENGINE.learn_pinches()
        elif url.path == "/gesture-undo":
            out = ENGINE.undo_gesture()
        elif url.path == "/nav" and q.get("mode") in ("off", "move", "type"):
            ENGINE.navigate(q["mode"])
            out = {}
        elif url.path == "/undo":
            ENGINE.undo()
            out = {}
        elif url.path == "/finish":
            ENGINE.finish = True
            out = {}
        elif url.path == "/learn":
            ENGINE.learn()
            out = {}
        else:
            return self.reply(404)
        out.update(status())
        self.reply(200, json.dumps(out).encode())

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    steer.load()
    ENGINE = Engine()
    origins = [f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}"]  # no other website may connect
    sockets = serve(frames, "127.0.0.1", PORT + 1, origins=origins, compression=None, max_size=2 ** 24)
    threading.Thread(target=sockets.serve_forever, daemon=True).start()
    print(f"Open http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
