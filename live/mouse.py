"""Air mouse. Every gesture is a finger touching the thumb of the same hand, hands on the cushion; apart does nothing.
The pinches come from pinch.py; this file turns them into pointer, clicks and keys.

Right hand alone:   index = move the pointer, middle = scroll
While the right index steers, a left pinch clicks where the pointer is:
    left middle = click (twice = double, hold and steer = drag), index = right click, ring = pointer to the middle of the screen, pinky = command-click
Right hand open, a left pinch held first is a leader; then the right finger picks:
    left middle (main):  index Escape,   middle Enter,     ring back (cmd-[),  pinky new tab (cmd-T)
    left index (arrows): index down,     middle up,        ring left,          pinky right          (holding repeats)
    left ring:           never a leader, it only centres; right index and middle steer and scroll as usual
    left pinky (editing): index copy,    middle paste,     ring undo,          pinky backspace      (holding repeats backspace)
Practice form: left middle + right middle switches both ways, mouse to typing and typing to mouse (Switch below); let go before
    the next switch. Both hands off the cushion 1 s also goes back to mouse.
Left ring pinched (right hand open): pointer to the middle of the screen, at once. Left pinky tapped alone (right hand open, no right pinch during it, let go within 1.5 s): pointer to the middle of the screen.
"""
import ctypes
import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np

import pad

START, STOP = 0.5, 0.3       # chance of any pinch that closes a hand / below which it is open again
SPEED = 1.25                 # screens per pad width for a slow hand
# A steep slow/fast curve (gain 0.35 -> 2.6 around 0.8 pad widths/s) won offline on 2026-12-20 but was far wilder live: reverted.
SETTLE_MS = 60               # a pinch must last this long before it acts
REFIRE_MS = 250              # the same key again this soon after the last one ended: the right pinch flickered open, not a new press
DELETE_AGAIN_MS = 90         # except backspace: quick taps are meant, and one letter too many costs little
DELETE_MS = 80               # both pinkies on their thumbs this long delete, also straight out of steering (2026-12-24: the right hand went
# from the index to the pinky without opening, the app went on steering for seconds, and the left pinky command-clicked)
CMD_CLICK_MS = 250           # so a left pinky while steering waits this long: the right pinky may be on its way
LATEST_MS = 165              # an unclear pinch acts after this with the best guess; a tap that ends earlier acts as it ends
KEEP, FLOOR = 0.5, 0.03      # how much of the proof for each finger carries over to the next frame / no single frame may rule a finger out
NEED = {"move": 0.0, "scroll": 0.0, "click": 3.0}  # lead over the next finger, in log-chances, to act before LATEST_MS; 2.0 for the rest
LOOKS_OPEN = 0.35            # frames with a higher chance of open say nothing about the finger
INDEX_WAIT = 90               # a closing hand looks like an index pinch first: index pinches wait this long, not SETTLE_MS
LAND_MS, EASE_MS = 100, 250   # the fingertip still travels while a pinch closes: no movement for the first part, then up to full speed over the second
FASTEST = 0.12               # pad widths per frame; more than this is the tracker jumping, not a hand
PUSH = 1.7                   # scrolling: a push toward the screen counts for more than a pull back, the arm reaches less far that way
STILL = 0.02                 # a hand that moved less than this (pad widths) since the pinch is not moving
REWIND_MS = 150             # a left click puts the pointer back where it was this long before the pinch was seen
# Opening the hand drags the index fingertip, and the pointer with it, about 90 px (2026-12-23, 188 strokes): letting go puts
# the pointer back where it last rested. On 108 recorded hits 39% were still on the target after letting go before, 76% with this.
FIXED_REWIND_MS, FIXED_HOLD_BELOW, FIXED_QUICK = 80, 0.7, 12.0  # with pad.FIXES, in place of REWIND_MS, HOLD_BELOW and the filter's 3.0
RING_LEAD = 2.0  # a left ring centres the steered pointer only with this lead over the next finger; less was a click read wrong
WAKE_MS = 100  # after a switch the mouse wakes once both middles have been off their thumbs this long
HOLD_BELOW = 0.8             # steering: a pinch less sure than this may be opening, so the pointer waits
PARK_MS, PARK_OVER_MS = 300, 100  # look this far back for a rest / a rest is slow over this long
PARK_SPEED, PARK_NEAR = 0.1, 0.02  # screen widths a second that count as resting / a rest this close to the stroke's start is the start, not the target
CHANGE_MS = 600              # until the pointer has moved, a pinch this young may still turn out to be another finger
AGAIN_MS = 450               # a new click this soon after the last is a double click
WAIT_MS, EVERY_MS = 450, 70  # a held arrow starts repeating after / repeats every
# Left pinky tapped alone, held this long: pointer to the middle. In 13 minutes of aim rounds one stray pinky lasted 120 ms or more (133);
# the player's own taps in the form lasted 163 to 230. The left middle was tried on 2026-12-22: too many stray lone taps, and not wanted.
RING, PINKY = 2, 3
HOME_FINGERS, HOME_TAP_MIN_MS, HOME_TAP_MS = (2, 3), 120, 1500  # ring since late 2026-12-22, asked for; the pinky too, alone it does nothing else
HOME_MS = 700                # both hands out of sight this long: the pointer goes to the middle of the screen
LOST_MS = 200                # hand gone this long: let go
# Up-down from the left hand as a ruler: its index fingertip is the top of the screen, its thumb tip the bottom; the right
# hand's height between them places the pointer. Left-right still moves by strokes. COUCH_RULER=0: up-down by strokes too.
# Off by default: in 7 aim rounds (2026-12-20) the relaxed left hand read as spread 64% of frames, so the ruler kept
# switching on and off between strokes and snapped the pointer up or down. COUCH_RULER=1 turns it on.
RULER = os.environ.get("COUCH_RULER", "0") == "1"
# Scrolling as an analog stick: where the middle pinch closes is the centre; holding the hand away from it scrolls,
# further = faster, back to the centre = stop. Tried live 2026-12-20: much harder to control than moving the page
# with the hand, so it is off unless COUCH_SCROLL=stick.
STICK = os.environ.get("COUCH_SCROLL") == "stick"
DEAD = 0.04                  # pad widths around the centre that do nothing, so a resting hand never creeps
FULL = 0.20                  # pad widths past the dead zone for full speed
FASTEST_SCROLL = 2500.0      # pixels a second at full stick
CURVE = 1.6                  # >1: fine control near the centre, speed further out
# The left hand rests while the right scrolls: measuring the right from it cancels a body shift. Smoothed hard, since
# its own jitter would otherwise leak in. COUCH_ANCHOR=0 measures the right hand alone.
ANCHOR = os.environ.get("COUCH_ANCHOR", "1") != "0"
ANCHOR_HZ = 0.7
FINGERS = ("index", "middle", "ring", "pinky")
ACTS = {(None, 0): "move", (None, 1): "scroll",
        (1, 0): "escape", (1, 1): "enter", (1, 2): "back", (1, 3): "new-tab",
        (0, 0): "down", (0, 1): "up", (0, 2): "left", (0, 3): "right",
        (2, 0): "move", (2, 1): "scroll",  # the ring only centres: as a leader it threw the player into other tabs (2026-12-22)
        (3, 0): "copy", (3, 1): "paste", (3, 2): "undo", (3, 3): "backspace"}  # (left leader, right finger)
CHORD_PRIOR = np.array([-1.5, 1.0, 0.0, 0.0])  # log-odds added to the left finger reading while steering: doubt the index, favour the middle
INDEX_LEAD, INDEX_HOLD_MS, INDEX_GIVE_UP_MS = 3.0, 200, 300  # right click needs this lead, held this long; undecided by the last, it clicks
CHORDS = ("right-click", "click", "home", "cmd-click")  # left finger pinched while the right index steers
LABELS = {"move": "move pointer", "scroll": "scroll", "click": "left click (hold + steer: drag)", "right-click": "right click", "cmd-click": "⌘-click (new tab)",
          "escape": "Escape", "enter": "Enter (practice form: typing on / off)", "back": "back (⌘[)", "new-tab": "new tab (⌘T)",
          "down": "↓", "up": "↑", "left": "←", "right": "→", "copy": "copy", "paste": "paste", "undo": "undo", "backspace": "backspace",
          "next-tab": "next tab", "prev-tab": "previous tab", "close-tab": "close tab", "switch-app": "switch app (⌘Tab)", "home": "pointer to middle of screen"}  # the page's table of binds reads these


def table():
    """Every bind for the page, straight from ACTS and CHORDS, so the table on screen is always the one in use."""
    return dict(fingers=FINGERS, labels=LABELS, chords=list(CHORDS), acts=[[l, r, a] for (l, r), a in ACTS.items()],
                taps=[[f, "home"] for f in HOME_FINGERS], gone=f"both hands out of sight {HOME_MS / 1e3:.1f} s: pointer to middle; practice form typing: 1 s back to mouse")


REPEATS = ("down", "up", "left", "right", "backspace")  # held, these repeat like a held key


# Up-down strokes are hard for the hand: within VERTICAL degrees of straight up the pointer goes UP times as far, falling off
# steeply to DIAGONAL at 45 degrees and to 1 flat. Down gets DOWN_SHARE of the up boost. Asked for live 2026-12-20.
UP, DIAGONAL, VERTICAL, DOWN_SHARE = 2.2, 1.12, 10.0, 0.7


def boost(step):
    """Direction gain: 0 degrees = straight up or down, 90 = sideways."""
    dx, dy = step
    if not dx and not dy:
        return 1.0
    a = np.degrees(np.arctan2(abs(dx), abs(dy)))
    steep = 1.0 if a <= VERTICAL else np.exp(-((a - VERTICAL) / 9.0) ** 2)  # flat to 10 degrees, nearly gone by 30
    gain = 1 + (DIAGONAL - 1) * np.clip((75 - a) / 30, 0, 1) + (UP - DIAGONAL) * steep
    return 1 + (gain - 1) * (DOWN_SHARE if dy > 0 else 1.0)  # picture y grows downward


# Calibration from a drawn cross (the page's "calibrate"): the hand's own up and sideways axes, and a gain per direction so
# a comfortable stroke each way goes as far as a sideways one. When present it replaces the fixed up-down boost.
CALIB_FILE = Path(__file__).with_name("calib.json")


def load_calib():
    try:
        return json.loads(CALIB_FILE.read_text())
    except (OSError, ValueError):
        return None


CALIB = load_calib()
MAX_TILT, MAX_UNEVEN = 25.0, 3.0  # degrees a calibrated axis may lean / longest over shortest typical stroke


def fit_calib(strokes):
    """strokes: [(direction, dx, dy)] in pad widths, picture y down, direction up/down/left/right -> calibration dict."""
    by = {d: np.array([(x, y) for k, x, y in strokes if k == d]) for d in ("up", "down", "left", "right")}
    if any(len(v) < 2 for v in by.values()):
        raise ValueError("need at least 2 strokes each way")
    mean = {d: v.mean(0) for d, v in by.items()}
    size = {d: float(np.median(np.hypot(*v.T))) for d, v in by.items()}
    side = mean["right"] - mean["left"]
    up = mean["up"] - mean["down"]
    side, up = side / np.hypot(*side), up / np.hypot(*up)
    ref = (size["left"] + size["right"]) / 2
    gain = {d: float(np.clip(ref / size[d], 0.5, 3.5)) for d in size}
    angle = lambda v: float(np.degrees(np.arctan2(v[0], -v[1])))  # 0 = straight up in the picture, + = leaning right
    # On 2026-12-22 a fit with "up" 45 degrees off and down 3.5 times as fast was saved: a push straight up went mostly left.
    if abs(angle(up)) > MAX_TILT or abs(angle(side) - 90) > MAX_TILT:
        raise ValueError("your strokes leaned too far to trust. Do it again, straight and slow")
    if max(size.values()) > MAX_UNEVEN * min(size.values()):
        raise ValueError(f"your {min(size, key=size.get)} strokes were far shorter than the others. Do it again, same reach each way")
    return dict(side=side.tolist(), up=up.tolist(), gain=gain, size=size, tilt=dict(up=angle(up), side=angle(side) - 90),
                count={d: len(v) for d, v in by.items()})


def calibrate(step):
    """Pad step -> the same step in the hand's own axes, each direction scaled by its gain, screen y down."""
    B = np.column_stack([CALIB["side"], CALIB["up"]])
    a, b = np.linalg.solve(B, step)  # a: along the hand's sideways, b: along its up
    g = CALIB["gain"]
    return np.array([a * (g["right"] if a > 0 else g["left"]), -b * (g["up"] if b > 0 else g["down"])])


STEER = None  # 2x2, how the player's own push maps to the screen: learned from the move trainer (steer.py), None: as it is
BOOST_FROM = 0.004  # pad widths per frame: slower than this (jitter, fine aim) gets no direction boost, full by twice it


# The feel of steering, three versions to compare in the move trainer (key n there; the app starts with "new").
# new, 2026-12-23, from 183 recorded slides: the up-down boost switched on in the middle of a stroke and threw "up" past the dot, so up-down
# is a steady TALL times faster instead (1.15, gentle: "up" overshot 4 of 11 times in the latest sprints); the gain follows the speed over the last 0.12 s, not one frame's; the camera's uneven clock is
# ignored, the hand's steps do not follow it; the pointer waits longer for the hand to land, then follows much smaller movements.
FRAME_MS = 1000 / 30         # every built-in camera format tops out at 30 a second
TALL = 1.15                  # up-down goes this much further than sideways
SLOW, QUICK, HALF_WAY = 0.95, 0.95, 0.5  # gain of a slow hand / added for a fast one / pad widths a second where half of it is added
# Once the pointer may move, the hand is already at speed and the pointer leapt off ("way too fast" live, 2026-12-23; the old feel leaps
# the same in replay, EASE_MS is over by then). Counted from its first movement: 41 -> 19 px in the first 4 frames, slides end 8% shorter.
RAMP_FROM, RAMP_MS = 0.3, 250  # share of the speed when the pointer starts to move / full speed after this long
FEELS = {"old": dict(LAND_MS=100, EASE_MS=250, STILL=0.02, STILL_HZ=1.2, FEEL="old"),
         "new": dict(LAND_MS=200, EASE_MS=1, STILL=0.0075, STILL_HZ=2.0, FEEL="new")}
FEELS["whole"] = dict(FEELS["new"], FEEL="whole")  # as new, but the whole hand steers, not only the index finger and the knuckles


def feel(name):
    globals().update(FEELS[name])
    pad.WHOLE = name == "whole"
    pad.REACH = 0.72 if pad.WHOLE else 0.75  # the same pointer speed for both


def drive(step, heading=None):
    """One frame of movement on the pad -> pointer movement, both in widths. A fast hand goes further.
    heading: the stroke's smoothed direction, so one jittery frame cannot pick up the up-down boost."""
    if STEER is not None:
        step, heading = STEER @ step, None if heading is None else STEER @ heading
    if CALIB:
        step = calibrate(step)
        return step * SPEED * (1 + min(12 * np.hypot(*step), 1.5))
    heading = step if heading is None else heading
    if FEEL != "old":
        v = np.hypot(*heading) * 1000 / FRAME_MS  # pad widths a second
        return step * np.array([1, TALL]) * SPEED * (SLOW + QUICK * v ** 2 / (v ** 2 + HALF_WAY ** 2))
    fade = np.clip(np.hypot(*heading) / BOOST_FROM - 1, 0, 1)
    return step * SPEED * (1 + min(12 * np.hypot(*step), 1.5)) * (1 + (boost(heading) - 1) * fade)


class Smooth:
    """One Euro filter: steady when slow, quick when fast."""
    def __init__(self, still=None, quick=None):
        quick = (FIXED_QUICK if pad.FIXES else 3.0) if quick is None else quick
        self.still, self.quick, self.x, self.v, self.t = STILL_HZ if still is None else still, quick, None, 0.0, None

    def __call__(self, x, t):
        if self.x is None or t - self.t > LOST_MS:
            self.x, self.v, self.t = x, np.zeros(2), t
            return x
        dt = max(round((t - self.t) / FRAME_MS), 1) * FRAME_MS / 1e3 if FEEL != "old" else max((t - self.t) / 1e3, 1e-3)
        a = lambda hz: 1 / (1 + 1 / (2 * math.pi * hz * dt))
        self.v = self.v + a(1.0) * ((x - self.x) / dt - self.v)
        self.x = self.x + a(self.still + self.quick * np.hypot(*self.v)) * (x - self.x)
        self.t = t
        return self.x


class Slide:
    """One pinch sliding over the pad: places in, pointer movement out (both in widths)."""
    def __init__(self, t):
        self.t, self.start, self.last, self.smooth, self.heading = t, None, None, Smooth(), np.zeros(2)

    def step(self, place, t):
        if self.last is None or t - self.t < LAND_MS:
            self.smooth = Smooth()
            self.start = self.last = self.smooth(place, t)
            return np.zeros(2)
        now = self.smooth(place, t)
        move, self.last = now - self.last, now
        move = move * min(1, FASTEST / max(np.hypot(*move), 1e-9)) * min((t - self.t - LAND_MS) / EASE_MS, 1)
        self.heading = 0.75 * self.heading + 0.25 * move  # about 4 frames: the way the hand is going, not this frame's wobble
        return drive(move, self.heading)

    def travel(self):
        return np.hypot(*(self.last - self.start))


class Pinch:
    """Which finger of one hand touches its thumb (0 index .. 3 pinky, None: open), and how sure that is."""
    def __init__(self):
        self.finger, self.began, self.seen, self.sure = None, 0.0, -1e9, np.eye(5)[0]
        self.proof, self.locked, self.ended = np.zeros(4), False, None

    def step(self, chance, t):
        self.ended = None  # the finger of a pinch that ended on this very frame
        if chance is None:
            if t - self.seen > LOST_MS:
                self.finger, self.sure, self.locked = None, np.eye(5)[0], False
            return
        self.seen, self.sure = t, 0.35 * self.sure + 0.65 * chance
        pinching = 1 - self.sure[0]
        if self.finger is None:
            if pinching > START:
                self.finger, self.began, self.proof, self.locked = 0, t, np.zeros(4), False
        elif pinching < STOP:
            self.ended, self.finger, self.locked = self.finger, None, False
        if self.finger is not None and chance[0] < LOOKS_OPEN:  # a frame that looks open says little about the finger
            self.proof = KEEP * self.proof + np.log(np.asarray(chance[1:]) + FLOOR)  # later frames count more: a closing hand looks like an index pinch first
            if not self.locked:
                self.finger = int(self.proof.argmax())

    def settled(self, t):
        return self.finger is not None and t - self.began >= SETTLE_MS


feel("new")

ARM_MS = 100
SWITCH_FINGER, SWITCH_MS = 1, 165  # middle on both hands, held this long. Typing alone: 0 such holds of even 100 ms in 36 minutes; at 300 the
# player's own attempts of 67-199 ms were missed (2026-12-22)


class Switch:
    """The practice form's toggle between typing and mouse: both middle fingers on their thumbs. Fires once per hold, and only
    after both hands were seen open since the last switch, so the pinch that turned typing on cannot turn it off again."""
    def __init__(self):
        self.count = 0
        self.disarm()

    def disarm(self):
        self.armed, self.since, self.seen, self.sure = False, None, -1e9, [np.eye(5)[0]] * 2
        self.low = None

    def step(self, chances, t):
        """chances: from pinch.Reader for the left and right hand, or None -> True on the frame it fires"""
        if chances is None or any(c is None for c in chances):
            if t - self.seen > LOST_MS:
                self.since = None
            return False
        if t - self.seen > LOST_MS:
            self.sure = [np.asarray(c, float) for c in chances]
        self.seen = t
        self.sure = [0.35 * s + 0.65 * np.asarray(c, float) for s, c in zip(self.sure, chances)]
        if all(1 - s[0] < STOP for s in self.sure):
            self.armed = True
        # 2026-12-24: a resting hand often reads as an index pinch, so "both open" never came and holds were refused.
        # Arm once both middles have been off their thumbs ARM_MS (replay: 4 of 64 refused holds fire, no bounce fires).
        low = max(s[1 + SWITCH_FINGER] for s in self.sure) < STOP
        self.low = (self.low or t) if low else None
        if pad.FIXES and self.low is not None and t - self.low >= ARM_MS:
            self.armed = True
        if min(s[1 + SWITCH_FINGER] for s in self.sure) <= START:
            self.since = None
            return False
        self.since = t if self.since is None else self.since
        if not self.armed or t - self.since < SWITCH_MS:
            return False
        self.armed = False
        self.count += 1
        return True


class Mouse:
    def __init__(self, out):
        self.out, self.down = out, False
        self.reset()

    def reset(self):
        if self.down:
            self.out.button(False, self.pos, self.clicks)
        self.left, self.right = Pinch(), Pinch()
        self.act, self.down, self.moved = None, False, False
        self.clicks, self.click_t = 0, -1e9
        self.anchor_at, self.anchor_t, self.stick = None, None, None
        self.ruler, self.ruler_smooth = None, Smooth()  # ruler: set by the app each frame, 0 top .. 1 bottom, or None
        self.trail, self.frozen, self.ruling = [], False, False
        self.places = []  # every frame of this stroke: (t, pointer place), to find where it last rested
        self.gone, self.home = 0.0, False
        self.off = [None, None]  # since when each middle is off its thumb, while wait_open
        self.wait_open = False  # set after a switch: ignore both hands until they have let go
        self.pinkies = None  # since when both pinkies are on their thumbs
        self.deleter = None  # .began of the last left pinky that deleted: until it lets go it does nothing else
        self.leader_used = None  # .began of the last left pinch that led a right-hand action
        self.homed = None  # .began of the last left pinch that centred the pointer: steering goes on under it
        self.chorded = None  # .began of the last left pinch that did its click: once is enough
        self.clicked = None  # .began of the last left pinch made while steering: it clicks, it never leads
        self.stroke = getattr(self, "stroke", [0, 0.0, 0.0, 0.0])  # strokes so far, last one's dx, dy (pad widths), ms  # last time hands were seen / pointer already sent to the middle  # recent pointer places, to undo the drift of a closing left hand
        self.chord = None  # the left-hand click while the right index steers
        self.fired = getattr(self, "fired", [0, None])  # how many actions so far and the last one, for the binds drill

    def steady(self, anchor, t):
        """Heavily smoothed place of the resting left hand, or None."""
        if not ANCHOR or anchor is None:
            self.anchor_at = None
            return None
        anchor = np.asarray(anchor, float)
        if self.anchor_at is None or t - self.anchor_t > LOST_MS:
            self.anchor_at = anchor
        else:
            dt = (t - self.anchor_t) / 1e3
            self.anchor_at = self.anchor_at + (1 - math.exp(-2 * math.pi * ANCHOR_HZ * dt)) * (anchor - self.anchor_at)
        self.anchor_t = t
        return self.anchor_at

    def end(self, t):
        if self.act == "move" and self.slide is not None and self.slide.last is not None:  # one steering stroke, raw, for calibration
            self.stroke = [self.stroke[0] + 1, *map(float, self.slide.last - self.slide.start), t - self.slide.t]
        if self.down:
            self.out.button(False, self.pos, self.clicks)
            self.click_t = t if np.hypot(*(self.pos - self.press)) < 8 else -1e9
        if self.act not in (None, "move", "scroll"):
            self.last_key = (self.act, t)
        self.act, self.down, self.chord = None, False, None

    def park(self, t):
        """Steering was let go of: the pointer goes back to where it last rested, undoing the pull of the opening fingers."""
        if self.act != "move" or self.down or self.chord or self.frozen or not self.moved:
            return
        width = self.out.size[0]
        for i in range(len(self.places) - 1, 0, -1):
            when, place = self.places[i]
            if when < t - PARK_MS:
                return
            old = next((p for p in reversed(self.places[:i]) if p[0] <= when - PARK_OVER_MS), None)
            if old is None:
                return
            if np.hypot(*(place - old[1])) / width < PARK_SPEED * (when - old[0]) / 1e3:
                if np.hypot(*(place - self.places[0][1])) > PARK_NEAR * width:
                    self.pos = place.copy()
                    getattr(self.out, "glide", self.out.move)(self.pos, False)
                return

    def best(self):
        """-> action of the likeliest right finger among those that do something with this leader, its lead over the next one"""
        if self.left.finger is not None and self.left.began == self.clicked:  # the right index flickered open during a click: steer on, no Escape
            return ("move" if int(self.right.proof.argmax()) == 0 else "nothing"), 0.0
        acts = {f: a for (l, f), a in ACTS.items() if l == self.left.finger}
        if self.left.finger is not None and self.left.began == self.deleter:  # a right pinky misread in the middle of deleting pasted and copied
            return ("backspace" if int(self.right.proof.argmax()) == PINKY else "nothing"), 0.0
        if not acts:
            return "nothing", 0.0
        order = sorted(acts, key=lambda f: -self.right.proof[f])
        lead = self.right.proof[order[0]] - max(self.right.proof[f] for f in range(4) if f != order[0])
        return (acts[order[0]], lead) if lead >= 0 else ("nothing", 0.0)  # a finger without a bind does nothing; it used to steer

    def begin(self, t, act):
        self.act = act
        if self.left.finger is not None:
            self.leader_used = self.left.began  # this left pinch led an action: letting go of it is not a tap
        self.right.locked = True
        if act != "move" or self.left.finger is None:  # else steering resumed during a click: that left pinch may still have to click
            self.left.locked = True
        self.moved, self.next, self.slide, self.stick = False, t + WAIT_MS, None, None
        self.pos = np.array(self.out.where(), float)
        self.trail, self.places = [], [(t, self.pos.copy())]  # places from an earlier stroke would throw the next click there
        last, ended = getattr(self, "last_key", (None, -1e9))
        if act == "backspace":
            self.deleter = self.left.began
        if self.act not in ("move", "scroll") and not (self.act == last and t - ended < (DELETE_AGAIN_MS if act == "backspace" else REFIRE_MS)):
            self.fired = [self.fired[0] + 1, self.act]
            self.out.key(self.act)

    def chords(self, t):
        """While the right index steers: a left pinch clicks. Its finger is read like a right one: settled and clear, or late."""
        L = self.left
        if self.chord is not None:
            if L.finger is None:  # let go
                if self.down:
                    self.out.button(False, self.pos, self.clicks)
                    self.click_t = t if np.hypot(*(self.pos - self.press)) < 8 else -1e9
                self.chord, self.down = None, False
            return
        if L.began == self.chorded:  # it did, and the right index flickered since
            return
        ended = L.ended is not None and t - L.began >= SETTLE_MS  # a tap over before it was clear
        if L.finger is None and not ended or L.locked:
            return
        proof = L.proof + CHORD_PRIOR  # the left index fired far too often when the middle was meant (live, 2026-12-20)
        lead = np.sort(proof)[-1] - np.sort(proof)[-2]
        finger, age = int(proof.argmax()), t - L.began
        if finger == 0:  # right click: only for a clear, held index pinch
            if ended:
                finger = 1  # a quick tap is a click
            elif not (lead >= INDEX_LEAD and age >= INDEX_HOLD_MS):
                if age < INDEX_GIVE_UP_MS:
                    return
                finger = 1  # still not clearly index: it was a click
        elif not ended and not (L.settled(t) and (lead >= 2.0 or age >= LATEST_MS)):
            return
        if finger == PINKY and not ended and (age < CMD_CLICK_MS or int(self.right.sure.argmax()) != 1):
            return
        if finger == PINKY and int(self.right.sure.argmax()) != 1:  # let go again, the right hand no longer steering
            return
        if pad.FIXES and finger == RING and lead < RING_LEAD:
            finger = 1
        L.locked, self.chord, self.chorded = True, CHORDS[finger], L.began
        self.fired = [self.fired[0] + 1, self.chord]
        if self.chord == "home":  # steering goes on from the middle
            self.homed = L.began
            self.pos, self.trail = np.array(self.out.size) / 2, []
            self.places = [(t, self.pos.copy())]
            self.out.move(self.pos, False)
        elif self.chord == "click":
            self.clicks = self.clicks + 1 if t - self.click_t < AGAIN_MS else 1
            self.down, self.press = True, self.pos.copy()
            self.out.button(True, self.pos, self.clicks)
        else:
            self.out.tap(self.chord, self.pos)
        if ended:
            self.chords(t)  # already let go

    def step(self, hands, t):
        """hands: None, or for the left and right hand (chances from pinch.Reader or None, place [x, y] on the pad, right hand only). -> state for the page"""
        (left, anchor), (right, place) = hands or ((None, None), (None, None))
        if self.wait_open:
            if not self.woken(left, right, t):
                self.gone = t
                return "let go"
            self.wait_open, self.off = False, [None, None]
        if hands is None and t - self.gone > HOME_MS and not self.home:  # both hands dropped out of sight: pointer to the middle
            self.end(t)
            self.home = True
            self.out.move(np.array(self.out.size) / 2, False)
        if hands is not None:
            self.gone, self.home = t, False
        self.anchor = self.steady(anchor, t)
        self.left.step(left, t)
        if (self.left.ended in HOME_FINGERS and self.act is None and self.leader_used != self.left.began
                and HOME_TAP_MIN_MS <= t - self.left.began <= HOME_TAP_MS):  # a lone left ring or pinky tap: pointer home
            self.fired = [self.fired[0] + 1, "home"]
            self.out.move(np.array(self.out.size) / 2, False)
        L = self.left
        if left is not None and self.act is None and L.finger == RING and L.settled(t) and L.began not in (self.homed, self.leader_used):
            rest = max(L.proof[f] for f in range(4) if f != RING)
            if L.proof[RING] - rest >= 2.0 or t - L.began >= LATEST_MS:  # clearly the ring: centre now, not when it lets go
                self.homed = self.chorded = self.leader_used = L.began
                self.fired = [self.fired[0] + 1, "home"]
                self.out.move(np.array(self.out.size) / 2, False)
        self.right.step(right, t)
        both = left is not None and right is not None and min(self.left.sure[1 + PINKY], self.right.sure[1 + PINKY]) > START
        self.pinkies = (t if self.pinkies is None else self.pinkies) if both else None
        if both and t - self.pinkies >= DELETE_MS and self.act != "backspace" and not self.down and None not in (self.left.finger, self.right.finger):
            self.end(t)
            self.place = place
            self.begin(t, "backspace")
        if self.act and self.right.finger is None:
            self.park(t)
            self.end(t)
        elif self.right.ended is not None and t - self.right.began >= SETTLE_MS:  # a tap that was over before it was clear
            act, lead = self.best()
            if act not in ("move", "scroll", "nothing"):
                self.place = place if right is not None else None
                self.begin(t, act)
                self.end(t)
        if right is not None:
            self.place = place
            waiting = self.left.finger is not None and not self.left.settled(t)
            if self.act is None and self.right.settled(t) and not waiting:
                act, lead = self.best()
                wait = INDEX_WAIT if self.right.finger == 0 and act != "move" else SETTLE_MS
                if act != "nothing" and (lead >= NEED.get(act, 2.0) and t - self.right.began >= wait or t - self.right.began >= LATEST_MS):
                    self.begin(t, act)
            elif self.act:
                self.hold(t)
                if self.act == "move":
                    self.places.append((t, self.pos.copy()))
                if (self.act in ("move", "scroll") and not self.moved and self.left.finger in (None, RING) and self.right.finger is not None
                        and t - self.right.began < CHANGE_MS and int(self.right.proof.argmax()) != (0 if self.act == "move" else 1)):
                    self.act, self.slide, self.right.locked = None, None, False  # a closing hand looks like the index first: it was another finger
        if self.act == "move" and self.chord:
            return "drag" if self.down and np.hypot(*(self.pos - self.press)) >= 8 else self.chord
        if self.act:
            return self.act
        if self.left.finger is not None:
            return "leader-" + FINGERS[self.left.finger]
        return "rest" if hands is None else "ready"

    def woken(self, left, right, t):
        """After a switch: has the pinch that made it been let go?"""
        if not pad.FIXES:
            return left is not None and right is not None and max(1 - left[0], 1 - right[0]) < STOP
        for h, chance in enumerate((left, right)):
            if chance is not None:
                self.off[h] = (t if self.off[h] is None else self.off[h]) if chance[1 + SWITCH_FINGER] < STOP else None
        return left is not None and 1 - left[0] < START and all(o is not None and t - o >= WAKE_MS for o in self.off)

    def did(self):
        """For the page: [how many actions so far, the last one]; the binds drill compares it with what it asked for."""
        return list(self.fired)

    def holding(self):
        """What each hand does, for the page."""
        return ["open" if p.finger is None else FINGERS[p.finger] for p in (self.left, self.right)]

    def hold(self, t):
        if self.act in REPEATS and t >= self.next:
            self.next = t + EVERY_MS
            self.out.key(self.act, again=True)
        if self.act == "move":
            if self.left.finger is not None:
                self.leader_used = self.clicked = self.left.began  # a click: letting go of it after the right hand is not a tap for the middle
            self.chords(t)
        if self.act not in ("move", "scroll"):
            return
        if self.place is None:
            self.slide = None
            return
        if self.act == "scroll" and STICK:
            return self.scroll_stick(t)
        if self.slide is None:  # a stroke starts: it uses the ruler only if the left hand is spread open now, and keeps that choice
            self.slide, self.ruling = Slide(t), RULER and self.ruler is not None
        move = self.slide.step(self.place, t)
        if self.left.finger is not None and not self.down and self.left.began != self.homed:  # a left pinch freezes the pointer, so the click lands where aimed; a held click drags
            if not self.frozen:  # and puts it back where it was before the left hand began to close
                self.frozen = True
                old = [p for when, p in self.trail if when <= t - (FIXED_REWIND_MS if pad.FIXES else REWIND_MS)]
                if old:
                    self.pos = old[-1].copy()
                    self.out.move(self.pos, False)
            return
        self.frozen = False
        if 1 - self.right.sure[0] < ((FIXED_HOLD_BELOW if pad.FIXES else HOLD_BELOW) if self.act == "move" else START):  # opening: hold still so letting go does not nudge the pointer
            if pad.FIXES and self.act == "move":
                self.note(t)
            return
        if not self.moved:
            if self.slide.travel() < STILL:
                return
            self.moved, self.went = True, t
        if self.act == "scroll":
            push = 1 + (PUSH - 1) * np.clip((-move[1] - 0.001) / 0.003, 0, 1)  # not for tiny shakes, or a still hand would creep
            return self.out.scroll(-move[1] * push * self.out.size[0] * 0.7)
        if not pad.FIXES:
            self.note(t)
        if FEEL != "old":
            move = move * min(1, RAMP_FROM + (1 - RAMP_FROM) * (t - self.went) / RAMP_MS)
        pos = self.pos + move * self.out.size[0]
        if self.ruling and self.ruler is not None and t - self.slide.t >= LAND_MS:  # not while the pinch is still closing
            pos[1] = self.ruler_smooth(np.array([self.ruler, 0.0]), t)[0] * self.out.size[1]
        self.pos = np.clip(pos, 0, np.array(self.out.size) - 1)
        if pad.FIXES:  # where the pointer is now, not where it was before this move: a click undid the last move even after a rest
            self.note(t)
        getattr(self.out, "glide", self.out.move)(self.pos, self.down)

    def note(self, t):
        self.trail = [(when, p) for when, p in self.trail if when > t - 2 * REWIND_MS] + [(t, self.pos.copy())]

    def scroll_stick(self, t):
        """Analog stick: the right hand's offset from where the pinch settled sets the scroll speed."""
        if 1 - self.right.sure[0] < START:  # opening: stop, so letting go never flicks the page
            self.stick = None if self.stick is None else dict(self.stick, last=t)
            return
        anchor = self.anchor if self.anchor is not None else np.zeros(2)
        if self.stick is None:
            self.stick = dict(began=t, centre=None, last=t, smooth=Smooth())
        k = self.stick
        here = k["smooth"](np.asarray(self.place, float) - anchor, t)
        dt, k["last"] = min(t - k["last"], 100) / 1e3, t
        if t - k["began"] < LAND_MS:  # the fingertip still travels while the pinch closes
            return
        if k["centre"] is None:
            k["centre"] = here
            return
        off = -(here - k["centre"])[1]  # toward the screen (up on the pad) scrolls up, as before
        push = np.clip((abs(off) - DEAD) / FULL, 0, 1) ** CURVE
        if not push:
            return
        self.moved = True
        return self.out.scroll(np.sign(off) * push * FASTEST_SCROLL * dt)

    def stick_view(self):
        """For the page: offset of the stick, -1..1 (0 inside the dead zone), or None when not scrolling."""
        k = self.stick
        if self.act != "scroll" or not STICK or not k or k["centre"] is None:
            return None
        here = k["smooth"].x
        off = -(here - k["centre"])[1]
        return float(np.sign(off) * np.clip((abs(off) - DEAD) / FULL, 0, 1))


# macOS key codes, and the modifiers held with them
KEYS = {"escape": (53, ()), "enter": (36, ()), "back": (33, ("cmd",)), "new-tab": (17, ("cmd",)),
        "left": (123, ()), "right": (124, ()), "down": (125, ()), "up": (126, ()),
        "copy": (8, ("cmd",)), "paste": (9, ("cmd",)), "undo": (6, ("cmd",)), "backspace": (51, ()),
        "next-tab": (48, ("ctrl",)), "prev-tab": (48, ("ctrl", "shift")), "close-tab": (13, ("cmd",)), "switch-app": (48, ("cmd",))}
MODS = {"cmd": (55, 1 << 20), "shift": (56, 1 << 17), "ctrl": (59, 1 << 18)}  # key code, event flag


class Mac:
    """The real pointer. macOS ignores it until the terminal has the Accessibility permission."""
    def __init__(self):
        import Quartz
        self.q = Quartz
        b = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
        self.size, self.rest = (b.size.width, b.size.height), 0.0
        self._trusted = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices").AXIsProcessTrusted
        self._trusted.restype = ctypes.c_bool
        self.lock, self.wake = threading.Lock(), threading.Event()
        self.way = None  # the glide going on: (from, to, when it began, button held)
        threading.Thread(target=self._gliding, daemon=True).start()

    def allowed(self):
        return bool(self._trusted())

    def glide(self, pos, held):
        """Steering: the camera gives 30 places a second, the pointer moves between them instead of jumping."""
        if FEEL == "old":
            return self.move(pos, held)
        with self.lock:
            now = time.perf_counter()
            self.way = (self._at(now) if self.way else np.array(self._real()), np.array(pos, float), now, held)
        self.wake.set()

    def _at(self, now):
        a, b, began, _ = self.way
        return a + (b - a) * min((now - began) * 1000 / FRAME_MS, 1)

    def _gliding(self):
        while True:
            self.wake.wait()
            with self.lock:
                if self.way:
                    now = time.perf_counter()
                    done = (now - self.way[2]) * 1000 >= FRAME_MS
                    self._place(self.way[1] if done else self._at(now), self.way[3])
                    if done:
                        self.way = None
                if not self.way:
                    self.wake.clear()
            time.sleep(1 / 120)

    def _stop(self, arrive=True):
        """Ends the glide before anything else happens. Call with the lock held."""
        if self.way and arrive:
            self._place(self.way[1], self.way[3])
        self.way = None

    def where(self):
        """The pointer, or where it is gliding to."""
        with self.lock:
            return tuple(self.way[1]) if self.way else self._real()

    def _real(self):
        p = self.q.CGEventGetLocation(self.q.CGEventCreate(None))
        return p.x, p.y

    def _post(self, kind, pos, clicks=0, right=False, command=False):
        e = self.q.CGEventCreateMouseEvent(None, kind, tuple(map(float, pos)), self.q.kCGMouseButtonRight if right else self.q.kCGMouseButtonLeft)
        if clicks:
            self.q.CGEventSetIntegerValueField(e, self.q.kCGMouseEventClickState, clicks)
            self.q.CGEventSetFlags(e, self.q.kCGEventFlagMaskCommand if command else 0)
        self.q.CGEventPost(self.q.kCGHIDEventTap, e)

    def tap(self, name, pos):
        """right-click or cmd-click at pos"""
        with self.lock:
            self._stop()
        q = self.q
        right = name == "right-click"
        kinds = (q.kCGEventRightMouseDown, q.kCGEventRightMouseUp) if right else (q.kCGEventLeftMouseDown, q.kCGEventLeftMouseUp)
        for kind in kinds:
            self._post(kind, pos, 1, right, command=not right)

    def key(self, name, again=False):
        if name not in KEYS:
            return
        code, mods = KEYS[name]
        q, flags = self.q, 0
        for m in mods:
            flags |= MODS[m][1]
        def post(c, down, f):
            e = q.CGEventCreateKeyboardEvent(None, c, down)
            q.CGEventSetFlags(e, f)
            if down and again:
                q.CGEventSetIntegerValueField(e, q.kCGKeyboardEventAutorepeat, 1)
            q.CGEventPost(q.kCGHIDEventTap, e)
        held = 0
        for m in mods:  # modifier keys go down for real, so the app switcher sees command held
            held |= MODS[m][1]
            post(MODS[m][0], True, held)
        post(code, True, flags)
        post(code, False, flags)  # always let go at once, so no key can stick
        for m in reversed(mods):
            held &= ~MODS[m][1]
            post(MODS[m][0], False, held)

    def move(self, pos, held):
        with self.lock:
            self._stop(arrive=False)
            self._place(pos, held)

    def _place(self, pos, held):
        self._post(self.q.kCGEventLeftMouseDragged if held else self.q.kCGEventMouseMoved, pos)

    def button(self, down, pos, clicks):
        with self.lock:
            self._stop()
        self._post(self.q.kCGEventLeftMouseDown if down else self.q.kCGEventLeftMouseUp, pos, clicks)

    def scroll(self, pixels):
        self.rest += pixels
        n = int(self.rest)
        self.rest -= n
        if n:
            self.q.CGEventPost(self.q.kCGHIDEventTap, self.q.CGEventCreateScrollWheelEvent(None, self.q.kCGScrollEventUnitPixel, 1, n))
