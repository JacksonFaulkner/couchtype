"""The couch types into other Mac apps. Mouse mode as usual; both middle fingers on their thumbs start typing into the field
that has the focus, the same pinch (or hands away for a second) ends it. The typing itself is done by race/mac, a small Rust
program that knows which field it is in, refuses password fields and terminals, and never presses Enter.

A strip at the bottom of the screen shows what is going on; the same goes to live/desk.log (make watch). That file holds what was
typed, so it is started anew each time and stays on this Mac.
"""
import json
import queue
import subprocess
import threading
import time
from pathlib import Path

HELPER = Path(__file__).resolve().parent.parent / "race" / "target" / "release" / "couchtype-mac"
AWAY_MS = 1000  # hands out of sight this long: back to the mouse
LOG = Path(__file__).with_name("desk.log")
LOOK_S = 0.5  # how often to ask what has the focus while steering; asking also wakes up Chrome, which needs 2 s
SOUNDS = {"typing": "Tink", "mouse": "Pop", "no": "Basso"}  # the player looks at another app, not at our page


class Desk:
    def __init__(self, pause, args=(), sound=True, strip=True):
        """pause(typing, pinched, why) -> text: Engine.pause_mouse."""
        self.pause, self.sound = pause, sound
        self.typing, self.note, self.field = False, "", ""
        self.want, self.asked, self.seen = None, None, None  # newest text not yet typed / last text handed over / camera time of the last hands
        self.jobs, self.closed = queue.Queue(), False
        self.target, self.last, self.shown, self.shown_at = "", "", None, 0.0  # what has the focus, for the strip / last event / what the strip says
        self.log = open(LOG, "w", buffering=1)
        self.strip = subprocess.Popen([str(HELPER), "--overlay"], stdin=subprocess.PIPE, text=True) if strip else None
        self.event("whole Mac mode on")
        self.helper = subprocess.Popen([str(HELPER), *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._work, daemon=True).start()

    # The frame loop calls these: they only leave a note for the worker, since asking another app can take half a second
    def flip(self, why="pinch"):
        self.jobs.put(("flip", why))

    def text(self, text):
        if self.typing and text != self.asked:
            self.asked = self.want = text
            self.jobs.put(("text", None))

    def hands(self, there, t):
        if there or not self.typing or self.seen is None:
            self.seen = t
        elif t - self.seen > AWAY_MS:
            self.seen = t
            self.flip("hands off")

    def close(self):
        self.closed = True
        self.jobs.put(("close", None))

    def event(self, what):
        self.last = what
        print(time.strftime("%H:%M:%S"), what, file=self.log)

    def tell(self, hands, seeing=(None, None), heard="", landing=False, lifted=False):
        """The strip, from the frame loop: at most 15 times a second, and only what changed."""
        if not self.strip or self.closed or time.time() - self.shown_at < 1 / 15:
            return
        if not hands:
            state, title = "away", "CANNOT SEE BOTH HANDS"
        elif not self.typing:
            state, title = ("mouse", f"MOUSE    both middles types into {self.target}") if self.target else ("no", f"MOUSE    {self.why or 'click a text field to type'}")
        elif landing:
            state, title = "wait", f"REST YOUR FINGERS    then type into {self.field}"
        else:
            state, title = ("wait", "HANDS LIFTED    not reading") if lifted else ("typing", f"TYPING into {self.field}")
        say = dict(state=state, title=title, heard=heard or ("..." if state == "typing" else ""), log="last: " + (self.last if not self.note else f"{self.last}  ({self.note})"),
                   hands=f"left hand: {seeing[0]}    right hand: {seeing[1]}" if hands and seeing[0] else "")
        if say == self.shown:
            return
        self.shown, self.shown_at = say, time.time()
        try:
            self.strip.stdin.write(json.dumps(say) + "\n")
            self.strip.stdin.flush()
        except OSError:
            self.strip = None

    why = ""  # nothing to type into: the reason

    def _look(self):
        said = self._ask("look")
        name = " / ".join(filter(None, (said.get("app"), said.get("label", "")[:40])))
        why = "" if said["ok"] else said["why"]
        if (name, why) != (self.target, self.why):
            print(time.strftime("%H:%M:%S"), "focus:", name or why, file=self.log)
        self.target, self.why = name, why
        return said["ok"]

    def view(self):
        return dict(typing=self.typing, field=self.field, note=self.note)

    def _ask(self, line):
        self.helper.stdin.write(line.replace("\n", " ").replace("\r", " ") + "\n")
        self.helper.stdin.flush()
        said = self.helper.stdout.readline()
        if not said:
            raise OSError("the typing helper stopped")
        return json.loads(said)

    def _play(self, what):
        if self.sound:
            subprocess.Popen(["afplay", f"/System/Library/Sounds/{SOUNDS[what]}.aiff"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _work(self):
        while True:
            try:
                what, why = self.jobs.get(timeout=LOOK_S)
            except queue.Empty:
                what, why = "look", None
            if what == "close" or self.closed:
                break
            try:
                if what == "flip":
                    self._flip(why)
                elif what == "text":
                    self._show()
                elif not self.typing:
                    self._look()
            except (OSError, ValueError) as e:
                self.note = str(e)
                self.event(f"helper trouble: {e}")
                if self.typing:
                    self.typing = False
                    self.pause(False, False, "helper stopped")
                self._play("no")
        for p in (self.helper, self.strip):
            if p:
                try:
                    p.stdin.close()
                except OSError:
                    pass
                p.wait()
        self.log.close()

    def _show(self):
        text, self.want = self.want, None
        if text is None or not self.typing:  # a newer text has been typed already
            return
        said = self._ask("show " + text)
        self.note = "" if said["ok"] else said["why"]
        if "focus moved" in self.note:
            self._stop("focus moved", keep=False)
            self._play("no")

    def _flip(self, why):
        if self.typing:
            return self._stop(why)
        if why != "pinch":
            return
        if not self._look():
            self.note = ""
            self.event(f"both middles: not typing, {self.why}")
            return self._play("no")
        self.field, self.note, self.asked, self.want, self.seen = self.target, "", None, None, None
        self.event("both middles: typing on")
        self.pause(True, False, "pinch")
        self.typing = True
        self._play("typing")

    def _stop(self, why, keep=True):
        self.typing = False
        read = self.pause(False, why == "pinch", why)
        if keep:  # the finished line, read once more and without the letters of the closing pinch
            said = self._ask("show " + read)
            self.note = "" if said["ok"] else said["why"]
        self._ask("done")
        self.event(f"typing off ({why}), read: {read or 'nothing'}")
        self._play("mouse")


class NoEnter:
    """The Mac pointer without the Enter key: the switch pinch also reads as Enter, and that would send a form."""
    def __init__(self, mac):
        self._mac = mac

    def key(self, name, again=False):
        if name != "enter":
            self._mac.key(name, again)

    def __getattr__(self, name):
        return getattr(self._mac, name)
