"""The couch types into other Mac apps. Mouse mode as usual; both middle fingers on their thumbs start typing into the field
that has the focus, the same pinch (or hands away for a second) ends it. The typing itself is done by race/mac, a small Rust
program that knows which field it is in, refuses password fields and terminals, and never presses Enter.
"""
import json
import queue
import subprocess
import threading
from pathlib import Path

HELPER = Path(__file__).resolve().parent.parent / "race" / "target" / "release" / "couchtype-mac"
AWAY_MS = 1000  # hands out of sight this long: back to the mouse
SOUNDS = {"typing": "Tink", "mouse": "Pop", "no": "Basso"}  # the player looks at another app, not at our page


class Desk:
    def __init__(self, pause, args=(), sound=True):
        """pause(typing, pinched, why) -> text: Engine.pause_mouse."""
        self.pause, self.sound = pause, sound
        self.typing, self.note, self.field = False, "", ""
        self.want, self.asked, self.seen = None, None, None  # newest text not yet typed / last text handed over / camera time of the last hands
        self.jobs, self.closed = queue.Queue(), False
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
            what, why = self.jobs.get()
            if what == "close" or self.closed:
                break
            try:
                self._flip(why) if what == "flip" else self._show()
            except (OSError, ValueError) as e:
                self.note = str(e)
                if self.typing:
                    self.typing = False
                    self.pause(False, False, "helper stopped")
                self._play("no")
        self.helper.stdin.close()
        self.helper.wait()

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
        said = self._ask("look")
        if not said["ok"]:
            self.note = f"Not typing here: {said['why']}"
            return self._play("no")
        self.field, self.note, self.asked, self.want, self.seen = " ".join(filter(None, (said["app"], said["label"]))), "", None, None, None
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
