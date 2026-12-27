"""The helper in the real TextEdit, on an empty throwaway file. Takes the focus for about 20 s; hands off the keyboard.

  cargo build --release -p couchtype-mac && python3 mac/tests/textedit.py     (from race/)
"""
import json, os, subprocess, sys, tempfile, time

HELPER = os.path.join(os.path.dirname(__file__), "../../target/release/couchtype-mac")
was_open = subprocess.run(["pgrep", "-x", "TextEdit"], capture_output=True).returncode == 0
if was_open:
    sys.exit("TextEdit is open: close it first, so the test cannot touch your documents")
def osa(s):
    r = subprocess.run(["osascript", "-e", s], capture_output=True, text=True, timeout=15)
    if r.returncode: raise RuntimeError(r.stderr.strip())
    return r.stdout.rstrip("\n")
path = os.path.join(tempfile.mkdtemp(), "couchtype-test.txt")
open(path, "w").close()
subprocess.run(["open", "-a", "TextEdit", path], check=True)
time.sleep(2.5)
h = subprocess.Popen([HELPER, "--only", "TextEdit"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
def ask(s):
    h.stdin.write(s + "\n"); h.stdin.flush(); return json.loads(h.stdout.readline())
AREA = 'text area 1 of scroll area 1 of window "couchtype-test.txt" of process "TextEdit"'
DOC = f'tell application "System Events" to get value of {AREA}'
bad = 0
def check(what, want, got=None):
    global bad
    time.sleep(.35)
    got = osa(DOC) if got is None else got
    ok = got.lower() == want.lower() if isinstance(got, str) else got == want
    bad += not ok
    print("ok  " if ok else "FAIL", what, "" if ok else f"\n     want {want!r}\n     got  {got!r}")
try:
    print(ask("look"))
    if not ask("look")["ok"]: raise SystemExit("TextEdit did not get the focus")
    for s in ("t", "th", "the", "the c", "the cat", "the car", "the car is"): ask("show " + s); time.sleep(.07)
    check("live line, corrected on the way", "the car is")
    ask("done"); r = ask("show fast"); check("new line gets a space", "the car is fast"); ask("done")
    ask("show oops"); ask("drop"); check("a dropped line leaves nothing", "the car is fast")
    ask("show jackson.test+1@example.com"); check("e-mail signs", "the car is fast jackson.test+1@example.com"); ask("done")
    ask("show caf\u00e9 \U0001f600 x"); ask("show caf\u00e9 y"); check("accents and emoji deleted whole", "the car is fast jackson.test+1@example.com caf\u00e9 y"); ask("done")
    before = osa(DOC)
    ask("show abc"); time.sleep(.3)
    osa(f'tell application "System Events" to set value of {AREA} to "MINE"'); time.sleep(.3)
    r = ask("show xyz"); check("text changed by someone else is not deleted", "MINE"); check("  and it says so", False, r["ok"]); ask("done")
    osa(f'tell application "System Events" to set value of {AREA} to ""')
    want = "for people this about line how both work with again could think little help " * 4
    t0 = time.time(); s = ""
    for w in want.split(): s = (s + " " + w).strip(); ask("show " + s)
    dt = time.time() - t0
    time.sleep(.5); check(f"{len(s)} letters in {dt:.2f} s, none lost", s); ask("done")
    ask("show stay"); time.sleep(.3)
    n = osa(DOC)
    osa('tell application "Finder" to activate'); time.sleep(1)
    r = ask("show stay here"); check("other app in front: nothing typed", n); check("  and it says so", False, r["ok"]); print("    ", r)
finally:
    h.stdin.close(); h.wait(5)
    subprocess.run(["pkill", "-x", "TextEdit"])  # it was not open before, and holds only the throwaway file
print("all passed" if not bad else f"{bad} FAILED"); sys.exit(bool(bad))
