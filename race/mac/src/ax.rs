//! The few macOS calls needed: which field has the focus, what stands before its caret, and key presses.
use std::ffi::{c_char, c_void, CString};
use std::ptr::null;
use std::sync::Mutex;
use std::time::Instant;

type Ref = *const c_void;
#[repr(C)]
#[derive(Clone, Copy)]
struct Range {
    at: isize,
    len: isize,
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    static kCFBooleanTrue: Ref;
    fn CFRelease(x: Ref);
    fn CFRetain(x: Ref) -> Ref;
    fn CFEqual(a: Ref, b: Ref) -> u8;
    fn CFGetTypeID(x: Ref) -> usize;
    fn CFStringGetTypeID() -> usize;
    fn CFStringCreateWithCString(alloc: Ref, s: *const c_char, encoding: u32) -> Ref;
    fn CFStringGetLength(s: Ref) -> isize;
    fn CFStringGetCharacters(s: Ref, range: Range, out: *mut u16);
}
#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn AXIsProcessTrusted() -> u8;
    fn AXUIElementCreateApplication(pid: i32) -> Ref;
    fn GetFrontProcess(psn: *mut [u32; 2]) -> i32;
    fn GetProcessPID(psn: *const [u32; 2], pid: *mut i32) -> i32;
    fn AXUIElementCopyAttributeValue(e: Ref, name: Ref, out: *mut Ref) -> i32;
    fn AXUIElementCopyParameterizedAttributeValue(e: Ref, name: Ref, parameter: Ref, out: *mut Ref) -> i32;
    fn AXUIElementSetAttributeValue(e: Ref, name: Ref, value: Ref) -> i32;
    fn AXUIElementSetMessagingTimeout(e: Ref, seconds: f32) -> i32;
    fn AXValueGetTypeID() -> usize;
    fn AXValueCreate(kind: u32, value: *const c_void) -> Ref;
    fn AXValueGetValue(v: Ref, kind: u32, out: *mut c_void) -> u8;
    fn CGEventSourceCreate(state: i32) -> Ref;
    fn CGEventCreateKeyboardEvent(source: Ref, key: u16, down: bool) -> Ref;
    fn CGEventKeyboardSetUnicodeString(e: Ref, len: usize, s: *const u16);
    fn CGEventSetFlags(e: Ref, flags: u64);
    fn CGEventPostToPid(pid: i32, e: Ref);
}
#[link(name = "Carbon", kind = "framework")]
extern "C" {
    fn IsSecureEventInputEnabled() -> u8;
}
extern "C" {
    fn proc_pidpath(pid: i32, buf: *mut c_void, size: u32) -> i32;
}

const RANGE: u32 = 4; // kAXValueTypeCFRange
const UTF8: u32 = 0x0800_0100;
const DELETE: u16 = 51;

/// A CoreFoundation object we own.
pub struct Owned(Ref);
impl Drop for Owned {
    fn drop(&mut self) {
        unsafe { CFRelease(self.0) }
    }
}
impl Clone for Owned {
    fn clone(&self) -> Self {
        Owned(unsafe { CFRetain(self.0) })
    }
}
impl PartialEq for Owned {
    fn eq(&self, other: &Self) -> bool {
        unsafe { CFEqual(self.0, other.0) != 0 }
    }
}
fn own(x: Ref) -> Option<Owned> {
    (!x.is_null()).then_some(Owned(x))
}

fn name(s: &str) -> Owned {
    let c = CString::new(s).expect("no zero byte");
    Owned(unsafe { CFStringCreateWithCString(null(), c.as_ptr(), UTF8) })
}

fn text(x: &Owned) -> Option<String> {
    unsafe {
        if CFGetTypeID(x.0) != CFStringGetTypeID() {
            return None;
        }
        let len = CFStringGetLength(x.0);
        let mut buf = vec![0u16; len as usize];
        CFStringGetCharacters(x.0, Range { at: 0, len }, buf.as_mut_ptr());
        Some(String::from_utf16_lossy(&buf))
    }
}

fn get(e: &Owned, what: &str) -> Option<Owned> {
    let mut out = null();
    let err = unsafe { AXUIElementCopyAttributeValue(e.0, name(what).0, &mut out) };
    if err == 0 { own(out) } else { None }
}

pub fn trusted() -> bool {
    unsafe { AXIsProcessTrusted() != 0 }
}

pub fn secure_input() -> bool {
    unsafe { IsSecureEventInputEnabled() != 0 }
}

/// The field that has the keyboard focus.
#[derive(Clone)]
pub struct Field {
    element: Owned,
    pub pid: i32,
    pub app: String,
    pub role: String,
    pub subrole: String,
    pub label: String,
}

impl Field {
    /// Err: the name of the app in front, if it does not say.
    pub fn focused() -> Result<Field, String> {
        let pid = front().ok_or("")?;
        Self::of(pid).ok_or_else(|| program(pid))
    }

    fn of(pid: i32) -> Option<Field> {
        // The system-wide "what has the focus" query answers "cannot complete" on macOS 27, so ask the app in front.
        let app = own(unsafe { AXUIElementCreateApplication(pid) })?;
        unsafe { AXUIElementSetMessagingTimeout(app.0, 0.5) };
        let Some(element) = get(&app, "AXFocusedUIElement") else {
            // Chrome and Electron apps say nothing until someone asks for accessibility; it takes Chrome about 2 s, so the answer
            // comes with a later call. Asking again restarts its 2 s, so once per app and then not for a while.
            static ASKED: Mutex<Option<(i32, Instant)>> = Mutex::new(None);
            let mut asked = ASKED.lock().unwrap();
            if !asked.is_some_and(|(p, at)| p == pid && at.elapsed().as_secs() < 10) {
                *asked = Some((pid, Instant::now()));
                for on in ["AXEnhancedUserInterface", "AXManualAccessibility"] {
                    unsafe { AXUIElementSetAttributeValue(app.0, name(on).0, kCFBooleanTrue) };
                }
            }
            return None;
        };
        let say = |what| get(&element, what).and_then(|v| text(&v)).unwrap_or_default();
        let title = get(&element, "AXTitleUIElement").and_then(|e| get(&e, "AXValue").or_else(|| get(&e, "AXTitle"))).and_then(|v| text(&v)).unwrap_or_default();
        let label = [title, say("AXTitle"), say("AXDescription"), say("AXPlaceholderValue")].into_iter().find(|s| !s.trim().is_empty()).unwrap_or_default();
        Some(Field { pid, app: program(pid), role: say("AXRole"), subrole: say("AXSubrole"), label, element })
    }

    pub fn same(&self, other: &Field) -> bool {
        self.pid == other.pid && self.element == other.element
    }

    /// (start, length) of the selection in UTF-16 units; length 0 is a plain caret.
    fn selection(&self) -> Option<Range> {
        let v = get(&self.element, "AXSelectedTextRange")?;
        let mut r = Range { at: 0, len: 0 };
        let ok = unsafe { CFGetTypeID(v.0) == AXValueGetTypeID() && AXValueGetValue(v.0, RANGE, (&mut r as *mut Range).cast()) != 0 };
        ok.then_some(r)
    }

    pub fn selected(&self) -> Option<usize> {
        self.selection().map(|r| r.len.max(0) as usize)
    }

    /// Up to `units` UTF-16 units before the caret, or None if the app does not tell.
    pub fn before(&self, units: usize) -> Option<String> {
        let r = self.selection()?;
        let from = (r.at - units as isize).max(0);
        let want = Range { at: from, len: r.at - from };
        if want.len == 0 {
            return Some(String::new());
        }
        let v = own(unsafe { AXValueCreate(RANGE, (&want as *const Range).cast()) })?;
        let mut out = null();
        let err = unsafe { AXUIElementCopyParameterizedAttributeValue(self.element.0, name("AXStringForRange").0, v.0, &mut out) };
        if err == 0 {
            if let Some(s) = own(out).and_then(|s| text(&s)) {
                return Some(s);
            }
        }
        let all: Vec<u16> = get(&self.element, "AXValue").and_then(|v| text(&v))?.encode_utf16().collect();
        all.get(from as usize..r.at as usize).map(String::from_utf16_lossy)
    }

    /// Key presses go to this app alone, so a sudden change of window cannot catch them.
    fn press(&self, key: u16, letters: Option<&[u16]>) {
        unsafe {
            let source = own(CGEventSourceCreate(-1)); // private: keys held on the real keyboard do not mix in
            for down in [true, false] {
                let Some(e) = own(CGEventCreateKeyboardEvent(source.as_ref().map_or(null(), |s| s.0), key, down)) else { return };
                CGEventSetFlags(e.0, 0);
                if let Some(s) = letters {
                    CGEventKeyboardSetUnicodeString(e.0, s.len(), s.as_ptr());
                }
                CGEventPostToPid(self.pid, e.0);
            }
        }
    }

    pub fn delete(&self, n: usize) {
        for _ in 0..n {
            self.press(DELETE, None);
        }
    }

    /// One press a letter, as from a keyboard: some apps drop longer strings.
    pub fn write(&self, s: &str) {
        for c in s.chars() {
            self.press(0, Some(c.encode_utf16(&mut [0; 2])));
        }
    }
}

fn front() -> Option<i32> {
    let (mut psn, mut pid) = ([0u32; 2], 0);
    let ok = unsafe { GetFrontProcess(&mut psn) == 0 && GetProcessPID(&psn, &mut pid) == 0 };
    (ok && pid > 0).then_some(pid)
}

fn program(pid: i32) -> String {
    let mut buf = [0u8; 4096];
    let n = unsafe { proc_pidpath(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    let path = String::from_utf8_lossy(&buf[..n.max(0) as usize]).into_owned();
    path.rsplit('/').next().unwrap_or_default().to_string()
}
