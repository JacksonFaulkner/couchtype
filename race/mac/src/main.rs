//! couchtype-mac: types into the focused field of any Mac app. Commands come in on stdin, one a line; each gets one line of JSON back.
//!
//!   look          what has the focus, and whether we may type there
//!   show TEXT     the line being typed now reads TEXT: change the field to match
//!   done          that line is finished: leave it alone from now on
//!   drop          take back what the current line typed
//!
//! --only NAME     type into this app and no other (for tests)
//! --overlay       show the status strip instead (overlay.rs)
//!
//! It never presses Enter, never types into password fields or terminals, and deletes only its own letters: before each
//! delete it reads the text at the caret, and if that is not what it typed, nothing is deleted.
mod ax;
mod overlay;
mod plan;

use ax::Field;
use std::io::{self, BufRead, Write};
use std::thread::sleep;
use std::time::Duration;

/// The line being typed: where, and what we have put there.
struct Line {
    field: Field,
    shown: String,
    space: bool, // we put a space in front
}

struct Typist {
    only: Option<String>,
    line: Option<Line>,
    lost: bool, // the focus left the field mid-line: the rest of this line goes nowhere
}

impl Typist {
    fn field(&self) -> Result<Field, String> {
        if !ax::trusted() {
            return Err("no Accessibility permission".into());
        }
        let f = Field::focused().map_err(|app| format!("{app} names no focused field"))?;
        if self.only.as_ref().is_some_and(|o| !o.eq_ignore_ascii_case(&f.app)) {
            return Err(format!("only allowed in {}", self.only.as_deref().unwrap_or_default()));
        }
        match plan::refuse(&f.app, &f.role, &f.subrole, ax::secure_input()) {
            Some(why) => Err(format!("{}: {why}", f.app)),
            None => Ok(f),
        }
    }

    fn show(&mut self, want: &str) -> Result<(), String> {
        if self.lost {
            return Err("the focus moved during this line".into());
        }
        let field = self.field()?;
        if self.line.as_ref().is_some_and(|l| !l.field.same(&field)) {
            self.lost = true;
            return Err("the focus moved during this line".into());
        }
        if self.line.is_none() {
            if want.is_empty() {
                return Ok(());
            }
            let space = plan::needs_space(field.before(1).and_then(|s| s.chars().last()));
            if space {
                field.write(" ");
            }
            self.line = Some(Line { field, shown: String::new(), space });
        }
        let line = self.line.as_mut().expect("set above");
        let step = plan::step(&line.shown, want);
        if step.delete > 0 && !settled(line) {
            return Err("the text at the caret is not what was typed: nothing deleted".into());
        }
        line.field.delete(step.delete);
        line.field.write(&step.add);
        line.shown = want.to_string();
        Ok(())
    }

    fn done(&mut self) {
        self.line = None;
        self.lost = false;
    }

    fn drop_line(&mut self) -> Result<(), String> {
        let r = self.show("");
        if let (Ok(()), Some(l)) = (&r, &self.line) {
            if l.space {
                l.field.delete(1);
            }
        }
        self.done();
        r
    }
}

/// Is our text right before the caret, with nothing selected? Key presses take the app a moment to show.
fn settled(line: &Line) -> bool {
    let units = line.shown.encode_utf16().count();
    for _ in 0..20 {
        if line.field.selected() == Some(0) && line.field.before(units).is_some_and(|b| plan::ours(&b, &line.shown)) {
            return true;
        }
        sleep(Duration::from_millis(10));
    }
    false
}

fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out + "\""
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|a| a == "--overlay") {
        return overlay::run();
    }
    let only = args.next().filter(|a| a == "--only").and_then(|_| args.next());
    let mut typist = Typist { only, line: None, lost: false };
    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let (what, text) = line.split_once(' ').unwrap_or((&line, ""));
        let mut about = String::new();
        let result = match what {
            "look" => typist.field().map(|f| about = format!(",\"app\":{},\"role\":{},\"label\":{}", quote(&f.app), quote(&f.role), quote(&f.label))),
            "show" => typist.show(&plan::clean(text)),
            "done" => {
                typist.done();
                Ok(())
            }
            "drop" => typist.drop_line(),
            _ => Err("unknown command".into()),
        };
        let mut out = io::stdout().lock();
        let _ = match result {
            Ok(()) => writeln!(out, "{{\"ok\":true{about}}}"),
            Err(why) => writeln!(out, "{{\"ok\":false,\"why\":{}}}", quote(&why)),
        };
        let _ = out.flush();
    }
}
