//! What to do to a field so that it shows the new reading instead of the old one. No Mac calls here.

/// Letters to delete from the end, then the text to type.
#[derive(Debug, PartialEq)]
pub struct Step {
    pub delete: usize,
    pub add: String,
}

pub fn step(shown: &str, want: &str) -> Step {
    let same = shown.chars().zip(want.chars()).take_while(|(a, b)| a == b).count();
    Step { delete: shown.chars().count() - same, add: want.chars().skip(same).collect() }
}

/// Only printable text gets out: no Enter, Tab or Escape, whatever the reader says.
pub fn clean(text: &str) -> String {
    text.chars().filter(|c| !c.is_control()).collect()
}

/// Is this still the text we typed? Capitals may differ: macOS raises the first letter of a sentence by itself.
pub fn ours(before_caret: &str, shown: &str) -> bool {
    before_caret.to_lowercase() == shown.to_lowercase()
}

/// A new line of typing right after a word needs a space first.
pub fn needs_space(before_caret: Option<char>) -> bool {
    before_caret.is_some_and(|c| !c.is_whitespace() && !"([{\"'/@".contains(c))
}

/// Why this field must not be typed into, if so.
pub fn refuse(app: &str, role: &str, subrole: &str, secure_input: bool) -> Option<&'static str> {
    const TERMINALS: [&str; 9] = ["terminal", "iterm2", "kitty", "alacritty", "wezterm-gui", "ghostty", "warp", "stable", "hyper"];
    if subrole == "AXSecureTextField" {
        Some("password field")
    } else if secure_input {
        Some("an app has secure input on")
    } else if TERMINALS.contains(&app.to_lowercase().as_str()) {
        Some("terminal")
    } else if !["AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"].contains(&role) {
        Some("not a text field")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deletes_only_what_changed() {
        assert_eq!(step("the cat", "the car is"), Step { delete: 1, add: "r is".into() });
        assert_eq!(step("", "hi"), Step { delete: 0, add: "hi".into() });
        assert_eq!(step("hello", ""), Step { delete: 5, add: "".into() });
        assert_eq!(step("caf\u{e9}", "cafe"), Step { delete: 1, add: "e".into() });
    }

    #[test]
    fn no_enter_gets_out() {
        assert_eq!(clean("send\r\n it\t\u{1b}"), "send it");
    }

    #[test]
    fn refuses_unsafe_places() {
        assert!(refuse("Safari", "AXTextField", "AXSecureTextField", false).is_some());
        assert!(refuse("Safari", "AXTextField", "", true).is_some());
        assert!(refuse("Terminal", "AXTextArea", "", false).is_some());
        assert!(refuse("Finder", "AXList", "", false).is_some());
        assert!(refuse("TextEdit", "AXTextArea", "", false).is_none());
    }

    #[test]
    fn knows_its_own_text() {
        assert!(ours("The cat", "the cat"));
        assert!(!ours("the act", "the cat"));
        assert!(needs_space(Some('t')) && !needs_space(Some(' ')) && !needs_space(None));
    }
}
