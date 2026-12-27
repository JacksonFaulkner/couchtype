//! A strip over all other windows that says what the couch is doing. One line of JSON on stdin per change; clicks go through it.
use objc2::{rc::Retained, MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{NSApplication, NSApplicationActivationPolicy, NSBackingStoreType, NSColor, NSFont, NSFontWeightBold, NSFontWeightRegular,
    NSLineBreakMode, NSPanel, NSScreen, NSStatusWindowLevel, NSTextField, NSWindowCollectionBehavior, NSWindowStyleMask};
use objc2_foundation::{NSDate, NSPoint, NSRect, NSRunLoop, NSSize, NSString};
use serde::Deserialize;
use std::{io::BufRead, sync::mpsc};

const SIZE: (f64, f64) = (720.0, 128.0);
const LOW: f64 = 24.0; // above the Dock

#[derive(Deserialize, Default)]
#[serde(default)]
struct Say {
    state: String, // typing, wait, mouse, no, away
    title: String,
    heard: String,
    hands: String,
    log: String,
}

fn rect(x: f64, y: f64, w: f64, h: f64) -> NSRect {
    NSRect::new(NSPoint::new(x, y), NSSize::new(w, h))
}

fn label(mtm: MainThreadMarker, y: f64, h: f64, size: f64, bold: bool, white: f64) -> Retained<NSTextField> {
    let l = NSTextField::labelWithString(&NSString::from_str(""), mtm);
    l.setFrame(rect(18.0, y, SIZE.0 - 36.0, h));
    let weight = unsafe { if bold { NSFontWeightBold } else { NSFontWeightRegular } };
    l.setFont(Some(&NSFont::monospacedSystemFontOfSize_weight(size, weight)));
    l.setTextColor(Some(&NSColor::colorWithWhite_alpha(white, 1.0)));
    l.setLineBreakMode(NSLineBreakMode::ByTruncatingHead); // the newest words are at the end
    l
}

pub fn run() {
    let mtm = MainThreadMarker::new().expect("main thread");
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory); // no Dock icon, never takes the focus
    app.finishLaunching();
    let Some(screen) = NSScreen::mainScreen(mtm).map(|s| s.visibleFrame()) else { return };
    let place = rect(screen.origin.x + (screen.size.width - SIZE.0) / 2.0, screen.origin.y + LOW, SIZE.0, SIZE.1);
    let panel = NSPanel::initWithContentRect_styleMask_backing_defer(NSPanel::alloc(mtm), place,
        NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel, NSBackingStoreType::Buffered, false);
    panel.setLevel(NSStatusWindowLevel);
    panel.setIgnoresMouseEvents(true);
    panel.setHidesOnDeactivate(false);
    panel.setCollectionBehavior(NSWindowCollectionBehavior::CanJoinAllSpaces | NSWindowCollectionBehavior::FullScreenAuxiliary | NSWindowCollectionBehavior::Stationary);
    panel.setOpaque(false);
    panel.setBackgroundColor(Some(&NSColor::colorWithWhite_alpha(0.09, 0.9)));
    let title = label(mtm, 94.0, 24.0, 17.0, true, 1.0);
    let heard = label(mtm, 62.0, 28.0, 20.0, false, 1.0);
    let hands = label(mtm, 36.0, 18.0, 12.0, false, 0.75);
    let log = label(mtm, 12.0, 18.0, 12.0, false, 0.75);
    if let Some(view) = panel.contentView() {
        for l in [&title, &heard, &hands, &log] {
            view.addSubview(l);
        }
    }
    panel.orderFrontRegardless();

    let (tell, told) = mpsc::channel::<Say>();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            if let Ok(say) = serde_json::from_str(&line) {
                if tell.send(say).is_err() {
                    break;
                }
            }
        } // stdin closed: the channel closes and the strip goes away
    });
    loop {
        let mut newest = None;
        loop {
            match told.try_recv() {
                Ok(say) => newest = Some(say),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return,
            }
        }
        if let Some(say) = newest {
            let (r, g, b) = match say.state.as_str() {
                "typing" => (0.35, 0.9, 0.45),
                "wait" => (1.0, 0.8, 0.25),
                "no" => (1.0, 0.45, 0.4),
                "away" => (0.7, 0.7, 0.7),
                _ => (0.5, 0.75, 1.0),
            };
            title.setTextColor(Some(&NSColor::colorWithSRGBRed_green_blue_alpha(r, g, b, 1.0)));
            for (l, s) in [(&title, &say.title), (&heard, &say.heard), (&hands, &say.hands), (&log, &say.log)] {
                l.setStringValue(&NSString::from_str(s));
            }
        }
        NSRunLoop::currentRunLoop().runUntilDate(&NSDate::dateWithTimeIntervalSinceNow(0.03));
    }
}
