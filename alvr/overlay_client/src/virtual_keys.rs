//! Physical-keyboard-like key state machine for the VR keyboard and numpad.
//!
//! Every key mirrors its real press/release on the host: a key goes down when the trigger is
//! pressed on it and up when the trigger is released (or the ray slides off it), and auto-repeat
//! re-sends only key-down like a hardware keyboard. Modifiers (Shift/Ctrl/Alt/Win) are really held
//! down on the host for as long as they are active, so Shift+click, Ctrl+click, Shift-hover UIs
//! (e.g. Discord) and Alt+Tab work exactly as with a physical keyboard.
//!
//! Modifier keys support, per key:
//! - press-and-hold: held down until the trigger is released (other hand types / clicks meanwhile);
//! - tap: one-shot latch (stays down until the next key or click finishes, like Sticky Keys);
//! - double tap: lock (Shift/Ctrl/Alt) until tapped again, or a bare Win press (Start menu) for Win.

use alvr_overlay_protocol::{OverlayClientPacket, OverlayKeyEvent};
use std::time::{Duration, Instant};

pub const DOUBLE_TAP_WINDOW: Duration = Duration::from_millis(360);
/// Holding a modifier this long turns a tap into a plain hold (released with the trigger).
pub const MODIFIER_HOLD_THRESHOLD: Duration = Duration::from_millis(450);
/// Hardware-like typematic delay and rate.
pub const KEY_REPEAT_DELAY: Duration = Duration::from_millis(450);
pub const KEY_REPEAT_INTERVAL: Duration = Duration::from_millis(40);
/// Unassigned virtual key sent before releasing a lone Alt/Win that the user cancelled, so Windows
/// does not open the menu bar / Start menu (same technique as AutoHotkey's menu mask key).
pub const VK_MENU_MASK: u16 = 0xE8;

const HANDS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modifier {
    Ctrl,
    Alt,
    Shift,
    Win,
}

impl Modifier {
    /// Press order (releases go in reverse).
    pub const ALL: [Modifier; 4] = [Modifier::Ctrl, Modifier::Alt, Modifier::Shift, Modifier::Win];

    pub const fn vk(self) -> u16 {
        match self {
            Modifier::Ctrl => 0x11,
            Modifier::Alt => 0x12,
            Modifier::Shift => 0x10,
            Modifier::Win => 0x5B,
        }
    }

    const fn idx(self) -> usize {
        self as usize
    }

    /// Releasing these alone has a side effect on Windows (menu bar / Start menu).
    const fn needs_mask(self) -> bool {
        matches!(self, Modifier::Alt | Modifier::Win)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Latch {
    #[default]
    Off,
    OneShot,
    Locked,
}

/// Visual state of a modifier key button.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ModifierIndicator {
    #[default]
    Off,
    /// Down on the host (held or one-shot).
    Active,
    Locked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeySurface {
    Keyboard,
    Numpad,
}

impl KeySurface {
    /// All key surfaces, in manager storage order.
    pub const ALL: [KeySurface; 2] = [KeySurface::Keyboard, KeySurface::Numpad];

    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Identifies a key button (surface + button index) for repeat / slide-off tracking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeySlot {
    pub surface: KeySurface,
    pub button: usize,
}

#[derive(Clone, Copy, Debug)]
struct ModifierPress {
    hand: usize,
    pressed_at: Instant,
    /// A key or click happened while this press was held.
    used: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct ModifierState {
    latch: Latch,
    last_tap: Option<Instant>,
    press: Option<ModifierPress>,
    host_down: bool,
    /// A key or click happened since this modifier went down on the host.
    used: bool,
    /// Send `VK_MENU_MASK` right before the next host release.
    mask_on_release: bool,
    /// Host press sequence number; releases go in reverse press order like real fingers.
    down_seq: u64,
}

#[derive(Clone, Copy, Debug)]
struct HeldKey {
    slot: KeySlot,
    vk: u16,
    next_repeat: Instant,
    /// Re-armed every frame the ray is still on the same key while the trigger is held.
    touched: bool,
}

#[derive(Debug, Default)]
pub struct VirtualKeyboard {
    mods: [ModifierState; 4],
    keys: [Option<HeldKey>; HANDS],
    pointer_buttons_down: u8,
    next_seq: u64,
}

fn push(out: &mut Vec<OverlayClientPacket>, vk: u16, pressed: bool) {
    out.push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey { vk, pressed }));
}

impl VirtualKeyboard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn indicator(&self, m: Modifier) -> ModifierIndicator {
        let s = &self.mods[m.idx()];
        if s.latch == Latch::Locked {
            ModifierIndicator::Locked
        } else if s.host_down {
            ModifierIndicator::Active
        } else {
            ModifierIndicator::Off
        }
    }

    pub fn latch(&self, m: Modifier) -> Latch {
        self.mods[m.idx()].latch
    }

    pub fn is_down(&self, m: Modifier) -> bool {
        self.mods[m.idx()].host_down
    }

    pub fn indicator_hash(&self) -> u64 {
        Modifier::ALL
            .iter()
            .enumerate()
            .fold(0, |acc, (i, &m)| acc | ((self.indicator(m) as u64) << (i * 2)))
    }

    /// Brings host modifier state in line with latches and holds.
    fn sync(&mut self, out: &mut Vec<OverlayClientPacket>) {
        for m in Modifier::ALL {
            let s = &mut self.mods[m.idx()];
            if !s.host_down && (s.latch != Latch::Off || s.press.is_some()) {
                self.next_seq += 1;
                s.down_seq = self.next_seq;
                s.host_down = true;
                s.used = false;
                s.mask_on_release = false;
                push(out, m.vk(), true);
            }
        }
        let mut release_order = Modifier::ALL;
        release_order.sort_by_key(|m| std::cmp::Reverse(self.mods[m.idx()].down_seq));
        for m in release_order {
            let s = &mut self.mods[m.idx()];
            if s.host_down && s.latch == Latch::Off && s.press.is_none() {
                if std::mem::take(&mut s.mask_on_release) {
                    push(out, VK_MENU_MASK, true);
                    push(out, VK_MENU_MASK, false);
                }
                s.host_down = false;
                s.used = false;
                push(out, m.vk(), false);
            }
        }
    }

    /// A key or mouse button went down: every active modifier now applies to it.
    fn begin_action(&mut self) {
        for s in &mut self.mods {
            if s.host_down {
                s.used = true;
                if let Some(p) = &mut s.press {
                    p.used = true;
                }
            }
        }
    }

    /// A key or mouse button went up: one-shot modifiers are consumed once nothing is pressed.
    fn end_action(&mut self, out: &mut Vec<OverlayClientPacket>) {
        if self.keys.iter().any(Option::is_some) || self.pointer_buttons_down > 0 {
            return;
        }
        for s in &mut self.mods {
            if s.latch == Latch::OneShot && s.used {
                s.latch = Latch::Off;
                s.last_tap = None;
            }
        }
        self.sync(out);
    }

    /// Trigger pressed on a modifier key: it goes down on the host immediately.
    pub fn press_modifier(
        &mut self,
        out: &mut Vec<OverlayClientPacket>,
        now: Instant,
        hand: usize,
        m: Modifier,
    ) {
        let s = &mut self.mods[m.idx()];
        if s.press.is_some() {
            return;
        }
        s.press = Some(ModifierPress {
            hand,
            pressed_at: now,
            used: false,
        });
        self.sync(out);
    }

    fn apply_tap(&mut self, now: Instant, m: Modifier) {
        let s = &mut self.mods[m.idx()];
        let double = s
            .last_tap
            .is_some_and(|t| now.saturating_duration_since(t) <= DOUBLE_TAP_WINDOW);
        match s.latch {
            Latch::Off => {
                s.latch = Latch::OneShot;
                s.last_tap = Some(now);
            }
            Latch::OneShot if double && m == Modifier::Win && !s.used => {
                // Bare Win press-release: opens the Start menu like a physical Win tap.
                s.latch = Latch::Off;
                s.last_tap = None;
            }
            Latch::OneShot if double => {
                s.latch = Latch::Locked;
                s.last_tap = None;
            }
            Latch::OneShot | Latch::Locked => {
                // Cancelled by the user: no Start menu / menu bar side effect.
                s.mask_on_release = m.needs_mask() && !s.used;
                s.latch = Latch::Off;
                s.last_tap = None;
            }
        }
    }

    fn release_modifier_press(&mut self, now: Instant, m: Modifier) {
        let Some(press) = self.mods[m.idx()].press.take() else {
            return;
        };
        let held = press.used || now.saturating_duration_since(press.pressed_at) >= MODIFIER_HOLD_THRESHOLD;
        if held {
            // Plain hold: released together with the trigger, exactly like a physical key.
            let s = &mut self.mods[m.idx()];
            s.latch = Latch::Off;
            s.last_tap = None;
        } else {
            self.apply_tap(now, m);
        }
    }

    /// Instant tap of a modifier (no pointer hold involved).
    pub fn tap_modifier(&mut self, out: &mut Vec<OverlayClientPacket>, now: Instant, m: Modifier) {
        self.apply_tap(now, m);
        self.sync(out);
    }

    /// Trigger pressed on a regular key: key-down now, key-up on trigger release / slide-off.
    pub fn press_key(
        &mut self,
        out: &mut Vec<OverlayClientPacket>,
        now: Instant,
        hand: usize,
        slot: KeySlot,
        vk: u16,
    ) {
        self.release_key(out, hand);
        self.begin_action();
        push(out, vk, true);
        self.keys[hand] = Some(HeldKey {
            slot,
            vk,
            next_repeat: now + KEY_REPEAT_DELAY,
            touched: true,
        });
    }

    /// Ray is still on `slot` with the trigger held: keeps the key down and auto-repeats.
    pub fn continue_key(
        &mut self,
        out: &mut Vec<OverlayClientPacket>,
        now: Instant,
        hand: usize,
        slot: KeySlot,
    ) {
        if let Some(key) = &mut self.keys[hand]
            && key.slot == slot
        {
            key.touched = true;
            if now >= key.next_repeat {
                push(out, key.vk, true);
                key.next_repeat = now + KEY_REPEAT_INTERVAL;
            }
        }
    }

    /// Instant press+release of a regular key (applies active modifiers, consumes one-shots).
    pub fn tap_key(&mut self, out: &mut Vec<OverlayClientPacket>, vk: u16) {
        self.begin_action();
        push(out, vk, true);
        push(out, vk, false);
        self.end_action(out);
    }

    fn release_key(&mut self, out: &mut Vec<OverlayClientPacket>, hand: usize) {
        if let Some(key) = self.keys[hand].take() {
            push(out, key.vk, false);
            self.end_action(out);
        }
    }

    /// Releases keys held on one key surface (for example when only the numpad closes while the
    /// keyboard stays open). Modifiers stay active while another key surface remains usable.
    pub fn release_surface(&mut self, out: &mut Vec<OverlayClientPacket>, surface: KeySurface) {
        for hand in 0..HANDS {
            if let Some(key) = self.keys[hand]
                && key.slot.surface == surface
            {
                self.release_key(out, hand);
            }
        }
    }

    /// Per input frame for `hand`, before UI hit testing. Releases this hand's key when the
    /// trigger is up or the ray left the key last frame, and its modifier press on trigger release.
    pub fn begin_frame(
        &mut self,
        out: &mut Vec<OverlayClientPacket>,
        now: Instant,
        hand: usize,
        trigger_held: bool,
    ) {
        if let Some(key) = &mut self.keys[hand] {
            if trigger_held && key.touched {
                key.touched = false;
            } else {
                self.release_key(out, hand);
            }
        }
        if !trigger_held {
            for m in Modifier::ALL {
                if self.mods[m.idx()].press.is_some_and(|p| p.hand == hand) {
                    self.release_modifier_press(now, m);
                }
            }
            self.sync(out);
        }
    }

    /// A desktop mouse button went down / up (Shift+click, Ctrl+click, ...).
    pub fn pointer_button(&mut self, out: &mut Vec<OverlayClientPacket>, pressed: bool) {
        if pressed {
            self.pointer_buttons_down = self.pointer_buttons_down.saturating_add(1);
            self.begin_action();
        } else if self.pointer_buttons_down > 0 {
            self.pointer_buttons_down -= 1;
            self.end_action(out);
        }
    }

    /// Releases everything on the host (keyboard closed, overlay hidden).
    pub fn release_all(&mut self, out: &mut Vec<OverlayClientPacket>) {
        self.pointer_buttons_down = 0;
        for key in self.keys.iter_mut().filter_map(Option::take) {
            push(out, key.vk, false);
        }
        for m in Modifier::ALL {
            let s = &mut self.mods[m.idx()];
            if s.host_down && m.needs_mask() && !s.used {
                s.mask_on_release = true;
            }
            s.latch = Latch::Off;
            s.last_tap = None;
            s.press = None;
        }
        self.sync(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHIFT: u16 = 0x10;
    const CTRL: u16 = 0x11;
    const ALT: u16 = 0x12;
    const WIN: u16 = 0x5B;
    const A: KeySlot = KeySlot {
        surface: KeySurface::Keyboard,
        button: 1,
    };
    const TAB: KeySlot = KeySlot {
        surface: KeySurface::Keyboard,
        button: 2,
    };

    fn events(out: &mut Vec<OverlayClientPacket>) -> Vec<(u16, bool)> {
        out.drain(..)
            .map(|p| match p {
                OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey { vk, pressed }) => (vk, pressed),
                other => panic!("unexpected packet {other:?}"),
            })
            .collect()
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// Short trigger press+release on a modifier key.
    fn tap(kb: &mut VirtualKeyboard, out: &mut Vec<OverlayClientPacket>, t: Instant, m: Modifier) {
        kb.press_modifier(out, t, 1, m);
        kb.begin_frame(out, t + ms(50), 1, false);
    }

    #[test]
    fn key_mirrors_trigger_and_repeats_key_down_only() {
        let mut kb = VirtualKeyboard::new();
        let mut out = Vec::new();
        let t = Instant::now();
        kb.press_key(&mut out, t, 1, A, 0x41);
        assert_eq!(events(&mut out), vec![(0x41, true)]);
        kb.begin_frame(&mut out, t + ms(10), 1, true);
        kb.continue_key(&mut out, t + ms(10), 1, A);
        assert!(events(&mut out).is_empty(), "held key stays down without repeat before delay");
        kb.begin_frame(&mut out, t + KEY_REPEAT_DELAY, 1, true);
        kb.continue_key(&mut out, t + KEY_REPEAT_DELAY, 1, A);
        assert_eq!(events(&mut out), vec![(0x41, true)], "typematic repeat is key-down only");
        kb.begin_frame(&mut out, t + KEY_REPEAT_DELAY + ms(5), 1, false);
        assert_eq!(events(&mut out), vec![(0x41, false)]);
    }

    #[test]
    fn sliding_off_a_key_releases_it() {
        let mut kb = VirtualKeyboard::new();
        let mut out = Vec::new();
        let t = Instant::now();
        kb.press_key(&mut out, t, 1, A, 0x41);
        kb.begin_frame(&mut out, t + ms(10), 1, true);
        // Ray is now on another button: no continue_key for A this frame.
        kb.begin_frame(&mut out, t + ms(20), 1, true);
        assert_eq!(events(&mut out), vec![(0x41, true), (0x41, false)]);
    }

    #[test]
    fn modifier_tap_is_held_on_host_until_next_key_finishes() {
        let mut kb = VirtualKeyboard::new();
        let mut out = Vec::new();
        let t = Instant::now();
        tap(&mut kb, &mut out, t, Modifier::Shift);
        assert_eq!(events(&mut out), vec![(SHIFT, true)], "Shift is really down (Shift-hover UIs)");
        assert_eq!(kb.indicator(Modifier::Shift), ModifierIndicator::Active);
        kb.press_key(&mut out, t + ms(500), 1, A, 0x41);
        kb.begin_frame(&mut out, t + ms(560), 1, false);
        assert_eq!(events(&mut out), vec![(0x41, true), (0x41, false), (SHIFT, false)]);
        assert_eq!(kb.indicator(Modifier::Shift), ModifierIndicator::Off);
    }

    #[test]
    fn one_shot_modifier_applies_to_click_and_releases_after_mouse_up() {
        let mut kb = VirtualKeyboard::new();
        let mut out = Vec::new();
        let t = Instant::now();
        tap(&mut kb, &mut out, t, Modifier::Ctrl);
        events(&mut out);
        kb.pointer_button(&mut out, true);
        assert!(events(&mut out).is_empty(), "Ctrl stays down through the click");
        kb.pointer_button(&mut out, false);
        assert_eq!(events(&mut out), vec![(CTRL, false)]);
    }

    #[test]
    fn double_tap_locks_and_alt_tab_cycles_until_unlocked() {
        let mut kb = VirtualKeyboard::new();
        let mut out = Vec::new();
        let t = Instant::now();
        tap(&mut kb, &mut out, t, Modifier::Alt);
        tap(&mut kb, &mut out, t + ms(150), Modifier::Alt);
        assert_eq!(kb.latch(Modifier::Alt), Latch::Locked);
        assert_eq!(events(&mut out), vec![(ALT, true)]);
        for i in 0..3 {
            let ti = t + ms(400 + i * 200);
            kb.press_key(&mut out, ti, 1, TAB, 0x09);
            kb.begin_frame(&mut out, ti + ms(50), 1, false);
        }
        assert_eq!(events(&mut out).len(), 6, "Alt stays down across Tab presses");
        tap(&mut kb, &mut out, t + ms(1500), Modifier::Alt);
        assert_eq!(events(&mut out), vec![(ALT, false)], "used Alt releases without mask");
    }

    #[test]
    fn hold_modifier_with_one_hand_while_other_hand_types() {
        let mut kb = VirtualKeyboard::new();
        let mut out = Vec::new();
        let t = Instant::now();
        kb.press_modifier(&mut out, t, 0, Modifier::Alt);
        kb.begin_frame(&mut out, t + ms(30), 0, true);
        kb.press_key(&mut out, t + ms(100), 1, TAB, 0x09);
        kb.begin_frame(&mut out, t + ms(150), 1, false);
        kb.press_key(&mut out, t + ms(250), 1, TAB, 0x09);
        kb.begin_frame(&mut out, t + ms(300), 1, false);
        // Short overall, but used while held -> plain hold, released with the trigger.
        kb.begin_frame(&mut out, t + ms(350), 0, false);
        assert_eq!(
            events(&mut out),
            vec![
                (ALT, true),
                (0x09, true),
                (0x09, false),
                (0x09, true),
                (0x09, false),
                (ALT, false),
            ]
        );
        assert_eq!(kb.latch(Modifier::Alt), Latch::Off);
    }

    #[test]
    fn long_press_alone_is_a_plain_hold() {
        let mut kb = VirtualKeyboard::new();
        let mut out = Vec::new();
        let t = Instant::now();
        kb.press_modifier(&mut out, t, 1, Modifier::Shift);
        kb.begin_frame(&mut out, t + MODIFIER_HOLD_THRESHOLD, 1, false);
        assert_eq!(events(&mut out), vec![(SHIFT, true), (SHIFT, false)]);
        assert_eq!(kb.latch(Modifier::Shift), Latch::Off);
    }

    #[test]
    fn win_double_tap_opens_start_and_cancel_is_masked() {
        let mut kb = VirtualKeyboard::new();
        let mut out = Vec::new();
        let t = Instant::now();
        tap(&mut kb, &mut out, t, Modifier::Win);
        tap(&mut kb, &mut out, t + ms(150), Modifier::Win);
        assert_eq!(events(&mut out), vec![(WIN, true), (WIN, false)], "bare Win -> Start menu");

        tap(&mut kb, &mut out, t + ms(2000), Modifier::Win);
        tap(&mut kb, &mut out, t + ms(3000), Modifier::Win);
        assert_eq!(
            events(&mut out),
            vec![(WIN, true), (VK_MENU_MASK, true), (VK_MENU_MASK, false), (WIN, false)],
            "cancelled Win must not open Start"
        );
    }

    #[test]
    fn win_shift_s_chord_from_taps() {
        let mut kb = VirtualKeyboard::new();
        let mut out = Vec::new();
        let t = Instant::now();
        tap(&mut kb, &mut out, t, Modifier::Win);
        tap(&mut kb, &mut out, t + ms(500), Modifier::Shift);
        kb.tap_key(&mut out, 0x53);
        assert_eq!(
            events(&mut out),
            vec![
                (WIN, true),
                (SHIFT, true),
                (0x53, true),
                (0x53, false),
                (SHIFT, false),
                (WIN, false),
            ]
        );
    }

    #[test]
    fn release_all_frees_keys_and_masks_unused_alt() {
        let mut kb = VirtualKeyboard::new();
        let mut out = Vec::new();
        let t = Instant::now();
        tap(&mut kb, &mut out, t, Modifier::Alt);
        kb.press_modifier(&mut out, t + ms(500), 0, Modifier::Shift);
        kb.press_key(&mut out, t + ms(600), 1, A, 0x41);
        events(&mut out);
        kb.release_all(&mut out);
        let ev = events(&mut out);
        assert_eq!(ev, vec![(0x41, false), (SHIFT, false), (ALT, false)]);
        // Alt was used by the A press, so no mask; nothing left down.
        assert!(Modifier::ALL.iter().all(|&m| !kb.is_down(m)));

        tap(&mut kb, &mut out, t + ms(2000), Modifier::Alt);
        events(&mut out);
        kb.release_all(&mut out);
        assert_eq!(
            events(&mut out),
            vec![(VK_MENU_MASK, true), (VK_MENU_MASK, false), (ALT, false)]
        );
    }
}
