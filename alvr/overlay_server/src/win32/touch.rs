use crate::traits::DesktopTouchEvent;
use alvr_common::anyhow::{Context, Result};
use std::{collections::BTreeMap, thread, time::Duration};
use windows::Win32::{
    Foundation::{ERROR_NOT_READY, POINT},
    UI::{
        Input::Pointer::{
            InitializeTouchInjection, InjectTouchInput, POINTER_FLAG_DOWN, POINTER_FLAG_INCONTACT,
            POINTER_FLAG_INRANGE, POINTER_FLAG_UP, POINTER_FLAG_UPDATE, POINTER_FLAGS,
            POINTER_INFO, POINTER_TOUCH_INFO, TOUCH_FEEDBACK_DEFAULT,
        },
        WindowsAndMessaging::PT_TOUCH,
    },
};

const MAX_CONTACTS: u32 = 10;
const NOT_READY_RETRIES: u32 = 5;

/// Injects finger contacts through the Windows touch injection API.
///
/// Every injected frame has to describe all fingers currently down, so their positions are tracked
/// here. Remaining contacts are lifted on drop.
#[derive(Default)]
pub struct TouchInjector {
    initialized: bool,
    contacts: BTreeMap<u32, (i32, i32)>,
}

impl TouchInjector {
    pub fn inject(&mut self, event: DesktopTouchEvent) -> Result<()> {
        match event {
            DesktopTouchEvent::Down { contact, position } => {
                if !self.initialized {
                    unsafe { InitializeTouchInjection(MAX_CONTACTS, TOUCH_FEEDBACK_DEFAULT) }
                        .context("InitializeTouchInjection failed")?;
                    self.initialized = true;
                }
                // The end of the previous press got lost.
                if self.contacts.contains_key(&contact) {
                    self.lift_all()?;
                }
                self.contacts.insert(contact, position);
                self.send_frame(|id| {
                    if id == contact {
                        POINTER_FLAG_INRANGE | POINTER_FLAG_INCONTACT | POINTER_FLAG_DOWN
                    } else {
                        resting()
                    }
                })
            }
            DesktopTouchEvent::Move { contact, position } => {
                // Already ended, e.g. cancelled by Windows.
                let Some(current) = self.contacts.get_mut(&contact) else {
                    return Ok(());
                };
                *current = position;
                self.send_frame(|_| resting())
            }
            DesktopTouchEvent::Up { contact } => {
                if !self.contacts.contains_key(&contact) {
                    return Ok(());
                }
                let result = self.send_frame(|id| {
                    if id == contact {
                        POINTER_FLAG_UP
                    } else {
                        resting()
                    }
                });
                self.contacts.remove(&contact);
                result
            }
        }
    }

    pub fn lift_all(&mut self) -> Result<()> {
        if self.contacts.is_empty() {
            return Ok(());
        }
        let result = self.send_frame(|_| POINTER_FLAG_UP);
        self.contacts.clear();
        result
    }

    fn send_frame(&mut self, flags: impl Fn(u32) -> POINTER_FLAGS) -> Result<()> {
        let frame: Vec<_> = self
            .contacts
            .iter()
            .map(|(&id, &(x, y))| POINTER_TOUCH_INFO {
                pointerInfo: POINTER_INFO {
                    pointerType: PT_TOUCH,
                    pointerId: id,
                    pointerFlags: flags(id),
                    ptPixelLocation: POINT { x, y },
                    ..Default::default()
                },
                ..Default::default()
            })
            .collect();

        let mut attempt = 0;
        let result = loop {
            match unsafe { InjectTouchInput(&frame) } {
                // Frames less than 0.1 ms apart are refused without affecting the contacts.
                Err(e)
                    if e.code() == ERROR_NOT_READY.to_hresult() && attempt < NOT_READY_RETRIES =>
                {
                    attempt += 1;
                    thread::sleep(Duration::from_millis(1));
                }
                result => break result,
            }
        };
        if result.is_err() {
            // Windows cancels every contact of a rejected frame.
            self.contacts.clear();
        }
        result.context("InjectTouchInput failed")
    }
}

impl Drop for TouchInjector {
    fn drop(&mut self) {
        if let Err(e) = self.lift_all() {
            alvr_common::warn!("Lifting remaining touches failed: {e:#}");
        }
    }
}

fn resting() -> POINTER_FLAGS {
    POINTER_FLAG_INRANGE | POINTER_FLAG_INCONTACT | POINTER_FLAG_UPDATE
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::RefCell, time::Instant};
    use windows::{
        Win32::{
            Foundation::{HWND, LPARAM, LRESULT, WPARAM},
            UI::{
                HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetThreadDpiAwarenessContext},
                WindowsAndMessaging::{
                    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, MSG,
                    PM_REMOVE, PeekMessageW, RegisterClassW, WM_CONTEXTMENU, WM_POINTERDOWN,
                    WM_POINTERUP, WNDCLASSW, WS_EX_NOACTIVATE, WS_EX_TOPMOST, WS_POPUP, WS_VISIBLE,
                },
            },
        },
        core::w,
    };

    thread_local! {
        static RECEIVED: RefCell<Vec<(u32, (i32, i32))>> = const { RefCell::new(Vec::new()) };
    }

    unsafe extern "system" fn record(hwnd: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
        if matches!(msg, WM_POINTERDOWN | WM_POINTERUP | WM_CONTEXTMENU) {
            let position = (l.0 as i16 as i32, (l.0 >> 16) as i16 as i32);
            RECEIVED.with_borrow_mut(|r| r.push((msg, position)));
            if msg == WM_CONTEXTMENU {
                return LRESULT(0);
            }
        }
        unsafe { DefWindowProcW(hwnd, msg, w, l) }
    }

    fn pump(duration: Duration) {
        let end = Instant::now() + duration;
        let mut msg = MSG::default();
        while Instant::now() < end {
            while unsafe { PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE) }.as_bool() {
                unsafe { DispatchMessageW(&msg) };
            }
            thread::sleep(Duration::from_millis(2));
        }
    }

    /// Briefly shows a small window on the primary monitor and touches it with two fingers.
    #[test]
    #[ignore = "injects real touch input into the desktop"]
    fn windows_delivers_taps_and_long_presses_to_the_touched_window() {
        unsafe {
            SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            RegisterClassW(&WNDCLASSW {
                lpfnWndProc: Some(record),
                lpszClassName: w!("alvr_touch_test"),
                ..Default::default()
            });
        }
        let hwnd = unsafe {
            CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_NOACTIVATE,
                w!("alvr_touch_test"),
                w!("ALVR touch test"),
                WS_POPUP | WS_VISIBLE,
                100,
                100,
                300,
                300,
                None,
                None,
                None,
                None,
            )
        }
        .unwrap();
        pump(Duration::from_millis(200));

        let (a, b) = ((180, 200), (320, 300));
        let mut touch = TouchInjector::default();
        touch.inject(DesktopTouchEvent::Down { contact: 0, position: a }).unwrap();
        touch.inject(DesktopTouchEvent::Down { contact: 1, position: b }).unwrap();
        pump(Duration::from_millis(40));
        touch.inject(DesktopTouchEvent::Up { contact: 1 }).unwrap();
        touch.inject(DesktopTouchEvent::Up { contact: 0 }).unwrap();
        pump(Duration::from_millis(600));
        let taps = RECEIVED.take();

        touch.inject(DesktopTouchEvent::Down { contact: 0, position: a }).unwrap();
        for _ in 0..50 {
            pump(Duration::from_millis(30));
            touch.inject(DesktopTouchEvent::Move { contact: 0, position: a }).unwrap();
        }
        drop(touch);
        pump(Duration::from_millis(300));
        let long_press = RECEIVED.take();
        unsafe { DestroyWindow(hwnd) }.unwrap();

        assert_eq!(
            taps,
            [(WM_POINTERDOWN, a), (WM_POINTERDOWN, b), (WM_POINTERUP, b), (WM_POINTERUP, a)]
        );
        let kinds: Vec<_> = long_press.iter().map(|(msg, _)| *msg).collect();
        assert!(kinds.contains(&WM_POINTERUP), "dropping lifts the finger: {long_press:?}");
        assert!(kinds.contains(&WM_CONTEXTMENU), "long press right-clicks: {long_press:?}");
    }
}