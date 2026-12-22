use crate::{
    traits::{DesktopTouchEvent, InputInjector},
    win32::touch::TouchInjector,
};
use alvr_common::anyhow::Result;
use alvr_overlay_protocol::{MouseButton, OverlayKeyEvent, OverlayPointerEvent};
use windows::Win32::UI::{
    Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBD_EVENT_FLAGS, KEYBDINPUT,
        KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, MAPVK_VK_TO_VSC,
        MOUSE_EVENT_FLAGS, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_HWHEEL, MOUSEEVENTF_LEFTDOWN,
        MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE,
        MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL,
        MOUSEEVENTF_XDOWN, MOUSEEVENTF_XUP, MOUSEINPUT, MapVirtualKeyW, SendInput, VIRTUAL_KEY,
    },
    WindowsAndMessaging::{
        GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
        SM_YVIRTUALSCREEN,
    },
};

const XBUTTON1: u32 = 0x0001;
const XBUTTON2: u32 = 0x0002;
const WHEEL_DELTA: f32 = 120.0;

/// Injects OS mouse/keyboard input via `SendInput` and finger contacts via touch injection. Keys currently held down (e.g. a held Win key)
/// are tracked so they are released when the overlay session ends instead of sticking on the host.
pub struct Win32InputInjector {
    held_keys: Vec<u16>,
    touch: TouchInjector,
}

impl Default for Win32InputInjector {
    fn default() -> Self {
        Self::new()
    }
}

impl Win32InputInjector {
    pub fn new() -> Self {
        Self {
            held_keys: Vec::new(),
            touch: TouchInjector::default(),
        }
    }

    /// Ends every finger contact, for when another injector takes over.
    pub fn lift_touches(&mut self) -> Result<()> {
        self.touch.lift_all()
    }

    /// Hands over ownership of keys currently held down without releasing them on the host
    /// (used when another injector takes over and becomes responsible for the release).
    pub fn take_held_keys(&mut self) -> Vec<u16> {
        std::mem::take(&mut self.held_keys)
    }

    /// Re-adopts keys whose ownership could not be handed over (see `take_held_keys`).
    pub fn restore_held_keys(&mut self, keys: Vec<u16>) {
        for vk in keys {
            if !self.held_keys.contains(&vk) {
                self.held_keys.push(vk);
            }
        }
    }
}

impl Drop for Win32InputInjector {
    fn drop(&mut self) {
        for vk in std::mem::take(&mut self.held_keys).into_iter().rev() {
            send_inputs(&[vk_input(vk, false)]);
        }
    }
}

fn vk_input(vk: u16, pressed: bool) -> INPUT {
    let mut flags = if pressed {
        KEYBD_EVENT_FLAGS(0)
    } else {
        KEYEVENTF_KEYUP
    };
    if is_extended_vk(vk) {
        flags |= KEYEVENTF_EXTENDEDKEY;
    }
    let scan = unsafe { MapVirtualKeyW(vk as u32, MAPVK_VK_TO_VSC) } as u16;
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: VIRTUAL_KEY(vk),
                wScan: scan,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

fn is_extended_vk(vk: u16) -> bool {
    matches!(
        vk,
        0x21..=0x28 // PgUp, PgDn, End, Home, Left, Up, Right, Down
        | 0x2C // PrintScreen
        | 0x2D // Insert
        | 0x2E // Delete
        | 0x5B..=0x5D // LWin, RWin, Apps/Menu
        | 0x6F // Numpad Divide
        | 0x90 // NumLock
        | 0xA3 // RControl
        | 0xA5 // RMenu/RAlt
    )
}

fn uv_to_virtual_desktop_abs(uv_x: f32, uv_y: f32, target_rect: (i32, i32, u32, u32)) -> (i32, i32) {
    let (rx, ry, rw, rh) = target_rect;
    let px = rx as f32 + uv_x.clamp(0.0, 1.0) * (rw.saturating_sub(1) as f32);
    let py = ry as f32 + uv_y.clamp(0.0, 1.0) * (rh.saturating_sub(1) as f32);

    let vx = unsafe { GetSystemMetrics(SM_XVIRTUALSCREEN) } as f32;
    let vy = unsafe { GetSystemMetrics(SM_YVIRTUALSCREEN) } as f32;
    let vw = unsafe { GetSystemMetrics(SM_CXVIRTUALSCREEN) }.max(1) as f32;
    let vh = unsafe { GetSystemMetrics(SM_CYVIRTUALSCREEN) }.max(1) as f32;

    let norm_x = (((px - vx) / (vw - 1.0).max(1.0)) * 65535.0)
        .round()
        .clamp(0.0, 65535.0) as i32;
    let norm_y = (((py - vy) / (vh - 1.0).max(1.0)) * 65535.0)
        .round()
        .clamp(0.0, 65535.0) as i32;

    (norm_x, norm_y)
}

fn send_inputs(inputs: &[INPUT]) {
    if inputs.is_empty() {
        return;
    }
    unsafe {
        SendInput(inputs, std::mem::size_of::<INPUT>() as i32);
    }
}

impl InputInjector for Win32InputInjector {
    fn inject_pointer(
        &mut self,
        event: OverlayPointerEvent,
        target_desktop_rect: (i32, i32, u32, u32),
    ) -> Result<()> {
        match event {
            OverlayPointerEvent::Move { uv, .. } => {
                let (dx, dy) = uv_to_virtual_desktop_abs(uv.x, uv.y, target_desktop_rect);
                let input = INPUT {
                    r#type: INPUT_MOUSE,
                    Anonymous: INPUT_0 {
                        mi: MOUSEINPUT {
                            dx,
                            dy,
                            mouseData: 0,
                            dwFlags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                            time: 0,
                            dwExtraInfo: 0,
                        },
                    },
                };
                send_inputs(&[input]);
            }
            OverlayPointerEvent::Button {
                uv,
                button,
                pressed,
                ..
            } => {
                let (dx, dy) = uv_to_virtual_desktop_abs(uv.x, uv.y, target_desktop_rect);
                let (btn_flag, mouse_data): (MOUSE_EVENT_FLAGS, u32) = match (button, pressed) {
                    (MouseButton::Left, true) => (MOUSEEVENTF_LEFTDOWN, 0),
                    (MouseButton::Left, false) => (MOUSEEVENTF_LEFTUP, 0),
                    (MouseButton::Right, true) => (MOUSEEVENTF_RIGHTDOWN, 0),
                    (MouseButton::Right, false) => (MOUSEEVENTF_RIGHTUP, 0),
                    (MouseButton::Middle, true) => (MOUSEEVENTF_MIDDLEDOWN, 0),
                    (MouseButton::Middle, false) => (MOUSEEVENTF_MIDDLEUP, 0),
                    (MouseButton::Back, true) => (MOUSEEVENTF_XDOWN, XBUTTON1),
                    (MouseButton::Back, false) => (MOUSEEVENTF_XUP, XBUTTON1),
                    (MouseButton::Forward, true) => (MOUSEEVENTF_XDOWN, XBUTTON2),
                    (MouseButton::Forward, false) => (MOUSEEVENTF_XUP, XBUTTON2),
                };

                let inputs = [
                    INPUT {
                        r#type: INPUT_MOUSE,
                        Anonymous: INPUT_0 {
                            mi: MOUSEINPUT {
                                dx,
                                dy,
                                mouseData: 0,
                                dwFlags: MOUSEEVENTF_MOVE
                                    | MOUSEEVENTF_ABSOLUTE
                                    | MOUSEEVENTF_VIRTUALDESK,
                                time: 0,
                                dwExtraInfo: 0,
                            },
                        },
                    },
                    INPUT {
                        r#type: INPUT_MOUSE,
                        Anonymous: INPUT_0 {
                            mi: MOUSEINPUT {
                                dx,
                                dy,
                                mouseData: mouse_data,
                                dwFlags: btn_flag,
                                time: 0,
                                dwExtraInfo: 0,
                            },
                        },
                    },
                ];
                send_inputs(&inputs);
            }
            OverlayPointerEvent::Scroll {
                uv,
                delta_x,
                delta_y,
                ..
            } => {
                let (dx, dy) = uv_to_virtual_desktop_abs(uv.x, uv.y, target_desktop_rect);
                let mut inputs = vec![INPUT {
                    r#type: INPUT_MOUSE,
                    Anonymous: INPUT_0 {
                        mi: MOUSEINPUT {
                            dx,
                            dy,
                            mouseData: 0,
                            dwFlags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                            time: 0,
                            dwExtraInfo: 0,
                        },
                    },
                }];

                if delta_y.abs() > 1e-4 {
                    let wheel = (delta_y * WHEEL_DELTA).round() as i32;
                    inputs.push(INPUT {
                        r#type: INPUT_MOUSE,
                        Anonymous: INPUT_0 {
                            mi: MOUSEINPUT {
                                dx: 0,
                                dy: 0,
                                mouseData: wheel as u32,
                                dwFlags: MOUSEEVENTF_WHEEL,
                                time: 0,
                                dwExtraInfo: 0,
                            },
                        },
                    });
                }
                if delta_x.abs() > 1e-4 {
                    let hwheel = (delta_x * WHEEL_DELTA).round() as i32;
                    inputs.push(INPUT {
                        r#type: INPUT_MOUSE,
                        Anonymous: INPUT_0 {
                            mi: MOUSEINPUT {
                                dx: 0,
                                dy: 0,
                                mouseData: hwheel as u32,
                                dwFlags: MOUSEEVENTF_HWHEEL,
                                time: 0,
                                dwExtraInfo: 0,
                            },
                        },
                    });
                }
                send_inputs(&inputs);
            }
        }
        Ok(())
    }

    fn inject_touch(&mut self, event: DesktopTouchEvent) -> Result<()> {
        self.touch.inject(event)
    }

    fn inject_key(&mut self, event: OverlayKeyEvent) -> Result<()> {
        match event {
            OverlayKeyEvent::VirtualKey { vk, pressed } => {
                if pressed {
                    if !self.held_keys.contains(&vk) {
                        self.held_keys.push(vk);
                    }
                } else {
                    self.held_keys.retain(|&k| k != vk);
                }
                send_inputs(&[vk_input(vk, pressed)]);
            }
            OverlayKeyEvent::UnicodeChar(ch) => {
                let mut utf16 = [0u16; 2];
                let encoded = ch.encode_utf16(&mut utf16);
                let mut inputs = Vec::with_capacity(encoded.len() * 2);
                for &unit in encoded.iter() {
                    inputs.push(INPUT {
                        r#type: INPUT_KEYBOARD,
                        Anonymous: INPUT_0 {
                            ki: KEYBDINPUT {
                                wVk: VIRTUAL_KEY(0),
                                wScan: unit,
                                dwFlags: KEYEVENTF_UNICODE,
                                time: 0,
                                dwExtraInfo: 0,
                            },
                        },
                    });
                    inputs.push(INPUT {
                        r#type: INPUT_KEYBOARD,
                        Anonymous: INPUT_0 {
                            ki: KEYBDINPUT {
                                wVk: VIRTUAL_KEY(0),
                                wScan: unit,
                                dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                                time: 0,
                                dwExtraInfo: 0,
                            },
                        },
                    });
                }
                send_inputs(&inputs);
            }
            OverlayKeyEvent::Text(text) => {
                for ch in text.chars() {
                    self.inject_key(OverlayKeyEvent::UnicodeChar(ch))?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_keys_hand_over_and_restore_without_duplicates() {
        let mut inj = Win32InputInjector::new();
        inj.held_keys = vec![0x5B, 0x10];
        let taken = inj.take_held_keys();
        assert_eq!(taken, vec![0x5B, 0x10]);
        assert!(inj.held_keys.is_empty(), "handed-over keys are no longer released on drop");

        inj.held_keys.push(0x10);
        inj.restore_held_keys(taken);
        assert_eq!(inj.held_keys, vec![0x10, 0x5B]);

        // Leave nothing held so dropping the injector does not inject real key-ups.
        inj.take_held_keys();
    }
}