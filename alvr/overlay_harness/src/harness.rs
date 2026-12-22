//! Front-end independent harness state: drives `OverlayManager` with a fake server and records
//! what happened so an agent can query it. The OpenXR loop only supplies poses/buttons and draws.

use crate::{
    fake_server::FakeServer,
    test_pattern::{PointerMarks, render_atlas},
};
use alvr_common::{
    Pose,
    glam::{Quat, UVec2, Vec3},
};
use alvr_overlay_client::{
    HandOverlayInput, OverlayManager, RenderOverlayPanel, RenderUiSurface, UiFeedbackEvent,
    UiSoundEvent, UiSurfaceKind, ui_canvas::UiCanvas,
};
use alvr_overlay_protocol::{
    MouseButton, OverlayClientPacket, OverlayKeyEvent, OverlayPointerEvent, OverlayServerPacket,
    OverlayTouchEvent,
};
use serde::Serialize;
use std::{path::PathBuf, time::Instant};

/// A UI surface as last submitted, with its world pose (for aiming at buttons).
#[derive(Clone, Serialize)]
pub struct SurfaceState {
    pub kind: UiSurfaceKind,
    pub center: [f32; 3],
    pub orientation: [f32; 4],
    pub size_m: [f32; 2],
    pub opacity: f32,
}

#[derive(Clone, Serialize)]
pub struct PanelState {
    pub id: u32,
    pub center: [f32; 3],
    pub orientation: [f32; 4],
    pub size_m: [f32; 2],
    pub curved: bool,
    pub opacity: f32,
    pub brightness: f32,
    pub hovered: bool,
}

pub struct Harness {
    pub manager: OverlayManager,
    pub server: FakeServer,
    pub marks: PointerMarks,
    /// Set when the atlas content changed and must be re-uploaded.
    pub atlas_dirty: bool,
    pub surfaces: Vec<SurfaceState>,
    pub panels: Vec<PanelState>,
    pub last_hands: [HandOverlayInput; 2],
    pub last_head: Pose,
    /// UI sound events emitted since startup (the OpenXR app plays/forwards these).
    pub ui_sounds: Vec<UiSoundEvent>,
    last_status_push: Instant,
    last_metrics_push: Instant,
}

impl Harness {
    /// `storage_dir`: where the manager persists layout/prefs. `None` keeps every run identical.
    pub fn new(supports_cylinder: bool, storage_dir: Option<PathBuf>) -> Self {
        let mut harness = Self {
            manager: OverlayManager::new(
                supports_cylinder,
                UVec2::new(2560, 1440),
                60,
                storage_dir,
            ),
            server: FakeServer::new(),
            marks: PointerMarks::new(),
            atlas_dirty: true,
            surfaces: vec![],
            panels: vec![],
            last_hands: [HandOverlayInput::default(); 2],
            last_head: default_head(),
            ui_sounds: Vec::new(),
            last_status_push: Instant::now(),
            last_metrics_push: Instant::now(),
        };
        for packet in harness.server.initial_packets() {
            harness.deliver(packet);
        }
        harness
    }

    fn deliver(&mut self, packet: OverlayServerPacket) {
        if matches!(packet, OverlayServerPacket::AtlasLayout(_)) {
            self.atlas_dirty = true;
        }
        self.manager.handle_server_packet(packet, self.last_head);
    }

    pub fn push_server_packet(&mut self, packet: OverlayServerPacket) {
        self.deliver(packet);
    }

    /// Routes client packets through the fake server (and back) until quiescent.
    fn pump(&mut self, packets: Vec<OverlayClientPacket>) {
        for packet in packets {
            self.record_marks(&packet);
            for reply in self.server.handle(packet) {
                self.deliver(reply);
            }
        }
    }

    fn record_marks(&mut self, packet: &OverlayClientPacket) {
        match packet {
            OverlayClientPacket::Pointer(OverlayPointerEvent::Button {
                overlay_id,
                uv,
                button,
                pressed: true,
            }) => {
                let label = match button {
                    MouseButton::Left => "Left click",
                    MouseButton::Right => "Right click",
                    MouseButton::Middle => "Middle click",
                    MouseButton::Back => "Back",
                    MouseButton::Forward => "Forward",
                };
                self.marks.click.insert(*overlay_id, (*uv, label.into()));
                self.atlas_dirty = true;
            }
            OverlayClientPacket::Touch(OverlayTouchEvent::Down { overlay_id, uv, .. }) => {
                self.marks.click.insert(*overlay_id, (*uv, "Tap".into()));
                self.atlas_dirty = true;
            }
            OverlayClientPacket::Key(OverlayKeyEvent::UnicodeChar(c)) => {
                self.marks.typed.push(*c);
                self.atlas_dirty = true;
            }
            OverlayClientPacket::Key(OverlayKeyEvent::Text(text)) => {
                self.marks.typed.push_str(text);
                self.atlas_dirty = true;
            }
            OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                vk: 0x08,
                pressed: true,
            }) => {
                self.marks.typed.pop();
                self.atlas_dirty = true;
            }
            // Letter/digit/space keys arrive as Win32 virtual keys (VK_A..VK_Z == 'A'..'Z').
            OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey { vk, pressed: true }) if matches!(*vk, 0x20 | 0x30..=0x39 | 0x41..=0x5A) =>
            {
                self.marks
                    .typed
                    .push((*vk as u8 as char).to_ascii_lowercase());
                self.atlas_dirty = true;
            }
            _ => (),
        }
    }

    /// One input tick (the Quest client runs this at 3x the display rate).
    pub fn update_input(
        &mut self,
        now: Instant,
        head: Pose,
        hands: [HandOverlayInput; 2],
    ) -> Vec<UiFeedbackEvent> {
        self.last_head = head;
        self.last_hands = hands;
        if let Some(ms) = self.manager.take_metrics_interval_request() {
            self.server.metrics_interval =
                std::time::Duration::from_millis(u64::from(ms.clamp(100, 5000)));
        }
        if now.saturating_duration_since(self.last_status_push) >= std::time::Duration::from_secs(1)
        {
            self.last_status_push = now;
            let status = OverlayServerPacket::SystemStatus(self.server.system_status());
            self.deliver(status);
        }
        if now.saturating_duration_since(self.last_metrics_push) >= self.server.metrics_interval {
            self.last_metrics_push = now;
            self.manager.handle_stream_metrics(self.server.metrics());
        }
        // No SteamVR behind the harness, so there are no raw buttons to filter.
        let (_, packets) = self
            .manager
            .update_interaction(now, head, hands, vec![], |_| None);
        self.pump(packets);
        let feedback = self.manager.take_feedback();
        self.ui_sounds
            .extend(feedback.iter().filter_map(|event| event.sound));
        feedback
    }

    /// Per-frame render data. Returns the panels and UI surfaces to submit as layers.
    pub fn update_frame(&mut self) -> (Vec<RenderOverlayPanel>, Vec<RenderUiSurface>) {
        let head = self.last_head;
        let left = self.last_hands[0].wrist_pose;
        let right = self.last_hands[1].wrist_pose;
        let panels = self.manager.render_panels(head, left, right);
        let surfaces = self.manager.render_ui_surfaces(head, left, right);

        self.panels = panels
            .iter()
            .map(|p| PanelState {
                id: p.id.0,
                center: p.screen_center_pose.position.to_array(),
                orientation: p.screen_center_pose.orientation.to_array(),
                size_m: p.size_meters.to_array(),
                curved: matches!(
                    p.shape,
                    alvr_overlay_client::OverlayShape::Cylinder { .. }
                ),
                opacity: p.opacity,
                brightness: p.brightness,
                hovered: p.hovered,
            })
            .collect();
        self.surfaces = surfaces
            .iter()
            .map(|s| SurfaceState {
                kind: s.kind,
                center: s.pose.position.to_array(),
                orientation: s.pose.orientation.to_array(),
                size_m: s.size_meters.to_array(),
                opacity: s.opacity,
            })
            .collect();

        (panels, surfaces)
    }

    /// Returns new atlas pixels when the layout or pointer marks changed.
    pub fn take_atlas(&mut self) -> Option<UiCanvas> {
        if !self.atlas_dirty {
            return None;
        }
        self.atlas_dirty = false;
        let layout = self.server.atlas.as_ref()?;
        Some(render_atlas(layout, &self.marks))
    }

    /// World pose to place a controller aim so it points at `uv` on a UI surface from 25 cm away.
    pub fn aim_pose_for_surface_uv(&self, kind: UiSurfaceKind, u: f32, v: f32) -> Option<Pose> {
        let s = self.surfaces.iter().find(|s| s.kind == kind)?;
        Some(aim_at(
            Vec3::from(s.center),
            Quat::from_array(s.orientation),
            s.size_m,
            u,
            v,
        ))
    }

    pub fn aim_pose_for_panel_uv(&self, id: u32, u: f32, v: f32) -> Option<Pose> {
        let p = self.panels.iter().find(|p| p.id == id)?;
        Some(aim_at(
            Vec3::from(p.center),
            Quat::from_array(p.orientation),
            p.size_m,
            u,
            v,
        ))
    }
}

pub fn default_head() -> Pose {
    Pose {
        orientation: Quat::IDENTITY,
        position: Vec3::new(0.0, 1.6, 0.0),
    }
}

/// Aim pose 25 cm in front of the point at `(u, v)` on a surface facing `+Z`, pointing at it.
/// (OpenXR aim poses point along `-Z`.) Exact for quads; cylinders differ off-center.
fn aim_at(center: Vec3, orientation: Quat, size_m: [f32; 2], u: f32, v: f32) -> Pose {
    let local = Vec3::new((u - 0.5) * size_m[0], (0.5 - v) * size_m[1], 0.0);
    let target = center + orientation * local;
    let normal = orientation * Vec3::Z;
    Pose {
        orientation,
        position: target + normal * 0.25,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn tick(h: &mut Harness, t: &mut Instant, hands: [HandOverlayInput; 2]) {
        *t += Duration::from_millis(30);
        h.update_input(*t, default_head(), hands);
        h.update_frame();
    }

    fn press_x(h: &mut Harness, t: &mut Instant, pressed: bool) {
        let hands = [
            HandOverlayInput {
                quick_toggle_tap: pressed,
                ..Default::default()
            },
            HandOverlayInput::default(),
        ];
        tick(h, t, hands);
    }

    #[test]
    fn double_tap_shows_panel_and_click_reaches_server() {
        let mut h = Harness::new(true, None);
        let mut t = Instant::now();
        press_x(&mut h, &mut t, true);
        press_x(&mut h, &mut t, false);
        press_x(&mut h, &mut t, true);
        press_x(&mut h, &mut t, false);
        assert!(h.manager.is_visible());
        assert!(h.server.streaming);
        assert!(h.take_atlas().is_some());

        // Let the open animation finish so the panel is at its final pose.
        for _ in 0..20 {
            tick(&mut h, &mut t, [HandOverlayInput::default(); 2]);
        }
        let id = h.panels[0].id;
        let aim = h.aim_pose_for_panel_uv(id, 0.3, 0.6).unwrap();
        let point = |click| HandOverlayInput {
            aim_pose: Some(aim),
            primary_click: click,
            ..Default::default()
        };
        tick(&mut h, &mut t, [HandOverlayInput::default(), point(false)]);
        tick(&mut h, &mut t, [HandOverlayInput::default(), point(true)]);

        let (uv, _) = h
            .marks
            .click
            .get(&alvr_overlay_protocol::OverlayId(id))
            .expect("click not recorded");
        // Flat panel (no cylinder at default prefs) => aim helper is exact.
        assert!((uv.x - 0.3).abs() < 0.03, "{uv:?}");
        assert!((uv.y - 0.6).abs() < 0.03, "{uv:?}");
    }
}
