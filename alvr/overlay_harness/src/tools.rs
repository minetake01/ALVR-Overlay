//! App-specific agent tools. Each tool takes the JSON parameters the operator layer passes and
//! returns a JSON result. Registered with Meta XR Operator via `XR_METAX1_agentic_external_tool`
//! (see `xr_tools.rs`), and callable from unit tests directly.

use crate::harness::Harness;
use alvr_overlay_client::UiSurfaceKind;
use serde_json::{Value, json};

pub struct ToolParam {
    pub name: &'static str,
    pub description: &'static str,
    pub kind: ParamKind,
    pub required: bool,
}

#[derive(Clone, Copy)]
pub enum ParamKind {
    String,
    Number,
}

pub struct ToolDef {
    pub name: &'static str,
    pub description: &'static str,
    pub params: &'static [ToolParam],
}

pub const TOOLS: &[ToolDef] = &[
    ToolDef {
        name: "overlay_get_state",
        description: "ALVR overlay test harness: current overlay state. Returns visibility, desktop \
            panels (stage-space pose, size, opacity, curved) and visible UI surfaces (kind, pose, \
            size). Surface kinds: Toolbar, PanelSettings, WristWatch, WristMenu, SourcePicker, \
            Keyboard, Numpad, Metrics, GlobalSettings, Notification.",
        params: &[],
    },
    ToolDef {
        name: "overlay_list_buttons",
        description: "ALVR overlay test harness: buttons on a UI surface with their label, icon and \
            normalized rect (u0, v0, u1, v1; 0,0 = top-left). Use with overlay_aim_pose to click one.",
        params: &[ToolParam {
            name: "surface",
            description: "Surface kind, e.g. Toolbar, WristWatch, Keyboard",
            kind: ParamKind::String,
            required: true,
        }],
    },
    ToolDef {
        name: "overlay_aim_pose",
        description: "ALVR overlay test harness: compute a controller AIM pose (stage space) that \
            points at (u, v) on a UI surface or desktop panel from 25 cm away. Pass the result to \
            openxr_set_controller_pose with pose_type 'aim' and base_space 'stage', then press \
            Trigger with openxr_set_controller_input.",
        params: &[
            ToolParam {
                name: "surface",
                description: "UI surface kind, or 'Panel' for a desktop panel",
                kind: ParamKind::String,
                required: true,
            },
            ToolParam {
                name: "u",
                description: "Horizontal position, 0 = left, 1 = right",
                kind: ParamKind::Number,
                required: true,
            },
            ToolParam {
                name: "v",
                description: "Vertical position, 0 = top, 1 = bottom",
                kind: ParamKind::Number,
                required: true,
            },
            ToolParam {
                name: "panel_id",
                description: "Desktop panel id when surface is 'Panel' (default: first panel)",
                kind: ParamKind::Number,
                required: false,
            },
        ],
    },
    ToolDef {
        name: "overlay_server_log",
        description: "ALVR overlay test harness: overlay packets the (fake) PC server received \
            since the last call: pointer moves/clicks with panel UV, key events, volume, tiles.",
        params: &[ToolParam {
            name: "include_moves",
            description: "Include pointer Move events (default false; they are frequent)",
            kind: ParamKind::String,
            required: false,
        }],
    },
    ToolDef {
        name: "overlay_push_notification",
        description: "ALVR overlay test harness: simulate a Windows toast notification from the PC.",
        params: &[
            ToolParam {
                name: "title",
                description: "Notification title",
                kind: ParamKind::String,
                required: true,
            },
            ToolParam {
                name: "body",
                description: "Notification body",
                kind: ParamKind::String,
                required: false,
            },
        ],
    },
];

fn surface_kind(name: &str) -> Option<UiSurfaceKind> {
    use UiSurfaceKind::*;
    [
        Toolbar,
        PanelSettings,
        WristWatch,
        WristMenu,
        SourcePicker,
        Keyboard,
        Numpad,
        Metrics,
        GlobalSettings,
        Notification,
    ]
    .into_iter()
    .find(|k| format!("{k:?}").eq_ignore_ascii_case(name))
}

fn pose_json(pose: alvr_common::Pose) -> Value {
    json!({
        "position": pose.position.to_array(),
        "orientation": pose.orientation.to_array(),
        "base_space": "stage",
        "pose_type": "aim",
    })
}

pub fn call(harness: &mut Harness, name: &str, params: &Value) -> Value {
    match run(harness, name, params) {
        Ok(v) => v,
        Err(e) => json!({ "error": e }),
    }
}

fn run(harness: &mut Harness, name: &str, params: &Value) -> Result<Value, String> {
    let str_param = |key: &str| params.get(key).and_then(Value::as_str);
    let num_param = |key: &str| {
        params.get(key).and_then(|v| {
            v.as_f64()
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        })
    };

    match name {
        "overlay_get_state" => Ok(json!({
            "visible": harness.manager.is_visible(),
            "streaming": harness.server.streaming,
            "panels": harness.panels,
            "surfaces": harness.surfaces,
            "head": pose_json(harness.last_head)["position"],
            "input": harness.last_hands.iter().zip(["left", "right"]).map(|(h, side)| json!({
                "hand": side,
                "aim_position": h.aim_pose.map(|p| p.position.to_array()),
                "trigger": h.primary_click,
                "grip": h.grab_held,
                "stick": h.stick.to_array(),
                "x_or_a_click": h.right_click_press_mod,
                "y_or_b_click": h.secondary_click,
            })).collect::<Vec<_>>(),
            "last_error": harness.manager.last_error(),
        })),
        "overlay_list_buttons" => {
            let surface = str_param("surface").ok_or("missing 'surface'")?;
            let kind = surface_kind(surface).ok_or(format!("unknown surface '{surface}'"))?;
            let visible = harness.surfaces.iter().any(|s| s.kind == kind);
            Ok(json!({
                "surface": kind,
                "visible": visible,
                "buttons": harness.manager.ui_buttons(kind),
            }))
        }
        "overlay_aim_pose" => {
            let surface = str_param("surface").ok_or("missing 'surface'")?;
            let u = num_param("u").ok_or("missing 'u'")? as f32;
            let v = num_param("v").ok_or("missing 'v'")? as f32;
            let pose = if surface.eq_ignore_ascii_case("panel") {
                let id = match num_param("panel_id") {
                    Some(id) => id as u32,
                    None => {
                        harness
                            .panels
                            .first()
                            .ok_or("no desktop panel is shown")?
                            .id
                    }
                };
                harness
                    .aim_pose_for_panel_uv(id, u, v)
                    .ok_or(format!("panel {id} is not shown"))?
            } else {
                let kind = surface_kind(surface).ok_or(format!("unknown surface '{surface}'"))?;
                harness
                    .aim_pose_for_surface_uv(kind, u, v)
                    .ok_or(format!("surface {kind:?} is not shown"))?
            };
            Ok(pose_json(pose))
        }
        "overlay_server_log" => {
            let include_moves = str_param("include_moves")
                .map(|s| s.eq_ignore_ascii_case("true"))
                .or_else(|| params.get("include_moves").and_then(Value::as_bool))
                .unwrap_or(false);
            let packets: Vec<String> = harness
                .server
                .received
                .drain(..)
                .filter(|p| {
                    include_moves
                        || !matches!(
                            p,
                            alvr_overlay_protocol::OverlayClientPacket::Pointer(
                                alvr_overlay_protocol::OverlayPointerEvent::Move { .. }
                            ) | alvr_overlay_protocol::OverlayClientPacket::Touch(
                                alvr_overlay_protocol::OverlayTouchEvent::Move { .. }
                            )
                        )
                })
                .map(|p| format!("{p:?}"))
                .collect();
            Ok(json!({ "packets": packets }))
        }
        "overlay_push_notification" => {
            let title = str_param("title").ok_or("missing 'title'")?;
            let body = str_param("body").unwrap_or("");
            let packet = harness.server.notification("Harness", title, body);
            harness.push_server_packet(packet);
            Ok(json!({ "ok": true }))
        }
        _ => Err(format!("unknown tool '{name}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tool_is_dispatched() {
        let mut harness = Harness::new(true, None);
        for tool in TOOLS {
            let result = call(
                &mut harness,
                tool.name,
                &json!({ "surface": "WristWatch", "u": 0.5, "v": 0.5, "title": "t" }),
            );
            let err = result.get("error").and_then(Value::as_str).unwrap_or("");
            assert!(!err.starts_with("unknown tool"), "{}: {err}", tool.name);
        }
    }

    #[test]
    fn list_buttons_reports_wrist_watch_actions() {
        let mut harness = Harness::new(true, None);
        let result = call(
            &mut harness,
            "overlay_list_buttons",
            &json!({ "surface": "wristwatch" }),
        );
        assert!(!result["buttons"].as_array().unwrap().is_empty());
    }
}
