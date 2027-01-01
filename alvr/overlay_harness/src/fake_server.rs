//! Stand-in for the PC streamer: answers the overlay protocol with fixed capture sources, a
//! packed atlas layout and synthetic status/metrics, so the client UI runs without a connection.

use alvr_common::glam::UVec2;
use alvr_overlay_server::atlas::AtlasPacker;
use alvr_overlay_protocol::{
    AtlasLayout, AudioDeviceVolume, CaptureSourceId, CaptureSourceInfo, HostNotification,
    HostSystemStatus, OverlayClientPacket, OverlayId, OverlayServerPacket, SharedHostConfig,
};
use alvr_packets::StreamMetricsSnapshot;

pub fn sources() -> Vec<CaptureSourceInfo> {
    vec![
        CaptureSourceInfo {
            id: CaptureSourceId(1),
            kind: alvr_overlay_protocol::CaptureSourceKind::Monitor,
            title: "Display 1".into(),
            resolution: UVec2::new(1920, 1080),
            is_primary: true,
            scale_state: None,
        },
        CaptureSourceInfo {
            id: CaptureSourceId(2),
            kind: alvr_overlay_protocol::CaptureSourceKind::Monitor,
            title: "Display 2".into(),
            resolution: UVec2::new(1280, 1024),
            is_primary: false,
            scale_state: None,
        },
        CaptureSourceInfo {
            id: CaptureSourceId(0x1001),
            kind: alvr_overlay_protocol::CaptureSourceKind::Window,
            title: "メモ帳 - Notepad".into(),
            resolution: UVec2::new(960, 720),
            is_primary: false,
            scale_state: None,
        },
        CaptureSourceInfo {
            id: CaptureSourceId(0x1002),
            kind: alvr_overlay_protocol::CaptureSourceKind::Window,
            title: "Visual Studio Code".into(),
            resolution: UVec2::new(1600, 900),
            is_primary: false,
            scale_state: None,
        },
    ]
}

pub fn source_info(id: &CaptureSourceId) -> Option<CaptureSourceInfo> {
    sources().into_iter().find(|s| &s.id == id)
}

/// Pointer, key and other client packets seen by the server, kept for the agent to inspect.
#[derive(Default)]
pub struct FakeServer {
    packer: AtlasPacker,
    host_config: alvr_overlay_server::host_config::OverlayHostConfig,
    pub atlas: Option<AtlasLayout>,
    pub streaming: bool,
    pub volume: AudioDeviceVolume,
    pub received: Vec<OverlayClientPacket>,
    pub metrics_interval: std::time::Duration,
    next_notification_id: u64,
}

impl FakeServer {
    pub fn new() -> Self {
        Self {
            volume: AudioDeviceVolume {
                master_volume: 0.6,
                muted: false,
            },
            metrics_interval: std::time::Duration::from_millis(500),
            host_config: alvr_overlay_server::host_config::OverlayHostConfig {
                max_fps: 60,
                max_atlas_resolution: UVec2::new(2560, 1440),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Packets the real server sends right after the overlay channel opens.
    pub fn initial_packets(&self) -> Vec<OverlayServerPacket> {
        vec![
            OverlayServerPacket::HostConfig(self.host_config()),
            OverlayServerPacket::VoiceStatus(alvr_overlay_protocol::VoiceStatus::Disabled),
            OverlayServerPacket::AvailableSources(sources()),
            OverlayServerPacket::SystemStatus(self.system_status()),
        ]
    }

    pub fn host_config(&self) -> SharedHostConfig {
        self.host_config.shared()
    }

    pub fn system_status(&self) -> HostSystemStatus {
        HostSystemStatus {
            pc_battery_percent: Some(76),
            audio: self.volume,
            local_time_hhmm: "12:34".into(),
            local_time_hhmmss: "12:34:56".into(),
            local_date: "12/09 Wed".into(),
        }
    }

    pub fn metrics(&self) -> StreamMetricsSnapshot {
        StreamMetricsSnapshot {
            client_fps: 72.0,
            server_fps: 72.0,
            total_latency_ms: 42.5,
            game_latency_ms: 11.0,
            encode_latency_ms: 4.3,
            network_latency_ms: 6.8,
            decode_latency_ms: 8.2,
            client_compositor_ms: 3.0,
            video_bitrate_mbps: 120.0,
            throughput_mbps: 118.0,
            video_packets_per_sec: 1400,
            pc_upscale_ms: 0.0,
        }
    }

    pub fn notification(&mut self, app_name: &str, title: &str, body: &str) -> OverlayServerPacket {
        self.next_notification_id += 1;
        OverlayServerPacket::Notification(HostNotification {
            id: self.next_notification_id,
            app_name: app_name.into(),
            title: title.into(),
            body: body.into(),
        })
    }

    pub fn handle(&mut self, packet: OverlayClientPacket) -> Vec<OverlayServerPacket> {
        let mut replies = vec![];
        match &packet {
            OverlayClientPacket::RequestSources => {
                replies.push(OverlayServerPacket::AvailableSources(sources()));
            }
            OverlayClientPacket::SetActiveTiles {
                tiles,
                max_atlas_resolution,
                ..
            } => {
                if tiles.is_empty() {
                    self.atlas = None;
                } else {
                    let mut tile_inputs = Vec::with_capacity(tiles.len());
                    let mut missing = None;
                    for (overlay_id, source_id) in tiles {
                        match source_info(source_id) {
                            Some(info) => tile_inputs.push((*overlay_id, *source_id, info.resolution)),
                            None => {
                                missing = Some(*source_id);
                                break;
                            }
                        }
                    }
                    if let Some(source_id) = missing {
                        replies.push(OverlayServerPacket::Error(format!(
                            "Capture source {source_id:?} not found"
                        )));
                    } else if let Ok(layout) =
                        self.packer.pack(&tile_inputs, *max_atlas_resolution)
                    {
                        self.atlas = Some(layout.clone());
                        replies.push(OverlayServerPacket::AtlasLayout(layout));
                    }
                }
            }
            OverlayClientPacket::SetStreamingActive(active) => {
                self.streaming = *active;
                if *active
                    && self.atlas.is_none()
                    && let Some(primary) = sources().into_iter().find(|s| s.is_primary)
                {
                    let tile_inputs = [(OverlayId(1), primary.id, primary.resolution)];
                    if let Ok(layout) = self
                        .packer
                        .pack(&tile_inputs, self.host_config.max_atlas_resolution)
                    {
                        self.atlas = Some(layout.clone());
                        replies.push(OverlayServerPacket::AtlasLayout(layout));
                    }
                }
            }
            OverlayClientPacket::RequestIdr
            | OverlayClientPacket::Pointer(_)
            | OverlayClientPacket::Touch(_)
            | OverlayClientPacket::Key(_)
            | OverlayClientPacket::SetHandOverlayCapture { .. } => {}
            OverlayClientPacket::SetMasterVolume { volume, muted } => {
                self.volume = AudioDeviceVolume {
                    master_volume: *volume,
                    muted: *muted,
                };
                replies.push(OverlayServerPacket::SystemStatus(self.system_status()));
            }
            OverlayClientPacket::UpdateSharedHostConfig {
                max_fps,
                notifications_enabled,
            } => {
                self.host_config.max_fps = *max_fps;
                self.host_config.notifications_enabled = *notifications_enabled;
                replies.push(OverlayServerPacket::HostConfig(self.host_config.shared()));
            }
            OverlayClientPacket::VoiceToggle => {
                replies.push(OverlayServerPacket::Error(
                    "Voice input is not available in the overlay harness".into(),
                ));
            }
            OverlayClientPacket::AdjustSourceScale { .. }
            | OverlayClientPacket::RestoreSourceScale { .. } => {
                replies.push(OverlayServerPacket::Error(
                    "Display-scale controls are not simulated by the overlay harness".into(),
                ));
            }
        }
        self.received.push(packet);
        replies
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alvr_overlay_protocol::OverlayId;

    #[test]
    fn atlas_tiles_do_not_overlap() {
        let tile_inputs: Vec<_> = sources()
            .into_iter()
            .enumerate()
            .map(|(i, source)| {
                (
                    OverlayId(i as u32 + 1),
                    source.id,
                    source.resolution,
                )
            })
            .collect();
        let layout = AtlasPacker::default()
            .pack(&tile_inputs, UVec2::new(2560, 1440))
            .unwrap();
        assert_eq!(layout.tiles.len(), tile_inputs.len());
        assert!(layout.atlas_resolution.x <= 2560);
        assert!(layout.atlas_resolution.y <= 1440);
    }

    #[test]
    fn active_tiles_produce_layout_reply() {
        let mut server = FakeServer::new();
        let replies = server.handle(OverlayClientPacket::SetActiveTiles {
            tiles: vec![(OverlayId(1), sources()[0].id.clone())],
            max_atlas_resolution: UVec2::new(2560, 1440),
            max_fps: 60,
        });
        assert!(matches!(replies[0], OverlayServerPacket::AtlasLayout(_)));
        assert_eq!(server.atlas.as_ref().unwrap().tiles.len(), 1);
    }
}
