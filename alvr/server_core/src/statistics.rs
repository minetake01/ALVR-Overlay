use alvr_common::{HEAD_ID, SlidingWindowAverage};
use alvr_events::{BitrateDirectives, EventType, GraphStatistics, StatisticsSummary};
use alvr_packets::{ClientStatistics, StreamMetricsSnapshot};
use std::{
    collections::{HashMap, VecDeque},
    time::{Duration, Instant},
};

const FULL_REPORT_INTERVAL: Duration = Duration::from_millis(500);
const MIN_TELEMETRY_INTERVAL: Duration = Duration::from_millis(100);
const MAX_TELEMETRY_INTERVAL: Duration = Duration::from_millis(5000);
const EPS_INTERVAL: Duration = Duration::from_micros(1);
// VSync phase sync targets a small decoder-queue safety margin so frames arrive just before
// client xrWaitFrame without sitting in the decoder queue or missing VSync.
const PHASE_SYNC_TARGET_QUEUE_MAX_S: f32 = 0.0015;
const PHASE_SYNC_TARGET_QUEUE_RATIO: f32 = 0.15;
const PHASE_SYNC_EMA_ALPHA: f32 = 0.15;
const PHASE_SYNC_GAIN: f32 = 0.15;
const PHASE_SYNC_MAX_ADJUST_S: f32 = 0.0005;

pub struct HistoryFrame {
    target_timestamp: Duration,
    tracking_received: Instant,
    frame_present: Instant,
    frame_composed: Instant,
    frame_encoded: Instant,
    video_packet_bytes: usize,
    total_pipeline_latency: Duration,
}

impl Default for HistoryFrame {
    fn default() -> Self {
        let now = Instant::now();
        Self {
            target_timestamp: Duration::ZERO,
            tracking_received: now,
            frame_present: now,
            frame_composed: now,
            frame_encoded: now,
            video_packet_bytes: 0,
            total_pipeline_latency: Duration::ZERO,
        }
    }
}

#[derive(Default, Clone)]
struct BatteryData {
    gauge_value: f32,
    is_plugged: bool,
}

pub struct StatisticsManager {
    history_buffer: VecDeque<HistoryFrame>,
    max_history_size: usize,
    last_full_report_instant: Instant,
    last_frame_present_instant: Instant,
    last_frame_present_interval: Duration,
    video_packets_total: usize,
    video_packets_partial_sum: usize,
    video_bytes_total: usize,
    video_bytes_partial_sum: usize,
    battery_gauges: HashMap<u64, BatteryData>,
    steamvr_pipeline_latency: Duration,
    motion_to_photon_latency_average: SlidingWindowAverage<Duration>,
    last_vsync_time: Instant,
    frame_interval: Duration,
    decoder_queue_ema_s: Option<f32>,
    last_throughput_directives: BitrateDirectives,
    telemetry_interval: Duration,
    last_telemetry_instant: Instant,
    /// Frame-level totals used only for the live telemetry panel's separate sampling interval.
    /// They describe the main game-video stream.
    telemetry_video_packets_sum: usize,
    telemetry_video_bytes_sum: usize,
    last_pc_upscale_ms: f32,
    pending_telemetry_snapshot: Option<StreamMetricsSnapshot>,
}

impl StatisticsManager {
    // history size used to calculate average total pipeline latency
    pub fn new(
        max_history_size: usize,
        nominal_server_frame_interval: Duration,
        steamvr_pipeline_frames: f32,
    ) -> Self {
        Self {
            history_buffer: VecDeque::new(),
            max_history_size,
            last_full_report_instant: Instant::now(),
            last_frame_present_instant: Instant::now(),
            last_frame_present_interval: Duration::ZERO,
            video_packets_total: 0,
            video_packets_partial_sum: 0,
            video_bytes_total: 0,
            video_bytes_partial_sum: 0,
            battery_gauges: HashMap::new(),
            steamvr_pipeline_latency: Duration::from_secs_f32(
                steamvr_pipeline_frames * nominal_server_frame_interval.as_secs_f32(),
            ),
            motion_to_photon_latency_average: SlidingWindowAverage::new(
                Duration::ZERO,
                max_history_size,
            ),
            last_vsync_time: Instant::now(),
            frame_interval: nominal_server_frame_interval,
            decoder_queue_ema_s: None,
            last_throughput_directives: BitrateDirectives::default(),
            telemetry_interval: FULL_REPORT_INTERVAL,
            last_telemetry_instant: Instant::now(),
            telemetry_video_packets_sum: 0,
            telemetry_video_bytes_sum: 0,
            last_pc_upscale_ms: 0.0,
            pending_telemetry_snapshot: None,
        }
    }

    pub fn report_pc_upscale_time_ms(&mut self, ms: f32) {
        if ms.is_finite() && ms >= 0.0 {
            self.last_pc_upscale_ms = if self.last_pc_upscale_ms <= 0.0 {
                ms
            } else {
                self.last_pc_upscale_ms * 0.8 + ms * 0.2
            };
        }
    }

    pub fn report_tracking_received(&mut self, target_timestamp: Duration) {
        if !self
            .history_buffer
            .iter()
            .any(|frame| frame.target_timestamp == target_timestamp)
        {
            self.history_buffer.push_front(HistoryFrame {
                target_timestamp,
                tracking_received: Instant::now(),
                ..Default::default()
            });
        }

        if self.history_buffer.len() > self.max_history_size {
            self.history_buffer.pop_back();
        }
    }

    pub fn report_frame_present(&mut self, target_timestamp: Duration, offset: Duration) {
        if let Some(frame) = self
            .history_buffer
            .iter_mut()
            .find(|frame| frame.target_timestamp == target_timestamp)
        {
            let now = Instant::now() - offset;

            self.last_frame_present_interval =
                now.saturating_duration_since(self.last_frame_present_instant);
            self.last_frame_present_instant = now;

            frame.frame_present = now;
        }
    }

    pub fn report_frame_composed(&mut self, target_timestamp: Duration, offset: Duration) {
        if let Some(frame) = self
            .history_buffer
            .iter_mut()
            .find(|frame| frame.target_timestamp == target_timestamp)
        {
            frame.frame_composed = Instant::now() - offset;
        }
    }

    // returns encoding interval
    pub fn report_frame_encoded(
        &mut self,
        target_timestamp: Duration,
        bytes_count: usize,
    ) -> Duration {
        self.video_packets_total += 1;
        self.video_packets_partial_sum += 1;
        self.telemetry_video_packets_sum += 1;
        self.video_bytes_total += bytes_count;
        self.video_bytes_partial_sum += bytes_count;
        self.telemetry_video_bytes_sum += bytes_count;

        if let Some(frame) = self
            .history_buffer
            .iter_mut()
            .find(|frame| frame.target_timestamp == target_timestamp)
        {
            frame.frame_encoded = Instant::now();

            frame.video_packet_bytes = bytes_count;

            frame
                .frame_encoded
                .saturating_duration_since(frame.frame_composed)
        } else {
            Duration::ZERO
        }
    }

    pub fn report_battery(&mut self, device_id: u64, gauge_value: f32, is_plugged: bool) {
        *self.battery_gauges.entry(device_id).or_default() = BatteryData {
            gauge_value,
            is_plugged,
        };
    }

    pub fn report_throughput_stats(&mut self, stats: BitrateDirectives) {
        self.last_throughput_directives = stats;
    }

    // Called every frame. Some statistics are reported once every frame
    // Returns (network latency, game time latency)
    pub fn report_statistics(&mut self, client_stats: ClientStatistics) -> (Duration, Duration) {
        self.motion_to_photon_latency_average
            .submit_sample(client_stats.total_pipeline_latency);
        self.update_vsync_phase(client_stats.video_decoder_queue);

        if let Some(frame) = self
            .history_buffer
            .iter_mut()
            .find(|frame| frame.target_timestamp == client_stats.target_timestamp)
        {
            frame.total_pipeline_latency = client_stats.total_pipeline_latency;

            let game_time_latency = frame
                .frame_present
                .saturating_duration_since(frame.tracking_received);

            let server_compositor_latency = frame
                .frame_composed
                .saturating_duration_since(frame.frame_present);

            let encoder_latency = frame
                .frame_encoded
                .saturating_duration_since(frame.frame_composed);

            // The network latency cannot be estiamed directly. It is what's left of the total
            // latency after subtracting all other latency intervals. In particular it contains the
            // transport latency of the tracking packet and the interval between the first video
            // packet is sent and the last video packet is received for a specific frame.
            // For safety, use saturating_sub to avoid a crash if for some reason the network
            // latency is miscalculated as negative.
            let network_latency = frame.total_pipeline_latency.saturating_sub(
                game_time_latency
                    + server_compositor_latency
                    + encoder_latency
                    + client_stats.video_decode
                    + client_stats.video_decoder_queue
                    + client_stats.rendering
                    + client_stats.vsync_queue,
            );

            let client_fps =
                1.0 / Duration::max(client_stats.frame_interval, EPS_INTERVAL).as_secs_f32();
            let server_fps =
                1.0 / Duration::max(self.last_frame_present_interval, EPS_INTERVAL).as_secs_f32();

            let now = Instant::now();
            let telemetry_elapsed = now.saturating_duration_since(self.last_telemetry_instant);
            if telemetry_elapsed >= self.telemetry_interval {
                self.last_telemetry_instant = now;
                let interval_secs = telemetry_elapsed.as_secs_f32().max(1e-3);
                let telemetry_packets_per_sec =
                    (self.telemetry_video_packets_sum as f32 / interval_secs) as u32;
                let telemetry_mbits_per_sec =
                    self.telemetry_video_bytes_sum as f32 * 8. / 1e6 / interval_secs;
                let packet_bits_sample = frame.video_packet_bytes as f32 * 8.0;
                let throughput_mbps = packet_bits_sample
                    / Duration::max(network_latency, EPS_INTERVAL).as_secs_f32()
                    / 1e6;

                self.pending_telemetry_snapshot = Some(StreamMetricsSnapshot {
                        client_fps,
                        server_fps,
                        total_latency_ms: client_stats.total_pipeline_latency.as_secs_f32() * 1000.,
                        game_latency_ms: game_time_latency.as_secs_f32() * 1000.,
                        encode_latency_ms: encoder_latency.as_secs_f32() * 1000.,
                        network_latency_ms: network_latency.as_secs_f32() * 1000.,
                        decode_latency_ms: client_stats.video_decode.as_secs_f32() * 1000.,
                        client_compositor_ms: client_stats.rendering.as_secs_f32() * 1000.,
                        video_bitrate_mbps: telemetry_mbits_per_sec,
                        throughput_mbps,
                        video_packets_per_sec: telemetry_packets_per_sec,
                        pc_upscale_ms: self.last_pc_upscale_ms,
                    });

                self.telemetry_video_packets_sum = 0;
                self.telemetry_video_bytes_sum = 0;
            }

            if self.last_full_report_instant + FULL_REPORT_INTERVAL < now {
                self.last_full_report_instant += FULL_REPORT_INTERVAL;

                let interval_secs = FULL_REPORT_INTERVAL.as_secs_f32();
                let video_packets_per_sec =
                    (self.video_packets_partial_sum as f32 / interval_secs) as usize;
                let video_mbits_per_sec =
                    self.video_bytes_partial_sum as f32 * 8. / 1e6 / interval_secs;

                alvr_events::send_event(EventType::StatisticsSummary(StatisticsSummary {
                    video_packets_total: self.video_packets_total,
                    video_packets_per_sec,
                    video_mbytes_total: (self.video_bytes_total as f32 / 1e6) as usize,
                    video_mbits_per_sec,
                    total_latency_ms: client_stats.total_pipeline_latency.as_secs_f32() * 1000.,
                    network_latency_ms: network_latency.as_secs_f32() * 1000.,
                    encode_latency_ms: encoder_latency.as_secs_f32() * 1000.,
                    decode_latency_ms: client_stats.video_decode.as_secs_f32() * 1000.,
                    client_fps: client_fps as _,
                    server_fps: server_fps as _,
                    battery_hmd: (self
                        .battery_gauges
                        .get(&HEAD_ID)
                        .cloned()
                        .unwrap_or_default()
                        .gauge_value
                        * 100.) as u32,
                    hmd_plugged: self
                        .battery_gauges
                        .get(&HEAD_ID)
                        .cloned()
                        .unwrap_or_default()
                        .is_plugged,
                }));

                self.video_packets_partial_sum = 0;
                self.video_bytes_partial_sum = 0;
            }

            let packet_bits = frame.video_packet_bytes as f32 * 8.0;
            let throughput_bps =
                packet_bits / Duration::max(network_latency, EPS_INTERVAL).as_secs_f32();
            let bitrate_bps = packet_bits
                / Duration::max(self.last_frame_present_interval, EPS_INTERVAL).as_secs_f32();

            // todo: use target timestamp in nanoseconds. the dashboard needs to use the first
            // timestamp as the graph time origin.
            alvr_events::send_event(EventType::GraphStatistics(GraphStatistics {
                total_pipeline_latency_s: client_stats.total_pipeline_latency.as_secs_f32(),
                game_time_s: game_time_latency.as_secs_f32(),
                server_compositor_s: server_compositor_latency.as_secs_f32(),
                encoder_s: encoder_latency.as_secs_f32(),
                network_s: network_latency.as_secs_f32(),
                decoder_s: client_stats.video_decode.as_secs_f32(),
                decoder_queue_s: client_stats.video_decoder_queue.as_secs_f32(),
                client_compositor_s: client_stats.rendering.as_secs_f32(),
                vsync_queue_s: client_stats.vsync_queue.as_secs_f32(),
                client_fps,
                server_fps,
                bitrate_directives: self.last_throughput_directives.clone(),
                throughput_bps,
                bitrate_bps,
            }));

            (network_latency, game_time_latency)
        } else {
            (Duration::ZERO, Duration::ZERO)
        }
    }

    pub fn set_telemetry_interval(&mut self, interval: Duration) {
        self.telemetry_interval =
            interval.clamp(MIN_TELEMETRY_INTERVAL, MAX_TELEMETRY_INTERVAL);
    }

    pub fn take_telemetry_snapshot(&mut self) -> Option<StreamMetricsSnapshot> {
        self.pending_telemetry_snapshot.take()
    }

    pub fn motion_to_photon_latency_average(&self) -> Duration {
        self.motion_to_photon_latency_average.get_average()
    }

    pub fn tracker_pose_time_offset(&self) -> Duration {
        // This is the opposite of the client's StatisticsManager::tracker_prediction_offset().
        self.steamvr_pipeline_latency
    }

    fn update_vsync_phase(&mut self, video_decoder_queue: Duration) {
        let frame_interval_s = self.frame_interval.as_secs_f32();
        if frame_interval_s <= 0.0 {
            return;
        }

        let queue_s = video_decoder_queue.as_secs_f32();
        // Ignore severe outlier spikes (e.g. startup or temporary stalls).
        if queue_s > frame_interval_s * 2.0 {
            return;
        }

        let ema_s = match self.decoder_queue_ema_s {
            Some(prev) => prev * (1.0 - PHASE_SYNC_EMA_ALPHA) + queue_s * PHASE_SYNC_EMA_ALPHA,
            None => queue_s,
        };
        self.decoder_queue_ema_s = Some(ema_s);

        let target_s = f32::min(
            PHASE_SYNC_TARGET_QUEUE_MAX_S,
            frame_interval_s * PHASE_SYNC_TARGET_QUEUE_RATIO,
        );
        let error_s = ema_s - target_s;
        let adjust_s = (error_s * PHASE_SYNC_GAIN)
            .clamp(-PHASE_SYNC_MAX_ADJUST_S, PHASE_SYNC_MAX_ADJUST_S);

        if adjust_s > 0.0 {
            // Frame arrived too early: delay server VSync slightly.
            self.last_vsync_time += Duration::from_secs_f32(adjust_s);
        } else if adjust_s < 0.0
            && let Some(shifted) = self
                .last_vsync_time
                .checked_sub(Duration::from_secs_f32(-adjust_s))
        {
            // Frame arrived too close to/after xrWaitFrame: advance server VSync slightly.
            self.last_vsync_time = shifted;
        }
    }

    // NB: this call is non-blocking, waiting should be done externally
    pub fn duration_until_next_vsync(&mut self) -> Duration {
        let now = Instant::now();

        // update the last vsync if it's too old
        while self.last_vsync_time + self.frame_interval < now {
            self.last_vsync_time += self.frame_interval;
        }

        (self.last_vsync_time + self.frame_interval).saturating_duration_since(now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vsync_phase_sync_delays_when_decoder_queue_is_high() {
        let frame_interval = Duration::from_secs_f32(1.0 / 90.0);
        let mut stats = StatisticsManager::new(64, frame_interval, 2.0);
        let initial = stats.last_vsync_time;

        for _ in 0..10 {
            stats.update_vsync_phase(Duration::from_millis(6));
        }

        assert!(stats.last_vsync_time > initial);
    }

    #[test]
    fn vsync_phase_sync_advances_when_decoder_queue_is_zero() {
        let frame_interval = Duration::from_secs_f32(1.0 / 90.0);
        let mut stats = StatisticsManager::new(64, frame_interval, 2.0);
        let initial = stats.last_vsync_time;

        for _ in 0..10 {
            stats.update_vsync_phase(Duration::ZERO);
        }

        assert!(stats.last_vsync_time < initial);
    }

    #[test]
    fn vsync_phase_sync_ignores_large_outliers() {
        let frame_interval = Duration::from_secs_f32(1.0 / 90.0);
        let mut stats = StatisticsManager::new(64, frame_interval, 2.0);
        let initial = stats.last_vsync_time;

        stats.update_vsync_phase(Duration::from_millis(100));

        assert_eq!(stats.last_vsync_time, initial);
        assert!(stats.decoder_queue_ema_s.is_none());
    }
}
