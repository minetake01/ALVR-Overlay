use alvr_common::{
    anyhow::{Result, bail},
    glam::UVec2,
};
use alvr_overlay_protocol::{AtlasLayout, AtlasRect, AtlasTileLayout, CaptureSourceId, OverlayId};
use std::time::{Duration, Instant};

/// Padding between adjacent tiles in pixels so GPU mipmap generation never bleeds across windows.
pub const DEFAULT_TILE_PADDING: u32 = 16;

/// Hardware codecs (NVENC, MediaCodec) require macroblock-aligned dimensions.
const ENCODER_ALIGNMENT: u32 = 16;

/// Minimum encoded atlas dimension (NVENC HEVC rejects surfaces below ~144px).
const MIN_ENCODER_DIM: u32 = 160;

fn align_up(value: u32, alignment: u32) -> u32 {
    value.div_ceil(alignment).saturating_mul(alignment)
}

fn align_down(value: u32, alignment: u32) -> u32 {
    (value / alignment) * alignment
}

/// Packs 1..=N capture sources into a single hardware-encoder-friendly texture atlas.
///
/// - For 1 source whose native resolution fits inside `max_atlas_resolution`, keeps 100% native
///   pixel dimensions (zero downscaling).
/// - For multiple sources (2-4 tiles), arranges them on shelves with `padding` between tiles,
///   scaling proportionally only if the combined footprint exceeds `max_atlas_resolution`.
pub struct AtlasPacker {
    next_version: u64,
    padding: u32,
}

impl Default for AtlasPacker {
    fn default() -> Self {
        Self::new(DEFAULT_TILE_PADDING)
    }
}

impl AtlasPacker {
    pub fn new(padding: u32) -> Self {
        Self {
            next_version: 1,
            padding,
        }
    }

    pub fn pack(
        &mut self,
        sources: &[(OverlayId, CaptureSourceId, UVec2)],
        max_atlas_resolution: UVec2,
    ) -> Result<AtlasLayout> {
        if sources.is_empty() {
            bail!("Cannot pack an empty overlay atlas");
        }
        let max_w = align_down(max_atlas_resolution.x, ENCODER_ALIGNMENT);
        let max_h = align_down(max_atlas_resolution.y, ENCODER_ALIGNMENT);
        if max_w < MIN_ENCODER_DIM || max_h < MIN_ENCODER_DIM {
            bail!(
                "max_atlas_resolution {}x{} is too small (minimum {}x{})",
                max_atlas_resolution.x,
                max_atlas_resolution.y,
                MIN_ENCODER_DIM,
                MIN_ENCODER_DIM
            );
        }

        for (_, _, res) in sources {
            if res.x == 0 || res.y == 0 {
                bail!("Capture source reported zero dimension: {}x{}", res.x, res.y);
            }
        }

        // Single-source fast path: preserve exact 1:1 native resolution whenever it fits.
        if sources.len() == 1 {
            let (overlay_id, source_id, res) = &sources[0];
            let scale = f32::min(
                1.0,
                f32::min(max_w as f32 / res.x as f32, max_h as f32 / res.y as f32),
            );
            let tile_w = ((res.x as f32 * scale).floor() as u32).max(16);
            let tile_h = ((res.y as f32 * scale).floor() as u32).max(16);
            let atlas_w = align_up(tile_w, ENCODER_ALIGNMENT)
                .max(MIN_ENCODER_DIM)
                .min(max_w);
            let atlas_h = align_up(tile_h, ENCODER_ALIGNMENT)
                .max(MIN_ENCODER_DIM)
                .min(max_h);

            let version = self.next_version;
            self.next_version += 1;

            return Ok(AtlasLayout {
                layout_version: version,
                atlas_resolution: UVec2::new(atlas_w, atlas_h),
                tiles: vec![AtlasTileLayout {
                    overlay_id: *overlay_id,
                    source_id: source_id.clone(),
                    atlas_rect: AtlasRect {
                        x: 0,
                        y: 0,
                        width: tile_w.min(atlas_w),
                        height: tile_h.min(atlas_h),
                    },
                    source_resolution: *res,
                }],
            });
        }

        // Multi-source path (2..=4+ tiles): pick the grid (cols x rows) that maximizes minimum
        // scale factor while reserving `padding` between tiles.
        let count = sources.len() as u32;
        let mut best_scale = 0.0_f32;
        let mut best_cols = 1u32;

        for cols in 1..=count {
            let rows = count.div_ceil(cols);
            let avail_w = max_w.saturating_sub(self.padding.saturating_mul(cols - 1));
            let avail_h = max_h.saturating_sub(self.padding.saturating_mul(rows - 1));
            if avail_w < cols.saturating_mul(32) || avail_h < rows.saturating_mul(32) {
                continue;
            }
            let cell_w = avail_w / cols;
            let cell_h = avail_h / rows;

            let min_scale = sources
                .iter()
                .map(|(_, _, r)| {
                    f32::min(1.0, f32::min(cell_w as f32 / r.x as f32, cell_h as f32 / r.y as f32))
                })
                .fold(f32::INFINITY, f32::min);

            if min_scale > best_scale {
                best_scale = min_scale;
                best_cols = cols;
            }
        }

        if best_scale <= 0.0 {
            bail!("Failed to fit {} tiles into {}x{}", sources.len(), max_w, max_h);
        }

        let cols = best_cols;
        let rows = count.div_ceil(cols);
        let cell_w = (max_w - self.padding * (cols - 1)) / cols;
        let cell_h = (max_h - self.padding * (rows - 1)) / rows;

        let mut tiles = Vec::with_capacity(sources.len());
        let mut used_w = 0u32;
        let mut used_h = 0u32;

        for (idx, (overlay_id, source_id, res)) in sources.iter().enumerate() {
            let col = (idx as u32) % cols;
            let row = (idx as u32) / cols;

            let scale = f32::min(
                1.0,
                f32::min(cell_w as f32 / res.x as f32, cell_h as f32 / res.y as f32),
            );
            let tile_w = ((res.x as f32 * scale).floor() as u32).max(16).min(cell_w);
            let tile_h = ((res.y as f32 * scale).floor() as u32).max(16).min(cell_h);

            let x = col * (cell_w + self.padding);
            let y = row * (cell_h + self.padding);

            used_w = used_w.max(x + tile_w);
            used_h = used_h.max(y + tile_h);

            tiles.push(AtlasTileLayout {
                overlay_id: *overlay_id,
                source_id: source_id.clone(),
                atlas_rect: AtlasRect {
                    x,
                    y,
                    width: tile_w,
                    height: tile_h,
                },
                source_resolution: *res,
            });
        }

        let atlas_w = align_up(used_w, ENCODER_ALIGNMENT)
            .max(MIN_ENCODER_DIM)
            .min(max_w);
        let atlas_h = align_up(used_h, ENCODER_ALIGNMENT)
            .max(MIN_ENCODER_DIM)
            .min(max_h);

        let version = self.next_version;
        self.next_version += 1;

        Ok(AtlasLayout {
            layout_version: version,
            atlas_resolution: UVec2::new(atlas_w, atlas_h),
            tiles,
        })
    }
}

/// Event-driven frame pacer that suppresses encoding when the desktop is static and caps
/// active frame rate to `max_fps` to protect VR encoder/decoder headroom (especially on Quest 2).
pub struct FramePacer {
    min_interval: Duration,
    last_encoded_at: Option<Instant>,
    pending_dirty: bool,
    force_idr: bool,
}

impl FramePacer {
    pub fn new(max_fps: u32) -> Self {
        let clamped_fps = max_fps.clamp(1, 120);
        Self {
            min_interval: Duration::from_secs_f64(1.0 / clamped_fps as f64),
            last_encoded_at: None,
            pending_dirty: false,
            force_idr: true,
        }
    }

    pub fn set_max_fps(&mut self, max_fps: u32) {
        let clamped_fps = max_fps.clamp(1, 120);
        self.min_interval = Duration::from_secs_f64(1.0 / clamped_fps as f64);
    }

    pub fn request_idr(&mut self) {
        self.force_idr = true;
    }

    pub fn mark_dirty(&mut self) {
        self.pending_dirty = true;
    }

    /// Returns `Some(is_force_idr)` if an encode should run at `now`, otherwise `None`.
    pub fn should_encode(&mut self, now: Instant) -> Option<bool> {
        if self.force_idr {
            self.force_idr = false;
            self.pending_dirty = false;
            self.last_encoded_at = Some(now);
            return Some(true);
        }

        if !self.pending_dirty {
            return None;
        }

        let ready = match self.last_encoded_at {
            None => true,
            Some(prev) => now.saturating_duration_since(prev) >= self.min_interval,
        };

        if ready {
            self.pending_dirty = false;
            self.last_encoded_at = Some(now);
            Some(false)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn monitor(index: u32) -> CaptureSourceId {
        CaptureSourceId(u64::from(index))
    }

    #[test]
    fn single_1080p_monitor_keeps_native_resolution() {
        let mut packer = AtlasPacker::default();
        let layout = packer
            .pack(
                &[(OverlayId(1), monitor(0), UVec2::new(1920, 1080))],
                UVec2::new(2560, 1440),
            )
            .unwrap();

        assert_eq!(layout.layout_version, 1);
        assert_eq!(layout.tiles.len(), 1);
        assert_eq!(layout.tiles[0].atlas_rect.width, 1920);
        assert_eq!(layout.tiles[0].atlas_rect.height, 1080);
        assert_eq!(layout.atlas_resolution.x % 16, 0);
        assert_eq!(layout.atlas_resolution.y % 16, 0);
        assert!(layout.atlas_resolution.x >= 1920);
        assert!(layout.atlas_resolution.y >= 1080);
    }

    #[test]
    fn four_tiles_are_non_overlapping_and_padded_inside_bounds() {
        let mut packer = AtlasPacker::new(16);
        let max_res = UVec2::new(2560, 1440);
        let layout = packer
            .pack(
                &[
                    (OverlayId(1), monitor(0), UVec2::new(1920, 1080)),
                    (OverlayId(2), monitor(1), UVec2::new(1920, 1080)),
                    (
                        OverlayId(3),
                        CaptureSourceId(10),
                        UVec2::new(1280, 720),
                    ),
                    (
                        OverlayId(4),
                        CaptureSourceId(20),
                        UVec2::new(800, 1000),
                    ),
                ],
                max_res,
            )
            .unwrap();

        assert_eq!(layout.tiles.len(), 4);
        assert!(layout.atlas_resolution.x <= max_res.x);
        assert!(layout.atlas_resolution.y <= max_res.y);
        assert_eq!(layout.atlas_resolution.x % 16, 0);
        assert_eq!(layout.atlas_resolution.y % 16, 0);

        for (i, a) in layout.tiles.iter().enumerate() {
            assert!(a.atlas_rect.x + a.atlas_rect.width <= layout.atlas_resolution.x);
            assert!(a.atlas_rect.y + a.atlas_rect.height <= layout.atlas_resolution.y);
            for b in &layout.tiles[i + 1..] {
                let separated_x = a.atlas_rect.x + a.atlas_rect.width + 16 <= b.atlas_rect.x
                    || b.atlas_rect.x + b.atlas_rect.width + 16 <= a.atlas_rect.x;
                let separated_y = a.atlas_rect.y + a.atlas_rect.height + 16 <= b.atlas_rect.y
                    || b.atlas_rect.y + b.atlas_rect.height + 16 <= a.atlas_rect.y;
                assert!(
                    separated_x || separated_y,
                    "Tiles {:?} and {:?} lack 16px padding",
                    a.atlas_rect,
                    b.atlas_rect
                );
            }
        }
    }

    #[test]
    fn frame_pacer_skips_static_and_caps_active_fps() {
        let mut pacer = FramePacer::new(30);
        let t0 = Instant::now();

        // First frame always forces IDR so decoder initializes immediately.
        assert_eq!(pacer.should_encode(t0), Some(true));

        // Static desktop produces zero encodes.
        assert_eq!(pacer.should_encode(t0 + Duration::from_millis(100)), None);

        // Dirty desktop before 33.3ms interval is deferred until interval elapses.
        pacer.mark_dirty();
        assert_eq!(pacer.should_encode(t0 + Duration::from_millis(10)), None);
        assert_eq!(
            pacer.should_encode(t0 + Duration::from_millis(35)),
            Some(false)
        );

        // Explicit IDR request fires immediately even without dirty update.
        pacer.request_idr();
        assert_eq!(
            pacer.should_encode(t0 + Duration::from_millis(40)),
            Some(true)
        );
    }

    #[test]
    fn narrow_or_small_window_atlas_meets_encoder_minimum_dimensions() {
        let mut packer = AtlasPacker::default();
        let layout = packer
            .pack(
                &[(
                    OverlayId(1),
                    CaptureSourceId(42),
                    UVec2::new(2000, 120),
                )],
                UVec2::new(2560, 1440),
            )
            .unwrap();

        assert!(layout.atlas_resolution.x >= MIN_ENCODER_DIM);
        assert!(layout.atlas_resolution.y >= MIN_ENCODER_DIM);
        assert_eq!(layout.atlas_resolution.x % ENCODER_ALIGNMENT, 0);
        assert_eq!(layout.atlas_resolution.y % ENCODER_ALIGNMENT, 0);
        assert!(layout.tiles[0].atlas_rect.width <= layout.atlas_resolution.x);
        assert!(layout.tiles[0].atlas_rect.height <= layout.atlas_resolution.y);
    }
}
