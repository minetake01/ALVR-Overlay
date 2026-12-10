use ab_glyph::{Font, FontArc, FontRef, PxScale, ScaleFont};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug)]
pub struct Rgba(pub u8, pub u8, pub u8, pub u8);

impl Rgba {
    // "Optical Slate" — Warm Obsidian + Frost Hairlines + Precision Indigo-Sky Accent
    pub const PANEL_BG: Self = Self(17, 19, 24, 232);
    pub const PANEL_BORDER: Self = Self(255, 255, 255, 32);
    pub const CARD_BG: Self = Self(26, 29, 36, 236);
    pub const BTN_NORMAL: Self = Self(35, 39, 48, 238);
    pub const BTN_HOVER: Self = Self(52, 58, 72, 248);
    pub const BTN_ACTIVE: Self = Self(42, 66, 108, 244);
    pub const BTN_DANGER: Self = Self(64, 34, 39, 238);
    pub const BTN_DANGER_HOVER: Self = Self(138, 48, 58, 248);
    pub const DANGER_BORDER: Self = Self(238, 96, 108, 255);
    pub const ACCENT: Self = Self(114, 174, 255, 255);
    pub const HOVER_RIM: Self = Self(236, 240, 248, 215);
    pub const SLIDER_TRACK: Self = Self(14, 16, 20, 255);
    pub const TEXT_PRIMARY: Self = Self(244, 247, 252, 255);
    pub const TEXT_MUTED: Self = Self(148, 158, 176, 255);
    pub const MINT: Self = Self(74, 212, 152, 255);
    pub const AMBER: Self = Self(244, 174, 62, 255);

    // Harmonized monochrome slate keycap hierarchy (typing vs modifiers vs Indigo-Slate primary)
    pub const KEY_ALPHA: Self = Self(41, 46, 57, 244);
    pub const KEY_MOD: Self = Self(27, 31, 39, 244);
    pub const KEY_RIM: Self = Self(255, 255, 255, 20);
    pub const KEY_PRIMARY: Self = Self(42, 63, 98, 246);
    pub const KEY_PRIMARY_HOVER: Self = Self(56, 82, 126, 250);
    pub const KEY_PRIMARY_BORDER: Self = Self(114, 174, 255, 145);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FontWeight {
    Regular,
    Medium,
    SemiBold,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IconKind {
    Monitor,
    Window,
    Gear,
    Close,
    Plus,
    Recenter,
    Keyboard,
    Audio,
    AudioMuted,
    MoreDots,
    ChevronDown,
    Save,
    Chart,
    Pin,
    Lock,
    Unlock,
    BlockInput,
    Curve,
    Globe,
    Headset,
    Hand,
    Sun,
    Droplet,
    Resize,
    Trash,
    Copy,
    Paste,
    Mic,
    Numpad,
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,
    Backspace,
    CornerDownLeft,
    Shift,
    Eye,
    Screenshot,
}

static FONT_REGULAR: OnceLock<FontRef<'static>> = OnceLock::new();
static FONT_MEDIUM: OnceLock<FontRef<'static>> = OnceLock::new();
static FONT_SEMIBOLD: OnceLock<FontRef<'static>> = OnceLock::new();
static CJK_FALLBACK_FONT: OnceLock<Option<FontArc>> = OnceLock::new();

fn inter_font(weight: FontWeight) -> &'static FontRef<'static> {
    match weight {
        FontWeight::Regular => FONT_REGULAR.get_or_init(|| {
            FontRef::try_from_slice(include_bytes!("../resources/Inter-Regular.ttf"))
                .expect("embedded Inter-Regular.ttf is valid")
        }),
        FontWeight::Medium => FONT_MEDIUM.get_or_init(|| {
            FontRef::try_from_slice(include_bytes!("../resources/Inter-Medium.ttf"))
                .expect("embedded Inter-Medium.ttf is valid")
        }),
        FontWeight::SemiBold => FONT_SEMIBOLD.get_or_init(|| {
            FontRef::try_from_slice(include_bytes!("../resources/Inter-SemiBold.ttf"))
                .expect("embedded Inter-SemiBold.ttf is valid")
        }),
    }
}

/// Lazily loads a system CJK font so JIS key legends, window titles, and Windows toast
/// notifications render crisply on Quest / Pico / VIVE without bloating APK size.
fn cjk_fallback_font() -> Option<&'static FontArc> {
    CJK_FALLBACK_FONT
        .get_or_init(|| {
            let candidates: &[&str] = &[
                "/system/fonts/NotoSansCJK-Regular.ttc",
                "/system/fonts/NotoSansJP-Regular.otf",
                "/system/fonts/DroidSansFallback.ttf",
                r"C:\Windows\Fonts\YuGothM.ttc",
                r"C:\Windows\Fonts\meiryo.ttc",
            ];
            for path in candidates {
                if let Ok(bytes) = std::fs::read(path)
                    && let Ok(font) = FontArc::try_from_vec(bytes)
                {
                    return Some(font);
                }
            }
            None
        })
        .as_ref()
}

/// Lightweight CPU RGBA8 canvas with smooth SDF rounded shapes, procedural vector icons,
/// interactive sliders, tooltips, and dual-font text rendering.
pub struct UiCanvas {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl UiCanvas {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            pixels: vec![0u8; (width * height * 4) as usize],
        }
    }

    pub fn clear(&mut self, color: Rgba) {
        for px in self.pixels.chunks_exact_mut(4) {
            px[0] = color.0;
            px[1] = color.1;
            px[2] = color.2;
            px[3] = color.3;
        }
    }

    #[inline]
    pub fn from_pixels(width: u32, height: u32, pixels: Vec<u8>) -> Self {
        debug_assert_eq!(pixels.len(), (width * height * 4) as usize);
        Self {
            width,
            height,
            pixels,
        }
    }

    /// Overwrites a sub-rectangle `[x..x+w, y..y+h)` with a uniform RGBA color (no blending).
    pub fn fill_rect_replace(&mut self, x: u32, y: u32, w: u32, h: u32, color: Rgba) {
        let x0 = x.min(self.width);
        let y0 = y.min(self.height);
        let x1 = (x + w).min(self.width);
        let y1 = (y + h).min(self.height);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let stride = (self.width * 4) as usize;
        for py in y0..y1 {
            let row = py as usize * stride;
            for px in x0..x1 {
                let off = row + (px * 4) as usize;
                self.pixels[off] = color.0;
                self.pixels[off + 1] = color.1;
                self.pixels[off + 2] = color.2;
                self.pixels[off + 3] = color.3;
            }
        }
    }

    /// Copies a sub-rectangle `[x..x+w, y..y+h)` from a matching-dimension RGBA buffer into `self`.
    pub fn copy_rect_from(&mut self, src: &[u8], x: u32, y: u32, w: u32, h: u32) {
        let x0 = x.min(self.width);
        let y0 = y.min(self.height);
        let x1 = (x + w).min(self.width);
        let y1 = (y + h).min(self.height);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let stride = (self.width * 4) as usize;
        let row_bytes = ((x1 - x0) * 4) as usize;
        let col_off = (x0 * 4) as usize;
        for py in y0..y1 {
            let off = py as usize * stride + col_off;
            self.pixels[off..off + row_bytes].copy_from_slice(&src[off..off + row_bytes]);
        }
    }

    /// Extracts a tightly-packed RGBA sub-rectangle `[x..x+w, y..y+h)` for partial GPU texture upload.
    pub fn extract_rect(&self, x: u32, y: u32, w: u32, h: u32) -> Vec<u8> {
        let x0 = x.min(self.width);
        let y0 = y.min(self.height);
        let x1 = (x + w).min(self.width);
        let y1 = (y + h).min(self.height);
        let rw = x1.saturating_sub(x0);
        let rh = y1.saturating_sub(y0);
        let mut out = vec![0u8; (rw * rh * 4) as usize];
        if rw == 0 || rh == 0 {
            return out;
        }
        let src_stride = (self.width * 4) as usize;
        let dst_stride = (rw * 4) as usize;
        let col_off = (x0 * 4) as usize;
        for row in 0..rh as usize {
            let src_off = (y0 as usize + row) * src_stride + col_off;
            let dst_off = row * dst_stride;
            out[dst_off..dst_off + dst_stride]
                .copy_from_slice(&self.pixels[src_off..src_off + dst_stride]);
        }
        out
    }

    #[inline]
    fn blend_pixel_u8(&mut self, idx: usize, color: Rgba, sa_u8: u8) {
        if sa_u8 == 0 {
            return;
        }
        if sa_u8 == 255 {
            self.pixels[idx] = color.0;
            self.pixels[idx + 1] = color.1;
            self.pixels[idx + 2] = color.2;
            self.pixels[idx + 3] = 255;
            return;
        }
        let da_u8 = self.pixels[idx + 3];
        if da_u8 == 0 {
            self.pixels[idx] = color.0;
            self.pixels[idx + 1] = color.1;
            self.pixels[idx + 2] = color.2;
            self.pixels[idx + 3] = sa_u8;
            return;
        }
        if da_u8 == 255 {
            let sa = sa_u8 as u32;
            let inv = 255 - sa;
            self.pixels[idx] = ((color.0 as u32 * sa + self.pixels[idx] as u32 * inv + 127) / 255) as u8;
            self.pixels[idx + 1] =
                ((color.1 as u32 * sa + self.pixels[idx + 1] as u32 * inv + 127) / 255) as u8;
            self.pixels[idx + 2] =
                ((color.2 as u32 * sa + self.pixels[idx + 2] as u32 * inv + 127) / 255) as u8;
            return;
        }
        // General Porter-Duff over with semi-transparent destination (integer math, zero float div)
        let sa = sa_u8 as u32;
        let da = da_u8 as u32;
        let da_scaled = (da * (255 - sa) + 127) / 255;
        let out_a = sa + da_scaled;
        if out_a == 0 {
            return;
        }
        let half = out_a / 2;
        self.pixels[idx] =
            ((color.0 as u32 * sa + self.pixels[idx] as u32 * da_scaled + half) / out_a) as u8;
        self.pixels[idx + 1] =
            ((color.1 as u32 * sa + self.pixels[idx + 1] as u32 * da_scaled + half) / out_a) as u8;
        self.pixels[idx + 2] =
            ((color.2 as u32 * sa + self.pixels[idx + 2] as u32 * da_scaled + half) / out_a) as u8;
        self.pixels[idx + 3] = out_a.min(255) as u8;
    }

    #[inline]
    fn blend_pixel(&mut self, x: i32, y: i32, color: Rgba, coverage: f32) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 || coverage <= 0.0 {
            return;
        }
        let sa_u8 = (color.3 as f32 * coverage.clamp(0.0, 1.0) + 0.5) as u8;
        let idx = ((y as u32 * self.width + x as u32) * 4) as usize;
        self.blend_pixel_u8(idx, color, sa_u8);
    }

    #[inline]
    fn blend_span_solid(&mut self, py: i32, x0: i32, x1: i32, color: Rgba) {
        if x0 >= x1 || color.3 == 0 {
            return;
        }
        let sa_u8 = color.3;
        let row_start = (py as u32 * self.width) as usize;
        for px in x0..x1 {
            let idx = (row_start + px as usize) * 4;
            self.blend_pixel_u8(idx, color, sa_u8);
        }
    }

    pub fn fill_rounded_rect(&mut self, x: f32, y: f32, w: f32, h: f32, radius: f32, color: Rgba) {
        if w <= 0.0 || h <= 0.0 || color.3 == 0 {
            return;
        }
        let r = radius.min(w * 0.5).min(h * 0.5).max(0.0);
        let x0 = (x.floor() as i32 - 1).max(0);
        let y0 = (y.floor() as i32 - 1).max(0);
        let x1 = ((x + w).ceil() as i32 + 1).min(self.width as i32);
        let y1 = ((y + h).ceil() as i32 + 1).min(self.height as i32);
        if x0 >= x1 || y0 >= y1 {
            return;
        }

        let cx = x + w * 0.5;
        let cy = y + h * 0.5;
        let hx = w * 0.5 - r;
        let hy = h * 0.5 - r;

        // Interior span bounds where every pixel has exact coverage = 1.0 (zero SDF / sqrt needed)
        let inner_x0 = ((x + r + 1.0).ceil() as i32).clamp(x0, x1);
        let inner_x1 = ((x + w - r - 1.0).floor() as i32).clamp(inner_x0, x1);
        let inner_y0 = ((y + r + 1.0).ceil() as i32).clamp(y0, y1);
        let inner_y1 = ((y + h - r - 1.0).floor() as i32).clamp(inner_y0, y1);
        let core_x0 = ((x + 1.0).ceil() as i32).clamp(x0, x1);
        let core_x1 = ((x + w - 1.0).floor() as i32).clamp(core_x0, x1);

        for py in y0..y1 {
            let dy = ((py as f32 + 0.5) - cy).abs() - hy;
            // Inside the vertical straight band (between top and bottom corner arcs):
            // the entire horizontal core [core_x0..core_x1) has coverage = 1.0.
            let (solid_x0, solid_x1) = if py >= inner_y0 && py < inner_y1 {
                (core_x0, core_x1)
            } else if dy <= -0.5 && py >= (y + 1.0).ceil() as i32 && py < (y + h - 1.0).floor() as i32 {
                (inner_x0, inner_x1)
            } else {
                (x0, x0)
            };

            if solid_x0 < solid_x1 {
                // Left edge/corner strip
                for px in x0..solid_x0 {
                    let dx = ((px as f32 + 0.5) - cx).abs() - hx;
                    let ax = dx.max(0.0);
                    let ay = dy.max(0.0);
                    let dist = (ax * ax + ay * ay).sqrt() + dx.max(dy).min(0.0) - r;
                    if dist < 0.5 {
                        self.blend_pixel(px, py, color, (0.5 - dist).clamp(0.0, 1.0));
                    }
                }
                // Fast solid interior span (zero SDF, zero sqrt)
                self.blend_span_solid(py, solid_x0, solid_x1, color);
                // Right edge/corner strip
                for px in solid_x1..x1 {
                    let dx = ((px as f32 + 0.5) - cx).abs() - hx;
                    let ax = dx.max(0.0);
                    let ay = dy.max(0.0);
                    let dist = (ax * ax + ay * ay).sqrt() + dx.max(dy).min(0.0) - r;
                    if dist < 0.5 {
                        self.blend_pixel(px, py, color, (0.5 - dist).clamp(0.0, 1.0));
                    }
                }
            } else {
                for px in x0..x1 {
                    let dx = ((px as f32 + 0.5) - cx).abs() - hx;
                    let ax = dx.max(0.0);
                    let ay = dy.max(0.0);
                    let dist = (ax * ax + ay * ay).sqrt() + dx.max(dy).min(0.0) - r;
                    if dist < 0.5 {
                        self.blend_pixel(px, py, color, (0.5 - dist).clamp(0.0, 1.0));
                    }
                }
            }
        }
    }

    pub fn stroke_rounded_rect(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        thickness: f32,
        color: Rgba,
    ) {
        if w <= 0.0 || h <= 0.0 || thickness <= 0.0 || color.3 == 0 {
            return;
        }
        let r = radius.min(w * 0.5).min(h * 0.5).max(0.0);
        let pad = thickness.ceil() as i32 + 2;
        let x0 = (x.floor() as i32 - pad).max(0);
        let y0 = (y.floor() as i32 - pad).max(0);
        let x1 = ((x + w).ceil() as i32 + pad).min(self.width as i32);
        let y1 = ((y + h).ceil() as i32 + pad).min(self.height as i32);
        if x0 >= x1 || y0 >= y1 {
            return;
        }

        let cx = x + w * 0.5;
        let cy = y + h * 0.5;
        let hx = w * 0.5 - r;
        let hy = h * 0.5 - r;
        let half_t = thickness * 0.5;

        // Hollow interior box guaranteed to have zero stroke coverage (skips ~95%+ of pixels!)
        let margin = half_t + 1.5;
        let hole_x0 = ((x + margin).ceil() as i32).clamp(x0, x1);
        let hole_x1 = ((x + w - margin).floor() as i32).clamp(hole_x0, x1);
        let hole_y0 = ((y + r.max(margin) + 1.0).ceil() as i32).clamp(y0, y1);
        let hole_y1 = ((y + h - r.max(margin) - 1.0).floor() as i32).clamp(hole_y0, y1);
        let corner_hole_x0 = ((x + r + margin).ceil() as i32).clamp(x0, x1);
        let corner_hole_x1 = ((x + w - r - margin).floor() as i32).clamp(corner_hole_x0, x1);
        let inner_top_y = (y + margin).ceil() as i32;
        let inner_bot_y = (y + h - margin).floor() as i32;

        for py in y0..y1 {
            let dy = ((py as f32 + 0.5) - cy).abs() - hy;
            let (skip_x0, skip_x1) = if py >= hole_y0 && py < hole_y1 {
                (hole_x0, hole_x1)
            } else if py >= inner_top_y && py < inner_bot_y {
                (corner_hole_x0, corner_hole_x1)
            } else {
                (x0, x0)
            };

            if skip_x0 < skip_x1 {
                for px in x0..skip_x0 {
                    let dx = ((px as f32 + 0.5) - cx).abs() - hx;
                    let ax = dx.max(0.0);
                    let ay = dy.max(0.0);
                    let dist = ((ax * ax + ay * ay).sqrt() + dx.max(dy).min(0.0) - r).abs() - half_t;
                    if dist < 0.5 {
                        self.blend_pixel(px, py, color, (0.5 - dist).clamp(0.0, 1.0));
                    }
                }
                for px in skip_x1..x1 {
                    let dx = ((px as f32 + 0.5) - cx).abs() - hx;
                    let ax = dx.max(0.0);
                    let ay = dy.max(0.0);
                    let dist = ((ax * ax + ay * ay).sqrt() + dx.max(dy).min(0.0) - r).abs() - half_t;
                    if dist < 0.5 {
                        self.blend_pixel(px, py, color, (0.5 - dist).clamp(0.0, 1.0));
                    }
                }
            } else {
                for px in x0..x1 {
                    let dx = ((px as f32 + 0.5) - cx).abs() - hx;
                    let ax = dx.max(0.0);
                    let ay = dy.max(0.0);
                    let dist = ((ax * ax + ay * ay).sqrt() + dx.max(dy).min(0.0) - r).abs() - half_t;
                    if dist < 0.5 {
                        self.blend_pixel(px, py, color, (0.5 - dist).clamp(0.0, 1.0));
                    }
                }
            }
        }
    }

    /// Draws a single seamless inverted-L keycap (ISO/JIS Enter) as the exact SDF union of its
    /// top wing `[tx, ty, tw, th]` and right vertical stem `[bx, ty, bw, (by + bh) - ty]`.
    pub fn draw_l_shaped_key(
        &mut self,
        top: [f32; 4],
        bot: [f32; 4],
        radius: f32,
        fill: Rgba,
        border: Option<(f32, Rgba)>,
    ) {
        let [tx, ty, tw, th] = top;
        let [bx, by, bw, bh] = bot;
        let stem_x = bx;
        let stem_y = ty;
        let stem_w = bw;
        let stem_h = (by + bh) - ty;

        let r1 = radius.min(tw * 0.5).min(th * 0.5).max(0.0);
        let r2 = radius.min(stem_w * 0.5).min(stem_h * 0.5).max(0.0);
        let pad = border.map_or(2, |(t, _)| t.ceil() as i32 + 2);

        let x0 = (tx.min(bx).floor() as i32 - pad).max(0);
        let y0 = (ty.floor() as i32 - pad).max(0);
        let x1 = ((tx + tw).max(bx + bw).ceil() as i32 + pad).min(self.width as i32);
        let y1 = ((by + bh).ceil() as i32 + pad).min(self.height as i32);

        let c1x = tx + tw * 0.5;
        let c1y = ty + th * 0.5;
        let h1x = tw * 0.5 - r1;
        let h1y = th * 0.5 - r1;

        let c2x = stem_x + stem_w * 0.5;
        let c2y = stem_y + stem_h * 0.5;
        let h2x = stem_w * 0.5 - r2;
        let h2y = stem_h * 0.5 - r2;

        let half_t = border.map_or(0.0, |(t, _)| t * 0.5);

        for py in y0..y1 {
            let fy = py as f32 + 0.5;
            let dy1 = (fy - c1y).abs() - h1y;
            let dy2 = (fy - c2y).abs() - h2y;
            let ay1 = dy1.max(0.0);
            let ay2 = dy2.max(0.0);
            for px in x0..x1 {
                let fx = px as f32 + 0.5;
                let dx1 = (fx - c1x).abs() - h1x;
                let ax1 = dx1.max(0.0);
                let d1 = (ax1 * ax1 + ay1 * ay1).sqrt() + dx1.max(dy1).min(0.0) - r1;

                let dx2 = (fx - c2x).abs() - h2x;
                let ax2 = dx2.max(0.0);
                let d2 = (ax2 * ax2 + ay2 * ay2).sqrt() + dx2.max(dy2).min(0.0) - r2;

                let dist = d1.min(d2);
                if dist < 0.5 {
                    self.blend_pixel(px, py, fill, (0.5 - dist).clamp(0.0, 1.0));
                }
                if let Some((_, bcol)) = border {
                    let bdist = dist.abs() - half_t;
                    if bdist < 0.5 {
                        self.blend_pixel(px, py, bcol, (0.5 - bdist).clamp(0.0, 1.0));
                    }
                }
            }
        }
    }

    pub fn fill_circle(&mut self, cx: f32, cy: f32, radius: f32, color: Rgba) {
        let x0 = ((cx - radius).floor() as i32 - 1).max(0);
        let y0 = ((cy - radius).floor() as i32 - 1).max(0);
        let x1 = ((cx + radius).ceil() as i32 + 1).min(self.width as i32);
        let y1 = ((cy + radius).ceil() as i32 + 1).min(self.height as i32);
        for py in y0..y1 {
            let dy = (py as f32 + 0.5) - cy;
            for px in x0..x1 {
                let dx = (px as f32 + 0.5) - cx;
                let dist = dx.hypot(dy) - radius;
                if dist < 1.0 {
                    self.blend_pixel(px, py, color, (0.5 - dist).clamp(0.0, 1.0));
                }
            }
        }
    }

    pub fn stroke_circle(&mut self, cx: f32, cy: f32, radius: f32, thickness: f32, color: Rgba) {
        let half_t = thickness * 0.5;
        let outer = radius + half_t + 2.0;
        let x0 = ((cx - outer).floor() as i32).max(0);
        let y0 = ((cy - outer).floor() as i32).max(0);
        let x1 = ((cx + outer).ceil() as i32).min(self.width as i32);
        let y1 = ((cy + outer).ceil() as i32).min(self.height as i32);
        for py in y0..y1 {
            let dy = (py as f32 + 0.5) - cy;
            for px in x0..x1 {
                let dx = (px as f32 + 0.5) - cx;
                let dist = (dx.hypot(dy) - radius).abs() - half_t;
                if dist < 1.0 {
                    self.blend_pixel(px, py, color, (0.5 - dist).clamp(0.0, 1.0));
                }
            }
        }
    }

    /// Anti-aliased rounded-cap line segment (capsule SDF).
    pub fn draw_line(
        &mut self,
        x0_f: f32,
        y0_f: f32,
        x1_f: f32,
        y1_f: f32,
        thickness: f32,
        color: Rgba,
    ) {
        let half_t = thickness * 0.5;
        let pad = half_t + 2.0;
        let min_x = (x0_f.min(x1_f) - pad).floor() as i32;
        let max_x = (x0_f.max(x1_f) + pad).ceil() as i32;
        let min_y = (y0_f.min(y1_f) - pad).floor() as i32;
        let max_y = (y0_f.max(y1_f) + pad).ceil() as i32;

        let bx = x1_f - x0_f;
        let by = y1_f - y0_f;
        let len_sq = (bx * bx + by * by).max(1e-5);

        for py in min_y.max(0)..max_y.min(self.height as i32) {
            let p_y = py as f32 + 0.5 - y0_f;
            for px in min_x.max(0)..max_x.min(self.width as i32) {
                let p_x = px as f32 + 0.5 - x0_f;
                let h = ((p_x * bx + p_y * by) / len_sq).clamp(0.0, 1.0);
                let dist = (p_x - bx * h).hypot(p_y - by * h) - half_t;
                if dist < 1.0 {
                    self.blend_pixel(px, py, color, (0.5 - dist).clamp(0.0, 1.0));
                }
            }
        }
    }

    /// Draws a precision hairline horizontal slider with Indigo-Sky fill and optical white knob.
    pub fn draw_slider(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        fraction: f32,
        hovered: bool,
    ) {
        let frac = fraction.clamp(0.0, 1.0);
        let track_h = (h * 0.22).clamp(4.0, 6.0);
        let track_y = y + (h - track_h) * 0.5;
        let track_pad = 10.0;
        let inner_w = (w - track_pad * 2.0).max(12.0);
        let tx = x + track_pad;

        self.fill_rounded_rect(tx, track_y, inner_w, track_h, track_h * 0.5, Rgba::SLIDER_TRACK);
        let fill_w = (inner_w * frac).max(track_h);
        self.fill_rounded_rect(tx, track_y, fill_w, track_h, track_h * 0.5, Rgba::ACCENT);

        let knob_x = tx + inner_w * frac;
        let knob_y = y + h * 0.5;
        let knob_r = if hovered { 8.5 } else { 7.0 };
        self.fill_circle(knob_x, knob_y, knob_r + 2.0, Rgba(10, 12, 16, 215));
        self.fill_circle(knob_x, knob_y, knob_r, Rgba::TEXT_PRIMARY);
    }

    /// Draws crisp 24x24 Lucide-style stroke vector icons (ISC-compatible geometric paths)
    /// centered at `(cx, cy)` with uniform stroke weight and smooth anti-aliased round caps/joins.
    pub fn draw_icon(&mut self, icon: IconKind, cx: f32, cy: f32, size: f32, color: Rgba) {
        let mut p = IconPainter::new(self, cx, cy, size, color);
        match icon {
            IconKind::Monitor => {
                p.stroke_rect(2.0, 3.0, 20.0, 14.0, 2.0);
                p.line(8.0, 21.0, 16.0, 21.0);
                p.line(12.0, 17.0, 12.0, 21.0);
            }
            IconKind::Window => {
                p.stroke_rect(2.0, 4.0, 20.0, 16.0, 2.0);
                p.line(2.0, 9.0, 22.0, 9.0);
                p.fill_dot(6.0, 6.5, 0.9);
                p.fill_dot(9.0, 6.5, 0.9);
            }
            IconKind::Gear => {
                p.stroke_circle(12.0, 12.0, 3.2);
                p.stroke_circle(12.0, 12.0, 7.2);
                for i in 0..8 {
                    let ang = (i as f32) * std::f32::consts::FRAC_PI_4;
                    let (s, c) = ang.sin_cos();
                    p.line(12.0 + c * 7.2, 12.0 + s * 7.2, 12.0 + c * 10.2, 12.0 + s * 10.2);
                }
            }
            IconKind::Close => {
                p.line(18.0, 6.0, 6.0, 18.0);
                p.line(6.0, 6.0, 18.0, 18.0);
            }
            IconKind::Plus => {
                p.stroke_circle(12.0, 12.0, 9.5);
                p.line(12.0, 8.0, 12.0, 16.0);
                p.line(8.0, 12.0, 16.0, 12.0);
            }
            IconKind::Recenter => {
                p.stroke_circle(12.0, 12.0, 7.5);
                p.fill_dot(12.0, 12.0, 2.0);
                p.line(12.0, 2.0, 12.0, 5.2);
                p.line(12.0, 18.8, 12.0, 22.0);
                p.line(2.0, 12.0, 5.2, 12.0);
                p.line(18.8, 12.0, 22.0, 12.0);
            }
            IconKind::Keyboard => {
                p.stroke_rect(2.0, 5.0, 20.0, 14.0, 2.2);
                for &kx in &[6.0, 10.0, 14.0, 18.0] {
                    p.fill_dot(kx, 9.5, 1.0);
                }
                for &kx in &[7.5, 12.0, 16.5] {
                    p.fill_dot(kx, 12.5, 1.0);
                }
                p.line(7.5, 15.8, 16.5, 15.8);
            }
            IconKind::Audio => {
                p.polyline(&[
                    (3.0, 9.5),
                    (7.5, 9.5),
                    (12.5, 5.0),
                    (12.5, 19.0),
                    (7.5, 14.5),
                    (3.0, 14.5),
                    (3.0, 9.5),
                ]);
                p.arc(13.5, 12.0, 4.0, -48.0, 48.0);
                p.arc(13.5, 12.0, 7.5, -52.0, 52.0);
            }
            IconKind::AudioMuted => {
                p.polyline(&[
                    (3.0, 9.5),
                    (7.5, 9.5),
                    (12.5, 5.0),
                    (12.5, 19.0),
                    (7.5, 14.5),
                    (3.0, 14.5),
                    (3.0, 9.5),
                ]);
                p.line_color(16.0, 9.0, 21.5, 15.0, Rgba::DANGER_BORDER);
                p.line_color(21.5, 9.0, 16.0, 15.0, Rgba::DANGER_BORDER);
            }
            IconKind::MoreDots => {
                p.fill_dot(5.5, 12.0, 1.8);
                p.fill_dot(12.0, 12.0, 1.8);
                p.fill_dot(18.5, 12.0, 1.8);
            }
            IconKind::ChevronDown => {
                p.polyline(&[(6.0, 9.0), (12.0, 15.0), (18.0, 9.0)]);
            }
            IconKind::Save => {
                p.polyline(&[
                    (5.0, 3.0),
                    (16.5, 3.0),
                    (21.0, 7.5),
                    (21.0, 19.5),
                    (19.5, 21.0),
                    (4.5, 21.0),
                    (3.0, 19.5),
                    (3.0, 4.5),
                    (5.0, 3.0),
                ]);
                p.stroke_rect(7.0, 3.0, 8.0, 5.5, 1.0);
                p.stroke_rect(6.5, 13.0, 11.0, 8.0, 1.0);
            }
            IconKind::Chart => {
                p.line(3.5, 20.0, 20.5, 20.0);
                p.line(7.0, 17.0, 7.0, 12.0);
                p.line(12.0, 17.0, 12.0, 5.0);
                p.line(17.0, 17.0, 17.0, 9.0);
            }
            IconKind::Pin => {
                p.line(12.0, 17.0, 12.0, 22.0);
                p.polyline(&[
                    (8.0, 4.0),
                    (16.0, 4.0),
                    (15.0, 11.0),
                    (18.5, 15.0),
                    (5.5, 15.0),
                    (9.0, 11.0),
                    (8.0, 4.0),
                ]);
            }
            IconKind::Lock => {
                // Classic Lucide closed padlock: stroked body + smooth U-shackle + keyhole dot
                p.stroke_rect(4.5, 11.0, 15.0, 10.0, 2.2);
                p.line(8.0, 11.0, 8.0, 7.5);
                p.arc(12.0, 7.5, 4.0, 180.0, 360.0);
                p.line(16.0, 7.5, 16.0, 11.0);
                p.fill_dot(12.0, 16.0, 1.4);
            }
            IconKind::Unlock => {
                // Classic Lucide open padlock: stroked body + lifted open shackle + keyhole dot
                p.stroke_rect(4.5, 11.0, 15.0, 10.0, 2.2);
                p.line(8.0, 11.0, 8.0, 7.5);
                p.arc(12.0, 7.5, 4.0, 180.0, 325.0);
                p.fill_dot(12.0, 16.0, 1.4);
            }
            IconKind::BlockInput => {
                p.stroke_circle(12.0, 12.0, 9.0);
                p.line(5.8, 5.8, 18.2, 18.2);
            }
            IconKind::Curve => {
                p.arc(12.0, 20.5, 11.5, 225.0, 315.0);
            }
            IconKind::Globe => {
                p.stroke_circle(12.0, 12.0, 9.0);
                p.line(3.2, 12.0, 20.8, 12.0);
                p.arc(7.5, 12.0, 8.5, -52.0, 52.0);
                p.arc(16.5, 12.0, 8.5, 128.0, 232.0);
            }
            IconKind::Headset => {
                p.stroke_rect(2.5, 7.0, 19.0, 10.5, 3.0);
                p.polyline(&[(9.0, 17.5), (12.0, 14.5), (15.0, 17.5)]);
                p.fill_dot(7.5, 12.0, 1.4);
                p.fill_dot(16.5, 12.0, 1.4);
            }
            IconKind::Hand => {
                p.line(12.0, 3.5, 12.0, 13.5);
                p.line(8.5, 5.0, 8.5, 13.5);
                p.line(15.5, 5.5, 15.5, 13.5);
                p.arc(12.0, 14.5, 5.5, 0.0, 180.0);
            }
            IconKind::Sun => {
                p.stroke_circle(12.0, 12.0, 4.0);
                for i in 0..8 {
                    let ang = (i as f32) * std::f32::consts::FRAC_PI_4;
                    let (s, c) = ang.sin_cos();
                    p.line(12.0 + c * 7.2, 12.0 + s * 7.2, 12.0 + c * 9.8, 12.0 + s * 9.8);
                }
            }
            IconKind::Droplet => {
                p.arc(12.0, 14.2, 5.8, -18.0, 198.0);
                p.line(12.0, 3.0, 6.6, 12.2);
                p.line(12.0, 3.0, 17.4, 12.2);
            }
            IconKind::Resize => {
                p.line(5.0, 19.0, 19.0, 5.0);
                p.polyline(&[(13.5, 5.0), (19.0, 5.0), (19.0, 10.5)]);
                p.polyline(&[(5.0, 13.5), (5.0, 19.0), (10.5, 19.0)]);
            }
            IconKind::Trash => {
                p.line(3.5, 6.0, 20.5, 6.0);
                p.polyline(&[(8.5, 6.0), (9.5, 3.5), (14.5, 3.5), (15.5, 6.0)]);
                p.polyline(&[(6.0, 6.0), (7.0, 20.5), (17.0, 20.5), (18.0, 6.0)]);
                p.line(10.0, 10.5, 10.0, 16.5);
                p.line(14.0, 10.5, 14.0, 16.5);
            }
            IconKind::Copy => {
                p.stroke_rect(8.5, 8.5, 12.0, 12.0, 2.0);
                p.polyline(&[(5.5, 15.5), (4.0, 15.5), (4.0, 4.0), (15.5, 4.0), (15.5, 5.5)]);
            }
            IconKind::Paste => {
                p.stroke_rect(5.0, 4.5, 14.0, 16.5, 2.0);
                p.stroke_rect(8.5, 2.5, 7.0, 3.8, 1.2);
                p.line(8.5, 11.5, 15.5, 11.5);
                p.line(8.5, 15.5, 13.5, 15.5);
            }
            IconKind::Mic => {
                p.stroke_rect(9.0, 2.5, 6.0, 11.0, 3.0);
                p.arc(12.0, 10.8, 6.0, 0.0, 180.0);
                p.line(12.0, 16.8, 12.0, 21.2);
                p.line(8.5, 21.2, 15.5, 21.2);
            }
            IconKind::Numpad => {
                for row in 0..3 {
                    let ky = 5.5 + row as f32 * 6.5;
                    for col in 0..3 {
                        let kx = 5.5 + col as f32 * 6.5;
                        p.fill_dot(kx, ky, 1.85);
                    }
                }
            }
            IconKind::ArrowUp => {
                p.line(12.0, 19.0, 12.0, 5.0);
                p.polyline(&[(6.0, 11.0), (12.0, 5.0), (18.0, 11.0)]);
            }
            IconKind::ArrowDown => {
                p.line(12.0, 5.0, 12.0, 19.0);
                p.polyline(&[(6.0, 13.0), (12.0, 19.0), (18.0, 13.0)]);
            }
            IconKind::ArrowLeft => {
                p.line(19.0, 12.0, 5.0, 12.0);
                p.polyline(&[(11.0, 6.0), (5.0, 12.0), (11.0, 18.0)]);
            }
            IconKind::ArrowRight => {
                p.line(5.0, 12.0, 19.0, 12.0);
                p.polyline(&[(13.0, 6.0), (19.0, 12.0), (13.0, 18.0)]);
            }
            IconKind::Backspace => {
                p.polyline(&[
                    (9.2, 5.5),
                    (20.5, 5.5),
                    (20.5, 18.5),
                    (9.2, 18.5),
                    (3.2, 12.0),
                    (9.2, 5.5),
                ]);
                p.line(12.2, 9.5, 16.8, 14.5);
                p.line(16.8, 9.5, 12.2, 14.5);
            }
            IconKind::CornerDownLeft => {
                p.polyline(&[(19.0, 6.0), (19.0, 13.5), (5.5, 13.5)]);
                p.polyline(&[(10.0, 9.0), (5.5, 13.5), (10.0, 18.0)]);
            }
            IconKind::Shift => {
                p.polyline(&[
                    (12.0, 4.0),
                    (20.0, 12.5),
                    (15.5, 12.5),
                    (15.5, 19.5),
                    (8.5, 19.5),
                    (8.5, 12.5),
                    (4.0, 12.5),
                    (12.0, 4.0),
                ]);
            }
            IconKind::Eye => {
                p.polyline(&[
                    (2.5, 12.0),
                    (5.5, 8.2),
                    (8.8, 6.3),
                    (12.0, 5.7),
                    (15.2, 6.3),
                    (18.5, 8.2),
                    (21.5, 12.0),
                    (18.5, 15.8),
                    (15.2, 17.7),
                    (12.0, 18.3),
                    (8.8, 17.7),
                    (5.5, 15.8),
                    (2.5, 12.0),
                ]);
                p.stroke_circle(12.0, 12.0, 3.0);
            }
            IconKind::Screenshot => {
                // Lucide "scan": four capture-region corner brackets + a crosshair dot
                p.polyline(&[(3.0, 8.0), (3.0, 3.0), (8.0, 3.0)]);
                p.polyline(&[(16.0, 3.0), (21.0, 3.0), (21.0, 8.0)]);
                p.polyline(&[(21.0, 16.0), (21.0, 21.0), (16.0, 21.0)]);
                p.polyline(&[(8.0, 21.0), (3.0, 21.0), (3.0, 16.0)]);
                p.line(8.0, 12.0, 16.0, 12.0);
                p.line(12.0, 8.0, 12.0, 16.0);
            }
        }
    }

    pub fn measure_text_width_weighted(&self, text: &str, size_px: f32, weight: FontWeight) -> f32 {
        let primary = inter_font(weight).as_scaled(PxScale::from(size_px));
        let fallback = cjk_fallback_font().map(|f| f.as_scaled(PxScale::from(size_px)));
        let mut width = 0.0f32;
        let mut prev_primary: Option<ab_glyph::GlyphId> = None;
        for ch in text.chars() {
            let gid = primary.glyph_id(ch);
            if gid.0 != 0 {
                if let Some(prev) = prev_primary {
                    width += primary.kern(prev, gid);
                }
                width += primary.h_advance(gid);
                prev_primary = Some(gid);
            } else {
                prev_primary = None;
                if let Some(fb) = &fallback {
                    width += fb.h_advance(fb.glyph_id(ch));
                } else {
                    width += size_px * 0.5;
                }
            }
        }
        width
    }

    /// Draws single-line Inter Medium text aligned left or centered inside `max_width`.
    pub fn draw_text(
        &mut self,
        text: &str,
        x: f32,
        y: f32,
        max_width: f32,
        size_px: f32,
        color: Rgba,
        centered: bool,
    ) {
        self.draw_text_weighted(text, x, y, max_width, size_px, FontWeight::Medium, color, centered);
    }

    /// Draws single-line Inter text with explicit weight (`Regular` / `Medium` / `SemiBold`),
    /// kerning, and CJK fallback.
    #[expect(clippy::too_many_arguments)]
    pub fn draw_text_weighted(
        &mut self,
        text: &str,
        x: f32,
        y: f32,
        max_width: f32,
        size_px: f32,
        weight: FontWeight,
        color: Rgba,
        centered: bool,
    ) {
        let primary = inter_font(weight).as_scaled(PxScale::from(size_px));
        let baseline_y = y + primary.ascent();
        self.draw_text_at_baseline(text, x, baseline_y, max_width, size_px, weight, color, centered);
    }

    /// Draws single-line text optically centered vertically (using Inter's cap height `0.727 em`)
    /// inside `[rx, ry, rw, rh]` so uppercase, lowercase, digits, and CJK share a rock-steady axis.
    #[expect(clippy::too_many_arguments)]
    pub fn draw_text_in_rect(
        &mut self,
        text: &str,
        rx: f32,
        ry: f32,
        rw: f32,
        rh: f32,
        size_px: f32,
        weight: FontWeight,
        color: Rgba,
        centered_x: bool,
    ) {
        // Inter cap height is ~0.727 * em; placing the baseline at center + cap_h/2 optically
        // centers capital letters, numerals, and mixed-case labels across buttons.
        let cap_h = size_px * 0.727;
        let baseline_y = ry + (rh + cap_h) * 0.5;
        self.draw_text_at_baseline(text, rx, baseline_y, rw, size_px, weight, color, centered_x);
    }

    #[expect(clippy::too_many_arguments)]
    fn draw_text_at_baseline(
        &mut self,
        text: &str,
        x: f32,
        baseline_y: f32,
        max_width: f32,
        size_px: f32,
        weight: FontWeight,
        color: Rgba,
        centered: bool,
    ) {
        let primary = inter_font(weight).as_scaled(PxScale::from(size_px));
        let fallback = cjk_fallback_font().map(|f| f.as_scaled(PxScale::from(size_px)));

        let (truncated, text_w) =
            self.truncate_to_width_measured(text, max_width, size_px, weight);
        let mut pen_x = if centered {
            x + ((max_width - text_w) * 0.5).max(0.0)
        } else {
            x
        };
        let mut prev_primary: Option<ab_glyph::GlyphId> = None;

        for ch in truncated.chars() {
            let gid = primary.glyph_id(ch);
            if gid.0 != 0 {
                if let Some(prev) = prev_primary {
                    pen_x += primary.kern(prev, gid);
                }
                let glyph = gid.with_scale_and_position(
                    PxScale::from(size_px),
                    ab_glyph::point(pen_x, baseline_y),
                );
                if let Some(outlined) = primary.outline_glyph(glyph) {
                    let bounds = outlined.px_bounds();
                    outlined.draw(|gx, gy, cov| {
                        self.blend_pixel(
                            bounds.min.x as i32 + gx as i32,
                            bounds.min.y as i32 + gy as i32,
                            color,
                            cov,
                        );
                    });
                }
                pen_x += primary.h_advance(gid);
                prev_primary = Some(gid);
            } else {
                prev_primary = None;
                if let Some(fb) = &fallback {
                    let fgid = fb.glyph_id(ch);
                    let glyph = fgid.with_scale_and_position(
                        PxScale::from(size_px),
                        ab_glyph::point(pen_x, baseline_y),
                    );
                    if let Some(outlined) = fb.outline_glyph(glyph) {
                        let bounds = outlined.px_bounds();
                        outlined.draw(|gx, gy, cov| {
                            self.blend_pixel(
                                bounds.min.x as i32 + gx as i32,
                                bounds.min.y as i32 + gy as i32,
                                color,
                                cov,
                            );
                        });
                    }
                    pen_x += fb.h_advance(fgid);
                } else {
                    pen_x += size_px * 0.5;
                }
            }
        }
    }

    fn truncate_to_width_measured(
        &self,
        text: &str,
        max_width: f32,
        size_px: f32,
        weight: FontWeight,
    ) -> (String, f32) {
        let full_w = self.measure_text_width_weighted(text, size_px, weight);
        if full_w <= max_width {
            return (text.to_owned(), full_w);
        }
        let ellipsis = "...";
        let ellipsis_w = self.measure_text_width_weighted(ellipsis, size_px, weight);
        let mut out = String::new();
        let mut cur_w = 0.0f32;
        for ch in text.chars() {
            let mut next = out.clone();
            next.push(ch);
            let next_w = self.measure_text_width_weighted(&next, size_px, weight);
            if next_w + ellipsis_w > max_width {
                break;
            }
            out = next;
            cur_w = next_w;
        }
        out.push_str(ellipsis);
        (out, cur_w + ellipsis_w)
    }
}

/// 24×24 viewBox stroke vector painter (Lucide grid conventions: uniform stroke weight, round caps).
struct IconPainter<'a> {
    canvas: &'a mut UiCanvas,
    ox: f32,
    oy: f32,
    scale: f32,
    stroke: f32,
    color: Rgba,
}

impl<'a> IconPainter<'a> {
    fn new(canvas: &'a mut UiCanvas, cx: f32, cy: f32, size: f32, color: Rgba) -> Self {
        let scale = size / 24.0;
        Self {
            canvas,
            ox: cx - size * 0.5,
            oy: cy - size * 0.5,
            scale,
            stroke: (2.05 * scale).clamp(1.5, 2.8),
            color,
        }
    }

    #[inline]
    fn px(&self, x: f32) -> f32 {
        self.ox + x * self.scale
    }

    #[inline]
    fn py(&self, y: f32) -> f32 {
        self.oy + y * self.scale
    }

    fn line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32) {
        self.line_color(x1, y1, x2, y2, self.color);
    }

    fn line_color(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, color: Rgba) {
        self.canvas
            .draw_line(self.px(x1), self.py(y1), self.px(x2), self.py(y2), self.stroke, color);
    }

    fn polyline(&mut self, pts: &[(f32, f32)]) {
        for pair in pts.windows(2) {
            self.line(pair[0].0, pair[0].1, pair[1].0, pair[1].1);
        }
    }

    fn stroke_rect(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32) {
        self.canvas.stroke_rounded_rect(
            self.px(x),
            self.py(y),
            w * self.scale,
            h * self.scale,
            r * self.scale,
            self.stroke,
            self.color,
        );
    }

    fn stroke_circle(&mut self, cx: f32, cy: f32, r: f32) {
        self.canvas
            .stroke_circle(self.px(cx), self.py(cy), r * self.scale, self.stroke, self.color);
    }

    fn fill_dot(&mut self, cx: f32, cy: f32, r: f32) {
        self.canvas
            .fill_circle(self.px(cx), self.py(cy), (r * self.scale).max(1.2), self.color);
    }

    fn arc(&mut self, cx: f32, cy: f32, r: f32, start_deg: f32, end_deg: f32) {
        let span = (end_deg - start_deg).abs();
        let steps = ((span / 12.0).ceil() as usize).clamp(4, 32);
        let mut prev: Option<(f32, f32)> = None;
        for i in 0..=steps {
            let deg = start_deg + (end_deg - start_deg) * (i as f32 / steps as f32);
            let rad = deg.to_radians();
            let pt = (cx + r * rad.cos(), cy + r * rad.sin());
            if let Some(p0) = prev {
                self.line(p0.0, p0.1, pt.0, pt.1);
            }
            prev = Some(pt);
        }
    }
}
