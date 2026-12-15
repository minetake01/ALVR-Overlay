//! Low-latency UI sound effect output for the OpenXR client.
//!
//! On Android (Meta Quest), opens a shared `LowLatency` AAudio output stream that mixes procedural
//! UI sound effects independently of the PC game audio stream.

use alvr_common::parking_lot::Mutex;
use alvr_overlay_client::{UiSoundEvent, UiSoundMixer};
use std::sync::Arc;

#[derive(Clone)]
pub struct UiAudioHandle {
    mixer: Arc<Mutex<UiSoundMixer>>,
}

impl UiAudioHandle {
    pub fn play(&self, event: UiSoundEvent) {
        self.mixer.lock().trigger(event);
    }
}

pub struct UiAudioPlayer {
    mixer: Arc<Mutex<UiSoundMixer>>,
    #[cfg(target_os = "android")]
    stream: Option<alvr_client_core::AaudioOutput>,
}

impl UiAudioPlayer {
    pub fn new() -> Self {
        let mixer = Arc::new(Mutex::new(UiSoundMixer::new(48_000)));

        #[cfg(target_os = "android")]
        let stream = Self::open_android_stream(&mixer);

        Self {
            mixer,
            #[cfg(target_os = "android")]
            stream,
        }
    }

    pub fn handle(&self) -> UiAudioHandle {
        UiAudioHandle {
            mixer: Arc::clone(&self.mixer),
        }
    }

    #[cfg(target_os = "android")]
    fn open_android_stream(mixer: &Arc<Mutex<UiSoundMixer>>) -> Option<alvr_client_core::AaudioOutput> {
        use alvr_common::{info, warn};

        let output = match alvr_client_core::AaudioOutput::open(
            2,
            48_000,
            None,
            false,
            {
                let mixer = Arc::clone(mixer);
                move |out| {
                    if let Some(mut guard) = mixer.try_lock() {
                        guard.mix_stereo_f32(out);
                    } else {
                        out.fill(0.0);
                    }
                }
            },
        ) {
            Ok(output) => output,
            Err(e) => {
                warn!("Overlay UI audio disabled (AAudio open failed: {e})");
                return None;
            }
        };

        let actual_sr = output.sample_rate();
        if actual_sr != 48_000 {
            *mixer.lock() = UiSoundMixer::new(actual_sr);
        }

        if let Err(e) = output.request_start() {
            warn!("Overlay UI audio disabled (AAudio request_start failed: {e})");
            return None;
        }

        info!("Overlay UI audio stream started ({actual_sr} Hz, stereo f32)");
        Some(output)
    }
}

#[cfg(target_os = "android")]
impl Drop for UiAudioPlayer {
    fn drop(&mut self) {
        if let Some(stream) = self.stream.take() {
            let _ = stream.request_stop();
        }
    }
}
