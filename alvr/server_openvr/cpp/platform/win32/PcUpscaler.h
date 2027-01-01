#pragma once

#include <d3d11.h>

#include <cstdint>
#include <memory>
#include <unordered_map>

#include "PcUpscalerD3D11.h"
#include "PcUpscalerVassVk.h"
#include "alvr_server/openvr_driver_wrap.h"

// Unified PC-side pre-encode upscaler facade owned by FrameRender.
// Selects between D3D11 FSR 1 (EASU + RCAS) and Vulkan VASS 1.3 (neural temporal SR + AA),
// automatically skips SteamVR compositor frames, manages Halton pose jitter state, and
// reports GPU timing to ALVR telemetry.
class PcUpscaler {
public:
    PcUpscaler() = default;
    ~PcUpscaler();

    bool Initialize(ID3D11Device* device, ID3D11DeviceContext* context);
    void Shutdown();

    bool IsEnabled() const { return m_enabled; }

    // Attempts to upscale layer 0 eye textures into dstW x dstH.
    // Returns true if outTex[0/1] and outBounds[0/1] should replace layer 0 for FrameRender.
    // Returns false when bypassed or on error (caller falls back to original layer 0).
    bool ProcessLayer0(
        ID3D11Texture2D* srcTex[2],
        const vr::VRTextureBounds_t srcBounds[2],
        uint32_t layer0Pid,
        const vr::HmdMatrix34_t& curPose,
        const vr::HmdRect2_t viewProj[2],
        uint32_t dstW,
        uint32_t dstH,
        ID3D11Texture2D* outTex[2],
        vr::VRTextureBounds_t outBounds[2]
    );

private:
    bool IsCompositorPid(uint32_t pid);

    bool m_enabled = false;
    bool m_useVass = false;
    bool m_poseJitter = false;
    float m_sharpness = 0.0f;
    bool m_wasBypassed = true;

    PcUpscalerD3D11 m_d3d11;
    std::unique_ptr<PcUpscalerVassVk> m_vass;
    std::unordered_map<uint32_t, bool> m_compositorPidCache;
};
