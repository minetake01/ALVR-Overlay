#pragma once

#include <d3d11.h>
#include <wrl.h>

#include <cstdint>

#include "alvr_server/openvr_driver_wrap.h"

using Microsoft::WRL::ComPtr;

// Lightweight D3D11 compute upscaler:
//   Pass 1: FSR 1-style EASU (12-tap edge-adaptive directional Lanczos2 with anti-ringing)
//   Pass 2: RCAS (5-tap Robust Contrast-Adaptive Sharpening)
// Also handles arbitrary VRTextureBounds_t cropping/Y-flip normalization into canonical
// top-down [0,1] output textures (y=0 top of view, y=H-1 bottom of view).
class PcUpscalerD3D11 {
public:
    PcUpscalerD3D11() = default;
    ~PcUpscalerD3D11() = default;

    bool Initialize(ID3D11Device* device, ID3D11DeviceContext* context, bool hdr);
    void Shutdown();

    // Upscales both eye textures from their cropped bounds into dstW x dstH.
    // On success, outTex[0/1] receive the upscaled textures and lastGpuMs is updated
    // asynchronously via a 3-frame timestamp query ring (zero CPU stall).
    bool Process(
        ID3D11Texture2D* srcTex[2],
        const vr::VRTextureBounds_t srcBounds[2],
        uint32_t dstW,
        uint32_t dstH,
        float sharpness,
        ID3D11Texture2D* outTex[2]
    );

    // Helper: crops/flips/normalizes one source eye texture into a target R8G8B8A8_UNORM UAV
    // (sRGB-encoded perceptual values, y=0 at top of view). Used by the Vulkan VASS backend.
    bool NormalizeToUav(
        ID3D11Texture2D* srcTex,
        const vr::VRTextureBounds_t& srcBound,
        ID3D11UnorderedAccessView* dstUav,
        uint32_t dstW,
        uint32_t dstH
    );

    float LastGpuMs() const { return m_lastGpuMs; }
    bool IsInitialized() const { return m_initialized; }

private:
    bool EnsureTargets(uint32_t dstW, uint32_t dstH);
    void PollGpuTimer();

    ID3D11Device* m_device = nullptr;
    ID3D11DeviceContext* m_context = nullptr;
    bool m_initialized = false;
    bool m_hdr = false;

    ComPtr<ID3D11ComputeShader> m_easuCs;
    ComPtr<ID3D11ComputeShader> m_rcasCs;
    ComPtr<ID3D11ComputeShader> m_normCs;
    ComPtr<ID3D11Buffer> m_cbuffer;
    ComPtr<ID3D11SamplerState> m_linearSampler;

    uint32_t m_dstW = 0;
    uint32_t m_dstH = 0;
    ComPtr<ID3D11Texture2D> m_midTex[2];
    ComPtr<ID3D11ShaderResourceView> m_midSrv[2];
    ComPtr<ID3D11UnorderedAccessView> m_midUav[2];

    ComPtr<ID3D11Texture2D> m_outTex[2];
    ComPtr<ID3D11UnorderedAccessView> m_outUav[2];

    static constexpr uint32_t QUERY_RING = 4;
    ComPtr<ID3D11Query> m_disjointQueries[QUERY_RING];
    ComPtr<ID3D11Query> m_startQueries[QUERY_RING];
    ComPtr<ID3D11Query> m_endQueries[QUERY_RING];
    bool m_queryInFlight[QUERY_RING] = {};
    uint32_t m_queryCursor = 0;
    float m_lastGpuMs = 0.0f;
};
