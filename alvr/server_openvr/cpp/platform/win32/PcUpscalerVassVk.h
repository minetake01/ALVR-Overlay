#pragma once

#include <d3d11_4.h>
#include <wrl.h>

#include <cstdint>
#include <memory>
#include <string>

#include "PcUpscalerD3D11.h"
#include "alvr_server/openvr_driver_wrap.h"

using Microsoft::WRL::ComPtr;

// Vulkan 1.3 neural temporal upscaler + AA backend compatible with AmplifiedFrames VASS 1.3
// (model.kvk + kern_vk_spv). Loads vulkan-1.dll dynamically at runtime so no Vulkan SDK link
// dependency is required. Interoperates with D3D11 via NT shared texture handles and a shared
// ID3D11Fence <-> Vulkan timeline semaphore.
class PcUpscalerVassVk {
public:
    enum class ComputePath : uint32_t {
        Auto = 0,
        Compatibility = 1,
        Matrix = 2,
    };

    PcUpscalerVassVk();
    ~PcUpscalerVassVk();

    // Initializes the Vulkan device matching the D3D11 adapter's LUID, loads VASS 1.3 model +
    // SPIR-V shaders from assetsDir, and (for ComputePath::Auto) runs a fast Matrix vs
    // Compatibility self-check before choosing the active path.
    bool Initialize(
        ID3D11Device* device,
        ID3D11DeviceContext* context,
        PcUpscalerD3D11* normalizer,
        const std::string& assetsDir,
        ComputePath pathMode
    );

    void Shutdown();

    bool IsInitialized() const;
    bool UsingMatrixPath() const;
    float LastGpuMs() const;

    // Upscales both eyes from their cropped bounds into dstW x dstH.
    // proj[e] = { left, right, top, bottom } matching IVRDisplayComponent::GetProjectionRaw.
    bool Process(
        ID3D11Texture2D* srcTex[2],
        const vr::VRTextureBounds_t srcBounds[2],
        const vr::HmdMatrix34_t& curPose,
        const vr::HmdRect2_t viewProj[2],
        uint32_t inW,
        uint32_t inH,
        uint32_t dstW,
        uint32_t dstH,
        float sharpness,
        bool resetHistory,
        ID3D11Texture2D* outTex[2]
    );

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
