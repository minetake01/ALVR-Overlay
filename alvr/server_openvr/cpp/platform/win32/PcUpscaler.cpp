#include "PcUpscaler.h"

#include "alvr_server/Logger.h"
#include "alvr_server/bindings.h"

#include <algorithm>
#include <cmath>
#include <cwchar>

PcUpscaler::~PcUpscaler() { Shutdown(); }

bool PcUpscaler::Initialize(ID3D11Device* device, ID3D11DeviceContext* context) {
    Shutdown();

    const auto* settings = Settings_Instance();
    if (!settings || !settings->m_enablePcUpscaling) {
        return false;
    }

    if (!m_d3d11.Initialize(device, context, settings->m_enableHdr)) {
        Error("[PcUpscaler] Failed to initialize D3D11 backend; PC upscaling disabled.");
        return false;
    }

    m_sharpness = std::clamp(settings->m_pcUpscalingSharpness, 0.0f, 1.0f);
    m_poseJitter = settings->m_pcUpscalingPoseJitter;
    m_useVass = false;

    if (settings->m_pcUpscalingMethod == 1) {
        if (settings->m_enableHdr) {
            Warn("[PcUpscaler] VASS 1.3 requires 8-bit SDR; falling back to D3D11 FSR 1 in HDR mode.");
        } else {
            auto pathMode = PcUpscalerVassVk::ComputePath::Auto;
            if (settings->m_pcUpscalingVassPath == 1) {
                pathMode = PcUpscalerVassVk::ComputePath::Compatibility;
            } else if (settings->m_pcUpscalingVassPath == 2) {
                pathMode = PcUpscalerVassVk::ComputePath::Matrix;
            }

            m_vass = std::make_unique<PcUpscalerVassVk>();
            if (m_vass->Initialize(
                    device, context, &m_d3d11, settings->m_pcUpscalingAssetsDir, pathMode
                )) {
                m_useVass = true;
            } else {
                Warn("[PcUpscaler] VASS 1.3 unavailable; falling back to D3D11 FSR 1.");
                m_vass.reset();
            }
        }
    }

    m_enabled = true;
    m_wasBypassed = true;
    Info(
        "[PcUpscaler] Active backend: %s (sharpness=%.2f, poseJitter=%d)",
        m_useVass ? (m_vass->UsingMatrixPath() ? "VASS 1.3 (Matrix)" : "VASS 1.3 (Compatibility)")
                  : "FSR 1 (D3D11)",
        m_sharpness,
        (m_useVass && m_poseJitter) ? 1 : 0
    );
    return true;
}

void PcUpscaler::Shutdown() {
    UpdatePcUpscaleJitterState(false, 0, 0, false);
    if (m_vass) {
        m_vass->Shutdown();
        m_vass.reset();
    }
    m_d3d11.Shutdown();
    m_compositorPidCache.clear();
    m_enabled = false;
    m_useVass = false;
    m_wasBypassed = true;
}

bool PcUpscaler::IsCompositorPid(uint32_t pid) {
    if (pid == 0) {
        return false;
    }
    if (auto it = m_compositorPidCache.find(pid); it != m_compositorPidCache.end()) {
        return it->second;
    }

    bool isComp = false;
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (h) {
        wchar_t path[MAX_PATH] = {};
        DWORD len = MAX_PATH;
        if (QueryFullProcessImageNameW(h, 0, path, &len)) {
            const wchar_t* name = wcsrchr(path, L'\\');
            isComp = _wcsicmp(name ? name + 1 : path, L"vrcompositor.exe") == 0;
        }
        CloseHandle(h);
    }
    m_compositorPidCache[pid] = isComp;
    return isComp;
}

bool PcUpscaler::ProcessLayer0(
    ID3D11Texture2D* srcTex[2],
    const vr::VRTextureBounds_t srcBounds[2],
    uint32_t layer0Pid,
    const vr::HmdMatrix34_t& curPose,
    const vr::HmdRect2_t viewProj[2],
    uint32_t dstW,
    uint32_t dstH,
    ID3D11Texture2D* outTex[2],
    vr::VRTextureBounds_t outBounds[2]
) {
    if (!m_enabled || !srcTex[0] || !srcTex[1] || dstW == 0 || dstH == 0) {
        return false;
    }

    // Do not upscale SteamVR's own compositor frames (dashboard, loading screen, home grid).
    if (IsCompositorPid(layer0Pid)) {
        UpdatePcUpscaleJitterState(false, 0, 0, false);
        m_wasBypassed = true;
        return false;
    }

    D3D11_TEXTURE2D_DESC desc = {};
    srcTex[0]->GetDesc(&desc);
    const float uSpan = std::fabs(srcBounds[0].uMax - srcBounds[0].uMin);
    const float vSpan = std::fabs(srcBounds[0].vMax - srcBounds[0].vMin);
    if (uSpan < 1e-4f || vSpan < 1e-4f) {
        m_wasBypassed = true;
        return false;
    }

    uint32_t inW = (uint32_t)std::lround((double)desc.Width * uSpan);
    uint32_t inH = (uint32_t)std::lround((double)desc.Height * vSpan);
    inW = std::max<uint32_t>(64, inW & ~1u);
    inH = std::max<uint32_t>(64, inH & ~1u);

    // Skip when source is already larger than output target (downsampling is better handled by FrameRender).
    if (inW > dstW || inH > dstH) {
        UpdatePcUpscaleJitterState(false, 0, 0, false);
        m_wasBypassed = true;
        return false;
    }

    // For FSR 1 at 1:1 with no sharpening, bypass to save GPU time.
    if (!m_useVass && inW == dstW && inH == dstH && m_sharpness <= 0.001f) {
        m_wasBypassed = true;
        return false;
    }

    bool ok = false;
    float gpuMs = 0.0f;

    if (m_useVass && m_vass && m_vass->IsInitialized()) {
        // VASS 1.3 supports 1x..2x scaling; clamp input ratio guard so extreme >2x falls back to FSR 1.
        if (dstW <= inW * 2 && dstH <= inH * 2) {
            ok = m_vass->Process(
                srcTex,
                srcBounds,
                curPose,
                viewProj,
                inW,
                inH,
                dstW,
                dstH,
                m_sharpness,
                m_wasBypassed,
                outTex
            );
            if (ok) {
                gpuMs = m_vass->LastGpuMs();
                UpdatePcUpscaleJitterState(m_poseJitter, inW, inH, true);
            }
        }
    }

    if (!ok) {
        UpdatePcUpscaleJitterState(false, 0, 0, false);
        ok = m_d3d11.Process(srcTex, srcBounds, dstW, dstH, m_sharpness, outTex);
        if (ok) {
            gpuMs = m_d3d11.LastGpuMs();
        }
    }

    if (!ok) {
        m_wasBypassed = true;
        return false;
    }

    m_wasBypassed = false;
    if (gpuMs > 0.0f) {
        ReportPcUpscaleTimeMs(gpuMs);
    }

    // Output textures are normalized top-down (y=0 top of view, y=dstH-1 bottom of view).
    // FrameRender maps screen-top to bound.vMax and screen-bottom to bound.vMin.
    for (int e = 0; e < 2; e++) {
        outBounds[e].uMin = 0.0f;
        outBounds[e].uMax = 1.0f;
        outBounds[e].vMax = 0.0f;
        outBounds[e].vMin = 1.0f;
    }
    return true;
}
