// D3D11 compute upscaler implementing FidelityFX FSR 1-style EASU (edge-adaptive spatial
// upsampling) and RCAS (robust contrast-adaptive sharpening) algorithms (MIT).
#include "PcUpscalerD3D11.h"

#include "alvr_server/Logger.h"

#include <algorithm>
#include <cmath>
#include <d3dcompiler.h>

namespace {

struct UpscaleParamsCB {
    float uvLeft;
    float uvTop;
    float uvWidth;
    float uvHeight;
    uint32_t srcTexW;
    uint32_t srcTexH;
    uint32_t dstW;
    uint32_t dstH;
    float sharpness;
    uint32_t convertLinearToSrgb;
    uint32_t pad0;
    uint32_t pad1;
};

static_assert(sizeof(UpscaleParamsCB) == 48, "UpscaleParamsCB size mismatch");

bool IsSrgbFormat(DXGI_FORMAT fmt) {
    return fmt == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || fmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        || fmt == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB;
}

const char* kEasuHlsl = R"HLSL(
cbuffer UpscaleParams : register(b0) {
    float uvLeft;
    float uvTop;
    float uvWidth;
    float uvHeight;
    uint srcTexW;
    uint srcTexH;
    uint dstW;
    uint dstH;
    float sharpness;
    uint convertLinearToSrgb;
    uint pad0;
    uint pad1;
};

Texture2D<float4> srcTex : register(t0);
SamplerState linSamp : register(s0);
RWTexture2D<float4> dstTex : register(u0);

float3 LinearToSrgb(float3 c) {
    c = max(c, 0.0);
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(c, 1.0 / 2.4) - 0.055;
    return lerp(hi, lo, step(c, 0.0031308));
}

float3 LoadPerceptual(int2 tc) {
    tc = clamp(tc, int2(0, 0), int2((int)srcTexW - 1, (int)srcTexH - 1));
    float3 c = srcTex.Load(int3(tc, 0)).rgb;
    if (convertLinearToSrgb != 0) {
        c = LinearToSrgb(c);
    }
    return c;
}

float Luma(float3 c) {
    return c.g * 0.5 + (c.r + c.b) * 0.25;
}

// Compute local edge direction and anisotropy (FSR 1 EASU gradient estimator)
void AccumDirection(
    inout float2 dir,
    inout float len,
    float2 pp,
    bool biS, bool biT, bool biU, bool biV,
    float lA, float lB, float lC, float lD, float lE
) {
    float w = 0.0;
    if (biS) w = (1.0 - pp.x) * (1.0 - pp.y);
    if (biT) w = pp.x * (1.0 - pp.y);
    if (biU) w = (1.0 - pp.x) * pp.y;
    if (biV) w = pp.x * pp.y;

    float dc = lD - lC;
    float cb = lC - lB;
    float lenX = max(abs(dc), abs(cb));
    lenX = (lenX > 1e-5) ? rcp(lenX) : 0.0;
    float dirX = lD - lB;
    dir.x += dirX * w;
    lenX = saturate(abs(dirX) * lenX);
    lenX *= lenX;
    len += lenX * w;

    float ec = lE - lC;
    float ca = lC - lA;
    float lenY = max(abs(ec), abs(ca));
    lenY = (lenY > 1e-5) ? rcp(lenY) : 0.0;
    float dirY = lE - lA;
    dir.y += dirY * w;
    lenY = saturate(abs(dirY) * lenY);
    lenY *= lenY;
    len += lenY * w;
}

// Fast Lanczos2-like windowed sinc approximation from FSR 1 EASU
void Tap(
    inout float3 acc,
    inout float wSum,
    float2 off,
    float2 dir,
    float2 scale,
    float lob,
    float clp,
    float3 c
) {
    float2 v;
    v.x = (off.x * dir.x) + (off.y * dir.y);
    v.y = (off.x * (-dir.y)) + (off.y * dir.x);
    v *= scale;
    float d2 = min(dot(v, v), clp);
    float wB = 0.4 * d2 - 1.0;
    float wA = lob * d2 - 1.0;
    wB *= wB;
    wA *= wA;
    wB = (25.0 / 16.0) * wB - (25.0 / 16.0 - 1.0);
    float w = wB * wA;
    acc += c * w;
    wSum += w;
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= dstW || dtid.y >= dstH) return;

    float2 outUv = (float2(dtid.xy) + 0.5) / float2(dstW, dstH);
    // Map canonical top-down outUv into the cropped/possibly flipped source bounds.
    float2 srcUv = float2(uvLeft + outUv.x * uvWidth, uvTop + outUv.y * uvHeight);
    float2 pp = srcUv * float2(srcTexW, srcTexH) - 0.5;
    float2 fp = floor(pp);
    pp -= fp;
    int2 base = int2(fp);

    // 12-tap cross footprint:
    //       b  c
    //    e  f  g  h
    //    i  j  k  l
    //       n  o
    float3 b = LoadPerceptual(base + int2( 0, -1));
    float3 c = LoadPerceptual(base + int2( 1, -1));
    float3 e = LoadPerceptual(base + int2(-1,  0));
    float3 f = LoadPerceptual(base + int2( 0,  0));
    float3 g = LoadPerceptual(base + int2( 1,  0));
    float3 h = LoadPerceptual(base + int2( 2,  0));
    float3 i = LoadPerceptual(base + int2(-1,  1));
    float3 j = LoadPerceptual(base + int2( 0,  1));
    float3 k = LoadPerceptual(base + int2( 1,  1));
    float3 l = LoadPerceptual(base + int2( 2,  1));
    float3 n = LoadPerceptual(base + int2( 0,  2));
    float3 o = LoadPerceptual(base + int2( 1,  2));

    float lB = Luma(b), lC = Luma(c);
    float lE = Luma(e), lF = Luma(f), lG = Luma(g), lH = Luma(h);
    float lI = Luma(i), lJ = Luma(j), lK = Luma(k), lL = Luma(l);
    float lN = Luma(n), lO = Luma(o);

    float2 dir = float2(0.0, 0.0);
    float len = 0.0;
    AccumDirection(dir, len, pp, true,  false, false, false, lB, lE, lF, lG, lJ);
    AccumDirection(dir, len, pp, false, true,  false, false, lC, lF, lG, lH, lK);
    AccumDirection(dir, len, pp, false, false, true,  false, lF, lI, lJ, lK, lN);
    AccumDirection(dir, len, pp, false, false, false, true,  lG, lJ, lK, lL, lO);

    float dirR = dot(dir, dir);
    bool zro = dirR < (1.0 / 32768.0);
    dirR = zro ? 1.0 : rsqrt(dirR);
    dir = zro ? float2(1.0, 0.0) : dir * dirR;

    len = len * 0.5;
    len *= len;
    float stretch = (dir.x * dir.x + dir.y * dir.y) / max(abs(dir.x), abs(dir.y));
    float2 scale = float2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    float lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len;
    float clp = rcp(lob);

    float3 min4 = min(min(f, g), min(j, k));
    float3 max4 = max(max(f, g), max(j, k));

    float3 acc = float3(0.0, 0.0, 0.0);
    float wSum = 0.0;
    Tap(acc, wSum, float2( 0.0, -1.0) - pp, dir, scale, lob, clp, b);
    Tap(acc, wSum, float2( 1.0, -1.0) - pp, dir, scale, lob, clp, c);
    Tap(acc, wSum, float2(-1.0,  0.0) - pp, dir, scale, lob, clp, e);
    Tap(acc, wSum, float2( 0.0,  0.0) - pp, dir, scale, lob, clp, f);
    Tap(acc, wSum, float2( 1.0,  0.0) - pp, dir, scale, lob, clp, g);
    Tap(acc, wSum, float2( 2.0,  0.0) - pp, dir, scale, lob, clp, h);
    Tap(acc, wSum, float2(-1.0,  1.0) - pp, dir, scale, lob, clp, i);
    Tap(acc, wSum, float2( 0.0,  1.0) - pp, dir, scale, lob, clp, j);
    Tap(acc, wSum, float2( 1.0,  1.0) - pp, dir, scale, lob, clp, k);
    Tap(acc, wSum, float2( 2.0,  1.0) - pp, dir, scale, lob, clp, l);
    Tap(acc, wSum, float2( 0.0,  2.0) - pp, dir, scale, lob, clp, n);
    Tap(acc, wSum, float2( 1.0,  2.0) - pp, dir, scale, lob, clp, o);

    float3 col = (abs(wSum) > 1e-5) ? (acc / wSum) : f;
    // Anti-ringing clamp to local 2x2 neighborhood
    col = clamp(col, min4, max4);

    dstTex[dtid.xy] = float4(col, 1.0);
}
)HLSL";

const char* kRcasHlsl = R"HLSL(
cbuffer UpscaleParams : register(b0) {
    float uvLeft;
    float uvTop;
    float uvWidth;
    float uvHeight;
    uint srcTexW;
    uint srcTexH;
    uint dstW;
    uint dstH;
    float sharpness;
    uint convertLinearToSrgb;
    uint pad0;
    uint pad1;
};

Texture2D<float4> srcTex : register(t0);
RWTexture2D<float4> dstTex : register(u0);

float3 LoadClamped(int2 tc) {
    tc = clamp(tc, int2(0, 0), int2((int)dstW - 1, (int)dstH - 1));
    return srcTex.Load(int3(tc, 0)).rgb;
}

float Luma(float3 c) {
    return c.g * 0.5 + (c.r + c.b) * 0.25;
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= dstW || dtid.y >= dstH) return;

    int2 p = int2(dtid.xy);
    float3 b = LoadClamped(p + int2( 0, -1));
    float3 d = LoadClamped(p + int2(-1,  0));
    float3 e = LoadClamped(p);
    float3 f = LoadClamped(p + int2( 1,  0));
    float3 h = LoadClamped(p + int2( 0,  1));

    // Robust Contrast-Adaptive Sharpening (FSR 1 RCAS)
    float3 mn4 = min(min(b, d), min(f, h));
    float3 mx4 = max(max(b, d), max(f, h));

    float3 hitMin = min(mn4, e) / max(4.0 * mx4, 1e-5);
    float3 hitMax = (1.0 - max(mx4, e)) / max(4.0 * mn4 - 4.0, -1e-5);
    float3 lobeRGB = max(-hitMin, hitMax);
    float lobe = max(-0.1875, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0));

    // Noise suppression: attenuate sharpening on high-contrast micro-noise
    float lB = Luma(b), lD = Luma(d), lE = Luma(e), lF = Luma(f), lH = Luma(h);
    float nz = 0.25 * (lB + lD + lF + lH) - lE;
    float lRange = max(max(max(lB, lD), max(lE, max(lF, lH)))
                       - min(min(lB, lD), min(lE, min(lF, lH))), 1e-5);
    nz = saturate(abs(nz) / lRange);
    nz = -0.5 * nz + 1.0;

    float w = lobe * saturate(sharpness) * nz;
    float rcpW = rcp(4.0 * w + 1.0);
    float3 col = (w * (b + d + f + h) + e) * rcpW;
    col = clamp(col, 0.0, 1.0);

    dstTex[dtid.xy] = float4(col, 1.0);
}
)HLSL";

const char* kNormalizeHlsl = R"HLSL(
cbuffer UpscaleParams : register(b0) {
    float uvLeft;
    float uvTop;
    float uvWidth;
    float uvHeight;
    uint srcTexW;
    uint srcTexH;
    uint dstW;
    uint dstH;
    float sharpness;
    uint convertLinearToSrgb;
    uint pad0;
    uint pad1;
};

Texture2D<float4> srcTex : register(t0);
SamplerState linSamp : register(s0);
RWTexture2D<float4> dstTex : register(u0);

float3 LinearToSrgb(float3 c) {
    c = max(c, 0.0);
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(c, 1.0 / 2.4) - 0.055;
    return lerp(hi, lo, step(c, 0.0031308));
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= dstW || dtid.y >= dstH) return;
    float2 outUv = (float2(dtid.xy) + 0.5) / float2(dstW, dstH);
    float2 srcUv = float2(uvLeft + outUv.x * uvWidth, uvTop + outUv.y * uvHeight);
    float3 c = srcTex.SampleLevel(linSamp, srcUv, 0).rgb;
    if (convertLinearToSrgb != 0) {
        c = LinearToSrgb(c);
    }
    dstTex[dtid.xy] = float4(saturate(c), 1.0);
}
)HLSL";

bool CompileComputeShader(
    ID3D11Device* device,
    const char* source,
    const char* debugName,
    ComPtr<ID3D11ComputeShader>& outCs
) {
    ComPtr<ID3DBlob> blob;
    ComPtr<ID3DBlob> err;
    HRESULT hr = D3DCompile(
        source,
        strlen(source),
        debugName,
        nullptr,
        nullptr,
        "main",
        "cs_5_0",
        D3DCOMPILE_OPTIMIZATION_LEVEL3,
        0,
        &blob,
        &err
    );
    if (FAILED(hr)) {
        Error(
            "[PcUpscalerD3D11] Failed to compile %s: hr=0x%08lx %s",
            debugName,
            (unsigned long)hr,
            err ? (const char*)err->GetBufferPointer() : ""
        );
        return false;
    }

    hr = device->CreateComputeShader(
        blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &outCs
    );
    if (FAILED(hr)) {
        Error(
            "[PcUpscalerD3D11] CreateComputeShader(%s) failed: hr=0x%08lx",
            debugName,
            (unsigned long)hr
        );
        return false;
    }
    return true;
}

} // namespace

bool PcUpscalerD3D11::Initialize(ID3D11Device* device, ID3D11DeviceContext* context, bool hdr) {
    if (m_initialized) {
        return true;
    }
    if (!device || !context) {
        return false;
    }

    m_device = device;
    m_context = context;
    m_hdr = hdr;

    if (!CompileComputeShader(m_device, kEasuHlsl, "PcUpscaler_EASU", m_easuCs)
        || !CompileComputeShader(m_device, kRcasHlsl, "PcUpscaler_RCAS", m_rcasCs)
        || !CompileComputeShader(m_device, kNormalizeHlsl, "PcUpscaler_Norm", m_normCs)) {
        Shutdown();
        return false;
    }

    D3D11_BUFFER_DESC cbDesc = {};
    cbDesc.ByteWidth = sizeof(UpscaleParamsCB);
    cbDesc.Usage = D3D11_USAGE_DYNAMIC;
    cbDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    HRESULT hr = m_device->CreateBuffer(&cbDesc, nullptr, &m_cbuffer);
    if (FAILED(hr)) {
        Error("[PcUpscalerD3D11] CreateBuffer failed: hr=0x%08lx", (unsigned long)hr);
        Shutdown();
        return false;
    }

    D3D11_SAMPLER_DESC sampDesc = {};
    sampDesc.Filter = D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT;
    sampDesc.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
    sampDesc.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
    sampDesc.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sampDesc.MaxLOD = D3D11_FLOAT32_MAX;
    hr = m_device->CreateSamplerState(&sampDesc, &m_linearSampler);
    if (FAILED(hr)) {
        Error("[PcUpscalerD3D11] CreateSamplerState failed: hr=0x%08lx", (unsigned long)hr);
        Shutdown();
        return false;
    }

    D3D11_QUERY_DESC dqDesc = {};
    dqDesc.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
    D3D11_QUERY_DESC tsDesc = {};
    tsDesc.Query = D3D11_QUERY_TIMESTAMP;
    for (uint32_t i = 0; i < QUERY_RING; i++) {
        m_device->CreateQuery(&dqDesc, &m_disjointQueries[i]);
        m_device->CreateQuery(&tsDesc, &m_startQueries[i]);
        m_device->CreateQuery(&tsDesc, &m_endQueries[i]);
        m_queryInFlight[i] = false;
    }

    m_initialized = true;
    Info("[PcUpscalerD3D11] Initialized (FSR 1 EASU + RCAS, hdr=%d)", m_hdr ? 1 : 0);
    return true;
}

void PcUpscalerD3D11::Shutdown() {
    for (int i = 0; i < 2; i++) {
        m_midUav[i].Reset();
        m_midSrv[i].Reset();
        m_midTex[i].Reset();
        m_outUav[i].Reset();
        m_outTex[i].Reset();
    }
    for (uint32_t i = 0; i < QUERY_RING; i++) {
        m_disjointQueries[i].Reset();
        m_startQueries[i].Reset();
        m_endQueries[i].Reset();
        m_queryInFlight[i] = false;
    }
    m_linearSampler.Reset();
    m_cbuffer.Reset();
    m_normCs.Reset();
    m_rcasCs.Reset();
    m_easuCs.Reset();
    m_dstW = 0;
    m_dstH = 0;
    m_lastGpuMs = 0.0f;
    m_initialized = false;
}

bool PcUpscalerD3D11::EnsureTargets(uint32_t dstW, uint32_t dstH) {
    if (m_dstW == dstW && m_dstH == dstH && m_outTex[0] && m_outTex[1]) {
        return true;
    }

    const DXGI_FORMAT fmt = m_hdr ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;

    D3D11_TEXTURE2D_DESC desc = {};
    desc.Width = dstW;
    desc.Height = dstH;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = fmt;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;

    for (int e = 0; e < 2; e++) {
        m_midUav[e].Reset();
        m_midSrv[e].Reset();
        m_midTex[e].Reset();
        m_outUav[e].Reset();
        m_outTex[e].Reset();

        HRESULT hr = m_device->CreateTexture2D(&desc, nullptr, &m_midTex[e]);
        if (FAILED(hr)) {
            Error("[PcUpscalerD3D11] CreateTexture2D(mid) failed: hr=0x%08lx", (unsigned long)hr);
            return false;
        }
        hr = m_device->CreateShaderResourceView(m_midTex[e].Get(), nullptr, &m_midSrv[e]);
        if (FAILED(hr)) return false;
        hr = m_device->CreateUnorderedAccessView(m_midTex[e].Get(), nullptr, &m_midUav[e]);
        if (FAILED(hr)) return false;

        hr = m_device->CreateTexture2D(&desc, nullptr, &m_outTex[e]);
        if (FAILED(hr)) {
            Error("[PcUpscalerD3D11] CreateTexture2D(out) failed: hr=0x%08lx", (unsigned long)hr);
            return false;
        }
        hr = m_device->CreateUnorderedAccessView(m_outTex[e].Get(), nullptr, &m_outUav[e]);
        if (FAILED(hr)) return false;
    }

    m_dstW = dstW;
    m_dstH = dstH;
    return true;
}

void PcUpscalerD3D11::PollGpuTimer() {
    uint32_t oldest = (m_queryCursor + 1) % QUERY_RING;
    if (!m_queryInFlight[oldest] || !m_disjointQueries[oldest]) {
        return;
    }

    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disjoint = {};
    if (m_context->GetData(
            m_disjointQueries[oldest].Get(), &disjoint, sizeof(disjoint), D3D11_ASYNC_GETDATA_DONOTFLUSH
        )
        != S_OK) {
        return;
    }

    uint64_t tStart = 0, tEnd = 0;
    if (!disjoint.Disjoint && disjoint.Frequency > 0
        && m_context->GetData(
               m_startQueries[oldest].Get(), &tStart, sizeof(tStart), D3D11_ASYNC_GETDATA_DONOTFLUSH
           )
            == S_OK
        && m_context->GetData(
               m_endQueries[oldest].Get(), &tEnd, sizeof(tEnd), D3D11_ASYNC_GETDATA_DONOTFLUSH
           )
            == S_OK
        && tEnd >= tStart) {
        m_lastGpuMs = (float)((double)(tEnd - tStart) * 1000.0 / (double)disjoint.Frequency);
    }
    m_queryInFlight[oldest] = false;
}

bool PcUpscalerD3D11::Process(
    ID3D11Texture2D* srcTex[2],
    const vr::VRTextureBounds_t srcBounds[2],
    uint32_t dstW,
    uint32_t dstH,
    float sharpness,
    ID3D11Texture2D* outTex[2]
) {
    if (!m_initialized || !srcTex[0] || !srcTex[1] || dstW == 0 || dstH == 0) {
        return false;
    }
    if (!EnsureTargets(dstW, dstH)) {
        return false;
    }

    PollGpuTimer();

    const bool doRcas = sharpness > 0.001f;
    const uint32_t qIdx = m_queryCursor;
    const bool recordTimer = m_disjointQueries[qIdx] && !m_queryInFlight[qIdx];
    if (recordTimer) {
        m_context->Begin(m_disjointQueries[qIdx].Get());
        m_context->End(m_startQueries[qIdx].Get());
    }

    const uint32_t gx = (dstW + 7) / 8;
    const uint32_t gy = (dstH + 7) / 8;

    // Unbind render targets so output textures are never bound as both RTV and UAV/SRV.
    ID3D11RenderTargetView* nullRtv[1] = { nullptr };
    m_context->OMSetRenderTargets(1, nullRtv, nullptr);

    ID3D11ShaderResourceView* nullSrv[1] = { nullptr };
    ID3D11UnorderedAccessView* nullUav[1] = { nullptr };

    for (int e = 0; e < 2; e++) {
        D3D11_TEXTURE2D_DESC srcDesc = {};
        srcTex[e]->GetDesc(&srcDesc);

        D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
        srvDesc.Format = srcDesc.Format;
        srvDesc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        srvDesc.Texture2D.MostDetailedMip = 0;
        srvDesc.Texture2D.MipLevels = 1;

        ComPtr<ID3D11ShaderResourceView> srcSrv;
        HRESULT hr = m_device->CreateShaderResourceView(srcTex[e], &srvDesc, &srcSrv);
        if (FAILED(hr)) {
            if (recordTimer) {
                m_context->End(m_endQueries[qIdx].Get());
                m_context->End(m_disjointQueries[qIdx].Get());
            }
            return false;
        }

        // FrameRender maps screen-top to bound.vMax and screen-bottom to bound.vMin.
        // We normalize output so y=0 is screen-top and y=dstH-1 is screen-bottom.
        UpscaleParamsCB cb = {};
        cb.uvLeft = srcBounds[e].uMin;
        cb.uvTop = srcBounds[e].vMax;
        cb.uvWidth = srcBounds[e].uMax - srcBounds[e].uMin;
        cb.uvHeight = srcBounds[e].vMin - srcBounds[e].vMax;
        cb.srcTexW = srcDesc.Width;
        cb.srcTexH = srcDesc.Height;
        cb.dstW = dstW;
        cb.dstH = dstH;
        cb.sharpness = std::clamp(sharpness, 0.0f, 1.0f);
        cb.convertLinearToSrgb = (!m_hdr && IsSrgbFormat(srcDesc.Format)) ? 1u : 0u;

        D3D11_MAPPED_SUBRESOURCE mapped = {};
        if (FAILED(m_context->Map(m_cbuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            return false;
        }
        memcpy(mapped.pData, &cb, sizeof(cb));
        m_context->Unmap(m_cbuffer.Get(), 0);

        ID3D11Buffer* cbs[1] = { m_cbuffer.Get() };
        ID3D11SamplerState* samps[1] = { m_linearSampler.Get() };
        m_context->CSSetConstantBuffers(0, 1, cbs);
        m_context->CSSetSamplers(0, 1, samps);

        // Pass 1: EASU (write directly to outUav if RCAS is skipped)
        ID3D11ShaderResourceView* srvs[1] = { srcSrv.Get() };
        ID3D11UnorderedAccessView* uavs[1]
            = { doRcas ? m_midUav[e].Get() : m_outUav[e].Get() };
        m_context->CSSetShader(m_easuCs.Get(), nullptr, 0);
        m_context->CSSetShaderResources(0, 1, srvs);
        m_context->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        m_context->Dispatch(gx, gy, 1);

        m_context->CSSetShaderResources(0, 1, nullSrv);
        m_context->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);

        // Pass 2: RCAS
        if (doRcas) {
            ID3D11ShaderResourceView* midSrvs[1] = { m_midSrv[e].Get() };
            ID3D11UnorderedAccessView* outUavs[1] = { m_outUav[e].Get() };
            m_context->CSSetShader(m_rcasCs.Get(), nullptr, 0);
            m_context->CSSetShaderResources(0, 1, midSrvs);
            m_context->CSSetUnorderedAccessViews(0, 1, outUavs, nullptr);
            m_context->Dispatch(gx, gy, 1);

            m_context->CSSetShaderResources(0, 1, nullSrv);
            m_context->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
        }

        outTex[e] = m_outTex[e].Get();
    }

    m_context->CSSetShader(nullptr, nullptr, 0);

    if (recordTimer) {
        m_context->End(m_endQueries[qIdx].Get());
        m_context->End(m_disjointQueries[qIdx].Get());
        m_queryInFlight[qIdx] = true;
        m_queryCursor = (m_queryCursor + 1) % QUERY_RING;
    }

    return true;
}

bool PcUpscalerD3D11::NormalizeToUav(
    ID3D11Texture2D* srcTex,
    const vr::VRTextureBounds_t& srcBound,
    ID3D11UnorderedAccessView* dstUav,
    uint32_t dstW,
    uint32_t dstH
) {
    if (!m_initialized || !srcTex || !dstUav || dstW == 0 || dstH == 0) {
        return false;
    }

    D3D11_TEXTURE2D_DESC srcDesc = {};
    srcTex->GetDesc(&srcDesc);

    D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
    srvDesc.Format = srcDesc.Format;
    srvDesc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    srvDesc.Texture2D.MostDetailedMip = 0;
    srvDesc.Texture2D.MipLevels = 1;

    ComPtr<ID3D11ShaderResourceView> srcSrv;
    if (FAILED(m_device->CreateShaderResourceView(srcTex, &srvDesc, &srcSrv))) {
        return false;
    }

    UpscaleParamsCB cb = {};
    cb.uvLeft = srcBound.uMin;
    cb.uvTop = srcBound.vMax;
    cb.uvWidth = srcBound.uMax - srcBound.uMin;
    cb.uvHeight = srcBound.vMin - srcBound.vMax;
    cb.srcTexW = srcDesc.Width;
    cb.srcTexH = srcDesc.Height;
    cb.dstW = dstW;
    cb.dstH = dstH;
    cb.convertLinearToSrgb = IsSrgbFormat(srcDesc.Format) ? 1u : 0u;

    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (FAILED(m_context->Map(m_cbuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        return false;
    }
    memcpy(mapped.pData, &cb, sizeof(cb));
    m_context->Unmap(m_cbuffer.Get(), 0);

    ID3D11RenderTargetView* nullRtv[1] = { nullptr };
    m_context->OMSetRenderTargets(1, nullRtv, nullptr);

    ID3D11Buffer* cbs[1] = { m_cbuffer.Get() };
    ID3D11SamplerState* samps[1] = { m_linearSampler.Get() };
    ID3D11ShaderResourceView* srvs[1] = { srcSrv.Get() };
    ID3D11UnorderedAccessView* uavs[1] = { dstUav };
    ID3D11ShaderResourceView* nullSrv[1] = { nullptr };
    ID3D11UnorderedAccessView* nullUav[1] = { nullptr };

    m_context->CSSetShader(m_normCs.Get(), nullptr, 0);
    m_context->CSSetConstantBuffers(0, 1, cbs);
    m_context->CSSetSamplers(0, 1, samps);
    m_context->CSSetShaderResources(0, 1, srvs);
    m_context->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    m_context->Dispatch((dstW + 7) / 8, (dstH + 7) / 8, 1);

    m_context->CSSetShaderResources(0, 1, nullSrv);
    m_context->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
    m_context->CSSetShader(nullptr, nullptr, 0);
    return true;
}
