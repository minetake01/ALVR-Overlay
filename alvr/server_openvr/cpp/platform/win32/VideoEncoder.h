#pragma once

#include "NvEncoderD3D11.h"
#include "shared/d3drender.h"
#include <functional>
#include <memory>

class VideoEncoder {
public:
    virtual void Initialize() = 0;
    virtual void Shutdown() = 0;

    virtual void Transmit(
        ID3D11Texture2D* pTexture,
        uint64_t presentationTime,
        uint64_t targetTimestampNs,
        bool insertIDR
    ) = 0;

    // Optional two-phase staged input API: allows Present thread (D3D11 context owner) to copy
    // into a free encoder input slot and immediately release SteamVR syncTexture while the
    // encoder thread encodes/reads back the previous slot without touching D3D11 context.
    virtual bool SupportsAsyncStagedInput() const { return false; }
    virtual uint32_t GetInputSlotCount() const { return 1; }
    virtual bool CopyToInputSlot(uint32_t /*slot*/, ID3D11Texture2D* /*pTexture*/) { return false; }
    virtual void TransmitSlot(
        uint32_t /*slot*/,
        uint64_t /*presentationTime*/,
        uint64_t /*targetTimestampNs*/,
        bool /*insertIDR*/
    ) { }
};
