#include "NvEncoderD3D11.h"
#include "NvEncoderVui.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

struct OverlayNvencHandle {
    ID3D11Device* device = nullptr;
    ID3D11DeviceContext* context = nullptr;
    std::unique_ptr<NvEncoderD3D11> encoder;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t codec = 0; // 0 = H264, 1 = HEVC
    uint32_t max_fps = 60;
    uint32_t bitrate_bps = 25'000'000;

    ~OverlayNvencHandle() {
        try {
            if (encoder) {
                std::vector<std::vector<uint8_t>> flush_packets;
                encoder->EndEncode(flush_packets);
                encoder->DestroyEncoder();
                encoder.reset();
            }
        } catch (...) {
            // Destructor path must not unwind across FFI boundary.
        }
        if (context) {
            context->Release();
            context = nullptr;
        }
        if (device) {
            device->Release();
            device = nullptr;
        }
    }
};

void write_error(char* err_buf, size_t err_buf_len, const std::string& msg) {
    if (!err_buf || err_buf_len == 0) {
        return;
    }
    size_t copy_len = msg.size() < (err_buf_len - 1) ? msg.size() : (err_buf_len - 1);
    std::memcpy(err_buf, msg.data(), copy_len);
    err_buf[copy_len] = '\0';
}

void fill_overlay_encode_config(
    NvEncoderD3D11& encoder,
    NV_ENC_INITIALIZE_PARAMS& init_params,
    uint32_t codec,
    uint32_t width,
    uint32_t height,
    uint32_t max_fps,
    uint32_t bitrate_bps
) {
    auto& encode_config = *init_params.encodeConfig;
    GUID codec_guid = (codec == 1) ? NV_ENC_CODEC_HEVC_GUID : NV_ENC_CODEC_H264_GUID;

    // P4 + Low Latency + Full-Res 2-Pass + Spatial AQ preserves crisp desktop text edges while
    // keeping NVENC latency low alongside the main VR encoder on RTX GPUs.
    encoder.CreateDefaultEncoderParams(
        &init_params,
        codec_guid,
        NV_ENC_PRESET_P4_GUID,
        NV_ENC_TUNING_INFO_LOW_LATENCY
    );

    init_params.encodeWidth = init_params.darWidth = width;
    init_params.encodeHeight = init_params.darHeight = height;
    init_params.frameRateNum = max_fps;
    init_params.frameRateDen = 1;
    init_params.enablePTD = 1;
    init_params.enableWeightedPrediction = 0;

    encode_config.gopLength = NVENC_INFINITE_GOPLENGTH;
    encode_config.frameIntervalP = 1; // No B-frames for zero reordering latency.

    const uint32_t safe_fps = max_fps > 0 ? max_fps : 60;
    encode_config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CBR;
    encode_config.rcParams.averageBitRate = bitrate_bps;
    encode_config.rcParams.maxBitRate = bitrate_bps;
    encode_config.rcParams.vbvBufferSize = (bitrate_bps / safe_fps) * 2;
    encode_config.rcParams.vbvInitialDelay = encode_config.rcParams.vbvBufferSize;
    encode_config.rcParams.multiPass = NV_ENC_TWO_PASS_FULL_RESOLUTION;
    encode_config.rcParams.enableAQ = 1;
    encode_config.rcParams.aqStrength = 8;
    encode_config.rcParams.lowDelayKeyFrameScale = 1;

    if (codec == 1) {
        auto& hevc = encode_config.encodeCodecConfig.hevcConfig;
        hevc.idrPeriod = NVENC_INFINITE_GOPLENGTH;
        hevc.repeatSPSPPS = 1;
        hevc.sliceMode = 0;
        hevc.sliceModeData = 0;
        fill_nvenc_vui_color(hevc.hevcVUIParameters, false);
    } else {
        auto& h264 = encode_config.encodeCodecConfig.h264Config;
        h264.idrPeriod = NVENC_INFINITE_GOPLENGTH;
        h264.repeatSPSPPS = 1;
        h264.entropyCodingMode = NV_ENC_H264_ENTROPY_CODING_MODE_CABAC;
        h264.sliceMode = 0;
        h264.sliceModeData = 0;
        fill_nvenc_vui_color(h264.h264VUIParameters, false);
    }
}

} // namespace

extern "C" {

typedef void (*OverlayPacketCallback)(void* user_data, const uint8_t* data, size_t len);

OverlayNvencHandle* overlay_nvenc_create(
    ID3D11Device* device,
    uint32_t width,
    uint32_t height,
    uint32_t codec,
    uint32_t max_fps,
    uint32_t bitrate_bps,
    char* err_buf,
    size_t err_buf_len
) {
    if (!device) {
        write_error(err_buf, err_buf_len, "ID3D11Device pointer is null");
        return nullptr;
    }

    try {
        auto handle = std::make_unique<OverlayNvencHandle>();
        handle->device = device;
        handle->device->AddRef();
        handle->device->GetImmediateContext(&handle->context);
        handle->width = width;
        handle->height = height;
        handle->codec = codec;
        handle->max_fps = max_fps;
        handle->bitrate_bps = bitrate_bps;

        // NV_ENC_BUFFER_FORMAT_ARGB maps directly to DXGI_FORMAT_B8G8R8A8_UNORM in NvEncoderD3D11.
        handle->encoder = std::make_unique<NvEncoderD3D11>(
            device, width, height, NV_ENC_BUFFER_FORMAT_ARGB, 0
        );

        NV_ENC_INITIALIZE_PARAMS init_params = { NV_ENC_INITIALIZE_PARAMS_VER };
        NV_ENC_CONFIG encode_config = { NV_ENC_CONFIG_VER };
        init_params.encodeConfig = &encode_config;

        fill_overlay_encode_config(
            *handle->encoder, init_params, codec, width, height, max_fps, bitrate_bps
        );
        handle->encoder->CreateEncoder(&init_params);

        return handle.release();
    } catch (const NVENCException& e) {
        write_error(
            err_buf,
            err_buf_len,
            "NVENC error (" + std::to_string(static_cast<int>(e.getErrorCode())) + "): " + e.what()
        );
        return nullptr;
    } catch (const std::exception& e) {
        write_error(err_buf, err_buf_len, e.what());
        return nullptr;
    }
}

int32_t overlay_nvenc_encode(
    OverlayNvencHandle* handle,
    ID3D11Texture2D* source_texture,
    int32_t force_idr,
    OverlayPacketCallback callback,
    void* user_data,
    char* err_buf,
    size_t err_buf_len
) {
    if (!handle || !handle->encoder || !source_texture) {
        write_error(err_buf, err_buf_len, "Invalid arguments to overlay_nvenc_encode");
        return -1;
    }

    try {
        const NvEncInputFrame* input_frame = handle->encoder->GetNextInputFrame();
        if (!input_frame || !input_frame->inputPtr) {
            write_error(err_buf, err_buf_len, "NVENC returned null input frame");
            return -1;
        }

        auto* dst_texture = reinterpret_cast<ID3D11Texture2D*>(input_frame->inputPtr);
        handle->context->CopyResource(dst_texture, source_texture);

        NV_ENC_PIC_PARAMS pic_params = { NV_ENC_PIC_PARAMS_VER };
        if (force_idr) {
            pic_params.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
        }

        std::vector<std::vector<uint8_t>> packets;
        handle->encoder->EncodeFrame(packets, &pic_params);

        if (callback) {
            for (const auto& pkt : packets) {
                if (!pkt.empty()) {
                    callback(user_data, pkt.data(), pkt.size());
                }
            }
        }
        return 0;
    } catch (const NVENCException& e) {
        write_error(
            err_buf,
            err_buf_len,
            "NVENC encode error (" + std::to_string(static_cast<int>(e.getErrorCode()))
                + "): " + e.what()
        );
        return -1;
    } catch (const std::exception& e) {
        write_error(err_buf, err_buf_len, e.what());
        return -1;
    }
}

void overlay_nvenc_destroy(OverlayNvencHandle* handle) {
    delete handle;
}

} // extern "C"
