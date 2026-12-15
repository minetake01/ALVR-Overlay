#pragma once

#include "alvr_server/nvEncodeAPI.h"

// Shared VUI colour signalling for the main ALVR encoder and the desktop overlay encoder.
template <typename VuiParameters>
inline void fill_nvenc_vui_color(VuiParameters& vui, bool hdr) {
    vui.videoSignalTypePresentFlag = 1;
    vui.videoFormat = NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED;
    vui.videoFullRangeFlag = 1;
    vui.colourDescriptionPresentFlag = 1;
    if (hdr) {
        vui.colourPrimaries = NV_ENC_VUI_COLOR_PRIMARIES_BT2020;
        vui.transferCharacteristics = NV_ENC_VUI_TRANSFER_CHARACTERISTIC_SRGB;
        vui.colourMatrix = NV_ENC_VUI_MATRIX_COEFFS_BT2020_NCL;
    } else {
        vui.colourPrimaries = NV_ENC_VUI_COLOR_PRIMARIES_BT709;
        vui.transferCharacteristics = NV_ENC_VUI_TRANSFER_CHARACTERISTIC_SRGB;
        vui.colourMatrix = NV_ENC_VUI_MATRIX_COEFFS_BT709;
    }
}
