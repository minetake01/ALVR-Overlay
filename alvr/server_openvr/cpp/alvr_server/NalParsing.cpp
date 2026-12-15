
#include "Logger.h"
#include "Utils.h"
#include "bindings.h"
#include <mutex>
#include <string.h>
#include <vector>

static const unsigned char H264_NAL_TYPE_SPS = 7;
static const unsigned char HEVC_NAL_TYPE_VPS = 32;

static const unsigned char H264_NAL_TYPE_AUD = 9;
static const unsigned char HEVC_NAL_TYPE_AUD = 35;

static std::vector<FfiNalInfo> splitNals(int codec, const unsigned char* buf, int len) {
    unsigned int count = AlvrSplitAnnexB(codec, buf, (unsigned int)len, nullptr, 0);
    std::vector<FfiNalInfo> nals(count);
    if (count > 0) {
        AlvrSplitAnnexB(codec, buf, (unsigned int)len, nals.data(), count);
    }
    return nals;
}

/*
Sends the (VPS + )SPS + PPS video configuration headers from an H.264 or H.265 stream, then
advances past those headers. Annex-B splitting and NAL type extraction are shared with the
desktop overlay encoder through AlvrSplitAnnexB.
*/
void processH264Nals(unsigned char*& buf, int& len) {
    auto nals = splitNals(ALVR_CODEC_H264, buf, len);
    if (nals.empty()) {
        return;
    }

    size_t idx = 0;
    unsigned int skipped = 0;
    if (nals[0].nal_type == H264_NAL_TYPE_AUD) {
        skipped = nals[0].end;
        buf += skipped;
        len -= (int)skipped;
        idx = 1;
    }
    if (idx >= nals.size() || nals[idx].nal_type != H264_NAL_TYPE_SPS) {
        return;
    }

    const size_t configNals = 2; // SPS + PPS
    if (idx + configNals >= nals.size()) {
        return;
    }
    unsigned int headersLen = nals[idx + configNals].start - skipped;
    if (headersLen == 0 || headersLen > (unsigned int)len) {
        return;
    }
    SetVideoConfigNals((const unsigned char*)buf, (int)headersLen, ALVR_CODEC_H264);
    buf += headersLen;
    len -= (int)headersLen;
}

void processHevcNals(unsigned char*& buf, int& len) {
    auto nals = splitNals(ALVR_CODEC_HEVC, buf, len);
    if (nals.empty()) {
        return;
    }

    size_t idx = 0;
    unsigned int skipped = 0;
    if (nals[0].nal_type == HEVC_NAL_TYPE_AUD) {
        skipped = nals[0].end;
        buf += skipped;
        len -= (int)skipped;
        idx = 1;
    }
    if (idx >= nals.size() || nals[idx].nal_type != HEVC_NAL_TYPE_VPS) {
        return;
    }

    const size_t configNals = 3; // VPS + SPS + PPS
    if (idx + configNals >= nals.size()) {
        return;
    }
    unsigned int headersLen = nals[idx + configNals].start - skipped;
    if (headersLen == 0 || headersLen > (unsigned int)len) {
        return;
    }
    SetVideoConfigNals((const unsigned char*)buf, (int)headersLen, ALVR_CODEC_HEVC);
    buf += headersLen;
    len -= (int)headersLen;
}

void ParseFrameNals(
    int codec, unsigned char* buf, int len, unsigned long long targetTimestampNs, bool isIdr
) {
    static bool av1GotFrame = false;

    if ((unsigned)len < 4) {
        return;
    }

    if (codec == ALVR_CODEC_H264) {
        processH264Nals(buf, len);
    } else if (codec == ALVR_CODEC_HEVC) {
        processHevcNals(buf, len);
    } else if (codec == ALVR_CODEC_AV1 && !av1GotFrame) {
        av1GotFrame = true;
        SetVideoConfigNals(0, 0, codec);
    }

    VideoSend(targetTimestampNs, buf, len, isIdr);
}
