#pragma once
#include "shared/d3drender.h"

#include "shared/threadtools.h"

#include "FrameRender.h"
#include "VideoEncoder.h"
#include "VideoEncoderAMF.h"
#include "VideoEncoderNVENC.h"
#include "VideoEncoderVPL.h"
#include "alvr_server/Utils.h"
#include <condition_variable>
#include <d3d11.h>
#include <d3d11_1.h>
#include <deque>
#include <map>
#include <mutex>
#include <vector>
#include <wincodec.h>
#include <wincodecsdk.h>
#include <wrl.h>
#ifdef ALVR_GPL
#include "VideoEncoderSW.h"
#endif
#include "alvr_server/IDRScheduler.h"

using Microsoft::WRL::ComPtr;

//----------------------------------------------------------------------------
// Blocks on reading backbuffer from gpu, so WaitForPresent can return
// as soon as we know rendering made it this frame.  This step of the pipeline
// should run about 3ms per frame.
//----------------------------------------------------------------------------
class CEncoder : public CThread {
public:
    CEncoder();
    ~CEncoder();

    void Initialize(std::shared_ptr<CD3DRender> d3dRender);

    void SetViewParams(
        vr::HmdRect2_t projLeft,
        vr::HmdMatrix34_t eyeToHeadLeft,
        vr::HmdRect2_t projRight,
        vr::HmdMatrix34_t eyeToHeadRight
    );

    bool CopyToStaging(
        ID3D11Texture2D* pTexture[][2],
        vr::VRTextureBounds_t bounds[][2],
        vr::HmdMatrix34_t poses[],
        int layerCount,
        uint32_t layer0Pid,
        bool recentering,
        uint64_t presentationTime,
        uint64_t targetTimestampNs,
        const std::string& message,
        const std::string& debugText
    );

    virtual void Run();

    virtual void Stop();

    void NewFrameReady();

    void WaitForEncode();

    bool SupportsAsyncStagedInput() const;

    void OnStreamStart();

    void InsertIDR();

    void CaptureFrame();

private:
    struct StagedFrame {
        uint32_t slot;
        uint64_t presentationTime;
        uint64_t targetTimestampNs;
    };

    CThreadEvent m_newFrameReady, m_encodeFinished;
    std::shared_ptr<VideoEncoder> m_videoEncoder;
    bool m_bExiting;
    uint64_t m_presentationTime;
    uint64_t m_targetTimestampNs;

    // Double-buffered async staged input state (used when m_videoEncoder->SupportsAsyncStagedInput())
    bool m_asyncStagedInput = false;
    uint32_t m_slotCount = 1;
    uint32_t m_nextWriteSlot = 0;
    bool m_hasStagedFrame = false;
    StagedFrame m_pendingStaged = {};
    std::mutex m_queueMutex;
    std::condition_variable m_queueCv;
    std::condition_variable m_slotFreeCv;
    std::vector<bool> m_slotInUse;
    std::deque<StagedFrame> m_frameQueue;

    std::shared_ptr<FrameRender> m_FrameRender;

    IDRScheduler m_scheduler;
};
