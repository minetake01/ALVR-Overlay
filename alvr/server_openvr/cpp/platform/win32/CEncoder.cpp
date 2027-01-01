#include "CEncoder.h"

CEncoder::CEncoder()
    : m_bExiting(false)
    , m_targetTimestampNs(0) {
    m_encodeFinished.Set();
}

CEncoder::~CEncoder() {
    if (m_videoEncoder) {
        m_videoEncoder->Shutdown();
        m_videoEncoder.reset();
    }
}

void CEncoder::Initialize(std::shared_ptr<CD3DRender> d3dRender) {
    m_FrameRender = std::make_shared<FrameRender>(d3dRender);
    m_FrameRender->Startup();
    uint32_t encoderWidth, encoderHeight;
    m_FrameRender->GetEncodingResolution(&encoderWidth, &encoderHeight);

    Exception vplException;
    Exception vceException;
    Exception nvencException;
#ifdef ALVR_GPL
    Exception swException;

    if (Settings_Instance()->m_forceSwEncoding) {
        try {
            Debug("Try to use VideoEncoderSW.\n");
            m_videoEncoder
                = std::make_shared<VideoEncoderSW>(d3dRender, encoderWidth, encoderHeight);
            m_videoEncoder->Initialize();
            return;
        } catch (Exception e) {
            swException = e;
        }
    }
#endif

    try {
        Debug("Try to use VideoEncoderAMF.\n");
        m_videoEncoder = std::make_shared<VideoEncoderAMF>(d3dRender, encoderWidth, encoderHeight);
        m_videoEncoder->Initialize();
        return;
    } catch (Exception e) {
        vceException = e;
    }
    try {
        Debug("Try to use VideoEncoderNVENC.\n");
        m_videoEncoder
            = std::make_shared<VideoEncoderNVENC>(d3dRender, encoderWidth, encoderHeight);
        m_videoEncoder->Initialize();
        if (m_videoEncoder->SupportsAsyncStagedInput()) {
            m_asyncStagedInput = true;
            m_slotCount = m_videoEncoder->GetInputSlotCount();
            m_slotInUse.assign(m_slotCount, false);
            m_nextWriteSlot = 0;
            Info("CEncoder: Enabled async double-buffered NVENC staging (%u slots).", m_slotCount);
        }
        return;
    } catch (Exception e) {
        nvencException = e;
    }
    try {
        Debug("Try to use VideoEncoderVPL.\n");
        m_videoEncoder = std::make_shared<VideoEncoderVPL>(d3dRender, encoderWidth, encoderHeight);
        m_videoEncoder->Initialize();
        return;
    } catch (Exception e) {
        vplException = e;
    }
#ifdef ALVR_GPL
    try {
        Debug("Try to use VideoEncoderSW.\n");
        m_videoEncoder = std::make_shared<VideoEncoderSW>(d3dRender, encoderWidth, encoderHeight);
        m_videoEncoder->Initialize();
        return;
    } catch (Exception e) {
        swException = e;
    }
    throw MakeException(
        "All VideoEncoder are not available. VCE: %s, NVENC: %s, VPL: %s, SW: %s",
        vceException.what(),
        nvencException.what(),
        vplException.what(),
        swException.what()
    );
#else
    throw MakeException(
        "All VideoEncoder are not available. VCE: %s, NVENC: %s, VPL: %s",
        vceException.what(),
        nvencException.what(),
        vplException.what()
    );
#endif
}

void CEncoder::SetViewParams(
    vr::HmdRect2_t projLeft,
    vr::HmdMatrix34_t eyeToHeadLeft,
    vr::HmdRect2_t projRight,
    vr::HmdMatrix34_t eyeToHeadRight
) {
    m_FrameRender->SetViewParams(projLeft, eyeToHeadLeft, projRight, eyeToHeadRight);
}

bool CEncoder::CopyToStaging(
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
) {
    m_presentationTime = presentationTime;
    m_targetTimestampNs = targetTimestampNs;
    m_FrameRender->Startup();

    if (m_asyncStagedInput) {
        uint32_t slot = m_nextWriteSlot;
        {
            std::unique_lock<std::mutex> lk(m_queueMutex);
            m_slotFreeCv.wait(lk, [&]() { return m_bExiting || !m_slotInUse[slot]; });
            if (m_bExiting) {
                return false;
            }
        }

        m_FrameRender->RenderFrame(
            pTexture, bounds, poses, layerCount, layer0Pid, recentering, targetTimestampNs, message,
            debugText
        );

        if (m_FrameRender->GetTexture()
            && m_videoEncoder->CopyToInputSlot(slot, m_FrameRender->GetTexture().Get())) {
            {
                std::lock_guard<std::mutex> lk(m_queueMutex);
                m_slotInUse[slot] = true;
            }
            m_pendingStaged = { slot, presentationTime, targetTimestampNs };
            m_hasStagedFrame = true;
            m_nextWriteSlot = (slot + 1) % m_slotCount;
            return true;
        }
        m_hasStagedFrame = false;
        return false;
    }

    m_FrameRender->RenderFrame(
        pTexture, bounds, poses, layerCount, layer0Pid, recentering, targetTimestampNs, message,
        debugText
    );
    return true;
}

void CEncoder::Run() {
    Debug("CEncoder: Start thread. Id=%d\n", GetCurrentThreadId());
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_MOST_URGENT);

    if (m_asyncStagedInput) {
        while (true) {
            StagedFrame frame = {};
            {
                std::unique_lock<std::mutex> lk(m_queueMutex);
                m_queueCv.wait(lk, [&]() { return m_bExiting || !m_frameQueue.empty(); });
                if (m_bExiting && m_frameQueue.empty()) {
                    break;
                }
                frame = m_frameQueue.front();
                m_frameQueue.pop_front();
            }

            try {
                m_videoEncoder->TransmitSlot(
                    frame.slot,
                    frame.presentationTime,
                    frame.targetTimestampNs,
                    m_scheduler.CheckIDRInsertion()
                );
            } catch (const std::exception& e) {
                Error("CEncoder: TransmitSlot failed: %s\n", e.what());
            } catch (...) {
                Error("CEncoder: TransmitSlot failed with unknown exception.\n");
            }

            {
                std::lock_guard<std::mutex> lk(m_queueMutex);
                m_slotInUse[frame.slot] = false;
            }
            m_slotFreeCv.notify_one();
        }
        return;
    }

    while (!m_bExiting) {
        m_newFrameReady.Wait();
        if (m_bExiting)
            break;

        if (m_FrameRender->GetTexture()) {
            m_videoEncoder->Transmit(
                m_FrameRender->GetTexture().Get(),
                m_presentationTime,
                m_targetTimestampNs,
                m_scheduler.CheckIDRInsertion()
            );
        }

        m_encodeFinished.Set();
    }
}

void CEncoder::Stop() {
    {
        std::lock_guard<std::mutex> lk(m_queueMutex);
        m_bExiting = true;
    }
    m_queueCv.notify_all();
    m_slotFreeCv.notify_all();
    m_newFrameReady.Set();
    Join();
    m_FrameRender.reset();
}

void CEncoder::NewFrameReady() {
    if (m_asyncStagedInput) {
        if (!m_hasStagedFrame) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_queueMutex);
            m_frameQueue.push_back(m_pendingStaged);
        }
        m_hasStagedFrame = false;
        m_queueCv.notify_one();
        return;
    }
    m_encodeFinished.Reset();
    m_newFrameReady.Set();
}

void CEncoder::WaitForEncode() {
    if (m_asyncStagedInput) {
        return;
    }
    m_encodeFinished.Wait();
}

bool CEncoder::SupportsAsyncStagedInput() const { return m_asyncStagedInput; }

void CEncoder::OnStreamStart() { m_scheduler.OnStreamStart(); }

void CEncoder::InsertIDR() { m_scheduler.InsertIDR(); }

void CEncoder::CaptureFrame() { }
