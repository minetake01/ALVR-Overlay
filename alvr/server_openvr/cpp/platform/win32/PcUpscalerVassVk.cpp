// Vulkan 1.3 neural temporal upscaler + AA backend for ALVR.
// Implements a runtime-loaded (vulkan-1.dll) execution backend compatible with the
// AmplifiedFrames kern_vk shader/model binary format (code/SPIR-V: MIT; VASS 1.3 weights:
// FSL-1.1-MIT, downloaded on demand by the user and not bundled in this repository).
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif

#include "PcUpscalerVassVk.h"

#include "alvr_server/Logger.h"

#include <dxgi1_6.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

// Dynamic Vulkan function table loaded from vulkan-1.dll (zero SDK link dependency).
struct VkFn {
    HMODULE dll = nullptr;
    PFN_vkGetInstanceProcAddr GetInstanceProcAddr = nullptr;
    PFN_vkGetDeviceProcAddr GetDeviceProcAddr = nullptr;
    PFN_vkCreateInstance CreateInstance = nullptr;
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties = nullptr;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR
        GetPhysicalDeviceCooperativeMatrixPropertiesKHR = nullptr;
    PFN_vkCreateDevice CreateDevice = nullptr;

    // Device-level functions
    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
    PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkQueueWaitIdle QueueWaitIdle = nullptr;
    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
    PFN_vkFreeCommandBuffers FreeCommandBuffers = nullptr;
    PFN_vkResetCommandBuffer ResetCommandBuffer = nullptr;
    PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkBindBufferMemory BindBufferMemory = nullptr;
    PFN_vkCreateImage CreateImage = nullptr;
    PFN_vkDestroyImage DestroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements = nullptr;
    PFN_vkBindImageMemory BindImageMemory = nullptr;
    PFN_vkCreateImageView CreateImageView = nullptr;
    PFN_vkDestroyImageView DestroyImageView = nullptr;
    PFN_vkCreateSampler CreateSampler = nullptr;
    PFN_vkDestroySampler DestroySampler = nullptr;
    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout = nullptr;
    PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;
    PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
    PFN_vkCreateShaderModule CreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
    PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline DestroyPipeline = nullptr;
    PFN_vkCreateSemaphore CreateSemaphore = nullptr;
    PFN_vkDestroySemaphore DestroySemaphore = nullptr;
    PFN_vkGetSemaphoreCounterValue GetSemaphoreCounterValue = nullptr;
    PFN_vkWaitSemaphores WaitSemaphores = nullptr;
    PFN_vkCreateQueryPool CreateQueryPool = nullptr;
    PFN_vkDestroyQueryPool DestroyQueryPool = nullptr;
    PFN_vkGetQueryPoolResults GetQueryPoolResults = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants CmdPushConstants = nullptr;
    PFN_vkCmdDispatch CmdDispatch = nullptr;
    PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
    PFN_vkCmdFillBuffer CmdFillBuffer = nullptr;
    PFN_vkCmdUpdateBuffer CmdUpdateBuffer = nullptr;
    PFN_vkCmdResetQueryPool CmdResetQueryPool = nullptr;
    PFN_vkCmdWriteTimestamp CmdWriteTimestamp = nullptr;
    PFN_vkGetMemoryWin32HandlePropertiesKHR GetMemoryWin32HandlePropertiesKHR = nullptr;
    PFN_vkImportSemaphoreWin32HandleKHR ImportSemaphoreWin32HandleKHR = nullptr;

    bool loadGlobal() {
        dll = LoadLibraryW(L"vulkan-1.dll");
        if (!dll) {
            return false;
        }
        GetInstanceProcAddr
            = (PFN_vkGetInstanceProcAddr)GetProcAddress(dll, "vkGetInstanceProcAddr");
        if (!GetInstanceProcAddr) {
            return false;
        }
        CreateInstance = (PFN_vkCreateInstance)GetInstanceProcAddr(nullptr, "vkCreateInstance");
        return CreateInstance != nullptr;
    }

    bool loadInstance(VkInstance inst) {
#define LOAD_I(name)                                                                               \
    name = (PFN_vk##name)GetInstanceProcAddr(inst, "vk" #name);                                    \
    if (!name) return false;
        LOAD_I(GetDeviceProcAddr)
        LOAD_I(DestroyInstance)
        LOAD_I(EnumeratePhysicalDevices)
        LOAD_I(GetPhysicalDeviceProperties)
        LOAD_I(GetPhysicalDeviceProperties2)
        LOAD_I(GetPhysicalDeviceFeatures2)
        LOAD_I(GetPhysicalDeviceMemoryProperties)
        LOAD_I(GetPhysicalDeviceQueueFamilyProperties)
        LOAD_I(EnumerateDeviceExtensionProperties)
        LOAD_I(CreateDevice)
#undef LOAD_I
        GetPhysicalDeviceCooperativeMatrixPropertiesKHR
            = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)GetInstanceProcAddr(
                inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"
            );
        return true;
    }

    bool loadDevice(VkDevice dev) {
#define LOAD_D(name)                                                                               \
    name = (PFN_vk##name)GetDeviceProcAddr(dev, "vk" #name);                                       \
    if (!name) return false;
        LOAD_D(DestroyDevice)
        LOAD_D(GetDeviceQueue)
        LOAD_D(DeviceWaitIdle)
        LOAD_D(QueueSubmit)
        LOAD_D(QueueWaitIdle)
        LOAD_D(CreateCommandPool)
        LOAD_D(DestroyCommandPool)
        LOAD_D(AllocateCommandBuffers)
        LOAD_D(FreeCommandBuffers)
        LOAD_D(ResetCommandBuffer)
        LOAD_D(BeginCommandBuffer)
        LOAD_D(EndCommandBuffer)
        LOAD_D(CreateBuffer)
        LOAD_D(DestroyBuffer)
        LOAD_D(GetBufferMemoryRequirements)
        LOAD_D(BindBufferMemory)
        LOAD_D(CreateImage)
        LOAD_D(DestroyImage)
        LOAD_D(GetImageMemoryRequirements)
        LOAD_D(BindImageMemory)
        LOAD_D(CreateImageView)
        LOAD_D(DestroyImageView)
        LOAD_D(CreateSampler)
        LOAD_D(DestroySampler)
        LOAD_D(AllocateMemory)
        LOAD_D(FreeMemory)
        LOAD_D(MapMemory)
        LOAD_D(CreateDescriptorSetLayout)
        LOAD_D(DestroyDescriptorSetLayout)
        LOAD_D(CreateDescriptorPool)
        LOAD_D(DestroyDescriptorPool)
        LOAD_D(AllocateDescriptorSets)
        LOAD_D(UpdateDescriptorSets)
        LOAD_D(CreatePipelineLayout)
        LOAD_D(DestroyPipelineLayout)
        LOAD_D(CreateShaderModule)
        LOAD_D(DestroyShaderModule)
        LOAD_D(CreateComputePipelines)
        LOAD_D(DestroyPipeline)
        LOAD_D(CreateSemaphore)
        LOAD_D(DestroySemaphore)
        LOAD_D(GetSemaphoreCounterValue)
        LOAD_D(WaitSemaphores)
        LOAD_D(CreateQueryPool)
        LOAD_D(DestroyQueryPool)
        LOAD_D(GetQueryPoolResults)
        LOAD_D(CmdPipelineBarrier)
        LOAD_D(CmdBindPipeline)
        LOAD_D(CmdBindDescriptorSets)
        LOAD_D(CmdPushConstants)
        LOAD_D(CmdDispatch)
        LOAD_D(CmdCopyBuffer)
        LOAD_D(CmdFillBuffer)
        LOAD_D(CmdUpdateBuffer)
        LOAD_D(CmdResetQueryPool)
        LOAD_D(CmdWriteTimestamp)
        LOAD_D(GetMemoryWin32HandlePropertiesKHR)
        LOAD_D(ImportSemaphoreWin32HandleKHR)
#undef LOAD_D
        return true;
    }

    void unload() {
        if (dll) {
            FreeLibrary(dll);
            dll = nullptr;
        }
    }
};

#define VK_CHK(expr)                                                                               \
    do {                                                                                           \
        VkResult r_ = (expr);                                                                      \
        if (r_ != VK_SUCCESS) {                                                                    \
            throw std::runtime_error(                                                              \
                std::string("[PcUpscalerVassVk] ") + #expr + " -> " + std::to_string((int)r_)      \
            );                                                                                     \
        }                                                                                          \
    } while (0)

std::wstring Utf8ToWide(const std::string& s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w(len, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), w.data(), len);
    return w;
}

std::vector<char> ReadBinaryFile(const std::string& path) {
    std::ifstream f(Utf8ToWide(path).c_str(), std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot read file: " + path);
    }
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

bool FileExists(const std::string& path) {
    DWORD attr = GetFileAttributesW(Utf8ToWide(path).c_str());
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

// Exact 128-byte push constants layout expected by kern_vk_spv shaders.
struct KernPC {
    uint32_t W, H, OW, OH, qw, qh, fw, fh;
    float sx, sy;
    uint32_t histOn, wOff, bOff, aOff;
    float rcasMax, taaMax;
    uint32_t pw, pad0, pad1, pad2;
    float hm[9];
    uint32_t hwarp;
    float jx, jy;
};
static_assert(sizeof(KernPC) == 128, "KernPC must be 128 bytes");

uint32_t FloatBits(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    return u;
}

uint16_t FloatToHalf(float f) {
    uint32_t x = 0;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        uint32_t sh = (uint32_t)(14 - e);
        uint32_t hm = m >> sh;
        uint32_t rem = m & ((1u << sh) - 1);
        uint32_t half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1))) hm++;
        return (uint16_t)(sign | hm);
    }
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t hm = m >> 13;
    uint32_t rem = m & 0x1fffu;
    uint32_t h = sign | ((uint32_t)e << 10) | hm;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1))) h++;
    return (uint16_t)h;
}

struct VkBuf {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* map = nullptr;
};

struct VkImg {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageView arrView = VK_NULL_HANDLE;

    void destroy(const VkFn& fn, VkDevice dev) {
        if (arrView) fn.DestroyImageView(dev, arrView, nullptr);
        if (view) fn.DestroyImageView(dev, view, nullptr);
        if (img) fn.DestroyImage(dev, img, nullptr);
        if (mem) fn.FreeMemory(dev, mem, nullptr);
        arrView = VK_NULL_HANDLE;
        view = VK_NULL_HANDLE;
        img = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
    }
};

struct VassModel {
    int f4 = 0, nBot = 0, kernP = 0, taa = 0, sub = 0, nR = 0, cin = 0, po = 0;
    int q8 = 0, mfsrK = 0, taps = 0, localAa = 0, inAa = 0;
    float rcasMax = 0.0f, taaMax = 0.0f, r0 = 0.0f, rStep = 0.0f;
    std::vector<float> w;
    uint32_t entryW = 0, entryB = 0, entryA = 0, headW = 0, headB = 0, botBase = 0, layerSize = 0;

    void load(const std::string& path) {
        auto d = ReadBinaryFile(path);
        const int32_t* h = (const int32_t*)d.data();
        if (d.size() < 80 || h[0] != 0x314B564B) {
            throw std::runtime_error("invalid kvk model header: " + path);
        }
        f4 = h[1];
        nBot = h[2];
        kernP = h[3];
        taa = h[4];
        sub = h[5];
        nR = h[6];
        cin = h[7];
        po = h[8];
        taps = h[10];
        q8 = h[11];
        mfsrK = h[12];
        localAa = h[13];
        inAa = h[14];
        if (f4 != 16 && f4 != 32) {
            throw std::runtime_error("unsupported VASS f4: " + std::to_string(f4));
        }
        if (taps != 12 && !(taps == 3 && mfsrK)) {
            throw std::runtime_error("unsupported VASS taps: " + std::to_string(taps));
        }
        const float* fl = (const float*)(d.data() + 64);
        rcasMax = fl[0];
        taaMax = fl[1];
        r0 = fl[2];
        rStep = fl[3];

        size_t n = (d.size() - 80) / 4;
        w.assign((const float*)(d.data() + 80), (const float*)(d.data() + 80) + n);
        entryW = 0;
        entryB = entryW + (uint32_t)(cin * f4);
        entryA = entryB + (uint32_t)f4;
        headW = entryA + (uint32_t)f4;
        headB = headW + (uint32_t)(f4 * po);
        botBase = headB + (uint32_t)po;
        layerSize = (uint32_t)(9 * f4 * f4 + 2 * f4);
    }

    uint32_t bot(int r, int l) const { return botBase + (uint32_t)(r * nBot + l) * layerSize; }
};

static const char* kPassNames[] = {
    "load", "warpHist", "diff", "entry", "entryCM", "entryH", "bot",
    "botCM", "botQ", "botH", "head", "headCM", "headH", "filterRcas",
};
enum PassId {
    P_LOAD,
    P_WARP,
    P_DIFF,
    P_ENTRY,
    P_ENTRYCM,
    P_ENTRYH,
    P_BOT,
    P_BOTCM,
    P_BOTQ,
    P_BOTH,
    P_HEAD,
    P_HEADCM,
    P_HEADH,
    P_FILTER,
    P_N
};

static constexpr int kBufBindings = 16;
static constexpr int kTotalBindings = 26;

struct VkCtx {
    VkFn fn;
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem = {};
    float tsPeriod = 1.0f;
    bool useCoopMat = false;
    std::string deviceName;

    bool hasDevExt(VkPhysicalDevice pd, const char* extName) {
        uint32_t n = 0;
        fn.EnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> eps(n);
        fn.EnumerateDeviceExtensionProperties(pd, nullptr, &n, eps.data());
        for (const auto& e : eps) {
            if (strcmp(e.extensionName, extName) == 0) return true;
        }
        return false;
    }

    bool coopMatUsable(VkPhysicalDevice pd) {
        if (!hasDevExt(pd, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)
            || !fn.GetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
            return false;
        }
        VkPhysicalDeviceSubgroupSizeControlProperties sg{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES
        };
        VkPhysicalDeviceProperties2 pp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        pp.pNext = &sg;
        fn.GetPhysicalDeviceProperties2(pd, &pp);
        if (sg.minSubgroupSize > 32 || sg.maxSubgroupSize < 32
            || !(sg.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)) {
            return false;
        }
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR
        };
        VkPhysicalDeviceVulkan12Features f12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
        VkPhysicalDeviceVulkan13Features f13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
        f12.pNext = &f13;
        f13.pNext = &fcm;
        VkPhysicalDeviceFeatures2 f2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        f2.pNext = &f12;
        fn.GetPhysicalDeviceFeatures2(pd, &f2);
        if (!fcm.cooperativeMatrix || !f12.vulkanMemoryModel || !f12.vulkanMemoryModelDeviceScope
            || !f13.subgroupSizeControl || !f13.computeFullSubgroups) {
            return false;
        }
        uint32_t np = 0;
        fn.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, &np, nullptr);
        std::vector<VkCooperativeMatrixPropertiesKHR> props(
            np, { VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR }
        );
        fn.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, &np, props.data());
        for (const auto& pr : props) {
            if (pr.MSize == 16 && pr.NSize == 16 && pr.KSize == 16
                && pr.AType == VK_COMPONENT_TYPE_FLOAT16_KHR
                && pr.BType == VK_COMPONENT_TYPE_FLOAT16_KHR
                && pr.CType == VK_COMPONENT_TYPE_FLOAT32_KHR
                && pr.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR
                && pr.scope == VK_SCOPE_SUBGROUP_KHR) {
                return true;
            }
        }
        return false;
    }

    void init(const LUID& luid, bool wantCoopMat) {
        if (!fn.loadGlobal()) {
            throw std::runtime_error("vulkan-1.dll not available");
        }

        VkApplicationInfo ai{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
        ai.pApplicationName = "ALVR_VASS_SR";
        ai.apiVersion = VK_API_VERSION_1_3;

        VkInstanceCreateInfo ici{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
        ici.pApplicationInfo = &ai;
        VK_CHK(fn.CreateInstance(&ici, nullptr, &inst));
        if (!fn.loadInstance(inst)) {
            throw std::runtime_error("failed to load Vulkan instance procedures");
        }

        uint32_t n = 0;
        fn.EnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> pds(n);
        fn.EnumeratePhysicalDevices(inst, &n, pds.data());
        for (auto pd : pds) {
            VkPhysicalDeviceIDProperties idp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
            VkPhysicalDeviceProperties2 pp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
            pp.pNext = &idp;
            fn.GetPhysicalDeviceProperties2(pd, &pp);
            if (idp.deviceLUIDValid && memcmp(idp.deviceLUID, &luid, VK_LUID_SIZE) == 0) {
                phys = pd;
                deviceName = pp.properties.deviceName;
                tsPeriod = pp.properties.limits.timestampPeriod;
                break;
            }
        }
        if (!phys) {
            throw std::runtime_error("no Vulkan physical device matches D3D11 adapter LUID");
        }

        if (!hasDevExt(phys, VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME)
            || !hasDevExt(phys, VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME)) {
            throw std::runtime_error("missing Win32 external memory/semaphore Vulkan extensions");
        }

        VkPhysicalDeviceVulkan11Features avail11{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES
        };
        VkPhysicalDeviceVulkan12Features avail12{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES
        };
        avail11.pNext = &avail12;
        VkPhysicalDeviceFeatures2 avail2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        avail2.pNext = &avail11;
        fn.GetPhysicalDeviceFeatures2(phys, &avail2);
        if (!avail12.shaderFloat16 || !avail12.timelineSemaphore || !avail11.storageBuffer16BitAccess
            || !avail2.features.shaderInt16 || !avail2.features.shaderStorageImageExtendedFormats) {
            throw std::runtime_error("GPU lacks required FP16/Int16/timelineSemaphore features");
        }

        useCoopMat = wantCoopMat && coopMatUsable(phys);

        fn.GetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
        std::vector<VkQueueFamilyProperties> qf(n);
        fn.GetPhysicalDeviceQueueFamilyProperties(phys, &n, qf.data());
        bool foundQ = false;
        for (uint32_t i = 0; i < n; i++) {
            if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
                && !(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)
                && (qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT)) {
                qfam = i;
                foundQ = true;
                break;
            }
        }
        if (!foundQ) {
            for (uint32_t i = 0; i < n; i++) {
                if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    qfam = i;
                    foundQ = true;
                    break;
                }
            }
        }
        if (!foundQ) {
            throw std::runtime_error("no compute queue family");
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR
        };
        fcm.cooperativeMatrix = VK_TRUE;
        VkPhysicalDeviceVulkan13Features f13{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES
        };
        if (useCoopMat) {
            f13.subgroupSizeControl = VK_TRUE;
            f13.computeFullSubgroups = VK_TRUE;
            f13.pNext = &fcm;
        }
        VkPhysicalDeviceVulkan12Features f12{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES
        };
        f12.shaderFloat16 = VK_TRUE;
        f12.timelineSemaphore = VK_TRUE;
        if (useCoopMat) {
            f12.vulkanMemoryModel = VK_TRUE;
            f12.vulkanMemoryModelDeviceScope = VK_TRUE;
        }
        f12.pNext = &f13;

        VkPhysicalDeviceVulkan11Features f11{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES
        };
        f11.storageBuffer16BitAccess = VK_TRUE;
        f11.pNext = &f12;

        VkPhysicalDeviceFeatures2 f2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        f2.features.shaderInt16 = VK_TRUE;
        f2.features.shaderStorageImageExtendedFormats = VK_TRUE;
        f2.pNext = &f11;

        std::vector<const char*> exts = {
            VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME,
            VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME,
        };
        if (useCoopMat) {
            exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        }

        VkDeviceCreateInfo dci{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
        dci.pNext = &f2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = (uint32_t)exts.size();
        dci.ppEnabledExtensionNames = exts.data();

        VK_CHK(fn.CreateDevice(phys, &dci, nullptr, &dev));
        if (!fn.loadDevice(dev)) {
            throw std::runtime_error("failed to load Vulkan device procedures");
        }
        fn.GetDeviceQueue(dev, qfam, 0, &queue);
        fn.GetPhysicalDeviceMemoryProperties(phys, &mem);

        VkCommandPoolCreateInfo pci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        pci.queueFamilyIndex = qfam;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_CHK(fn.CreateCommandPool(dev, &pci, nullptr, &pool));
    }

    void destroy() {
        if (dev) {
            fn.DeviceWaitIdle(dev);
            if (pool) fn.DestroyCommandPool(dev, pool, nullptr);
            fn.DestroyDevice(dev, nullptr);
        }
        if (inst) fn.DestroyInstance(inst, nullptr);
        pool = VK_NULL_HANDLE;
        dev = VK_NULL_HANDLE;
        inst = VK_NULL_HANDLE;
        phys = VK_NULL_HANDLE;
        fn.unload();
    }

    uint32_t memType(uint32_t bits, VkMemoryPropertyFlags want) const {
        for (uint32_t i = 0; i < mem.memoryTypeCount; i++) {
            if ((bits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & want) == want) {
                return i;
            }
        }
        throw std::runtime_error("no suitable Vulkan memory type");
    }

    VkBuf createBuffer(VkDeviceSize size, bool host) const {
        VkBuf b;
        b.size = std::max<VkDeviceSize>(size, 16);
        VkBufferCreateInfo bci{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        bci.size = b.size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK_CHK(fn.CreateBuffer(dev, &bci, nullptr, &b.b));
        VkMemoryRequirements mr;
        fn.GetBufferMemoryRequirements(dev, b.b, &mr);
        VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = memType(
            mr.memoryTypeBits,
            host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                 : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        );
        VK_CHK(fn.AllocateMemory(dev, &mai, nullptr, &b.m));
        VK_CHK(fn.BindBufferMemory(dev, b.b, b.m, 0));
        if (host) VK_CHK(fn.MapMemory(dev, b.m, 0, VK_WHOLE_SIZE, 0, &b.map));
        return b;
    }

    void freeBuffer(VkBuf& b) const {
        if (b.b) fn.DestroyBuffer(dev, b.b, nullptr);
        if (b.m) fn.FreeMemory(dev, b.m, nullptr);
        b = {};
    }

    VkCommandBuffer beginOneShot() const {
        VkCommandBufferAllocateInfo cai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VK_CHK(fn.AllocateCommandBuffers(dev, &cai, &cb));
        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHK(fn.BeginCommandBuffer(cb, &bi));
        return cb;
    }

    void submitOneShot(VkCommandBuffer cb) const {
        VK_CHK(fn.EndCommandBuffer(cb));
        VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VK_CHK(fn.QueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHK(fn.QueueWaitIdle(queue));
        fn.FreeCommandBuffers(dev, pool, 1, &cb);
    }

    void upload(VkBuf& dst, const void* data, VkDeviceSize size) const {
        VkBuf st = createBuffer(size, true);
        memcpy(st.map, data, (size_t)size);
        VkCommandBuffer cb = beginOneShot();
        VkBufferCopy cp{ 0, 0, size };
        fn.CmdCopyBuffer(cb, st.b, dst.b, 1, &cp);
        submitOneShot(cb);
        freeBuffer(st);
    }

    void download(const VkBuf& src, void* data, VkDeviceSize size) const {
        VkBuf st = createBuffer(size, true);
        VkCommandBuffer cb = beginOneShot();
        VkBufferCopy cp{ 0, 0, size };
        fn.CmdCopyBuffer(cb, src.b, st.b, 1, &cp);
        submitOneShot(cb);
        memcpy(data, st.map, (size_t)size);
        freeBuffer(st);
    }

    VkImg createArrayImage(uint32_t w, uint32_t h, uint32_t layers, VkFormat fmt) const {
        VkImg im;
        VkImageCreateInfo ici{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = { w, h, 1 };
        ici.mipLevels = 1;
        ici.arrayLayers = layers;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK_CHK(fn.CreateImage(dev, &ici, nullptr, &im.img));
        VkMemoryRequirements mr;
        fn.GetImageMemoryRequirements(dev, im.img, &mr);
        VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = memType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHK(fn.AllocateMemory(dev, &mai, nullptr, &im.mem));
        VK_CHK(fn.BindImageMemory(dev, im.img, im.mem, 0));

        VkImageViewCreateInfo vci{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        vci.image = im.img;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vci.format = fmt;
        vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers };
        VK_CHK(fn.CreateImageView(dev, &vci, nullptr, &im.arrView));

        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.subresourceRange.layerCount = 1;
        VK_CHK(fn.CreateImageView(dev, &vci, nullptr, &im.view));

        VkCommandBuffer cb = beginOneShot();
        VkImageMemoryBarrier ib{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = im.img;
        ib.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers };
        ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        fn.CmdPipelineBarrier(
            cb,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            0,
            nullptr,
            0,
            nullptr,
            1,
            &ib
        );
        submitOneShot(cb);
        return im;
    }

    VkImg importD3D11Texture(HANDLE ntHandle, uint32_t w, uint32_t h, VkFormat fmt) const {
        const auto ht = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT;
        VkExternalMemoryImageCreateInfo emi{ VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO };
        emi.handleTypes = ht;
        VkImageCreateInfo ici{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        ici.pNext = &emi;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = { w, h, 1 };
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkImg r;
        VK_CHK(fn.CreateImage(dev, &ici, nullptr, &r.img));
        VkMemoryRequirements mr;
        fn.GetImageMemoryRequirements(dev, r.img, &mr);
        VkMemoryWin32HandlePropertiesKHR hp{ VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR };
        VK_CHK(fn.GetMemoryWin32HandlePropertiesKHR(dev, ht, ntHandle, &hp));

        VkImportMemoryWin32HandleInfoKHR imp{ VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR };
        imp.handleType = ht;
        imp.handle = ntHandle;
        VkMemoryDedicatedAllocateInfo ded{ VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO };
        ded.image = r.img;
        imp.pNext = &ded;

        VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        mai.pNext = &imp;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = memType(mr.memoryTypeBits & hp.memoryTypeBits, 0);
        VK_CHK(fn.AllocateMemory(dev, &mai, nullptr, &r.mem));
        VK_CHK(fn.BindImageMemory(dev, r.img, r.mem, 0));

        VkImageViewCreateInfo vci{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        vci.image = r.img;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = fmt;
        vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        VK_CHK(fn.CreateImageView(dev, &vci, nullptr, &r.view));
        return r;
    }

    void computeBarrier(VkCommandBuffer cb) const {
        VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        fn.CmdPipelineBarrier(
            cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            1,
            &mb,
            0,
            nullptr,
            0,
            nullptr
        );
    }

    void imageBarrier(
        VkCommandBuffer cb,
        VkImage img,
        VkImageLayout from,
        VkImageLayout to,
        uint32_t srcQ,
        uint32_t dstQ,
        VkAccessFlags srcA,
        VkAccessFlags dstA,
        VkPipelineStageFlags srcS,
        VkPipelineStageFlags dstS
    ) const {
        VkImageMemoryBarrier b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        b.srcAccessMask = srcA;
        b.dstAccessMask = dstA;
        b.oldLayout = from;
        b.newLayout = to;
        b.srcQueueFamilyIndex = srcQ;
        b.dstQueueFamilyIndex = dstQ;
        b.image = img;
        b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        fn.CmdPipelineBarrier(cb, srcS, dstS, 0, 0, nullptr, 0, nullptr, 1, &b);
    }
};

struct VassShared {
    VkCtx* c = nullptr;
    VassModel m;
    VkBuf wts, wtsH, mask, wtsQ;
    VkImg dummyImg, dummyLum, dummyPrm;
    VkSampler linSamp = VK_NULL_HANDLE;
    uint32_t headWHOff = 0;
    int botMode = 3; // 1 = cooperative matrix, 3 = compat FP16
    bool directIn = true;
    bool directOut = true;
    bool noLoad = false;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe[P_N] = {};

    void destroy() {
        if (!c || !c->dev) return;
        for (auto& p : pipe) {
            if (p) c->fn.DestroyPipeline(c->dev, p, nullptr);
            p = VK_NULL_HANDLE;
        }
        if (pl) c->fn.DestroyPipelineLayout(c->dev, pl, nullptr);
        if (dsl) c->fn.DestroyDescriptorSetLayout(c->dev, dsl, nullptr);
        if (linSamp) c->fn.DestroySampler(c->dev, linSamp, nullptr);
        pl = VK_NULL_HANDLE;
        dsl = VK_NULL_HANDLE;
        linSamp = VK_NULL_HANDLE;
        dummyImg.destroy(c->fn, c->dev);
        dummyLum.destroy(c->fn, c->dev);
        dummyPrm.destroy(c->fn, c->dev);
        c->freeBuffer(wts);
        c->freeBuffer(wtsH);
        c->freeBuffer(mask);
        c->freeBuffer(wtsQ);
    }

    void init(
        VkCtx* ctx,
        const std::string& modelPath,
        const std::string& spvRootDir,
        int mode,
        bool dirIn,
        bool dirOut
    ) {
        c = ctx;
        botMode = mode;
        directIn = dirIn;
        directOut = dirOut;
        m.load(modelPath);
        noLoad = directIn && !m.inAa && !m.mfsrK;

        if (botMode == 1 && !c->useCoopMat) {
            throw std::runtime_error("cooperative matrix requested but unavailable");
        }
        if (botMode == 3 && (m.botBase % 8 != 0)) {
            throw std::runtime_error("model botBase not 8-aligned for FP16 compat path");
        }

        std::string spvDir = spvRootDir + "/f" + std::to_string(m.f4);
        if (!FileExists(spvDir + "/load.spv")) {
            spvDir = spvRootDir;
        }

        const int nHeadBlk = (m.sub * m.sub + 1) / 2;
        const size_t headBPad = (size_t)nHeadBlk * 16;
        std::vector<float> wf = m.w;
        if (m.headB + headBPad > wf.size()) wf.resize(m.headB + headBPad, 0.0f);
        wts = c->createBuffer(wf.size() * 4, false);
        c->upload(wts, wf.data(), wf.size() * 4);

        headWHOff = (uint32_t)((m.w.size() + 7) / 8 * 8);
        std::vector<uint16_t> wh(headWHOff + (size_t)nHeadBlk * 16 * m.f4, 0);
        for (size_t i = 0; i < m.w.size(); i++) wh[i] = FloatToHalf(m.w[i]);

        if (botMode != 3) {
            int nEntryCh = m.cin / 16;
            for (int ch = 0; ch < nEntryCh; ch++) {
                uint32_t off = m.entryW + (uint32_t)(ch * 16 * m.f4);
                for (int ci = 0; ci < 16; ci++)
                    for (int co = 0; co < m.f4; co++)
                        wh[off + co * 16 + ci] = FloatToHalf(m.w[off + ci * m.f4 + co]);
            }
        }

        for (int blk = 0; blk < nHeadBlk; blk++) {
            for (int ci = 0; ci < m.f4; ci++) {
                for (int co = 0; co < 16; co++) {
                    int pc = blk * 16 + co;
                    uint16_t v = (pc < m.po) ? FloatToHalf(m.w[m.headW + ci * m.po + pc]) : 0;
                    if (botMode == 3) wh[headWHOff + (blk * m.f4 + ci) * 16 + co] = v;
                    else wh[headWHOff + (blk * 16 + co) * m.f4 + ci] = v;
                }
            }
        }

        if (botMode != 3) {
            for (int r = 0; r < m.nR; r++) {
                for (int l = 0; l < m.nBot; l++) {
                    uint32_t base = m.bot(r, l);
                    for (int t = 0; t < 9; t++) {
                        uint32_t off = base + (uint32_t)(t * m.f4 * m.f4);
                        for (int ci = 0; ci < m.f4; ci++)
                            for (int co = 0; co < m.f4; co++)
                                wh[off + co * m.f4 + ci] = FloatToHalf(m.w[off + ci * m.f4 + co]);
                    }
                }
            }
        }

        if (wh.size() % 8 != 0) wh.resize((wh.size() + 7) / 8 * 8, 0);
        wtsH = c->createBuffer(wh.size() * 2, false);
        c->upload(wtsH, wh.data(), wh.size() * 2);

        std::vector<uint32_t> wq(4, 0);
        wtsQ = c->createBuffer(wq.size() * 4, false);
        c->upload(wtsQ, wq.data(), wq.size() * 4);

        std::vector<float> mk(32 * 16, 0.0f);
        std::fill(mk.begin(), mk.begin() + 16 * 16, 1.0f);
        mask = c->createBuffer(mk.size() * 4, false);
        c->upload(mask, mk.data(), mk.size() * 4);

        dummyImg = c->createArrayImage(1, 1, 1, VK_FORMAT_R8G8B8A8_UNORM);
        dummyLum = c->createArrayImage(1, 1, 1, VK_FORMAT_R16_UNORM);
        dummyPrm = c->createArrayImage(1, 1, 3, VK_FORMAT_R16G16B16A16_SFLOAT);

        VkSamplerCreateInfo spci{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        spci.magFilter = VK_FILTER_LINEAR;
        spci.minFilter = VK_FILTER_LINEAR;
        spci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        spci.addressModeU = spci.addressModeV = spci.addressModeW
            = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHK(c->fn.CreateSampler(c->dev, &spci, nullptr, &linSamp));

        VkDescriptorSetLayoutBinding b[kTotalBindings];
        for (int i = 0; i < kBufBindings; i++) {
            b[i] = { (uint32_t)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                     nullptr };
        }
        b[16] = { 16, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
        b[17] = { 17, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
        b[18] = { 18, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, &linSamp };
        b[19] = { 19, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
        b[20] = { 20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
        b[21] = { 21, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
        b[22] = { 22, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
        b[23] = { 23, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
        b[24] = { 24, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
        b[25] = { 25, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };

        VkDescriptorSetLayoutCreateInfo dli{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        dli.bindingCount = kTotalBindings;
        dli.pBindings = b;
        VK_CHK(c->fn.CreateDescriptorSetLayout(c->dev, &dli, nullptr, &dsl));

        VkPushConstantRange pcr{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(KernPC) };
        VkPipelineLayoutCreateInfo pli{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dsl;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
        VK_CHK(c->fn.CreatePipelineLayout(c->dev, &pli, nullptr, &pl));

        // Specialization constants: out8=1, q8=0, bgra=0 (we normalize to RGBA8_UNORM)
        uint32_t spec[12] = { (uint32_t)m.sub,
                              (uint32_t)m.taa,
                              1u,
                              0u,
                              0u,
                              directIn ? 1u : 0u,
                              directOut ? 1u : 0u,
                              noLoad ? 1u : 0u,
                              (uint32_t)m.mfsrK,
                              m.taps == 3 ? 1u : 0u,
                              (uint32_t)m.localAa,
                              (uint32_t)m.inAa };
        VkSpecializationMapEntry me[12];
        for (uint32_t i = 0; i < 12; i++) me[i] = { i, i * 4, 4 };
        VkSpecializationInfo si{ 12, me, sizeof(spec), spec };

        for (int i = 0; i < P_N; i++) {
            const bool isCm = (i == P_ENTRYCM || i == P_BOTCM || i == P_BOTQ || i == P_HEADCM);
            const bool isHalf = (i == P_ENTRYH || i == P_BOTH || i == P_HEADH);
            const bool isScalar = (i == P_ENTRY || i == P_BOT || i == P_HEAD);
            if (isScalar || i == P_BOTQ) continue;
            if (isHalf && botMode != 3) continue;
            if (isCm && botMode != 1) continue;

            auto code = ReadBinaryFile(spvDir + "/" + kPassNames[i] + ".spv");
            VkShaderModuleCreateInfo smi{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
            smi.codeSize = code.size();
            smi.pCode = (const uint32_t*)code.data();
            VkShaderModule sm = VK_NULL_HANDLE;
            VK_CHK(c->fn.CreateShaderModule(c->dev, &smi, nullptr, &sm));

            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
            };
            rss.requiredSubgroupSize = 32;

            VkComputePipelineCreateInfo cpi{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
            cpi.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                          isCm ? &rss : nullptr,
                          0,
                          VK_SHADER_STAGE_COMPUTE_BIT,
                          sm,
                          kPassNames[i],
                          &si };
            cpi.layout = pl;
            VK_CHK(c->fn.CreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe[i]));
            c->fn.DestroyShaderModule(c->dev, sm, nullptr);
        }
    }

    int entryPass(uint32_t qw, uint32_t qh, uint32_t& gx, uint32_t& gy) const {
        auto cdiv = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
        if (botMode == 3) {
            gx = cdiv(qw, 16);
            gy = cdiv(qh, 8);
            return P_ENTRYH;
        }
        gx = cdiv(qw, 16);
        gy = qh;
        return P_ENTRYCM;
    }

    int botPass(KernPC& q, int ri, int l, uint32_t& cols, uint32_t& rows) const {
        q.wOff = m.bot(ri, l);
        q.bOff = q.wOff + (uint32_t)(9 * m.f4 * m.f4);
        q.aOff = q.bOff + (uint32_t)m.f4;
        cols = 16;
        if (botMode == 3) {
            rows = 8;
            return P_BOTH;
        }
        rows = 4;
        return P_BOTCM;
    }

    int headPass(uint32_t qw, uint32_t qh, uint32_t& gx, uint32_t& gy) const {
        auto cdiv = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
        if (botMode == 3) {
            gx = cdiv(qw, 16);
            gy = cdiv(qh, 8);
            return P_HEADH;
        }
        gx = cdiv(qw, 16);
        gy = qh;
        return P_HEADCM;
    }
};

struct VassEyeEngine {
    VassShared* s = nullptr;
    VkCtx* c = nullptr;
    uint32_t W = 0, H = 0, OW = 0, OH = 0, qw = 0, qh = 0, fw = 0, fh = 0, pw = 0;
    int rIndex = 0;
    VkBuf in, img, dif, X[2], XQ[2], prm, hist[2], histWarp, out, mfsrB;
    VkImg ring, lum, prmTex;
    std::vector<float> mfsrHost;
    double Hc[5][9] = {}, Hp[5][9] = {};
    int mfsrCount = 0;
    int mfsrValid = 0;
    long long frameNo = 0;
    float hm[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    bool hwarp = false;
    float rcasBoost = 0.0f;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VkDescriptorSet set[2][2][2] = {}; // [ringSlot 0/1][x parity][hist parity]
    int cur = 0;
    int ringCur = 0;
    bool hasHist = false;

    void destroy() {
        if (!c || !c->dev) return;
        if (dp) c->fn.DestroyDescriptorPool(c->dev, dp, nullptr);
        dp = VK_NULL_HANDLE;
        for (VkBuf* b : { &in, &img, &dif, &X[0], &X[1], &XQ[0], &XQ[1], &prm, &hist[0], &hist[1],
                          &histWarp, &out, &mfsrB }) {
            c->freeBuffer(*b);
        }
        ring.destroy(c->fn, c->dev);
        lum.destroy(c->fn, c->dev);
        prmTex.destroy(c->fn, c->dev);
    }

    void init(VassShared* sh, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh) {
        s = sh;
        c = sh->c;
        W = w;
        H = h;
        OW = ow;
        OH = oh;
        qw = (W + 3) / 4;
        qh = (H + 3) / 4;
        fw = qw * (uint32_t)s->m.sub;
        fh = qh * (uint32_t)s->m.sub;
        pw = (qw + 15) / 16 * 16 + 2;
        float r = 0.5f * ((float)OW / W + (float)OH / H);
        rIndex = std::clamp((int)std::lround((r - s->m.r0) / s->m.rStep), 0, s->m.nR - 1);

        in = c->createBuffer(s->directIn ? 16 : (VkDeviceSize)W * H * 4, false);
        img = c->createBuffer((!s->noLoad && !s->m.mfsrK) ? (VkDeviceSize)W * H * 8 : 16, false);
        dif = c->createBuffer((VkDeviceSize)W * H * 2, false);
        VkDeviceSize xs = (VkDeviceSize)pw * (qh + 2) * s->m.f4 * 2;
        for (auto& x : X) x = c->createBuffer(xs, false);
        for (auto& x : XQ) x = c->createBuffer(16, false);
        prm = c->createBuffer(16, false);
        prmTex = c->createArrayImage(fw, fh, s->m.mfsrK ? 3u : 2u, VK_FORMAT_R16G16B16A16_SFLOAT);

        const int K = s->m.mfsrK;
        mfsrHost.assign((size_t)(1 + 20 * std::max(K, 1)), 0.0f);
        mfsrB = c->createBuffer(mfsrHost.size() * 4, false);
        if (K > 0) {
            ring = c->createArrayImage(W, H, (uint32_t)K + 1, VK_FORMAT_R8G8B8A8_UNORM);
            lum = c->createArrayImage(W, H, (uint32_t)K + 1, VK_FORMAT_R16_UNORM);
        }
        for (int k = 0; k < 5; k++)
            for (int i = 0; i < 9; i++) Hc[k][i] = Hp[k][i] = (i % 4 == 0) ? 1.0 : 0.0;

        for (auto& x : hist) x = c->createBuffer((VkDeviceSize)OW * OH * 4, false);
        histWarp = c->createBuffer((VkDeviceSize)OW * OH * 4, false);
        out = c->createBuffer(s->directOut ? 16 : (VkDeviceSize)OW * OH * 4, false);

        VkCommandBuffer cb = c->beginOneShot();
        for (VkBuf* b : { &X[0], &X[1], &hist[0], &hist[1] }) {
            c->fn.CmdFillBuffer(cb, b->b, 0, VK_WHOLE_SIZE, 0);
        }
        c->submitOneShot(cb);

        VkDescriptorPoolSize ps[4] = {
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8 * (kBufBindings + 1) },
            { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 32 },
            { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 32 },
            { VK_DESCRIPTOR_TYPE_SAMPLER, 8 },
        };
        VkDescriptorPoolCreateInfo dpi{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        dpi.maxSets = 8;
        dpi.poolSizeCount = 4;
        dpi.pPoolSizes = ps;
        VK_CHK(c->fn.CreateDescriptorPool(c->dev, &dpi, nullptr, &dp));

        for (int rp = 0; rp < 2; rp++) {
            for (int xp = 0; xp < 2; xp++) {
                for (int hp = 0; hp < 2; hp++) {
                    VkDescriptorSetAllocateInfo dai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
                    dai.descriptorPool = dp;
                    dai.descriptorSetCount = 1;
                    dai.pSetLayouts = &s->dsl;
                    VK_CHK(c->fn.AllocateDescriptorSets(c->dev, &dai, &set[rp][xp][hp]));

                    VkBuf* bs[kBufBindings] = { &in,       &img,     &dif,   &X[xp],
                                                &X[1 - xp], &prm,    &hist[hp], &hist[1 - hp],
                                                &out,      &s->wts,  &s->wtsH, &s->mask,
                                                &XQ[xp],   &XQ[1 - xp], &s->wtsQ, &histWarp };
                    VkDescriptorBufferInfo bi[kBufBindings];
                    VkWriteDescriptorSet wr[kBufBindings + 9];
                    for (int i = 0; i < kBufBindings; i++) {
                        bi[i] = { bs[i]->b, 0, VK_WHOLE_SIZE };
                        wr[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                                  set[rp][xp][hp], (uint32_t)i, 0, 1,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i], nullptr };
                    }
                    VkDescriptorImageInfo ii[2] = {
                        { VK_NULL_HANDLE, s->dummyImg.view, VK_IMAGE_LAYOUT_GENERAL },
                        { VK_NULL_HANDLE, s->dummyImg.view, VK_IMAGE_LAYOUT_GENERAL },
                    };
                    wr[16] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 16,
                               0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii[0], nullptr, nullptr };
                    wr[17] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 17,
                               0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii[1], nullptr, nullptr };

                    VkDescriptorBufferInfo mbi{ mfsrB.b, 0, VK_WHOLE_SIZE };
                    wr[18] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 19,
                               0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &mbi, nullptr };

                    VkImageView rv = ring.arrView ? ring.arrView : s->dummyImg.arrView;
                    VkDescriptorImageInfo ri[2] = {
                        { VK_NULL_HANDLE, rv, VK_IMAGE_LAYOUT_GENERAL },
                        { VK_NULL_HANDLE, rv, VK_IMAGE_LAYOUT_GENERAL },
                    };
                    wr[19] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 20,
                               0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ri[0], nullptr, nullptr };
                    wr[20] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 21,
                               0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ri[1], nullptr, nullptr };

                    VkImageView lv = lum.arrView ? lum.arrView : s->dummyLum.arrView;
                    VkDescriptorImageInfo li[2] = {
                        { VK_NULL_HANDLE, lv, VK_IMAGE_LAYOUT_GENERAL },
                        { VK_NULL_HANDLE, lv, VK_IMAGE_LAYOUT_GENERAL },
                    };
                    wr[21] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 22,
                               0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &li[0], nullptr, nullptr };
                    wr[22] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 23,
                               0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &li[1], nullptr, nullptr };

                    VkImageView pv = prmTex.arrView ? prmTex.arrView : s->dummyPrm.arrView;
                    VkDescriptorImageInfo pi_[2] = {
                        { VK_NULL_HANDLE, pv, VK_IMAGE_LAYOUT_GENERAL },
                        { VK_NULL_HANDLE, pv, VK_IMAGE_LAYOUT_GENERAL },
                    };
                    wr[23] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 24,
                               0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &pi_[0], nullptr, nullptr };
                    wr[24] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 25,
                               0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &pi_[1], nullptr, nullptr };

                    c->fn.UpdateDescriptorSets(c->dev, 25, wr, 0, nullptr);
                }
            }
        }
    }

    void bindDirectIo(VkImageView in0, VkImageView in1, VkImageView outV) {
        VkImageView ins[2] = { in0, in1 };
        for (int rp = 0; rp < 2; rp++) {
            for (int xp = 0; xp < 2; xp++) {
                for (int hp = 0; hp < 2; hp++) {
                    VkDescriptorImageInfo ii[2] = {
                        { VK_NULL_HANDLE, ins[rp], VK_IMAGE_LAYOUT_GENERAL },
                        { VK_NULL_HANDLE, outV, VK_IMAGE_LAYOUT_GENERAL },
                    };
                    VkWriteDescriptorSet wr[2] = {
                        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 16, 0,
                          1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii[0], nullptr, nullptr },
                        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set[rp][xp][hp], 17, 0,
                          1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii[1], nullptr, nullptr },
                    };
                    c->fn.UpdateDescriptorSets(c->dev, 2, wr, 0, nullptr);
                }
            }
        }
    }

    KernPC pc() const {
        KernPC p{};
        p.W = W;
        p.H = H;
        p.OW = OW;
        p.OH = OH;
        p.qw = qw;
        p.qh = qh;
        p.fw = fw;
        p.fh = fh;
        p.sx = (float)W / OW;
        p.sy = (float)H / OH;
        p.histOn = (s->m.taa && hasHist) ? 1u : 0u;
        p.rcasMax = s->m.rcasMax;
        p.taaMax = s->m.taaMax;
        p.pw = pw;
        memcpy(p.hm, hm, sizeof(hm));
        p.hwarp = (p.histOn && hwarp) ? 1u : 0u;
        p.jx = 0.0f;
        p.jy = 0.0f;
        return p;
    }

    void setMotion(const float mOut[9], bool reset) {
        if (s->m.mfsrK > 0) {
            // Convert output-space homography mOut -> input-space homography mIn
            const float sx = (float)W / (float)OW;
            const float sy = (float)H / (float)OH;
            const float mIn[9] = {
                mOut[0],      mOut[1] * (sx / sy), mOut[2] * sx,
                mOut[3] * (sy / sx), mOut[4],      mOut[5] * sy,
                mOut[6] / sx, mOut[7] / sy,        mOut[8],
            };
            const int K = s->m.mfsrK;
            if (reset) mfsrCount = 0;
            for (int k = K - 1; k >= 0; k--) {
                if (k == 0) {
                    for (int i = 0; i < 9; i++) Hc[0][i] = mIn[i];
                    continue;
                }
                for (int r = 0; r < 3; r++) {
                    for (int cc = 0; cc < 3; cc++) {
                        double a = 0.0;
                        for (int t = 0; t < 3; t++) a += Hp[k - 1][r * 3 + t] * mIn[t * 3 + cc];
                        Hc[k][r * 3 + cc] = a;
                    }
                }
            }
            mfsrValid = std::min(mfsrCount, K);
            auto& f = mfsrHost;
            const int L = K + 1;
            const double invW = 1.0 / W;
            const double invH = 1.0 / H;
            const double dsx = (double)W / OW;
            const double dsy = (double)H / OH;
            f[0] = (float)(frameNo % L);
            for (int k = 0; k < K; k++) {
                f[1 + k] = (float)(((frameNo - 1 - k) % L + L) % L);
                f[1 + K + k] = k < mfsrValid ? 1.0f : 0.0f;
                if (k >= mfsrValid) {
                    const float oob[9] = { 0, 0, 1e6f, 0, 0, 1e6f, 0, 0, 1 };
                    for (int i = 0; i < 9; i++) {
                        f[1 + 2 * K + 9 * k + i] = oob[i];
                        f[1 + 11 * K + 9 * k + i] = oob[i];
                    }
                    continue;
                }
                double F[9], E[9];
                for (int i = 0; i < 9; i++) F[i] = E[i] = Hc[k][i];
                for (int r = 0; r < 3; r++) {
                    E[r * 3 + 2] += 0.5 * E[r * 3] + 0.5 * E[r * 3 + 1];
                    F[r * 3 + 2] += 0.5 * dsx * F[r * 3] + 0.5 * dsy * F[r * 3 + 1];
                    F[r * 3] *= dsx;
                    F[r * 3 + 1] *= dsy;
                }
                for (int cc = 0; cc < 3; cc++) {
                    E[cc] *= invW;
                    E[3 + cc] *= invH;
                    F[cc] *= invW;
                    F[3 + cc] *= invH;
                }
                for (int i = 0; i < 9; i++) {
                    f[1 + 2 * K + 9 * k + i] = (float)E[i];
                    f[1 + 11 * K + 9 * k + i] = (float)F[i];
                }
            }
        } else {
            memcpy(hm, mOut, sizeof(hm));
            hwarp = true;
            if (reset) hasHist = false;
        }
    }

    void preFrame(VkCommandBuffer cb) {
        if (!s->m.mfsrK) return;
        VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        c->fn.CmdPipelineBarrier(
            cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            1,
            &mb,
            0,
            nullptr,
            0,
            nullptr
        );
        c->fn.CmdUpdateBuffer(cb, mfsrB.b, 0, mfsrHost.size() * 4, mfsrHost.data());
        c->computeBarrier(cb);
    }

    void advance() {
        cur = 1 - cur;
        hasHist = true;
        if (s->m.mfsrK) {
            memcpy(Hp, Hc, sizeof(Hc));
            mfsrCount++;
            frameNo++;
        }
    }
};

void RecordEyes(VkCommandBuffer cb, std::vector<VassEyeEngine>& es) {
    VassShared* s = es[0].s;
    VkCtx* c = s->c;
    const VassModel& m = s->m;
    const int eyes = (int)es.size();
    auto cdiv = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };

    for (auto& e : es) e.preFrame(cb);

    auto runEye = [&](int i, int pass, int xp, const KernPC& q, uint32_t gx, uint32_t gy) {
        auto& e = es[i];
        c->fn.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe[pass]);
        c->fn.CmdBindDescriptorSets(
            cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pl, 0, 1, &e.set[e.ringCur][xp][e.cur], 0, nullptr
        );
        c->fn.CmdPushConstants(cb, s->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(KernPC), &q);
        c->fn.CmdDispatch(cb, gx, gy, 1);
        c->computeBarrier(cb);
    };

    for (int i = 0; i < eyes; i++) {
        KernPC p = es[i].pc();
        if (!s->noLoad) runEye(i, P_LOAD, 0, p, cdiv(es[i].W, 16), cdiv(es[i].H, 8));
        if (p.hwarp) runEye(i, P_WARP, 0, p, cdiv(es[i].OW, 16), cdiv(es[i].OH, 8));
        if (p.histOn) runEye(i, P_DIFF, 0, p, cdiv(es[i].W, 16), cdiv(es[i].H, 16));
        KernPC q = p;
        q.wOff = m.entryW;
        q.bOff = m.entryB;
        q.aOff = m.entryA;
        uint32_t egx = 0, egy = 0;
        int ePass = s->entryPass(es[i].qw, es[i].qh, egx, egy);
        runEye(i, ePass, 1, q, egx, egy);
    }

    int xp = 0;
    for (int l = 0; l < m.nBot; l++) {
        KernPC q0 = es[0].pc();
        uint32_t cols = 16, rows = 8;
        int pass = s->botPass(q0, es[0].rIndex, l, cols, rows);
        c->fn.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe[pass]);
        for (int i = 0; i < eyes; i++) {
            KernPC q = es[i].pc();
            uint32_t c_ = 0, r_ = 0;
            s->botPass(q, es[i].rIndex, l, c_, r_);
            c->fn.CmdBindDescriptorSets(
                cb,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                s->pl,
                0,
                1,
                &es[i].set[es[i].ringCur][xp][es[i].cur],
                0,
                nullptr
            );
            c->fn.CmdPushConstants(cb, s->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(KernPC), &q);
            c->fn.CmdDispatch(cb, cdiv(es[i].qw, cols), cdiv(es[i].qh, rows), 1);
        }
        c->computeBarrier(cb);
        xp ^= 1;
    }

    uint32_t hgx = 0, hgy = 0;
    int hPass = s->headPass(es[0].qw, es[0].qh, hgx, hgy);
    c->fn.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe[hPass]);
    for (int i = 0; i < eyes; i++) {
        KernPC q = es[i].pc();
        q.wOff = m.headW;
        q.bOff = m.headB;
        q.pad0 = s->headWHOff;
        c->fn.CmdBindDescriptorSets(
            cb,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            s->pl,
            0,
            1,
            &es[i].set[es[i].ringCur][xp][es[i].cur],
            0,
            nullptr
        );
        c->fn.CmdPushConstants(cb, s->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(KernPC), &q);
        c->fn.CmdDispatch(cb, hgx, hgy, 1);
    }
    c->computeBarrier(cb);

    c->fn.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipe[P_FILTER]);
    for (int i = 0; i < eyes; i++) {
        KernPC q = es[i].pc();
        q.pad0 = FloatBits(es[i].rcasBoost);
        c->fn.CmdBindDescriptorSets(
            cb,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            s->pl,
            0,
            1,
            &es[i].set[es[i].ringCur][0][es[i].cur],
            0,
            nullptr
        );
        c->fn.CmdPushConstants(cb, s->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(KernPC), &q);
        c->fn.CmdDispatch(cb, cdiv(es[i].OW, 30), cdiv(es[i].OH, 30), 1);
    }
    if (!s->directOut) {
        c->computeBarrier(cb);
    }
}

void ComputeDeltaRot(const vr::HmdMatrix34_t& prev, const vr::HmdMatrix34_t& cur, float outRot[9]) {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            outRot[i * 3 + j] = prev.m[0][i] * cur.m[0][j] + prev.m[1][i] * cur.m[1][j]
                + prev.m[2][i] * cur.m[2][j];
        }
    }
}

void ComputeSrHomography(
    const float a[9], const vr::HmdRect2_t& projRect, uint32_t w, uint32_t h, float m[9]
) {
    const float l = projRect.vTopLeft.v[0];
    const float r = projRect.vBottomRight.v[0];
    const float t = projRect.vTopLeft.v[1];
    const float b = projRect.vBottomRight.v[1];
    const float dx = r - l;
    const float dy = b - t;
    if (std::fabs(dx) < 1e-6f || std::fabs(dy) < 1e-6f || w == 0 || h == 0) {
        const float id[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
        memcpy(m, id, sizeof(id));
        return;
    }

    const float K1[9] = { dx / (float)w, 0.0f, l, 0.0f, -dy / (float)h, -t, 0.0f, 0.0f, -1.0f };
    const float K2[9] = { (float)w / dx,       0.0f, (float)w * l / dx,
                          0.0f,                -(float)h / dy, (float)h * t / dy,
                          0.0f,                0.0f, -1.0f };
    float T[9] = {};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++) T[i * 3 + j] += a[i * 3 + k] * K1[k * 3 + j];
    float R[9] = {};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++) R[i * 3 + j] += K2[i * 3 + k] * T[k * 3 + j];
    const float s = (std::fabs(R[8]) > 1e-6f) ? (1.0f / R[8]) : 1.0f;
    for (int i = 0; i < 9; i++) m[i] = R[i] * s;
}

// Fast startup self-check comparing Matrix (botMode=1) against Compatibility (botMode=3)
// on a small synthetic test image to guard against driver cooperative-matrix miscompilations.
bool VerifyMatrixPath(
    VkCtx& ctx, const std::string& modelPath, const std::string& spvDir, double& outCompatMs,
    double& outMatrixMs
) {
    constexpr uint32_t W = 480, H = 448, OW = 672, OH = 640;
    std::vector<uint8_t> inBytes((size_t)W * H * 4);
    for (uint32_t y = 0; y < H; y++) {
        for (uint32_t x = 0; x < W; x++) {
            size_t idx = ((size_t)y * W + x) * 4;
            inBytes[idx + 0] = (uint8_t)((x * 7 + y * 3) & 255);
            inBytes[idx + 1] = (uint8_t)(((x ^ y) * 5) & 255);
            inBytes[idx + 2] = (uint8_t)((x * 2 + y * 11) & 255);
            inBytes[idx + 3] = 255;
        }
    }

    auto runOnce = [&](int botMode, std::vector<uint8_t>& outBytes, double& avgMs) {
        VassShared sh;
        sh.init(&ctx, modelPath, spvDir, botMode, false, false);
        std::vector<VassEyeEngine> es(1);
        es[0].init(&sh, W, H, OW, OH);
        ctx.upload(es[0].in, inBytes.data(), inBytes.size());

        VkQueryPoolCreateInfo qpi{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpi.queryCount = 2;
        VkQueryPool qp = VK_NULL_HANDLE;
        VK_CHK(ctx.fn.CreateQueryPool(ctx.dev, &qpi, nullptr, &qp));

        const float id[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
        double sumMs = 0.0;
        constexpr int ITERS = 3;
        for (int f = 0; f < ITERS; f++) {
            es[0].setMotion(id, f == 0);
            VkCommandBuffer cb = ctx.beginOneShot();
            ctx.fn.CmdResetQueryPool(cb, qp, 0, 2);
            ctx.fn.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            RecordEyes(cb, es);
            ctx.fn.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
            ctx.submitOneShot(cb);
            es[0].advance();

            uint64_t ts[2] = {};
            if (ctx.fn.GetQueryPoolResults(
                    ctx.dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT
                )
                == VK_SUCCESS) {
                if (f > 0 && ts[1] >= ts[0]) {
                    sumMs += (double)(ts[1] - ts[0]) * (double)ctx.tsPeriod * 1e-6;
                }
            }
        }
        avgMs = sumMs / (double)(ITERS - 1);
        outBytes.resize((size_t)OW * OH * 4);
        ctx.download(es[0].out, outBytes.data(), outBytes.size());

        ctx.fn.DestroyQueryPool(ctx.dev, qp, nullptr);
        es[0].destroy();
        sh.destroy();
    };

    std::vector<uint8_t> refOut, matOut;
    runOnce(3, refOut, outCompatMs);
    runOnce(1, matOut, outMatrixMs);

    int maxDiff = 0;
    size_t bigDiffs = 0;
    for (size_t i = 0; i < refOut.size(); i += 4) {
        for (int ch = 0; ch < 3; ch++) {
            int d = std::abs((int)refOut[i + ch] - (int)matOut[i + ch]);
            if (d > maxDiff) maxDiff = d;
            if (d > 3) bigDiffs++;
        }
    }
    Info(
        "[PcUpscalerVassVk] Self-check: compat=%.3f ms, matrix=%.3f ms, maxDiff=%d, bigDiffs=%zu",
        outCompatMs,
        outMatrixMs,
        maxDiff,
        bigDiffs
    );
    return maxDiff <= 4 && bigDiffs == 0 && outMatrixMs <= outCompatMs * 1.05;
}

} // namespace

struct PcUpscalerVassVk::Impl {
    static constexpr uint32_t IN_FLIGHT = 3;

    ID3D11Device* d3dDev = nullptr;
    ID3D11DeviceContext* d3dCtx = nullptr;
    ComPtr<ID3D11Device5> d3dDev5;
    ComPtr<ID3D11DeviceContext4> d3dCtx4;
    PcUpscalerD3D11* normalizer = nullptr;

    ComPtr<ID3D11Fence> d3dFence;
    HANDLE fenceNtHandle = nullptr;
    uint64_t fenceValue = 0;

    VkCtx vk;
    VassShared shared;
    VkSemaphore timelineSem = VK_NULL_HANDLE;
    VkCommandBuffer cbs[IN_FLIGHT] = {};
    VkQueryPool qp = VK_NULL_HANDLE;
    uint64_t slotSignalVal[IN_FLIGHT] = {};
    uint32_t slotCursor = 0;

    // Resolution-dependent interop resources
    uint32_t curInW = 0, curInH = 0, curDstW = 0, curDstH = 0;
    ComPtr<ID3D11Texture2D> d3dInTex[2][2];
    ComPtr<ID3D11UnorderedAccessView> d3dInUav[2][2];
    HANDLE inNtHandles[2][2] = {};
    VkImg vkInImg[2][2];

    ComPtr<ID3D11Texture2D> d3dOutTex[2];
    HANDLE outNtHandles[2] = {};
    VkImg vkOutImg[2];

    std::vector<VassEyeEngine> eyes;
    int ringParity = 0;
    bool havePrevPose = false;
    vr::HmdMatrix34_t prevPose = {};
    bool initialized = false;
    bool usingMatrix = false;
    float lastGpuMs = 0.0f;

    void releaseResolutionResources() {
        if (vk.dev) {
            vk.fn.DeviceWaitIdle(vk.dev);
        }
        for (auto& e : eyes) e.destroy();
        eyes.clear();

        for (int e = 0; e < 2; e++) {
            for (int p = 0; p < 2; p++) {
                vkInImg[e][p].destroy(vk.fn, vk.dev);
                if (inNtHandles[e][p]) {
                    CloseHandle(inNtHandles[e][p]);
                    inNtHandles[e][p] = nullptr;
                }
                d3dInUav[e][p].Reset();
                d3dInTex[e][p].Reset();
            }
            vkOutImg[e].destroy(vk.fn, vk.dev);
            if (outNtHandles[e]) {
                CloseHandle(outNtHandles[e]);
                outNtHandles[e] = nullptr;
            }
            d3dOutTex[e].Reset();
        }
        curInW = curInH = curDstW = curDstH = 0;
        havePrevPose = false;
    }

    bool ensureResolution(uint32_t inW, uint32_t inH, uint32_t dstW, uint32_t dstH) {
        if (curInW == inW && curInH == inH && curDstW == dstW && curDstH == dstH
            && eyes.size() == 2) {
            return true;
        }
        releaseResolutionResources();

        try {
            auto makeSharedTex = [&](uint32_t w, uint32_t h, ComPtr<ID3D11Texture2D>& tex,
                                     ComPtr<ID3D11UnorderedAccessView>* uavOut, HANDLE& ntOut,
                                     VkImg& vkImgOut) {
                D3D11_TEXTURE2D_DESC desc = {};
                desc.Width = w;
                desc.Height = h;
                desc.MipLevels = 1;
                desc.ArraySize = 1;
                desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
                desc.SampleDesc.Count = 1;
                desc.Usage = D3D11_USAGE_DEFAULT;
                desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
                desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED;

                HRESULT hr = d3dDev->CreateTexture2D(&desc, nullptr, &tex);
                if (FAILED(hr)) {
                    throw std::runtime_error("CreateTexture2D(shared) failed");
                }
                if (uavOut) {
                    hr = d3dDev->CreateUnorderedAccessView(tex.Get(), nullptr, uavOut->GetAddressOf());
                    if (FAILED(hr)) throw std::runtime_error("CreateUnorderedAccessView failed");
                }
                ComPtr<IDXGIResource1> res1;
                hr = tex.As(&res1);
                if (FAILED(hr)) throw std::runtime_error("QueryInterface(IDXGIResource1) failed");
                hr = res1->CreateSharedHandle(
                    nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &ntOut
                );
                if (FAILED(hr) || !ntOut) {
                    throw std::runtime_error("CreateSharedHandle(texture) failed");
                }
                vkImgOut = vk.importD3D11Texture(ntOut, w, h, VK_FORMAT_R8G8B8A8_UNORM);
            };

            eyes.resize(2);
            for (int e = 0; e < 2; e++) {
                for (int p = 0; p < 2; p++) {
                    makeSharedTex(
                        inW, inH, d3dInTex[e][p], &d3dInUav[e][p], inNtHandles[e][p], vkInImg[e][p]
                    );
                }
                makeSharedTex(dstW, dstH, d3dOutTex[e], nullptr, outNtHandles[e], vkOutImg[e]);
                eyes[e].init(&shared, inW, inH, dstW, dstH);
                eyes[e].bindDirectIo(vkInImg[e][0].view, vkInImg[e][1].view, vkOutImg[e].view);
            }

            // Initialize imported images into GENERAL layout once before first frame
            VkCommandBuffer cb = vk.beginOneShot();
            for (int e = 0; e < 2; e++) {
                for (int p = 0; p < 2; p++) {
                    vk.imageBarrier(
                        cb,
                        vkInImg[e][p].img,
                        VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_GENERAL,
                        VK_QUEUE_FAMILY_IGNORED,
                        VK_QUEUE_FAMILY_IGNORED,
                        0,
                        VK_ACCESS_SHADER_READ_BIT,
                        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                    );
                }
                vk.imageBarrier(
                    cb,
                    vkOutImg[e].img,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED,
                    VK_QUEUE_FAMILY_IGNORED,
                    0,
                    VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                );
            }
            vk.submitOneShot(cb);

            curInW = inW;
            curInH = inH;
            curDstW = dstW;
            curDstH = dstH;
            ringParity = 0;
            havePrevPose = false;
            Info(
                "[PcUpscalerVassVk] Configured interop %ux%u -> %ux%u (%s)",
                inW,
                inH,
                dstW,
                dstH,
                usingMatrix ? "matrix" : "compat"
            );
            return true;
        } catch (const std::exception& ex) {
            Error("[PcUpscalerVassVk] ensureResolution failed: %s", ex.what());
            releaseResolutionResources();
            return false;
        }
    }

    void pollTimestamps() {
        if (!qp || !timelineSem) return;
        uint64_t completed = 0;
        if (vk.fn.GetSemaphoreCounterValue(vk.dev, timelineSem, &completed) != VK_SUCCESS) {
            return;
        }
        for (uint32_t i = 0; i < IN_FLIGHT; i++) {
            if (slotSignalVal[i] != 0 && completed >= slotSignalVal[i]) {
                uint64_t ts[2] = {};
                if (vk.fn.GetQueryPoolResults(
                        vk.dev,
                        qp,
                        i * 2,
                        2,
                        sizeof(ts),
                        ts,
                        sizeof(uint64_t),
                        VK_QUERY_RESULT_64_BIT
                    )
                    == VK_SUCCESS) {
                    if (ts[1] >= ts[0]) {
                        lastGpuMs
                            = (float)((double)(ts[1] - ts[0]) * (double)vk.tsPeriod * 1e-6);
                    }
                }
                slotSignalVal[i] = 0;
            }
        }
    }
};

PcUpscalerVassVk::PcUpscalerVassVk() = default;
PcUpscalerVassVk::~PcUpscalerVassVk() { Shutdown(); }

bool PcUpscalerVassVk::Initialize(
    ID3D11Device* device,
    ID3D11DeviceContext* context,
    PcUpscalerD3D11* normalizer,
    const std::string& assetsDir,
    ComputePath pathMode
) {
    Shutdown();
    if (!device || !context || !normalizer || assetsDir.empty()) {
        return false;
    }

    const std::string modelPath = assetsDir + "\\model.kvk";
    const std::string spvDir = assetsDir + "\\kern_vk_spv";
    if (!FileExists(modelPath)) {
        Warn(
            "[PcUpscalerVassVk] VASS 1.3 model not found at %s (download it in Dashboard -> Settings -> Video)",
            modelPath.c_str()
        );
        return false;
    }

    auto impl = std::make_unique<Impl>();
    impl->d3dDev = device;
    impl->d3dCtx = context;
    impl->normalizer = normalizer;

    try {
        if (FAILED(device->QueryInterface(IID_PPV_ARGS(&impl->d3dDev5)))
            || FAILED(context->QueryInterface(IID_PPV_ARGS(&impl->d3dCtx4)))) {
            throw std::runtime_error("ID3D11Device5 / ID3D11DeviceContext4 unavailable");
        }

        // Query D3D11 adapter LUID
        ComPtr<IDXGIDevice> dxgiDev;
        ComPtr<IDXGIAdapter> adapter;
        DXGI_ADAPTER_DESC desc = {};
        if (FAILED(device->QueryInterface(IID_PPV_ARGS(&dxgiDev)))
            || FAILED(dxgiDev->GetAdapter(&adapter)) || FAILED(adapter->GetDesc(&desc))) {
            throw std::runtime_error("failed to query D3D11 adapter LUID");
        }

        const bool wantCoopMat = (pathMode != ComputePath::Compatibility);
        impl->vk.init(desc.AdapterLuid, wantCoopMat);

        int chosenBotMode = 3; // Compatibility FP16
        if (impl->vk.useCoopMat) {
            if (pathMode == ComputePath::Matrix) {
                chosenBotMode = 1;
            } else {
                double compatMs = 0.0, matrixMs = 0.0;
                if (VerifyMatrixPath(impl->vk, modelPath, spvDir, compatMs, matrixMs)) {
                    chosenBotMode = 1;
                } else {
                    Warn("[PcUpscalerVassVk] Matrix self-check did not pass; falling back to Compatibility (FP16)");
                    chosenBotMode = 3;
                }
            }
        }
        impl->usingMatrix = (chosenBotMode == 1);

        impl->shared.init(&impl->vk, modelPath, spvDir, chosenBotMode, true, true);

        // Shared D3D11 fence <-> Vulkan timeline semaphore
        if (FAILED(impl->d3dDev5->CreateFence(0, D3D11_FENCE_FLAG_SHARED, IID_PPV_ARGS(&impl->d3dFence)))) {
            throw std::runtime_error("ID3D11Device5::CreateFence failed");
        }
        if (FAILED(impl->d3dFence->CreateSharedHandle(
                nullptr, GENERIC_ALL, nullptr, &impl->fenceNtHandle
            ))) {
            throw std::runtime_error("ID3D11Fence::CreateSharedHandle failed");
        }

        VkSemaphoreTypeCreateInfo stci{ VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
        stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        stci.initialValue = 0;
        VkSemaphoreCreateInfo sci{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        sci.pNext = &stci;
        VK_CHK(impl->vk.fn.CreateSemaphore(impl->vk.dev, &sci, nullptr, &impl->timelineSem));

        VkImportSemaphoreWin32HandleInfoKHR ishi{
            VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR
        };
        ishi.semaphore = impl->timelineSem;
        ishi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        ishi.handle = impl->fenceNtHandle;
        VK_CHK(impl->vk.fn.ImportSemaphoreWin32HandleKHR(impl->vk.dev, &ishi));

        VkCommandBufferAllocateInfo cai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cai.commandPool = impl->vk.pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = Impl::IN_FLIGHT;
        VK_CHK(impl->vk.fn.AllocateCommandBuffers(impl->vk.dev, &cai, impl->cbs));

        VkQueryPoolCreateInfo qpi{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpi.queryCount = Impl::IN_FLIGHT * 2;
        VK_CHK(impl->vk.fn.CreateQueryPool(impl->vk.dev, &qpi, nullptr, &impl->qp));

        impl->initialized = true;
        Info(
            "[PcUpscalerVassVk] Initialized VASS 1.3 on %s (path=%s, mfsrK=%d, f4=%d)",
            impl->vk.deviceName.c_str(),
            impl->usingMatrix ? "Matrix (CoopMat)" : "Compatibility (FP16)",
            impl->shared.m.mfsrK,
            impl->shared.m.f4
        );
        m_impl = std::move(impl);
        return true;
    } catch (const std::exception& ex) {
        Error("[PcUpscalerVassVk] Initialization failed: %s", ex.what());
        if (impl->qp && impl->vk.dev) impl->vk.fn.DestroyQueryPool(impl->vk.dev, impl->qp, nullptr);
        if (impl->timelineSem && impl->vk.dev)
            impl->vk.fn.DestroySemaphore(impl->vk.dev, impl->timelineSem, nullptr);
        if (impl->fenceNtHandle) CloseHandle(impl->fenceNtHandle);
        impl->shared.destroy();
        impl->vk.destroy();
        return false;
    }
}

void PcUpscalerVassVk::Shutdown() {
    if (!m_impl) return;
    auto& d = *m_impl;
    d.releaseResolutionResources();
    if (d.vk.dev) {
        d.vk.fn.DeviceWaitIdle(d.vk.dev);
        if (d.qp) d.vk.fn.DestroyQueryPool(d.vk.dev, d.qp, nullptr);
        if (d.timelineSem) d.vk.fn.DestroySemaphore(d.vk.dev, d.timelineSem, nullptr);
        d.shared.destroy();
    }
    if (d.fenceNtHandle) {
        CloseHandle(d.fenceNtHandle);
        d.fenceNtHandle = nullptr;
    }
    d.d3dFence.Reset();
    d.d3dCtx4.Reset();
    d.d3dDev5.Reset();
    d.vk.destroy();
    m_impl.reset();
}

bool PcUpscalerVassVk::IsInitialized() const { return m_impl && m_impl->initialized; }
bool PcUpscalerVassVk::UsingMatrixPath() const { return m_impl && m_impl->usingMatrix; }
float PcUpscalerVassVk::LastGpuMs() const { return m_impl ? m_impl->lastGpuMs : 0.0f; }

bool PcUpscalerVassVk::Process(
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
) {
    if (!m_impl || !m_impl->initialized || !srcTex[0] || !srcTex[1]) {
        return false;
    }
    auto& d = *m_impl;
    if (!d.ensureResolution(inW, inH, dstW, dstH)) {
        return false;
    }

    d.pollTimestamps();

    const int parity = d.ringParity;
    for (int e = 0; e < 2; e++) {
        if (!d.normalizer->NormalizeToUav(
                srcTex[e], srcBounds[e], d.d3dInUav[e][parity].Get(), inW, inH
            )) {
            return false;
        }
    }

    // Signal D3D11 -> Vulkan
    const uint64_t waitVal = ++d.fenceValue;
    const uint64_t sigVal = ++d.fenceValue;
    if (FAILED(d.d3dCtx4->Signal(d.d3dFence.Get(), waitVal))) {
        return false;
    }

    // Compute per-eye homography from previous frame pose -> current frame pose
    float mOut[2][9];
    const bool doReset = resetHistory || !d.havePrevPose;
    if (doReset) {
        const float id[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
        memcpy(mOut[0], id, sizeof(id));
        memcpy(mOut[1], id, sizeof(id));
    } else {
        float deltaRot[9];
        ComputeDeltaRot(d.prevPose, curPose, deltaRot);
        for (int e = 0; e < 2; e++) {
            ComputeSrHomography(deltaRot, viewProj[e], dstW, dstH, mOut[e]);
        }
    }
    d.prevPose = curPose;
    d.havePrevPose = true;

    try {
        const uint32_t slot = d.slotCursor;
        if (d.slotSignalVal[slot] != 0) {
            // Ensure this command buffer slot has completed on the GPU before resetting it.
            VkSemaphoreWaitInfo wi{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
            wi.semaphoreCount = 1;
            wi.pSemaphores = &d.timelineSem;
            wi.pValues = &d.slotSignalVal[slot];
            VkResult wr = d.vk.fn.WaitSemaphores(d.vk.dev, &wi, 100'000'000ULL);
            if (wr != VK_SUCCESS) {
                Warn("[PcUpscalerVassVk] WaitSemaphores on slot %u returned %d", slot, (int)wr);
                return false;
            }
            d.pollTimestamps();
        }
        VkCommandBuffer cb = d.cbs[slot];
        VK_CHK(d.vk.fn.ResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHK(d.vk.fn.BeginCommandBuffer(cb, &bi));

        d.vk.fn.CmdResetQueryPool(cb, d.qp, slot * 2, 2);

        const uint32_t qf = d.vk.qfam;
        for (int e = 0; e < 2; e++) {
            d.eyes[e].ringCur = parity;
            d.eyes[e].rcasBoost = std::clamp(sharpness, 0.0f, 1.0f);
            d.eyes[e].setMotion(mOut[e], doReset);

            d.vk.imageBarrier(
                cb,
                d.vkInImg[e][parity].img,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_QUEUE_FAMILY_EXTERNAL,
                qf,
                0,
                VK_ACCESS_SHADER_READ_BIT,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
            );
            d.vk.imageBarrier(
                cb,
                d.vkOutImg[e].img,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_QUEUE_FAMILY_EXTERNAL,
                qf,
                0,
                VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
            );
        }

        d.vk.fn.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, d.qp, slot * 2);
        RecordEyes(cb, d.eyes);
        d.vk.fn.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d.qp, slot * 2 + 1);

        for (int e = 0; e < 2; e++) {
            d.vk.imageBarrier(
                cb,
                d.vkInImg[e][parity].img,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_GENERAL,
                qf,
                VK_QUEUE_FAMILY_EXTERNAL,
                VK_ACCESS_SHADER_READ_BIT,
                0,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
            );
            d.vk.imageBarrier(
                cb,
                d.vkOutImg[e].img,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_GENERAL,
                qf,
                VK_QUEUE_FAMILY_EXTERNAL,
                VK_ACCESS_SHADER_WRITE_BIT,
                0,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
            );
        }

        VK_CHK(d.vk.fn.EndCommandBuffer(cb));

        VkTimelineSemaphoreSubmitInfo tsi{ VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO };
        tsi.waitSemaphoreValueCount = 1;
        tsi.pWaitSemaphoreValues = &waitVal;
        tsi.signalSemaphoreValueCount = 1;
        tsi.pSignalSemaphoreValues = &sigVal;

        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.pNext = &tsi;
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &d.timelineSem;
        si.pWaitDstStageMask = &waitStage;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &d.timelineSem;
        VK_CHK(d.vk.fn.QueueSubmit(d.vk.queue, 1, &si, VK_NULL_HANDLE));

        // Wait Vulkan -> D3D11 on the GPU (non-blocking for CPU)
        if (FAILED(d.d3dCtx4->Wait(d.d3dFence.Get(), sigVal))) {
            return false;
        }

        for (int e = 0; e < 2; e++) {
            d.eyes[e].advance();
            outTex[e] = d.d3dOutTex[e].Get();
        }
        d.slotSignalVal[slot] = sigVal;
        d.slotCursor = (slot + 1) % Impl::IN_FLIGHT;
        d.ringParity ^= 1;
        return true;
    } catch (const std::exception& ex) {
        Error("[PcUpscalerVassVk] Process failed: %s", ex.what());
        return false;
    }
}
