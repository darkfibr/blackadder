// tests/test_dory2_moe_batch.cpp — Deterministic ASan+UBSan + Live Vulkan 1.2 GPU Parity Tests
// for BLACKADDER v2.8 All-GPU Batched MoE Routing, Grouping, Indirect Schedule & Grouped S4/S8 GEMM:
//   - shaders/dory2_moe_route.comp
//   - shaders/dory2_moe_gemm_s4.comp
//   - shaders/dory2_moe_gemm_s8.comp
// Validates:
//   1. Exact Router GEMM + Top-K selection (sigmoid/softmax, +/- bias, ties, extreme logits, eps floor, NE=256/TK=16)
//   2. Exact histogram, exclusive prefix sum, BN=16 tile descriptors, VkDispatchIndirectCommand args,
//      and hit_to_tok / tok_hit_idx bijection with zero OOB canary overwrites
//   3. Full 6-wave single-command-buffer indirect S4 & S8 MoE forward parity vs dequantized FP64 CPU reference
//      (covering nb=1..4, K=512/K=256 half-warp, nb=5..8, nb=9..16, multi-tile skewed experts, B=1..64, +/- shared)
//   4. Back-to-back 4-layer reuse inside one command buffer (zero stale metadata / WAR hazards)
#include "embedded_spv.hpp"
#include "vk_dense_engine.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static int g_checks = 0;

static void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    check(a.size() == b.size(), "max_abs_diff size match");
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        check(std::isfinite(a[i]) && std::isfinite(b[i]), "finite values in max_abs_diff");
        mx = std::max(mx, std::fabs((double)a[i] - (double)b[i]));
    }
    return mx;
}

static double max_rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
    check(a.size() == b.size(), "max_rel_diff size match");
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        check(std::isfinite(a[i]) && std::isfinite(b[i]), "finite values in max_rel_diff");
        double denom = 1.0 + std::max(std::fabs((double)a[i]), std::fabs((double)b[i]));
        mx = std::max(mx, std::fabs((double)a[i] - (double)b[i]) / denom);
    }
    return mx;
}

// Exact ABI match with src/engine/dory2_engine.inc
struct Dory2MoeRoutePC {
    uint32_t mode;
    uint32_t B;
    uint32_t H;
    uint32_t MI;
    uint32_t NE;
    uint32_t TK;
    uint32_t router_off;
    uint32_t bias_off;
    uint32_t flags;
    float    routed_scale;
    float    norm_eps;
    uint32_t off_route_exp;
    uint32_t off_route_wt;
    uint32_t off_route_rank;
    uint32_t off_hit_to_tok;
    uint32_t off_tok_hit_idx;
    uint32_t off_tile_desc;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(Dory2MoeRoutePC) == 80, "Dory2MoeRoutePC must be 80 bytes");

struct Dory2MoeGemmPC {
    uint32_t exp_base_u4;
    uint32_t exp_base_s32;
    uint32_t exp_one_u4;
    uint32_t exp_one_s32;
    uint32_t M;
    uint32_t K;
    uint32_t off_tile_desc;
    uint32_t off_hit_to_tok;
    uint32_t flags;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(Dory2MoeGemmPC) == 48, "Dory2MoeGemmPC must be 48 bytes");

struct MetaLayout {
    uint32_t cap_hits;
    uint32_t off_route_exp;
    uint32_t off_route_wt;
    uint32_t off_route_rank;
    uint32_t off_hit_to_tok;
    uint32_t off_tok_hit_idx;
    uint32_t off_tile_desc;
    uint32_t total_u32;

    static MetaLayout make(uint32_t Bmax, uint32_t TK) {
        uint32_t cap = std::max<uint32_t>(4u, ((Bmax * TK) + 3u) & ~3u);
        MetaLayout ml{};
        ml.cap_hits        = cap;
        ml.off_route_exp   = 512u;
        ml.off_route_wt    = 512u + cap;
        ml.off_route_rank  = 512u + 2u * cap;
        ml.off_hit_to_tok  = 512u + 3u * cap;
        ml.off_tok_hit_idx = 512u + 4u * cap;
        ml.off_tile_desc   = 512u + 5u * cap;
        ml.total_u32       = 512u + 9u * cap;
        return ml;
    }
};

// ============================================================================
// Minimal Vulkan 1.2 Compute Harness with Wave32 Subgroup Size Control
// ============================================================================
struct VkCtx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    std::string gpu_name;
    uint32_t default_sg = 32;
    bool can_force_wave32 = false;
    bool has_full_sg = false;

    struct Buf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        void* mapped = nullptr;
    };

    struct Pipe {
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkDescriptorPool dpool = VK_NULL_HANDLE;
        VkDescriptorSet ds = VK_NULL_HANDLE;
    };

    bool init() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) return false;

        uint32_t nd = 0;
        vkEnumeratePhysicalDevices(instance, &nd, nullptr);
        if (!nd) return false;
        std::vector<VkPhysicalDevice> devs(nd);
        vkEnumeratePhysicalDevices(instance, &nd, devs.data());
        for (auto pd : devs) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(pd, &props);
            uint32_t nq = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
            std::vector<VkQueueFamilyProperties> qps(nq);
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qps.data());
            for (uint32_t i = 0; i < nq; ++i) {
                if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    if (phys == VK_NULL_HANDLE || props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                        phys = pd;
                        qfam = i;
                        gpu_name = props.deviceName;
                    }
                    break;
                }
            }
        }
        if (phys == VK_NULL_HANDLE) return false;
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

        uint32_t ec = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ec, nullptr);
        std::vector<VkExtensionProperties> exts(ec);
        if (ec) vkEnumerateDeviceExtensionProperties(phys, nullptr, &ec, exts.data());
        bool has_ssc_ext = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0) {
                has_ssc_ext = true;
                break;
            }
        }

        VkPhysicalDeviceSubgroupProperties sg_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceSubgroupSizeControlPropertiesEXT ssc_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &sg_props;
        if (has_ssc_ext) sg_props.pNext = &ssc_props;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        default_sg = sg_props.subgroupSize;

        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT ssc_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        if (has_ssc_ext) f2.pNext = &ssc_feat;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        if (has_ssc_ext && ssc_feat.subgroupSizeControl == VK_TRUE &&
            ssc_props.minSubgroupSize <= 32u && ssc_props.maxSubgroupSize >= 32u &&
            (ssc_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0) {
            can_force_wave32 = true;
            has_full_sg = (ssc_feat.computeFullSubgroups == VK_TRUE);
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        std::vector<const char*> enable_exts;
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT ssc_en{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
        if (can_force_wave32) {
            enable_exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
            ssc_en.subgroupSizeControl = VK_TRUE;
            ssc_en.computeFullSubgroups = has_full_sg ? VK_TRUE : VK_FALSE;
        }
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = can_force_wave32 ? (void*)&ssc_en : nullptr;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = (uint32_t)enable_exts.size();
        dci.ppEnabledExtensionNames = enable_exts.empty() ? nullptr : enable_exts.data();
        if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) return false;
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qfam;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        return vkCreateCommandPool(dev, &cpci, nullptr, &pool) == VK_SUCCESS;
    }

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & req) == req))
                return i;
        std::fprintf(stderr, "No suitable Vulkan memory type\n");
        std::exit(1);
    }

    Buf make_buf(VkDeviceSize sz, VkBufferUsageFlags extra = 0) {
        Buf b{};
        b.size = std::max<VkDeviceSize>(sz, 16);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = b.size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | extra;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(dev, &bci, nullptr, &b.buf) == VK_SUCCESS, "vkCreateBuffer");
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkAllocateMemory(dev, &mai, nullptr, &b.mem) == VK_SUCCESS, "vkAllocateMemory");
        check(vkBindBufferMemory(dev, b.buf, b.mem, 0) == VK_SUCCESS, "vkBindBufferMemory");
        check(vkMapMemory(dev, b.mem, 0, b.size, 0, &b.mapped) == VK_SUCCESS, "vkMapMemory");
        std::memset(b.mapped, 0, (size_t)b.size);
        return b;
    }

    void free_buf(Buf& b) {
        if (b.mapped) vkUnmapMemory(dev, b.mem);
        if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
        if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
        b = {};
    }

    Pipe make_pipe(const unsigned char* spv, size_t spv_len, uint32_t n_bind, uint32_t pc_bytes, bool require_wave32) {
        Pipe p{};
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv_len;
        smci.pCode = reinterpret_cast<const uint32_t*>(spv);
        VkShaderModule sm = VK_NULL_HANDLE;
        check(vkCreateShaderModule(dev, &smci, nullptr, &sm) == VK_SUCCESS, "vkCreateShaderModule");

        std::vector<VkDescriptorSetLayoutBinding> binds(n_bind);
        for (uint32_t i = 0; i < n_bind; ++i) {
            binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = n_bind;
        dslci.pBindings = binds.data();
        check(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &p.dsl) == VK_SUCCESS, "dsl");

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &p.dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(dev, &plci, nullptr, &p.pl) == VK_SUCCESS, "pl");

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT req_sg{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT, nullptr, 32u
        };
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        if (require_wave32) {
            if (can_force_wave32) {
                cpci.stage.pNext = &req_sg;
                if (has_full_sg) cpci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
            } else {
                check(default_sg == 32u, "Wave32 required");
            }
        }
        cpci.layout = p.pl;
        check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe) == VK_SUCCESS, "pipe");
        vkDestroyShaderModule(dev, sm, nullptr);

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n_bind};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &ps;
        check(vkCreateDescriptorPool(dev, &dpci, nullptr, &p.dpool) == VK_SUCCESS, "dpool");

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = p.dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &p.dsl;
        check(vkAllocateDescriptorSets(dev, &dsai, &p.ds) == VK_SUCCESS, "ds");
        return p;
    }

    void bind_bufs(Pipe& p, const std::vector<Buf*>& bufs) {
        std::vector<VkDescriptorBufferInfo> infos(bufs.size());
        std::vector<VkWriteDescriptorSet> writes(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            infos[i] = {bufs[i]->buf, 0, bufs[i]->size};
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, p.ds, (uint32_t)i, 0, 1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr};
        }
        vkUpdateDescriptorSets(dev, (uint32_t)writes.size(), writes.data(), 0, nullptr);
    }

    void free_pipe(Pipe& p) {
        if (p.dpool) vkDestroyDescriptorPool(dev, p.dpool, nullptr);
        if (p.pipe) vkDestroyPipeline(dev, p.pipe, nullptr);
        if (p.pl) vkDestroyPipelineLayout(dev, p.pl, nullptr);
        if (p.dsl) vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr);
        p = {};
    }

    template <typename Fn>
    void run_cmd(Fn&& record_fn) {
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        check(vkAllocateCommandBuffers(dev, &cbai, &cb) == VK_SUCCESS, "alloc cb");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS, "begin cb");
        record_fn(cb);
        check(vkEndCommandBuffer(cb) == VK_SUCCESS, "end cb");

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence = VK_NULL_HANDLE;
        check(vkCreateFence(dev, &fci, nullptr, &fence) == VK_SUCCESS, "fence");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        check(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS, "submit");
        check(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS, "wait fence");
        vkDestroyFence(dev, fence, nullptr);
        vkFreeCommandBuffers(dev, pool, 1, &cb);
    }

    static void cmd_barrier(VkCommandBuffer cb) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    static void cmd_indirect_barrier(VkCommandBuffer cb) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    static void cmd_dispatch(VkCommandBuffer cb, const Pipe& p, const void* pc, uint32_t sz, uint32_t gx, uint32_t gy = 1u) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &p.ds, 0, nullptr);
        vkCmdPushConstants(cb, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sz, pc);
        vkCmdDispatch(cb, gx, gy, 1u);
    }

    static void cmd_dispatch_indirect(VkCommandBuffer cb, const Pipe& p, const void* pc, uint32_t sz, const Buf& ind, VkDeviceSize off) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &p.ds, 0, nullptr);
        vkCmdPushConstants(cb, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sz, pc);
        vkCmdDispatchIndirect(cb, ind.buf, off);
    }

    ~VkCtx() {
        if (pool) vkDestroyCommandPool(dev, pool, nullptr);
        if (dev) vkDestroyDevice(dev, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

template <typename T>
static void upload(VkCtx::Buf& b, const std::vector<T>& v) {
    check(v.size() * sizeof(T) <= b.size, "upload bounds");
    if (!v.empty()) std::memcpy(b.mapped, v.data(), v.size() * sizeof(T));
}

template <typename T>
static std::vector<T> download(const VkCtx::Buf& b, size_t n) {
    check(n * sizeof(T) <= b.size, "download bounds");
    std::vector<T> v(n);
    if (n) std::memcpy(v.data(), b.mapped, n * sizeof(T));
    return v;
}

// ============================================================================
// Exact FP64 Reference Router + Quantized S4/S8 Dequant Reference
// ============================================================================
struct RefRouteResult {
    std::vector<float> rlog;
    std::vector<uint32_t> top_exp;
    std::vector<float> top_wt;
    std::vector<uint32_t> exp_count;
    std::vector<uint32_t> exp_off;
    uint32_t total_tiles = 0;
};

static RefRouteResult ref_route_cpu(
    uint32_t B, uint32_t H, uint32_t NE, uint32_t TK,
    const std::vector<float>& x_in,
    const std::vector<float>& misc, uint32_t router_off, uint32_t bias_off,
    bool use_sigmoid, bool norm_topk, float routed_scale, float norm_eps)
{
    RefRouteResult out{};
    out.rlog.assign((size_t)B * NE, 0.0f);
    out.top_exp.assign((size_t)B * TK, 0u);
    out.top_wt.assign((size_t)B * TK, 0.0f);
    out.exp_count.assign(NE, 0u);
    out.exp_off.assign(NE, 0u);
    const double eps = (norm_eps > 0.0f) ? (double)norm_eps : 1e-12;

    for (uint32_t b = 0; b < B; ++b) {
        std::vector<double> logits(NE, 0.0), raw(NE, 0.0);
        std::vector<std::pair<double, uint32_t>> sel(NE);
        for (uint32_t e = 0; e < NE; ++e) {
            double acc = 0.0;
            for (uint32_t j = 0; j < H; ++j)
                acc += (double)misc[router_off + (size_t)e * H + j] * (double)x_in[(size_t)b * H + j];
            logits[e] = acc;
            out.rlog[(size_t)b * NE + e] = (float)acc;
        }
        if (use_sigmoid) {
            for (uint32_t e = 0; e < NE; ++e) {
                double s = (logits[e] < -88.0) ? 0.0 : ((logits[e] > 88.0) ? 1.0 : (1.0 / (1.0 + std::exp(-logits[e]))));
                raw[e] = s;
                double sv = (bias_off != 0xFFFFFFFFu) ? (s + (double)misc[bias_off + e]) : s;
                sel[e] = {sv, e};
            }
        } else {
            double mx = logits[0];
            for (uint32_t e = 1; e < NE; ++e) mx = std::max(mx, logits[e]);
            double esum = 0.0;
            for (uint32_t e = 0; e < NE; ++e) {
                raw[e] = std::exp(logits[e] - mx);
                esum += raw[e];
            }
            double inv = 1.0 / std::max(esum, 1e-30);
            for (uint32_t e = 0; e < NE; ++e) {
                raw[e] *= inv;
                double sv = (bias_off != 0xFFFFFFFFu) ? (raw[e] + (double)misc[bias_off + e]) : raw[e];
                sel[e] = {sv, e};
            }
        }
        std::partial_sort(sel.begin(), sel.begin() + TK, sel.end(),
                          [](const auto& a, const auto& c) {
                              return (a.first != c.first) ? (a.first > c.first) : (a.second < c.second);
                          });
        double top_sum = 0.0;
        for (uint32_t k = 0; k < TK; ++k) top_sum += raw[sel[k].second];
        double denom = std::max(top_sum, eps);
        for (uint32_t k = 0; k < TK; ++k) {
            uint32_t e = sel[k].second;
            double wt = (norm_topk ? (raw[e] / denom) : raw[e]) * (double)routed_scale;
            out.top_exp[(size_t)b * TK + k] = e;
            out.top_wt[(size_t)b * TK + k]  = (float)wt;
            out.exp_count[e]++;
        }
    }
    uint32_t run = 0;
    for (uint32_t e = 0; e < NE; ++e) {
        out.exp_off[e] = run;
        run += out.exp_count[e];
        out.total_tiles += (out.exp_count[e] + 15u) >> 4u;
    }
    return out;
}

static void dequant_s4_mat(const uint8_t* q_bytes, const uint8_t* s_bytes, int M, int K, std::vector<float>& out) {
    out.assign((size_t)M * (size_t)K, 0.0f);
    const size_t s_str = orochi::s4_row_s16_stride(K);
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(q_bytes);
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(s_bytes);
    static constexpr int SH[8] = {0, 16, 4, 20, 8, 24, 12, 28};
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < (K >> 7); ++g) {
            float sc = orochi::fp16_to_f32(s16[(size_t)m * s_str + (size_t)g]);
            const uint32_t* qblk = q32 + (size_t)m * (size_t)(K >> 3) + (size_t)g * 16u;
            for (int sg = 0; sg < 4; ++sg) {
                for (int u = 0; u < 4; ++u) {
                    uint32_t w = qblk[sg * 4 + u];
                    for (int k = 0; k < 8; ++k) {
                        int q = (int)((w >> SH[k]) & 0xFu) - 8;
                        out[(size_t)m * K + (size_t)g * 128 + (size_t)sg * 32 + (size_t)u * 8 + (size_t)k] = (float)q * sc;
                    }
                }
            }
        }
    }
}

static void dequant_s8_mat(const uint8_t* q_bytes, const uint8_t* s_bytes, int M, int K, std::vector<float>& out) {
    out.assign((size_t)M * (size_t)K, 0.0f);
    const size_t s_str = orochi::s8_row_s16_stride(K);
    const int8_t* q8 = reinterpret_cast<const int8_t*>(q_bytes);
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(s_bytes);
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < (K >> 5); ++g) {
            float sc = orochi::fp16_to_f32(s16[(size_t)m * s_str + (size_t)g]);
            for (int k = 0; k < 32; ++k) {
                out[(size_t)m * K + (size_t)g * 32 + (size_t)k] = (float)q8[(size_t)m * K + (size_t)g * 32 + (size_t)k] * sc;
            }
        }
    }
}

// ============================================================================
// Test 1: Router GEMM + Top-K + Prefix Sum + Tile Schedule + Permutations + Canaries
// ============================================================================
static void run_route_case(VkCtx& vk, VkCtx::Pipe& p_route, const char* label,
                           uint32_t B, uint32_t H, uint32_t MI, uint32_t NE, uint32_t TK,
                           bool use_sigmoid, bool has_bias, bool norm_topk,
                           float routed_scale, float norm_eps,
                           int special_mode /*0=rand, 1=ties, 2=extreme, 3=skew_hot*/,
                           uint32_t seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    const uint32_t router_off = 13u; // intentionally non-multiple-of-4 offset!
    const uint32_t bias_off   = has_bias ? (router_off + NE * H + 7u) : 0xFFFFFFFFu;
    const uint32_t misc_len   = (has_bias ? (bias_off + NE) : (router_off + NE * H)) + 16u;

    std::vector<float> misc(misc_len, 0.0f);
    std::vector<float> x_in((size_t)B * H, 0.0f);
    for (auto& v : x_in) v = u(rng) * 0.7f;
    for (uint32_t i = 0; i < NE * H; ++i) misc[router_off + i] = u(rng) * 0.25f;
    if (has_bias) {
        for (uint32_t e = 0; e < NE; ++e) misc[bias_off + e] = u(rng) * 0.35f;
    }

    if (special_mode == 1) {
        // Exact ties: identical router weights for all experts & zero bias -> must select 0, 1, ..., TK-1!
        for (uint32_t e = 1; e < NE; ++e) {
            std::memcpy(misc.data() + router_off + (size_t)e * H,
                        misc.data() + router_off, (size_t)H * sizeof(float));
        }
        if (has_bias) std::fill(misc.begin() + bias_off, misc.begin() + bias_off + NE, 0.25f);
    } else if (special_mode == 2) {
        // Extreme logits: huge negative on all experts -> tests safe_sigmoid & norm_eps floor!
        std::fill(x_in.begin(), x_in.end(), 1.0f);
        for (uint32_t e = 0; e < NE; ++e) {
            float val = (e % 3 == 0) ? -1.5f : -2.5f; // dot with H=128 -> -192 / -320
            for (uint32_t j = 0; j < H; ++j) misc[router_off + (size_t)e * H + j] = val;
        }
    } else if (special_mode == 3) {
        // Heavy skew: force expert 5 to dominate for every single token -> tests multi-tile BN=16 splitting!
        std::fill(x_in.begin(), x_in.end(), 0.5f);
        for (uint32_t e = 0; e < NE; ++e) {
            float base = (e == 5u) ? 0.5f : -0.1f;
            for (uint32_t j = 0; j < H; ++j) misc[router_off + (size_t)e * H + j] = base + 0.01f * u(rng);
        }
    }

    RefRouteResult ref = ref_route_cpu(B, H, NE, TK, x_in, misc, router_off, bias_off,
                                       use_sigmoid, norm_topk, routed_scale, norm_eps);

    const uint32_t CANARY_F_U = 0xDEADBEEFu;
    MetaLayout ml = MetaLayout::make(B, TK);
    const uint32_t meta_alloc_u32 = ml.total_u32 + 64u;
    std::vector<uint32_t> meta_init(meta_alloc_u32, CANARY_F_U);
    std::vector<uint32_t> ind_init(16u, CANARY_F_U);
    std::vector<float> rlog_init((size_t)B * NE + 32u, -777.0f);

    auto b_misc = vk.make_buf(misc.size() * 4ULL);
    auto b_x    = vk.make_buf(x_in.size() * 4ULL);
    auto b_rlog = vk.make_buf(rlog_init.size() * 4ULL);
    auto b_meta = vk.make_buf(meta_init.size() * 4ULL);
    auto b_ind  = vk.make_buf(ind_init.size() * 4ULL, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    auto b_mout = vk.make_buf(64ULL);
    auto b_sub  = vk.make_buf(64ULL);
    upload(b_misc, misc);
    upload(b_x, x_in);
    upload(b_rlog, rlog_init);
    upload(b_meta, meta_init);
    upload(b_ind, ind_init);

    vk.bind_bufs(p_route, {&b_misc, &b_x, &b_rlog, &b_meta, &b_ind, &b_mout, &b_sub});

    Dory2MoeRoutePC rpc{
        0u, B, H, MI, NE, TK, router_off, bias_off,
        (use_sigmoid ? 1u : 0u) | (norm_topk ? 2u : 0u),
        routed_scale, norm_eps,
        ml.off_route_exp, ml.off_route_wt, ml.off_route_rank,
        ml.off_hit_to_tok, ml.off_tok_hit_idx, ml.off_tile_desc,
        0u, 0u, 0u
    };

    vk.run_cmd([&](VkCommandBuffer cb) {
        VkCtx::cmd_dispatch(cb, p_route, &rpc, sizeof(rpc), (NE + 3u) / 4u, (B + 1u) / 2u);
        VkCtx::cmd_barrier(cb);
        Dory2MoeRoutePC r1 = rpc; r1.mode = 1u;
        VkCtx::cmd_dispatch(cb, p_route, &r1, sizeof(r1), B);
        VkCtx::cmd_barrier(cb);
        Dory2MoeRoutePC r2 = rpc; r2.mode = 2u;
        VkCtx::cmd_dispatch(cb, p_route, &r2, sizeof(r2), 1u);
    });

    auto got_rlog = download<float>(b_rlog, rlog_init.size());
    auto got_meta = download<uint32_t>(b_meta, meta_alloc_u32);
    auto got_ind  = download<uint32_t>(b_ind, 16u);

    // 1. Check rlog parity + rlog tail canary
    std::vector<float> got_rlog_head(got_rlog.begin(), got_rlog.begin() + (size_t)B * NE);
    double rlog_err = max_abs_diff(got_rlog_head, ref.rlog);
    check(rlog_err < 1e-4, label);
    for (size_t i = (size_t)B * NE; i < got_rlog.size(); ++i)
        check(got_rlog[i] == -777.0f, "rlog tail canary intact");

    // 2. Check top-K experts & normalized weights
    double wt_max_err = 0.0;
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t k = 0; k < TK; ++k) {
            uint32_t slot = b * TK + k;
            uint32_t ge = got_meta[ml.off_route_exp + slot];
            uint32_t re = ref.top_exp[slot];
            if (special_mode == 1) {
                check(ge == k, "exact tie-breaking picks smallest expert indices");
            }
            check(ge == re, "top-K expert index matches FP64 reference");
            float gw = 0.0f;
            std::memcpy(&gw, &got_meta[ml.off_route_wt + slot], 4);
            check(std::isfinite(gw), "finite route weight");
            wt_max_err = std::max(wt_max_err, std::fabs((double)gw - (double)ref.top_wt[slot]));
        }
    }
    check(wt_max_err < 1e-5, "route weight matches FP64 reference");

    // 3. Check histogram, exclusive prefix sum, indirect commands
    uint32_t sum_cnt = 0;
    for (uint32_t e = 0; e < NE; ++e) {
        check(got_meta[e] == ref.exp_count[e], "exp_count exact");
        check(got_meta[256u + e] == ref.exp_off[e], "exp_off exact");
        sum_cnt += got_meta[e];
    }
    check(sum_cnt == B * TK, "sum(exp_count) == B * TK");
    check(got_ind[0] == (MI + 15u) / 16u && got_ind[1] == ref.total_tiles && got_ind[2] == 1u, "Up indirect cmd exact");
    check(got_ind[3] == B * TK, "total_hits diagnostic exact");
    check(got_ind[4] == (H + 15u) / 16u && got_ind[5] == ref.total_tiles && got_ind[6] == 1u, "Down indirect cmd exact");
    check(got_ind[7] == ref.total_tiles, "total_tiles diagnostic exact");
    for (uint32_t i = 8; i < 16; ++i) check(got_ind[i] == CANARY_F_U, "indirect tail canary intact");

    // 4. Check tile_desc coverage & bijection of hit_to_tok / tok_hit_idx
    const uint32_t total_hits = B * TK;
    std::vector<uint8_t> hit_covered(total_hits, 0u);
    std::vector<uint32_t> exp_tile_sum(NE, 0u);
    for (uint32_t t = 0; t < ref.total_tiles; ++t) {
        uint32_t td = ml.off_tile_desc + t * 4u;
        uint32_t e  = got_meta[td + 0u];
        uint32_t bh = got_meta[td + 1u];
        uint32_t nb = got_meta[td + 2u];
        check(e < NE, "tile_desc expert_id in bounds");
        check(nb >= 1u && nb <= 16u, "tile_desc nb in [1..16]");
        check(bh >= ref.exp_off[e] && bh + nb <= ref.exp_off[e] + ref.exp_count[e], "tile_desc hit range within expert slice");
        for (uint32_t j = 0; j < nb; ++j) {
            check(hit_covered[bh + j] == 0u, "tile_desc hits disjoint");
            hit_covered[bh + j] = 1u;
        }
        exp_tile_sum[e] += nb;
    }
    for (uint32_t h = 0; h < total_hits; ++h) check(hit_covered[h] == 1u, "tile_desc covers 100% of hits");
    for (uint32_t e = 0; e < NE; ++e) check(exp_tile_sum[e] == ref.exp_count[e], "tile_desc sum per expert matches exp_count");

    std::vector<uint8_t> hit_seen(total_hits, 0u);
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t k = 0; k < TK; ++k) {
            uint32_t slot = b * TK + k;
            uint32_t e  = got_meta[ml.off_route_exp + slot];
            uint32_t hi = got_meta[ml.off_tok_hit_idx + slot];
            check(hi < total_hits, "tok_hit_idx in bounds");
            check(hi >= ref.exp_off[e] && hi < ref.exp_off[e] + ref.exp_count[e], "tok_hit_idx in expert range");
            check(hit_seen[hi] == 0u, "tok_hit_idx bijection");
            hit_seen[hi] = 1u;
            check(got_meta[ml.off_hit_to_tok + hi] == b, "hit_to_tok[tok_hit_idx[b,k]] == b");
        }
    }

    // 5. Verify zero OOB writes past meta buffer end
    for (uint32_t i = ml.total_u32; i < meta_alloc_u32; ++i)
        check(got_meta[i] == CANARY_F_U, "meta tail canary intact");

    std::printf("[ROUTE] %-34s B=%2u NE=%3u TK=%2u tiles=%3u rlog_err=%.2e wt_err=%.2e\n",
                label, B, NE, TK, ref.total_tiles, rlog_err, wt_max_err);

    vk.free_buf(b_misc); vk.free_buf(b_x); vk.free_buf(b_rlog);
    vk.free_buf(b_meta); vk.free_buf(b_ind); vk.free_buf(b_mout); vk.free_buf(b_sub);
}

// ============================================================================
// Test 2 & 3: End-to-End 6-Wave Single-CmdBuf All-GPU S4 / S8 Batched MoE Forward
// ============================================================================
static void run_e2e_moe_case(VkCtx& vk, VkCtx::Pipe& p_route, VkCtx::Pipe& p_up, VkCtx::Pipe& p_dn,
                             const char* label, bool is_s8,
                             uint32_t B, uint32_t H, uint32_t MI, uint32_t NE, uint32_t TK,
                             bool use_sigmoid, bool has_bias, bool norm_topk, bool has_shared,
                             float routed_scale, float norm_eps, bool force_skew, uint32_t seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    // 1. Pack all NE experts into one slab with a non-zero 256-byte base offset (verifies exp_base_off math!)
    const uint64_t exp_base_off = 256ULL;
    const uint64_t uq_b = is_s8 ? ((((uint64_t)MI * H) + 15ULL) & ~15ULL)
                                : ((((uint64_t)MI * (H / 2)) + 15ULL) & ~15ULL);
    const uint64_t us_b = is_s8 ? orochi::s8_scale_bytes((int)MI, (int)H) : orochi::s4_scale_bytes((int)MI, (int)H);
    const uint64_t dq_b = is_s8 ? ((((uint64_t)H * MI) + 15ULL) & ~15ULL)
                                : ((((uint64_t)H * (MI / 2)) + 15ULL) & ~15ULL);
    const uint64_t ds_b = is_s8 ? orochi::s8_scale_bytes((int)H, (int)MI) : orochi::s4_scale_bytes((int)H, (int)MI);
    const uint64_t off_uq = 0ULL;
    const uint64_t off_us = uq_b;
    const uint64_t off_dq = uq_b + us_b;
    const uint64_t off_ds = uq_b + us_b + dq_b;
    const uint64_t exp_one_bytes = (off_ds + ds_b + 15ULL) & ~15ULL;

    std::vector<uint8_t> slab((size_t)(exp_base_off + (uint64_t)NE * exp_one_bytes + 64ULL), 0u);
    std::vector<std::vector<float>> ref_up_w(NE), ref_dn_w(NE);

    std::vector<float> tmp_up((size_t)MI * H), tmp_dn((size_t)H * MI);
    for (uint32_t e = 0; e < NE; ++e) {
        uint64_t eb = exp_base_off + (uint64_t)e * exp_one_bytes;
        for (auto& v : tmp_up) v = u(rng) * 0.25f;
        for (auto& v : tmp_dn) v = u(rng) * 0.25f;
        if (is_s8) {
            size_t us_str = orochi::s8_row_s16_stride((int)H);
            for (uint32_t m = 0; m < MI; ++m)
                for (uint32_t g = 0; g < (H >> 5u); ++g)
                    orochi::quant32_s8(tmp_up.data() + (size_t)m * H + (size_t)g * 32u,
                                       (int8_t*)(slab.data() + eb + off_uq) + (size_t)m * H + (size_t)g * 32u,
                                       (uint16_t*)(slab.data() + eb + off_us) + (size_t)m * us_str + g);
            size_t ds_str = orochi::s8_row_s16_stride((int)MI);
            for (uint32_t m = 0; m < H; ++m)
                for (uint32_t g = 0; g < (MI >> 5u); ++g)
                    orochi::quant32_s8(tmp_dn.data() + (size_t)m * MI + (size_t)g * 32u,
                                       (int8_t*)(slab.data() + eb + off_dq) + (size_t)m * MI + (size_t)g * 32u,
                                       (uint16_t*)(slab.data() + eb + off_ds) + (size_t)m * ds_str + g);
            dequant_s8_mat(slab.data() + eb + off_uq, slab.data() + eb + off_us, (int)MI, (int)H, ref_up_w[e]);
            dequant_s8_mat(slab.data() + eb + off_dq, slab.data() + eb + off_ds, (int)H, (int)MI, ref_dn_w[e]);
        } else {
            size_t us_str = orochi::s4_row_s16_stride((int)H);
            for (uint32_t m = 0; m < MI; ++m)
                for (uint32_t g = 0; g < (H >> 7u); ++g)
                    orochi::quant128_s4_magic(tmp_up.data() + (size_t)m * H + (size_t)g * 128u,
                                              (uint32_t*)(slab.data() + eb + off_uq) + (size_t)m * (H >> 3u) + (size_t)g * 16u,
                                              (uint16_t*)(slab.data() + eb + off_us) + (size_t)m * us_str + g);
            size_t ds_str = orochi::s4_row_s16_stride((int)MI);
            for (uint32_t m = 0; m < H; ++m)
                for (uint32_t g = 0; g < (MI >> 7u); ++g)
                    orochi::quant128_s4_magic(tmp_dn.data() + (size_t)m * MI + (size_t)g * 128u,
                                              (uint32_t*)(slab.data() + eb + off_dq) + (size_t)m * (MI >> 3u) + (size_t)g * 16u,
                                              (uint16_t*)(slab.data() + eb + off_ds) + (size_t)m * ds_str + g);
            dequant_s4_mat(slab.data() + eb + off_uq, slab.data() + eb + off_us, (int)MI, (int)H, ref_up_w[e]);
            dequant_s4_mat(slab.data() + eb + off_dq, slab.data() + eb + off_ds, (int)H, (int)MI, ref_dn_w[e]);
        }
    }

    // 2. Inputs, router weights, optional bias & shared expert output
    const uint32_t router_off = 19u;
    const uint32_t bias_off   = has_bias ? (router_off + NE * H + 5u) : 0xFFFFFFFFu;
    const uint32_t misc_len   = (has_bias ? (bias_off + NE) : (router_off + NE * H)) + 16u;
    std::vector<float> misc(misc_len, 0.0f);
    std::vector<float> x_in((size_t)B * H, 0.0f);
    std::vector<float> sub_init((size_t)B * H + 32u, 1234.5f); // tail canary = 1234.5f
    for (auto& v : x_in) v = u(rng) * 0.4f;
    for (uint32_t i = 0; i < NE * H; ++i) misc[router_off + i] = u(rng) * 0.3f;
    if (has_bias) {
        for (uint32_t e = 0; e < NE; ++e) misc[bias_off + e] = u(rng) * 0.25f;
    }
    if (force_skew) {
        // Force a rich mix of tile sizes: expert 0 gets ALL B tokens (tests multi-tile nb=16 + tail!),
        // expert 1 gets ~8 tokens (nb=8 path!), remaining experts get 1..7 tokens (nb<=4 & nb=5..7)!
        for (uint32_t e = 0; e < NE; ++e) {
            for (uint32_t j = 0; j < H; ++j) misc[router_off + (size_t)e * H + j] = u(rng) * 0.05f;
            if (has_bias) misc[bias_off + e] = 0.0f;
        }
        // Make expert 0 win for every token via bias or channel 0
        for (uint32_t b = 0; b < B; ++b) x_in[(size_t)b * H + 0u] = 2.0f;
        misc[router_off + 0u * H + 0u] = 3.0f; // expert 0 always top-1 (nh == B!)
        if (NE > 1) {
            // Make expert 1 win for exactly 8 tokens (if B >= 8)
            for (uint32_t b = 0; b < std::min(8u, B); ++b) x_in[(size_t)b * H + 1u] = 2.0f;
            for (uint32_t b = std::min(8u, B); b < B; ++b) x_in[(size_t)b * H + 1u] = -2.0f;
            misc[router_off + 1u * H + 1u] = 2.5f;
        }
    }
    for (size_t i = 0; i < (size_t)B * H; ++i) {
        sub_init[i] = has_shared ? (u(rng) * 0.5f) : -9999.0f; // sentinel if !has_shared must be overwritten!
    }

    // 3. Exact FP64 CPU reference on dequantized S4/S8 weights
    RefRouteResult rr = ref_route_cpu(B, H, NE, TK, x_in, misc, router_off, bias_off,
                                      use_sigmoid, norm_topk, routed_scale, norm_eps);
    std::vector<float> ref_out((size_t)B * H, 0.0f);
    for (uint32_t b = 0; b < B; ++b) {
        std::vector<double> acc(H, 0.0);
        if (has_shared) {
            for (uint32_t i = 0; i < H; ++i) acc[i] = (double)sub_init[(size_t)b * H + i];
        }
        std::vector<double> eh(MI, 0.0);
        for (uint32_t k = 0; k < TK; ++k) {
            uint32_t e = rr.top_exp[(size_t)b * TK + k];
            double wt  = (double)rr.top_wt[(size_t)b * TK + k];
            const auto& Wu = ref_up_w[e];
            const auto& Wd = ref_dn_w[e];
            for (uint32_t m = 0; m < MI; ++m) {
                double s = 0.0;
                for (uint32_t j = 0; j < H; ++j)
                    s += (double)Wu[(size_t)m * H + j] * (double)x_in[(size_t)b * H + j];
                double r = std::max(s, 0.0);
                eh[m] = r * r;
            }
            for (uint32_t i = 0; i < H; ++i) {
                double s = 0.0;
                for (uint32_t m = 0; m < MI; ++m)
                    s += (double)Wd[(size_t)i * MI + m] * eh[m];
                acc[i] += wt * s;
            }
        }
        for (uint32_t i = 0; i < H; ++i) ref_out[(size_t)b * H + i] = (float)acc[i];
    }

    // 4. GPU buffers + single-command-buffer 6-wave indirect execution
    MetaLayout ml = MetaLayout::make(B, TK);
    const size_t cap_hits = (size_t)B * TK + 4ULL;
    auto b_slab = vk.make_buf(slab.size());
    auto b_misc = vk.make_buf(misc.size() * 4ULL);
    auto b_x    = vk.make_buf(x_in.size() * 4ULL);
    auto b_rlog = vk.make_buf(((size_t)B * NE + 16ULL) * 4ULL);
    auto b_meta = vk.make_buf(((size_t)ml.total_u32 + 32ULL) * 4ULL);
    auto b_ind  = vk.make_buf(64ULL, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    auto b_eh   = vk.make_buf((cap_hits * MI + 32ULL) * 4ULL);
    auto b_mout = vk.make_buf((cap_hits * H + 32ULL) * 4ULL);
    auto b_sub  = vk.make_buf(sub_init.size() * 4ULL);

    upload(b_slab, slab);
    upload(b_misc, misc);
    upload(b_x, x_in);
    upload(b_sub, sub_init);

    vk.bind_bufs(p_route, {&b_misc, &b_x, &b_rlog, &b_meta, &b_ind, &b_mout, &b_sub});
    vk.bind_bufs(p_up,    {&b_slab, &b_slab, &b_x, &b_eh, &b_meta});
    vk.bind_bufs(p_dn,    {&b_slab, &b_slab, &b_eh, &b_mout, &b_meta});

    Dory2MoeRoutePC rpc{
        0u, B, H, MI, NE, TK, router_off, bias_off,
        (use_sigmoid ? 1u : 0u) | (norm_topk ? 2u : 0u) | (has_shared ? 4u : 0u),
        routed_scale, norm_eps,
        ml.off_route_exp, ml.off_route_wt, ml.off_route_rank,
        ml.off_hit_to_tok, ml.off_tok_hit_idx, ml.off_tile_desc,
        0u, 0u, 0u
    };
    Dory2MoeGemmPC gpc_up{
        (uint32_t)((exp_base_off + off_uq) >> 4), (uint32_t)((exp_base_off + off_us) >> 2),
        (uint32_t)(exp_one_bytes >> 4), (uint32_t)(exp_one_bytes >> 2),
        MI, H, ml.off_tile_desc, ml.off_hit_to_tok, 3u, 0u, 0u, 0u
    };
    Dory2MoeGemmPC gpc_dn{
        (uint32_t)((exp_base_off + off_dq) >> 4), (uint32_t)((exp_base_off + off_ds) >> 2),
        (uint32_t)(exp_one_bytes >> 4), (uint32_t)(exp_one_bytes >> 2),
        H, MI, ml.off_tile_desc, ml.off_hit_to_tok, 0u, 0u, 0u, 0u
    };

    vk.run_cmd([&](VkCommandBuffer cb) {
        VkCtx::cmd_dispatch(cb, p_route, &rpc, sizeof(rpc), (NE + 3u) / 4u, (B + 1u) / 2u);
        VkCtx::cmd_barrier(cb);
        Dory2MoeRoutePC r1 = rpc; r1.mode = 1u;
        VkCtx::cmd_dispatch(cb, p_route, &r1, sizeof(r1), B);
        VkCtx::cmd_barrier(cb);
        Dory2MoeRoutePC r2 = rpc; r2.mode = 2u;
        VkCtx::cmd_dispatch(cb, p_route, &r2, sizeof(r2), 1u);
        VkCtx::cmd_indirect_barrier(cb);
        VkCtx::cmd_dispatch_indirect(cb, p_up, &gpc_up, sizeof(gpc_up), b_ind, 0ULL);
        VkCtx::cmd_barrier(cb);
        VkCtx::cmd_dispatch_indirect(cb, p_dn, &gpc_dn, sizeof(gpc_dn), b_ind, 16ULL);
        VkCtx::cmd_barrier(cb);
        Dory2MoeRoutePC r3 = rpc; r3.mode = 3u;
        VkCtx::cmd_dispatch(cb, p_route, &r3, sizeof(r3), (H + 255u) / 256u, B);
    });

    auto got_sub_all = download<float>(b_sub, sub_init.size());
    std::vector<float> got_sub(got_sub_all.begin(), got_sub_all.begin() + (size_t)B * H);
    for (size_t i = (size_t)B * H; i < got_sub_all.size(); ++i)
        check(got_sub_all[i] == 1234.5f, "b_sub_b tail canary intact");

    double abs_err = max_abs_diff(got_sub, ref_out);
    double rel_err = max_rel_diff(got_sub, ref_out);
    // S4 dot8_raw uses IEEE-754 magic bias (1024+q) with hoisted -1032*sum(x) subtraction (~8 bits cancellation -> ~1e-4 FP32 noise);
    // S8 uses exact int8 bitfieldExtract (zero cancellation -> < 1e-5).
    const double abs_tol = is_s8 ? 5e-4 : 2e-3;
    const double rel_tol = is_s8 ? 1e-4 : 5e-4;
    std::printf("[E2E-%s] %-30s B=%2u H=%4u MI=%4u NE=%2u TK=%u tiles=%3u abs=%.2e rel=%.2e\n",
                is_s8 ? "S8" : "S4", label, B, H, MI, NE, TK, rr.total_tiles, abs_err, rel_err);
    check(abs_err < abs_tol && rel_err < rel_tol, label);

    vk.free_buf(b_slab); vk.free_buf(b_misc); vk.free_buf(b_x); vk.free_buf(b_rlog);
    vk.free_buf(b_meta); vk.free_buf(b_ind); vk.free_buf(b_eh); vk.free_buf(b_mout); vk.free_buf(b_sub);
}

// ============================================================================
// Test 4: 4 Back-to-Back MoE Layers Inside ONE Single Command Buffer (Zero WAR / Zero Stale Meta)
// ============================================================================
static void run_multilayer_single_cmdbuf_test(VkCtx& vk, VkCtx::Pipe& p_route, VkCtx::Pipe& p_up, VkCtx::Pipe& p_dn) {
    const uint32_t NL = 4, B = 23, H = 256, MI = 256, NE = 12, TK = 3;
    std::mt19937 rng(0xB1AC4ADDu);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    const uint64_t uq_b = ((((uint64_t)MI * (H / 2)) + 15ULL) & ~15ULL);
    const uint64_t us_b = orochi::s4_scale_bytes((int)MI, (int)H);
    const uint64_t dq_b = ((((uint64_t)H * (MI / 2)) + 15ULL) & ~15ULL);
    const uint64_t ds_b = orochi::s4_scale_bytes((int)H, (int)MI);
    const uint64_t off_uq = 0ULL, off_us = uq_b, off_dq = uq_b + us_b, off_ds = uq_b + us_b + dq_b;
    const uint64_t exp_one_bytes = (off_ds + ds_b + 15ULL) & ~15ULL;
    const uint64_t layer_exp_bytes = (uint64_t)NE * exp_one_bytes;

    std::vector<uint8_t> slab((size_t)(NL * layer_exp_bytes + 64ULL), 0u);
    std::vector<float> misc;
    std::vector<uint32_t> r_offs(NL), b_offs(NL);
    std::vector<std::vector<std::vector<float>>> ref_up(NL, std::vector<std::vector<float>>(NE));
    std::vector<std::vector<std::vector<float>>> ref_dn(NL, std::vector<std::vector<float>>(NE));

    std::vector<float> tmp_up((size_t)MI * H), tmp_dn((size_t)H * MI);
    for (uint32_t l = 0; l < NL; ++l) {
        r_offs[l] = (uint32_t)misc.size();
        for (uint32_t i = 0; i < NE * H; ++i) misc.push_back(u(rng) * 0.25f);
        b_offs[l] = (uint32_t)misc.size();
        for (uint32_t e = 0; e < NE; ++e) misc.push_back(u(rng) * 0.3f);
        for (uint32_t e = 0; e < NE; ++e) {
            uint64_t eb = (uint64_t)l * layer_exp_bytes + (uint64_t)e * exp_one_bytes;
            for (auto& v : tmp_up) v = u(rng) * 0.2f;
            for (auto& v : tmp_dn) v = u(rng) * 0.2f;
            size_t us_str = orochi::s4_row_s16_stride((int)H);
            for (uint32_t m = 0; m < MI; ++m)
                for (uint32_t g = 0; g < (H >> 7u); ++g)
                    orochi::quant128_s4_magic(tmp_up.data() + (size_t)m * H + (size_t)g * 128u,
                                              (uint32_t*)(slab.data() + eb + off_uq) + (size_t)m * (H >> 3u) + (size_t)g * 16u,
                                              (uint16_t*)(slab.data() + eb + off_us) + (size_t)m * us_str + g);
            size_t ds_str = orochi::s4_row_s16_stride((int)MI);
            for (uint32_t m = 0; m < H; ++m)
                for (uint32_t g = 0; g < (MI >> 7u); ++g)
                    orochi::quant128_s4_magic(tmp_dn.data() + (size_t)m * MI + (size_t)g * 128u,
                                              (uint32_t*)(slab.data() + eb + off_dq) + (size_t)m * (MI >> 3u) + (size_t)g * 16u,
                                              (uint16_t*)(slab.data() + eb + off_ds) + (size_t)m * ds_str + g);
            dequant_s4_mat(slab.data() + eb + off_uq, slab.data() + eb + off_us, (int)MI, (int)H, ref_up[l][e]);
            dequant_s4_mat(slab.data() + eb + off_dq, slab.data() + eb + off_ds, (int)H, (int)MI, ref_dn[l][e]);
        }
    }

    std::vector<float> x_in((size_t)B * H);
    for (auto& v : x_in) v = u(rng) * 0.4f;

    // CPU reference: layer 0 writes sub (has_shared=false), layers 1..3 accumulate onto sub (has_shared=true)
    std::vector<double> acc_sub((size_t)B * H, 0.0);
    for (uint32_t l = 0; l < NL; ++l) {
        bool sig = (l % 2 == 0);
        RefRouteResult rr = ref_route_cpu(B, H, NE, TK, x_in, misc, r_offs[l], b_offs[l],
                                          sig, true, 1.0f, 6.103515625e-5f);
        for (uint32_t b = 0; b < B; ++b) {
            std::vector<double> eh(MI, 0.0);
            for (uint32_t k = 0; k < TK; ++k) {
                uint32_t e = rr.top_exp[(size_t)b * TK + k];
                double wt  = (double)rr.top_wt[(size_t)b * TK + k];
                for (uint32_t m = 0; m < MI; ++m) {
                    double s = 0.0;
                    for (uint32_t j = 0; j < H; ++j) s += (double)ref_up[l][e][(size_t)m * H + j] * (double)x_in[(size_t)b * H + j];
                    double r = std::max(s, 0.0);
                    eh[m] = r * r;
                }
                for (uint32_t i = 0; i < H; ++i) {
                    double s = 0.0;
                    for (uint32_t m = 0; m < MI; ++m) s += (double)ref_dn[l][e][(size_t)i * MI + m] * eh[m];
                    acc_sub[(size_t)b * H + i] += wt * s;
                }
            }
        }
    }
    std::vector<float> ref_sub(acc_sub.begin(), acc_sub.end());

    MetaLayout ml = MetaLayout::make(B, TK);
    const size_t cap_hits = (size_t)B * TK + 4ULL;
    auto b_slab = vk.make_buf(slab.size());
    auto b_misc = vk.make_buf(misc.size() * 4ULL);
    auto b_x    = vk.make_buf(x_in.size() * 4ULL);
    auto b_rlog = vk.make_buf(((size_t)B * NE + 16ULL) * 4ULL);
    auto b_meta = vk.make_buf(((size_t)ml.total_u32 + 32ULL) * 4ULL);
    auto b_ind  = vk.make_buf(64ULL, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    auto b_eh   = vk.make_buf((cap_hits * MI + 32ULL) * 4ULL);
    auto b_mout = vk.make_buf((cap_hits * H + 32ULL) * 4ULL);
    auto b_sub  = vk.make_buf((size_t)B * H * 4ULL);
    upload(b_slab, slab);
    upload(b_misc, misc);
    upload(b_x, x_in);

    vk.bind_bufs(p_route, {&b_misc, &b_x, &b_rlog, &b_meta, &b_ind, &b_mout, &b_sub});
    vk.bind_bufs(p_up,    {&b_slab, &b_slab, &b_x, &b_eh, &b_meta});
    vk.bind_bufs(p_dn,    {&b_slab, &b_slab, &b_eh, &b_mout, &b_meta});

    // Execute ALL 4 layers inside ONE single Vulkan command buffer with ZERO host syncs!
    vk.run_cmd([&](VkCommandBuffer cb) {
        for (uint32_t l = 0; l < NL; ++l) {
            uint64_t lbase = (uint64_t)l * layer_exp_bytes;
            uint32_t rflags = ((l % 2 == 0) ? 1u : 0u) | 2u | ((l > 0) ? 4u : 0u);
            Dory2MoeRoutePC rpc{
                0u, B, H, MI, NE, TK, r_offs[l], b_offs[l], rflags, 1.0f, 6.103515625e-5f,
                ml.off_route_exp, ml.off_route_wt, ml.off_route_rank,
                ml.off_hit_to_tok, ml.off_tok_hit_idx, ml.off_tile_desc,
                0u, 0u, 0u
            };
            Dory2MoeGemmPC gpc_up{
                (uint32_t)((lbase + off_uq) >> 4), (uint32_t)((lbase + off_us) >> 2),
                (uint32_t)(exp_one_bytes >> 4), (uint32_t)(exp_one_bytes >> 2),
                MI, H, ml.off_tile_desc, ml.off_hit_to_tok, 3u, 0u, 0u, 0u
            };
            Dory2MoeGemmPC gpc_dn{
                (uint32_t)((lbase + off_dq) >> 4), (uint32_t)((lbase + off_ds) >> 2),
                (uint32_t)(exp_one_bytes >> 4), (uint32_t)(exp_one_bytes >> 2),
                H, MI, ml.off_tile_desc, ml.off_hit_to_tok, 0u, 0u, 0u, 0u
            };
            VkCtx::cmd_dispatch(cb, p_route, &rpc, sizeof(rpc), (NE + 3u) / 4u, (B + 1u) / 2u);
            VkCtx::cmd_barrier(cb);
            Dory2MoeRoutePC r1 = rpc; r1.mode = 1u;
            VkCtx::cmd_dispatch(cb, p_route, &r1, sizeof(r1), B);
            VkCtx::cmd_barrier(cb);
            Dory2MoeRoutePC r2 = rpc; r2.mode = 2u;
            VkCtx::cmd_dispatch(cb, p_route, &r2, sizeof(r2), 1u);
            VkCtx::cmd_indirect_barrier(cb);
            VkCtx::cmd_dispatch_indirect(cb, p_up, &gpc_up, sizeof(gpc_up), b_ind, 0ULL);
            VkCtx::cmd_barrier(cb);
            VkCtx::cmd_dispatch_indirect(cb, p_dn, &gpc_dn, sizeof(gpc_dn), b_ind, 16ULL);
            VkCtx::cmd_barrier(cb);
            Dory2MoeRoutePC r3 = rpc; r3.mode = 3u;
            VkCtx::cmd_dispatch(cb, p_route, &r3, sizeof(r3), (H + 255u) / 256u, B);
            VkCtx::cmd_barrier(cb);
        }
    });

    auto got_sub = download<float>(b_sub, (size_t)B * H);
    double abs_err = max_abs_diff(got_sub, ref_sub);
    double rel_err = max_rel_diff(got_sub, ref_sub);
    std::printf("[CHAIN] 4-layer single-cmdbuf zero-sync reuse abs=%.2e rel=%.2e\n", abs_err, rel_err);
    check(abs_err < 1e-3 && rel_err < 1e-4, "4-layer single-cmdbuf chain parity");

    vk.free_buf(b_slab); vk.free_buf(b_misc); vk.free_buf(b_x); vk.free_buf(b_rlog);
    vk.free_buf(b_meta); vk.free_buf(b_ind); vk.free_buf(b_eh); vk.free_buf(b_mout); vk.free_buf(b_sub);
}

// ============================================================================
// Test 5: Full In-Process DenseVulkanEngine 3-Way A/B Parity Test
//   (1) prefill_dory2 with OROCHI_DORY_MOE_ALLGPU_BATCH=1 (new 6-wave indirect GPU path)
//   (2) prefill_dory2 with OROCHI_DORY_MOE_ALLGPU_BATCH=0 (legacy CPU-routed reference path)
//   (3) step_dory2 (B=1 mtp_moe_allgpu / single-token path)
// ============================================================================
static orochi::JitPackedModel build_synthetic_dory2_moe_model(
    uint8_t trunk_fmt, uint8_t shexp_fmt, uint8_t exp_fmt,
    bool use_sigmoid, bool has_shared, uint32_t seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    orochi::JitPackedModel M;
    auto& C = M.cfg;
    C.model_type = "dory2";
    C.is_dory2 = true;
    C.has_gdp = true;
    C.is_moe = true;
    C.moe_non_gated = true;
    C.use_relu2 = true;
    C.hidden_size = 256;
    C.intermediate_size = 256;
    C.vocab_size = 64;
    C.num_hidden_layers = 3;
    C.num_attention_heads = 2;
    C.num_key_value_heads = 1;
    C.head_dim = 128;
    C.rms_norm_eps = 1e-5f;
    C.lin_nk = 2; C.lin_nv = 4; C.lin_kd = 64; C.lin_vd = 64; C.lin_conv = 4; C.dory_m_hh = 2;
    C.dory_n_input = 1;
    C.dory_n_recurrent = 1;
    C.dory_n_output = 1;
    C.dory_num_loops = 2;
    C.dory_gguf_num_loops = 2;
    C.dory_max_loops = 2;
    C.dory_cond_dim = 16;
    C.dory_adapter_rank = 32;
    C.dory_input_mixing = true;
    C.dory_kv_last_loop = true;
    C.dory_layer_pattern = "EEE";
    C.num_experts = 16;
    C.num_experts_per_tok = 4;
    C.moe_intermediate_size = 256;
    C.moe_intermediate_raw = 256;
    C.dory_has_shared_expert = has_shared;
    C.shared_expert_intermediate_size = has_shared ? 256 : 0;
    C.use_sigmoid_router = use_sigmoid;
    C.norm_topk_prob = true;
    C.routed_scaling_factor = 1.25f;
    C.dory_router_norm_eps = 6.103515625e-5f;
    C.layer_kind.assign(3, orochi::ModelConfig::LAYER_MOE_ONLY);
    C.n_moe_only_layers = 3;

    const int H = C.hidden_size, MI = C.moe_intermediate_size, SI = C.shared_expert_intermediate_size;
    const int NE = C.num_experts, R = C.dory_adapter_rank, nc = C.dory_cond_dim, V = C.vocab_size;

    auto& D = M.dory;
    D.present = true;
    D.bf16_mode = false;
    D.trunk_fmt = trunk_fmt;
    D.shexp_fmt = shexp_fmt;
    D.moe_exp_fmt = exp_fmt;

    // Embeddings
    M.embed_bf16.resize((size_t)V * H);
    for (auto& e : M.embed_bf16) e = orochi::f32_to_bf16(u(rng) * 0.5f);

    auto push_misc = [&](size_t n, float lo, float hi) -> uint32_t {
        uint32_t off = (uint32_t)M.misc_f32.size();
        std::uniform_real_distribution<float> d(lo, hi);
        for (size_t i = 0; i < n; ++i) M.misc_f32.push_back(d(rng));
        return off;
    };
    auto fill_vec = [&](std::vector<float>& dst, size_t n, float s) {
        dst.resize(n);
        for (auto& v : dst) v = u(rng) * s;
    };

    M.final_norm_off  = push_misc(H, 0.8f, 1.2f);
    D.entry_norm_off  = push_misc(H, 0.8f, 1.2f);
    D.state_alpha_off = push_misc(H, -0.5f, 0.5f);
    fill_vec(D.cond_up_w,     (size_t)nc * 2 * nc, 0.2f); fill_vec(D.cond_up_b,     nc, 0.1f);
    fill_vec(D.cond_down_w,   (size_t)nc * nc,     0.2f); fill_vec(D.cond_down_b,   nc, 0.1f);
    fill_vec(D.entry_gamma_w, (size_t)H * nc,      0.1f); fill_vec(D.entry_gamma_b, H,  0.05f);
    fill_vec(D.entry_beta_w,  (size_t)H * nc,      0.1f); fill_vec(D.entry_beta_b,  H,  0.05f);
    fill_vec(D.exit_gate_w,   (size_t)H * nc,      0.1f); fill_vec(D.exit_gate_b,   H,  0.05f);
    fill_vec(D.input_mix_w,   (size_t)H * nc,      0.1f); fill_vec(D.input_mix_b,   H,  0.05f);
    D.state_update.M = H; D.state_update.K = H;
    D.state_update.bias_off = push_misc(H, -0.1f, 0.1f);

    // Build slabs in growable byte vectors, then copy into ByteSlabs (ByteSlab::resize clears previous contents)
    std::vector<uint8_t> tmp_slabs[2];
    D.q_slab_fmt = {orochi::FMT_S8, orochi::FMT_S4};
    auto pack_q_mat = [&](int rows, int cols, uint8_t fmt, float scale) -> orochi::S4Matrix {
        const uint8_t f = (fmt == 2 && (cols % 128 == 0)) ? orochi::FMT_S4 : orochi::FMT_S8;
        const int sid = (f == orochi::FMT_S8) ? 0 : 1;
        uint64_t qb = (f == orochi::FMT_S8) ? ((((uint64_t)rows * cols) + 15ULL) & ~15ULL)
                                            : ((((uint64_t)rows * (cols / 2)) + 15ULL) & ~15ULL);
        uint64_t sb = (f == orochi::FMT_S8) ? orochi::s8_scale_bytes(rows, cols)
                                            : orochi::s4_scale_bytes(rows, cols);
        auto& slab = tmp_slabs[sid];
        uint64_t off = (slab.size() + 15ULL) & ~15ULL;
        slab.resize((size_t)(off + qb + sb), 0u);
        std::vector<float> tmp((size_t)rows * cols);
        for (auto& v : tmp) v = u(rng) * scale;
        if (f == orochi::FMT_S8) {
            size_t ss = orochi::s8_row_s16_stride(cols);
            for (int r = 0; r < rows; ++r)
                for (int g = 0; g < (cols >> 5); ++g)
                    orochi::quant32_s8(tmp.data() + (size_t)r * cols + (size_t)g * 32,
                                       (int8_t*)(slab.data() + off) + (size_t)r * cols + (size_t)g * 32,
                                       (uint16_t*)(slab.data() + off + qb) + (size_t)r * ss + g);
        } else {
            size_t ss = orochi::s4_row_s16_stride(cols);
            for (int r = 0; r < rows; ++r)
                for (int g = 0; g < (cols >> 7); ++g)
                    orochi::quant128_s4_magic(tmp.data() + (size_t)r * cols + (size_t)g * 128,
                                              (uint32_t*)(slab.data() + off) + (size_t)r * (cols >> 3) + (size_t)g * 16,
                                              (uint16_t*)(slab.data() + off + qb) + (size_t)r * ss + g);
        }
        return orochi::S4Matrix{rows, cols, off, off + qb, sid, f};
    };

    D.state_update.q = pack_q_mat(H, H, trunk_fmt, 0.15f);
    D.lm_head_q      = pack_q_mat(V, H, trunk_fmt, 0.25f);

    const uint8_t efmt = (exp_fmt == 2) ? orochi::FMT_S4 : orochi::FMT_S8;
    const int esid = (efmt == orochi::FMT_S8) ? 0 : 1;
    const uint64_t uq_b = (efmt == orochi::FMT_S8) ? ((((uint64_t)MI * H) + 15ULL) & ~15ULL)
                                                   : ((((uint64_t)MI * (H / 2)) + 15ULL) & ~15ULL);
    const uint64_t us_b = (efmt == orochi::FMT_S8) ? orochi::s8_scale_bytes(MI, H) : orochi::s4_scale_bytes(MI, H);
    const uint64_t dq_b = (efmt == orochi::FMT_S8) ? ((((uint64_t)H * MI) + 15ULL) & ~15ULL)
                                                   : ((((uint64_t)H * (MI / 2)) + 15ULL) & ~15ULL);
    const uint64_t ds_b = (efmt == orochi::FMT_S8) ? orochi::s8_scale_bytes(H, MI) : orochi::s4_scale_bytes(H, MI);
    D.exp_off_uq = 0ULL;
    D.exp_off_us = uq_b;
    D.exp_off_dq = uq_b + us_b;
    D.exp_off_ds = uq_b + us_b + dq_b;
    D.exp_one_bytes = (D.exp_off_ds + ds_b + 15ULL) & ~15ULL;

    D.layers.resize(3);
    D.cond_host.resize(3);
    for (int p = 0; p < 3; ++p) {
        auto& L = D.layers[(size_t)p];
        L.kind = 'E';
        L.is_moe = true;
        L.attn_norm_off = push_misc(H, 0.8f, 1.2f);
        if (p >= C.dory_n_input) {
            L.has_cond = true;
            auto& ch = D.cond_host[(size_t)p];
            fill_vec(ch.gamma_w, (size_t)H * nc, 0.1f); fill_vec(ch.gamma_b, H, 0.05f);
            fill_vec(ch.beta_w,  (size_t)H * nc, 0.1f); fill_vec(ch.beta_b,  H, 0.05f);
            fill_vec(ch.gate_w,  (size_t)H * nc, 0.1f); fill_vec(ch.gate_b,  H, 0.05f);
            fill_vec(ch.agate_w, (size_t)R * nc, 0.1f); fill_vec(ch.agate_b, R, 0.05f);
            L.adapter_down_q = pack_q_mat(R, H, trunk_fmt, 0.15f);
            L.adapter_up_q   = pack_q_mat(H, R, trunk_fmt, 0.15f);
        }
        L.router_off = push_misc((size_t)NE * H, -0.3f, 0.3f);
        L.has_router_bias = true;
        L.router_bias_off = push_misc(NE, -0.2f, 0.2f);
        if (has_shared) {
            L.has_shared_expert = true;
            L.shexp_up_q   = pack_q_mat(SI, H, shexp_fmt, 0.15f);
            L.shexp_down_q = pack_q_mat(H, SI, shexp_fmt, 0.15f);
        }
        L.exp_fmt = efmt;
        L.exp_slab_id = esid;
        auto& eslab = tmp_slabs[esid];
        L.exp_base_off = (eslab.size() + 15ULL) & ~15ULL;
        eslab.resize((size_t)(L.exp_base_off + (uint64_t)NE * D.exp_one_bytes), 0u);
        std::vector<float> tmp_u((size_t)MI * H), tmp_d((size_t)H * MI);
        for (int e = 0; e < NE; ++e) {
            uint64_t eb = L.exp_base_off + (uint64_t)e * D.exp_one_bytes;
            for (auto& v : tmp_u) v = u(rng) * 0.18f;
            for (auto& v : tmp_d) v = u(rng) * 0.18f;
            if (efmt == orochi::FMT_S8) {
                size_t us = orochi::s8_row_s16_stride(H), ds = orochi::s8_row_s16_stride(MI);
                for (int r = 0; r < MI; ++r)
                    for (int g = 0; g < (H >> 5); ++g)
                        orochi::quant32_s8(tmp_u.data() + (size_t)r * H + (size_t)g * 32,
                                           (int8_t*)(eslab.data() + eb + D.exp_off_uq) + (size_t)r * H + (size_t)g * 32,
                                           (uint16_t*)(eslab.data() + eb + D.exp_off_us) + (size_t)r * us + g);
                for (int r = 0; r < H; ++r)
                    for (int g = 0; g < (MI >> 5); ++g)
                        orochi::quant32_s8(tmp_d.data() + (size_t)r * MI + (size_t)g * 32,
                                           (int8_t*)(eslab.data() + eb + D.exp_off_dq) + (size_t)r * MI + (size_t)g * 32,
                                           (uint16_t*)(eslab.data() + eb + D.exp_off_ds) + (size_t)r * ds + g);
            } else {
                size_t us = orochi::s4_row_s16_stride(H), ds = orochi::s4_row_s16_stride(MI);
                for (int r = 0; r < MI; ++r)
                    for (int g = 0; g < (H >> 7); ++g)
                        orochi::quant128_s4_magic(tmp_u.data() + (size_t)r * H + (size_t)g * 128,
                                                  (uint32_t*)(eslab.data() + eb + D.exp_off_uq) + (size_t)r * (H >> 3) + (size_t)g * 16,
                                                  (uint16_t*)(eslab.data() + eb + D.exp_off_us) + (size_t)r * us + g);
                for (int r = 0; r < H; ++r)
                    for (int g = 0; g < (MI >> 7); ++g)
                        orochi::quant128_s4_magic(tmp_d.data() + (size_t)r * MI + (size_t)g * 128,
                                                  (uint32_t*)(eslab.data() + eb + D.exp_off_dq) + (size_t)r * (MI >> 3) + (size_t)g * 16,
                                                  (uint16_t*)(eslab.data() + eb + D.exp_off_ds) + (size_t)r * ds + g);
            }
        }
    }
    D.q_slabs.resize(2);
    for (int s = 0; s < 2; ++s) {
        size_t sz = std::max<size_t>(256ULL, tmp_slabs[s].size());
        D.q_slabs[(size_t)s].resize(sz);
        if (!tmp_slabs[s].empty()) std::memcpy(D.q_slabs[(size_t)s].data(), tmp_slabs[s].data(), tmp_slabs[s].size());
    }
    return M;
}

static void run_engine_ab_parity_case(const char* label,
                                      uint8_t trunk_fmt, uint8_t shexp_fmt, uint8_t exp_fmt,
                                      bool use_sigmoid, bool has_shared, uint32_t seed)
{
    std::vector<int> toks(24);
    for (int i = 0; i < 24; ++i) toks[(size_t)i] = (i * 7 + (int)seed) % 64;

    auto run_engine = [&](bool enable_allgpu_batch, std::vector<float>& out_pf, std::vector<float>& out_step) {
        setenv("OROCHI_DORY_MOE_ALLGPU_BATCH", enable_allgpu_batch ? "1" : "0", 1);
        orochi::DenseVulkanEngine eng;
        eng.max_ctx = 64;
        eng.pool.init(2);
        check(eng.init_vulkan(), "DenseVulkanEngine::init_vulkan");
        eng.model = build_synthetic_dory2_moe_model(trunk_fmt, shexp_fmt, exp_fmt, use_sigmoid, has_shared, seed);
        const VkBufferUsageFlags S = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        check(eng.load_dory2_gpu_runtime(S, DL, eng.max_storage_buffer_range), "load_dory2_gpu_runtime");
        check(eng.dory.moe_batch_allgpu_ok == enable_allgpu_batch, "OROCHI_DORY_MOE_ALLGPU_BATCH toggle honored");

        eng.prefill_dory2(toks.data(), (int)toks.size(), 0, &out_pf);
        eng.dory2_eval_step_nll(toks.back(), (int)toks.size() - 1, 0);
        const float* sp = (const float*)eng.b_lm_rb.mapped;
        out_step.assign(sp, sp + eng.model.cfg.vocab_size);

        eng.free_dory2_resources();
        eng.free_v12_turbo_resources();
        eng.free_buf(eng.b_slab_s8);
        for (auto& sl : eng.b_slabs) eng.free_buf(sl);
        eng.free_buf(eng.b_misc); eng.free_buf(eng.b_kcache); eng.free_buf(eng.b_vcache);
        eng.free_buf(eng.b_state); eng.free_buf(eng.b_conv);
        eng.free_buf(eng.b_x_b); eng.free_buf(eng.b_xn_b); eng.free_buf(eng.b_sub_b); eng.free_buf(eng.b_h_b);
        eng.free_buf(eng.b_q_b); eng.free_buf(eng.b_k_b); eng.free_buf(eng.b_v_b); eng.free_buf(eng.b_qrot_b);
        eng.free_buf(eng.b_aout_b); eng.free_buf(eng.b_idx_sel); eng.free_buf(eng.b_mrope_pos);
        eng.free_buf(eng.b_lm_out); eng.free_buf(eng.b_lm_rb); eng.free_buf(eng.b_io); eng.free_buf(eng.b_rb);
        eng.free_pipe(eng.p_attn_prefill); eng.free_pipe(eng.p_add_sub_b);
        if (eng.sync_fence) vkDestroyFence(eng.dev, eng.sync_fence, nullptr);
        if (eng.cmd_pool) vkDestroyCommandPool(eng.dev, eng.cmd_pool, nullptr);
        if (eng.dev) vkDestroyDevice(eng.dev, nullptr);
        if (eng.instance) vkDestroyInstance(eng.instance, nullptr);
    };

    std::vector<float> pf_gpu, st_gpu, pf_cpu, st_cpu;
    run_engine(true,  pf_gpu, st_gpu);
    run_engine(false, pf_cpu, st_cpu);

    double diff_ab   = max_abs_diff(pf_gpu, pf_cpu);
    double rel_ab    = max_rel_diff(pf_gpu, pf_cpu);
    double diff_step = max_abs_diff(pf_gpu, st_gpu);
    int arg_gpu = (int)(std::max_element(pf_gpu.begin(), pf_gpu.end()) - pf_gpu.begin());
    int arg_cpu = (int)(std::max_element(pf_cpu.begin(), pf_cpu.end()) - pf_cpu.begin());
    int arg_st  = (int)(std::max_element(st_gpu.begin(), st_gpu.end()) - st_gpu.begin());

    std::printf("[ENGINE-AB] %-28s pf_gpu_vs_cpu: abs=%.2e rel=%.2e top1=%d/%d | pf_vs_step: abs=%.2e top1=%d/%d\n",
                label, diff_ab, rel_ab, arg_gpu, arg_cpu, diff_step, arg_gpu, arg_st);
    check(diff_ab < 1e-3 && rel_ab < 5e-4, "DenseVulkanEngine ALLGPU vs CPU-ref prefill parity");
    check(diff_step < 1e-3, "DenseVulkanEngine ALLGPU prefill vs B=1 step parity");
    check(arg_gpu == arg_cpu && arg_gpu == arg_st, "DenseVulkanEngine 3-way argmax match");
}

int main() {
    VkCtx vk;
    if (!vk.init()) {
        std::fprintf(stderr, "[SKIP] No Vulkan 1.2 compute device available.\n");
        return 0;
    }
    std::printf("[TEST] Dory2 v2.8 All-GPU Batched MoE Suite on GPU: %s (default_sg=%u, wave32_ctrl=%d)\n",
                vk.gpu_name.c_str(), vk.default_sg, (int)vk.can_force_wave32);

    auto p_route_w32 = vk.make_pipe(dory2_moe_route_spv, dory2_moe_route_spv_len, 7u, sizeof(Dory2MoeRoutePC), true);
    auto p_route_def = vk.make_pipe(dory2_moe_route_spv, dory2_moe_route_spv_len, 7u, sizeof(Dory2MoeRoutePC), false);
    auto p_s4_up     = vk.make_pipe(dory2_moe_gemm_s4_spv, dory2_moe_gemm_s4_spv_len, 5u, sizeof(Dory2MoeGemmPC), true);
    auto p_s4_dn     = vk.make_pipe(dory2_moe_gemm_s4_spv, dory2_moe_gemm_s4_spv_len, 5u, sizeof(Dory2MoeGemmPC), true);
    auto p_s8_up     = vk.make_pipe(dory2_moe_gemm_s8_spv, dory2_moe_gemm_s8_spv_len, 5u, sizeof(Dory2MoeGemmPC), true);
    auto p_s8_dn     = vk.make_pipe(dory2_moe_gemm_s8_spv, dory2_moe_gemm_s8_spv_len, 5u, sizeof(Dory2MoeGemmPC), true);

    // Part 1: Routing, Top-K, Histogram, Prefix Sum, Tile Schedule & Bijection (Wave32 + default/Wave64!)
    run_route_case(vk, p_route_w32, "dory24b_64E_top6_sig_bias_w32",   64, 256, 1024,  64,  6, true,  true,  true,  1.0f, 6.103515625e-5f, 0, 101);
    run_route_case(vk, p_route_def, "dory24b_64E_top6_sig_bias_defsg", 64, 256, 1024,  64,  6, true,  true,  true,  1.0f, 6.103515625e-5f, 0, 101);
    run_route_case(vk, p_route_w32, "dory13b_16E_top2_sig_scale25",  33, 384, 4096,  16,  2, true,  true,  true,  2.5f, 6.103515625e-5f, 0, 102);
    run_route_case(vk, p_route_w32, "softmax_48E_top4_bias_norm",    25, 256,  512,  48,  4, false, true,  true,  1.0f, 1e-12f,          0, 103);
    run_route_case(vk, p_route_w32, "softmax_32E_top4_nobias_unnorm",19, 128,  256,  32,  4, false, false, false, 1.75f,1e-12f,          0, 104);
    run_route_case(vk, p_route_w32, "exact_ties_smallest_idx",       11, 128,  256,  20,  5, true,  true,  true,  1.0f, 6.103515625e-5f, 1, 105);
    run_route_case(vk, p_route_w32, "extreme_underflow_eps_floor",    9, 128,  256,  16,  4, true,  false, true,  1.0f, 6.103515625e-5f, 2, 106);
    run_route_case(vk, p_route_w32, "skewed_multitile_37tok_exp5",   37, 128,  256,  16,  2, true,  true,  true,  1.0f, 6.103515625e-5f, 3, 107);
    run_route_case(vk, p_route_w32, "max_boundary_256E_top16",       17, 128,  256, 256, 16, true,  true,  true,  1.0f, 6.103515625e-5f, 0, 108);
    run_route_case(vk, p_route_w32, "single_token_B1_tail",           1, 256,  512,  64,  6, true,  true,  true,  1.0f, 6.103515625e-5f, 0, 109);

    // Part 2: End-to-End 6-Wave Indirect S4 MoE Forward (all nb regimes + K=512 half-warp + Dory2-24B 64E!)
    run_e2e_moe_case(vk, p_route_w32, p_s4_up, p_s4_dn, "s4_K512_halfwarp_skew_shared",  false, 21,  512,  512,  8, 2, true,  true,  true,  true,  1.0f, 6.103515625e-5f, true,  201);
    run_e2e_moe_case(vk, p_route_w32, p_s4_up, p_s4_dn, "s4_skew_multitile_35tok_nosh",  false, 35,  384,  256, 10, 3, true,  true,  true,  false, 2.0f, 6.103515625e-5f, true,  202);
    run_e2e_moe_case(vk, p_route_w32, p_s4_up, p_s4_dn, "s4_softmax_unnorm_B13",         false, 13,  256,  384, 16, 4, false, false, false, true,  1.5f, 1e-12f,          false, 203);
    run_e2e_moe_case(vk, p_route_w32, p_s4_up, p_s4_dn, "s4_B1_single_tok",              false,  1,  512,  256, 16, 4, true,  true,  true,  true,  1.0f, 6.103515625e-5f, false, 204);
    run_e2e_moe_case(vk, p_route_w32, p_s4_up, p_s4_dn, "s4_dory24b_shape_64E_top6_B64",   false, 64,  512,  512, 64, 6, true,  true,  true,  true,  1.0f, 6.103515625e-5f, false, 205);

    // Part 3: End-to-End 6-Wave Indirect S8 MoE Forward (nb=1..4 + K=256 half-warp + nb=5..8 + nb=9..16!)
    run_e2e_moe_case(vk, p_route_w32, p_s8_up, p_s8_dn, "s8_K256_halfwarp_skew_shared",  true,  23,  256,  256,  8, 2, true,  true,  true,  true,  1.0f, 6.103515625e-5f, true,  301);
    run_e2e_moe_case(vk, p_route_w32, p_s8_up, p_s8_dn, "s8_general_K384_multitile_nosh",true,  37,  384,  192, 12, 3, false, true,  true,  false, 1.25f,1e-12f,          true,  302);
    run_e2e_moe_case(vk, p_route_w32, p_s8_up, p_s8_dn, "s8_B1_single_tok",              true,   1,  256,  128, 16, 4, true,  false, true,  true,  1.0f, 6.103515625e-5f, false, 303);
    run_e2e_moe_case(vk, p_route_w32, p_s8_up, p_s8_dn, "s8_dory24b_64E_top6_B64",         true,  64,  256,  256, 64, 6, true,  true,  true,  true,  1.0f, 6.103515625e-5f, false, 304);

    // Part 4: 4 consecutive MoE layers in one single command buffer
    run_multilayer_single_cmdbuf_test(vk, p_route_w32, p_s4_up, p_s4_dn);

    vk.free_pipe(p_route_w32);
    vk.free_pipe(p_route_def);
    vk.free_pipe(p_s4_up);
    vk.free_pipe(p_s4_dn);
    vk.free_pipe(p_s8_up);
    vk.free_pipe(p_s8_dn);

    // Part 5: Full in-process DenseVulkanEngine 3-way A/B parity (All-GPU prefill vs CPU-ref prefill vs B=1 step!)
    run_engine_ab_parity_case("s8_s4_sh4_sig_shared",   1, 2, 2, true,  true,  401);
    run_engine_ab_parity_case("s8_s4_softmax_noshared", 1, 1, 2, false, false, 402);
    run_engine_ab_parity_case("s8_all_sig_shared",      1, 1, 1, true,  true,  403);

    std::printf("[PASS] test_dory2_moe_batch: all %d checks passed!\n", g_checks);
    return 0;
}
