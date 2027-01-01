// tests/test_dory2_kernels.cpp — ASan+UBSan FP64-reference + real Vulkan 1.2 GPU parity tests
// for BLACKADDER v2.4 Dory 2.0 shaders: dory2_gdp_step.comp, dory2_gdp_batch.comp, dory2_loop_ops.comp
// Exact ABI #54 verification across canonical Dory2.0-4B shapes and edge cases.
#include "embedded_spv.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static uint16_t f32_to_bf16_trunc(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, 4);
    return x;
}

static std::vector<uint32_t> pack_bf16_words(const std::vector<uint16_t>& vals, size_t pad_elem_off = 0) {
    size_t total = pad_elem_off + vals.size();
    std::vector<uint32_t> out((total + 1) / 2, 0u);
    for (size_t i = 0; i < vals.size(); ++i) {
        size_t e = pad_elem_off + i;
        if ((e & 1u) == 0u) out[e >> 1] |= (uint32_t)vals[i];
        else out[e >> 1] |= ((uint32_t)vals[i]) << 16;
    }
    return out;
}

// ============================================================================
// Exact Locked Push-Constant Structs (ABI #54 — 64 B each)
// ============================================================================
struct Dory2GdpPC {
    uint32_t mode;
    uint32_t lin_idx;
    uint32_t n_k_heads;
    uint32_t n_v_heads;
    uint32_t sk;
    uint32_t sv;
    uint32_t m_hh;
    uint32_t B;
    uint32_t a_off;
    uint32_t b_off;
    uint32_t ssm_a_off;
    uint32_t dtb_off;
    uint32_t norm_off;
    float    rms_eps;
    float    q_scale;
    uint32_t flags;
};
static_assert(sizeof(Dory2GdpPC) == 64, "Dory2GdpPC must be exactly 64 bytes");

struct Dory2LoopPC {
    uint32_t mode;
    uint32_t layer_idx;
    uint32_t B;
    uint32_t dim;
    uint32_t K;
    uint32_t off0;
    uint32_t off1;
    uint32_t off2;
    uint32_t norm_off;
    uint32_t x_off;
    uint32_t y_off;
    uint32_t out_off;
    float    eps;
    uint32_t flags;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(Dory2LoopPC) == 64, "Dory2LoopPC must be exactly 64 bytes");

// ============================================================================
// Exact FP64 Reference Implementations (matching dory2.cpp / models.h / ops.cpp)
// ============================================================================
namespace ref64 {

static inline double silu(double x) {
    return (x < -700.0) ? 0.0 : (x / (1.0 + std::exp(-x)));
}

static inline double sigmoid(double x) {
    return (x < -700.0) ? 0.0 : (1.0 / (1.0 + std::exp(-x)));
}

static inline double softplus(double x) {
    if (x > 20.0) return x;
    if (x < -80.0) return 0.0;
    return std::log1p(std::exp(x));
}

static inline double apply_act(double v, uint32_t act) {
    if (act == 1u) return silu(v);
    if (act == 2u) {
        double r = std::max(v, 0.0);
        return r * r;
    }
    return v;
}

static void gdp_sequence(
    uint32_t lin_idx, uint32_t n_k_heads, uint32_t n_v_heads,
    uint32_t sk, uint32_t sv, uint32_t m_hh, uint32_t B,
    const std::vector<float>& qkv,
    const std::vector<float>& z,
    const std::vector<float>& ab, uint32_t a_off, uint32_t b_off,
    const std::vector<float>& misc, uint32_t ssm_a_off, uint32_t dtb_off, uint32_t norm_off,
    double rms_eps, double q_scale, uint32_t flags,
    std::vector<double>& S,
    std::vector<float>& raw_out,
    std::vector<float>& final_out)
{
    const uint32_t gqa = n_v_heads / n_k_heads;
    const uint32_t kd = n_k_heads * sk;
    const uint32_t vd = n_v_heads * sv;
    const uint32_t conv_dim = m_hh * vd + (m_hh + 1u) * kd;
    const uint32_t group_size = vd / n_k_heads;

    raw_out.assign((size_t)B * vd, 0.0f);
    final_out.assign((size_t)B * vd, 0.0f);

    for (uint32_t hv = 0; hv < n_v_heads; ++hv) {
        uint32_t hk = hv / gqa;
        double ssm_a = (double)misc[ssm_a_off + hv];
        if ((flags & 1u) != 0u) ssm_a = -std::exp(ssm_a);
        double dtb = (double)misc[dtb_off + hv];
        size_t s_base = ((size_t)lin_idx * n_v_heads + hv) * sk * sv;

        for (uint32_t t = 0; t < B; ++t) {
            size_t qt = (size_t)t * conv_dim;
            double g0 = softplus((double)ab[a_off + (size_t)t * n_v_heads + hv] + dtb) * ssm_a;
            double decay0 = std::exp(g0);

            std::vector<double> qn(sk, 0.0);
            double qss = 0.0;
            size_t q_off = qt + (size_t)m_hh * vd + (size_t)m_hh * kd + (size_t)hk * sk;
            for (uint32_t r = 0; r < sk; ++r) qss += (double)qkv[q_off + r] * (double)qkv[q_off + r];
            double qinv = 1.0 / std::sqrt(qss + 1e-6) * q_scale;
            for (uint32_t r = 0; r < sk; ++r) qn[r] = (double)qkv[q_off + r] * qinv;

            for (uint32_t s = 0; s < m_hh; ++s) {
                double decay = (s == 0u) ? decay0 : 1.0;
                double beta = sigmoid((double)ab[b_off + ((size_t)t * m_hh + s) * n_v_heads + hv]);
                size_t v_off = qt + (size_t)s * vd + (size_t)hv * sv;
                size_t k_off = qt + (size_t)m_hh * vd + (size_t)s * kd + (size_t)hk * sk;

                std::vector<double> kn(sk, 0.0);
                double kss = 0.0;
                for (uint32_t r = 0; r < sk; ++r) kss += (double)qkv[k_off + r] * (double)qkv[k_off + r];
                double kinv = 1.0 / std::sqrt(kss + 1e-6);
                for (uint32_t r = 0; r < sk; ++r) kn[r] = (double)qkv[k_off + r] * kinv;

                for (uint32_t r = 0; r < sk; ++r)
                    for (uint32_t c = 0; c < sv; ++c)
                        S[s_base + (size_t)r * sv + c] *= decay;

                for (uint32_t c = 0; c < sv; ++c) {
                    double vp = 0.0;
                    for (uint32_t r = 0; r < sk; ++r) vp += S[s_base + (size_t)r * sv + c] * kn[r];
                    double delta = beta * ((double)qkv[v_off + c] - vp);
                    for (uint32_t r = 0; r < sk; ++r) S[s_base + (size_t)r * sv + c] += kn[r] * delta;
                    if (s + 1u == m_hh) {
                        double od = 0.0;
                        for (uint32_t r = 0; r < sk; ++r) od += S[s_base + (size_t)r * sv + c] * qn[r];
                        raw_out[(size_t)t * vd + (size_t)hv * sv + c] = (float)od;
                    }
                }
            }
        }
    }

    // Grouped RMSNorm AFTER silu(Z) (matches dory2.cpp:320-322!)
    for (uint32_t t = 0; t < B; ++t) {
        for (uint32_t g = 0; g < n_k_heads; ++g) {
            std::vector<double> tmp(group_size, 0.0);
            double ss = 0.0;
            for (uint32_t i = 0; i < group_size; ++i) {
                size_t idx = (size_t)t * vd + (size_t)g * group_size + i;
                double v = (double)raw_out[idx] * silu((double)z[idx]);
                tmp[i] = v;
                ss += v * v;
            }
            double inv_rms = 1.0 / std::sqrt(ss / (double)group_size + rms_eps);
            for (uint32_t i = 0; i < group_size; ++i) {
                size_t idx = (size_t)t * vd + (size_t)g * group_size + i;
                final_out[idx] = (float)(tmp[i] * inv_rms * (double)misc[norm_off + (size_t)g * group_size + i]);
            }
        }
    }
}

static void conv1d_silu_ref(
    uint32_t layer_idx, uint32_t B, uint32_t dim, uint32_t K,
    const std::vector<float>& X, uint32_t x_off,
    const std::vector<float>& misc, uint32_t w_off,
    std::vector<double>& conv_st,
    std::vector<float>& out, uint32_t out_off)
{
    uint32_t hist = K - 1u;
    size_t st_base = (size_t)layer_idx * hist * dim;
    for (uint32_t c = 0; c < dim; ++c) {
        for (uint32_t t = 0; t < B; ++t) {
            double x = (double)X[x_off + (size_t)t * dim + c];
            double acc = x * (double)misc[w_off + (size_t)c * K + hist];
            for (uint32_t j = 0; j < hist; ++j)
                acc += conv_st[st_base + (size_t)j * dim + c] * (double)misc[w_off + (size_t)c * K + j];
            for (uint32_t j = 0; j + 1u < hist; ++j)
                conv_st[st_base + (size_t)j * dim + c] = conv_st[st_base + (size_t)(j + 1u) * dim + c];
            conv_st[st_base + (size_t)(hist - 1u) * dim + c] = x;
            out[out_off + (size_t)t * dim + c] = (float)silu(acc);
        }
    }
}

} // namespace ref64

// ============================================================================
// Minimal Standalone Vulkan 1.2 Compute Harness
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
    bool can_force_wave32 = false;
    uint32_t default_subgroup_size = 32;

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
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) return false;

        uint32_t n_dev = 0;
        vkEnumeratePhysicalDevices(instance, &n_dev, nullptr);
        if (!n_dev) return false;
        std::vector<VkPhysicalDevice> devs(n_dev);
        vkEnumeratePhysicalDevices(instance, &n_dev, devs.data());

        // Prefer discrete GPU if present, else first GPU with compute queue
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

        // Query VK_EXT_subgroup_size_control for Wave32 compute pipelines (gemv_s8_off / gemv_s4_off)
        VkPhysicalDeviceSubgroupProperties sg_props{};
        sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceSubgroupSizeControlPropertiesEXT ssc_props{};
        ssc_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
        ssc_props.pNext = &sg_props;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &ssc_props;
        vkGetPhysicalDeviceProperties2(phys, &props2);
        default_subgroup_size = sg_props.subgroupSize;

        uint32_t n_ext = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &n_ext, nullptr);
        std::vector<VkExtensionProperties> exts(n_ext);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &n_ext, exts.data());
        bool has_ssc_ext = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0) {
                has_ssc_ext = true;
                break;
            }
        }

        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT ssc_feat{};
        ssc_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 feat2{};
        feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2.pNext = &ssc_feat;
        if (has_ssc_ext) {
            vkGetPhysicalDeviceFeatures2(phys, &feat2);
            if (ssc_feat.subgroupSizeControl && ssc_feat.computeFullSubgroups &&
                ssc_props.minSubgroupSize <= 32u && ssc_props.maxSubgroupSize >= 32u) {
                can_force_wave32 = true;
            }
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        std::vector<const char*> enabled_exts;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT enable_ssc{};
        if (can_force_wave32) {
            enabled_exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
            enable_ssc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
            enable_ssc.subgroupSizeControl = VK_TRUE;
            enable_ssc.computeFullSubgroups = VK_TRUE;
            dci.pNext = &enable_ssc;
            dci.enabledExtensionCount = (uint32_t)enabled_exts.size();
            dci.ppEnabledExtensionNames = enabled_exts.data();
        }
        if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) return false;
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = qfam;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        return vkCreateCommandPool(dev, &cpci, nullptr, &pool) == VK_SUCCESS;
    }

    uint32_t find_mem(uint32_t type_bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i)
            if ((type_bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & req) == req))
                return i;
        std::fprintf(stderr, "No suitable Vulkan memory type\n");
        std::exit(1);
    }

    Buf make_buf(VkDeviceSize sz) {
        Buf b{};
        b.size = std::max<VkDeviceSize>(sz, 16);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = b.size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(dev, &bci, nullptr, &b.buf) == VK_SUCCESS, "vkCreateBuffer");
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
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

    Pipe make_pipe(const unsigned char* spv, size_t spv_len, uint32_t n_bind, uint32_t pc_bytes, bool require_wave32 = false) {
        Pipe p{};
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv_len;
        smci.pCode = reinterpret_cast<const uint32_t*>(spv);
        VkShaderModule sm = VK_NULL_HANDLE;
        check(vkCreateShaderModule(dev, &smci, nullptr, &sm) == VK_SUCCESS, "vkCreateShaderModule");

        std::vector<VkDescriptorSetLayoutBinding> binds(n_bind);
        for (uint32_t i = 0; i < n_bind; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = n_bind;
        dslci.pBindings = binds.data();
        check(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &p.dsl) == VK_SUCCESS, "dsl");

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &p.dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(dev, &plci, nullptr, &p.pl) == VK_SUCCESS, "pl");

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT rss{};
        rss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
        rss.requiredSubgroupSize = 32u;

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        if (require_wave32 && can_force_wave32) {
            cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
            cpci.stage.pNext = &rss;
        }
        cpci.layout = p.pl;
        check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe) == VK_SUCCESS, "pipe");
        vkDestroyShaderModule(dev, sm, nullptr);

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n_bind};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &ps;
        check(vkCreateDescriptorPool(dev, &dpci, nullptr, &p.dpool) == VK_SUCCESS, "dpool");

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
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
            writes[i] = {};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = p.ds;
            writes[i].dstBinding = (uint32_t)i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(dev, (uint32_t)writes.size(), writes.data(), 0, nullptr);
    }

    void dispatch_sync(Pipe& p, const void* pc, uint32_t pc_bytes, uint32_t gx, uint32_t gy, uint32_t gz) {
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        check(vkAllocateCommandBuffers(dev, &cbai, &cb) == VK_SUCCESS, "alloc cb");
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &p.ds, 0, nullptr);
        vkCmdPushConstants(cb, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
        vkCmdDispatch(cb, gx, gy, gz);
        vkEndCommandBuffer(cb);

        VkFence fence = VK_NULL_HANDLE;
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        vkCreateFence(dev, &fci, nullptr, &fence);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        check(vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS, "submit");
        check(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS, "wait fence");
        vkDestroyFence(dev, fence, nullptr);
        vkFreeCommandBuffers(dev, pool, 1, &cb);
    }

    void free_pipe(Pipe& p) {
        if (p.dpool) vkDestroyDescriptorPool(dev, p.dpool, nullptr);
        if (p.pipe) vkDestroyPipeline(dev, p.pipe, nullptr);
        if (p.pl) vkDestroyPipelineLayout(dev, p.pl, nullptr);
        if (p.dsl) vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr);
        p = {};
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

static void run_gdp_case(VkCtx& vk, VkCtx::Pipe& pipe, const char* label,
                         uint32_t n_lin, uint32_t lin_idx,
                         uint32_t hk, uint32_t hv, uint32_t sk, uint32_t sv, uint32_t m_hh, uint32_t B,
                         uint32_t flags, bool zero_qk, bool extreme_logits, uint32_t seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::uniform_real_distribution<float> alog_d(-2.5f, -0.3f);

    const uint32_t kd = hk * sk;
    const uint32_t vd = hv * sv;
    const uint32_t conv_dim = m_hh * vd + (m_hh + 1u) * kd;
    const size_t st_total = (size_t)n_lin * hv * sk * sv;

    std::vector<float> S_init(st_total, 0.0f);
    for (auto& x : S_init) x = u(rng) * 0.15f;
    std::vector<double> S_ref(S_init.begin(), S_init.end());

    std::vector<float> qkv((size_t)B * conv_dim, 0.0f);
    if (!zero_qk) {
        for (auto& x : qkv) x = u(rng) * 0.6f;
    } else {
        // Keep v non-zero while q, k are exact zeros (tests eps=1e-6 stability)
        for (uint32_t t = 0; t < B; ++t)
            for (uint32_t i = 0; i < m_hh * vd; ++i)
                qkv[(size_t)t * conv_dim + i] = u(rng) * 0.5f;
    }

    std::vector<float> z((size_t)B * vd);
    for (auto& x : z) x = extreme_logits ? (u(rng) > 0 ? 120.0f : -120.0f) : u(rng) * 1.5f;

    const uint32_t a_off = 17u;
    const uint32_t b_off = a_off + B * hv + 13u;
    std::vector<float> ab(b_off + (size_t)B * m_hh * hv, 0.0f);
    for (size_t i = 0; i < (size_t)B * hv; ++i)
        ab[a_off + i] = extreme_logits ? (i % 2 ? 40.0f : -120.0f) : u(rng) * 2.0f;
    for (size_t i = 0; i < (size_t)B * m_hh * hv; ++i)
        ab[b_off + i] = extreme_logits ? (i % 2 ? 120.0f : -120.0f) : u(rng) * 2.5f;

    const uint32_t ssm_a_off = 5u;
    const uint32_t dtb_off = ssm_a_off + hv + 7u;
    const uint32_t norm_off = dtb_off + hv + 11u;
    std::vector<float> misc(norm_off + vd, 0.0f);
    for (uint32_t i = 0; i < hv; ++i) {
        float al = alog_d(rng);
        misc[ssm_a_off + i] = (flags & 1u) ? al : -std::exp(al);
        misc[dtb_off + i] = u(rng) * 0.5f;
    }
    for (uint32_t i = 0; i < vd; ++i) misc[norm_off + i] = 0.75f + 0.5f * u(rng);

    const float rms_eps = 1e-5f;
    const float q_scale = 1.0f / std::sqrt((float)sk);
    std::vector<float> raw_ref, final_ref;
    ref64::gdp_sequence(lin_idx, hk, hv, sk, sv, m_hh, B, qkv, z, ab, a_off, b_off,
                        misc, ssm_a_off, dtb_off, norm_off, rms_eps, q_scale, flags,
                        S_ref, raw_ref, final_ref);

    auto bS = vk.make_buf(st_total * 4);
    auto bQKV = vk.make_buf(qkv.size() * 4);
    auto bZ = vk.make_buf(z.size() * 4);
    auto bAB = vk.make_buf(ab.size() * 4);
    auto bM = vk.make_buf(misc.size() * 4);
    auto bOut = vk.make_buf((size_t)B * vd * 4);
    upload(bS, S_init);
    upload(bQKV, qkv);
    upload(bZ, z);
    upload(bAB, ab);
    upload(bM, misc);
    vk.bind_bufs(pipe, {&bS, &bQKV, &bZ, &bAB, &bM, &bOut});

    Dory2GdpPC pc{0u, lin_idx, hk, hv, sk, sv, m_hh, B, a_off, b_off, ssm_a_off, dtb_off, norm_off, rms_eps, q_scale, flags};
    vk.dispatch_sync(pipe, &pc, sizeof(pc), hv, 1u, 1u);
    auto raw_gpu = download<float>(bOut, (size_t)B * vd);
    auto S_gpu = download<float>(bS, st_total);

    double raw_err = max_abs_diff(raw_gpu, raw_ref);
    std::vector<float> S_ref_f(S_ref.begin(), S_ref.end());
    double st_err = max_abs_diff(S_gpu, S_ref_f);

    // mode 1: grouped RMSNorm AFTER silu(Z)
    pc.mode = 1u;
    vk.dispatch_sync(pipe, &pc, sizeof(pc), hk, B, 1u);
    auto final_gpu = download<float>(bOut, (size_t)B * vd);
    double fin_err = max_abs_diff(final_gpu, final_ref);
    double fin_rel = max_rel_diff(final_gpu, final_ref);

    // Also verify negative-control: wrong order (rmsnorm BEFORE silu(Z)) must NOT match
    if (!zero_qk && !extreme_logits && B == 1 && hv == 96) {
        std::vector<float> wrong(final_ref.size(), 0.0f);
        uint32_t gs = vd / hk;
        for (uint32_t g = 0; g < hk; ++g) {
            double ss = 0.0;
            for (uint32_t i = 0; i < gs; ++i) {
                double v = (double)raw_ref[g * gs + i];
                ss += v * v;
            }
            double inv = 1.0 / std::sqrt(ss / (double)gs + rms_eps);
            for (uint32_t i = 0; i < gs; ++i) {
                size_t idx = g * gs + i;
                wrong[idx] = (float)((double)raw_ref[idx] * inv * (double)misc[norm_off + idx] * ref64::silu((double)z[idx]));
            }
        }
        double wrong_err = max_abs_diff(final_gpu, wrong);
        check(wrong_err > 1e-2, "negative control: silu(Z) before grouped RMSNorm must differ");
    }

    std::printf("[GDP] %-34s raw_err=%.2e st_err=%.2e fin_err=%.2e fin_rel=%.2e\n",
                label, raw_err, st_err, fin_err, fin_rel);
    check(raw_err < 1e-4, label);
    check(st_err  < 1e-4, label);
    check(fin_err < 1e-3 && fin_rel < 1e-4, label);

    vk.free_buf(bS); vk.free_buf(bQKV); vk.free_buf(bZ);
    vk.free_buf(bAB); vk.free_buf(bM); vk.free_buf(bOut);
}

static void run_loop_ops_tests(VkCtx& vk, VkCtx::Pipe& pipe) {
    std::mt19937 rng(20261222u);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    // 1. mode=0 conv1d_silu: canonical dim=11264, K=4, B=1 and B=7, plus generic K=3/5 & in-place Out==X
    for (int tc = 0; tc < 3; ++tc) {
        const uint32_t n_lin = 2, li = 1;
        const uint32_t dim = (tc == 2) ? 517u : 11264u;
        const uint32_t K = (tc == 2) ? 5u : 4u;
        const uint32_t B = (tc == 0) ? 1u : (tc == 1 ? 7u : 5u);
        const uint32_t w_off = 9u;
        const uint32_t x_off = (tc == 1) ? 13u : 0u;
        const uint32_t out_off = x_off;
        const uint32_t hist = K - 1u;

        std::vector<float> X(x_off + (size_t)B * dim, 0.0f);
        for (size_t i = x_off; i < X.size(); ++i) X[i] = u(rng) * 1.2f;
        std::vector<float> misc(w_off + (size_t)dim * K, 0.0f);
        for (size_t i = w_off; i < misc.size(); ++i) misc[i] = u(rng) * 0.6f;
        std::vector<float> st_init((size_t)n_lin * hist * dim, 0.0f);
        for (auto& v : st_init) v = u(rng) * 0.5f;
        std::vector<double> st_ref(st_init.begin(), st_init.end());
        std::vector<float> out_ref(out_off + (size_t)B * dim, 0.0f);
        ref64::conv1d_silu_ref(li, B, dim, K, X, x_off, misc, w_off, st_ref, out_ref, out_off);

        auto bX = vk.make_buf(X.size() * 4);
        auto bY = vk.make_buf(16);
        auto bA = vk.make_buf(16);
        auto bM = vk.make_buf(misc.size() * 4);
        auto bC = vk.make_buf(st_init.size() * 4);
        auto bW = vk.make_buf(16);
        auto bO = vk.make_buf(out_ref.size() * 4);
        upload(bX, X); upload(bM, misc); upload(bC, st_init);
        bool inplace = (tc == 1);
        vk.bind_bufs(pipe, {&bX, &bY, &bA, &bM, &bC, &bW, inplace ? &bX : &bO});

        Dory2LoopPC pc{0u, li, B, dim, K, w_off, 0u, 0u, 0u, x_off, 0u, out_off, 0.0f, 0u, 0u, 0u};
        vk.dispatch_sync(pipe, &pc, sizeof(pc), (dim + 255u) / 256u, 1u, 1u);
        auto out_gpu = download<float>(inplace ? bX : bO, out_ref.size());
        auto st_gpu = download<float>(bC, st_init.size());
        std::vector<float> out_g(out_gpu.begin() + out_off, out_gpu.end());
        std::vector<float> out_r(out_ref.begin() + out_off, out_ref.end());
        std::vector<float> st_rf(st_ref.begin(), st_ref.end());
        double oerr = max_abs_diff(out_g, out_r);
        double serr = max_abs_diff(st_gpu, st_rf);
        std::printf("[LOOP] conv1d_silu dim=%u K=%u B=%u inplace=%d out_err=%.2e st_err=%.2e\n",
                    dim, K, B, (int)inplace, oerr, serr);
        check(oerr < 1e-5 && serr < 1e-6, "conv1d_silu parity");
        vk.free_buf(bX); vk.free_buf(bY); vk.free_buf(bA); vk.free_buf(bM);
        vk.free_buf(bC); vk.free_buf(bW); vk.free_buf(bO);
    }

    // 2. mode=1 rmsnorm_film (flags=0,1,3 across H=3072 canonical, H=2048/4096 aligned, H=517 odd, H=4608 >4096; in-place Out==X!)
    for (uint32_t H : {3072u, 2048u, 4096u, 517u, 4608u}) {
        const uint32_t B = (H == 3072u) ? 4u : 2u;
        const uint32_t norm_off = 5u, g_off = 3u, b_off = g_off + H + 7u, m_off = b_off + H + 11u;
        std::vector<float> X((size_t)B * H), Y((size_t)B * H), Aux(m_off + H), misc(norm_off + H);
        for (auto& v : X) v = u(rng) * 2.0f;
        for (auto& v : Y) v = u(rng) * 1.5f;
        for (auto& v : Aux) v = u(rng) * 0.8f;
        for (auto& v : misc) v = 0.5f + 0.5f * u(rng);
        for (uint32_t flags : {0u, 1u, 3u}) {
            std::vector<float> ref((size_t)B * H);
            for (uint32_t b = 0; b < B; ++b) {
                double ss = 0.0;
                for (uint32_t i = 0; i < H; ++i) ss += (double)X[b * H + i] * (double)X[b * H + i];
                double inv = 1.0 / std::sqrt(ss / (double)H + 1e-5);
                for (uint32_t i = 0; i < H; ++i) {
                    double val = (double)X[b * H + i] * inv * (double)misc[norm_off + i];
                    if (flags & 1u) val = val * (1.0 + (double)Aux[g_off + i]) + (double)Aux[b_off + i];
                    if (flags & 2u) val += (double)Y[b * H + i] * (double)Aux[m_off + i];
                    ref[b * H + i] = (float)val;
                }
            }
            auto bX = vk.make_buf(X.size() * 4), bY = vk.make_buf(Y.size() * 4);
            auto bA = vk.make_buf(Aux.size() * 4), bM = vk.make_buf(misc.size() * 4);
            auto bC = vk.make_buf(16), bW = vk.make_buf(16);
            upload(bX, X); upload(bY, Y); upload(bA, Aux); upload(bM, misc);
            vk.bind_bufs(pipe, {&bX, &bY, &bA, &bM, &bC, &bW, &bX}); // in-place!
            Dory2LoopPC pc{1u, 0u, B, H, 0u, g_off, b_off, m_off, norm_off, 0u, 0u, 0u, 1e-5f, flags, 0u, 0u};
            vk.dispatch_sync(pipe, &pc, sizeof(pc), B, 1u, 1u);
            auto got = download<float>(bX, ref.size());
            double err = max_abs_diff(got, ref);
            std::printf("[LOOP] rmsnorm_film H=%u B=%u flags=%u (in-place) max_err=%.2e\n", H, B, flags, err);
            check(err < 1e-4, "rmsnorm_film parity");
            vk.free_buf(bX); vk.free_buf(bY); vk.free_buf(bA); vk.free_buf(bM); vk.free_buf(bC); vk.free_buf(bW);
        }
    }

    // 2b. mode=7 fused res_norm (flags=0,1,2,3 across H=3072 canonical, H=2048/4096 aligned, H=517 odd, H=4608 >4096; B=1 & B=5)
    for (uint32_t H : {3072u, 2048u, 4096u, 517u, 4608u}) {
        for (uint32_t B : {1u, 5u}) {
            if (H != 3072u && B == 5u) continue;
            const uint32_t norm_off = 5u, g_off = 3u, gm_off = g_off + H + 7u, bt_off = gm_off + H + 9u;
            std::vector<float> X((size_t)B * H), Y((size_t)B * H), Aux(bt_off + H), misc(norm_off + H);
            for (auto& v : X) v = u(rng) * 1.8f;
            for (auto& v : Y) v = u(rng) * 1.4f;
            for (auto& v : Aux) v = u(rng) * 0.7f;
            for (auto& v : misc) v = 0.5f + 0.5f * u(rng);
            for (uint32_t flags : {0u, 1u, 2u, 3u}) {
                std::vector<float> x_ref((size_t)B * H), o_ref((size_t)B * H);
                for (uint32_t b = 0; b < B; ++b) {
                    double ss = 0.0;
                    for (uint32_t i = 0; i < H; ++i) {
                        double g = (flags & 1u) ? (1.0 + (double)Aux[g_off + i]) : 1.0;
                        double xv = (double)X[b * H + i] + (double)Y[b * H + i] * g;
                        x_ref[b * H + i] = (float)xv;
                        ss += xv * xv;
                    }
                    double inv = 1.0 / std::sqrt(ss / (double)H + 1e-5);
                    for (uint32_t i = 0; i < H; ++i) {
                        double val = (double)x_ref[b * H + i] * inv * (double)misc[norm_off + i];
                        if (flags & 2u) val = val * (1.0 + (double)Aux[gm_off + i]) + (double)Aux[bt_off + i];
                        o_ref[b * H + i] = (float)val;
                    }
                }
                auto bX = vk.make_buf(X.size() * 4), bY = vk.make_buf(Y.size() * 4);
                auto bA = vk.make_buf(Aux.size() * 4), bM = vk.make_buf(misc.size() * 4);
                auto bC = vk.make_buf(16), bW = vk.make_buf(16), bO = vk.make_buf(X.size() * 4);
                upload(bX, X); upload(bY, Y); upload(bA, Aux); upload(bM, misc);
                vk.bind_bufs(pipe, {&bX, &bY, &bA, &bM, &bC, &bW, &bO});
                Dory2LoopPC pc{7u, 0u, B, H, 0u, g_off, gm_off, bt_off, norm_off, 0u, 0u, 0u, 1e-5f, flags, 0u, 0u};
                vk.dispatch_sync(pipe, &pc, sizeof(pc), B, 1u, 1u);
                auto got_x = download<float>(bX, x_ref.size());
                auto got_o = download<float>(bO, o_ref.size());
                double xerr = max_abs_diff(got_x, x_ref);
                double oerr = max_abs_diff(got_o, o_ref);
                std::printf("[LOOP] res_norm H=%u B=%u flags=%u x_err=%.2e o_err=%.2e\n", H, B, flags, xerr, oerr);
                check(xerr < 1e-5 && oerr < 1e-4, "res_norm parity");
                vk.free_buf(bX); vk.free_buf(bY); vk.free_buf(bA); vk.free_buf(bM); vk.free_buf(bC); vk.free_buf(bW); vk.free_buf(bO);
            }
        }
    }

    // 3. mode=2 residual_post_gate (in-place), mode=3 adapter_gate_mul, mode=4 bias_act (id/silu/relu2)
    {
        const uint32_t B = 5, H = 3072, R = 256;
        std::vector<float> X((size_t)B * H), Y((size_t)B * H), Aux(H + 16), misc(H + 16);
        for (auto& v : X) v = u(rng) * 1.5f;
        for (auto& v : Y) v = u(rng) * 1.5f;
        for (auto& v : Aux) v = u(rng) * 0.9f;
        for (auto& v : misc) v = u(rng) * 0.7f;
        auto bX = vk.make_buf(X.size() * 4), bY = vk.make_buf(Y.size() * 4);
        auto bA = vk.make_buf(Aux.size() * 4), bM = vk.make_buf(misc.size() * 4);
        auto bC = vk.make_buf(16), bW = vk.make_buf(16), bO = vk.make_buf(X.size() * 4);
        upload(bY, Y); upload(bA, Aux); upload(bM, misc);

        for (uint32_t fg : {0u, 1u}) {
            upload(bX, X);
            vk.bind_bufs(pipe, {&bX, &bY, &bA, &bM, &bC, &bW, &bX}); // in-place
            Dory2LoopPC pc{2u, 0u, B, H, 0u, 7u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f, fg, 0u, 0u};
            vk.dispatch_sync(pipe, &pc, sizeof(pc), (B * H + 255u) / 256u, 1u, 1u);
            auto got = download<float>(bX, (size_t)B * H);
            std::vector<float> ref((size_t)B * H);
            for (uint32_t idx = 0; idx < B * H; ++idx) {
                double g = fg ? (1.0 + (double)Aux[7u + (idx % H)]) : 1.0;
                ref[idx] = (float)((double)X[idx] + (double)Y[idx] * g);
            }
            double err = max_abs_diff(got, ref);
            std::printf("[LOOP] residual_post_gate flags=%u max_err=%.2e\n", fg, err);
            check(err < 1e-5, "residual_post_gate parity");
        }

        upload(bX, X);
        vk.bind_bufs(pipe, {&bX, &bY, &bA, &bM, &bC, &bW, &bO});
        Dory2LoopPC pc3{3u, 0u, B, R, 0u, 3u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 0u, 0u, 0u};
        vk.dispatch_sync(pipe, &pc3, sizeof(pc3), (B * R + 255u) / 256u, 1u, 1u);
        auto got3 = download<float>(bO, (size_t)B * R);
        std::vector<float> ref3((size_t)B * R);
        for (uint32_t idx = 0; idx < B * R; ++idx) ref3[idx] = (float)((double)X[idx] * (double)Aux[3u + (idx % R)]);
        double err3 = max_abs_diff(got3, ref3);
        std::printf("[LOOP] adapter_gate_mul R=%u B=%u max_err=%.2e\n", R, B, err3);
        check(err3 < 1e-5, "adapter_gate_mul parity");

        for (uint32_t act : {0u, 1u, 2u}) {
            uint32_t f4 = 1u | (act << 1u);
            Dory2LoopPC pc4{4u, 0u, B, H, 0u, 5u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f, f4, 0u, 0u};
            vk.dispatch_sync(pipe, &pc4, sizeof(pc4), (B * H + 255u) / 256u, 1u, 1u);
            auto got4 = download<float>(bO, (size_t)B * H);
            std::vector<float> ref4((size_t)B * H);
            for (uint32_t idx = 0; idx < B * H; ++idx)
                ref4[idx] = (float)ref64::apply_act((double)X[idx] + (double)misc[5u + (idx % H)], act);
            double err4 = max_abs_diff(got4, ref4);
            std::printf("[LOOP] bias_act act=%u max_err=%.2e\n", act, err4);
            check(err4 < 1e-5, "bias_act parity");
        }

        // 4. mode=5 exit_blend (unfused flags=0/1 and fused state_update.bias flags=2/3, B=1 & B=5, in-place Out==X!)
        uint32_t su_off = 2u, eg_off = su_off + B * H + 9u, sa_off = 11u, su_bias_off = sa_off + H + 7u;
        std::vector<float> Aux5(eg_off + H, 0.0f), misc5(su_bias_off + H, 0.0f);
        for (auto& v : Aux5) v = u(rng) * 2.0f;
        for (auto& v : misc5) v = u(rng) * 1.5f;
        auto bA5 = vk.make_buf(Aux5.size() * 4), bM5 = vk.make_buf(misc5.size() * 4);
        upload(bA5, Aux5); upload(bM5, misc5);
        for (uint32_t testB : {1u, B}) {
            for (uint32_t fg : {0u, 1u, 2u, 3u}) {
                upload(bX, X);
                vk.bind_bufs(pipe, {&bX, &bY, &bA5, &bM5, &bC, &bW, &bX}); // in-place
                Dory2LoopPC pc5{5u, 0u, testB, H, 0u, su_off, eg_off, sa_off,
                                (fg & 2u) ? su_bias_off : 0u, 0u, 0u, 0u, 0.0f, fg, 0u, 0u};
                vk.dispatch_sync(pipe, &pc5, sizeof(pc5), (testB * H + 255u) / 256u, 1u, 1u);
                auto got5 = download<float>(bX, (size_t)testB * H);
                std::vector<float> ref5((size_t)testB * H);
                for (uint32_t idx = 0; idx < testB * H; ++idx) {
                    uint32_t i = idx % H;
                    double su = (double)Aux5[su_off + idx] + ((fg & 2u) ? (double)misc5[su_bias_off + i] : 0.0);
                    double beta = ref64::sigmoid(su) * ref64::softplus((double)misc5[sa_off + i]);
                    double ns = (double)X[idx] + beta * ((double)Y[idx] - (double)X[idx]);
                    double g = (double)Aux5[eg_off + i] + ((fg & 1u) ? 1.0 : 0.0);
                    ref5[idx] = (float)((double)X[idx] + (ns - (double)X[idx]) * g);
                }
                double err5 = max_abs_diff(got5, ref5);
                std::printf("[LOOP] exit_blend B=%u flags=%u (in-place) max_err=%.2e\n", testB, fg, err5);
                check(err5 < 1e-5, "exit_blend parity");
            }
        }
        vk.free_buf(bA5); vk.free_buf(bM5);
        vk.free_buf(bX); vk.free_buf(bY); vk.free_buf(bA); vk.free_buf(bM); vk.free_buf(bC); vk.free_buf(bW); vk.free_buf(bO);
    }

    // 5. mode=6 bf16_linear: aligned even K (256x3072), odd K & odd start (7x33), bias+silu, flags&8 accumulate
    struct BfCase { const char* name; uint32_t B, M, K, pad_elem, flags; };
    const BfCase cases[] = {
        {"even_cond_256x512_bias_silu", 1u, 256u, 512u, 0u, 1u | (1u << 1)},
        {"even_adapter_down_256x3072_b4", 4u, 256u, 3072u, 6u, 0u},
        {"even_adapter_up_3072x256_accum", 3u, 3072u, 256u, 4u, 8u},
        {"odd_M7_K33_pad3_bias_relu2", 3u, 7u, 33u, 3u, 1u | (2u << 1)},
        {"odd_M5_K17_pad1_accum", 2u, 5u, 17u, 1u, 8u},
    };
    for (const auto& tc : cases) {
        std::vector<float> X((size_t)tc.B * tc.K);
        for (auto& v : X) v = u(rng) * 0.5f;
        std::vector<uint16_t> W16((size_t)tc.M * tc.K);
        for (auto& v : W16) v = f32_to_bf16_trunc(u(rng) * 0.25f);
        auto packed = pack_bf16_words(W16, tc.pad_elem);
        std::vector<float> misc(tc.M + 10u, 0.0f);
        for (uint32_t m = 0; m < tc.M; ++m) misc[5u + m] = u(rng) * 0.3f;
        std::vector<float> out_init((size_t)tc.B * tc.M, 0.0f);
        if (tc.flags & 8u) for (auto& v : out_init) v = u(rng) * 0.4f;

        // If pad_elem is odd, pass word base = 0 and check; if even, pass word base = pad_elem/2!
        // Note ABI #54: off0 is uint32 word offset, so even row starts verify off0>0 addressing!
        uint32_t word_off = 0u;
        if ((tc.pad_elem & 1u) == 0u) {
            word_off = tc.pad_elem / 2u;
        }
        std::vector<float> ref = out_init;
        for (uint32_t b = 0; b < tc.B; ++b) {
            for (uint32_t m = 0; m < tc.M; ++m) {
                double acc = 0.0;
                for (uint32_t k = 0; k < tc.K; ++k) {
                    acc += (double)bf16_to_f32(W16[(size_t)m * tc.K + k]) * (double)X[(size_t)b * tc.K + k];
                }
                if (tc.flags & 1u) acc += (double)misc[5u + m];
                double val = ref64::apply_act(acc, (tc.flags >> 1u) & 3u);
                if (tc.flags & 8u) ref[(size_t)b * tc.M + m] = (float)((double)out_init[(size_t)b * tc.M + m] + val);
                else ref[(size_t)b * tc.M + m] = (float)val;
            }
        }
        // Only run odd pad_elem=0 on GPU since ABI off0 is word-aligned; odd K STILL tests odd row starts!
        if ((tc.pad_elem & 1u) != 0u) {
            packed = pack_bf16_words(W16, 0u);
            word_off = 0u;
        }

        auto bX = vk.make_buf(X.size() * 4), bY = vk.make_buf(16), bA = vk.make_buf(16);
        auto bM = vk.make_buf(misc.size() * 4), bC = vk.make_buf(16);
        auto bW = vk.make_buf(packed.size() * 4), bO = vk.make_buf(out_init.size() * 4);
        upload(bX, X); upload(bM, misc); upload(bW, packed); upload(bO, out_init);
        vk.bind_bufs(pipe, {&bX, &bY, &bA, &bM, &bC, &bW, &bO});

        Dory2LoopPC pc{6u, 0u, tc.B, tc.M, tc.K, word_off, 5u, 0u, 0u, 0u, 0u, 0u, 0.0f, tc.flags, 0u, 0u};
        vk.dispatch_sync(pipe, &pc, sizeof(pc), (tc.M + 3u) / 4u, tc.B, 1u);
        auto got = download<float>(bO, ref.size());
        double err = max_abs_diff(got, ref);
        double rel = max_rel_diff(got, ref);
        std::printf("[LOOP] bf16_linear %-32s err=%.2e rel=%.2e\n", tc.name, err, rel);
        check(err < 1e-4 && rel < 1e-5, tc.name);
        vk.free_buf(bX); vk.free_buf(bY); vk.free_buf(bA); vk.free_buf(bM);
        vk.free_buf(bC); vk.free_buf(bW); vk.free_buf(bO);
    }
}

static uint16_t f32_to_fp16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) u = sign;
        else {
            float f = std::ldexp((float)mant, -24);
            return (h & 0x8000u) ? -f : f;
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

struct GemvPC {
    uint32_t q_off_u4;
    uint32_t s_off_f32;
    uint32_t x_off_v4;
    uint32_t y_off_f32;
    uint32_t M;
    uint32_t K;
    uint32_t add_mode;
    float    scale_out;
};
static_assert(sizeof(GemvPC) == 32, "GemvPC must be exactly 32 bytes");

static void run_gemv_s8_s4_tests(VkCtx& vk) {
    if (!vk.can_force_wave32 && vk.default_subgroup_size != 32u) {
        std::printf("[GEMV] Skipping Wave32 S8/S4 parity (subgroup_size=%u, no subgroup_size_control)\n",
                    vk.default_subgroup_size);
        return;
    }

    auto p_s8 = vk.make_pipe(gemv_s8_off_spv, gemv_s8_off_spv_len, 4u, sizeof(GemvPC), true);
    auto p_s4 = vk.make_pipe(gemv_s4_off_spv, gemv_s4_off_spv_len, 4u, sizeof(GemvPC), true);
    std::mt19937 rng(20261228u);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::uniform_int_distribution<int> ui8(-127, 127);
    std::uniform_int_distribution<int> ui4(0, 15);

    struct GemvCase { const char* name; uint32_t M, K, add_mode; float scale_out; uint32_t q_off, s_off, x_off, y_off; };

    // 1. gemv_s8_off parity: half-warp K=256, phase-rotated K=3072, unrotated K=128, tail M%4!=0, add_mode=0/1/2
    const GemvCase s8_cases[] = {
        {"s8_hw_K256_M3072_add",     3072u,  256u, 1u, 1.0f, 4u, 2u, 3u, 5u},
        {"s8_hw_K256_M259_tail_r2",   259u,  256u, 2u, 0.5f, 2u, 1u, 1u, 3u},
        {"s8_p32_K3072_M256_store",   256u, 3072u, 0u, 1.0f, 8u, 4u, 2u, 7u},
        {"s8_p32_K3072_M259_tail_r2", 259u, 3072u, 2u, 1.0f, 0u, 0u, 0u, 0u},
        {"s8_p32_K3072_M96_add",       96u, 3072u, 1u, 0.75f, 4u, 2u, 4u, 9u},
        {"s8_small_K128_M131_tail",   131u,  128u, 0u, 1.0f, 3u, 1u, 2u, 4u},
    };
    for (const auto& tc : s8_cases) {
        const uint32_t num_g16 = tc.K >> 4u;
        const uint32_t num_sc  = tc.K >> 5u;
        const uint32_t num_sw  = (num_sc + 1u) >> 1u;

        std::vector<uint32_t> q_words(((size_t)tc.q_off + (size_t)tc.M * num_g16) * 4u, 0u);
        std::vector<uint32_t> s_words((size_t)tc.s_off + (size_t)tc.M * num_sw, 0u);
        std::vector<int8_t>   q_raw((size_t)tc.M * tc.K, 0);
        std::vector<float>    s_f32((size_t)tc.M * num_sc, 0.0f);
        for (uint32_t r = 0; r < tc.M; ++r) {
            for (uint32_t g = 0; g < num_g16; ++g) {
                size_t wbase = ((size_t)tc.q_off + (size_t)r * num_g16 + g) * 4u;
                for (uint32_t w = 0; w < 4u; ++w) {
                    uint32_t packed = 0u;
                    for (uint32_t b = 0; b < 4u; ++b) {
                        int8_t qv = (int8_t)ui8(rng);
                        q_raw[(size_t)r * tc.K + g * 16u + w * 4u + b] = qv;
                        packed |= ((uint32_t)(uint8_t)qv) << (b * 8u);
                    }
                    q_words[wbase + w] = packed;
                }
            }
            for (uint32_t si = 0; si < num_sc; ++si) {
                uint16_t h = f32_to_fp16(0.005f + 0.02f * std::fabs(uf(rng)));
                s_f32[(size_t)r * num_sc + si] = fp16_to_f32(h);
                size_t swi = (size_t)tc.s_off + (size_t)r * num_sw + (si >> 1u);
                if ((si & 1u) == 0u) s_words[swi] |= (uint32_t)h;
                else                 s_words[swi] |= ((uint32_t)h) << 16u;
            }
        }
        std::vector<float> X((size_t)tc.x_off * 4u + tc.K, 0.0f);
        for (uint32_t k = 0; k < tc.K; ++k) X[(size_t)tc.x_off * 4u + k] = uf(rng) * 0.8f;
        std::vector<float> Y_init((size_t)tc.y_off + tc.M, 0.0f);
        for (auto& v : Y_init) v = uf(rng) * 1.5f;

        std::vector<float> ref = Y_init;
        for (uint32_t r = 0; r < tc.M; ++r) {
            double acc = 0.0;
            for (uint32_t si = 0; si < num_sc; ++si) {
                double blk = 0.0;
                for (uint32_t j = 0; j < 32u; ++j) {
                    uint32_t k = si * 32u + j;
                    blk += (double)q_raw[(size_t)r * tc.K + k] * (double)X[(size_t)tc.x_off * 4u + k];
                }
                acc += blk * (double)s_f32[(size_t)r * num_sc + si];
            }
            double v = acc * (double)tc.scale_out;
            if (tc.add_mode == 0u)      ref[(size_t)tc.y_off + r] = (float)v;
            else if (tc.add_mode == 1u) ref[(size_t)tc.y_off + r] = (float)((double)Y_init[(size_t)tc.y_off + r] + v);
            else {
                double rv = std::max(v, 0.0);
                ref[(size_t)tc.y_off + r] = (float)(rv * rv);
            }
        }

        auto bQ = vk.make_buf(q_words.size() * 4u);
        auto bS = vk.make_buf(s_words.size() * 4u);
        auto bX = vk.make_buf(X.size() * 4u);
        auto bY = vk.make_buf(Y_init.size() * 4u);
        upload(bQ, q_words); upload(bS, s_words); upload(bX, X); upload(bY, Y_init);
        vk.bind_bufs(p_s8, {&bQ, &bS, &bX, &bY});
        GemvPC pc{tc.q_off, tc.s_off, tc.x_off, tc.y_off, tc.M, tc.K, tc.add_mode, tc.scale_out};
        vk.dispatch_sync(p_s8, &pc, sizeof(pc), (tc.M + 7u) / 8u, 1u, 1u);
        auto got = download<float>(bY, ref.size());
        double err = max_abs_diff(got, ref);
        double rel = max_rel_diff(got, ref);
        std::printf("[GEMV] %-28s err=%.2e rel=%.2e\n", tc.name, err, rel);
        check(err < 1e-3 && rel < 1e-4, tc.name);
        if (tc.add_mode == 2u) {
            // Verify add_mode=2 (fused ReLU^2) is bit-exact against add_mode=0 + ReLU^2
            GemvPC pc0 = pc;
            pc0.add_mode = 0u;
            upload(bY, Y_init);
            vk.dispatch_sync(p_s8, &pc0, sizeof(pc0), (tc.M + 7u) / 8u, 1u, 1u);
            auto raw0 = download<float>(bY, ref.size());
            for (uint32_t r = 0; r < tc.M; ++r) {
                float rv = std::max(raw0[(size_t)tc.y_off + r], 0.0f);
                raw0[(size_t)tc.y_off + r] = rv * rv;
            }
            double bit_err = max_abs_diff(got, raw0);
            check(bit_err == 0.0, "s8 add_mode=2 must be bit-exact vs store+relu2");
        }
        vk.free_buf(bQ); vk.free_buf(bS); vk.free_buf(bX); vk.free_buf(bY);
    }

    // 2. gemv_s4_off parity: widened K=3072 phase swizzle, K=4096, K=128, tail M%4!=0, add_mode=0/1/2
    const GemvCase s4_cases[] = {
        {"s4_p32_K3072_M256_relu2",   256u, 3072u, 2u, 1.0f, 4u, 2u, 3u, 5u},
        {"s4_p32_K3072_M259_tail_r2", 259u, 3072u, 2u, 1.0f, 2u, 1u, 1u, 3u},
        {"s4_p32_K4096_M128_store",   128u, 4096u, 0u, 0.75f, 8u, 4u, 2u, 7u},
        {"s4_p32_K4096_M131_tail_ad", 131u, 4096u, 1u, 1.0f, 0u, 0u, 0u, 0u},
        {"s4_small_K128_M67_tail",     67u,  128u, 0u, 1.0f, 3u, 1u, 2u, 4u},
    };
    for (const auto& tc : s4_cases) {
        const uint32_t num_groups = tc.K >> 5u;
        const uint32_t num_sc     = tc.K >> 7u;
        const uint32_t num_sw     = (num_sc + 1u) >> 1u;

        std::vector<uint32_t> q_words(((size_t)tc.q_off + (size_t)tc.M * num_groups) * 4u, 0u);
        std::vector<uint32_t> s_words((size_t)tc.s_off + (size_t)tc.M * num_sw, 0u);
        std::vector<int8_t>   q_raw((size_t)tc.M * tc.K, 0);
        std::vector<float>    s_f32((size_t)tc.M * num_sc, 0.0f);
        for (uint32_t r = 0; r < tc.M; ++r) {
            for (uint32_t g = 0; g < num_groups; ++g) {
                size_t wbase = ((size_t)tc.q_off + (size_t)r * num_groups + g) * 4u;
                for (uint32_t w = 0; w < 4u; ++w) {
                    uint32_t packed = 0u;
                    const uint32_t shifts[8] = {0u, 16u, 4u, 20u, 8u, 24u, 12u, 28u};
                    for (uint32_t e = 0; e < 8u; ++e) {
                        int qv = ui4(rng);
                        q_raw[(size_t)r * tc.K + g * 32u + w * 8u + e] = (int8_t)(qv - 8);
                        packed |= ((uint32_t)qv & 0xFu) << shifts[e];
                    }
                    q_words[wbase + w] = packed;
                }
            }
            for (uint32_t si = 0; si < num_sc; ++si) {
                uint16_t h = f32_to_fp16(0.01f + 0.05f * std::fabs(uf(rng)));
                s_f32[(size_t)r * num_sc + si] = fp16_to_f32(h);
                size_t swi = (size_t)tc.s_off + (size_t)r * num_sw + (si >> 1u);
                if ((si & 1u) == 0u) s_words[swi] |= (uint32_t)h;
                else                 s_words[swi] |= ((uint32_t)h) << 16u;
            }
        }
        std::vector<float> X((size_t)tc.x_off * 4u + tc.K, 0.0f);
        for (uint32_t k = 0; k < tc.K; ++k) X[(size_t)tc.x_off * 4u + k] = uf(rng) * 0.8f;
        std::vector<float> Y_init((size_t)tc.y_off + tc.M, 0.0f);
        for (auto& v : Y_init) v = uf(rng) * 1.5f;

        std::vector<float> ref = Y_init;
        for (uint32_t r = 0; r < tc.M; ++r) {
            double acc = 0.0;
            for (uint32_t si = 0; si < num_sc; ++si) {
                double blk = 0.0;
                for (uint32_t j = 0; j < 128u; ++j) {
                    uint32_t k = si * 128u + j;
                    blk += (double)q_raw[(size_t)r * tc.K + k] * (double)X[(size_t)tc.x_off * 4u + k];
                }
                acc += blk * (double)s_f32[(size_t)r * num_sc + si];
            }
            double v = acc * (double)tc.scale_out;
            if (tc.add_mode == 0u)      ref[(size_t)tc.y_off + r] = (float)v;
            else if (tc.add_mode == 1u) ref[(size_t)tc.y_off + r] = (float)((double)Y_init[(size_t)tc.y_off + r] + v);
            else {
                double rv = std::max(v, 0.0);
                ref[(size_t)tc.y_off + r] = (float)(rv * rv);
            }
        }

        auto bQ = vk.make_buf(q_words.size() * 4u);
        auto bS = vk.make_buf(s_words.size() * 4u);
        auto bX = vk.make_buf(X.size() * 4u);
        auto bY = vk.make_buf(Y_init.size() * 4u);
        upload(bQ, q_words); upload(bS, s_words); upload(bX, X); upload(bY, Y_init);
        vk.bind_bufs(p_s4, {&bQ, &bS, &bX, &bY});
        GemvPC pc{tc.q_off, tc.s_off, tc.x_off, tc.y_off, tc.M, tc.K, tc.add_mode, tc.scale_out};
        vk.dispatch_sync(p_s4, &pc, sizeof(pc), (tc.M + 7u) / 8u, 1u, 1u);
        auto got = download<float>(bY, ref.size());
        double err = max_abs_diff(got, ref);
        double rel = max_rel_diff(got, ref);
        std::printf("[GEMV] %-28s err=%.2e rel=%.2e\n", tc.name, err, rel);
        // S4 uses the 1024.0 FP16 MAGIC hoisted-bias trick (~10 bits mantissa cancellation -> ~1-3e-4 rel err, ~2x after ReLU^2)
        check(rel < 1e-3, tc.name);
        if (tc.add_mode == 2u) {
            // Verify add_mode=2 (fused ReLU^2) is bit-exact against add_mode=0 + ReLU^2
            GemvPC pc0 = pc;
            pc0.add_mode = 0u;
            upload(bY, Y_init);
            vk.dispatch_sync(p_s4, &pc0, sizeof(pc0), (tc.M + 7u) / 8u, 1u, 1u);
            auto raw0 = download<float>(bY, ref.size());
            for (uint32_t r = 0; r < tc.M; ++r) {
                float rv = std::max(raw0[(size_t)tc.y_off + r], 0.0f);
                raw0[(size_t)tc.y_off + r] = rv * rv;
            }
            double bit_err = max_abs_diff(got, raw0);
            check(bit_err == 0.0, "s4 add_mode=2 must be bit-exact vs store+relu2");
        }
        vk.free_buf(bQ); vk.free_buf(bS); vk.free_buf(bX); vk.free_buf(bY);
    }

    vk.free_pipe(p_s8);
    vk.free_pipe(p_s4);
}

struct RouterPC {
    uint32_t router_off_f32;
    uint32_t shg_off_f32;
    uint32_t H;
    uint32_t n_exp;
};
static_assert(sizeof(RouterPC) == 16, "RouterPC must be 16 bytes");

static void run_rank5_tests(VkCtx& vk, VkCtx::Pipe& p_loop) {
    std::mt19937 rng(20261229u);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::uniform_int_distribution<int> ui8(-127, 127);
    std::uniform_int_distribution<int> ui4(0, 15);

    // 1. mode=6 bf16_linear fused adapter_gate_mul (flags & 16, off2=agate_off)
    {
        const uint32_t B = 4u, M = 256u, K = 3072u, agate_off = 13u;
        std::vector<float> X((size_t)B * K), Aux(agate_off + M);
        std::vector<uint16_t> W16((size_t)M * K);
        for (auto& v : X) v = uf(rng) * 0.5f;
        for (auto& v : Aux) v = uf(rng) * 1.2f;
        for (auto& v : W16) v = f32_to_bf16_trunc(uf(rng) * 0.25f);
        auto packed = pack_bf16_words(W16, 4u);
        std::vector<float> ref((size_t)B * M, 0.0f);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t m = 0; m < M; ++m) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k)
                    acc += (double)bf16_to_f32(W16[(size_t)m * K + k]) * (double)X[(size_t)b * K + k];
                ref[(size_t)b * M + m] = (float)(acc * (double)Aux[agate_off + m]);
            }
        }
        auto bX = vk.make_buf(X.size() * 4u), bY = vk.make_buf(16), bA = vk.make_buf(Aux.size() * 4u);
        auto bM = vk.make_buf(16), bC = vk.make_buf(16), bW = vk.make_buf(packed.size() * 4u), bO = vk.make_buf(ref.size() * 4u);
        upload(bX, X); upload(bA, Aux); upload(bW, packed);
        vk.bind_bufs(p_loop, {&bX, &bY, &bA, &bM, &bC, &bW, &bO});
        Dory2LoopPC pc{6u, 0u, B, M, K, 2u, 0u, agate_off, 0u, 0u, 0u, 0u, 0.0f, 16u, 0u, 0u};
        vk.dispatch_sync(p_loop, &pc, sizeof(pc), (M + 3u) / 4u, B, 1u);
        auto got = download<float>(bO, ref.size());
        double err = max_abs_diff(got, ref), rel = max_rel_diff(got, ref);
        std::printf("[R5] bf16_linear_agate B=%u M=%u K=%u err=%.2e rel=%.2e\n", B, M, K, err, rel);
        check(err < 1e-4 && rel < 1e-5, "bf16_linear fused agate parity");
        vk.free_buf(bX); vk.free_buf(bY); vk.free_buf(bA); vk.free_buf(bM); vk.free_buf(bC); vk.free_buf(bW); vk.free_buf(bO);
    }

    // 2. mode=8 fused loop_entry (b_ssave = state, b_lin = state + h_in, b_x_b = b_lin or entry_norm_film_mix)
    for (uint32_t H : {3072u, 2048u, 4096u, 517u, 4608u}) {
        for (uint32_t B : {1u, 5u}) {
            if (H != 3072u && B == 5u) continue;
            const uint32_t norm_off = 5u, g_off = 3u, b_off = g_off + H + 7u, m_off = b_off + H + 11u;
            std::vector<float> S_in((size_t)B * H), Hin((size_t)B * H), Aux(m_off + H), misc(norm_off + H);
            for (auto& v : S_in) v = uf(rng) * 1.6f;
            for (auto& v : Hin)  v = uf(rng) * 1.4f;
            for (auto& v : Aux)  v = uf(rng) * 0.8f;
            for (auto& v : misc) v = 0.5f + 0.5f * uf(rng);
            for (uint32_t flags : {0u, 5u, 7u}) {
                std::vector<float> lin_ref((size_t)B * H), out_ref((size_t)B * H);
                for (uint32_t b = 0; b < B; ++b) {
                    double ss = 0.0;
                    for (uint32_t i = 0; i < H; ++i) {
                        double lv = (double)S_in[b * H + i] + (double)Hin[b * H + i];
                        lin_ref[b * H + i] = (float)lv;
                        ss += lv * lv;
                    }
                    if ((flags & 4u) == 0u) {
                        for (uint32_t i = 0; i < H; ++i) out_ref[b * H + i] = lin_ref[b * H + i];
                    } else {
                        double inv = 1.0 / std::sqrt(ss / (double)H + 1e-5);
                        for (uint32_t i = 0; i < H; ++i) {
                            double val = (double)lin_ref[b * H + i] * inv * (double)misc[norm_off + i];
                            if (flags & 1u) val = val * (1.0 + (double)Aux[g_off + i]) + (double)Aux[b_off + i];
                            if (flags & 2u) val += (double)Hin[b * H + i] * (double)Aux[m_off + i];
                            out_ref[b * H + i] = (float)val;
                        }
                    }
                }
                auto bLin = vk.make_buf(S_in.size() * 4u), bHin = vk.make_buf(Hin.size() * 4u);
                auto bAux = vk.make_buf(Aux.size() * 4u), bM = vk.make_buf(misc.size() * 4u);
                auto bSav = vk.make_buf(S_in.size() * 4u), bW = vk.make_buf(16), bOut = vk.make_buf(S_in.size() * 4u);
                upload(bHin, Hin); upload(bAux, Aux); upload(bM, misc); upload(bOut, S_in);
                vk.bind_bufs(p_loop, {&bLin, &bHin, &bAux, &bM, &bSav, &bW, &bOut});
                Dory2LoopPC pc{8u, 0u, B, H, 0u, g_off, b_off, m_off, norm_off, 0u, 0u, 0u, 1e-5f, flags, 0u, 0u};
                vk.dispatch_sync(p_loop, &pc, sizeof(pc), B, 1u, 1u);
                auto got_sav = download<float>(bSav, S_in.size());
                auto got_lin = download<float>(bLin, lin_ref.size());
                auto got_out = download<float>(bOut, out_ref.size());
                double serr = max_abs_diff(got_sav, S_in);
                double lerr = max_abs_diff(got_lin, lin_ref);
                double oerr = max_abs_diff(got_out, out_ref);
                std::printf("[R5] loop_entry_fuse H=%u B=%u flags=%u sav=%.2e lin=%.2e out=%.2e\n",
                            H, B, flags, serr, lerr, oerr);
                check(serr == 0.0 && lerr < 1e-5 && oerr < 1e-4, "loop_entry_fuse parity");
                vk.free_buf(bLin); vk.free_buf(bHin); vk.free_buf(bAux); vk.free_buf(bM);
                vk.free_buf(bSav); vk.free_buf(bW); vk.free_buf(bOut);
            }
        }
    }

    // 3. mode=9 fused S8/S4 adapter_down + agate (2 rows/WG = 128 WGs for M=256), tested on BOTH default SG & Wave32!
    VkCtx::Pipe p_loop_w32{};
    bool test_w32 = vk.can_force_wave32;
    if (test_w32) p_loop_w32 = vk.make_pipe(dory2_loop_ops_spv, dory2_loop_ops_spv_len, 7u, sizeof(Dory2LoopPC), true);

    struct M9Case { const char* name; uint32_t M, K, flags, q_off_u4, s_off_u32, ag_off, x_off, o_off; };
    const M9Case m9_cases[] = {
        {"s8_adap_M256_K3072_agate",  256u, 3072u, 2u, 4u,  7u, 11u, 4u, 3u},
        {"s8_adap_M257_K256_odd_raw", 257u,  256u, 0u, 2u,  3u,  5u, 8u, 1u},
        {"s4_adap_M256_K3072_agate",  256u, 3072u, 3u, 4u,  9u, 13u, 4u, 5u},
        {"s4_adap_M129_K128_odd_ag",  129u,  128u, 3u, 2u,  3u,  7u, 0u, 2u},
    };
    for (int wp = 0; wp < (test_w32 ? 2 : 1); ++wp) {
        VkCtx::Pipe& pipe = (wp == 0) ? p_loop : p_loop_w32;
        for (const auto& tc : m9_cases) {
            const bool is_s4 = (tc.flags & 1u) != 0u;
            const bool do_ag = (tc.flags & 2u) != 0u;
            const uint32_t num_g  = is_s4 ? (tc.K >> 5u) : (tc.K >> 4u);
            const uint32_t num_sc = is_s4 ? (tc.K >> 7u) : (tc.K >> 5u);
            const uint32_t num_sw = (num_sc + 1u) >> 1u;
            const uint32_t q_off_u32 = tc.q_off_u4 * 4u;
            const uint32_t q_words_n = q_off_u32 + tc.M * num_g * 4u;
            const uint32_t s_base_u32 = q_words_n + tc.s_off_u32;
            std::vector<uint32_t> slab(s_base_u32 + (size_t)tc.M * num_sw, 0u);
            std::vector<int8_t>   q_raw((size_t)tc.M * tc.K, 0);
            std::vector<float>    s_f32((size_t)tc.M * num_sc, 0.0f);
            for (uint32_t r = 0; r < tc.M; ++r) {
                for (uint32_t g = 0; g < num_g; ++g) {
                    size_t wbase = (size_t)q_off_u32 + ((size_t)r * num_g + g) * 4u;
                    for (uint32_t w = 0; w < 4u; ++w) {
                        uint32_t packed = 0u;
                        if (!is_s4) {
                            for (uint32_t b = 0; b < 4u; ++b) {
                                int8_t qv = (int8_t)ui8(rng);
                                q_raw[(size_t)r * tc.K + g * 16u + w * 4u + b] = qv;
                                packed |= ((uint32_t)(uint8_t)qv) << (b * 8u);
                            }
                        } else {
                            const uint32_t shifts[8] = {0u, 16u, 4u, 20u, 8u, 24u, 12u, 28u};
                            for (uint32_t e = 0; e < 8u; ++e) {
                                int qv = ui4(rng);
                                q_raw[(size_t)r * tc.K + g * 32u + w * 8u + e] = (int8_t)(qv - 8);
                                packed |= ((uint32_t)qv & 0xFu) << shifts[e];
                            }
                        }
                        slab[wbase + w] = packed;
                    }
                }
                for (uint32_t si = 0; si < num_sc; ++si) {
                    uint16_t h = f32_to_fp16(0.005f + 0.025f * std::fabs(uf(rng)));
                    s_f32[(size_t)r * num_sc + si] = fp16_to_f32(h);
                    size_t swi = (size_t)s_base_u32 + (size_t)r * num_sw + (si >> 1u);
                    if ((si & 1u) == 0u) slab[swi] |= (uint32_t)h;
                    else                 slab[swi] |= ((uint32_t)h) << 16u;
                }
            }
            std::vector<float> X(tc.x_off + tc.K, 0.0f), Aux(tc.ag_off + tc.M, 0.0f);
            for (uint32_t k = 0; k < tc.K; ++k) X[tc.x_off + k] = uf(rng) * 0.8f;
            for (uint32_t m = 0; m < tc.M; ++m) Aux[tc.ag_off + m] = uf(rng) * 1.1f;

            std::vector<float> ref(tc.o_off + tc.M, 0.0f);
            const uint32_t blk_sz = is_s4 ? 128u : 32u;
            for (uint32_t r = 0; r < tc.M; ++r) {
                double acc = 0.0;
                for (uint32_t si = 0; si < num_sc; ++si) {
                    double blk = 0.0;
                    for (uint32_t j = 0; j < blk_sz; ++j)
                        blk += (double)q_raw[(size_t)r * tc.K + si * blk_sz + j] * (double)X[tc.x_off + si * blk_sz + j];
                    acc += blk * (double)s_f32[(size_t)r * num_sc + si];
                }
                if (do_ag) acc *= (double)Aux[tc.ag_off + r];
                ref[tc.o_off + r] = (float)acc;
            }
            auto bX = vk.make_buf(X.size() * 4u), bY = vk.make_buf(16), bA = vk.make_buf(Aux.size() * 4u);
            auto bM = vk.make_buf(16), bC = vk.make_buf(16), bW = vk.make_buf(slab.size() * 4u), bO = vk.make_buf(ref.size() * 4u);
            upload(bX, X); upload(bA, Aux); upload(bW, slab);
            vk.bind_bufs(pipe, {&bX, &bY, &bA, &bM, &bC, &bW, &bO});
            Dory2LoopPC pc{9u, 0u, 1u, tc.M, tc.K, q_off_u32, s_base_u32, tc.ag_off, 0u, tc.x_off, 0u, tc.o_off, 0.0f, tc.flags, 0u, 0u};
            vk.dispatch_sync(pipe, &pc, sizeof(pc), (tc.M + 1u) / 2u, 1u, 1u);
            auto got = download<float>(bO, ref.size());
            double err = max_abs_diff(got, ref), rel = max_rel_diff(got, ref);
            std::printf("[R5] mode9_%s %-26s err=%.2e rel=%.2e\n", (wp == 0 ? "def" : "w32"), tc.name, err, rel);
            check(rel < (is_s4 ? 5e-4 : 1e-4), tc.name);
            vk.free_buf(bX); vk.free_buf(bY); vk.free_buf(bA); vk.free_buf(bM); vk.free_buf(bC); vk.free_buf(bW); vk.free_buf(bO);
        }
    }
    if (test_w32) vk.free_pipe(p_loop_w32);

    // 4. router_fp32.comp (2x-vec4 H%256==0, vec4 H%4==0, scalar odd H; includes row==n_exp shared-gate dot!)
    if (vk.can_force_wave32 || vk.default_subgroup_size == 32u) {
        auto p_rtr = vk.make_pipe(router_fp32_spv, router_fp32_spv_len, 3u, sizeof(RouterPC), true);
        struct RCase { const char* name; uint32_t ne, H, r_off, sh_off; };
        const RCase r_cases[] = {
            {"rtr_2xvec4_32x3072",   32u, 3072u, 13u,  5u},
            {"rtr_2xvec4_64x3072",   64u, 3072u,  7u, 11u},
            {"rtr_2xvec4_256x2048", 256u, 2048u,  3u,  9u},
            {"rtr_vec4_17x300",      17u,  300u,  5u,  2u},
            {"rtr_odd_9x517",         9u,  517u, 11u,  3u},
        };
        for (const auto& tc : r_cases) {
            const uint32_t sh_base = tc.r_off + tc.ne * tc.H + tc.sh_off;
            std::vector<float> misc(sh_base + tc.H), X(tc.H);
            for (auto& v : misc) v = uf(rng) * 0.5f;
            for (auto& v : X)    v = uf(rng) * 0.8f;
            std::vector<float> ref(tc.ne + 1u, 0.0f);
            for (uint32_t r = 0; r <= tc.ne; ++r) {
                uint32_t base = (r < tc.ne) ? (tc.r_off + r * tc.H) : sh_base;
                double acc = 0.0;
                for (uint32_t i = 0; i < tc.H; ++i) acc += (double)misc[base + i] * (double)X[i];
                ref[r] = (float)acc;
            }
            auto bM = vk.make_buf(misc.size() * 4u), bX = vk.make_buf(X.size() * 4u), bO = vk.make_buf((size_t)(tc.H + tc.ne + 4u) * 4u);
            upload(bM, misc); upload(bX, X);
            vk.bind_bufs(p_rtr, {&bM, &bX, &bO});
            RouterPC pc{tc.r_off, sh_base, tc.H, tc.ne};
            vk.dispatch_sync(p_rtr, &pc, sizeof(pc), (tc.ne + 4u) / 4u, 1u, 1u);
            auto all_o = download<float>(bO, tc.H + tc.ne + 1u);
            std::vector<float> got(all_o.begin() + tc.H, all_o.begin() + tc.H + tc.ne + 1u);
            double err = max_abs_diff(got, ref), rel = max_rel_diff(got, ref);
            std::printf("[R5] %-24s err=%.2e rel=%.2e\n", tc.name, err, rel);
            check(err < 1e-4 && rel < 1e-5, tc.name);
            vk.free_buf(bM); vk.free_buf(bX); vk.free_buf(bO);
        }
        vk.free_pipe(p_rtr);
    }
}

int main() {
    VkCtx vk;
    if (!vk.init()) {
        std::fprintf(stderr, "[FAIL] No Vulkan 1.2 compute device found\n");
        return 1;
    }
    std::printf("=== Dory2.0 Kernel Parity Suite on %s ===\n", vk.gpu_name.c_str());

    auto p_step  = vk.make_pipe(dory2_gdp_step_spv,  dory2_gdp_step_spv_len,  6u, sizeof(Dory2GdpPC));
    auto p_batch = vk.make_pipe(dory2_gdp_batch_spv, dory2_gdp_batch_spv_len, 6u, sizeof(Dory2GdpPC));
    auto p_loop  = vk.make_pipe(dory2_loop_ops_spv,  dory2_loop_ops_spv_len,  7u, sizeof(Dory2LoopPC));

    // Canonical Dory2.0-4B shapes (S_k=64, S_v=32, H_k=8, H_v=96, m=3) — fast register-resident path
    run_gdp_case(vk, p_step,  "step_canon_B1_gguf_a",        2, 1, 8, 96, 64, 32, 3,  1, 0u, false, false, 101u);
    run_gdp_case(vk, p_step,  "step_canon_B1_raw_alog",      2, 0, 8, 96, 64, 32, 3,  1, 1u, false, false, 102u);
    run_gdp_case(vk, p_step,  "step_canon_zero_qk_eps",      1, 0, 8, 96, 64, 32, 3,  1, 0u, true,  false, 103u);
    run_gdp_case(vk, p_step,  "step_canon_extreme_logits",   1, 0, 8, 96, 64, 32, 3,  1, 0u, false, true,  104u);
    run_gdp_case(vk, p_batch, "batch_canon_B7_m3_gguf_a",    2, 1, 8, 96, 64, 32, 3,  7, 0u, false, false, 201u);
    run_gdp_case(vk, p_batch, "batch_canon_B32_m3_raw_alog", 1, 0, 8, 96, 64, 32, 3, 32, 1u, false, false, 202u);
    run_gdp_case(vk, p_batch, "batch_canon_B4_m1_equiv",     1, 0, 8, 96, 64, 32, 1,  4, 0u, false, false, 203u);
    run_gdp_case(vk, p_batch, "batch_canon_B3_m4_hh",        1, 0, 8, 96, 64, 32, 4,  3, 0u, false, false, 204u);
    run_gdp_case(vk, p_batch, "batch_canon_B5_extreme",      1, 0, 8, 96, 64, 32, 3,  5, 0u, false, true,  205u);
    // Generic fallback edge shapes (non-64x32)
    run_gdp_case(vk, p_batch, "generic_sk16_sv8_B5_m3",      2, 1, 2,  6, 16,  8, 3,  5, 0u, false, false, 301u);
    run_gdp_case(vk, p_step,  "generic_sk32_sv16_B1_m2",     1, 0, 2,  4, 32, 16, 2,  1, 1u, false, false, 302u);

    run_loop_ops_tests(vk, p_loop);
    run_gemv_s8_s4_tests(vk);
    run_rank5_tests(vk, p_loop);

    vk.free_pipe(p_step);
    vk.free_pipe(p_batch);
    vk.free_pipe(p_loop);

    std::printf("[ALL PASS] test_dory2_kernels (%d checks)\n", g_checks);
    return 0;
}
