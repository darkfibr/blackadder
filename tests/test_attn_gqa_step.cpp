// tests/test_attn_gqa_step.cpp — Live-Vulkan 1.2 Wave32 FP64-reference parity + optional
// interleaved GPU-timestamp A/B microbenchmark & RADV ACO executable-properties reporter
// for shaders/attn_gqa_step.comp (BLACKADDER v2.8 Lane 5).
//
// Default run (make test_attn_gqa_step / make test_all):
//   ASan+UBSan FP64 numerical parity across Phase 0->1->2, S8 (flags&512) & S4,
//   KV-Vault hot+recall, SWA ring wrap, QSA sparse (D=256, flags&128), Q-gate (flags&8),
//   QK-norm (direct & 1+w), QKV bias, V-norm, k_eq_v, proportional RoPE, mrope_delta,
//   raw int8=-128 edge case, D=64/128/256/512, G=1..17, n_splits=1..64.
//
// Optional A/B microbenchmark + ACO stats mode:
//   OROCHI_BENCH_BASE_SPV=/path/to/baseline.spv ./build/test_attn_gqa_step
#include "embedded_spv.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

// ============================================================================
// Exact Locked Push-Constant Struct (96 bytes, 100% ABI-identical to shader)
// ============================================================================
struct AttnStepPC {
    uint32_t phase;
    uint32_t kv_base_u32;
    uint32_t pos;
    uint32_t max_slots;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t rot_dim;
    uint32_t flags;
    uint32_t qn_off;
    uint32_t kn_off;
    uint32_t qb_off;
    uint32_t kb_off;
    uint32_t vb_off;
    float    rms_eps;
    float    rope_theta;
    float    attn_scale;
    uint32_t n_splits;
    uint32_t win_len;
    uint32_t write_slot;
    uint32_t hot_len;
    uint32_t recall_base;
    uint32_t recall_len;
    int32_t  mrope_delta;
};
static_assert(sizeof(AttnStepPC) == 96, "AttnStepPC must be exactly 96 bytes");

// Exact IEEE-754 binary16 <-> float32 helpers (no hardware F16C assumption)
static uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp  = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 255u) return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    int32_t e = (int32_t)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7BFFu);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t sh = (uint32_t)(14 - e);
        uint32_t r = (mant >> sh) + ((mant >> (sh - 1u)) & 1u);
        return (uint16_t)(sign | r);
    }
    uint32_t r = ((uint32_t)e << 10) | (mant >> 13);
    if ((mant & 0x1FFFu) > 0x1000u || ((mant & 0x1FFFu) == 0x1000u && (r & 1u))) r += 1u;
    return (uint16_t)(sign | r);
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            exp = 1u;
            while ((mant & 0x400u) == 0u) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static uint32_t pack_h2(float a, float b) {
    return (uint32_t)f32_to_f16(a) | (((uint32_t)f32_to_f16(b)) << 16);
}

static void unpack_h2(uint32_t w, float& a, float& b) {
    a = f16_to_f32((uint16_t)(w & 0xFFFFu));
    b = f16_to_f32((uint16_t)(w >> 16));
}

// ============================================================================
// Exact FP64 Reference for Phase 0 and Phase 1+2 (from quantized KV cache)
// ============================================================================
namespace ref64 {

static void phase0_ref(
    const AttnStepPC& pc,
    const std::vector<float>& q_in,
    const std::vector<float>& k_in,
    const std::vector<float>& v_in,
    const std::vector<float>& misc,
    std::vector<float>& q_rot,
    std::vector<uint32_t>& k_cache,
    std::vector<uint32_t>& v_cache)
{
    const uint32_t D = pc.head_dim;
    const bool kv_s8 = ((pc.flags & 512u) != 0u) && (D == 128u);
    const uint32_t n_nib_w = D >> 3u;
    const uint32_t n_sc_w  = D >> 6u;
    const uint32_t head_stride = kv_s8 ? 34u : (n_nib_w + n_sc_w);
    const uint32_t q_stride = ((pc.flags & 8u) != 0u) ? (D * 2u) : D;
    const bool has_qkn   = (pc.flags & 1u) != 0u;
    const bool opw_qk    = (pc.flags & 2u) != 0u;
    const bool has_bias  = (pc.flags & 4u) != 0u;
    const bool has_vn    = (pc.flags & 16u) != 0u;
    const bool k_eq_v    = (pc.flags & 32u) != 0u;
    const bool rope_prop = (pc.flags & 64u) != 0u;
    const uint32_t half_r = pc.rot_dim >> 1u;
    const uint32_t half_d = D >> 1u;
    const double rope_pos = (double)((int32_t)pc.pos + pc.mrope_delta);

    auto apply_rope = [&](const std::vector<double>& buf, std::vector<double>& out) {
        out = buf;
        for (uint32_t e = 0; e < D; ++e) {
            if (rope_prop) {
                if (e < half_r) {
                    double inv_f = std::pow((double)pc.rope_theta, -(double)(2u * e) / (double)D);
                    double ang = rope_pos * inv_f;
                    out[e] = buf[e] * std::cos(ang) - buf[e + half_d] * std::sin(ang);
                } else if (e >= half_d && e < half_d + half_r) {
                    uint32_t j = e - half_d;
                    double inv_f = std::pow((double)pc.rope_theta, -(double)(2u * j) / (double)D);
                    double ang = rope_pos * inv_f;
                    out[e] = buf[e] * std::cos(ang) + buf[j] * std::sin(ang);
                }
            } else {
                if (e < half_r) {
                    double inv_f = std::pow((double)pc.rope_theta, -(double)(2u * e) / (double)pc.rot_dim);
                    double ang = rope_pos * inv_f;
                    out[e] = buf[e] * std::cos(ang) - buf[e + half_r] * std::sin(ang);
                } else if (e < pc.rot_dim) {
                    uint32_t j = e - half_r;
                    double inv_f = std::pow((double)pc.rope_theta, -(double)(2u * j) / (double)pc.rot_dim);
                    double ang = rope_pos * inv_f;
                    out[e] = buf[e] * std::cos(ang) + buf[e - half_r] * std::sin(ang);
                }
            }
        }
    };

    for (uint32_t h = 0; h < pc.n_q; ++h) {
        std::vector<double> buf(D), out(D);
        double ss = 0.0;
        for (uint32_t e = 0; e < D; ++e) {
            double v = (double)q_in[(size_t)h * q_stride + e];
            if (has_bias) v += (double)misc[pc.qb_off + (size_t)h * D + e];
            buf[e] = v;
            ss += v * v;
        }
        if (has_qkn) {
            double inv = 1.0 / std::sqrt(ss / (double)D + (double)pc.rms_eps);
            for (uint32_t e = 0; e < D; ++e) {
                double nw = (double)misc[pc.qn_off + e];
                buf[e] = buf[e] * inv * (opw_qk ? (1.0 + nw) : nw);
            }
        }
        apply_rope(buf, out);
        for (uint32_t e = 0; e < D; ++e) q_rot[(size_t)h * D + e] = (float)out[e];
    }

    uint32_t slot = (pc.win_len > 0u) ? (pc.pos % pc.max_slots) : pc.write_slot;
    if (slot >= pc.max_slots) return;

    for (uint32_t h = 0; h < pc.n_kv; ++h) {
        std::vector<double> kbuf(D), kout(D), vbuf(D);
        double ssk = 0.0, ssv = 0.0;
        for (uint32_t e = 0; e < D; ++e) {
            double kv = (double)k_in[(size_t)h * D + e];
            if (has_bias) kv += (double)misc[pc.kb_off + (size_t)h * D + e];
            kbuf[e] = kv;
            ssk += kv * kv;
            double vv = k_eq_v ? kv : (double)v_in[(size_t)h * D + e];
            if (!k_eq_v && has_bias) vv += (double)misc[pc.vb_off + (size_t)h * D + e];
            vbuf[e] = vv;
            ssv += vv * vv;
        }
        if (has_qkn) {
            double inv = 1.0 / std::sqrt(ssk / (double)D + (double)pc.rms_eps);
            for (uint32_t e = 0; e < D; ++e) {
                double nw = (double)misc[pc.kn_off + e];
                kbuf[e] = kbuf[e] * inv * (opw_qk ? (1.0 + nw) : nw);
            }
        }
        if (has_vn) {
            double inv = 1.0 / std::sqrt(ssv / (double)D + (double)pc.rms_eps);
            for (uint32_t e = 0; e < D; ++e) vbuf[e] *= inv;
        }
        apply_rope(kbuf, kout);

        uint32_t kv_base = pc.kv_base_u32 + (h * pc.max_slots + slot) * head_stride;
        uint32_t n_grp = D / 32u;
        std::vector<float> ksc(n_grp), vsc(n_grp);
        std::vector<uint32_t> kq(D), vq(D);
        double qmax = kv_s8 ? 127.0 : 7.0;
        for (uint32_t g = 0; g < n_grp; ++g) {
            double ka = 0.0, va = 0.0;
            for (uint32_t i = 0; i < 32u; ++i) {
                ka = std::max(ka, std::fabs(kout[g * 32u + i]));
                va = std::max(va, std::fabs(vbuf[g * 32u + i]));
            }
            double ks = std::clamp(ka / qmax, 1e-7, 65504.0);
            double vs = std::clamp(va / qmax, 1e-7, 65504.0);
            ksc[g] = (float)ks;
            vsc[g] = (float)vs;
            for (uint32_t i = 0; i < 32u; ++i) {
                if (kv_s8) {
                    int ki = std::clamp((int)std::llround(kout[g * 32u + i] / ks), -127, 127);
                    int vi = std::clamp((int)std::llround(vbuf[g * 32u + i] / vs), -127, 127);
                    kq[g * 32u + i] = (uint32_t)ki & 0xFFu;
                    vq[g * 32u + i] = (uint32_t)vi & 0xFFu;
                } else {
                    int ki = std::clamp((int)std::llround(kout[g * 32u + i] / ks), -8, 7) + 8;
                    int vi = std::clamp((int)std::llround(vbuf[g * 32u + i] / vs), -8, 7) + 8;
                    kq[g * 32u + i] = (uint32_t)ki;
                    vq[g * 32u + i] = (uint32_t)vi;
                }
            }
        }
        if (kv_s8) {
            for (uint32_t w = 0; w < 32u; ++w) {
                uint32_t o = w * 4u;
                k_cache[kv_base + w] = kq[o] | (kq[o+1] << 8) | (kq[o+2] << 16) | (kq[o+3] << 24);
                v_cache[kv_base + w] = vq[o] | (vq[o+1] << 8) | (vq[o+2] << 16) | (vq[o+3] << 24);
            }
            for (uint32_t w = 0; w < 2u; ++w) {
                k_cache[kv_base + 32u + w] = pack_h2(ksc[w*2], ksc[w*2+1]);
                v_cache[kv_base + 32u + w] = pack_h2(vsc[w*2], vsc[w*2+1]);
            }
        } else {
            for (uint32_t w = 0; w < n_nib_w; ++w) {
                uint32_t o = w * 8u;
                k_cache[kv_base + w] = kq[o] | (kq[o+1]<<4) | (kq[o+2]<<8) | (kq[o+3]<<12)
                                     | (kq[o+4]<<16) | (kq[o+5]<<20) | (kq[o+6]<<24) | (kq[o+7]<<28);
                v_cache[kv_base + w] = vq[o] | (vq[o+1]<<4) | (vq[o+2]<<8) | (vq[o+3]<<12)
                                     | (vq[o+4]<<16) | (vq[o+5]<<20) | (vq[o+6]<<24) | (vq[o+7]<<28);
            }
            for (uint32_t w = 0; w < n_sc_w; ++w) {
                k_cache[kv_base + n_nib_w + w] = pack_h2(ksc[w*2], ksc[w*2+1]);
                v_cache[kv_base + n_nib_w + w] = pack_h2(vsc[w*2], vsc[w*2+1]);
            }
        }
    }
}

static void dequant_vec(
    const std::vector<uint32_t>& cache, uint32_t base, uint32_t D, bool kv_s8, std::vector<double>& out)
{
    out.resize(D);
    if (kv_s8) {
        float sc[4];
        unpack_h2(cache[base + 32u], sc[0], sc[1]);
        unpack_h2(cache[base + 33u], sc[2], sc[3]);
        for (uint32_t w = 0; w < 32u; ++w) {
            uint32_t word = cache[base + w];
            double s = (double)sc[w / 8u];
            for (uint32_t b = 0; b < 4u; ++b) {
                int8_t q = (int8_t)((word >> (b * 8u)) & 0xFFu);
                out[w * 4u + b] = (double)q * s;
            }
        }
    } else {
        uint32_t n_nib_w = D >> 3u;
        uint32_t n_sc_w  = D >> 6u;
        std::vector<float> sc(n_sc_w * 2u);
        for (uint32_t w = 0; w < n_sc_w; ++w)
            unpack_h2(cache[base + n_nib_w + w], sc[w * 2u], sc[w * 2u + 1u]);
        for (uint32_t w = 0; w < n_nib_w; ++w) {
            uint32_t word = cache[base + w];
            double s = (double)sc[w / 4u];
            for (uint32_t n = 0; n < 8u; ++n) {
                int q = (int)((word >> (n * 4u)) & 0xFu) - 8;
                out[w * 8u + n] = (double)q * s;
            }
        }
    }
}

static void attn_from_kv_ref(
    const AttnStepPC& pc,
    const std::vector<float>& q_in,
    const std::vector<float>& q_rot,
    const std::vector<uint32_t>& k_cache,
    const std::vector<uint32_t>& v_cache,
    const std::vector<uint32_t>& sel_pools,
    std::vector<float>& a_out)
{
    const uint32_t D = pc.head_dim;
    const uint32_t G = pc.n_q / pc.n_kv;
    const bool kv_s8 = ((pc.flags & 512u) != 0u) && (D == 128u);
    const uint32_t head_stride = kv_s8 ? 34u : ((D >> 3u) + (D >> 6u));
    const bool qsa = (D == 256u) && ((pc.flags & 128u) != 0u);

    std::vector<uint32_t> slots;
    if (qsa) {
        for (uint32_t pi = 0; pi < pc.recall_len; ++pi) {
            uint32_t p = sel_pools[pc.recall_base + pi] * 4u;
            for (uint32_t k = 0; k < 4u; ++k) slots.push_back(p + k);
        }
        uint32_t tail_end = std::min(pc.pos + 1u, pc.max_slots);
        uint32_t tail_base = tail_end & ~3u;
        for (uint32_t t = tail_base; t < tail_end; ++t) slots.push_back(t);
    } else if (pc.win_len > 0u) {
        uint32_t total_t = std::min(pc.pos + 1u, pc.win_len);
        uint32_t t_abs_start = ((pc.pos + 1u) > pc.win_len) ? (pc.pos + 1u - pc.win_len) : 0u;
        slots.reserve(total_t);
        for (uint32_t i = 0; i < total_t; ++i) slots.push_back((t_abs_start + i) % pc.max_slots);
    } else {
        slots.reserve(pc.hot_len + pc.recall_len);
        for (uint32_t i = 0; i < pc.hot_len; ++i) slots.push_back(i);
        for (uint32_t i = 0; i < pc.recall_len; ++i) slots.push_back(pc.recall_base + i);
    }

    a_out.assign((size_t)pc.n_q * D, 0.0f);
    std::vector<double> kd(D), vd(D);
    for (uint32_t qh = 0; qh < pc.n_q; ++qh) {
        uint32_t kvh = qh / G;
        uint32_t base_h = pc.kv_base_u32 + kvh * pc.max_slots * head_stride;
        std::vector<double> scores(slots.size(), 0.0);
        double m = -1e300;
        for (size_t i = 0; i < slots.size(); ++i) {
            dequant_vec(k_cache, base_h + slots[i] * head_stride, D, kv_s8, kd);
            double dot = 0.0;
            for (uint32_t e = 0; e < D; ++e) dot += (double)q_rot[(size_t)qh * D + e] * kd[e];
            scores[i] = dot * (double)pc.attn_scale;
            if (scores[i] > m) m = scores[i];
        }
        std::vector<double> acc(D, 0.0);
        double l = 0.0;
        for (size_t i = 0; i < slots.size(); ++i) {
            double p = std::exp(scores[i] - m);
            l += p;
            dequant_vec(v_cache, base_h + slots[i] * head_stride, D, kv_s8, vd);
            for (uint32_t e = 0; e < D; ++e) acc[e] += p * vd[e];
        }
        double inv_l = 1.0 / (l + 1e-12);
        for (uint32_t e = 0; e < D; ++e) {
            double o = acc[e] * inv_l;
            if ((pc.flags & 8u) != 0u) {
                double g = (double)q_in[(size_t)qh * (D * 2u) + D + e];
                o /= (1.0 + std::exp(-g));
            }
            a_out[(size_t)qh * D + e] = (float)o;
        }
    }
}

} // namespace ref64

// ============================================================================
// Vulkan 1.2 Wave32 + Pipeline Executable Properties + Timestamp Harness
// ============================================================================
struct VkCtx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    float timestamp_period_ns = 0.0f;
    bool has_exec_props = false;
    bool can_force_wave32 = false;
    bool has_full_subgroups = false;
    std::string gpu_name;
    PFN_vkGetPipelineExecutablePropertiesKHR pGetExecProps = nullptr;
    PFN_vkGetPipelineExecutableStatisticsKHR pGetExecStats = nullptr;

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

        uint32_t n_dev = 0;
        vkEnumeratePhysicalDevices(instance, &n_dev, nullptr);
        if (!n_dev) return false;
        std::vector<VkPhysicalDevice> devs(n_dev);
        vkEnumeratePhysicalDevices(instance, &n_dev, devs.data());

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
                        timestamp_period_ns = props.limits.timestampPeriod;
                    }
                    break;
                }
            }
        }
        if (phys == VK_NULL_HANDLE) return false;
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

        uint32_t nexts = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &nexts, nullptr);
        std::vector<VkExtensionProperties> avail(nexts);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &nexts, avail.data());
        auto has_ext = [&](const char* name) {
            for (const auto& e : avail)
                if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };

        std::vector<const char*> exts;
        bool has_ssc = has_ext(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        has_exec_props = has_ext(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        if (has_ssc) exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        if (has_exec_props) exts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);

        void* pnext = nullptr;
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep_feat{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR
        };
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT ssc_feat{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT
        };
        if (has_exec_props) {
            pep_feat.pipelineExecutableInfo = VK_TRUE;
            pep_feat.pNext = pnext;
            pnext = &pep_feat;
        }
        if (has_ssc) {
            VkPhysicalDeviceSubgroupSizeControlPropertiesEXT ssc_props{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT
            };
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &ssc_props};
            vkGetPhysicalDeviceProperties2(phys, &p2);
            VkPhysicalDeviceSubgroupSizeControlFeaturesEXT q_ssc{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT
            };
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q_ssc};
            vkGetPhysicalDeviceFeatures2(phys, &f2);
            can_force_wave32 = q_ssc.subgroupSizeControl &&
                               (ssc_props.minSubgroupSize <= 32u) &&
                               (ssc_props.maxSubgroupSize >= 32u);
            has_full_subgroups = q_ssc.computeFullSubgroups;
            ssc_feat.subgroupSizeControl = can_force_wave32 ? VK_TRUE : VK_FALSE;
            ssc_feat.computeFullSubgroups = has_full_subgroups ? VK_TRUE : VK_FALSE;
            ssc_feat.pNext = pnext;
            pnext = &ssc_feat;
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, pnext};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = (uint32_t)exts.size();
        dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
        if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) return false;
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        if (has_exec_props) {
            pGetExecProps = (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(dev, "vkGetPipelineExecutablePropertiesKHR");
            pGetExecStats = (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(dev, "vkGetPipelineExecutableStatisticsKHR");
        }

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qfam;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        return vkCreateCommandPool(dev, &cpci, nullptr, &pool) == VK_SUCCESS;
    }

    uint32_t find_mem(uint32_t type_bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i)
            if ((type_bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & req) == req))
                return i;
        std::fprintf(stderr, "No suitable Vulkan memory type for flags 0x%x\n", req);
        std::exit(1);
    }

    Buf make_buf(VkDeviceSize sz, bool device_local = false) {
        Buf b{};
        b.size = std::max<VkDeviceSize>(sz, 16);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = b.size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(dev, &bci, nullptr, &b.buf) == VK_SUCCESS, "vkCreateBuffer");
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        if (device_local) {
            mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        } else {
            mai.memoryTypeIndex = find_mem(mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        check(vkAllocateMemory(dev, &mai, nullptr, &b.mem) == VK_SUCCESS, "vkAllocateMemory");
        check(vkBindBufferMemory(dev, b.buf, b.mem, 0) == VK_SUCCESS, "vkBindBufferMemory");
        if (!device_local) {
            check(vkMapMemory(dev, b.mem, 0, b.size, 0, &b.mapped) == VK_SUCCESS, "vkMapMemory");
            std::memset(b.mapped, 0, (size_t)b.size);
        }
        return b;
    }

    void upload_to_device(const Buf& dst, const void* src_data, VkDeviceSize bytes) {
        Buf stg = make_buf(bytes, false);
        std::memcpy(stg.mapped, src_data, (size_t)bytes);
        VkCommandBuffer cb = alloc_cb();
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);
        VkBufferCopy cp{0, 0, bytes};
        vkCmdCopyBuffer(cb, stg.buf, dst.buf, 1, &cp);
        vkEndCommandBuffer(cb);
        submit_and_wait(cb);
        vkFreeCommandBuffers(dev, pool, 1, &cb);
        free_buf(stg);
    }

    void download_from_device(const Buf& src, void* dst_data, VkDeviceSize bytes) {
        Buf stg = make_buf(bytes, false);
        VkCommandBuffer cb = alloc_cb();
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);
        VkBufferCopy cp{0, 0, bytes};
        vkCmdCopyBuffer(cb, src.buf, stg.buf, 1, &cp);
        vkEndCommandBuffer(cb);
        submit_and_wait(cb);
        std::memcpy(dst_data, stg.mapped, (size_t)bytes);
        vkFreeCommandBuffers(dev, pool, 1, &cb);
        free_buf(stg);
    }

    void free_buf(Buf& b) {
        if (b.mapped) vkUnmapMemory(dev, b.mem);
        if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
        if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
        b = {};
    }

    Pipe make_pipe(const unsigned char* spv, size_t spv_len, bool capture_stats = false) {
        Pipe p{};
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv_len;
        smci.pCode = reinterpret_cast<const uint32_t*>(spv);
        VkShaderModule sm = VK_NULL_HANDLE;
        check(vkCreateShaderModule(dev, &smci, nullptr, &sm) == VK_SUCCESS, "vkCreateShaderModule");

        VkDescriptorSetLayoutBinding binds[10]{};
        for (uint32_t i = 0; i < 10u; ++i)
            binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = 10;
        dslci.pBindings = binds;
        check(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &p.dsl) == VK_SUCCESS, "dsl");

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(AttnStepPC)};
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
        if (capture_stats && has_exec_props)
            cpci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        if (can_force_wave32) {
            cpci.stage.pNext = &req_sg;
            if (has_full_subgroups)
                cpci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
        }
        cpci.layout = p.pl;
        check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe) == VK_SUCCESS, "vkCreateComputePipelines");
        vkDestroyShaderModule(dev, sm, nullptr);

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 10};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        check(vkCreateDescriptorPool(dev, &dpci, nullptr, &p.dpool) == VK_SUCCESS, "dpool");

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = p.dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &p.dsl;
        check(vkAllocateDescriptorSets(dev, &dsai, &p.ds) == VK_SUCCESS, "alloc ds");
        return p;
    }

    void bind_pipe(const Pipe& p, const Buf bufs[10]) {
        VkDescriptorBufferInfo dbis[10]{};
        VkWriteDescriptorSet wrs[10]{};
        for (uint32_t i = 0; i < 10u; ++i) {
            dbis[i] = {bufs[i].buf, 0, bufs[i].size};
            wrs[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, p.ds, i, 0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
        }
        vkUpdateDescriptorSets(dev, 10, wrs, 0, nullptr);
    }

    void free_pipe(Pipe& p) {
        if (p.dpool) vkDestroyDescriptorPool(dev, p.dpool, nullptr);
        if (p.pipe) vkDestroyPipeline(dev, p.pipe, nullptr);
        if (p.pl) vkDestroyPipelineLayout(dev, p.pl, nullptr);
        if (p.dsl) vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr);
        p = {};
    }

    VkCommandBuffer alloc_cb() {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        check(vkAllocateCommandBuffers(dev, &ai, &cb) == VK_SUCCESS, "alloc cb");
        return cb;
    }

    void submit_and_wait(VkCommandBuffer cb) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS, "submit");
        check(vkQueueWaitIdle(queue) == VK_SUCCESS, "waitIdle");
    }

    void print_exec_stats(const char* label, VkPipeline pipe) {
        if (!has_exec_props || !pGetExecProps || !pGetExecStats) return;
        VkPipelineInfoKHR pinfo{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipe};
        uint32_t nexec = 0;
        pGetExecProps(dev, &pinfo, &nexec, nullptr);
        std::vector<VkPipelineExecutablePropertiesKHR> eprops(nexec, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
        pGetExecProps(dev, &pinfo, &nexec, eprops.data());
        for (uint32_t ei = 0; ei < nexec; ++ei) {
            VkPipelineExecutableInfoKHR einfo{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipe, ei};
            uint32_t nst = 0;
            pGetExecStats(dev, &einfo, &nst, nullptr);
            std::vector<VkPipelineExecutableStatisticKHR> stats(nst, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
            pGetExecStats(dev, &einfo, &nst, stats.data());
            std::printf("[ACO %s] subgroupSize=%u", label, eprops[ei].subgroupSize);
            for (const auto& s : stats) {
                if (std::strcmp(s.name, "VGPRs") == 0 ||
                    std::strcmp(s.name, "Pre-Sched VGPRs") == 0 ||
                    std::strcmp(s.name, "SGPRs") == 0 ||
                    std::strcmp(s.name, "Spilled VGPRs") == 0 ||
                    std::strcmp(s.name, "Subgroups per SIMD") == 0 ||
                    std::strcmp(s.name, "Instructions") == 0 ||
                    std::strcmp(s.name, "Branches") == 0 ||
                    std::strcmp(s.name, "VMEM Clause") == 0 ||
                    std::strcmp(s.name, "SMEM Clause") == 0 ||
                    std::strcmp(s.name, "LDS size") == 0 ||
                    std::strcmp(s.name, "Code size") == 0) {
                    std::printf(" | %s=%llu", s.name, (unsigned long long)s.value.u64);
                }
            }
            std::printf("\n");
        }
    }

    void destroy() {
        if (pool) vkDestroyCommandPool(dev, pool, nullptr);
        if (dev) vkDestroyDevice(dev, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

static void record_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

static uint32_t g_chunks_for(uint32_t D, uint32_t G) {
    return (D == 128u) ? ((G + 15u) >> 4u) : ((G + 7u) >> 3u);
}

static void record_attn_p12(VkCommandBuffer cb, const VkCtx::Pipe& p, AttnStepPC pc) {
    uint32_t G = pc.n_q / pc.n_kv;
    uint32_t gx = pc.n_kv * g_chunks_for(pc.head_dim, G);
    pc.phase = 1u;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &p.ds, 0, nullptr);
    vkCmdPushConstants(cb, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, gx, pc.n_splits, 1u);
    if (pc.n_splits > 1u) {
        record_barrier(cb);
        pc.phase = 2u;
        vkCmdPushConstants(cb, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, pc.n_q, 1u, 1u);
    }
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    check(a.size() == b.size(), "size mismatch");
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        check(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite output");
        mx = std::max(mx, std::fabs((double)a[i] - (double)b[i]));
    }
    return mx;
}

// ============================================================================
// Parity Case Runner (populates KV via Phase 0 OR synthetic, runs Phase 1+2)
// ============================================================================
struct ParitySpec {
    const char* name;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t rot_dim;
    uint32_t flags;
    uint32_t max_slots;
    uint32_t n_write_tokens;  // tokens written via Phase 0
    uint32_t query_pos;       // pos passed to Phase 0 (for Q) and Phase 1/2
    uint32_t win_len;
    uint32_t hot_len;
    uint32_t recall_base;
    uint32_t recall_len;
    int32_t  mrope_delta;
    uint32_t kv_base_layers;  // offset in units of (n_kv * max_slots * head_stride)
    std::vector<uint32_t> splits_list;
    bool synthetic_minus128 = false;
    bool qsa_mode = false;
};

static void run_parity_case(VkCtx& vk, const VkCtx::Pipe& pipe, const ParitySpec& s, std::mt19937& rng) {
    const uint32_t D = s.head_dim;
    const bool kv_s8 = ((s.flags & 512u) != 0u) && (D == 128u);
    const uint32_t head_stride = kv_s8 ? 34u : ((D >> 3u) + (D >> 6u));
    const uint32_t q_stride = ((s.flags & 8u) != 0u) ? (D * 2u) : D;
    const uint32_t layer_u32 = s.n_kv * s.max_slots * head_stride;
    const uint32_t kv_base_u32 = s.kv_base_layers * layer_u32;
    const uint32_t total_kv_u32 = kv_base_u32 + layer_u32;
    const uint32_t max_sp = *std::max_element(s.splits_list.begin(), s.splits_list.end());

    std::uniform_real_distribution<float> dist(-1.2f, 1.2f);
    std::uniform_real_distribution<float> wdist(0.5f, 1.5f);

    // Misc layout: qn[D], kn[D], qb[n_q*D], kb[n_kv*D], vb[n_kv*D]
    uint32_t qn_off = 0u;
    uint32_t kn_off = qn_off + D;
    uint32_t qb_off = kn_off + D;
    uint32_t kb_off = qb_off + s.n_q * D;
    uint32_t vb_off = kb_off + s.n_kv * D;
    std::vector<float> misc(vb_off + s.n_kv * D);
    for (uint32_t i = 0; i < 2u * D; ++i) misc[i] = wdist(rng);
    for (size_t i = qb_off; i < misc.size(); ++i) misc[i] = dist(rng) * 0.2f;

    std::vector<float> q_in((size_t)s.n_q * q_stride);
    std::vector<float> k_in((size_t)s.n_kv * D);
    std::vector<float> v_in((size_t)s.n_kv * D);
    std::vector<float> q_rot_ref((size_t)s.n_q * D, 0.0f);
    std::vector<uint32_t> k_cache_ref(total_kv_u32, 0u);
    std::vector<uint32_t> v_cache_ref(total_kv_u32, 0u);
    std::vector<uint32_t> sel_pools(std::max<uint32_t>(32u, s.recall_base + s.recall_len + 8u), 0u);

    VkCtx::Buf bufs[10];
    bufs[0] = vk.make_buf(q_in.size() * 4);
    bufs[1] = vk.make_buf(k_in.size() * 4);
    bufs[2] = vk.make_buf(v_in.size() * 4);
    bufs[3] = vk.make_buf(misc.size() * 4);
    bufs[4] = vk.make_buf((size_t)s.n_q * D * 4);
    bufs[5] = vk.make_buf((size_t)total_kv_u32 * 4);
    bufs[6] = vk.make_buf((size_t)total_kv_u32 * 4);
    bufs[7] = vk.make_buf((size_t)s.n_q * D * 4);
    bufs[8] = vk.make_buf((size_t)s.n_q * max_sp * (D + 2u) * 4);
    bufs[9] = vk.make_buf(sel_pools.size() * 4);
    vk.bind_pipe(pipe, bufs);

    std::memcpy(bufs[3].mapped, misc.data(), misc.size() * 4);

    AttnStepPC pc{};
    pc.kv_base_u32 = kv_base_u32;
    pc.max_slots   = s.max_slots;
    pc.n_q         = s.n_q;
    pc.n_kv        = s.n_kv;
    pc.head_dim    = D;
    pc.rot_dim     = s.rot_dim;
    pc.flags       = s.flags;
    pc.qn_off      = qn_off;
    pc.kn_off      = kn_off;
    pc.qb_off      = qb_off;
    pc.kb_off      = kb_off;
    pc.vb_off      = vb_off;
    pc.rms_eps     = 1e-6f;
    pc.rope_theta  = 10000.0f;
    pc.attn_scale  = 1.0f / std::sqrt((float)D);
    pc.win_len     = s.win_len;
    pc.hot_len     = s.hot_len;
    pc.recall_base = s.recall_base;
    pc.recall_len  = s.recall_len;
    pc.mrope_delta = s.mrope_delta;

    // Populate KV slots either via Phase 0 (also validates Phase 0!) or directly via ref64/synthetic
    if (s.synthetic_minus128) {
        check(kv_s8, "synthetic_minus128 requires kv_s8");
        for (float& x : q_in) x = dist(rng);
        for (float& x : q_rot_ref) x = dist(rng);
        std::memcpy(bufs[0].mapped, q_in.data(), q_in.size() * 4);
        std::memcpy(bufs[4].mapped, q_rot_ref.data(), q_rot_ref.size() * 4);
        for (uint32_t h = 0; h < s.n_kv; ++h) {
            for (uint32_t sl = 0; sl < s.hot_len; ++sl) {
                uint32_t base = kv_base_u32 + (h * s.max_slots + sl) * 34u;
                for (uint32_t w = 0; w < 32u; ++w) {
                    if (sl == 0u) {
                        k_cache_ref[base + w] = 0x80808080u; // all -128
                        v_cache_ref[base + w] = 0x807F00FFu; // -1, 0, +127, -128
                    } else {
                        int8_t b0 = (int8_t)((int)(rng() % 256u) - 128);
                        int8_t b1 = (int8_t)((int)(rng() % 256u) - 128);
                        int8_t b2 = (int8_t)((int)(rng() % 256u) - 128);
                        int8_t b3 = (int8_t)((int)(rng() % 256u) - 128);
                        k_cache_ref[base + w] = ((uint32_t)(uint8_t)b0) | (((uint32_t)(uint8_t)b1) << 8)
                                              | (((uint32_t)(uint8_t)b2) << 16) | (((uint32_t)(uint8_t)b3) << 24);
                        v_cache_ref[base + w] = k_cache_ref[base + w] ^ 0x80017F80u;
                    }
                }
                k_cache_ref[base + 32u] = pack_h2(0.015f, 0.022f);
                k_cache_ref[base + 33u] = pack_h2(0.011f, 0.019f);
                v_cache_ref[base + 32u] = pack_h2(0.013f, 0.017f);
                v_cache_ref[base + 33u] = pack_h2(0.021f, 0.009f);
            }
        }
        std::memcpy(bufs[5].mapped, k_cache_ref.data(), k_cache_ref.size() * 4);
        std::memcpy(bufs[6].mapped, v_cache_ref.data(), v_cache_ref.size() * 4);
    } else {
        // Fill all potentially active slots quickly via ref64::phase0_ref, AND run GPU Phase 0 on the
        // final query token (and up to 4 real Phase 0 tokens) to exercise both Phase 0 and Phase 1+2!
        auto fill_slot_cpu = [&](uint32_t pos_i, uint32_t wslot) {
            for (float& x : q_in) x = dist(rng);
            for (float& x : k_in) x = dist(rng);
            for (float& x : v_in) x = dist(rng);
            AttnStepPC p0 = pc;
            p0.phase = 0u;
            p0.pos = pos_i;
            p0.write_slot = wslot;
            ref64::phase0_ref(p0, q_in, k_in, v_in, misc, q_rot_ref, k_cache_ref, v_cache_ref);
        };
        if (s.win_len > 0u) {
            uint32_t n_tok = s.query_pos + 1u;
            uint32_t start = (n_tok > s.max_slots) ? (n_tok - s.max_slots) : 0u;
            for (uint32_t p = start; p < s.query_pos; ++p) fill_slot_cpu(p, p % s.max_slots);
        } else {
            for (uint32_t t = 0; t < s.n_write_tokens; ++t) fill_slot_cpu(t, t);
            if (!s.qsa_mode && s.recall_len > 0u) {
                for (uint32_t r = 0; r < s.recall_len; ++r)
                    fill_slot_cpu(1000u + r, s.recall_base + r);
            }
        }
        std::memcpy(bufs[5].mapped, k_cache_ref.data(), k_cache_ref.size() * 4);
        std::memcpy(bufs[6].mapped, v_cache_ref.data(), v_cache_ref.size() * 4);

        // Run real GPU Phase 0 for query_pos!
        for (float& x : q_in) x = dist(rng);
        for (float& x : k_in) x = dist(rng);
        for (float& x : v_in) x = dist(rng);
        std::memcpy(bufs[0].mapped, q_in.data(), q_in.size() * 4);
        std::memcpy(bufs[1].mapped, k_in.data(), k_in.size() * 4);
        std::memcpy(bufs[2].mapped, v_in.data(), v_in.size() * 4);

        AttnStepPC p0 = pc;
        p0.phase = 0u;
        p0.pos = s.query_pos;
        p0.write_slot = (s.win_len > 0u) ? (s.query_pos % s.max_slots) : std::min(s.query_pos, s.max_slots - 1u);
        ref64::phase0_ref(p0, q_in, k_in, v_in, misc, q_rot_ref, k_cache_ref, v_cache_ref);

        VkCommandBuffer cb = vk.alloc_cb();
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pl, 0, 1, &pipe.ds, 0, nullptr);
        vkCmdPushConstants(cb, pipe.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p0), &p0);
        vkCmdDispatch(cb, s.n_q + s.n_kv, 1u, 1u);
        vkEndCommandBuffer(cb);
        vk.submit_and_wait(cb);
        vkFreeCommandBuffers(vk.dev, vk.pool, 1, &cb);

        // Verify GPU Phase 0 q_rot vs FP64 ref
        std::vector<float> q_rot_gpu((size_t)s.n_q * D);
        std::memcpy(q_rot_gpu.data(), bufs[4].mapped, q_rot_gpu.size() * 4);
        double q_err = max_abs_diff(q_rot_gpu, q_rot_ref);
        if (q_err > 5e-4) {
            std::fprintf(stderr, "[FAIL] %s phase0 q_rot err=%.3e\n", s.name, q_err);
            std::exit(1);
        }
        check(q_err <= 5e-4, "phase0 q_rot parity");

        // Read back the actual GPU-written quantized KV cache so Phase 1+2 parity is exact
        // (avoids 0.5 tie-breaking quantization noise between CPU and GPU Phase 0, while
        // also checking GPU vs CPU Phase 0 dequantized KV matches within 1 quant step!)
        std::vector<uint32_t> k_cache_gpu(total_kv_u32), v_cache_gpu(total_kv_u32);
        std::memcpy(k_cache_gpu.data(), bufs[5].mapped, (size_t)total_kv_u32 * 4);
        std::memcpy(v_cache_gpu.data(), bufs[6].mapped, (size_t)total_kv_u32 * 4);
        {
            uint32_t wsl = (s.win_len > 0u) ? (p0.pos % s.max_slots) : p0.write_slot;
            std::vector<double> dk_g, dk_r, dv_g, dv_r;
            double max_kv_err = 0.0;
            for (uint32_t h = 0; h < s.n_kv; ++h) {
                uint32_t base = kv_base_u32 + (h * s.max_slots + wsl) * head_stride;
                ref64::dequant_vec(k_cache_gpu, base, D, kv_s8, dk_g);
                ref64::dequant_vec(k_cache_ref, base, D, kv_s8, dk_r);
                ref64::dequant_vec(v_cache_gpu, base, D, kv_s8, dv_g);
                ref64::dequant_vec(v_cache_ref, base, D, kv_s8, dv_r);
                for (uint32_t e = 0; e < D; ++e) {
                    max_kv_err = std::max(max_kv_err, std::fabs(dk_g[e] - dk_r[e]));
                    max_kv_err = std::max(max_kv_err, std::fabs(dv_g[e] - dv_r[e]));
                }
            }
            // Allow <= 1 quant step on rounding boundary (~0.02 for S8, ~0.35 for S4)
            double kv_tol = kv_s8 ? 0.05 : 0.45;
            if (max_kv_err > kv_tol) {
                std::fprintf(stderr, "[FAIL] %s phase0 kv dequant err=%.3e > %.3e\n", s.name, max_kv_err, kv_tol);
                std::exit(1);
            }
            check(max_kv_err <= kv_tol, "phase0 kv dequant parity");
        }
        q_rot_ref = q_rot_gpu;
        k_cache_ref = k_cache_gpu;
        v_cache_ref = v_cache_gpu;
    }

    if (s.qsa_mode) {
        uint32_t max_pool = (std::min(s.query_pos + 1u, s.max_slots)) / 4u;
        std::vector<uint32_t> all_pools(max_pool);
        for (uint32_t i = 0; i < max_pool; ++i) all_pools[i] = i;
        std::shuffle(all_pools.begin(), all_pools.end(), rng);
        check(s.recall_len <= max_pool, "qsa recall_len <= max_pool");
        for (uint32_t i = 0; i < s.recall_len; ++i) sel_pools[s.recall_base + i] = all_pools[i];
        std::memcpy(bufs[9].mapped, sel_pools.data(), sel_pools.size() * 4);
    }

    pc.pos = s.query_pos;
    std::vector<float> a_ref;
    ref64::attn_from_kv_ref(pc, q_in, q_rot_ref, k_cache_ref, v_cache_ref, sel_pools, a_ref);

    double worst = 0.0;
    for (uint32_t sp : s.splits_list) {
        pc.n_splits = sp;
        std::memset(bufs[7].mapped, 0, (size_t)s.n_q * D * 4);
        VkCommandBuffer cb = vk.alloc_cb();
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);
        record_attn_p12(cb, pipe, pc);
        vkEndCommandBuffer(cb);
        vk.submit_and_wait(cb);
        vkFreeCommandBuffers(vk.dev, vk.pool, 1, &cb);

        std::vector<float> a_gpu((size_t)s.n_q * D);
        std::memcpy(a_gpu.data(), bufs[7].mapped, a_gpu.size() * 4);
        double err = max_abs_diff(a_gpu, a_ref);
        worst = std::max(worst, err);
        if (err > 1e-4) {
            std::fprintf(stderr, "[FAIL] %s (n_splits=%u): max_abs_diff=%.3e > 1e-4\n", s.name, sp, err);
            std::exit(1);
        }
        check(err <= 1e-4, "phase12 FP64 parity");
    }
    std::printf("  [PASS] %-36s D=%3u nq=%2u nkv=%u flags=0x%03x worst=%.2e\n",
                s.name, D, s.n_q, s.n_kv, s.flags, worst);

    for (int i = 0; i < 10; ++i) vk.free_buf(bufs[i]);
}

// ============================================================================
// Optional Interleaved GPU-Timestamp A/B Microbenchmark
// ============================================================================
static std::vector<unsigned char> load_spv_file(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    check(!!f, "open OROCHI_BENCH_BASE_SPV");
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<unsigned char> out(sz);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)sz);
    return out;
}

struct BenchCase {
    const char* name;
    uint32_t n_q, n_kv, D, flags, hot_len, recall_len, n_splits;
    bool qsa;
};

static void run_ab_benchmark(VkCtx& vk, const char* base_spv_path) {
    auto base_spv = load_spv_file(base_spv_path);
    std::vector<unsigned char> opt_spv_buf;
    const unsigned char* opt_ptr = attn_gqa_step_spv;
    size_t opt_len = attn_gqa_step_spv_len;
    if (const char* opt_path = std::getenv("OROCHI_BENCH_OPT_SPV")) {
        if (opt_path[0] != '\0') {
            opt_spv_buf = load_spv_file(opt_path);
            opt_ptr = opt_spv_buf.data();
            opt_len = opt_spv_buf.size();
        }
    }
    VkCtx::Pipe p_base = vk.make_pipe(base_spv.data(), base_spv.size(), true);
    VkCtx::Pipe p_opt  = vk.make_pipe(opt_ptr, opt_len, true);

    std::printf("\n=== RADV ACO Pipeline Executable Properties ===\n");
    vk.print_exec_stats("BASE", p_base.pipe);
    vk.print_exec_stats("OPT ", p_opt.pipe);

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qpool = VK_NULL_HANDLE;
    check(vkCreateQueryPool(vk.dev, &qpci, nullptr, &qpool) == VK_SUCCESS, "queryPool");

    const std::vector<BenchCase> cases = {
        // Dory2-24B S8 (D=128, nq=24, nkv=8, G=3, kv_s8=1)
        {"Dory2_S8_G3_256",          24, 8, 128, 512,   256,    0,  8, false},
        {"Dory2_S8_G3_4K",           24, 8, 128, 512,  4096,    0, 32, false},
        {"Dory2_S8_G3_16K",          24, 8, 128, 512, 16384,    0, 64, false},
        {"Dory2_S8_G3_64K",          24, 8, 128, 512, 65536,    0, 64, false},
        {"Dory2_S8_G3_Vault_4K+2K",  24, 8, 128, 512,  4096, 2048, 32, false},
        // Universal S8 across G=4, 8, 16
        {"Univ_S8_G4_16K",           32, 8, 128, 512, 16384,    0, 64, false},
        {"Univ_S8_G8_16K",           32, 4, 128, 512, 16384,    0, 64, false},
        {"Univ_S8_G8_64K",           32, 4, 128, 512, 65536,    0, 64, false},
        {"Univ_S8_G16_16K",          64, 4, 128, 512, 16384,    0, 64, false},
        {"Univ_S8_G16_64K",          64, 4, 128, 512, 65536,    0, 64, false},
        // Universal S4 D=128 & D=256 (dense + QSA)
        {"Univ_S4_D128_G3_16K",      24, 8, 128,   0, 16384,    0, 64, false},
        {"Univ_S4_D128_G8_16K",      32, 4, 128,   0, 16384,    0, 64, false},
        {"Univ_S4_D128_G16_16K",     64, 4, 128,   0, 16384,    0, 64, false},
        {"Univ_S4_D256_G6_16K",      24, 4, 256,   0, 16384,    0, 64, false},
        {"Univ_S4_D256_G8_16K",      32, 4, 256,   0, 16384,    0, 64, false},
        {"Univ_S4_D256_G8_QSA_512p", 32, 4, 256, 128, 16384,  512, 32, true},
    };

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::printf("\n=== Interleaved Live-RADV A/B Microbenchmark (Phase 1+2, GPU Timestamps, 24 rounds) ===\n");
    std::printf("%-26s | %9s | %9s | %8s | %9s\n", "Case", "Base (us)", "Opt (us)", "Speedup", "A/B diff");
    std::printf("---------------------------+-----------+-----------+----------+----------\n");

    for (const auto& c : cases) {
        const bool kv_s8 = ((c.flags & 512u) != 0u) && (c.D == 128u);
        const uint32_t hstr = kv_s8 ? 34u : ((c.D >> 3u) + (c.D >> 6u));
        const uint32_t max_slots = c.qsa ? c.hot_len : (c.hot_len + c.recall_len);
        const uint32_t kv_u32 = c.n_kv * max_slots * hstr;

        std::vector<float> q_rot((size_t)c.n_q * c.D);
        for (float& x : q_rot) x = dist(rng);
        std::vector<uint32_t> kc(kv_u32), vc(kv_u32);
        // Fast deterministic quantized KV fill
        uint32_t sc_pack = pack_h2(0.02f, 0.02f);
        for (uint32_t h = 0; h < c.n_kv; ++h) {
            for (uint32_t t = 0; t < max_slots; ++t) {
                uint32_t b = (h * max_slots + t) * hstr;
                uint32_t pat = (h * 0x9E3779B1u) ^ (t * 0x85EBCA77u);
                uint32_t n_data = kv_s8 ? 32u : (c.D >> 3u);
                for (uint32_t w = 0; w < n_data; ++w) {
                    pat = pat * 1664525u + 1013904223u;
                    kc[b + w] = pat;
                    vc[b + w] = pat ^ 0x5A3C1E0Fu;
                }
                for (uint32_t w = n_data; w < hstr; ++w) {
                    kc[b + w] = sc_pack;
                    vc[b + w] = sc_pack;
                }
            }
        }
        std::vector<uint32_t> sel(std::max<uint32_t>(16u, c.recall_len + 4u), 0u);
        if (c.qsa) {
            for (uint32_t i = 0; i < c.recall_len; ++i) sel[1u + i] = (i * 7u) % (c.hot_len / 4u);
        }

        VkCtx::Buf bufs[10];
        bufs[0] = vk.make_buf(64, true);
        bufs[1] = vk.make_buf(64, true);
        bufs[2] = vk.make_buf(64, true);
        bufs[3] = vk.make_buf(64, true);
        bufs[4] = vk.make_buf(q_rot.size() * 4, true);
        bufs[5] = vk.make_buf((VkDeviceSize)kv_u32 * 4, true);
        bufs[6] = vk.make_buf((VkDeviceSize)kv_u32 * 4, true);
        bufs[7] = vk.make_buf(q_rot.size() * 4, true);
        bufs[8] = vk.make_buf((VkDeviceSize)c.n_q * c.n_splits * (c.D + 2u) * 4, true);
        bufs[9] = vk.make_buf(sel.size() * 4, true);

        vk.upload_to_device(bufs[4], q_rot.data(), q_rot.size() * 4);
        vk.upload_to_device(bufs[5], kc.data(), (VkDeviceSize)kv_u32 * 4);
        vk.upload_to_device(bufs[6], vc.data(), (VkDeviceSize)kv_u32 * 4);
        vk.upload_to_device(bufs[9], sel.data(), sel.size() * 4);

        vk.bind_pipe(p_base, bufs);
        vk.bind_pipe(p_opt,  bufs);

        AttnStepPC pc{};
        pc.max_slots   = max_slots;
        pc.n_q         = c.n_q;
        pc.n_kv        = c.n_kv;
        pc.head_dim    = c.D;
        pc.rot_dim     = c.D;
        pc.flags       = c.flags;
        pc.attn_scale  = 1.0f / std::sqrt((float)c.D);
        pc.n_splits    = c.n_splits;
        pc.pos         = max_slots - 1u;
        pc.hot_len     = c.hot_len;
        pc.recall_base = c.qsa ? 1u : c.hot_len;
        pc.recall_len  = c.recall_len;

        auto make_bench_cb = [&](const VkCtx::Pipe& p) {
            VkCommandBuffer cb = vk.alloc_cb();
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkBeginCommandBuffer(cb, &bi);
            vkCmdResetQueryPool(cb, qpool, 0, 2);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
            record_attn_p12(cb, p, pc);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
            vkEndCommandBuffer(cb);
            return cb;
        };
        VkCommandBuffer cb_a = make_bench_cb(p_base);
        VkCommandBuffer cb_b = make_bench_cb(p_opt);

        auto run_one = [&](VkCommandBuffer cb) -> double {
            vk.submit_and_wait(cb);
            uint64_t ts[2] = {0, 0};
            check(vkGetQueryPoolResults(vk.dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS, "queryResults");
            return (double)(ts[1] - ts[0]) * (double)vk.timestamp_period_ns * 1e-3; // microseconds
        };

        // Verify A vs B numerical parity on this exact case
        std::vector<float> out_a(q_rot.size()), out_b(q_rot.size());
        run_one(cb_a);
        vk.download_from_device(bufs[7], out_a.data(), out_a.size() * 4);
        run_one(cb_b);
        vk.download_from_device(bufs[7], out_b.data(), out_b.size() * 4);
        double ab_diff = max_abs_diff(out_a, out_b);
        check(ab_diff <= 1e-4, "A/B bench parity");

        // Warmup
        for (int w = 0; w < 6; ++w) { run_one(cb_a); run_one(cb_b); }

        // Interleaved ABBA rounds
        constexpr int N_ROUNDS = 24;
        std::vector<double> ta, tb;
        ta.reserve(N_ROUNDS); tb.reserve(N_ROUNDS);
        for (int r = 0; r < N_ROUNDS; ++r) {
            if ((r & 1) == 0) {
                ta.push_back(run_one(cb_a));
                tb.push_back(run_one(cb_b));
            } else {
                tb.push_back(run_one(cb_b));
                ta.push_back(run_one(cb_a));
            }
        }
        std::sort(ta.begin(), ta.end());
        std::sort(tb.begin(), tb.end());
        double med_a = 0.5 * (ta[N_ROUNDS/2 - 1] + ta[N_ROUNDS/2]);
        double med_b = 0.5 * (tb[N_ROUNDS/2 - 1] + tb[N_ROUNDS/2]);
        std::printf("%-26s | %9.1f | %9.1f | %7.3fx | %.2e\n",
                    c.name, med_a, med_b, med_a / std::max(med_b, 1e-6), ab_diff);

        vkFreeCommandBuffers(vk.dev, vk.pool, 1, &cb_a);
        vkFreeCommandBuffers(vk.dev, vk.pool, 1, &cb_b);
        for (int i = 0; i < 10; ++i) vk.free_buf(bufs[i]);
    }

    vkDestroyQueryPool(vk.dev, qpool, nullptr);
    vk.free_pipe(p_base);
    vk.free_pipe(p_opt);
}

int main() {
    VkCtx vk;
    if (!vk.init()) {
        std::printf("[SKIP] No Vulkan 1.2 compute device available.\n");
        return 0;
    }
    std::printf("=== test_attn_gqa_step on %s (wave32_ctrl=%d full_sg=%d exec_props=%d) ===\n",
                vk.gpu_name.c_str(), (int)vk.can_force_wave32, (int)vk.has_full_subgroups, (int)vk.has_exec_props);

    VkCtx::Pipe pipe = vk.make_pipe(attn_gqa_step_spv, attn_gqa_step_spv_len, true);
    vk.print_exec_stats("CURR", pipe.pipe);

    std::mt19937 rng(20260701u);

    const std::vector<ParitySpec> specs = {
        // --- Suite 1: D=128 Lossless S8 (flags & 512) ---
        {"D128_S8_Dory2_G3_t1",         24, 8, 128, 128, 512,        64,   1,   0,  0,   1,  0,  0,  0, 0, {1}},
        {"D128_S8_Dory2_G3_t7",         24, 8, 128, 128, 512,        64,   7,   6,  0,   7,  0,  0,  0, 0, {1, 4}},
        {"D128_S8_Dory2_G3_t63",        24, 8, 128, 128, 512,        64,  63,  62,  0,  63,  0,  0,  0, 0, {1, 4, 16, 64}},
        {"D128_S8_Dory2_G3_t131",       24, 8, 128, 128, 512,       160, 131, 130,  0, 131,  0,  0,  0, 0, {1, 8, 32}},
        {"D128_S8_G1_t131",              2, 2, 128, 128, 512,       160, 131, 130,  0, 131,  0,  0,  0, 0, {1, 8}},
        {"D128_S8_G2_t131",              4, 2, 128, 128, 512,       160, 131, 130,  0, 131,  0,  0,  0, 0, {1, 8}},
        {"D128_S8_G4_t131",              8, 2, 128, 128, 512,       160, 131, 130,  0, 131,  0,  0,  0, 0, {1, 8}},
        {"D128_S8_G5_t131",             10, 2, 128, 128, 512,       160, 131, 130,  0, 131,  0,  0,  0, 0, {1, 8}},
        {"D128_S8_G7_t131",             14, 2, 128, 128, 512,       160, 131, 130,  0, 131,  0,  0,  0, 0, {1, 8}},
        {"D128_S8_G8_t131",             16, 2, 128, 128, 512,       160, 131, 130,  0, 131,  0,  0,  0, 0, {1, 8}},
        {"D128_S8_G9_t131",             18, 2, 128, 128, 512,       160, 131, 130,  0, 131,  0,  0,  0, 0, {1, 8}},
        {"D128_S8_G12_t131",            24, 2, 128, 128, 512,       160, 131, 130,  0, 131,  0,  0,  0, 0, {1, 8}},
        {"D128_S8_G16_t131",            32, 2, 128, 128, 512,       160, 131, 130,  0, 131,  0,  0,  0, 0, {1, 8}},
        {"D128_S8_G17_2chunks_t67",     34, 2, 128, 128, 512,        96,  67,  66,  0,  67,  0,  0,  0, 0, {1, 4}},
        {"D128_S8_Vault_Hot53_Rec41",   24, 8, 128, 128, 512,       160,  53,  52,  0,  53, 96, 41,  0, 1, {1, 4, 16}},
        {"D128_S8_SWA_RingWrap",         8, 2, 128, 128, 512,        48,   0,  83, 48,   0,  0,  0,  0, 0, {1, 4}},
        {"D128_S8_QGate",               16, 2, 128, 128, 512|8,      80,  71,  70,  0,  71,  0,  0,  0, 0, {1, 4}},
        {"D128_S8_NormBiasPropMRope",    6, 2, 128,  64, 512|1|2|4|16|64, 80, 59, 58, 0, 59, 0, 0, -7, 0, {1, 4}},
        {"D128_S8_KEqV",                 8, 2, 128, 128, 512|32,     64,  43,  42,  0,  43,  0,  0,  0, 0, {1, 4}},
        {"D128_S8_SynthMinus128",       12, 2, 128, 128, 512,        64,   0,  44,  0,  45,  0,  0,  0, 0, {1, 4}, true, false},

        // --- Suite 2: D=128 S4 ---
        {"D128_S4_G3_t133",             24, 8, 128, 128,   0,       160, 133, 132,  0, 133,  0,  0,  0, 0, {1, 8}},
        {"D128_S4_G7_t133",             14, 2, 128, 128,   0,       160, 133, 132,  0, 133,  0,  0,  0, 0, {1, 8}},
        {"D128_S4_G16_QGate_t133",      32, 2, 128, 128,   8,       160, 133, 132,  0, 133,  0,  0,  0, 0, {1, 8}},
        {"D128_S4_Vault_Hot45_Rec37",   16, 2, 128, 128,   0,       160,  45,  44,  0,  45, 80, 37,  0, 1, {1, 4, 16}},
        {"D128_S4_SWA_RingWrap",        12, 2, 128, 128,   0,        40,   0,  67, 40,   0,  0,  0,  0, 0, {1, 4}},

        // --- Suite 3: D=256 S4 + QSA sparse (flags & 128) ---
        {"D256_S4_G1_t131",              2, 2, 256, 256,   0,       160, 131, 130,  0, 131,  0,  0,  0, 0, {1, 8}},
        {"D256_S4_G2_t131",              4, 2, 256, 256,   0,       160, 131, 130,  0, 131,  0,  0,  0, 0, {1, 8}},
        {"D256_S4_G4_Vault",             8, 2, 256, 256,   0,       160,  51,  50,  0,  51, 88, 33,  0, 0, {1, 4}},
        {"D256_S4_G6_QGate_t131",       12, 2, 256, 256,   8,       160, 131, 130,  0, 131,  0,  0,  0, 0, {1, 8}},
        {"D256_S4_G8_SWA_RingWrap",     16, 2, 256, 256,   0,        44,   0,  73, 44,   0,  0,  0,  0, 0, {1, 4}},
        {"D256_S4_G6_QSA_Sparse",       12, 2, 256, 256, 128,       220, 203, 202,  0, 203,  5, 19,  0, 0, {1, 4}, false, true},
        {"D256_S4_G8_QSA_QGate",        16, 2, 256, 256, 128|8,     220, 203, 202,  0, 203,  1, 23,  0, 0, {1, 4}, false, true},

        // --- Suite 4: D=64 & D=512 S4 ---
        {"D64_S4_G4_Vault_QGate",        8, 2,  64,  64,   8,       128,  41,  40,  0,  41, 64, 27,  0, 0, {1, 4}},
        {"D64_S4_G4_SWA_RingWrap",       8, 2,  64,  64,   0,        32,   0,  55, 32,   0,  0,  0,  0, 0, {1, 4}},
        {"D512_S4_G4_Vault_QGate",       8, 2, 512, 512,   8,        96,  29,  28,  0,  29, 48, 19,  0, 0, {1, 4}},
        {"D512_S4_G2_SWA_RingWrap",      4, 2, 512, 512,   0,        24,   0,  41, 24,   0,  0,  0,  0, 0, {1, 4}},
    };

    for (const auto& s : specs) run_parity_case(vk, pipe, s, rng);
    std::printf("=== ALL %zu PARITY CASES PASSED (%d checks) ===\n", specs.size(), g_checks);

    vk.free_pipe(pipe);

    if (const char* base_spv = std::getenv("OROCHI_BENCH_BASE_SPV")) {
        if (base_spv[0] != '\0') run_ab_benchmark(vk, base_spv);
    }

    vk.destroy();
    return 0;
}
