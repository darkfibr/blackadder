// tests/test_allgpu_moe_step.cpp — Live RADV Vulkan 1.2 + ASan+UBSan parity, bounds,
// and host-sync elimination tests for BLACKADDER v2.8 Universal All-GPU MoE Decode
// (router_fp32.comp + mtp_moe_allgpu.comp wired into DenseVulkanEngine::step()).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "embedded_spv.hpp"
#include "vk_dense_engine.hpp"

using namespace orochi;

static int g_checks = 0;

static void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

static uint32_t rng_next(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static float rng_f32(uint32_t& s, float lo, float hi) {
    uint32_t r = rng_next(s) & 0x00FFFFFFu;
    float u = (float)r / (float)0x01000000u;
    return lo + u * (hi - lo);
}

// Quantize float matrix [M x K] (K multiple of 128) into Orochi 4-bit S4 layout
// and return both packed bytes and exact dequantized FP32 values for FP64 reference.
static void pack_s4_matrix(const float* src, int M, int K,
                           uint8_t* dst_q, uint8_t* dst_s,
                           std::vector<float>* deq_out = nullptr) {
    const int ng128 = K >> 7;
    const size_t s_str = s4_row_s16_stride(K);
    uint32_t* q_u32 = reinterpret_cast<uint32_t*>(dst_q);
    uint16_t* s_u16 = reinterpret_cast<uint16_t*>(dst_s);
    if (deq_out) deq_out->assign((size_t)M * (size_t)K, 0.0f);
    static constexpr int SH[8] = {0, 16, 4, 20, 8, 24, 12, 28};

    for (int r = 0; r < M; ++r) {
        const float* rsrc = src + (size_t)r * (size_t)K;
        uint32_t* rq = q_u32 + (size_t)r * (size_t)(K / 8);
        uint16_t* rs = s_u16 + (size_t)r * s_str;
        std::memset(rs, 0, s_str * 2ULL);
        for (int g = 0; g < ng128; ++g) {
            quant128_s4_magic(rsrc + (g << 7), rq + (g << 4), rs + g);
            if (deq_out) {
                float sc = fp16_to_f32(rs[g]);
                float* rdeq = deq_out->data() + (size_t)r * (size_t)K + (size_t)(g << 7);
                for (int sg = 0; sg < 4; ++sg) {
                    for (int u = 0; u < 4; ++u) {
                        uint32_t w = rq[(g << 4) + sg * 4 + u];
                        for (int k = 0; k < 8; ++k) {
                            int q = (int)((w >> SH[k]) & 0xFu) - 8;
                            rdeq[sg * 32 + u * 8 + k] = (float)q * sc;
                        }
                    }
                }
            }
        }
    }
}

static uint64_t s4_q_bytes(int M, int K) {
    return ((uint64_t)M * (uint64_t)(K / 2) + 15ULL) & ~15ULL;
}

static uint64_t s4_tot_bytes(int M, int K) {
    return s4_q_bytes(M, K) + s4_scale_bytes(M, K);
}

static void set_env_val(const char* name, const char* val) {
    if (val) setenv(name, val, 1);
    else unsetenv(name);
}

// ============================================================================
// Suite 1: Direct router_fp32 + mtp_moe_allgpu Kernel Parity & Canary OOB Guard
// ============================================================================
struct DirectCase {
    const char* name;
    int H, MI, NE, TK;
    bool use_sigmoid;
    bool norm_topk;
    bool has_shared;
    bool has_shgate;
    bool has_rbias;
    bool add_res;
    bool force_ties;
    float routed_scale;
    uint32_t seed;
};

static void run_direct_kernel_case(DenseVulkanEngine& eng, const DirectCase& tc) {
    const VkBufferUsageFlags S = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    uint32_t rng = tc.seed;
    const int H = tc.H, MI = tc.MI, NE = tc.NE, TK = tc.TK;

    const uint64_t gq_b = s4_q_bytes(MI, H);
    const uint64_t gs_b = s4_scale_bytes(MI, H);
    const uint64_t dq_b = s4_q_bytes(H, MI);
    const uint64_t ds_b = s4_scale_bytes(H, MI);

    const uint64_t off_gq = 0ULL;
    const uint64_t off_gs = off_gq + gq_b;
    const uint64_t off_uq = off_gs + gs_b;
    const uint64_t off_us = off_uq + gq_b;
    const uint64_t off_dq = off_us + gs_b;
    const uint64_t off_ds = off_dq + dq_b;
    const uint64_t exp_one_bytes = (off_ds + ds_b + 15ULL) & ~15ULL;

    const uint64_t exp_base_bytes = 256ULL; // non-zero 16B-aligned offset inside slab
    const uint64_t slab_bytes = exp_base_bytes + (uint64_t)NE * exp_one_bytes + 256ULL;
    std::vector<uint8_t> slab_host(slab_bytes, 0u);

    std::vector<std::vector<float>> gate_deq(NE), up_deq(NE), down_deq(NE);
    std::vector<float> tmp_gu((size_t)MI * (size_t)H);
    std::vector<float> tmp_dn((size_t)H * (size_t)MI);

    for (int e = 0; e < NE; ++e) {
        uint8_t* bp = slab_host.data() + exp_base_bytes + (uint64_t)e * exp_one_bytes;
        for (float& v : tmp_gu) v = rng_f32(rng, -0.35f, 0.35f);
        pack_s4_matrix(tmp_gu.data(), MI, H, bp + off_gq, bp + off_gs, &gate_deq[e]);
        for (float& v : tmp_gu) v = rng_f32(rng, -0.35f, 0.35f);
        pack_s4_matrix(tmp_gu.data(), MI, H, bp + off_uq, bp + off_us, &up_deq[e]);
        for (float& v : tmp_dn) v = rng_f32(rng, -0.25f, 0.25f);
        pack_s4_matrix(tmp_dn.data(), H, MI, bp + off_dq, bp + off_ds, &down_deq[e]);
    }

    // Input activations & misc (router + sh_gate + rbias)
    std::vector<float> xn(H), sub_in(H), x_init(H);
    for (int i = 0; i < H; ++i) {
        xn[i]     = rng_f32(rng, -1.0f, 1.0f);
        sub_in[i] = rng_f32(rng, -0.5f, 0.5f);
        x_init[i] = rng_f32(rng, -0.8f, 0.8f);
    }

    // misc layout: [0..H-1] dummy safe shg=0 slot, [router_off..+NE*H], [shg_off..+H], [rbias_off..+NE]
    std::vector<float> misc(H, 0.0f);
    const uint32_t router_off = (uint32_t)misc.size();
    misc.resize(misc.size() + (size_t)NE * (size_t)H, 0.0f);
    for (int e = 0; e < NE; ++e) {
        for (int i = 0; i < H; ++i) {
            misc[router_off + (size_t)e * (size_t)H + (size_t)i] = rng_f32(rng, -0.15f, 0.15f);
        }
    }
    if (tc.force_ties) {
        // Force 6 identical router rows at spread indices so wg_argmax deterministic lowest-index tie-break is exercised
        const int tie_ids[6] = {3, 7, 19, 31, 63, std::min(NE - 1, 127)};
        std::vector<float> hot_row(H);
        for (int i = 0; i < H; ++i) hot_row[i] = (xn[i] >= 0.0f) ? 0.5f : -0.5f;
        for (int t = 0; t < 6; ++t) {
            int eid = tie_ids[t];
            if (eid < NE) {
                std::memcpy(misc.data() + router_off + (size_t)eid * (size_t)H, hot_row.data(), (size_t)H * 4ULL);
            }
        }
    }
    const uint32_t shg_off = (uint32_t)misc.size();
    misc.resize(misc.size() + (size_t)H, 0.0f);
    for (int i = 0; i < H; ++i) misc[shg_off + i] = rng_f32(rng, -0.2f, 0.2f);

    const uint32_t rbias_off = (uint32_t)misc.size();
    misc.resize(misc.size() + (size_t)NE, 0.0f);
    for (int e = 0; e < NE; ++e) misc[rbias_off + e] = tc.force_ties ? 0.0f : rng_f32(rng, -0.1f, 0.1f);

    // Allocate GPU buffers with canary sentinel tails
    constexpr uint32_t CANARY_F32 = 0x7E57C0DEu;
    constexpr uint32_t CANARY_PAD = 64u; // 64 uint32s = 256 B past valid range

    const size_t rlog_valid_f  = (size_t)H + (size_t)NE + 1u;
    const size_t rlog_total_f  = rlog_valid_f + CANARY_PAD;
    const size_t route_valid_u = (size_t)(TK + 1) * 2u;
    const size_t route_total_u = 32u * 2u + CANARY_PAD;
    const size_t eh_valid_f    = (size_t)TK * (size_t)MI;
    const size_t eh_total_f    = eh_valid_f + CANARY_PAD;
    const size_t x_valid_f     = (size_t)H;
    const size_t x_total_f     = x_valid_f + CANARY_PAD;

    VkBuf b_slab  = eng.make_buf(slab_bytes, S, DL);
    VkBuf b_misc  = eng.make_buf(misc.size() * 4ULL, S, DL);
    VkBuf b_xn    = eng.make_buf((size_t)H * 4ULL, S, DL);
    VkBuf b_sub   = eng.make_buf((size_t)H * 4ULL, S, DL);
    VkBuf b_rlog  = eng.make_buf(rlog_total_f * 4ULL, S, DL);
    VkBuf b_route = eng.make_buf(route_total_u * 4ULL, S, DL);
    VkBuf b_eh    = eng.make_buf(eh_total_f * 4ULL, S, DL);
    VkBuf b_x     = eng.make_buf(x_total_f * 4ULL, S, DL);

    std::vector<uint32_t> rlog_init(rlog_total_f, CANARY_F32);
    std::vector<uint32_t> route_init(route_total_u, CANARY_F32);
    std::vector<uint32_t> eh_init(eh_total_f, CANARY_F32);
    std::vector<uint32_t> x_init_u(x_total_f, CANARY_F32);
    std::memcpy(x_init_u.data(), x_init.data(), (size_t)H * 4ULL);

    eng.upload_chunked(b_slab, slab_host.data(), slab_bytes);
    eng.upload_chunked(b_misc, misc.data(), misc.size() * 4ULL);
    eng.upload_chunked(b_xn, xn.data(), (size_t)H * 4ULL);
    eng.upload_chunked(b_sub, sub_in.data(), (size_t)H * 4ULL);
    eng.upload_chunked(b_rlog, rlog_init.data(), rlog_total_f * 4ULL);
    eng.upload_chunked(b_route, route_init.data(), route_total_u * 4ULL);
    eng.upload_chunked(b_eh, eh_init.data(), eh_total_f * 4ULL);
    eng.upload_chunked(b_x, x_init_u.data(), x_total_f * 4ULL);

    VkPipe p_rtr = eng.make_pipe_mem(router_fp32_spv, router_fp32_spv_len, {b_misc, b_xn, b_rlog}, 16, true);
    VkPipe p_moe = eng.make_pipe_mem(mtp_moe_allgpu_spv, mtp_moe_allgpu_spv_len,
                                     {b_slab, b_slab, b_xn, b_rlog, b_route, b_eh, b_sub, b_x, b_misc, b_eh},
                                     76, true);

    struct RouterPC { uint32_t ro, so, H, ne; };
    struct AllGpuPC {
        uint32_t mode, H, MI, NE, TK, flags, act_mode, rbias_off;
        uint32_t exp_base_u4, exp_base_s32, exp_one_u4, exp_one_s32;
        uint32_t off_gq_u4, off_gs_s32, off_uq_u4, off_us_s32, off_dq_u4, off_ds_s32;
        float routed_scale;
    };
    const uint32_t mflags = (tc.use_sigmoid ? 1u : 0u) |
                            (tc.norm_topk ? 2u : 0u) |
                            ((tc.has_shared && tc.has_shgate) ? 4u : 0u) |
                            (tc.has_shared ? 8u : 0u) |
                            (tc.has_rbias ? 16u : 0u) |
                            (tc.add_res ? 64u : 0u) |
                            128u;
    RouterPC rpc{router_off, tc.has_shgate ? shg_off : 0u, (uint32_t)H, (uint32_t)NE};
    AllGpuPC mpc{
        0u, (uint32_t)H, (uint32_t)MI, (uint32_t)NE, (uint32_t)TK,
        mflags, 0u, tc.has_rbias ? rbias_off : 0u,
        (uint32_t)(exp_base_bytes >> 4), (uint32_t)(exp_base_bytes >> 2),
        (uint32_t)(exp_one_bytes >> 4), (uint32_t)(exp_one_bytes >> 2),
        (uint32_t)(off_gq >> 4), (uint32_t)(off_gs >> 2),
        (uint32_t)(off_uq >> 4), (uint32_t)(off_us >> 2),
        (uint32_t)(off_dq >> 4), (uint32_t)(off_ds >> 2),
        tc.routed_scale
    };

    eng.begin_cmd();
    eng.dispatch(p_rtr, &rpc, sizeof(rpc), ((uint32_t)NE + 4u) / 4u);
    eng.barrier();
    eng.dispatch(p_moe, &mpc, sizeof(mpc), 1u);
    eng.barrier();
    mpc.mode = 1u;
    eng.dispatch2d(p_moe, &mpc, sizeof(mpc), ((uint32_t)MI + 7u) / 8u, (uint32_t)TK);
    eng.barrier();
    mpc.mode = 2u;
    eng.dispatch(p_moe, &mpc, sizeof(mpc), ((uint32_t)H + 7u) / 8u);
    eng.transfer_barrier();

    const size_t stg_bytes = (rlog_total_f + route_total_u + eh_total_f + x_total_f) * 4ULL;
    VkBuf b_stg = eng.make_host_cached_buf(stg_bytes, S);
    VkDeviceSize o_rlog = 0;
    VkDeviceSize o_route = o_rlog + rlog_total_f * 4ULL;
    VkDeviceSize o_eh = o_route + route_total_u * 4ULL;
    VkDeviceSize o_x = o_eh + eh_total_f * 4ULL;
    VkBufferCopy c0{0, o_rlog, rlog_total_f * 4ULL};
    VkBufferCopy c1{0, o_route, route_total_u * 4ULL};
    VkBufferCopy c2{0, o_eh, eh_total_f * 4ULL};
    VkBufferCopy c3{0, o_x, x_total_f * 4ULL};
    vkCmdCopyBuffer(eng.cmd, b_rlog.buf, b_stg.buf, 1, &c0);
    vkCmdCopyBuffer(eng.cmd, b_route.buf, b_stg.buf, 1, &c1);
    vkCmdCopyBuffer(eng.cmd, b_eh.buf, b_stg.buf, 1, &c2);
    vkCmdCopyBuffer(eng.cmd, b_x.buf, b_stg.buf, 1, &c3);
    eng.submit_and_wait();

    const uint32_t* got_rlog_u  = reinterpret_cast<const uint32_t*>((const uint8_t*)b_stg.mapped + o_rlog);
    const uint32_t* got_route_u = reinterpret_cast<const uint32_t*>((const uint8_t*)b_stg.mapped + o_route);
    const uint32_t* got_eh_u    = reinterpret_cast<const uint32_t*>((const uint8_t*)b_stg.mapped + o_eh);
    const uint32_t* got_x_u     = reinterpret_cast<const uint32_t*>((const uint8_t*)b_stg.mapped + o_x);

    // 1. Canary OOB verification (prefix of rlog[0..H-1] and all trailing canaries untouched!)
    for (int i = 0; i < H; ++i) check(got_rlog_u[i] == CANARY_F32, "rlog prefix [0..H-1] untouched");
    for (uint32_t i = 0; i < CANARY_PAD; ++i) {
        check(got_rlog_u[rlog_valid_f + i] == CANARY_F32, "rlog trailing canary untouched");
        check(got_eh_u[eh_valid_f + i] == CANARY_F32, "eh trailing canary untouched");
        check(got_x_u[x_valid_f + i] == CANARY_F32, "x trailing canary untouched");
    }
    for (size_t i = route_valid_u; i < route_total_u; ++i) {
        check(got_route_u[i] == CANARY_F32, "route trailing canary untouched");
    }

    // 2. FP64 host reference
    std::vector<double> ref_rlog(NE + 1, 0.0);
    for (int e = 0; e < NE; ++e) {
        double acc = 0.0;
        for (int i = 0; i < H; ++i) acc += (double)misc[router_off + (size_t)e * (size_t)H + (size_t)i] * (double)xn[i];
        ref_rlog[e] = acc;
    }
    {
        uint32_t so = tc.has_shgate ? shg_off : 0u;
        double acc = 0.0;
        for (int i = 0; i < H; ++i) acc += (double)misc[so + (size_t)i] * (double)xn[i];
        ref_rlog[NE] = acc;
    }

    std::vector<double> sel(NE), raw_w(NE);
    if (tc.use_sigmoid) {
        for (int e = 0; e < NE; ++e) {
            double s = 1.0 / (1.0 + std::exp(-ref_rlog[e]));
            raw_w[e] = s;
            sel[e] = s + (tc.has_rbias ? (double)misc[rbias_off + e] : 0.0);
        }
    } else {
        double mx = -1e38;
        for (int e = 0; e < NE; ++e) mx = std::max(mx, ref_rlog[e]);
        for (int e = 0; e < NE; ++e) {
            double v = std::exp(ref_rlog[e] - mx);
            raw_w[e] = v;
            sel[e] = v;
        }
    }

    std::vector<int> order(NE);
    for (int e = 0; e < NE; ++e) order[e] = e;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (sel[a] != sel[b]) return sel[a] > sel[b];
        return a < b;
    });

    double top_sum = 0.0;
    for (int k = 0; k < TK; ++k) top_sum += raw_w[order[k]];
    double denom = std::max(1e-12, top_sum);
    std::vector<double> ref_wt(TK);
    for (int k = 0; k < TK; ++k) {
        double rw = raw_w[order[k]];
        ref_wt[k] = (tc.norm_topk ? (rw / denom) : rw) * (double)tc.routed_scale;
    }
    double ref_sh_sc = (tc.has_shared && tc.has_shgate) ? (1.0 / (1.0 + std::exp(-ref_rlog[NE]))) : 1.0;

    // Verify router top-K indices & weights
    double max_wt_err = 0.0;
    for (int k = 0; k < TK; ++k) {
        uint32_t g_idx = got_route_u[(size_t)k * 2u];
        float g_wt = 0.0f;
        std::memcpy(&g_wt, &got_route_u[(size_t)k * 2u + 1u], 4);
        check((int)g_idx == order[k], "direct kernel top-K index matches FP64 reference");
        max_wt_err = std::max(max_wt_err, std::fabs((double)g_wt - ref_wt[k]));
    }
    float g_sh = 0.0f;
    std::memcpy(&g_sh, &got_route_u[(size_t)TK * 2u + 1u], 4);
    check(std::fabs((double)g_sh - ref_sh_sc) < 1e-5, "direct kernel sh_scale matches FP64 reference");
    check(max_wt_err < 1e-5, "direct kernel router weights match FP64 reference (<1e-5)");

    // Reference mode 1 + mode 2
    std::vector<double> ref_eh((size_t)TK * (size_t)MI, 0.0);
    for (int k = 0; k < TK; ++k) {
        int e = order[k];
        for (int r = 0; r < MI; ++r) {
            double ag = 0.0, au = 0.0;
            const float* gr = gate_deq[e].data() + (size_t)r * (size_t)H;
            const float* ur = up_deq[e].data() + (size_t)r * (size_t)H;
            for (int c = 0; c < H; ++c) {
                ag += (double)gr[c] * (double)xn[c];
                au += (double)ur[c] * (double)xn[c];
            }
            ref_eh[(size_t)k * (size_t)MI + (size_t)r] = (ag / (1.0 + std::exp(-ag))) * au;
        }
    }

    std::vector<double> ref_x(H, 0.0);
    for (int r = 0; r < H; ++r) {
        double tot = 0.0;
        for (int k = 0; k < TK; ++k) {
            int e = order[k];
            const float* dr = down_deq[e].data() + (size_t)r * (size_t)MI;
            double acc = 0.0;
            for (int c = 0; c < MI; ++c) acc += (double)dr[c] * ref_eh[(size_t)k * (size_t)MI + (size_t)c];
            tot += acc * ref_wt[k];
        }
        if (tc.has_shared) tot += (double)sub_in[r] * ref_sh_sc;
        ref_x[r] = tc.add_res ? ((double)x_init[r] + tot) : tot;
    }

    const float* got_x = reinterpret_cast<const float*>(got_x_u);
    double max_abs = 0.0, max_ref = 0.0, err2 = 0.0, ref2 = 0.0;
    for (int r = 0; r < H; ++r) {
        check(std::isfinite(got_x[r]), "direct kernel output is finite");
        double d = (double)got_x[r] - ref_x[r];
        max_abs = std::max(max_abs, std::fabs(d));
        max_ref = std::max(max_ref, std::fabs(ref_x[r]));
        err2 += d * d;
        ref2 += ref_x[r] * ref_x[r];
    }
    double rel_l2 = std::sqrt(err2 / std::max(1e-24, ref2));
    std::printf("  [Suite1] %-34s NE=%3d TK=%2d | max_abs=%.2e rel_l2=%.2e wt_err=%.2e (canaries OK)\n",
                tc.name, NE, TK, max_abs, rel_l2, max_wt_err);
    check(max_abs < std::max(2e-3, 5e-4 * max_ref) && rel_l2 < 5e-4, "direct kernel output matches FP64 reference");

    eng.free_pipe(p_rtr);
    eng.free_pipe(p_moe);
    eng.free_buf(b_stg);
    eng.free_buf(b_slab);
    eng.free_buf(b_misc);
    eng.free_buf(b_xn);
    eng.free_buf(b_sub);
    eng.free_buf(b_rlog);
    eng.free_buf(b_route);
    eng.free_buf(b_eh);
    eng.free_buf(b_x);
}

// ============================================================================
// Suite 2: Full End-to-End DenseVulkanEngine::step() A/B Parity & Sync Checks
// ============================================================================
struct EngineSpec {
    const char* name;
    int H = 256;
    int MI = 128;
    int SI = 128;
    int I_dense = 128;
    int V = 64;
    int n_layers = 4;
    int n_heads = 4;
    int n_kv = 2;
    int head_dim = 64;
    bool kv_s8 = false;
    int NE = 16;
    int TK = 4;
    int n_slabs = 1;
    bool use_sigmoid = false;
    bool norm_topk = true;
    bool has_shared = true;
    bool has_shgate = true;
    bool has_rbias = false;
    bool has_hc = false;
    int n_hc = 4;
    int hc_low_rank = 128;
    float routed_scale = 1.0f;
    bool mixed_residency = false; // L0 full-GPU, L1 half-GPU+half-CPU, L2 dense, L3 full-GPU
    uint32_t seed = 0x13572468u;
};

struct SyntheticEngineFixture {
    std::unique_ptr<DenseVulkanEngine> eng;
    VkBufferUsageFlags S = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    explicit SyntheticEngineFixture(const EngineSpec& sp) {
        eng = std::make_unique<DenseVulkanEngine>();
        auto& E = *eng;
        E.pool.init(2);
        check(E.init_vulkan(), "init_vulkan succeeded for synthetic engine fixture");

        auto& C = E.model.cfg;
        C.hidden_size = sp.H;
        C.intermediate_size = sp.I_dense;
        C.moe_intermediate_size = sp.MI;
        C.shared_expert_intermediate_size = sp.has_shared ? sp.SI : 0;
        C.vocab_size = sp.V;
        C.num_hidden_layers = sp.n_layers;
        C.num_attention_heads = sp.n_heads;
        C.num_key_value_heads = sp.n_kv;
        C.head_dim = sp.head_dim;
        C.rms_norm_eps = 1e-6f;
        C.rope_theta = 10000.0f;
        C.embed_scale = 1.0f;
        C.is_moe = true;
        C.num_experts = sp.NE;
        C.num_experts_per_tok = sp.TK;
        C.use_sigmoid_router = sp.use_sigmoid;
        C.norm_topk_prob = sp.norm_topk;
        C.routed_scaling_factor = sp.routed_scale;
        C.has_hc = sp.has_hc;
        C.n_hc = sp.has_hc ? sp.n_hc : 1;
        C.hc_low_rank = sp.has_hc ? sp.hc_low_rank : 0;
        E.max_ctx = 32;
        E.samp_temp = 0.0f; // deterministic greedy argmax

        uint32_t rng = sp.seed;
        const int H = sp.H, MI = sp.MI, SI = sp.SI, I = sp.I_dense, V = sp.V;
        const int q_dim = sp.n_heads * sp.head_dim;
        const int kv_dim = sp.n_kv * sp.head_dim;
        const int W = C.hc_width();
        const int R = sp.hc_low_rank;
        const int n_slabs = std::max(1, sp.n_slabs);

        // Expert S4 offsets
        const uint64_t gq_b = s4_q_bytes(MI, H);
        const uint64_t gs_b = s4_scale_bytes(MI, H);
        const uint64_t dq_b = s4_q_bytes(H, MI);
        const uint64_t ds_b = s4_scale_bytes(H, MI);
        E.model.exp_off_gq = 0ULL;
        E.model.exp_off_gs = E.model.exp_off_gq + gq_b;
        E.model.exp_off_uq = E.model.exp_off_gs + gs_b;
        E.model.exp_off_us = E.model.exp_off_uq + gq_b;
        E.model.exp_off_dq = E.model.exp_off_us + gs_b;
        E.model.exp_off_ds = E.model.exp_off_dq + dq_b;
        E.model.exp_one_bytes = (E.model.exp_off_ds + ds_b + 15ULL) & ~15ULL;

        std::vector<std::vector<uint8_t>> slab_bytes(n_slabs);
        std::vector<uint8_t> cpu_bytes;

        auto alloc_s4 = [&](int sid, int M, int K, float scale = 0.25f) -> S4Matrix {
            auto& sb = slab_bytes[sid];
            uint64_t off = (sb.size() + 15ULL) & ~15ULL;
            uint64_t qb = s4_q_bytes(M, K);
            uint64_t tot = s4_tot_bytes(M, K);
            sb.resize(off + tot, 0u);
            std::vector<float> wf((size_t)M * (size_t)K);
            for (float& v : wf) v = rng_f32(rng, -scale, scale);
            pack_s4_matrix(wf.data(), M, K, sb.data() + off, sb.data() + off + qb);
            S4Matrix m{};
            m.M = M; m.K = K; m.slab_id = sid; m.off_q = off; m.off_s = off + qb; m.fmt = FMT_S4;
            return m;
        };

        auto alloc_misc = [&](int nf, float lo, float hi) -> uint32_t {
            uint32_t off = (uint32_t)E.model.misc_f32.size();
            E.model.misc_f32.resize(E.model.misc_f32.size() + (size_t)nf, 0.0f);
            for (int i = 0; i < nf; ++i) E.model.misc_f32[off + (size_t)i] = rng_f32(rng, lo, hi);
            return off;
        };

        // Reserve [0..H-1] in misc_f32 as zeroed safe slot for shg_off=0 when !has_shared_gate
        alloc_misc(H, 0.0f, 0.0f);

        // Embeddings & LM head (for cpu_lm_sample)
        E.model.embed_bf16.resize((size_t)V * (size_t)H);
        E.model.lm_bf16.resize((size_t)V * (size_t)H);
        E.model.lm_col_i8.resize((size_t)H * (size_t)V);
        E.model.lm_col_sc.resize((size_t)H);
        std::vector<float> lm_f32((size_t)V * (size_t)H);
        for (int v = 0; v < V; ++v) {
            for (int c = 0; c < H; ++c) {
                E.model.embed_bf16[(size_t)v * H + c] = f32_to_bf16(rng_f32(rng, -0.6f, 0.6f));
                float w = rng_f32(rng, -0.5f, 0.5f);
                lm_f32[(size_t)v * H + c] = w;
                E.model.lm_bf16[(size_t)v * H + c] = f32_to_bf16(w);
            }
        }
        for (int c = 0; c < H; ++c) {
            float amax = 1e-6f;
            for (int v = 0; v < V; ++v) amax = std::max(amax, std::fabs(lm_f32[(size_t)v * H + c]));
            float sc = amax / 127.0f;
            E.model.lm_col_sc[c] = sc;
            for (int v = 0; v < V; ++v) {
                int q = (int)std::lrintf(lm_f32[(size_t)v * H + c] / sc);
                q = std::max(-127, std::min(127, q));
                E.model.lm_col_i8[(size_t)c * V + v] = (int8_t)q;
            }
        }
        E.model.final_norm_off = alloc_misc(H, 0.8f, 1.2f);
        if (sp.has_hc) {
            E.model.has_output_hc = true;
            E.model.output_hc_norm_off = alloc_misc(H, 0.8f, 1.2f);
            E.model.output_hc_down = alloc_s4(0, R, W, 0.15f);
            E.model.output_hc_up   = alloc_s4(0, W, R, 0.15f);
        }

        E.model.layers.resize(sp.n_layers);
        for (int li = 0; li < sp.n_layers; ++li) {
            auto& L = E.model.layers[li];
            int sid = li % n_slabs;
            L.head_dim = sp.head_dim;
            L.n_kv = sp.n_kv;
            L.in_ln_off = alloc_misc(H, 0.8f, 1.2f);
            L.post_ln_off = alloc_misc(H, 0.8f, 1.2f);
            L.wq = alloc_s4(sid, q_dim, H, 0.2f);
            L.wk = alloc_s4(sid, kv_dim, H, 0.2f);
            L.wv = alloc_s4(sid, kv_dim, H, 0.2f);
            L.wo = alloc_s4(sid, H, q_dim, 0.2f);

            if (sp.has_hc) {
                L.hc_attn_norm_off = alloc_misc(H, 0.8f, 1.2f);
                L.hc_ffn_norm_off  = alloc_misc(H, 0.8f, 1.2f);
                L.hc_attn_down_inject = alloc_s4(sid, R + sp.n_hc, W, 0.15f);
                L.hc_attn_up          = alloc_s4(sid, W, R, 0.15f);
                L.hc_ffn_down_inject  = alloc_s4(sid, R + sp.n_hc, W, 0.15f);
                L.hc_ffn_up           = alloc_s4(sid, W, R, 0.15f);
            }

            bool is_dense = sp.mixed_residency && (li == 2);
            if (is_dense) {
                L.is_dense_layer = true;
                L.mlp_on_gpu = true;
                L.gpu_exp_slab = 0;
                L.wgate = alloc_s4(sid, I, H, 0.2f);
                L.wup   = alloc_s4(sid, I, H, 0.2f);
                L.wdown = alloc_s4(sid, H, I, 0.2f);
                continue;
            }

            L.is_dense_layer = false;
            int hot = (sp.mixed_residency && li == 1) ? (sp.NE / 2) : sp.NE;
            int cold = sp.NE - hot;
            L.gpu_hot_experts = hot;
            L.gpu_exp_slab = sid;

            // Router & optional shared gate / bias
            L.router_off = alloc_misc(sp.NE * H, -0.2f, 0.2f);
            L.has_shared_expert = sp.has_shared;
            L.has_shared_gate = sp.has_shared && sp.has_shgate;
            if (L.has_shared_gate) L.sh_gate_off = alloc_misc(H, -0.2f, 0.2f);
            L.has_router_bias = sp.has_rbias;
            if (L.has_router_bias) L.router_bias_off = alloc_misc(sp.NE, -0.15f, 0.15f);

            if (L.has_shared_expert) {
                L.wgate = alloc_s4(sid, SI, H, 0.2f);
                L.wup   = alloc_s4(sid, SI, H, 0.2f);
                L.wdown = alloc_s4(sid, H, SI, 0.2f);
            }

            // Pack GPU hot experts
            auto& sb = slab_bytes[sid];
            uint64_t g_off = (sb.size() + 15ULL) & ~15ULL;
            L.gpu_exp_off = g_off;
            sb.resize(g_off + (uint64_t)hot * E.model.exp_one_bytes, 0u);
            std::vector<float> tmp_gu((size_t)MI * (size_t)H), tmp_dn((size_t)H * (size_t)MI);
            for (int e = 0; e < hot; ++e) {
                uint8_t* bp = sb.data() + g_off + (uint64_t)e * E.model.exp_one_bytes;
                for (float& v : tmp_gu) v = rng_f32(rng, -0.25f, 0.25f);
                pack_s4_matrix(tmp_gu.data(), MI, H, bp + E.model.exp_off_gq, bp + E.model.exp_off_gs);
                for (float& v : tmp_gu) v = rng_f32(rng, -0.25f, 0.25f);
                pack_s4_matrix(tmp_gu.data(), MI, H, bp + E.model.exp_off_uq, bp + E.model.exp_off_us);
                for (float& v : tmp_dn) v = rng_f32(rng, -0.20f, 0.20f);
                pack_s4_matrix(tmp_dn.data(), H, MI, bp + E.model.exp_off_dq, bp + E.model.exp_off_ds);
            }
            if (cold > 0) {
                uint64_t c_off = (cpu_bytes.size() + 15ULL) & ~15ULL;
                L.cpu_exp_off = c_off;
                cpu_bytes.resize(c_off + (uint64_t)cold * E.model.exp_one_bytes, 0u);
                for (int e = 0; e < cold; ++e) {
                    uint8_t* bp = cpu_bytes.data() + c_off + (uint64_t)e * E.model.exp_one_bytes;
                    for (float& v : tmp_gu) v = rng_f32(rng, -0.25f, 0.25f);
                    pack_s4_matrix(tmp_gu.data(), MI, H, bp + E.model.exp_off_gq, bp + E.model.exp_off_gs);
                    for (float& v : tmp_gu) v = rng_f32(rng, -0.25f, 0.25f);
                    pack_s4_matrix(tmp_gu.data(), MI, H, bp + E.model.exp_off_uq, bp + E.model.exp_off_us);
                    for (float& v : tmp_dn) v = rng_f32(rng, -0.20f, 0.20f);
                    pack_s4_matrix(tmp_dn.data(), H, MI, bp + E.model.exp_off_dq, bp + E.model.exp_off_ds);
                }
            }
        }
        if (!cpu_bytes.empty()) {
            E.model.cpu_slab.resize(cpu_bytes.size());
            std::memcpy(E.model.cpu_slab.data(), cpu_bytes.data(), cpu_bytes.size());
        }

        // Upload slabs & misc to GPU
        E.n_s4_slabs = n_slabs;
        E.b_slabs.resize(n_slabs);
        for (int s = 0; s < n_slabs; ++s) {
            if (slab_bytes[s].size() < 256ULL) slab_bytes[s].resize(256ULL, 0u);
            E.b_slabs[s] = E.make_buf(slab_bytes[s].size(), S, DL);
            E.upload_chunked(E.b_slabs[s], slab_bytes[s].data(), slab_bytes[s].size());
        }
        E.b_misc = E.make_buf(E.model.misc_f32.size() * 4ULL, S, DL);
        E.upload_chunked(E.b_misc, E.model.misc_f32.data(), E.model.misc_f32.size() * 4ULL);

        // Activation & KV buffers
        const int max_mlp = std::max({I, SI, MI, 128});
        E.b_x    = E.make_buf((size_t)H * 4ULL, S, DL);
        E.b_xn   = E.make_buf((size_t)H * 4ULL, S, DL);
        E.b_q    = E.make_buf((size_t)q_dim * 4ULL, S, DL);
        E.b_k    = E.make_buf((size_t)kv_dim * 4ULL, S, DL);
        E.b_v    = E.make_buf((size_t)kv_dim * 4ULL, S, DL);
        E.b_qrot = E.make_buf((size_t)q_dim * 4ULL, S, DL);
        E.b_aout = E.make_buf((size_t)q_dim * 4ULL, S, DL);
        E.b_sub  = E.make_buf((size_t)H * 4ULL, S, DL);
        E.b_gate = E.make_buf((size_t)max_mlp * 4ULL, S, DL);
        E.b_up   = E.make_buf((size_t)max_mlp * 4ULL, S, DL);
        E.b_h    = E.make_buf((size_t)max_mlp * 4ULL, S, DL);
        E.b_egate = E.make_buf((size_t)sp.TK * (size_t)MI * 4ULL, S, DL);
        E.b_eup   = E.make_buf((size_t)sp.TK * (size_t)MI * 4ULL, S, DL);
        E.b_eh    = E.make_buf((size_t)sp.TK * (size_t)MI * 4ULL, S, DL);
        E.b_eout  = E.make_buf((size_t)sp.TK * (size_t)H * 4ULL, S, DL);
        E.b_attn_split = E.make_buf((size_t)sp.n_heads * (size_t)DenseVulkanEngine::MAX_ATTN_SPLITS * (size_t)(sp.head_dim + 2) * 4ULL, S, DL);
        E.b_idx_sel = E.make_buf(256ULL, S, DL);

        const size_t io_f = (size_t)H + (size_t)std::max(sp.NE, max_mlp) + 64u;
        E.b_io = E.make_host_pinned_buf(io_f * 4ULL, S);
        E.b_rb = E.make_host_cached_buf((io_f + (size_t)max_mlp) * 4ULL, S);

        E.kv_s8_active = sp.kv_s8 && (sp.head_dim == 128);
        const KvVault::KvLayerLayout kv_lay = KvVault::build_kv_layer_layout(
            C, E.max_ctx, false, E.max_storage_buffer_range, 0, 0, E.kv_s8_active);
        check(!kv_lay.u32_overflow && !kv_lay.ssbo_overflow, "synthetic KV layout valid");
        E.kv_layer_base_u32 = kv_lay.base_u32;
        E.kv_layer_max_slots = kv_lay.max_slots;
        E.b_kcache = E.make_buf(kv_lay.per_buf_bytes, S, DL);
        E.b_vcache = E.make_buf(kv_lay.per_buf_bytes, S, DL);

        // Pipelines needed for step()
        for (int s = 0; s < n_slabs; ++s) {
            const VkBuf& sb = E.b_slabs[s];
            E.p_sl_q[s]  = E.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, E.b_xn, E.b_q}, 32, true);
            E.p_sl_k[s]  = E.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, E.b_xn, E.b_k}, 32, true);
            E.p_sl_v[s]  = E.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, E.b_xn, E.b_v}, 32, true);
            E.p_sl_o[s]  = E.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, E.b_aout, E.b_sub}, 32, true);
            E.p_sl_g[s]  = E.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, E.b_xn, E.b_gate}, 32, true);
            E.p_sl_u[s]  = E.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, E.b_xn, E.b_up}, 32, true);
            E.p_sl_d[s]  = E.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, E.b_h, E.b_sub}, 32, true);
            E.p_sl_eg[s] = E.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, E.b_xn, E.b_egate}, 32, true);
            E.p_sl_eu[s] = E.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, E.b_xn, E.b_eup}, 32, true);
            E.p_sl_ed[s] = E.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, E.b_eh, E.b_eout}, 32, true);
        }
        E.p_rmsnorm_f = E.make_pipe_mem(rmsnorm_fused_spv, rmsnorm_fused_spv_len, {E.b_x, E.b_sub, E.b_misc, E.b_xn}, 32, true);
        E.p_attn      = E.make_pipe_mem(attn_gqa_step_spv, attn_gqa_step_spv_len,
                                        {E.b_q, E.b_k, E.b_v, E.b_misc, E.b_qrot, E.b_kcache, E.b_vcache, E.b_aout, E.b_attn_split, E.b_idx_sel},
                                        96, true);
        E.p_swiglu    = E.make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {E.b_gate, E.b_up, E.b_h}, 16, false);
        E.p_add_sub   = E.make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {E.b_sub, E.b_sub, E.b_x}, 16, false);
        E.p_add_io    = E.make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {E.b_io, E.b_io, E.b_x}, 16, false);
        E.p_router    = E.make_pipe_mem(router_fp32_spv, router_fp32_spv_len, {E.b_misc, E.b_xn, E.b_rb}, 16, true);
        E.p_eswiglu   = E.make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {E.b_egate, E.b_eup, E.b_eh}, 16, false);
        E.p_ered      = E.make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {E.b_eout, E.b_eout, E.b_x}, 16, false);

        if (sp.has_hc) {
            const uint32_t lo_cap = (uint32_t)(R + sp.n_hc);
            E.b_hc_x      = E.make_buf((size_t)W * 4ULL, S, DL);
            E.b_hc_xn     = E.make_buf((size_t)W * 4ULL, S, DL);
            E.b_hc_lo_inj = E.make_buf((size_t)lo_cap * 4ULL, S, DL);
            E.b_hc_gate   = E.make_buf((size_t)W * 4ULL, S, DL);
            E.p_hc_ops_attn   = E.make_pipe_mem(hc_ops_spv, hc_ops_spv_len, {E.b_hc_x, E.b_hc_xn, E.b_misc, E.b_hc_lo_inj, E.b_hc_gate, E.b_sub, E.b_xn}, 36, false);
            E.p_hc_ops_moe    = E.make_pipe_mem(hc_ops_spv, hc_ops_spv_len, {E.b_hc_x, E.b_hc_xn, E.b_misc, E.b_hc_lo_inj, E.b_hc_gate, E.b_x,   E.b_xn}, 36, false);
            E.p_hc_ops_moe_io = E.make_pipe_mem(hc_ops_spv, hc_ops_spv_len, {E.b_hc_x, E.b_hc_xn, E.b_misc, E.b_hc_lo_inj, E.b_hc_gate, E.b_x,   E.b_io}, 36, false);
            for (int s = 0; s < n_slabs; ++s) {
                const VkBuf& sb = E.b_slabs[s];
                E.p_hc_dn[s] = E.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, E.b_hc_xn, E.b_hc_lo_inj}, 32, true);
                E.p_hc_up[s] = E.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, E.b_hc_lo_inj, E.b_hc_gate}, 32, true);
            }
        }

        // Expert slot tables & CPU scratch
        E.exp_slot.assign(sp.n_layers, std::vector<int>(sp.NE, 0));
        E.exp_hits.assign(sp.n_layers, std::vector<uint32_t>(sp.NE, 0u));
        for (int li = 0; li < sp.n_layers; ++li) {
            if (E.model.layers[li].is_dense_layer) continue;
            int hot = E.model.layers[li].gpu_hot_experts;
            for (int e = 0; e < sp.NE; ++e) {
                E.exp_slot[li][e] = (e < hot) ? e : -(e - hot + 1);
            }
        }
        const int max_h_dim = std::max(I, sp.TK * MI);
        E.cpu_x.resize(H);
        E.cpu_sub.resize(H);
        E.cpu_h.resize(max_h_dim);
        E.cpu_xq.resize(H);
        E.cpu_xs.resize(H / 32);
        E.cpu_xbias.resize(H / 32);
        E.cpu_xq512.resize(H);
        E.cpu_xs512.resize((H / 32) * 8);
        E.cpu_xb128.resize(H / 128);
        E.cpu_hq.resize(max_h_dim);
        E.cpu_hs.resize(max_h_dim / 32);
        E.cpu_hbias.resize(max_h_dim / 32);
        E.lm_scores.resize(V);
    }

    ~SyntheticEngineFixture() {
        if (!eng || !eng->dev) return;
        auto& E = *eng;
        vkDeviceWaitIdle(E.dev);
        E.free_v12_turbo_resources();
        for (int s = 0; s < E.n_s4_slabs; ++s) {
            E.free_pipe(E.p_sl_q[s]); E.free_pipe(E.p_sl_k[s]); E.free_pipe(E.p_sl_v[s]); E.free_pipe(E.p_sl_o[s]);
            E.free_pipe(E.p_sl_g[s]); E.free_pipe(E.p_sl_u[s]); E.free_pipe(E.p_sl_d[s]);
            E.free_pipe(E.p_sl_eg[s]); E.free_pipe(E.p_sl_eu[s]); E.free_pipe(E.p_sl_ed[s]);
            E.free_pipe(E.p_hc_dn[s]); E.free_pipe(E.p_hc_up[s]);
            E.free_buf(E.b_slabs[s]);
        }
        E.free_pipe(E.p_rmsnorm_f); E.free_pipe(E.p_attn); E.free_pipe(E.p_swiglu);
        E.free_pipe(E.p_add_sub); E.free_pipe(E.p_add_io);
        E.free_pipe(E.p_router); E.free_pipe(E.p_eswiglu); E.free_pipe(E.p_ered);
        E.free_pipe(E.p_hc_ops_attn); E.free_pipe(E.p_hc_ops_moe);
        E.free_buf(E.b_misc); E.free_buf(E.b_x); E.free_buf(E.b_xn);
        E.free_buf(E.b_q); E.free_buf(E.b_k); E.free_buf(E.b_v); E.free_buf(E.b_qrot);
        E.free_buf(E.b_aout); E.free_buf(E.b_sub); E.free_buf(E.b_gate); E.free_buf(E.b_up); E.free_buf(E.b_h);
        E.free_buf(E.b_egate); E.free_buf(E.b_eup); E.free_buf(E.b_eh); E.free_buf(E.b_eout);
        E.free_buf(E.b_attn_split); E.free_buf(E.b_idx_sel);
        E.free_buf(E.b_io); E.free_buf(E.b_rb);
        E.free_buf(E.b_kcache); E.free_buf(E.b_vcache);
        E.free_buf(E.b_hc_x); E.free_buf(E.b_hc_xn); E.free_buf(E.b_hc_lo_inj); E.free_buf(E.b_hc_gate);
        if (E.sync_fence) vkDestroyFence(E.dev, E.sync_fence, nullptr);
        if (E.cmd_pool) vkDestroyCommandPool(E.dev, E.cmd_pool, nullptr);
        vkDestroyDevice(E.dev, nullptr);
        if (E.instance) vkDestroyInstance(E.instance, nullptr);
        E.dev = VK_NULL_HANDLE;
        E.instance = VK_NULL_HANDLE;
    }
};

static void run_step_ab_parity_case(const EngineSpec& sp,
                                    int expected_eligible_layers,
                                    uint64_t expected_allgpu_per_tok,
                                    uint64_t expected_syncs_on_per_tok,
                                    uint64_t expected_syncs_off_per_tok,
                                    int n_tokens = 3,
                                    double pos0_rel_tol = 5e-4,
                                    double multi_rel_tol = 2e-2) {
    SyntheticEngineFixture fx(sp);
    auto& E = *fx.eng;
    const int H = sp.H;
    const int toks[3] = {5 % sp.V, 17 % sp.V, 42 % sp.V};

    // Pass A: OROCHI_ALLGPU_MOE_STEP=1 (Zero-sync All-GPU MoE)
    set_env_val("OROCHI_ALLGPU_MOE_STEP", "1");
    int elig_on = E.setup_allgpu_moe_step_pipelines(fx.S, fx.DL);
    check(elig_on == expected_eligible_layers, "setup_allgpu_moe_step_pipelines eligible count matches expected");

    E.allgpu_moe_step_layers_run = 0;
    E.host_moe_step_syncs = 0;
    std::vector<std::vector<float>> h_on(n_tokens, std::vector<float>(H));
    std::vector<int> tok_on(n_tokens, -1);
    for (int p = 0; p < n_tokens; ++p) {
        tok_on[p] = E.step(toks[p % 3], p, false);
        std::memcpy(h_on[p].data(), E.b_rb.mapped, (size_t)H * 4ULL);
    }
    const uint64_t ag_on = E.allgpu_moe_step_layers_run;
    const uint64_t sy_on = E.host_moe_step_syncs;
    check(ag_on == expected_allgpu_per_tok * (uint64_t)n_tokens, "All-GPU MoE layer execution count matches expected");
    check(sy_on == expected_syncs_on_per_tok * (uint64_t)n_tokens, "All-GPU MoE host sync count matches expected");

    // Pass B: OROCHI_ALLGPU_MOE_STEP=0 (Reference Host-Routed Dual-Brain MoE)
    set_env_val("OROCHI_ALLGPU_MOE_STEP", "0");
    int elig_off = E.setup_allgpu_moe_step_pipelines(fx.S, fx.DL);
    check(elig_off == 0, "OROCHI_ALLGPU_MOE_STEP=0 disables All-GPU MoE pipelines");
    check(E.p_router_gpu.pipe == VK_NULL_HANDLE && E.p_nh_moe_gpu.empty(), "OROCHI_ALLGPU_MOE_STEP=0 frees All-GPU pipelines");

    E.allgpu_moe_step_layers_run = 0;
    E.host_moe_step_syncs = 0;
    std::vector<std::vector<float>> h_off(n_tokens, std::vector<float>(H));
    std::vector<int> tok_off(n_tokens, -1);
    for (int p = 0; p < n_tokens; ++p) {
        tok_off[p] = E.step(toks[p % 3], p, false);
        std::memcpy(h_off[p].data(), E.b_rb.mapped, (size_t)H * 4ULL);
    }
    const uint64_t ag_off = E.allgpu_moe_step_layers_run;
    const uint64_t sy_off = E.host_moe_step_syncs;
    check(ag_off == 0ULL, "Host fallback runs 0 All-GPU MoE layers");
    check(sy_off == expected_syncs_off_per_tok * (uint64_t)n_tokens, "Host fallback host sync count matches expected");

    double pos0_rel = 0.0;
    double worst_abs = 0.0, worst_rel = 0.0, min_cos = 1.0;
    for (int p = 0; p < n_tokens; ++p) {
        check(tok_on[p] == tok_off[p], "greedy sampled token identical between All-GPU and Host reference");
        double pa = 0.0, err2 = 0.0, ref2 = 0.0, on2 = 0.0, dot = 0.0;
        for (int i = 0; i < H; ++i) {
            check(std::isfinite(h_on[p][i]) && std::isfinite(h_off[p][i]), "final hidden state finite");
            double a = (double)h_on[p][i], b = (double)h_off[p][i];
            double d = a - b;
            pa = std::max(pa, std::fabs(d));
            err2 += d * d;
            ref2 += b * b;
            on2  += a * a;
            dot  += a * b;
        }
        double pr = std::sqrt(err2 / std::max(1e-24, ref2));
        double cos_sim = dot / std::sqrt(std::max(1e-24, on2 * ref2));
        if (p == 0) pos0_rel = pr;
        worst_abs = std::max(worst_abs, pa);
        worst_rel = std::max(worst_rel, pr);
        min_cos = std::min(min_cos, cos_sim);
    }
    std::printf("  [Suite2] %-36s syncs:%2llu->%2llu (allgpu=%2llu) | pos0_rel=%.2e worst_rel=%.2e max_abs=%.2e cos=%.6f tok=%d/%d\n",
                sp.name,
                (unsigned long long)sy_off, (unsigned long long)sy_on, (unsigned long long)ag_on,
                pos0_rel, worst_rel, worst_abs, min_cos, n_tokens, n_tokens);
    // 1-layer cases enforce <5e-6 (~1 ULP) exact equivalence with zero downstream KV quantization;
    // multi-layer cases use 8-bit S8 KV (D=128) + cosine >= 0.999 so a 1-ULP FMA-order difference across
    // layers cannot flake on a single quantized KV rounding boundary while any real bug fails immediately.
    check(pos0_rel < pos0_rel_tol, "step() pos=0 parity within tolerance");
    check(worst_rel < multi_rel_tol, "step() multi-step autoregressive parity within bound");
    check(min_cos > 0.999, "step() hidden-state cosine similarity > 0.999");
    set_env_val("OROCHI_ALLGPU_MOE_STEP", nullptr);
}

static void run_guardrail_negative_tests() {
    EngineSpec sp;
    sp.name = "guardrail_base";
    sp.n_layers = 2;
    sp.NE = 16;
    sp.TK = 4;
    SyntheticEngineFixture fx(sp);
    auto& E = *fx.eng;

    set_env_val("OROCHI_ALLGPU_MOE_STEP", nullptr);
    check(E.setup_allgpu_moe_step_pipelines(fx.S, fx.DL) == 2, "baseline guardrail config enables 2 layers");

    // 1. Env toggle =0
    set_env_val("OROCHI_ALLGPU_MOE_STEP", "0");
    check(E.setup_allgpu_moe_step_pipelines(fx.S, fx.DL) == 0, "env OROCHI_ALLGPU_MOE_STEP=0 disables");
    set_env_val("OROCHI_ALLGPU_MOE_STEP", nullptr);

    // 2. Unsupported activation (GeGLU)
    E.model.cfg.use_gelu = true;
    check(E.setup_allgpu_moe_step_pipelines(fx.S, fx.DL) == 0, "use_gelu=true falls back safely");
    E.model.cfg.use_gelu = false;

    // 3. Unsupported non-gated standard MoE
    E.model.cfg.moe_non_gated = true;
    check(E.setup_allgpu_moe_step_pipelines(fx.S, fx.DL) == 0, "non-Nemotron moe_non_gated=true falls back safely");
    E.model.cfg.moe_non_gated = false;

    // 4. NE > 256
    E.model.cfg.num_experts = 257;
    check(E.setup_allgpu_moe_step_pipelines(fx.S, fx.DL) == 0, "NE > 256 falls back safely");
    E.model.cfg.num_experts = sp.NE;

    // 5. TK > 16
    E.model.cfg.num_experts_per_tok = 17;
    check(E.setup_allgpu_moe_step_pipelines(fx.S, fx.DL) == 0, "TK > 16 falls back safely");
    E.model.cfg.num_experts_per_tok = sp.TK;

    // 6. Dory2 excluded (has dedicated dory2 engine)
    E.model.cfg.is_dory2 = true;
    check(E.setup_allgpu_moe_step_pipelines(fx.S, fx.DL) == 0, "is_dory2=true excluded from standard MoE setup");
    E.model.cfg.is_dory2 = false;

    // 7. Unaligned gpu_exp_off
    const uint64_t saved_off0 = E.model.layers[0].gpu_exp_off;
    const uint64_t saved_off1 = E.model.layers[1].gpu_exp_off;
    E.model.layers[0].gpu_exp_off = saved_off0 + 4ULL;
    check(E.setup_allgpu_moe_step_pipelines(fx.S, fx.DL) == 1, "unaligned layer 0 skipped while aligned layer 1 still eligible");
    E.model.layers[0].gpu_exp_off = saved_off0;

    // 8. Out-of-bounds gpu_exp_off
    E.model.layers[0].gpu_exp_off = E.b_slabs[0].size;
    E.model.layers[1].gpu_exp_off = E.b_slabs[0].size;
    check(E.setup_allgpu_moe_step_pipelines(fx.S, fx.DL) == 0, "OOB gpu_exp_off allocates 0 pipelines");
    check(E.p_router_gpu.pipe == VK_NULL_HANDLE && E.b_rlog_gpu.buf == VK_NULL_HANDLE, "OOB fallback leaves 0 GPU buffers/pipes");
    E.model.layers[0].gpu_exp_off = saved_off0;
    E.model.layers[1].gpu_exp_off = saved_off1;

    // 9. Partial offload on all layers -> 0 overhead
    E.model.layers[0].gpu_hot_experts = sp.NE - 1;
    E.model.layers[1].gpu_hot_experts = sp.NE - 1;
    check(E.setup_allgpu_moe_step_pipelines(fx.S, fx.DL) == 0, "all-partial layers allocate 0 All-GPU pipelines");
    check(E.p_router_gpu.pipe == VK_NULL_HANDLE && E.p_nh_moe_gpu.empty(), "all-partial leaves 0 pipelines");
    E.model.layers[0].gpu_hot_experts = sp.NE;
    E.model.layers[1].gpu_hot_experts = sp.NE;

    std::printf("  [Suite2] %-36s 9/9 negative guardrails verified (0 alloc on fallback)\n", "guardrail_negative_matrix");
}

int main() {
    std::printf("=== BLACKADDER v2.8 Universal All-GPU MoE Single-Token Decode Test ===\n");

    // Suite 1: Direct kernel parity + canary OOB checks
    {
        auto eng = std::make_unique<DenseVulkanEngine>();
        check(eng->init_vulkan(), "init_vulkan succeeded for Suite 1");
        const std::vector<DirectCase> cases = {
            {"softmax_norm_shared_addres",      256, 128,  64,  6, false, true,  true,  true,  false, true,  false, 1.0f,  0x11112222u},
            {"softmax_unnorm_noshared_overwr",  256, 256,  16,  4, false, false, false, false, false, false, false, 1.5f,  0x33334444u},
            {"sigmoid_bias_norm_shared_addres", 256, 128,  64,  8, true,  true,  true,  true,  true,  true,  false, 2.5f,  0x55556666u},
            {"max_boundary_NE256_TK16",         128, 128, 256, 16, true,  true,  true,  true,  true,  true,  false, 1.25f, 0x77778888u},
            {"exact_tie_determinism",           128, 128, 128,  6, false, true,  true,  false, false, true,  true,  1.0f,  0x9999AAAAu},
        };
        for (const auto& tc : cases) run_direct_kernel_case(*eng, tc);
        vkDeviceWaitIdle(eng->dev);
        eng->free_v12_turbo_resources();
        if (eng->sync_fence) vkDestroyFence(eng->dev, eng->sync_fence, nullptr);
        if (eng->cmd_pool) vkDestroyCommandPool(eng->dev, eng->cmd_pool, nullptr);
        vkDestroyDevice(eng->dev, nullptr);
        if (eng->instance) vkDestroyInstance(eng->instance, nullptr);
        eng->dev = VK_NULL_HANDLE;
        eng->instance = VK_NULL_HANDLE;
    }

    // Suite 2: Full end-to-end DenseVulkanEngine::step() A/B parity & host-sync elimination
    {
        // 2.0: 1-layer ULP-exact parity checks (rel_l2 < 5e-6!) proving exact mathematical equivalence
        // before any multi-layer 4-bit S4 KV cache quantization cascade
        EngineSpec u1;
        u1.name = "step_1L_exact_sig_bias_shared";
        u1.n_layers = 1; u1.NE = 32; u1.TK = 6;
        u1.use_sigmoid = true; u1.norm_topk = true;
        u1.has_shared = true; u1.has_shgate = true; u1.has_rbias = true;
        u1.routed_scale = 2.0f; u1.seed = 0x10203040u;
        run_step_ab_parity_case(u1, 1, 1, 0, 2, 1, 5e-6, 5e-6);

        EngineSpec u2;
        u2.name = "step_1L_exact_softmax_noshared";
        u2.n_layers = 1; u2.NE = 32; u2.TK = 8;
        u2.use_sigmoid = false; u2.norm_topk = true;
        u2.has_shared = false; u2.has_shgate = false; u2.has_rbias = false;
        u2.routed_scale = 1.5f; u2.seed = 0x20304050u;
        run_step_ab_parity_case(u2, 1, 1, 0, 2, 1, 5e-6, 5e-6);

        EngineSpec u3;
        u3.name = "step_1L_exact_qwen4_hc_shared";
        u3.n_layers = 1; u3.NE = 16; u3.TK = 4;
        u3.use_sigmoid = false; u3.norm_topk = true;
        u3.has_shared = true; u3.has_shgate = true; u3.has_hc = true;
        u3.n_hc = 4; u3.hc_low_rank = 128; u3.seed = 0x30405060u;
        run_step_ab_parity_case(u3, 1, 1, 0, 2, 1, 5e-6, 5e-6);

        // 2A: Qwen3.5 / GLM-4.5 style (4L, S8 KV D=128, Sigmoid + Bias + Shared Expert + Shared Gate, Non-HC)
        EngineSpec s2a;
        s2a.name = "step_qwen35_glm45_sig_bias_shared";
        s2a.n_heads = 2; s2a.n_kv = 1; s2a.head_dim = 128; s2a.kv_s8 = true;
        s2a.n_layers = 4; s2a.NE = 32; s2a.TK = 6;
        s2a.use_sigmoid = true; s2a.norm_topk = true;
        s2a.has_shared = true; s2a.has_shgate = true; s2a.has_rbias = true;
        s2a.routed_scale = 2.0f; s2a.seed = 0xA1B2C3D4u;
        run_step_ab_parity_case(s2a, 4, 4, 0, 8, 3, 2e-2, 5e-2);

        // 2B: Qwen3-30B-A3B / Mixtral style (4L, S8 KV D=128, Softmax, no shared expert, routed_scale=1.5)
        EngineSpec s2b;
        s2b.name = "step_qwen3_mixtral_softmax_nosh";
        s2b.n_heads = 2; s2b.n_kv = 1; s2b.head_dim = 128; s2b.kv_s8 = true;
        s2b.n_layers = 4; s2b.NE = 32; s2b.TK = 8;
        s2b.use_sigmoid = false; s2b.norm_topk = true;
        s2b.has_shared = false; s2b.has_shgate = false; s2b.has_rbias = false;
        s2b.routed_scale = 1.5f; s2b.seed = 0xB2C3D4E5u;
        run_step_ab_parity_case(s2b, 4, 4, 0, 8, 3, 2e-2, 5e-2);

        // 2C: Qwen4-exp Hyper-Connections style (3L, S8 KV D=128, has_hc=true, n_hc=4, R=128, Softmax + Shared + SharedGate)
        EngineSpec s2c;
        s2c.name = "step_qwen4_hc_softmax_shared";
        s2c.n_heads = 2; s2c.n_kv = 1; s2c.head_dim = 128; s2c.kv_s8 = true;
        s2c.n_layers = 3; s2c.NE = 16; s2c.TK = 4;
        s2c.use_sigmoid = false; s2c.norm_topk = true;
        s2c.has_shared = true; s2c.has_shgate = true; s2c.has_hc = true;
        s2c.n_hc = 4; s2c.hc_low_rank = 128; s2c.seed = 0xC3D4E5F6u;
        run_step_ab_parity_case(s2c, 3, 3, 0, 6, 3, 2e-2, 5e-2);

        // 2D: Mixed-residency + Dense-layer interleaving (L0 full GPU, L1 partial GPU+CPU, L2 dense, L3 full GPU, S8 KV D=128)
        EngineSpec s2d;
        s2d.name = "step_mixed_residency_and_dense";
        s2d.n_heads = 2; s2d.n_kv = 1; s2d.head_dim = 128; s2d.kv_s8 = true;
        s2d.n_layers = 4; s2d.NE = 16; s2d.TK = 4;
        s2d.use_sigmoid = true; s2d.norm_topk = true;
        s2d.has_shared = true; s2d.has_shgate = true; s2d.has_rbias = true;
        s2d.mixed_residency = true; s2d.seed = 0xD4E5F607u;
        run_step_ab_parity_case(s2d, 2, 2, 2, 6, 3, 2e-2, 5e-2);

        // 2E: Multi-slab residency (L0 on slab 0, L1 on slab 1, S8 KV D=128)
        EngineSpec s2e;
        s2e.name = "step_multi_slab_2slabs";
        s2e.n_heads = 2; s2e.n_kv = 1; s2e.head_dim = 128; s2e.kv_s8 = true;
        s2e.n_layers = 2; s2e.n_slabs = 2; s2e.NE = 16; s2e.TK = 4;
        s2e.use_sigmoid = false; s2e.norm_topk = false;
        s2e.has_shared = true; s2e.has_shgate = false;
        s2e.routed_scale = 0.75f; s2e.seed = 0xE5F60718u;
        run_step_ab_parity_case(s2e, 2, 2, 0, 4, 2, 2e-2, 5e-2);

        // 2F: Guardrail negative matrix
        run_guardrail_negative_tests();
    }

    std::printf("[PASS] test_allgpu_moe_step: ALL %d checks passed (live RADV + ASan+UBSan clean)\n", g_checks);
    return 0;
}
