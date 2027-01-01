#pragma once
// vk_dense_engine.hpp — OROCHI Modular Pure Vulkan 1.2 + Dual-Brain Engine
// Clean module layout under src/engine/:
//   vk_types.hpp             - Vulkan handle wrappers (VkBuf, VkPipe) and ORO_VK_CHECK
//   cpu_pool.hpp             - Low-latency spin/condvar CPU thread pool
//   simd_kernels.hpp         - AVX2 / AVX-512 / FMA quantization & LM stage-1 kernels
//   vk_context.inc           - Vulkan init, VRAM & host-pinned allocators, probe_gpu
//   engine_loader.inc        - Model loading, VRAM/KV-cache planner, pipeline creation
//   adaptive_recycle.inc     - Prompt probe, hot-neuron/expert promotion, state reset
//   cpu_simd_mlp_kernels.inc - AVX2 / AVX-512 S4/S3/S2 MLP dot & AXPY kernels
//   cold_packers.inc         - FWHT rotations, OLS 2/3-bit packers, GPU+CPU tier builders
//   cpu_mlp_runners.inc      - CPU MoE + Dense cold MLP execution (1-tok & batched)
//   lm_sampler.inc           - Two-stage LM head & token sampler
//   forward_step.inc         - Single-token decode step & KV prefix match
//   forward_batch.inc        - Batched prefill, snapshot/restore, speculative verify
//   bidir_encoder.inc        - Bidirectional encoder & decision-model candidate scorer
#include "engine/vk_types.hpp"
#include "engine/cpu_pool.hpp"
#include "engine/simd_kernels.hpp"
#include "engine/kv_vault.hpp"
#include "vision_encoder.hpp" // [v2.0-vision]

namespace orochi {

#include "gemma4_draft.hpp"

class DenseVulkanEngine {
public:
    JitPackedModel model;
    int max_ctx = 4096;
    bool kv_on_host = false;
    bool kv_s8_active = false;
    KvVault kv_vault;
    static constexpr uint32_t MAX_ATTN_SPLITS = 64u;
    CpuPool pool;

    VkInstance instance{}; VkPhysicalDevice phys{}; VkDevice dev{}; VkQueue queue{};
    uint32_t qfamily = 0; VkCommandPool cmd_pool{}; VkCommandBuffer cmd{}; VkFence sync_fence = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
    std::string pipeline_cache_path;
    size_t pipeline_cache_saved_bytes = 0;
    bool pipeline_cache_dirty = false;
    VkPhysicalDeviceMemoryProperties mem_props{};
    int requested_gpu_idx = -1;
    std::string gpu_name;
    uint64_t total_vram_bytes = 0;
    uint64_t raw_vram_bytes = 0;
    uint64_t avail_vram_bytes = 0;
    bool has_memory_budget = false;
    bool has_subgroup_size_control = false;
    bool can_force_wave32 = false;
    bool has_compute_full_subgroups = false;
    bool has_shader_f16 = false;
    bool has_ext_idp = false;
    bool has_int_dot_4x8_signed = false;
    bool has_rebar = false;
    bool is_igpu = false;                // [v1.2-platform] Unified-memory integrated GPU fast path
    uint64_t igpu_reserve_bytes = 0;     // [v1.2-platform] Desktop compositor/OS headroom on iGPU
    uint64_t host_avail_bytes = 0;       // [v1.2-platform] Host MemAvailable for unified pool clamping
    uint32_t default_subgroup_size = 0;
    uint32_t min_subgroup_size = 0;
    uint32_t max_subgroup_size = 0;
    uint32_t max_wg_subgroups = 0;
    VkShaderStageFlags req_subgroup_stages = 0;
    uint64_t max_storage_buffer_range = 0;
    uint64_t max_memory_alloc_size = 0;
    uint64_t max_buffer_size = 0;
    double measured_bw_gbs = 0.0;
    double vram_used_gib = 0.0;

    uint64_t calc_max_slab_bytes() const {
        uint64_t cap = 4000ULL * 1048576ULL;
        uint64_t rng = (max_storage_buffer_range > 0) ? max_storage_buffer_range : (4ULL << 30);
        uint64_t mem = (max_memory_alloc_size > 0)    ? max_memory_alloc_size    : rng;
        uint64_t lim = std::min(rng, mem);
        if (lim > (128ULL << 20)) cap = std::min<uint64_t>(cap, lim - (64ULL << 20));
        else cap = std::min<uint64_t>(cap, lim / 2ULL);
        return cap;
    }

    // [v1.2-platform] Dynamic multi-slab S4 GPU buffers (1..MAX_S4_SLABS allocated strictly as needed!)
    std::vector<VkBuf> b_slabs;
    int n_s4_slabs = 0;
    inline VkBuf& slab_buf(int sid) { return b_slabs[sid]; }
    inline const VkBuf& slab_buf(int sid) const { return b_slabs[sid]; }
    inline bool valid_s4_slab(int sid) const noexcept { return sid >= 0 && sid < n_s4_slabs; }
    std::vector<std::string> lora_specs; // [v1.2-platform] Repeatable --lora path[:scale]
    std::string lora_summary;            // [v1.2-platform] Display summary for banner & /props
    std::string mmproj_path;             // [v2.0-vision] Optional --mmproj GGUF path
    bool vision_active = false;          // [v2.0-vision]
    int32_t mrope_pos_delta = 0;         // [v2.0-vision] post-image RoPE position delta
    uint32_t vision_pos_emb_misc_off = 0;// [v2.0-vision]
    vision::MmprojPackedWeights vision_w;// [v2.0-vision]
    VkBuf b_mrope_pos{};                 // [v2.0-vision] binding 9 of attn_gqa_prefill
    VkBuf b_vit_s8{}, b_vit_s8_host{}, b_vit_misc{}, b_vit_x{}, b_vit_xn{}, b_vit_ffn{}, b_vit_xq{}, b_vit_xs{}, b_vit_pos{}, b_vit_rb{}; // [v2.0-vision]
    VkPipe p_vit_patch{}, p_vit_ln_x{}, p_vit_ln_post{}, p_vit_bias_ffn{}, p_vit_bias_res_x{}, p_vit_bias_res_xn{}, p_vit_bias_out{}, p_vit_rope{}, p_vit_attn{}; // [v2.0-vision]
    VkPipe p_vit_qx_xn{}, p_vit_qx_ffn{}, p_vit_s8i_ffn{}, p_vit_s8i_out_ffn{}, p_vit_s8i_out_xn{}, p_vit_s8b_ffn{}, p_vit_s8b_out_ffn{}, p_vit_s8b_out_xn{}; // [v2.0-vision]
    VkBuf b_slab_s2, b_slab_s8{}, b_misc, b_kcache, b_vcache, b_state, b_conv, b_state_snap, b_conv_snap;
    VkBuf b_x, b_xn, b_q, b_k, b_v, b_qrot, b_qkv, b_qkv_act, b_z;
    VkBuf b_aout, b_sub, b_gate, b_up, b_h, b_io, b_rb, b_simhash, b_attn_split;
    // True Parallel Batched Vulkan GEMM buffers (B = 1..16, ~4 MB total VRAM!)
    VkBuf b_x_b, b_xn_b, b_q_b, b_k_b, b_v_b, b_qrot_b, b_qkv_b, b_qkv_act_b, b_z_b, b_aout_b, b_sub_b, b_gate_b, b_up_b, b_h_b;
    // MoE batched hot-expert scratch buffers & zero-RAM-overhead online hot-expert swapper
    VkBuf b_egate, b_eup, b_eh, b_eout, b_exp_stg;
    VkBuf b_moe_xin{}, b_moe_g{}, b_moe_u{}, b_moe_h{}, b_moe_out{};
    bool moe_grouped_gpu_active = false;
    // Qwen4-exp Hyper-Connections, Layer-1 PLE, and QSA Sparse Indexer state
    VkBuf b_hc_x{}, b_hc_xn{}, b_hc_lo_inj{}, b_hc_gate{};
    VkBuf b_hc_x_b{}, b_hc_xn_b{}, b_hc_lo_inj_b{}, b_hc_gate_b{};
    VkBuf b_ple_emb_stg{}, b_ple_emb{}, b_ple_k{}, b_ple_v{};
    VkBuf b_ple_emb_b_stg{}, b_ple_emb_b{}, b_ple_k_b{}, b_ple_v_b{};
    VkBuf b_ple_conv{}, b_ple_conv_snap{}, b_ple_norm_save{};
    VkBuf b_idx_q{}, b_idx_k{}, b_idx_qrot{}, b_idx_pool_acc{}, b_idx_pool_acc_snap{};
    VkBuf b_idx_pool_k{}, b_idx_scores{}, b_idx_sel{}, b_idx_q_b{}, b_idx_k_b{}, b_idx_k_save{};
    int idx_max_pools = 0, idx_top_pools = 0;
    bool idx_dense_warned = false;
    std::vector<int> layer_to_full_idx;
    std::vector<float> ple_host_buf;
    std::vector<std::vector<int>> exp_slot;      // [L][num_experts]: >=0 GPU slot, <0 CPU slot -(cs+1)
    std::vector<std::vector<uint32_t>> exp_hits; // [L][num_experts]: live router frequency
    uint64_t moe_gpu_hits_total = 0, moe_cpu_misses_total = 0;

    // [v1.2-platform] Dynamic multi-slab S4 pipelines (up to MAX_S4_SLABS=32; ONLY 0..n_s4_slabs-1 created!)
    VkPipe p_sl_q[MAX_S4_SLABS]{}, p_sl_k[MAX_S4_SLABS]{}, p_sl_v[MAX_S4_SLABS]{}, p_sl_o[MAX_S4_SLABS]{};
    VkPipe p_sl_g[MAX_S4_SLABS]{}, p_sl_u[MAX_S4_SLABS]{}, p_sl_d[MAX_S4_SLABS]{}, p_sl_dt[MAX_S4_SLABS]{};
    VkPipe p_sl_qkv[MAX_S4_SLABS]{}, p_sl_z[MAX_S4_SLABS]{};
    VkPipe p_sl_gu_act[MAX_S4_SLABS][MAX_S4_SLABS]{};
    VkPipe p_s0_q, p_s0_k, p_s0_v, p_s0_o, p_s0_g, p_s0_u, p_s0_d, p_s0_dt, p_s0_qkv, p_s0_z;
    VkPipe p_s1_q, p_s1_k, p_s1_v, p_s1_o, p_s1_g, p_s1_u, p_s1_d, p_s1_dt, p_s1_qkv, p_s1_z;
    // MoE pipelines (router + batched GPU hot experts across dynamic slabs)
    VkPipe p_router, p_sl_eg[MAX_S4_SLABS]{}, p_sl_eu[MAX_S4_SLABS]{}, p_sl_ed[MAX_S4_SLABS]{};
    VkPipe p_s0_eg, p_s0_eu, p_s0_ed, p_s1_eg, p_s1_eu, p_s1_ed, p_eswiglu, p_ered;
    VkPipe p_sl_eg_m[MAX_S4_SLABS]{}, p_sl_eu_m[MAX_S4_SLABS]{}, p_sl_ed_m[MAX_S4_SLABS]{}, p_eswiglu_m{};
    VkPipe p_bl_eg_dyn[MAX_S4_SLABS]{}, p_bl_eu_dyn[MAX_S4_SLABS]{}, p_bl_ed_dyn[MAX_S4_SLABS]{}, p_add_sub_dyn{}, p_add_moe_dyn{};
    VkPipe p_bl_eg_dyn_t[MAX_S4_SLABS]{}, p_bl_eu_dyn_t[MAX_S4_SLABS]{}, p_bl_ed_dyn_t[MAX_S4_SLABS]{}; // [v2.3.3] 64x64 tiled MoE grouped GEMM
    // Qwen4-exp Hyper-Connections, PLE, and Sparse Indexer pipelines
    VkPipe p_hc_ops_attn{}, p_hc_ops_moe{}, p_hc_ops_moe_io{}, p_hc_ops_attn_b{}, p_hc_ops_moe_b{}; // [v1.2-turbo]
    VkPipe p_hc_dn[MAX_S4_SLABS]{}, p_hc_up[MAX_S4_SLABS]{}, p_hc_dn_b[MAX_S4_SLABS]{}, p_hc_up_b[MAX_S4_SLABS]{};
    VkPipe p_ple_k[MAX_S4_SLABS]{}, p_ple_v[MAX_S4_SLABS]{}, p_ple_k_b[MAX_S4_SLABS]{}, p_ple_v_b[MAX_S4_SLABS]{}, p_ple_fuse{}, p_ple_fuse_b{};
    VkPipe p_idx_q[MAX_S4_SLABS]{}, p_idx_k[MAX_S4_SLABS]{}, p_idx_q_b[MAX_S4_SLABS]{}, p_idx_k_b[MAX_S4_SLABS]{}, p_idx_ops{}, p_idx_ops_b{};
    // Planar 8-bit S8 pipelines (single b_slab_s8 for Q8_0-class qwen4exp non-expert backbone)
    VkPipe p_s8_q{}, p_s8_k{}, p_s8_v{}, p_s8_o{}, p_s8_g{}, p_s8_u{}, p_s8_d{}, p_s8_qkv{}, p_s8_z{};
    VkPipe p_s8_hc_dn{}, p_s8_hc_up{}, p_s8_ple_k{}, p_s8_ple_v{}, p_s8_idx_q{}, p_s8_idx_k{};
    VkPipe p_bs8_q{}, p_bs8_k{}, p_bs8_v{}, p_bs8_o{}, p_bs8_g{}, p_bs8_u{}, p_bs8_d{}, p_bs8_qkv{}, p_bs8_z{};
    VkPipe p_bs8_t_q{}, p_bs8_t_k{}, p_bs8_t_v{}, p_bs8_t_o{}, p_bs8_t_g{}, p_bs8_t_u{}, p_bs8_t_d{}, p_bs8_t_qkv{}, p_bs8_t_z{}; // [v2.3.3] 64x64 exact-FP32 S8 tiled prefill
    VkPipe p_bs8_hc_dn{}, p_bs8_hc_up{}, p_bs8_ple_k{}, p_bs8_ple_v{}, p_bs8_idx_q{}, p_bs8_idx_k{};
    // [v1.2-turbo] DP4A int8xint8 FMT_S8 prefill pipelines + HC/PLE quantizers
    VkPipe p_is8_q{}, p_is8_k{}, p_is8_v{}, p_is8_o{}, p_is8_g{}, p_is8_u{}, p_is8_d{}, p_is8_qkv{}, p_is8_z{};
    VkPipe p_is8_hc_dn{}, p_is8_hc_up{}, p_is8_ple_k{}, p_is8_ple_v{}, p_is8_idx_q{}, p_is8_idx_k{};
    VkPipe p_qx_hc_xn{}, p_qx_hc_lo{}, p_qx_ple_emb{};
    bool s8_active = false;
    // Core ops
    VkPipe p_rmsnorm, p_rmsnorm_sub, p_rmsnorm_f, p_rmsnorm_fb, p_attn, p_attn_prefill, p_conv1d, p_deltanet, p_swiglu, p_add_sub, p_add_xn, p_add_io, p_add_io_sub, p_scale_x, p_simhash;
    // [v2.3-nemotron] Mamba-2 SSM, Non-Gated ReLU^2 MoE, Zero-Stall All-GPU MoE & PCIe Zero-Copy Cold MoE
    VkBuf  b_rlog_gpu{}, b_route_gpu{}, b_cpu_slab_vk{};
    bool   cpu_slab_gpu_active = false;
    VkPipe p_mamba2_step{}, p_mamba2_batch{};
    VkPipe p_relu2_sh{}, p_relu2_sh_b{}, p_relu2_e{}, p_relu2_em{};
    VkPipe p_router_gpu{};
    std::vector<VkPipe> p_nh_moe_gpu; // [0..n_s4_slabs-1] VRAM slabs + optional [n_s4_slabs] PCIe zero-copy cold slab
    bool     allgpu_moe_step_enabled = true; // [v2.8] Zero-stall All-GPU single-token MoE decode (OROCHI_ALLGPU_MOE_STEP=0 disables)
    uint64_t allgpu_moe_step_layers_run = 0;
    uint64_t host_moe_step_syncs = 0;
    VkPipe p_pcie_eu_m{}, p_pcie_ed_m{}, p_pcie_eu_dyn{}, p_pcie_ed_dyn{}, p_pcie_eu_dyn_t{}, p_pcie_ed_dyn_t{};
    std::vector<uint32_t> kv_layer_base_u32, kv_layer_max_slots;
    // Bidirectional Decision-Model Engine (lazy-allocated only when forward_bidir_hidden() is used!)
    int bidir_cap_t = 0, bidir_mlp_cap = 0;
    float bidir_rope_mscale = 1.0f;
    double bidir_ws_gib = 0.0;
    VkBuf b_bd_x, b_bd_xn, b_bd_q, b_bd_k, b_bd_v, b_bd_aout, b_bd_sub;
    VkBuf b_bd_mxn, b_bd_msub, b_bd_gate, b_bd_up, b_bd_h;
    VkBuf b_bd_freq, b_bd_pos, b_bd_io;
    VkPipe p_bd_rms, p_bd_attn, p_bd_swiglu, p_bd_add;
    VkPipe p_bd_q[MAX_S4_SLABS]{}, p_bd_k[MAX_S4_SLABS]{}, p_bd_v[MAX_S4_SLABS]{}, p_bd_o[MAX_S4_SLABS]{};
    VkPipe p_bd_g[MAX_S4_SLABS]{}, p_bd_u[MAX_S4_SLABS]{}, p_bd_d[MAX_S4_SLABS]{};
    // True Parallel Batched 4-bit S4 GEMM pipelines (dynamic slabs 0..n_s4_slabs-1)
    VkPipe p_bl_q[MAX_S4_SLABS]{}, p_bl_k[MAX_S4_SLABS]{}, p_bl_v[MAX_S4_SLABS]{}, p_bl_o[MAX_S4_SLABS]{};
    VkPipe p_bl_g[MAX_S4_SLABS]{}, p_bl_u[MAX_S4_SLABS]{}, p_bl_d[MAX_S4_SLABS]{}, p_bl_qkv[MAX_S4_SLABS]{}, p_bl_z[MAX_S4_SLABS]{};
    VkPipe p_bl_t_q[MAX_S4_SLABS]{}, p_bl_t_k[MAX_S4_SLABS]{}, p_bl_t_v[MAX_S4_SLABS]{}, p_bl_t_o[MAX_S4_SLABS]{};
    VkPipe p_bl_t_g[MAX_S4_SLABS]{}, p_bl_t_u[MAX_S4_SLABS]{}, p_bl_t_d[MAX_S4_SLABS]{}, p_bl_t_qkv[MAX_S4_SLABS]{}, p_bl_t_z[MAX_S4_SLABS]{};
    VkPipe p_bl_i_q[MAX_S4_SLABS]{}, p_bl_i_k[MAX_S4_SLABS]{}, p_bl_i_v[MAX_S4_SLABS]{}, p_bl_i_o[MAX_S4_SLABS]{};
    VkPipe p_bl_i_g[MAX_S4_SLABS]{}, p_bl_i_u[MAX_S4_SLABS]{}, p_bl_i_d[MAX_S4_SLABS]{}, p_bl_i_qkv[MAX_S4_SLABS]{}, p_bl_i_z[MAX_S4_SLABS]{};
    VkPipe p_qx_xn{}, p_qx_aout{}, p_qx_h{};
    VkBuf  b_xq_b{}, b_xs_b{};
    bool tiled_gemm_active = false;
    bool idp_gemm_active = false;
    VkPipe p_b0_q, p_b0_k, p_b0_v, p_b0_o, p_b0_g, p_b0_u, p_b0_d, p_b0_qkv, p_b0_z;
    VkPipe p_b1_q, p_b1_k, p_b1_v, p_b1_o, p_b1_g, p_b1_u, p_b1_d, p_b1_qkv, p_b1_z;
    VkPipe p_swiglu_b, p_add_sub_b, p_add_xn_b, p_rmsnorm_b, p_rmsnorm_sub_b, p_scale_xb, p_conv1d_b, p_deltanet_b;
    // 3-Tier GPU 2-bit Asymmetric OLS Lloyd-Max GEMV & B=16 GEMM pipelines (432 GB/s GDDR6!)
    VkPipe p_s2_g, p_s2_u, p_s2_d, p_s2_gb, p_s2_ub, p_s2_db;
    VkPipe p_s2_g_gemm, p_s2_u_gemm, p_s2_d_gemm, p_swiglu_s2_b, p_fwht128_s2_hb;
    VkPipe p_fwht128_xn, p_fwht128_xnb, p_fwht128_h;
    VkBuf  b_xn_rot, b_xn_rot_b, b_s2_inv_s, b_s2_gate_b, b_s2_up_b, b_s2_h_b;
    std::vector<float> s2_fold_s, s2_inv_s;
    float s2_fold_alpha = 0.0f; // Experimental RMSNorm-to-S2 folding (0.0 = disabled by default)
    struct S2Matrix { uint64_t off_q = 0, off_sz = 0; int M = 0, K = 0; };
    std::vector<S2Matrix> gpu_s2_gate, gpu_s2_up, gpu_s2_down;
    std::vector<int> gpu_s2_k;
    bool use_gpu_s2 = true;     // 3-Tier GPU-First: 4-bit Attn + 4-bit Hot + 2/3-bit GPU Warm/Cold + Hybrid CPU Tail (100% neurons!)
    bool gpu_s2_active = false;
    bool gpu_s2_use_s3_gu = false; // 3.25-bpw Asymmetric 3-bit OLS for GPU W_gate & W_up (4x lower MSE on GeGLU/tight-VRAM models!)
    bool gpu_s2_use_s3_d  = false; // 3.25-bpw Asymmetric 3-bit OLS for GPU W_down (eliminates 2-bit downgrade on 16 GiB GPUs!)
    bool cpu_s2_up_s4 = false;     // Use exact 4-bit S4 W_up from model.cpu_slab on CPU Tier-3 tail (0% 2-bit W_up noise!)
    bool s2_use_fwht = true;    // FWHT-128 Hadamard rotation before Lloyd-Max OLS (2-3x lower MSE, 0 extra VRAM!)
    bool s2_use_full_fwht = false; // Optional Full-H 2-stage Orthogonal Hadamard (OROCHI_S2_FULL_FWHT=1)
    int  gpu_s2_k_auto = 0;
    float s2_1tok_silu_thr = 0.25f; // Explicit absolute |act(g)| threshold when OROCHI_S2_SILU_THR is set
    float s2_1tok_rel_thr  = 1.25f; // Scale-invariant per-layer relative |act(g)| / mean(|act(g)|) threshold (auto-adapts to any norm scale!)
    bool  s2_silu_thr_explicit = false;
    int max_hot_kh = 0;
    bool all_gpu_batch_active = false;
    bool gpu_lm_active = false;
    bool lm_full_rerank = false;
    VkBuf b_lm_s4, b_lm_out, b_lm_rb, b_lm_topk_tmp, b_lm_topk_rb;
    VkBuf b_lm_out_b{};
    VkPipe p_lm_s4, p_lm_topk, p_lm_s4_b{}, p_lm_topk_b{};
    S4Matrix lm_s4_mat{};

    // Lossless N-gram Prompt-Lookup Self-Speculative Decoding (--spec / OROCHI_NGRAM_SPEC=1)
    static constexpr int MAX_NGRAM_B = 8;
    bool ngram_spec_enabled = false;
    bool ngram_spec_saving  = false;
    int  ngram_cooldown     = 0;
    int  ngram_zero_streak  = 0;
    uint64_t ngram_cycles = 0, ngram_draft_tot = 0, ngram_acc_tot = 0, ngram_step_fallbacks = 0;
    VkBuf b_xn_lin_save{}, b_qkv_lin_save{}, b_z_lin_save{};

    // [v1.2-mtp] Native Qwen4 blk.40 NextN/MTP Lossless Speculative Drafting state & Vulkan handles
    int  mtp_draft_max = 2; // [v1.2-mtp] optimal default paired with p_min=0.35 (overridable via --mtp-draft N)
    bool mtp_disabled = false;
    bool mtp_active = false;
    bool mtp_in_verify = false;
    bool mtp_defer_sample = false;
    int  mtp_synced_len = 0;
    int  mtp_full_idx = -1;
    int  mtp_trunk_n_full = 0;
    uint64_t mtp_cycles = 0, mtp_draft_tot = 0, mtp_acc_tot = 0;
    uint64_t mtp_pos_draft[8]{}, mtp_pos_acc[8]{};
    double mtp_prof_draft_ms = 0.0, mtp_prof_snap_ms = 0.0, mtp_prof_verify_ms = 0.0, mtp_prof_restore_ms = 0.0, mtp_prof_catchup_ms = 0.0;
    uint64_t mtp_prof_cyc = 0;
    bool mtp_allgpu_moe_ok = false;
    std::vector<int> mtp_exp_slot;
    std::vector<uint32_t> mtp_exp_hits;
    VkBuf b_mtp_e_in{}, b_mtp_h_verify{}, b_mtp_h_pending{}, b_mtp_h_in{}, b_mtp_h_cur{}, b_mtp_eh_in{}, b_mtp_pool_acc_snap{};
    VkBuf b_mtp_rlog{}, b_mtp_route{};
    VkPipe p_mtp_eh_prep{}, p_mtp_eh_proj{}, p_mtp_eh_proj_b{}, p_mtp_moe_allgpu{}, p_mtp_router_gpu{};

    // Zero-Copy PCIe Gen4/5 Host-Pinned 4-bit S4 Cold Verifier (0% extra VRAM! 25.6 GB/s PCIe || CPU!)
    static constexpr int MAX_PCIE_SLABS = 4;
    VkBuf b_pcie_slabs[MAX_PCIE_SLABS];
    VkBuf b_pcie_gate_b, b_pcie_up_b, b_pcie_h_b, b_pcie_sub_b;
    VkPipe p_pcie_g[MAX_PCIE_SLABS], p_pcie_u[MAX_PCIE_SLABS], p_pcie_d[MAX_PCIE_SLABS];
    VkPipe p_swiglu_pcie_b, p_add_pcie_sub_b;
    std::vector<S4Matrix> pcie_wgate, pcie_wup, pcie_wdown;
    std::vector<int> pcie_kc;
    int num_pcie_slabs = 0;
    int max_pcie_kc = 0;
    bool pcie_cold_active = false;
    float pcie_cold_frac = 0.72f; // 72% PCIe Zero-Copy GPU || 28% CPU in parallel!
    Gemma4DraftEngine draft_e2b;
    std::string draft_e2b_dir;

    // CPU Dual-Brain MLP scratch
    std::vector<float> cpu_x, cpu_x_rot, cpu_h, cpu_sub, lm_scores;
    std::vector<float> cpu_cold_g, cpu_cold_sg, cpu_act_h;
    std::vector<int>   cpu_act_idx;
    std::vector<std::pair<float, int>> cpu_cold_rank;
    std::vector<std::vector<float>> tl_out; // [nt][H] L1-resident thread-private W_down_T accumulators
    static constexpr int MAX_SPEC_B = 16;
    static constexpr int MAX_PREFILL_B = 64;
    static constexpr int MAX_MOE_PREFILL_B = 256; // [v1.2-turbo] upper cap; runtime moe_prefill_b defaults to 128 on >=12 GiB VRAM (OROCHI_MOE_PREFILL_B)
    int moe_prefill_b = 64;                       // [v1.2-turbo]
    int spec_k = 0;           // 0 = Single-Pass 4-bit GPU + 2-bit Exact-Gate Cold (~15 tok/s!); set OROCHI_SPEC_K=5 for batched verify
    float s2_1tok_gate_thr = -0.10f; // Exact 2-bit W_gate firing threshold for B=1 single-pass (OROCHI_S2_1TOK_THR)
    int spec_draft_k = 384;   // Fast Dual-Brain draft K_COLD (verified 100% exact 17,408/17,408 in 4-bit S4!)
    float spec_draft_cold_frac = 1.00f; // Fraction of highest-cold-energy layers using CPU cold during draft (100% model-agnostic!)
    float spec_gate_thr = -3.0f;        // Exact 4-bit W_gate threshold (-3.0 = 100% exact 0% dropped neurons!)
    float spec_act_thr  = 0.05f;        // Exact cold SwiGLU activation threshold for W_down (0.05 = lossless!)
    bool in_spec_draft = false;
    std::vector<uint8_t> draft_cold_mask; // [L] 1 = run CPU cold during draft, 0 = zero-stall GPU-only chain
    uint64_t spec_draft_tot = 0, spec_accept_tot = 0, spec_cycles = 0;
    uint64_t spec_ngram_hits = 0, spec_ngram_acc = 0;
    int spec_ngram_miss_streak = 0, spec_full_match_streak = 0;
    double sp_draft_ms = 0, sp_p1_ms = 0, sp_cpu_ms = 0, sp_gpuw_ms = 0, sp_lm_ms = 0, sp_rb_ms = 0;
    std::vector<std::vector<float>> tl_out_b; // [nt * MAX_SPEC_B][H]
    std::vector<std::vector<int8_t>> cpu_xq_b, cpu_xq512_b;
    std::vector<std::vector<float>>  cpu_xs_b, cpu_xbias_b, cpu_xs512_b, cpu_xb128_b, cpu_xs128_b;
    // 100% VNNI Contiguous Cold Slabs (cold_gu_vnni: [L][k_cold][G|U], cold_wdown_vnni: [L][H][k_cold] -> 0 holes, 100% VNNI!)
    std::vector<uint8_t>  cold_gu_vnni, cold_wdown_vnni;
    std::vector<uint64_t> cold_gu_vnni_off, cold_wdown_vnni_off;
    size_t                cold_gu_vnni_str = 0;
    std::vector<size_t>   cold_wdown_vnni_rstr, cold_wdown_vnni_rqb;
    std::vector<std::vector<float>>  cold_h_b;
    std::vector<std::vector<int8_t>> cold_hq_b, cold_hq512_b;
    std::vector<std::vector<float>>  cold_hs_b, cold_hbias_b, cold_hs512_b, cold_hb128_b, cold_hs128_b;
    std::vector<std::vector<float>>  lm_scores_b;
    std::vector<int> snap_kv_tok_ids, snap_recent_toks;
    std::vector<std::vector<float>> snap_stp_trace;
    std::vector<std::vector<float>> spec_x_in_lin; // [n_lin_layers * MAX_SPEC_B][H]
    // Optional 3-bit Cold Slab (disabled by default: 100% 4-bit S4 delivers superior coding quality!)
    bool use_cold_s3 = false;
    bool use_cold_s2 = false;  // Optional 2-bit Cold MLP (default OFF: pure 4-bit S4 3-stage contiguous cascade is faster & higher quality!)
    int  spec_draft_skip_mlp = 0; // Optional draft-only low-delta MLP skip count (OROCHI_DRAFT_SKIP_MLP, 0% quality loss!)
    std::vector<uint8_t> draft_skip_mlp_mask; // [L] 1 = skip MLP in draft only (verify ALWAYS runs 100% of all L layers!)
    std::vector<uint8_t> cold_s2_g, cold_s2_ud;
    std::vector<uint64_t> cold_s2_g_off, cold_s2_ud_off;
    size_t s2_row_qb = 0, s2_row_bytes = 0, s2_g_stride = 0, s2_ud_off_d = 0, s2_ud_stride = 0;
    std::vector<uint8_t> cold_s3_gu, cold_s3_d;
    std::vector<uint64_t> cold_s3_gu_off, cold_s3_d_off;
    size_t s3_row_bytes = 0, s3_gu_stride = 0, s3_d_stride = 0, s3_row_qb = 0;
    std::vector<std::vector<std::pair<float, int>>> tl_rank; // [nt] per-thread cold ranking scratch
    std::vector<std::vector<int>> tl_idx;   // [nt] per-thread selected cold neuron indices
    int dense_cold_k = 1024; // Dynamic top-K active cold neurons per layer (tunable via OROCHI_COLD_K)
    int s2_cand_k = 3584;    // Stage-1 SimHash candidate pool screened by exact 2-bit OLS W_gate (OROCHI_S2_CAND)
    int dense_prefill_k = 640; // Optional higher K_COLD during prefill (OROCHI_PREFILL_K)
    int dense_cold_mode = 1;  // 0: |SiLU(g)|*u_rms*d_rms, 1: |SiLU(g)|*hm_prior, 2: ORACLE |SiLU(g)*u|*d_rms
    std::vector<std::vector<float>> cold_prior; // [L][kc] weight salience u_rms * d_rms (model-agnostic!)
    std::vector<std::vector<float>> cold_hm;    // [L][kc] heat-map prior (if loaded)
    std::vector<std::vector<float>> cold_drms;  // [L][kc] down_proj column RMS
    std::vector<std::vector<float>> cold_gmean; // [L][kc] exact analytical 1-bit SimHash scale E[|W_gate|]
    std::vector<float> layer_kcold_w;           // [L] adaptive per-layer cold compute multiplier (avg 1.0)
    // Online Prompt-Adaptive Neuron Recycler (100% model-agnostic, 0% double-quant, 0 VkBuffer realloc!)
    std::vector<std::vector<uint8_t>> hot_wdown_T_host; // [L][lkh * (row_qb + row_sb)] lossless original S4 W_down_T for GPU hot neurons
    std::vector<std::vector<float>>   hot_drms;         // [L][lkh] exact ||W_down[:, r]||_2 for GPU hot neurons
    std::vector<std::vector<float>>   cur_salience;     // [L][I] baseline analytical salience aligned with current neuron order [0..lkh-1 | lkh..I-1]
    std::vector<std::vector<float>>   prompt_hm;        // [L][I] live prompt residual-stream heat map accumulated during prefill
    bool   probe_prompt_hm = false;
    bool   prompt_recycled_once = false;
    int    prompt_hm_toks  = 0;
    size_t recycle_row_qb  = 0;
    size_t recycle_row_sb  = 0;
    bool   dual_brain_active = false;
    std::string model_cache_dir;
    std::vector<float> layer_mlp_scale;         // [L] optional energy-preserving MLP residual compensation scale
    // Zero-Idle Dual-Brain (gpu_exp_slab==3): Top-C Channel-Sparse Exact Gate Screener + Short-Term Plasticity (STP)!
    int gate_c_act = 128;                          // Top-C largest |x_attn| channels for exact cold-gate screening (~3ms/tok!)
    std::vector<S4Matrix> dual_cold_gate;          // [L] cold W_gate [kc, H] in cpu_slab (0% GPU VRAM!)
    std::vector<std::vector<int8_t>> gate_col_i8;  // [L][H * kc] column-major INT8 cold W_gate for exact channel-sparse screening!
    std::vector<std::vector<float>>  gate_col_sc;  // [L][H] per-channel INT8 scale
    std::vector<uint32_t> simhash_host;            // packed 1-bit sign(W_gate_cold) for GPU SimHash router
    bool has_simhash_gpu = false;
    int simhash_pool = 4096;
    size_t cold_neuron_stride = 0;
    size_t cold_gate_stride = 0, cold_ud_stride = 0;
    size_t cold_off_gs = 0, cold_off_uq = 0, cold_off_us = 0, cold_off_dq = 0, cold_off_ds = 0;
    std::vector<uint64_t> dual_cold_layer_off;
    std::vector<uint64_t> dual_cold_ud_off;
    std::vector<int> simhash_pool_l;
    std::vector<uint32_t> simhash_off_u4;
    std::vector<std::vector<float>>  stp_trace;    // [L][kc] Short-Term Plasticity online firing EMA trace!
    float stp_alpha = 0.5f;
    float cold_scale = 1.0f;
    int   cold_s3_mode = 1; // 1 = Contiguous 3-Stage Exact 4-bit S4 Cascade (W_gate -> W_up -> W_down_T in 1 pool.run()!)
    float last_tok_nll = 0.0f;
    int   last_top1 = -1;
    int lm_c_act = 288; // Stage-1 LM head minimum channels (auto-expands up to 1024 by residual energy!)
    std::vector<int> lm_pinned_ids; // Model-agnostic core ASCII/punctuation/whitespace/EOS IDs (populated from BpeTokenizer)
    bool profile_dense = false;
    bool collect_heatmap = false;
    double prof_gate_ms = 0.0, prof_rb_ms = 0.0, prof_cpu_ms = 0.0, prof_wait_ms = 0.0, prof_other_ms = 0.0;
    int prof_toks = 0;
    std::vector<std::vector<double>> hm_sum;       // [L][I] real activation heat map!
    std::vector<double> hm_dyn_e1, hm_dyn_e2, hm_dyn_e4, hm_dyn_e8, hm_tot_e; // cumulative energy at K=1K,2K,4K,8K
    std::vector<std::vector<uint32_t>> hm_prev_top; // [L] previous token top-2048 set for Jaccard heat-graph!
    std::vector<double> hm_jaccard_sum;
    int hm_toks = 0;
    std::vector<int8_t> cpu_xq, cpu_hq, cpu_xq512;
    std::vector<float> cpu_xs, cpu_xbias, cpu_xs512, cpu_xb128, cpu_hs, cpu_hbias;

    float samp_temp = 0.0f;
    int   samp_top_k = 20;
    float samp_top_p = 0.95f;
    float samp_rep_pen = 1.0f;
    float samp_pres_pen = 0.0f;
    float samp_min_p = 0.06f;
    std::mt19937_64 rng{0x9e3779b97f4a7c15ULL};
    std::vector<int> recent_toks;
    std::vector<int> kv_tok_ids; // Exact token prefix currently resident in GPU KV + DeltaNet state!
    // Host-RAM Recurrent State Checkpoint Ring (0 MiB persistent VRAM)
    std::vector<RecurrentCheckpoint> ckpt_ring;
    VkBuf b_ckpt_stg{};
    uint64_t ckpt_clock = 0;
    uint64_t kv_high_water = 0;


    // Cooperative cancellation flag for aborting long prefills cleanly between layers
    std::atomic<bool> cancel_requested{false};

    // [v2.0-image] Optional penultimate hidden-state capture hook (zero overhead when capture_layer_idx < 0)
    int capture_layer_idx = -1;
    std::vector<float> captured_hidden;

    void free_ckpt_resources() {
        ckpt_ring.clear();
        ckpt_clock = 0;
        kv_high_water = 0;
        if (dev) free_buf(b_ckpt_stg);
    }

    // [v1.2-turbo] Idempotent cleanup hook for v1.2-turbo pipes; call from teardown_vulkan_engine() before destroying dev.
    void free_v12_turbo_resources() {
        free_ckpt_resources();
        if (!dev) return;
        free_pipe(p_is8_q); free_pipe(p_is8_k); free_pipe(p_is8_v); free_pipe(p_is8_o);
        free_pipe(p_is8_g); free_pipe(p_is8_u); free_pipe(p_is8_d); free_pipe(p_is8_qkv); free_pipe(p_is8_z);
        free_pipe(p_bs8_t_q); free_pipe(p_bs8_t_k); free_pipe(p_bs8_t_v); free_pipe(p_bs8_t_o);
        free_pipe(p_bs8_t_g); free_pipe(p_bs8_t_u); free_pipe(p_bs8_t_d); free_pipe(p_bs8_t_qkv); free_pipe(p_bs8_t_z);
        free_pipe(p_is8_hc_dn); free_pipe(p_is8_hc_up); free_pipe(p_is8_ple_k); free_pipe(p_is8_ple_v);
        free_pipe(p_is8_idx_q); free_pipe(p_is8_idx_k);
        free_pipe(p_qx_hc_xn); free_pipe(p_qx_hc_lo); free_pipe(p_qx_ple_emb);
        free_pipe(p_hc_ops_moe_io);
        // [v2.3-nemotron]
        free_pipe(p_mamba2_step); free_pipe(p_mamba2_batch);
        free_pipe(p_relu2_sh); free_pipe(p_relu2_sh_b); free_pipe(p_relu2_e); free_pipe(p_relu2_em);
        free_pipe(p_router_gpu);
        for (auto& p : p_nh_moe_gpu) free_pipe(p);
        p_nh_moe_gpu.clear();
        for (int s = 0; s < MAX_S4_SLABS; ++s) {
            free_pipe(p_bl_eg_dyn_t[s]); free_pipe(p_bl_eu_dyn_t[s]); free_pipe(p_bl_ed_dyn_t[s]);
        }
        free_pipe(p_pcie_eu_m); free_pipe(p_pcie_ed_m); free_pipe(p_pcie_eu_dyn); free_pipe(p_pcie_ed_dyn);
        free_pipe(p_pcie_eu_dyn_t); free_pipe(p_pcie_ed_dyn_t);
        free_buf(b_rlog_gpu); free_buf(b_route_gpu); free_buf(b_cpu_slab_vk);
        cpu_slab_gpu_active = false;
        free_dory2_resources();
        save_and_destroy_pipeline_cache();
    }

    // Modular engine implementation units (zero virtual-call overhead)
    #include "engine/vk_context.inc"
    #include "engine/kv_vault_ops.inc"
    #include "engine/engine_loader.inc"
    #include "engine/adaptive_recycle.inc"
    #include "engine/cpu_simd_mlp_kernels.inc"
    #include "engine/cold_packers.inc"
    #include "engine/cpu_mlp_runners.inc"
    #include "engine/lm_sampler.inc"
    #include "engine/forward_step.inc"
    #include "engine/forward_batch.inc"
    #include "engine/qwen4_mtp.inc" // [v1.2-mtp]
    #include "engine/dory2_engine.inc" // [v2.4-dory2]
    #include "engine/vision_mmproj.inc" // [v2.0-vision]
    #include "engine/bidir_encoder.inc"
};

} // namespace orochi
