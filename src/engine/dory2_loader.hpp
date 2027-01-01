#pragma once
// dory2_loader.hpp — Native GGUF loader & conditioning math for Dory2.0-4B & Dory2-MoE (`dory2`)
// Supports:
//   - Lossless BF16/F32 multi-slab GPU residency (default for dense 4B & small/medium MoE)
//   - Mixed S8-trunk + S4-MoE multi-slab JIT (`OROCHI_DORY_QUANT=s8_s4`, auto-selected for 13B MoE on 16 GiB GPUs!)
//   - Surgical S8-trunk + S4-ShExp + S4-MoE multi-slab JIT (`OROCHI_DORY_QUANT=s8_s4_sh4`)
//   - Uniform multi-slab S8 (`s8`) and S4 (`s4`) JIT quantization
// Note: GGML/HF tensor verification matches shan18/llama.cpp conversion/dory2.py & nemotron_h_moe 1:1.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "dory2_cache.hpp" // [v2.7-dory2-cache]

namespace dory2 {

// Exact sinusoidal loop conditioning input [progress, budget] -> 2 * n_cond floats (dory2.cpp:178-184)
static inline void build_cond_sincos(int loop_k, int n_loops, int max_loops, int n_cond, std::vector<float>& out) {
    const int half = n_cond / 2;
    out.resize((size_t)(2 * n_cond));
    const float progress = (float)(loop_k + 1) / (float)std::max(1, n_loops);
    const float budget   = (float)std::min(n_loops, max_loops) / (float)std::max(1, max_loops);
    const float neg_log100_over_half = -std::log(100.0f) / (float)std::max(1, half);
    auto fill_embed = [&](float val, float* dst) {
        for (int i = 0; i < half; ++i) {
            float freq = std::exp((float)i * neg_log100_over_half);
            float arg  = 100.0f * val * freq;
            dst[i]        = std::cos(arg);
            dst[half + i] = std::sin(arg);
        }
    };
    fill_embed(progress, out.data());
    fill_embed(budget,   out.data() + n_cond);
}

static inline void cpu_linear_bias(const std::vector<float>& W, const std::vector<float>& b,
                                   const float* x, int M, int K, float* y, bool apply_silu = false) {
    for (int m = 0; m < M; ++m) {
        const float* wr = W.data() + (size_t)m * (size_t)K;
        double acc = b.empty() ? 0.0 : (double)b[(size_t)m];
        for (int k = 0; k < K; ++k) acc += (double)wr[k] * (double)x[k];
        float v = (float)acc;
        if (apply_silu) v = v / (1.0f + std::exp(-v));
        y[m] = v;
    }
}

struct PrecomputedLoopCond {
    int n_loops = 0;
    int n_phys  = 0;
    int H       = 0;
    int R       = 0;
    // Flat FP32 buffer uploaded straight to b_dory_cond:
    //   For each k in [0..K-1]:
    //     entry_gamma[H], entry_beta[H], input_mix[H], exit_gate[H],
    //     for each phys layer p in [n_input..n_phys-1]:
    //       gamma[H], beta[H], gate[H], adapter_gate[R]
    std::vector<float> flat;
    size_t loop_stride = 0;
    size_t entry_gamma_off(int k) const { return (size_t)k * loop_stride; }
    size_t entry_beta_off(int k)  const { return (size_t)k * loop_stride + (size_t)H; }
    size_t input_mix_off(int k)   const { return (size_t)k * loop_stride + (size_t)2 * H; }
    size_t exit_gate_off(int k)   const { return (size_t)k * loop_stride + (size_t)3 * H; }
    size_t layer_base(int k, int p, int n_input) const {
        int lp = p - n_input;
        return (size_t)k * loop_stride + (size_t)4 * H + (size_t)lp * (size_t)(3 * H + R);
    }
    size_t l_gamma_off(int k, int p, int n_input) const { return layer_base(k, p, n_input); }
    size_t l_beta_off(int k, int p, int n_input)  const { return layer_base(k, p, n_input) + (size_t)H; }
    size_t l_gate_off(int k, int p, int n_input)  const { return layer_base(k, p, n_input) + (size_t)2 * H; }
    size_t l_agate_off(int k, int p, int n_input) const { return layer_base(k, p, n_input) + (size_t)3 * H; }
};

static inline PrecomputedLoopCond precompute_all_loop_conds(const ModelConfig& C,
                                                            const JitPackedModel::DoryWeights& D,
                                                            int n_loops) {
    PrecomputedLoopCond out;
    out.n_loops = std::max(1, n_loops);
    out.n_phys  = C.num_hidden_layers;
    out.H       = C.hidden_size;
    out.R       = C.dory_adapter_rank;
    const int n_cond_layers = std::max(0, out.n_phys - C.dory_n_input);
    out.loop_stride = (size_t)4 * (size_t)out.H + (size_t)n_cond_layers * (size_t)(3 * out.H + out.R);
    out.flat.assign((size_t)out.n_loops * out.loop_stride, 0.0f);

    std::vector<float> sincos, h1((size_t)C.dory_cond_dim), cvec((size_t)C.dory_cond_dim);
    for (int k = 0; k < out.n_loops; ++k) {
        build_cond_sincos(k, out.n_loops, C.dory_max_loops, C.dory_cond_dim, sincos);
        cpu_linear_bias(D.cond_up_w, D.cond_up_b, sincos.data(), C.dory_cond_dim, 2 * C.dory_cond_dim, h1.data(), true);
        cpu_linear_bias(D.cond_down_w, D.cond_down_b, h1.data(), C.dory_cond_dim, C.dory_cond_dim, cvec.data(), false);

        cpu_linear_bias(D.entry_gamma_w, D.entry_gamma_b, cvec.data(), out.H, C.dory_cond_dim, out.flat.data() + out.entry_gamma_off(k));
        cpu_linear_bias(D.entry_beta_w,  D.entry_beta_b,  cvec.data(), out.H, C.dory_cond_dim, out.flat.data() + out.entry_beta_off(k));
        if (C.dory_input_mixing && !D.input_mix_w.empty()) {
            cpu_linear_bias(D.input_mix_w, D.input_mix_b, cvec.data(), out.H, C.dory_cond_dim, out.flat.data() + out.input_mix_off(k));
        }
        cpu_linear_bias(D.exit_gate_w,   D.exit_gate_b,   cvec.data(), out.H, C.dory_cond_dim, out.flat.data() + out.exit_gate_off(k));

        for (int p = C.dory_n_input; p < out.n_phys; ++p) {
            const auto& ch = D.cond_host[(size_t)p];
            cpu_linear_bias(ch.gamma_w, ch.gamma_b, cvec.data(), out.H, C.dory_cond_dim, out.flat.data() + out.l_gamma_off(k, p, C.dory_n_input));
            cpu_linear_bias(ch.beta_w,  ch.beta_b,  cvec.data(), out.H, C.dory_cond_dim, out.flat.data() + out.l_beta_off(k, p, C.dory_n_input));
            cpu_linear_bias(ch.gate_w,  ch.gate_b,  cvec.data(), out.H, C.dory_cond_dim, out.flat.data() + out.l_gate_off(k, p, C.dory_n_input));
            if (out.R > 0 && !ch.agate_w.empty()) {
                cpu_linear_bias(ch.agate_w, ch.agate_b, cvec.data(), out.R, C.dory_cond_dim, out.flat.data() + out.l_agate_off(k, p, C.dory_n_input));
            }
        }
    }
    return out;
}

// Parse runtime Dory2 loop count override (env OROCHI_DORY_LOOPS or explicit CLI value).
static inline int resolve_dory_loops(int cli_loops, int gguf_loops, int max_loops) {
    int ml = std::max(1, max_loops);
    int k = 2; // NVIDIA-recommended balanced default
    if (const char* env_k = std::getenv("OROCHI_DORY_LOOPS"); env_k && env_k[0]) {
        k = std::atoi(env_k);
    } else if (cli_loops > 0) {
        k = cli_loops;
    } else if (gguf_loops > 0) {
        k = std::min(2, gguf_loops);
    }
    return std::max(1, std::min(ml, k));
}

// Parse runtime Dory2 KV mode override (env OROCHI_DORY_KV_MODE or explicit CLI value).
static inline bool resolve_dory_kv_last_loop(int cli_mode /*-1=unset, 0=per_loop, 1=last_loop*/) {
    if (const char* em = std::getenv("OROCHI_DORY_KV_MODE"); em && em[0]) {
        if (std::strcmp(em, "per_loop") == 0) return false;
        if (std::strcmp(em, "last_loop") == 0) return true;
    }
    if (cli_mode == 0) return false;
    if (cli_mode == 1) return true;
    return true; // Default last_loop (2.5x lower KV @ K=4; fits full 256K BF16 on RX 6800 XT!)
}

} // namespace dory2

namespace gguf {

static inline bool parse_dory2_config_from_gguf(const GgufIndex& idx, ModelConfig& C) {
    const std::string ap = "dory2.";
    C.model_type = "dory2";
    C.is_dory2 = true;
    C.has_gdp = true;
    C.has_deltanet = false;
    C.has_mamba2 = false;
    C.is_nemotron_h = false;
    C.one_plus_w_norm = false;
    C.use_relu2 = true;
    C.is_moe = false;
    C.moe_non_gated = false;
    C.dory_has_shared_expert = false;
    C.rot_dim = 0;
    C.partial_rotary_factor = 0.0f;

    C.dory_n_input       = (int)idx.get_i(ap + "input_layer_count", 0);
    C.dory_n_recurrent   = (int)idx.get_i(ap + "recurrent_layer_count", 0);
    C.dory_n_output      = (int)idx.get_i(ap + "output_layer_count", 0);
    C.dory_gguf_num_loops = (int)idx.get_i(ap + "num_loops", 4);
    C.dory_max_loops     = (int)idx.get_i(ap + "loop_conditioning.max_loops", C.dory_gguf_num_loops);
    C.dory_cond_dim      = (int)idx.get_i(ap + "loop_conditioning.hidden_size", 256);
    C.dory_adapter_rank  = (int)idx.get_i(ap + "loop_adapter_rank", 256);
    C.dory_input_mixing  = (idx.get_i(ap + "loop_input_mixing", 1) != 0);
    C.dory_layer_pattern = idx.get_s(ap + "layer_pattern", "");
    C.dory_num_loops     = dory2::resolve_dory_loops(-1, C.dory_gguf_num_loops, C.dory_max_loops);
    // Default last_loop for 16 GiB RX 6800 XT headroom unless env explicitly overrides
    std::string gm = idx.get_s(ap + "recurrent_kv_cache_mode", "last_loop");
    C.dory_kv_last_loop  = dory2::resolve_dory_kv_last_loop(1);
    if (gm != (C.dory_kv_last_loop ? "last_loop" : "per_loop")) {
        printf("[OROCHI DORY2] Overriding GGUF recurrent_kv_cache_mode=%s -> %s (set OROCHI_DORY_KV_MODE=%s to match)\n",
               gm.c_str(), C.dory_kv_last_loop ? "last_loop" : "per_loop", gm.c_str());
        fflush(stdout);
    }

    C.lin_conv  = (int)idx.get_i(ap + "ssm.conv_kernel", 4);
    C.lin_nk    = (int)idx.get_i(ap + "ssm.group_count", 8);
    C.lin_nv    = (int)idx.get_i(ap + "ssm.time_step_rank", 96);
    C.lin_kd    = (int)idx.get_i(ap + "ssm.state_size", 64);
    int inner   = (int)idx.get_i(ap + "ssm.inner_size", 3072);
    C.lin_vd    = (C.lin_nv > 0) ? (inner / C.lin_nv) : 32;
    C.dory_m_hh = (int)idx.get_i(ap + "ssm.householder_count", 3);

    const int n_phys = C.dory_n_input + C.dory_n_recurrent + C.dory_n_output;
    if (C.num_hidden_layers <= 0) C.num_hidden_layers = n_phys;
    if (n_phys != C.num_hidden_layers || (int)C.dory_layer_pattern.size() != C.num_hidden_layers ||
        C.dory_n_recurrent <= 0 || C.dory_max_loops <= 0 || C.dory_cond_dim <= 0 || (C.dory_cond_dim & 1) != 0 ||
        C.dory_m_hh < 1 || C.dory_m_hh > 16 || C.lin_conv < 2 || C.lin_nk <= 0 || C.lin_nv <= 0 ||
        (C.lin_nv % C.lin_nk) != 0 || inner != C.lin_nv * C.lin_vd) {
        fprintf(stderr, "[OROCHI DORY2 ERR] Invalid dory2 metadata (phys=%d, n_layer=%d, pat_len=%zu, rec=%d, m=%d)\n",
                n_phys, C.num_hidden_layers, C.dory_layer_pattern.size(), C.dory_n_recurrent, C.dory_m_hh);
        return false;
    }

    C.layer_kind.assign((size_t)C.num_hidden_layers, ModelConfig::LAYER_STD_TRANSFORMER);
    C.n_lin_layers = 0;
    C.n_full_layers = 0;
    C.n_mamba2_layers = 0;
    C.n_moe_only_layers = 0;
    for (int p = 0; p < C.num_hidden_layers; ++p) {
        char ch = C.dory_layer_pattern[(size_t)p];
        if (ch == 'M')      { C.layer_kind[(size_t)p] = ModelConfig::LAYER_GDP;       C.n_lin_layers++; }
        else if (ch == '*') { C.layer_kind[(size_t)p] = ModelConfig::LAYER_ATTN_ONLY; C.n_full_layers++; }
        else if (ch == '-') { C.layer_kind[(size_t)p] = ModelConfig::LAYER_MOE_ONLY; }
        else if (ch == 'E') { C.layer_kind[(size_t)p] = ModelConfig::LAYER_MOE_ONLY;  C.n_moe_only_layers++; }
        else {
            fprintf(stderr, "[OROCHI DORY2 ERR] Unknown layer pattern char '%c' at %d\n", ch, p);
            return false;
        }
    }

    // Optional Dory2-MoE metadata (v2.5): active when any 'E' layer is present or expert_count > 1
    int n_exp = (int)idx.get_i(ap + "expert_count", 0);
    if (C.n_moe_only_layers > 0 || n_exp > 1) {
        C.num_experts = n_exp;
        C.num_experts_per_tok = (int)idx.get_i(ap + "expert_used_count", 2);
        C.moe_intermediate_raw = (int)idx.get_i(ap + "expert_feed_forward_length", 0);
        C.moe_intermediate_size = C.moe_intermediate_raw;
        C.shared_expert_intermediate_size = (int)idx.get_i(ap + "expert_shared_feed_forward_length", 0);
        C.dory_has_shared_expert =
            (idx.get_i(ap + "has_shared_expert", C.shared_expert_intermediate_size > 0 ? 1 : 0) != 0) &&
            (C.shared_expert_intermediate_size > 0);
        if (!C.dory_has_shared_expert) C.shared_expert_intermediate_size = 0;

        // Support both llama.cpp integer enum (1=softmax, 2=sigmoid) and string ("sigmoid"/"softmax")
        std::string gs = idx.get_s(ap + "expert_gating_func", "");
        if (!gs.empty()) {
            C.use_sigmoid_router = (gs != "softmax");
        } else {
            int gi = (int)idx.get_i(ap + "expert_gating_func", 2);
            C.use_sigmoid_router = (gi != 1);
        }
        C.routed_scaling_factor = (float)idx.get_f(ap + "expert_weights_scale", 1.0);
        C.norm_topk_prob        = (idx.get_i(ap + "expert_weights_norm", 1) != 0);
        C.dory_router_norm_eps  = (float)idx.get_f(ap + "expert_norm_eps", 6.103515625e-5);

        if (C.num_experts < 2 || C.num_experts > 256 ||
            C.num_experts_per_tok < 1 || C.num_experts_per_tok > std::min(16, C.num_experts) ||
            C.moe_intermediate_size <= 0) {
            fprintf(stderr, "[OROCHI DORY2 ERR] Invalid dory2 MoE metadata (E=%d, top_k=%d, MI=%d)\n",
                    C.num_experts, C.num_experts_per_tok, C.moe_intermediate_size);
            return false;
        }
        C.is_moe = true;
        C.moe_non_gated = true;
        C.intermediate_size = std::max(C.intermediate_size,
                                       std::max(C.shared_expert_intermediate_size, C.moe_intermediate_size));
    }

    C.supports_thinking = true;
    return true;
}

static inline bool read_gguf_tensor_raw(const GgufIndex& idx, const std::string& name,
                                        std::vector<uint8_t>& dst, GgufTensor& gt_out) {
    auto it = idx.tensors.find(name);
    if (it == idx.tensors.end()) {
        fprintf(stderr, "[OROCHI DORY2 ERR] Missing tensor '%s'\n", name.c_str());
        return false;
    }
    gt_out = it->second;
    int bs = ggml_block_size(gt_out.type);
    size_t tb = ggml_type_bytes(gt_out.type);
    if (bs <= 0 || tb == 0) {
        fprintf(stderr, "[OROCHI DORY2 ERR] Unsupported ggml_type=%u on '%s'\n", gt_out.type, name.c_str());
        return false;
    }
    uint64_t n_elems = 1;
    for (int d = 0; d < gt_out.ndims; ++d) n_elems *= gt_out.dims[d];
    uint64_t n_bytes = (n_elems / (uint64_t)bs) * (uint64_t)tb;
    dst.resize((size_t)n_bytes);
    FILE* f = std::fopen(idx.files[(size_t)gt_out.file_idx].c_str(), "rb");
    if (!f) {
        fprintf(stderr, "[OROCHI DORY2 ERR] Cannot open %s\n", idx.files[(size_t)gt_out.file_idx].c_str());
        return false;
    }
#ifdef _WIN32
    int sk_rc = _fseeki64(f, (__int64)gt_out.abs_offset, SEEK_SET);
#else
    int sk_rc = fseeko(f, (off_t)gt_out.abs_offset, SEEK_SET);
#endif
    if (sk_rc != 0 ||
        (n_bytes > 0 && std::fread(dst.data(), 1, (size_t)n_bytes, f) != (size_t)n_bytes)) {
        std::fclose(f);
        fprintf(stderr, "[OROCHI DORY2 ERR] Short read on tensor '%s'\n", name.c_str());
        return false;
    }
    std::fclose(f);
    return true;
}

// Streaming single-slice reader for 3D stacked expert tensors [K, M, E] (never allocates full 16-expert F32 blob!)
static inline bool read_gguf_tensor_slice_raw(const GgufIndex& idx, const std::string& name,
                                              int slice_idx, int M, int K,
                                              std::vector<uint8_t>& dst, GgufTensor& gt_out) {
    auto it = idx.tensors.find(name);
    if (it == idx.tensors.end()) {
        fprintf(stderr, "[OROCHI DORY2 ERR] Missing tensor '%s'\n", name.c_str());
        return false;
    }
    gt_out = it->second;
    if (gt_out.ndims < 3 || gt_out.dims[0] != (uint64_t)K || gt_out.dims[1] != (uint64_t)M ||
        slice_idx < 0 || (uint64_t)slice_idx >= gt_out.dims[2]) {
        fprintf(stderr, "[OROCHI DORY2 ERR] Bad 3D slice shape on '%s': dims=[%llu,%llu,%llu] expect [%d,%d,>%d]\n",
                name.c_str(), (unsigned long long)gt_out.dims[0], (unsigned long long)gt_out.dims[1],
                (unsigned long long)gt_out.dims[2], K, M, slice_idx);
        return false;
    }
    size_t rb = ggml_row_bytes(gt_out.type, K);
    if (rb == 0) {
        fprintf(stderr, "[OROCHI DORY2 ERR] Unsupported ggml_type=%u on '%s'\n", gt_out.type, name.c_str());
        return false;
    }
    uint64_t slice_bytes = (uint64_t)M * (uint64_t)rb;
    uint64_t file_off = gt_out.abs_offset + (uint64_t)slice_idx * slice_bytes;
    dst.resize((size_t)slice_bytes);
    FILE* f = std::fopen(idx.files[(size_t)gt_out.file_idx].c_str(), "rb");
    if (!f) {
        fprintf(stderr, "[OROCHI DORY2 ERR] Cannot open %s\n", idx.files[(size_t)gt_out.file_idx].c_str());
        return false;
    }
#ifdef _WIN32
    int sk_rc = _fseeki64(f, (__int64)file_off, SEEK_SET);
#else
    int sk_rc = fseeko(f, (off_t)file_off, SEEK_SET);
#endif
    if (sk_rc != 0 ||
        (slice_bytes > 0 && std::fread(dst.data(), 1, (size_t)slice_bytes, f) != (size_t)slice_bytes)) {
        std::fclose(f);
        fprintf(stderr, "[OROCHI DORY2 ERR] Short slice read on '%s'[%d]\n", name.c_str(), slice_idx);
        return false;
    }
    std::fclose(f);
    return true;
}

static inline bool decode_ggml_buffer_to_f32(const uint8_t* raw, uint32_t type, int M, int K, std::vector<float>& out) {
    uint64_t n_elems = (uint64_t)M * (uint64_t)K;
    out.resize((size_t)n_elems);
    if (type == GGML_F32) {
        std::memcpy(out.data(), raw, (size_t)n_elems * 4ULL);
        return true;
    }
    if (type == GGML_BF16) {
        const uint16_t* p = (const uint16_t*)raw;
        for (uint64_t i = 0; i < n_elems; ++i) out[(size_t)i] = bf16_to_f32(p[i]);
        return true;
    }
    if (type == GGML_F16) {
        const uint16_t* p = (const uint16_t*)raw;
        for (uint64_t i = 0; i < n_elems; ++i) out[(size_t)i] = fp16_to_f32(p[i]);
        return true;
    }
    size_t rb = ggml_row_bytes(type, K);
    if (rb == 0) return false;
    for (int m = 0; m < M; ++m) {
        if (!dequant_ggml_row(raw + (size_t)m * rb, type, K, out.data() + (size_t)m * (size_t)K))
            return false;
    }
    return true;
}

static inline bool read_gguf_tensor_f32(const GgufIndex& idx, const std::string& name,
                                        std::vector<float>& out, int64_t expected_elems = -1) {
    std::vector<uint8_t> raw;
    GgufTensor gt;
    if (!read_gguf_tensor_raw(idx, name, raw, gt)) return false;
    uint64_t n_elems = 1;
    for (int d = 0; d < gt.ndims; ++d) n_elems *= gt.dims[d];
    if (expected_elems >= 0 && (int64_t)n_elems != expected_elems) {
        fprintf(stderr, "[OROCHI DORY2 ERR] Tensor '%s' elem mismatch: got %llu expected %lld\n",
                name.c_str(), (unsigned long long)n_elems, (long long)expected_elems);
        return false;
    }
    int K = (gt.ndims >= 1) ? (int)gt.dims[0] : 1;
    int M = (int)(n_elems / (uint64_t)std::max(1, K));
    return decode_ggml_buffer_to_f32(raw.data(), gt.type, M, K, out);
}

static inline void quant_f32_mat_to_slab(const float* src, int M, int K, uint8_t fmt,
                                         uint8_t* dst_q, uint8_t* dst_s) {
    if (fmt == FMT_S8) {
        int ng = K >> 5;
        size_t s_str = s8_row_s16_stride(K);
        int8_t* dq = (int8_t*)dst_q;
        uint16_t* ds = (uint16_t*)dst_s;
        for (int m = 0; m < M; ++m) {
            for (int g = 0; g < ng; ++g)
                quant32_s8(src + (size_t)m * K + (size_t)g * 32, dq + (size_t)m * K + (size_t)g * 32, ds + (size_t)m * s_str + g);
        }
    } else {
        int ng = K >> 7;
        size_t s_str = s4_row_s16_stride(K);
        uint32_t* dq = (uint32_t*)dst_q;
        uint16_t* ds = (uint16_t*)dst_s;
        for (int m = 0; m < M; ++m) {
            for (int g = 0; g < ng; ++g)
                quant128_s4_magic(src + (size_t)m * K + (size_t)g * 128, dq + (size_t)m * (K >> 3) + (size_t)g * 16, ds + (size_t)m * s_str + g);
        }
    }
}

static inline bool jit_load_dory2_gguf(const GgufIndex& idx, JitPackedModel& out,
                                       uint64_t max_slab_bytes,
                                       const std::vector<std::string>& lora_raw_specs = {},
                                       uint64_t vram_budget_bytes = 0ULL,
                                       bool use_cache = true) {
    auto t0 = std::chrono::steady_clock::now();
    lora::LoraSet loras;
    if (!lora_raw_specs.empty()) {
        std::string lerr;
        if (!loras.load_all(lora_raw_specs, lerr)) {
            fprintf(stderr, "[OROCHI DORY2 LORA ERR] %s\n", lerr.c_str());
            return false;
        }
    }
    const auto& C = out.cfg;
    auto& D = out.dory;
    D = JitPackedModel::DoryWeights{};
    D.present = true;
    D.ssm_a_precomputed = true; // conversion/dory2.py & convert_dory2_moe_gguf.py store -exp(A_log)

    const int H = C.hidden_size;
    const int I = C.intermediate_size;
    const int V = C.vocab_size;
    const int nc = C.dory_cond_dim;
    const int R  = C.dory_adapter_rank;
    const int hv = C.lin_nv;
    const int hk = C.lin_nk;
    const int sk = C.lin_kd;
    const int sv = C.lin_vd;
    const int m_hh = C.dory_m_hh;
    const int kd = hk * sk;
    const int vd = hv * sv;
    const int cd = m_hh * vd + (m_hh + 1) * kd;
    const int q_dim  = C.num_attention_heads * C.head_dim;
    const int kv_dim = C.num_key_value_heads * C.head_dim;
    const int NE = C.is_moe ? C.num_experts : 0;
    const int MI = C.is_moe ? C.moe_intermediate_size : 0;
    const int SI = (C.is_moe && C.dory_has_shared_expert) ? C.shared_expert_intermediate_size : 0;

    // 0. Select precision mode: bf16 | s8 | s8_s4 (mixed) | s8_s4_sh4 | s4
    //    0=BF16, 1=S8, 2=S4
    D.trunk_fmt = 0;
    D.shexp_fmt = 0;
    D.moe_exp_fmt = 0;
    if (const char* eq = std::getenv("OROCHI_DORY_QUANT"); eq && eq[0]) {
        if (std::strcmp(eq, "s8") == 0) {
            D.trunk_fmt = 1; D.shexp_fmt = 1; D.moe_exp_fmt = 1;
        } else if (std::strcmp(eq, "s4") == 0) {
            D.trunk_fmt = 2; D.shexp_fmt = 2; D.moe_exp_fmt = 2;
        } else if (std::strcmp(eq, "s8_s4") == 0 || std::strcmp(eq, "mixed") == 0) {
            D.trunk_fmt = 1; D.shexp_fmt = 1; D.moe_exp_fmt = 2;
        } else if (std::strcmp(eq, "s8_s4_sh4") == 0) {
            D.trunk_fmt = 1; D.shexp_fmt = 2; D.moe_exp_fmt = 2;
        } else if (std::strcmp(eq, "bf16") == 0) {
            D.trunk_fmt = 0; D.shexp_fmt = 0; D.moe_exp_fmt = 0;
        }
    } else if (C.is_moe && vram_budget_bytes > 0ULL) {
        // Estimate exact GPU weight footprint for auto-selecting bf16 vs s8_s4 vs s8_s4_sh4 vs s4 on MoE models
        uint64_t trunk_params = (uint64_t)V * H + (uint64_t)H * H;
        uint64_t shexp_params = 0;
        uint64_t exp_params = 0;
        for (int p = 0; p < C.num_hidden_layers; ++p) {
            char ch = C.dory_layer_pattern[(size_t)p];
            if (p >= C.dory_n_input && R > 0) trunk_params += 2ULL * (uint64_t)H * R;
            if (ch == '-') trunk_params += 2ULL * (uint64_t)H * I;
            else if (ch == '*') trunk_params += 2ULL * (uint64_t)H * q_dim + 2ULL * (uint64_t)H * kv_dim;
            else if (ch == 'M') trunk_params += (uint64_t)H * (kd + m_hh * kd + m_hh * vd + vd + hv + m_hh * hv + vd);
            else if (ch == 'E') {
                if (SI > 0) shexp_params += 2ULL * (uint64_t)H * SI;
                exp_params += (uint64_t)NE * 2ULL * (uint64_t)H * MI;
            }
        }
        uint64_t est_bf16      = (trunk_params + shexp_params + exp_params) * 2ULL;
        uint64_t est_s8_s4     = ((trunk_params + shexp_params) * 17ULL) / 16ULL + (exp_params * 33ULL) / 64ULL;
        uint64_t est_s8_s4_sh4 = (trunk_params * 17ULL) / 16ULL + ((shexp_params + exp_params) * 33ULL) / 64ULL;
        if (est_bf16 <= (vram_budget_bytes * 78ULL) / 100ULL) {
            D.trunk_fmt = 0; D.shexp_fmt = 0; D.moe_exp_fmt = 0;
        } else if (est_s8_s4 <= (vram_budget_bytes * 92ULL) / 100ULL) {
            D.trunk_fmt = 1; D.shexp_fmt = 1; D.moe_exp_fmt = 2;
        } else if (shexp_params > 0 && est_s8_s4_sh4 <= (vram_budget_bytes * 92ULL) / 100ULL) {
            D.trunk_fmt = 1; D.shexp_fmt = 2; D.moe_exp_fmt = 2;
        } else {
            D.trunk_fmt = 2; D.shexp_fmt = 2; D.moe_exp_fmt = 2;
        }
    }
    // Validate K-alignment for quantized experts & shared experts; safely promote S4->S8->BF16 if tiny shapes aren't aligned
    if (C.is_moe) {
        if (D.moe_exp_fmt == 2 && ((H % 128) != 0 || (MI % 128) != 0)) D.moe_exp_fmt = 1;
        if (D.moe_exp_fmt == 1 && ((H % 32) != 0 || (MI % 32) != 0))  D.moe_exp_fmt = 0;
        if (SI > 0) {
            if (D.shexp_fmt == 2 && ((H % 128) != 0 || (SI % 128) != 0)) D.shexp_fmt = 1;
            if (D.shexp_fmt == 1 && ((H % 32) != 0 || (SI % 32) != 0))   D.shexp_fmt = 0;
        } else {
            D.shexp_fmt = D.trunk_fmt;
        }
    } else {
        D.moe_exp_fmt = D.trunk_fmt;
        D.shexp_fmt = D.trunk_fmt;
    }
    if (D.trunk_fmt != 0 && ((H % 32) != 0 || (vd % 32) != 0 || (q_dim % 32) != 0 ||
                             (C.is_moe && SI > 0 && (SI % 32) != 0))) {
        D.trunk_fmt = 0;
    }
    if (D.trunk_fmt == 0) {
        D.shexp_fmt = 0;
    }
    D.bf16_mode = (D.trunk_fmt == 0);
    // Anchor verified Dory2 default sampler values when GGUF didn't set them
    if (out.cfg.default_temp <= 0.0f)  out.cfg.default_temp  = 0.6f;
    if (out.cfg.default_top_p <= 0.0f) out.cfg.default_top_p = 0.95f;
    if (out.cfg.default_top_k <= 0)    out.cfg.default_top_k = 40;

    // [v2.7-dory2-cache] Fast path: bit-exact persistent warm disk cache (~75s -> ~4s on local NVMe!)
    const uint64_t slab_cap = std::max<uint64_t>(256ULL << 20, std::min<uint64_t>(max_slab_bytes, 3800ULL << 20));
    std::string dory_cache_path;
    Dory2GgufFingerprint dory_fp{};
    bool dory_fp_ok = false;
    if (use_cache && !idx.files.empty()) {
        dory_cache_path = make_dory2_cache_path(idx, D.trunk_fmt, D.moe_exp_fmt, lora_raw_specs, D.shexp_fmt);
        dory_fp_ok = compute_dory2_gguf_fingerprint(idx, dory_fp);
        if (dory_fp_ok && try_load_dory2_cache(dory_cache_path, dory_fp, D.trunk_fmt, D.moe_exp_fmt, slab_cap, out, D.shexp_fmt)) {
            return true;
        }
    }

    // 1. Load token embeddings on host (BF16)
    {
        std::vector<uint8_t> raw;
        GgufTensor gt;
        if (!read_gguf_tensor_raw(idx, "token_embd.weight", raw, gt)) return false;
        if (gt.ndims < 2 || gt.dims[0] != (uint64_t)H || gt.dims[1] != (uint64_t)V) {
            fprintf(stderr, "[OROCHI DORY2 ERR] Bad token_embd.weight shape\n");
            return false;
        }
        out.embed_bf16.resize((size_t)V * (size_t)H);
        if (gt.type == GGML_BF16) {
            std::memcpy(out.embed_bf16.data(), raw.data(), raw.size());
        } else {
            std::vector<float> tmp;
            if (!read_gguf_tensor_f32(idx, "token_embd.weight", tmp, (int64_t)V * H)) return false;
            for (size_t i = 0; i < tmp.size(); ++i) out.embed_bf16[i] = f32_to_bf16(tmp[i]);
        }
    }

    // Helpers for F32 misc store & host conditioning matrices
    out.misc_f32.clear();
    auto push_misc_f32 = [&](const std::string& name, int64_t expect_n, uint32_t& out_off,
                             bool allow_lora = false, int lora_M = 0, int lora_K = 0) -> bool {
        std::vector<float> v;
        if (!read_gguf_tensor_f32(idx, name, v, expect_n)) return false;
        if (allow_lora && !loras.empty() && lora_M > 0 && lora_K > 0) {
            for (int m = 0; m < lora_M; ++m)
                loras.apply_row_gguf(name, m, lora_K, v.data() + (size_t)m * (size_t)lora_K);
        }
        out_off = (uint32_t)out.misc_f32.size();
        out.misc_f32.insert(out.misc_f32.end(), v.begin(), v.end());
        return true;
    };
    auto push_cond_host = [&](const std::string& base, std::vector<float>& w, std::vector<float>& b,
                              int M, int K) -> bool {
        if (!read_gguf_tensor_f32(idx, base + ".weight", w, (int64_t)M * K)) return false;
        if (!read_gguf_tensor_f32(idx, base + ".bias",   b, (int64_t)M))     return false;
        return true;
    };

    // Pending trunk matrices (2D tensors) + pending MoE layers (3D stacked expert tensors)
    struct PendingMat {
        std::string name;
        int M = 0, K = 0;
        JitPackedModel::Bf16Mat* bf16_dst = nullptr;
        S4Matrix* q_dst = nullptr;
        bool is_shexp = false;
    };
    std::vector<PendingMat> pms;
    pms.reserve(512);
    auto queue_mat = [&](const std::string& name, int M, int K,
                         JitPackedModel::Bf16Mat* b_dst, S4Matrix* q_dst,
                         bool is_shexp = false) {
        pms.push_back({name, M, K, b_dst, q_dst, is_shexp});
    };
    std::vector<int> moe_layer_indices;

    // 2. Global output norm + loop conditioner + entry/exit tensors
    if (!push_misc_f32("output_norm.weight", H, out.final_norm_off)) return false;
    if (!push_misc_f32("loop_entry_norm.weight", H, D.entry_norm_off)) return false;
    if (!push_misc_f32("state_alpha.weight", H, D.state_alpha_off)) return false;
    if (!push_cond_host("loop_cond_up",     D.cond_up_w,     D.cond_up_b,     nc, 2 * nc)) return false;
    if (!push_cond_host("loop_cond_down",   D.cond_down_w,   D.cond_down_b,   nc, nc))     return false;
    if (!push_cond_host("loop_entry_gamma", D.entry_gamma_w, D.entry_gamma_b, H,  nc))     return false;
    if (!push_cond_host("loop_entry_beta",  D.entry_beta_w,  D.entry_beta_b,  H,  nc))     return false;
    if (!push_cond_host("loop_exit_gate",   D.exit_gate_w,   D.exit_gate_b,   H,  nc))     return false;
    if (C.dory_input_mixing) {
        if (!push_cond_host("loop_input_mix", D.input_mix_w, D.input_mix_b, H, nc)) return false;
    }
    D.state_update.M = H; D.state_update.K = H;
    if (!push_misc_f32("state_update.bias", H, D.state_update.bias_off)) return false;
    queue_mat("state_update.weight", H, H, &D.state_update.bf16, &D.state_update.q);

    // LM head (untied in Dory2.0-4B; fallback to token_embd if absent)
    const std::string lm_name = idx.tensors.count("output.weight") ? "output.weight" : "token_embd.weight";
    queue_mat(lm_name, V, H, &D.lm_head_bf16, &D.lm_head_q);

    // 3. Per-physical-layer metadata & matrix queue
    D.layers.assign((size_t)C.num_hidden_layers, JitPackedModel::DoryLayer{});
    D.cond_host.resize((size_t)C.num_hidden_layers);
    for (int p = 0; p < C.num_hidden_layers; ++p) {
        const std::string bp = "blk." + std::to_string(p) + ".";
        auto& L = D.layers[(size_t)p];
        L.kind = C.dory_layer_pattern[(size_t)p];
        if (!push_misc_f32(bp + "attn_norm.weight", H, L.attn_norm_off)) return false;

        if (p >= C.dory_n_input) {
            L.has_cond = true;
            auto& ch = D.cond_host[(size_t)p];
            if (!push_cond_host(bp + "loop_gamma", ch.gamma_w, ch.gamma_b, H, nc)) return false;
            if (!push_cond_host(bp + "loop_beta",  ch.beta_w,  ch.beta_b,  H, nc)) return false;
            if (!push_cond_host(bp + "loop_gate",  ch.gate_w,  ch.gate_b,  H, nc)) return false;
            if (R > 0) {
                if (!push_cond_host(bp + "loop_adapter_gate", ch.agate_w, ch.agate_b, R, nc)) return false;
                queue_mat(bp + "loop_adapter_down.weight", R, H, &L.adapter_down_bf16, &L.adapter_down_q);
                queue_mat(bp + "loop_adapter_up.weight",   H, R, &L.adapter_up_bf16,   &L.adapter_up_q);
            }
        }
        if (L.kind == '-') {
            queue_mat(bp + "ffn_up.weight",   I, H, &L.ffn_up_bf16,   &L.ffn_up_q);
            queue_mat(bp + "ffn_down.weight", H, I, &L.ffn_down_bf16, &L.ffn_down_q);
        } else if (L.kind == 'E') {
            L.is_moe = true;
            if (!push_misc_f32(bp + "ffn_gate_inp.weight", (int64_t)NE * H, L.router_off, true, NE, H)) return false;
            if (idx.has_tensor(bp + "exp_probs_b.bias")) {
                L.has_router_bias = true;
                if (!push_misc_f32(bp + "exp_probs_b.bias", NE, L.router_bias_off)) return false;
            }
            if (SI > 0 && idx.has_tensor(bp + "ffn_up_shexp.weight") && idx.has_tensor(bp + "ffn_down_shexp.weight")) {
                L.has_shared_expert = true;
                queue_mat(bp + "ffn_up_shexp.weight",   SI, H, &L.shexp_up_bf16,   &L.shexp_up_q,   true);
                queue_mat(bp + "ffn_down_shexp.weight", H, SI, &L.shexp_down_bf16, &L.shexp_down_q, true);
            }
            moe_layer_indices.push_back(p);
        } else if (L.kind == '*') {
            queue_mat(bp + "attn_q.weight",      q_dim,  H,     &L.wq_bf16, &L.wq_q);
            queue_mat(bp + "attn_k.weight",      kv_dim, H,     &L.wk_bf16, &L.wk_q);
            queue_mat(bp + "attn_v.weight",      kv_dim, H,     &L.wv_bf16, &L.wv_q);
            queue_mat(bp + "attn_output.weight", H,      q_dim, &L.wo_bf16, &L.wo_q);
        } else if (L.kind == 'M') {
            queue_mat(bp + "attn_q.weight",    kd,        H,  &L.gq_bf16,   &L.gq_q);
            queue_mat(bp + "attn_k.weight",    m_hh * kd, H,  &L.gk_bf16,   &L.gk_q);
            queue_mat(bp + "attn_v.weight",    m_hh * vd, H,  &L.gv_bf16,   &L.gv_q);
            queue_mat(bp + "attn_gate.weight", vd,        H,  &L.gz_bf16,   &L.gz_q);
            queue_mat(bp + "ssm_alpha.weight", hv,        H,  &L.ga_bf16,   &L.ga_q);
            queue_mat(bp + "ssm_beta.weight",  m_hh * hv, H,  &L.gb_bf16,   &L.gb_q);
            queue_mat(bp + "ssm_out.weight",   H,         vd, &L.gout_bf16, &L.gout_q);
            if (!push_misc_f32(bp + "ssm_a",             hv,             L.ssm_a_off))    return false;
            if (!push_misc_f32(bp + "ssm_dt.bias",       hv,             L.dt_bias_off))  return false;
            if (!push_misc_f32(bp + "ssm_conv1d.weight", cd * C.lin_conv, L.conv1d_off))  return false;
            if (!push_misc_f32(bp + "ssm_norm.weight",   vd,             L.ssm_norm_off)) return false;
        }
    }

    if (!loras.empty()) {
        for (int p = C.dory_n_input; p < C.num_hidden_layers; ++p) {
            const std::string bp = "blk." + std::to_string(p) + ".";
            auto& ch = D.cond_host[(size_t)p];
            auto apply_ch = [&](const std::string& nm, std::vector<float>& w, int M) {
                for (int m = 0; m < M; ++m) loras.apply_row_gguf(nm, m, nc, w.data() + (size_t)m * (size_t)nc);
            };
            apply_ch(bp + "loop_gamma.weight",        ch.gamma_w, H);
            apply_ch(bp + "loop_beta.weight",         ch.beta_w,  H);
            apply_ch(bp + "loop_gate.weight",         ch.gate_w,  H);
            if (R > 0 && !ch.agate_w.empty())
                apply_ch(bp + "loop_adapter_gate.weight", ch.agate_w, R);
        }
        printf("[OROCHI DORY2 LORA] Fused %zu adapter(s) directly into Dory2 weights (%zu matched).\n",
               lora_raw_specs.size(), loras.matrices.size());
        fflush(stdout);
    }

    // 4. Multi-slab packers (every slab strictly <= slab_cap < 4 GiB Vulkan SSBO limit!)

    // 4a. Pack BF16 matrices (trunk if trunk_fmt==0, plus MoE experts if moe_exp_fmt==0)
    struct Bf16Alloc {
        std::vector<uint64_t> sizes;
        int alloc(uint64_t bytes, uint64_t& out_off) {
            bytes = (bytes + 15ULL) & ~15ULL;
            if (sizes.empty() || sizes.back() + bytes > slab_cap_v) sizes.push_back(0ULL);
            out_off = sizes.back();
            sizes.back() += bytes;
            return (int)sizes.size() - 1;
        }
        uint64_t slab_cap_v = 0;
    };
    Bf16Alloc bf_alloc{ {}, slab_cap };
    std::vector<int> mat_bf_slab;
    std::vector<uint64_t> mat_bf_off;
    if (D.trunk_fmt == 0) {
        mat_bf_slab.resize(pms.size(), -1);
        mat_bf_off.resize(pms.size(), 0ULL);
        for (size_t i = 0; i < pms.size(); ++i) {
            uint64_t bytes = (uint64_t)pms[i].M * (uint64_t)pms[i].K * 2ULL;
            mat_bf_slab[i] = bf_alloc.alloc(bytes, mat_bf_off[i]);
        }
    }
    if (C.is_moe && D.moe_exp_fmt == 0) {
        for (int p : moe_layer_indices) {
            auto& L = D.layers[(size_t)p];
            L.exp_up_bf16.resize((size_t)NE);
            L.exp_down_bf16.resize((size_t)NE);
            for (int e = 0; e < NE; ++e) {
                uint64_t uo = 0, doff = 0;
                int us = bf_alloc.alloc((uint64_t)MI * (uint64_t)H * 2ULL, uo);
                int ds = bf_alloc.alloc((uint64_t)H * (uint64_t)MI * 2ULL, doff);
                L.exp_up_bf16[(size_t)e]   = JitPackedModel::Bf16Mat{uo >> 2,   us, MI, H};
                L.exp_down_bf16[(size_t)e] = JitPackedModel::Bf16Mat{doff >> 2, ds, H, MI};
            }
        }
    }
    if (!bf_alloc.sizes.empty()) {
        D.bf16_slabs.resize(bf_alloc.sizes.size());
        for (size_t s = 0; s < bf_alloc.sizes.size(); ++s) {
            D.bf16_slabs[s].resize(std::max<size_t>(256ULL, (size_t)bf_alloc.sizes[s]));
        }
        if (D.trunk_fmt == 0) {
            for (size_t i = 0; i < pms.size(); ++i) {
                auto& pm = pms[i];
                std::vector<uint8_t> raw;
                GgufTensor gt;
                if (!read_gguf_tensor_raw(idx, pm.name, raw, gt)) return false;
                if (gt.ndims < 2 || gt.dims[0] != (uint64_t)pm.K || gt.dims[1] != (uint64_t)pm.M) {
                    fprintf(stderr, "[OROCHI DORY2 ERR] Shape mismatch on '%s': got [%llu,%llu] expect [%d,%d]\n",
                            pm.name.c_str(), (unsigned long long)gt.dims[0], (unsigned long long)gt.dims[1], pm.K, pm.M);
                    return false;
                }
                uint16_t* dst = (uint16_t*)(D.bf16_slabs[(size_t)mat_bf_slab[i]].data() + mat_bf_off[i]);
                if (gt.type == GGML_BF16 && loras.empty()) {
                    std::memcpy(dst, raw.data(), (size_t)pm.M * (size_t)pm.K * 2ULL);
                } else {
                    std::vector<float> tmp;
                    if (!decode_ggml_buffer_to_f32(raw.data(), gt.type, pm.M, pm.K, tmp)) return false;
                    if (!loras.empty()) {
                        for (int m = 0; m < pm.M; ++m)
                            loras.apply_row_gguf(pm.name, m, pm.K, tmp.data() + (size_t)m * (size_t)pm.K);
                    }
                    for (size_t j = 0; j < tmp.size(); ++j) dst[j] = f32_to_bf16(tmp[j]);
                }
                pm.bf16_dst->slab_id = mat_bf_slab[i];
                pm.bf16_dst->off_u32 = mat_bf_off[i] >> 2;
                pm.bf16_dst->M = pm.M;
                pm.bf16_dst->K = pm.K;
            }
        }
        if (C.is_moe && D.moe_exp_fmt == 0) {
            std::vector<uint8_t> sraw;
            std::vector<float> tmp;
            GgufTensor gt;
            for (int p : moe_layer_indices) {
                const std::string bp = "blk." + std::to_string(p) + ".";
                auto& L = D.layers[(size_t)p];
                for (int e = 0; e < NE; ++e) {
                    if (!read_gguf_tensor_slice_raw(idx, bp + "ffn_up_exps.weight", e, MI, H, sraw, gt)) return false;
                    uint16_t* udst = (uint16_t*)(D.bf16_slabs[(size_t)L.exp_up_bf16[(size_t)e].slab_id].data() +
                                                 (L.exp_up_bf16[(size_t)e].off_u32 << 2));
                    if (gt.type == GGML_BF16) {
                        std::memcpy(udst, sraw.data(), (size_t)MI * (size_t)H * 2ULL);
                    } else {
                        if (!decode_ggml_buffer_to_f32(sraw.data(), gt.type, MI, H, tmp)) return false;
                        for (size_t j = 0; j < tmp.size(); ++j) udst[j] = f32_to_bf16(tmp[j]);
                    }
                    if (!read_gguf_tensor_slice_raw(idx, bp + "ffn_down_exps.weight", e, H, MI, sraw, gt)) return false;
                    uint16_t* ddst = (uint16_t*)(D.bf16_slabs[(size_t)L.exp_down_bf16[(size_t)e].slab_id].data() +
                                                 (L.exp_down_bf16[(size_t)e].off_u32 << 2));
                    if (gt.type == GGML_BF16) {
                        std::memcpy(ddst, sraw.data(), (size_t)H * (size_t)MI * 2ULL);
                    } else {
                        if (!decode_ggml_buffer_to_f32(sraw.data(), gt.type, H, MI, tmp)) return false;
                        for (size_t j = 0; j < tmp.size(); ++j) ddst[j] = f32_to_bf16(tmp[j]);
                    }
                }
            }
        }
    }

    // 4b. Multi-slab S8/S4 quantized packer (trunk if trunk_fmt != 0, routed experts if moe_exp_fmt != 0)
    struct QSlabPlan {
        uint64_t bytes = 0;
        uint8_t fmt = FMT_S8;
    };
    std::vector<QSlabPlan> q_plans;
    auto alloc_q = [&](uint64_t bytes, uint8_t fmt, uint64_t& out_off) -> int {
        bytes = (bytes + 15ULL) & ~15ULL;
        int found = -1;
        for (int s = (int)q_plans.size() - 1; s >= 0; --s) {
            if (q_plans[(size_t)s].fmt == fmt && q_plans[(size_t)s].bytes + bytes <= slab_cap) {
                found = s;
                break;
            }
        }
        if (found < 0) {
            found = (int)q_plans.size();
            q_plans.push_back({0ULL, fmt});
        }
        out_off = q_plans[(size_t)found].bytes;
        q_plans[(size_t)found].bytes += bytes;
        return found;
    };

    std::vector<uint8_t> mat_q_fmt;
    std::vector<int> mat_q_slab;
    std::vector<uint64_t> mat_q_off, mat_s_off;
    if (D.trunk_fmt != 0) {
        mat_q_fmt.resize(pms.size(), FMT_S8);
        mat_q_slab.resize(pms.size(), -1);
        mat_q_off.resize(pms.size(), 0ULL);
        mat_s_off.resize(pms.size(), 0ULL);
        const uint8_t trunk_q_fmt = (D.trunk_fmt == 2) ? FMT_S4 : FMT_S8;
        const uint8_t shexp_q_fmt = (D.shexp_fmt == 2) ? FMT_S4 : FMT_S8;
        for (size_t i = 0; i < pms.size(); ++i) {
            const int M = pms[i].M, K = pms[i].K;
            const uint8_t req_fmt = pms[i].is_shexp ? shexp_q_fmt : trunk_q_fmt;
            uint8_t f = (req_fmt == FMT_S4 && (K % 128) == 0) ? FMT_S4 : FMT_S8;
            mat_q_fmt[i] = f;
            uint64_t qb = (f == FMT_S8)
                        ? ((((uint64_t)M * (uint64_t)K) + 15ULL) & ~15ULL)
                        : ((((uint64_t)M * (uint64_t)(K / 2)) + 15ULL) & ~15ULL);
            uint64_t sb = (f == FMT_S8) ? s8_scale_bytes(M, K) : s4_scale_bytes(M, K);
            uint64_t off = 0;
            mat_q_slab[i] = alloc_q(qb + sb, f, off);
            mat_q_off[i] = off;
            mat_s_off[i] = off + qb;
        }
    }

    if (C.is_moe && D.moe_exp_fmt != 0) {
        const uint8_t efmt = (D.moe_exp_fmt == 2) ? FMT_S4 : FMT_S8;
        const uint64_t uq_b = (efmt == FMT_S8)
                            ? ((((uint64_t)MI * (uint64_t)H) + 15ULL) & ~15ULL)
                            : ((((uint64_t)MI * (uint64_t)(H / 2)) + 15ULL) & ~15ULL);
        const uint64_t us_b = (efmt == FMT_S8) ? s8_scale_bytes(MI, H) : s4_scale_bytes(MI, H);
        const uint64_t dq_b = (efmt == FMT_S8)
                            ? ((((uint64_t)H * (uint64_t)MI) + 15ULL) & ~15ULL)
                            : ((((uint64_t)H * (uint64_t)(MI / 2)) + 15ULL) & ~15ULL);
        const uint64_t ds_b = (efmt == FMT_S8) ? s8_scale_bytes(H, MI) : s4_scale_bytes(H, MI);
        D.exp_off_uq = 0ULL;
        D.exp_off_us = uq_b;
        D.exp_off_dq = uq_b + us_b;
        D.exp_off_ds = uq_b + us_b + dq_b;
        D.exp_one_bytes = (D.exp_off_ds + ds_b + 15ULL) & ~15ULL;
        const uint64_t layer_exp_bytes = (uint64_t)NE * D.exp_one_bytes;
        if (layer_exp_bytes > slab_cap) {
            fprintf(stderr, "[OROCHI DORY2 ERR] Single MoE layer experts (%.2f GiB) exceed max slab (%.2f GiB)\n",
                    (double)layer_exp_bytes / 1073741824.0, (double)slab_cap / 1073741824.0);
            return false;
        }
        for (int p : moe_layer_indices) {
            auto& L = D.layers[(size_t)p];
            L.exp_fmt = efmt;
            L.exp_slab_id = alloc_q(layer_exp_bytes, efmt, L.exp_base_off);
        }
    }

    if (!q_plans.empty()) {
        D.q_slabs.resize(q_plans.size());
        D.q_slab_fmt.resize(q_plans.size());
        for (size_t s = 0; s < q_plans.size(); ++s) {
            D.q_slabs[s].resize(std::max<size_t>(256ULL, (size_t)q_plans[s].bytes));
            D.q_slab_fmt[s] = q_plans[s].fmt;
        }
        std::vector<float> tmp;
        if (D.trunk_fmt != 0) {
            for (size_t i = 0; i < pms.size(); ++i) {
                const int M = pms[i].M, K = pms[i].K;
                if (!read_gguf_tensor_f32(idx, pms[i].name, tmp, (int64_t)M * K)) return false;
                if (!loras.empty()) {
                    for (int m = 0; m < M; ++m)
                        loras.apply_row_gguf(pms[i].name, m, K, tmp.data() + (size_t)m * (size_t)K);
                }
                uint8_t* sp = D.q_slabs[(size_t)mat_q_slab[i]].data();
                quant_f32_mat_to_slab(tmp.data(), M, K, mat_q_fmt[i], sp + mat_q_off[i], sp + mat_s_off[i]);
                *pms[i].q_dst = S4Matrix{M, K, mat_q_off[i], mat_s_off[i], mat_q_slab[i], mat_q_fmt[i]};
            }
        }
        if (C.is_moe && D.moe_exp_fmt != 0) {
            std::vector<uint8_t> sraw;
            GgufTensor gt;
            for (int p : moe_layer_indices) {
                const std::string bp = "blk." + std::to_string(p) + ".";
                auto& L = D.layers[(size_t)p];
                uint8_t* sp = D.q_slabs[(size_t)L.exp_slab_id].data();
                for (int e = 0; e < NE; ++e) {
                    uint64_t eb = L.exp_base_off + (uint64_t)e * D.exp_one_bytes;
                    if (!read_gguf_tensor_slice_raw(idx, bp + "ffn_up_exps.weight", e, MI, H, sraw, gt)) return false;
                    if (!decode_ggml_buffer_to_f32(sraw.data(), gt.type, MI, H, tmp)) return false;
                    quant_f32_mat_to_slab(tmp.data(), MI, H, L.exp_fmt, sp + eb + D.exp_off_uq, sp + eb + D.exp_off_us);

                    if (!read_gguf_tensor_slice_raw(idx, bp + "ffn_down_exps.weight", e, H, MI, sraw, gt)) return false;
                    if (!decode_ggml_buffer_to_f32(sraw.data(), gt.type, H, MI, tmp)) return false;
                    quant_f32_mat_to_slab(tmp.data(), H, MI, L.exp_fmt, sp + eb + D.exp_off_dq, sp + eb + D.exp_off_ds);
                }
            }
        }
    }

    uint64_t tot_bf = 0, tot_q = 0;
    for (const auto& sl : D.bf16_slabs) tot_bf += sl.size();
    for (const auto& sl : D.q_slabs)    tot_q  += sl.size();
    out.jit_compress_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto fmt_str = [](uint8_t f) -> const char* { return (f == 0) ? "BF16" : ((f == 1) ? "S8" : "S4"); };
    if (C.is_moe) {
        printf("[OROCHI DORY2-MOE] Loaded trunk=%s shexp=%s exp=%s: %zu trunk mats + %zu MoE layers (%dE top-%d, MI=%d, SI=%d) | "
               "BF16=%.2f GiB (%zu slab) + Q=%.2f GiB (%zu slab) | K=%d/%d kv=%s in %.2fs\n",
               fmt_str(D.trunk_fmt), fmt_str(D.shexp_fmt), fmt_str(D.moe_exp_fmt), pms.size(), moe_layer_indices.size(),
               NE, C.num_experts_per_tok, MI, SI,
               (double)tot_bf / 1073741824.0, D.bf16_slabs.size(),
               (double)tot_q / 1073741824.0, D.q_slabs.size(),
               C.dory_num_loops, C.dory_max_loops,
               C.dory_kv_last_loop ? "last_loop" : "per_loop", out.jit_compress_sec);
    } else {
        printf("[OROCHI DORY2] Loaded %s: %zu matrices across %zu slab(s) (%.2f GiB), %zu F32 misc, K=%d (max %d), kv=%s in %.2fs\n",
               fmt_str(D.trunk_fmt), pms.size(),
               D.bf16_mode ? D.bf16_slabs.size() : D.q_slabs.size(),
               (double)(tot_bf + tot_q) / 1073741824.0,
               out.misc_f32.size(), C.dory_num_loops, C.dory_max_loops,
               C.dory_kv_last_loop ? "last_loop" : "per_loop", out.jit_compress_sec);
    }
    fflush(stdout);
    if (use_cache && dory_fp_ok && !dory_cache_path.empty()) {
        try_save_dory2_cache(dory_cache_path, dory_fp, slab_cap, out);
    }
    return true;
}

} // namespace gguf
