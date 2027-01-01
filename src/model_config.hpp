#pragma once
// model_config.hpp — Zero-dependency dynamic Hugging Face config.json parser (Pure C++17)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace orochi {

struct ModelConfig {
    std::string model_type;
    int hidden_size = 0;
    int num_hidden_layers = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int rot_dim = 0;
    int intermediate_size = 0;
    int vocab_size = 0;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    float partial_rotary_factor = 1.0f;
    bool tie_word_embeddings = false;
    bool supports_thinking = false;
    bool one_plus_w_norm = false; // true for Gemma 2/3 & Qwen3.5; false for Gemma 4 / Llama / Mistral / Qwen2/3
    bool has_qkv_bias = false;
    bool has_qk_norm = false;
    bool has_q_gate = false;      // true for Qwen3.5 full attn (q_proj outputs [n_q, 2*D])
    bool has_deltanet = false;    // true for Qwen3.5 hybrid DeltaNet + Full Attn
    bool deltanet_tiled_v = false;// true for GGUF tiled V-head broadcast order (hv % n_k_heads)
    bool use_gelu = false;        // true for GeGLU (gelu_pytorch_tanh / gelu_new / gelu: Gemma 2/3/4, etc.)
    bool has_post_norms = false;  // true for 4-norm sandwich (post_attention + pre_ff + post_ff)
    bool has_v_norm = false;      // true for parameterless V RMSNorm (Gemma 4)
    bool attention_k_eq_v = false;// true for Gemma 4 global layers (no v_proj: K == V)
    bool has_layer_scalar = false;// true for per-layer residual scalar (Gemma 4)
    float embed_scale = 1.0f;     // sqrt(H) for Gemma 2/3/4, 1.0 otherwise
    bool  embed_rms_norm = false; // weightless RMSNorm on token embeddings (Muse Glimmer)
    bool  global_no_rope = false; // NoPE on global full-attention layers (Muse Glimmer)
    float post_norm_eps = 0.0f;   // post-attn/post-ffn RMSNorm eps (1e-8 for Muse Glimmer; 0 -> rms_norm_eps)
    float logit_scale = 1.0f;     // output logit multiplier before softcapping (0.196116 for Muse Glimmer)
    float final_logit_softcapping = 0.0f; // 30.0 for Gemma 4, 20.0 for Muse Glimmer, 0.0 disabled
    float default_temp = 0.0f;    // optional model-recommended sampling defaults from GGUF metadata
    float default_top_p = 0.0f;
    int   default_top_k = 0;
    float attn_scale_override = 0.0f;     // 1.0 for Gemma 4, 0.0 -> 1/sqrt(head_dim)
    int sliding_window = 0;               // 1024 for Gemma 4 sliding layers, 0 disabled
    int global_head_dim = 0;              // 512 for Gemma 4 global layers (0 -> same as head_dim)
    int num_global_key_value_heads = 0;   // 4 for Gemma 4 global layers (0 -> same as num_key_value_heads)
    float global_rope_theta = 0.0f;
    float global_partial_rotary_factor = 1.0f;
    bool global_rope_proportional = false;
    std::vector<uint8_t> layer_is_sliding; // [L]: 1 = sliding_attention, 0 = full_attention
    int full_attention_interval = 1;
    int lin_nk = 0, lin_nv = 0, lin_kd = 128, lin_vd = 128, lin_conv = 4;
    int n_lin_layers = 0, n_full_layers = 0;

    // Qwen4-exp (NextN/MTP clamp, M-RoPE, Hyper-Connections, Sparse Indexer, PLE)
    int total_block_count = 0;
    int nextn_predict_layers = 0;
    bool has_mrope = false;
    int mrope_sections[4] = {0, 0, 0, 0};
    bool has_hc = false;
    int n_hc = 0;
    int hc_low_rank = 0;
    int hc_width() const { return (has_hc && n_hc > 0) ? (n_hc * hidden_size) : hidden_size; }
    bool has_sparse_indexer = false;
    int indexer_head_count = 0;
    int indexer_key_length = 0;
    int indexer_top_k = 0;
    int indexer_compress_ratio = 0;
    bool has_ple = false;
    int ple_dim = 0;
    int ple_ngram_size = 0;
    int ple_heads_per_ngram = 0;
    int ple_num_heads = 0;
    int ple_conv_kernel = 0;
    int ple_eos_token_id = -1;
    std::vector<int> ple_layers;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;
    int pad_token_id = -1;
    int image_token_id = -1;
    bool is_ple_layer(int li) const {
        if (!has_ple) return false;
        for (int pl : ple_layers) if (pl == li) return true;
        return false;
    }

    // Mixture-of-Experts fields (Qwen3.5-35B-A3B, Qwen3-30B-A3B, GLM-4.5-Air, Mixtral, Nemotron-H MoE, etc.)
    bool is_moe = false;
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int moe_intermediate_size = 0;
    int moe_intermediate_raw = 0;  // unpadded GGUF expert FFN width (e.g. 1856 -> padded 1920 for S4 K%128==0)
    int shared_expert_intermediate_size = 0;
    int first_k_dense_replace = 0;
    bool use_sigmoid_router = false;
    bool norm_topk_prob = true;
    float routed_scaling_factor = 1.0f;
    bool use_relu2 = false;        // non-gated ReLU^2(x) = max(0,x)^2 MLP/MoE (Nemotron-H)
    bool moe_non_gated = false;    // routed & shared experts have ONLY up + down (no gate matrix)

    // Hybrid Mamba-2 SSM + single-sublayer block topology (Nemotron-H / Nemotron-Cascade-3 `nemotron_h_moe`)
    enum LayerKind : uint8_t {
        LAYER_STD_TRANSFORMER = 0, // standard Attn/DeltaNet + FFN/MoE block
        LAYER_MAMBA2          = 1, // single-sublayer Mamba-2 SSM ('M')
        LAYER_ATTN_ONLY       = 2, // single-sublayer NoPE/GQA Attention ('*')
        LAYER_MOE_ONLY        = 3, // single-sublayer MoE/MLP ('E')
        LAYER_GDP             = 4, // single-sublayer Gated DeltaProduct ('M' in Dory2)
    };
    bool is_nemotron_h = false;
    bool has_mamba2 = false;
    int mamba_d_inner = 0;
    int mamba_d_state = 128;
    int mamba_n_head = 0;
    int mamba_head_dim = 64;
    int mamba_n_group = 8;
    int mamba_d_conv = 4;
    int n_mamba2_layers = 0;
    int n_moe_only_layers = 0;
    std::vector<uint8_t> layer_kind; // [num_hidden_layers] LayerKind (empty for standard models)

    // Looped Hybrid Gated DeltaProduct (NVIDIA-Nemotron-Labs-Dory2.0-4B `dory2`)
    bool is_dory2 = false;
    bool has_gdp = false;
    int dory_n_input = 0;
    int dory_n_recurrent = 0;
    int dory_n_output = 0;
    int dory_num_loops = 2;       // active runtime loop count K in [1..dory_max_loops]
    int dory_gguf_num_loops = 4;  // default value recorded in GGUF metadata
    int dory_max_loops = 4;       // loop_conditioning_max_loops
    int dory_cond_dim = 256;      // loop_conditioning_hidden_size
    int dory_adapter_rank = 256;  // loop_adapter_rank
    bool dory_input_mixing = true;
    bool dory_kv_last_loop = true; // true = share KV across loops on recurrent attn layers (2.5x less KV @ K=4)
    int dory_m_hh = 3;             // linear_num_householder (Householder sub-steps per token)
    float dory_router_norm_eps = 6.103515625e-5f; // 2^-14 matches shaders/relu2_moe_ops.comp
    bool dory_has_shared_expert = false;
    std::string dory_layer_pattern; // physical pattern [num_hidden_layers]: 'M'=GDP, '-'=ReLU^2 MLP, 'E'=ReLU^2 Sparse MoE, '*'=NoPE GQA

    int dory_conv_dim() const {
        return dory_m_hh * lin_nv * lin_vd + (dory_m_hh + 1) * lin_nk * lin_kd;
    }
    int dory_virt_layers() const {
        if (!is_dory2) return num_hidden_layers;
        return dory_n_input + dory_n_recurrent * dory_num_loops + dory_n_output;
    }
    int dory_phys_layer(int virt_il) const {
        if (!is_dory2) return virt_il;
        if (virt_il < dory_n_input) return virt_il;
        int rec_span = dory_n_recurrent * dory_num_loops;
        if (virt_il < dory_n_input + rec_span) {
            return dory_n_input + ((virt_il - dory_n_input) % std::max(1, dory_n_recurrent));
        }
        return dory_n_input + dory_n_recurrent + (virt_il - dory_n_input - rec_span);
    }
    int dory_loop_idx(int virt_il) const {
        if (!is_dory2 || virt_il < dory_n_input) return -1;
        int rec_span = dory_n_recurrent * dory_num_loops;
        if (virt_il < dory_n_input + rec_span) {
            return (virt_il - dory_n_input) / std::max(1, dory_n_recurrent);
        }
        return dory_num_loops; // output block uses final loop conditioning c_{K-1}
    }
    int dory_gdp_virt_count(int loops_override = -1) const {
        if (!is_dory2) return 0;
        int K = (loops_override > 0) ? loops_override : dory_num_loops;
        int n_in = 0, n_rec = 0, n_out = 0;
        for (int p = 0; p < (int)dory_layer_pattern.size(); ++p) {
            if (dory_layer_pattern[p] != 'M') continue;
            if (p < dory_n_input) ++n_in;
            else if (p < dory_n_input + dory_n_recurrent) ++n_rec;
            else ++n_out;
        }
        return n_in + n_rec * K + n_out;
    }
    int dory_kv_slot_count() const {
        return dory_kv_last_loop ? num_hidden_layers : (dory_n_input + dory_n_recurrent * dory_max_loops + dory_n_output);
    }
    int dory_kv_slot(int virt_il) const {
        if (dory_kv_last_loop) return dory_phys_layer(virt_il);
        int rec_span = dory_n_recurrent * dory_num_loops;
        if (virt_il < dory_n_input + rec_span) return virt_il;
        return dory_n_input + dory_n_recurrent * dory_max_loops + (virt_il - dory_n_input - rec_span);
    }
    bool dory_is_gdp_phys(int p) const {
        return is_dory2 && p >= 0 && p < (int)dory_layer_pattern.size() && dory_layer_pattern[p] == 'M';
    }
    bool dory_is_attn_phys(int p) const {
        return is_dory2 && p >= 0 && p < (int)dory_layer_pattern.size() && dory_layer_pattern[p] == '*';
    }
    bool dory_is_mlp_phys(int p) const {
        return is_dory2 && p >= 0 && p < (int)dory_layer_pattern.size() && dory_layer_pattern[p] == '-';
    }
    bool dory_is_moe_phys(int p) const {
        return is_dory2 && p >= 0 && p < (int)dory_layer_pattern.size() && dory_layer_pattern[p] == 'E';
    }

    int mamba_conv_dim() const { return mamba_d_inner + 2 * mamba_n_group * mamba_d_state; }
    int mamba_in_proj_dim() const { return 2 * mamba_d_inner + 2 * mamba_n_group * mamba_d_state + mamba_n_head; }
    uint8_t get_layer_kind(int li) const {
        return (li >= 0 && li < (int)layer_kind.size()) ? layer_kind[(size_t)li] : (uint8_t)LAYER_STD_TRANSFORMER;
    }
    bool is_mamba2_layer(int li) const { return get_layer_kind(li) == LAYER_MAMBA2; }
    bool is_attn_only_layer(int li) const { return get_layer_kind(li) == LAYER_ATTN_ONLY; }
    bool is_moe_only_layer(int li) const { return get_layer_kind(li) == LAYER_MOE_ONLY; }
    bool is_gdp_layer(int li) const { return get_layer_kind(li) == LAYER_GDP; }
    bool has_kv_cache_layer(int li) const {
        if (is_dory2) return dory_is_attn_phys(li);
        if (is_nemotron_h) return is_attn_only_layer(li);
        return !is_linear_layer(li);
    }
    bool is_moe_layer(int li) const {
        if (is_dory2) return dory_is_moe_phys(li);
        if (is_nemotron_h) return is_moe_only_layer(li);
        return is_moe && (li >= first_k_dense_replace);
    }
    std::vector<int> eos_token_ids;
    int bos_token_id = -1;

    // Decision-model & YaRN / Llama-4 scaling fields (Nemotron-3.5-Decision-8B / Ministral3 / etc.)
    bool is_causal = true;
    bool is_decision_model = false;
    std::string rope_type = "default";
    float yarn_factor = 1.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    int   yarn_orig_max_pos = 16384;
    float yarn_mscale = 1.0f;
    float yarn_mscale_all_dim = 1.0f;
    float llama_4_scaling_beta = 0.0f;
    bool  yarn_truncate = true;

    // Parsed from decision.json (when present)
    int readout_token_id = 100;
    int state_end_token_id = -1;
    std::string decision_attention_layout = "state_sees_own_question";
    float dec_temp_choice = 1.0f;
    float dec_temp_score  = 1.0f;
    float dec_temp_noul   = 1.0f;
    std::vector<std::string> dec_labels_choice;
    std::vector<std::string> dec_labels_score;
    std::vector<std::string> dec_labels_noul;

    static std::vector<std::string> get_str_list(const std::string& js, const char* key, size_t start = 0) {
        std::vector<std::string> out;
        size_t vp = 0;
        if (!find_key(js, key, vp, start) || js[vp] != '[') return out;
        size_t p = vp + 1;
        while (p < js.size() && js[p] != ']') {
            while (p < js.size() && (js[p] == ' ' || js[p] == ',' || js[p] == '\n' || js[p] == '\r' || js[p] == '\t')) ++p;
            if (p < js.size() && js[p] == '"') {
                size_t e = js.find('"', p + 1);
                if (e == std::string::npos) break;
                out.push_back(js.substr(p + 1, e - p - 1));
                p = e + 1;
            } else if (p < js.size() && js[p] != ']') {
                ++p;
            }
        }
        return out;
    }

    bool is_linear_layer(int li) const {
        return has_deltanet && full_attention_interval > 1 && ((li % full_attention_interval) != (full_attention_interval - 1));
    }
    bool is_sliding_layer(int li) const {
        return (li >= 0 && li < (int)layer_is_sliding.size()) ? (layer_is_sliding[li] != 0) : false;
    }
    int layer_head_dim(int li) const {
        return (global_head_dim > 0 && !is_sliding_layer(li)) ? global_head_dim : head_dim;
    }
    int layer_n_kv(int li) const {
        return (num_global_key_value_heads > 0 && !is_sliding_layer(li)) ? num_global_key_value_heads : num_key_value_heads;
    }
    bool layer_k_eq_v(int li) const {
        return attention_k_eq_v && !is_sliding_layer(li);
    }
    float layer_rope_theta(int li) const {
        return (global_rope_theta > 0.0f && !is_sliding_layer(li)) ? global_rope_theta : rope_theta;
    }
    int layer_rot_dim(int li) const {
        if (is_nemotron_h || is_dory2) return 0; // Pure NoPE attention verified in llama.cpp nemotron-h.cpp / dory2.cpp
        if (global_no_rope && !is_sliding_layer(li)) return 0;
        int d = layer_head_dim(li);
        float pf = (global_rope_theta > 0.0f && !is_sliding_layer(li)) ? global_partial_rotary_factor : partial_rotary_factor;
        int rd = (int)std::round((double)d * (double)pf);
        return (rd <= 0 || rd > d) ? d : rd;
    }
    bool layer_rope_prop(int li) const {
        return global_rope_proportional && !is_sliding_layer(li);
    }
    int max_head_dim() const { return std::max(head_dim, global_head_dim); }
    int max_q_dim() const { return num_attention_heads * max_head_dim(); }
    int max_kv_dim() const {
        int d_gl = (global_head_dim > 0) ? global_head_dim : head_dim;
        int nk_gl = (num_global_key_value_heads > 0) ? num_global_key_value_heads : num_key_value_heads;
        return std::max(num_key_value_heads * head_dim, nk_gl * d_gl);
    }

    static std::string read_file_str(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return "";
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }

    static bool find_key(const std::string& js, const char* key, size_t& val_pos, size_t start = 0) {
        std::string pat = std::string("\"") + key + "\"";
        size_t pos = start;
        while ((pos = js.find(pat, pos)) != std::string::npos) {
            size_t c = pos + pat.size();
            while (c < js.size() && (js[c] == ' ' || js[c] == '\t' || js[c] == '\n' || js[c] == '\r')) ++c;
            if (c < js.size() && js[c] == ':') {
                ++c;
                while (c < js.size() && (js[c] == ' ' || js[c] == '\t' || js[c] == '\n' || js[c] == '\r')) ++c;
                val_pos = c;
                return true;
            }
            pos += pat.size();
        }
        return false;
    }

    static int get_int(const std::string& js, const char* key, int def, size_t start = 0) {
        size_t vp = 0;
        if (!find_key(js, key, vp, start)) return def;
        if (js[vp] == 'n') return def; // null
        return (int)std::strtol(js.c_str() + vp, nullptr, 10);
    }

    static double get_double(const std::string& js, const char* key, double def, size_t start = 0) {
        size_t vp = 0;
        if (!find_key(js, key, vp, start)) return def;
        if (js[vp] == 'n') return def;
        return std::strtod(js.c_str() + vp, nullptr);
    }

    static bool get_bool(const std::string& js, const char* key, bool def, size_t start = 0) {
        size_t vp = 0;
        if (!find_key(js, key, vp, start)) return def;
        if (js.compare(vp, 4, "true") == 0) return true;
        if (js.compare(vp, 5, "false") == 0) return false;
        return def;
    }

    static std::string get_str(const std::string& js, const char* key, const std::string& def, size_t start = 0) {
        size_t vp = 0;
        if (!find_key(js, key, vp, start) || js[vp] != '"') return def;
        size_t e = js.find('"', vp + 1);
        return (e == std::string::npos) ? def : js.substr(vp + 1, e - vp - 1);
    }

    static std::vector<int> get_int_or_list(const std::string& js, const char* key, size_t start = 0) {
        std::vector<int> out;
        size_t vp = 0;
        if (!find_key(js, key, vp, start)) return out;
        if (js[vp] == '[') {
            size_t p = vp + 1;
            while (p < js.size() && js[p] != ']') {
                while (p < js.size() && (js[p] == ' ' || js[p] == ',' || js[p] == '\n' || js[p] == '\r' || js[p] == '\t')) ++p;
                if (p < js.size() && js[p] != ']') {
                    char* endp = nullptr;
                    long v = std::strtol(js.c_str() + p, &endp, 10);
                    if (endp == js.c_str() + p) break;
                    out.push_back((int)v);
                    p = (size_t)(endp - js.c_str());
                }
            }
        } else if (js[vp] != 'n') {
            out.push_back((int)std::strtol(js.c_str() + vp, nullptr, 10));
        }
        return out;
    }

    bool load(const std::string& model_dir) {
        std::string js = read_file_str(model_dir + "/config.json");
        if (js.empty()) {
            fprintf(stderr, "[OROCHI ERR] Missing %s/config.json\n", model_dir.c_str());
            return false;
        }
        size_t base = 0;
        size_t tc = 0;
        if (find_key(js, "text_config", tc)) base = tc;

        model_type          = get_str(js, "model_type", "llama", base);
        hidden_size         = get_int(js, "hidden_size", 0, base);
        num_hidden_layers   = get_int(js, "num_hidden_layers", 0, base);
        num_attention_heads = get_int(js, "num_attention_heads", 0, base);
        num_key_value_heads = get_int(js, "num_key_value_heads", num_attention_heads, base);
        intermediate_size   = get_int(js, "intermediate_size", 0, base);
        vocab_size          = get_int(js, "vocab_size", 0, base);
        rms_norm_eps        = (float)get_double(js, "rms_norm_eps", get_double(js, "norm_eps", get_double(js, "layer_norm_epsilon", 1e-6, base), base), base);
        size_t rp = base;
        bool has_rp = find_key(js, "rope_parameters", rp, base);
        rope_theta            = (float)get_double(js, "rope_theta", (float)get_double(js, "rope_theta", 1000000.0, base), rp);
        partial_rotary_factor = (float)get_double(js, "partial_rotary_factor", (float)get_double(js, "partial_rotary_factor", 1.0, base), rp);
        if (has_rp) {
            // Check nested per-attention-type rope_parameters (e.g. Gemma 4: sliding_attention + full_attention)
            size_t rp_sl = 0, rp_gl = 0;
            bool has_rp_sl = find_key(js, "sliding_attention", rp_sl, rp);
            bool has_rp_gl = find_key(js, "full_attention",    rp_gl, rp);
            if (has_rp_sl || has_rp_gl) {
                if (has_rp_sl) {
                    rope_theta = (float)get_double(js, "rope_theta", 10000.0, rp_sl);
                    partial_rotary_factor = (float)get_double(js, "partial_rotary_factor", 1.0, rp_sl);
                }
                if (has_rp_gl) {
                    global_rope_theta = (float)get_double(js, "rope_theta", 1000000.0, rp_gl);
                    global_partial_rotary_factor = (float)get_double(js, "partial_rotary_factor", 1.0, rp_gl);
                    std::string grt = get_str(js, "rope_type", "default", rp_gl);
                    global_rope_proportional = (grt == "proportional");
                }
            } else {
                rope_type            = get_str(js, "rope_type", "default", rp);
                yarn_factor          = (float)get_double(js, "factor", 1.0, rp);
                yarn_beta_fast       = (float)get_double(js, "beta_fast", 32.0, rp);
                yarn_beta_slow       = (float)get_double(js, "beta_slow", 1.0, rp);
                yarn_orig_max_pos    = get_int(js, "original_max_position_embeddings", 16384, rp);
                yarn_mscale          = (float)get_double(js, "mscale", 1.0, rp);
                yarn_mscale_all_dim  = (float)get_double(js, "mscale_all_dim", 1.0, rp);
                llama_4_scaling_beta = (float)get_double(js, "llama_4_scaling_beta", 0.0, rp);
                yarn_truncate        = get_bool(js, "truncate", true, rp);
            }
        }
        // Universal Transformer fields (Gemma 2/3/4, Mistral, Llama, Qwen, DeepSeek)
        std::string hact = get_str(js, "hidden_activation", get_str(js, "hidden_act", "silu", base), base);
        use_gelu = (hact.find("gelu") != std::string::npos);
        final_logit_softcapping    = (float)get_double(js, "final_logit_softcapping", 0.0, base);
        sliding_window             = get_int(js, "sliding_window", 0, base);
        global_head_dim            = get_int(js, "global_head_dim", 0, base);
        num_global_key_value_heads = get_int(js, "num_global_key_value_heads", 0, base);
        attention_k_eq_v           = get_bool(js, "attention_k_eq_v", false, base);
        {
            auto lt = get_str_list(js, "layer_types", base);
            if ((int)lt.size() == num_hidden_layers) {
                layer_is_sliding.assign(num_hidden_layers, 0);
                for (int li = 0; li < num_hidden_layers; ++li)
                    layer_is_sliding[li] = (lt[li] == "sliding_attention") ? 1 : 0;
            }
        }
        is_causal           = get_bool(js, "is_causal", true, base);
        is_decision_model   = (!is_causal) || (js.find("ForDecision") != std::string::npos);
        tie_word_embeddings = get_bool(js, "tie_word_embeddings", false, base);
        if (!tie_word_embeddings) tie_word_embeddings = get_bool(js, "tie_word_embeddings", false, 0);
        head_dim            = get_int(js, "head_dim", 0, base);
        if (head_dim <= 0 && num_attention_heads > 0) head_dim = hidden_size / num_attention_heads;
        rot_dim = (int)std::round(head_dim * partial_rotary_factor);
        if (rot_dim <= 0 || rot_dim > head_dim) rot_dim = head_dim;

        // Hybrid DeltaNet fields (Qwen3.5 family)
        lin_nk = get_int(js, "linear_num_key_heads", 0, base);
        lin_nv = get_int(js, "linear_num_value_heads", 0, base);
        lin_kd = get_int(js, "linear_key_head_dim", 128, base);
        lin_vd = get_int(js, "linear_value_head_dim", 128, base);
        lin_conv = get_int(js, "linear_conv_kernel_dim", 4, base);
        full_attention_interval = get_int(js, "full_attention_interval", 1, base);
        has_deltanet = (lin_nk > 0 && lin_nv > 0 && full_attention_interval > 1);
        n_lin_layers = 0; n_full_layers = 0;
        for (int li = 0; li < num_hidden_layers; ++li) {
            if (is_linear_layer(li)) n_lin_layers++; else n_full_layers++;
        }

        // MoE fields (Qwen3.5-MoE, Qwen3-MoE, GLM-4.5-Air, DeepSeek, Mixtral, etc.)
        num_experts = get_int(js, "num_experts",
                              get_int(js, "num_local_experts",
                                      get_int(js, "n_routed_experts", 0, base), base), base);
        num_experts_per_tok = get_int(js, "num_experts_per_tok", 2, base);
        moe_intermediate_size = get_int(js, "moe_intermediate_size", 0, base);
        shared_expert_intermediate_size = get_int(js, "shared_expert_intermediate_size",
                                                  get_int(js, "moe_shared_expert_intermediate_size", 0, base), base);
        first_k_dense_replace = get_int(js, "first_k_dense_replace", 0, base);
        norm_topk_prob = get_bool(js, "norm_topk_prob", true, base);
        routed_scaling_factor = (float)get_double(js, "routed_scaling_factor", 1.0, base);
        int n_sh_exp = get_int(js, "n_shared_experts", 0, base);
        if (shared_expert_intermediate_size <= 0 && n_sh_exp > 0 && moe_intermediate_size > 0) {
            shared_expert_intermediate_size = n_sh_exp * moe_intermediate_size;
        }
        is_moe = (num_experts > 1 && (moe_intermediate_size > 0 || intermediate_size > 0));
        if (is_moe) {
            if (moe_intermediate_size <= 0) moe_intermediate_size = intermediate_size;
            if (intermediate_size <= 0) intermediate_size = std::max(moe_intermediate_size, shared_expert_intermediate_size);
        }
        if (model_type.find("glm4_moe") != std::string::npos || model_type.find("deepseek") != std::string::npos ||
            model_type.find("nemotron_h") != std::string::npos) {
            use_sigmoid_router = true;
        }
        if (model_type.find("nemotron_h") != std::string::npos) {
            is_nemotron_h = true;
            has_mamba2 = true;
            has_deltanet = false;
            one_plus_w_norm = false;
            rot_dim = 0;
            partial_rotary_factor = 0.0f;
            std::string mact = get_str(js, "mlp_hidden_act", "relu2", base);
            use_relu2 = (mact == "relu2");
            moe_non_gated = use_relu2;
            mamba_n_head = get_int(js, "mamba_num_heads", 64, base);
            mamba_head_dim = get_int(js, "mamba_head_dim", 64, base);
            mamba_d_inner = mamba_n_head * mamba_head_dim;
            mamba_d_state = get_int(js, "ssm_state_size", 128, base);
            mamba_n_group = get_int(js, "n_groups", 8, base);
            mamba_d_conv = get_int(js, "conv_kernel", 4, base);
            moe_intermediate_raw = moe_intermediate_size;
            if (moe_intermediate_size > 0) moe_intermediate_size = (moe_intermediate_size + 127) & ~127;
            std::string pat = get_str(js, "hybrid_override_pattern", "", base);
            if ((int)pat.size() == num_hidden_layers) {
                layer_kind.assign(num_hidden_layers, LAYER_STD_TRANSFORMER);
                n_mamba2_layers = 0; n_full_layers = 0; n_moe_only_layers = 0; n_lin_layers = 0;
                for (int li = 0; li < num_hidden_layers; ++li) {
                    if (pat[li] == 'M')      { layer_kind[li] = LAYER_MAMBA2;    n_mamba2_layers++; }
                    else if (pat[li] == '*') { layer_kind[li] = LAYER_ATTN_ONLY; n_full_layers++; }
                    else                     { layer_kind[li] = LAYER_MOE_ONLY;  n_moe_only_layers++; }
                }
            }
        }
        if (model_type == "dory2" || model_type == "dory2_moe") {
            is_dory2 = true;
            has_gdp = true;
            has_deltanet = false;
            has_mamba2 = false;
            one_plus_w_norm = false;
            use_relu2 = true;
            rot_dim = 0;
            partial_rotary_factor = 0.0f;
            lin_nk = get_int(js, "linear_num_key_heads", 8, base);
            lin_nv = get_int(js, "linear_num_value_heads", 96, base);
            lin_kd = get_int(js, "linear_key_head_dim", 64, base);
            lin_vd = get_int(js, "linear_value_head_dim", 32, base);
            lin_conv = get_int(js, "linear_conv_kernel_dim", 4, base);
            dory_m_hh = get_int(js, "linear_num_householder", 3, base);
            dory_n_input = get_int(js, "n_input_layers", 14, base);
            dory_n_recurrent = get_int(js, "n_recurrent_layers", 24, base);
            dory_n_output = get_int(js, "n_output_layers", 14, base);
            dory_gguf_num_loops = get_int(js, "n_recurrent_loops", 4, base);
            dory_max_loops = get_int(js, "loop_conditioning_max_loops", 4, base);
            dory_num_loops = std::max(1, std::min(dory_max_loops, 2));
            dory_cond_dim = get_int(js, "loop_conditioning_hidden_size", 256, base);
            dory_adapter_rank = get_int(js, "loop_adapter_rank", 256, base);
            dory_input_mixing = get_bool(js, "loop_input_mixing", true, base);
            auto lt = get_str_list(js, "layer_types", base);
            dory_layer_pattern.clear();
            layer_kind.assign((size_t)std::max(0, num_hidden_layers), LAYER_STD_TRANSFORMER);
            n_lin_layers = 0; n_full_layers = 0; n_moe_only_layers = 0;
            for (int li = 0; li < num_hidden_layers && li < (int)lt.size(); ++li) {
                if (lt[li] == "linear_attention") {
                    dory_layer_pattern.push_back('M');
                    layer_kind[li] = LAYER_GDP;
                    n_lin_layers++;
                } else if (lt[li] == "full_attention") {
                    dory_layer_pattern.push_back('*');
                    layer_kind[li] = LAYER_ATTN_ONLY;
                    n_full_layers++;
                } else if (lt[li] == "moe") {
                    dory_layer_pattern.push_back('E');
                    layer_kind[li] = LAYER_MOE_ONLY;
                    n_moe_only_layers++;
                } else {
                    dory_layer_pattern.push_back('-');
                    layer_kind[li] = LAYER_MOE_ONLY;
                }
            }
            int d_nexp = get_int(js, "num_routed_experts", num_experts, base);
            if (n_moe_only_layers > 0 || d_nexp > 1) {
                num_experts = d_nexp;
                num_experts_per_tok = get_int(js, "num_experts_per_tok", 2, base);
                moe_intermediate_size = get_int(js, "moe_intermediate_size", moe_intermediate_size, base);
                moe_intermediate_raw = moe_intermediate_size;
                dory_has_shared_expert = get_bool(js, "has_shared_expert", true, base);
                shared_expert_intermediate_size = dory_has_shared_expert
                    ? get_int(js, "shared_intermediate_size",
                              get_int(js, "shared_expert_intermediate_size", intermediate_size, base), base)
                    : 0;
                if (shared_expert_intermediate_size <= 0) dory_has_shared_expert = false;
                use_sigmoid_router = get_bool(js, "router_use_sigmoid", true, base);
                norm_topk_prob = get_bool(js, "norm_topk_prob", true, base);
                routed_scaling_factor = (float)get_double(js, "routed_scaling_factor", 1.0, base);
                dory_router_norm_eps = (float)get_double(js, "router_norm_eps", 6.103515625e-5, base);
                is_moe = (num_experts > 1 && moe_intermediate_size > 0);
                moe_non_gated = is_moe;
                if (is_moe) {
                    intermediate_size = std::max(intermediate_size, std::max(shared_expert_intermediate_size, moe_intermediate_size));
                }
            }
            supports_thinking = true;
        }
        if (model_type.find("qwen3_5") != std::string::npos) {
            one_plus_w_norm = true;
            has_q_gate = true;
            if (rope_theta <= 1e6f) rope_theta = 10000000.0f;
            if (partial_rotary_factor >= 0.99f) { partial_rotary_factor = 0.25f; rot_dim = (int)std::round(head_dim * 0.25f); }
        } else if (model_type.find("gemma4") != std::string::npos) {
            one_plus_w_norm = false; // Gemma 4 uses direct *w RMSNorm!
            embed_scale = std::sqrt((float)hidden_size);
            has_v_norm = true;
            attn_scale_override = 1.0f;
            has_post_norms = true;
        } else if (model_type.find("gemma") != std::string::npos) {
            one_plus_w_norm = true; // Gemma 2/3 use (1+w) RMSNorm
            embed_scale = std::sqrt((float)hidden_size);
        }

        bos_token_id  = get_int(js, "bos_token_id", -1, 0);
        eos_token_ids = get_int_or_list(js, "eos_token_id", 0);

        // Also check generation_config.json for additional EOS IDs (e.g. <|im_end|>, <|eot_id|>)
        std::string gjs = read_file_str(model_dir + "/generation_config.json");
        if (!gjs.empty()) {
            for (int id : get_int_or_list(gjs, "eos_token_id", 0)) {
                bool dup = false;
                for (int e : eos_token_ids) if (e == id) dup = true;
                if (!dup) eos_token_ids.push_back(id);
            }
        }
        // Model-agnostic thinking-template detection from chat_template in tokenizer_config.json
        std::string tcjs = read_file_str(model_dir + "/tokenizer_config.json");
        size_t ctp = 0;
        if (!tcjs.empty() && find_key(tcjs, "chat_template", ctp) && tcjs[ctp] == '"') {
            size_t cte = ctp + 1;
            while (cte < tcjs.size()) {
                if (tcjs[cte] == '\\') { cte += 2; continue; }
                if (tcjs[cte] == '"') break;
                ++cte;
            }
            std::string tmpl = tcjs.substr(ctp + 1, cte - ctp - 1);
            supports_thinking = (tmpl.find("<think>") != std::string::npos);
        } else {
            supports_thinking = (model_type.find("qwen3_5") != std::string::npos);
        }
        if (eos_token_ids.empty()) eos_token_ids.push_back(2);

        // Parse decision.json sidecar if present (NVIDIA Nemotron-3.5-Decision / Transformers DecisionMixin)
        std::string djs = read_file_str(model_dir + "/decision.json");
        if (!djs.empty()) {
            is_decision_model = true;
            is_causal = false;
            readout_token_id   = get_int(djs, "readout_token_id", 100, 0);
            state_end_token_id = get_int(djs, "state_end_token_id", -1, 0);
            decision_attention_layout = get_str(djs, "decision_attention_layout", "state_sees_own_question", 0);
            size_t lp = 0;
            if (find_key(djs, "labels", lp, 0)) {
                dec_labels_choice = get_str_list(djs, "choice", lp);
                dec_labels_score  = get_str_list(djs, "score",  lp);
                dec_labels_noul   = get_str_list(djs, "noul",   lp);
            }
            size_t tp = 0;
            if (find_key(djs, "temperature", tp, 0)) {
                dec_temp_choice = (float)get_double(djs, "choice", 1.0, tp);
                dec_temp_score  = (float)get_double(djs, "score",  1.0, tp);
                dec_temp_noul   = (float)get_double(djs, "noul",   1.0, tp);
            }
        }
        if (dec_labels_noul.empty()) dec_labels_noul = {"A", "B"};
        if (dec_labels_choice.empty()) {
            for (char c = 'A'; c <= 'Z'; ++c) dec_labels_choice.push_back(std::string(1, c));
        }
        if (dec_labels_score.empty()) dec_labels_score = dec_labels_choice;

        return (hidden_size > 0 && num_hidden_layers > 0 && num_attention_heads > 0 && vocab_size > 0);
    }
};

} // namespace orochi
