// test_dory2_engine.cpp — ASan+UBSan Unit Tests for BLACKADDER v2.4 Dory2.0-4B Integration
// Covers: ModelConfig JSON & virtual-layer mapping, last_loop vs per_loop KV slot aliasing,
//         GDP conv_dim & state sizing, sinusoidal loop conditioning math, LoRA key normalization,
//         and Dory2 chat_template.jinja formatting parity (no <s>, user-wrapped tool_response, <think>\n).
#include "gguf_jit.hpp"
#include "lora_jit.hpp"
#include "server/chat_format.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace orochi;

static int g_pass = 0;
static void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    ++g_pass;
}

static void test_config_and_topology() {
    namespace fs = std::filesystem;
    fs::path tmpdir = fs::temp_directory_path() / "orochi_test_dory2_cfg";
    fs::create_directories(tmpdir);
    {
        std::ofstream f(tmpdir / "config.json");
        f << R"({
  "model_type": "dory2",
  "hidden_size": 3072,
  "intermediate_size": 12288,
  "vocab_size": 131072,
  "num_hidden_layers": 52,
  "num_attention_heads": 24,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "rms_norm_eps": 1e-5,
  "linear_num_value_heads": 96,
  "linear_value_head_dim": 32,
  "linear_num_key_heads": 8,
  "linear_key_head_dim": 64,
  "linear_conv_kernel_dim": 4,
  "linear_num_householder": 3,
  "n_input_layers": 14,
  "n_recurrent_layers": 24,
  "n_output_layers": 14,
  "n_recurrent_loops": 4,
  "loop_conditioning_hidden_size": 256,
  "loop_conditioning_max_loops": 4,
  "loop_adapter_rank": 256,
  "loop_input_mixing": true,
  "layer_types": [
    "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
    "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
    "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
    "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
    "linear_attention","mlp","linear_attention","mlp","linear_attention","full_attention","mlp",
    "linear_attention","mlp","linear_attention","mlp","linear_attention","mlp","linear_attention",
    "full_attention","mlp","linear_attention","mlp","linear_attention","mlp","linear_attention",
    "mlp","linear_attention","mlp"
  ]
})";
    }
    ModelConfig C;
    check(C.load(tmpdir.string()), "ModelConfig::load dory2 config.json");
    fs::remove_all(tmpdir);

    check(C.is_dory2 && C.has_gdp && !C.has_deltanet && !C.has_mamba2, "dory2 flags");
    check(C.dory_layer_pattern == "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-", "exact 52-layer pattern");
    check(C.dory_conv_dim() == 11264, "GDP conv_dim == 11264");
    check(C.layer_rot_dim(5) == 0 && C.layer_rot_dim(19) == 0, "pure NoPE attention");
    check(C.n_lin_layers == 23 && C.n_full_layers == 6, "23 GDP / 6 full-attn physical layers");

    // K=1..4 virtual layers & GDP counts
    const int exp_virt[4] = {52, 76, 100, 124};
    const int exp_gdp[4]  = {23, 34, 45, 56};
    for (int K = 1; K <= 4; ++K) {
        C.dory_num_loops = K;
        check(C.dory_virt_layers() == exp_virt[K - 1], "dory_virt_layers(K)");
        check(C.dory_gdp_virt_count() == exp_gdp[K - 1], "dory_gdp_virt_count(K)");
    }

    // Physical & loop index mapping at K=4
    C.dory_num_loops = 4;
    check(C.dory_phys_layer(0) == 0 && C.dory_loop_idx(0) == -1, "input layer 0");
    check(C.dory_phys_layer(14) == 14 && C.dory_loop_idx(14) == 0, "rec loop 0 start");
    check(C.dory_phys_layer(38) == 14 && C.dory_loop_idx(38) == 1, "rec loop 1 start");
    check(C.dory_phys_layer(86) == 14 && C.dory_loop_idx(86) == 3, "rec loop 3 start");
    check(C.dory_phys_layer(110) == 38 && C.dory_loop_idx(110) == 4, "output block start");
    check(C.dory_phys_layer(123) == 51 && C.dory_loop_idx(123) == 4, "output block end");

    // last_loop vs per_loop KV slot aliasing for recurrent attn layer 19
    C.dory_kv_last_loop = true;
    check(C.dory_kv_slot_count() == 52, "last_loop slot count == 52");
    check(C.dory_kv_slot(19) == 19 && C.dory_kv_slot(43) == 19 && C.dory_kv_slot(67) == 19 && C.dory_kv_slot(91) == 19,
          "last_loop aliases recurrent attn layer 19 across loops 0..3");
    check(C.dory_kv_slot(114) == 42, "last_loop maps output attn 42");
    C.dory_kv_last_loop = false;
    check(C.dory_kv_slot_count() == 124, "per_loop slot count == 124");
    check(C.dory_kv_slot(19) == 19 && C.dory_kv_slot(43) == 43 && C.dory_kv_slot(67) == 67 && C.dory_kv_slot(91) == 91,
          "per_loop keeps distinct KV slots across loops 0..3");
    // Verify K-invariant output attn slot mapping across K=1..4 in per_loop mode
    for (int K = 1; K <= 4; ++K) {
        C.dory_num_loops = K;
        int out42_virt = C.dory_n_input + C.dory_n_recurrent * K + 4;
        check(C.dory_kv_slot(out42_virt) == 114, "per_loop output attn 42 maps to fixed slot 114 for all K");
    }
    C.dory_num_loops = 4;

    // GDP state+conv bytes @ K=4 must be exact 49.21875 MiB
    const uint64_t st_bytes = (uint64_t)C.dory_gdp_virt_count(4) * 96ULL * 64ULL * 32ULL * 4ULL;
    const uint64_t cv_bytes = (uint64_t)C.dory_gdp_virt_count(4) * 3ULL * 11264ULL * 4ULL;
    check(st_bytes == 44040192ULL, "K=4 GDP state bytes == 42.0 MiB");
    check(cv_bytes == 7569408ULL,  "K=4 GDP conv bytes == 7.21875 MiB");
}

static void test_loop_cond_math() {
    std::vector<float> sc;
    dory2::build_cond_sincos(0, 4, 4, 256, sc);
    check(sc.size() == 512, "sincos len == 512");
    // progress = 1/4 = 0.25, freq[0] = 1.0 -> arg = 25.0
    check(std::fabs(sc[0]   - std::cos(25.0f)) < 1e-5f, "progress cos(25)");
    check(std::fabs(sc[128] - std::sin(25.0f)) < 1e-5f, "progress sin(25)");
    // budget = 4/4 = 1.0, freq[0] = 1.0 -> arg = 100.0
    check(std::fabs(sc[256] - std::cos(100.0f)) < 1e-5f, "budget cos(100)");
    check(std::fabs(sc[384] - std::sin(100.0f)) < 1e-5f, "budget sin(100)");

    // Verify precompute_all_loop_conds produces exact expected buffer stride & values
    ModelConfig C;
    C.is_dory2 = true;
    C.hidden_size = 4;
    C.num_hidden_layers = 3;
    C.dory_n_input = 1;
    C.dory_n_recurrent = 1;
    C.dory_n_output = 1;
    C.dory_max_loops = 4;
    C.dory_cond_dim = 4;
    C.dory_adapter_rank = 2;
    C.dory_input_mixing = true;
    JitPackedModel::DoryWeights D;
    D.cond_up_w.assign(4 * 8, 0.0f); D.cond_up_b.assign(4, 0.0f);
    D.cond_down_w.assign(4 * 4, 0.0f); D.cond_down_b.assign(4, 1.0f);
    D.entry_gamma_w.assign(4 * 4, 0.0f); D.entry_gamma_b.assign(4, 0.25f);
    D.entry_beta_w.assign(4 * 4, 0.0f); D.entry_beta_b.assign(4, -0.5f);
    D.input_mix_w.assign(4 * 4, 0.0f); D.input_mix_b.assign(4, 0.75f);
    D.exit_gate_w.assign(4 * 4, 0.0f); D.exit_gate_b.assign(4, 0.125f);
    D.cond_host.resize(3);
    for (int p = 1; p < 3; ++p) {
        auto& ch = D.cond_host[(size_t)p];
        ch.gamma_w.assign(16, 0.0f); ch.gamma_b.assign(4, (float)p);
        ch.beta_w.assign(16, 0.0f);  ch.beta_b.assign(4, -1.0f);
        ch.gate_w.assign(16, 0.0f);  ch.gate_b.assign(4, 2.0f);
        ch.agate_w.assign(8, 0.0f);  ch.agate_b.assign(2, 0.5f);
    }
    auto cp = dory2::precompute_all_loop_conds(C, D, 2);
    check(cp.n_loops == 2, "precomp n_loops == 2");
    check(std::fabs(cp.flat[cp.entry_gamma_off(1)] - 0.25f) < 1e-6f, "entry_gamma_b");
    check(std::fabs(cp.flat[cp.l_gamma_off(1, 2, 1)] - 2.0f) < 1e-6f, "output layer gamma_b");
    check(std::fabs(cp.flat[cp.l_agate_off(0, 1, 1)] - 0.5f) < 1e-6f, "recurrent layer agate_b");
}

static void test_lora_key_mapping() {
    auto chk = [](const char* raw, const char* expect_gguf) {
        std::string g = lora::hf_to_gguf_tensor_name(raw);
        if (g != expect_gguf) {
            std::fprintf(stderr, "[FAIL] lora map %s -> got '%s' expect '%s'\n", raw, g.c_str(), expect_gguf);
            std::exit(1);
        }
        ++g_pass;
    };
    chk("base_model.model.model.layers.14.mixer.q_proj",   "blk.14.attn_q.weight");
    chk("base_model.model.model.layers.14.mixer.k_proj",   "blk.14.attn_k.weight");
    chk("base_model.model.model.layers.14.mixer.v_proj",   "blk.14.attn_v.weight");
    chk("base_model.model.model.layers.19.mixer.o_proj",   "blk.19.attn_output.weight");
    chk("base_model.model.model.layers.14.mixer.z_proj",   "blk.14.attn_gate.weight");
    chk("base_model.model.model.layers.14.mixer.a_proj",   "blk.14.ssm_alpha.weight");
    chk("base_model.model.model.layers.14.mixer.b_proj",   "blk.14.ssm_beta.weight");
    chk("base_model.model.model.layers.14.mixer.out_proj", "blk.14.ssm_out.weight");
    chk("base_model.model.model.layers.38.mixer.up_proj",  "blk.38.ffn_up.weight");
    chk("base_model.model.model.layers.38.mixer.down_proj","blk.38.ffn_down.weight");
    chk("base_model.model.model.layers.38.mixer.shared_expert.up_proj",   "blk.38.ffn_up_shexp.weight");
    chk("base_model.model.model.layers.38.mixer.shared_expert.down_proj", "blk.38.ffn_down_shexp.weight");
    chk("base_model.model.model.layers.38.mixer.router",                  "blk.38.ffn_gate_inp.weight");
    chk("base_model.model.model.layers.14.loop_conditioning.gamma_head",   "blk.14.loop_gamma.weight");
    chk("base_model.model.model.layers.14.loop_conditioning.beta_head",    "blk.14.loop_beta.weight");
    chk("base_model.model.model.layers.14.loop_conditioning.gate_head",    "blk.14.loop_gate.weight");
    chk("base_model.model.model.layers.14.loop_conditioning.adapter_gate", "blk.14.loop_adapter_gate.weight");
    chk("base_model.model.model.layers.14.loop_conditioning.down_proj",    "blk.14.loop_adapter_down.weight");
    chk("base_model.model.model.layers.14.loop_conditioning.up_proj",      "blk.14.loop_adapter_up.weight");

    std::vector<std::string> dkeys = {"base_model.model.model.layers.14.mixer.out_proj.lora_A.weight"};
    check(lora::detail::detect_lora_arch(dkeys, "") == "llm", "detect_lora_arch == llm for dory2");
}

static void test_chat_template_parity() {
    BpeTokenizer tok;
    ModelConfig C;
    C.model_type = "dory2";
    C.is_dory2 = true;
    C.supports_thinking = true;

    std::vector<ChatMessage> msgs;
    ChatMessage u; u.role = "user"; u.content = "Hi"; msgs.push_back(u);
    ChatMessage t; t.role = "tool"; t.content = "42"; msgs.push_back(t);

    std::string p_think = format_chat_msgs_ex(tok, C, msgs, {}, ToolChoiceSpec{}, true, -1);
    check(p_think.compare(0, 3, "<s>") != 0, "dory2 prompt must NOT prepend <s>");
    check(p_think.find("<|im_start|>user\n<tool_response>\n42\n</tool_response>\n<|im_end|>\n") != std::string::npos,
          "dory2 tool_response wrapped in user role");
    check(p_think.size() >= 8 && p_think.substr(p_think.size() - 8) == "<think>\n",
          "dory2 enable_think ends with <think>\\n");

    std::string p_nothink = format_chat_msgs_ex(tok, C, msgs, {}, ToolChoiceSpec{}, false, -1);
    check(p_nothink.size() >= 15 && p_nothink.substr(p_nothink.size() - 15) == "<think></think>",
          "dory2 disable_think ends with <think></think>");

    // Also test simple pair overload
    std::string sp = format_chat_msgs(tok, C, {{"user", "Hello"}}, true, -1);
    check(sp == "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
          "dory2 simple format_chat_msgs byte-exact");
}

static void test_env_overrides() {
    unsetenv("OROCHI_DORY_LOOPS");
    unsetenv("OROCHI_DORY_KV_MODE");
    check(dory2::resolve_dory_loops(-1, 4, 4) == 2, "default K=2");
    check(dory2::resolve_dory_loops(4, 4, 4) == 4, "CLI K=4");
    check(dory2::resolve_dory_loops(9, 4, 4) == 4, "clamp max_loops");
    check(dory2::resolve_dory_kv_last_loop(-1) == true, "default last_loop");
    check(dory2::resolve_dory_kv_last_loop(0) == false, "CLI per_loop");
}

static void test_dory2_moe_config() {
    namespace fs = std::filesystem;
    fs::path tmpdir = fs::temp_directory_path() / "orochi_test_dory2_moe_cfg";
    fs::create_directories(tmpdir);
    {
        std::ofstream f(tmpdir / "config.json");
        f << R"({
  "model_type": "dory2_moe",
  "hidden_size": 3072,
  "intermediate_size": 12288,
  "vocab_size": 131072,
  "num_hidden_layers": 52,
  "num_attention_heads": 24,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "rms_norm_eps": 1e-5,
  "linear_num_value_heads": 96,
  "linear_value_head_dim": 32,
  "linear_num_key_heads": 8,
  "linear_key_head_dim": 64,
  "linear_conv_kernel_dim": 4,
  "linear_num_householder": 3,
  "n_input_layers": 14,
  "n_recurrent_layers": 24,
  "n_output_layers": 14,
  "n_recurrent_loops": 4,
  "loop_conditioning_hidden_size": 256,
  "loop_conditioning_max_loops": 4,
  "loop_adapter_rank": 256,
  "loop_input_mixing": true,
  "num_routed_experts": 16,
  "num_experts_per_tok": 2,
  "moe_intermediate_size": 4096,
  "has_shared_expert": true,
  "shared_intermediate_size": 12288,
  "router_use_sigmoid": true,
  "norm_topk_prob": true,
  "routed_scaling_factor": 1.0,
  "router_norm_eps": 6.103515625e-5,
  "layer_types": [
    "linear_attention","moe","linear_attention","moe","linear_attention","full_attention","moe",
    "linear_attention","moe","linear_attention","moe","linear_attention","full_attention","moe",
    "linear_attention","moe","linear_attention","moe","linear_attention","full_attention","moe",
    "linear_attention","moe","linear_attention","moe","linear_attention","full_attention","moe",
    "linear_attention","moe","linear_attention","moe","linear_attention","full_attention","moe",
    "linear_attention","moe","linear_attention","moe","linear_attention","moe","linear_attention",
    "full_attention","moe","linear_attention","moe","linear_attention","moe","linear_attention",
    "moe","linear_attention","moe"
  ]
})";
    }
    ModelConfig C;
    check(C.load(tmpdir.string()), "ModelConfig::load dory2_moe config.json");
    fs::remove_all(tmpdir);

    check(C.is_dory2 && C.is_moe && C.moe_non_gated && C.use_relu2, "dory2_moe core flags");
    check(C.num_experts == 16 && C.num_experts_per_tok == 2, "16E top-2");
    check(C.moe_intermediate_size == 4096 && C.shared_expert_intermediate_size == 12288, "MI=4096 SI=12288");
    check(C.dory_has_shared_expert && C.use_sigmoid_router && C.norm_topk_prob, "shared + sigmoid + norm");
    check(std::fabs(C.dory_router_norm_eps - 6.103515625e-5f) < 1e-8f, "router norm_eps == 2^-14");
    check(C.n_moe_only_layers == 23 && C.n_lin_layers == 23 && C.n_full_layers == 6, "23E / 23M / 6*");
    check(C.dory_is_moe_phys(1) && !C.dory_is_mlp_phys(1) && C.is_moe_layer(1), "layer 1 is MoE");
    check(!C.is_moe_layer(0) && !C.is_moe_layer(5), "GDP and Attn layers are not MoE");
}

static void test_dory2_warm_cache_roundtrip() {
    namespace fs = std::filesystem;
    fs::path tmpdir = fs::temp_directory_path() / "orochi_test_dory2_cache";
    std::error_code ec;
    fs::remove_all(tmpdir, ec);
    fs::create_directories(tmpdir);

    // Verify quant tag & cache path naming across all Dory2 modes including s8_s4_sh4
    check(gguf::dory2_quant_tag(0u, 0u, 0u) == "bf16", "quant_tag bf16");
    check(gguf::dory2_quant_tag(1u, 1u, 1u) == "s8", "quant_tag s8");
    check(gguf::dory2_quant_tag(1u, 2u, 1u) == "s8_s4", "quant_tag s8_s4");
    check(gguf::dory2_quant_tag(1u, 2u, 2u) == "s8_s4_sh4", "quant_tag s8_s4_sh4");
    check(gguf::dory2_quant_tag(2u, 2u, 2u) == "s4", "quant_tag s4");
    check(gguf::dory2_quant_tag(1u, 2u) == "s8_s4", "quant_tag legacy 2-arg default");
    {
        gguf::GgufIndex dummy_idx;
        dummy_idx.files = {"/tmp/dory2_24b.gguf"};
        check(gguf::make_dory2_cache_path(dummy_idx, 1u, 2u, {}, 1u) == "/tmp/dory2_24b.gguf.orochi_dory2.v1.s8_s4.cache",
              "cache path s8_s4");
        check(gguf::make_dory2_cache_path(dummy_idx, 1u, 2u, {}, 2u) == "/tmp/dory2_24b.gguf.orochi_dory2.v1.s8_s4_sh4.cache",
              "cache path s8_s4_sh4");
    }

    // Build a synthetic mini Dory2-MoE JitPackedModel and verify bit-exact ORODORY2 v1 save/load
    // for s8_s4, bf16, and s8_s4_sh4 modes, plus cross-mode & corruption guards.
    for (int mode = 0; mode < 3; ++mode) {
        const bool is_bf16 = (mode == 1);
        const bool is_sh4  = (mode == 2);
        JitPackedModel src;
        auto& C = src.cfg;
        C.model_type = "dory2_moe";
        C.is_dory2 = true;
        C.is_moe = true;
        C.hidden_size = 16;
        C.vocab_size = 32;
        C.num_hidden_layers = 3;
        C.dory_n_input = 1;
        C.dory_n_recurrent = 1;
        C.dory_n_output = 1;
        C.dory_num_loops = 2;
        C.dory_max_loops = 4;
        C.dory_cond_dim = 8;
        C.dory_adapter_rank = 4;
        C.dory_input_mixing = true;
        C.dory_kv_last_loop = true;
        C.num_experts = 4;
        C.num_experts_per_tok = 2;
        C.moe_intermediate_size = 8;
        C.shared_expert_intermediate_size = 16;
        C.dory_has_shared_expert = true;
        C.dory_layer_pattern = "ME*";

        src.embed_bf16.resize((size_t)C.vocab_size * (size_t)C.hidden_size);
        for (size_t i = 0; i < src.embed_bf16.size(); ++i) src.embed_bf16[i] = (uint16_t)(0x3F80u ^ (uint16_t)(i * 17u));
        src.misc_f32.resize(256);
        for (size_t i = 0; i < src.misc_f32.size(); ++i) src.misc_f32[i] = (float)((int)i - 100) * 0.03125f;
        src.final_norm_off = 12u;

        auto& D = src.dory;
        D.present = true;
        D.bf16_mode = is_bf16;
        D.trunk_fmt = is_bf16 ? 0u : 1u;
        D.shexp_fmt = is_bf16 ? 0u : (is_sh4 ? 2u : 1u);
        D.moe_exp_fmt = is_bf16 ? 0u : 2u;
        D.ssm_a_precomputed = true;
        D.entry_norm_off = 24u;
        D.state_alpha_off = 40u;
        D.state_update.M = 16; D.state_update.K = 16; D.state_update.bias_off = 56u;
        D.exp_one_bytes = 512ULL; D.exp_off_uq = 0ULL; D.exp_off_us = 128ULL; D.exp_off_dq = 256ULL; D.exp_off_ds = 384ULL;

        D.cond_up_w.assign(8 * 16, 0.125f); D.cond_up_b.assign(8, 0.25f);
        D.cond_down_w.assign(8 * 8, -0.0625f); D.cond_down_b.assign(8, 0.5f);
        D.entry_gamma_w.assign(16 * 8, 0.03125f); D.entry_gamma_b.assign(16, 0.1f);
        D.entry_beta_w.assign(16 * 8, -0.03125f); D.entry_beta_b.assign(16, -0.2f);
        D.input_mix_w.assign(16 * 8, 0.0625f); D.input_mix_b.assign(16, 0.3f);
        D.exit_gate_w.assign(16 * 8, 0.015625f); D.exit_gate_b.assign(16, 0.4f);

        auto slabs_eq = [](const std::vector<ByteSlab>& a, const std::vector<ByteSlab>& b) -> bool {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i].size() != b[i].size()) return false;
                if (a[i].size() > 0 && std::memcmp(a[i].data(), b[i].data(), a[i].size()) != 0) return false;
            }
            return true;
        };

        D.bf16_slabs.resize(is_bf16 ? 2 : 0);
        for (size_t s = 0; s < D.bf16_slabs.size(); ++s) {
            D.bf16_slabs[s].resize(4096);
            for (size_t b = 0; b < 4096; ++b) D.bf16_slabs[s].data()[b] = (uint8_t)((b * 31u + s * 7u) & 0xFFu);
        }
        D.q_slabs.resize(is_bf16 ? 0 : 2);
        D.q_slab_fmt = is_bf16 ? std::vector<uint8_t>{} : std::vector<uint8_t>{FMT_S8, FMT_S4};
        for (size_t s = 0; s < D.q_slabs.size(); ++s) {
            D.q_slabs[s].resize(4096);
            for (size_t b = 0; b < 4096; ++b) D.q_slabs[s].data()[b] = (uint8_t)((b * 13u + s * 53u) & 0xFFu);
        }
        D.lm_head_bf16 = {0ULL, is_bf16 ? 0 : -1, 32, 16};
        D.lm_head_q    = {32, 16, 0ULL, 512ULL, is_bf16 ? -1 : 0, FMT_S8};
        D.state_update.bf16 = {256ULL, is_bf16 ? 0 : -1, 16, 16};
        D.state_update.q    = {16, 16, 1024ULL, 1280ULL, is_bf16 ? -1 : 0, FMT_S8};

        D.layers.resize(3);
        D.cond_host.resize(3);
        const char kinds[3] = {'M', 'E', '*'};
        for (int p = 0; p < 3; ++p) {
            auto& L = D.layers[(size_t)p];
            L.kind = kinds[p];
            L.has_cond = (p >= 1);
            L.is_moe = (p == 1);
            L.has_shared_expert = (p == 1);
            L.has_router_bias = (p == 1);
            L.exp_fmt = is_bf16 ? 0u : FMT_S4;
            L.attn_norm_off = (uint32_t)(p * 16);
            L.router_off = (p == 1) ? 80u : 0u;
            L.router_bias_off = (p == 1) ? 96u : 0xFFFFFFFFu;
            L.exp_slab_id = (p == 1 && !is_bf16) ? 1 : -1;
            L.exp_base_off = (p == 1 && !is_bf16) ? 256ULL : 0ULL;
            if (p == 1) {
                L.shexp_up_bf16   = {768ULL, is_bf16 ? 0 : -1, 16, 16};
                L.shexp_down_bf16 = {896ULL, is_bf16 ? 0 : -1, 16, 16};
                // In s8_s4_sh4, shexp lives on S4 slab (slab 1, FMT_S4); in s8_s4, shexp lives on S8 trunk slab (slab 0, FMT_S8)
                L.shexp_up_q   = {16, 16, 2304ULL, 2560ULL, is_bf16 ? -1 : (is_sh4 ? 1 : 0), is_sh4 ? FMT_S4 : FMT_S8};
                L.shexp_down_q = {16, 16, 2816ULL, 3072ULL, is_bf16 ? -1 : (is_sh4 ? 1 : 0), is_sh4 ? FMT_S4 : FMT_S8};
            }
            if (p == 1 && is_bf16) {
                L.exp_up_bf16 = {{0ULL, 1, 8, 16}, {64ULL, 1, 8, 16}, {128ULL, 1, 8, 16}, {192ULL, 1, 8, 16}};
                L.exp_down_bf16 = {{256ULL, 1, 16, 8}, {320ULL, 1, 16, 8}, {384ULL, 1, 16, 8}, {448ULL, 1, 16, 8}};
            }
            if (p == 0) {
                L.gq_q = {16, 16, 1536ULL, 1792ULL, is_bf16 ? -1 : 0, FMT_S8};
                L.gq_bf16 = {512ULL, is_bf16 ? 0 : -1, 16, 16};
            }
            if (L.has_cond) {
                auto& ch = D.cond_host[(size_t)p];
                ch.gamma_w.assign(16 * 8, 0.05f * (float)p); ch.gamma_b.assign(16, 0.1f * (float)p);
                ch.beta_w.assign(16 * 8, -0.02f * (float)p); ch.beta_b.assign(16, -0.05f * (float)p);
                ch.gate_w.assign(16 * 8, 0.03f * (float)p);  ch.gate_b.assign(16, 0.2f * (float)p);
                ch.agate_w.assign(4 * 8, 0.04f * (float)p);  ch.agate_b.assign(4, 0.15f * (float)p);
            }
        }

        gguf::Dory2GgufFingerprint fp;
        fp.shard_count = 1;
        fp.total_file_bytes = 12345678ULL;
        fp.mtime_hash = 0xCAFEBABE12345678ULL;
        fp.head64k_hash = 0xDEADBEEF87654321ULL;
        fp.tensor_count = 42ULL;
        const uint64_t slab_cap = 1073741824ULL;
        const std::string cpath = (tmpdir / ("mini.gguf.orochi_dory2.v1." +
                                             gguf::dory2_quant_tag(D.trunk_fmt, D.moe_exp_fmt, D.shexp_fmt) +
                                             ".cache")).string();

        check(gguf::try_save_dory2_cache(cpath, fp, slab_cap, src), "dory2 cache save");
        check(fs::exists(cpath), "dory2 cache file exists after atomic rename");

        // Verify v1 backward-compat header encoding: s8_s4/bf16 write shexp_fmt_enc==0 (bit-exact v1), s8_s4_sh4 writes 3 (S4+1)
        {
            gguf::OroDoryCacheHeader rh{};
            std::ifstream hf(cpath, std::ios::binary);
            hf.read((char*)&rh, sizeof(rh));
            check(rh.version == 1u, "cache version remains v1");
            check(rh.shexp_fmt_enc == (is_sh4 ? 3u : 0u), "shexp_fmt_enc v1 compatibility");
        }

        // Warm hit into fresh model (even with different dory_num_loops=4 & dory_kv_last_loop=false!)
        JitPackedModel dst;
        dst.cfg = src.cfg;
        dst.cfg.dory_num_loops = 4;
        dst.cfg.dory_kv_last_loop = false;
        check(gguf::try_load_dory2_cache(cpath, fp, D.trunk_fmt, D.moe_exp_fmt, slab_cap, dst, D.shexp_fmt),
              "dory2 warm cache load hit (K/KV invariant)");
        check(dst.loaded_from_cache && dst.dory.present && dst.dory.bf16_mode == src.dory.bf16_mode, "cache mode flags match");
        check(dst.dory.trunk_fmt == D.trunk_fmt && dst.dory.shexp_fmt == D.shexp_fmt && dst.dory.moe_exp_fmt == D.moe_exp_fmt,
              "cache trunk/shexp/moe_exp fmts match");
        check(dst.embed_bf16 == src.embed_bf16, "cache embed_bf16 bit-exact");
        check(dst.misc_f32 == src.misc_f32, "cache misc_f32 bit-exact");
        check(slabs_eq(dst.dory.q_slabs, src.dory.q_slabs) && dst.dory.q_slab_fmt == src.dory.q_slab_fmt, "cache q_slabs bit-exact");
        check(slabs_eq(dst.dory.bf16_slabs, src.dory.bf16_slabs), "cache bf16_slabs bit-exact");
        check(dst.dory.layers.size() == 3 && dst.dory.layers[1].router_bias_off == 96u, "cache layer descriptors match");
        check(dst.dory.layers[1].shexp_up_q.slab_id == src.dory.layers[1].shexp_up_q.slab_id &&
              dst.dory.layers[1].shexp_up_q.fmt == src.dory.layers[1].shexp_up_q.fmt &&
              dst.dory.layers[1].shexp_down_q.slab_id == src.dory.layers[1].shexp_down_q.slab_id &&
              dst.dory.layers[1].shexp_down_q.fmt == src.dory.layers[1].shexp_down_q.fmt,
              "cache shexp slab_id & fmt bit-exact");
        check(dst.dory.layers[1].exp_up_bf16.size() == src.dory.layers[1].exp_up_bf16.size(), "cache bf16 expert mats match");
        check(dst.dory.cond_host[2].gamma_w == src.dory.cond_host[2].gamma_w, "cache cond_host bit-exact");

        // Legacy 6-arg loader call works seamlessly for s8_s4 and bf16, and rejects s8_s4_sh4!
        {
            JitPackedModel leg;
            leg.cfg = src.cfg;
            bool ok_leg = gguf::try_load_dory2_cache(cpath, fp, D.trunk_fmt, D.moe_exp_fmt, slab_cap, leg);
            check(ok_leg == !is_sh4, "legacy 6-arg cache loader matches s8_s4/bf16 and rejects s8_s4_sh4");
        }

        // Verify precompute_all_loop_conds bit-exact parity across cold vs warm at K=2 and K=4
        for (int K : {2, 4}) {
            auto cp_src = dory2::precompute_all_loop_conds(src.cfg, src.dory, K);
            auto cp_dst = dory2::precompute_all_loop_conds(dst.cfg, dst.dory, K);
            check(cp_src.flat == cp_dst.flat, "cache loop cond precompute bit-exact");
        }

        // Negative invalidation checks (including explicit cross-mode rejection between s8_s4 and s8_s4_sh4!)
        JitPackedModel bad;
        bad.cfg = src.cfg;
        auto fp_mut = fp; fp_mut.head64k_hash ^= 1ULL;
        check(!gguf::try_load_dory2_cache(cpath, fp_mut, D.trunk_fmt, D.moe_exp_fmt, slab_cap, bad, D.shexp_fmt),
              "reject mutated head64k_hash");
        auto fp_mt = fp; fp_mt.mtime_hash ^= 1ULL;
        check(!gguf::try_load_dory2_cache(cpath, fp_mt, D.trunk_fmt, D.moe_exp_fmt, slab_cap, bad, D.shexp_fmt),
              "reject mutated mtime_hash");
        check(!gguf::try_load_dory2_cache(cpath, fp, D.trunk_fmt, D.moe_exp_fmt, 2048ULL, bad, D.shexp_fmt),
              "reject slab exceeding runtime_slab_cap");
        check(!gguf::try_load_dory2_cache(cpath, fp, (uint8_t)(D.trunk_fmt ^ 1u), D.moe_exp_fmt, slab_cap, bad, D.shexp_fmt),
              "reject mismatched trunk quant format");
        if (!is_bf16) {
            const uint8_t other_shexp = is_sh4 ? 1u : 2u;
            check(!gguf::try_load_dory2_cache(cpath, fp, D.trunk_fmt, D.moe_exp_fmt, slab_cap, bad, other_shexp),
                  "cross-mode reject between s8_s4 and s8_s4_sh4");
        }

        // Corruption check 1: flip 1 byte in metadata section -> FNV-1a mismatch rejects cleanly
        {
            std::string corrupt_path = cpath + ".corrupt_meta";
            fs::copy_file(cpath, corrupt_path, fs::copy_options::overwrite_existing);
            std::fstream cf(corrupt_path, std::ios::in | std::ios::out | std::ios::binary);
            cf.seekg(256, std::ios::beg);
            char b = 0; cf.read(&b, 1);
            b ^= (char)0x5A;
            cf.seekp(256, std::ios::beg);
            cf.write(&b, 1);
            cf.close();
            check(!gguf::try_load_dory2_cache(corrupt_path, fp, D.trunk_fmt, D.moe_exp_fmt, slab_cap, bad, D.shexp_fmt),
                  "reject corrupted metadata");
        }
        // Corruption check 2: flip 1 byte in trailer magic -> trailer check rejects cleanly
        {
            std::string corrupt_path = cpath + ".corrupt_trailer";
            fs::copy_file(cpath, corrupt_path, fs::copy_options::overwrite_existing);
            std::fstream cf(corrupt_path, std::ios::in | std::ios::out | std::ios::binary);
            cf.seekg(-4, std::ios::end);
            char b = 0; cf.read(&b, 1);
            b ^= (char)0x5A;
            cf.seekp(-4, std::ios::end);
            cf.write(&b, 1);
            cf.close();
            check(!gguf::try_load_dory2_cache(corrupt_path, fp, D.trunk_fmt, D.moe_exp_fmt, slab_cap, bad, D.shexp_fmt),
                  "reject corrupted trailer");
        }
        // Truncation check
        {
            std::string trunc_path = cpath + ".trunc";
            fs::copy_file(cpath, trunc_path, fs::copy_options::overwrite_existing);
            fs::resize_file(trunc_path, fs::file_size(trunc_path) - 16);
            check(!gguf::try_load_dory2_cache(trunc_path, fp, D.trunk_fmt, D.moe_exp_fmt, slab_cap, bad, D.shexp_fmt),
                  "reject truncated cache file");
        }
    }
    fs::remove_all(tmpdir, ec);
}

int main() {
    test_config_and_topology();
    test_dory2_moe_config();
    test_loop_cond_math();
    test_lora_key_mapping();
    test_chat_template_parity();
    test_env_overrides();
    test_dory2_warm_cache_roundtrip();
    std::printf("[ALL PASS] test_dory2_engine (%d checks)\n", g_pass);
    return 0;
}
