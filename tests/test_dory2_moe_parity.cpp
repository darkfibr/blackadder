// tests/test_dory2_moe_parity.cpp — Real Vulkan 1.2 GPU End-to-End Logit Parity Test
// Loads a Dory2 / Dory2-MoE GGUF into DenseVulkanEngine and verifies:
//   1. Batched prefill (`prefill_dory2`, B>1 grouped sparse MoE) vs PyTorch FP32/BF16 reference logits
//   2. Step-by-step decode (`step_dory2`, B=1 including All-GPU S4 `mtp_moe_allgpu.comp` fast path!) vs PyTorch
//   3. Exact B=1 vs B>1 internal consistency (per_loop mode) across K=1..max_loops
// Usage:
//   test_dory2_moe_parity <model.gguf> <tokens_csv> <K> <kv_mode:per_loop|last_loop> <ref_logits.bin> <max_abs_tol> <min_cos> [check_batch_step_tol]
#include "vk_dense_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

static bool read_f32_bin(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize((size_t)(sz / 4));
    return (bool)f.read(reinterpret_cast<char*>(out.data()), sz);
}

struct Metrics {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double cos_sim = 0.0;
    int argmax_a = 0;
    int argmax_b = 0;
};

static Metrics compare_logits(const std::vector<float>& a, const std::vector<float>& b) {
    Metrics m{};
    const size_t n = std::min(a.size(), b.size());
    double dot = 0.0, na = 0.0, nb = 0.0, sum_abs = 0.0;
    float ma = -1e38f, mb = -1e38f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            std::fprintf(stderr, "[PARITY FAIL] Non-finite logit at idx %zu (a=%f, b=%f)\n", i, a[i], b[i]);
            std::exit(2);
        }
        double da = (double)a[i], db = (double)b[i];
        double diff = std::fabs(da - db);
        m.max_abs = std::max(m.max_abs, diff);
        sum_abs += diff;
        dot += da * db;
        na += da * da;
        nb += db * db;
        if (a[i] > ma) { ma = a[i]; m.argmax_a = (int)i; }
        if (b[i] > mb) { mb = b[i]; m.argmax_b = (int)i; }
    }
    m.mean_abs = (n > 0) ? (sum_abs / (double)n) : 0.0;
    m.cos_sim  = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    return m;
}

int main(int argc, char** argv) {
    if (argc < 8) {
        std::fprintf(stderr,
            "Usage: %s <model.gguf> <tokens_csv> <K> <per_loop|last_loop> <ref_logits.bin> <max_abs_tol> <min_cos> [batch_step_tol]\n",
            argv[0]);
        return 1;
    }
    const std::string gguf_path = argv[1];
    const std::vector<int> toks = parse_csv_ints(argv[2]);
    const int K = std::atoi(argv[3]);
    const std::string kv_mode = argv[4];
    const std::string ref_path = argv[5];
    const double max_abs_tol = std::atof(argv[6]);
    const double min_cos = std::atof(argv[7]);
    const double bs_tol = (argc >= 9) ? std::atof(argv[8]) : -1.0;

    if (toks.empty()) {
        std::fprintf(stderr, "[PARITY ERR] Empty token list\n");
        return 1;
    }
    std::vector<float> ref_logits;
    if (!read_f32_bin(ref_path, ref_logits)) {
        std::fprintf(stderr, "[PARITY ERR] Cannot read ref logits: %s\n", ref_path.c_str());
        return 1;
    }

    setenv("OROCHI_DORY_LOOPS", std::to_string(K).c_str(), 1);
    setenv("OROCHI_DORY_KV_MODE", kv_mode.c_str(), 1);

    orochi::DenseVulkanEngine eng;
    if (!eng.load_model(gguf_path, "", 256, 4, false)) {
        std::fprintf(stderr, "[PARITY ERR] Failed to load %s\n", gguf_path.c_str());
        return 1;
    }
    const int V = eng.model.cfg.vocab_size;
    if ((int)ref_logits.size() != V) {
        std::fprintf(stderr, "[PARITY ERR] Ref logits size %zu != vocab_size %d\n", ref_logits.size(), V);
        return 1;
    }

    // 1. Batched prefill pass (B = toks.size() -> exercises grouped sparse MoE & batched GDP!)
    eng.reset();
    std::vector<float> batch_logits;
    eng.prefill_dory2(toks.data(), (int)toks.size(), 0, &batch_logits);

    // 2. Token-by-token step pass (B = 1 -> exercises All-GPU S4 mtp_moe_allgpu.comp fast path!)
    eng.reset();
    for (size_t i = 0; i + 1 < toks.size(); ++i) {
        eng.step_dory2(toks[i], (int)i, true);
    }
    eng.dory2_eval_step_nll(toks.back(), (int)toks.size() - 1, 0);
    const float* step_ptr = (const float*)eng.b_lm_rb.mapped;
    std::vector<float> step_logits(step_ptr, step_ptr + V);

    // Compare both against PyTorch reference and against each other!
    Metrics mb = compare_logits(batch_logits, ref_logits);
    Metrics ms = compare_logits(step_logits,  ref_logits);
    Metrics mbs = compare_logits(batch_logits, step_logits);

    const char* qenv = std::getenv("OROCHI_DORY_QUANT");
    std::printf("[PARITY] quant=%-5s K=%d kv=%-9s | batch_vs_pt: max=%.4e mean=%.4e cos=%.6f top1=%d/%d | "
                "step_vs_pt: max=%.4e cos=%.6f top1=%d/%d | batch_vs_step: max=%.4e cos=%.6f\n",
                qenv ? qenv : "auto", K, kv_mode.c_str(),
                mb.max_abs, mb.mean_abs, mb.cos_sim, mb.argmax_a, mb.argmax_b,
                ms.max_abs, ms.cos_sim, ms.argmax_a, ms.argmax_b,
                mbs.max_abs, mbs.cos_sim);
    std::fflush(stdout);

    bool ok = true;
    // Note: in `last_loop` mode, full-batch prefill overwrites recurrent KV after all K loops of the chunk,
    // whereas token-by-token decode sees past tokens' Loop K-1 KV during Loop 0..K-1 (exact same semantics as PyTorch!).
    // So compare PyTorch full-seq against `batch_logits` always, AND compare `step_logits` against PyTorch in `per_loop` mode.
    if (max_abs_tol > 0.0 && mb.max_abs > max_abs_tol) {
        std::fprintf(stderr, "[PARITY FAIL] batch_vs_pt max_abs %.4e > tol %.4e\n", mb.max_abs, max_abs_tol);
        ok = false;
    }
    if (mb.cos_sim < min_cos) {
        std::fprintf(stderr, "[PARITY FAIL] batch_vs_pt cos %.6f < min %.6f\n", mb.cos_sim, min_cos);
        ok = false;
    }
    if (kv_mode == "per_loop") {
        if (max_abs_tol > 0.0 && ms.max_abs > max_abs_tol) {
            std::fprintf(stderr, "[PARITY FAIL] step_vs_pt max_abs %.4e > tol %.4e\n", ms.max_abs, max_abs_tol);
            ok = false;
        }
        if (ms.cos_sim < min_cos) {
            std::fprintf(stderr, "[PARITY FAIL] step_vs_pt cos %.6f < min %.6f\n", ms.cos_sim, min_cos);
            ok = false;
        }
        if (bs_tol > 0.0 && mbs.max_abs > bs_tol) {
            std::fprintf(stderr, "[PARITY FAIL] batch_vs_step max_abs %.4e > tol %.4e\n", mbs.max_abs, bs_tol);
            ok = false;
        }
    }

    eng.free_dory2_resources();
    return ok ? 0 : 1;
}
