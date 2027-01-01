#pragma once
// lora_jit.hpp — [v2.2-universal-lora] Zero-Overhead Universal Pure-C++17 JIT-Fused Multi-LoRA Engine
// Pure C++17, zero external dependencies, self-contained & thread-safe.
// Supports:
//   Formats:    GGUF LoRA (F32/F16/BF16/Q8_0, llama.cpp + MOSS/Comfy .lora_A.weight/.lora_B.weight),
//               Safetensors (F32/F16/BF16/F64/F8_E4M3/F8_E5M2), PEFT dirs (adapter_model.safetensors + adapter_config.json)
//   Algorithms: LoRA (lora_A/B, lora_down/up, lora_a/b, .default, rsLoRA, LoCon 4D conv flatten),
//               DoRA (.dora_scale & PEFT .lora_magnitude_vector, exact row magnitude + user_scale blending),
//               LyCORIS LoHa (hada_w1_a/b, hada_w2_a/b),
//               LyCORIS LoKr (lokr_w1/w2 full & factorized lokr_w1_a/b, lokr_w2_a/b),
//               Full & Bias Diff (.diff 2D/1D, .diff_b 1D)
//   Families:   LLM (blk.N.*), Qwen-Image-2.1, Qwen-Image, FLUX.3-Klein, Z-Image-Turbo, ACE-Step 1.5, MOSS-Image
//   Metadata:   Fast (<1 ms) header-only inspect_lora_header, scan_loras_dir, resolve_lora_in_dir (strict canonical containment)
// Fuses W_fused directly in FP32 row-by-row prior to S4/S8 quantization -> 0.00% runtime overhead, 0 MiB extra VRAM.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#define OROCHI_LORA_META_API 1

namespace orochi {
namespace lora {

struct LoraSpec {
    std::string path;
    float scale = 1.0f;
};

enum class LoraAlgo : uint8_t {
    LoRA = 0, // W' = W + sc * (B @ A) (+ optional DoRA row rescaling)
    LoHa = 1, // W' = W + sc * ((W1a @ W1b) * (W2a @ W2b)) (+ optional DoRA)
    LoKr = 2, // W' = W + sc * kron(W1, W2) (full or factorized) (+ optional DoRA)
    Diff = 3, // W' = W + user_scale * diff (2D matrix or 1D bias/norm vector)
};

struct LoraMatrix {
    std::string gguf_name;     // canonical GGUF/engine target name (e.g. "blk.0.attn_q.weight")
    std::string hf_name;       // cleaned source name (e.g. "model.layers.0.self_attn.q_proj.weight")
    int M = 0;                 // out_features (rows of target slice)
    int K = 0;                 // in_features  (cols of target slice)
    int r = 0;                 // LoRA/LoHa/LoKr primary rank (0 for full LoKr/Diff)
    float alpha = 0.0f;        // effective alpha
    float eff_scale = 0.0f;    // user_scale * base_scale
    float user_scale = 1.0f;   // raw user multiplier (for DoRA blending / Diff scaling)
    float base_scale = 1.0f;   // alpha / denom (or 1.0 for unfactorized LoKr / Diff)
    bool is_hf_layout = false; // true = HF split-half RoPE row order; false = GGUF source row order
    std::vector<float> A;      // LoRA: [r, K]; LoHa: W1b [r, K]
    std::vector<float> B;      // LoRA: [M, r]; LoHa: W1a [M, r]
    std::vector<float> dora_scale; // optional [M] DoRA row magnitude vector

    // Universal algorithm extensions
    LoraAlgo algo = LoraAlgo::LoRA;
    size_t adapter_idx = 0;
    bool is_locon = false;
    bool is_vec = false;       // true for 1D bias/norm vector diff (M=1, K=len)
    int slice_row_off = 0;     // row offset inside full matrix when sliced (e.g. LoKr gate_up/qkv split)
    int r2 = 0;                // LoHa branch-2 rank
    std::vector<float> A2;     // LoHa W2b [r2, K]
    std::vector<float> B2;     // LoHa W2a [M, r2]
    // LoKr factors: kron(W1 [m1,k1], W2 [m2,k2]) -> [m1*m2, k1*k2]
    int m1 = 0, k1 = 0, m2 = 0, k2 = 0, r1_kr = 0, r2_kr = 0;
    bool w1_fact = false, w2_fact = false;
    std::vector<float> W1, W1a, W1b;
    std::vector<float> W2, W2a, W2b;
    // Full / bias diff
    std::vector<float> diff_mat;
};

struct LoadedLoraInfo {
    std::string path;
    std::string format;      // "gguf", "safetensors", "peft-dir"
    float scale = 1.0f;
    float alpha = 0.0f;
    int r = 0;
    size_t n_targets = 0;
    std::string algo = "lora";
    std::string arch = "unknown";
};

struct LoraMeta {
    std::string name;         // sanitized relative filename or PEFT subdir name inside loras_dir
    std::string path;         // canonical resolved path (do NOT expose in external HTTP JSON)
    std::string format;       // "safetensors" | "peft-dir" | "gguf" | "unknown"
    std::string arch;         // "llm" | "flux3" | "qwen21" | "qwen_image" | "z_image" | "acestep" | "moss" | "sdxl" | "sd15" | "unknown"
    std::string algo;         // "lora" | "dora" | "loha" | "lokr" | "locon" | "diff" | "mixed" | "unknown"
    int         rank = 0;     // representative rank (0 for full diff / unknown)
    float       alpha = 0.0f; // representative alpha
    uint64_t    bytes = 0;    // artifact file size in bytes
    size_t      n_tensors = 0;// total tensor count in file header
    bool        valid = false;// true iff header parsed cleanly with >=1 adapter tensor
    std::string error;        // non-empty if !valid
};

namespace detail {

static inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = s | ((e + (127u - 15u)) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// OCP / IEEE FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mant; 0x7F/0xFF = NaN -> clamped to 0.0f)
static inline float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = (uint32_t)(b >> 7);
    uint32_t e = (uint32_t)((b >> 3) & 0x0Fu);
    uint32_t m = (uint32_t)(b & 0x07u);
    if (e == 15u && m == 7u) return 0.0f; // NaN -> safe 0
    if (e == 0u) {
        if (m == 0u) return s ? -0.0f : 0.0f;
        float v = std::ldexp((float)m, -9); // m * 2^-9
        return s ? -v : v;
    }
    uint32_t out = (s << 31) | ((e + (127u - 7u)) << 23) | (m << 20);
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

// IEEE FP8 E5M2 (exact top 8 bits of IEEE FP16; Inf/NaN clamped to 0.0f)
static inline float fp8_e5m2_to_f32(uint8_t b) {
    float v = fp16_bits_to_f32((uint16_t)((uint16_t)b << 8));
    return std::isfinite(v) ? v : 0.0f;
}

static inline bool read_exact_f(FILE* f, void* dst, size_t nbytes) {
    return nbytes == 0 || std::fread(dst, 1, nbytes, f) == nbytes;
}

static inline bool fseek_u64(FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (long long)off, SEEK_SET) == 0;
#else
    return fseeko(f, (off_t)off, SEEK_SET) == 0;
#endif
}

static inline bool read_u32_le(FILE* f, uint32_t& out) {
    uint8_t b[4];
    if (!read_exact_f(f, b, 4)) return false;
    out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return true;
}

static inline bool read_u64_le(FILE* f, uint64_t& out) {
    uint8_t b[8];
    if (!read_exact_f(f, b, 8)) return false;
    out = 0;
    for (int i = 0; i < 8; ++i) out |= (uint64_t)b[i] << (8 * i);
    return true;
}

static inline bool read_gguf_str(FILE* f, std::string& out) {
    uint64_t n = 0;
    if (!read_u64_le(f, n) || n > (64ULL << 20)) return false;
    out.resize((size_t)n);
    return read_exact_f(f, out.data(), (size_t)n);
}

static inline bool skip_gguf_val(FILE* f, uint32_t vtype, bool capture_num, double& out_num, bool& got_num,
                                 bool capture_str = false, std::string* out_str = nullptr) {
    got_num = false;
    switch (vtype) {
        case 0: { uint8_t v = 0; if (!read_exact_f(f, &v, 1)) return false; if (capture_num) { out_num = v; got_num = true; } return true; }
        case 1: { int8_t  v = 0; if (!read_exact_f(f, &v, 1)) return false; if (capture_num) { out_num = v; got_num = true; } return true; }
        case 2: { uint16_t v = 0; if (!read_exact_f(f, &v, 2)) return false; if (capture_num) { out_num = v; got_num = true; } return true; }
        case 3: { int16_t  v = 0; if (!read_exact_f(f, &v, 2)) return false; if (capture_num) { out_num = v; got_num = true; } return true; }
        case 4: { uint32_t v = 0; if (!read_u32_le(f, v)) return false; if (capture_num) { out_num = (double)v; got_num = true; } return true; }
        case 5: { uint32_t u = 0; if (!read_u32_le(f, u)) return false; int32_t v; std::memcpy(&v, &u, 4); if (capture_num) { out_num = (double)v; got_num = true; } return true; }
        case 6: { uint32_t u = 0; if (!read_u32_le(f, u)) return false; float v; std::memcpy(&v, &u, 4); if (capture_num) { out_num = (double)v; got_num = true; } return true; }
        case 7: { uint8_t v = 0; if (!read_exact_f(f, &v, 1)) return false; if (capture_num) { out_num = v ? 1.0 : 0.0; got_num = true; } return true; }
        case 8: {
            std::string s;
            if (!read_gguf_str(f, s)) return false;
            if (capture_str && out_str) *out_str = std::move(s);
            return true;
        }
        case 9: {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!read_u32_le(f, et) || !read_u64_le(f, cnt) || cnt > (64ULL << 20)) return false;
            double dummy = 0.0; bool gd = false;
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_gguf_val(f, et, false, dummy, gd)) return false;
            }
            return true;
        }
        case 10: { uint64_t v = 0; if (!read_u64_le(f, v)) return false; if (capture_num) { out_num = (double)v; got_num = true; } return true; }
        case 11: { uint64_t u = 0; if (!read_u64_le(f, u)) return false; int64_t v; std::memcpy(&v, &u, 8); if (capture_num) { out_num = (double)v; got_num = true; } return true; }
        case 12: { uint64_t u = 0; if (!read_u64_le(f, u)) return false; double v; std::memcpy(&v, &u, 8); if (capture_num) { out_num = v; got_num = true; } return true; }
        default: return false;
    }
}

static inline bool decode_ggml_to_f32(const uint8_t* raw, uint32_t gtype, size_t n_elems, std::vector<float>& dst) {
    dst.resize(n_elems);
    if (gtype == 0) { // F32
        std::memcpy(dst.data(), raw, n_elems * 4ULL);
        return true;
    }
    if (gtype == 1) { // F16
        const uint16_t* p = (const uint16_t*)raw;
        for (size_t i = 0; i < n_elems; ++i) dst[i] = fp16_bits_to_f32(p[i]);
        return true;
    }
    if (gtype == 30) { // BF16
        const uint16_t* p = (const uint16_t*)raw;
        for (size_t i = 0; i < n_elems; ++i) dst[i] = bf16_bits_to_f32(p[i]);
        return true;
    }
    if (gtype == 8) { // Q8_0 (32 elems, 2B f16 scale + 32 int8)
        if ((n_elems & 31ULL) != 0ULL) return false;
        size_t nb = n_elems >> 5;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = raw + b * 34ULL;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            float d = fp16_bits_to_f32(dh);
            const int8_t* qs = (const int8_t*)(blk + 2);
            for (int k = 0; k < 32; ++k) dst[b * 32ULL + (size_t)k] = d * (float)qs[k];
        }
        return true;
    }
    return false;
}

static inline uint64_t ggml_tensor_bytes(uint32_t gtype, uint64_t n_elems) {
    switch (gtype) {
        case 0:  return n_elems * 4ULL;
        case 1:  return n_elems * 2ULL;
        case 30: return n_elems * 2ULL;
        case 8:  return ((n_elems & 31ULL) == 0ULL) ? ((n_elems >> 5) * 34ULL) : 0ULL;
        default: return 0ULL;
    }
}

static inline uint64_t safetensors_dtype_bytes(const std::string& dt) {
    if (dt == "F32" || dt == "I32") return 4ULL;
    if (dt == "F16" || dt == "BF16") return 2ULL;
    if (dt == "F8_E4M3" || dt == "F8_E5M2") return 1ULL;
    if (dt == "F64" || dt == "I64") return 8ULL;
    return 0ULL;
}

static inline bool decode_st_to_f32(const uint8_t* raw, const std::string& dtype, size_t n_elems, std::vector<float>& dst) {
    if (dtype == "F32")  return decode_ggml_to_f32(raw, 0u, n_elems, dst);
    if (dtype == "F16")  return decode_ggml_to_f32(raw, 1u, n_elems, dst);
    if (dtype == "BF16") return decode_ggml_to_f32(raw, 30u, n_elems, dst);
    if (dtype == "F8_E4M3") {
        dst.resize(n_elems);
        for (size_t i = 0; i < n_elems; ++i) dst[i] = fp8_e4m3_to_f32(raw[i]);
        return true;
    }
    if (dtype == "F8_E5M2") {
        dst.resize(n_elems);
        for (size_t i = 0; i < n_elems; ++i) dst[i] = fp8_e5m2_to_f32(raw[i]);
        return true;
    }
    if (dtype == "F64") {
        dst.resize(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            double v = 0.0;
            std::memcpy(&v, raw + i * 8ULL, 8);
            dst[i] = (float)v;
        }
        return true;
    }
    if (dtype == "I32") {
        dst.resize(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            int32_t v = 0;
            std::memcpy(&v, raw + i * 4ULL, 4);
            dst[i] = (float)v;
        }
        return true;
    }
    if (dtype == "I64") {
        dst.resize(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            int64_t v = 0;
            std::memcpy(&v, raw + i * 8ULL, 8);
            dst[i] = (float)v;
        }
        return true;
    }
    return false;
}

static inline void fnv1a_bytes(uint64_t& h, const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
}

static inline void fnv1a_str(uint64_t& h, const std::string& s) {
    uint64_t n = s.size();
    fnv1a_bytes(h, &n, sizeof(n));
    fnv1a_bytes(h, s.data(), s.size());
}

static inline bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

static inline bool starts_with(const std::string& s, const std::string& pfx) {
    return s.size() >= pfx.size() && s.compare(0, pfx.size(), pfx) == 0;
}

static inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

static inline bool is_all_digits(const std::string& s) {
    if (s.empty()) return false;
    for (char c : s) if (!std::isdigit((unsigned char)c)) return false;
    return true;
}

static inline bool file_exists_any(const std::string& p) {
    std::error_code ec;
    return std::filesystem::exists(p, ec);
}

static inline std::string read_text_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// Lightweight JSON helpers for safetensors headers & PEFT adapter_config.json
static inline void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

static inline bool parse_json_str(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '\\' && i < s.size()) {
            char e = s[i++];
            if (e == '"' || e == '\\' || e == '/') out.push_back(e);
            else if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else out.push_back(e);
        } else if (c == '"') {
            return true;
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static inline bool find_json_key(const std::string& js, const char* key, size_t& vp, size_t start = 0, size_t end = std::string::npos) {
    if (end == std::string::npos || end > js.size()) end = js.size();
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = start;
    while (pos < end) {
        pos = js.find(pat, pos);
        if (pos == std::string::npos || pos >= end) return false;
        size_t c = pos + pat.size();
        while (c < end && (js[c] == ' ' || js[c] == '\t' || js[c] == '\r' || js[c] == '\n')) ++c;
        if (c < end && js[c] == ':') {
            ++c;
            while (c < end && (js[c] == ' ' || js[c] == '\t' || js[c] == '\r' || js[c] == '\n')) ++c;
            vp = c;
            return true;
        }
        pos += pat.size();
    }
    return false;
}

static inline bool find_json_object_span(const std::string& js, size_t open_pos, size_t& close_pos) {
    if (open_pos >= js.size() || js[open_pos] != '{') return false;
    int depth = 0;
    bool in_str = false;
    for (size_t i = open_pos; i < js.size(); ++i) {
        char c = js[i];
        if (in_str) {
            if (c == '\\') { ++i; continue; }
            if (c == '"') in_str = false;
        } else {
            if (c == '"') in_str = true;
            else if (c == '{') ++depth;
            else if (c == '}') {
                --depth;
                if (depth == 0) { close_pos = i; return true; }
            }
        }
    }
    return false;
}

static inline double parse_json_num(const std::string& js, const char* key, double def, size_t start = 0, size_t end = std::string::npos) {
    size_t vp = 0;
    if (!find_json_key(js, key, vp, start, end)) return def;
    if (vp >= js.size() || js[vp] == 'n') return def;
    if (js[vp] == '"') {
        std::string sv;
        size_t p = vp;
        if (!parse_json_str(js, p, sv) || sv.empty()) return def;
        char* ep = nullptr;
        double v = std::strtod(sv.c_str(), &ep);
        return (ep != sv.c_str() && std::isfinite(v)) ? v : def;
    }
    char* ep = nullptr;
    double v = std::strtod(js.c_str() + vp, &ep);
    return (ep != js.c_str() + vp && std::isfinite(v)) ? v : def;
}

static inline bool parse_json_num_opt(const std::string& js, const char* key, double& out, size_t start = 0, size_t end = std::string::npos) {
    size_t vp = 0;
    if (!find_json_key(js, key, vp, start, end)) return false;
    if (vp >= js.size() || js[vp] == 'n') return false;
    if (js[vp] == '"') {
        std::string sv;
        size_t p = vp;
        if (!parse_json_str(js, p, sv) || sv.empty()) return false;
        char* ep = nullptr;
        double v = std::strtod(sv.c_str(), &ep);
        if (ep != sv.c_str() && std::isfinite(v)) { out = v; return true; }
        return false;
    }
    char* ep = nullptr;
    double v = std::strtod(js.c_str() + vp, &ep);
    if (ep != js.c_str() + vp && std::isfinite(v)) { out = v; return true; }
    return false;
}

static inline bool parse_json_bool(const std::string& js, const char* key, bool def, size_t start = 0, size_t end = std::string::npos) {
    size_t vp = 0;
    if (!find_json_key(js, key, vp, start, end)) return def;
    if (js.compare(vp, 4, "true") == 0) return true;
    if (js.compare(vp, 5, "false") == 0) return false;
    if (js[vp] == '"') {
        std::string sv;
        size_t p = vp;
        if (parse_json_str(js, p, sv)) {
            sv = to_lower_ascii(sv);
            if (sv == "true" || sv == "1") return true;
            if (sv == "false" || sv == "0") return false;
        }
    }
    return def;
}

static inline bool parse_json_str_val(const std::string& js, const char* key, std::string& out, size_t start = 0, size_t end = std::string::npos) {
    size_t vp = 0;
    if (!find_json_key(js, key, vp, start, end)) return false;
    size_t p = vp;
    return parse_json_str(js, p, out);
}

// Parse flat { "pattern": number } dict (for PEFT rank_pattern / alpha_pattern)
static inline std::vector<std::pair<std::string, double>> parse_json_pattern_map(const std::string& js, const char* key) {
    std::vector<std::pair<std::string, double>> out;
    size_t vp = 0, end = 0;
    if (!find_json_key(js, key, vp) || vp >= js.size() || js[vp] != '{') return out;
    if (!find_json_object_span(js, vp, end)) return out;
    size_t i = vp + 1;
    while (i < end) {
        skip_ws(js, i);
        if (i >= end || js[i] == '}') break;
        if (js[i] == ',') { ++i; continue; }
        std::string k;
        if (!parse_json_str(js, i, k)) break;
        skip_ws(js, i);
        if (i >= end || js[i] != ':') break;
        ++i;
        skip_ws(js, i);
        char* ep = nullptr;
        double v = std::strtod(js.c_str() + i, &ep);
        if (ep == js.c_str() + i || !std::isfinite(v)) break;
        out.push_back({std::move(k), v});
        i = (size_t)(ep - js.c_str());
    }
    return out;
}

static inline bool pattern_matches_key(const std::string& mod_key, const std::string& pat) {
    if (pat.empty()) return false;
    if (mod_key == pat || ends_with(mod_key, "." + pat) || ends_with(mod_key, pat)) return true;
    return mod_key.find(pat) != std::string::npos;
}

struct StMetadataHints {
    bool has_alpha = false;
    double alpha = 0.0;
    bool has_r = false;
    int r = 0;
    bool use_rslora = false;
    std::string arch_hint;
};

// Parse safetensors __metadata__ object (Diffusers lora_adapter_metadata + Kohya ss_network_*)
static inline void parse_safetensors_metadata(const std::string& hdr, size_t obj_start, size_t obj_end, StMetadataHints& out) {
    // 1. Diffusers lora_adapter_metadata (nested JSON encoded as a JSON string)
    std::string nested;
    if (parse_json_str_val(hdr, "lora_adapter_metadata", nested, obj_start, obj_end) && !nested.empty()) {
        double v = 0.0;
        if (parse_json_num_opt(nested, "transformer.lora_alpha", v) ||
            parse_json_num_opt(nested, "lora_alpha", v) ||
            parse_json_num_opt(nested, "unet.lora_alpha", v)) {
            out.has_alpha = true;
            out.alpha = v;
        }
        if (parse_json_num_opt(nested, "transformer.r", v) ||
            parse_json_num_opt(nested, "r", v) ||
            parse_json_num_opt(nested, "unet.r", v)) {
            out.has_r = true;
            out.r = (int)std::llround(v);
        }
        if (parse_json_bool(nested, "transformer.use_rslora", false) ||
            parse_json_bool(nested, "use_rslora", false) ||
            parse_json_bool(nested, "unet.use_rslora", false)) {
            out.use_rslora = true;
        }
    }
    // 2. Kohya / sd-scripts / ai-toolkit ss_network_* keys
    double kv = 0.0;
    if (!out.has_alpha && parse_json_num_opt(hdr, "ss_network_alpha", kv, obj_start, obj_end)) {
        out.has_alpha = true;
        out.alpha = kv;
    }
    if (!out.has_r && parse_json_num_opt(hdr, "ss_network_dim", kv, obj_start, obj_end)) {
        out.has_r = true;
        out.r = (int)std::llround(kv);
    }
    std::string net_args;
    if (parse_json_str_val(hdr, "ss_network_args", net_args, obj_start, obj_end) && !net_args.empty()) {
        std::string lo = to_lower_ascii(net_args);
        if (lo.find("rslora") != std::string::npos || lo.find("rs_lora") != std::string::npos) {
            if (parse_json_bool(net_args, "rs_lora", false) ||
                parse_json_bool(net_args, "use_rslora", false) ||
                lo.find("rslora\": \"true") != std::string::npos ||
                lo.find("rslora\":\"true") != std::string::npos ||
                lo.find("rslora\": true") != std::string::npos ||
                lo.find("rslora\":true") != std::string::npos ||
                lo.find("rs_lora=true") != std::string::npos) {
                out.use_rslora = true;
            }
        }
    }
    // 3. Fallback architecture hints (used ONLY when tensor-key fingerprinting is inconclusive)
    std::string ah;
    if (parse_json_str_val(hdr, "ss_base_model_version", ah, obj_start, obj_end) && !ah.empty()) {
        out.arch_hint = ah;
    } else if (parse_json_str_val(hdr, "modelspec.architecture", ah, obj_start, obj_end) && !ah.empty()) {
        out.arch_hint = ah;
    }
}

// Match LoRA-style tensor suffix with optional ".<adapter>" infix and optional ".weight" tail:
// e.g. ".lora_A.weight", ".lora_A.default.weight", ".lora_A", ".lora_down.weight", ".lora.down.weight"
static inline bool match_lora_tag(const std::string& name, const char* tag, std::string& out_base) {
    const size_t tlen = std::strlen(tag);
    size_t pos = name.rfind(tag);
    if (pos == std::string::npos) return false;
    std::string tail = name.substr(pos + tlen);
    if (tail.empty() || tail == ".weight") {
        out_base = name.substr(0, pos);
        return true;
    }
    if (tail.size() > 8 && tail[0] == '.' && ends_with(tail, ".weight")) {
        std::string mid = tail.substr(1, tail.size() - 8);
        if (!mid.empty() && mid.find('.') == std::string::npos) {
            out_base = name.substr(0, pos);
            return true;
        }
    }
    return false;
}

static inline bool match_exact_suffix_opt_weight(const std::string& name, const char* suf, std::string& out_base) {
    const size_t slen = std::strlen(suf);
    if (ends_with(name, suf)) {
        out_base = name.substr(0, name.size() - slen);
        return true;
    }
    std::string sw = std::string(suf) + ".weight";
    if (ends_with(name, sw)) {
        out_base = name.substr(0, name.size() - sw.size());
        return true;
    }
    return false;
}

enum class ParsedRole : uint8_t {
    None = 0,
    LoraA, LoraB, LoraMid,
    DoraScale,
    Alpha,
    HadaW1A, HadaW1B, HadaW2A, HadaW2B,
    LokrW1, LokrW1A, LokrW1B, LokrW2, LokrW2A, LokrW2B,
    Diff, DiffB
};

// Classify a safetensors/GGUF LoRA tensor name into (base_module_key, role)
static inline ParsedRole classify_lora_tensor_name(const std::string& name, std::string& out_base) {
    // DoRA magnitude vectors (Comfy/LyCORIS .dora_scale AND PEFT .lora_magnitude_vector[.default.weight])
    if (match_lora_tag(name, ".lora_magnitude_vector", out_base)) return ParsedRole::DoraScale;
    if (match_exact_suffix_opt_weight(name, ".dora_scale", out_base)) return ParsedRole::DoraScale;
    // Alpha scalars
    if (ends_with(name, ".lora_alpha")) { out_base = name.substr(0, name.size() - 11); return ParsedRole::Alpha; }
    if (ends_with(name, ".alpha"))      { out_base = name.substr(0, name.size() - 6);  return ParsedRole::Alpha; }
    // LyCORIS LoHa
    if (match_exact_suffix_opt_weight(name, ".hada_w1_a", out_base)) return ParsedRole::HadaW1A;
    if (match_exact_suffix_opt_weight(name, ".hada_w1_b", out_base)) return ParsedRole::HadaW1B;
    if (match_exact_suffix_opt_weight(name, ".hada_w2_a", out_base)) return ParsedRole::HadaW2A;
    if (match_exact_suffix_opt_weight(name, ".hada_w2_b", out_base)) return ParsedRole::HadaW2B;
    // LyCORIS LoKr (check _a/_b BEFORE bare _w1/_w2!)
    if (match_exact_suffix_opt_weight(name, ".lokr_w1_a", out_base)) return ParsedRole::LokrW1A;
    if (match_exact_suffix_opt_weight(name, ".lokr_w1_b", out_base)) return ParsedRole::LokrW1B;
    if (match_exact_suffix_opt_weight(name, ".lokr_w2_a", out_base)) return ParsedRole::LokrW2A;
    if (match_exact_suffix_opt_weight(name, ".lokr_w2_b", out_base)) return ParsedRole::LokrW2B;
    if (match_exact_suffix_opt_weight(name, ".lokr_w1", out_base))   return ParsedRole::LokrW1;
    if (match_exact_suffix_opt_weight(name, ".lokr_w2", out_base))   return ParsedRole::LokrW2;
    // Standard LoRA / LoCon (PEFT, Kohya, Diffusers, ComfyUI, llama.cpp, MOSS)
    if (match_lora_tag(name, ".lora_A", out_base))    return ParsedRole::LoraA;
    if (match_lora_tag(name, ".lora_B", out_base))    return ParsedRole::LoraB;
    if (match_lora_tag(name, ".lora_down", out_base)) return ParsedRole::LoraA;
    if (match_lora_tag(name, ".lora_up", out_base))   return ParsedRole::LoraB;
    if (match_lora_tag(name, ".lora_a", out_base))    return ParsedRole::LoraA;
    if (match_lora_tag(name, ".lora_b", out_base))    return ParsedRole::LoraB;
    if (match_lora_tag(name, ".lora_mid", out_base))  return ParsedRole::LoraMid;
    if (match_lora_tag(name, ".lora.down", out_base)) return ParsedRole::LoraA;
    if (match_lora_tag(name, ".lora.up", out_base))   return ParsedRole::LoraB;
    if (match_lora_tag(name, "_lora.down", out_base)) return ParsedRole::LoraA;
    if (match_lora_tag(name, "_lora.up", out_base))   return ParsedRole::LoraB;
    // Full & bias diff
    if (ends_with(name, ".diff_b")) { out_base = name.substr(0, name.size() - 7); return ParsedRole::DiffB; }
    if (ends_with(name, ".diff"))   { out_base = name.substr(0, name.size() - 5); return ParsedRole::Diff; }
    return ParsedRole::None;
}

// Fingerprint architecture from actual tensor keys FIRST, metadata hint second!
static inline std::string detect_lora_arch(const std::vector<std::string>& keys, const std::string& meta_hint) {
    bool has_flux3 = false;
    bool has_tblocks = false;
    bool has_qwen_v1 = false;
    bool has_qwen21 = false;
    bool has_zimage = false;
    bool has_acestep = false;
    bool has_moss = false;
    bool has_llm = false;
    bool has_sd_unet = false;
    bool has_sdxl = false;

    for (const auto& k : keys) {
        if (k.find("content_mode_blocks.") != std::string::npos ||
            k.find("mode_blocks.image") != std::string::npos ||
            k.find("txt_mode_blocks.") != std::string::npos ||
            k.find("image_blocks.") != std::string::npos ||
            (k.find("single_transformer_blocks.") != std::string::npos && k.find("ff.linear_") != std::string::npos) ||
            (k.find("single_blocks.") != std::string::npos && k.find("mlp_in") != std::string::npos)) {
            has_flux3 = true;
        }
        if (k.find("transformer_blocks.") != std::string::npos ||
            k.find("lora_unet_transformer_blocks_") != std::string::npos) {
            has_tblocks = true;
            if (k.find("add_q_proj") != std::string::npos ||
                k.find("to_add_out") != std::string::npos ||
                k.find("txt_mlp") != std::string::npos ||
                k.find("img_mlp.net") != std::string::npos) {
                has_qwen_v1 = true;
            }
            if (k.find("img_mlp.gate_up") != std::string::npos ||
                k.find("img_mlp.gate_layer") != std::string::npos ||
                k.find("img_mlp.proj") != std::string::npos ||
                k.find("img_mlp.out") != std::string::npos ||
                k.find("img_mlp_gate_up") != std::string::npos ||
                k.find("img_mlp_gate_layer") != std::string::npos ||
                k.find("img_mlp_out") != std::string::npos) {
                has_qwen21 = true;
            }
        }
        if (k.find("context_refiner.") != std::string::npos ||
            k.find("noise_refiner.") != std::string::npos ||
            k.find("lora_unet_context_refiner_") != std::string::npos ||
            k.find("lora_unet_noise_refiner_") != std::string::npos ||
            (k.find("layers.") != std::string::npos &&
             (k.find(".attention.qkv") != std::string::npos || k.find(".feed_forward.w1") != std::string::npos ||
              k.find(".feed_forward.w2") != std::string::npos || k.find(".feed_forward.w3") != std::string::npos)) ||
            (k.find("lora_unet_layers_") != std::string::npos &&
             (k.find("attention_qkv") != std::string::npos || k.find("feed_forward_w") != std::string::npos))) {
            has_zimage = true;
        }
        if (k.find(".cross_attn.q_proj") != std::string::npos ||
            k.find(".cross_attn.k_proj") != std::string::npos ||
            k.find("decoder.layers.") != std::string::npos ||
            k.find("encoder.lyric_encoder.") != std::string::npos) {
            has_acestep = true;
        }
        if (k.find(".proj.ffn_up_gate") != std::string::npos ||
            k.find(".proj.ffn_down") != std::string::npos ||
            k.find(".proj.attn_q") != std::string::npos ||
            k.find(".proj.ffn_gate") != std::string::npos) {
            has_moss = true;
        }
        if (starts_with(k, "blk.") ||
            k.find(".self_attn.q_proj") != std::string::npos ||
            k.find(".self_attn.k_proj") != std::string::npos ||
            k.find(".self_attn.v_proj") != std::string::npos ||
            k.find(".self_attn.o_proj") != std::string::npos ||
            k.find(".mlp.gate_proj") != std::string::npos ||
            k.find(".mlp.up_proj") != std::string::npos ||
            k.find(".mlp.down_proj") != std::string::npos ||
            k.find(".linear_attn.in_proj_qkv") != std::string::npos ||
            k.find(".mixer.out_proj") != std::string::npos ||
            k.find(".mixer.z_proj") != std::string::npos ||
            k.find(".mixer.up_proj") != std::string::npos ||
            k.find(".mixer.down_proj") != std::string::npos ||
            k.find(".loop_conditioning.") != std::string::npos) {
            has_llm = true;
        }
        if (k.find("lora_unet_down_blocks_") != std::string::npos ||
            k.find("lora_unet_up_blocks_") != std::string::npos ||
            k.find("lora_unet_mid_block_") != std::string::npos ||
            k.find("down_blocks.") != std::string::npos) {
            has_sd_unet = true;
        }
        if (k.find("lora_te2_") != std::string::npos ||
            k.find("text_encoder_2.") != std::string::npos) {
            has_sdxl = true;
        }
    }

    if (has_flux3) return "flux3";
    if (has_tblocks) {
        if (has_qwen_v1) return "qwen_image";
        if (has_qwen21)  return "qwen21";
    }
    if (has_zimage)  return "z_image";
    if (has_acestep) return "acestep";
    if (has_moss)    return "moss";
    if (has_llm)     return "llm";
    if (has_sdxl)    return "sdxl";
    if (has_sd_unet) {
        std::string lo = to_lower_ascii(meta_hint);
        if (lo.find("sdxl") != std::string::npos || lo.find("xl") != std::string::npos) return "sdxl";
        return "sd15";
    }
    // Fallback metadata hint when keys didn't uniquely fingerprint
    if (!meta_hint.empty()) {
        std::string lo = to_lower_ascii(meta_hint);
        if (lo.find("flux3") != std::string::npos || lo.find("klein") != std::string::npos) return "flux3";
        if (lo.find("qwen_image_2") != std::string::npos || lo.find("qwen21") != std::string::npos) return "qwen21";
        if (lo.find("qwen_image") != std::string::npos) return "qwen_image";
        if (lo.find("z_image") != std::string::npos || lo.find("z-image") != std::string::npos) return "z_image";
        if (lo.find("acestep") != std::string::npos) return "acestep";
        if (lo.find("moss") != std::string::npos) return "moss";
        if (lo.find("sdxl") != std::string::npos) return "sdxl";
        if (lo.find("sd_1") != std::string::npos || lo.find("sd15") != std::string::npos || lo.find("v1-5") != std::string::npos) return "sd15";
        if (lo.find("llama") != std::string::npos || lo.find("qwen") != std::string::npos ||
            lo.find("gemma") != std::string::npos || lo.find("mistral") != std::string::npos ||
            lo.find("deepseek") != std::string::npos || lo.find("phi") != std::string::npos) return "llm";
    }
    return "unknown";
}

static inline std::string classify_algo_summary(bool has_lora, bool has_dora, bool has_loha,
                                                bool has_lokr, bool has_locon, bool has_diff) {
    int n_fam = 0;
    if (has_loha) ++n_fam;
    if (has_lokr) ++n_fam;
    if (has_diff) ++n_fam;
    if (has_lora || has_dora || has_locon) ++n_fam;
    if (n_fam == 0) return "unknown";
    if (n_fam > 1) return "mixed";
    if (has_loha) return "loha";
    if (has_lokr) return "lokr";
    if (has_diff) return "diff";
    if (has_dora) return "dora";
    if (has_locon) return "locon";
    return "lora";
}

// Strict path containment check using path components (immune to prefix collisions like /loras vs /loras_evil)
static inline bool path_is_within_dir(const std::filesystem::path& canon_dir,
                                      const std::filesystem::path& canon_target) {
    std::vector<std::string> dparts, tparts;
    for (const auto& p : canon_dir) {
        std::string s = p.string();
        if (!s.empty() && s != ".") dparts.push_back(std::move(s));
    }
    for (const auto& p : canon_target) {
        std::string s = p.string();
        if (!s.empty() && s != ".") tparts.push_back(std::move(s));
    }
    if (dparts.empty() || tparts.size() <= dparts.size()) return false;
    for (size_t i = 0; i < dparts.size(); ++i) {
        if (tparts[i] != dparts[i]) return false;
    }
    return true;
}

} // namespace detail

// Parse CLI/API spec "path" or "path:scale" (Windows drive-letter safe; preserves paths containing ':').
static inline bool parse_lora_spec(const std::string& spec, LoraSpec& out) {
    if (spec.empty()) return false;
    if (detail::file_exists_any(spec)) {
        out.path = spec;
        out.scale = 1.0f;
        return true;
    }
    size_t colon = spec.rfind(':');
    size_t slash = spec.find_last_of("/\\");
    if (colon != std::string::npos && colon > 0 &&
        (slash == std::string::npos || colon > slash) &&
        !(colon == 1 && std::isalpha((unsigned char)spec[0]))) {
        std::string p = spec.substr(0, colon);
        std::string s = spec.substr(colon + 1);
        if (!p.empty() && !s.empty()) {
            char* ep = nullptr;
            float sc = std::strtof(s.c_str(), &ep);
            if (ep == s.c_str() + s.size() && std::isfinite(sc)) {
                out.path = std::move(p);
                out.scale = sc;
                return true;
            }
        }
    }
    out.path = spec;
    out.scale = 1.0f;
    return true;
}

static inline std::vector<LoraSpec> parse_lora_specs(const std::vector<std::string>& raw_specs) {
    std::vector<LoraSpec> out;
    out.reserve(raw_specs.size());
    for (const auto& s : raw_specs) {
        LoraSpec ls;
        if (parse_lora_spec(s, ls)) out.push_back(std::move(ls));
    }
    return out;
}

// Resolve directory or file path to actual LoRA artifact + format ("gguf" vs "peft-safetensors").
static inline bool resolve_lora_file(const std::string& in_path, std::string& out_file,
                                     std::string& out_cfg_file, bool& out_is_gguf) {
    namespace fs = std::filesystem;
    std::error_code ec;
    out_cfg_file.clear();
    if (!fs::exists(in_path, ec)) return false;
    if (fs::is_directory(in_path, ec)) {
        fs::path st = fs::path(in_path) / "adapter_model.safetensors";
        if (fs::is_regular_file(st, ec)) {
            out_file = st.string();
            fs::path cfg = fs::path(in_path) / "adapter_config.json";
            if (fs::is_regular_file(cfg, ec)) out_cfg_file = cfg.string();
            out_is_gguf = false;
            return true;
        }
        return false;
    }
    if (!fs::is_regular_file(in_path, ec)) return false;
    out_file = in_path;
    if (detail::ends_with(in_path, ".safetensors")) {
        fs::path cfg = fs::path(in_path).parent_path() / "adapter_config.json";
        if (fs::is_regular_file(cfg, ec)) out_cfg_file = cfg.string();
        out_is_gguf = false;
        return true;
    }
    // Check GGUF magic header
    FILE* f = std::fopen(in_path.c_str(), "rb");
    if (!f) return false;
    char mg[4]{};
    bool ok = detail::read_exact_f(f, mg, 4) && std::memcmp(mg, "GGUF", 4) == 0;
    std::fclose(f);
    if (ok) {
        out_is_gguf = true;
        return true;
    }
    return false;
}

// Deterministic FNV-1a 64-bit cache suffix ".lora_<16hex>" over canonical paths, sizes, mtimes, and scales.
static inline std::string compute_cache_suffix(const std::vector<LoraSpec>& specs) {
    if (specs.empty()) return "";
    namespace fs = std::filesystem;
    uint64_t h = 14695981039346656037ULL;
    uint64_t cnt = specs.size();
    detail::fnv1a_bytes(h, &cnt, sizeof(cnt));
    for (const auto& sp : specs) {
        std::string resolved, cfg_file;
        bool is_gguf = false;
        std::error_code ec;
        std::string key_path = sp.path;
        if (resolve_lora_file(sp.path, resolved, cfg_file, is_gguf)) {
            fs::path cp = fs::canonical(resolved, ec);
            key_path = ec ? resolved : cp.string();
        } else {
            fs::path cp = fs::weakly_canonical(sp.path, ec);
            if (!ec) key_path = cp.string();
        }
        detail::fnv1a_str(h, key_path);
        uint64_t fsz = 0, mtime_ns = 0;
        if (!resolved.empty()) {
            fsz = fs::file_size(resolved, ec);
            if (ec) { fsz = 0; ec.clear(); }
            auto wt = fs::last_write_time(resolved, ec);
            if (!ec) {
                mtime_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(wt.time_since_epoch()).count();
            }
        }
        detail::fnv1a_bytes(h, &fsz, sizeof(fsz));
        detail::fnv1a_bytes(h, &mtime_ns, sizeof(mtime_ns));
        if (!cfg_file.empty()) {
            uint64_t csz = fs::file_size(cfg_file, ec);
            if (ec) { csz = 0; ec.clear(); }
            auto cwt = fs::last_write_time(cfg_file, ec);
            uint64_t cmt = ec ? 0ULL : (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(cwt.time_since_epoch()).count();
            detail::fnv1a_bytes(h, &csz, sizeof(csz));
            detail::fnv1a_bytes(h, &cmt, sizeof(cmt));
        }
        float sc_norm = (sp.scale == 0.0f) ? 0.0f : sp.scale;
        uint32_t sc_bits = 0;
        std::memcpy(&sc_bits, &sc_norm, 4);
        detail::fnv1a_bytes(h, &sc_bits, sizeof(sc_bits));
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), ".lora_%016llx", (unsigned long long)h);
    return std::string(buf);
}

// Canonical HF PEFT weight/module name -> GGUF tensor name (backwards-compatible across LLM & Qwen-Image-2.1).
static inline std::string hf_to_gguf_tensor_name(const std::string& raw_base) {
    std::string s = raw_base;
    while (detail::starts_with(s, "base_model.model.")) s = s.substr(17);
    if (detail::starts_with(s, "base_model.")) s = s.substr(11);
    if (detail::ends_with(s, ".weight")) s = s.substr(0, s.size() - 7);
    if (detail::ends_with(s, ".default")) s = s.substr(0, s.size() - 8);

    // Strip known language-model wrapper prefixes cleanly
    const char* layer_pfxs[] = {
        "model.language_model.layers.",
        "language_model.model.layers.",
        "model.layers.",
        "language_model.layers.",
        "layers."
    };
    for (const char* pfx : layer_pfxs) {
        size_t plen = std::strlen(pfx);
        if (s.compare(0, plen, pfx) == 0) {
            size_t dot = s.find('.', plen);
            if (dot != std::string::npos) {
                std::string lidx = s.substr(plen, dot - plen);
                if (detail::is_all_digits(lidx)) {
                    std::string tail = s.substr(dot + 1);
                    std::string bp = "blk." + lidx + ".";
                    if (tail == "self_attn.q_proj")            return bp + "attn_q.weight";
                    if (tail == "self_attn.k_proj")            return bp + "attn_k.weight";
                    if (tail == "self_attn.v_proj")            return bp + "attn_v.weight";
                    if (tail == "self_attn.o_proj")            return bp + "attn_output.weight";
                    if (tail == "mlp.gate_proj")               return bp + "ffn_gate.weight";
                    if (tail == "mlp.up_proj")                 return bp + "ffn_up.weight";
                    if (tail == "mlp.down_proj")               return bp + "ffn_down.weight";
                    if (tail == "linear_attn.in_proj_qkv")     return bp + "attn_qkv.weight";
                    if (tail == "linear_attn.in_proj_z")       return bp + "attn_gate.weight";
                    if (tail == "linear_attn.out_proj")        return bp + "ssm_out.weight";
                    if (tail == "mlp.shared_expert.gate_proj") return bp + "ffn_gate_shexp.weight";
                    if (tail == "mlp.shared_expert.up_proj")   return bp + "ffn_up_shexp.weight";
                    if (tail == "mlp.shared_expert.down_proj") return bp + "ffn_down_shexp.weight";
                    if (tail == "self_attn.gate_proj")         return bp + "attn_gate.weight";
                    if (tail == "self_attn.qkv_proj")          return bp + "attn_qkv.weight";
                    // [v2.4-dory2] NVIDIA-Nemotron-Labs-Dory2.0-4B LoRA targets
                    if (tail == "mixer.q_proj")                return bp + "attn_q.weight";
                    if (tail == "mixer.k_proj")                return bp + "attn_k.weight";
                    if (tail == "mixer.v_proj")                return bp + "attn_v.weight";
                    if (tail == "mixer.o_proj")                return bp + "attn_output.weight";
                    if (tail == "mixer.z_proj")                return bp + "attn_gate.weight";
                    if (tail == "mixer.a_proj")                return bp + "ssm_alpha.weight";
                    if (tail == "mixer.b_proj")                return bp + "ssm_beta.weight";
                    if (tail == "mixer.out_proj")              return bp + "ssm_out.weight";
                    if (tail == "mixer.up_proj")               return bp + "ffn_up.weight";
                    if (tail == "mixer.down_proj")             return bp + "ffn_down.weight";
                    if (tail == "mixer.shared_expert.up_proj")   return bp + "ffn_up_shexp.weight";
                    if (tail == "mixer.shared_expert.down_proj") return bp + "ffn_down_shexp.weight";
                    if (tail == "mixer.router")                  return bp + "ffn_gate_inp.weight";
                    if (tail == "loop_conditioning.gamma_head")   return bp + "loop_gamma.weight";
                    if (tail == "loop_conditioning.beta_head")    return bp + "loop_beta.weight";
                    if (tail == "loop_conditioning.gate_head")    return bp + "loop_gate.weight";
                    if (tail == "loop_conditioning.adapter_gate") return bp + "loop_adapter_gate.weight";
                    if (tail == "loop_conditioning.down_proj")    return bp + "loop_adapter_down.weight";
                    if (tail == "loop_conditioning.up_proj")      return bp + "loop_adapter_up.weight";
                }
            }
        }
    }
    if (s == "lm_head" || s == "model.lm_head" || s == "language_model.lm_head")
        return "output.weight";
    if (s == "model.embed_tokens" || s == "embed_tokens" ||
        s == "model.language_model.embed_tokens" || s == "language_model.model.embed_tokens")
        return "token_embd.weight";
    // [v2.1-qwen-image] ComfyUI / Diffusers Qwen-Image-2.1 DiT keys
    if (detail::starts_with(s, "diffusion_model.transformer_blocks."))
        return s.substr(16) + ".weight";
    if (detail::starts_with(s, "transformer.transformer_blocks."))
        return s.substr(12) + ".weight";
    if (detail::starts_with(s, "transformer_blocks."))
        return s + ".weight";
    if (detail::starts_with(s, "lora_unet_transformer_blocks_")) {
        std::string tail = s.substr(29);
        size_t us = tail.find('_');
        if (us != std::string::npos) {
            std::string bidx = tail.substr(0, us);
            if (detail::is_all_digits(bidx)) {
                std::string r = tail.substr(us + 1);
                std::string bp = "transformer_blocks." + bidx + ".";
                if (r == "attn_to_q")          return bp + "attn.to_q.weight";
                if (r == "attn_to_k")          return bp + "attn.to_k.weight";
                if (r == "attn_to_v")          return bp + "attn.to_v.weight";
                if (r == "attn_to_out_0")      return bp + "attn.to_out.0.weight";
                if (r == "img_mlp_gate_up")    return bp + "img_mlp.gate_up.weight";
                if (r == "img_mlp_gate_layer") return bp + "img_mlp.gate_layer.weight";
                if (r == "img_mlp_proj")       return bp + "img_mlp.proj.weight";
                if (r == "img_mlp_out")        return bp + "img_mlp.out.weight";
            }
        }
    }
    if (detail::starts_with(s, "blk.")) return s + ".weight";
    return s + ".weight";
}

// Collect universal cross-architecture canonical aliases for indexing into LoraSet::by_alias
static inline std::vector<std::string> collect_canonical_aliases(const std::string& raw_base,
                                                                 const std::string& gguf_name,
                                                                 const std::string& hf_name,
                                                                 bool is_bias = false) {
    std::vector<std::string> out;
    auto add = [&](const std::string& k) {
        if (k.empty()) return;
        for (const auto& ex : out) if (ex == k) return;
        out.push_back(k);
    };
    const std::string ext = is_bias ? ".bias" : ".weight";

    add(gguf_name);
    add(hf_name);

    std::string s = raw_base;
    while (detail::starts_with(s, "base_model.model.")) s = s.substr(17);
    if (detail::starts_with(s, "base_model.")) s = s.substr(11);
    if (detail::ends_with(s, ".weight")) s = s.substr(0, s.size() - 7);
    if (detail::ends_with(s, ".bias"))   s = s.substr(0, s.size() - 5);
    if (detail::ends_with(s, ".default")) s = s.substr(0, s.size() - 8);
    add(s + ext);

    // Strip common DiT outer wrapper prefixes cleanly
    std::string stripped = s;
    if (detail::starts_with(stripped, "diffusion_model.")) stripped = stripped.substr(16);
    else if (detail::starts_with(stripped, "transformer.")) stripped = stripped.substr(12);
    else if (detail::starts_with(stripped, "model.diffusion_model.")) stripped = stripped.substr(22);
    if (stripped != s) add(stripped + ext);

    // 1. ACE-Step 1.5 PEFT keys: "layers.N.{self_attn,cross_attn,mlp}.*" -> "decoder.layers.N.*"
    if (detail::starts_with(stripped, "layers.")) {
        size_t dot = stripped.find('.', 7);
        if (dot != std::string::npos && detail::is_all_digits(stripped.substr(7, dot - 7))) {
            std::string tail = stripped.substr(dot + 1);
            if (detail::starts_with(tail, "self_attn.") ||
                detail::starts_with(tail, "cross_attn.") ||
                detail::starts_with(tail, "mlp.")) {
                add("decoder." + stripped + ext);
            }
            // Z-Image Diffusers "attention.to_out.0" -> GGUF "attention.out"
            if (tail == "attention.to_out.0") {
                add(stripped.substr(0, dot + 1) + "attention.out" + ext);
            }
        }
    }
    if (detail::starts_with(stripped, "context_refiner.") || detail::starts_with(stripped, "noise_refiner.")) {
        size_t d1 = stripped.find('.');
        size_t d2 = (d1 != std::string::npos) ? stripped.find('.', d1 + 1) : std::string::npos;
        if (d2 != std::string::npos && stripped.substr(d2 + 1) == "attention.to_out.0") {
            add(stripped.substr(0, d2 + 1) + "attention.out" + ext);
        }
    }

    // 2. FLUX.3-Klein Diffusers -> canonical GGUF names
    auto map_flux3_op = [&](const std::string& op) -> std::string {
        if (op == "attn.to_q")       return "q_proj";
        if (op == "attn.to_k")       return "k_proj";
        if (op == "attn.to_v")       return "v_proj";
        if (op == "attn.to_qkv")     return "qkv";
        if (op == "attn.to_out.0")   return "attn_out";
        if (op == "ff.linear_in")    return "mlp_in";
        if (op == "ff.linear_out")   return "mlp_out";
        return "";
    };
    auto try_flux3_pfx = [&](const char* src_pfx, const char* dst_pfx) {
        size_t plen = std::strlen(src_pfx);
        if (stripped.compare(0, plen, src_pfx) != 0) return;
        size_t dot = stripped.find('.', plen);
        if (dot == std::string::npos) return;
        std::string idx_s = stripped.substr(plen, dot - plen);
        if (!detail::is_all_digits(idx_s)) return;
        std::string op_s = stripped.substr(dot + 1);
        std::string mop = map_flux3_op(op_s);
        if (!mop.empty()) add(std::string(dst_pfx) + idx_s + "." + mop + ext);
        else              add(std::string(dst_pfx) + idx_s + "." + op_s + ext);
    };
    try_flux3_pfx("mode_blocks.image.",         "content_mode_blocks.image.");
    try_flux3_pfx("mode_blocks.image_cond.",    "content_mode_blocks.image_cond.");
    try_flux3_pfx("txt_mode_blocks.",           "txt_mode_blocks.");
    try_flux3_pfx("single_transformer_blocks.", "single_blocks.");

    // 3. Kohya underscore keys for Z-Image-Turbo & FLUX.3-Klein
    auto map_zimage_kohya_tail = [&](const std::string& r) -> std::string {
        if (r == "attention_qkv")       return "attention.qkv";
        if (r == "attention_out")       return "attention.out";
        if (r == "attention_to_out_0")  return "attention.out";
        if (r == "attention_to_q")      return "attention.to_q";
        if (r == "attention_to_k")      return "attention.to_k";
        if (r == "attention_to_v")      return "attention.to_v";
        if (r == "feed_forward_w1")     return "feed_forward.w1";
        if (r == "feed_forward_w2")     return "feed_forward.w2";
        if (r == "feed_forward_w3")     return "feed_forward.w3";
        if (r == "adaLN_modulation_0")  return "adaLN_modulation.0";
        return "";
    };
    auto try_kohya_block = [&](const char* k_pfx, const char* g_pfx) {
        size_t plen = std::strlen(k_pfx);
        if (s.compare(0, plen, k_pfx) != 0) return;
        std::string tail = s.substr(plen);
        size_t us = tail.find('_');
        if (us == std::string::npos) return;
        std::string bidx = tail.substr(0, us);
        if (!detail::is_all_digits(bidx)) return;
        std::string r = tail.substr(us + 1);
        std::string mr = map_zimage_kohya_tail(r);
        if (!mr.empty()) add(std::string(g_pfx) + bidx + "." + mr + ext);
    };
    try_kohya_block("lora_unet_layers_",          "layers.");
    try_kohya_block("lora_unet_context_refiner_", "context_refiner.");
    try_kohya_block("lora_unet_noise_refiner_",   "noise_refiner.");

    auto map_flux3_kohya_tail = [&](const std::string& r) -> std::string {
        if (r == "q_proj" || r == "attn_to_q")           return "q_proj";
        if (r == "k_proj" || r == "attn_to_k")           return "k_proj";
        if (r == "v_proj" || r == "attn_to_v")           return "v_proj";
        if (r == "qkv" || r == "attn_to_qkv")            return "qkv";
        if (r == "attn_out" || r == "attn_to_out_0")     return "attn_out";
        if (r == "mlp_in" || r == "ff_linear_in")        return "mlp_in";
        if (r == "mlp_out" || r == "ff_linear_out")      return "mlp_out";
        return "";
    };
    auto try_flux3_kohya = [&](const char* k_pfx, const char* g_pfx) {
        size_t plen = std::strlen(k_pfx);
        if (s.compare(0, plen, k_pfx) != 0) return;
        std::string tail = s.substr(plen);
        size_t us = tail.find('_');
        if (us == std::string::npos) return;
        std::string bidx = tail.substr(0, us);
        if (!detail::is_all_digits(bidx)) return;
        std::string mr = map_flux3_kohya_tail(tail.substr(us + 1));
        if (!mr.empty()) add(std::string(g_pfx) + bidx + "." + mr + ext);
    };
    try_flux3_kohya("lora_unet_content_mode_blocks_image_",      "content_mode_blocks.image.");
    try_flux3_kohya("lora_unet_content_mode_blocks_image_cond_", "content_mode_blocks.image_cond.");
    try_flux3_kohya("lora_unet_txt_mode_blocks_",                "txt_mode_blocks.");
    try_flux3_kohya("lora_unet_single_blocks_",                  "single_blocks.");
    try_flux3_kohya("lora_transformer_mode_blocks_image_",       "content_mode_blocks.image.");
    try_flux3_kohya("lora_transformer_mode_blocks_image_cond_",  "content_mode_blocks.image_cond.");
    try_flux3_kohya("lora_transformer_txt_mode_blocks_",         "txt_mode_blocks.");
    try_flux3_kohya("lora_transformer_single_transformer_blocks_", "single_blocks.");

    return out;
}

// Fast (<1 ms) header-only metadata inspector (reads ONLY file header + optional adapter_config.json; zero tensor payload I/O)
static inline LoraMeta inspect_lora_header(const std::string& path) {
    namespace fs = std::filesystem;
    LoraMeta meta{};
    std::error_code ec;
    if (path.empty() || !fs::exists(path, ec)) {
        meta.error = "Path does not exist";
        return meta;
    }
    fs::path cp = fs::canonical(path, ec);
    meta.path = ec ? path : cp.string();
    meta.name = fs::path(meta.path).filename().string();

    std::string resolved, cfg_file;
    bool is_gguf = false;
    bool is_peft_dir = fs::is_directory(meta.path, ec);
    if (!resolve_lora_file(meta.path, resolved, cfg_file, is_gguf)) {
        meta.format = "unknown";
        meta.arch = "unknown";
        meta.algo = "unknown";
        meta.error = "Unrecognized LoRA format";
        return meta;
    }

    meta.format = is_gguf ? "gguf" : (is_peft_dir ? "peft-dir" : "safetensors");
    meta.bytes = fs::file_size(resolved, ec);
    if (ec) { meta.bytes = 0; ec.clear(); }

    std::vector<std::string> keys;
    bool has_lora = false, has_dora = false, has_loha = false, has_lokr = false, has_locon = false, has_diff = false;
    std::string arch_hint;

    if (is_gguf) {
        FILE* f = std::fopen(resolved.c_str(), "rb");
        if (!f) { meta.error = "Cannot open GGUF file"; return meta; }
        char magic[4]{};
        uint32_t ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!detail::read_exact_f(f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
            !detail::read_u32_le(f, ver) || (ver != 2 && ver != 3) ||
            !detail::read_u64_le(f, n_tensors) || !detail::read_u64_le(f, n_kv)) {
            std::fclose(f);
            meta.error = "Invalid GGUF header";
            return meta;
        }
        bool has_alpha = false;
        double g_alpha = 0.0;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vtype = 0;
            if (!detail::read_gguf_str(f, key) || !detail::read_u32_le(f, vtype)) {
                std::fclose(f);
                meta.error = "Corrupt GGUF metadata";
                return meta;
            }
            bool want_a = (key == "adapter.lora.alpha");
            bool want_arch = (key == "general.architecture");
            double num = 0.0; bool got = false;
            std::string sval;
            if (!detail::skip_gguf_val(f, vtype, want_a, num, got, want_arch, &sval)) {
                std::fclose(f);
                meta.error = "Unsupported GGUF metadata value";
                return meta;
            }
            if (want_a && got) { g_alpha = num; has_alpha = true; }
            if (want_arch && !sval.empty()) arch_hint = sval;
        }
        meta.n_tensors = (size_t)n_tensors;
        keys.reserve((size_t)std::min<uint64_t>(n_tensors, 4096ULL));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            std::string tname;
            uint32_t ndims = 0, type = 0;
            uint64_t dims[4] = {1, 1, 1, 1}, rel_off = 0;
            if (!detail::read_gguf_str(f, tname) || !detail::read_u32_le(f, ndims) || ndims > 4) {
                std::fclose(f);
                meta.error = "Corrupt GGUF tensor header";
                return meta;
            }
            for (uint32_t d = 0; d < ndims; ++d) {
                if (!detail::read_u64_le(f, dims[d])) { std::fclose(f); meta.error = "Truncated GGUF dims"; return meta; }
            }
            if (!detail::read_u32_le(f, type) || !detail::read_u64_le(f, rel_off)) {
                std::fclose(f);
                meta.error = "Truncated GGUF tensor meta";
                return meta;
            }
            std::string base;
            auto role = detail::classify_lora_tensor_name(tname, base);
            if (role != detail::ParsedRole::None) {
                if (keys.size() < 4096) keys.push_back(tname);
                if (role == detail::ParsedRole::LoraA) {
                    has_lora = true;
                    if (ndims >= 2 && meta.rank == 0) meta.rank = (int)dims[1];
                } else if (role == detail::ParsedRole::DoraScale) {
                    has_dora = true;
                } else if (role == detail::ParsedRole::Diff || role == detail::ParsedRole::DiffB) {
                    has_diff = true;
                }
            }
        }
        std::fclose(f);
        meta.alpha = has_alpha ? (float)g_alpha : (float)meta.rank;
    } else {
        // Safetensors / PEFT dir
        int cfg_r = 0;
        bool has_cfg_alpha = false;
        double cfg_alpha = 0.0;
        if (!cfg_file.empty()) {
            std::string js = detail::read_text_file(cfg_file);
            if (!js.empty()) {
                cfg_r = (int)std::llround(detail::parse_json_num(js, "r", 0.0));
                if (detail::parse_json_num_opt(js, "lora_alpha", cfg_alpha)) has_cfg_alpha = true;
            }
        }
        FILE* f = std::fopen(resolved.c_str(), "rb");
        if (!f) { meta.error = "Cannot open safetensors file"; return meta; }
        uint64_t hdr_len = 0;
        if (!detail::read_u64_le(f, hdr_len) || hdr_len == 0 || hdr_len > (128ULL << 20)) {
            std::fclose(f);
            meta.error = "Invalid safetensors header length";
            return meta;
        }
        std::string hdr((size_t)hdr_len, '\0');
        bool ok_read = detail::read_exact_f(f, hdr.data(), (size_t)hdr_len);
        std::fclose(f);
        if (!ok_read) { meta.error = "Truncated safetensors header"; return meta; }

        detail::StMetadataHints mhints{};
        size_t i = 0;
        detail::skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != '{') { meta.error = "Malformed safetensors JSON"; return meta; }
        ++i;
        while (i < hdr.size()) {
            detail::skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] == '}') break;
            if (hdr[i] == ',') { ++i; continue; }
            std::string tname;
            if (!detail::parse_json_str(hdr, i, tname)) { meta.error = "Bad key in safetensors JSON"; return meta; }
            detail::skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] != ':') { meta.error = "Expected ':' in safetensors JSON"; return meta; }
            ++i;
            detail::skip_ws(hdr, i);
            size_t obj_end = 0;
            if (!detail::find_json_object_span(hdr, i, obj_end)) { meta.error = "Bad object in safetensors JSON"; return meta; }
            if (tname == "__metadata__") {
                detail::parse_safetensors_metadata(hdr, i, obj_end, mhints);
                arch_hint = mhints.arch_hint;
            } else {
                meta.n_tensors++;
                std::vector<uint64_t> sh;
                size_t vp = 0;
                if (detail::find_json_key(hdr, "shape", vp, i, obj_end) && vp < obj_end && hdr[vp] == '[') {
                    size_t p = vp + 1;
                    while (p < obj_end && hdr[p] != ']') {
                        detail::skip_ws(hdr, p);
                        if (p < obj_end && hdr[p] == ',') { ++p; continue; }
                        if (p < obj_end && hdr[p] == ']') break;
                        char* ep = nullptr;
                        unsigned long long dim = std::strtoull(hdr.c_str() + p, &ep, 10);
                        if (ep == hdr.c_str() + p) break;
                        sh.push_back((uint64_t)dim);
                        p = (size_t)(ep - hdr.c_str());
                    }
                }
                std::string base;
                auto role = detail::classify_lora_tensor_name(tname, base);
                if (role != detail::ParsedRole::None) {
                    if (keys.size() < 4096) keys.push_back(tname);
                    switch (role) {
                        case detail::ParsedRole::LoraA:
                            has_lora = true;
                            if (sh.size() >= 3) has_locon = true;
                            if (!sh.empty() && meta.rank == 0) meta.rank = (int)sh[0];
                            break;
                        case detail::ParsedRole::LoraB:
                            has_lora = true;
                            if (sh.size() >= 3) has_locon = true;
                            break;
                        case detail::ParsedRole::DoraScale:
                            has_dora = true;
                            break;
                        case detail::ParsedRole::HadaW1B:
                            has_loha = true;
                            if (sh.size() >= 2 && meta.rank == 0) meta.rank = (int)std::min(sh[0], sh[1]);
                            else if (!sh.empty() && meta.rank == 0) meta.rank = (int)sh[0];
                            break;
                        case detail::ParsedRole::HadaW1A:
                        case detail::ParsedRole::HadaW2A:
                        case detail::ParsedRole::HadaW2B:
                            has_loha = true;
                            break;
                        case detail::ParsedRole::LokrW1B:
                        case detail::ParsedRole::LokrW2B:
                            has_lokr = true;
                            if (!sh.empty() && meta.rank == 0) meta.rank = (int)sh[0];
                            break;
                        case detail::ParsedRole::LokrW1:
                        case detail::ParsedRole::LokrW1A:
                        case detail::ParsedRole::LokrW2:
                        case detail::ParsedRole::LokrW2A:
                            has_lokr = true;
                            break;
                        case detail::ParsedRole::Diff:
                        case detail::ParsedRole::DiffB:
                            has_diff = true;
                            break;
                        default: break;
                    }
                }
            }
            i = obj_end + 1;
        }
        if (meta.rank == 0 && cfg_r > 0) meta.rank = cfg_r;
        if (meta.rank == 0 && mhints.has_r && mhints.r > 0) meta.rank = mhints.r;
        if (has_cfg_alpha)       meta.alpha = (float)cfg_alpha;
        else if (mhints.has_alpha) meta.alpha = (float)mhints.alpha;
        else                     meta.alpha = (float)meta.rank;
    }

    meta.algo = detail::classify_algo_summary(has_lora, has_dora, has_loha, has_lokr, has_locon, has_diff);
    meta.arch = detail::detect_lora_arch(keys, arch_hint);
    meta.valid = (meta.algo != "unknown");
    if (!meta.valid) meta.error = "No recognizable LoRA/DoRA/LoHa/LoKr/diff tensors found";
    return meta;
}

// Scans top-level .safetensors / .gguf files + 1-level PEFT subdirs (containing adapter_model.safetensors).
// Strictly skips symlinks whose canonical target escapes canonical(dir). Sorted deterministically by name.
static inline std::vector<LoraMeta> scan_loras_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    std::vector<LoraMeta> out;
    std::error_code ec;
    if (dir.empty() || !fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return out;
    fs::path canon_dir = fs::canonical(dir, ec);
    if (ec) return out;

    for (const auto& entry : fs::directory_iterator(canon_dir, ec)) {
        if (ec) break;
        std::string ename = entry.path().filename().string();
        if (ename.empty() || ename[0] == '.') continue;
        std::error_code cec;
        fs::path canon_entry = fs::canonical(entry.path(), cec);
        if (cec || !detail::path_is_within_dir(canon_dir, canon_entry)) continue;

        bool is_dir = fs::is_directory(canon_entry, cec);
        bool is_reg = !is_dir && fs::is_regular_file(canon_entry, cec);
        if (is_dir) {
            fs::path st = canon_entry / "adapter_model.safetensors";
            if (!fs::exists(st, cec)) continue;
            fs::path canon_st = fs::canonical(st, cec);
            if (cec || !detail::path_is_within_dir(canon_dir, canon_st) || !fs::is_regular_file(canon_st, cec)) continue;
            fs::path cfg = canon_entry / "adapter_config.json";
            if (fs::exists(cfg, cec)) {
                fs::path canon_cfg = fs::canonical(cfg, cec);
                if (cec || !detail::path_is_within_dir(canon_dir, canon_cfg)) continue;
            }
        } else if (is_reg) {
            std::string lo = detail::to_lower_ascii(ename);
            if (!detail::ends_with(lo, ".safetensors") && !detail::ends_with(lo, ".gguf")) continue;
        } else {
            continue;
        }

        LoraMeta m = inspect_lora_header(canon_entry.string());
        if (!m.valid) continue;
        m.name = ename;
        m.path = canon_entry.string();
        out.push_back(std::move(m));
    }

    std::sort(out.begin(), out.end(), [](const LoraMeta& a, const LoraMeta& b) {
        return a.name < b.name;
    });
    return out;
}

// Resolves "name" or "name:scale" strictly inside dir -> out_resolved_spec ("<canonical_path>" or "<canonical_path>:<scale>").
// Rejects empty, NUL, absolute paths, drive prefixes, backslashes, '/', "..", symlinks escaping canonical(dir),
// non-finite scales, and non-LoRA files.
static inline bool resolve_lora_in_dir(const std::string& dir, const std::string& name_or_spec,
                                       std::string& out_resolved_spec, std::string& out_err) {
    namespace fs = std::filesystem;
    out_resolved_spec.clear();
    out_err.clear();

    if (dir.empty()) { out_err = "LoRA directory not configured"; return false; }
    if (name_or_spec.empty()) { out_err = "Empty LoRA name"; return false; }
    if (name_or_spec.find('\0') != std::string::npos) { out_err = "Invalid NUL byte in LoRA name"; return false; }

    std::error_code ec;
    fs::path canon_dir = fs::canonical(dir, ec);
    if (ec || !fs::is_directory(canon_dir, ec)) {
        out_err = "LoRA directory does not exist";
        return false;
    }

    // Separate optional ":scale" suffix cleanly
    std::string raw_name = name_or_spec;
    std::string scale_str;
    bool has_scale = false;
    size_t colon = name_or_spec.rfind(':');
    if (colon != std::string::npos) {
        // Reject Windows drive prefix like "C:foo"
        if (colon == 1 && std::isalpha((unsigned char)name_or_spec[0])) {
            out_err = "Drive-letter paths are not allowed in LoRA name";
            return false;
        }
        std::string cand_scale = name_or_spec.substr(colon + 1);
        if (cand_scale.empty()) {
            out_err = "Empty scale after ':' in LoRA spec";
            return false;
        }
        char* ep = nullptr;
        float sc = std::strtof(cand_scale.c_str(), &ep);
        if (ep != cand_scale.c_str() + cand_scale.size() || !std::isfinite(sc)) {
            out_err = "Invalid scale value in LoRA spec";
            return false;
        }
        raw_name = name_or_spec.substr(0, colon);
        scale_str = cand_scale;
        has_scale = true;
    }

    // Strict single-component relative filename validation (no traversal, no slashes, no hidden/dot names)
    if (raw_name.empty() || raw_name[0] == '.' || raw_name == "." || raw_name == ".." ||
        raw_name.find("..") != std::string::npos ||
        raw_name.find('/') != std::string::npos ||
        raw_name.find('\\') != std::string::npos ||
        raw_name.find(':') != std::string::npos) {
        out_err = "Invalid LoRA name (path traversal, hidden dot-name, or separators rejected)";
        return false;
    }

    fs::path candidate = canon_dir / raw_name;
    if (!fs::exists(candidate, ec)) {
        out_err = "LoRA not found in directory: " + raw_name;
        return false;
    }
    fs::path canon_target = fs::canonical(candidate, ec);
    if (ec || !detail::path_is_within_dir(canon_dir, canon_target)) {
        out_err = "LoRA symlink escapes allowed directory";
        return false;
    }

    // If PEFT directory, verify internal adapter_model.safetensors (+ optional adapter_config.json) also stay within canon_dir
    if (fs::is_directory(canon_target, ec)) {
        fs::path st = canon_target / "adapter_model.safetensors";
        if (!fs::exists(st, ec)) {
            out_err = "Directory is not a PEFT LoRA adapter: " + raw_name;
            return false;
        }
        fs::path canon_st = fs::canonical(st, ec);
        if (ec || !detail::path_is_within_dir(canon_dir, canon_st) || !fs::is_regular_file(canon_st, ec)) {
            out_err = "PEFT adapter_model.safetensors escapes allowed directory";
            return false;
        }
        fs::path cfg = canon_target / "adapter_config.json";
        if (fs::exists(cfg, ec)) {
            fs::path canon_cfg = fs::canonical(cfg, ec);
            if (ec || !detail::path_is_within_dir(canon_dir, canon_cfg)) {
                out_err = "PEFT adapter_config.json escapes allowed directory";
                return false;
            }
        }
    }

    std::string resolved_file, cfg_file;
    bool is_gguf = false;
    if (!resolve_lora_file(canon_target.string(), resolved_file, cfg_file, is_gguf)) {
        out_err = "Target is not a valid LoRA file (.safetensors, .gguf, or PEFT dir): " + raw_name;
        return false;
    }

    out_resolved_spec = has_scale ? (canon_target.string() + ":" + scale_str) : canon_target.string();
    return true;
}

class LoraSet {
public:
    std::vector<LoraMatrix> matrices;
    std::unordered_map<std::string, std::vector<size_t>> by_gguf;
    std::unordered_map<std::string, std::vector<size_t>> by_hf;
    std::unordered_map<std::string, std::vector<size_t>> by_alias;
    std::vector<LoadedLoraInfo> loaded_infos;
    mutable std::deque<std::atomic<uint8_t>> matrix_fused_flags;
    mutable std::atomic<uint64_t> fused_tensors{0};
    mutable std::atomic<uint64_t> shape_mismatches{0};

    bool empty() const noexcept { return matrices.empty(); }

    void clear() {
        matrices.clear();
        by_gguf.clear();
        by_hf.clear();
        by_alias.clear();
        loaded_infos.clear();
        matrix_fused_flags.clear();
        fused_tensors.store(0);
        shape_mismatches.store(0);
    }

    void add_entry(LoraMatrix m, const std::string& raw_base_for_aliases = "") {
        size_t idx = matrices.size();
        std::string gn = m.gguf_name;
        std::string hn = m.hf_name;
        bool is_bias = detail::ends_with(gn, ".bias");
        matrices.push_back(std::move(m));
        matrix_fused_flags.emplace_back(0u);
        if (!gn.empty()) by_gguf[gn].push_back(idx);
        if (!hn.empty()) by_hf[hn].push_back(idx);
        auto aliases = collect_canonical_aliases(raw_base_for_aliases.empty() ? hn : raw_base_for_aliases, gn, hn, is_bias);
        for (const auto& al : aliases) {
            auto& vec = by_alias[al];
            if (std::find(vec.begin(), vec.end(), idx) == vec.end()) vec.push_back(idx);
        }
    }

    bool has_gguf_target(const std::string& gguf_name) const {
        return !matrices.empty() && by_gguf.find(gguf_name) != by_gguf.end();
    }

    bool has_hf_target(const std::string& hf_weight_name) const {
        if (matrices.empty()) return false;
        if (by_hf.find(hf_weight_name) != by_hf.end()) return true;
        return by_gguf.find(hf_to_gguf_tensor_name(hf_weight_name)) != by_gguf.end();
    }

    bool has_gguf_layout(const std::string& gguf_name, bool want_hf_layout) const {
        auto it = by_gguf.find(gguf_name);
        if (it == by_gguf.end()) return false;
        for (size_t idx : it->second) {
            if (matrices[idx].is_hf_layout == want_hf_layout) return true;
        }
        return false;
    }

    // Deduplicated shape-aware universal lookup across by_gguf, by_hf, and by_alias.
    // Pass M <= 0 or K <= 0 to skip shape filtering on that dimension.
    std::vector<size_t> find_matches(const std::vector<std::string>& candidate_names, int M = 0, int K = 0) const {
        std::vector<size_t> out;
        if (matrices.empty()) return out;
        auto push_from = [&](const std::unordered_map<std::string, std::vector<size_t>>& mp, const std::string& k) {
            auto it = mp.find(k);
            if (it == mp.end()) return;
            for (size_t idx : it->second) {
                const auto& m = matrices[idx];
                if (M > 0 && m.M != M) continue;
                if (K > 0 && m.K != K) continue;
                if (std::find(out.begin(), out.end(), idx) == out.end()) out.push_back(idx);
            }
        };
        for (const auto& nm : candidate_names) {
            push_from(by_gguf, nm);
            push_from(by_hf, nm);
            push_from(by_alias, nm);
        }
        return out;
    }

    std::vector<size_t> find_matches(const std::string& name, int M = 0, int K = 0) const {
        return find_matches(std::vector<std::string>{name}, M, K);
    }

    bool has_target_shaped(const std::string& name, int M, int K) const {
        return !find_matches(name, M, K).empty();
    }

    void mark_matches_fused(const std::vector<size_t>& idxs) const {
        if (idxs.empty()) return;
        fused_tensors.fetch_add(1, std::memory_order_relaxed);
        for (size_t idx : idxs) {
            if (idx < matrix_fused_flags.size()) {
                matrix_fused_flags[idx].store(1u, std::memory_order_relaxed);
            }
        }
    }

    void apply_row_matches(const std::vector<size_t>& idxs, const std::string& label,
                           int64_t row, int K, float* row_f, int layout_filter = -1) const {
        if (idxs.empty() || !row_f || row < 0) return;
        apply_indices(idxs, label, row, K, row_f, layout_filter);
    }

    // Fused base projection helper: fuses BOTH direct full-matrix LoRAs (size M_total = n_slices * slice_M)
    // AND unfused per-slice LoRAs (e.g., to_q/to_k/to_v of size slice_M into fused attention.qkv.weight)!
    struct FusedSlicePlan {
        std::vector<size_t> direct_idxs;
        std::vector<std::vector<size_t>> slice_idxs;
        int slice_M = 0;
        bool any() const {
            if (!direct_idxs.empty()) return true;
            for (const auto& v : slice_idxs) if (!v.empty()) return true;
            return false;
        }
    };

    FusedSlicePlan prepare_fused_slices(const std::vector<std::string>& direct_names,
                                        const std::vector<std::vector<std::string>>& per_slice_names,
                                        int slice_M, int K) const {
        FusedSlicePlan plan{};
        plan.slice_M = slice_M;
        int total_M = slice_M * (int)per_slice_names.size();
        plan.direct_idxs = find_matches(direct_names, total_M, K);
        plan.slice_idxs.resize(per_slice_names.size());
        for (size_t s = 0; s < per_slice_names.size(); ++s) {
            plan.slice_idxs[s] = find_matches(per_slice_names[s], slice_M, K);
        }
        return plan;
    }

    void mark_fused_plan(const FusedSlicePlan& plan) const {
        if (!plan.any()) return;
        fused_tensors.fetch_add(1, std::memory_order_relaxed);
        for (size_t idx : plan.direct_idxs)
            if (idx < matrix_fused_flags.size()) matrix_fused_flags[idx].store(1u, std::memory_order_relaxed);
        for (const auto& sv : plan.slice_idxs)
            for (size_t idx : sv)
                if (idx < matrix_fused_flags.size()) matrix_fused_flags[idx].store(1u, std::memory_order_relaxed);
    }

    void apply_row_fused_plan(const FusedSlicePlan& plan, const std::string& label,
                              int64_t row, int K, float* row_f) const {
        if (!row_f || row < 0) return;
        if (!plan.direct_idxs.empty()) apply_indices(plan.direct_idxs, label, row, K, row_f, -1);
        if (plan.slice_M > 0 && !plan.slice_idxs.empty()) {
            int64_t s = row / (int64_t)plan.slice_M;
            int64_t lr = row % (int64_t)plan.slice_M;
            if (s >= 0 && (size_t)s < plan.slice_idxs.size() && !plan.slice_idxs[(size_t)s].empty()) {
                apply_indices(plan.slice_idxs[(size_t)s], label, lr, K, row_f, -1);
            }
        }
    }

    // Thread-safe FP32 row fusion (backwards-compatible GGUF/HF API)
    void apply_row_gguf(const std::string& gguf_name, int64_t row, int K, float* row_f, int layout_filter = -1) const {
        if (matrices.empty() || !row_f || row < 0) return;
        auto it = by_gguf.find(gguf_name);
        if (it == by_gguf.end()) return;
        apply_indices(it->second, gguf_name, row, K, row_f, layout_filter);
    }

    void apply_row_hf(const std::string& hf_weight_name, int64_t row, int K, float* row_f) const {
        if (matrices.empty() || !row_f || row < 0) return;
        auto it = by_hf.find(hf_weight_name);
        if (it != by_hf.end()) {
            apply_indices(it->second, hf_weight_name, row, K, row_f, -1);
            return;
        }
        std::string gn = hf_to_gguf_tensor_name(hf_weight_name);
        auto itg = by_gguf.find(gn);
        if (itg != by_gguf.end()) {
            apply_indices(itg->second, gn, row, K, row_f, -1);
        }
    }

    // 1D bias / norm vector fusion (for .diff / .diff_b)
    void apply_vec_gguf(const std::string& name, int len, float* vec_f) const {
        if (matrices.empty() || !vec_f || len <= 0) return;
        auto idxs = find_matches(name, 1, len);
        if (!idxs.empty()) apply_indices(idxs, name, 0, len, vec_f, -1);
    }

    void mark_tensor_fused(const std::string& gguf_name) const {
        auto it = by_gguf.find(gguf_name);
        if (it != by_gguf.end()) {
            fused_tensors.fetch_add(1, std::memory_order_relaxed);
            for (size_t idx : it->second) {
                if (idx < matrix_fused_flags.size())
                    matrix_fused_flags[idx].store(1u, std::memory_order_relaxed);
            }
        }
    }

    size_t adapter_matched_count(size_t adapter_idx) const {
        size_t cnt = 0;
        for (size_t i = 0; i < matrices.size(); ++i) {
            if (matrices[i].adapter_idx == adapter_idx &&
                i < matrix_fused_flags.size() &&
                matrix_fused_flags[i].load(std::memory_order_relaxed) != 0u) {
                ++cnt;
            }
        }
        return cnt;
    }

    size_t total_targets() const { return matrices.size(); }

    size_t total_matched() const {
        size_t cnt = 0;
        for (size_t i = 0; i < matrix_fused_flags.size(); ++i) {
            if (matrix_fused_flags[i].load(std::memory_order_relaxed) != 0u) ++cnt;
        }
        return cnt;
    }

    std::string summary_string() const {
        std::ostringstream os;
        for (size_t i = 0; i < loaded_infos.size(); ++i) {
            if (i > 0) os << ", ";
            const auto& li = loaded_infos[i];
            std::string bn = std::filesystem::path(li.path).filename().string();
            if (bn.empty()) bn = li.path;
            os << bn << " (" << li.algo << ", r=" << li.r << ", a=" << li.alpha << ", s=" << li.scale
               << ", " << li.format << ", " << li.n_targets << "t)";
        }
        return os.str();
    }

    // Explicit per-adapter fusion telemetry; emits loud warning if ANY loaded adapter matched 0 targets!
    void report_fusion_telemetry(const char* engine_tag) const {
        if (loaded_infos.empty()) return;
        const char* tag = engine_tag ? engine_tag : "OROCHI";
        for (size_t ai = 0; ai < loaded_infos.size(); ++ai) {
            const auto& li = loaded_infos[ai];
            size_t matched = adapter_matched_count(ai);
            std::string bn = std::filesystem::path(li.path).filename().string();
            if (bn.empty()) bn = li.path;
            std::printf("[%s LORA] %s (%s/%s, r=%d, a=%.1f, s=%.2f): matched %zu/%zu targets\n",
                        tag, bn.c_str(), li.algo.c_str(), li.arch.c_str(),
                        li.r, li.alpha, li.scale, matched, li.n_targets);
            if (matched == 0 && li.n_targets > 0) {
                std::fprintf(stderr,
                             "[OROCHI LORA WARN] [%s] Adapter '%s' (%s/%s) matched 0/%zu tensors! "
                             "Check architecture/key compatibility.\n",
                             tag, bn.c_str(), li.algo.c_str(), li.arch.c_str(), li.n_targets);
            }
        }
        std::fflush(stdout);
        std::fflush(stderr);
    }

    // Load GGUF LoRA adapter (llama.cpp .lora_a/.lora_b AND MOSS/Comfy .lora_A.weight/.lora_B.weight + DoRA/diff)
    bool load_gguf_lora(const std::string& file_path, float user_scale, std::string& out_err) {
        FILE* f = std::fopen(file_path.c_str(), "rb");
        if (!f) { out_err = "Cannot open GGUF LoRA: " + file_path; return false; }

        char magic[4]{};
        uint32_t ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!detail::read_exact_f(f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
            !detail::read_u32_le(f, ver) || (ver != 2 && ver != 3) ||
            !detail::read_u64_le(f, n_tensors) || !detail::read_u64_le(f, n_kv)) {
            std::fclose(f);
            out_err = "Invalid GGUF v2/v3 header in LoRA: " + file_path;
            return false;
        }

        uint64_t alignment = 32;
        bool has_global_alpha = false;
        double global_alpha = 0.0;
        bool use_rslora = false;
        std::string arch_hint;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vtype = 0;
            if (!detail::read_gguf_str(f, key) || !detail::read_u32_le(f, vtype)) {
                std::fclose(f);
                out_err = "Corrupt GGUF LoRA metadata in: " + file_path;
                return false;
            }
            bool want_alpha = (key == "adapter.lora.alpha");
            bool want_align = (key == "general.alignment");
            bool want_rs    = (key == "adapter.lora.use_rslora");
            bool want_arch  = (key == "general.architecture");
            double num = 0.0; bool got = false;
            std::string sval;
            if (!detail::skip_gguf_val(f, vtype, want_alpha || want_align || want_rs, num, got, want_arch, &sval)) {
                std::fclose(f);
                out_err = "Unsupported metadata type in GGUF LoRA: " + key;
                return false;
            }
            if (want_alpha && got) { global_alpha = num; has_global_alpha = true; }
            if (want_align && got && num >= 1.0) alignment = (uint64_t)num;
            if (want_rs && got) use_rslora = (num != 0.0);
            if (want_arch && !sval.empty()) arch_hint = sval;
        }

        struct Ggt {
            std::string name;
            uint32_t ndims = 0;
            uint64_t dims[4] = {1, 1, 1, 1};
            uint32_t type = 0;
            uint64_t rel_off = 0;
        };
        std::vector<Ggt> tens((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            auto& t = tens[(size_t)i];
            if (!detail::read_gguf_str(f, t.name) || !detail::read_u32_le(f, t.ndims) || t.ndims > 4) {
                std::fclose(f);
                out_err = "Corrupt GGUF LoRA tensor header in: " + file_path;
                return false;
            }
            for (uint32_t d = 0; d < t.ndims; ++d) {
                if (!detail::read_u64_le(f, t.dims[d])) { std::fclose(f); out_err = "Truncated dims"; return false; }
            }
            if (!detail::read_u32_le(f, t.type) || !detail::read_u64_le(f, t.rel_off)) {
                std::fclose(f);
                out_err = "Truncated tensor meta in: " + file_path;
                return false;
            }
        }
#ifdef _WIN32
        uint64_t pos = (uint64_t)_ftelli64(f);
#else
        uint64_t pos = (uint64_t)ftello(f);
#endif
        uint64_t data_base = ((pos + alignment - 1ULL) / alignment) * alignment;

        struct Pair {
            const Ggt* a = nullptr;
            const Ggt* b = nullptr;
            const Ggt* alpha = nullptr;
            const Ggt* dora = nullptr;
            const Ggt* diff = nullptr;
            const Ggt* diff_b = nullptr;
        };
        std::unordered_map<std::string, Pair> pairs;
        std::vector<std::string> raw_keys;
        auto norm_base = [](std::string b) {
            if (!detail::ends_with(b, ".weight") && !detail::ends_with(b, ".bias")) b += ".weight";
            return b;
        };
        for (const auto& t : tens) {
            std::string base;
            auto role = detail::classify_lora_tensor_name(t.name, base);
            if (role == detail::ParsedRole::None) continue;
            raw_keys.push_back(t.name);
            std::string bn = norm_base(base);
            switch (role) {
                case detail::ParsedRole::LoraA:     pairs[bn].a = &t; break;
                case detail::ParsedRole::LoraB:     pairs[bn].b = &t; break;
                case detail::ParsedRole::Alpha:     pairs[bn].alpha = &t; break;
                case detail::ParsedRole::DoraScale: pairs[bn].dora = &t; break;
                case detail::ParsedRole::Diff:      pairs[bn].diff = &t; break;
                case detail::ParsedRole::DiffB:     pairs[bn].diff_b = &t; break;
                default: break;
            }
        }

        auto load_tensor_f32 = [&](const Ggt& t, std::vector<float>& dst) -> bool {
            uint64_t nel = 1;
            for (uint32_t d = 0; d < t.ndims; ++d) nel *= t.dims[d];
            uint64_t nb = detail::ggml_tensor_bytes(t.type, nel);
            if (nb == 0) {
                out_err = "Unsupported GGML dtype " + std::to_string(t.type) + " for LoRA tensor " + t.name;
                return false;
            }
            std::vector<uint8_t> raw((size_t)nb);
            if (!detail::fseek_u64(f, data_base + t.rel_off) || !detail::read_exact_f(f, raw.data(), (size_t)nb)) {
                out_err = "Failed reading LoRA tensor " + t.name;
                return false;
            }
            if (!detail::decode_ggml_to_f32(raw.data(), t.type, (size_t)nel, dst)) {
                out_err = "Failed decoding LoRA tensor " + t.name;
                return false;
            }
            return true;
        };

        const size_t my_adapter_idx = loaded_infos.size();
        size_t added = 0;
        int rep_r = 0;
        float rep_alpha = 0.0f;
        bool has_lora = false, has_dora = false, has_diff = false;
        bool warned_default_alpha = false;

        for (const auto& kv : pairs) {
            const auto& pr = kv.second;
            if (pr.a && pr.b) {
                if (pr.a->ndims != 2 || pr.b->ndims != 2) continue;
                // GGUF dims are column-major [ne0, ne1]:
                //   lora_a: [K, r] -> r rows of K
                //   lora_b: [r, M] -> M rows of r
                uint64_t K = pr.a->dims[0], ra = pr.a->dims[1];
                uint64_t rb = pr.b->dims[0], M = pr.b->dims[1];
                if (ra == 0 || ra != rb || K == 0 || M == 0) {
                    std::fclose(f);
                    out_err = "LoRA rank mismatch for " + kv.first;
                    return false;
                }
                float alpha = has_global_alpha ? (float)global_alpha : (float)ra;
                if (pr.alpha) {
                    std::vector<float> av;
                    if (load_tensor_f32(*pr.alpha, av) && !av.empty() && std::isfinite(av[0]))
                        alpha = av[0];
                }
                if (!has_global_alpha && !pr.alpha && !warned_default_alpha) {
                    warned_default_alpha = true;
                    std::fprintf(stderr, "[OROCHI LORA INFO] No explicit alpha in %s; defaulting alpha=r=%llu\n",
                                 file_path.c_str(), (unsigned long long)ra);
                }
                float denom = use_rslora ? std::sqrt((float)ra) : (float)ra;
                LoraMatrix lm;
                lm.algo = LoraAlgo::LoRA;
                lm.adapter_idx = my_adapter_idx;
                lm.gguf_name = kv.first;
                lm.hf_name = kv.first;
                lm.M = (int)M;
                lm.K = (int)K;
                lm.r = (int)ra;
                lm.alpha = alpha;
                lm.user_scale = user_scale;
                lm.base_scale = alpha / denom;
                lm.eff_scale = user_scale * lm.base_scale;
                lm.is_hf_layout = false;
                if (!load_tensor_f32(*pr.a, lm.A) || !load_tensor_f32(*pr.b, lm.B)) {
                    std::fclose(f);
                    return false;
                }
                if (pr.dora) {
                    if (!load_tensor_f32(*pr.dora, lm.dora_scale) || lm.dora_scale.size() != (size_t)M) {
                        std::fclose(f);
                        out_err = "DoRA scale size mismatch for " + kv.first;
                        return false;
                    }
                    has_dora = true;
                }
                has_lora = true;
                if (rep_r == 0) { rep_r = lm.r; rep_alpha = lm.alpha; }
                added += add_entry_with_auto_split(std::move(lm), kv.first);
            }
            if (pr.diff) {
                LoraMatrix dm;
                dm.algo = LoraAlgo::Diff;
                dm.adapter_idx = my_adapter_idx;
                dm.gguf_name = kv.first;
                dm.hf_name = kv.first;
                if (pr.diff->ndims == 1) {
                    dm.M = 1; dm.K = (int)pr.diff->dims[0]; dm.is_vec = true;
                } else if (pr.diff->ndims == 2) {
                    dm.K = (int)pr.diff->dims[0]; dm.M = (int)pr.diff->dims[1];
                } else {
                    continue;
                }
                dm.user_scale = user_scale;
                dm.base_scale = 1.0f;
                dm.eff_scale = user_scale;
                if (!load_tensor_f32(*pr.diff, dm.diff_mat)) { std::fclose(f); return false; }
                has_diff = true;
                added += add_entry_with_auto_split(std::move(dm), kv.first);
            }
            if (pr.diff_b && pr.diff_b->ndims == 1) {
                std::string bname = kv.first;
                if (detail::ends_with(bname, ".weight")) bname = bname.substr(0, bname.size() - 7) + ".bias";
                else if (!detail::ends_with(bname, ".bias")) bname += ".bias";
                LoraMatrix dm;
                dm.algo = LoraAlgo::Diff;
                dm.adapter_idx = my_adapter_idx;
                dm.gguf_name = bname;
                dm.hf_name = bname;
                dm.M = 1; dm.K = (int)pr.diff_b->dims[0]; dm.is_vec = true;
                dm.user_scale = user_scale;
                dm.base_scale = 1.0f;
                dm.eff_scale = user_scale;
                if (!load_tensor_f32(*pr.diff_b, dm.diff_mat)) { std::fclose(f); return false; }
                has_diff = true;
                add_entry(std::move(dm), bname);
                added++;
            }
        }
        std::fclose(f);
        if (added == 0) {
            out_err = "No valid LoRA/DoRA/diff tensors found in GGUF: " + file_path;
            return false;
        }
        LoadedLoraInfo info{};
        info.path = file_path;
        info.format = "gguf";
        info.scale = user_scale;
        info.alpha = rep_alpha;
        info.r = rep_r;
        info.n_targets = added;
        info.algo = detail::classify_algo_summary(has_lora, has_dora, false, false, false, has_diff);
        info.arch = detail::detect_lora_arch(raw_keys, arch_hint);
        loaded_infos.push_back(std::move(info));
        return true;
    }

    // Load Universal Safetensors / PEFT LoRA (LoRA, DoRA, LoHa, LoKr, LoCon, Full/Bias Diff, FP8/F16/BF16/F32)
    bool load_peft_safetensors_lora(const std::string& st_path, const std::string& cfg_path,
                                    float user_scale, std::string& out_err) {
        int cfg_r = 0;
        double cfg_alpha = 0.0;
        bool has_cfg_alpha = false;
        bool use_rslora = false;
        std::vector<std::pair<std::string, double>> rank_pat, alpha_pat;
        if (!cfg_path.empty()) {
            std::string js = detail::read_text_file(cfg_path);
            if (!js.empty()) {
                cfg_r = (int)std::llround(detail::parse_json_num(js, "r", 0.0));
                if (detail::parse_json_num_opt(js, "lora_alpha", cfg_alpha)) has_cfg_alpha = true;
                use_rslora = detail::parse_json_bool(js, "use_rslora", false);
                rank_pat  = detail::parse_json_pattern_map(js, "rank_pattern");
                alpha_pat = detail::parse_json_pattern_map(js, "alpha_pattern");
            }
        }

        FILE* f = std::fopen(st_path.c_str(), "rb");
        if (!f) { out_err = "Cannot open safetensors LoRA: " + st_path; return false; }
        uint64_t hdr_len = 0;
        if (!detail::read_u64_le(f, hdr_len) || hdr_len == 0 || hdr_len > (128ULL << 20)) {
            std::fclose(f);
            out_err = "Invalid safetensors header in LoRA: " + st_path;
            return false;
        }
        std::string hdr((size_t)hdr_len, '\0');
        if (!detail::read_exact_f(f, hdr.data(), (size_t)hdr_len)) {
            std::fclose(f);
            out_err = "Truncated safetensors header in LoRA: " + st_path;
            return false;
        }
        uint64_t data_base = 8ULL + hdr_len;

        struct Stt {
            std::string name;
            std::string dtype;
            std::vector<uint64_t> shape;
            uint64_t begin = 0, end = 0;
        };
        std::vector<Stt> tens;
        detail::StMetadataHints mhints{};

        size_t i = 0;
        detail::skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != '{') { std::fclose(f); out_err = "Bad safetensors JSON"; return false; }
        ++i;
        while (i < hdr.size()) {
            detail::skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] == '}') break;
            if (hdr[i] == ',') { ++i; continue; }
            std::string tname;
            if (!detail::parse_json_str(hdr, i, tname)) { std::fclose(f); out_err = "Bad tensor key in safetensors"; return false; }
            detail::skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] != ':') { std::fclose(f); out_err = "Expected ':' in safetensors"; return false; }
            ++i;
            detail::skip_ws(hdr, i);
            size_t obj_end = 0;
            if (!detail::find_json_object_span(hdr, i, obj_end)) { std::fclose(f); out_err = "Bad tensor obj in safetensors"; return false; }
            if (tname == "__metadata__") {
                detail::parse_safetensors_metadata(hdr, i, obj_end, mhints);
            } else {
                Stt st;
                st.name = std::move(tname);
                size_t vp = 0;
                if (detail::find_json_key(hdr, "dtype", vp, i, obj_end)) {
                    detail::parse_json_str(hdr, vp, st.dtype);
                }
                if (detail::find_json_key(hdr, "shape", vp, i, obj_end) && vp < obj_end && hdr[vp] == '[') {
                    size_t p = vp + 1;
                    while (p < obj_end && hdr[p] != ']') {
                        detail::skip_ws(hdr, p);
                        if (p < obj_end && hdr[p] == ',') { ++p; continue; }
                        if (p < obj_end && hdr[p] == ']') break;
                        char* ep = nullptr;
                        unsigned long long dim = std::strtoull(hdr.c_str() + p, &ep, 10);
                        if (ep == hdr.c_str() + p) break;
                        st.shape.push_back((uint64_t)dim);
                        p = (size_t)(ep - hdr.c_str());
                    }
                }
                if (detail::find_json_key(hdr, "data_offsets", vp, i, obj_end) && vp < obj_end && hdr[vp] == '[') {
                    size_t p = vp + 1;
                    char* ep = nullptr;
                    st.begin = (uint64_t)std::strtoull(hdr.c_str() + p, &ep, 10);
                    p = (size_t)(ep - hdr.c_str());
                    while (p < obj_end && (hdr[p] == ',' || hdr[p] == ' ' || hdr[p] == '\t')) ++p;
                    st.end = (uint64_t)std::strtoull(hdr.c_str() + p, &ep, 10);
                }
                tens.push_back(std::move(st));
            }
            i = obj_end + 1;
        }

        // Merge safetensors __metadata__ hints when adapter_config.json did not specify them
        if (!has_cfg_alpha && mhints.has_alpha) {
            cfg_alpha = mhints.alpha;
            has_cfg_alpha = true;
        }
        if (cfg_r == 0 && mhints.has_r) cfg_r = mhints.r;
        if (!use_rslora && mhints.use_rslora) use_rslora = true;
        (void)cfg_r;

        struct Group {
            const Stt* a = nullptr;
            const Stt* b = nullptr;
            const Stt* mid = nullptr;
            const Stt* alpha = nullptr;
            const Stt* dora = nullptr;
            const Stt* hada_w1_a = nullptr;
            const Stt* hada_w1_b = nullptr;
            const Stt* hada_w2_a = nullptr;
            const Stt* hada_w2_b = nullptr;
            const Stt* lokr_w1 = nullptr;
            const Stt* lokr_w1_a = nullptr;
            const Stt* lokr_w1_b = nullptr;
            const Stt* lokr_w2 = nullptr;
            const Stt* lokr_w2_a = nullptr;
            const Stt* lokr_w2_b = nullptr;
            const Stt* diff = nullptr;
            const Stt* diff_b = nullptr;
        };
        std::unordered_map<std::string, Group> groups;
        std::vector<std::string> raw_keys;
        for (const auto& t : tens) {
            std::string base;
            auto role = detail::classify_lora_tensor_name(t.name, base);
            if (role == detail::ParsedRole::None) continue;
            raw_keys.push_back(t.name);
            auto& g = groups[base];
            switch (role) {
                case detail::ParsedRole::LoraA:     g.a = &t; break;
                case detail::ParsedRole::LoraB:     g.b = &t; break;
                case detail::ParsedRole::LoraMid:   g.mid = &t; break;
                case detail::ParsedRole::DoraScale: g.dora = &t; break;
                case detail::ParsedRole::Alpha:     g.alpha = &t; break;
                case detail::ParsedRole::HadaW1A:   g.hada_w1_a = &t; break;
                case detail::ParsedRole::HadaW1B:   g.hada_w1_b = &t; break;
                case detail::ParsedRole::HadaW2A:   g.hada_w2_a = &t; break;
                case detail::ParsedRole::HadaW2B:   g.hada_w2_b = &t; break;
                case detail::ParsedRole::LokrW1:    g.lokr_w1 = &t; break;
                case detail::ParsedRole::LokrW1A:   g.lokr_w1_a = &t; break;
                case detail::ParsedRole::LokrW1B:   g.lokr_w1_b = &t; break;
                case detail::ParsedRole::LokrW2:    g.lokr_w2 = &t; break;
                case detail::ParsedRole::LokrW2A:   g.lokr_w2_a = &t; break;
                case detail::ParsedRole::LokrW2B:   g.lokr_w2_b = &t; break;
                case detail::ParsedRole::Diff:      g.diff = &t; break;
                case detail::ParsedRole::DiffB:     g.diff_b = &t; break;
                default: break;
            }
        }

        auto load_st_f32 = [&](const Stt& t, std::vector<float>& dst) -> bool {
            uint64_t nel = 1;
            for (uint64_t d : t.shape) nel *= d;
            uint64_t elem_b = detail::safetensors_dtype_bytes(t.dtype);
            if (elem_b == 0 || t.end < t.begin || (t.end - t.begin) != nel * elem_b) {
                out_err = "Unsupported dtype/size (" + t.dtype + ") in safetensors LoRA tensor " + t.name;
                return false;
            }
            std::vector<uint8_t> raw((size_t)(t.end - t.begin));
            if (!detail::fseek_u64(f, data_base + t.begin) || !detail::read_exact_f(f, raw.data(), raw.size())) {
                out_err = "Failed reading safetensors LoRA tensor " + t.name;
                return false;
            }
            if (!detail::decode_st_to_f32(raw.data(), t.dtype, (size_t)nel, dst)) {
                out_err = "Failed decoding safetensors LoRA tensor " + t.name;
                return false;
            }
            return true;
        };

        auto resolve_alpha_and_denom = [&](const std::string& key, int rank, const Stt* alpha_t,
                                           float& out_alpha, float& out_denom) -> bool {
            int eff_r = rank;
            for (const auto& rp : rank_pat) {
                if (detail::pattern_matches_key(key, rp.first) && rp.second > 0.0) {
                    eff_r = (int)std::llround(rp.second);
                    break;
                }
            }
            float alpha = has_cfg_alpha ? (float)cfg_alpha : (float)rank;
            for (const auto& ap : alpha_pat) {
                if (detail::pattern_matches_key(key, ap.first) && std::isfinite(ap.second)) {
                    alpha = (float)ap.second;
                    break;
                }
            }
            if (alpha_t) {
                std::vector<float> av;
                if (!load_st_f32(*alpha_t, av)) return false;
                if (!av.empty() && std::isfinite(av[0])) alpha = av[0];
            }
            float denom = use_rslora ? std::sqrt((float)eff_r) : (float)eff_r;
            if (denom <= 0.0f) denom = (float)std::max(1, rank);
            out_alpha = alpha;
            out_denom = denom;
            return true;
        };

        auto make_clean_hf = [](const std::string& key, bool is_bias) {
            std::string h = key;
            while (detail::starts_with(h, "base_model.model.")) h = h.substr(17);
            if (detail::starts_with(h, "base_model.")) h = h.substr(11);
            if (detail::ends_with(h, ".default")) h = h.substr(0, h.size() - 8);
            if (is_bias) {
                if (detail::ends_with(h, ".weight")) h = h.substr(0, h.size() - 7);
                if (!detail::ends_with(h, ".bias")) h += ".bias";
            } else {
                if (!detail::ends_with(h, ".weight")) h += ".weight";
            }
            return h;
        };

        const size_t my_adapter_idx = loaded_infos.size();
        size_t added = 0;
        int rep_r = 0;
        float rep_alpha = 0.0f;
        bool has_lora = false, has_dora = false, has_loha = false, has_lokr = false, has_locon = false, has_diff = false;

        for (const auto& kv : groups) {
            const std::string& key = kv.first;
            const auto& g = kv.second;

            // --- 1. Standard LoRA / DoRA / LoCon ---
            if (g.a && g.b) {
                if (g.a->shape.size() >= 2 && g.b->shape.size() >= 2) {
                    uint64_t ra = g.a->shape[0];
                    uint64_t K = 1;
                    for (size_t d = 1; d < g.a->shape.size(); ++d) K *= g.a->shape[d];
                    uint64_t M = g.b->shape[0];
                    uint64_t rb = g.b->shape[1];
                    bool is_conv = (g.a->shape.size() >= 3 || g.b->shape.size() >= 3);
                    // Verify trailing conv dims of B are 1 (standard LoCon up is [M, r, 1, 1])
                    bool b_ok = true;
                    for (size_t d = 2; d < g.b->shape.size(); ++d) if (g.b->shape[d] != 1) b_ok = false;
                    if (b_ok && ra > 0 && ra == rb && K > 0 && M > 0) {
                        float alpha = (float)ra, denom = (float)ra;
                        if (!resolve_alpha_and_denom(key, (int)ra, g.alpha, alpha, denom)) { std::fclose(f); return false; }

                        LoraMatrix lm;
                        lm.algo = LoraAlgo::LoRA;
                        lm.adapter_idx = my_adapter_idx;
                        lm.is_locon = is_conv;
                        lm.gguf_name = hf_to_gguf_tensor_name(key);
                        lm.hf_name = make_clean_hf(key, false);
                        lm.M = (int)M;
                        lm.K = (int)K;
                        lm.r = (int)ra;
                        lm.alpha = alpha;
                        lm.user_scale = user_scale;
                        lm.base_scale = alpha / denom;
                        lm.eff_scale = user_scale * lm.base_scale;
                        lm.is_hf_layout = true;
                        if (!load_st_f32(*g.a, lm.A) || !load_st_f32(*g.b, lm.B)) { std::fclose(f); return false; }

                        // Optional 1x1 Tucker mid contraction: B_eff[m, j] = sum_i B[m, i] * mid[i, j]
                        if (g.mid && g.mid->shape.size() >= 2 && g.mid->shape[0] == ra && g.mid->shape[1] == ra) {
                            uint64_t mid_tail = 1;
                            for (size_t d = 2; d < g.mid->shape.size(); ++d) mid_tail *= g.mid->shape[d];
                            if (mid_tail == 1) {
                                std::vector<float> mid_f;
                                if (!load_st_f32(*g.mid, mid_f)) { std::fclose(f); return false; }
                                std::vector<float> B_new((size_t)M * (size_t)ra, 0.0f);
                                for (uint64_t m_i = 0; m_i < M; ++m_i) {
                                    for (uint64_t j = 0; j < ra; ++j) {
                                        double acc = 0.0;
                                        for (uint64_t t = 0; t < ra; ++t)
                                            acc += (double)lm.B[(size_t)m_i * (size_t)ra + (size_t)t] *
                                                   (double)mid_f[(size_t)t * (size_t)ra + (size_t)j];
                                        B_new[(size_t)m_i * (size_t)ra + (size_t)j] = (float)acc;
                                    }
                                }
                                lm.B.swap(B_new);
                            }
                        }

                        if (g.dora) {
                            if (!load_st_f32(*g.dora, lm.dora_scale) || lm.dora_scale.size() != (size_t)M) {
                                std::fclose(f);
                                out_err = "DoRA scale size mismatch for " + key;
                                return false;
                            }
                            has_dora = true;
                        }
                        has_lora = true;
                        if (is_conv) has_locon = true;
                        if (rep_r == 0) { rep_r = lm.r; rep_alpha = lm.alpha; }
                        added += add_entry_with_auto_split(std::move(lm), key);
                    } else if (!b_ok || ra == 0 || ra != rb || K == 0 || M == 0) {
                        std::fclose(f);
                        out_err = "PEFT LoRA rank/shape mismatch for " + key;
                        return false;
                    }
                }
            }

            // --- 2. LyCORIS LoHa: delta = sc * ((W1a @ W1b) * (W2a @ W2b)) ---
            if (g.hada_w1_a && g.hada_w1_b && g.hada_w2_a && g.hada_w2_b) {
                if (g.hada_w1_a->shape.size() >= 2 && g.hada_w1_b->shape.size() >= 2 &&
                    g.hada_w2_a->shape.size() >= 2 && g.hada_w2_b->shape.size() >= 2) {
                    uint64_t M1 = g.hada_w1_a->shape[0], r1 = g.hada_w1_a->shape[1];
                    uint64_t r1b = g.hada_w1_b->shape[0], K1 = 1;
                    for (size_t d = 1; d < g.hada_w1_b->shape.size(); ++d) K1 *= g.hada_w1_b->shape[d];
                    uint64_t M2 = g.hada_w2_a->shape[0], r2 = g.hada_w2_a->shape[1];
                    uint64_t r2b = g.hada_w2_b->shape[0], K2 = 1;
                    for (size_t d = 1; d < g.hada_w2_b->shape.size(); ++d) K2 *= g.hada_w2_b->shape[d];
                    if (M1 == 0 || M1 != M2 || K1 == 0 || K1 != K2 || r1 == 0 || r1 != r1b || r2 == 0 || r2 != r2b) {
                        std::fclose(f);
                        out_err = "LoHa shape mismatch for " + key;
                        return false;
                    }
                    float alpha = (float)r1, denom = (float)r1;
                    if (!resolve_alpha_and_denom(key, (int)r1, g.alpha, alpha, denom)) { std::fclose(f); return false; }

                    LoraMatrix lm;
                    lm.algo = LoraAlgo::LoHa;
                    lm.adapter_idx = my_adapter_idx;
                    lm.gguf_name = hf_to_gguf_tensor_name(key);
                    lm.hf_name = make_clean_hf(key, false);
                    lm.M = (int)M1;
                    lm.K = (int)K1;
                    lm.r = (int)r1;
                    lm.r2 = (int)r2;
                    lm.alpha = alpha;
                    lm.user_scale = user_scale;
                    lm.base_scale = alpha / denom;
                    lm.eff_scale = user_scale * lm.base_scale;
                    lm.is_hf_layout = true;
                    if (!load_st_f32(*g.hada_w1_b, lm.A) || !load_st_f32(*g.hada_w1_a, lm.B) ||
                        !load_st_f32(*g.hada_w2_b, lm.A2) || !load_st_f32(*g.hada_w2_a, lm.B2)) {
                        std::fclose(f);
                        return false;
                    }
                    if (g.dora) {
                        if (!load_st_f32(*g.dora, lm.dora_scale) || lm.dora_scale.size() != (size_t)M1) {
                            std::fclose(f);
                            out_err = "DoRA scale size mismatch on LoHa " + key;
                            return false;
                        }
                        has_dora = true;
                    }
                    has_loha = true;
                    if (rep_r == 0) { rep_r = lm.r; rep_alpha = lm.alpha; }
                    added += add_entry_with_auto_split(std::move(lm), key);
                }
            }

            // --- 3. LyCORIS LoKr: delta = sc * kron(W1, W2) (full or factorized) ---
            const bool have_w1 = (g.lokr_w1 != nullptr) || (g.lokr_w1_a != nullptr && g.lokr_w1_b != nullptr);
            const bool have_w2 = (g.lokr_w2 != nullptr) || (g.lokr_w2_a != nullptr && g.lokr_w2_b != nullptr);
            if (have_w1 && have_w2) {
                LoraMatrix lm;
                lm.algo = LoraAlgo::LoKr;
                lm.adapter_idx = my_adapter_idx;
                lm.gguf_name = hf_to_gguf_tensor_name(key);
                lm.hf_name = make_clean_hf(key, false);
                lm.is_hf_layout = true;

                if (g.lokr_w1) {
                    if (g.lokr_w1->shape.size() != 2) { std::fclose(f); out_err = "Invalid lokr_w1 ndims: " + key; return false; }
                    lm.m1 = (int)g.lokr_w1->shape[0];
                    lm.k1 = (int)g.lokr_w1->shape[1];
                    lm.w1_fact = false;
                    if (!load_st_f32(*g.lokr_w1, lm.W1)) { std::fclose(f); return false; }
                } else {
                    if (g.lokr_w1_a->shape.size() != 2 || g.lokr_w1_b->shape.size() != 2 ||
                        g.lokr_w1_a->shape[1] != g.lokr_w1_b->shape[0]) {
                        std::fclose(f); out_err = "Invalid factorized lokr_w1 shape: " + key; return false;
                    }
                    lm.m1 = (int)g.lokr_w1_a->shape[0];
                    lm.r1_kr = (int)g.lokr_w1_a->shape[1];
                    lm.k1 = (int)g.lokr_w1_b->shape[1];
                    lm.w1_fact = true;
                    if (!load_st_f32(*g.lokr_w1_a, lm.W1a) || !load_st_f32(*g.lokr_w1_b, lm.W1b)) { std::fclose(f); return false; }
                }

                if (g.lokr_w2) {
                    if (g.lokr_w2->shape.size() < 2) { std::fclose(f); out_err = "Invalid lokr_w2 ndims: " + key; return false; }
                    lm.m2 = (int)g.lokr_w2->shape[0];
                    uint64_t k2_prod = 1;
                    for (size_t d = 1; d < g.lokr_w2->shape.size(); ++d) k2_prod *= g.lokr_w2->shape[d];
                    lm.k2 = (int)k2_prod;
                    lm.w2_fact = false;
                    if (!load_st_f32(*g.lokr_w2, lm.W2)) { std::fclose(f); return false; }
                } else {
                    if (g.lokr_w2_a->shape.size() != 2 || g.lokr_w2_b->shape.size() < 2 ||
                        g.lokr_w2_a->shape[1] != g.lokr_w2_b->shape[0]) {
                        std::fclose(f); out_err = "Invalid factorized lokr_w2 shape: " + key; return false;
                    }
                    lm.m2 = (int)g.lokr_w2_a->shape[0];
                    lm.r2_kr = (int)g.lokr_w2_a->shape[1];
                    uint64_t k2_prod = 1;
                    for (size_t d = 1; d < g.lokr_w2_b->shape.size(); ++d) k2_prod *= g.lokr_w2_b->shape[d];
                    lm.k2 = (int)k2_prod;
                    lm.w2_fact = true;
                    if (!load_st_f32(*g.lokr_w2_a, lm.W2a) || !load_st_f32(*g.lokr_w2_b, lm.W2b)) { std::fclose(f); return false; }
                }

                if (lm.m1 <= 0 || lm.k1 <= 0 || lm.m2 <= 0 || lm.k2 <= 0) {
                    std::fclose(f); out_err = "Zero dimension in LoKr: " + key; return false;
                }
                lm.M = lm.m1 * lm.m2;
                lm.K = lm.k1 * lm.k2;
                int r_eff = lm.w2_fact ? lm.r2_kr : (lm.w1_fact ? lm.r1_kr : 0);
                lm.r = r_eff;
                if (r_eff > 0) {
                    float alpha = (float)r_eff, denom = (float)r_eff;
                    if (!resolve_alpha_and_denom(key, r_eff, g.alpha, alpha, denom)) { std::fclose(f); return false; }
                    lm.alpha = alpha;
                    lm.base_scale = alpha / denom;
                } else {
                    // Full unfactorized Kronecker product: LyCORIS / ComfyUI standard base_scale = 1.0
                    lm.alpha = 1.0f;
                    lm.base_scale = 1.0f;
                }
                lm.user_scale = user_scale;
                lm.eff_scale = user_scale * lm.base_scale;

                if (g.dora) {
                    if (!load_st_f32(*g.dora, lm.dora_scale) || lm.dora_scale.size() != (size_t)lm.M) {
                        std::fclose(f);
                        out_err = "DoRA scale size mismatch on LoKr " + key;
                        return false;
                    }
                    has_dora = true;
                }
                has_lokr = true;
                if (rep_r == 0) { rep_r = lm.r; rep_alpha = lm.alpha; }
                added += add_entry_with_auto_split(std::move(lm), key);
            }

            // --- 4. Full Matrix / 1D Vector Diff (.diff) ---
            if (g.diff && !g.diff->shape.empty()) {
                LoraMatrix dm;
                dm.algo = LoraAlgo::Diff;
                dm.adapter_idx = my_adapter_idx;
                dm.gguf_name = hf_to_gguf_tensor_name(key);
                dm.hf_name = make_clean_hf(key, false);
                dm.is_hf_layout = true;
                if (g.diff->shape.size() == 1) {
                    dm.M = 1;
                    dm.K = (int)g.diff->shape[0];
                    dm.is_vec = true;
                } else {
                    dm.M = (int)g.diff->shape[0];
                    uint64_t K = 1;
                    for (size_t d = 1; d < g.diff->shape.size(); ++d) K *= g.diff->shape[d];
                    dm.K = (int)K;
                }
                dm.alpha = 1.0f;
                dm.user_scale = user_scale;
                dm.base_scale = 1.0f;
                dm.eff_scale = user_scale;
                if (!load_st_f32(*g.diff, dm.diff_mat)) { std::fclose(f); return false; }
                has_diff = true;
                added += add_entry_with_auto_split(std::move(dm), key);
            }

            // --- 5. Bias Diff (.diff_b) ---
            if (g.diff_b && g.diff_b->shape.size() == 1) {
                LoraMatrix dm;
                dm.algo = LoraAlgo::Diff;
                dm.adapter_idx = my_adapter_idx;
                std::string gname = hf_to_gguf_tensor_name(key);
                if (detail::ends_with(gname, ".weight")) gname = gname.substr(0, gname.size() - 7) + ".bias";
                else if (!detail::ends_with(gname, ".bias")) gname += ".bias";
                dm.gguf_name = gname;
                dm.hf_name = make_clean_hf(key, true);
                dm.M = 1;
                dm.K = (int)g.diff_b->shape[0];
                dm.is_vec = true;
                dm.is_hf_layout = true;
                dm.alpha = 1.0f;
                dm.user_scale = user_scale;
                dm.base_scale = 1.0f;
                dm.eff_scale = user_scale;
                if (!load_st_f32(*g.diff_b, dm.diff_mat)) { std::fclose(f); return false; }
                has_diff = true;
                add_entry(std::move(dm), key);
                added++;
            }
        }
        std::fclose(f);
        if (added == 0) {
            out_err = "No valid LoRA/DoRA/LoHa/LoKr/diff tensors found in safetensors: " + st_path;
            return false;
        }
        LoadedLoraInfo info{};
        info.path = st_path;
        info.format = cfg_path.empty() ? "safetensors" : "peft-safetensors";
        info.scale = user_scale;
        info.alpha = rep_alpha;
        info.r = rep_r;
        info.n_targets = added;
        info.algo = detail::classify_algo_summary(has_lora, has_dora, has_loha, has_lokr, has_locon, has_diff);
        info.arch = detail::detect_lora_arch(raw_keys, mhints.arch_hint);
        loaded_infos.push_back(std::move(info));
        return true;
    }

    bool load_all(const std::vector<std::string>& raw_specs, std::string& out_err) {
        clear();
        auto specs = parse_lora_specs(raw_specs);
        for (const auto& sp : specs) {
            std::string resolved, cfg_file;
            bool is_gguf = false;
            if (!resolve_lora_file(sp.path, resolved, cfg_file, is_gguf)) {
                out_err = "LoRA adapter not found or unrecognized format: " + sp.path;
                return false;
            }
            bool ok = is_gguf
                ? load_gguf_lora(resolved, sp.scale, out_err)
                : load_peft_safetensors_lora(resolved, cfg_file, sp.scale, out_err);
            if (!ok) return false;
        }
        return true;
    }

private:
    // Slice any LoraMatrix [row_off, row_off + slice_M) into an independent sub-matrix (exact across LoRA/DoRA/LoHa/LoKr/Diff!)
    static LoraMatrix slice_lora_matrix(const LoraMatrix& src, int row_off, int slice_M,
                                        const std::string& new_gguf, const std::string& new_hf) {
        LoraMatrix dst;
        dst.gguf_name = new_gguf;
        dst.hf_name = new_hf;
        dst.M = slice_M;
        dst.K = src.K;
        dst.r = src.r;
        dst.alpha = src.alpha;
        dst.eff_scale = src.eff_scale;
        dst.user_scale = src.user_scale;
        dst.base_scale = src.base_scale;
        dst.is_hf_layout = src.is_hf_layout;
        dst.algo = src.algo;
        dst.adapter_idx = src.adapter_idx;
        dst.is_locon = src.is_locon;
        dst.is_vec = false;

        if (!src.dora_scale.empty() && (size_t)(row_off + slice_M) <= src.dora_scale.size()) {
            dst.dora_scale.assign(src.dora_scale.begin() + (ptrdiff_t)row_off,
                                  src.dora_scale.begin() + (ptrdiff_t)(row_off + slice_M));
        }

        switch (src.algo) {
            case LoraAlgo::LoRA:
                dst.A = src.A;
                dst.B.assign(src.B.begin() + (ptrdiff_t)((size_t)row_off * (size_t)src.r),
                             src.B.begin() + (ptrdiff_t)((size_t)(row_off + slice_M) * (size_t)src.r));
                break;
            case LoraAlgo::LoHa:
                dst.r2 = src.r2;
                dst.A = src.A;
                dst.B.assign(src.B.begin() + (ptrdiff_t)((size_t)row_off * (size_t)src.r),
                             src.B.begin() + (ptrdiff_t)((size_t)(row_off + slice_M) * (size_t)src.r));
                dst.A2 = src.A2;
                dst.B2.assign(src.B2.begin() + (ptrdiff_t)((size_t)row_off * (size_t)src.r2),
                              src.B2.begin() + (ptrdiff_t)((size_t)(row_off + slice_M) * (size_t)src.r2));
                break;
            case LoraAlgo::LoKr:
                dst.slice_row_off = src.slice_row_off + row_off;
                dst.m1 = src.m1; dst.k1 = src.k1;
                dst.m2 = src.m2; dst.k2 = src.k2;
                dst.r1_kr = src.r1_kr; dst.r2_kr = src.r2_kr;
                dst.w1_fact = src.w1_fact; dst.w2_fact = src.w2_fact;
                dst.W1 = src.W1; dst.W1a = src.W1a; dst.W1b = src.W1b;
                dst.W2 = src.W2; dst.W2a = src.W2a; dst.W2b = src.W2b;
                break;
            case LoraAlgo::Diff:
                dst.diff_mat.assign(src.diff_mat.begin() + (ptrdiff_t)((size_t)row_off * (size_t)src.K),
                                    src.diff_mat.begin() + (ptrdiff_t)((size_t)(row_off + slice_M) * (size_t)src.K));
                break;
        }
        return dst;
    }

    size_t add_entry_with_auto_split(LoraMatrix lm, const std::string& raw_key) {
        // 1. Qwen-Image-2.1 fused img_mlp.gate_up -> unfused gate_layer + proj (exact across ALL algos!)
        if (!lm.is_vec && detail::ends_with(lm.gguf_name, ".img_mlp.gate_up.weight") && (lm.M % 2) == 0 && lm.M > 0) {
            int halfM = lm.M / 2;
            std::string pfx = lm.gguf_name.substr(0, lm.gguf_name.size() - std::strlen("gate_up.weight"));
            LoraMatrix lg = slice_lora_matrix(lm, 0,     halfM, pfx + "gate_layer.weight", pfx + "gate_layer.weight");
            LoraMatrix lp = slice_lora_matrix(lm, halfM, halfM, pfx + "proj.weight",       pfx + "proj.weight");
            add_entry(std::move(lg), pfx + "gate_layer");
            add_entry(std::move(lp), pfx + "proj");
            return 2;
        }
        // 2. FLUX.3 fused .qkv.weight (3*H) -> unfused q_proj + k_proj + v_proj
        if (!lm.is_vec && (lm.M % 3) == 0 && lm.M > 0 &&
            (detail::ends_with(lm.gguf_name, ".qkv.weight") || detail::ends_with(lm.gguf_name, ".attn.to_qkv.weight")) &&
            (lm.gguf_name.find("content_mode_blocks.") != std::string::npos ||
             lm.gguf_name.find("mode_blocks.") != std::string::npos ||
             lm.gguf_name.find("txt_mode_blocks.") != std::string::npos ||
             lm.gguf_name.find("single_blocks.") != std::string::npos ||
             lm.gguf_name.find("single_transformer_blocks.") != std::string::npos)) {
            int H = lm.M / 3;
            bool is_diffusers = detail::ends_with(lm.gguf_name, ".attn.to_qkv.weight");
            size_t slen = is_diffusers ? std::strlen("attn.to_qkv.weight") : std::strlen("qkv.weight");
            std::string pfx = lm.gguf_name.substr(0, lm.gguf_name.size() - slen);
            const char* nq = is_diffusers ? "attn.to_q" : "q_proj";
            const char* nk = is_diffusers ? "attn.to_k" : "k_proj";
            const char* nv = is_diffusers ? "attn.to_v" : "v_proj";
            LoraMatrix lq = slice_lora_matrix(lm, 0,     H, pfx + nq + ".weight", pfx + nq + ".weight");
            LoraMatrix lk = slice_lora_matrix(lm, H,     H, pfx + nk + ".weight", pfx + nk + ".weight");
            LoraMatrix lv = slice_lora_matrix(lm, 2 * H, H, pfx + nv + ".weight", pfx + nv + ".weight");
            add_entry(std::move(lq), pfx + nq);
            add_entry(std::move(lk), pfx + nk);
            add_entry(std::move(lv), pfx + nv);
            return 3;
        }
        add_entry(std::move(lm), raw_key);
        return 1;
    }

    static inline void add_algo_delta_row(const LoraMatrix& m, int64_t row, int K, float sc, float* dst) {
        switch (m.algo) {
            case LoraAlgo::LoRA: {
                const float* b_row = m.B.data() + (size_t)row * (size_t)m.r;
                for (int j = 0; j < m.r; ++j) {
                    float coef = sc * b_row[j];
                    if (coef == 0.0f) continue;
                    const float* a_row = m.A.data() + (size_t)j * (size_t)K;
                    for (int k = 0; k < K; ++k) dst[k] += coef * a_row[k];
                }
                break;
            }
            case LoraAlgo::LoHa: {
                std::vector<float> v1((size_t)K, 0.0f);
                std::vector<float> v2((size_t)K, 0.0f);
                const float* b1_row = m.B.data()  + (size_t)row * (size_t)m.r;
                const float* b2_row = m.B2.data() + (size_t)row * (size_t)m.r2;
                for (int j = 0; j < m.r; ++j) {
                    float c = b1_row[j];
                    if (c == 0.0f) continue;
                    const float* a1_row = m.A.data() + (size_t)j * (size_t)K;
                    for (int k = 0; k < K; ++k) v1[(size_t)k] += c * a1_row[k];
                }
                for (int j = 0; j < m.r2; ++j) {
                    float c = b2_row[j];
                    if (c == 0.0f) continue;
                    const float* a2_row = m.A2.data() + (size_t)j * (size_t)K;
                    for (int k = 0; k < K; ++k) v2[(size_t)k] += c * a2_row[k];
                }
                for (int k = 0; k < K; ++k) dst[k] += sc * v1[(size_t)k] * v2[(size_t)k];
                break;
            }
            case LoraAlgo::LoKr: {
                int64_t full_row = (int64_t)m.slice_row_off + row;
                int64_t r1 = full_row / (int64_t)m.m2;
                int64_t r2 = full_row % (int64_t)m.m2;
                if (r1 < 0 || r1 >= m.m1 || r2 < 0 || r2 >= m.m2) break;

                std::vector<float> row1((size_t)m.k1, 0.0f);
                if (!m.w1_fact) {
                    const float* p = m.W1.data() + (size_t)r1 * (size_t)m.k1;
                    std::memcpy(row1.data(), p, (size_t)m.k1 * sizeof(float));
                } else {
                    const float* a = m.W1a.data() + (size_t)r1 * (size_t)m.r1_kr;
                    for (int j = 0; j < m.r1_kr; ++j) {
                        float c = a[j];
                        if (c == 0.0f) continue;
                        const float* b = m.W1b.data() + (size_t)j * (size_t)m.k1;
                        for (int c1 = 0; c1 < m.k1; ++c1) row1[(size_t)c1] += c * b[c1];
                    }
                }

                std::vector<float> row2((size_t)m.k2, 0.0f);
                if (!m.w2_fact) {
                    const float* p = m.W2.data() + (size_t)r2 * (size_t)m.k2;
                    std::memcpy(row2.data(), p, (size_t)m.k2 * sizeof(float));
                } else {
                    const float* a = m.W2a.data() + (size_t)r2 * (size_t)m.r2_kr;
                    for (int j = 0; j < m.r2_kr; ++j) {
                        float c = a[j];
                        if (c == 0.0f) continue;
                        const float* b = m.W2b.data() + (size_t)j * (size_t)m.k2;
                        for (int c2 = 0; c2 < m.k2; ++c2) row2[(size_t)c2] += c * b[c2];
                    }
                }

                for (int c1 = 0; c1 < m.k1; ++c1) {
                    float w1v = sc * row1[(size_t)c1];
                    if (w1v == 0.0f) continue;
                    float* d = dst + (size_t)c1 * (size_t)m.k2;
                    for (int c2 = 0; c2 < m.k2; ++c2) d[c2] += w1v * row2[(size_t)c2];
                }
                break;
            }
            case LoraAlgo::Diff: {
                const float* dr = m.diff_mat.data() + (size_t)row * (size_t)K;
                for (int k = 0; k < K; ++k) dst[k] += sc * dr[k];
                break;
            }
        }
    }

    void apply_indices(const std::vector<size_t>& idxs, const std::string& label,
                       int64_t row, int K, float* row_f, int layout_filter) const {
        for (size_t idx : idxs) {
            const LoraMatrix& m = matrices[idx];
            if (layout_filter >= 0 && (int)m.is_hf_layout != layout_filter) continue;
            if (m.K != K || row < 0 || row >= m.M) {
                if (shape_mismatches.fetch_add(1, std::memory_order_relaxed) == 0) {
                    std::fprintf(stderr, "[OROCHI LORA WARN] Shape mismatch on '%s': base row=%lld K=%d vs LoRA M=%d K=%d (skipping)\n",
                                 label.c_str(), (long long)row, K, m.M, m.K);
                }
                continue;
            }
            if (m.user_scale == 0.0f) continue;
            if (!m.dora_scale.empty() && (size_t)row < m.dora_scale.size()) {
                // Exact DoRA magnitude decomposition across LoRA / LoHa / LoKr:
                // W' = W + base_scale * delta; W_dora = (dora_scale[row] / ||W'||_2) * W'
                // Blended when user_scale != 1.0: W + user_scale * (W_dora - W)
                std::vector<float> base_row;
                const bool blend = (m.user_scale != 1.0f);
                if (blend) base_row.assign(row_f, row_f + K);
                const float sc = blend ? m.base_scale : m.eff_scale;
                add_algo_delta_row(m, row, K, sc, row_f);
                double ss = 0.0;
                for (int k = 0; k < K; ++k) ss += (double)row_f[k] * (double)row_f[k];
                float norm = (float)std::sqrt(ss);
                if (norm > 1e-8f) {
                    float mag_ratio = m.dora_scale[(size_t)row] / norm;
                    if (blend) {
                        for (int k = 0; k < K; ++k) {
                            float dora_v = row_f[k] * mag_ratio;
                            row_f[k] = base_row[(size_t)k] + m.user_scale * (dora_v - base_row[(size_t)k]);
                        }
                    } else {
                        for (int k = 0; k < K; ++k) row_f[k] *= mag_ratio;
                    }
                }
            } else {
                add_algo_delta_row(m, row, K, m.eff_scale, row_f);
            }
        }
    }
};

} // namespace lora
} // namespace orochi
