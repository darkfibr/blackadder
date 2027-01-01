#pragma once
// gguf_jit.hpp — Zero-dependency Pure C++17 Native Quantized GGUF v2/v3 JIT Loader
// Probes any existing local .gguf (Q4_K_M, Q5_K_M, Q6_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1,
// Q2_K, Q3_K, IQ4_NL, IQ4_XS, F16, BF16, F32 — single or multi-part) directly off disk,
// extracts ModelConfig + embedded BPE tokenizer, and JIT-repacks weights into OROCHI's
// hardware-aware Dual-Brain GPU+RAM 4-bit S4 Vulkan layout with instant .cache reuse.
#include "bpe_tokenizer.hpp"
#include "model_config.hpp"
#include "safetensors_jit.hpp"
#include "gguf_iq_dequant.hpp" // [v1.2-turbo]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace orochi {

namespace gguf {

enum GgmlType : uint32_t {
    GGML_F32     = 0,
    GGML_F16     = 1,
    GGML_Q4_0    = 2,
    GGML_Q4_1    = 3,
    GGML_Q5_0    = 6,
    GGML_Q5_1    = 7,
    GGML_Q8_0    = 8,
    GGML_Q8_1    = 9,
    GGML_Q2_K    = 10,
    GGML_Q3_K    = 11,
    GGML_Q4_K    = 12,
    GGML_Q5_K    = 13,
    GGML_Q6_K    = 14,
    GGML_IQ2_XXS = 16, // [v1.2-turbo]
    GGML_IQ2_XS  = 17, // [v1.2-turbo]
    GGML_IQ3_XXS = 18, // [v1.2-turbo]
    GGML_IQ4_NL  = 20,
    GGML_IQ3_S   = 21, // [v1.2-turbo]
    GGML_IQ2_S   = 22, // [v1.2-turbo]
    GGML_IQ4_XS  = 23,
    GGML_IQ1_M   = 29, // [v1.2-turbo]
    GGML_BF16    = 30,
};

static inline int ggml_block_size(uint32_t t) {
    switch (t) {
        case GGML_F32: case GGML_F16: case GGML_BF16: return 1;
        case GGML_Q4_0: case GGML_Q4_1: case GGML_Q5_0: case GGML_Q5_1:
        case GGML_Q8_0: case GGML_IQ4_NL: return 32;
        case GGML_Q2_K: case GGML_Q3_K: case GGML_Q4_K:
        case GGML_Q5_K: case GGML_Q6_K: case GGML_IQ4_XS:
        case GGML_IQ2_XXS: case GGML_IQ2_XS: case GGML_IQ3_XXS: // [v1.2-turbo]
        case GGML_IQ3_S: case GGML_IQ2_S: case GGML_IQ1_M:      // [v1.2-turbo]
            return 256;
        default: return 0;
    }
}

static inline size_t ggml_type_bytes(uint32_t t) {
    switch (t) {
        case GGML_F32:    return 4;
        case GGML_F16:    return 2;
        case GGML_BF16:   return 2;
        case GGML_Q4_0:   return 18;
        case GGML_Q4_1:   return 20;
        case GGML_Q5_0:   return 22;
        case GGML_Q5_1:   return 24;
        case GGML_Q8_0:   return 34;
        case GGML_Q2_K:   return 84;
        case GGML_Q3_K:   return 110;
        case GGML_Q4_K:   return 144;
        case GGML_Q5_K:   return 176;
        case GGML_Q6_K:   return 210;
        case GGML_IQ4_NL:  return 18;
        case GGML_IQ4_XS:  return 136;
        case GGML_IQ2_XXS: return 66;  // [v1.2-turbo]
        case GGML_IQ2_XS:  return 74;  // [v1.2-turbo]
        case GGML_IQ3_XXS: return 98;  // [v1.2-turbo]
        case GGML_IQ3_S:   return 110; // [v1.2-turbo]
        case GGML_IQ2_S:   return 82;  // [v1.2-turbo]
        case GGML_IQ1_M:   return 56;  // [v1.2-turbo]
        default:          return 0;
    }
}

static inline size_t ggml_row_bytes(uint32_t t, int64_t K) {
    int bs = ggml_block_size(t);
    size_t tb = ggml_type_bytes(t);
    if (bs <= 0 || tb == 0) return 0;
    return (size_t)((K + bs - 1) / bs) * tb;
}

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4));
    }
}

static constexpr int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline bool dequant_ggml_row(const uint8_t* src, uint32_t t, int K, float* dst) {
    auto rd16 = [](const uint8_t* p) -> uint16_t { uint16_t v; std::memcpy(&v, p, 2); return v; };
    auto rd32 = [](const uint8_t* p) -> uint32_t { uint32_t v; std::memcpy(&v, p, 4); return v; };

    switch (t) {
    case GGML_F32:
        std::memcpy(dst, src, (size_t)K * 4);
        return true;
    case GGML_F16: {
        const uint16_t* p = (const uint16_t*)src;
        for (int i = 0; i < K; ++i) dst[i] = fp16_to_f32(p[i]);
        return true;
    }
    case GGML_BF16: {
        const uint16_t* p = (const uint16_t*)src;
        for (int i = 0; i < K; ++i) dst[i] = bf16_to_f32(p[i]);
        return true;
    }
    case GGML_Q8_0: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 34;
            float d = fp16_to_f32(rd16(bp));
            const int8_t* qs = (const int8_t*)(bp + 2);
            float* y = dst + b * 32;
            for (int j = 0; j < 32; ++j) y[j] = d * (float)qs[j];
        }
        return true;
    }
    case GGML_Q4_0: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 18;
            float d = fp16_to_f32(rd16(bp));
            const uint8_t* qs = bp + 2;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                y[j]      = d * (float)((int)(qs[j] & 0x0F) - 8);
                y[j + 16] = d * (float)((int)(qs[j] >> 4)   - 8);
            }
        }
        return true;
    }
    case GGML_Q4_1: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 20;
            float d = fp16_to_f32(rd16(bp));
            float m = fp16_to_f32(rd16(bp + 2));
            const uint8_t* qs = bp + 4;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                y[j]      = d * (float)(qs[j] & 0x0F) + m;
                y[j + 16] = d * (float)(qs[j] >> 4)   + m;
            }
        }
        return true;
    }
    case GGML_Q5_0: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 22;
            float d = fp16_to_f32(rd16(bp));
            uint32_t qh = rd32(bp + 2);
            const uint8_t* qs = bp + 6;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                int xh0 = ((qh >> j) & 1u) << 4;
                int xh1 = ((qh >> (j + 16)) & 1u) << 4;
                y[j]      = d * (float)(((int)(qs[j] & 0x0F) | xh0) - 16);
                y[j + 16] = d * (float)(((int)(qs[j] >> 4)   | xh1) - 16);
            }
        }
        return true;
    }
    case GGML_Q5_1: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 24;
            float d = fp16_to_f32(rd16(bp));
            float m = fp16_to_f32(rd16(bp + 2));
            uint32_t qh = rd32(bp + 4);
            const uint8_t* qs = bp + 8;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                int xh0 = ((qh >> j) & 1u) << 4;
                int xh1 = ((qh >> (j + 16)) & 1u) << 4;
                y[j]      = d * (float)((int)(qs[j] & 0x0F) | xh0) + m;
                y[j + 16] = d * (float)((int)(qs[j] >> 4)   | xh1) + m;
            }
        }
        return true;
    }
    case GGML_Q2_K: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 84;
            const uint8_t* scales = bp;
            const uint8_t* qs = bp + 16;
            float d = fp16_to_f32(rd16(bp + 80));
            float min_v = fp16_to_f32(rd16(bp + 82));
            float* y = dst + b * 256;
            const uint8_t* q = qs;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = scales[is++];
                    float dl = d * (float)(sc & 0xF);
                    float ml = min_v * (float)(sc >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l] >> shift) & 3) - ml;
                    sc = scales[is++];
                    dl = d * (float)(sc & 0xF);
                    ml = min_v * (float)(sc >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l + 16] >> shift) & 3) - ml;
                    shift += 2;
                }
                q += 32;
            }
        }
        return true;
    }
    case GGML_Q3_K: {
        int nb = K / 256;
        const uint32_t kmask1 = 0x03030303u;
        const uint32_t kmask2 = 0x0f0f0f0fu;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 110;
            const uint8_t* hm = bp;
            const uint8_t* q = bp + 32;
            uint32_t aux[4];
            std::memcpy(aux, bp + 96, 12);
            uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            const int8_t* scales = (const int8_t*)aux;
            float d_all = fp16_to_f32(rd16(bp + 108));
            float* y = dst + b * 256;
            int is = 0;
            uint8_t m = 1;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    float dl = d_all * (float)(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l)
                        *y++ = dl * (float)((int)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                    dl = d_all * (float)(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l)
                        *y++ = dl * (float)((int)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
        return true;
    }
    case GGML_Q4_K: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 144;
            float d    = fp16_to_f32(rd16(bp));
            float dmin = fp16_to_f32(rd16(bp + 2));
            const uint8_t* scales = bp + 4;
            const uint8_t* q = bp + 16;
            float* y = dst + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, scales, &sc, &m);
                float d1 = d * (float)sc, m1 = dmin * (float)m;
                get_scale_min_k4(is + 1, scales, &sc, &m);
                float d2 = d * (float)sc, m2 = dmin * (float)m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (float)(q[l] & 0xF) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (float)(q[l] >> 4)  - m2;
                q += 32; is += 2;
            }
        }
        return true;
    }
    case GGML_Q5_K: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 176;
            float d    = fp16_to_f32(rd16(bp));
            float dmin = fp16_to_f32(rd16(bp + 2));
            const uint8_t* scales = bp + 4;
            const uint8_t* qh = bp + 16;
            const uint8_t* q  = bp + 48;
            float* y = dst + b * 256;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, scales, &sc, &m);
                float d1 = d * (float)sc, m1 = dmin * (float)m;
                get_scale_min_k4(is + 1, scales, &sc, &m);
                float d2 = d * (float)sc, m2 = dmin * (float)m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (float)((q[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (float)((q[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
                q += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
        }
        return true;
    }
    case GGML_Q6_K: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 210;
            const uint8_t* ql = bp;
            const uint8_t* qh = bp + 128;
            const int8_t*  sc = (const int8_t*)(bp + 192);
            float d = fp16_to_f32(rd16(bp + 208));
            float* y = dst + b * 256;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = (int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l +  0] = d * (float)sc[is + 0] * (float)q1;
                    y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                    y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                    y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
        }
        return true;
    }
    case GGML_IQ4_NL: {
        int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 18;
            float d = fp16_to_f32(rd16(bp));
            const uint8_t* qs = bp + 2;
            float* y = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                y[j]      = d * (float)kvalues_iq4nl[qs[j] & 0x0F];
                y[j + 16] = d * (float)kvalues_iq4nl[qs[j] >> 4];
            }
        }
        return true;
    }
    case GGML_IQ4_XS: {
        int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t)b * 136;
            float d = fp16_to_f32(rd16(bp));
            uint16_t scales_h = rd16(bp + 2);
            const uint8_t* scales_l = bp + 4;
            const uint8_t* qs = bp + 8;
            float* y = dst + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
                float dl = d * (float)(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[j]      = dl * (float)kvalues_iq4nl[qs[j] & 0x0F];
                    y[j + 16] = dl * (float)kvalues_iq4nl[qs[j] >> 4];
                }
                y += 32; qs += 16;
            }
        }
        return true;
    }
    case GGML_IQ2_XXS: // [v1.2-turbo]
    case GGML_IQ2_XS:
    case GGML_IQ3_XXS:
    case GGML_IQ3_S:
    case GGML_IQ2_S:
    case GGML_IQ1_M:
        return iq::dequant_iq_row(src, t, K, dst, fp16_to_f32);
    default:
        return false;
    }
}

struct GgufTensor {
    std::string name;
    int ndims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t abs_offset = 0;
    int file_idx = 0;
};

struct GgufIndex {
    std::vector<std::string> files;
    uint64_t total_file_bytes = 0;
    std::unordered_map<std::string, std::string> kv_str;
    std::unordered_map<std::string, int64_t>     kv_int;
    std::unordered_map<std::string, double>      kv_flt;
    std::unordered_map<std::string, std::vector<int64_t>> kv_iarr;
    std::vector<std::string> tok_tokens;
    std::vector<std::string> tok_merges;
    std::vector<int32_t>     tok_types;
    std::unordered_map<std::string, GgufTensor> tensors;

    std::string get_s(const std::string& k, const std::string& def = "") const {
        auto it = kv_str.find(k); return it != kv_str.end() ? it->second : def;
    }
    int64_t get_i(const std::string& k, int64_t def = 0) const {
        auto it = kv_int.find(k); return it != kv_int.end() ? it->second : def;
    }
    double get_f(const std::string& k, double def = 0.0) const {
        auto it = kv_flt.find(k);
        if (it != kv_flt.end()) return it->second;
        auto iti = kv_int.find(k);
        return iti != kv_int.end() ? (double)iti->second : def;
    }
    bool has_tensor(const std::string& n) const { return tensors.count(n) > 0; }
};

static inline int fseek64(FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (int64_t)off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

static inline uint64_t ftell64(FILE* f) {
#ifdef _WIN32
    return (uint64_t)_ftelli64(f);
#else
    return (uint64_t)ftello(f);
#endif
}

static inline bool read_exact(FILE* f, void* dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, f) == n;
}

static bool parse_single_gguf_header(const std::string& path, int file_idx, bool load_tok_arrays, GgufIndex& idx) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[OROCHI GGUF ERR] Cannot open %s\n", path.c_str()); return false; }

    auto rd_u32 = [&]() -> uint32_t { uint32_t v = 0; read_exact(f, &v, 4); return v; };
    auto rd_u64 = [&]() -> uint64_t { uint64_t v = 0; read_exact(f, &v, 8); return v; };
    auto rd_str = [&]() -> std::string {
        uint64_t n = rd_u64();
        if (n > 64ULL * 1024 * 1024) return "";
        std::string s((size_t)n, '\0');
        if (n > 0) read_exact(f, &s[0], (size_t)n);
        return s;
    };

    char magic[4]{};
    if (!read_exact(f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        std::fclose(f);
        fprintf(stderr, "[OROCHI GGUF ERR] Invalid GGUF magic in %s\n", path.c_str());
        return false;
    }
    uint32_t ver = rd_u32();
    if (ver < 2 || ver > 3) {
        std::fclose(f);
        fprintf(stderr, "[OROCHI GGUF ERR] Unsupported GGUF version %u\n", ver);
        return false;
    }
    uint64_t n_tensors = rd_u64();
    uint64_t n_kv      = rd_u64();

    auto skip_scalar_bytes = [](uint32_t vt) -> size_t {
        switch (vt) {
            case 0: case 1: case 7: return 1;
            case 2: case 3:         return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    };

    std::function<void(uint32_t, const std::string&, bool)> read_val = [&](uint32_t vt, const std::string& key, bool store) {
        switch (vt) {
            case 0: { uint8_t v = 0; read_exact(f, &v, 1); if (store) idx.kv_int[key] = v; break; }
            case 1: { int8_t  v = 0; read_exact(f, &v, 1); if (store) idx.kv_int[key] = v; break; }
            case 2: { uint16_t v = 0; read_exact(f, &v, 2); if (store) idx.kv_int[key] = v; break; }
            case 3: { int16_t  v = 0; read_exact(f, &v, 2); if (store) idx.kv_int[key] = v; break; }
            case 4: { uint32_t v = 0; read_exact(f, &v, 4); if (store) idx.kv_int[key] = v; break; }
            case 5: { int32_t  v = 0; read_exact(f, &v, 4); if (store) idx.kv_int[key] = v; break; }
            case 6: { float    v = 0; read_exact(f, &v, 4); if (store) idx.kv_flt[key] = v; break; }
            case 7: { uint8_t  v = 0; read_exact(f, &v, 1); if (store) idx.kv_int[key] = (v != 0 ? 1 : 0); break; }
            case 8: { std::string s = rd_str(); if (store) idx.kv_str[key] = std::move(s); break; }
            case 10: { uint64_t v = 0; read_exact(f, &v, 8); if (store) idx.kv_int[key] = (int64_t)v; break; }
            case 11: { int64_t  v = 0; read_exact(f, &v, 8); if (store) idx.kv_int[key] = v; break; }
            case 12: { double   v = 0; read_exact(f, &v, 8); if (store) idx.kv_flt[key] = v; break; }
            case 9: {
                uint32_t et = rd_u32();
                uint64_t cnt = rd_u64();
                if (load_tok_arrays && key == "tokenizer.ggml.tokens" && et == 8) {
                    idx.tok_tokens.reserve((size_t)cnt);
                    for (uint64_t i = 0; i < cnt; ++i) idx.tok_tokens.push_back(rd_str());
                } else if (load_tok_arrays && key == "tokenizer.ggml.merges" && et == 8) {
                    idx.tok_merges.reserve((size_t)cnt);
                    for (uint64_t i = 0; i < cnt; ++i) idx.tok_merges.push_back(rd_str());
                } else if (load_tok_arrays && key == "tokenizer.ggml.token_type" && (et == 5 || et == 4)) {
                    idx.tok_types.resize((size_t)cnt);
                    read_exact(f, idx.tok_types.data(), (size_t)cnt * 4);
                } else if (store && cnt <= 512 && (et == 0 || et == 1 || et == 2 || et == 3 || et == 4 || et == 5 || et == 7 || et == 10 || et == 11)) {
                    std::vector<int64_t> arr;
                    arr.reserve((size_t)cnt);
                    for (uint64_t i = 0; i < cnt; ++i) {
                        int64_t iv = 0;
                        switch (et) {
                            case 0: { uint8_t  v = 0; read_exact(f, &v, 1); iv = v; break; }
                            case 1: { int8_t   v = 0; read_exact(f, &v, 1); iv = v; break; }
                            case 2: { uint16_t v = 0; read_exact(f, &v, 2); iv = v; break; }
                            case 3: { int16_t  v = 0; read_exact(f, &v, 2); iv = v; break; }
                            case 4: { uint32_t v = 0; read_exact(f, &v, 4); iv = v; break; }
                            case 5: { int32_t  v = 0; read_exact(f, &v, 4); iv = v; break; }
                            case 7: { uint8_t  v = 0; read_exact(f, &v, 1); iv = (v != 0 ? 1 : 0); break; }
                            case 10: { uint64_t v = 0; read_exact(f, &v, 8); iv = (int64_t)v; break; }
                            case 11: { int64_t  v = 0; read_exact(f, &v, 8); iv = v; break; }
                        }
                        arr.push_back(iv);
                    }
                    idx.kv_iarr[key] = std::move(arr);
                } else if (et == 8) {
                    for (uint64_t i = 0; i < cnt; ++i) {
                        uint64_t n = rd_u64();
                        fseek64(f, ftell64(f) + n);
                    }
                } else if (size_t esz = skip_scalar_bytes(et); esz > 0) {
                    fseek64(f, ftell64(f) + cnt * esz);
                } else {
                    for (uint64_t i = 0; i < cnt; ++i) read_val(et, "", false);
                }
                break;
            }
            default: break;
        }
    };

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = rd_str();
        uint32_t vt = rd_u32();
        read_val(vt, key, file_idx == 0);
    }

    uint64_t align = (uint64_t)std::max<int64_t>(1, idx.get_i("general.alignment", 32));
    std::vector<GgufTensor> local_t;
    local_t.reserve((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t{};
        t.name = rd_str();
        t.ndims = (int)rd_u32();
        for (int d = 0; d < t.ndims; ++d) {
            uint64_t dv = rd_u64();
            if (d < 4) t.dims[d] = dv;
        }
        t.type = rd_u32();
        t.abs_offset = rd_u64(); // relative first; adjusted right below
        t.file_idx = file_idx;
        local_t.push_back(std::move(t));
    }

    uint64_t hdr_end = ftell64(f);
    uint64_t data_off = ((hdr_end + align - 1) / align) * align;
    std::fclose(f);

    for (auto& t : local_t) {
        t.abs_offset += data_off;
        idx.tensors[t.name] = std::move(t);
    }
    return true;
}

static bool open_gguf_index(const std::string& spec_path, bool load_tok_arrays, GgufIndex& idx) {
    namespace fs = std::filesystem;
    idx = GgufIndex{};
    std::string main_file = spec_path;
    if (fs::is_directory(spec_path)) {
        std::vector<std::string> found;
        for (auto& e : fs::directory_iterator(spec_path)) {
            if (!e.is_regular_file()) continue;
            std::string p = e.path().string();
            if (p.size() > 5 && p.substr(p.size() - 5) == ".gguf") found.push_back(p);
        }
        std::sort(found.begin(), found.end());
        if (found.empty()) {
            fprintf(stderr, "[OROCHI GGUF ERR] No .gguf files found in %s\n", spec_path.c_str());
            return false;
        }
        main_file = found[0];
    }

    // Detect multi-part split pattern: *-00001-of-0000N.gguf
    size_t of_pos = main_file.rfind("-of-");
    if (of_pos != std::string::npos && of_pos >= 6 && main_file.size() >= of_pos + 14 &&
        main_file.substr(main_file.size() - 5) == ".gguf") {
        std::string prefix = main_file.substr(0, of_pos - 5);
        std::string total_s = main_file.substr(of_pos + 4, 5);
        int total_n = std::atoi(total_s.c_str());
        if (total_n > 1 && total_n <= 64) {
            for (int k = 1; k <= total_n; ++k) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%05d-of-%05d.gguf", k, total_n);
                std::string part = prefix + buf;
                if (fs::exists(part)) idx.files.push_back(part);
            }
        }
    }
    if (idx.files.empty()) idx.files.push_back(main_file);

    for (size_t fi = 0; fi < idx.files.size(); ++fi) {
        std::error_code ec;
        idx.total_file_bytes += fs::file_size(idx.files[fi], ec);
        if (!parse_single_gguf_header(idx.files[fi], (int)fi, load_tok_arrays && fi == 0, idx))
            return false;
    }
    return true;
}

static bool is_gguf_spec(const std::string& spec) {
    namespace fs = std::filesystem;
    if (spec.size() >= 5 && spec.substr(spec.size() - 5) == ".gguf") return true;
    std::error_code ec;
    if (fs::is_directory(spec, ec)) {
        bool has_gguf = false, has_cfg = false;
        for (auto& e : fs::directory_iterator(spec, ec)) {
            if (!e.is_regular_file()) continue;
            std::string fn = e.path().filename().string();
            if (fn == "config.json") has_cfg = true;
            if (fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf") has_gguf = true;
        }
        return has_gguf && !has_cfg;
    }
    return false;
}

static bool load_tokenizer_from_gguf(const std::string& spec, BpeTokenizer& tok) {
    GgufIndex idx;
    if (!open_gguf_index(spec, true, idx)) return false;
    if (idx.tok_tokens.empty()) {
        fprintf(stderr, "[OROCHI GGUF ERR] No embedded tokenizer.ggml.tokens in %s\n", spec.c_str());
        return false;
    }
    tok = BpeTokenizer();
    std::string tmodel = idx.get_s("tokenizer.ggml.model", "gpt2");
    std::string tpre   = idx.get_s("tokenizer.ggml.pre", "");
    if (tmodel == "llama" || tmodel == "spm" || tmodel.find("gemma") != std::string::npos) tok.use_metaspace = true;
    if (tpre == "qwen4" || tpre == "qwen35") tok.use_qwen4_pretok = true;
    if (tpre == "tekken" || tpre == "pixtral") tok.use_tekken_pretok = true;
    if (tpre == "gpt-4o" || tpre == "llama4" || tpre == "inkling2") tok.use_gpt4o_pretok = true;

    int V = (int)idx.tok_tokens.size();
    tok.id_to_tok.resize(V);
    tok.vocab.reserve((size_t)V * 2);
    for (int id = 0; id < V; ++id) {
        const std::string& s = idx.tok_tokens[id];
        tok.id_to_tok[id] = s;
        tok.vocab[s] = id;
        int32_t tt = (id < (int)idx.tok_types.size()) ? idx.tok_types[id] : 1;
        if ((tt == 3 || tt == 4) && !s.empty()) {
            tok.added_tokens.push_back({s, id});
        }
    }
    std::sort(tok.added_tokens.begin(), tok.added_tokens.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    tok.merges.reserve(idx.tok_merges.size() * 2 + 16);
    for (size_t rank = 0; rank < idx.tok_merges.size(); ++rank) {
        const std::string& m = idx.tok_merges[rank];
        size_t sp = m.find(' ');
        if (sp != std::string::npos) {
            std::string key = m.substr(0, sp) + '\x01' + m.substr(sp + 1);
            tok.merges[key] = (int)rank;
        }
    }
    printf("[OROCHI GGUF BPE] Loaded embedded tokenizer: %d vocab, %zu merges, %zu special tokens (0%% Python!)\n",
           V, tok.merges.size(), tok.added_tokens.size());
    fflush(stdout);
    return true;
}

} // namespace gguf
#include "engine/dory2_loader.hpp"
namespace gguf {

static bool build_config_from_gguf(const GgufIndex& idx, ModelConfig& C) {
    C = ModelConfig{};
    std::string arch = idx.get_s("general.architecture", "");
    if (arch.empty()) {
        fprintf(stderr, "[OROCHI GGUF ERR] Missing general.architecture metadata\n");
        return false;
    }
    std::string ap = arch + ".";

    if (arch == "qwen35moe")      C.model_type = "qwen3_5_moe";
    else if (arch == "qwen35")    C.model_type = "qwen3_5";
    else if (arch == "qwen3moe")  C.model_type = "qwen3_moe";
    else if (arch == "qwen3vl")   C.model_type = "qwen3"; // [v2.1-qwen-image] text-only Qwen3-VL TE matches Qwen3
    else if (arch == "glm4moe")   C.model_type = "glm4_moe";
    else                          C.model_type = arch;

    C.hidden_size         = (int)idx.get_i(ap + "embedding_length", 0);
    C.total_block_count   = (int)idx.get_i(ap + "block_count", 0);
    C.nextn_predict_layers = (int)idx.get_i(ap + "nextn_predict_layers", 0);
    C.num_hidden_layers   = C.total_block_count;
    if (C.nextn_predict_layers > 0 && C.total_block_count > C.nextn_predict_layers) {
        C.num_hidden_layers = C.total_block_count - C.nextn_predict_layers;
    }
    C.num_attention_heads = (int)idx.get_i(ap + "attention.head_count", 0);
    C.num_key_value_heads = (int)idx.get_i(ap + "attention.head_count_kv", C.num_attention_heads);
    C.head_dim            = (int)idx.get_i(ap + "attention.key_length",
                                           C.num_attention_heads > 0 ? C.hidden_size / C.num_attention_heads : 128);
    C.intermediate_size   = (int)idx.get_i(ap + "feed_forward_length", 0);
    C.rms_norm_eps        = (float)idx.get_f(ap + "attention.layer_norm_rms_epsilon", 1e-6);
    C.rope_theta          = (float)idx.get_f(ap + "rope.freq_base", 1000000.0);

    int rope_dims = (int)idx.get_i(ap + "rope.dimension_count", C.head_dim);
    C.rot_dim = (rope_dims > 0 && rope_dims <= C.head_dim) ? rope_dims : C.head_dim;
    C.partial_rotary_factor = (C.head_dim > 0) ? ((float)C.rot_dim / (float)C.head_dim) : 1.0f;
    if (auto itrs = idx.kv_iarr.find(ap + "rope.dimension_sections"); itrs != idx.kv_iarr.end()) {
        bool any_nz = false;
        for (int d = 0; d < 4 && d < (int)itrs->second.size(); ++d) {
            C.mrope_sections[d] = (int)itrs->second[d];
            if (C.mrope_sections[d] != 0) any_nz = true;
        }
        C.has_mrope = any_nz;
    }

    // Pad & Image tokens (needed by PLE n-gram boundary resets)
    C.pad_token_id   = (int)idx.get_i("tokenizer.ggml.padding_token_id", -1);
    C.image_token_id = (int)idx.get_i(ap + "ple.image_token_id", -1);

    // Hyper-Connections (qwen4exp: count=4, low_rank=256)
    {
        int hc_n  = (int)idx.get_i(ap + "hyper_connection.count", 0);
        int hc_lr = (int)idx.get_i(ap + "hyper_connection.low_rank", 0);
        if (hc_n > 1 && hc_lr > 0) {
            C.has_hc = true;
            C.n_hc = hc_n;
            C.hc_low_rank = hc_lr;
        }
    }

    // Sparse Attention Indexer (qwen4exp: QSA top-k over compressed pools)
    {
        int idx_nh = (int)idx.get_i(ap + "attention.indexer.head_count", 0);
        int idx_kl = (int)idx.get_i(ap + "attention.indexer.key_length", 0);
        int idx_tk = (int)idx.get_i(ap + "attention.indexer.top_k", 0);
        if (idx_nh > 0 && idx_kl > 0) {
            C.has_sparse_indexer = true;
            C.indexer_head_count = idx_nh;
            C.indexer_key_length = idx_kl;
            C.indexer_top_k = idx_tk;
            int cr = (int)idx.get_i(ap + "attention.compress_ratios", 0);
            if (cr <= 0) {
                if (auto itcr = idx.kv_iarr.find(ap + "attention.compress_ratios"); itcr != idx.kv_iarr.end()) {
                    for (int li = 0; li < C.num_hidden_layers && li < (int)itcr->second.size(); ++li) {
                        if (itcr->second[li] > 0) { cr = (int)itcr->second[li]; break; }
                    }
                }
            }
            C.indexer_compress_ratio = (cr > 0) ? cr : 4;
        }
    }

    // Per-Layer Embeddings (qwen4exp: shard-1 mmap sparse n-gram table fused at blk.1)
    if (auto itpl = idx.kv_iarr.find(ap + "ple.layers"); itpl != idx.kv_iarr.end() && !itpl->second.empty()) {
        for (int64_t pl : itpl->second) {
            if (pl >= 0 && pl < (int64_t)C.num_hidden_layers) C.ple_layers.push_back((int)pl);
        }
        if (!C.ple_layers.empty()) {
            C.has_ple = true;
            C.ple_dim = (int)idx.get_i(ap + "embedding_length_per_layer_input", 0);
            C.ple_ngram_size = (int)idx.get_i(ap + "ple.ngram_size", 0);
            C.ple_heads_per_ngram = (int)idx.get_i(ap + "ple.heads_per_ngram", 0);
            C.ple_conv_kernel = (int)idx.get_i(ap + "ple.conv_kernel", 0);
            C.ple_eos_token_id = (int)idx.get_i(ap + "ple.eos_token_id", C.pad_token_id);
            C.ple_num_heads = (C.ple_ngram_size >= 2 && C.ple_heads_per_ngram > 0)
                ? (C.ple_ngram_size - 1) * C.ple_heads_per_ngram : 0;
            if (auto itm = idx.kv_iarr.find(ap + "ple.layer_multipliers"); itm != idx.kv_iarr.end())
                for (int64_t v : itm->second) C.ple_layer_multipliers.push_back((uint64_t)v);
            if (auto ito = idx.kv_iarr.find(ap + "ple.head_offsets"); ito != idx.kv_iarr.end())
                for (int64_t v : ito->second) C.ple_head_offsets.push_back((uint64_t)v);
            if (auto itv = idx.kv_iarr.find(ap + "ple.head_vocab_sizes"); itv != idx.kv_iarr.end())
                for (int64_t v : itv->second) C.ple_head_vocab_sizes.push_back((uint64_t)v);
        }
    }

    // Vocab size directly from token_embd.weight [H, V]
    if (auto it = idx.tensors.find("token_embd.weight"); it != idx.tensors.end()) {
        C.vocab_size = (int)it->second.dims[1];
        if (C.hidden_size <= 0) C.hidden_size = (int)it->second.dims[0];
    }
    C.tie_word_embeddings = !idx.has_tensor("output.weight");

    // GGUF converters already bake (1 + w) into RMSNorm tensors for Qwen3.5 / Gemma!
    C.one_plus_w_norm = false;

    // Hybrid Mamba-2 (Nemotron-H / Nemotron-Cascade-3 `nemotron_h_moe`) vs Dory2.0 GDP vs DeltaNet + Full Attention
    if (arch == "dory2") {
        if (!parse_dory2_config_from_gguf(idx, C)) return false;
        C.default_temp  = (float)idx.get_f("general.sampling.temp", 1.0);
        C.default_top_p = (float)idx.get_f("general.sampling.top_p", 0.95);
        C.bos_token_id  = (int)idx.get_i("tokenizer.ggml.bos_token_id", 1);
        int eos_id = (int)idx.get_i("tokenizer.ggml.eos_token_id", 11);
        if (eos_id >= 0) C.eos_token_ids.push_back(eos_id);
        return C.hidden_size > 0 && C.num_hidden_layers > 0 && C.vocab_size > 0;
    }
    const bool is_nemotron_h_arch = (arch == "nemotron_h_moe" || arch == "nemotron_h");
    if (is_nemotron_h_arch) {
        C.is_nemotron_h = true;
        C.has_mamba2 = true;
        C.has_deltanet = false;
        C.full_attention_interval = 1;
        C.use_relu2 = true;
        C.moe_non_gated = true;
        C.rot_dim = 0; // Pure NoPE attention verified in llama.cpp nemotron-h.cpp
        C.partial_rotary_factor = 0.0f;
        C.mamba_d_conv  = (int)idx.get_i(ap + "ssm.conv_kernel", 4);
        C.mamba_d_state = (int)idx.get_i(ap + "ssm.state_size", 128);
        C.mamba_n_group = (int)idx.get_i(ap + "ssm.group_count", 8);
        C.mamba_d_inner = (int)idx.get_i(ap + "ssm.inner_size", 4096);
        C.mamba_n_head  = (int)idx.get_i(ap + "ssm.time_step_rank", 64);
        C.mamba_head_dim = (C.mamba_n_head > 0) ? (C.mamba_d_inner / C.mamba_n_head) : 64;
        C.layer_kind.assign(C.num_hidden_layers, ModelConfig::LAYER_STD_TRANSFORMER);
        C.n_lin_layers = 0; C.n_mamba2_layers = 0; C.n_full_layers = 0; C.n_moe_only_layers = 0;
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            std::string bp = "blk." + std::to_string(li) + ".";
            if (idx.has_tensor(bp + "ssm_in.weight")) {
                C.layer_kind[(size_t)li] = ModelConfig::LAYER_MAMBA2;
                C.n_mamba2_layers++;
            } else if (idx.has_tensor(bp + "attn_q.weight")) {
                C.layer_kind[(size_t)li] = ModelConfig::LAYER_ATTN_ONLY;
                C.n_full_layers++;
            } else {
                C.layer_kind[(size_t)li] = ModelConfig::LAYER_MOE_ONLY;
                C.n_moe_only_layers++;
            }
        }
    } else {
        int fai = (int)idx.get_i(ap + "full_attention_interval", 0);
        bool has_ssm_tensors = idx.has_tensor("blk.0.ssm_a") || idx.has_tensor("blk.0.ssm_conv1d.weight");
        if (has_ssm_tensors || fai > 1) {
            C.has_deltanet = true;
            C.deltanet_tiled_v = true; // llama.cpp GGUF reorders V heads into tiled broadcast order!
            C.full_attention_interval = (fai > 1) ? fai : 4;
            C.lin_conv = (int)idx.get_i(ap + "ssm.conv_kernel", 4);
            C.lin_kd   = (int)idx.get_i(ap + "ssm.state_size", 128);
            C.lin_nk   = (int)idx.get_i(ap + "ssm.group_count", 16);
            C.lin_nv   = (int)idx.get_i(ap + "ssm.time_step_rank", 32);
            int inner  = (int)idx.get_i(ap + "ssm.inner_size", C.lin_nv * 128);
            C.lin_vd   = (C.lin_nv > 0) ? (inner / C.lin_nv) : 128;
        } else {
            C.has_deltanet = false;
            C.full_attention_interval = 1;
        }
        C.n_lin_layers = 0; C.n_full_layers = 0;
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            if (C.is_linear_layer(li)) C.n_lin_layers++; else C.n_full_layers++;
        }
    }

    // Probe first full-attention layer directly from tensor directory (0% hardcoding!)
    int first_full = 0;
    for (int li = 0; li < C.num_hidden_layers; ++li) if (C.has_kv_cache_layer(li)) { first_full = li; break; }
    std::string fbp = "blk." + std::to_string(first_full) + ".";
    C.has_qk_norm  = idx.has_tensor(fbp + "attn_q_norm.weight") && idx.has_tensor(fbp + "attn_k_norm.weight");
    C.has_qkv_bias = idx.has_tensor(fbp + "attn_q.bias");
    if (auto itq = idx.tensors.find(fbp + "attn_q.weight"); itq != idx.tensors.end()) {
        int q_out = (int)itq->second.dims[1];
        int q_dim = C.num_attention_heads * C.head_dim;
        if (q_dim > 0 && q_out == q_dim * 2) C.has_q_gate = true;
    }
    if (!C.has_deltanet && idx.has_tensor(fbp + "attn_gate.weight")) {
        C.has_q_gate = true;
    }
    if (idx.has_tensor("blk.0.ffn_norm.weight") && idx.has_tensor("blk.0.post_attention_norm.weight") &&
        idx.has_tensor("blk.0.post_ffw_norm.weight")) {
        C.has_post_norms = true;
    }

    // Sliding-window attention pattern, logit scale & softcapping (Muse Glimmer, Gemma, etc.)
    C.sliding_window = (int)idx.get_i(ap + "attention.sliding_window", 0);
    if (auto itsw = idx.kv_iarr.find(ap + "attention.sliding_window_pattern"); itsw != idx.kv_iarr.end()) {
        C.layer_is_sliding.assign(C.num_hidden_layers, 0);
        for (int li = 0; li < C.num_hidden_layers && li < (int)itsw->second.size(); ++li)
            C.layer_is_sliding[li] = (itsw->second[li] != 0) ? 1 : 0;
    }
    if (auto itkv = idx.kv_iarr.find(ap + "attention.head_count_kv"); itkv != idx.kv_iarr.end() && !itkv->second.empty()) {
        int kv_slide = 0, kv_glob = 0;
        for (int li = 0; li < C.num_hidden_layers && li < (int)itkv->second.size(); ++li) {
            int kv_l = (int)itkv->second[li];
            if (C.is_sliding_layer(li)) { if (kv_slide <= 0) kv_slide = kv_l; }
            else                        { if (kv_glob  <= 0) kv_glob  = kv_l; }
        }
        if (kv_slide > 0) C.num_key_value_heads = kv_slide;
        if (kv_glob  > 0) {
            if (kv_slide > 0 && kv_glob != kv_slide) C.num_global_key_value_heads = kv_glob;
            else if (kv_slide <= 0) C.num_key_value_heads = kv_glob;
        }
    }
    C.final_logit_softcapping = (float)idx.get_f(ap + "final_logit_softcapping", 0.0);
    C.logit_scale             = (float)idx.get_f(ap + "logit_scale", 1.0);
    C.default_temp            = (float)idx.get_f("general.sampling.temp", 0.0);
    C.default_top_p           = (float)idx.get_f("general.sampling.top_p", 0.0);
    C.default_top_k           = (int)idx.get_i("general.sampling.top_k", 0);

    // MoE auto-detection directly from GGUF metadata + tensors
    C.num_experts         = (int)idx.get_i(ap + "expert_count", 0);
    C.num_experts_per_tok = (int)idx.get_i(ap + "expert_used_count", 0);
    if (C.num_experts > 1 && C.num_experts_per_tok > 0) {
        C.is_moe = true;
        C.moe_intermediate_raw = (int)idx.get_i(ap + "expert_feed_forward_length", 0);
        C.moe_intermediate_size = (is_nemotron_h_arch && C.moe_intermediate_raw > 0)
                                ? ((C.moe_intermediate_raw + 127) & ~127)
                                : C.moe_intermediate_raw;
        C.shared_expert_intermediate_size = (int)idx.get_i(ap + "expert_shared_feed_forward_length", 0);
        if (C.shared_expert_intermediate_size <= 0) {
            int nsh = (int)idx.get_i(ap + "expert_shared_count", 0);
            if (nsh > 0) C.shared_expert_intermediate_size = nsh * C.moe_intermediate_raw;
        }
        // Detect leading dense layers automatically from tensor presence!
        int lead_dense = is_nemotron_h_arch ? 0 : (int)idx.get_i(ap + "leading_dense_block_count", -1);
        if (lead_dense < 0) {
            lead_dense = 0;
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                std::string bp = "blk." + std::to_string(li) + ".";
                if (!idx.has_tensor(bp + "ffn_gate_exps.weight") && idx.has_tensor(bp + "ffn_gate.weight"))
                    lead_dense = li + 1;
                else break;
            }
        }
        C.first_k_dense_replace = lead_dense;
        int gating = (int)idx.get_i(ap + "expert_gating_func", 0); // 1=softmax, 2=sigmoid
        C.use_sigmoid_router = (gating == 2) || (arch == "glm4moe") || (arch == "deepseek2") || is_nemotron_h_arch;
        C.routed_scaling_factor = (float)idx.get_f(ap + "expert_weights_scale", 1.0);
        C.norm_topk_prob = (idx.get_i(ap + "expert_weights_norm", 1) != 0);
        if (C.intermediate_size <= 0 || is_nemotron_h_arch)
            C.intermediate_size = std::max(C.moe_intermediate_size, C.shared_expert_intermediate_size);
    }

    // Architecture-specific flags (Gemma 2/3/4 GeGLU, Muse Glimmer, thinking support)
    if (arch.find("gemma") != std::string::npos) {
        C.use_gelu = true;
        C.embed_scale = std::sqrt((float)C.hidden_size);
    }
    if (arch == "gemma4") {
        int shared_kv = (int)idx.get_i(ap + "attention.shared_kv_layers", 0);
        int ple_dim   = (int)idx.get_i(ap + "embedding_length_per_layer_input", 0);
        if (shared_kv > 0 || ple_dim > 0 || idx.has_tensor("per_layer_token_embd.weight")) {
            fprintf(stderr,
                    "[OROCHI GGUF ERR] Unsupported gemma4 GGUF variant (shared_kv_layers=%d, ple_dim=%d): "
                    "PLE / shared-KV GGUFs (e.g. Gemma-4 E2B/E4B) are not yet supported in gguf_jit.\n",
                    shared_kv, ple_dim);
            return false;
        }
        int key_len     = (int)idx.get_i(ap + "attention.key_length", C.head_dim);
        int key_len_swa = (int)idx.get_i(ap + "attention.key_length_swa", 0);
        if (key_len_swa > 0) {
            C.head_dim = key_len_swa;
            C.global_head_dim = (key_len > 0) ? key_len : key_len_swa;
        } else {
            C.head_dim = key_len;
        }
        double fb_global = idx.get_f(ap + "rope.freq_base", 1000000.0);
        double fb_swa    = idx.get_f(ap + "rope.freq_base_swa", 0.0);
        if (fb_swa > 0.0) {
            C.rope_theta = (float)fb_swa;
            C.global_rope_theta = (float)fb_global;
        }
        int rd_swa = (int)idx.get_i(ap + "rope.dimension_count_swa", C.head_dim);
        C.rot_dim = (rd_swa > 0 && rd_swa <= C.head_dim) ? rd_swa : C.head_dim;
        C.partial_rotary_factor = (C.head_dim > 0) ? ((float)C.rot_dim / (float)C.head_dim) : 1.0f;
        int g_d = (C.global_head_dim > 0) ? C.global_head_dim : C.head_dim;
        // Infer proportional partial RoPE from rope_freqs.weight (finite 1.0 entries vs ~1e30 disabled pairs)
        int g_rd = (int)idx.get_i(ap + "rope.dimension_count", g_d);
        if (auto itrf = idx.tensors.find("rope_freqs.weight"); itrf != idx.tensors.end()) {
            const auto& rt = itrf->second;
            int n_rf = (int)rt.dims[0];
            if (n_rf > 0 && rt.type == GGML_F32 && rt.file_idx >= 0 && rt.file_idx < (int)idx.files.size()) {
                FILE* rf = std::fopen(idx.files[rt.file_idx].c_str(), "rb");
                if (rf) {
                    std::vector<float> rfv((size_t)n_rf, 0.0f);
                    fseek64(rf, rt.abs_offset);
                    if (read_exact(rf, rfv.data(), (size_t)n_rf * 4ULL)) {
                        int n_lead = 0;
                        while (n_lead < n_rf && std::isfinite(rfv[n_lead]) && std::fabs(rfv[n_lead]) < 1e10f) ++n_lead;
                        if (n_lead > 0 && n_lead * 2 <= g_d) {
                            g_rd = n_lead * 2;
                            if (g_rd < g_d) C.global_rope_proportional = true;
                        }
                    }
                    std::fclose(rf);
                }
            }
        }
        C.global_partial_rotary_factor = (g_d > 0) ? ((float)g_rd / (float)g_d) : 1.0f;
        if (C.global_rope_theta <= 0.0f) C.global_rope_theta = (float)fb_global;
        C.one_plus_w_norm = false;
        C.has_v_norm = true;
        C.attn_scale_override = 1.0f;
        C.has_layer_scalar = idx.has_tensor("blk.0.layer_output_scale.weight");
        C.attention_k_eq_v = false;
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            if (!C.is_sliding_layer(li) && !idx.has_tensor("blk." + std::to_string(li) + ".attn_v.weight")) {
                C.attention_k_eq_v = true;
                break;
            }
        }
    }
    if (arch == "muse-glimmer") {
        C.embed_rms_norm = true;
        C.global_no_rope = true;
        C.post_norm_eps  = 1e-8f;
        C.supports_thinking = true;
        if (C.layer_is_sliding.empty() && C.sliding_window > 0) {
            C.layer_is_sliding.assign(C.num_hidden_layers, 1);
            for (int li = 3; li < C.num_hidden_layers; li += 4) C.layer_is_sliding[li] = 0;
        }
    }
    if (arch.find("qwen3") != std::string::npos || arch == "qwen4exp" || arch == "glm4moe" || arch == "deepseek2" || is_nemotron_h_arch) {
        C.supports_thinking = true;
    }

    // EOS & BOS tokens
    C.bos_token_id = (int)idx.get_i("tokenizer.ggml.bos_token_id", -1);
    int eos_id = (int)idx.get_i("tokenizer.ggml.eos_token_id", -1);
    if (eos_id >= 0) C.eos_token_ids.push_back(eos_id);
    int eot_id = (int)idx.get_i("tokenizer.ggml.eot_token_id", -1);
    if (eot_id >= 0 && std::find(C.eos_token_ids.begin(), C.eos_token_ids.end(), eot_id) == C.eos_token_ids.end())
        C.eos_token_ids.push_back(eot_id);

    return C.hidden_size > 0 && C.num_hidden_layers > 0 && C.vocab_size > 0;
}

static bool load_config_from_gguf(const std::string& spec, ModelConfig& C) {
    GgufIndex idx;
    if (!open_gguf_index(spec, false, idx)) return false;
    return build_config_from_gguf(idx, C);
}

static bool open_ple_mmap_from_gguf(const GgufIndex& idx, JitPackedModel& out) {
    const auto& C = out.cfg;
    if (!C.has_ple) return true;
    if (C.ple_num_heads <= 0 || C.ple_num_heads > 64 || C.ple_dim <= 0 || C.ple_ngram_size < 2 ||
        (int)C.ple_layer_multipliers.size() < C.ple_ngram_size ||
        (int)C.ple_head_offsets.size() < C.ple_num_heads ||
        (int)C.ple_head_vocab_sizes.size() < C.ple_num_heads) {
        fprintf(stderr, "[OROCHI GGUF ERR] Incomplete PLE metadata (heads=%d, dim=%d, ngram=%d)\n",
                C.ple_num_heads, C.ple_dim, C.ple_ngram_size);
        return false;
    }
    auto it = idx.tensors.find("per_layer_token_embd.weight");
    if (it == idx.tensors.end()) {
        fprintf(stderr, "[OROCHI GGUF ERR] Missing shard-1 tensor 'per_layer_token_embd.weight'\n");
        return false;
    }
    const GgufTensor& gt = it->second;
    if (gt.ndims < 2 || gt.dims[0] != (uint64_t)C.ple_dim || gt.file_idx < 0 || gt.file_idx >= (int)idx.files.size()) {
        fprintf(stderr, "[OROCHI GGUF ERR] Invalid per_layer_token_embd.weight shape/file (dims=[%llu,%llu], file_idx=%d)\n",
                (unsigned long long)gt.dims[0], (unsigned long long)gt.dims[1], gt.file_idx);
        return false;
    }
    uint64_t max_rows = 0;
    for (int h = 0; h < C.ple_num_heads; ++h) {
        if (C.ple_head_vocab_sizes[h] == 0) {
            fprintf(stderr, "[OROCHI GGUF ERR] Zero PLE vocab size for head %d\n", h);
            return false;
        }
        uint64_t end_r = C.ple_head_offsets[h] + C.ple_head_vocab_sizes[h];
        if (end_r < C.ple_head_offsets[h] || end_r > gt.dims[1]) {
            fprintf(stderr, "[OROCHI GGUF ERR] PLE head %d range [%llu, %llu) exceeds tensor rows %llu\n",
                    h, (unsigned long long)C.ple_head_offsets[h], (unsigned long long)end_r, (unsigned long long)gt.dims[1]);
            return false;
        }
        if (end_r > max_rows) max_rows = end_r;
    }
    float ple_scale = 1.0f;
    if (auto its = idx.tensors.find("per_layer_token_embd.scale"); its != idx.tensors.end()) {
        const GgufTensor& st = its->second;
        if (st.type != GGML_F32 || st.file_idx < 0 || st.file_idx >= (int)idx.files.size()) {
            fprintf(stderr, "[OROCHI GGUF ERR] per_layer_token_embd.scale must be F32\n");
            return false;
        }
        FILE* sf = std::fopen(idx.files[st.file_idx].c_str(), "rb");
        if (!sf) return false;
        fseek64(sf, st.abs_offset);
        bool ok = read_exact(sf, &ple_scale, 4);
        std::fclose(sf);
        if (!ok || !std::isfinite(ple_scale)) {
            fprintf(stderr, "[OROCHI GGUF ERR] Failed reading per_layer_token_embd.scale\n");
            return false;
        }
    }
    if (!out.ple_mmap.open_gguf_shard(idx.files[gt.file_idx], gt.abs_offset, gt.dims[1], (int)gt.dims[0], gt.type, ple_scale)) {
        fprintf(stderr, "[OROCHI GGUF ERR] Failed mmap-ing shard-1 PLE table %s\n", idx.files[gt.file_idx].c_str());
        return false;
    }
    printf("[OROCHI GGUF PLE] mmap read-only %s (%llu rows x %d, type=%u, scale=%.4f, 0 MiB unpacked into RAM!)\n",
           idx.files[gt.file_idx].c_str(), (unsigned long long)gt.dims[1], (int)gt.dims[0], gt.type, ple_scale);
    fflush(stdout);
    return true;
}

static inline uint64_t bucket_vram_budget(uint64_t vram_budget_bytes) {
    if (vram_budget_bytes < (256ULL << 20)) return vram_budget_bytes;
    const uint64_t step = (vram_budget_bytes >= (4ULL << 30)) ? (512ULL << 20) : (256ULL << 20);
    return (vram_budget_bytes / step) * step;
}

static inline bool is_stale_oro_cache_sibling(const std::string& candidate_name,
                                              const std::string& base_filename,
                                              const std::string& mode_suffix,
                                              const std::string& active_cache_name) {
    if (candidate_name == active_cache_name) return false;
    const std::string prefix = base_filename + ".orochi_s4.v1";
    const std::string tail = mode_suffix + ".cache";
    if (candidate_name.size() <= prefix.size() + 3u + tail.size()) return false;
    if (candidate_name.compare(0, prefix.size(), prefix) != 0) return false;
    size_t pos = prefix.size();
    if (candidate_name[pos] != '0' && candidate_name[pos] != '1') return false;
    ++pos;
    if (candidate_name[pos] != '.') return false;
    ++pos;
    const size_t digits_start = pos;
    while (pos < candidate_name.size() && candidate_name[pos] >= '0' && candidate_name[pos] <= '9') {
        ++pos;
    }
    if (pos == digits_start || pos >= candidate_name.size() || candidate_name[pos] != 'M') return false;
    ++pos;
    return candidate_name.size() - pos == tail.size() &&
           candidate_name.compare(pos, tail.size(), tail) == 0;
}

static inline size_t prune_stale_oro_cache_siblings(const std::string& cache_path,
                                                    const std::string& base_filename,
                                                    const std::string& mode_suffix) {
    std::error_code ec;
    const std::filesystem::path active_path(cache_path);
    const std::filesystem::path dir = active_path.parent_path().empty() ? std::filesystem::path(".") : active_path.parent_path();
    const std::string active_name = active_path.filename().string();
    size_t pruned = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        std::error_code fec;
        if (!entry.is_regular_file(fec) || fec) continue;
        const std::string name = entry.path().filename().string();
        if (!is_stale_oro_cache_sibling(name, base_filename, mode_suffix, active_name)) continue;
        std::error_code rec;
        if (std::filesystem::remove(entry.path(), rec) && !rec) {
            printf("[OROCHI CACHE PRUNED] Removed stale sibling %s\n", name.c_str());
            fflush(stdout);
            ++pruned;
        }
    }
    return pruned;
}

static bool jit_load_gguf(const std::string& spec, uint64_t vram_budget_bytes,
                          int n_threads, bool use_cache, JitPackedModel& out,
                          uint64_t max_slab_bytes = 3850ULL * 1024 * 1024,
                          const std::vector<std::string>& lora_raw_specs = {}, // [v1.2-platform]
                          bool enable_mtp = false) {                           // [v1.2-mtp]
    auto t0 = std::chrono::steady_clock::now();
    GgufIndex idx;
    if (!open_gguf_index(spec, false, idx)) return false;
    if (!build_config_from_gguf(idx, out.cfg)) return false;
    out.raw_model_bytes = idx.total_file_bytes;
    if (out.cfg.is_dory2) {
        return jit_load_dory2_gguf(idx, out, max_slab_bytes, lora_raw_specs, vram_budget_bytes, use_cache);
    }

    // Deterministic VRAM cache bucketing (512 MiB >= 4 GiB, else 256 MiB)
    {
        const uint64_t orig_budget = vram_budget_bytes;
        vram_budget_bytes = bucket_vram_budget(vram_budget_bytes);
        if (vram_budget_bytes != orig_budget) {
            printf("[OROCHI CACHE BUCKET] Snapped VRAM budget %.2f GiB -> %.2f GiB (%llu MiB boundary)\n",
                   (double)orig_budget / 1073741824.0, (double)vram_budget_bytes / 1073741824.0,
                   (unsigned long long)((orig_budget >= (4ULL << 30)) ? 512ULL : 256ULL));
            fflush(stdout);
        }
    }

    // [v1.2-turbo] S8 backbone promotion mode for qwen4exp (C.has_hc): backbone (default) | selective | hc | 0
    // Optional diagnostic bitmask override: OROCHI_S8_MASK=<hex>
    // Bits: 0=hc 1=ple 2=indexer 3=attn_v 4=attn_k 5=attn_q 6=attn_o 7=ssm_out 8=shexp 9=attn_qkv 10=attn_gate
    static constexpr uint32_t S8M_HC   = 1u << 0;
    static constexpr uint32_t S8M_PLE  = 1u << 1;
    static constexpr uint32_t S8M_IDX  = 1u << 2;
    static constexpr uint32_t S8M_AV   = 1u << 3;
    static constexpr uint32_t S8M_AK   = 1u << 4;
    static constexpr uint32_t S8M_AQ   = 1u << 5;
    static constexpr uint32_t S8M_AO   = 1u << 6;
    static constexpr uint32_t S8M_SMOT = 1u << 7;
    static constexpr uint32_t S8M_SH   = 1u << 8;
    static constexpr uint32_t S8M_QKV  = 1u << 9;
    static constexpr uint32_t S8M_ZG   = 1u << 10;
    static constexpr uint32_t S8M_ALL  = 0x7FFu;
    static constexpr uint32_t S8M_SEL  = S8M_HC | S8M_PLE | S8M_IDX | S8M_AV | S8M_AK | S8M_SMOT | S8M_SH; // 0x19F
    static constexpr uint32_t S8M_HCO  = S8M_HC | S8M_PLE | S8M_IDX; // 0x007
    uint32_t s8_mask = 0u;
    std::string s8_cache_sfx;
    const char* s8_mode_name = "off";
    if (out.cfg.has_hc || out.cfg.is_nemotron_h) {
        const char* sm = std::getenv("OROCHI_S8_MODE");
        const char* mk = std::getenv("OROCHI_S8_MASK");
        const bool default_s8_on = out.cfg.has_hc || (vram_budget_bytes >= (10ULL << 30));
        if (mk && mk[0]) {
            s8_mask = (uint32_t)std::strtoul(mk, nullptr, 0) & S8M_ALL;
            s8_mode_name = "mask";
        } else if ((!sm || !sm[0]) && !default_s8_on) {
            s8_mask = 0u;
            s8_mode_name = "0";
        } else if (!sm || !sm[0] || std::strcmp(sm, "backbone") == 0) {
            s8_mask = S8M_ALL;
            s8_mode_name = "backbone";
        } else if (std::strcmp(sm, "selective") == 0) {
            s8_mask = S8M_SEL;
            s8_mode_name = "selective";
        } else if (std::strcmp(sm, "hc") == 0) {
            s8_mask = S8M_HCO;
            s8_mode_name = "hc";
        } else if (std::strcmp(sm, "0") == 0 || std::strcmp(sm, "off") == 0 ||
                   std::strcmp(sm, "false") == 0 || std::strcmp(sm, "none") == 0) {
            s8_mask = 0u;
            s8_mode_name = "0";
        } else {
            s8_mask = S8M_ALL;
            s8_mode_name = "backbone";
        }
        if (s8_mask == S8M_ALL)      s8_cache_sfx = "";
        else if (s8_mask == S8M_SEL) s8_cache_sfx = ".s8sel";
        else if (s8_mask == S8M_HCO) s8_cache_sfx = ".s8hc";
        else if (s8_mask == 0u)      s8_cache_sfx = ".s4bb";
        else {
            char mbuf[24];
            std::snprintf(mbuf, sizeof(mbuf), ".s8m%03x", (unsigned)s8_mask);
            s8_cache_sfx = mbuf;
        }
    }
    const bool s8_hc   = (s8_mask & S8M_HC)   != 0u;
    const bool s8_ple  = (s8_mask & S8M_PLE)  != 0u;
    const bool s8_idx  = (s8_mask & S8M_IDX)  != 0u;
    const bool s8_av   = (s8_mask & S8M_AV)   != 0u;
    const bool s8_ak   = (s8_mask & S8M_AK)   != 0u;
    const bool s8_aq   = (s8_mask & S8M_AQ)   != 0u;
    const bool s8_ao   = (s8_mask & S8M_AO)   != 0u;
    const bool s8_smot = (s8_mask & S8M_SMOT) != 0u;
    const bool s8_sh   = (s8_mask & S8M_SH)   != 0u;
    const bool s8_qkv  = (s8_mask & S8M_QKV)  != 0u;
    const bool s8_zg   = (s8_mask & S8M_ZG)   != 0u;

    // [v1.2-mtp] Detect valid NextN/MTP blk.<L> tensors when enabled
    const int mtp_li = out.cfg.num_hidden_layers;
    const std::string mbp = "blk." + std::to_string(mtp_li) + ".";
    const bool has_mtp_tensors = enable_mtp && out.cfg.has_hc && out.cfg.is_moe &&
        out.cfg.nextn_predict_layers > 0 &&
        idx.has_tensor(mbp + "nextn.eh_proj.weight") &&
        idx.has_tensor(mbp + "nextn.enorm.weight") &&
        idx.has_tensor(mbp + "nextn.hnorm.weight") &&
        idx.has_tensor(mbp + "nextn.hc_head_norm.weight") &&
        idx.has_tensor(mbp + "nextn.hc_head_down.weight") &&
        idx.has_tensor(mbp + "nextn.hc_head_up.weight") &&
        idx.has_tensor(mbp + "hc_attn_norm.weight") &&
        idx.has_tensor(mbp + "hc_attn_down_inject.weight") &&
        idx.has_tensor(mbp + "hc_attn_up.weight") &&
        idx.has_tensor(mbp + "hc_ffn_norm.weight") &&
        idx.has_tensor(mbp + "hc_ffn_down_inject.weight") &&
        idx.has_tensor(mbp + "hc_ffn_up.weight") &&
        idx.has_tensor(mbp + "attn_q.weight") &&
        idx.has_tensor(mbp + "attn_k.weight") &&
        idx.has_tensor(mbp + "attn_v.weight") &&
        idx.has_tensor(mbp + "attn_output.weight") &&
        idx.has_tensor(mbp + "ffn_gate_inp.weight") &&
        idx.has_tensor(mbp + "ffn_gate_exps.weight") &&
        idx.has_tensor(mbp + "ffn_up_exps.weight") &&
        idx.has_tensor(mbp + "ffn_down_exps.weight");

    // [v1.2-platform + v1.2-turbo + v1.2-mtp] Cache v11 ("OROCHIB\0") with composed suffixes + legacy v10 compat
    const auto lora_specs = lora::parse_lora_specs(lora_raw_specs);
    const std::string lora_sfx = lora::compute_cache_suffix(lora_specs);
    const std::string mtp_cache_sfx = has_mtp_tensors ? ".mtp" : "";
    const std::string nh_cache_sfx  = out.cfg.is_nemotron_h ? ".nhv2" : "";
    std::string budget_mb_s = std::to_string(vram_budget_bytes / (1024ULL * 1024ULL)) + "M";
    std::string cache_path = idx.files[0] + ".orochi_s4.v11." + budget_mb_s + s8_cache_sfx + mtp_cache_sfx + nh_cache_sfx + lora_sfx + ".cache";
    std::string legacy_v10_path = idx.files[0] + ".orochi_s4.v10." + budget_mb_s + s8_cache_sfx + mtp_cache_sfx + ".cache";
    bool cache_hit = false;
    if (use_cache) {
        cache_hit = try_load_oro_cache(cache_path, vram_budget_bytes, out) && (!has_mtp_tensors || out.mtp.present);
        if (!cache_hit && lora_sfx.empty() && !out.cfg.is_nemotron_h)
            cache_hit = try_load_oro_cache(legacy_v10_path, vram_budget_bytes, out) && (!has_mtp_tensors || out.mtp.present);
        if (!cache_hit) {
            out.layers.clear(); out.gpu_slabs.clear(); out.s8_slab.clear(); out.cpu_slab.clear(); out.misc_f32.clear();
            out.mtp = JitPackedModel::MtpWeights{};
        }
    }
    if (cache_hit) {
        if (!open_ple_mmap_from_gguf(idx, out)) return false;
        out.loaded_from_cache = true;
        out.raw_model_bytes = idx.total_file_bytes;
        out.jit_compress_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[OROCHI GGUF CACHE] Instant load: %.2f GiB GPU (%d slabs) + %.2f GiB RAM in %.2fs!\n",
               (double)out.total_s4_bytes() / 1073741824.0, out.num_s4_slabs(),
               (double)out.cpu_slab.size() / 1073741824.0, out.jit_compress_sec);
        fflush(stdout);
        return true;
    }

    lora::LoraSet loras;
    if (!lora_raw_specs.empty()) {
        std::string lerr;
        if (!loras.load_all(lora_raw_specs, lerr)) {
            fprintf(stderr, "[OROCHI LORA ERR] %s\n", lerr.c_str());
            return false;
        }
        printf("[OROCHI LORA] Loaded %zu adapter(s) for FP32 JIT fusion: %s\n",
               loras.loaded_infos.size(), loras.summary_string().c_str());
        fflush(stdout);
    }

    const auto& C = out.cfg;
    int H = C.hidden_size, I = C.intermediate_size;
    int MI = C.moe_intermediate_size, SI = C.shared_expert_intermediate_size;
    int lin_kdim = C.lin_nk * C.lin_kd;
    int lin_vdim = C.lin_nv * C.lin_vd;
    int lin_c    = lin_kdim * 2 + lin_vdim;

    auto s4_bytes = [](int M, int K) -> uint64_t {
        return (((uint64_t)M * (K / 2) + 15ULL) & ~15ULL) + s4_scale_bytes(M, K);
    };
    auto mat_bytes = [&](bool use_s8, int M, int K) -> uint64_t {
        return use_s8 ? s8_mat_bytes(M, K) : s4_bytes(M, K);
    };

    const uint64_t MAX_SLAB = max_slab_bytes;
    uint64_t frag_slack = (vram_budget_bytes > MAX_SLAB) ? (512ULL * 1024 * 1024) : 0ULL;
    uint64_t eff_budget = (vram_budget_bytes > frag_slack) ? (vram_budget_bytes - frag_slack) : vram_budget_bytes;
    uint64_t gpu_avail = std::min<uint64_t>((uint64_t)MAX_S4_SLABS * MAX_SLAB, eff_budget); // [v1.2-platform]

    uint64_t full_attn_s4 = 0, lin_s4 = 0, extra_bb_s4 = 0;
    uint64_t sv_aq = 0, sv_ak = 0, sv_av = 0, sv_ao = 0, sv_qkv = 0, sv_zg = 0, sv_smot = 0, sv_sh = 0, sv_hc = 0, sv_ple = 0, sv_idx = 0;
    auto delta_s8 = [&](int M, int K) -> uint64_t { return s8_mat_bytes(M, K) - s4_bytes(M, K); };
    const int hc_w = C.hc_width();
    const bool has_out_hc = C.has_hc && idx.has_tensor("output_hc_norm.weight");
    for (int li = 0; li < C.num_hidden_layers; ++li) {
        if (C.is_nemotron_h) {
            if (C.is_mamba2_layer(li)) {
                lin_s4 += mat_bytes(s8_qkv, C.mamba_in_proj_dim(), H) + mat_bytes(s8_smot, H, C.mamba_d_inner);
                if (!s8_qkv)  sv_qkv  += delta_s8(C.mamba_in_proj_dim(), H);
                if (!s8_smot) sv_smot += delta_s8(H, C.mamba_d_inner);
            } else if (C.is_attn_only_layer(li)) {
                int lhd = C.layer_head_dim(li);
                int lnkv = C.layer_n_kv(li);
                int lqdim = C.num_attention_heads * lhd;
                int lkvdim = lnkv * lhd;
                full_attn_s4 += mat_bytes(s8_aq, lqdim, H) + mat_bytes(s8_ak, lkvdim, H)
                              + mat_bytes(s8_av, lkvdim, H) + mat_bytes(s8_ao, H, lqdim);
                if (!s8_aq) sv_aq += delta_s8(lqdim, H);
                if (!s8_ak) sv_ak += delta_s8(lkvdim, H);
                if (!s8_av) sv_av += delta_s8(lkvdim, H);
                if (!s8_ao) sv_ao += delta_s8(H, lqdim);
            }
            continue;
        }
        if (C.is_linear_layer(li)) {
            lin_s4 += mat_bytes(s8_qkv, lin_c, H) + mat_bytes(s8_zg, lin_vdim, H) + mat_bytes(s8_smot, H, lin_vdim);
            if (!s8_qkv)  sv_qkv  += delta_s8(lin_c, H);
            if (!s8_zg)   sv_zg   += delta_s8(lin_vdim, H);
            if (!s8_smot) sv_smot += delta_s8(H, lin_vdim);
        } else {
            int lhd = C.layer_head_dim(li);
            int lnkv = C.layer_n_kv(li);
            int lqdim = C.num_attention_heads * lhd;
            int lqout = C.has_q_gate ? (lqdim * 2) : lqdim;
            int lkvdim = lnkv * lhd;
            full_attn_s4 += mat_bytes(s8_aq, lqout, H) + mat_bytes(s8_ak, lkvdim, H)
                          + (C.layer_k_eq_v(li) ? 0ULL : mat_bytes(s8_av, lkvdim, H))
                          + mat_bytes(s8_ao, H, lqdim);
            if (!s8_aq) sv_aq += delta_s8(lqout, H);
            if (!s8_ak) sv_ak += delta_s8(lkvdim, H);
            if (!C.layer_k_eq_v(li) && !s8_av) sv_av += delta_s8(lkvdim, H);
            if (!s8_ao) sv_ao += delta_s8(H, lqdim);
            if (C.has_sparse_indexer) {
                extra_bb_s4 += mat_bytes(s8_idx, C.indexer_head_count * C.indexer_key_length, H)
                             + mat_bytes(s8_idx, C.indexer_key_length, H);
                if (!s8_idx) sv_idx += delta_s8(C.indexer_head_count * C.indexer_key_length, H) + delta_s8(C.indexer_key_length, H);
            }
        }
        if (C.has_hc) {
            extra_bb_s4 += 2ULL * (mat_bytes(s8_hc, hc_w, C.hc_low_rank) + mat_bytes(s8_hc, C.hc_low_rank + C.n_hc, hc_w));
            if (!s8_hc) sv_hc += 2ULL * (delta_s8(hc_w, C.hc_low_rank) + delta_s8(C.hc_low_rank + C.n_hc, hc_w));
        }
        if (C.is_ple_layer(li)) {
            extra_bb_s4 += mat_bytes(s8_ple, hc_w, H) + mat_bytes(s8_ple, H, H);
            if (!s8_ple) sv_ple += delta_s8(hc_w, H) + delta_s8(H, H);
        }
    }
    if (has_out_hc) {
        extra_bb_s4 += mat_bytes(s8_hc, C.hc_low_rank, hc_w) + mat_bytes(s8_hc, hc_w, C.hc_low_rank);
        if (!s8_hc) sv_hc += delta_s8(C.hc_low_rank, hc_w) + delta_s8(hc_w, C.hc_low_rank);
    }
    uint64_t one_mlp_s4 = s4_bytes(I, H) * 2 + s4_bytes(H, I);

    bool dense_hot_mode = false, dense_gate_in_cpu = false;
    int dense_k_hot = I;
    bool moe_has_shared = false, moe_has_shgate = false, moe_has_rbias = false;
    // [v1.2-mtp] MTP blk.40 sizing (backbone always FMT_S8, 256 experts in 4-bit S4)
    const bool s8_mtp = true;
    const bool mtp_has_idx = has_mtp_tensors && C.has_sparse_indexer &&
                             idx.has_tensor(mbp + "indexer.q_proj.weight") &&
                             idx.has_tensor(mbp + "indexer.k_proj.weight");
    const bool mtp_has_shared = has_mtp_tensors && (SI > 0) &&
                                idx.has_tensor(mbp + "ffn_gate_shexp.weight") &&
                                idx.has_tensor(mbp + "ffn_up_shexp.weight") &&
                                idx.has_tensor(mbp + "ffn_down_shexp.weight");
    const bool mtp_has_shgate = mtp_has_shared && idx.has_tensor(mbp + "ffn_gate_inp_shexp.weight");
    const bool mtp_has_rbias  = has_mtp_tensors && idx.has_tensor(mbp + "exp_probs_b.bias");
    int mtp_hot_target = 0;
    uint64_t mtp_bb_bytes = 0;
    if (has_mtp_tensors) {
        int mhd = C.layer_head_dim(mtp_li), mnkv = C.layer_n_kv(mtp_li);
        int mqd = C.num_attention_heads * mhd;
        int mqo = C.has_q_gate ? (mqd * 2) : mqd;
        int mkvd = mnkv * mhd;
        mtp_bb_bytes = mat_bytes(s8_mtp, H, 2 * H)                              // eh_proj
                     + mat_bytes(s8_mtp, C.hc_low_rank, hc_w)                   // hc_head_down
                     + mat_bytes(s8_mtp, hc_w, C.hc_low_rank)                   // hc_head_up
                     + 2ULL * (mat_bytes(s8_mtp, hc_w, C.hc_low_rank) + mat_bytes(s8_mtp, C.hc_low_rank + C.n_hc, hc_w))
                     + mat_bytes(s8_mtp, mqo, H) + mat_bytes(s8_mtp, mkvd, H) * 2ULL + mat_bytes(s8_mtp, H, mqd);
        if (mtp_has_idx)
            mtp_bb_bytes += mat_bytes(s8_mtp, C.indexer_head_count * C.indexer_key_length, H)
                          + mat_bytes(s8_mtp, C.indexer_key_length, H);
        if (mtp_has_shared)
            mtp_bb_bytes += mat_bytes(s8_mtp, SI, H) * 2ULL + mat_bytes(s8_mtp, H, SI);
    }

    if (C.is_moe) {
        int fm = std::min(C.num_hidden_layers - 1, std::max(0, C.first_k_dense_replace));
        if (C.is_nemotron_h) {
            for (int li = 0; li < C.num_hidden_layers; ++li) if (C.is_moe_only_layer(li)) { fm = li; break; }
        }
        std::string fmp = "blk." + std::to_string(fm) + ".";
        moe_has_shared = (SI > 0) && (C.moe_non_gated ? idx.has_tensor(fmp + "ffn_up_shexp.weight") : idx.has_tensor(fmp + "ffn_gate_shexp.weight"));
        moe_has_shgate = moe_has_shared && idx.has_tensor(fmp + "ffn_gate_inp_shexp.weight");
        moe_has_rbias  = idx.has_tensor(fmp + "exp_probs_b.bias");

        uint64_t g_qb = ((uint64_t)MI * (H / 2) + 15ULL) & ~15ULL;
        uint64_t g_sb = s4_scale_bytes(MI, H);
        uint64_t d_qb = ((uint64_t)H * (MI / 2) + 15ULL) & ~15ULL;
        uint64_t d_sb = s4_scale_bytes(H, MI);
        if (C.moe_non_gated) {
            // Non-gated ReLU^2 MoE: ONLY up + down (33% smaller VRAM & bandwidth!)
            out.exp_off_gq = 0;
            out.exp_off_gs = 0;
            out.exp_off_uq = 0;
            out.exp_off_us = g_qb;
            out.exp_off_dq = g_qb + g_sb;
            out.exp_off_ds = out.exp_off_dq + d_qb;
            out.exp_one_bytes = out.exp_off_ds + d_sb;
        } else {
            out.exp_off_gq = 0;
            out.exp_off_gs = g_qb;
            out.exp_off_uq = g_qb + g_sb;
            out.exp_off_us = out.exp_off_uq + g_qb;
            out.exp_off_dq = out.exp_off_us + g_sb;
            out.exp_off_ds = out.exp_off_dq + d_qb;
            out.exp_one_bytes = out.exp_off_ds + d_sb;
        }

        int n_dense_l = C.is_nemotron_h ? 0 : std::min(C.num_hidden_layers, std::max(0, C.first_k_dense_replace));
        int n_moe_l   = C.is_nemotron_h ? std::max(1, C.n_moe_only_layers) : std::max(1, C.num_hidden_layers - n_dense_l);
        uint64_t sh_bytes = moe_has_shared
            ? (mat_bytes(s8_sh, SI, H) * (C.moe_non_gated ? 1ULL : 2ULL) + mat_bytes(s8_sh, H, SI))
            : 0ULL;
        if (moe_has_shared && !s8_sh) sv_sh = (uint64_t)n_moe_l * (delta_s8(SI, H) * (C.moe_non_gated ? 1ULL : 2ULL) + delta_s8(H, SI));
        if (out.cfg.has_hc || out.cfg.is_nemotron_h) {
            uint64_t sv_tot = sv_aq + sv_ak + sv_av + sv_ao + sv_qkv + sv_zg + sv_smot + sv_sh + sv_hc + sv_ple + sv_idx;
            printf("[OROCHI S8 POLICY] mode=%s mask=0x%03x suffix='%s' | saved=%.1f MiB (qkv=%.1f zg=%.1f aq=%.1f ao=%.1f ak=%.1f av=%.1f smot=%.1f sh=%.1f hc=%.1f ple=%.1f idx=%.1f)\n",
                   s8_mode_name, (unsigned)s8_mask, s8_cache_sfx.c_str(), (double)sv_tot / 1048576.0,
                   (double)sv_qkv/1048576.0, (double)sv_zg/1048576.0, (double)sv_aq/1048576.0, (double)sv_ao/1048576.0,
                   (double)sv_ak/1048576.0, (double)sv_av/1048576.0, (double)sv_smot/1048576.0, (double)sv_sh/1048576.0,
                   (double)sv_hc/1048576.0, (double)sv_ple/1048576.0, (double)sv_idx/1048576.0);
            fflush(stdout);
        }
        uint64_t bb_bytes = full_attn_s4 + lin_s4 + extra_bb_s4 + mtp_bb_bytes + (uint64_t)n_dense_l * one_mlp_s4 + (uint64_t)n_moe_l * sh_bytes;
        uint64_t rem = (gpu_avail > bb_bytes + 160ULL * 1024 * 1024) ? (gpu_avail - bb_bytes - 160ULL * 1024 * 1024) : 0ULL;
        if (has_mtp_tensors) {
            uint64_t mtp_all_exp = (uint64_t)C.num_experts * out.exp_one_bytes;
            uint64_t trunk_floor = (uint64_t)n_moe_l * 32ULL * out.exp_one_bytes;
            if (rem >= mtp_all_exp + trunk_floor) {
                mtp_hot_target = C.num_experts;
                rem -= mtp_all_exp;
            } else {
                uint64_t mtp_share = rem / 4ULL;
                mtp_hot_target = std::min(C.num_experts, (int)(mtp_share / std::max<uint64_t>(1ULL, out.exp_one_bytes)));
                rem -= (uint64_t)mtp_hot_target * out.exp_one_bytes;
            }
        }
        uint64_t per_l = rem / (uint64_t)n_moe_l;
        out.gpu_hot_per_layer = std::min(C.num_experts, (int)(per_l / std::max<uint64_t>(1ULL, out.exp_one_bytes)));
    }
    int n_gpu_dense_mlps = 0;
    if (!C.is_moe) {
        uint64_t bb_bytes = full_attn_s4 + lin_s4;
        uint64_t all_gate_s4 = (uint64_t)C.num_hidden_layers * s4_bytes(I, H);
        uint64_t rem_all = (gpu_avail > bb_bytes + 64ULL * 1024 * 1024) ? (gpu_avail - bb_bytes - 64ULL * 1024 * 1024) : 0ULL;
        n_gpu_dense_mlps = std::min(C.num_hidden_layers, (int)(rem_all / std::max<uint64_t>(1ULL, one_mlp_s4)));
        if (n_gpu_dense_mlps < C.num_hidden_layers) {
            dense_hot_mode = true;
            if (gpu_avail > bb_bytes + all_gate_s4 + 220ULL * 1024 * 1024) {
                uint64_t rem_hot = gpu_avail - bb_bytes - all_gate_s4 - 180ULL * 1024 * 1024;
                uint64_t row_bytes = (uint64_t)(H / 2) + (uint64_t)s4_row_s16_stride(H) * 2ULL;
                uint64_t per_layer_hot_bytes = rem_hot / (uint64_t)C.num_hidden_layers;
                int kh = (int)(per_layer_hot_bytes / (2ULL * row_bytes));
                dense_k_hot = std::min(I - 32, std::max(256, kh & ~31));
            } else {
                dense_gate_in_cpu = true;
                dense_k_hot = 256;
            }
            n_gpu_dense_mlps = C.num_hidden_layers;
        }
    }
    out.gpu_mlp_layers = C.is_moe ? C.num_hidden_layers : n_gpu_dense_mlps;

    // [v1.2-platform] Dynamic multi-slab allocator (1..MAX_S4_SLABS)
    std::vector<uint64_t> cur_slabs;
    uint64_t curs8 = 0, curc = 0;
    bool slab_overflow = false;
    auto alloc_slab_slot = [&](uint64_t tot, int& out_sid, uint64_t& out_off) -> bool {
        for (size_t s = 0; s < cur_slabs.size(); ++s) {
            if (cur_slabs[s] + tot <= MAX_SLAB) {
                out_sid = (int)s; out_off = cur_slabs[s]; cur_slabs[s] += tot;
                return true;
            }
        }
        if ((int)cur_slabs.size() < MAX_S4_SLABS && tot <= MAX_SLAB) {
            out_sid = (int)cur_slabs.size();
            out_off = 0;
            cur_slabs.push_back(tot);
            return true;
        }
        return false;
    };
    auto alloc_gpu = [&](int M, int K) -> S4Matrix {
        S4Matrix m{}; m.M = M; m.K = K; m.fmt = FMT_S4;
        uint64_t qb = ((uint64_t)M * (K / 2) + 15ULL) & ~15ULL;
        uint64_t sb = s4_scale_bytes(M, K);
        uint64_t tot = qb + sb;
        int sid = 0; uint64_t off = 0;
        if (!alloc_slab_slot(tot, sid, off)) {
            fprintf(stderr, "[OROCHI GGUF ERR] GPU slab pool exhausted (%zu/%d slabs, need %llu B, MAX_SLAB=%llu B)\n",
                    cur_slabs.size(), MAX_S4_SLABS, (unsigned long long)tot, (unsigned long long)MAX_SLAB);
            slab_overflow = true;
            sid = cur_slabs.empty() ? 0 : (int)cur_slabs.size() - 1;
            if (cur_slabs.empty()) cur_slabs.push_back(tot);
            else { off = cur_slabs[sid]; cur_slabs[sid] += tot; }
        }
        m.slab_id = sid; m.off_q = off; m.off_s = off + qb;
        return m;
    };
    auto alloc_s8 = [&](int M, int K) -> S4Matrix {
        if ((K & 31) != 0) {
            fprintf(stderr, "[OROCHI GGUF ERR] FMT_S8 requires K%%32==0 (got M=%d, K=%d)\n", M, K);
            slab_overflow = true;
        }
        S4Matrix m{}; m.M = M; m.K = K; m.fmt = FMT_S8; m.slab_id = S8_SLAB_ID; // [v1.2-platform]
        uint64_t qb = s8_q_bytes(M, K);
        uint64_t sb = s8_scale_bytes(M, K);
        uint64_t tot = qb + sb;
        if (curs8 + tot > MAX_SLAB) {
            fprintf(stderr, "[OROCHI GGUF ERR] S8 slab overflow: need %llu B (MAX_SLAB=%llu B, curs8=%llu B)\n",
                    (unsigned long long)tot, (unsigned long long)MAX_SLAB, (unsigned long long)curs8);
            slab_overflow = true;
        }
        m.off_q = curs8; m.off_s = curs8 + qb; curs8 += tot;
        return m;
    };
    auto alloc_mat = [&](bool use_s8, int M, int K) -> S4Matrix {
        return use_s8 ? alloc_s8(M, K) : alloc_gpu(M, K);
    };
    auto alloc_cpu = [&](int M, int K) -> S4Matrix {
        S4Matrix m{}; m.M = M; m.K = K; m.fmt = FMT_S4;
        uint64_t qb = ((uint64_t)M * (K / 2) + 15ULL) & ~15ULL;
        uint64_t sb = s4_scale_bytes(M, K);
        m.slab_id = -1; m.off_q = curc; m.off_s = curc + qb; curc += qb + sb;
        return m;
    };
    auto alloc_misc = [&](int nf) -> uint32_t {
        uint32_t off = (uint32_t)out.misc_f32.size();
        out.misc_f32.resize(out.misc_f32.size() + nf, 0.0f);
        return off;
    };

    out.layers.resize(C.num_hidden_layers);
    struct RemapTarget {
        S4Matrix* m = nullptr;
        int n_heads = 0, D = 0, dst_head_stride = 0, dst_head_off = 0, rope_unperm_rd = 0;
    };
    struct SliceTarget {
        S4Matrix* m = nullptr;
        int64_t src_row_base = 0;
    };
    struct MiscSliceTarget {
        uint32_t dst_off = 0;
        int64_t src_row_base = 0;
        int64_t rows = 0;
        int64_t K = 0;
    };
    std::unordered_map<std::string, S4Matrix*>                   mat_targets;
    std::unordered_map<std::string, std::vector<SliceTarget>>    mat_slice_targets;
    std::unordered_map<std::string, RemapTarget>                 remap_targets;
    std::unordered_map<std::string, uint32_t>                    misc_targets;
    std::unordered_map<std::string, std::vector<MiscSliceTarget>> misc_slice_targets;
    std::unordered_map<std::string, int>          misc_rope_unperm;
    std::unordered_set<std::string>               ssm_a_names;
    std::unordered_map<std::string, int> exp_gate_l, exp_up_l, exp_down_l, layer_scalar_l;
    std::string arch_s = idx.get_s("general.architecture", "");
    bool gguf_rope_norm = (arch_s == "llama" || arch_s == "muse-glimmer" || arch_s == "deepseek2" || arch_s == "cohere2");

    // Dense Split-Neuron staging (for 8 GB GPU dense GGUFs like Qwen3.8-27B / Gemma-4-31B!)
    std::vector<uint8_t> tmp_dense_slab;
    std::vector<S4Matrix> cpu_dgate, cpu_dup, cpu_ddownT;
    std::unordered_map<std::string, int> dense_hot_gate_l, dense_hot_up_l, dense_hot_down_l;
    std::vector<std::vector<float>> gn_sal, un_sal, dn_sal;
    uint64_t cur_tmp = 0;
    auto alloc_tmp = [&](int M, int K) -> S4Matrix {
        S4Matrix m{}; m.M = M; m.K = K; m.fmt = FMT_S4;
        uint64_t qb = ((uint64_t)M * (K / 2) + 15ULL) & ~15ULL;
        uint64_t sb = s4_scale_bytes(M, K);
        m.slab_id = -2; m.off_q = cur_tmp; m.off_s = cur_tmp + qb; cur_tmp += qb + sb;
        return m;
    };
    if (dense_hot_mode) {
        cpu_dgate.resize(C.num_hidden_layers);
        cpu_dup.resize(C.num_hidden_layers);
        cpu_ddownT.resize(C.num_hidden_layers);
        gn_sal.assign(C.num_hidden_layers, std::vector<float>(I, 1.0f));
        un_sal.assign(C.num_hidden_layers, std::vector<float>(I, 1.0f));
        dn_sal.assign(C.num_hidden_layers, std::vector<float>(I, 1.0f));
    }

    int l_cnt = 0, f_cnt = 0;
    for (int li = 0; li < C.num_hidden_layers; ++li) {
        auto& L = out.layers[li];
        L.is_lin = C.is_linear_layer(li);
        L.is_sliding = C.is_sliding_layer(li);
        L.layer_scalar = 1.0f;
        std::string bp = "blk." + std::to_string(li) + ".";
        if (C.is_nemotron_h) {
            L.in_ln_off = alloc_misc(H);
            misc_targets[bp + "attn_norm.weight"] = L.in_ln_off;
            if (C.is_mamba2_layer(li)) {
                const int m2_in   = C.mamba_in_proj_dim();
                const int m2_conv = C.mamba_conv_dim();
                L.lin_idx = l_cnt++;
                L.is_dense_layer = true;
                L.gpu_hot_experts = 0;
                L.wqkv = alloc_mat(s8_qkv, m2_in, H);            mat_targets[bp + "ssm_in.weight"]  = &L.wqkv;
                L.wout = alloc_mat(s8_smot, H, C.mamba_d_inner); mat_targets[bp + "ssm_out.weight"] = &L.wout;
                L.conv1d_off   = alloc_misc(m2_conv * C.mamba_d_conv); misc_targets[bp + "ssm_conv1d.weight"] = L.conv1d_off;
                L.in_a_off     = alloc_misc(m2_conv);                  misc_targets[bp + "ssm_conv1d.bias"]   = L.in_a_off;
                L.dt_bias_off  = alloc_misc(C.mamba_n_head);           misc_targets[bp + "ssm_dt.bias"]       = L.dt_bias_off;
                L.alog_off     = alloc_misc(C.mamba_n_head);           misc_targets[bp + "ssm_a"]             = L.alog_off; // raw negative (NOT in ssm_a_names!)
                L.in_b_off     = alloc_misc(C.mamba_n_head);           misc_targets[bp + "ssm_d"]             = L.in_b_off;
                L.lin_norm_off = alloc_misc(C.mamba_d_inner);          misc_targets[bp + "ssm_norm.weight"]   = L.lin_norm_off;
            } else if (C.is_attn_only_layer(li)) {
                int lhd    = C.layer_head_dim(li);
                int lnkv   = C.layer_n_kv(li);
                int lqdim  = C.num_attention_heads * lhd;
                int lkvdim = lnkv * lhd;
                L.full_idx = f_cnt++;
                L.head_dim = lhd; L.n_kv = lnkv; L.k_eq_v = false;
                L.is_dense_layer = true;
                L.gpu_hot_experts = 0;
                L.wq = alloc_mat(s8_aq, lqdim, H);  mat_targets[bp + "attn_q.weight"]      = &L.wq;
                L.wk = alloc_mat(s8_ak, lkvdim, H); mat_targets[bp + "attn_k.weight"]      = &L.wk;
                L.wv = alloc_mat(s8_av, lkvdim, H); mat_targets[bp + "attn_v.weight"]      = &L.wv;
                L.wo = alloc_mat(s8_ao, H, lqdim);  mat_targets[bp + "attn_output.weight"] = &L.wo;
            } else {
                // Single-sublayer Non-Gated ReLU^2 MoE block ('E')
                L.is_dense_layer = false;
                L.router_off = alloc_misc(C.num_experts * H);
                misc_targets[bp + "ffn_gate_inp.weight"] = L.router_off;
                if (moe_has_rbias && idx.has_tensor(bp + "exp_probs_b.bias")) {
                    L.has_router_bias = true;
                    L.router_bias_off = alloc_misc(C.num_experts);
                    misc_targets[bp + "exp_probs_b.bias"] = L.router_bias_off;
                }
                if (moe_has_shared && idx.has_tensor(bp + "ffn_up_shexp.weight")) {
                    L.has_shared_expert = true;
                    L.has_shared_gate = false;
                    L.wup   = alloc_mat(s8_sh, SI, H); mat_targets[bp + "ffn_up_shexp.weight"]   = &L.wup;
                    L.wdown = alloc_mat(s8_sh, H, SI); mat_targets[bp + "ffn_down_shexp.weight"] = &L.wdown;
                }
                exp_up_l[bp + "ffn_up_exps.weight"]     = li;
                exp_down_l[bp + "ffn_down_exps.weight"] = li;
            }
            continue;
        }
        if (idx.has_tensor(bp + "layer_output_scale.weight"))
            layer_scalar_l[bp + "layer_output_scale.weight"] = li;

        L.in_ln_off = alloc_misc(H);
        misc_targets[bp + "attn_norm.weight"] = L.in_ln_off;
        L.post_ln_off = alloc_misc(H);
        if (idx.has_tensor(bp + "post_attention_norm.weight"))
            misc_targets[bp + "post_attention_norm.weight"] = L.post_ln_off;
        else
            misc_targets[bp + "ffn_norm.weight"] = L.post_ln_off;
        if (C.has_post_norms) {
            L.has_post_norms = true;
            L.pre_ff_ln_off  = alloc_misc(H); misc_targets[bp + "ffn_norm.weight"]      = L.pre_ff_ln_off;
            L.post_ff_ln_off = alloc_misc(H); misc_targets[bp + "post_ffw_norm.weight"] = L.post_ff_ln_off;
        }

        if (C.has_hc) {
            L.hc_attn_norm_off    = alloc_misc(hc_w); misc_targets[bp + "hc_attn_norm.weight"] = L.hc_attn_norm_off;
            L.hc_ffn_norm_off     = alloc_misc(hc_w); misc_targets[bp + "hc_ffn_norm.weight"]  = L.hc_ffn_norm_off;
            L.hc_attn_up          = alloc_mat(s8_hc, hc_w, C.hc_low_rank);
            L.hc_attn_down_inject = alloc_mat(s8_hc, C.hc_low_rank + C.n_hc, hc_w);
            L.hc_ffn_up           = alloc_mat(s8_hc, hc_w, C.hc_low_rank);
            L.hc_ffn_down_inject  = alloc_mat(s8_hc, C.hc_low_rank + C.n_hc, hc_w);
            mat_targets[bp + "hc_attn_up.weight"]          = &L.hc_attn_up;
            mat_targets[bp + "hc_attn_down_inject.weight"] = &L.hc_attn_down_inject;
            mat_targets[bp + "hc_ffn_up.weight"]           = &L.hc_ffn_up;
            mat_targets[bp + "hc_ffn_down_inject.weight"]  = &L.hc_ffn_down_inject;
        }
        if (C.is_ple_layer(li)) {
            L.has_ple            = true;
            L.ple_conv1d_off     = alloc_misc(hc_w * C.ple_conv_kernel); misc_targets[bp + "ple_conv1d.weight"]     = L.ple_conv1d_off;
            L.ple_norm_conv_off  = alloc_misc(hc_w);                     misc_targets[bp + "ple_norm_conv.weight"]  = L.ple_norm_conv_off;
            L.ple_norm_key_off   = alloc_misc(hc_w);                     misc_targets[bp + "ple_norm_key.weight"]   = L.ple_norm_key_off;
            L.ple_norm_query_off = alloc_misc(hc_w);                     misc_targets[bp + "ple_norm_query.weight"] = L.ple_norm_query_off;
            L.ple_key            = alloc_mat(s8_ple, hc_w, H);           mat_targets[bp + "ple_key.weight"]         = &L.ple_key;
            L.ple_value          = alloc_mat(s8_ple, H, H);              mat_targets[bp + "ple_value.weight"]       = &L.ple_value;
        }

        if (L.is_lin) {
            L.lin_idx = l_cnt++;
            if (!idx.has_tensor(bp + "attn_qkv.weight") && idx.has_tensor(bp + "attn_qkv_gate.weight")) {
                L.wqkv = alloc_mat(s8_qkv, lin_c, H);
                L.wz   = alloc_mat(s8_zg, lin_vdim, H);
                mat_slice_targets[bp + "attn_qkv_gate.weight"] = {
                    SliceTarget{&L.wqkv, 0},
                    SliceTarget{&L.wz,   (int64_t)lin_c}
                };
            } else {
                L.wqkv = alloc_mat(s8_qkv, lin_c, H);    mat_targets[bp + "attn_qkv.weight"]  = &L.wqkv;
                L.wz   = alloc_mat(s8_zg, lin_vdim, H);  mat_targets[bp + "attn_gate.weight"] = &L.wz;
            }
            L.wout = alloc_mat(s8_smot, H, lin_vdim); mat_targets[bp + "ssm_out.weight"]   = &L.wout;
            L.conv1d_off   = alloc_misc(lin_c * C.lin_conv); misc_targets[bp + "ssm_conv1d.weight"] = L.conv1d_off;
            L.alog_off     = alloc_misc(C.lin_nv);           misc_targets[bp + "ssm_a"]             = L.alog_off;
            ssm_a_names.insert(bp + "ssm_a");
            L.dt_bias_off  = alloc_misc(C.lin_nv);           misc_targets[bp + "ssm_dt.bias"]       = L.dt_bias_off;
            L.lin_norm_off = alloc_misc(C.lin_vd);           misc_targets[bp + "ssm_norm.weight"]   = L.lin_norm_off;
            L.in_a_off     = alloc_misc(C.lin_nv * H);
            L.in_b_off     = alloc_misc(C.lin_nv * H);
            if (!idx.has_tensor(bp + "ssm_beta.weight") && !idx.has_tensor(bp + "ssm_alpha.weight") &&
                idx.has_tensor(bp + "ssm_beta_alpha.weight")) {
                // qwen4exp fused ssm_beta_alpha.weight: rows [0..nv-1]=beta, [nv..2*nv-1]=alpha
                misc_slice_targets[bp + "ssm_beta_alpha.weight"] = {
                    MiscSliceTarget{L.in_b_off, 0,                 (int64_t)C.lin_nv, (int64_t)H},
                    MiscSliceTarget{L.in_a_off, (int64_t)C.lin_nv, (int64_t)C.lin_nv, (int64_t)H}
                };
            } else {
                misc_targets[bp + "ssm_alpha.weight"] = L.in_a_off;
                misc_targets[bp + "ssm_beta.weight"]  = L.in_b_off;
            }
        } else {
            L.full_idx = f_cnt++;
            int lhd    = C.layer_head_dim(li);
            int lnkv   = C.layer_n_kv(li);
            int lqdim  = C.num_attention_heads * lhd;
            int lqout  = C.has_q_gate ? (lqdim * 2) : lqdim;
            int lkvdim = lnkv * lhd;
            int lrd    = gguf_rope_norm ? C.layer_rot_dim(li) : 0;
            bool split_q_gate = C.has_q_gate && idx.has_tensor(bp + "attn_gate.weight");
            bool lkev = !idx.has_tensor(bp + "attn_v.weight");
            L.head_dim = lhd; L.n_kv = lnkv; L.k_eq_v = lkev;
            L.wq = alloc_mat(s8_aq, lqout, H);
            L.wk = alloc_mat(s8_ak, lkvdim, H);
            if (!lkev) { L.wv = alloc_mat(s8_av, lkvdim, H); mat_targets[bp + "attn_v.weight"] = &L.wv; }
            L.wo = alloc_mat(s8_ao, H, lqdim);  mat_targets[bp + "attn_output.weight"] = &L.wo;
            if (split_q_gate) {
                remap_targets[bp + "attn_q.weight"]    = RemapTarget{&L.wq, C.num_attention_heads, lhd, lhd * 2, 0,   lrd};
                remap_targets[bp + "attn_gate.weight"] = RemapTarget{&L.wq, C.num_attention_heads, lhd, lhd * 2, lhd, 0};
            } else if (lrd > 0) {
                remap_targets[bp + "attn_q.weight"]    = RemapTarget{&L.wq, C.num_attention_heads, lhd, lhd, 0, lrd};
            } else {
                mat_targets[bp + "attn_q.weight"]      = &L.wq;
            }
            if (lrd > 0) {
                remap_targets[bp + "attn_k.weight"]    = RemapTarget{&L.wk, lnkv, lhd, lhd, 0, lrd};
            } else {
                mat_targets[bp + "attn_k.weight"]      = &L.wk;
            }
            if (C.has_qk_norm) {
                L.has_qk_norm = true;
                L.q_norm_off = alloc_misc(lhd); misc_targets[bp + "attn_q_norm.weight"] = L.q_norm_off;
                L.k_norm_off = alloc_misc(lhd); misc_targets[bp + "attn_k_norm.weight"] = L.k_norm_off;
                if (lrd > 0) {
                    misc_rope_unperm[bp + "attn_q_norm.weight"] = lrd;
                    misc_rope_unperm[bp + "attn_k_norm.weight"] = lrd;
                }
            }
            if (C.has_qkv_bias) {
                L.has_qkv_bias = true;
                L.q_bias_off = alloc_misc(lqdim);  misc_targets[bp + "attn_q.bias"] = L.q_bias_off;
                L.k_bias_off = alloc_misc(lkvdim); misc_targets[bp + "attn_k.bias"] = L.k_bias_off;
                L.v_bias_off = alloc_misc(lkvdim); misc_targets[bp + "attn_v.bias"] = L.v_bias_off;
            }
            if (C.has_sparse_indexer) {
                L.has_indexer    = true;
                L.idx_q          = alloc_mat(s8_idx, C.indexer_head_count * C.indexer_key_length, H);
                L.idx_k          = alloc_mat(s8_idx, C.indexer_key_length, H);
                L.idx_q_norm_off = alloc_misc(C.indexer_key_length);
                L.idx_k_norm_off = alloc_misc(C.indexer_key_length);
                mat_targets[bp + "indexer.q_proj.weight"]  = &L.idx_q;
                mat_targets[bp + "indexer.k_proj.weight"]  = &L.idx_k;
                misc_targets[bp + "indexer.q_norm.weight"] = L.idx_q_norm_off;
                misc_targets[bp + "indexer.k_norm.weight"] = L.idx_k_norm_off;
            }
        }

        if (C.is_moe && !C.is_moe_layer(li)) {
            L.is_dense_layer = true;
            L.mlp_on_gpu = true;
            L.gpu_hot_experts = I;
            L.gpu_exp_slab = 0;
            L.wgate = alloc_gpu(I, H); mat_targets[bp + "ffn_gate.weight"] = &L.wgate;
            L.wup   = alloc_gpu(I, H); mat_targets[bp + "ffn_up.weight"]   = &L.wup;
            L.wdown = alloc_gpu(H, I); mat_targets[bp + "ffn_down.weight"] = &L.wdown;
        } else if (C.is_moe) {
            L.router_off = alloc_misc(C.num_experts * H);
            misc_targets[bp + "ffn_gate_inp.weight"] = L.router_off;
            if (moe_has_rbias) {
                L.has_router_bias = true;
                L.router_bias_off = alloc_misc(C.num_experts);
                misc_targets[bp + "exp_probs_b.bias"] = L.router_bias_off;
            }
            if (moe_has_shared) {
                L.has_shared_expert = true;
                L.wgate = alloc_mat(s8_sh, SI, H); mat_targets[bp + "ffn_gate_shexp.weight"] = &L.wgate;
                L.wup   = alloc_mat(s8_sh, SI, H); mat_targets[bp + "ffn_up_shexp.weight"]   = &L.wup;
                L.wdown = alloc_mat(s8_sh, H, SI); mat_targets[bp + "ffn_down_shexp.weight"] = &L.wdown;
            }
            if (moe_has_shgate) {
                L.has_shared_gate = true;
                L.sh_gate_off = alloc_misc(H);
                misc_targets[bp + "ffn_gate_inp_shexp.weight"] = L.sh_gate_off;
            }
            exp_gate_l[bp + "ffn_gate_exps.weight"] = li;
            exp_up_l[bp + "ffn_up_exps.weight"]     = li;
            exp_down_l[bp + "ffn_down_exps.weight"] = li;
        } else if (dense_hot_mode) {
            L.mlp_on_gpu = true;
            L.gpu_hot_experts = dense_k_hot;
            L.gpu_exp_slab = 2;
            cpu_dgate[li]  = alloc_tmp(I, H);
            cpu_dup[li]    = alloc_tmp(I, H);
            cpu_ddownT[li] = alloc_tmp(I, H);
            L.wgate = dense_gate_in_cpu ? alloc_cpu(I, H) : alloc_gpu(I, H);
            L.wup   = dense_gate_in_cpu ? alloc_cpu(dense_k_hot, H) : alloc_gpu(dense_k_hot, H);
            L.wdown = dense_gate_in_cpu ? alloc_cpu(dense_k_hot, H) : alloc_gpu(dense_k_hot, H);
            int k_cold = I - dense_k_hot;
            L.cpu_cold_up    = alloc_cpu(k_cold, H);
            L.cpu_cold_downT = alloc_cpu(k_cold, H);
            dense_hot_gate_l[bp + "ffn_gate.weight"] = li;
            dense_hot_up_l[bp + "ffn_up.weight"]     = li;
            dense_hot_down_l[bp + "ffn_down.weight"] = li;
        } else {
            L.mlp_on_gpu = (li < n_gpu_dense_mlps);
            L.gpu_hot_experts = I;
            L.gpu_exp_slab = 0;
            if (L.mlp_on_gpu) {
                L.wgate = alloc_gpu(I, H); mat_targets[bp + "ffn_gate.weight"] = &L.wgate;
                L.wup   = alloc_gpu(I, H); mat_targets[bp + "ffn_up.weight"]   = &L.wup;
                L.wdown = alloc_gpu(H, I); mat_targets[bp + "ffn_down.weight"] = &L.wdown;
            } else {
                L.wgate = alloc_cpu(I, H); mat_targets[bp + "ffn_gate.weight"] = &L.wgate;
                L.wup   = alloc_cpu(I, H); mat_targets[bp + "ffn_up.weight"]   = &L.wup;
                L.wdown = alloc_cpu(H, I); mat_targets[bp + "ffn_down.weight"] = &L.wdown;
            }
        }
    }

    if (has_out_hc) {
        out.has_output_hc      = true;
        out.output_hc_norm_off = alloc_misc(hc_w);
        out.output_hc_down     = alloc_mat(s8_hc, C.hc_low_rank, hc_w);
        out.output_hc_up       = alloc_mat(s8_hc, hc_w, C.hc_low_rank);
        misc_targets["output_hc_norm.weight"] = out.output_hc_norm_off;
        mat_targets["output_hc_down.weight"]  = &out.output_hc_down;
        mat_targets["output_hc_up.weight"]    = &out.output_hc_up;
    }

    // [v1.2-mtp] Wire blk.<L> NextN/MTP backbone (FMT_S8) + experts (4-bit S4, reserved first to avoid slab fragmentation!)
    out.mtp = JitPackedModel::MtpWeights{};
    if (has_mtp_tensors) {
        out.mtp.present = true;
        auto& ML = out.mtp.layer;
        ML.is_lin = false;
        ML.full_idx = f_cnt;
        ML.head_dim = C.layer_head_dim(mtp_li);
        ML.n_kv     = C.layer_n_kv(mtp_li);
        ML.k_eq_v   = false;
        ML.is_sliding = false;
        ML.layer_scalar = 1.0f;

        out.mtp.enorm_off        = alloc_misc(H);    misc_targets[mbp + "nextn.enorm.weight"]        = out.mtp.enorm_off;
        out.mtp.hnorm_off        = alloc_misc(hc_w); misc_targets[mbp + "nextn.hnorm.weight"]        = out.mtp.hnorm_off;
        out.mtp.hc_head_norm_off = alloc_misc(hc_w); misc_targets[mbp + "nextn.hc_head_norm.weight"] = out.mtp.hc_head_norm_off;
        out.mtp.eh_proj          = alloc_mat(s8_mtp, H, 2 * H);            mat_targets[mbp + "nextn.eh_proj.weight"]      = &out.mtp.eh_proj;
        out.mtp.hc_head_down     = alloc_mat(s8_mtp, C.hc_low_rank, hc_w); mat_targets[mbp + "nextn.hc_head_down.weight"] = &out.mtp.hc_head_down;
        out.mtp.hc_head_up       = alloc_mat(s8_mtp, hc_w, C.hc_low_rank); mat_targets[mbp + "nextn.hc_head_up.weight"]   = &out.mtp.hc_head_up;

        ML.hc_attn_norm_off    = alloc_misc(hc_w); misc_targets[mbp + "hc_attn_norm.weight"] = ML.hc_attn_norm_off;
        ML.hc_ffn_norm_off     = alloc_misc(hc_w); misc_targets[mbp + "hc_ffn_norm.weight"]  = ML.hc_ffn_norm_off;
        ML.hc_attn_up          = alloc_mat(s8_mtp, hc_w, C.hc_low_rank);           mat_targets[mbp + "hc_attn_up.weight"]          = &ML.hc_attn_up;
        ML.hc_attn_down_inject = alloc_mat(s8_mtp, C.hc_low_rank + C.n_hc, hc_w);  mat_targets[mbp + "hc_attn_down_inject.weight"] = &ML.hc_attn_down_inject;
        ML.hc_ffn_up           = alloc_mat(s8_mtp, hc_w, C.hc_low_rank);           mat_targets[mbp + "hc_ffn_up.weight"]           = &ML.hc_ffn_up;
        ML.hc_ffn_down_inject  = alloc_mat(s8_mtp, C.hc_low_rank + C.n_hc, hc_w);  mat_targets[mbp + "hc_ffn_down_inject.weight"]  = &ML.hc_ffn_down_inject;

        int lhd = ML.head_dim, lnkv = ML.n_kv;
        int lqdim = C.num_attention_heads * lhd;
        int lqout = C.has_q_gate ? (lqdim * 2) : lqdim;
        int lkvdim = lnkv * lhd;
        ML.wq = alloc_mat(s8_mtp, lqout, H);  mat_targets[mbp + "attn_q.weight"]      = &ML.wq;
        ML.wk = alloc_mat(s8_mtp, lkvdim, H); mat_targets[mbp + "attn_k.weight"]      = &ML.wk;
        ML.wv = alloc_mat(s8_mtp, lkvdim, H); mat_targets[mbp + "attn_v.weight"]      = &ML.wv;
        ML.wo = alloc_mat(s8_mtp, H, lqdim);  mat_targets[mbp + "attn_output.weight"] = &ML.wo;
        if (C.has_qk_norm && idx.has_tensor(mbp + "attn_q_norm.weight") && idx.has_tensor(mbp + "attn_k_norm.weight")) {
            ML.has_qk_norm = true;
            ML.q_norm_off = alloc_misc(lhd); misc_targets[mbp + "attn_q_norm.weight"] = ML.q_norm_off;
            ML.k_norm_off = alloc_misc(lhd); misc_targets[mbp + "attn_k_norm.weight"] = ML.k_norm_off;
        }
        if (mtp_has_idx) {
            ML.has_indexer    = true;
            ML.idx_q          = alloc_mat(s8_mtp, C.indexer_head_count * C.indexer_key_length, H);
            ML.idx_k          = alloc_mat(s8_mtp, C.indexer_key_length, H);
            ML.idx_q_norm_off = alloc_misc(C.indexer_key_length);
            ML.idx_k_norm_off = alloc_misc(C.indexer_key_length);
            mat_targets[mbp + "indexer.q_proj.weight"]  = &ML.idx_q;
            mat_targets[mbp + "indexer.k_proj.weight"]  = &ML.idx_k;
            misc_targets[mbp + "indexer.q_norm.weight"] = ML.idx_q_norm_off;
            misc_targets[mbp + "indexer.k_norm.weight"] = ML.idx_k_norm_off;
        }
        ML.router_off = alloc_misc(C.num_experts * H);
        misc_targets[mbp + "ffn_gate_inp.weight"] = ML.router_off;
        if (mtp_has_rbias) {
            ML.has_router_bias = true;
            ML.router_bias_off = alloc_misc(C.num_experts);
            misc_targets[mbp + "exp_probs_b.bias"] = ML.router_bias_off;
        }
        if (mtp_has_shared) {
            ML.has_shared_expert = true;
            ML.wgate = alloc_mat(s8_mtp, SI, H); mat_targets[mbp + "ffn_gate_shexp.weight"] = &ML.wgate;
            ML.wup   = alloc_mat(s8_mtp, SI, H); mat_targets[mbp + "ffn_up_shexp.weight"]   = &ML.wup;
            ML.wdown = alloc_mat(s8_mtp, H, SI); mat_targets[mbp + "ffn_down_shexp.weight"] = &ML.wdown;
        }
        if (mtp_has_shgate) {
            ML.has_shared_gate = true;
            ML.sh_gate_off = alloc_misc(H);
            misc_targets[mbp + "ffn_gate_inp_shexp.weight"] = ML.sh_gate_off;
        }
        exp_gate_l[mbp + "ffn_gate_exps.weight"] = mtp_li;
        exp_up_l[mbp + "ffn_up_exps.weight"]     = mtp_li;
        exp_down_l[mbp + "ffn_down_exps.weight"] = mtp_li;

        int hot = mtp_hot_target;
        uint64_t hot_bytes = (uint64_t)hot * out.exp_one_bytes;
        if (hot > 0) {
            int esid = 0; uint64_t eoff = 0;
            if (alloc_slab_slot(hot_bytes, esid, eoff)) {
                ML.gpu_exp_slab = esid; ML.gpu_exp_off = eoff;
            } else hot = 0;
        }
        ML.gpu_hot_experts = hot;
        int cold = C.num_experts - hot;
        ML.cpu_exp_off = curc;
        curc += (uint64_t)cold * out.exp_one_bytes;
    }

    int nh_full_layers = 0, nh_part_layers = 0, nh_part_hot = 0, nh_cpu_layers = 0;
    if (C.is_moe) {
        if (C.is_nemotron_h) {
            // Layer-packed 128/128 full-GPU allocation: fills early MoE layers 100% GPU-resident
            // (0 CPU misses, 0 mid-layer submit_and_wait() stalls!) and isolates any cold tail to the last 1-2 layers.
            uint64_t s4_bb_used = 0;
            for (uint64_t sb : cur_slabs) s4_bb_used += sb;
            const uint64_t nh_reserve = (vram_budget_bytes >= (10ULL << 30)) ? (416ULL << 20) : (256ULL << 20);
            uint64_t nh_cap = (vram_budget_bytes > nh_reserve) ? (vram_budget_bytes - nh_reserve) : (vram_budget_bytes / 2ULL);
            uint64_t rem_b  = (nh_cap > curs8 + s4_bb_used) ? (nh_cap - curs8 - s4_bb_used) : 0ULL;
            int total_hot = 0, moe_cnt = 0;
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                auto& L = out.layers[li];
                if (L.is_dense_layer) continue;
                moe_cnt++;
                int want = (int)std::min<uint64_t>((uint64_t)C.num_experts, rem_b / std::max<uint64_t>(1ULL, out.exp_one_bytes));
                int hot = 0;
                while (want > 0) {
                    uint64_t hb = (uint64_t)want * out.exp_one_bytes;
                    int esid = 0; uint64_t eoff = 0;
                    if (alloc_slab_slot(hb, esid, eoff)) {
                        L.gpu_exp_slab = esid; L.gpu_exp_off = eoff;
                        hot = want;
                        rem_b = (rem_b > hb) ? (rem_b - hb) : 0ULL;
                        break;
                    }
                    uint64_t best_free = 0;
                    for (uint64_t sb : cur_slabs) if (MAX_SLAB > sb) best_free = std::max(best_free, MAX_SLAB - sb);
                    int fit = (int)(best_free / std::max<uint64_t>(1ULL, out.exp_one_bytes));
                    if (fit >= want) break;
                    want = fit;
                }
                L.gpu_hot_experts = hot;
                total_hot += hot;
                if (hot == C.num_experts) nh_full_layers++;
                else if (hot > 0) { nh_part_layers++; nh_part_hot = hot; }
                else nh_cpu_layers++;
                int cold = C.num_experts - hot;
                L.cpu_exp_off = curc;
                curc += (uint64_t)cold * out.exp_one_bytes;
            }
            out.gpu_hot_per_layer = (moe_cnt > 0) ? (total_hot / moe_cnt) : 0;
        } else {
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                auto& L = out.layers[li];
                if (L.is_dense_layer) continue;
                int hot = out.gpu_hot_per_layer;
                uint64_t hot_bytes = (uint64_t)hot * out.exp_one_bytes;
                if (hot > 0) {
                    int esid = 0; uint64_t eoff = 0;
                    if (alloc_slab_slot(hot_bytes, esid, eoff)) {
                        L.gpu_exp_slab = esid; L.gpu_exp_off = eoff;
                    } else hot = 0;
                }
                L.gpu_hot_experts = hot;
                int cold = C.num_experts - hot;
                L.cpu_exp_off = curc;
                curc += (uint64_t)cold * out.exp_one_bytes;
            }
        }
    }

    if (slab_overflow) return false;
    out.final_norm_off = alloc_misc(H);
    misc_targets["output_norm.weight"] = out.final_norm_off;

    if (cur_slabs.empty()) cur_slabs.push_back(0);
    out.gpu_slabs.clear();
    out.gpu_slabs.resize(cur_slabs.size());
    uint64_t tot_s4_cur = 0;
    for (size_t s = 0; s < cur_slabs.size(); ++s) {
        out.gpu_slabs[s].assign(std::max<uint64_t>(256, cur_slabs[s]), 0);
        tot_s4_cur += cur_slabs[s];
    }
    if (curs8 > 0) out.s8_slab.assign(curs8, 0);
    else out.s8_slab.clear();
    out.cpu_slab.assign(std::max<uint64_t>(256, curc), 0);
    if (dense_hot_mode) tmp_dense_slab.assign(std::max<uint64_t>(256, cur_tmp), 0);

    if (C.is_nemotron_h) {
        printf("[OROCHI GGUF PLAN] Probed %s (%s) | %.2f GB GGUF | L=%d (%d Mamba2 + %d ReLU2-MoE + %d NoPE-Attn) | H=%d | MI=%d(pad=%d)\n",
               idx.get_s("general.name", C.model_type).c_str(), C.model_type.c_str(),
               (double)idx.total_file_bytes / 1e9, C.num_hidden_layers,
               C.n_mamba2_layers, C.n_moe_only_layers, C.n_full_layers, H,
               (C.moe_intermediate_raw > 0 ? C.moe_intermediate_raw : MI), MI);
    } else {
        printf("[OROCHI GGUF PLAN] Probed %s (%s) | %.2f GB GGUF | L=%d%s (%d DeltaNet + %d FullAttn) | H=%d\n",
               idx.get_s("general.name", C.model_type).c_str(), C.model_type.c_str(),
               (double)idx.total_file_bytes / 1e9, C.num_hidden_layers,
               (C.nextn_predict_layers > 0 ? " (MTP clamped)" : ""),
               C.n_lin_layers, C.n_full_layers, H);
    }
    if (C.is_moe) {
        if (C.is_nemotron_h) {
            printf("[OROCHI GGUF PLAN] Mode=LAYER-PACKED %s (0%% 2-bit!) | S4=%.2f GiB (%d slabs) + S8=%.2f GiB | %d full(%d/%d) + %d partial(%d) + %d tail / %d MoE L | Host RAM=%.2f GiB\n",
                   curs8 > 0 ? "S8-BB + S4-MoE" : "ALL-S4",
                   (double)tot_s4_cur / 1073741824.0, out.num_s4_slabs(), (double)curs8 / 1073741824.0,
                   nh_full_layers, C.num_experts, C.num_experts, nh_part_layers, nh_part_hot, nh_cpu_layers,
                   C.n_moe_only_layers, (double)curc / 1073741824.0);
        } else if (curs8 > 0) {
            printf("[OROCHI GGUF PLAN] Mode=DUAL-BRAIN S8-BB + S4-MoE (0%% 2-bit!) | S4=%.2f GiB (%d slabs) + S8=%.2f GiB (%d/%d hot experts/L) | Host RAM=%.2f GiB\n",
                   (double)tot_s4_cur / 1073741824.0, out.num_s4_slabs(), (double)curs8 / 1073741824.0,
                   out.gpu_hot_per_layer, C.num_experts, (double)curc / 1073741824.0);
        } else {
            printf("[OROCHI GGUF PLAN] Mode=DUAL-BRAIN FULL 4-BIT S4 MoE (0%% 2-bit!) | GPU VRAM=%.2f GiB (%d slabs, Backbone + %d/%d hot experts/L) | Host RAM=%.2f GiB\n",
                   (double)tot_s4_cur / 1073741824.0, out.num_s4_slabs(), out.gpu_hot_per_layer, C.num_experts,
                   (double)curc / 1073741824.0);
        }
        if (has_mtp_tensors) { // [v1.2-mtp]
            printf("[OROCHI GGUF PLAN] NextN/MTP blk.%d loaded: %.1f MiB S8 backbone + %d/%d hot S4 experts (%.1f MiB)\n",
                   mtp_li, (double)mtp_bb_bytes / 1048576.0, out.mtp.layer.gpu_hot_experts, C.num_experts,
                   (double)((uint64_t)out.mtp.layer.gpu_hot_experts * out.exp_one_bytes) / 1048576.0);
        }
    } else {
        printf("[OROCHI GGUF PLAN] Mode=%s | GPU VRAM=%.2f GiB (%d slabs) | Host RAM=%.2f GiB\n",
               dense_hot_mode ? "SPLIT-NEURON DUAL-BRAIN" : "100% GPU 4-BIT S4",
               (double)tot_s4_cur / 1073741824.0, out.num_s4_slabs(), (double)curc / 1073741824.0);
    }
    fflush(stdout);

    auto expert_base_ptr = [&](int li, int e) -> uint8_t* {
        const auto& L = (has_mtp_tensors && li == mtp_li) ? out.mtp.layer : out.layers[li]; // [v1.2-mtp]
        if (e < L.gpu_hot_experts)
            return out.gpu_slab_ptr(L.gpu_exp_slab) + L.gpu_exp_off + (uint64_t)e * out.exp_one_bytes;
        return out.cpu_slab.data() + L.cpu_exp_off + (uint64_t)(e - L.gpu_hot_experts) * out.exp_one_bytes;
    };

    int nt = std::max(1, n_threads);
    std::atomic<bool> dequant_err{false};
    auto check_ggml_type = [&](const GgufTensor& gt) -> bool {
        if (ggml_block_size(gt.type) <= 0 || ggml_type_bytes(gt.type) == 0) {
            fprintf(stderr, "[OROCHI GGUF ERR] Unsupported GGML tensor type %u for '%s'\n", gt.type, gt.name.c_str());
            dequant_err.store(true);
            return false;
        }
        return true;
    };

    // Helper: dequantize a contiguous range of rows [r0, r1) from file and JIT-pack into OROCHI S4 or planar S8
    auto repack_s4_rows = [&](const GgufTensor& gt, int M, int K, uint8_t* q_dst_b, uint8_t* s_dst_b,
                              int64_t src_row_base, std::vector<float>* sal_out, uint8_t fmt = FMT_S4) {
        if (!check_ggml_type(gt)) return;
        const bool has_lora = loras.has_gguf_target(gt.name); // [v1.2-platform]
        if (has_lora) loras.mark_tensor_fused(gt.name);
        size_t rb = ggml_row_bytes(gt.type, K);
        int workers = (M >= 64) ? nt : 1;
        auto run_chunk = [&](int t) {
            FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
            if (!f) { dequant_err.store(true); return; }
            std::vector<uint8_t> raw_row(rb);
            std::vector<float> row_f(K);
            int r0 = (t * M) / workers, r1 = ((t + 1) * M) / workers;
            fseek64(f, gt.abs_offset + (uint64_t)(src_row_base + r0) * rb);
            if (fmt == FMT_S8) {
                size_t s_str = s8_row_s16_stride(K);
                int ng32 = K >> 5;
                int8_t* q_dst = (int8_t*)q_dst_b;
                uint16_t* s_dst = (uint16_t*)s_dst_b;
                for (int r = r0; r < r1; ++r) {
                    if (!read_exact(f, raw_row.data(), rb) ||
                        !dequant_ggml_row(raw_row.data(), gt.type, K, row_f.data())) {
                        fprintf(stderr, "[OROCHI GGUF ERR] Dequant/read failed for '%s' (type=%u)\n", gt.name.c_str(), gt.type);
                        dequant_err.store(true);
                        break;
                    }
                    if (has_lora) loras.apply_row_gguf(gt.name, src_row_base + r, K, row_f.data());
                    int8_t* rq = q_dst + (size_t)r * (size_t)K;
                    uint16_t* rs = s_dst + (size_t)r * s_str;
                    for (int g = 0; g < ng32; ++g)
                        quant32_s8(row_f.data() + (g << 5), rq + (g << 5), rs + g);
                }
            } else {
                size_t s_str = s4_row_s16_stride(K);
                int ng128 = K >> 7;
                uint32_t* q_dst = (uint32_t*)q_dst_b;
                uint16_t* s_dst = (uint16_t*)s_dst_b;
                for (int r = r0; r < r1; ++r) {
                    if (!read_exact(f, raw_row.data(), rb) ||
                        !dequant_ggml_row(raw_row.data(), gt.type, K, row_f.data())) {
                        fprintf(stderr, "[OROCHI GGUF ERR] Dequant/read failed for '%s' (type=%u)\n", gt.name.c_str(), gt.type);
                        dequant_err.store(true);
                        break;
                    }
                    if (has_lora) loras.apply_row_gguf(gt.name, src_row_base + r, K, row_f.data());
                    if (sal_out) {
                        double ss = 0.0;
                        for (int c = 0; c < K; ++c) ss += (double)row_f[c] * row_f[c];
                        (*sal_out)[r] = (float)std::sqrt(ss);
                    }
                    uint32_t* rq = q_dst + (size_t)r * (K / 8);
                    uint16_t* rs = s_dst + (size_t)r * s_str;
                    for (int g = 0; g < ng128; ++g)
                        quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                }
            }
            std::fclose(f);
        };
        if (workers == 1) {
            run_chunk(0);
        } else {
            std::vector<std::thread> ths;
            for (int t = 0; t < workers; ++t) ths.emplace_back(run_chunk, t);
            for (auto& th : ths) th.join();
        }
    };

    // Sort tensors by (file_idx, abs_offset) for 100% sequential SSD reads!
    std::vector<const GgufTensor*> ordered;
    ordered.reserve(idx.tensors.size());
    for (const auto& kv : idx.tensors) ordered.push_back(&kv.second);
    std::sort(ordered.begin(), ordered.end(), [](const GgufTensor* a, const GgufTensor* b) {
        if (a->file_idx != b->file_idx) return a->file_idx < b->file_idx;
        return a->abs_offset < b->abs_offset;
    });

    size_t done_cnt = 0;
    size_t last_pct = 0;
    for (const GgufTensor* gtp : ordered) {
        const GgufTensor& gt = *gtp;
        const std::string& name = gt.name;

        if (auto it = mat_targets.find(name); it != mat_targets.end()) {
            S4Matrix* m = it->second;
            if (gt.ndims < 2 || gt.dims[0] != (uint64_t)m->K || gt.dims[1] != (uint64_t)m->M) {
                fprintf(stderr, "[OROCHI GGUF ERR] Shape mismatch on '%s': got [%llu,%llu], expected [%d,%d]\n",
                        name.c_str(), (unsigned long long)gt.dims[0], (unsigned long long)gt.dims[1], m->K, m->M);
                return false;
            }
            uint8_t* slab = out.gpu_slab_ptr(m->slab_id);
            repack_s4_rows(gt, m->M, m->K, slab + m->off_q, slab + m->off_s, 0, nullptr, m->fmt);
        } else if (auto itsl = mat_slice_targets.find(name); itsl != mat_slice_targets.end()) {
            if (!check_ggml_type(gt)) return false;
            for (const auto& sl : itsl->second) {
                S4Matrix* m = sl.m;
                if (gt.ndims < 2 || gt.dims[0] != (uint64_t)m->K ||
                    (uint64_t)(sl.src_row_base + m->M) > gt.dims[1]) {
                    fprintf(stderr, "[OROCHI GGUF ERR] Slice shape mismatch on '%s': got [%llu,%llu], need row [%lld..%lld) x %d\n",
                            name.c_str(), (unsigned long long)gt.dims[0], (unsigned long long)gt.dims[1],
                            (long long)sl.src_row_base, (long long)(sl.src_row_base + m->M), m->K);
                    return false;
                }
                uint8_t* slab = out.gpu_slab_ptr(m->slab_id);
                repack_s4_rows(gt, m->M, m->K, slab + m->off_q, slab + m->off_s, sl.src_row_base, nullptr, m->fmt);
            }
        } else if (auto itr = remap_targets.find(name); itr != remap_targets.end()) {
            if (!check_ggml_type(gt)) return false;
            const RemapTarget& rt = itr->second;
            S4Matrix* m = rt.m;
            if (m->fmt != FMT_S4) {
                fprintf(stderr, "[OROCHI GGUF ERR] Remap target '%s' expected FMT_S4 (got %u)\n", name.c_str(), m->fmt);
                return false;
            }
            uint8_t* slab = out.gpu_slab_ptr(m->slab_id);
            uint32_t* q_dst = (uint32_t*)(slab + m->off_q);
            uint16_t* s_dst = (uint16_t*)(slab + m->off_s);
            int K = m->K;
            int total_src_rows = rt.n_heads * rt.D;
            size_t rb = ggml_row_bytes(gt.type, K);
            size_t s_str = s4_row_s16_stride(K);
            int ng128 = K >> 7;
            const bool has_lora_gguf = loras.has_gguf_layout(name, false); // [v1.2-platform]
            const bool has_lora_hf   = loras.has_gguf_layout(name, true);
            if (has_lora_gguf || has_lora_hf) loras.mark_tensor_fused(name);
            int workers = (total_src_rows >= 64) ? nt : 1;
            auto run_remap = [&](int t) {
                FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
                if (!f) { dequant_err.store(true); return; }
                std::vector<uint8_t> raw_row(rb);
                std::vector<float> row_f(K);
                int r0 = (t * total_src_rows) / workers, r1 = ((t + 1) * total_src_rows) / workers;
                fseek64(f, gt.abs_offset + (uint64_t)r0 * rb);
                for (int sr = r0; sr < r1; ++sr) {
                    if (!read_exact(f, raw_row.data(), rb) ||
                        !dequant_ggml_row(raw_row.data(), gt.type, K, row_f.data())) {
                        dequant_err.store(true); break;
                    }
                    if (has_lora_gguf) loras.apply_row_gguf(name, sr, K, row_f.data(), 0);
                    int h = sr / rt.D;
                    int d = sr % rt.D;
                    int dd = d;
                    if (rt.rope_unperm_rd > 0 && d < rt.rope_unperm_rd) {
                        int half_r = rt.rope_unperm_rd >> 1;
                        dd = (d & 1) ? (half_r + (d >> 1)) : (d >> 1);
                    }
                    if (has_lora_hf) loras.apply_row_gguf(name, h * rt.D + dd, K, row_f.data(), 1);
                    int dr = h * rt.dst_head_stride + rt.dst_head_off + dd;
                    uint32_t* rq = q_dst + (size_t)dr * (K / 8);
                    uint16_t* rs = s_dst + (size_t)dr * s_str;
                    for (int g = 0; g < ng128; ++g)
                        quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                }
                std::fclose(f);
            };
            if (workers == 1) run_remap(0);
            else {
                std::vector<std::thread> ths;
                for (int t = 0; t < workers; ++t) ths.emplace_back(run_remap, t);
                for (auto& th : ths) th.join();
            }
        } else if (auto itls = layer_scalar_l.find(name); itls != layer_scalar_l.end()) {
            if (!check_ggml_type(gt)) return false;
            FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
            if (!f) {
                dequant_err.store(true);
            } else {
                size_t rb = ggml_row_bytes(gt.type, 1);
                std::vector<uint8_t> raw(rb);
                float sv = 1.0f;
                fseek64(f, gt.abs_offset);
                if (!read_exact(f, raw.data(), rb) || !dequant_ggml_row(raw.data(), gt.type, 1, &sv))
                    dequant_err.store(true);
                else if (std::isfinite(sv))
                    out.layers[itls->second].layer_scalar = sv;
                std::fclose(f);
            }
        } else if (auto itg = exp_gate_l.find(name); itg != exp_gate_l.end()) {
            if (!check_ggml_type(gt)) return false;
            int li = itg->second;
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) {
                ths.emplace_back([&, t, li]() {
                    FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
                    if (!f) { dequant_err.store(true); return; }
                    size_t rb = ggml_row_bytes(gt.type, H);
                    size_t s_str = s4_row_s16_stride(H);
                    int ng128 = H >> 7;
                    std::vector<uint8_t> raw_row(rb);
                    std::vector<float> row_f(H);
                    int e0 = (t * C.num_experts) / nt, e1 = ((t + 1) * C.num_experts) / nt;
                    fseek64(f, gt.abs_offset + (uint64_t)e0 * (uint64_t)MI * rb);
                    for (int e = e0; e < e1 && !dequant_err.load(); ++e) {
                        uint8_t* bp = expert_base_ptr(li, e);
                        uint32_t* qd = (uint32_t*)(bp + out.exp_off_gq);
                        uint16_t* sd = (uint16_t*)(bp + out.exp_off_gs);
                        for (int r = 0; r < MI; ++r) {
                            if (!read_exact(f, raw_row.data(), rb) ||
                                !dequant_ggml_row(raw_row.data(), gt.type, H, row_f.data())) {
                                dequant_err.store(true); break;
                            }
                            uint32_t* rq = qd + (size_t)r * (H / 8);
                            uint16_t* rs = sd + (size_t)r * s_str;
                            for (int g = 0; g < ng128; ++g)
                                quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                        }
                    }
                    std::fclose(f);
                });
            }
            for (auto& th : ths) th.join();
        } else if (auto itu = exp_up_l.find(name); itu != exp_up_l.end()) {
            if (!check_ggml_type(gt)) return false;
            int li = itu->second;
            const int MI_raw = (C.moe_intermediate_raw > 0 && C.moe_intermediate_raw <= MI) ? C.moe_intermediate_raw : MI;
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) {
                ths.emplace_back([&, t, li, MI_raw]() {
                    FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
                    if (!f) { dequant_err.store(true); return; }
                    size_t rb = ggml_row_bytes(gt.type, H);
                    size_t s_str = s4_row_s16_stride(H);
                    int ng128 = H >> 7;
                    std::vector<uint8_t> raw_row(rb);
                    std::vector<float> row_f(H);
                    int e0 = (t * C.num_experts) / nt, e1 = ((t + 1) * C.num_experts) / nt;
                    fseek64(f, gt.abs_offset + (uint64_t)e0 * (uint64_t)MI_raw * rb);
                    for (int e = e0; e < e1 && !dequant_err.load(); ++e) {
                        uint8_t* bp = expert_base_ptr(li, e);
                        uint32_t* qd = (uint32_t*)(bp + out.exp_off_uq);
                        uint16_t* sd = (uint16_t*)(bp + out.exp_off_us);
                        for (int r = 0; r < MI_raw; ++r) {
                            if (!read_exact(f, raw_row.data(), rb) ||
                                !dequant_ggml_row(raw_row.data(), gt.type, H, row_f.data())) {
                                dequant_err.store(true); break;
                            }
                            uint32_t* rq = qd + (size_t)r * (H / 8);
                            uint16_t* rs = sd + (size_t)r * s_str;
                            for (int g = 0; g < ng128; ++g)
                                quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                        }
                        if (MI > MI_raw && !dequant_err.load()) {
                            std::fill(row_f.begin(), row_f.end(), 0.0f);
                            for (int r = MI_raw; r < MI; ++r) {
                                uint32_t* rq = qd + (size_t)r * (H / 8);
                                uint16_t* rs = sd + (size_t)r * s_str;
                                for (int g = 0; g < ng128; ++g)
                                    quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                            }
                        }
                    }
                    std::fclose(f);
                });
            }
            for (auto& th : ths) th.join();
        } else if (auto itd = exp_down_l.find(name); itd != exp_down_l.end()) {
            if (!check_ggml_type(gt)) return false;
            int li = itd->second;
            const int MI_raw = (C.moe_intermediate_raw > 0 && C.moe_intermediate_raw <= MI) ? C.moe_intermediate_raw : MI;
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) {
                ths.emplace_back([&, t, li, MI_raw]() {
                    FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
                    if (!f) { dequant_err.store(true); return; }
                    size_t rb = ggml_row_bytes(gt.type, MI_raw);
                    size_t s_str = s4_row_s16_stride(MI);
                    int ng128 = MI >> 7;
                    std::vector<uint8_t> raw_row(rb);
                    std::vector<float> row_f(MI, 0.0f);
                    int e0 = (t * C.num_experts) / nt, e1 = ((t + 1) * C.num_experts) / nt;
                    fseek64(f, gt.abs_offset + (uint64_t)e0 * (uint64_t)H * rb);
                    for (int e = e0; e < e1 && !dequant_err.load(); ++e) {
                        uint8_t* bp = expert_base_ptr(li, e);
                        uint32_t* qd = (uint32_t*)(bp + out.exp_off_dq);
                        uint16_t* sd = (uint16_t*)(bp + out.exp_off_ds);
                        for (int r = 0; r < H; ++r) {
                            if (MI > MI_raw) std::fill(row_f.begin() + MI_raw, row_f.end(), 0.0f);
                            if (!read_exact(f, raw_row.data(), rb) ||
                                !dequant_ggml_row(raw_row.data(), gt.type, MI_raw, row_f.data())) {
                                dequant_err.store(true); break;
                            }
                            uint32_t* rq = qd + (size_t)r * (MI / 8);
                            uint16_t* rs = sd + (size_t)r * s_str;
                            for (int g = 0; g < ng128; ++g)
                                quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                        }
                    }
                    std::fclose(f);
                });
            }
            for (auto& th : ths) th.join();
        } else if (auto itdg = dense_hot_gate_l.find(name); itdg != dense_hot_gate_l.end()) {
            int li = itdg->second;
            const S4Matrix& m = cpu_dgate[li];
            repack_s4_rows(gt, I, H, tmp_dense_slab.data() + m.off_q, tmp_dense_slab.data() + m.off_s, 0, &gn_sal[li]);
        } else if (auto itdu = dense_hot_up_l.find(name); itdu != dense_hot_up_l.end()) {
            int li = itdu->second;
            const S4Matrix& m = cpu_dup[li];
            repack_s4_rows(gt, I, H, tmp_dense_slab.data() + m.off_q, tmp_dense_slab.data() + m.off_s, 0, &un_sal[li]);
        } else if (auto itdd = dense_hot_down_l.find(name); itdd != dense_hot_down_l.end()) {
            if (!check_ggml_type(gt)) return false;
            // Dequantize [H, I] rows into float buffer and transpose -> neuron-major [I, H] S4!
            int li = itdd->second;
            const S4Matrix& m = cpu_ddownT[li];
            const bool has_lora_dd = loras.has_gguf_target(name); // [v1.2-platform]
            if (has_lora_dd) loras.mark_tensor_fused(name);
            std::vector<float> mat_f((size_t)H * I);
            size_t rb = ggml_row_bytes(gt.type, I);
            {
                std::vector<std::thread> ths;
                for (int t = 0; t < nt; ++t) {
                    ths.emplace_back([&, t]() {
                        FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
                        if (!f) { dequant_err.store(true); return; }
                        std::vector<uint8_t> raw_row(rb);
                        int r0 = (t * H) / nt, r1 = ((t + 1) * H) / nt;
                        fseek64(f, gt.abs_offset + (uint64_t)r0 * rb);
                        for (int r = r0; r < r1; ++r) {
                            if (!read_exact(f, raw_row.data(), rb) ||
                                !dequant_ggml_row(raw_row.data(), gt.type, I, mat_f.data() + (size_t)r * I)) {
                                dequant_err.store(true); break;
                            }
                            if (has_lora_dd) loras.apply_row_gguf(name, r, I, mat_f.data() + (size_t)r * I);
                        }
                        std::fclose(f);
                    });
                }
                for (auto& th : ths) th.join();
            }
            uint32_t* q_dst = (uint32_t*)(tmp_dense_slab.data() + m.off_q);
            uint16_t* s_dst = (uint16_t*)(tmp_dense_slab.data() + m.off_s);
            size_t s_str = s4_row_s16_stride(H);
            int ng128 = H >> 7;
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) {
                ths.emplace_back([&, t, li]() {
                    std::vector<float> col(H);
                    int j0 = (t * I) / nt, j1 = ((t + 1) * I) / nt;
                    for (int j = j0; j < j1; ++j) {
                        double ss = 0.0;
                        for (int r = 0; r < H; ++r) {
                            float v = mat_f[(size_t)r * I + j];
                            col[r] = v; ss += (double)v * v;
                        }
                        dn_sal[li][j] = (float)std::sqrt(ss);
                        uint32_t* rq = q_dst + (size_t)j * (H / 8);
                        uint16_t* rs = s_dst + (size_t)j * s_str;
                        for (int g = 0; g < ng128; ++g)
                            quant128_s4_magic(col.data() + (g << 7), rq + (g << 4), rs + g);
                    }
                });
            }
            for (auto& th : ths) th.join();
        } else if (auto itms = misc_slice_targets.find(name); itms != misc_slice_targets.end()) {
            if (!check_ggml_type(gt)) return false;
            FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
            if (!f) {
                dequant_err.store(true);
            } else {
                for (const auto& sl : itms->second) {
                    if (gt.ndims < 2 || gt.dims[0] != (uint64_t)sl.K ||
                        (uint64_t)(sl.src_row_base + sl.rows) > gt.dims[1] ||
                        (size_t)sl.dst_off + (size_t)(sl.rows * sl.K) > out.misc_f32.size()) {
                        fprintf(stderr, "[OROCHI GGUF ERR] Misc slice mismatch on '%s': got [%llu,%llu], need row [%lld..%lld) x %lld\n",
                                name.c_str(), (unsigned long long)gt.dims[0], (unsigned long long)gt.dims[1],
                                (long long)sl.src_row_base, (long long)(sl.src_row_base + sl.rows), (long long)sl.K);
                        dequant_err.store(true);
                        break;
                    }
                    size_t rb = ggml_row_bytes(gt.type, sl.K);
                    std::vector<uint8_t> raw_row(rb);
                    float* dst = out.misc_f32.data() + sl.dst_off;
                    fseek64(f, gt.abs_offset + (uint64_t)sl.src_row_base * rb);
                    for (int64_t r = 0; r < sl.rows; ++r) {
                        if (!read_exact(f, raw_row.data(), rb) ||
                            !dequant_ggml_row(raw_row.data(), gt.type, (int)sl.K, dst + r * sl.K)) {
                            dequant_err.store(true); break;
                        }
                    }
                    if (dequant_err.load()) break;
                }
                std::fclose(f);
            }
        } else if (auto itm = misc_targets.find(name); itm != misc_targets.end()) {
            if (!check_ggml_type(gt)) return false;
            int64_t K = (int64_t)gt.dims[0];
            int64_t rows = 1;
            for (int d = 1; d < gt.ndims; ++d) rows *= (int64_t)gt.dims[d];
            if ((size_t)itm->second + (size_t)(rows * K) > out.misc_f32.size()) {
                fprintf(stderr, "[OROCHI GGUF ERR] Misc tensor '%s' exceeds allocated slot (%lld elems)\n",
                        name.c_str(), (long long)(rows * K));
                return false;
            }
            size_t rb = ggml_row_bytes(gt.type, K);
            FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
            if (!f) {
                dequant_err.store(true);
            } else {
                fseek64(f, gt.abs_offset);
                std::vector<uint8_t> raw_row(rb);
                float* dst = out.misc_f32.data() + itm->second;
                for (int64_t r = 0; r < rows; ++r) {
                    if (!read_exact(f, raw_row.data(), rb) ||
                        !dequant_ggml_row(raw_row.data(), gt.type, (int)K, dst + r * K)) {
                        dequant_err.store(true); break;
                    }
                }
                std::fclose(f);
                // GGUF stores DeltaNet ssm_a = -exp(A_log); convert back to A_log for OROCHI kernel!
                if (ssm_a_names.count(name)) {
                    for (int64_t i = 0; i < rows * K; ++i) {
                        if (dst[i] < 0.0f) dst[i] = std::log(std::max(1e-20f, -dst[i]));
                    }
                }
                // Match LLAMA_ROPE_TYPE_NORM [2i,2i+1] -> [i, i+rd/2] un-permutation on attn_q_norm / attn_k_norm!
                if (auto itp = misc_rope_unperm.find(name); itp != misc_rope_unperm.end()) {
                    int rd = itp->second;
                    if (rd > 0 && rd <= (int)K) {
                        int half_r = rd >> 1;
                        std::vector<float> tmp((size_t)K);
                        for (int64_t r = 0; r < rows; ++r) {
                            float* rowp = dst + r * K;
                            std::memcpy(tmp.data(), rowp, (size_t)K * sizeof(float));
                            for (int d = 0; d < rd; ++d) {
                                int dd = (d & 1) ? (half_r + (d >> 1)) : (d >> 1);
                                rowp[dd] = tmp[d];
                            }
                        }
                    }
                }
            }
        } else if (name == "token_embd.weight" || name == "output.weight") {
            if (!check_ggml_type(gt)) return false;
            auto& dst_bf16 = (name == "token_embd.weight") ? out.embed_bf16 : out.lm_bf16;
            int V = C.vocab_size;
            dst_bf16.resize((size_t)V * H);
            const bool has_lora_ev = loras.has_gguf_target(name); // [v1.2-platform]
            if (has_lora_ev) loras.mark_tensor_fused(name);
            size_t rb = ggml_row_bytes(gt.type, H);
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) {
                ths.emplace_back([&, t]() {
                    FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
                    if (!f) { dequant_err.store(true); return; }
                    std::vector<uint8_t> raw_row(rb);
                    std::vector<float> row_f(H);
                    int v0 = (t * V) / nt, v1 = ((t + 1) * V) / nt;
                    fseek64(f, gt.abs_offset + (uint64_t)v0 * rb);
                    for (int v = v0; v < v1; ++v) {
                        if (!read_exact(f, raw_row.data(), rb) ||
                            !dequant_ggml_row(raw_row.data(), gt.type, H, row_f.data())) {
                            dequant_err.store(true); break;
                        }
                        if (has_lora_ev) loras.apply_row_gguf(name, v, H, row_f.data());
                        uint16_t* dp = dst_bf16.data() + (size_t)v * H;
                        for (int c = 0; c < H; ++c) dp[c] = f32_to_bf16(row_f[c]);
                    }
                    std::fclose(f);
                });
            }
            for (auto& th : ths) th.join();
        }
        if (dequant_err.load()) {
            fprintf(stderr, "[OROCHI GGUF ERR] Aborting JIT load due to unsupported type or read/dequant failure on '%s'.\n", name.c_str());
            return false;
        }

        done_cnt++;
        size_t pct = (done_cnt * 100) / std::max<size_t>(1, ordered.size());
        if (pct >= last_pct + 20) {
            last_pct = pct;
            printf("[OROCHI GGUF JIT] Repacked %zu%% (%zu/%zu tensors)...\n", pct, done_cnt, ordered.size());
            fflush(stdout);
        }
    }

    if (dense_hot_mode) {
        size_t row_qb = (size_t)(H / 2);
        size_t row_sb = s4_row_s16_stride(H) * 2;
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            const auto& L = out.layers[li];
            int kh = L.gpu_hot_experts, kc = I - kh;
            std::vector<std::pair<float, int>> sc(I);
            for (int j = 0; j < I; ++j) sc[j] = {gn_sal[li][j] * un_sal[li][j] * dn_sal[li][j], j};
            std::nth_element(sc.begin(), sc.begin() + kh, sc.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            std::vector<int> perm(I);
            for (int k = 0; k < I; ++k) perm[k] = sc[k].second;
            std::sort(perm.begin(), perm.begin() + kh);
            std::sort(perm.begin() + kh, perm.end());
            auto copy_perm = [&](const S4Matrix& src_m, const S4Matrix& dst_m, int src_start, int count) {
                uint8_t* dslab = out.gpu_slab_ptr(dst_m.slab_id);
                const uint8_t* sq = tmp_dense_slab.data() + src_m.off_q;
                const uint8_t* ss = tmp_dense_slab.data() + src_m.off_s;
                uint8_t* dq = dslab + dst_m.off_q;
                uint8_t* ds = dslab + dst_m.off_s;
                for (int k = 0; k < count; ++k) {
                    int j = perm[src_start + k];
                    std::memcpy(dq + (size_t)k * row_qb, sq + (size_t)j * row_qb, row_qb);
                    std::memcpy(ds + (size_t)k * row_sb, ss + (size_t)j * row_sb, row_sb);
                }
            };
            copy_perm(cpu_dgate[li],  L.wgate,          0,  I);
            copy_perm(cpu_dup[li],    L.wup,            0,  kh);
            copy_perm(cpu_ddownT[li], L.wdown,          0,  kh);
            copy_perm(cpu_dup[li],    L.cpu_cold_up,    kh, kc);
            copy_perm(cpu_ddownT[li], L.cpu_cold_downT, kh, kc);
        }
        std::vector<uint8_t>().swap(tmp_dense_slab);
    }

    // Build fast Column-Major INT8 lm_head [H, V] in RAM (0 MiB VRAM!)
    {
        const uint16_t* lmp = out.lm_bf16_ptr();
        int V = C.vocab_size;
        out.lm_col_i8.resize((size_t)H * V);
        out.lm_col_sc.resize(H);
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) {
            ths.emplace_back([&, t]() {
                int c0 = (t * H) / nt, c1 = ((t + 1) * H) / nt;
                for (int c = c0; c < c1; ++c) {
                    float amax = 0.0f;
                    for (int v = 0; v < V; ++v) {
                        float a = std::fabs(bf16_to_f32(lmp[(size_t)v * H + c]));
                        if (a > amax) amax = a;
                    }
                    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    out.lm_col_sc[c] = sc;
                    int8_t* col = out.lm_col_i8.data() + (size_t)c * V;
                    for (int v = 0; v < V; ++v) {
                        int q = (int)std::lrintf(bf16_to_f32(lmp[(size_t)v * H + c]) * inv);
                        col[v] = (int8_t)std::max(-127, std::min(127, q));
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    if (!open_ple_mmap_from_gguf(idx, out)) return false;

    if (!loras.empty()) {
        printf("[OROCHI LORA] Fused %llu/%zu target tensor(s) in FP32 prior to quantization (0%% runtime overhead, 0 MiB extra VRAM)\n",
               (unsigned long long)loras.fused_tensors.load(), loras.matrices.size());
        if (loras.fused_tensors.load() == 0)
            fprintf(stderr, "[OROCHI LORA WARN] 0 LoRA targets matched model tensor names!\n");
        fflush(stdout);
    }
    out.jit_compress_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[OROCHI GGUF JIT DONE] %.2f GB GGUF -> %.2f GiB GPU (%d slabs) + %.2f GiB RAM in %.1fs (0%% Python, 0%% CUDA!)\n",
           (double)idx.total_file_bytes / 1e9, (double)tot_s4_cur / 1073741824.0, out.num_s4_slabs(),
           (double)curc / 1073741824.0, out.jit_compress_sec);
    fflush(stdout);

    const std::string cache_mode_sfx = s8_cache_sfx + mtp_cache_sfx + nh_cache_sfx + lora_sfx;
    if (use_cache && try_save_oro_cache(cache_path, vram_budget_bytes, out)) {
        const std::string base_fn = std::filesystem::path(idx.files[0]).filename().string();
        prune_stale_oro_cache_siblings(cache_path, base_fn, cache_mode_sfx);
    }
    return true;
}

} // namespace gguf
} // namespace orochi
