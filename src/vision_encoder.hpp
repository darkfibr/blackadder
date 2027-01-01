#pragma once
// vision_encoder.hpp — Pure C++17 Qwen3-VL / Qwen4-35B-A3B Vision Encoder Frontend [v2.0-vision]
// Zero external shared-library dependencies (uses vendored public-domain stb_image.h).
// Matches llama.cpp ground truth:
//   - tools/mtmd/models/qwen3vl.cpp (temporal merge patch_embd w0+w1, 2x2 spatial merge order,
//     bilinear align_corners pos_emb, 2D ViT RoPE, LayerNorm, tanh GELU, mm.0/mm.2 merger)
//   - tools/mtmd/mtmd-image.cpp (smart_resize with round-half-even, bicubic a=-0.5 resize)
//   - tools/mtmd/mtmd-subcontext.cpp & mtmd.cpp (ViT positions & decoder M-RoPE (t,y,x) layout)
//   - src/models/qwen4exp.cpp (IMRoPE sections=[11,11,10,0], ple.image_token_id)
// Also loads Muse Glimmer 1.5 (projector "muse-glimmer-1.5"), matching llama.cpp PR #35153:
//   - tools/mtmd/models/muse-glimmer.cpp + the PROJECTOR_TYPE_MUSE_GLIMMER_1_5 cases of tools/mtmd/*.cpp

#include "bpe_tokenizer.hpp"
#include "model_config.hpp"
#include "safetensors_jit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif
#ifndef STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#endif
#define STBI_NO_THREAD_LOCALS
#include "third_party/stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace orochi {
namespace vision {

static constexpr const char* ORO_IMAGE_MARKER = "<|oro_img_marker|>";
static constexpr int ORO_MAX_IMAGE_DIM = 16384;

struct Qwen3VLVisionConfig {
    std::string projector_type = "qwen3vl_merger";
    int proj_dim = 2048;
    int image_size = 768;
    int patch_size = 16;
    int hidden_size = 1152;
    int ffn_dim = 4304;
    int ffn_pad = 4352; // padded to multiple of 128 for DP4A gemm_s8_idp
    int n_layers = 27;
    int n_head = 16;
    int d_head = 72;
    int spatial_merge_size = 2;
    float ln_eps = 1e-6f;
    bool use_gelu = true;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3]  = {0.5f, 0.5f, 0.5f};
    std::vector<uint8_t> is_deepstack_layers;
    int min_tokens = 8;
    int max_tokens = 1024; // 1024 tokens = 4096 patches (1024x1024 or 1344x768)
    // Muse Glimmer 1.5: pre-LN, erf GELU, 32x32-patch window attention with every 4th + last layer global,
    // axial RoPE on adjacent pairs (width first), Lanczos resize, bias-free 3-layer adapter.
    bool is_glimmer = false;
    int window = 0;        // attention window side in patches (= position table side)
    int global_every = 4;

    bool is_global_layer(int il) const { return !is_glimmer || il == n_layers - 1 || (il + 1) % global_every == 0; }

    int align_factor() const { return patch_size * spatial_merge_size; }
    int64_t min_pixels() const { return (int64_t)min_tokens * align_factor() * align_factor(); }
    int64_t max_pixels() const { return (int64_t)max_tokens * align_factor() * align_factor(); }
    int max_patches() const { return max_tokens * spatial_merge_size * spatial_merge_size; }
};

struct VisionTokenCoord {
    int32_t t = 0;
    int32_t y = 0;
    int32_t x = 0;
    int32_t z = 0;
};

struct DecodedImageRGB {
    std::vector<uint8_t> rgb; // H * W * 3, row-major RGB
    int width = 0;
    int height = 0;
};

struct VisionImageF32 {
    std::vector<float> chw; // [3, height, width], normalized (px/255 - mean) / std
    int width = 0;
    int height = 0;
    int grid_w = 0; // width / patch_size
    int grid_h = 0; // height / patch_size
    int pw = 0;     // grid_w / spatial_merge_size
    int ph = 0;     // grid_h / spatial_merge_size
    int n_patches() const { return grid_w * grid_h; }
    int n_tokens()  const { return pw * ph; }
};

struct EncodedImage {
    std::vector<float> embd; // [n_tokens, proj_dim] FP32
    int pw = 0;
    int ph = 0;
    int n_tokens = 0;
    int proj_dim = 0;
    double encode_ms = 0.0;
};

static inline double round_half_even_d(double x) {
    double r = std::floor(x);
    double f = x - r;
    if (f > 0.5) return r + 1.0;
    if (f < 0.5) return r;
    // Exact tie: round to even integer
    return (std::fmod(r, 2.0) == 0.0) ? r : (r + 1.0);
}

// Matches mtmd_image_preprocessor_qwen3vl::smart_resize (for single still image n_frames=1, temporal_factor=1)
static inline void smart_resize_qwen3vl(int width, int height, int factor,
                                        int64_t min_pixels, int64_t max_pixels,
                                        int& out_w, int& out_h) {
    if (factor <= 0) factor = 32;
    if (width <= 0 || height <= 0) { out_w = factor; out_h = factor; return; }
    double h = (double)height;
    double w = (double)width;
    int64_t h_bar = (int64_t)round_half_even_d(h / (double)factor) * factor;
    int64_t w_bar = (int64_t)round_half_even_d(w / (double)factor) * factor;
    if (h_bar * w_bar > max_pixels) {
        double beta = std::sqrt((h * w) / (double)max_pixels);
        h_bar = (int64_t)std::floor(h / beta / (double)factor) * factor;
        w_bar = (int64_t)std::floor(w / beta / (double)factor) * factor;
    } else if (h_bar * w_bar < min_pixels) {
        double beta = std::sqrt((double)min_pixels / (h * w));
        h_bar = (int64_t)std::ceil(h * beta / (double)factor) * factor;
        w_bar = (int64_t)std::ceil(w * beta / (double)factor) * factor;
    }
    out_w = (int)std::max<int64_t>(factor, w_bar);
    out_h = (int)std::max<int64_t>(factor, h_bar);
}

// Matches mtmd-image.cpp bicubic filter (Catmull-Rom a = -0.5, Pillow/PyTorch antialias compatible)
static inline double bicubic_kernel_a05(double x) {
    x = std::fabs(x);
    constexpr double a = -0.5;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

static inline void resize_bicubic_rgb(const uint8_t* src, int sw, int sh,
                                      uint8_t* dst, int dw, int dh) {
    if (sw == dw && sh == dh) {
        std::memcpy(dst, src, (size_t)sw * (size_t)sh * 3ULL);
        return;
    }
    auto build_taps = [](int in_n, int out_n, std::vector<int>& starts, std::vector<std::vector<double>>& weights) {
        starts.resize(out_n);
        weights.resize(out_n);
        double scale = (double)in_n / (double)out_n;
        double filter_scale = (scale > 1.0) ? scale : 1.0;
        double support = 2.0 * filter_scale;
        for (int o = 0; o < out_n; ++o) {
            double center = ((double)o + 0.5) * scale;
            int k0 = std::max(0, (int)std::floor(center - support));
            int k1 = std::min(in_n - 1, (int)std::ceil(center + support));
            starts[o] = k0;
            auto& w = weights[o];
            w.resize(std::max(1, k1 - k0 + 1), 0.0);
            double wsum = 0.0;
            for (int k = k0; k <= k1; ++k) {
                double dist = ((double)k + 0.5 - center) / filter_scale;
                double v = bicubic_kernel_a05(dist);
                w[k - k0] = v;
                wsum += v;
            }
            if (std::fabs(wsum) > 1e-12) {
                double inv = 1.0 / wsum;
                for (double& v : w) v *= inv;
            } else {
                w[0] = 1.0;
            }
        }
    };
    std::vector<int> xs, ys;
    std::vector<std::vector<double>> xw, yw;
    build_taps(sw, dw, xs, xw);
    build_taps(sh, dh, ys, yw);

    // Separable horizontal pass -> float temp [sh, dw, 3]
    std::vector<float> tmp((size_t)sh * (size_t)dw * 3ULL, 0.0f);
    for (int y = 0; y < sh; ++y) {
        const uint8_t* srow = src + (size_t)y * (size_t)sw * 3ULL;
        float* drow = tmp.data() + (size_t)y * (size_t)dw * 3ULL;
        for (int x = 0; x < dw; ++x) {
            int k0 = xs[x];
            const auto& w = xw[x];
            double r = 0.0, g = 0.0, b = 0.0;
            for (size_t i = 0; i < w.size(); ++i) {
                const uint8_t* px = srow + (size_t)(k0 + (int)i) * 3ULL;
                double wi = w[i];
                r += wi * (double)px[0];
                g += wi * (double)px[1];
                b += wi * (double)px[2];
            }
            drow[x * 3 + 0] = (float)r;
            drow[x * 3 + 1] = (float)g;
            drow[x * 3 + 2] = (float)b;
        }
    }
    // Vertical pass -> clamp [0..255] uint8
    auto clip8 = [](double v) -> uint8_t {
        int iv = (int)std::lrint(v);
        if (iv < 0) return 0;
        if (iv > 255) return 255;
        return (uint8_t)iv;
    };
    for (int y = 0; y < dh; ++y) {
        int k0 = ys[y];
        const auto& w = yw[y];
        uint8_t* drow = dst + (size_t)y * (size_t)dw * 3ULL;
        for (int x = 0; x < dw; ++x) {
            double r = 0.0, g = 0.0, b = 0.0;
            for (size_t i = 0; i < w.size(); ++i) {
                const float* px = tmp.data() + ((size_t)(k0 + (int)i) * (size_t)dw + (size_t)x) * 3ULL;
                double wi = w[i];
                r += wi * (double)px[0];
                g += wi * (double)px[1];
                b += wi * (double)px[2];
            }
            drow[x * 3 + 0] = clip8(r);
            drow[x * 3 + 1] = clip8(g);
            drow[x * 3 + 2] = clip8(b);
        }
    }
}

static inline bool decode_image_memory(const uint8_t* data, size_t len, DecodedImageRGB& out, std::string& err) {
    out = DecodedImageRGB{};
    if (!data || len == 0 || len > 64ULL * 1024ULL * 1024ULL) {
        err = "Invalid image buffer size";
        return false;
    }
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(data, (int)len, &w, &h, &comp)) {
        err = std::string("Unsupported or corrupt image: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return false;
    }
    if (w <= 0 || h <= 0 || w > ORO_MAX_IMAGE_DIM || h > ORO_MAX_IMAGE_DIM || (uint64_t)w * (uint64_t)h > 67108864ULL) {
        err = "Image dimensions exceed safety limit";
        return false;
    }
    int dw = 0, dh = 0, dc = 0;
    unsigned char* pixels = stbi_load_from_memory(data, (int)len, &dw, &dh, &dc, 3);
    if (!pixels) {
        err = std::string("Image decode failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return false;
    }
    out.width = dw;
    out.height = dh;
    out.rgb.assign(pixels, pixels + (size_t)dw * (size_t)dh * 3ULL);
    stbi_image_free(pixels);
    return true;
}

static inline bool decode_image_file(const std::string& path, DecodedImageRGB& out, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "Cannot open image file: " + path; return false; }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0 || (uint64_t)sz > 64ULL * 1024ULL * 1024ULL) {
        std::fclose(f);
        err = "Invalid image file size: " + path;
        return false;
    }
    std::vector<uint8_t> buf((size_t)sz);
    size_t nr = std::fread(buf.data(), 1, buf.size(), f);
    std::fclose(f);
    if (nr != buf.size()) { err = "Short read on image file: " + path; return false; }
    return decode_image_memory(buf.data(), buf.size(), out, err);
}

// Muse Glimmer grid (mtmd-image.cpp muse_glimmer_grid_size): the in-budget merged grid closest to the source aspect ratio.
static inline void glimmer_target_size(int width, int height, int factor, int max_tokens, int& out_w, int& out_h) {
    double nh = (double)height / factor, nw = (double)width / factor;
    const double ratio = nh > 0.0 ? nw / nh : 1.0;
    if (nh * nw > (double)max_tokens) {
        nh = std::sqrt((double)max_tokens / ratio);
        nw = nh * ratio;
    }
    const int hs[2] = {(int)std::floor(nh), (int)std::ceil(nh)};
    const int ws[2] = {(int)std::floor(nw), (int)std::ceil(nw)};
    const double target_ar = (double)height / (double)width;
    int bh = -1, bw = -1;
    double bd = 0.0;
    for (int h : hs) {
        for (int w : ws) {
            if (h < 1 || w < 1 || (int64_t)h * w > max_tokens) continue;
            const double d = std::fabs((double)h / (double)w - target_ar);
            if (bh < 0 || d < bd || (d == bd && h * w > bh * bw)) { bh = h; bw = w; bd = d; }
        }
    }
    if (bh < 0) { // extreme aspect ratio: no candidate fits, clamp to one row / column
        bh = std::min(max_tokens, std::max(1, (int)std::lround(nh)));
        bw = std::min(max_tokens / bh, std::max(1, (int)std::lround(nw)));
    }
    out_w = bw * factor;
    out_h = bh * factor;
}

// Pillow-exact Lanczos-3 (mtmd-image.cpp resize_pillow): 22-bit fixed-point weights, uint8 between the two passes.
static inline void resize_lanczos_rgb(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) {
    constexpr int BITS = 22;
    auto lanczos = [](double x) -> double {
        if (!(-3.0 <= x && x < 3.0)) return 0.0;
        auto sinc = [](double v) {
            if (v == 0.0) return 1.0;
            const double pv = v * 3.141592653589793238462643383279502884;
            return std::sin(pv) / pv;
        };
        return sinc(x) * sinc(x / 3.0);
    };
    // Resample n_lines lines; pixels are px_step bytes apart along the axis, lines are line_step bytes apart.
    auto pass = [&](const uint8_t* in, size_t in_px, size_t in_line, int in_n,
                    uint8_t* out, size_t out_px, size_t out_line, int out_n, int n_lines) {
        const double scale = (double)in_n / out_n;
        const double fscale = std::max(1.0, scale);
        const double support = 3.0 * fscale;
        std::vector<double> wd;
        std::vector<int32_t> wi;
        for (int o = 0; o < out_n; ++o) {
            const double center = (o + 0.5) * scale;
            const int k0 = std::max(0, (int)(center - support + 0.5));
            const int n = std::min(in_n, (int)(center + support + 0.5)) - k0;
            wd.resize((size_t)n);
            wi.resize((size_t)n);
            double sum = 0.0;
            for (int k = 0; k < n; ++k) sum += (wd[k] = lanczos((k + k0 - center + 0.5) * (1.0 / fscale)));
            for (int k = 0; k < n; ++k) {
                const double w = (sum != 0.0) ? wd[k] / sum : wd[k];
                wi[k] = (int32_t)(w * (double)(1 << BITS) + (w < 0 ? -0.5 : 0.5));
            }
            for (int l = 0; l < n_lines; ++l) {
                const uint8_t* p = in + (size_t)l * in_line + (size_t)k0 * in_px;
                uint8_t* q = out + (size_t)l * out_line + (size_t)o * out_px;
                for (int c = 0; c < 3; ++c) {
                    int32_t acc = 1 << (BITS - 1);
                    for (int k = 0; k < n; ++k) acc += (int32_t)p[(size_t)k * in_px + (size_t)c] * wi[k];
                    q[c] = (uint8_t)std::max(0, std::min(255, acc >> BITS));
                }
            }
        }
    };
    std::vector<uint8_t> tmp;
    if (dw != sw) {
        tmp.resize((size_t)dw * (size_t)sh * 3ULL);
        pass(src, 3, (size_t)sw * 3, sw, tmp.data(), 3, (size_t)dw * 3, dw, sh);
        src = tmp.data();
    }
    if (dh != sh) pass(src, (size_t)dw * 3, 3, sh, dst, (size_t)dw * 3, 3, dh, dw);
    else std::memcpy(dst, src, (size_t)dw * (size_t)dh * 3ULL);
}

static inline VisionImageF32 preprocess_image_qwen3vl(const DecodedImageRGB& img, const Qwen3VLVisionConfig& cfg) {
    VisionImageF32 out;
    int tw = 0, th = 0;
    if (cfg.is_glimmer) glimmer_target_size(img.width, img.height, cfg.align_factor(), cfg.max_tokens, tw, th);
    else smart_resize_qwen3vl(img.width, img.height, cfg.align_factor(), cfg.min_pixels(), cfg.max_pixels(), tw, th);
    std::vector<uint8_t> resized((size_t)tw * (size_t)th * 3ULL);
    if (cfg.is_glimmer) resize_lanczos_rgb(img.rgb.data(), img.width, img.height, resized.data(), tw, th);
    else resize_bicubic_rgb(img.rgb.data(), img.width, img.height, resized.data(), tw, th);

    out.width  = tw;
    out.height = th;
    out.grid_w = tw / cfg.patch_size;
    out.grid_h = th / cfg.patch_size;
    out.pw     = out.grid_w / cfg.spatial_merge_size;
    out.ph     = out.grid_h / cfg.spatial_merge_size;
    size_t hw  = (size_t)tw * (size_t)th;
    out.chw.resize(3ULL * hw);
    const float inv255 = 1.0f / 255.0f;
    for (int c = 0; c < 3; ++c) {
        float m = cfg.image_mean[c];
        float inv_s = (cfg.image_std[c] > 1e-8f) ? (1.0f / cfg.image_std[c]) : 1.0f;
        float* dst = out.chw.data() + (size_t)c * hw;
        for (size_t i = 0; i < hw; ++i) {
            dst[i] = ((float)resized[i * 3ULL + (size_t)c] * inv255 - m) * inv_s;
        }
    }
    return out;
}

// Extract flattened [N_patches, 3 * P * P] patches in exact Qwen3-VL (ty, tx, dy, dx) spatial-merge order.
// Matches mtmd_graph_qwen3vl::build() lines 19-28 and mtmd-subcontext.cpp lines 1164-1178.
static inline std::vector<float> extract_patches_merged_order(const VisionImageF32& img, int patch_size, int merge_size) {
    const int P = patch_size;
    const int K = 3 * P * P;
    const int N = img.n_patches();
    const size_t hw = (size_t)img.width * (size_t)img.height;
    std::vector<float> out((size_t)N * (size_t)K, 0.0f);
    int ptr = 0;
    for (int ty = 0; ty < img.ph; ++ty) {
        for (int tx = 0; tx < img.pw; ++tx) {
            for (int dy = 0; dy < merge_size; ++dy) {
                for (int dx = 0; dx < merge_size; ++dx) {
                    int py = ty * merge_size + dy;
                    int px = tx * merge_size + dx;
                    float* dst = out.data() + (size_t)ptr * (size_t)K;
                    for (int c = 0; c < 3; ++c) {
                        const float* ch = img.chw.data() + (size_t)c * hw;
                        for (int ky = 0; ky < P; ++ky) {
                            const float* srow = ch + (size_t)(py * P + ky) * (size_t)img.width + (size_t)(px * P);
                            std::memcpy(dst + (size_t)(c * P + ky) * (size_t)P, srow, (size_t)P * 4ULL);
                        }
                    }
                    ptr++;
                }
            }
        }
    }
    return out;
}

// Exact ViT 2D patch positions (y, x) in (ty, tx, dy, dx) spatial-merge order (mtmd-subcontext.cpp:1164-1178).
static inline std::vector<int32_t> build_vit_positions_yx(int pw, int ph, int merge_size = 2) {
    std::vector<int32_t> out;
    out.reserve((size_t)pw * (size_t)ph * (size_t)merge_size * (size_t)merge_size * 2ULL);
    for (int ty = 0; ty < ph; ++ty) {
        for (int tx = 0; tx < pw; ++tx) {
            for (int dy = 0; dy < merge_size; ++dy) {
                for (int dx = 0; dx < merge_size; ++dx) {
                    out.push_back(ty * merge_size + dy); // y
                    out.push_back(tx * merge_size + dx); // x
                }
            }
        }
    }
    return out;
}

// 2D bilinear interpolation of v.position_embd.weight with ALIGN_CORNERS=true (Qwen3-VL) or half-pixel centers
// with clamped edges (Muse Glimmer, ggml_interpolate BILINEAR),
// returned in exact (ty, tx, dy, dx) spatial-merge order ([N_patches, hidden_size]).
static inline std::vector<float> interpolate_pos_emb_bilinear(
        const float* src, int n_per_side, int hidden_size,
        int grid_w, int grid_h, int merge_size = 2, bool align_corners = true) {
    const int pw = grid_w / merge_size;
    const int ph = grid_h / merge_size;
    const int N  = grid_w * grid_h;
    std::vector<float> out((size_t)N * (size_t)hidden_size, 0.0f);
    int ptr = 0;
    for (int ty = 0; ty < ph; ++ty) {
        for (int tx = 0; tx < pw; ++tx) {
            for (int dy = 0; dy < merge_size; ++dy) {
                for (int dx = 0; dx < merge_size; ++dx) {
                    int y = ty * merge_size + dy;
                    int x = tx * merge_size + dx;
                    float* dst = out.data() + (size_t)ptr * (size_t)hidden_size;
                    if (grid_w == n_per_side && grid_h == n_per_side) {
                        std::memcpy(dst, src + (size_t)(y * n_per_side + x) * (size_t)hidden_size, (size_t)hidden_size * 4ULL);
                    } else {
                        double sx = (grid_w > 1) ? ((double)x * (double)(n_per_side - 1) / (double)(grid_w - 1)) : 0.0;
                        double sy = (grid_h > 1) ? ((double)y * (double)(n_per_side - 1) / (double)(grid_h - 1)) : 0.0;
                        if (!align_corners) {
                            sx = std::max(0.0, std::min(n_per_side - 1.0, (x + 0.5) * n_per_side / grid_w - 0.5));
                            sy = std::max(0.0, std::min(n_per_side - 1.0, (y + 0.5) * n_per_side / grid_h - 0.5));
                        }
                        int x0 = std::max(0, std::min(n_per_side - 1, (int)std::floor(sx)));
                        int y0 = std::max(0, std::min(n_per_side - 1, (int)std::floor(sy)));
                        int x1 = std::min(n_per_side - 1, x0 + 1);
                        int y1 = std::min(n_per_side - 1, y0 + 1);
                        float fx = (float)(sx - (double)x0);
                        float fy = (float)(sy - (double)y0);
                        float w00 = (1.0f - fx) * (1.0f - fy);
                        float w01 = fx          * (1.0f - fy);
                        float w10 = (1.0f - fx) * fy;
                        float w11 = fx          * fy;
                        const float* p00 = src + (size_t)(y0 * n_per_side + x0) * (size_t)hidden_size;
                        const float* p01 = src + (size_t)(y0 * n_per_side + x1) * (size_t)hidden_size;
                        const float* p10 = src + (size_t)(y1 * n_per_side + x0) * (size_t)hidden_size;
                        const float* p11 = src + (size_t)(y1 * n_per_side + x1) * (size_t)hidden_size;
                        for (int c = 0; c < hidden_size; ++c) {
                            dst[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                        }
                    }
                    ptr++;
                }
            }
        }
    }
    return out;
}

// Muse Glimmer encoder inputs. Merged 2x2 blocks are emitted window by window, so every attention window is one
// contiguous token range and the four patches of a merged token stay adjacent (window side is even).
struct GlimmerLayout {
    std::vector<int32_t> pos_hw;                       // [N, 2] RoPE positions (y, x), 1-indexed like the reference
    std::vector<int32_t> token_of;                     // [NT] raster index of each merged token in encoder order
    std::vector<std::pair<uint32_t, uint32_t>> windows; // (first patch, patch count)
};

static inline GlimmerLayout build_glimmer_layout(int pw, int ph, int merge_size, int window) {
    GlimmerLayout L;
    const int wm = window / merge_size; // window side in merged tokens
    for (int wy = 0; wy < ph; wy += wm) {
        for (int wx = 0; wx < pw; wx += wm) {
            const uint32_t first = (uint32_t)(L.pos_hw.size() / 2);
            for (int ty = wy; ty < std::min(ph, wy + wm); ++ty) {
                for (int tx = wx; tx < std::min(pw, wx + wm); ++tx) {
                    L.token_of.push_back(ty * pw + tx);
                    for (int dy = 0; dy < merge_size; ++dy) {
                        for (int dx = 0; dx < merge_size; ++dx) {
                            L.pos_hw.push_back(ty * merge_size + dy + 1);
                            L.pos_hw.push_back(tx * merge_size + dx + 1);
                        }
                    }
                }
            }
            L.windows.push_back({first, (uint32_t)(L.pos_hw.size() / 2) - first});
        }
    }
    return L;
}

// Reorder rows grouped per merged token from raster order into GlimmerLayout order.
static inline std::vector<float> permute_merged_tokens(const std::vector<float>& src, const std::vector<int32_t>& token_of) {
    std::vector<float> out(src.size());
    const size_t row = token_of.empty() ? 0 : src.size() / token_of.size();
    for (size_t i = 0; i < token_of.size(); ++i)
        std::memcpy(out.data() + i * row, src.data() + (size_t)token_of[i] * row, row * 4ULL);
    return out;
}

// Reference 2x2 spatial merge reorder helper (matches shaders/vit_ops.comp mode 6).
static inline std::vector<float> spatial_merge_2x2_ref(const float* src, int pw, int ph, int C, int m = 2) {
    const int grid_w = pw * m;
    const int grid_h = ph * m;
    const int m2 = m * m;
    std::vector<float> out((size_t)grid_w * (size_t)grid_h * (size_t)C, 0.0f);
    int ptr = 0;
    for (int ty = 0; ty < ph; ++ty) {
        for (int tx = 0; tx < pw; ++tx) {
            for (int dy = 0; dy < m; ++dy) {
                for (int dx = 0; dx < m; ++dx) {
                    int sp = (ty * m + dy) * grid_w + (tx * m + dx);
                    std::memcpy(out.data() + (size_t)ptr * (size_t)C, src + (size_t)sp * (size_t)C, (size_t)C * 4ULL);
                    ptr++;
                }
            }
        }
    }
    (void)m2;
    return out;
}

// Decoder M-RoPE (t, y, x) coordinate builder for Qwen3-VL / Qwen4-35B-A3B image chunk.
// Matches mtmd.cpp:5095 (MTMD_POS_TYPE_MROPE): t=pos_0, y=pos_0 + i/pw, x=pos_0 + i%pw, z=0; n_pos=max(pw, ph).
static inline std::vector<VisionTokenCoord> build_mrope_image_coords(int32_t pos_0, int pw, int ph) {
    std::vector<VisionTokenCoord> coords;
    coords.reserve((size_t)pw * (size_t)ph);
    for (int y = 0; y < ph; ++y) {
        for (int x = 0; x < pw; ++x) {
            coords.push_back({pos_0, pos_0 + y, pos_0 + x, 0});
        }
    }
    return coords;
}

// Strict RFC-4648 Base64 decoder (ignores ASCII whitespace, rejects invalid chars).
static inline bool base64_decode(const std::string& in, std::vector<uint8_t>& out) {
    out.clear();
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.reserve((in.size() * 3ULL) / 4ULL + 4ULL);
    uint32_t acc = 0;
    int bits = 0;
    bool pad_seen = false;
    for (unsigned char ch : in) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        int8_t v = T[ch];
        if (v == -2) { pad_seen = true; continue; }
        if (v < 0 || pad_seen) return false;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t)((acc >> bits) & 0xFFu));
        }
    }
    return !out.empty();
}

// Parse "data:image/<fmt>;base64,<payload>" URI safely.
static inline bool parse_data_image_uri(const std::string& uri, std::vector<uint8_t>& out_bytes,
                                        std::string& out_mime, std::string& err) {
    out_bytes.clear();
    out_mime.clear();
    if (uri.compare(0, 11, "data:image/") != 0) {
        err = "image_url must be a data:image/...;base64,... URI (remote URLs disabled)";
        return false;
    }
    size_t semi = uri.find(";base64,", 11);
    if (semi == std::string::npos) {
        err = "data URI missing ';base64,' marker";
        return false;
    }
    out_mime = uri.substr(5, semi - 5);
    std::string payload = uri.substr(semi + 8);
    if (payload.empty() || !base64_decode(payload, out_bytes)) {
        err = "Invalid base64 payload in data:image URI";
        return false;
    }
    return true;
}

// Parse OpenAI chat "messages" preserving image_url parts inline as ORO_IMAGE_MARKER.
static inline std::vector<std::pair<std::string, std::string>> parse_multimodal_messages(
        const std::string& body, std::vector<std::string>& out_image_uris) {
    out_image_uris.clear();
    std::vector<std::pair<std::string, std::string>> msgs;
    auto skip_ws = [&](size_t& p) {
        while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r')) ++p;
    };
    std::function<bool(size_t&, int)> skip_val = [&](size_t& p, int depth) -> bool {
        if (depth > 32) return false;
        skip_ws(p);
        if (p >= body.size()) return false;
        char c = body[p];
        if (c == '"') { std::string t; return BpeTokenizer::parse_json_str(body, p, t); }
        if (c == '{') {
            ++p; skip_ws(p);
            if (p < body.size() && body[p] == '}') { ++p; return true; }
            while (p < body.size()) {
                skip_ws(p); std::string k;
                if (!BpeTokenizer::parse_json_str(body, p, k)) return false;
                skip_ws(p); if (p >= body.size() || body[p] != ':') return false; ++p;
                if (!skip_val(p, depth + 1)) return false;
                skip_ws(p);
                if (p < body.size() && body[p] == ',') { ++p; continue; }
                if (p < body.size() && body[p] == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p; skip_ws(p);
            if (p < body.size() && body[p] == ']') { ++p; return true; }
            while (p < body.size()) {
                if (!skip_val(p, depth + 1)) return false;
                skip_ws(p);
                if (p < body.size() && body[p] == ',') { ++p; continue; }
                if (p < body.size() && body[p] == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (body.compare(p, 4, "true") == 0)  { p += 4; return true; }
        if (body.compare(p, 5, "false") == 0) { p += 5; return true; }
        if (body.compare(p, 4, "null") == 0)  { p += 4; return true; }
        size_t st = p;
        if (c == '-') ++p;
        while (p < body.size() && (body[p] >= '0' && body[p] <= '9')) ++p;
        if (p < body.size() && body[p] == '.') { ++p; while (p < body.size() && (body[p] >= '0' && body[p] <= '9')) ++p; }
        if (p < body.size() && (body[p] == 'e' || body[p] == 'E')) {
            ++p; if (p < body.size() && (body[p] == '+' || body[p] == '-')) ++p;
            while (p < body.size() && (body[p] >= '0' && body[p] <= '9')) ++p;
        }
        return p > st;
    };

    size_t p = 0;
    skip_ws(p);
    if (p >= body.size() || body[p] != '{') return msgs;
    ++p;
    size_t vp = std::string::npos;
    while (p < body.size()) {
        skip_ws(p);
        if (p < body.size() && body[p] == '}') break;
        std::string key;
        if (!BpeTokenizer::parse_json_str(body, p, key)) return msgs;
        skip_ws(p); if (p >= body.size() || body[p] != ':') return msgs; ++p; skip_ws(p);
        if (key == "messages") { vp = p; break; }
        if (!skip_val(p, 1)) return msgs;
        skip_ws(p); if (p < body.size() && body[p] == ',') ++p;
    }
    if (vp == std::string::npos || vp >= body.size() || body[vp] != '[') return msgs;
    p = vp + 1;
    while (p < body.size()) {
        skip_ws(p);
        if (p >= body.size() || body[p] == ']') break;
        if (body[p] == ',') { ++p; continue; }
        if (body[p] != '{') break;
        ++p;
        std::string role, content;
        bool has_role = false, has_content = false;
        while (p < body.size()) {
            skip_ws(p);
            if (p < body.size() && body[p] == '}') { ++p; break; }
            std::string key;
            if (!BpeTokenizer::parse_json_str(body, p, key)) return msgs;
            skip_ws(p); if (p >= body.size() || body[p] != ':') return msgs; ++p; skip_ws(p);
            if (key == "role" && p < body.size() && body[p] == '"') {
                if (!BpeTokenizer::parse_json_str(body, p, role)) return msgs;
                has_role = true;
            } else if (key == "content" && p < body.size() && body[p] == '"') {
                if (!BpeTokenizer::parse_json_str(body, p, content)) return msgs;
                has_content = true;
            } else if (key == "content" && p < body.size() && body[p] == '[') {
                ++p;
                std::string joined;
                while (p < body.size()) {
                    skip_ws(p);
                    if (p < body.size() && body[p] == ']') { ++p; break; }
                    if (body[p] == ',') { ++p; continue; }
                    if (body[p] == '{') {
                        ++p;
                        std::string part_type, part_text, part_img_url;
                        while (p < body.size()) {
                            skip_ws(p);
                            if (p < body.size() && body[p] == '}') { ++p; break; }
                            std::string pk;
                            if (!BpeTokenizer::parse_json_str(body, p, pk)) return msgs;
                            skip_ws(p); if (p >= body.size() || body[p] != ':') return msgs; ++p; skip_ws(p);
                            if (pk == "type" && p < body.size() && body[p] == '"') {
                                if (!BpeTokenizer::parse_json_str(body, p, part_type)) return msgs;
                            } else if (pk == "text" && p < body.size() && body[p] == '"') {
                                if (!BpeTokenizer::parse_json_str(body, p, part_text)) return msgs;
                            } else if (pk == "image_url" && p < body.size() && body[p] == '{') {
                                ++p;
                                while (p < body.size()) {
                                    skip_ws(p);
                                    if (p < body.size() && body[p] == '}') { ++p; break; }
                                    std::string uk;
                                    if (!BpeTokenizer::parse_json_str(body, p, uk)) return msgs;
                                    skip_ws(p); if (p >= body.size() || body[p] != ':') return msgs; ++p; skip_ws(p);
                                    if (uk == "url" && p < body.size() && body[p] == '"') {
                                        if (!BpeTokenizer::parse_json_str(body, p, part_img_url)) return msgs;
                                    } else {
                                        if (!skip_val(p, 3)) return msgs;
                                    }
                                    skip_ws(p); if (p < body.size() && body[p] == ',') ++p;
                                }
                            } else if (pk == "image_url" && p < body.size() && body[p] == '"') {
                                if (!BpeTokenizer::parse_json_str(body, p, part_img_url)) return msgs;
                            } else {
                                if (!skip_val(p, 2)) return msgs;
                            }
                            skip_ws(p); if (p < body.size() && body[p] == ',') ++p;
                        }
                        if (part_type == "text" && !part_text.empty()) {
                            if (!joined.empty()) joined.push_back('\n');
                            joined += part_text;
                        } else if ((part_type == "image_url" || part_type == "input_image") && !part_img_url.empty()) {
                            if (out_image_uris.size() < 8) {
                                out_image_uris.push_back(std::move(part_img_url));
                                joined += ORO_IMAGE_MARKER;
                            }
                        }
                    } else {
                        if (!skip_val(p, 2)) return msgs;
                    }
                }
                content = std::move(joined);
                has_content = true;
            } else {
                if (!skip_val(p, 1)) return msgs;
            }
            skip_ws(p); if (p < body.size() && body[p] == ',') ++p;
        }
        if (has_role && has_content) msgs.push_back({std::move(role), std::move(content)});
    }
    return msgs;
}

// Standalone multimodal prompt plan: expands ORO_IMAGE_MARKER / "<image>" into
// <|vision_start|> + N_tok * <|image_pad|> + <|vision_end|>, computes exact M-RoPE coords.
struct MultimodalPromptPlan {
    std::vector<int> tok_ids;
    std::vector<int> embd_slot;            // [seq_len]: -1 for text tokens, >=0 index into img_embd_flat
    std::vector<VisionTokenCoord> mrope;   // [seq_len]: (t, y, x, 0) per token
    std::vector<float> img_embd_flat;      // [total_img_tokens * proj_dim]
    int32_t mrope_pos_delta = 0;           // rope_pos_next - seq_len (added to decode step pos!)
    int total_img_tokens = 0;
};

static inline MultimodalPromptPlan build_multimodal_prompt_plan(
        const BpeTokenizer& tok,
        const ModelConfig& cfg,
        const std::string& formatted_chat,
        const std::vector<EncodedImage>& images,
        int proj_dim) {
    MultimodalPromptPlan plan;
    // Muse Glimmer: <|image_start|> + N_tok * <|patch|> + <|image_end|>, plain 1D decoder positions.
    const bool glimmer = tok.token_to_id("<|image_start|>") >= 0 && tok.token_to_id("<|patch|>") >= 0;
    const int tok_vs  = tok.token_to_id(glimmer ? "<|image_start|>" : "<|vision_start|>");
    const int tok_ve  = tok.token_to_id(glimmer ? "<|image_end|>" : "<|vision_end|>");
    const int tok_img = glimmer ? tok.token_to_id("<|patch|>")
                      : (cfg.image_token_id >= 0) ? cfg.image_token_id : tok.token_to_id("<|image_pad|>");

    // Split formatted_chat around ORO_IMAGE_MARKER (preferred) or "<image>".
    std::vector<std::string> text_parts;
    std::string marker = (formatted_chat.find(ORO_IMAGE_MARKER) != std::string::npos) ? ORO_IMAGE_MARKER : "<image>";
    size_t pos = 0;
    size_t img_used = 0;
    while (img_used < images.size()) {
        size_t hit = formatted_chat.find(marker, pos);
        if (hit == std::string::npos) break;
        text_parts.push_back(formatted_chat.substr(pos, hit - pos));
        pos = hit + marker.size();
        // The OpenAI parser joins content parts with '\n'; Glimmer's template puts nothing after an image.
        if (glimmer && pos < formatted_chat.size() && formatted_chat[pos] == '\n') ++pos;
        img_used++;
    }
    if (img_used == 0 && !images.empty()) {
        // No marker present: auto-insert images right after the first "<|im_start|>user\n" (or at start).
        size_t ins = 0;
        const std::string user_hdr = glimmer ? "<|start|>user<|message|>" : "<|im_start|>user\n";
        size_t um = formatted_chat.find(user_hdr);
        if (um != std::string::npos) ins = um + user_hdr.size();
        text_parts.push_back(formatted_chat.substr(0, ins));
        for (size_t k = 1; k < images.size(); ++k) text_parts.push_back("");
        text_parts.push_back(formatted_chat.substr(ins));
    } else {
        text_parts.push_back(formatted_chat.substr(pos));
        // If caller passed more images than markers, append remaining images before final text part.
        if (img_used < images.size()) {
            std::string tail = std::move(text_parts.back());
            text_parts.pop_back();
            for (size_t k = img_used; k < images.size(); ++k) text_parts.push_back("");
            text_parts.push_back(std::move(tail));
        }
    }

    int32_t rope_cursor = 0;
    int32_t img_slot_cursor = 0;
    auto push_text = [&](const std::string& seg) {
        if (seg.empty()) return;
        std::vector<int> ids = tok.encode(seg);
        for (int id : ids) {
            plan.tok_ids.push_back(id);
            plan.embd_slot.push_back(-1);
            plan.mrope.push_back({rope_cursor, rope_cursor, rope_cursor, 0});
            rope_cursor++;
        }
    };
    auto push_image = [&](const EncodedImage& im) {
        if (tok_vs >= 0) {
            plan.tok_ids.push_back(tok_vs);
            plan.embd_slot.push_back(-1);
            plan.mrope.push_back({rope_cursor, rope_cursor, rope_cursor, 0});
            rope_cursor++;
        }
        auto coords = build_mrope_image_coords(rope_cursor, im.pw, im.ph);
        if (glimmer) for (int k = 0; k < im.n_tokens; ++k) coords[k] = {rope_cursor + k, rope_cursor + k, rope_cursor + k, 0};
        for (int k = 0; k < im.n_tokens; ++k) {
            plan.tok_ids.push_back(tok_img >= 0 ? tok_img : 0);
            plan.embd_slot.push_back(img_slot_cursor++);
            plan.mrope.push_back(coords[k]);
        }
        plan.img_embd_flat.insert(plan.img_embd_flat.end(),
                                  im.embd.begin(),
                                  im.embd.begin() + (size_t)im.n_tokens * (size_t)proj_dim);
        plan.total_img_tokens += im.n_tokens;
        rope_cursor += glimmer ? im.n_tokens : std::max(im.pw, im.ph);
        if (tok_ve >= 0) {
            plan.tok_ids.push_back(tok_ve);
            plan.embd_slot.push_back(-1);
            plan.mrope.push_back({rope_cursor, rope_cursor, rope_cursor, 0});
            rope_cursor++;
        }
    };

    for (size_t i = 0; i < text_parts.size(); ++i) {
        push_text(text_parts[i]);
        if (i < images.size()) push_image(images[i]);
    }
    plan.mrope_pos_delta = rope_cursor - (int32_t)plan.tok_ids.size();
    return plan;
}

// Standalone GGUF v2/v3 parser & FMT_S8 packer for Qwen3-VL / Qwen4-35B-A3B / Muse Glimmer 1.5 mmproj files.
struct MmprojPackedWeights {
    Qwen3VLVisionConfig cfg;
    struct MatDesc { uint64_t off_q = 0, off_s = 0; int M = 0, K = 0; };
    struct LayerDesc {
        uint32_t ln1_w = 0, ln1_b = 0, ln2_w = 0, ln2_b = 0;
        uint32_t qkv_b = 0, out_b = 0, up_b = 0, down_b = 0;
        MatDesc qkv_w, out_w, up_w, down_w;
    };
    uint32_t patch_w_off = 0;    // [H_v, 3*P*P] FP32 (w0 + w1 temporal merge summed for still image)
    uint32_t patch_b_off = 0;    // [H_v] FP32
    uint32_t post_ln_w = 0, post_ln_b = 0;
    uint32_t mm0_b = 0, mm2_b = 0;
    MatDesc mm0_w, mm2_w;
    uint32_t pre_ln_w = 0, pre_ln_b = 0; // Muse Glimmer only
    MatDesc mm1_w;                       // Muse Glimmer only
    uint64_t layer_bytes = 0;            // s8_slab is n_layers equal-sized layer blocks, then the merger
    int pos_emb_per_side = 48;
    std::vector<float> pos_emb_table; // [pos_emb_per_side^2 * H_v] FP32 (CPU-interpolated per image size)
    std::vector<LayerDesc> layers;
    std::vector<uint8_t> s8_slab;
    std::vector<float> misc_f32;
};

static inline bool load_mmproj_gguf(const std::string& path, MmprojPackedWeights& out, std::string& err) {
    out = MmprojPackedWeights{};
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "Cannot open mmproj: " + path; return false; }
    auto rd_exact = [&](void* dst, size_t n) -> bool { return n == 0 || std::fread(dst, 1, n, f) == n; };
    auto rd_u32 = [&]() -> uint32_t { uint32_t v = 0; rd_exact(&v, 4); return v; };
    auto rd_u64 = [&]() -> uint64_t { uint64_t v = 0; rd_exact(&v, 8); return v; };
    auto rd_str = [&]() -> std::string {
        uint64_t n = rd_u64();
        if (n > 16ULL * 1024ULL * 1024ULL) return "";
        std::string s((size_t)n, '\0');
        if (n > 0) rd_exact(&s[0], (size_t)n);
        return s;
    };
    char magic[4]{};
    if (!rd_exact(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        std::fclose(f); err = "Invalid GGUF magic in mmproj: " + path; return false;
    }
    uint32_t ver = rd_u32();
    if (ver < 2 || ver > 3) {
        std::fclose(f); err = "Unsupported GGUF version in mmproj"; return false;
    }
    uint64_t n_tensors = rd_u64();
    uint64_t n_kv = rd_u64();

    std::unordered_map<std::string, std::string> kv_s;
    std::unordered_map<std::string, int64_t> kv_i;
    std::unordered_map<std::string, double> kv_f;
    std::unordered_map<std::string, std::vector<double>> kv_fa;
    std::unordered_map<std::string, std::vector<int64_t>> kv_ia;

    std::function<bool(uint32_t, const std::string&)> read_kv = [&](uint32_t vt, const std::string& k) -> bool {
        switch (vt) {
            case 0: { uint8_t v = 0; if (!rd_exact(&v, 1)) return false; kv_i[k] = v; return true; }
            case 1: { int8_t  v = 0; if (!rd_exact(&v, 1)) return false; kv_i[k] = v; return true; }
            case 2: { uint16_t v = 0; if (!rd_exact(&v, 2)) return false; kv_i[k] = v; return true; }
            case 3: { int16_t  v = 0; if (!rd_exact(&v, 2)) return false; kv_i[k] = v; return true; }
            case 4: { uint32_t v = 0; if (!rd_exact(&v, 4)) return false; kv_i[k] = v; return true; }
            case 5: { int32_t  v = 0; if (!rd_exact(&v, 4)) return false; kv_i[k] = v; return true; }
            case 6: { float    v = 0; if (!rd_exact(&v, 4)) return false; kv_f[k] = v; return true; }
            case 7: { uint8_t  v = 0; if (!rd_exact(&v, 1)) return false; kv_i[k] = (v != 0 ? 1 : 0); return true; }
            case 8: { kv_s[k] = rd_str(); return true; }
            case 10: { uint64_t v = 0; if (!rd_exact(&v, 8)) return false; kv_i[k] = (int64_t)v; return true; }
            case 11: { int64_t  v = 0; if (!rd_exact(&v, 8)) return false; kv_i[k] = v; return true; }
            case 12: { double   v = 0; if (!rd_exact(&v, 8)) return false; kv_f[k] = v; return true; }
            case 9: {
                uint32_t et = rd_u32();
                uint64_t cnt = rd_u64();
                if (cnt > 65536ULL) return false;
                if (et == 6) {
                    std::vector<double> a((size_t)cnt);
                    for (uint64_t i = 0; i < cnt; ++i) { float v = 0; if (!rd_exact(&v, 4)) return false; a[i] = v; }
                    kv_fa[k] = std::move(a);
                } else if (et == 12) {
                    std::vector<double> a((size_t)cnt);
                    for (uint64_t i = 0; i < cnt; ++i) { double v = 0; if (!rd_exact(&v, 8)) return false; a[i] = v; }
                    kv_fa[k] = std::move(a);
                } else if (et == 7 || et == 0 || et == 1) {
                    std::vector<int64_t> a((size_t)cnt);
                    for (uint64_t i = 0; i < cnt; ++i) { uint8_t v = 0; if (!rd_exact(&v, 1)) return false; a[i] = (et == 1) ? (int8_t)v : v; }
                    kv_ia[k] = std::move(a);
                } else if (et == 8) {
                    for (uint64_t i = 0; i < cnt; ++i) (void)rd_str();
                } else {
                    size_t es = (et == 2 || et == 3) ? 2 : (et == 4 || et == 5) ? 4 : (et == 10 || et == 11) ? 8 : 0;
                    if (es == 0) return false;
                    std::vector<uint8_t> tmp(es);
                    for (uint64_t i = 0; i < cnt; ++i) if (!rd_exact(tmp.data(), es)) return false;
                }
                return true;
            }
            default: return false;
        }
    };

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string k = rd_str();
        uint32_t vt = rd_u32();
        if (!read_kv(vt, k)) { std::fclose(f); err = "Malformed GGUF KV in mmproj: " + k; return false; }
    }

    struct TInfo { std::string name; uint32_t nd = 0; uint64_t d[4]{1,1,1,1}; uint32_t type = 0; uint64_t off = 0; };
    std::unordered_map<std::string, TInfo> tensors;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TInfo t;
        t.name = rd_str();
        t.nd = rd_u32();
        if (t.nd > 4) { std::fclose(f); err = "Tensor ndims > 4 in mmproj"; return false; }
        for (uint32_t j = 0; j < t.nd; ++j) t.d[j] = rd_u64();
        t.type = rd_u32();
        t.off  = rd_u64();
        tensors[t.name] = t;
    }

    int64_t align = 32;
    if (auto it = kv_i.find("general.alignment"); it != kv_i.end() && it->second > 0) align = it->second;
#ifdef _WIN32
    uint64_t cur_pos = (uint64_t)_ftelli64(f);
#else
    uint64_t cur_pos = (uint64_t)ftello(f);
#endif
    uint64_t data_base = ((cur_pos + (uint64_t)align - 1ULL) / (uint64_t)align) * (uint64_t)align;

    auto& cfg = out.cfg;
    if (auto it = kv_s.find("clip.projector_type"); it != kv_s.end()) cfg.projector_type = it->second;
    else if (auto iv = kv_s.find("clip.vision.projector_type"); iv != kv_s.end()) cfg.projector_type = iv->second;
    cfg.is_glimmer = (cfg.projector_type == "muse-glimmer-1.5");
    if (cfg.projector_type != "qwen3vl_merger" && !cfg.is_glimmer) {
        std::fclose(f);
        err = "Unsupported mmproj projector_type: " + cfg.projector_type + " (expected qwen3vl_merger or muse-glimmer-1.5)";
        return false;
    }
    auto gi = [&](const char* k, int def) { auto it = kv_i.find(k); return it != kv_i.end() ? (int)it->second : def; };
    auto gf = [&](const char* k, float def) { auto it = kv_f.find(k); return it != kv_f.end() ? (float)it->second : def; };
    cfg.proj_dim           = gi("clip.vision.projection_dim", 2048);
    cfg.image_size         = gi("clip.vision.image_size", 768);
    cfg.patch_size         = gi("clip.vision.patch_size", 16);
    cfg.hidden_size        = gi("clip.vision.embedding_length", 1152);
    cfg.ffn_dim            = gi("clip.vision.feed_forward_length", 4304);
    cfg.ffn_pad            = ((cfg.ffn_dim + 127) / 128) * 128;
    cfg.n_layers           = gi("clip.vision.block_count", 27);
    cfg.n_head             = gi("clip.vision.attention.head_count", 16);
    cfg.d_head             = (cfg.n_head > 0) ? (cfg.hidden_size / cfg.n_head) : 72;
    cfg.spatial_merge_size = gi("clip.vision.spatial_merge_size", 2);
    cfg.ln_eps             = gf("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    cfg.use_gelu           = gi("clip.use_gelu", 1) != 0;
    if (auto it = kv_fa.find("clip.vision.image_mean"); it != kv_fa.end() && it->second.size() >= 3) {
        for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)it->second[c];
    }
    if (auto it = kv_fa.find("clip.vision.image_std"); it != kv_fa.end() && it->second.size() >= 3) {
        for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)it->second[c];
    }
    if (auto it = kv_ia.find("clip.vision.is_deepstack_layers"); it != kv_ia.end()) {
        for (int64_t v : it->second) cfg.is_deepstack_layers.push_back(v ? 1 : 0);
    }
    if (const char* em = std::getenv("OROCHI_VISION_MAX_TOKENS")) {
        cfg.max_tokens = std::max(64, std::min(4096, std::atoi(em)));
    }
    if (cfg.hidden_size <= 0 || (cfg.hidden_size % 128) != 0 || cfg.d_head <= 0 || cfg.d_head > 128 || (cfg.d_head % 4) != 0) {
        std::fclose(f);
        err = "Unsupported ViT geometry in mmproj";
        return false;
    }

    auto read_tensor_f32 = [&](const std::string& name, std::vector<float>& dst, int64_t expected_elems = -1) -> bool {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "Missing tensor in mmproj: " + name; return false; }
        const TInfo& t = it->second;
        int64_t ne = 1;
        for (uint32_t j = 0; j < t.nd; ++j) ne *= (int64_t)t.d[j];
        if (expected_elems >= 0 && ne != expected_elems) {
            err = "Shape mismatch for " + name;
            return false;
        }
        dst.resize((size_t)ne);
#ifdef _WIN32
        if (_fseeki64(f, (int64_t)(data_base + t.off), SEEK_SET) != 0) return false;
#else
        if (fseeko(f, (off_t)(data_base + t.off), SEEK_SET) != 0) return false;
#endif
        if (t.type == 0) { // F32
            return rd_exact(dst.data(), (size_t)ne * 4ULL);
        } else if (t.type == 30) { // BF16
            std::vector<uint16_t> tmp((size_t)ne);
            if (!rd_exact(tmp.data(), (size_t)ne * 2ULL)) return false;
            for (int64_t i = 0; i < ne; ++i) dst[i] = bf16_to_f32(tmp[i]);
            return true;
        } else if (t.type == 1) { // F16
            std::vector<uint16_t> tmp((size_t)ne);
            if (!rd_exact(tmp.data(), (size_t)ne * 2ULL)) return false;
            for (int64_t i = 0; i < ne; ++i) dst[i] = fp16_to_f32(tmp[i]);
            return true;
        } else if (t.type == 8 && (ne % 32) == 0) { // Q8_0
            size_t nb = (size_t)ne / 32ULL;
            std::vector<uint8_t> tmp(nb * 34ULL);
            if (!rd_exact(tmp.data(), tmp.size())) return false;
            for (size_t b = 0; b < nb; ++b) {
                uint16_t dh = 0; std::memcpy(&dh, tmp.data() + b * 34ULL, 2);
                float d = fp16_to_f32(dh);
                const int8_t* qs = (const int8_t*)(tmp.data() + b * 34ULL + 2);
                for (int j = 0; j < 32; ++j) dst[b * 32ULL + j] = d * (float)qs[j];
            }
            return true;
        }
        if (t.type == 3 && (ne % 32) == 0) { // Q4_1: fp16 scale, fp16 min, 32 unsigned nibbles (low 16 first)
            const size_t nb = (size_t)ne / 32ULL;
            std::vector<uint8_t> tmp(nb * 20ULL);
            if (!rd_exact(tmp.data(), tmp.size())) return false;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = tmp.data() + b * 20ULL;
                uint16_t dh[2]; std::memcpy(dh, bp, 4);
                const float d = fp16_to_f32(dh[0]), m = fp16_to_f32(dh[1]);
                for (int j = 0; j < 16; ++j) {
                    dst[b * 32ULL + j]      = d * (float)(bp[4 + j] & 15) + m;
                    dst[b * 32ULL + 16 + j] = d * (float)(bp[4 + j] >> 4) + m;
                }
            }
            return true;
        }
        err = "Unsupported dtype " + std::to_string(t.type) + " for " + name;
        return false;
    };

    auto alloc_misc = [&](const std::vector<float>& v) -> uint32_t {
        uint32_t off = (uint32_t)out.misc_f32.size();
        out.misc_f32.insert(out.misc_f32.end(), v.begin(), v.end());
        return off;
    };

    const int H = cfg.hidden_size;
    const int F = cfg.ffn_dim;
    const int FP = cfg.ffn_pad;
    const int Kpatch = 3 * cfg.patch_size * cfg.patch_size;
    const int Mdim = H * cfg.spatial_merge_size * cfg.spatial_merge_size; // 4608

    // Temporal merge patch embedding: sum w0 + w1 for single still image.
    {
        std::vector<float> pw0, pw1, pb;
        if (!read_tensor_f32("v.patch_embd.weight", pw0, (int64_t)H * Kpatch) ||
            (!cfg.is_glimmer && !read_tensor_f32("v.patch_embd.bias", pb, H))) {
            std::fclose(f); return false;
        }
        pb.resize(H, 0.0f); // Muse Glimmer has no patch bias
        if (tensors.count("v.patch_embd.weight.1")) {
            if (!read_tensor_f32("v.patch_embd.weight.1", pw1, (int64_t)H * Kpatch)) {
                std::fclose(f); return false;
            }
            for (size_t i = 0; i < pw0.size(); ++i) pw0[i] += pw1[i];
        }
        out.patch_w_off = alloc_misc(pw0);
        out.patch_b_off = alloc_misc(pb);
    }

    // Position embedding table [n_per_side^2, H]
    {
        auto it = tensors.find("v.position_embd.weight");
        if (it == tensors.end()) { std::fclose(f); err = "Missing v.position_embd.weight"; return false; }
        int n_pos = (int)it->second.d[1];
        int side = (int)std::lrint(std::sqrt((double)n_pos));
        if (side * side != n_pos || (int)it->second.d[0] != H) {
            std::fclose(f); err = "Invalid v.position_embd.weight shape"; return false;
        }
        out.pos_emb_per_side = side;
        if (cfg.is_glimmer) {
            cfg.window = side;
            if (side % cfg.spatial_merge_size != 0) { std::fclose(f); err = "Unsupported window size in mmproj"; return false; }
        }
        if (!read_tensor_f32("v.position_embd.weight", out.pos_emb_table, (int64_t)n_pos * H)) {
            std::fclose(f); return false;
        }
    }

    // Pre-size FMT_S8 slab cleanly (all matrix K padded to multiple of 128 for gemm_s8_idp!).
    uint64_t tot_s8 = 0;
    for (int il = 0; il < cfg.n_layers; ++il) {
        tot_s8 += s8_mat_bytes(3 * H, H); // attn_qkv
        tot_s8 += s8_mat_bytes(H, H);     // attn_out
        tot_s8 += s8_mat_bytes(FP, H);    // ffn_up (rows padded F -> FP)
        tot_s8 += s8_mat_bytes(H, FP);    // ffn_down (cols padded F -> FP)
    }
    out.layer_bytes = (cfg.n_layers > 0) ? tot_s8 / (uint64_t)cfg.n_layers : 0;
    int mm_hidden = Mdim;
    if (cfg.is_glimmer) {
        auto it = tensors.find("mm.1.weight");
        if (it == tensors.end()) { std::fclose(f); err = "Missing tensor in mmproj: mm.1.weight"; return false; }
        mm_hidden = (int)it->second.d[0];
        if (mm_hidden <= 0 || (mm_hidden % 128) != 0) { std::fclose(f); err = "Unsupported adapter width in mmproj"; return false; }
        tot_s8 += s8_mat_bytes(mm_hidden, mm_hidden); // mm.1
    }
    tot_s8 += s8_mat_bytes(mm_hidden, Mdim);         // mm.0
    tot_s8 += s8_mat_bytes(cfg.proj_dim, mm_hidden); // mm.2
    out.s8_slab.assign(std::max<uint64_t>(256ULL, tot_s8), 0);
    uint64_t cur_s8 = 0;

    auto pack_s8_floats = [&](const std::vector<float>& wf, int M_src, int K_src, int M_pad, int K_pad,
                              MmprojPackedWeights::MatDesc& dst) {
        uint64_t qb = s8_q_bytes(M_pad, K_pad);
        uint64_t sb = s8_scale_bytes(M_pad, K_pad);
        dst.off_q = cur_s8;
        dst.off_s = cur_s8 + qb;
        dst.M = M_pad;
        dst.K = K_pad;
        cur_s8 += qb + sb;

        int8_t*   q_ptr = (int8_t*)(out.s8_slab.data() + dst.off_q);
        uint16_t* s_ptr = (uint16_t*)(out.s8_slab.data() + dst.off_s);
        size_t s_str = s8_row_s16_stride(K_pad);
        std::vector<float> row_pad(K_pad, 0.0f);
        for (int r = 0; r < M_src; ++r) {
            std::memcpy(row_pad.data(), wf.data() + (size_t)r * (size_t)K_src, (size_t)K_src * 4ULL);
            if (K_pad > K_src) std::fill(row_pad.begin() + K_src, row_pad.end(), 0.0f);
            int8_t*   rq = q_ptr + (size_t)r * (size_t)K_pad;
            uint16_t* rs = s_ptr + (size_t)r * s_str;
            for (int g = 0; g < (K_pad >> 5); ++g) {
                quant32_s8(row_pad.data() + (g << 5), rq + (g << 5), rs + g);
            }
        }
    };
    auto pack_s8_matrix = [&](const std::string& name, int M_src, int K_src, int M_pad, int K_pad,
                              MmprojPackedWeights::MatDesc& dst) -> bool {
        std::vector<float> wf;
        if (!read_tensor_f32(name, wf, (int64_t)M_src * K_src)) return false;
        pack_s8_floats(wf, M_src, K_src, M_pad, K_pad, dst);
        return true;
    };
    // Muse Glimmer stores q/k/v separately: concatenate them into the fused layout the attention shader reads.
    auto read_qkv = [&](const std::string& bp, const char* suffix, int64_t n_each, std::vector<float>& dst) -> bool {
        dst.clear();
        std::vector<float> part;
        for (const char* q : {"attn_q.", "attn_k.", "attn_v."}) {
            if (!read_tensor_f32(bp + q + suffix, part, n_each)) return false;
            dst.insert(dst.end(), part.begin(), part.end());
        }
        return true;
    };

    out.layers.resize(cfg.n_layers);
    for (int il = 0; il < cfg.n_layers; ++il) {
        std::string bp = "v.blk." + std::to_string(il) + ".";
        auto& L = out.layers[il];
        std::vector<float> tmp;
        if (!read_tensor_f32(bp + "ln1.weight", tmp, H))      { std::fclose(f); return false; } L.ln1_w  = alloc_misc(tmp);
        if (!read_tensor_f32(bp + "ln1.bias", tmp, H))        { std::fclose(f); return false; } L.ln1_b  = alloc_misc(tmp);
        if (!read_tensor_f32(bp + "ln2.weight", tmp, H))      { std::fclose(f); return false; } L.ln2_w  = alloc_misc(tmp);
        if (!read_tensor_f32(bp + "ln2.bias", tmp, H))        { std::fclose(f); return false; } L.ln2_b  = alloc_misc(tmp);
        if (!(cfg.is_glimmer ? read_qkv(bp, "bias", H, tmp)
                             : read_tensor_f32(bp + "attn_qkv.bias", tmp, 3*H))) { std::fclose(f); return false; } L.qkv_b = alloc_misc(tmp);
        if (!read_tensor_f32(bp + "attn_out.bias", tmp, H))   { std::fclose(f); return false; } L.out_b  = alloc_misc(tmp);
        if (!read_tensor_f32(bp + "ffn_up.bias", tmp, F))     { std::fclose(f); return false; } L.up_b   = alloc_misc(tmp);
        if (!read_tensor_f32(bp + "ffn_down.bias", tmp, H))   { std::fclose(f); return false; } L.down_b = alloc_misc(tmp);

        if (cfg.is_glimmer) {
            if (!read_qkv(bp, "weight", (int64_t)H * H, tmp)) { std::fclose(f); return false; }
            pack_s8_floats(tmp, 3*H, H, 3*H, H, L.qkv_w);
        } else if (!pack_s8_matrix(bp + "attn_qkv.weight", 3*H, H, 3*H, H, L.qkv_w)) {
            std::fclose(f); return false;
        }
        if (!pack_s8_matrix(bp + "attn_out.weight", H, H, H, H, L.out_w) ||
            !pack_s8_matrix(bp + "ffn_up.weight", F, H, FP, H, L.up_w) ||
            !pack_s8_matrix(bp + "ffn_down.weight", H, F, H, FP, L.down_w)) {
            std::fclose(f); return false;
        }
    }

    std::vector<float> tmp;
    if (!read_tensor_f32("v.post_ln.weight", tmp, H))      { std::fclose(f); return false; } out.post_ln_w = alloc_misc(tmp);
    if (!read_tensor_f32("v.post_ln.bias", tmp, H))        { std::fclose(f); return false; } out.post_ln_b = alloc_misc(tmp);
    if (cfg.is_glimmer) {
        if (!read_tensor_f32("v.pre_ln.weight", tmp, H))   { std::fclose(f); return false; } out.pre_ln_w = alloc_misc(tmp);
        if (!read_tensor_f32("v.pre_ln.bias", tmp, H))     { std::fclose(f); return false; } out.pre_ln_b = alloc_misc(tmp);
        // The adapter has no biases: one shared zero vector feeds the bias+GELU shader.
        out.mm0_b = out.mm2_b = alloc_misc(std::vector<float>((size_t)std::max(mm_hidden, cfg.proj_dim), 0.0f));
        // Pixel shuffle is channel-major (input c*4+s) while encoder rows are patch-major (s*H+c): permute mm.0 columns.
        const int m2 = cfg.spatial_merge_size * cfg.spatial_merge_size;
        if (!read_tensor_f32("mm.0.weight", tmp, (int64_t)mm_hidden * Mdim)) { std::fclose(f); return false; }
        std::vector<float> w0(tmp.size());
        for (int r = 0; r < mm_hidden; ++r) {
            const float* src = tmp.data() + (size_t)r * (size_t)Mdim;
            float* dst = w0.data() + (size_t)r * (size_t)Mdim;
            for (int c = 0; c < H; ++c)
                for (int sub = 0; sub < m2; ++sub) dst[sub * H + c] = src[c * m2 + sub];
        }
        pack_s8_floats(w0, mm_hidden, Mdim, mm_hidden, Mdim, out.mm0_w);
        const bool ok = pack_s8_matrix("mm.1.weight", mm_hidden, mm_hidden, mm_hidden, mm_hidden, out.mm1_w) &&
                        pack_s8_matrix("mm.2.weight", cfg.proj_dim, mm_hidden, cfg.proj_dim, mm_hidden, out.mm2_w);
        std::fclose(f);
        return ok;
    }
    if (!read_tensor_f32("mm.0.bias", tmp, Mdim))          { std::fclose(f); return false; } out.mm0_b     = alloc_misc(tmp);
    if (!read_tensor_f32("mm.2.bias", tmp, cfg.proj_dim))  { std::fclose(f); return false; } out.mm2_b     = alloc_misc(tmp);
    if (!pack_s8_matrix("mm.0.weight", Mdim, Mdim, Mdim, Mdim, out.mm0_w) ||
        !pack_s8_matrix("mm.2.weight", cfg.proj_dim, Mdim, cfg.proj_dim, Mdim, out.mm2_w)) {
        std::fclose(f); return false;
    }

    std::fclose(f);
    return true;
}

} // namespace vision
} // namespace orochi
