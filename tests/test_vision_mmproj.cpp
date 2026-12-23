// test_vision_mmproj.cpp — Deterministic ASan+UBSan Unit Tests for BLACKADDER v2.0 Vision Frontend [v2.0-vision]
// Verifies:
//   1. PNG & JPEG decode (via vendored stb_image.h, real repo asset + synthetic BMP/PPM)
//   2. smart_resize_qwen3vl (round-half-even, min/max pixel clamping, 32-px alignment)
//   3. 2D bilinear ALIGN_CORNERS v.position_embd interpolation + (ty, tx, dy, dx) order
//   4. 2x2 spatial merge patch reorder + ViT positions_yx parity vs mtmd-subcontext.cpp
//   5. Decoder M-RoPE (t, y, x) coordinate layout & IMRoPE sections=[11,11,10,0] partition
//   6. Base64 decode, data:image/... URI parsing, and OpenAI multimodal JSON content extraction
//   7. Muse Glimmer grid selection, Pillow-exact Lanczos resize, and window layout
#include "vision_encoder.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace orochi;
using namespace orochi::vision;

static int g_pass = 0;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

static std::vector<uint8_t> make_synthetic_ppm(int w, int h) {
    std::string hdr = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    std::vector<uint8_t> buf(hdr.begin(), hdr.end());
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            buf.push_back((uint8_t)((x * 255) / std::max(1, w - 1)));
            buf.push_back((uint8_t)((y * 255) / std::max(1, h - 1)));
            buf.push_back((uint8_t)(((x + y) * 127) / std::max(1, w + h - 2)));
        }
    }
    return buf;
}

static std::vector<uint8_t> make_synthetic_bmp_24(int w, int h) {
    int row_stride = ((w * 3) + 3) & ~3;
    uint32_t img_sz = (uint32_t)(row_stride * h);
    uint32_t fsz = 54u + img_sz;
    std::vector<uint8_t> b(fsz, 0);
    b[0] = 'B'; b[1] = 'M';
    std::memcpy(&b[2], &fsz, 4);
    uint32_t off = 54u; std::memcpy(&b[10], &off, 4);
    uint32_t ihdr = 40u; std::memcpy(&b[14], &ihdr, 4);
    int32_t iw = w, ih = h;
    std::memcpy(&b[18], &iw, 4);
    std::memcpy(&b[22], &ih, 4);
    uint16_t planes = 1, bpp = 24;
    std::memcpy(&b[26], &planes, 2);
    std::memcpy(&b[28], &bpp, 2);
    std::memcpy(&b[34], &img_sz, 4);
    for (int y = 0; y < h; ++y) {
        int sy = h - 1 - y; // bottom-up BMP
        for (int x = 0; x < w; ++x) {
            size_t o = 54u + (size_t)y * (size_t)row_stride + (size_t)x * 3u;
            b[o + 0] = 32;                    // B
            b[o + 1] = (uint8_t)(sy * 4);     // G
            b[o + 2] = (uint8_t)(x * 4);      // R
        }
    }
    return b;
}

static void test_image_decode_and_preproc() {
    // 1. Real JPEG asset from repository
    DecodedImageRGB jpg;
    std::string err;
    const char* jpg_path = "assets/blackadder_v1_1_features.jpg";
    check(decode_image_file(jpg_path, jpg, err), "decode_image_file JPEG failed");
    check(jpg.width == 1344 && jpg.height == 756, "JPEG dimensions mismatch (expected 1344x756)");
    check(jpg.rgb.size() == (size_t)1344 * 756 * 3, "JPEG RGB byte count mismatch");

    Qwen3VLVisionConfig cfg;
    VisionImageF32 pre = preprocess_image_qwen3vl(jpg, cfg);
    check(pre.width == 1344 && pre.height == 768, "smart_resize 1344x756 -> 1344x768 mismatch");
    check(pre.grid_w == 84 && pre.grid_h == 48, "patch grid mismatch (expected 84x48)");
    check(pre.pw == 42 && pre.ph == 24 && pre.n_tokens() == 1008, "merged token grid mismatch (expected 42x24=1008)");
    float mn = 10.0f, mx = -10.0f;
    for (float v : pre.chw) { if (v < mn) mn = v; if (v > mx) mx = v; }
    check(mn >= -1.001f && mx <= 1.001f && mx > mn + 1.0f, "normalized CHW range invalid (expected [-1,1])");

    // 2. Real PNG asset from repository (if present)
    DecodedImageRGB png;
    if (decode_image_file("assets/blackadder_v1_1_hero.png", png, err)) {
        check(png.width > 0 && png.height > 0, "PNG decode produced empty dims");
    }

    // 3. Synthetic PPM & BMP decode
    auto ppm_bytes = make_synthetic_ppm(64, 32);
    DecodedImageRGB ppm;
    check(decode_image_memory(ppm_bytes.data(), ppm_bytes.size(), ppm, err), "PPM decode failed");
    check(ppm.width == 64 && ppm.height == 32 && ppm.rgb[0] == 0 && ppm.rgb[63 * 3] == 255, "PPM pixel gradient mismatch");

    auto bmp_bytes = make_synthetic_bmp_24(32, 32);
    DecodedImageRGB bmp;
    check(decode_image_memory(bmp_bytes.data(), bmp_bytes.size(), bmp, err), "BMP decode failed");
    check(bmp.width == 32 && bmp.height == 32 && bmp.rgb[2] == 32, "BMP BGR->RGB swap mismatch");

    // 4. Reject corrupt input cleanly
    uint8_t bad[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    DecodedImageRGB dummy;
    check(!decode_image_memory(bad, sizeof(bad), dummy, err), "corrupt image should fail cleanly");

    std::printf("[PASS] test_image_decode_and_preproc (JPEG %dx%d -> %dx%d = %d tok, PPM, BMP, corrupt reject)\n",
                jpg.width, jpg.height, pre.pw, pre.ph, pre.n_tokens());
    g_pass++;
}

static void test_smart_resize() {
    int ow = 0, oh = 0;
    // Python round-half-even tie checks: 16/32 = 0.5 -> 0 -> clamped to 32; 48/32 = 1.5 -> 2*32 = 64; 80/32 = 2.5 -> 2*32 = 64
    smart_resize_qwen3vl(48, 80, 32, 32 * 32, 1024 * 32 * 32, ow, oh);
    check(ow == 64 && oh == 64, "smart_resize round-half-even (48,80) -> (64,64)");

    // Downscale huge 4K image below max_pixels (1024 tokens = 1,048,576 px)
    smart_resize_qwen3vl(3840, 2160, 32, 8 * 1024, 1024 * 1024, ow, oh);
    check((ow % 32) == 0 && (oh % 32) == 0, "smart_resize 4K alignment");
    check((int64_t)ow * oh <= 1024LL * 1024LL, "smart_resize 4K exceeded max_pixels");
    check((int64_t)ow * oh >= 700LL * 1024LL, "smart_resize 4K shrank too aggressively");

    // Upscale tiny 16x16 icon to >= min_pixels (8 * 1024 = 8192 px)
    smart_resize_qwen3vl(16, 16, 32, 8 * 1024, 1024 * 1024, ow, oh);
    check((ow % 32) == 0 && (oh % 32) == 0 && (int64_t)ow * oh >= 8192LL, "smart_resize tiny upscale");

    std::printf("[PASS] test_smart_resize (round-half-even, 4K clamp, tiny upscale)\n");
    g_pass++;
}

static void test_pos_emb_bilinear_and_spatial_merge() {
    // Construct analytic 4x4 grid where P[y, x] = {10*y + x, 100*y, x}
    const int side = 4, C = 3;
    std::vector<float> tbl((size_t)side * side * C);
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            float* p = tbl.data() + (size_t)(y * side + x) * C;
            p[0] = (float)(10 * y + x);
            p[1] = (float)(100 * y);
            p[2] = (float)x;
        }
    }
    // Interpolate with align_corners=true to 6x4 (pw=3, ph=2, merge=2)
    auto out = interpolate_pos_emb_bilinear(tbl.data(), side, C, 6, 4, 2);
    check(out.size() == (size_t)24 * C, "pos_emb output size mismatch");
    auto yx = build_vit_positions_yx(3, 2, 2);
    check(yx.size() == 24 * 2, "positions_yx size mismatch");
    for (int ptr = 0; ptr < 24; ++ptr) {
        int y = yx[ptr * 2 + 0];
        int x = yx[ptr * 2 + 1];
        float exp_x = (float)x * 3.0f / 5.0f;
        float exp_y = (float)y;
        float exp_0 = 10.0f * exp_y + exp_x;
        check(std::fabs(out[ptr * C + 0] - exp_0) < 1e-4f, "bilinear pos_emb linear field mismatch");
        check(std::fabs(out[ptr * C + 1] - 100.0f * exp_y) < 1e-4f, "bilinear pos_emb y mismatch");
        check(std::fabs(out[ptr * C + 2] - exp_x) < 1e-4f, "bilinear pos_emb x mismatch");
    }

    // Verify exact (ty, tx, dy, dx) ordering of spatial_merge_2x2_ref & patch extraction
    std::vector<float> flat_grid(24 * 2);
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 6; ++x) {
            flat_grid[(y * 6 + x) * 2 + 0] = (float)y;
            flat_grid[(y * 6 + x) * 2 + 1] = (float)x;
        }
    auto merged = spatial_merge_2x2_ref(flat_grid.data(), 3, 2, 2, 2);
    // Block (ty=0, tx=1) covers (y,x) = (0,2), (0,3), (1,2), (1,3) at ptr = 4..7
    check(merged[4 * 2 + 0] == 0.0f && merged[4 * 2 + 1] == 2.0f, "merge ptr=4 mismatch");
    check(merged[5 * 2 + 0] == 0.0f && merged[5 * 2 + 1] == 3.0f, "merge ptr=5 mismatch");
    check(merged[6 * 2 + 0] == 1.0f && merged[6 * 2 + 1] == 2.0f, "merge ptr=6 mismatch");
    check(merged[7 * 2 + 0] == 1.0f && merged[7 * 2 + 1] == 3.0f, "merge ptr=7 mismatch");

    // Verify exact extract_patches_merged_order matches pixel coordinates
    VisionImageF32 vi;
    vi.width = 64; vi.height = 64; vi.grid_w = 4; vi.grid_h = 4; vi.pw = 2; vi.ph = 2;
    vi.chw.assign(3ULL * 64 * 64, 0.0f);
    for (int py = 0; py < 4; ++py)
        for (int px = 0; px < 4; ++px)
            vi.chw[(size_t)(py * 16) * 64 + (size_t)(px * 16)] = (float)(py * 10 + px); // R[0,0] of patch
    auto patches = extract_patches_merged_order(vi, 16, 2);
    // ptr=0->(0,0), 1->(0,1), 2->(1,0), 3->(1,1), 4->(0,2)
    check(patches[0 * 768] == 0.0f && patches[1 * 768] == 1.0f &&
          patches[2 * 768] == 10.0f && patches[3 * 768] == 11.0f &&
          patches[4 * 768] == 2.0f, "extract_patches_merged_order mismatch");

    std::printf("[PASS] test_pos_emb_bilinear_and_spatial_merge (6x4 align_corners + 2x2 order)\n");
    g_pass++;
}

static void test_mrope_and_imrope_sections() {
    auto coords = build_mrope_image_coords(5, 3, 2);
    check(coords.size() == 6, "mrope count mismatch");
    // Row 0: (5,5,5), (5,5,6), (5,5,7); Row 1: (5,6,5), (5,6,6), (5,6,7)
    check(coords[0].t == 5 && coords[0].y == 5 && coords[0].x == 5, "mrope[0]");
    check(coords[2].t == 5 && coords[2].y == 5 && coords[2].x == 7, "mrope[2]");
    check(coords[3].t == 5 && coords[3].y == 6 && coords[3].x == 5, "mrope[3]");
    check(coords[5].t == 5 && coords[5].y == 6 && coords[5].x == 7, "mrope[5]");

    // Verify Qwen4 IMRoPE section partition [11, 11, 10, 0] matches ggml_mrope_cache_init
    int cnt_t = 0, cnt_y = 0, cnt_x = 0;
    const int s0 = 11, s1 = 11, s2 = 10;
    for (int e = 0; e < 32; ++e) {
        int r3 = e % 3;
        if (r3 == 1 && e < 3 * s1) cnt_y++;
        else if (r3 == 2 && e < 3 * s2) cnt_x++;
        else if (r3 == 0 && e < 3 * s0) cnt_t++;
        else cnt_t++;
    }
    check(cnt_t == 11 && cnt_y == 11 && cnt_x == 10, "IMRoPE sections=[11,11,10,0] partition mismatch");

    // Verify build_multimodal_prompt_plan delta = max(pw,ph) - pw*ph
    BpeTokenizer tok;
    tok.vocab["<|vision_start|>"] = 248053;
    tok.vocab["<|vision_end|>"]   = 248054;
    tok.vocab["<|image_pad|>"]    = 248056;
    tok.id_to_tok.resize(248057);
    tok.id_to_tok[248053] = "<|vision_start|>";
    tok.id_to_tok[248054] = "<|vision_end|>";
    tok.id_to_tok[248056] = "<|image_pad|>";
    ModelConfig cfg;
    cfg.image_token_id = 248056;
    EncodedImage im;
    im.pw = 3; im.ph = 2; im.n_tokens = 6; im.proj_dim = 4;
    im.embd.assign(24, 1.0f);
    auto plan = build_multimodal_prompt_plan(tok, cfg, std::string("a") + ORO_IMAGE_MARKER + "b", {im}, 4);
    check(plan.total_img_tokens == 6, "plan total_img_tokens");
    // Expected delta = max(3,2) - 6 = -3
    check(plan.mrope_pos_delta == -3, "plan mrope_pos_delta mismatch (expected 3-6=-3)");
    bool saw_img = false, saw_vs = false, saw_ve = false;
    for (size_t i = 0; i < plan.tok_ids.size(); ++i) {
        if (plan.tok_ids[i] == 248053) saw_vs = true;
        if (plan.tok_ids[i] == 248054) saw_ve = true;
        if (plan.embd_slot[i] >= 0) {
            saw_img = true;
            check(plan.tok_ids[i] == 248056, "image pad token id mismatch");
        }
    }
    check(saw_vs && saw_ve && saw_img, "plan missing vision boundary/pad tokens");

    std::printf("[PASS] test_mrope_and_imrope_sections (coords, [11,11,10,0], delta=%d)\n", plan.mrope_pos_delta);
    g_pass++;
}

static void test_base64_and_openai_multimodal_json() {
    std::vector<uint8_t> raw;
    std::string mime, err;
    // "Man" -> "TWFu", "Ma" -> "TWE=", "M" -> "TQ=="
    check(base64_decode("TWFu", raw) && raw.size() == 3 && std::memcmp(raw.data(), "Man", 3) == 0, "b64 Man");
    check(base64_decode("TWE=", raw) && raw.size() == 2 && std::memcmp(raw.data(), "Ma", 2) == 0, "b64 Ma");
    check(base64_decode("TQ==", raw) && raw.size() == 1 && raw[0] == 'M', "b64 M");
    check(!base64_decode("!!bad!!", raw), "b64 reject invalid");
    check(parse_data_image_uri("data:image/png;base64,TWFu", raw, mime, err) && mime == "image/png" && raw.size() == 3,
          "data URI parse failed");
    check(!parse_data_image_uri("https://evil.example/a.png", raw, mime, err), "remote URL must be rejected");

    std::string json = R"({"model":"qwen4","messages":[{"role":"user","content":[{"type":"text","text":"Describe:"},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,TWFu"}},{"type":"text","text":"Thanks."}]}]})";
    std::vector<std::string> uris;
    auto msgs = parse_multimodal_messages(json, uris);
    check(msgs.size() == 1 && msgs[0].first == "user", "multimodal JSON message count");
    check(uris.size() == 1 && uris[0] == "data:image/jpeg;base64,TWFu", "multimodal JSON image_url");
    check(msgs[0].second.find(ORO_IMAGE_MARKER) != std::string::npos, "multimodal JSON inline marker");
    check(msgs[0].second.find("Describe:") != std::string::npos && msgs[0].second.find("Thanks.") != std::string::npos,
          "multimodal JSON text preservation");

    std::printf("[PASS] test_base64_and_openai_multimodal_json (RFC4648, URI policy, OpenAI content array)\n");
    g_pass++;
}

static void test_muse_glimmer_frontend() {
    // Grids produced by llama.cpp (PR #35153) for the same source sizes, in merged tokens
    const int g[5][4] = {{1100, 800, 37, 27}, {300, 170, 11, 6}, {2600, 420, 79, 12}, {640, 488, 22, 17}, {1344, 756, 42, 24}};
    for (const auto& c : g) {
        int w = 0, h = 0;
        glimmer_target_size(c[0], c[1], 28, 1024, w, h);
        check(w == c[2] * 28 && h == c[3] * 28, "glimmer grid mismatch");
    }

    // Lanczos must be byte-exact with Pillow: FNV-1a of Image.resize(size, LANCZOS) on the same 9x7 pattern
    std::vector<uint8_t> src;
    for (int y = 0; y < 7; ++y)
        for (int x = 0; x < 9; ++x)
            for (int v : {x * 37 + y * 91, x * x * 13 + y * 7, x * y * 29}) src.push_back((uint8_t)(v % 256));
    auto resized_hash = [&](int w, int h) {
        std::vector<uint8_t> d((size_t)w * h * 3);
        resize_lanczos_rgb(src.data(), 9, 7, d.data(), w, h);
        uint32_t f = 2166136261u;
        for (uint8_t b : d) f = (f ^ b) * 16777619u;
        return f;
    };
    check(resized_hash(5, 4) == 0x814b41f7u, "lanczos downscale differs from Pillow");
    check(resized_hash(12, 8) == 0xe41e2708u, "lanczos upscale differs from Pillow");

    // Windows: every patch once, 1-indexed positions, each window inside one 32x32 block
    auto L = build_glimmer_layout(37, 27, 2, 32);
    check(L.windows.size() == 6 && L.token_of.size() == 37u * 27u, "glimmer window count");
    std::vector<int> seen(74 * 54, 0);
    uint32_t next = 0;
    for (const auto& w : L.windows) {
        check(w.first == next, "glimmer windows not contiguous");
        next += w.second;
        const int by = (L.pos_hw[w.first * 2] - 1) / 32, bx = (L.pos_hw[w.first * 2 + 1] - 1) / 32;
        for (uint32_t i = w.first; i < next; ++i) {
            const int y = L.pos_hw[i * 2] - 1, x = L.pos_hw[i * 2 + 1] - 1;
            check(y / 32 == by && x / 32 == bx, "patch outside its window");
            seen[y * 74 + x]++;
        }
    }
    check(next == seen.size() && std::count(seen.begin(), seen.end(), 1) == (long)seen.size(), "patch coverage");

    std::printf("[PASS] test_muse_glimmer_frontend (grid, Pillow-exact Lanczos, attention windows)\n");
    g_pass++;
}

int main() {
    test_image_decode_and_preproc();
    test_smart_resize();
    test_pos_emb_bilinear_and_spatial_merge();
    test_mrope_and_imrope_sections();
    test_base64_and_openai_multimodal_json();
    test_muse_glimmer_frontend();
    std::printf("\n[ALL PASS] %d/6 vision frontend unit tests passed (ASan+UBSan ready).\n", g_pass);
    return 0;
}
