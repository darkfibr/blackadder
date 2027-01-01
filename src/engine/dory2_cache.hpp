#pragma once
// dory2_cache.hpp — Zero-Drift Persistent Warm Disk Cache (`ORODORY2` v1) for Dory2 & Dory2-MoE
// Slashes Dory2-24B-A5B s8_s4 cold startup from ~70-85s JIT quantization down to ~3-5s sequential NVMe read
// with bit-exact (0.0 drift) q_slabs, bf16_slabs, embed_bf16, misc_f32, and host loop conditioning weights.
// Included inside src/engine/dory2_loader.hpp (after safetensors_jit.hpp + lora_jit.hpp).

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/statvfs.h>
#include <unistd.h>
#else
#include <windows.h>
#endif

namespace gguf {

struct DiskBf16Mat {
    uint64_t off_u32 = 0;
    int32_t  slab_id = -1;
    int32_t  M = 0;
    int32_t  K = 0;
    uint32_t _pad = 0;
};
static_assert(sizeof(DiskBf16Mat) == 24, "DiskBf16Mat layout");

struct DiskS4Matrix {
    int32_t  M = 0;
    int32_t  K = 0;
    uint64_t off_q = 0;
    uint64_t off_s = 0;
    int32_t  slab_id = 0;
    uint8_t  fmt = FMT_S4;
    uint8_t  _pad[3] = {0, 0, 0};
};
static_assert(sizeof(DiskS4Matrix) == 32, "DiskS4Matrix layout");

static inline DiskBf16Mat to_disk_bf16(const JitPackedModel::Bf16Mat& m) {
    return DiskBf16Mat{m.off_u32, (int32_t)m.slab_id, (int32_t)m.M, (int32_t)m.K, 0u};
}
static inline JitPackedModel::Bf16Mat from_disk_bf16(const DiskBf16Mat& d) {
    JitPackedModel::Bf16Mat m;
    m.off_u32 = d.off_u32; m.slab_id = d.slab_id; m.M = d.M; m.K = d.K;
    return m;
}
static inline DiskS4Matrix to_disk_s4(const S4Matrix& m) {
    return DiskS4Matrix{(int32_t)m.M, (int32_t)m.K, m.off_q, m.off_s, (int32_t)m.slab_id, m.fmt, {0, 0, 0}};
}
static inline S4Matrix from_disk_s4(const DiskS4Matrix& d) {
    return S4Matrix{d.M, d.K, d.off_q, d.off_s, d.slab_id, d.fmt};
}

struct DoryLayerDisk {
    char     kind = 0;
    uint8_t  has_cond = 0;
    uint8_t  is_moe = 0;
    uint8_t  has_shared_expert = 0;
    uint8_t  has_router_bias = 0;
    uint8_t  exp_fmt = FMT_S4;
    uint8_t  _pad[2] = {0, 0};

    uint32_t attn_norm_off = 0;
    uint32_t router_off = 0;
    uint32_t router_bias_off = 0xFFFFFFFFu;
    uint32_t ssm_a_off = 0;
    uint32_t dt_bias_off = 0;
    uint32_t conv1d_off = 0;
    uint32_t ssm_norm_off = 0;
    int32_t  exp_slab_id = -1;

    uint64_t exp_base_off = 0;
    uint32_t n_exp_up_bf16 = 0;
    uint32_t n_exp_down_bf16 = 0;

    // 17 BF16 matrices: adapter(2), ffn(2), shexp(2), attn(4), gdp(7)
    DiskBf16Mat bf16[17];
    // 17 S8/S4 quantized matrices (same order)
    DiskS4Matrix q[17];
};

struct OroDoryCacheHeader {
    char     magic[8];             // "ORODORY2"
    uint32_t version;              // 1
    uint32_t header_bytes;         // sizeof(OroDoryCacheHeader)
    uint32_t layer_desc_bytes;     // sizeof(DoryLayerDisk)
    uint32_t quant_algo_rev;       // 1

    uint32_t shard_count;
    uint32_t _pad0;
    uint64_t total_file_bytes;
    uint64_t gguf_mtime_hash;
    uint64_t gguf_head64k_hash;
    uint64_t tensor_count;

    int32_t  hidden_size, vocab_size, num_hidden_layers;
    int32_t  dory_n_input, dory_n_recurrent, dory_n_output;
    int32_t  dory_cond_dim, dory_adapter_rank;
    int32_t  num_experts, moe_intermediate_size, shared_expert_intermediate_size;
    uint8_t  shexp_fmt_enc;        // 0=legacy v1 (inherit trunk_fmt), 1=BF16, 2=S8, 3=S4 (shexp_fmt + 1)
    uint8_t  _pad1[3];
    uint64_t layer_pattern_hash;
    uint64_t slab_cap_bytes;

    uint8_t  trunk_fmt;            // 0=BF16, 1=S8, 2=S4
    uint8_t  moe_exp_fmt;          // 0=BF16, 1=S8, 2=S4
    uint8_t  bf16_mode;
    uint8_t  ssm_a_precomputed;
    uint32_t final_norm_off;
    uint32_t entry_norm_off;
    uint32_t state_alpha_off;
    uint32_t state_update_bias_off;
    int32_t  state_update_M;
    int32_t  state_update_K;

    uint64_t exp_one_bytes;
    uint64_t exp_off_uq, exp_off_us, exp_off_dq, exp_off_ds;
    DiskBf16Mat  lm_head_bf16, state_update_bf16;
    DiskS4Matrix lm_head_q,    state_update_q;

    uint32_t n_bf16_slabs;
    uint32_t n_q_slabs;
    uint64_t n_embed_bf16_elems;
    uint64_t n_misc_f32_elems;
};
static_assert(offsetof(OroDoryCacheHeader, layer_pattern_hash) ==
              offsetof(OroDoryCacheHeader, shared_expert_intermediate_size) + 8,
              "OroDoryCacheHeader v1 layout preserved");

struct OroDoryCacheTrailer {
    char     magic[8];             // "ORODEND1"
    uint64_t payload_bytes;        // exact file offset of trailer
    uint64_t meta_fnv1a;           // FNV-1a-64 over Header + SlabDir + LayerDescs + CondHost + misc_f32
};

struct Dory2GgufFingerprint {
    uint32_t shard_count = 0;
    uint64_t total_file_bytes = 0;
    uint64_t mtime_hash = 0;
    uint64_t head64k_hash = 0;
    uint64_t tensor_count = 0;
};

static inline std::string dory2_quant_tag(uint8_t trunk_fmt, uint8_t moe_exp_fmt, uint8_t shexp_fmt = 255u) {
    if (shexp_fmt == 255u) shexp_fmt = trunk_fmt;
    if (trunk_fmt == 0 && shexp_fmt == 0 && moe_exp_fmt == 0) return "bf16";
    if (trunk_fmt == 1 && shexp_fmt == 1 && moe_exp_fmt == 1) return "s8";
    if (trunk_fmt == 1 && shexp_fmt == 1 && moe_exp_fmt == 2) return "s8_s4";
    if (trunk_fmt == 1 && shexp_fmt == 2 && moe_exp_fmt == 2) return "s8_s4_sh4";
    if (trunk_fmt == 2 && shexp_fmt == 2 && moe_exp_fmt == 2) return "s4";
    return "t" + std::to_string((int)trunk_fmt) + "_sh" + std::to_string((int)shexp_fmt) + "_e" + std::to_string((int)moe_exp_fmt);
}

static inline std::string make_dory2_cache_path(const GgufIndex& idx,
                                                uint8_t trunk_fmt,
                                                uint8_t moe_exp_fmt,
                                                const std::vector<std::string>& lora_raw_specs,
                                                uint8_t shexp_fmt = 255u) {
    if (idx.files.empty()) return "";
    std::string lora_sfx = lora_raw_specs.empty()
        ? ""
        : lora::compute_cache_suffix(lora::parse_lora_specs(lora_raw_specs));
    return idx.files[0] + ".orochi_dory2.v1." + dory2_quant_tag(trunk_fmt, moe_exp_fmt, shexp_fmt) + lora_sfx + ".cache";
}

static inline bool compute_dory2_gguf_fingerprint(const GgufIndex& idx, Dory2GgufFingerprint& fp) {
    namespace fs = std::filesystem;
    fp = Dory2GgufFingerprint{};
    fp.shard_count = (uint32_t)idx.files.size();
    fp.total_file_bytes = idx.total_file_bytes;
    fp.tensor_count = (uint64_t)idx.tensors.size();
    uint64_t hm = 14695981039346656037ULL;
    uint64_t hh = 14695981039346656037ULL;
    std::vector<uint8_t> buf(65536u);
    for (const auto& p : idx.files) {
        std::error_code ec;
        uint64_t fsz = (uint64_t)fs::file_size(p, ec);
        if (ec) return false;
        auto ft = fs::last_write_time(p, ec);
        if (ec) return false;
        int64_t ns = (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(ft.time_since_epoch()).count();
        lora::detail::fnv1a_bytes(hm, &fsz, sizeof(fsz));
        lora::detail::fnv1a_bytes(hm, &ns, sizeof(ns));
        FILE* f = std::fopen(p.c_str(), "rb");
        if (!f) return false;
        size_t want = (size_t)std::min<uint64_t>(65536ULL, fsz);
        size_t got = (want > 0) ? std::fread(buf.data(), 1, want, f) : 0u;
        std::fclose(f);
        if (got != want) return false;
        lora::detail::fnv1a_bytes(hh, &fsz, sizeof(fsz));
        if (got > 0) lora::detail::fnv1a_bytes(hh, buf.data(), got);
    }
    fp.mtime_hash = hm;
    fp.head64k_hash = hh;
    return true;
}

static inline uint64_t hash_layer_pattern(const std::string& pat) {
    uint64_t h = 14695981039346656037ULL;
    lora::detail::fnv1a_bytes(h, pat.data(), pat.size());
    return h;
}

static inline bool dory2_cache_has_disk_space(const std::string& path, uint64_t need_bytes) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path dir = fs::path(path).parent_path();
    if (dir.empty()) dir = ".";
    auto si = fs::space(dir, ec);
    if (ec) return true; // fail open if statvfs unsupported
    const uint64_t guard = 512ULL << 20;
    return si.available >= (need_bytes + guard);
}

static inline bool dory2_write_all(FILE* f, const void* data, size_t n, uint64_t* opt_hash = nullptr) {
    if (opt_hash && n > 0) lora::detail::fnv1a_bytes(*opt_hash, data, n);
    if (n == 0) return true;
    const uint8_t* p = (const uint8_t*)data;
    size_t off = 0;
    const size_t CHUNK = 32ULL << 20;
    while (off < n) {
        size_t w = std::min(CHUNK, n - off);
        if (std::fwrite(p + off, 1, w, f) != w) return false;
        off += w;
    }
    return true;
}

static inline bool dory2_read_all(FILE* f, void* data, size_t n, uint64_t* opt_hash = nullptr) {
    if (n == 0) return true;
    uint8_t* p = (uint8_t*)data;
    size_t off = 0;
    const size_t CHUNK = 32ULL << 20;
    while (off < n) {
        size_t r = std::min(CHUNK, n - off);
        if (std::fread(p + off, 1, r, f) != r) return false;
        off += r;
    }
    if (opt_hash) lora::detail::fnv1a_bytes(*opt_hash, data, n);
    return true;
}

static inline bool dory2_write_f32_vec(FILE* f, const std::vector<float>& v, uint64_t& h) {
    uint64_t cnt = (uint64_t)v.size();
    if (!dory2_write_all(f, &cnt, sizeof(cnt), &h)) return false;
    return dory2_write_all(f, v.data(), v.size() * sizeof(float), &h);
}

static inline bool dory2_read_f32_vec(FILE* f, std::vector<float>& v, uint64_t& h, uint64_t max_elems = (1ULL << 26)) {
    uint64_t cnt = 0;
    if (!dory2_read_all(f, &cnt, sizeof(cnt), &h)) return false;
    if (cnt > max_elems) return false;
    v.resize((size_t)cnt);
    return dory2_read_all(f, v.data(), (size_t)cnt * sizeof(float), &h);
}

static inline void pack_dory_layer_disk(const JitPackedModel::DoryLayer& L, DoryLayerDisk& dl) {
    dl = DoryLayerDisk{};
    dl.kind              = L.kind;
    dl.has_cond          = L.has_cond ? 1u : 0u;
    dl.is_moe            = L.is_moe ? 1u : 0u;
    dl.has_shared_expert = L.has_shared_expert ? 1u : 0u;
    dl.has_router_bias   = L.has_router_bias ? 1u : 0u;
    dl.exp_fmt           = L.exp_fmt;
    dl.attn_norm_off     = L.attn_norm_off;
    dl.router_off        = L.router_off;
    dl.router_bias_off   = L.router_bias_off;
    dl.ssm_a_off         = L.ssm_a_off;
    dl.dt_bias_off       = L.dt_bias_off;
    dl.conv1d_off        = L.conv1d_off;
    dl.ssm_norm_off      = L.ssm_norm_off;
    dl.exp_slab_id       = (int32_t)L.exp_slab_id;
    dl.exp_base_off      = L.exp_base_off;
    dl.n_exp_up_bf16     = (uint32_t)L.exp_up_bf16.size();
    dl.n_exp_down_bf16   = (uint32_t)L.exp_down_bf16.size();

    const JitPackedModel::Bf16Mat* bsrc[17] = {
        &L.adapter_down_bf16, &L.adapter_up_bf16, &L.ffn_up_bf16, &L.ffn_down_bf16,
        &L.shexp_up_bf16, &L.shexp_down_bf16,
        &L.wq_bf16, &L.wk_bf16, &L.wv_bf16, &L.wo_bf16,
        &L.gq_bf16, &L.gk_bf16, &L.gv_bf16, &L.gz_bf16, &L.ga_bf16, &L.gb_bf16, &L.gout_bf16
    };
    const S4Matrix* qsrc[17] = {
        &L.adapter_down_q, &L.adapter_up_q, &L.ffn_up_q, &L.ffn_down_q,
        &L.shexp_up_q, &L.shexp_down_q,
        &L.wq_q, &L.wk_q, &L.wv_q, &L.wo_q,
        &L.gq_q, &L.gk_q, &L.gv_q, &L.gz_q, &L.ga_q, &L.gb_q, &L.gout_q
    };
    for (int i = 0; i < 17; ++i) {
        dl.bf16[i] = to_disk_bf16(*bsrc[i]);
        dl.q[i]    = to_disk_s4(*qsrc[i]);
    }
}

static inline void unpack_dory_layer_disk(const DoryLayerDisk& dl, JitPackedModel::DoryLayer& L) {
    L = JitPackedModel::DoryLayer{};
    L.kind              = dl.kind;
    L.has_cond          = (dl.has_cond != 0);
    L.is_moe            = (dl.is_moe != 0);
    L.has_shared_expert = (dl.has_shared_expert != 0);
    L.has_router_bias   = (dl.has_router_bias != 0);
    L.exp_fmt           = dl.exp_fmt;
    L.attn_norm_off     = dl.attn_norm_off;
    L.router_off        = dl.router_off;
    L.router_bias_off   = dl.router_bias_off;
    L.ssm_a_off         = dl.ssm_a_off;
    L.dt_bias_off       = dl.dt_bias_off;
    L.conv1d_off        = dl.conv1d_off;
    L.ssm_norm_off      = dl.ssm_norm_off;
    L.exp_slab_id       = dl.exp_slab_id;
    L.exp_base_off      = dl.exp_base_off;

    JitPackedModel::Bf16Mat* bdst[17] = {
        &L.adapter_down_bf16, &L.adapter_up_bf16, &L.ffn_up_bf16, &L.ffn_down_bf16,
        &L.shexp_up_bf16, &L.shexp_down_bf16,
        &L.wq_bf16, &L.wk_bf16, &L.wv_bf16, &L.wo_bf16,
        &L.gq_bf16, &L.gk_bf16, &L.gv_bf16, &L.gz_bf16, &L.ga_bf16, &L.gb_bf16, &L.gout_bf16
    };
    S4Matrix* qdst[17] = {
        &L.adapter_down_q, &L.adapter_up_q, &L.ffn_up_q, &L.ffn_down_q,
        &L.shexp_up_q, &L.shexp_down_q,
        &L.wq_q, &L.wk_q, &L.wv_q, &L.wo_q,
        &L.gq_q, &L.gk_q, &L.gv_q, &L.gz_q, &L.ga_q, &L.gb_q, &L.gout_q
    };
    for (int i = 0; i < 17; ++i) {
        *bdst[i] = from_disk_bf16(dl.bf16[i]);
        *qdst[i] = from_disk_s4(dl.q[i]);
    }
}

static inline bool try_save_dory2_cache(const std::string& cache_path,
                                        const Dory2GgufFingerprint& fp,
                                        uint64_t slab_cap,
                                        const JitPackedModel& m) {
    if (cache_path.empty() || !m.dory.present) return false;
    const auto& C = m.cfg;
    const auto& D = m.dory;

    uint64_t need = sizeof(OroDoryCacheHeader) + sizeof(OroDoryCacheTrailer) +
                    m.embed_bf16.size() * 2ULL + m.misc_f32.size() * 4ULL + (32ULL << 20);
    for (const auto& s : D.bf16_slabs) need += s.size();
    for (const auto& s : D.q_slabs)    need += s.size();
    if (!dory2_cache_has_disk_space(cache_path, need)) {
        printf("[OROCHI DORY2 CACHE] Skipping save (need %.2f GiB + 0.5 GiB headroom)\n",
               (double)need / 1073741824.0);
        fflush(stdout);
        return false;
    }

    auto t0 = std::chrono::steady_clock::now();
#ifdef _WIN32
    uint64_t pid_v = (uint64_t)GetCurrentProcessId();
#else
    uint64_t pid_v = (uint64_t)getpid();
#endif
    std::string tmp_path = cache_path + ".part." + std::to_string(pid_v);
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) return false;
    std::setvbuf(f, nullptr, _IOFBF, 1 << 20);

    OroDoryCacheHeader hdr{};
    std::memcpy(hdr.magic, "ORODORY2", 8);
    hdr.version          = 1u;
    hdr.header_bytes     = (uint32_t)sizeof(OroDoryCacheHeader);
    hdr.layer_desc_bytes = (uint32_t)sizeof(DoryLayerDisk);
    hdr.quant_algo_rev   = 1u;
    hdr.shard_count      = fp.shard_count;
    hdr.total_file_bytes = fp.total_file_bytes;
    hdr.gguf_mtime_hash  = fp.mtime_hash;
    hdr.gguf_head64k_hash = fp.head64k_hash;
    hdr.tensor_count     = fp.tensor_count;

    hdr.hidden_size                    = C.hidden_size;
    hdr.vocab_size                     = C.vocab_size;
    hdr.num_hidden_layers              = C.num_hidden_layers;
    hdr.dory_n_input                   = C.dory_n_input;
    hdr.dory_n_recurrent               = C.dory_n_recurrent;
    hdr.dory_n_output                  = C.dory_n_output;
    hdr.dory_cond_dim                  = C.dory_cond_dim;
    hdr.dory_adapter_rank              = C.dory_adapter_rank;
    hdr.num_experts                    = C.num_experts;
    hdr.moe_intermediate_size          = C.moe_intermediate_size;
    hdr.shared_expert_intermediate_size = C.shared_expert_intermediate_size;
    hdr.layer_pattern_hash             = hash_layer_pattern(C.dory_layer_pattern);
    hdr.slab_cap_bytes                 = slab_cap;

    hdr.trunk_fmt             = D.trunk_fmt;
    hdr.shexp_fmt_enc         = (D.shexp_fmt == D.trunk_fmt) ? 0u : (uint8_t)(D.shexp_fmt + 1u);
    hdr.moe_exp_fmt           = D.moe_exp_fmt;
    hdr.bf16_mode             = D.bf16_mode ? 1u : 0u;
    hdr.ssm_a_precomputed     = D.ssm_a_precomputed ? 1u : 0u;
    hdr.final_norm_off        = m.final_norm_off;
    hdr.entry_norm_off        = D.entry_norm_off;
    hdr.state_alpha_off       = D.state_alpha_off;
    hdr.state_update_bias_off = D.state_update.bias_off;
    hdr.state_update_M        = D.state_update.M;
    hdr.state_update_K        = D.state_update.K;
    hdr.exp_one_bytes         = D.exp_one_bytes;
    hdr.exp_off_uq            = D.exp_off_uq;
    hdr.exp_off_us            = D.exp_off_us;
    hdr.exp_off_dq            = D.exp_off_dq;
    hdr.exp_off_ds            = D.exp_off_ds;
    hdr.lm_head_bf16          = to_disk_bf16(D.lm_head_bf16);
    hdr.state_update_bf16     = to_disk_bf16(D.state_update.bf16);
    hdr.lm_head_q             = to_disk_s4(D.lm_head_q);
    hdr.state_update_q        = to_disk_s4(D.state_update.q);
    hdr.n_bf16_slabs          = (uint32_t)D.bf16_slabs.size();
    hdr.n_q_slabs             = (uint32_t)D.q_slabs.size();
    hdr.n_embed_bf16_elems    = (uint64_t)m.embed_bf16.size();
    hdr.n_misc_f32_elems      = (uint64_t)m.misc_f32.size();

    uint64_t mh = 14695981039346656037ULL;
    bool ok = dory2_write_all(f, &hdr, sizeof(hdr), &mh);

    // Section 1: Slab directory
    std::vector<uint64_t> bf_sz(D.bf16_slabs.size()), q_sz(D.q_slabs.size());
    for (size_t i = 0; i < D.bf16_slabs.size(); ++i) bf_sz[i] = (uint64_t)D.bf16_slabs[i].size();
    for (size_t i = 0; i < D.q_slabs.size(); ++i)    q_sz[i]  = (uint64_t)D.q_slabs[i].size();
    if (ok && !bf_sz.empty()) ok = dory2_write_all(f, bf_sz.data(), bf_sz.size() * sizeof(uint64_t), &mh);
    if (ok && !q_sz.empty())  ok = dory2_write_all(f, q_sz.data(),  q_sz.size() * sizeof(uint64_t), &mh);
    if (ok && !D.q_slab_fmt.empty()) ok = dory2_write_all(f, D.q_slab_fmt.data(), D.q_slab_fmt.size(), &mh);

    // Section 2: Per-layer descriptors
    for (size_t p = 0; ok && p < D.layers.size(); ++p) {
        DoryLayerDisk dl;
        pack_dory_layer_disk(D.layers[p], dl);
        ok = dory2_write_all(f, &dl, sizeof(dl), &mh);
        if (ok && !D.layers[p].exp_up_bf16.empty()) {
            std::vector<DiskBf16Mat> tmp(D.layers[p].exp_up_bf16.size());
            for (size_t e = 0; e < tmp.size(); ++e) tmp[e] = to_disk_bf16(D.layers[p].exp_up_bf16[e]);
            ok = dory2_write_all(f, tmp.data(), tmp.size() * sizeof(DiskBf16Mat), &mh);
        }
        if (ok && !D.layers[p].exp_down_bf16.empty()) {
            std::vector<DiskBf16Mat> tmp(D.layers[p].exp_down_bf16.size());
            for (size_t e = 0; e < tmp.size(); ++e) tmp[e] = to_disk_bf16(D.layers[p].exp_down_bf16[e]);
            ok = dory2_write_all(f, tmp.data(), tmp.size() * sizeof(DiskBf16Mat), &mh);
        }
    }

    // Section 3: Host FP32 conditioning matrices
    const std::vector<float>* gvecs[12] = {
        &D.cond_up_w, &D.cond_up_b, &D.cond_down_w, &D.cond_down_b,
        &D.entry_gamma_w, &D.entry_gamma_b, &D.entry_beta_w, &D.entry_beta_b,
        &D.exit_gate_w, &D.exit_gate_b, &D.input_mix_w, &D.input_mix_b
    };
    for (int i = 0; ok && i < 12; ++i) ok = dory2_write_f32_vec(f, *gvecs[i], mh);
    for (size_t p = 0; ok && p < D.cond_host.size(); ++p) {
        const auto& ch = D.cond_host[p];
        const std::vector<float>* lvecs[8] = {
            &ch.gamma_w, &ch.gamma_b, &ch.beta_w, &ch.beta_b,
            &ch.gate_w, &ch.gate_b, &ch.agate_w, &ch.agate_b
        };
        for (int i = 0; ok && i < 8; ++i) ok = dory2_write_f32_vec(f, *lvecs[i], mh);
    }

    // Section 4: Bulk payloads (hash misc_f32 into metadata integrity; slabs written sequentially at full NVMe speed)
    if (ok && !m.misc_f32.empty())
        ok = dory2_write_all(f, m.misc_f32.data(), m.misc_f32.size() * sizeof(float), &mh);
    if (ok && !m.embed_bf16.empty())
        ok = dory2_write_all(f, m.embed_bf16.data(), m.embed_bf16.size() * sizeof(uint16_t), nullptr);
    for (size_t s = 0; ok && s < D.bf16_slabs.size(); ++s)
        ok = dory2_write_all(f, D.bf16_slabs[s].data(), D.bf16_slabs[s].size(), nullptr);
    for (size_t s = 0; ok && s < D.q_slabs.size(); ++s)
        ok = dory2_write_all(f, D.q_slabs[s].data(), D.q_slabs[s].size(), nullptr);

    // Section 5: Trailer
    if (ok) {
        int64_t pos = (int64_t)ftello(f);
        OroDoryCacheTrailer tr{};
        std::memcpy(tr.magic, "ORODEND1", 8);
        tr.payload_bytes = (pos > 0) ? (uint64_t)pos : 0ULL;
        tr.meta_fnv1a    = mh;
        ok = dory2_write_all(f, &tr, sizeof(tr), nullptr);
    }

    if (ok) ok = (std::fflush(f) == 0);
#ifndef _WIN32
    if (ok) ok = (fsync(fileno(f)) == 0);
#endif
    if (std::fclose(f) != 0) ok = false;

    if (!ok) {
        std::remove(tmp_path.c_str());
        return false;
    }
#ifdef _WIN32
    if (!MoveFileExA(tmp_path.c_str(), cache_path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        std::remove(tmp_path.c_str());
        return false;
    }
#else
    if (std::rename(tmp_path.c_str(), cache_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
#endif
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::error_code ec;
    uint64_t fsz = (uint64_t)std::filesystem::file_size(cache_path, ec);
    printf("[OROCHI DORY2 CACHE SAVED] %s (%.2f GiB in %.2fs)\n",
           cache_path.c_str(), (double)fsz / 1073741824.0, dt);
    fflush(stdout);
    return true;
}

static inline bool try_load_dory2_cache(const std::string& cache_path,
                                        const Dory2GgufFingerprint& fp,
                                        uint8_t expect_trunk_fmt,
                                        uint8_t expect_moe_exp_fmt,
                                        uint64_t runtime_slab_cap,
                                        JitPackedModel& out,
                                        uint8_t expect_shexp_fmt = 255u) {
    if (cache_path.empty()) return false;
    FILE* f = std::fopen(cache_path.c_str(), "rb");
    if (!f) return false;

    auto t0 = std::chrono::steady_clock::now();
    std::setvbuf(f, nullptr, _IOFBF, 1 << 20);
#ifndef _WIN32
    (void)posix_fadvise(fileno(f), 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    auto fail = [&]() -> bool {
        std::fclose(f);
        out.dory = JitPackedModel::DoryWeights{};
        out.misc_f32.clear();
        out.embed_bf16.clear();
        out.loaded_from_cache = false;
        return false;
    };

    const auto& C = out.cfg;
    OroDoryCacheHeader hdr{};
    uint64_t mh = 14695981039346656037ULL;
    if (!dory2_read_all(f, &hdr, sizeof(hdr), &mh)) return fail();
    if (std::memcmp(hdr.magic, "ORODORY2", 8) != 0 ||
        hdr.version != 1u ||
        hdr.header_bytes != (uint32_t)sizeof(OroDoryCacheHeader) ||
        hdr.layer_desc_bytes != (uint32_t)sizeof(DoryLayerDisk) ||
        hdr.quant_algo_rev != 1u) {
        return fail();
    }
    if (hdr.shard_count != fp.shard_count ||
        hdr.total_file_bytes != fp.total_file_bytes ||
        hdr.gguf_mtime_hash != fp.mtime_hash ||
        hdr.gguf_head64k_hash != fp.head64k_hash ||
        hdr.tensor_count != fp.tensor_count) {
        return fail();
    }
    if (hdr.shexp_fmt_enc > 3u) return fail();
    const uint8_t hdr_shexp_fmt = (hdr.shexp_fmt_enc == 0u) ? hdr.trunk_fmt : (uint8_t)(hdr.shexp_fmt_enc - 1u);
    const uint8_t want_shexp_fmt = (expect_shexp_fmt == 255u) ? expect_trunk_fmt : expect_shexp_fmt;
    if (hdr.hidden_size != C.hidden_size ||
        hdr.vocab_size != C.vocab_size ||
        hdr.num_hidden_layers != C.num_hidden_layers ||
        hdr.dory_n_input != C.dory_n_input ||
        hdr.dory_n_recurrent != C.dory_n_recurrent ||
        hdr.dory_n_output != C.dory_n_output ||
        hdr.dory_cond_dim != C.dory_cond_dim ||
        hdr.dory_adapter_rank != C.dory_adapter_rank ||
        hdr.num_experts != C.num_experts ||
        hdr.moe_intermediate_size != C.moe_intermediate_size ||
        hdr.shared_expert_intermediate_size != C.shared_expert_intermediate_size ||
        hdr.layer_pattern_hash != hash_layer_pattern(C.dory_layer_pattern) ||
        hdr.trunk_fmt != expect_trunk_fmt ||
        hdr_shexp_fmt != want_shexp_fmt ||
        hdr.moe_exp_fmt != expect_moe_exp_fmt) {
        return fail();
    }
    if (hdr.n_bf16_slabs > 64u || hdr.n_q_slabs > 64u ||
        hdr.n_embed_bf16_elems != (uint64_t)C.vocab_size * (uint64_t)C.hidden_size) {
        return fail();
    }

    auto& D = out.dory;
    D = JitPackedModel::DoryWeights{};
    D.present           = true;
    D.trunk_fmt         = hdr.trunk_fmt;
    D.shexp_fmt         = hdr_shexp_fmt;
    D.moe_exp_fmt       = hdr.moe_exp_fmt;
    D.bf16_mode         = (hdr.bf16_mode != 0);
    D.ssm_a_precomputed = (hdr.ssm_a_precomputed != 0);
    out.final_norm_off  = hdr.final_norm_off;
    D.entry_norm_off    = hdr.entry_norm_off;
    D.state_alpha_off   = hdr.state_alpha_off;
    D.state_update.bias_off = hdr.state_update_bias_off;
    D.state_update.M    = hdr.state_update_M;
    D.state_update.K    = hdr.state_update_K;
    D.exp_one_bytes     = hdr.exp_one_bytes;
    D.exp_off_uq        = hdr.exp_off_uq;
    D.exp_off_us        = hdr.exp_off_us;
    D.exp_off_dq        = hdr.exp_off_dq;
    D.exp_off_ds        = hdr.exp_off_ds;
    D.lm_head_bf16      = from_disk_bf16(hdr.lm_head_bf16);
    D.state_update.bf16 = from_disk_bf16(hdr.state_update_bf16);
    D.lm_head_q         = from_disk_s4(hdr.lm_head_q);
    D.state_update.q    = from_disk_s4(hdr.state_update_q);

    // Section 1: Slab directory
    std::vector<uint64_t> bf_sz(hdr.n_bf16_slabs), q_sz(hdr.n_q_slabs);
    D.q_slab_fmt.resize(hdr.n_q_slabs);
    if (!bf_sz.empty() && !dory2_read_all(f, bf_sz.data(), bf_sz.size() * sizeof(uint64_t), &mh)) return fail();
    if (!q_sz.empty()  && !dory2_read_all(f, q_sz.data(),  q_sz.size() * sizeof(uint64_t), &mh)) return fail();
    if (!D.q_slab_fmt.empty() && !dory2_read_all(f, D.q_slab_fmt.data(), D.q_slab_fmt.size(), &mh)) return fail();
    for (uint64_t sz : bf_sz) if (sz > runtime_slab_cap) return fail();
    for (uint64_t sz : q_sz)  if (sz > runtime_slab_cap) return fail();

    // Section 2: Per-layer descriptors
    D.layers.resize((size_t)C.num_hidden_layers);
    for (int p = 0; p < C.num_hidden_layers; ++p) {
        DoryLayerDisk dl{};
        if (!dory2_read_all(f, &dl, sizeof(dl), &mh)) return fail();
        unpack_dory_layer_disk(dl, D.layers[(size_t)p]);
        if (dl.n_exp_up_bf16 > 512u || dl.n_exp_down_bf16 > 512u) return fail();
        if (dl.n_exp_up_bf16 > 0) {
            std::vector<DiskBf16Mat> tmp(dl.n_exp_up_bf16);
            if (!dory2_read_all(f, tmp.data(), tmp.size() * sizeof(DiskBf16Mat), &mh)) return fail();
            D.layers[(size_t)p].exp_up_bf16.resize(dl.n_exp_up_bf16);
            for (size_t e = 0; e < tmp.size(); ++e) D.layers[(size_t)p].exp_up_bf16[e] = from_disk_bf16(tmp[e]);
        }
        if (dl.n_exp_down_bf16 > 0) {
            std::vector<DiskBf16Mat> tmp(dl.n_exp_down_bf16);
            if (!dory2_read_all(f, tmp.data(), tmp.size() * sizeof(DiskBf16Mat), &mh)) return fail();
            D.layers[(size_t)p].exp_down_bf16.resize(dl.n_exp_down_bf16);
            for (size_t e = 0; e < tmp.size(); ++e) D.layers[(size_t)p].exp_down_bf16[e] = from_disk_bf16(tmp[e]);
        }
    }

    // Section 3: Host FP32 conditioning matrices
    std::vector<float>* gvecs[12] = {
        &D.cond_up_w, &D.cond_up_b, &D.cond_down_w, &D.cond_down_b,
        &D.entry_gamma_w, &D.entry_gamma_b, &D.entry_beta_w, &D.entry_beta_b,
        &D.exit_gate_w, &D.exit_gate_b, &D.input_mix_w, &D.input_mix_b
    };
    for (int i = 0; i < 12; ++i) if (!dory2_read_f32_vec(f, *gvecs[i], mh)) return fail();
    D.cond_host.resize((size_t)C.num_hidden_layers);
    for (int p = 0; p < C.num_hidden_layers; ++p) {
        auto& ch = D.cond_host[(size_t)p];
        std::vector<float>* lvecs[8] = {
            &ch.gamma_w, &ch.gamma_b, &ch.beta_w, &ch.beta_b,
            &ch.gate_w, &ch.gate_b, &ch.agate_w, &ch.agate_b
        };
        for (int i = 0; i < 8; ++i) if (!dory2_read_f32_vec(f, *lvecs[i], mh)) return fail();
    }

    // Section 4: Bulk payloads
    out.misc_f32.resize((size_t)hdr.n_misc_f32_elems);
    if (!out.misc_f32.empty() && !dory2_read_all(f, out.misc_f32.data(), out.misc_f32.size() * sizeof(float), &mh))
        return fail();
    out.embed_bf16.resize((size_t)hdr.n_embed_bf16_elems);
    if (!out.embed_bf16.empty() && !dory2_read_all(f, out.embed_bf16.data(), out.embed_bf16.size() * sizeof(uint16_t), nullptr))
        return fail();

    D.bf16_slabs.resize(hdr.n_bf16_slabs);
    for (size_t s = 0; s < hdr.n_bf16_slabs; ++s) {
        D.bf16_slabs[s].resize((size_t)bf_sz[s]);
        if (!dory2_read_all(f, D.bf16_slabs[s].data(), (size_t)bf_sz[s], nullptr)) return fail();
    }
    D.q_slabs.resize(hdr.n_q_slabs);
    for (size_t s = 0; s < hdr.n_q_slabs; ++s) {
        D.q_slabs[s].resize((size_t)q_sz[s]);
        if (!dory2_read_all(f, D.q_slabs[s].data(), (size_t)q_sz[s], nullptr)) return fail();
    }

    // Section 5: Trailer verification
    int64_t trailer_pos = (int64_t)ftello(f);
    OroDoryCacheTrailer tr{};
    if (!dory2_read_all(f, &tr, sizeof(tr), nullptr)) return fail();
    if (std::memcmp(tr.magic, "ORODEND1", 8) != 0 ||
        tr.payload_bytes != (uint64_t)trailer_pos ||
        tr.meta_fnv1a != mh) {
        return fail();
    }

    // Bounds validation on slabs & MoE layouts
    if (C.is_moe && D.moe_exp_fmt != 0) {
        for (const auto& L : D.layers) {
            if (!L.is_moe) continue;
            if (L.exp_slab_id < 0 || (size_t)L.exp_slab_id >= D.q_slabs.size()) return fail();
            if (D.q_slab_fmt[(size_t)L.exp_slab_id] != L.exp_fmt) return fail();
            if (L.exp_base_off + (uint64_t)C.num_experts * D.exp_one_bytes > D.q_slabs[(size_t)L.exp_slab_id].size())
                return fail();
        }
    }
    if (C.is_moe && D.trunk_fmt != 0) {
        for (const auto& L : D.layers) {
            if (!L.is_moe || !L.has_shared_expert) continue;
            const S4Matrix* sh[2] = {&L.shexp_up_q, &L.shexp_down_q};
            for (const S4Matrix* sm : sh) {
                if (sm->M <= 0) continue;
                if (sm->slab_id < 0 || (size_t)sm->slab_id >= D.q_slabs.size()) return fail();
                if (D.q_slab_fmt[(size_t)sm->slab_id] != sm->fmt) return fail();
            }
        }
    }

    std::fclose(f);
    out.loaded_from_cache = true;
    out.jit_compress_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    uint64_t tot_q = 0, tot_bf = 0;
    for (const auto& s : D.q_slabs)    tot_q  += s.size();
    for (const auto& s : D.bf16_slabs) tot_bf += s.size();
    printf("[OROCHI DORY2 CACHE HIT] Loaded %s (BF16=%.2f GiB + Q=%.2f GiB, K=%d/%d kv=%s) in %.2fs!\n",
           cache_path.c_str(), (double)tot_bf / 1073741824.0, (double)tot_q / 1073741824.0,
           C.dory_num_loops, C.dory_max_loops,
           C.dory_kv_last_loop ? "last_loop" : "per_loop", out.jit_compress_sec);
    fflush(stdout);
    return true;
}

} // namespace gguf
