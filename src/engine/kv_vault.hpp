#pragma once
// kv_vault.hpp — OROCHI Modular Tiered KV-Cache & Compressed CPU KV Vault
// Architecture (designed by Captain):
//   Tier 1 (Hot VRAM):   Pinned anchor sinks [0..sink_len-1] + recent window [sink_len..hot_len-1]
//                        in fast GDDR6 VRAM -> flat decode speed regardless of total context length.
//   Tier 2 (CPU Vault):  When hot_len reaches hot_limit, evicts oldest chunk [sink_len..sink_len+flush_chunk-1]
//                        into 16-token CPU RAM pages (lossless 4-bit S4 K + 4-bit S4 V = 4x smaller than FP16,
//                        zero compression compute on flush, zero decompression compute on recall!).
//   Tier 3 (Recall):     100% Exact Full-Vault AVX2+F16C token-level scoring across all CPU threads:
//                        computes exact max_{t in page} max_g (q_g · k_t) over every vaulted token (0% Stage-1
//                        bounding-box drops!) and streams ONLY changed heads' Top-K surgical 16-token pages
//                        back into VRAM recall slots [hot_limit..hot_limit+recall_len-1].

#include "vk_types.hpp"
#include "cpu_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace orochi {

struct KvVaultPage {
    uint32_t pos_start = 0;         // First absolute sequence position in this page
    uint32_t n_toks    = 0;         // Default 16 tokens/page for surgical multi-needle recall
    // Exact lossless VRAM-format Keys & Values [n_kv * n_toks * kv_stride]
    // (4-bit S4 when !kv_s8, 8-bit Q8_K32 S8 when kv_s8: zero compression compute on flush/recall!)
    std::vector<uint32_t> k_s4;
    std::vector<uint32_t> v_s4;
    // Optional ultra-compact 2-bit Values when OROCHI_KV_VAULT_VBITS=2 (4-bit S4 vault only)
    std::vector<uint32_t> v_s2;
};

struct KvVaultLayer {
    int layer_idx      = -1;
    uint32_t n_kv      = 0;
    uint32_t head_dim  = 0;
    uint32_t s4_stride = 0;         // (D/8) + (D/64) uint32 per token-head in 4-bit S4 VRAM
    uint32_t kv_stride = 0;         // Active VRAM stride: s8_head_stride(D)=34 when kv_s8, else s4_stride
    uint32_t s2_stride = 0;         // (D/16) + (D/32) uint32 per token-head in optional 2-bit Vault RAM
    uint32_t kv_base_u32 = 0;
    uint32_t max_slots   = 0;
    uint32_t recalled_toks = 0;     // Per-layer currently staged recall token count (safe across looped Dory2!)
    std::vector<KvVaultPage> pages;
    // Per-KV-head last recalled page indices (skip redundant PCIe uploads when Top-K unchanged!)
    std::vector<std::vector<int>> last_recalled;
};

class KvVault {
public:
    bool active = false;
    bool kv_s8  = false;            // Lossless 8-bit Q8_K32 KV pages (34 u32/head for D=128, e.g. Dory2 NoPE)
    uint32_t sink_len      = 256u;  // Pinned initial anchor tokens in Hot VRAM
    uint32_t hot_limit     = 4096u; // Threshold where older middle tokens flush to CPU Vault
    uint32_t flush_chunk   = 1024u; // Tokens flushed per eviction (multiple of page_size)
    uint32_t page_size     = 16u;   // Surgical 16-token pages (32 distinct recall locations in 512 slots!)
    uint32_t recall_top_k  = 32u;   // Top-K pages recalled per KV head (32 * 16 = 512 tokens)
    uint32_t recall_stride = 4u;    // Refresh Vault Top-K every N decode tokens after initial burst
    uint32_t fresh_refresh_toks = 4u; // Refresh every token for first 4 decode tokens (cuts 1M Vault recall overhead)
    uint32_t v_bits        = 4u;    // 4 = lossless 4-bit S4 Values (default), 2 = ultra-compact 2-bit Values
    bool debug_recall      = false;
    bool prof_recall       = false;
    uint32_t hot_cap       = 0u;    // hot_limit + recall_top_k * page_size + batch_pad

    uint32_t hot_len            = 0u;
    uint32_t recalled_len       = 0u;
    uint64_t total_flushed_toks = 0ULL;
    uint32_t decode_ticks_since_recall = 0u;
    uint32_t fresh_decode_tokens       = 0u;

    // Optional recall micro-profiler accumulators
    double prof_qsync_ms  = 0.0;
    double prof_score_ms  = 0.0;
    double prof_upload_ms = 0.0;
    uint64_t prof_calls   = 0ULL;

    std::vector<int> layer_to_vault;       // [num_hidden_layers] -> index in layers[] or -1
    std::vector<KvVaultLayer> layers;

    // Reusable CPU-cached host staging buffers (0 VRAM!)
    VkBuf b_stg_k{};
    VkBuf b_stg_v{};
    VkBuf b_q_rb{};     // CPU-cached readback buffer for q_rot [n_q * max_head_dim * 4]
    uint32_t max_head_dim = 0;
    uint32_t max_n_kv     = 0;
    uint32_t max_s4_str   = 0;
    uint32_t max_kv_str   = 0;

    static inline uint32_t s4_head_stride(uint32_t D) { return (D >> 3u) + (D >> 6u); }
    static inline uint32_t s8_head_stride(uint32_t D) { return (D >> 2u) + (D >> 6u); }
    static inline uint32_t s2_head_stride(uint32_t D) { return (D >> 4u) + (D >> 5u); }

    void configure_from_env(int max_ctx) {
        if (const char* e = std::getenv("OROCHI_KV_HOT_LIMIT"))
            hot_limit = (uint32_t)std::max(1024, std::atoi(e));
        if (const char* e = std::getenv("OROCHI_KV_SINK"))
            sink_len = (uint32_t)std::max(64, std::min((int)hot_limit / 4, std::atoi(e)));
        if (const char* e = std::getenv("OROCHI_KV_PAGE_SIZE")) {
            int ps = std::atoi(e);
            if (ps == 16 || ps == 32 || ps == 64) page_size = (uint32_t)ps;
        }
        recall_top_k = std::max<uint32_t>(4u, 512u / page_size);
        if (const char* e = std::getenv("OROCHI_KV_RECALL_K"))
            recall_top_k = (uint32_t)std::max(1, std::min(128, std::atoi(e)));
        if (const char* e = std::getenv("OROCHI_KV_RECALL_STRIDE"))
            recall_stride = (uint32_t)std::max(1, std::min(32, std::atoi(e)));
        if (const char* e = std::getenv("OROCHI_KV_FRESH_TOKS"))
            fresh_refresh_toks = (uint32_t)std::max(1, std::min(256, std::atoi(e)));
        if (const char* e = std::getenv("OROCHI_KV_VAULT_VBITS"))
            v_bits = (std::atoi(e) == 2) ? 2u : 4u;
        if (const char* e = std::getenv("OROCHI_KV_VAULT_DEBUG"))
            debug_recall = (std::atoi(e) != 0);
        if (const char* e = std::getenv("OROCHI_KV_VAULT_PROF"))
            prof_recall = (std::atoi(e) != 0);

        uint32_t max_safe_fc = ((hot_limit > sink_len ? (hot_limit - sink_len) : page_size) / 2u / page_size) * page_size;
        if (max_safe_fc < page_size) max_safe_fc = page_size;
        uint32_t want_fc = std::max<uint32_t>(page_size * 16u, std::min<uint32_t>(1024u, (hot_limit - sink_len) / 3u));
        want_fc = (want_fc / page_size) * page_size;
        flush_chunk = std::max<uint32_t>(page_size, std::min<uint32_t>(want_fc, max_safe_fc));
        hot_cap = hot_limit + recall_top_k * page_size + SWA_RING_PAD;
        if (max_ctx > 0 && (uint32_t)max_ctx <= hot_limit) {
            hot_cap = (uint32_t)max_ctx;
        }
    }

    static constexpr uint32_t SWA_RING_PAD = 64u;        // matches DenseVulkanEngine::MAX_PREFILL_B (prevents B>1 prefill/spec overwrite)
    static constexpr uint32_t SWA_ROLLBACK_SLACK = 2048u; // extra ring capacity enabling bit-exact multi-turn LCP rollback on SWA models
    static constexpr uint32_t MAX_QSA_DISPATCH_X = 65535u; // Vulkan 1.2 guaranteed maxComputeWorkGroupCount[0]

    // Separates physical SWA ring capacity (`max_slots`) from attention span (`sliding_window`):
    // allocates `min(full_slots, sliding_window + SWA_ROLLBACK_SLACK)` (guaranteeing >= sliding_window + SWA_RING_PAD
    // whenever full_slots > sliding_window so batched prefill B<=64 never overwrites live history).
    static inline uint32_t swa_ring_slots(uint32_t sliding_window, uint32_t full_slots) {
        if (sliding_window == 0u) return full_slots;
        const uint32_t want = sliding_window + SWA_ROLLBACK_SLACK;
        if (full_slots > 0u && full_slots < want) {
            return (full_slots <= sliding_window)
                ? full_slots
                : std::max<uint32_t>(full_slots, sliding_window + SWA_RING_PAD);
        }
        return want;
    }

    // Computes bit-exact KV prefix reuse length (LCP) across both full-attention and SWA ring models.
    // Returns reuse_len in [0, new_ids.size() - 1]:
    //   - Exact full-prefix extension (`lcp == old_len`): always safe on every architecture.
    //   - Partial LCP rollback (`0 < lcp < old_len`): allowed ONLY when:
    //       1. No non-rewindable state exists (!has_deltanet && n_lin_layers==0 && !has_ple &&
    //          !has_sparse_indexer && !kv_vault_active && !mtp_active), AND
    //       2. For any SWA ring layer (`sliding_window > 0`), no ring slot in `[max(0, lcp+1-win) .. lcp-1]`
    //          was overwritten by the discarded suffix `[lcp .. old_len-1]`:
    //            `old_len <= swa_buf_slots || (swa_buf_slots > win && (old_len - lcp) <= (swa_buf_slots - win))`.
    static inline size_t compute_safe_prefix_reuse(const ModelConfig& C,
                                                   const std::vector<int>& cached_ids,
                                                   const std::vector<int>& new_ids,
                                                   uint32_t swa_buf_slots,
                                                   bool kv_vault_active,
                                                   bool mtp_active) {
        if (cached_ids.empty() || new_ids.size() <= 1u) return 0u;
        const size_t old_len = cached_ids.size();
        const size_t max_lcp = std::min(old_len, new_ids.size() - 1u);
        size_t lcp = 0u;
        while (lcp < max_lcp && cached_ids[lcp] == new_ids[lcp]) ++lcp;
        if (lcp == 0u) return 0u;

        if (lcp == old_len) return old_len;

        if (C.has_deltanet || C.n_lin_layers > 0 || C.has_mamba2 || C.n_mamba2_layers > 0 || C.has_gdp || C.has_ple ||
            C.has_sparse_indexer || kv_vault_active || mtp_active) {
            return 0u;
        }

        bool has_swa = false;
        if (C.sliding_window > 0) {
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                if (C.has_kv_cache_layer(li) && C.is_sliding_layer(li)) { has_swa = true; break; }
            }
        }
        if (has_swa) {
            const size_t win = (size_t)C.sliding_window;
            const size_t buf = (size_t)swa_buf_slots;
            if (buf == 0u) return 0u;
            if (old_len > buf) {
                if (buf <= win || (old_len - lcp) > (buf - win)) return 0u;
            }
        }
        return lcp;
    }

    // Returns true if cancelling a dense prefill after writing positions [0..written_end-1]
    // safely preserves cached prefix [0..start_pos-1] across all SWA ring layers.
    static inline bool is_dense_cancel_swa_safe(const ModelConfig& C,
                                                const std::vector<uint32_t>& kv_layer_max_slots,
                                                size_t start_pos,
                                                size_t written_end) {
        if (start_pos == 0u) return false;
        if (C.has_mamba2 || C.n_mamba2_layers > 0 || C.has_gdp || C.has_deltanet || C.n_lin_layers > 0 ||
            C.has_ple || C.has_sparse_indexer) {
            return false;
        }
        if (written_end <= start_pos) return true;
        if (C.sliding_window <= 0) return true;
        const size_t win = (size_t)C.sliding_window;
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            if (!C.has_kv_cache_layer(li) || !C.is_sliding_layer(li)) continue;
            if (li >= (int)kv_layer_max_slots.size()) return false;
            const size_t buf = (size_t)kv_layer_max_slots[(size_t)li];
            if (buf == 0u) return false;
            if (written_end > buf) {
                if (buf <= win || (written_end - start_pos) > (buf - win)) return false;
            }
        }
        return true;
    }

    struct KvLayerLayout {
        std::vector<uint32_t> base_u32;
        std::vector<uint32_t> max_slots;
        uint64_t total_u32       = 0ULL;
        uint64_t per_buf_bytes   = 256ULL;
        uint64_t total_kv_bytes  = 512ULL; // K + V
        bool     u32_overflow    = false;
        bool     ssbo_overflow   = false;
    };

    // Exact 64-bit Dory2 KV cache layout builder (last_loop: physical '*' layers; per_loop: virtual '*' @ max_loops).
    static KvLayerLayout build_dory2_kv_layout(const ModelConfig& C, uint32_t full_slots,
                                               uint64_t max_ssbo_bytes, bool use_s8) {
        KvLayerLayout out;
        const int n_slots = C.dory_kv_slot_count();
        out.base_u32.assign((size_t)std::max(0, n_slots), 0u);
        out.max_slots.assign((size_t)std::max(0, n_slots), full_slots);
        const uint32_t d   = (uint32_t)std::max(64, C.head_dim);
        const uint32_t nkv = (uint32_t)std::max(1, C.num_key_value_heads);
        const uint64_t hs  = (uint64_t)((use_s8 && d == 128u) ? s8_head_stride(d) : s4_head_stride(d));
        const uint64_t layer_u32 = (uint64_t)nkv * (uint64_t)full_slots * hs;
        uint64_t tot_u32 = 0ULL;
        if (C.dory_kv_last_loop) {
            for (int p = 0; p < C.num_hidden_layers; ++p) {
                if (!C.dory_is_attn_phys(p)) continue;
                if (tot_u32 > (uint64_t)UINT32_MAX || tot_u32 + layer_u32 > (uint64_t)UINT32_MAX) {
                    out.u32_overflow = true;
                }
                out.base_u32[(size_t)p] = (uint32_t)tot_u32;
                tot_u32 += layer_u32;
            }
        } else {
            const int rec_span = C.dory_n_recurrent * C.dory_max_loops;
            const int rec_mod  = std::max(1, C.dory_n_recurrent);
            for (int v = 0; v < n_slots; ++v) {
                int p = (v < C.dory_n_input) ? v
                      : (v < C.dory_n_input + rec_span)
                            ? (C.dory_n_input + (v - C.dory_n_input) % rec_mod)
                            : (C.dory_n_input + C.dory_n_recurrent + (v - C.dory_n_input - rec_span));
                if (!C.dory_is_attn_phys(p)) continue;
                if (tot_u32 > (uint64_t)UINT32_MAX || tot_u32 + layer_u32 > (uint64_t)UINT32_MAX) {
                    out.u32_overflow = true;
                }
                out.base_u32[(size_t)v] = (uint32_t)tot_u32;
                tot_u32 += layer_u32;
            }
        }
        out.total_u32      = tot_u32;
        out.per_buf_bytes  = std::max<uint64_t>(256ULL, tot_u32 * 4ULL);
        out.total_kv_bytes = out.per_buf_bytes * 2ULL;
        out.ssbo_overflow  = (max_ssbo_bytes > 0ULL) && (out.per_buf_bytes > max_ssbo_bytes);
        return out;
    }

    // Exact 64-bit 4-bit S4 / 8-bit S8 KV cache layout builder + overflow / Vulkan SSBO limit verifier.
    // Includes optional extra FullAttn slot (blk.<L>) when include_mtp is true.
    static KvLayerLayout build_kv_layer_layout(const ModelConfig& C, uint32_t full_slots,
                                               bool include_mtp, uint64_t max_ssbo_bytes,
                                               int mtp_head_dim_override = 0, int mtp_n_kv_override = 0,
                                               bool kv_s8 = false) {
        if (C.is_dory2 && !include_mtp) {
            return build_dory2_kv_layout(C, full_slots, max_ssbo_bytes, kv_s8);
        }
        KvLayerLayout out;
        const int n_slots_vec = C.num_hidden_layers + (include_mtp ? 1 : 0);
        out.base_u32.assign((size_t)std::max(0, n_slots_vec), 0u);
        out.max_slots.assign((size_t)std::max(0, n_slots_vec), full_slots);
        uint64_t tot_u32 = 0ULL;
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            if (!C.has_kv_cache_layer(li)) continue;
            uint32_t d = (uint32_t)std::max(64, C.layer_head_dim(li));
            uint32_t nkv = (uint32_t)std::max(1, C.layer_n_kv(li));
            uint32_t slots = (C.is_sliding_layer(li) && C.sliding_window > 0)
                           ? swa_ring_slots((uint32_t)C.sliding_window, full_slots)
                           : full_slots;
            uint64_t hs = (uint64_t)((kv_s8 && d == 128u) ? s8_head_stride(d) : s4_head_stride(d));
            uint64_t layer_u32 = (uint64_t)nkv * (uint64_t)slots * hs;
            if (tot_u32 > (uint64_t)UINT32_MAX || tot_u32 + layer_u32 > (uint64_t)UINT32_MAX) {
                out.u32_overflow = true;
            }
            out.base_u32[(size_t)li]  = (uint32_t)tot_u32;
            out.max_slots[(size_t)li] = slots;
            tot_u32 += layer_u32;
        }
        if (include_mtp) {
            uint32_t d   = (uint32_t)std::max(64, mtp_head_dim_override > 0 ? mtp_head_dim_override : C.layer_head_dim(C.num_hidden_layers));
            uint32_t nkv = (uint32_t)std::max(1, mtp_n_kv_override > 0 ? mtp_n_kv_override : C.layer_n_kv(C.num_hidden_layers));
            uint64_t hs  = (uint64_t)s4_head_stride(d);
            uint64_t layer_u32 = (uint64_t)nkv * (uint64_t)full_slots * hs;
            if (tot_u32 > (uint64_t)UINT32_MAX || tot_u32 + layer_u32 > (uint64_t)UINT32_MAX) {
                out.u32_overflow = true;
            }
            out.base_u32[(size_t)C.num_hidden_layers]  = (uint32_t)tot_u32;
            out.max_slots[(size_t)C.num_hidden_layers] = full_slots;
            tot_u32 += layer_u32;
        }
        out.total_u32      = tot_u32;
        out.per_buf_bytes  = std::max<uint64_t>(256ULL, tot_u32 * 4ULL);
        out.total_kv_bytes = out.per_buf_bytes * 2ULL;
        out.ssbo_overflow  = (max_ssbo_bytes > 0ULL) && (out.per_buf_bytes > max_ssbo_bytes);
        return out;
    }

    struct ContextVramInputs {
        uint64_t total_vram_bytes = 0ULL;
        uint64_t max_slab_bytes   = 3800ULL * 1048576ULL;
        int      requested_ctx    = 65536;
        uint32_t moe_batch_cap    = 128u;
        bool     mtp_cfg_ok       = false;
        bool     has_mmproj       = false;
        bool     allow_vault      = true;
        bool     force_vault      = false;
        bool     kvh_env_set      = false;
        bool     kv_on_host_req   = false;
        uint32_t vault_hot_limit  = 4096u;
        uint32_t vault_hot_cap    = 4672u;
    };

    struct ContextVramPlan {
        int      max_ctx              = 65536;
        bool     kv_vault_active      = false;
        bool     kv_on_host           = false;
        bool     mtp_want             = false;
        bool     qsa_blocked_vault    = false;
        bool     ctx_clamped_for_ssbo = false;
        uint32_t idx_max_pools        = 0u;
        uint32_t idx_top_pools        = 0u;
        uint64_t kv_bytes_raw         = 0ULL;
        uint64_t kv_bytes_vram        = 0ULL;
        uint64_t st_bytes             = 0ULL;
        uint64_t qsa_pool_k_bytes     = 0ULL;
        uint64_t qsa_scratch_bytes    = 0ULL;
        uint64_t q4_extra_vram        = 0ULL;
        uint64_t reserve_bytes        = 0ULL;
        uint64_t weight_budget        = 0ULL;
    };

    // Pure, deterministic 256K+ context / QSA / KV-Vault / MoE VRAM budget planner.
    // Shared identically between engine_loader.inc and tests/test_qsa_256k.cpp.
    static ContextVramPlan plan_context_vram(const ModelConfig& C, const ContextVramInputs& in) {
        ContextVramPlan p;
        const uint64_t max_ssbo = std::min<uint64_t>(in.max_slab_bytes, 3800ULL * 1048576ULL);
        p.max_ctx = std::min(1048576, std::max(256, in.requested_ctx));

        bool allow_vault = in.allow_vault;
        bool force_vault = in.force_vault;
        p.kv_on_host = in.kv_on_host_req;
        if (in.kvh_env_set && p.kv_on_host) { allow_vault = false; force_vault = false; }

        // QSA sparse indexer stores absolute pool IDs (p = pos / kpool) and indexes physical KV at p*kpool.
        // KV-Vault compacts/shifts physical slots, which is fundamentally incompatible with QSA -> never enable together!
        if (C.has_sparse_indexer && C.indexer_compress_ratio > 0) {
            if (force_vault) p.qsa_blocked_vault = true;
            allow_vault = false;
            force_vault = false;
        }

        const uint64_t est_mlp_s4 = (uint64_t)C.num_hidden_layers * (uint64_t)C.intermediate_size *
                                    (uint64_t)C.hidden_size * 3ULL * 17ULL / 32ULL;

        auto qsa_pool_bytes_fn = [&](int mctx, bool with_mtp) -> uint64_t {
            if (!C.has_sparse_indexer || C.indexer_compress_ratio <= 0) return 0ULL;
            uint32_t kpl = (uint32_t)std::max(1, C.indexer_compress_ratio);
            uint32_t idim = (uint32_t)std::max(2, C.indexer_key_length);
            uint64_t mp = (uint64_t)std::max<uint32_t>(1u, (uint32_t)mctx / kpl);
            uint64_t nf = (uint64_t)(std::max(1, C.n_full_layers) + (with_mtp ? 1 : 0));
            return nf * mp * (uint64_t)(idim / 2u) * 4ULL;
        };

        auto qsa_fits_ssbo = [&](int mctx, bool with_mtp) -> bool {
            if (!C.has_sparse_indexer || C.indexer_compress_ratio <= 0) return true;
            uint64_t pb = qsa_pool_bytes_fn(mctx, with_mtp);
            return (pb <= max_ssbo) && ((pb / 4ULL) <= (uint64_t)UINT32_MAX);
        };

        const bool dory2_s8_vault = C.is_dory2 && (C.head_dim == 128);
        uint64_t vault_vram = estimate_vram_bytes(C, in.vault_hot_cap, dory2_s8_vault);
        uint64_t vault_cap  = std::min<uint64_t>(384ULL * 1048576ULL, in.total_vram_bytes / 12ULL);
        bool vault_eligible = !in.kvh_env_set && !C.is_decision_model && allow_vault &&
                              (uint32_t)p.max_ctx > in.vault_hot_limit &&
                              vault_vram <= (force_vault ? (in.total_vram_bytes / 4ULL) : vault_cap) &&
                              (vault_vram / 2ULL) <= max_ssbo;

        if (force_vault && vault_eligible) {
            p.kv_vault_active = true;
            p.kv_on_host = false;
        } else if (!vault_eligible) {
            // Clamp max_ctx cleanly against Vulkan maxStorageBufferRange & uint32 index limits
            // so single K/V SSBO and QSA pool_k SSBO NEVER overflow (even when kv_on_host=true!).
            while (p.max_ctx > 2048) {
                KvLayerLayout lay = build_kv_layer_layout(C, (uint32_t)p.max_ctx, in.mtp_cfg_ok, max_ssbo);
                if (!lay.u32_overflow && !lay.ssbo_overflow && qsa_fits_ssbo(p.max_ctx, in.mtp_cfg_ok)) break;
                p.max_ctx = (p.max_ctx * 3) / 4;
                p.max_ctx = std::max(256, (p.max_ctx / 256) * 256);
                p.ctx_clamped_for_ssbo = true;
            }
        }

        KvLayerLayout raw_lay = build_kv_layer_layout(C, (uint32_t)p.max_ctx, in.mtp_cfg_ok && !p.kv_vault_active, max_ssbo);
        p.kv_bytes_raw = raw_lay.total_kv_bytes;

        if (!p.kv_vault_active && !in.kvh_env_set && !C.is_decision_model) {
            uint64_t vram_kv_cap = in.total_vram_bytes / 6ULL; // ~1.33 GiB on 8 GB, ~2.59 GiB on 15.52 GB
            bool tight_dense = (!C.is_moe && (est_mlp_s4 + p.kv_bytes_raw + 1200ULL * 1048576ULL > in.total_vram_bytes));
            bool needs_offload = (p.kv_bytes_raw > vram_kv_cap || (tight_dense && p.kv_bytes_raw > 512ULL * 1048576ULL) ||
                                  raw_lay.ssbo_overflow || raw_lay.u32_overflow);
            if (needs_offload) {
                if (allow_vault && (uint32_t)p.max_ctx > in.vault_hot_limit && vault_vram <= vault_cap &&
                    (vault_vram / 2ULL) <= max_ssbo) {
                    p.kv_vault_active = true;
                    p.kv_on_host = false;
                } else {
                    p.kv_on_host = true;
                }
            }
        }

        // If host-mapped KV was selected while vault_eligible skipped the SSBO clamp above, still enforce SSBO/u32 limits!
        if (!p.kv_vault_active) {
            while (p.max_ctx > 2048) {
                KvLayerLayout chk = build_kv_layer_layout(C, (uint32_t)p.max_ctx, in.mtp_cfg_ok, max_ssbo);
                if (!chk.u32_overflow && !chk.ssbo_overflow && qsa_fits_ssbo(p.max_ctx, in.mtp_cfg_ok)) {
                    p.kv_bytes_raw = chk.total_kv_bytes;
                    break;
                }
                p.max_ctx = (p.max_ctx * 3) / 4;
                p.max_ctx = std::max(256, (p.max_ctx / 256) * 256);
                p.ctx_clamped_for_ssbo = true;
            }
        }

        p.mtp_want = in.mtp_cfg_ok && !p.kv_vault_active;
        p.kv_bytes_vram = p.kv_vault_active ? vault_vram : (p.kv_on_host ? 0ULL : p.kv_bytes_raw);
        p.st_bytes = C.has_deltanet
            ? ((uint64_t)C.n_lin_layers * (uint64_t)C.lin_nv * 128ULL * 128ULL * 4ULL
               + (uint64_t)C.n_lin_layers * (uint64_t)C.lin_nv * (uint64_t)C.hidden_size * 8ULL + 32ULL * 1024 * 1024)
            : 0ULL;
        if (C.has_mamba2 && C.n_mamba2_layers > 0) {
            uint64_t m2_state_b = (uint64_t)C.n_mamba2_layers * (uint64_t)std::max(1, C.mamba_n_head) *
                                  (uint64_t)std::max(1, C.mamba_head_dim) * (uint64_t)std::max(1, C.mamba_d_state) * 4ULL;
            uint64_t m2_conv_b  = (uint64_t)C.n_mamba2_layers * (uint64_t)std::max(1, C.mamba_conv_dim()) * 4ULL * 4ULL;
            p.st_bytes += m2_state_b + m2_conv_b + (32ULL << 20);
        }

        p.q4_extra_vram = 0ULL;
        if (C.has_hc) p.q4_extra_vram += (96ULL << 20);
        if (C.has_sparse_indexer && C.indexer_compress_ratio > 0) {
            uint32_t kpl  = (uint32_t)std::max(1, C.indexer_compress_ratio);
            uint32_t idim = (uint32_t)std::max(2, C.indexer_key_length);
            p.idx_max_pools = std::max<uint32_t>(1u, (uint32_t)p.max_ctx / kpl);
            p.idx_top_pools = std::max<uint32_t>(1u, (uint32_t)std::max(1, C.indexer_top_k) / kpl);
            uint64_t n_full_alloc = (uint64_t)(std::max(1, C.n_full_layers) + (p.mtp_want ? 1 : 0));
            p.qsa_pool_k_bytes  = n_full_alloc * (uint64_t)p.idx_max_pools * (uint64_t)(idim / 2u) * 4ULL;
            p.qsa_scratch_bytes = (uint64_t)p.idx_max_pools * 4ULL
                                + (uint64_t)std::max<uint32_t>(1u, in.moe_batch_cap) * (uint64_t)(1u + p.idx_top_pools) * 4ULL;
            p.q4_extra_vram += p.qsa_pool_k_bytes + p.qsa_scratch_bytes;
        }
        if (p.mtp_want) p.q4_extra_vram += (24ULL << 20);
        if (in.has_mmproj) p.q4_extra_vram += (640ULL << 20);

        p.reserve_bytes = 340ULL * 1024 * 1024 + p.kv_bytes_vram + p.st_bytes + p.q4_extra_vram;

        // Safety: never over-commit VRAM when reserve approaches total_vram_bytes; offload KV to host first.
        const uint64_t min_weight_floor = 512ULL << 20;
        if (!p.kv_on_host && !p.kv_vault_active && !in.kvh_env_set &&
            in.total_vram_bytes <= p.reserve_bytes + min_weight_floor && p.kv_bytes_vram > 0ULL) {
            p.kv_on_host = true;
            p.kv_bytes_vram = 0ULL;
            p.reserve_bytes = 340ULL * 1024 * 1024 + p.st_bytes + p.q4_extra_vram;
        }

        p.weight_budget = (in.total_vram_bytes > p.reserve_bytes)
                        ? (in.total_vram_bytes - p.reserve_bytes)
                        : (in.total_vram_bytes / 2ULL);
        // Round down to 64 MiB boundary so .cache filenames remain stable across minor desktop VRAM jitter
        if (p.weight_budget >= (128ULL << 20)) p.weight_budget &= ~((64ULL << 20) - 1ULL);
        return p;
    }

    // Mirrors gguf_jit.hpp MoE expert budgeting so tests and telemetry can verify adaptive hot-expert scaling.
    static int estimate_moe_hot_experts(const ModelConfig& C, uint64_t weight_budget, uint64_t max_slab_bytes,
                                        uint64_t backbone_bytes, bool has_mtp, int* out_mtp_hot = nullptr) {
        if (!C.is_moe || C.num_experts <= 0 || C.hidden_size <= 0 || C.moe_intermediate_size <= 0) {
            if (out_mtp_hot) *out_mtp_hot = 0;
            return 0;
        }
        const int H = C.hidden_size, MI = C.moe_intermediate_size;
        const uint64_t g_qb = ((uint64_t)MI * (uint64_t)(H / 2) + 15ULL) & ~15ULL;
        const uint64_t g_sb = s4_scale_bytes(MI, H);
        const uint64_t d_qb = ((uint64_t)H * (uint64_t)(MI / 2) + 15ULL) & ~15ULL;
        const uint64_t d_sb = s4_scale_bytes(H, MI);
        const uint64_t exp_one = (C.moe_non_gated ? 1ULL : 2ULL) * (g_qb + g_sb) + d_qb + d_sb;

        const uint64_t frag_slack = (weight_budget > max_slab_bytes) ? (512ULL * 1024 * 1024) : 0ULL;
        const uint64_t eff_budget = (weight_budget > frag_slack) ? (weight_budget - frag_slack) : weight_budget;
        const uint64_t gpu_avail  = std::min<uint64_t>((uint64_t)MAX_S4_SLABS * max_slab_bytes, eff_budget);

        const int n_dense_l = std::min(C.num_hidden_layers, std::max(0, C.first_k_dense_replace));
        const int n_moe_l   = C.is_nemotron_h ? std::max(1, C.n_moe_only_layers) : std::max(1, C.num_hidden_layers - n_dense_l);
        uint64_t rem = (gpu_avail > backbone_bytes + 160ULL * 1024 * 1024)
                     ? (gpu_avail - backbone_bytes - 160ULL * 1024 * 1024) : 0ULL;
        int mtp_hot = 0;
        if (has_mtp) {
            const uint64_t mtp_all_exp = (uint64_t)C.num_experts * exp_one;
            const uint64_t trunk_floor = (uint64_t)n_moe_l * 32ULL * exp_one;
            if (rem >= mtp_all_exp + trunk_floor) {
                mtp_hot = C.num_experts;
                rem -= mtp_all_exp;
            } else {
                const uint64_t mtp_share = rem / 4ULL;
                mtp_hot = std::min(C.num_experts, (int)(mtp_share / std::max<uint64_t>(1ULL, exp_one)));
                rem -= (uint64_t)mtp_hot * exp_one;
            }
        }
        if (out_mtp_hot) *out_mtp_hot = mtp_hot;
        const uint64_t per_l = rem / (uint64_t)n_moe_l;
        return std::min(C.num_experts, (int)(per_l / std::max<uint64_t>(1ULL, exp_one)));
    }

    static uint64_t estimate_vram_bytes(const ModelConfig& C, uint32_t hot_cap_slots, bool use_s8 = false) {
        if (C.is_dory2) {
            return build_dory2_kv_layout(C, hot_cap_slots, 0ULL, use_s8).total_kv_bytes;
        }
        uint64_t tot_u32 = 0;
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            if (!C.has_kv_cache_layer(li)) continue;
            uint32_t d = (uint32_t)C.layer_head_dim(li);
            uint32_t nkv = (uint32_t)C.layer_n_kv(li);
            uint32_t slots = (C.is_sliding_layer(li) && C.sliding_window > 0)
                           ? swa_ring_slots((uint32_t)C.sliding_window, hot_cap_slots)
                           : hot_cap_slots;
            uint64_t hs = (uint64_t)((use_s8 && d == 128u) ? s8_head_stride(d) : s4_head_stride(d));
            tot_u32 += (uint64_t)nkv * (uint64_t)slots * hs;
        }
        return std::max<uint64_t>(256ULL, tot_u32 * 4ULL) * 2ULL; // K + V
    }

    static inline bool dory2_is_recurrent_revisit(const ModelConfig& C, int loop_k) {
        return C.is_dory2 && C.dory_kv_last_loop && (loop_k > 0) && (loop_k < C.dory_num_loops);
    }

    void init_layers(const ModelConfig& C,
                     const std::vector<uint32_t>& kv_base_u32,
                     const std::vector<uint32_t>& kv_max_slots,
                     bool use_s8 = false) {
        kv_s8 = use_s8;
        if (kv_s8) v_bits = 8u;
        layer_to_vault.assign(C.num_hidden_layers, -1);
        layers.clear();
        max_head_dim = 0;
        max_n_kv = 0;
        max_s4_str = 0;
        max_kv_str = 0;
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            if (!C.has_kv_cache_layer(li)) continue;
            if (C.is_sliding_layer(li) && C.sliding_window > 0) continue; // sliding layers already bounded
            if ((size_t)li >= kv_base_u32.size() || (size_t)li >= kv_max_slots.size()) continue;
            KvVaultLayer vl;
            vl.layer_idx   = li;
            vl.n_kv        = (uint32_t)C.layer_n_kv(li);
            vl.head_dim    = (uint32_t)C.layer_head_dim(li);
            vl.s4_stride   = s4_head_stride(vl.head_dim);
            vl.kv_stride   = (kv_s8 && vl.head_dim == 128u) ? s8_head_stride(vl.head_dim) : vl.s4_stride;
            vl.s2_stride   = s2_head_stride(vl.head_dim);
            vl.kv_base_u32 = kv_base_u32[li];
            vl.max_slots   = kv_max_slots[li];
            vl.last_recalled.assign(vl.n_kv, {});
            if (vl.head_dim > max_head_dim) max_head_dim = vl.head_dim;
            if (vl.n_kv > max_n_kv) max_n_kv = vl.n_kv;
            if (vl.s4_stride > max_s4_str) max_s4_str = vl.s4_stride;
            if (vl.kv_stride > max_kv_str) max_kv_str = vl.kv_stride;
            layer_to_vault[li] = (int)layers.size();
            layers.push_back(std::move(vl));
        }
        reset();
    }

    // Dory2 Vault layer initialization (maps C.dory_kv_slot(virt_il) -> KvVaultLayer index).
    // Supports both last_loop (6 physical '*' layers) and per_loop (virtual '*' layers @ max_loops).
    void init_dory2(const ModelConfig& C,
                    const std::vector<uint32_t>& kv_base_u32,
                    const std::vector<uint32_t>& kv_max_slots,
                    bool use_s8) {
        kv_s8 = use_s8 && (C.head_dim == 128);
        if (kv_s8) v_bits = 8u; // Lossless Q8_K32 pages (never downgrade to 2-bit)
        const int n_slots = C.dory_kv_slot_count();
        layer_to_vault.assign((size_t)std::max(0, n_slots), -1);
        layers.clear();
        max_head_dim = 0;
        max_n_kv = 0;
        max_s4_str = 0;
        max_kv_str = 0;
        const uint32_t d   = (uint32_t)std::max(64, C.head_dim);
        const uint32_t nkv = (uint32_t)std::max(1, C.num_key_value_heads);
        const uint32_t s4s = s4_head_stride(d);
        const uint32_t kvs = kv_s8 ? s8_head_stride(d) : s4s;
        const uint32_t s2s = s2_head_stride(d);
        const int rec_span = C.dory_n_recurrent * C.dory_max_loops;
        const int rec_mod  = std::max(1, C.dory_n_recurrent);
        for (int slot = 0; slot < n_slots; ++slot) {
            int p = C.dory_kv_last_loop ? slot
                  : ((slot < C.dory_n_input) ? slot
                  :  (slot < C.dory_n_input + rec_span)
                         ? (C.dory_n_input + (slot - C.dory_n_input) % rec_mod)
                         : (C.dory_n_input + C.dory_n_recurrent + (slot - C.dory_n_input - rec_span)));
            if (!C.dory_is_attn_phys(p)) continue;
            if ((size_t)slot >= kv_base_u32.size() || (size_t)slot >= kv_max_slots.size()) continue;
            KvVaultLayer vl;
            vl.layer_idx   = slot;
            vl.n_kv        = nkv;
            vl.head_dim    = d;
            vl.s4_stride   = s4s;
            vl.kv_stride   = kvs;
            vl.s2_stride   = s2s;
            vl.kv_base_u32 = kv_base_u32[(size_t)slot];
            vl.max_slots   = kv_max_slots[(size_t)slot];
            vl.last_recalled.assign(vl.n_kv, {});
            if (vl.head_dim > max_head_dim) max_head_dim = vl.head_dim;
            if (vl.n_kv > max_n_kv) max_n_kv = vl.n_kv;
            if (vl.s4_stride > max_s4_str) max_s4_str = vl.s4_stride;
            if (vl.kv_stride > max_kv_str) max_kv_str = vl.kv_stride;
            layer_to_vault[(size_t)slot] = (int)layers.size();
            layers.push_back(std::move(vl));
        }
        reset();
    }

    uint64_t staging_bytes_required() const {
        uint64_t flush_u32 = 0ULL;
        uint64_t recall_u32 = 0ULL;
        for (const auto& vl : layers) {
            const uint64_t kvs = (uint64_t)(vl.kv_stride ? vl.kv_stride : vl.s4_stride);
            flush_u32 += (uint64_t)vl.n_kv * (uint64_t)flush_chunk * kvs;
            uint64_t r1 = (uint64_t)vl.n_kv * (uint64_t)(recall_top_k * page_size) * kvs;
            if (r1 > recall_u32) recall_u32 = r1;
        }
        return std::max<uint64_t>(256ULL, std::max(flush_u32, recall_u32) * 4ULL);
    }

    void reset() {
        hot_len = 0u;
        recalled_len = 0u;
        total_flushed_toks = 0ULL;
        decode_ticks_since_recall = 0u;
        fresh_decode_tokens = 0u;
        for (auto& vl : layers) {
            vl.recalled_toks = 0u;
            vl.pages.clear();
            for (auto& lr : vl.last_recalled) lr.clear();
        }
    }

    uint32_t num_pages() const {
        return layers.empty() ? 0u : (uint32_t)layers[0].pages.size();
    }

    bool has_vault_pages() const { return active && num_pages() > 0u; }

    // Dequantize one 4-bit S4 token-head [s4_stride uint32] -> float[D]
    static inline void dequant_s4_tok(const uint32_t* src, uint32_t D, float* out) {
        uint32_t n_nib_w = D >> 3u;
        uint32_t n_sc_w  = D >> 6u;
        float sc[16];
        for (uint32_t i = 0; i < n_sc_w; ++i) {
            uint32_t pw = src[n_nib_w + i];
            sc[i * 2u + 0u] = fp16_to_f32((uint16_t)(pw & 0xFFFFu));
            sc[i * 2u + 1u] = fp16_to_f32((uint16_t)(pw >> 16u));
        }
        for (uint32_t w = 0; w < n_nib_w; ++w) {
            uint32_t pack = src[w];
            float s = sc[w >> 2u];
            uint32_t base = w << 3u;
            out[base + 0u] = (float)((int)((pack >>  0u) & 0xFu) - 8) * s;
            out[base + 1u] = (float)((int)((pack >>  4u) & 0xFu) - 8) * s;
            out[base + 2u] = (float)((int)((pack >>  8u) & 0xFu) - 8) * s;
            out[base + 3u] = (float)((int)((pack >> 12u) & 0xFu) - 8) * s;
            out[base + 4u] = (float)((int)((pack >> 16u) & 0xFu) - 8) * s;
            out[base + 5u] = (float)((int)((pack >> 20u) & 0xFu) - 8) * s;
            out[base + 6u] = (float)((int)((pack >> 24u) & 0xFu) - 8) * s;
            out[base + 7u] = (float)((int)((pack >> 28u) & 0xFu) - 8) * s;
        }
    }

    // Quantize one query vector q[D] into even/odd lane-matched int8 for exact AVX2 S4 dot products!
    // Matches little-endian k_s4 nibble layout: byte b has lo=elem[2b], hi=elem[2b+1].
    static inline void quant_q_for_s4_kv(const float* q, uint32_t D, int8_t* xq, float* xs, float* xbias) {
        uint32_t ng = D >> 5u;
        for (uint32_t g = 0; g < ng; ++g) {
            const float* qg = q + (g << 5u);
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float a = std::fabs(qg[i]);
                if (a > amax) amax = a;
            }
            float s = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            xs[g] = s;
            int sum_q = 0;
            int8_t* dst = xq + (g << 5u);
            for (int b = 0; b < 16; ++b) {
                int qe = (int)std::lrintf(qg[b * 2 + 0] * inv);
                int qo = (int)std::lrintf(qg[b * 2 + 1] * inv);
                qe = std::max(-127, std::min(127, qe));
                qo = std::max(-127, std::min(127, qo));
                dst[b]      = (int8_t)qe;
                dst[16 + b] = (int8_t)qo;
                sum_q += qe + qo;
            }
            xbias[g] = -8.0f * (float)sum_q * s;
        }
    }

    // Ultra-fast exact max_{g in 0..G-1} (q_g · k_tok) directly over lossless 4-bit S4 k_tok!
    // Uses hardware F16C to convert all 8 FP16 scales in 1 instruction + AVX2 maddubs over all G heads!
    static inline float max_g_dot_k_s4(const uint32_t* __restrict__ k_s4, uint32_t D, uint32_t G,
                                       const int8_t* __restrict__ qx_base,
                                       const float* __restrict__ qs_base,
                                       const float* __restrict__ qb_base,
                                       const float* __restrict__ qf_base) {
        const uint32_t ng = D >> 5u; // 8 groups for D=256, 16 for D=512
        const uint32_t n_nib_w = D >> 3u;
        const uint16_t* sc16 = (const uint16_t*)(k_s4 + n_nib_w);
#if defined(__AVX2__)
        (void)qf_base;
        alignas(32) float ksc_arr[16];
#if defined(__F16C__)
        for (uint32_t g = 0; g < ng; g += 8u) {
            if (g + 8u <= ng) {
                __m128i h8 = _mm_loadu_si128((const __m128i*)(sc16 + g));
                _mm256_store_ps(ksc_arr + g, _mm256_cvtph_ps(h8));
            } else {
                for (uint32_t j = g; j < ng; ++j) ksc_arr[j] = _cvtsh_ss(sc16[j]);
            }
        }
#else
        for (uint32_t g = 0; g < ng; ++g) ksc_arr[g] = fp16_to_f32(sc16[g]);
#endif
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        __m256 acc[16];
        float bsum[16];
        const uint32_t Geff = std::min<uint32_t>(G, 16u);
        for (uint32_t gq = 0; gq < Geff; ++gq) {
            acc[gq] = _mm256_setzero_ps();
            bsum[gq] = 0.0f;
        }
        for (uint32_t g = 0; g < ng; ++g) {
            float ksc = ksc_arr[g];
            __m128i raw = _mm_loadu_si128((const __m128i*)(k_s4 + (g << 2u)));
            __m128i lo  = _mm_and_si128(raw, mask0f);
            __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
            __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            for (uint32_t gq = 0; gq < Geff; ++gq) {
                const int8_t* x32_ptr = qx_base + (size_t)gq * D + (g << 5u);
                __m256i x32 = _mm256_loadu_si256((const __m256i*)x32_ptr);
                __m256i p16 = _mm256_maddubs_epi16(w32, x32);
                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                float qsc   = qs_base[(size_t)gq * ng + g];
                acc[gq]     = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(ksc * qsc), acc[gq]);
                bsum[gq]    = std::fmaf(ksc, qb_base[(size_t)gq * ng + g], bsum[gq]);
            }
        }
        float best = -1e30f;
        for (uint32_t gq = 0; gq < Geff; ++gq) {
            __m128 hi = _mm256_extractf128_ps(acc[gq], 1);
            __m128 lo = _mm256_castps256_ps128(acc[gq]);
            __m128 s  = _mm_add_ps(lo, hi);
            s = _mm_hadd_ps(s, s);
            s = _mm_hadd_ps(s, s);
            float dot = _mm_cvtss_f32(s) + bsum[gq];
            if (dot > best) best = dot;
        }
        return best;
#else
        (void)qx_base; (void)qs_base; (void)qb_base; (void)sc16; (void)ng; (void)n_nib_w;
        float ktmp[512];
        dequant_s4_tok(k_s4, D, ktmp);
        float best = -1e30f;
        for (uint32_t gq = 0; gq < G; ++gq) {
            const float* qv = qf_base + (size_t)gq * D;
            float dot = 0.0f;
            for (uint32_t e = 0; e < D; ++e) dot += qv[e] * ktmp[e];
            if (dot > best) best = dot;
        }
        return best;
#endif
    }

    // Dequantize one lossless 8-bit Q8_K32 S8 token-head [s8_head_stride(D) uint32] -> float[D].
    // Matches shaders/attn_gqa_step.comp & attn_gqa_prefill.comp (flags bit 9, 34 u32 for D=128).
    static inline void dequant_s8_tok(const uint32_t* __restrict__ src, uint32_t D, float* __restrict__ out) {
        if (D < 64u || (D & 63u) != 0u || D > 512u) return;
        const uint32_t n_q_w  = D >> 2u;
        const uint32_t n_sc_w = D >> 6u;
        const uint32_t ng     = D >> 5u;
        float sc[16];
        for (uint32_t i = 0; i < n_sc_w; ++i) {
            uint32_t pw = src[n_q_w + i];
            sc[i * 2u + 0u] = fp16_to_f32((uint16_t)(pw & 0xFFFFu));
            sc[i * 2u + 1u] = fp16_to_f32((uint16_t)(pw >> 16u));
        }
        const int8_t* kb = reinterpret_cast<const int8_t*>(src);
        for (uint32_t g = 0; g < ng; ++g) {
            const float s = sc[g];
            const uint32_t base = g << 5u;
            for (uint32_t i = 0; i < 32u; ++i) out[base + i] = (float)kb[base + i] * s;
        }
    }

    // Quantize float[D] -> lossless 8-bit Q8_K32 S8 token-head [s8_head_stride(D) uint32]
    // Matches shaders/attn_gqa_step.comp Phase 0 bit-for-bit.
    static inline void quant_f32_to_s8(const float* __restrict__ src, uint32_t D, uint32_t* __restrict__ dst) {
        if (D < 64u || (D & 63u) != 0u || D > 512u) return;
        const uint32_t n_q_w  = D >> 2u;
        const uint32_t n_sc_w = D >> 6u;
        const uint32_t ng     = D >> 5u;
        uint16_t sc16[16];
        for (uint32_t g = 0; g < ng; ++g) {
            const float* xv = src + (g << 5u);
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) {
                float a = std::fabs(xv[i]);
                if (a > amax) amax = a;
            }
            const float sc  = std::max(1e-7f, std::min(65504.0f, amax / 127.0f));
            const float inv = 1.0f / sc;
            sc16[g] = f32_to_fp16(sc);
            uint32_t* dw = dst + (g << 3u);
            for (uint32_t w = 0; w < 8u; ++w) {
                const uint32_t o = w << 2u;
                uint32_t b0 = (uint32_t)(uint8_t)(int8_t)std::max(-127, std::min(127, (int)std::lrintf(xv[o + 0u] * inv)));
                uint32_t b1 = (uint32_t)(uint8_t)(int8_t)std::max(-127, std::min(127, (int)std::lrintf(xv[o + 1u] * inv)));
                uint32_t b2 = (uint32_t)(uint8_t)(int8_t)std::max(-127, std::min(127, (int)std::lrintf(xv[o + 2u] * inv)));
                uint32_t b3 = (uint32_t)(uint8_t)(int8_t)std::max(-127, std::min(127, (int)std::lrintf(xv[o + 3u] * inv)));
                dw[w] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            }
        }
        for (uint32_t i = 0; i < n_sc_w; ++i) {
            dst[n_q_w + i] = (uint32_t)sc16[i * 2u] | ((uint32_t)sc16[i * 2u + 1u] << 16u);
        }
    }

    // Exact AVX2+F16C max_{g in 0..G-1} (q_g · k_tok) directly over lossless Q8_K32 S8 k_tok.
    // Keeps query vectors in exact FP32 (zero Q-quantization error; handles arbitrary G cleanly).
    static inline float max_g_dot_k_s8(const uint32_t* __restrict__ k_s8, uint32_t D, uint32_t G,
                                       const float* __restrict__ qf_base) {
        if (G == 0u || D < 64u || (D & 63u) != 0u || D > 512u) return -1e30f;
        const uint32_t ng     = D >> 5u; // 4 groups for D=128
        const uint32_t n_q_w  = D >> 2u; // 32 uint32 for D=128
        const uint32_t n_sc_w = D >> 6u; // 2 uint32 for D=128
        const int8_t*  kb     = reinterpret_cast<const int8_t*>(k_s8);
        alignas(32) float ksc_arr[16];
        for (uint32_t i = 0; i < n_sc_w; ++i) {
            uint32_t pw = k_s8[n_q_w + i];
#if defined(__AVX2__) && defined(__F16C__)
            ksc_arr[i * 2u + 0u] = _cvtsh_ss((uint16_t)(pw & 0xFFFFu));
            ksc_arr[i * 2u + 1u] = _cvtsh_ss((uint16_t)(pw >> 16u));
#else
            ksc_arr[i * 2u + 0u] = fp16_to_f32((uint16_t)(pw & 0xFFFFu));
            ksc_arr[i * 2u + 1u] = fp16_to_f32((uint16_t)(pw >> 16u));
#endif
        }
#if defined(__AVX2__)
        float best = -1e30f;
        for (uint32_t g0 = 0; g0 < G; g0 += 8u) {
            const uint32_t gc = std::min<uint32_t>(8u, G - g0);
            __m256 acc[8];
            for (uint32_t i = 0; i < gc; ++i) acc[i] = _mm256_setzero_ps();
            for (uint32_t g = 0; g < ng; ++g) {
                const int8_t* kg = kb + (g << 5u);
                const __m256 k0  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(kg +  0))));
                const __m256 k1  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(kg +  8))));
                const __m256 k2  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(kg + 16))));
                const __m256 k3  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(kg + 24))));
                const __m256 vsc = _mm256_set1_ps(ksc_arr[g]);
                const uint32_t goff = g << 5u;
                for (uint32_t i = 0; i < gc; ++i) {
                    const float* qg = qf_base + (size_t)(g0 + i) * D + goff;
                    __m256 p = _mm256_mul_ps(k0, _mm256_loadu_ps(qg +  0));
                    p = _mm256_fmadd_ps(k1, _mm256_loadu_ps(qg +  8), p);
                    p = _mm256_fmadd_ps(k2, _mm256_loadu_ps(qg + 16), p);
                    p = _mm256_fmadd_ps(k3, _mm256_loadu_ps(qg + 24), p);
                    acc[i] = _mm256_fmadd_ps(p, vsc, acc[i]);
                }
            }
            for (uint32_t i = 0; i < gc; ++i) {
                __m128 hi = _mm256_extractf128_ps(acc[i], 1);
                __m128 lo = _mm256_castps256_ps128(acc[i]);
                __m128 s  = _mm_add_ps(lo, hi);
                s = _mm_hadd_ps(s, s);
                s = _mm_hadd_ps(s, s);
                float dot = _mm_cvtss_f32(s);
                if (dot > best) best = dot;
            }
        }
        return best;
#else
        float best = -1e30f;
        for (uint32_t gq = 0; gq < G; ++gq) {
            const float* qv = qf_base + (size_t)gq * D;
            float dot = 0.0f;
            for (uint32_t g = 0; g < ng; ++g) {
                const float sc = ksc_arr[g];
                const uint32_t base = g << 5u;
                float gsum = 0.0f;
                for (uint32_t i = 0; i < 32u; ++i) gsum += qv[base + i] * (float)kb[base + i];
                dot += gsum * sc;
            }
            if (dot > best) best = dot;
        }
        return best;
#endif
    }

    // Optional 2-bit asymmetric compression for ultra-low-RAM mode (OROCHI_KV_VAULT_VBITS=2)
    static inline void quant_f32_to_s2(const float* src, uint32_t D, uint32_t* dst) {
        uint32_t n_q_w = D >> 4u;
        uint32_t n_g32 = D >> 5u;
        uint32_t* sz_out = dst + n_q_w;
        for (uint32_t g = 0; g < n_g32; ++g) {
            const float* xv = src + (g << 5u);
            float lo = xv[0], hi = xv[0];
            for (int i = 1; i < 32; ++i) {
                if (xv[i] < lo) lo = xv[i];
                if (xv[i] > hi) hi = xv[i];
            }
            float sc = std::max(1e-8f, (hi - lo) / 3.0f);
            float inv = 1.0f / sc;
            uint32_t w0 = 0u, w1 = 0u;
            for (int i = 0; i < 16; ++i) {
                int q = (int)std::lrintf((xv[i] - lo) * inv);
                q = std::max(0, std::min(3, q));
                w0 |= ((uint32_t)q << (uint32_t)(i * 2));
            }
            for (int i = 0; i < 16; ++i) {
                int q = (int)std::lrintf((xv[16 + i] - lo) * inv);
                q = std::max(0, std::min(3, q));
                w1 |= ((uint32_t)q << (uint32_t)(i * 2));
            }
            dst[g * 2u + 0u] = w0;
            dst[g * 2u + 1u] = w1;
            sz_out[g] = (uint32_t)f32_to_fp16(sc) | ((uint32_t)f32_to_fp16(lo) << 16u);
        }
    }

    static inline void dequant_s2_to_s4(const uint32_t* __restrict__ src, uint32_t D, uint32_t* __restrict__ dst) {
        uint32_t n_q_w   = D >> 4u;
        uint32_t n_g32   = D >> 5u;
        uint32_t n_nib_w = D >> 3u;
        const uint32_t* sz_in = src + n_q_w;
        uint16_t s4_sc[16];
        for (uint32_t g = 0; g < n_g32; ++g) {
            uint32_t sz = sz_in[g];
            float sc = fp16_to_f32((uint16_t)(sz & 0xFFFFu));
            float lo = fp16_to_f32((uint16_t)(sz >> 16u));
            float hi = lo + 3.0f * sc;
            float amax = std::max(std::fabs(lo), std::fabs(hi));
            float out_sc = std::max(1e-8f, amax / 7.0f);
            float inv = 1.0f / out_sc;
            s4_sc[g] = f32_to_fp16(out_sc);
            uint32_t lut[4];
            for (int lv = 0; lv < 4; ++lv) {
                int q = (int)std::lrintf((lo + (float)lv * sc) * inv);
                lut[lv] = (uint32_t)(std::max(-8, std::min(7, q)) + 8);
            }
            uint32_t w0 = src[g * 2u + 0u];
            uint32_t w1 = src[g * 2u + 1u];
            dst[g * 4u + 0u] = lut[(w0 >>  0u) & 3u]        | (lut[(w0 >>  2u) & 3u] <<  4u)
                             | (lut[(w0 >>  4u) & 3u] <<  8u) | (lut[(w0 >>  6u) & 3u] << 12u)
                             | (lut[(w0 >>  8u) & 3u] << 16u) | (lut[(w0 >> 10u) & 3u] << 20u)
                             | (lut[(w0 >> 12u) & 3u] << 24u) | (lut[(w0 >> 14u) & 3u] << 28u);
            dst[g * 4u + 1u] = lut[(w0 >> 16u) & 3u]        | (lut[(w0 >> 18u) & 3u] <<  4u)
                             | (lut[(w0 >> 20u) & 3u] <<  8u) | (lut[(w0 >> 22u) & 3u] << 12u)
                             | (lut[(w0 >> 24u) & 3u] << 16u) | (lut[(w0 >> 26u) & 3u] << 20u)
                             | (lut[(w0 >> 28u) & 3u] << 24u) | (lut[(w0 >> 30u) & 3u] << 28u);
            dst[g * 4u + 2u] = lut[(w1 >>  0u) & 3u]        | (lut[(w1 >>  2u) & 3u] <<  4u)
                             | (lut[(w1 >>  4u) & 3u] <<  8u) | (lut[(w1 >>  6u) & 3u] << 12u)
                             | (lut[(w1 >>  8u) & 3u] << 16u) | (lut[(w1 >> 10u) & 3u] << 20u)
                             | (lut[(w1 >> 12u) & 3u] << 24u) | (lut[(w1 >> 14u) & 3u] << 28u);
            dst[g * 4u + 3u] = lut[(w1 >> 16u) & 3u]        | (lut[(w1 >> 18u) & 3u] <<  4u)
                             | (lut[(w1 >> 20u) & 3u] <<  8u) | (lut[(w1 >> 22u) & 3u] << 12u)
                             | (lut[(w1 >> 24u) & 3u] << 16u) | (lut[(w1 >> 26u) & 3u] << 20u)
                             | (lut[(w1 >> 28u) & 3u] << 24u) | (lut[(w1 >> 30u) & 3u] << 28u);
        }
        uint32_t n_sc_w = D >> 6u;
        for (uint32_t i = 0; i < n_sc_w; ++i) {
            dst[n_nib_w + i] = (uint32_t)s4_sc[i * 2u] | ((uint32_t)s4_sc[i * 2u + 1u] << 16u);
        }
    }

    // Pure-memcpy flush of host-staged chunk into 16-token lossless S4 or S8 CPU Vault pages!
    void compress_staged_chunk(CpuPool& pool, uint64_t chunk_abs_pos0, uint32_t n_chunk) {
        const uint32_t* stg_k = (const uint32_t*)b_stg_k.mapped;
        const uint32_t* stg_v = (const uint32_t*)b_stg_v.mapped;
        if (!stg_k || !stg_v || page_size == 0u) return;
        const uint32_t n_pages_add = n_chunk / page_size;
        if (n_pages_add == 0u) return;
        const size_t nL = layers.size();
        const bool use_v2 = (!kv_s8 && v_bits == 2u);

        std::vector<size_t> layer_stg_off(nL, 0);
        size_t cur = 0;
        for (size_t i = 0; i < nL; ++i) {
            const uint32_t kvs = layers[i].kv_stride ? layers[i].kv_stride : layers[i].s4_stride;
            layer_stg_off[i] = cur;
            cur += (size_t)layers[i].n_kv * (size_t)n_chunk * (size_t)kvs;
        }
        std::vector<size_t> base_page(nL, 0);
        for (size_t i = 0; i < nL; ++i) {
            base_page[i] = layers[i].pages.size();
            layers[i].pages.resize(base_page[i] + n_pages_add);
        }

        pool.run([&](int tid, int nt) {
            float vtmp[512];
            for (size_t idx = (size_t)tid; idx < nL; idx += (size_t)nt) {
                auto& vl = layers[idx];
                const uint32_t D   = vl.head_dim;
                const uint32_t kvs = vl.kv_stride ? vl.kv_stride : vl.s4_stride;
                const uint32_t s2s = vl.s2_stride;
                const uint32_t* lk = stg_k + layer_stg_off[idx];
                const uint32_t* lv = stg_v + layer_stg_off[idx];
                for (uint32_t p = 0; p < n_pages_add; ++p) {
                    auto& pg = vl.pages[base_page[idx] + p];
                    pg.pos_start = (uint32_t)(chunk_abs_pos0 + (uint64_t)p * page_size);
                    pg.n_toks    = page_size;
                    pg.k_s4.resize((size_t)vl.n_kv * page_size * kvs);
                    if (use_v2) pg.v_s2.resize((size_t)vl.n_kv * page_size * s2s);
                    else        pg.v_s4.resize((size_t)vl.n_kv * page_size * kvs);

                    for (uint32_t h = 0; h < vl.n_kv; ++h) {
                        const uint32_t* hk = lk + (size_t)h * n_chunk * kvs + (size_t)(p * page_size) * kvs;
                        const uint32_t* hv = lv + (size_t)h * n_chunk * kvs + (size_t)(p * page_size) * kvs;
                        uint32_t* dk = pg.k_s4.data() + (size_t)h * page_size * kvs;
                        std::memcpy(dk, hk, (size_t)page_size * kvs * sizeof(uint32_t));
                        if (!use_v2) {
                            uint32_t* dv = pg.v_s4.data() + (size_t)h * page_size * kvs;
                            std::memcpy(dv, hv, (size_t)page_size * kvs * sizeof(uint32_t));
                        } else {
                            uint32_t* dv2 = pg.v_s2.data() + (size_t)h * page_size * s2s;
                            for (uint32_t t = 0; t < page_size; ++t) {
                                dequant_s4_tok(hv + (size_t)t * kvs, D, vtmp);
                                quant_f32_to_s2(vtmp, D, dv2 + (size_t)t * s2s);
                            }
                        }
                    }
                }
            }
        });
    }

    // 100% Exact Full-Vault AVX2+F16C Page Recall across ALL CPU threads:
    //   - Zero Stage-1 bounding-box drops: scores EVERY vaulted token across all pages!
    //   - Parallelized across all (h, p) pairs so all 8+ CPU threads run at 100% utilization!
    //   - Stages ONLY heads whose Top-K changed (per-head dirty-skip) via pure memcpy!
    uint32_t select_and_stage_recall(CpuPool& pool, int li, const float* q_rot, uint32_t n_q, uint64_t& changed_mask) {
        changed_mask = 0ULL;
        int vi = (li >= 0 && li < (int)layer_to_vault.size()) ? layer_to_vault[li] : -1;
        if (vi < 0) return 0u;
        auto& vl = layers[vi];
        const uint32_t np = (uint32_t)vl.pages.size();
        if (np == 0u) return 0u;

        const uint32_t K = std::min(recall_top_k, np);
        const uint32_t D = vl.head_dim;
        const uint32_t G = n_q / std::max(1u, vl.n_kv);
        const uint32_t ng = D >> 5u;
        const uint32_t kvs = vl.kv_stride ? vl.kv_stride : vl.s4_stride;
        const uint32_t s2s = vl.s2_stride;
        const uint32_t out_toks = K * page_size;
        const bool is_s8 = kv_s8;
        const bool use_v2 = (!is_s8 && v_bits == 2u);
        uint32_t* stg_k = (uint32_t*)b_stg_k.mapped;
        uint32_t* stg_v = (uint32_t*)b_stg_v.mapped;
        if (!stg_k || !stg_v) return 0u;

        // Fast path: entire Vault fits in VRAM recall slots -> zero scoring needed!
        if (K == np) {
            for (uint32_t h = 0; h < vl.n_kv; ++h) {
                std::vector<int> picked(np);
                for (uint32_t p = 0; p < np; ++p) picked[p] = (int)p;
                if (vl.last_recalled[h] == picked && vl.recalled_toks == out_toks) continue;
                if (h < 64u) changed_mask |= (1ULL << h);
                vl.last_recalled[h] = std::move(picked);
                uint32_t* dst_hk = stg_k + (size_t)h * out_toks * kvs;
                uint32_t* dst_hv = stg_v + (size_t)h * out_toks * kvs;
                for (uint32_t k = 0; k < np; ++k) {
                    const auto& pg = vl.pages[k];
                    const uint32_t* src_k = pg.k_s4.data() + (size_t)h * page_size * kvs;
                    std::memcpy(dst_hk + (size_t)(k * page_size) * kvs, src_k, (size_t)page_size * kvs * sizeof(uint32_t));
                    if (!use_v2) {
                        const uint32_t* src_v = pg.v_s4.data() + (size_t)h * page_size * kvs;
                        std::memcpy(dst_hv + (size_t)(k * page_size) * kvs, src_v, (size_t)page_size * kvs * sizeof(uint32_t));
                    } else {
                        const uint32_t* src_v = pg.v_s2.data() + (size_t)h * page_size * s2s;
                        for (uint32_t t = 0; t < page_size; ++t)
                            dequant_s2_to_s4(src_v + (size_t)t * s2s, D, dst_hv + (size_t)(k * page_size + t) * kvs);
                    }
                }
            }
            vl.recalled_toks = out_toks;
            return out_toks;
        }

        // Copy Q once into L1-resident memory (quantize to int8 only for 4-bit S4 Vault)
        std::vector<float> q_local((size_t)n_q * D);
        std::memcpy(q_local.data(), q_rot, q_local.size() * sizeof(float));
        std::vector<int8_t> qx;
        std::vector<float>  qs, qb;
        if (!is_s8) {
            qx.resize((size_t)n_q * D);
            qs.resize((size_t)n_q * ng);
            qb.resize((size_t)n_q * ng);
            for (uint32_t qh = 0; qh < n_q; ++qh) {
                quant_q_for_s4_kv(q_local.data() + (size_t)qh * D, D,
                                  qx.data() + (size_t)qh * D,
                                  qs.data() + (size_t)qh * ng,
                                  qb.data() + (size_t)qh * ng);
            }
        }

        // Score ALL (h, p) pairs across ALL CPU threads (100% thread utilization!)
        const uint32_t total_hp = vl.n_kv * np;
        std::vector<float> page_scores((size_t)total_hp, -1e30f);

        pool.run([&](int tid, int nt) {
            for (uint32_t hp = (uint32_t)tid; hp < total_hp; hp += (uint32_t)nt) {
                uint32_t h = hp / np;
                uint32_t p = hp - h * np;
                const float* qf_h = q_local.data() + (size_t)(h * G) * D;
                const uint32_t* pk = vl.pages[p].k_s4.data() + (size_t)h * page_size * kvs;
                float best_tok = -1e30f;
                if (is_s8) {
                    for (uint32_t t = 0; t < page_size; ++t) {
                        float sc = max_g_dot_k_s8(pk + (size_t)t * kvs, D, G, qf_h);
                        if (sc > best_tok) best_tok = sc;
                    }
                } else {
                    const int8_t* qx_h = qx.data() + (size_t)(h * G) * D;
                    const float*  qs_h = qs.data() + (size_t)(h * G) * ng;
                    const float*  qb_h = qb.data() + (size_t)(h * G) * ng;
                    for (uint32_t t = 0; t < page_size; ++t) {
                        float sc = max_g_dot_k_s4(pk + (size_t)t * kvs, D, G, qx_h, qs_h, qb_h, qf_h);
                        if (sc > best_tok) best_tok = sc;
                    }
                }
                page_scores[hp] = best_tok;
            }
        });

        // Select Top-K pages per KV head and stage ONLY changed heads via pure memcpy
        std::vector<std::pair<float, int>> sc_buf(np);
        std::vector<int> picked(K);
        std::vector<int> debug_picked_h0;
        float debug_top_score_h0 = -1e30f;

        for (uint32_t h = 0; h < vl.n_kv; ++h) {
            const float* h_sc = page_scores.data() + (size_t)h * np;
            for (uint32_t p = 0; p < np; ++p) sc_buf[p] = {h_sc[p], (int)p};
            std::partial_sort(sc_buf.begin(), sc_buf.begin() + K, sc_buf.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (uint32_t k = 0; k < K; ++k) picked[k] = sc_buf[k].second;
            if (debug_recall && h == 0u) {
                debug_top_score_h0 = sc_buf[0].first;
                debug_picked_h0.assign(picked.begin(), picked.begin() + std::min<uint32_t>(K, 6u));
            }
            std::sort(picked.begin(), picked.end());

            if (vl.last_recalled[h] == picked && vl.recalled_toks == out_toks) continue;

            if (h < 64u) changed_mask |= (1ULL << h);
            vl.last_recalled[h] = picked;
            uint32_t* dst_hk = stg_k + (size_t)h * out_toks * kvs;
            uint32_t* dst_hv = stg_v + (size_t)h * out_toks * kvs;
            for (uint32_t k = 0; k < K; ++k) {
                const auto& pg = vl.pages[picked[k]];
                const uint32_t* src_k = pg.k_s4.data() + (size_t)h * page_size * kvs;
                std::memcpy(dst_hk + (size_t)(k * page_size) * kvs, src_k, (size_t)page_size * kvs * sizeof(uint32_t));
                if (!use_v2) {
                    const uint32_t* src_v = pg.v_s4.data() + (size_t)h * page_size * kvs;
                    std::memcpy(dst_hv + (size_t)(k * page_size) * kvs, src_v, (size_t)page_size * kvs * sizeof(uint32_t));
                } else {
                    const uint32_t* src_v = pg.v_s2.data() + (size_t)h * page_size * s2s;
                    for (uint32_t t = 0; t < page_size; ++t)
                        dequant_s2_to_s4(src_v + (size_t)t * s2s, D, dst_hv + (size_t)(k * page_size + t) * kvs);
                }
            }
        }
        vl.recalled_toks = out_toks;

        if (debug_recall && fresh_decode_tokens < 4u && (vi == 0 || vi == (int)layers.size() / 2 || vi == (int)layers.size() - 1)) {
            printf("[KV-VAULT DBG L%d tok=%u] np=%u top_score=%.2f top6_pos=[", li, fresh_decode_tokens, np, debug_top_score_h0);
            for (size_t i = 0; i < debug_picked_h0.size(); ++i)
                printf("%s%u", i ? "," : "", vl.pages[debug_picked_h0[i]].pos_start);
            printf("] chg=0x%llx\n", (unsigned long long)changed_mask);
            fflush(stdout);
        }
        return out_toks;
    }

    double vault_ram_mib() const {
        size_t bytes = 0;
        for (const auto& vl : layers) {
            for (const auto& pg : vl.pages) {
                bytes += (pg.k_s4.size() + pg.v_s4.size() + pg.v_s2.size()) * sizeof(uint32_t);
            }
        }
        return (double)bytes / 1048576.0;
    }
};

// Host-RAM Recurrent State Checkpoint Ring (0 MiB persistent VRAM)
struct RecurrentCheckpoint {
    std::vector<int> tok_ids;
    std::vector<uint8_t> state_bytes;
    std::vector<uint8_t> conv_bytes;
    std::vector<uint8_t> ple_conv_bytes;
    std::vector<uint8_t> qsa_acc_bytes;
    std::vector<uint8_t> qsa_tail_pool_bytes;
    uint32_t qsa_valid_pools = 0;
    uint32_t qsa_n_full_alloc = 0;
    uint32_t qsa_max_pools = 0;
    uint32_t qsa_d2 = 0;
    bool pinned = false;
    uint64_t last_used = 0;
};

static constexpr size_t MAX_CKPT_SLOTS = 6u;

static inline bool ckpt_ring_insert(std::vector<RecurrentCheckpoint>& ring,
                                    RecurrentCheckpoint&& ck,
                                    uint64_t& clock,
                                    size_t max_slots = MAX_CKPT_SLOTS) {
    if (ck.tok_ids.empty() || max_slots == 0u) return false;
    const size_t nbytes = ck.tok_ids.size() * sizeof(int);
    for (auto& e : ring) {
        if (e.tok_ids.size() == ck.tok_ids.size() &&
            std::memcmp(e.tok_ids.data(), ck.tok_ids.data(), nbytes) == 0) {
            e.last_used = ++clock;
            if (ck.pinned) e.pinned = true;
            return false;
        }
    }
    if (ring.empty() && ck.tok_ids.size() >= 2048u) ck.pinned = true;
    while (ring.size() >= max_slots) {
        size_t victim = ring.size();
        uint64_t best_lru = UINT64_MAX;
        // Prefer evicting the oldest unpinned entry
        for (size_t i = 0; i < ring.size(); ++i) {
            if (!ring[i].pinned && ring[i].last_used < best_lru) {
                best_lru = ring[i].last_used;
                victim = i;
            }
        }
        // Fallback if all slots are pinned: protect slot 0 when >= 2048 tokens
        if (victim == ring.size()) {
            const size_t start_i = (ring.size() > 1u && ring[0].pinned && ring[0].tok_ids.size() >= 2048u) ? 1u : 0u;
            for (size_t i = start_i; i < ring.size(); ++i) {
                if (ring[i].last_used < best_lru) {
                    best_lru = ring[i].last_used;
                    victim = i;
                }
            }
        }
        if (victim >= ring.size()) break;
        ring.erase(ring.begin() + (std::ptrdiff_t)victim);
    }
    ck.last_used = ++clock;
    ring.push_back(std::move(ck));
    return true;
}

static inline int ckpt_ring_find_deepest(const std::vector<RecurrentCheckpoint>& ring,
                                         const std::vector<int>& new_ids,
                                         bool has_swa,
                                         uint32_t swa_window,
                                         uint32_t swa_slots,
                                         uint64_t kv_high_water) {
    if (ring.empty() || new_ids.size() <= 1u) return -1;
    int best_idx = -1;
    size_t best_len = 0u;
    for (size_t i = 0; i < ring.size(); ++i) {
        const auto& c = ring[i];
        const size_t clen = c.tok_ids.size();
        if (clen == 0u || clen >= new_ids.size() || clen <= best_len) continue;
        if (has_swa) {
            if (swa_slots == 0u) continue;
            if (kv_high_water > (uint64_t)swa_slots) {
                if ((uint64_t)swa_slots <= (uint64_t)swa_window) continue;
                if ((kv_high_water - (uint64_t)clen) > ((uint64_t)swa_slots - (uint64_t)swa_window)) continue;
            }
        }
        if (std::memcmp(c.tok_ids.data(), new_ids.data(), clen * sizeof(int)) == 0) {
            best_len = clen;
            best_idx = (int)i;
        }
    }
    return best_idx;
}

static inline void ckpt_ring_invalidate_diverged(std::vector<RecurrentCheckpoint>& ring,
                                                 int pos0,
                                                 const int* tok_ids,
                                                 int B,
                                                 uint64_t& kv_high_water) {
    if (B <= 0 || !tok_ids) return;
    const uint64_t write_end = (uint64_t)std::max(0, pos0) + (uint64_t)B;
    if (pos0 >= 0) {
        size_t w = 0u;
        for (size_t i = 0u; i < ring.size(); ++i) {
            const auto& c = ring[i];
            bool diverged = false;
            if ((size_t)pos0 < c.tok_ids.size()) {
                const size_t overlap = std::min<size_t>((size_t)B, c.tok_ids.size() - (size_t)pos0);
                if (std::memcmp(c.tok_ids.data() + pos0, tok_ids, overlap * sizeof(int)) != 0) {
                    diverged = true;
                }
            }
            if (!diverged) {
                if (w != i) ring[w] = std::move(ring[i]);
                ++w;
            }
        }
        ring.resize(w);
    }
    if (ring.empty() && pos0 == 0) kv_high_water = write_end;
    else if (write_end > kv_high_water) kv_high_water = write_end;
}

} // namespace orochi
