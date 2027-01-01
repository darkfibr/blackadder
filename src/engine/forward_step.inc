// forward_step.inc — Single-token autoregressive decode step and SWA-safe LCP KV prefix matching
    void ensure_ckpt_staging(VkDeviceSize need_bytes) {
        if (b_ckpt_stg.buf && b_ckpt_stg.size >= need_bytes) return;
        free_buf(b_ckpt_stg);
        b_ckpt_stg = make_host_cached_buf(need_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    }

    bool save_recurrent_checkpoint(bool pinned = false) {
        const auto& C = model.cfg;
        if ((!C.has_deltanet && !C.has_mamba2) || kv_tok_ids.empty() || !dev || kv_vault.active) return false;
        if (!b_state.buf || !b_conv.buf) return false;
        // Skip duplicate before GPU copy
        const size_t nbytes_ids = kv_tok_ids.size() * sizeof(int);
        for (auto& e : ckpt_ring) {
            if (e.tok_ids.size() == kv_tok_ids.size() &&
                std::memcmp(e.tok_ids.data(), kv_tok_ids.data(), nbytes_ids) == 0) {
                e.last_used = ++ckpt_clock;
                if (pinned) e.pinned = true;
                return false;
            }
        }
        RecurrentCheckpoint ck;
        ck.tok_ids = kv_tok_ids;
        ck.pinned = pinned;

        const bool has_ple_buf = C.has_ple && b_ple_conv.buf != VK_NULL_HANDLE && b_ple_conv.size > 0;
        const bool has_qsa_buf = C.has_sparse_indexer && C.indexer_compress_ratio > 0 &&
                                 b_idx_pool_acc.buf != VK_NULL_HANDLE && b_idx_pool_acc.size > 0;
        uint32_t kpool = has_qsa_buf ? (uint32_t)std::max(1, C.indexer_compress_ratio) : 1u;
        uint32_t idim = has_qsa_buf ? (uint32_t)std::max(2, C.indexer_key_length) : 2u;
        uint32_t d2 = idim >> 1u;
        uint32_t n_full_alloc = has_qsa_buf ? (uint32_t)(b_idx_pool_acc.size / ((uint64_t)idim * 4ULL)) : 0u;
        uint32_t valid_pools = has_qsa_buf ? (uint32_t)(kv_tok_ids.size() / kpool) : 0u;
        bool has_tail_pool = has_qsa_buf && b_idx_pool_k.buf != VK_NULL_HANDLE && idx_max_pools > 0 &&
                             n_full_alloc > 0u && valid_pools < (uint32_t)idx_max_pools &&
                             (kv_tok_ids.size() % kpool) != 0u;

        const VkDeviceSize off_state = 0;
        const VkDeviceSize off_conv  = off_state + b_state.size;
        const VkDeviceSize off_ple   = off_conv + b_conv.size;
        const VkDeviceSize sz_ple    = has_ple_buf ? b_ple_conv.size : 0ULL;
        const VkDeviceSize off_qacc  = off_ple + sz_ple;
        const VkDeviceSize sz_qacc   = has_qsa_buf ? b_idx_pool_acc.size : 0ULL;
        const VkDeviceSize off_qtail = off_qacc + sz_qacc;
        const VkDeviceSize pool_row_bytes = (VkDeviceSize)d2 * 4ULL;
        const VkDeviceSize sz_qtail  = has_tail_pool ? ((VkDeviceSize)n_full_alloc * pool_row_bytes) : 0ULL;
        const VkDeviceSize total_sz  = off_qtail + sz_qtail;

        ensure_ckpt_staging(total_sz);
        begin_cmd();
        VkBufferCopy c_st{0, off_state, b_state.size};
        VkBufferCopy c_cv{0, off_conv,  b_conv.size};
        vkCmdCopyBuffer(cmd, b_state.buf, b_ckpt_stg.buf, 1, &c_st);
        vkCmdCopyBuffer(cmd, b_conv.buf,  b_ckpt_stg.buf, 1, &c_cv);
        if (has_ple_buf) {
            VkBufferCopy c_pl{0, off_ple, sz_ple};
            vkCmdCopyBuffer(cmd, b_ple_conv.buf, b_ckpt_stg.buf, 1, &c_pl);
        }
        if (has_qsa_buf) {
            VkBufferCopy c_qa{0, off_qacc, sz_qacc};
            vkCmdCopyBuffer(cmd, b_idx_pool_acc.buf, b_ckpt_stg.buf, 1, &c_qa);
        }
        if (has_tail_pool) {
            for (uint32_t fi = 0; fi < n_full_alloc; ++fi) {
                VkDeviceSize src_off = ((VkDeviceSize)fi * (VkDeviceSize)idx_max_pools + (VkDeviceSize)valid_pools) * pool_row_bytes;
                if (src_off + pool_row_bytes <= b_idx_pool_k.size) {
                    VkBufferCopy c_qt{src_off, off_qtail + (VkDeviceSize)fi * pool_row_bytes, pool_row_bytes};
                    vkCmdCopyBuffer(cmd, b_idx_pool_k.buf, b_ckpt_stg.buf, 1, &c_qt);
                }
            }
        }
        submit_and_wait();

        const uint8_t* mp = (const uint8_t*)b_ckpt_stg.mapped;
        ck.state_bytes.assign(mp + off_state, mp + off_state + b_state.size);
        ck.conv_bytes.assign(mp + off_conv, mp + off_conv + b_conv.size);
        if (has_ple_buf) ck.ple_conv_bytes.assign(mp + off_ple, mp + off_ple + sz_ple);
        if (has_qsa_buf) {
            ck.qsa_acc_bytes.assign(mp + off_qacc, mp + off_qacc + sz_qacc);
            ck.qsa_valid_pools = valid_pools;
            ck.qsa_n_full_alloc = n_full_alloc;
            ck.qsa_max_pools = (uint32_t)idx_max_pools;
            ck.qsa_d2 = d2;
            if (has_tail_pool) {
                ck.qsa_tail_pool_bytes.assign(mp + off_qtail, mp + off_qtail + sz_qtail);
            }
        }
        kv_high_water = std::max<uint64_t>(kv_high_water, (uint64_t)kv_tok_ids.size());
        return ckpt_ring_insert(ckpt_ring, std::move(ck), ckpt_clock, MAX_CKPT_SLOTS);
    }

    size_t try_restore_recurrent_checkpoint(const std::vector<int>& new_ids) {
        const auto& C = model.cfg;
        if (ckpt_ring.empty() || !dev || kv_vault.active) return 0u;
        bool has_swa = false;
        uint32_t swa_slots = 0u;
        if (C.sliding_window > 0) {
            for (int li = 0; li < C.num_hidden_layers && li < (int)kv_layer_max_slots.size(); ++li) {
                if (C.has_kv_cache_layer(li) && C.is_sliding_layer(li)) {
                    has_swa = true;
                    swa_slots = (swa_slots == 0u)
                        ? kv_layer_max_slots[(size_t)li]
                        : std::min(swa_slots, kv_layer_max_slots[(size_t)li]);
                }
            }
        }
        const int idx = ckpt_ring_find_deepest(ckpt_ring, new_ids, has_swa, (uint32_t)std::max(0, C.sliding_window), swa_slots, kv_high_water);
        if (idx < 0) return 0u;
        auto& ck = ckpt_ring[(size_t)idx];
        if (ck.state_bytes.size() != b_state.size || ck.conv_bytes.size() != b_conv.size) return 0u;
        const bool has_ple = !ck.ple_conv_bytes.empty() && b_ple_conv.buf != VK_NULL_HANDLE && ck.ple_conv_bytes.size() == b_ple_conv.size;
        const bool has_qsa = !ck.qsa_acc_bytes.empty() && b_idx_pool_acc.buf != VK_NULL_HANDLE && ck.qsa_acc_bytes.size() == b_idx_pool_acc.size;
        const bool has_qtail = has_qsa && !ck.qsa_tail_pool_bytes.empty() && b_idx_pool_k.buf != VK_NULL_HANDLE;

        const VkDeviceSize off_state = 0;
        const VkDeviceSize off_conv  = off_state + ck.state_bytes.size();
        const VkDeviceSize off_ple   = off_conv + ck.conv_bytes.size();
        const VkDeviceSize off_qacc  = off_ple + (has_ple ? ck.ple_conv_bytes.size() : 0ULL);
        const VkDeviceSize off_qtail = off_qacc + (has_qsa ? ck.qsa_acc_bytes.size() : 0ULL);
        const VkDeviceSize total_sz  = off_qtail + (has_qtail ? ck.qsa_tail_pool_bytes.size() : 0ULL);

        ensure_ckpt_staging(total_sz);
        uint8_t* mp = (uint8_t*)b_ckpt_stg.mapped;
        std::memcpy(mp + off_state, ck.state_bytes.data(), ck.state_bytes.size());
        std::memcpy(mp + off_conv,  ck.conv_bytes.data(),  ck.conv_bytes.size());
        if (has_ple)   std::memcpy(mp + off_ple,   ck.ple_conv_bytes.data(),      ck.ple_conv_bytes.size());
        if (has_qsa)   std::memcpy(mp + off_qacc,  ck.qsa_acc_bytes.data(),       ck.qsa_acc_bytes.size());
        if (has_qtail) std::memcpy(mp + off_qtail, ck.qsa_tail_pool_bytes.data(), ck.qsa_tail_pool_bytes.size());

        begin_cmd();
        VkBufferCopy c_st{off_state, 0, ck.state_bytes.size()};
        VkBufferCopy c_cv{off_conv,  0, ck.conv_bytes.size()};
        vkCmdCopyBuffer(cmd, b_ckpt_stg.buf, b_state.buf, 1, &c_st);
        vkCmdCopyBuffer(cmd, b_ckpt_stg.buf, b_conv.buf,  1, &c_cv);
        if (has_ple) {
            VkBufferCopy c_pl{off_ple, 0, ck.ple_conv_bytes.size()};
            vkCmdCopyBuffer(cmd, b_ckpt_stg.buf, b_ple_conv.buf, 1, &c_pl);
        }
        if (has_qsa) {
            VkBufferCopy c_qa{off_qacc, 0, ck.qsa_acc_bytes.size()};
            vkCmdCopyBuffer(cmd, b_ckpt_stg.buf, b_idx_pool_acc.buf, 1, &c_qa);
            if (b_idx_pool_k.buf && ck.qsa_n_full_alloc > 0u && ck.qsa_max_pools > 0u && ck.qsa_d2 > 0u) {
                const VkDeviceSize pool_row_bytes = (VkDeviceSize)ck.qsa_d2 * 4ULL;
                if (has_qtail && ck.qsa_valid_pools < ck.qsa_max_pools) {
                    for (uint32_t fi = 0; fi < ck.qsa_n_full_alloc; ++fi) {
                        VkDeviceSize dst_off = ((VkDeviceSize)fi * (VkDeviceSize)ck.qsa_max_pools + (VkDeviceSize)ck.qsa_valid_pools) * pool_row_bytes;
                        if (dst_off + pool_row_bytes <= b_idx_pool_k.size &&
                            (VkDeviceSize)(fi + 1u) * pool_row_bytes <= ck.qsa_tail_pool_bytes.size()) {
                            VkBufferCopy c_qt{off_qtail + (VkDeviceSize)fi * pool_row_bytes, dst_off, pool_row_bytes};
                            vkCmdCopyBuffer(cmd, b_ckpt_stg.buf, b_idx_pool_k.buf, 1, &c_qt);
                        }
                    }
                }
                const uint32_t new_pool_end = ck.qsa_valid_pools + (has_qtail ? 1u : 0u);
                if (new_pool_end < ck.qsa_max_pools) {
                    for (uint32_t fi = 0; fi < ck.qsa_n_full_alloc; ++fi) {
                        VkDeviceSize z_off = ((VkDeviceSize)fi * (VkDeviceSize)ck.qsa_max_pools + (VkDeviceSize)new_pool_end) * pool_row_bytes;
                        VkDeviceSize z_len = (VkDeviceSize)(ck.qsa_max_pools - new_pool_end) * pool_row_bytes;
                        if (z_off < b_idx_pool_k.size) {
                            z_len = std::min(z_len, b_idx_pool_k.size - z_off);
                            vkCmdFillBuffer(cmd, b_idx_pool_k.buf, z_off, z_len, 0);
                        }
                    }
                }
            }
        }
        transfer_barrier();
        submit_and_wait();

        ck.last_used = ++ckpt_clock;
        kv_tok_ids = ck.tok_ids;
        recent_toks.clear();
        ngram_cooldown = 0;
        ngram_zero_streak = 0;
        mrope_pos_delta = 0;
        for (auto& v : stp_trace) std::fill(v.begin(), v.end(), 0.0f);
        reset_mtp_state();
        return ck.tok_ids.size();
    }

    size_t match_prefix(const std::vector<int>& ids) {
        const auto& C = model.cfg;
        uint32_t swa_slots = 0u;
        for (int li = 0; li < C.num_hidden_layers && li < (int)kv_layer_max_slots.size(); ++li) {
            if (C.has_kv_cache_layer(li) && C.is_sliding_layer(li)) {
                swa_slots = (swa_slots == 0u)
                    ? kv_layer_max_slots[(size_t)li]
                    : std::min(swa_slots, kv_layer_max_slots[(size_t)li]);
            }
        }
        const size_t old_len = kv_tok_ids.size();
        const size_t lcp = KvVault::compute_safe_prefix_reuse(
            C, kv_tok_ids, ids, swa_slots, kv_vault.active, mtp_active);
        if (lcp > 0u) {
            recent_toks.clear();
            if (lcp < old_len) {
                kv_tok_ids.resize(lcp);
                ngram_cooldown = 0;
                ngram_zero_streak = 0;
                mrope_pos_delta = 0;
            }
            return lcp;
        }
        if (!ckpt_ring.empty()) {
            auto t_ck0 = std::chrono::steady_clock::now();
            const size_t restored = try_restore_recurrent_checkpoint(ids);
            if (restored > 0u) {
                double ck_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ck0).count();
                printf("[OROCHI CHECKPOINT HIT] Restored %zu/%zu cached recurrent+KV tokens in %.1f ms (0s re-prefill!)\n",
                       restored, ids.size(), ck_ms);
                fflush(stdout);
                return restored;
            }
        }
        return 0u;
    }

    // Cooperative cancellation callback slot (zero overhead when unset; works both cross-thread via
    // cancel_requested and same-thread via ScopedCancelProbe).
    using CancelProbeFn = bool (*)(void*);
    struct CancelProbeSlot {
        CancelProbeFn fn = nullptr;
        void* ctx = nullptr;
    };
    static CancelProbeSlot& cancel_probe_slot() noexcept {
        thread_local CancelProbeSlot slot{};
        return slot;
    }
    struct ScopedCancelProbe {
        CancelProbeSlot prev;
        ScopedCancelProbe(CancelProbeFn fn, void* ctx) noexcept : prev(cancel_probe_slot()) {
            cancel_probe_slot() = CancelProbeSlot{fn, ctx};
        }
        ~ScopedCancelProbe() noexcept {
            cancel_probe_slot() = prev;
        }
        ScopedCancelProbe(const ScopedCancelProbe&) = delete;
        ScopedCancelProbe& operator=(const ScopedCancelProbe&) = delete;
    };
    bool check_cancel_requested() noexcept {
        if (cancel_requested.load(std::memory_order_relaxed)) return true;
        const CancelProbeSlot slot = cancel_probe_slot();
        if (slot.fn && slot.fn(slot.ctx)) {
            cancel_requested.store(true, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    int step(int tok_id, int pos, bool skip_lm = false) {
        if (check_cancel_requested()) return 0;
        if (model.cfg.is_dory2) {
            if (tok_id < 0 || tok_id >= model.cfg.vocab_size) tok_id = 0;
            if (pos == 0) kv_tok_ids.clear();
            if (pos == (int)kv_tok_ids.size()) kv_tok_ids.push_back(tok_id);
            return step_dory2(tok_id, pos, skip_lm);
        }
        const auto& C = model.cfg;
        int H = C.hidden_size, I = C.intermediate_size, V = C.vocab_size;
        if (tok_id < 0 || tok_id >= V) tok_id = 0;
        ckpt_ring_invalidate_diverged(ckpt_ring, pos, &tok_id, 1, kv_high_water);
        if (pos == 0) { kv_tok_ids.clear(); kv_vault.reset(); }
        if (pos == (int)kv_tok_ids.size()) kv_tok_ids.push_back(tok_id);

        if (kv_vault.active) kv_vault_flush_if_needed(1u);
        const uint32_t kv_wslot = kv_vault.active ? kv_vault.hot_len : (uint32_t)pos;
        const uint32_t kv_hlen  = kv_vault.active ? (kv_vault.hot_len + 1u) : ((uint32_t)pos + 1u);
        const bool kv_do_refresh = kv_vault.has_vault_pages() &&
            (kv_vault.recalled_len == 0u || kv_vault.fresh_decode_tokens < kv_vault.fresh_refresh_toks ||
             (kv_vault.decode_ticks_since_recall % kv_vault.recall_stride) == 0u);
        uint32_t kv_step_rlen = kv_vault.has_vault_pages() ? kv_vault.recalled_len : 0u;

        float* io = (float*)b_io.mapped;
        const uint16_t* erow = model.embed_bf16.data() + (size_t)tok_id * H;
        const float esc = C.embed_scale;
        for (int i = 0; i < H; ++i) io[i] = bf16_to_f32(erow[i]) * esc;
        if (C.embed_rms_norm) {
            double ss = 0.0;
            for (int i = 0; i < H; ++i) ss += (double)io[i] * (double)io[i];
            float inv = 1.0f / std::sqrt((float)(ss / (double)H) + C.rms_norm_eps);
            for (int i = 0; i < H; ++i) io[i] *= inv;
        }

        if (C.has_ple) {
            const size_t ple_f = (size_t)C.ple_num_heads * (size_t)C.ple_dim;
            if (!model.ple_mmap.lookup_token(kv_tok_ids.data(), (int)kv_tok_ids.size(), pos, 0, C, ple_host_buf.data())) {
                fprintf(stderr, "[OROCHI ERR] PLE lookup_token failed at pos=%d!\n", pos);
                std::exit(1);
            }
            std::memcpy(b_ple_emb_stg.mapped, ple_host_buf.data(), ple_f * 4ULL);
        }

        begin_cmd();
        if (pos == 0) {
            if (C.has_mamba2) {
                vkCmdFillBuffer(cmd, b_state.buf, 0, b_state.size, 0);
                vkCmdFillBuffer(cmd, b_conv.buf,  0, b_conv.size,  0);
            }
            if (C.has_ple) vkCmdFillBuffer(cmd, b_ple_conv.buf, 0, b_ple_conv.size, 0);
            if (C.has_sparse_indexer && b_idx_pool_acc.buf) vkCmdFillBuffer(cmd, b_idx_pool_acc.buf, 0, b_idx_pool_acc.size, 0);
            if (mtp_active && b_mtp_h_pending.buf) { // [v1.2-mtp]
                vkCmdFillBuffer(cmd, b_mtp_h_pending.buf, 0, b_mtp_h_pending.size, 0);
                mtp_synced_len = 0;
            }
        }
        if (C.has_hc) {
            for (int s = 0; s < C.n_hc; ++s) {
                VkBufferCopy c_emb{0, (VkDeviceSize)s * H * 4ULL, (VkDeviceSize)H * 4ULL};
                vkCmdCopyBuffer(cmd, b_io.buf, b_hc_x.buf, 1, &c_emb);
            }
        } else {
            VkBufferCopy c_emb{0, 0, (VkDeviceSize)H * 4};
            vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &c_emb);
        }
        if (C.has_ple) {
            VkBufferCopy c_ple{0, 0, (VkDeviceSize)((size_t)C.ple_num_heads * (size_t)C.ple_dim * 4ULL)};
            vkCmdCopyBuffer(cmd, b_ple_emb_stg.buf, b_ple_emb.buf, 1, &c_ple);
        }
        transfer_barrier();

        struct GemvS4PC      { uint32_t q, s, xo, yo, M, K, add; float sc; };
        struct GemvGUActPC   { uint32_t gq, gs, uq, us, M, K, act_mode; };
        struct GemvS4TransPC { uint32_t q, s, K, H, add; float sc; };
        struct RmsPC         { uint32_t w, N; float eps; uint32_t opw; };
        struct RmsFusedPC    { uint32_t mode, H, w_post, w_next; float eps_post, eps_next, layer_scalar; uint32_t opw; };
        struct VecPC         { uint32_t mode, N; float sc; uint32_t pad; };
        struct AttnPC {
            uint32_t ph, kv_base, pos, max_slots, nq, nkv, D, rd, flags, qn, kn, qb, kb, vb;
            float eps, theta, asc;
            uint32_t n_splits, win_len, write_slot, hot_len, recall_base, recall_len;
            int32_t mrope_delta; // [v2.0-vision]
        };

        auto emit_s4 = [&](const VkPipe* sl, const S4Matrix& m) {
            GemvS4PC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2), 0, 0, (uint32_t)m.M, (uint32_t)m.K, 0, 1.0f};
            dispatch(sl[m.slab_id], &pc, sizeof(pc), ((uint32_t)m.M + 7u) / 8u); // [v1.2-platform]
        };
        auto emit_w = [&](const VkPipe* sl, const VkPipe& s8p, const S4Matrix& m) {
            GemvS4PC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2), 0, 0, (uint32_t)m.M, (uint32_t)m.K, 0, 1.0f};
            const VkPipe& pp = (m.fmt == FMT_S8 && s8p.pipe) ? s8p : sl[m.slab_id];
            dispatch(pp, &pc, sizeof(pc), ((uint32_t)m.M + 7u) / 8u);
        };
        struct HcPC  { uint32_t mode, B, H, n_hc, R, lo_stride, norm_off; float eps, inv_nhc; };
        struct PlePC { uint32_t mode, B, H, n_hc, pos0, kern, dil, nk, nq, nc, cw; float eps; uint32_t save; };
        struct IdxPC { uint32_t mode, full_idx, max_pools, pos0, B, idx_dim, n_h, rot_dim, kpool, n_complete, top_pools, k_norm_off, q_norm_off; float eps, rope_theta, inv_sqrt_d; int32_t mrope_delta; }; // [v2.0-vision]
        const float inv_nhc = C.has_hc ? (1.0f / (float)C.n_hc) : 1.0f;
        const uint32_t hc_lo_str = C.has_hc ? (uint32_t)(C.hc_low_rank + C.n_hc) : 0u;
        auto emit_hc_mix_1 = [&](uint32_t norm_off, const S4Matrix& m_dn, const S4Matrix& m_up, uint32_t lo_str) {
            HcPC h0{0u, 1u, (uint32_t)H, (uint32_t)C.n_hc, (uint32_t)C.hc_low_rank, lo_str, norm_off, C.rms_norm_eps, inv_nhc};
            dispatch2d(p_hc_ops_attn, &h0, sizeof(h0), (uint32_t)C.n_hc, 1u);
            barrier();
            GemvS4PC gd{(uint32_t)(m_dn.off_q >> 4), (uint32_t)(m_dn.off_s >> 2), 0u, 0u, (uint32_t)m_dn.M, (uint32_t)m_dn.K, 0u, inv_nhc};
            dispatch((m_dn.fmt == FMT_S8 && p_s8_hc_dn.pipe) ? p_s8_hc_dn : p_hc_dn[m_dn.slab_id], &gd, sizeof(gd), ((uint32_t)m_dn.M + 7u) / 8u);
            barrier();
            HcPC h1{1u, 1u, (uint32_t)H, (uint32_t)C.n_hc, (uint32_t)C.hc_low_rank, lo_str, norm_off, C.rms_norm_eps, inv_nhc};
            dispatch(p_hc_ops_attn, &h1, sizeof(h1), ((uint32_t)C.hc_low_rank + 255u) / 256u);
            barrier();
            GemvS4PC gu{(uint32_t)(m_up.off_q >> 4), (uint32_t)(m_up.off_s >> 2), 0u, 0u, (uint32_t)m_up.M, (uint32_t)m_up.K, 0u, 1.0f};
            dispatch((m_up.fmt == FMT_S8 && p_s8_hc_up.pipe) ? p_s8_hc_up : p_hc_up[m_up.slab_id], &gu, sizeof(gu), ((uint32_t)m_up.M + 7u) / 8u);
            barrier();
            HcPC h2{2u, 1u, (uint32_t)H, (uint32_t)C.n_hc, (uint32_t)C.hc_low_rank, lo_str, norm_off, C.rms_norm_eps, inv_nhc};
            dispatch(p_hc_ops_attn, &h2, sizeof(h2), ((uint32_t)H + 255u) / 256u);
            barrier();
        };
        auto emit_hc_combine_1 = [&](const VkPipe& hp, uint32_t lo_str) {
            HcPC h3{3u, 1u, (uint32_t)H, (uint32_t)C.n_hc, (uint32_t)C.hc_low_rank, lo_str, 0u, C.rms_norm_eps, inv_nhc};
            dispatch(hp, &h3, sizeof(h3), ((uint32_t)H + 255u) / 256u);
            barrier();
        };

        uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
        const float post_eps = (C.post_norm_eps > 0.0f) ? C.post_norm_eps : C.rms_norm_eps;
        uint32_t act_mode = C.use_gelu ? 4u : 0u;
        uint32_t lin_c = (uint32_t)(C.lin_nk * C.lin_kd * 2 + C.lin_nv * C.lin_vd);
        struct Mamba2PC {
            uint32_t mode, mamba_idx, n_head, head_dim, d_state, n_group, B, in_proj_stride, conv_dim, aout_stride;
            uint32_t conv_w_off, conv_b_off, dt_bias_off, ssm_a_off, ssm_d_off, ssm_norm_off;
            float rms_eps;
            uint32_t flags;
        };
        struct Relu2PC {
            uint32_t mode, N, top_k, bias_off, B, flags;
            float scale, norm_eps;
        };
        const uint32_t nh_aout_str = (uint32_t)std::max({C.max_q_dim(), std::max(1, C.lin_nv * C.lin_vd), C.has_mamba2 ? C.mamba_d_inner : 1});

        bool xn_ready = false;
        bool pending_hc_moe_combine_1 = false; // [v1.2-turbo] overlap HC combine with next-layer PLE k/v projections
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            if (check_cancel_requested()) { submit_and_wait(); return 0; }
            const auto& L = model.layers[li];

            if (C.is_nemotron_h) {
                // Single-sublayer Nemotron-H MoE block: pre-RMSNorm -> (Mamba-2 | NoPE GQA Attn | Non-Gated ReLU^2 MoE) -> residual
                if (!xn_ready) {
                    RmsFusedPC r1{0u, (uint32_t)H, 0u, L.in_ln_off, C.rms_norm_eps, C.rms_norm_eps, 1.0f, opw};
                    dispatch(p_rmsnorm_f, &r1, sizeof(r1), 1);
                    barrier();
                }
                xn_ready = false;
                VecPC va{1, (uint32_t)H, 1.0f, 0};

                if (C.is_mamba2_layer(li)) {
                    emit_w(p_sl_qkv, p_s8_qkv, L.wqkv);
                    barrier();
                    Mamba2PC mpc{0u, (uint32_t)L.lin_idx, (uint32_t)C.mamba_n_head, (uint32_t)C.mamba_head_dim,
                                 (uint32_t)C.mamba_d_state, (uint32_t)C.mamba_n_group, 1u,
                                 (uint32_t)C.mamba_in_proj_dim(), (uint32_t)C.mamba_conv_dim(), nh_aout_str,
                                 L.conv1d_off, L.in_a_off, L.dt_bias_off, L.alog_off, L.in_b_off, L.lin_norm_off,
                                 C.rms_norm_eps, 0u};
                    dispatch(p_mamba2_step, &mpc, sizeof(mpc), (mpc.conv_dim + 255u) / 256u);
                    barrier();
                    mpc.mode = 1u;
                    dispatch(p_mamba2_step, &mpc, sizeof(mpc), mpc.n_head);
                    barrier();
                    mpc.mode = 2u;
                    dispatch(p_mamba2_step, &mpc, sizeof(mpc), mpc.n_group);
                    barrier();
                    emit_w(p_sl_o, p_s8_o, L.wout);
                    barrier();
                    bool has_next_ln = (li + 1 < C.num_hidden_layers) || !skip_lm;
                    if (has_next_ln) {
                        uint32_t next_w = (li + 1 < C.num_hidden_layers) ? model.layers[li + 1].in_ln_off : model.final_norm_off;
                        RmsFusedPC rn{1u, (uint32_t)H, 0u, next_w, C.rms_norm_eps, C.rms_norm_eps, 1.0f, opw};
                        dispatch(p_rmsnorm_f, &rn, sizeof(rn), 1);
                        xn_ready = true;
                    } else {
                        dispatch(p_add_sub, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    }
                    barrier();
                    continue;
                } else if (C.is_attn_only_layer(li)) {
                    emit_w(p_sl_q, p_s8_q, L.wq);
                    emit_w(p_sl_k, p_s8_k, L.wk);
                    emit_w(p_sl_v, p_s8_v, L.wv);
                    barrier();
                    uint32_t lhd  = (uint32_t)(L.head_dim > 0 ? L.head_dim : C.head_dim);
                    uint32_t lnkv = (uint32_t)(L.n_kv > 0 ? L.n_kv : C.num_key_value_heads);
                    float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
                    uint32_t max_sp = MAX_ATTN_SPLITS;
                    if (const char* es = std::getenv("OROCHI_ATTN_SPLITS")) max_sp = (uint32_t)std::max(1, std::min((int)MAX_ATTN_SPLITS, std::atoi(es)));
                    uint32_t G = (uint32_t)C.num_attention_heads / std::max(1u, lnkv);
                    uint32_t g_chunks = (lhd == 128u) ? ((G + 15u) >> 4u) : ((G + 7u) >> 3u);
                    uint32_t base_wg = std::max(1u, lnkv * g_chunks);
                    auto pick_splits_nh = [&](uint32_t t_len) -> uint32_t {
                        if (t_len < 32u || max_sp <= 1u) return 1u;
                        uint32_t sp = (t_len >= 8192u) ? 64u : ((t_len >= 2048u) ? 32u : std::max(1u, (64u + base_wg - 1u) / base_wg));
                        sp = std::min(sp, max_sp);
                        sp = std::min(sp, std::max(1u, t_len / 8u));
                        uint32_t p2 = 1u; while ((p2 << 1u) <= sp) p2 <<= 1u;
                        return p2;
                    };
                    uint32_t n_splits = pick_splits_nh((uint32_t)pos + 1u);
                    AttnPC apc{0u, kv_layer_base_u32[li], (uint32_t)pos, kv_layer_max_slots[li],
                               (uint32_t)C.num_attention_heads, lnkv, lhd, 0u, kv_s8_active ? 512u : 0u,
                               0u, 0u, 0u, 0u, 0u,
                               C.rms_norm_eps, C.rope_theta, l_asc, n_splits, 0u,
                               kv_wslot, kv_hlen, kv_vault.hot_limit, 0u, 0};
                    dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads + lnkv);
                    if (kv_vault.has_vault_pages() && kv_vault.layer_to_vault[li] >= 0) {
                        uint32_t rlen = kv_vault_recall_for_layer(li, (uint32_t)C.num_attention_heads, lhd, kv_do_refresh);
                        apc.recall_len = rlen;
                        kv_step_rlen = rlen;
                        n_splits = pick_splits_nh(apc.hot_len + rlen);
                        apc.n_splits = n_splits;
                    } else {
                        barrier();
                    }
                    apc.ph = 1u;
                    dispatch2d(p_attn, &apc, sizeof(apc), lnkv * g_chunks, n_splits);
                    if (n_splits > 1u) {
                        barrier();
                        apc.ph = 2u;
                        dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads);
                    }
                    barrier();
                    emit_w(p_sl_o, p_s8_o, L.wo);
                    barrier();
                    bool has_next_ln = (li + 1 < C.num_hidden_layers) || !skip_lm;
                    if (has_next_ln) {
                        uint32_t next_w = (li + 1 < C.num_hidden_layers) ? model.layers[li + 1].in_ln_off : model.final_norm_off;
                        RmsFusedPC rn{1u, (uint32_t)H, 0u, next_w, C.rms_norm_eps, C.rms_norm_eps, 1.0f, opw};
                        dispatch(p_rmsnorm_f, &rn, sizeof(rn), 1);
                        xn_ready = true;
                    } else {
                        dispatch(p_add_sub, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    }
                    barrier();
                    continue;
                } else {
                    // Single-sublayer Non-Gated ReLU^2 MoE block ('E')
                    const int NE = C.num_experts, TK = C.num_experts_per_tok, MI = C.moe_intermediate_size;
                    const bool full_gpu_l  = allgpu_moe_step_enabled && (L.gpu_hot_experts == NE) && p_router_gpu.pipe &&
                                             L.gpu_exp_slab >= 0 && L.gpu_exp_slab < (int)p_nh_moe_gpu.size() &&
                                             p_nh_moe_gpu[L.gpu_exp_slab].pipe;
                    const bool full_pcie_l = allgpu_moe_step_enabled && (L.gpu_hot_experts == 0) && cpu_slab_gpu_active && p_router_gpu.pipe &&
                                             ((int)p_nh_moe_gpu.size() > n_s4_slabs) && p_nh_moe_gpu[n_s4_slabs].pipe;
                    if (full_gpu_l || full_pcie_l) {
                        // Zero-Stall 4-Wave Autonomous All-GPU MoE (0 submit_and_wait, 0 CPU readback, shared overlapped!)
                        struct NhMoeAllGpuPC {
                            uint32_t mode, H, MI, NE, TK, flags, act_mode, rbias_off;
                            uint32_t exp_base_u4, exp_base_s32, exp_one_u4, exp_one_s32;
                            uint32_t off_gq_u4, off_gs_s32, off_uq_u4, off_us_s32, off_dq_u4, off_ds_s32;
                            float routed_scale;
                        };
                        const VkPipe& pm = full_gpu_l ? p_nh_moe_gpu[L.gpu_exp_slab] : p_nh_moe_gpu[n_s4_slabs];
                        const uint64_t exp_base_b = full_gpu_l ? L.gpu_exp_off : L.cpu_exp_off;
                        const uint32_t SI_u = (uint32_t)C.shared_expert_intermediate_size;
                        uint32_t mflags = 1u /*sigmoid*/ | (C.norm_topk_prob ? 2u : 0u) |
                                          (L.has_shared_expert ? 8u : 0u) | (L.has_router_bias ? 16u : 0u) |
                                          32u /*nemotron_eps*/ | 64u /*add_res*/ | 128u /*rlog_off_H*/;
                        NhMoeAllGpuPC mpc{
                            0u, (uint32_t)H, (uint32_t)MI, (uint32_t)NE, (uint32_t)TK,
                            mflags, 5u /*ReLU^2 non-gated*/, L.router_bias_off,
                            (uint32_t)(exp_base_b >> 4), (uint32_t)(exp_base_b >> 2),
                            (uint32_t)(model.exp_one_bytes >> 4), (uint32_t)(model.exp_one_bytes >> 2),
                            0u, 0u,
                            (uint32_t)(model.exp_off_uq >> 4), (uint32_t)(model.exp_off_us >> 2),
                            (uint32_t)(model.exp_off_dq >> 4), (uint32_t)(model.exp_off_ds >> 2),
                            C.routed_scaling_factor
                        };
                        // Wave 1: Router GEMV || Shared Expert Up
                        struct RouterPC { uint32_t ro, so, H, ne; } rpc{L.router_off, L.sh_gate_off, (uint32_t)H, (uint32_t)NE};
                        dispatch(p_router_gpu, &rpc, sizeof(rpc), ((uint32_t)NE + 4u) / 4u);
                        if (L.has_shared_expert) emit_w(p_sl_u, p_s8_u, L.wup);
                        barrier();
                        // Wave 2: Top-K Sigmoid+Bias Router || Shared Expert ReLU^2
                        dispatch(pm, &mpc, sizeof(mpc), 1u);
                        if (L.has_shared_expert) {
                            Relu2PC r2s{0u, SI_u, 0u, 0xFFFFFFFFu, 1u, 0u, 1.0f, 0.0f};
                            dispatch(p_relu2_sh, &r2s, sizeof(r2s), (SI_u + 255u) / 256u);
                        }
                        barrier();
                        // Wave 3: All TK Experts Up + ReLU^2 || Shared Expert Down
                        mpc.mode = 1u;
                        dispatch2d(pm, &mpc, sizeof(mpc), ((uint32_t)MI + 7u) / 8u, (uint32_t)TK);
                        if (L.has_shared_expert) emit_w(p_sl_d, p_s8_d, L.wdown);
                        barrier();
                        // Wave 4: Fused TK Experts Down + Weighted Reduce + Shared Add -> b_x += out
                        mpc.mode = 2u;
                        dispatch(pm, &mpc, sizeof(mpc), ((uint32_t)H + 7u) / 8u);
                        barrier();
                        moe_gpu_hits_total += (uint64_t)TK;
                        allgpu_moe_step_layers_run++;
                        continue;
                    }

                    struct RouterPC { uint32_t ro, so, H, ne; } rpc{L.router_off, L.sh_gate_off, (uint32_t)H, (uint32_t)NE};
                    dispatch(p_router, &rpc, sizeof(rpc), ((uint32_t)NE + 4u) / 4u);
                    transfer_barrier();
                    VkBufferCopy c_xn{0, 0, (VkDeviceSize)H * 4};
                    vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_xn);
                    if (L.has_shared_expert) {
                        const uint32_t SI_u = (uint32_t)C.shared_expert_intermediate_size;
                        emit_w(p_sl_u, p_s8_u, L.wup);
                        barrier();
                        Relu2PC r2s{0u, SI_u, 0u, 0xFFFFFFFFu, 1u, 0u, 1.0f, 0.0f};
                        dispatch(p_relu2_sh, &r2s, sizeof(r2s), (SI_u + 255u) / 256u);
                        barrier();
                        emit_w(p_sl_d, p_s8_d, L.wdown);
                    }
                    submit_and_wait();
                    host_moe_step_syncs++;

                    const float* rb_moe = (const float*)b_rb.mapped;
                    const float* rlog = rb_moe + H;
                    std::vector<std::pair<float, int>> sc_e(NE);
                    std::vector<float> sig_raw(NE);
                    const float* rbias = L.has_router_bias ? (model.misc_f32.data() + L.router_bias_off) : nullptr;
                    for (int e = 0; e < NE; ++e) {
                        float s = 1.0f / (1.0f + std::exp(-rlog[e]));
                        sig_raw[e] = s;
                        sc_e[e] = {s + (rbias ? rbias[e] : 0.0f), e};
                    }
                    std::partial_sort(sc_e.begin(), sc_e.begin() + TK, sc_e.end(), [](const auto& a, const auto& b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                    });
                    double top_sum = 0.0;
                    for (int k = 0; k < TK; ++k) top_sum += (double)sig_raw[sc_e[k].second];
                    const double denom = std::max(6.103515625e-5, top_sum);
                    std::vector<std::pair<int, float>> gpu_hits, cpu_misses;
                    for (int k = 0; k < TK; ++k) {
                        int e = sc_e[k].second;
                        float raw_w = sig_raw[e];
                        float wt = (C.norm_topk_prob ? (float)((double)raw_w / denom) : raw_w) * C.routed_scaling_factor;
                        exp_hits[li][e]++;
                        int sl = exp_slot[li][e];
                        if (sl >= 0) { gpu_hits.push_back({sl, wt}); moe_gpu_hits_total++; }
                        else         { cpu_misses.push_back({-sl - 1, wt}); moe_cpu_misses_total++; }
                    }
                    if (!cpu_misses.empty()) std::memcpy(cpu_x.data(), rb_moe, (size_t)H * 4);

                    begin_cmd();
                    if (!gpu_hits.empty()) {
                        const VkPipe& peu = p_sl_eu[L.gpu_exp_slab];
                        const VkPipe& ped = p_sl_ed[L.gpu_exp_slab];
                        for (size_t k = 0; k < gpu_hits.size(); ++k) {
                            uint64_t eb = L.gpu_exp_off + (uint64_t)gpu_hits[k].first * model.exp_one_bytes;
                            GemvS4PC pu{(uint32_t)((eb + model.exp_off_uq) >> 4), (uint32_t)((eb + model.exp_off_us) >> 2),
                                        0u, (uint32_t)(k * MI), (uint32_t)MI, (uint32_t)H, 0u, 1.0f};
                            dispatch(peu, &pu, sizeof(pu), ((uint32_t)MI + 7u) / 8u);
                        }
                        barrier();
                        const uint32_t n_eh = (uint32_t)(gpu_hits.size() * (size_t)MI);
                        Relu2PC r2e{0u, n_eh, 0u, 0xFFFFFFFFu, 1u, 0u, 1.0f, 0.0f};
                        dispatch(p_relu2_e, &r2e, sizeof(r2e), (n_eh + 255u) / 256u);
                        barrier();
                        for (size_t k = 0; k < gpu_hits.size(); ++k) {
                            uint64_t eb = L.gpu_exp_off + (uint64_t)gpu_hits[k].first * model.exp_one_bytes;
                            GemvS4PC pd{(uint32_t)((eb + model.exp_off_dq) >> 4), (uint32_t)((eb + model.exp_off_ds) >> 2),
                                        (uint32_t)((k * MI) >> 2), (uint32_t)(k * H), (uint32_t)H, (uint32_t)MI, 0u, gpu_hits[k].second};
                            dispatch(ped, &pd, sizeof(pd), ((uint32_t)H + 7u) / 8u);
                        }
                        barrier();
                        VecPC ver{3u, (uint32_t)H, 1.0f, (uint32_t)gpu_hits.size()};
                        dispatch(p_ered, &ver, sizeof(ver), ((uint32_t)H + 255u) / 256u);
                        barrier();
                    }
                    if (L.has_shared_expert) {
                        VecPC vsh{1u, (uint32_t)H, 1.0f, 0u};
                        dispatch(p_add_sub, &vsh, sizeof(vsh), ((uint32_t)H + 255u) / 256u);
                    }
                    if (cpu_misses.empty()) {
                        barrier();
                        continue;
                    }
                    ORO_VK_CHECK(vkEndCommandBuffer(cmd));
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                    ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
                    ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));
                    run_cpu_moe_experts(L, cpu_x.data(), cpu_misses, cpu_sub.data());
                    ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
                    host_moe_step_syncs++;
                    begin_cmd();
                    std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                    dispatch(p_add_io, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    barrier();
                    continue;
                }
            }

            if (C.has_ple && L.has_ple) {
                emit_w(p_ple_k, p_s8_ple_k, L.ple_key);
                emit_w(p_ple_v, p_s8_ple_v, L.ple_value);
                barrier(); // drains ple_k/v AND any pending_hc_moe_combine_1 from layer li-1
                pending_hc_moe_combine_1 = false;
                PlePC ppc{0u, 1u, (uint32_t)H, (uint32_t)C.n_hc, (uint32_t)pos,
                          (uint32_t)C.ple_conv_kernel, (uint32_t)C.ple_ngram_size,
                          L.ple_norm_key_off, L.ple_norm_query_off, L.ple_norm_conv_off, L.ple_conv1d_off,
                          C.rms_norm_eps, 0u};
                dispatch(p_ple_fuse, &ppc, sizeof(ppc), (uint32_t)C.n_hc);
                barrier();
            } else if (pending_hc_moe_combine_1) {
                barrier();
                pending_hc_moe_combine_1 = false;
            }

            if (C.has_hc) {
                emit_hc_mix_1(L.hc_attn_norm_off, L.hc_attn_down_inject, L.hc_attn_up, hc_lo_str);
            } else if (!xn_ready) {
                RmsFusedPC r1{0u, (uint32_t)H, 0u, L.in_ln_off, C.rms_norm_eps, C.rms_norm_eps, 1.0f, opw};
                dispatch(p_rmsnorm_f, &r1, sizeof(r1), 1);
                barrier();
            }
            xn_ready = false;

            if (L.is_lin) {
                emit_w(p_sl_qkv, p_s8_qkv, L.wqkv);
                emit_w(p_sl_z,   p_s8_z,   L.wz);
                barrier();
                struct ConvPC { uint32_t w, st, C; } cpc{
                    L.conv1d_off, (uint32_t)(L.lin_idx * lin_c * C.lin_conv), lin_c
                };
                dispatch(p_conv1d, &cpc, sizeof(cpc), (lin_c + 255u) / 256u);
                barrier();
                uint32_t dn_nk = (uint32_t)C.lin_nk | (C.deltanet_tiled_v ? 0x80000000u : 0u) | (C.has_hc ? 0x40000000u : 0u);
                struct DnPC { uint32_t li, nk, nv, H, al, dt, nw, ia, ib; float eps, qsc; } dpc{
                    (uint32_t)L.lin_idx, dn_nk, (uint32_t)C.lin_nv, (uint32_t)H,
                    L.alog_off, L.dt_bias_off, L.lin_norm_off, L.in_a_off, L.in_b_off,
                    C.rms_norm_eps, 1.0f / std::sqrt((float)C.lin_kd)
                };
                dispatch(p_deltanet, &dpc, sizeof(dpc), (uint32_t)C.lin_nv);
                barrier();
                emit_w(p_sl_o, p_s8_o, L.wout);
            } else {
                bool qsa_active = false;
                if (!kv_vault.active && C.has_sparse_indexer && L.has_indexer && li < (int)layer_to_full_idx.size() && layer_to_full_idx[li] >= 0) {
                    emit_w(p_idx_k, p_s8_idx_k, L.idx_k);
                    barrier();
                    uint32_t fi = (uint32_t)layer_to_full_idx[li];
                    uint32_t kpool = (uint32_t)std::max(1, C.indexer_compress_ratio);
                    uint32_t idim = (uint32_t)C.indexer_key_length;
                    uint32_t inh = (uint32_t)C.indexer_head_count;
                    uint32_t lrd_i = (uint32_t)C.layer_rot_dim(li);
                    float l_th_i = C.layer_rope_theta(li);
                    uint32_t n_comp = std::min<uint32_t>(((uint32_t)pos + 1u) / kpool, (uint32_t)idx_max_pools);
                    IdxPC ipc{0u, fi, (uint32_t)idx_max_pools, (uint32_t)pos, 1u,
                              idim, inh, lrd_i, kpool,
                              n_comp, (uint32_t)idx_top_pools, L.idx_k_norm_off, L.idx_q_norm_off,
                              C.rms_norm_eps, l_th_i, 1.0f / std::sqrt((float)idim), mrope_pos_delta}; // [v2.0-vision]
                    dispatch(p_idx_ops, &ipc, sizeof(ipc), 1u);
                    if (n_comp > (uint32_t)idx_top_pools) {
                        emit_w(p_idx_q, p_s8_idx_q, L.idx_q);
                        barrier();
                        IdxPC ipc1{1u, fi, (uint32_t)idx_max_pools, (uint32_t)pos, 0u,
                                   idim, inh, lrd_i, kpool, n_comp, (uint32_t)idx_top_pools,
                                   L.idx_k_norm_off, L.idx_q_norm_off, C.rms_norm_eps, l_th_i, 1.0f / std::sqrt((float)idim), mrope_pos_delta}; // [v2.0-vision]
                        dispatch(p_idx_ops, &ipc1, sizeof(ipc1), inh);
                        barrier();
                        IdxPC ipc2 = ipc1; ipc2.mode = 2u;
                        dispatch(p_idx_ops, &ipc2, sizeof(ipc2), std::min<uint32_t>((n_comp + 3u) / 4u, KvVault::MAX_QSA_DISPATCH_X));
                        barrier();
                        // mode 3 writes cnt=top_pools at sel_p[0] and unique pool IDs at sel_p[1..top_pools]
                        IdxPC ipc3 = ipc1; ipc3.mode = 3u; ipc3.B = 0u;
                        dispatch(p_idx_ops, &ipc3, sizeof(ipc3), 1u);
                        qsa_active = true;
                    }
                }
                emit_w(p_sl_q, p_s8_q, L.wq);
                emit_w(p_sl_k, p_s8_k, L.wk);
                if (!L.k_eq_v) emit_w(p_sl_v, p_s8_v, L.wv);
                barrier();
                uint32_t lhd  = (uint32_t)(L.head_dim > 0 ? L.head_dim : C.head_dim);
                uint32_t lnkv = (uint32_t)(L.n_kv > 0 ? L.n_kv : C.num_key_value_heads);
                uint32_t lrd  = (uint32_t)C.layer_rot_dim(li);
                float l_theta = C.layer_rope_theta(li);
                float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
                uint32_t win_len = (L.is_sliding && C.sliding_window > 0) ? (uint32_t)C.sliding_window : 0u;
                uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                               | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                               | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                               | (C.layer_rope_prop(li) ? 64u : 0u)
                               | (qsa_active ? 128u : 0u);
                uint32_t max_sp = MAX_ATTN_SPLITS;
                if (const char* es = std::getenv("OROCHI_ATTN_SPLITS")) max_sp = (uint32_t)std::max(1, std::min((int)MAX_ATTN_SPLITS, std::atoi(es)));
                uint32_t eff_t = qsa_active
                    ? ((uint32_t)idx_top_pools * (uint32_t)std::max(1, C.indexer_compress_ratio) + (((uint32_t)pos + 1u) & 3u))
                    : ((win_len > 0u) ? std::min<uint32_t>((uint32_t)pos + 1u, win_len) : ((uint32_t)pos + 1u));
                uint32_t G = (uint32_t)C.num_attention_heads / std::max(1u, lnkv);
                uint32_t g_chunks = (lhd == 128u) ? ((G + 15u) >> 4u) : ((G + 7u) >> 3u);
                uint32_t base_wg = std::max(1u, lnkv * g_chunks);
                auto pick_splits = [&](uint32_t t_len) -> uint32_t {
                    if (t_len < 32u || max_sp <= 1u) return 1u;
                    uint32_t sp = (t_len >= 8192u) ? 64u
                                : ((t_len >= 2048u) ? 32u
                                : std::max(1u, (64u + base_wg - 1u) / base_wg));
                    sp = std::min(sp, max_sp);
                    sp = std::min(sp, std::max(1u, t_len / 8u));
                    uint32_t p2 = 1u;
                    while ((p2 << 1u) <= sp) p2 <<= 1u;
                    return p2;
                };
                uint32_t n_splits = pick_splits(eff_t);
                AttnPC apc{0, kv_layer_base_u32[li], (uint32_t)pos, kv_layer_max_slots[li],
                           (uint32_t)C.num_attention_heads, lnkv,
                           lhd, lrd, flags,
                           L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                           C.rms_norm_eps, l_theta, l_asc, n_splits, win_len,
                           kv_wslot, kv_hlen, qsa_active ? 1u : kv_vault.hot_limit,
                           qsa_active ? (uint32_t)idx_top_pools : 0u, mrope_pos_delta}; // [v2.0-vision]
                dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads + lnkv);
                if (!qsa_active && win_len == 0u && kv_vault.has_vault_pages() && kv_vault.layer_to_vault[li] >= 0) {
                    uint32_t rlen = kv_vault_recall_for_layer(li, (uint32_t)C.num_attention_heads, lhd, kv_do_refresh);
                    apc.recall_len = rlen;
                    kv_step_rlen = rlen;
                    n_splits = pick_splits(apc.hot_len + rlen);
                    apc.n_splits = n_splits;
                } else {
                    barrier();
                }
                apc.ph = 1;
                dispatch2d(p_attn, &apc, sizeof(apc), lnkv * g_chunks, n_splits);
                if (n_splits > 1u) {
                    barrier();
                    apc.ph = 2;
                    dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads);
                }
                barrier();
                emit_w(p_sl_o, p_s8_o, L.wo);
            }
            barrier();
            VecPC va{1, (uint32_t)H, 1.0f, 0};
            if (C.has_hc) {
                emit_hc_combine_1(p_hc_ops_attn, hc_lo_str);
                emit_hc_mix_1(L.hc_ffn_norm_off, L.hc_ffn_down_inject, L.hc_ffn_up, hc_lo_str);
            } else if (L.has_post_norms) {
                RmsFusedPC rpa{2u, (uint32_t)H, L.post_ln_off, L.pre_ff_ln_off, post_eps, C.rms_norm_eps, 1.0f, opw};
                dispatch(p_rmsnorm_f, &rpa, sizeof(rpa), 1);
                barrier();
            } else {
                RmsFusedPC rpa{1u, (uint32_t)H, 0u, L.post_ln_off, C.rms_norm_eps, C.rms_norm_eps, 1.0f, opw};
                dispatch(p_rmsnorm_f, &rpa, sizeof(rpa), 1);
                barrier();
            }

            if (C.is_moe && !L.is_dense_layer) {
                const int NE = C.num_experts, TK = C.num_experts_per_tok, MI = C.moe_intermediate_size;
                const bool use_allgpu_moe =
                    allgpu_moe_step_enabled &&
                    !C.moe_non_gated && !C.use_gelu &&
                    (L.gpu_hot_experts == NE) &&
                    (NE > 0 && NE <= 256) && (TK > 0 && TK <= 16 && TK <= NE) &&
                    (H >= 128 && (H % 128) == 0 && MI >= 128 && (MI % 128) == 0) &&
                    (!L.has_shared_expert || (C.shared_expert_intermediate_size > 0 && p_swiglu.pipe)) &&
                    p_router_gpu.pipe &&
                    L.gpu_exp_slab >= 0 && L.gpu_exp_slab < n_s4_slabs &&
                    L.gpu_exp_slab < (int)b_slabs.size() &&
                    L.gpu_exp_slab < (int)p_nh_moe_gpu.size() &&
                    p_nh_moe_gpu[L.gpu_exp_slab].pipe &&
                    model.exp_one_bytes > 0ULL &&
                    ((L.gpu_exp_off & 15ULL) == 0ULL) &&
                    ((model.exp_one_bytes & 15ULL) == 0ULL) &&
                    ((L.gpu_exp_off + (uint64_t)NE * model.exp_one_bytes) <= b_slabs[L.gpu_exp_slab].size) &&
                    (((uint64_t)L.router_off + (uint64_t)NE * (uint64_t)H) * 4ULL <= b_misc.size) &&
                    (!L.has_shared_gate || (((uint64_t)L.sh_gate_off + (uint64_t)H) * 4ULL <= b_misc.size)) &&
                    (!L.has_router_bias || (((uint64_t)L.router_bias_off + (uint64_t)NE) * 4ULL <= b_misc.size));
                if (use_allgpu_moe) {
                    // [v2.8] Zero-Stall 4-Wave Autonomous All-GPU MoE Decode (0 submit_and_wait, 0 CPU readbacks!)
                    struct StdMoeAllGpuPC {
                        uint32_t mode, H, MI, NE, TK, flags, act_mode, rbias_off;
                        uint32_t exp_base_u4, exp_base_s32, exp_one_u4, exp_one_s32;
                        uint32_t off_gq_u4, off_gs_s32, off_uq_u4, off_us_s32, off_dq_u4, off_ds_s32;
                        float routed_scale;
                    };
                    const VkPipe& pm = p_nh_moe_gpu[L.gpu_exp_slab];
                    const uint32_t mflags = (C.use_sigmoid_router ? 1u : 0u) |
                                            (C.norm_topk_prob ? 2u : 0u) |
                                            ((L.has_shared_expert && L.has_shared_gate) ? 4u : 0u) |
                                            (L.has_shared_expert ? 8u : 0u) |
                                            (L.has_router_bias ? 16u : 0u) |
                                            (C.has_hc ? 0u : 64u) /*add_res: 0 overwrites b_x for HC, 64 adds to residual*/ |
                                            128u /*rlog_off_H*/;
                    StdMoeAllGpuPC mpc{
                        0u, (uint32_t)H, (uint32_t)MI, (uint32_t)NE, (uint32_t)TK,
                        mflags, act_mode, L.has_router_bias ? L.router_bias_off : 0u,
                        (uint32_t)(L.gpu_exp_off >> 4), (uint32_t)(L.gpu_exp_off >> 2),
                        (uint32_t)(model.exp_one_bytes >> 4), (uint32_t)(model.exp_one_bytes >> 2),
                        (uint32_t)(model.exp_off_gq >> 4), (uint32_t)(model.exp_off_gs >> 2),
                        (uint32_t)(model.exp_off_uq >> 4), (uint32_t)(model.exp_off_us >> 2),
                        (uint32_t)(model.exp_off_dq >> 4), (uint32_t)(model.exp_off_ds >> 2),
                        C.routed_scaling_factor
                    };
                    // Wave 1: Router GEMV (+ optional shared gate dot) || Shared Expert Gate + Up
                    struct RouterPC { uint32_t ro, so, H, ne; } rpc{
                        L.router_off, L.has_shared_gate ? L.sh_gate_off : 0u, (uint32_t)H, (uint32_t)NE
                    };
                    dispatch(p_router_gpu, &rpc, sizeof(rpc), ((uint32_t)NE + 4u) / 4u);
                    if (L.has_shared_expert) {
                        emit_w(p_sl_g, p_s8_g, L.wgate);
                        emit_w(p_sl_u, p_s8_u, L.wup);
                    }
                    barrier();
                    // Wave 2: Top-K Router (+ sh_scale) || Shared Expert SwiGLU
                    dispatch(pm, &mpc, sizeof(mpc), 1u);
                    if (L.has_shared_expert) {
                        VecPC vsw{act_mode, (uint32_t)C.shared_expert_intermediate_size, 1.0f, 0u};
                        dispatch(p_swiglu, &vsw, sizeof(vsw), ((uint32_t)C.shared_expert_intermediate_size + 255u) / 256u);
                    }
                    barrier();
                    // Wave 3: All TK Routed Experts Gate+Up+Act || Shared Expert Down -> b_sub
                    mpc.mode = 1u;
                    dispatch2d(pm, &mpc, sizeof(mpc), ((uint32_t)MI + 7u) / 8u, (uint32_t)TK);
                    if (L.has_shared_expert) emit_w(p_sl_d, p_s8_d, L.wdown);
                    barrier();
                    // Wave 4: Fused TK Experts Down + Weighted Reduce + Shared Add (+ Residual if !has_hc) -> b_x
                    mpc.mode = 2u;
                    dispatch(pm, &mpc, sizeof(mpc), ((uint32_t)H + 7u) / 8u);
                    barrier();
                    moe_gpu_hits_total += (uint64_t)TK;
                    allgpu_moe_step_layers_run++;
                    if (C.has_hc) {
                        HcPC h3{3u, 1u, (uint32_t)H, (uint32_t)C.n_hc, (uint32_t)C.hc_low_rank, hc_lo_str, 0u, C.rms_norm_eps, inv_nhc};
                        dispatch(p_hc_ops_moe, &h3, sizeof(h3), ((uint32_t)H + 255u) / 256u);
                        pending_hc_moe_combine_1 = true;
                    }
                    continue;
                }

                // Overlapped Dual-Brain MoE (GPU Router -> CPU-Cached b_rb + GPU Shared/Hot Experts || AVX2 Cold Experts — 100% 4-bit S4!)
                struct RouterPC { uint32_t ro, so, H, ne; } rpc{L.router_off, L.sh_gate_off, (uint32_t)H, (uint32_t)C.num_experts};
                dispatch(p_router, &rpc, sizeof(rpc), ((uint32_t)C.num_experts + 4u) / 4u);
                transfer_barrier();
                VkBufferCopy c_xn{0, 0, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_xn);
                if (L.has_shared_expert) {
                    emit_w(p_sl_g, p_s8_g, L.wgate);
                    emit_w(p_sl_u, p_s8_u, L.wup);
                    barrier();
                    VecPC vsw{act_mode, (uint32_t)C.shared_expert_intermediate_size, 1.0f, 0};
                    dispatch(p_swiglu, &vsw, sizeof(vsw), ((uint32_t)C.shared_expert_intermediate_size + 255u) / 256u);
                    barrier();
                    emit_w(p_sl_d, p_s8_d, L.wdown);
                }
                submit_and_wait();
                host_moe_step_syncs++;

                // Router Top-K on CPU (<0.02 ms! Supports both Softmax and DeepSeek/GLM-4.5 Sigmoid+Bias routing!)
                const float* rb_moe = (const float*)b_rb.mapped;
                const float* rlog = rb_moe + H;
                float sh_scale = L.has_shared_gate ? (1.0f / (1.0f + std::exp(-rlog[C.num_experts]))) : 1.0f;
                std::vector<std::pair<float, int>> sc_e(NE);
                std::vector<float> sig_raw;
                if (C.use_sigmoid_router) {
                    sig_raw.resize(NE);
                    const float* rbias = L.has_router_bias ? (model.misc_f32.data() + L.router_bias_off) : nullptr;
                    for (int e = 0; e < NE; ++e) {
                        float s = 1.0f / (1.0f + std::exp(-rlog[e]));
                        sig_raw[e] = s;
                        sc_e[e] = {s + (rbias ? rbias[e] : 0.0f), e};
                    }
                } else {
                    float mx = -1e30f;
                    for (int e = 0; e < NE; ++e) if (rlog[e] > mx) mx = rlog[e];
                    for (int e = 0; e < NE; ++e) sc_e[e] = {std::exp(rlog[e] - mx), e};
                }
                std::partial_sort(sc_e.begin(), sc_e.begin() + TK, sc_e.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                double top_sum = 0.0;
                for (int k = 0; k < TK; ++k) {
                    int e = sc_e[k].second;
                    top_sum += C.use_sigmoid_router ? (double)sig_raw[e] : (double)sc_e[k].first;
                }
                std::vector<std::pair<int, float>> gpu_hits, cpu_misses;
                for (int k = 0; k < TK; ++k) {
                    int e = sc_e[k].second;
                    float raw_w = C.use_sigmoid_router ? sig_raw[e] : sc_e[k].first;
                    float wt = (C.norm_topk_prob ? (float)((double)raw_w / std::max(1e-12, top_sum)) : raw_w) * C.routed_scaling_factor;
                    exp_hits[li][e]++;
                    int sl = exp_slot[li][e];
                    if (sl >= 0) { gpu_hits.push_back({sl, wt}); moe_gpu_hits_total++; }
                    else         { cpu_misses.push_back({-sl - 1, wt}); moe_cpu_misses_total++; }
                }
                std::memcpy(cpu_x.data(), rb_moe, (size_t)H * 4);

                // Submit GPU hot experts + shared expert WITHOUT blocking so CPU cold experts overlap 100%!
                begin_cmd();
                if (C.has_hc) {
                    vkCmdFillBuffer(cmd, b_x.buf, 0, (VkDeviceSize)H * 4ULL, 0);
                    transfer_barrier();
                }
                if (!gpu_hits.empty()) {
                    const VkPipe& peg = p_sl_eg[L.gpu_exp_slab]; // [v1.2-platform]
                    const VkPipe& peu = p_sl_eu[L.gpu_exp_slab];
                    const VkPipe& ped = p_sl_ed[L.gpu_exp_slab];
                    for (size_t k = 0; k < gpu_hits.size(); ++k) {
                        uint64_t eb = L.gpu_exp_off + (uint64_t)gpu_hits[k].first * model.exp_one_bytes;
                        GemvS4PC pg{(uint32_t)((eb + model.exp_off_gq) >> 4), (uint32_t)((eb + model.exp_off_gs) >> 2), 0, (uint32_t)(k * MI), (uint32_t)MI, (uint32_t)H, 0, 1.0f};
                        GemvS4PC pu{(uint32_t)((eb + model.exp_off_uq) >> 4), (uint32_t)((eb + model.exp_off_us) >> 2), 0, (uint32_t)(k * MI), (uint32_t)MI, (uint32_t)H, 0, 1.0f};
                        dispatch(peg, &pg, sizeof(pg), ((uint32_t)MI + 7u) / 8u);
                        dispatch(peu, &pu, sizeof(pu), ((uint32_t)MI + 7u) / 8u);
                    }
                    barrier();
                    VecPC ves{0, (uint32_t)(gpu_hits.size() * MI), 1.0f, 0};
                    dispatch(p_eswiglu, &ves, sizeof(ves), ((uint32_t)(gpu_hits.size() * MI) + 255u) / 256u);
                    barrier();
                    for (size_t k = 0; k < gpu_hits.size(); ++k) {
                        uint64_t eb = L.gpu_exp_off + (uint64_t)gpu_hits[k].first * model.exp_one_bytes;
                        GemvS4PC pd{(uint32_t)((eb + model.exp_off_dq) >> 4), (uint32_t)((eb + model.exp_off_ds) >> 2), (uint32_t)((k * MI) >> 2), (uint32_t)(k * H), (uint32_t)H, (uint32_t)MI, 0, gpu_hits[k].second};
                        dispatch(ped, &pd, sizeof(pd), ((uint32_t)H + 7u) / 8u);
                    }
                    barrier();
                    VecPC ver{3, (uint32_t)H, 1.0f, (uint32_t)gpu_hits.size()};
                    dispatch(p_ered, &ver, sizeof(ver), ((uint32_t)H + 255u) / 256u);
                    barrier();
                }
                if (L.has_shared_expert) {
                    VecPC vsh{1, (uint32_t)H, sh_scale, 0};
                    dispatch(p_add_sub, &vsh, sizeof(vsh), ((uint32_t)H + 255u) / 256u);
                }
                ORO_VK_CHECK(vkEndCommandBuffer(cmd));
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
                ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));

                // Run cold experts in parallel on AVX-512 VNNI / AVX2 while GPU executes!
                if (!cpu_misses.empty()) run_cpu_moe_experts(L, cpu_x.data(), cpu_misses, cpu_sub.data());
                ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
                host_moe_step_syncs++;

                begin_cmd();
                if (C.has_hc) {
                    // [v1.2-turbo] Fuse p_add_io into hc_ops mode=4 when cpu_misses non-empty (-40 dispatches, -40 barriers/tok)
                    if (!cpu_misses.empty() && p_hc_ops_moe_io.pipe) {
                        std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                        HcPC h4{4u, 1u, (uint32_t)H, (uint32_t)C.n_hc, (uint32_t)C.hc_low_rank, hc_lo_str, 0u, C.rms_norm_eps, inv_nhc};
                        dispatch(p_hc_ops_moe_io, &h4, sizeof(h4), ((uint32_t)H + 255u) / 256u);
                    } else {
                        if (!cpu_misses.empty()) {
                            std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                            dispatch(p_add_io, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                            barrier();
                        }
                        HcPC h3{3u, 1u, (uint32_t)H, (uint32_t)C.n_hc, (uint32_t)C.hc_low_rank, hc_lo_str, 0u, C.rms_norm_eps, inv_nhc};
                        dispatch(p_hc_ops_moe, &h3, sizeof(h3), ((uint32_t)H + 255u) / 256u);
                    }
                    pending_hc_moe_combine_1 = true;
                } else if (!cpu_misses.empty()) {
                    std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                    dispatch(p_add_io, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    barrier();
                }
            } else if (L.mlp_on_gpu && L.gpu_exp_slab == 3) {
                if (in_spec_draft && !probe_prompt_hm && !draft_skip_mlp_mask.empty() && draft_skip_mlp_mask[li]) {
                    continue; // Draft-only low-delta MLP skip (verify_batch ALWAYS evaluates 100% of all layers!)
                }
                uint32_t kh = (uint32_t)L.gpu_hot_experts;
                int base_k_chk = probe_prompt_hm ? I : ((skip_lm && dense_prefill_k >= 0) ? dense_prefill_k : dense_cold_k);
                bool gpu_only_layer = (base_k_chk == 0) ||
                    (in_spec_draft && !probe_prompt_hm && !draft_cold_mask.empty() && !draft_cold_mask[li]);
                if (gpu_only_layer) {
                    // ZERO-STALL GPU-ONLY FAST DRAFT LAYER: 0 SimHash, 0 CPU sync, chains directly in same Vulkan cmdbuf!
                    emit_s4(p_sl_g, L.wgate);
                    emit_s4(p_sl_u, L.wup);
                    barrier();
                    VecPC vsw{act_mode, kh, 1.0f, 0};
                    dispatch(p_swiglu, &vsw, sizeof(vsw), (kh + 255u) / 256u);
                    barrier();
                    float gsc = 1.0f;
                    if (const char* gs_env = std::getenv("OROCHI_GPU_DRAFT_SCALE")) gsc = (float)std::atof(gs_env);
                    if (gsc != 1.0f) {
                        GemvS4PC dpc{(uint32_t)(L.wdown.off_q >> 4), (uint32_t)(L.wdown.off_s >> 2), 0u, 0u, (uint32_t)L.wdown.M, (uint32_t)L.wdown.K, 0u, gsc};
                        dispatch(p_sl_d[L.wdown.slab_id], &dpc, sizeof(dpc), ((uint32_t)L.wdown.M + 7u) / 8u);
                    } else {
                        emit_s4(p_sl_d, L.wdown);
                    }
                    barrier();
                    if (L.has_post_norms) {
                        RmsPC rpf{L.post_ff_ln_off, (uint32_t)H, post_eps, opw};
                        dispatch(p_rmsnorm_sub, &rpf, sizeof(rpf), 1);
                        barrier();
                        dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    } else {
                        dispatch(p_add_sub, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    }
                    if (L.layer_scalar != 1.0f) {
                        barrier();
                        VecPC vls{5u, (uint32_t)H, L.layer_scalar, 0u};
                        dispatch(p_scale_x, &vls, sizeof(vls), ((uint32_t)H + 255u) / 256u);
                    }
                    barrier();
                    continue;
                }
                // 3-Tier GPU-First Path: GPU 4-bit Hot + GPU 2-bit OLS Warm/Cold || CPU 2-bit OLS Tail (100% ALL NEURONS!)
                if (gpu_s2_active || (use_cold_s2 && s2_cand_k == 0 && !in_spec_draft && !probe_prompt_hm && runtime_has_avx512vnni() && !cold_s2_g.empty() && !cold_s2_ud.empty())) {
                    auto tp0 = std::chrono::steady_clock::now();
                    int k_tail = I - L.gpu_hot_experts - (gpu_s2_active ? gpu_s2_k[li] : 0);
                    float* rb = (float*)b_rb.mapped;
                    if (k_tail > 0) {
                        transfer_barrier();
                        VkBufferCopy c_xn{0, 0, (VkDeviceSize)H * 4};
                        vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_xn);
                        submit_and_wait();
                    }
                    auto tp1 = std::chrono::steady_clock::now();
                    if (k_tail > 0) std::memcpy(cpu_x.data(), rb, (size_t)H * 4);
                    auto tp2 = std::chrono::steady_clock::now();

                    if (k_tail > 0) begin_cmd();
                    // Tier 1: GPU 4-bit S4 Hot -> b_sub
                    emit_s4(p_sl_g, L.wgate);
                    emit_s4(p_sl_u, L.wup);
                    barrier();
                    VecPC vsw{act_mode, kh, 1.0f, 0};
                    dispatch(p_swiglu, &vsw, sizeof(vsw), (kh + 255u) / 256u);
                    barrier();
                    emit_s4(p_sl_d, L.wdown);
                    // Tier 2: GPU 2-bit OLS Warm/Cold (432 GB/s GDDR6!) -> adds directly into b_sub!
                    if (gpu_s2_active && gpu_s2_k[li] > 0) {
                        uint32_t kh2 = (uint32_t)gpu_s2_k[li];
                        const auto& mg = gpu_s2_gate[li];
                        const auto& mu = gpu_s2_up[li];
                        const auto& md = gpu_s2_down[li];
                        GemvS4PC pg2{(uint32_t)(mg.off_q >> 4), (uint32_t)(mg.off_sz >> 2), 0u, 0u, (uint32_t)mg.M, (uint32_t)mg.K, 0u, 1.0f};
                        GemvS4PC pu2{(uint32_t)(mu.off_q >> 4), (uint32_t)(mu.off_sz >> 2), 0u, 0u, (uint32_t)mu.M, (uint32_t)mu.K, 0u, 1.0f};
                        GemvS4PC pd2{(uint32_t)(md.off_q >> 4), (uint32_t)(md.off_sz >> 2), 0u, 0u, (uint32_t)md.M, (uint32_t)md.K, 1u, 1.0f};
                        barrier();
                        if (s2_use_fwht) {
                            struct FwhtPC { uint32_t N, H, s_off, mode; };
                            FwhtPC fwx{(uint32_t)H, (s2_fold_alpha > 0.0f) ? (uint32_t)H : 0u, (uint32_t)(li * H), 0u};
                            dispatch(p_fwht128_xn, &fwx, sizeof(fwx), ((uint32_t)H + 127u) / 128u);
                            barrier();
                            if (s2_use_full_fwht) {
                                uint32_t nb = (uint32_t)(H >> 7);
                                FwhtPC fwc{(uint32_t)H, (uint32_t)fwht_full_p((int)nb), nb, 1u};
                                dispatch(p_fwht128_xn, &fwc, sizeof(fwc), 1u);
                                barrier();
                            }
                        }
                        dispatch(p_s2_g, &pg2, sizeof(pg2), ((uint32_t)mg.M + 15u) / 16u);
                        dispatch(p_s2_u, &pu2, sizeof(pu2), ((uint32_t)mu.M + 15u) / 16u);
                        barrier();
                        VecPC vsw2{act_mode, kh2, 1.0f, 0};
                        dispatch(p_swiglu, &vsw2, sizeof(vsw2), (kh2 + 255u) / 256u);
                        barrier();
                        if (s2_use_fwht) {
                            struct FwhtPC { uint32_t N, H, s_off, mode; };
                            FwhtPC fwh{kh2, 0u, 0u, 0u};
                            dispatch(p_fwht128_h, &fwh, sizeof(fwh), (kh2 + 127u) / 128u);
                            barrier();
                        }
                        dispatch(p_s2_d, &pd2, sizeof(pd2), ((uint32_t)md.M + 15u) / 16u);
                    }
                    barrier();
                    if (!L.has_post_norms) {
                        dispatch(p_add_sub, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                        if (k_tail <= 0) { barrier(); continue; }
                    } else if (k_tail <= 0) {
                        RmsPC rpf{L.post_ff_ln_off, (uint32_t)H, post_eps, opw};
                        dispatch(p_rmsnorm_sub, &rpf, sizeof(rpf), 1);
                        barrier();
                        dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                        if (L.layer_scalar != 1.0f) {
                            barrier();
                            VecPC vls{5u, (uint32_t)H, L.layer_scalar, 0u};
                            dispatch(p_scale_x, &vls, sizeof(vls), ((uint32_t)H + 255u) / 256u);
                        }
                        barrier();
                        continue;
                    }

                    ORO_VK_CHECK(vkEndCommandBuffer(cmd));
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                    ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
                    ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));

                    run_cpu_dense_s2_exact_1tok(li, cpu_x.data(), cpu_sub.data());
                    auto tp3 = std::chrono::steady_clock::now();
                    ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
                    auto tp4 = std::chrono::steady_clock::now();

                    begin_cmd();
                    std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                    VecPC vc{1, (uint32_t)H, cold_scale, 0};
                    if (L.has_post_norms) {
                        dispatch(p_add_io_sub, &vc, sizeof(vc), ((uint32_t)H + 255u) / 256u);
                        barrier();
                        RmsPC rpf{L.post_ff_ln_off, (uint32_t)H, post_eps, opw};
                        dispatch(p_rmsnorm_sub, &rpf, sizeof(rpf), 1);
                        barrier();
                        dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                        if (L.layer_scalar != 1.0f) {
                            barrier();
                            VecPC vls{5u, (uint32_t)H, L.layer_scalar, 0u};
                            dispatch(p_scale_x, &vls, sizeof(vls), ((uint32_t)H + 255u) / 256u);
                        }
                    } else {
                        dispatch(p_add_io, &vc, sizeof(vc), ((uint32_t)H + 255u) / 256u);
                    }
                    barrier();
                    auto tp5 = std::chrono::steady_clock::now();
                    if (profile_dense) {
                        prof_gate_ms  += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                        prof_rb_ms    += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                        prof_cpu_ms   += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
                        prof_wait_ms  += std::chrono::duration<double, std::milli>(tp4 - tp3).count();
                        prof_other_ms += std::chrono::duration<double, std::milli>(tp5 - tp4).count();
                    }
                    continue;
                }
                // Zero-Idle Dual-Brain + Full-5120 1-bit SimHash GPU Router
                auto tp0 = std::chrono::steady_clock::now();
                uint32_t kc = (uint32_t)(I - L.gpu_hot_experts); (void)kc;
                float* rb = (float*)b_rb.mapped;
                // Run GPU 1-bit SimHash full-5120 router inside attention cmdbuf (~15us/layer!), readback x_attn + g_hat!
                struct SimHashPC { uint32_t base_u4, kc, n_u4, pad; };
                uint32_t n_u4 = (uint32_t)(H >> 7);
                uint32_t sp = (uint32_t)simhash_pool_l[li];
                SimHashPC shpc{simhash_off_u4[li], sp, n_u4, 0u};
                dispatch(p_simhash, &shpc, sizeof(shpc), (sp + 15u) / 16u);
                transfer_barrier();
                VkBufferCopy c_xn{0, 0, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_xn);
                VkBufferCopy c_gh{0, (VkDeviceSize)H * 4, (VkDeviceSize)sp * 4};
                vkCmdCopyBuffer(cmd, b_gate.buf, b_rb.buf, 1, &c_gh);
                submit_and_wait();
                auto tp1 = std::chrono::steady_clock::now();

                std::memcpy(cpu_x.data(), rb, (size_t)H * 4);
                std::memcpy(cpu_cold_g.data(), rb + H, (size_t)sp * 4);
                auto tp2 = std::chrono::steady_clock::now();

                // Submit GPU 7,680 FULL (W_gate + W_up + SwiGLU + W_down_T + add_sub) asynchronously!
                begin_cmd();
                emit_s4(p_sl_g, L.wgate);
                emit_s4(p_sl_u, L.wup);
                barrier();
                VecPC vsw{act_mode, kh, 1.0f, 0};
                dispatch(p_swiglu, &vsw, sizeof(vsw), (kh + 255u) / 256u);
                barrier();
                emit_s4(p_sl_d, L.wdown);
                barrier();
                if (!L.has_post_norms) {
                    dispatch(p_add_sub, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                }
                ORO_VK_CHECK(vkEndCommandBuffer(cmd));
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
                ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));

                int base_k = probe_prompt_hm ? I : ((skip_lm && dense_prefill_k >= 0) ? dense_prefill_k : dense_cold_k);
                int eff_k = probe_prompt_hm ? simhash_pool_l[li] : ((!layer_kcold_w.empty()) ? (int)std::lrintf((float)base_k * layer_kcold_w[li]) : base_k);
                eff_k = std::min(eff_k, simhash_pool_l[li]);
                run_cpu_dense_dual(li, L, cpu_x.data(), cpu_cold_g.data(), simhash_pool_l[li], eff_k, cpu_sub.data());
                auto tp3 = std::chrono::steady_clock::now();
                ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
                auto tp4 = std::chrono::steady_clock::now();

                begin_cmd();
                if (probe_prompt_hm) {
                    transfer_barrier();
                    VkBufferCopy c_ph{0, 0, (VkDeviceSize)kh * 4};
                    vkCmdCopyBuffer(cmd, b_h.buf, b_rb.buf, 1, &c_ph);
                    submit_and_wait();
                    const float* hh = (const float*)b_rb.mapped;
                    const float* hd = hot_drms[li].data();
                    float* phl = prompt_hm[li].data();
                    for (uint32_t r = 0; r < kh; ++r) phl[r] += std::fabs(hh[r]) * hd[r];
                    begin_cmd();
                }
                if (L.has_post_norms) {
                    if (eff_k > 0) {
                        std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                        VecPC vc{1, (uint32_t)H, cold_scale, 0};
                        dispatch(p_add_io_sub, &vc, sizeof(vc), ((uint32_t)H + 255u) / 256u);
                        barrier();
                    }
                    RmsPC rpf{L.post_ff_ln_off, (uint32_t)H, post_eps, opw};
                    dispatch(p_rmsnorm_sub, &rpf, sizeof(rpf), 1);
                    barrier();
                    dispatch(p_add_xn, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    if (L.layer_scalar != 1.0f) {
                        barrier();
                        VecPC vls{5u, (uint32_t)H, L.layer_scalar, 0u};
                        dispatch(p_scale_x, &vls, sizeof(vls), ((uint32_t)H + 255u) / 256u);
                    }
                    barrier();
                } else if (eff_k > 0) {
                    std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                    VecPC vc{1, (uint32_t)H, cold_scale, 0};
                    dispatch(p_add_io, &vc, sizeof(vc), ((uint32_t)H + 255u) / 256u);
                    barrier();
                }
                auto tp5 = std::chrono::steady_clock::now();
                if (profile_dense) {
                    prof_gate_ms  += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                    prof_rb_ms    += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                    prof_cpu_ms   += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
                    prof_wait_ms  += std::chrono::duration<double, std::milli>(tp4 - tp3).count();
                    prof_other_ms += std::chrono::duration<double, std::milli>(tp5 - tp4).count();
                }
            } else if (L.mlp_on_gpu && L.gpu_exp_slab == 2) {
                // GPU-Gated Split-Neuron Dual-Brain (with HOST_CACHED b_rb readback!):
                auto tp0 = std::chrono::steady_clock::now();
                uint32_t kh = (uint32_t)L.gpu_hot_experts;
                uint32_t kc = (uint32_t)(I - L.gpu_hot_experts); (void)kc;
                float* rb = (float*)b_rb.mapped;
                emit_s4(p_sl_g, L.wgate);
                transfer_barrier();
                VkBufferCopy c_xn{0, 0, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_xn);
                VkBufferCopy c_cg{(VkDeviceSize)kh * 4, (VkDeviceSize)H * 4, (VkDeviceSize)kc * 4};
                vkCmdCopyBuffer(cmd, b_gate.buf, b_rb.buf, 1, &c_cg);
                submit_and_wait();
                auto tp1 = std::chrono::steady_clock::now();

                std::memcpy(cpu_x.data(), rb, (size_t)H * 4);
                std::memcpy(cpu_cold_g.data(), rb + H, (size_t)kc * 4);
                auto tp2 = std::chrono::steady_clock::now();

                // 2) Submit GPU HOT neurons (K_HOT) asynchronously, while CPU executes top-K active COLD neurons in parallel!
                begin_cmd();
                emit_s4(p_sl_u, L.wup);
                barrier();
                VecPC vsw{0, kh, 1.0f, 0};
                dispatch(p_swiglu, &vsw, sizeof(vsw), (kh + 255u) / 256u);
                barrier();
                if (collect_heatmap) {
                    transfer_barrier();
                    VkBufferCopy c_hh{0, (VkDeviceSize)(H + kc) * 4, (VkDeviceSize)kh * 4};
                    vkCmdCopyBuffer(cmd, b_h.buf, b_rb.buf, 1, &c_hh);
                }
                GemvS4TransPC dtpc{(uint32_t)(L.wdown.off_q >> 4), (uint32_t)(L.wdown.off_s >> 2), kh, (uint32_t)H, 0, 1.0f};
                dispatch(p_sl_dt[L.wdown.slab_id], &dtpc, sizeof(dtpc), ((uint32_t)H + 127u) / 128u);
                barrier();
                dispatch(p_add_sub, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                ORO_VK_CHECK(vkEndCommandBuffer(cmd));
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
                ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));

                // CPU runs dynamic active cold neurons IN PARALLEL with GPU!
                int eff_k = (skip_lm && dense_prefill_k >= 0) ? dense_prefill_k : dense_cold_k;
                run_cpu_dense_cold(li, L, cpu_x.data(), cpu_cold_g.data(), (int)kc, eff_k, cpu_sub.data());
                auto tp3 = std::chrono::steady_clock::now();
                ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
                auto tp4 = std::chrono::steady_clock::now();

                if (collect_heatmap && dense_cold_k >= (int)kc) {
                    // Exact ALL-17408 SwiGLU activation vector: [0..kh-1] from GPU b_h, [kh..I-1] from CPU cpu_act_h!
                    const float* hot_h = rb + H + kc;
                    std::vector<std::pair<float, uint32_t>> all_e(I);
                    double tot2 = 0.0;
                    for (uint32_t j = 0; j < kh; ++j) {
                        float a = std::fabs(hot_h[j]);
                        hm_sum[li][j] += (double)a;
                        all_e[j] = {a * a, j};
                        tot2 += (double)a * a;
                    }
                    for (uint32_t j = 0; j < kc; ++j) {
                        float a = std::fabs(cpu_act_h[j]);
                        hm_sum[li][kh + j] += (double)a;
                        all_e[kh + j] = {a * a, kh + j};
                        tot2 += (double)a * a;
                    }
                    std::sort(all_e.begin(), all_e.end(), [](const auto& x, const auto& y){ return x.first > y.first; });
                    double c1 = 0, c2 = 0, c4 = 0, c8 = 0;
                    for (int k = 0; k < std::min(I, 8192); ++k) {
                        double v = all_e[k].first;
                        if (k < 1024) c1 += v;
                        if (k < 2048) c2 += v;
                        if (k < 4096) c4 += v;
                        c8 += v;
                    }
                    if (tot2 > 1e-12) {
                        hm_dyn_e1[li] += c1 / tot2;
                        hm_dyn_e2[li] += c2 / tot2;
                        hm_dyn_e4[li] += c4 / tot2;
                        hm_dyn_e8[li] += c8 / tot2;
                        hm_tot_e[li]  += 1.0;
                    }
                    // Token-to-token Jaccard overlap of top-2048 active neurons (Heat Graph temporal persistence!)
                    std::vector<uint32_t> cur_top(std::min(I, 2048));
                    for (size_t k = 0; k < cur_top.size(); ++k) cur_top[k] = all_e[k].second;
                    std::sort(cur_top.begin(), cur_top.end());
                    if (!hm_prev_top[li].empty()) {
                        size_t i1 = 0, i2 = 0, inter = 0;
                        const auto& pt = hm_prev_top[li];
                        while (i1 < cur_top.size() && i2 < pt.size()) {
                            if (cur_top[i1] == pt[i2]) { ++inter; ++i1; ++i2; }
                            else if (cur_top[i1] < pt[i2]) ++i1;
                            else ++i2;
                        }
                        double uni = (double)(cur_top.size() + pt.size() - inter);
                        hm_jaccard_sum[li] += (uni > 0.0) ? ((double)inter / uni) : 0.0;
                    }
                    hm_prev_top[li] = std::move(cur_top);
                }

                begin_cmd();
                if (eff_k > 0) {
                    std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                    dispatch(p_add_io, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                    barrier();
                }
                auto tp5 = std::chrono::steady_clock::now();
                if (profile_dense) {
                    prof_gate_ms  += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                    prof_rb_ms    += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
                    prof_cpu_ms   += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
                    prof_wait_ms  += std::chrono::duration<double, std::milli>(tp4 - tp3).count();
                    prof_other_ms += std::chrono::duration<double, std::milli>(tp5 - tp4).count();
                }
            } else if (L.mlp_on_gpu) {
                uint32_t act_i = (L.gpu_exp_slab == 1) ? (uint32_t)L.gpu_hot_experts : (uint32_t)I;
                if (L.wgate.M == (int)act_i && L.wup.M == (int)act_i && L.wgate.K == L.wup.K && (L.wgate.K % 128 == 0) &&
                    valid_s4_slab(L.wgate.slab_id) && valid_s4_slab(L.wup.slab_id) &&
                    p_sl_gu_act[L.wgate.slab_id][L.wup.slab_id].pipe) {
                    GemvGUActPC gupc{(uint32_t)(L.wgate.off_q >> 4), (uint32_t)(L.wgate.off_s >> 2),
                                     (uint32_t)(L.wup.off_q >> 4),   (uint32_t)(L.wup.off_s >> 2),
                                     act_i, (uint32_t)L.wgate.K, act_mode};
                    dispatch(p_sl_gu_act[L.wgate.slab_id][L.wup.slab_id], &gupc, sizeof(gupc), (act_i + 7u) / 8u);
                } else {
                    emit_s4(p_sl_g, L.wgate);
                    emit_s4(p_sl_u, L.wup);
                    barrier();
                    VecPC vsw{act_mode, act_i, 1.0f, 0};
                    dispatch(p_swiglu, &vsw, sizeof(vsw), (act_i + 255u) / 256u);
                }
                barrier();
                if (L.gpu_exp_slab == 1) {
                    float msc = (!layer_mlp_scale.empty()) ? layer_mlp_scale[li] : 1.0f;
                    GemvS4PC dpc{(uint32_t)(L.wdown.off_q >> 4), (uint32_t)(L.wdown.off_s >> 2), 0u, 0u, (uint32_t)L.wdown.M, (uint32_t)L.wdown.K, 0u, msc};
                    dispatch(p_sl_d[L.wdown.slab_id], &dpc, sizeof(dpc), ((uint32_t)L.wdown.M + 7u) / 8u);
                } else {
                    emit_s4(p_sl_d, L.wdown);
                }
                barrier();
                bool has_next_ln = (li + 1 < C.num_hidden_layers) || !skip_lm;
                uint32_t next_w = (li + 1 < C.num_hidden_layers) ? model.layers[li + 1].in_ln_off : model.final_norm_off;
                if (L.has_post_norms) {
                    RmsFusedPC rpf{has_next_ln ? 2u : 3u, (uint32_t)H, L.post_ff_ln_off, next_w, post_eps, C.rms_norm_eps, L.layer_scalar, opw};
                    dispatch(p_rmsnorm_f, &rpf, sizeof(rpf), 1);
                    xn_ready = has_next_ln;
                } else if (has_next_ln) {
                    RmsFusedPC rpf{1u, (uint32_t)H, 0u, next_w, C.rms_norm_eps, C.rms_norm_eps, 1.0f, opw};
                    dispatch(p_rmsnorm_f, &rpf, sizeof(rpf), 1);
                    xn_ready = true;
                } else {
                    dispatch(p_add_sub, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                }
                barrier();
            } else {
                transfer_barrier();
                VkBufferCopy c_xn{0, 0, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_xn.buf, b_io.buf, 1, &c_xn);
                submit_and_wait();
                run_cpu_mlp(L, io, cpu_sub.data());
                std::memcpy(io, cpu_sub.data(), (size_t)H * 4);
                begin_cmd();
                dispatch(p_add_io, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
                barrier();
            }
        }

        if (profile_dense) {
            prof_toks++;
            if (prof_toks % 16 == 0) {
                double n = (double)prof_toks;
                printf("[OROCHI PROF avg/%d tok] gate+attn=%.1fms | rb_memcpy=%.2fms | cpu_cold=%.1fms | gpu_wait=%.1fms | add_io=%.2fms | sum=%.1fms (%.2f tok/s)\n",
                       prof_toks, prof_gate_ms/n, prof_rb_ms/n, prof_cpu_ms/n, prof_wait_ms/n, prof_other_ms/n,
                       (prof_gate_ms+prof_rb_ms+prof_cpu_ms+prof_wait_ms+prof_other_ms)/n,
                       1000.0 * n / std::max(1e-3, prof_gate_ms+prof_rb_ms+prof_cpu_ms+prof_wait_ms+prof_other_ms));
                fflush(stdout);
            }
        }
        if (collect_heatmap && !hm_tot_e.empty() && hm_tot_e[0] > 0.5) {
            hm_toks++;
            if (hm_toks == 32 || hm_toks == 64) {
                double e1=0, e2=0, e4=0, e8=0, jac=0;
                int Lc = C.num_hidden_layers;
                for (int li = 0; li < Lc; ++li) {
                    double d = std::max(1.0, hm_tot_e[li]);
                    e1 += hm_dyn_e1[li]/d; e2 += hm_dyn_e2[li]/d; e4 += hm_dyn_e4[li]/d; e8 += hm_dyn_e8[li]/d;
                    jac += hm_jaccard_sum[li] / std::max(1.0, (double)(hm_toks - 1));
                }
                printf("\n[OROCHI HEATMAP @ %d tok] Dynamic Top-K L2 Energy Retained (avg 64L): Top-1K=%.1f%% | Top-2K=%.1f%% | Top-4K=%.1f%% | Top-8K=%.1f%% | Tok-to-Tok Top-2K Jaccard=%.1f%%\n",
                       hm_toks, 100*e1/Lc, 100*e2/Lc, 100*e4/Lc, 100*e8/Lc, 100*jac/Lc);
                for (int li = 0; li < Lc; li += 8) {
                    double d = std::max(1.0, hm_tot_e[li]);
                    printf("  L%02d: Top1K=%.1f%% Top2K=%.1f%% Top4K=%.1f%% Top8K=%.1f%% Jaccard=%.1f%%\n",
                           li, 100*hm_dyn_e1[li]/d, 100*hm_dyn_e2[li]/d, 100*hm_dyn_e4[li]/d, 100*hm_dyn_e8[li]/d,
                           100*hm_jaccard_sum[li]/std::max(1.0, (double)(hm_toks - 1)));
                }
                FILE* hf = std::fopen("/tmp/orochi_27b_heatmap.bin", "wb");
                if (hf) {
                    for (int li = 0; li < Lc; ++li) {
                        std::vector<float> row(I);
                        for (int j = 0; j < I; ++j) row[j] = (float)(hm_sum[li][j] / (double)hm_toks);
                        std::fwrite(row.data(), 4, I, hf);
                    }
                    std::fclose(hf);
                    printf("[OROCHI HEATMAP SAVED] /tmp/orochi_27b_heatmap.bin (%d x %d f32)\n", Lc, I);
                }
                fflush(stdout);
            }
        }
        if (kv_vault.active) {
            kv_vault.hot_len = kv_hlen;
            if (kv_vault.has_vault_pages()) {
                kv_vault.recalled_len = kv_step_rlen;
                kv_vault.decode_ticks_since_recall++;
                if (!skip_lm) kv_vault.fresh_decode_tokens++;
            }
        }
        if (skip_lm) {
            if (mtp_active && !mtp_in_verify && b_mtp_h_cur.buf) { // [v1.2-mtp]
                transfer_barrier(); // also drains any pending_hc_moe_combine_1 before reading b_hc_x
                pending_hc_moe_combine_1 = false;
                VkBufferCopy c_mh{0, 0, (VkDeviceSize)C.hc_width() * 4ULL};
                vkCmdCopyBuffer(cmd, b_hc_x.buf, b_mtp_h_cur.buf, 1, &c_mh);
            }
            submit_and_wait();
            if (mtp_active && !mtp_in_verify) mtp_catchup_from_step(tok_id, pos);
            return 0;
        }
        if (C.has_hc) {
            if (mtp_active && !mtp_in_verify && b_mtp_h_cur.buf) { // [v1.2-mtp]
                transfer_barrier(); // also drains any pending_hc_moe_combine_1 before reading b_hc_x
                pending_hc_moe_combine_1 = false;
                VkBufferCopy c_mh{0, 0, (VkDeviceSize)C.hc_width() * 4ULL};
                vkCmdCopyBuffer(cmd, b_hc_x.buf, b_mtp_h_cur.buf, 1, &c_mh);
                transfer_barrier();
            } else if (pending_hc_moe_combine_1) {
                barrier(); // [v1.2-turbo]
                pending_hc_moe_combine_1 = false;
            }
            emit_output_hc_to_xn();
            transfer_barrier();
        } else if (!xn_ready) {
            RmsFusedPC rf{0u, (uint32_t)H, 0u, model.final_norm_off, C.rms_norm_eps, C.rms_norm_eps, 1.0f, opw};
            dispatch(p_rmsnorm_f, &rf, sizeof(rf), 1);
            transfer_barrier();
        } else {
            transfer_barrier();
        }
        VkBufferCopy c_out{0, 0, (VkDeviceSize)H * 4};
        vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_out);
        int topk_k = (samp_temp <= 1e-4f) ? 64 : std::min(256, std::max(128, samp_top_k * 2));
        if (gpu_lm_active) {
            GemvS4PC lpc{(uint32_t)(lm_s4_mat.off_q >> 4), (uint32_t)(lm_s4_mat.off_s >> 2), 0u, 0u, (uint32_t)V, (uint32_t)H, 0u, 1.0f};
            dispatch(p_lm_s4, &lpc, sizeof(lpc), ((uint32_t)V + 7u) / 8u);
            if (!lm_full_rerank) {
                struct TopKPC { uint32_t phase, V, K, K_loc, logits_off, tmp_off, out_off; };
                uint32_t k_loc = (topk_k <= 64) ? 16u : 32u;
                barrier();
                TopKPC tk0{0u, (uint32_t)V, (uint32_t)topk_k, k_loc, 0u, 0u, 0u};
                dispatch(p_lm_topk, &tk0, sizeof(tk0), 128u);
                barrier();
                TopKPC tk1{1u, (uint32_t)V, (uint32_t)topk_k, k_loc, 0u, 0u, 0u};
                dispatch(p_lm_topk, &tk1, sizeof(tk1), 1u);
            } else {
                transfer_barrier();
                VkBufferCopy c_lm{0, 0, (VkDeviceSize)V * 4};
                vkCmdCopyBuffer(cmd, b_lm_out.buf, b_lm_rb.buf, 1, &c_lm);
            }
        }
        auto ts0 = std::chrono::steady_clock::now();
        submit_and_wait();
        auto ts1 = std::chrono::steady_clock::now();
        int tok_out = (gpu_lm_active && !lm_full_rerank)
            ? cpu_lm_sample_gpu_topk((const float*)b_rb.mapped, (const uint32_t*)b_lm_topk_rb.mapped, topk_k)
            : cpu_lm_sample((const float*)b_rb.mapped, gpu_lm_active ? (const float*)b_lm_rb.mapped : nullptr);
        if (mtp_active && !mtp_in_verify) mtp_catchup_from_step(tok_id, pos); // [v1.2-mtp]
        if (std::getenv("OROCHI_PROF_STEP")) {
            static int pc = 0; static double sg = 0, sl = 0;
            sg += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            sl += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts1).count();
            if (++pc % 32 == 0) { fprintf(stderr, "\n[STEP PROF /32] gpu=%.2fms | lm_cpu=%.2fms | tot=%.2fms (%.2f tok/s)\n", sg/32, sl/32, (sg+sl)/32, 32000.0/(sg+sl)); sg=sl=0; }
        }
        return tok_out;
    }

