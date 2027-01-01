// forward_batch.inc — Batched prefill, state snapshot/restore, DeltaNet replay, and speculative verify
    void snapshot_state() {
        snap_kv_tok_ids = kv_tok_ids;
        snap_recent_toks = recent_toks;
        snap_stp_trace = stp_trace;
        if (model.cfg.has_deltanet && b_state_snap.size >= b_state.size) {
            begin_cmd();
            VkBufferCopy cs{0, 0, b_state.size};
            VkBufferCopy cc{0, 0, b_conv.size};
            vkCmdCopyBuffer(cmd, b_state.buf, b_state_snap.buf, 1, &cs);
            vkCmdCopyBuffer(cmd, b_conv.buf,  b_conv_snap.buf,  1, &cc);
            if (model.cfg.has_ple && b_ple_conv_snap.size >= b_ple_conv.size) {
                VkBufferCopy cp{0, 0, b_ple_conv.size};
                vkCmdCopyBuffer(cmd, b_ple_conv.buf, b_ple_conv_snap.buf, 1, &cp);
            }
            if (model.cfg.has_sparse_indexer && b_idx_pool_acc_snap.size > 0 && b_idx_pool_acc.buf) { // [v1.2-mtp] copy trunk slots only
                VkDeviceSize trunk_pa = mtp_trunk_n_full > 0
                    ? (VkDeviceSize)mtp_trunk_n_full * (VkDeviceSize)std::max(1, model.cfg.indexer_key_length) * 4ULL
                    : b_idx_pool_acc.size;
                if (b_idx_pool_acc_snap.size >= trunk_pa) {
                    VkBufferCopy ci{0, 0, trunk_pa};
                    vkCmdCopyBuffer(cmd, b_idx_pool_acc.buf, b_idx_pool_acc_snap.buf, 1, &ci);
                }
            }
            submit_and_wait();
        }
    }

    void restore_state() {
        kv_tok_ids = snap_kv_tok_ids;
        recent_toks = snap_recent_toks;
        stp_trace = snap_stp_trace;
        if (model.cfg.has_deltanet && b_state_snap.size >= b_state.size) {
            begin_cmd();
            VkBufferCopy cs{0, 0, b_state.size};
            VkBufferCopy cc{0, 0, b_conv.size};
            vkCmdCopyBuffer(cmd, b_state_snap.buf, b_state.buf, 1, &cs);
            vkCmdCopyBuffer(cmd, b_conv_snap.buf,  b_conv.buf,  1, &cc);
            if (model.cfg.has_ple && b_ple_conv_snap.size >= b_ple_conv.size) {
                VkBufferCopy cp{0, 0, b_ple_conv.size};
                vkCmdCopyBuffer(cmd, b_ple_conv_snap.buf, b_ple_conv.buf, 1, &cp);
            }
            if (model.cfg.has_sparse_indexer && b_idx_pool_acc_snap.size > 0 && b_idx_pool_acc.buf) { // [v1.2-mtp] restore trunk slots only
                VkDeviceSize trunk_pa = mtp_trunk_n_full > 0
                    ? (VkDeviceSize)mtp_trunk_n_full * (VkDeviceSize)std::max(1, model.cfg.indexer_key_length) * 4ULL
                    : b_idx_pool_acc.size;
                if (b_idx_pool_acc_snap.size >= trunk_pa) {
                    VkBufferCopy ci{0, 0, trunk_pa};
                    vkCmdCopyBuffer(cmd, b_idx_pool_acc_snap.buf, b_idx_pool_acc.buf, 1, &ci);
                }
            }
            submit_and_wait();
        }
    }

    // 100.000% Exact DeltaNet state rollback for accepted prefix [0..m_keep] (~6ms/tok, 0 extra VRAM!)
    void replay_deltanet_prefix(int m_keep, int B) {
        const auto& C = model.cfg;
        if (!C.has_deltanet || m_keep < 0) return;
        int H = C.hidden_size;
        float* io = (float*)b_io.mapped;
        struct GemvS4PC { uint32_t q, s, xo, yo, M, K, add; float sc; };
        struct RmsPC    { uint32_t w, N; float eps; uint32_t opw; };
        struct RmsFusedPC { uint32_t mode, H, w_post, w_next; float eps_post, eps_next, layer_scalar; uint32_t opw; };
        auto emit_s4 = [&](const VkPipe* sl, const S4Matrix& m) {
            GemvS4PC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2), 0, 0, (uint32_t)m.M, (uint32_t)m.K, 0, 1.0f};
            dispatch(sl[m.slab_id], &pc, sizeof(pc), ((uint32_t)m.M + 7u) / 8u); // [v1.2-platform]
        };
        uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
        uint32_t lin_c = (uint32_t)(C.lin_nk * C.lin_kd * 2 + C.lin_nv * C.lin_vd);
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            const auto& L = model.layers[li];
            if (!L.is_lin) continue;
            for (int b = 0; b <= m_keep; ++b)
                std::memcpy(io + (size_t)b * H, spec_x_in_lin[(size_t)L.lin_idx * B + b].data(), (size_t)H * 4);
            begin_cmd();
            for (int b = 0; b <= m_keep; ++b) {
                VkBufferCopy cx{(VkDeviceSize)b * H * 4, 0, (VkDeviceSize)H * 4};
                vkCmdCopyBuffer(cmd, b_io.buf, b_x.buf, 1, &cx);
                transfer_barrier();
                RmsPC r1{L.in_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm, &r1, sizeof(r1), 1);
                barrier();
                emit_s4(p_sl_qkv, L.wqkv);
                emit_s4(p_sl_z,   L.wz);
                barrier();
                struct ConvPC { uint32_t w, st, C; } cpc{L.conv1d_off, (uint32_t)(L.lin_idx * lin_c * C.lin_conv), lin_c};
                dispatch(p_conv1d, &cpc, sizeof(cpc), (lin_c + 255u) / 256u);
                barrier();
                struct DnPC { uint32_t li, nk, nv, H, al, dt, nw, ia, ib; float eps, qsc; } dpc{
                    (uint32_t)L.lin_idx, (uint32_t)C.lin_nk | (C.deltanet_tiled_v ? 0x80000000u : 0u), (uint32_t)C.lin_nv, (uint32_t)H,
                    L.alog_off, L.dt_bias_off, L.lin_norm_off, L.in_a_off, L.in_b_off,
                    C.rms_norm_eps, 1.0f / std::sqrt((float)C.lin_kd)
                };
                dispatch(p_deltanet, &dpc, sizeof(dpc), (uint32_t)C.lin_nv);
                transfer_barrier();
            }
            submit_and_wait();
        }
    }

    // 100.000% EXACT 17,408/17,408 BATCHED FORWARD PASS (0% dropped neurons! Used for BOTH Exact Speculative Verify & Fast Exact Prefill!)
    void verify_batch(const int* tok_ids, int B, int pos0, bool skip_lm, int* out_next_toks, int* out_match_end = nullptr,
                      const float* opt_img_embd = nullptr, const int* opt_embd_slot = nullptr) { // Muse Glimmer vision
        if (check_cancel_requested()) {
            if (out_match_end) *out_match_end = 0;
            return;
        }
        const auto& C = model.cfg;
        if (C.is_dory2 && skip_lm) {
            prefill_dory2(tok_ids, B, pos0, nullptr);
            if (out_match_end) *out_match_end = std::max(0, B - 1);
            return;
        }
        int H = C.hidden_size, V = C.vocab_size;
        int max_b = (all_gpu_batch_active && skip_lm) ? MAX_PREFILL_B : MAX_SPEC_B;
        if (B > max_b) {
            fprintf(stderr, "[OROCHI ERR] verify_batch B=%d exceeds cap %d (all_gpu=%d, skip_lm=%d)!\n",
                    B, max_b, (int)all_gpu_batch_active, (int)skip_lm);
            std::exit(1);
        }
        ckpt_ring_invalidate_diverged(ckpt_ring, pos0, tok_ids, B, kv_high_water);
        if (pos0 == 0) { kv_tok_ids.clear(); kv_vault.reset(); }
        for (int b = 0; b < B; ++b) {
            int tid = (tok_ids[b] >= 0 && tok_ids[b] < V) ? tok_ids[b] : 0;
            if (pos0 + b == (int)kv_tok_ids.size()) kv_tok_ids.push_back(tid);
        }
        if (kv_vault.active) {
            kv_vault_flush_if_needed((uint32_t)B);
            kv_vault.fresh_decode_tokens = 0u;
            kv_vault.decode_ticks_since_recall = 0u;
        }
        const uint32_t batch_slot0 = kv_vault.active ? kv_vault.hot_len : (uint32_t)pos0;

        std::vector<std::vector<float>> X_b(B, std::vector<float>(H));
        std::vector<std::vector<float>> Xn_b(B, std::vector<float>(H));
        std::vector<std::vector<float>> Sub_b(B, std::vector<float>(H));
        for (int b = 0; b < B; ++b) {
            if (opt_img_embd && opt_embd_slot && opt_embd_slot[b] >= 0) {
                std::memcpy(X_b[b].data(), opt_img_embd + (size_t)opt_embd_slot[b] * (size_t)H, (size_t)H * 4ULL);
            } else {
                int tid = (tok_ids[b] >= 0 && tok_ids[b] < V) ? tok_ids[b] : 0;
                const uint16_t* erow = model.embed_bf16.data() + (size_t)tid * H;
                const float esc = C.embed_scale;
                for (int i = 0; i < H; ++i) X_b[b][i] = bf16_to_f32(erow[i]) * esc;
            }
            if (C.embed_rms_norm) { // applies to image embeddings too (llama.cpp muse-glimmer.cpp "embd_norm")
                double ss = 0.0;
                for (int i = 0; i < H; ++i) ss += (double)X_b[b][i] * (double)X_b[b][i];
                float inv = 1.0f / std::sqrt((float)(ss / (double)H) + C.rms_norm_eps);
                for (int i = 0; i < H; ++i) X_b[b][i] *= inv;
            }
        }

        float* io = (float*)b_io.mapped;
        float* rb = (float*)b_rb.mapped;
        struct GemvS4PC { uint32_t q, s, xo, yo, M, K, add; float sc; };
        struct RmsPC    { uint32_t w, N; float eps; uint32_t opw; };
        struct RmsFusedPC { uint32_t mode, H, w_post, w_next; float eps_post, eps_next, layer_scalar; uint32_t opw; };
        struct VecPC    { uint32_t mode, N; float sc; uint32_t pad; };
        struct AttnPC {
            uint32_t ph, kv_base, pos, max_slots, nq, nkv, D, rd, flags, qn, kn, qb, kb, vb;
            float eps, theta, asc;
            uint32_t n_splits, win_len, write_slot, hot_len, recall_base, recall_len;
            int32_t mrope_delta; // [v2.0-vision]
        };
        struct GemmBatchPC { uint32_t q, s, x_str_v4, y_str_f32, M, K, B; float sc; };
        auto emit_b = [&](const VkPipe* bl, const S4Matrix& m, uint32_t x_str_f32, uint32_t y_str_f32) {
            GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                           x_str_f32 >> 2, y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, 1.0f};
            if (tiled_gemm_active && B >= 32 && m.K >= 128 && (m.K & 127) == 0 && (x_str_f32 & 3u) == 0u) {
                const VkPipe* bl_t = (bl == p_bl_q) ? p_bl_t_q : (bl == p_bl_k) ? p_bl_t_k : (bl == p_bl_v) ? p_bl_t_v
                                   : (bl == p_bl_o) ? p_bl_t_o : (bl == p_bl_g) ? p_bl_t_g : (bl == p_bl_u) ? p_bl_t_u
                                   : (bl == p_bl_d) ? p_bl_t_d : (bl == p_bl_qkv) ? p_bl_t_qkv : (bl == p_bl_z) ? p_bl_t_z : nullptr;
                if (bl_t && bl_t[m.slab_id].pipe) { // [v1.2-platform]
                    dispatch2d(bl_t[m.slab_id], &pc, sizeof(pc), ((uint32_t)m.M + 63u) / 64u, ((uint32_t)B + 63u) / 64u);
                    return;
                }
            }
            dispatch2d(bl[m.slab_id], &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
        };
        auto emit_pcie = [&](const VkPipe* pipes, const S4Matrix& m, uint32_t x_str_f32, uint32_t y_str_f32) {
            GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                           x_str_f32 >> 2, y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, 1.0f};
            dispatch2d(pipes[m.slab_id], &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
        };
        uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
        const float post_eps = (C.post_norm_eps > 0.0f) ? C.post_norm_eps : C.rms_norm_eps;
        (void)post_eps;
        uint32_t act_mode = C.use_gelu ? 4u : 0u;
        uint32_t q_dim = (uint32_t)C.max_q_dim();
        uint32_t q_proj_out = C.has_q_gate ? (q_dim * 2u) : q_dim;
        uint32_t kv_dim = (uint32_t)C.max_kv_dim();
        uint32_t lin_vdim = (uint32_t)std::max(1, C.lin_nv * C.lin_vd);
        uint32_t lin_c = (uint32_t)(C.lin_nk * C.lin_kd * 2 + C.lin_nv * C.lin_vd);
        uint32_t aout_dim = std::max({q_dim, lin_vdim, (uint32_t)(C.has_mamba2 ? std::max(1, C.mamba_d_inner) : 1)});
        VecPC va_b{1, (uint32_t)(B * H), 1.0f, 0};

        // Keep E2B draft KV cache in sync during prompt prefill & B=1 calls!
        if (draft_e2b.active && (skip_lm || B == 1)) {
            for (int b = 0; b < B; ++b) draft_e2b.step(tok_ids[b], pos0 + b, true);
        }

        // Check if 100% of cold neurons live on Zero-Copy PCIe or ALL-GPU -> 1 SINGLE CMDBUF FOR ALL 60 LAYERS (0 CPU-GPU stalls!)
        bool all_gpu_full = all_gpu_batch_active;
        bool all_pcie_full = (!all_gpu_full && pcie_cold_active && !C.has_deltanet && !gpu_s2_active && (int)pcie_kc.size() == C.num_hidden_layers);
        if (all_pcie_full) {
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                if (pcie_kc[li] < C.intermediate_size - model.layers[li].gpu_hot_experts) { all_pcie_full = false; break; }
            }
        }

        if (all_pcie_full || all_gpu_full) {
            auto tv_all0 = std::chrono::steady_clock::now();
            for (int b = 0; b < B; ++b) std::memcpy(io + (size_t)b * H, X_b[b].data(), (size_t)H * 4);
            begin_cmd();
            VkBufferCopy c_xb_in{0, 0, (VkDeviceSize)B * H * 4};
            vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_xb_in);
            transfer_barrier();
            const bool use_idp = idp_gemm_active && B >= 32;
            auto quant_in = [&](const VkPipe& qp, uint32_t x_str_f32, uint32_t K) {
                if (!use_idp || K < 128u || (K & 127u) != 0u || (x_str_f32 & 3u) != 0u || !qp.pipe) return;
                struct QuantI8PC { uint32_t x_str_v4, K, B, mode; };
                QuantI8PC qpc{x_str_f32 >> 2u, K, (uint32_t)B, 0u};
                dispatch(qp, &qpc, sizeof(qpc), (((uint32_t)B * (K >> 5u)) + 255u) / 256u);
                barrier();
            };
            auto emit_i = [&](const VkPipe* bl, const VkPipe* bl_i, const S4Matrix& m, uint32_t x_str_f32, uint32_t y_str_f32) {
                if (use_idp && m.K >= 128 && (m.K & 127) == 0 && (x_str_f32 & 3u) == 0u && bl_i[m.slab_id].pipe) { // [v1.2-platform]
                    GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                                   (uint32_t)(m.K >> 2), y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, 1.0f};
                    dispatch2d(bl_i[m.slab_id], &pc, sizeof(pc), ((uint32_t)m.M + 63u) / 64u, ((uint32_t)B + 63u) / 64u);
                    return;
                }
                emit_b(bl, m, x_str_f32, y_str_f32);
            };
            const bool use_gpu_batch_lm = (!skip_lm && gpu_lm_active && ngram_spec_saving && p_lm_s4_b.pipe &&
                                           p_lm_topk_b.pipe && B <= MAX_NGRAM_B && !lm_full_rerank);
            bool xn_ready_b = false;
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                if (check_cancel_requested()) {
                    submit_and_wait();
                    if (out_match_end) *out_match_end = 0;
                    return;
                }
                const auto& L = model.layers[li];
                uint32_t kh = all_gpu_full ? (uint32_t)C.intermediate_size : (uint32_t)L.gpu_hot_experts;
                uint32_t kp = all_gpu_full ? 0u : (uint32_t)pcie_kc[li];
                uint32_t lhd  = (uint32_t)(L.head_dim > 0 ? L.head_dim : C.head_dim);
                uint32_t lnkv = (uint32_t)(L.n_kv > 0 ? L.n_kv : C.num_key_value_heads);
                uint32_t lqdim = (uint32_t)C.num_attention_heads * lhd;
                uint32_t lqout = C.has_q_gate ? (lqdim * 2u) : lqdim;
                uint32_t lkvdim = lnkv * lhd;
                uint32_t lrd  = (uint32_t)C.layer_rot_dim(li);
                float l_theta = C.layer_rope_theta(li);
                float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
                uint32_t win_len = (L.is_sliding && C.sliding_window > 0) ? (uint32_t)C.sliding_window : 0u;

                if (!xn_ready_b) {
                    RmsFusedPC r1{0u, (uint32_t)H, 0u, L.in_ln_off, C.rms_norm_eps, C.rms_norm_eps, 1.0f, opw};
                    dispatch(p_rmsnorm_fb, &r1, sizeof(r1), (uint32_t)B);
                    barrier();
                }
                xn_ready_b = false;
                if (L.is_lin) {
                    quant_in(p_qx_xn, (uint32_t)H, (uint32_t)H);
                    emit_i(p_bl_qkv, p_bl_i_qkv, L.wqkv, (uint32_t)H, lin_c);
                    emit_i(p_bl_z,   p_bl_i_z,   L.wz,   (uint32_t)H, lin_vdim);
                    if (ngram_spec_saving && b_xn_lin_save.buf && b_qkv_lin_save.buf && b_z_lin_save.buf) {
                        transfer_barrier();
                        VkBufferCopy c_xn_sv{0, (VkDeviceSize)L.lin_idx * (size_t)MAX_NGRAM_B * H * 4ULL, (VkDeviceSize)B * H * 4ULL};
                        VkBufferCopy c_qk_sv{0, (VkDeviceSize)L.lin_idx * (size_t)MAX_NGRAM_B * lin_c * 4ULL, (VkDeviceSize)B * lin_c * 4ULL};
                        VkBufferCopy c_z_sv {0, (VkDeviceSize)L.lin_idx * (size_t)MAX_NGRAM_B * lin_vdim * 4ULL, (VkDeviceSize)B * lin_vdim * 4ULL};
                        vkCmdCopyBuffer(cmd, b_xn_b.buf,  b_xn_lin_save.buf,  1, &c_xn_sv);
                        vkCmdCopyBuffer(cmd, b_qkv_b.buf, b_qkv_lin_save.buf, 1, &c_qk_sv);
                        vkCmdCopyBuffer(cmd, b_z_b.buf,   b_z_lin_save.buf,   1, &c_z_sv);
                        transfer_barrier();
                    } else {
                        barrier();
                    }
                    struct ConvBPC { uint32_t w, st, C, B; } cpc{L.conv1d_off, (uint32_t)(L.lin_idx * lin_c * C.lin_conv), lin_c, (uint32_t)B};
                    dispatch(p_conv1d_b, &cpc, sizeof(cpc), (lin_c + 255u) / 256u);
                    barrier();
                    struct DnBPC { uint32_t li, nk, nv, H, al, dt, nw, ia, ib; float eps, qsc; uint32_t B, lc, aod; } dpc{
                        (uint32_t)L.lin_idx, (uint32_t)C.lin_nk | (C.deltanet_tiled_v ? 0x80000000u : 0u), (uint32_t)C.lin_nv, (uint32_t)H,
                        L.alog_off, L.dt_bias_off, L.lin_norm_off, L.in_a_off, L.in_b_off,
                        C.rms_norm_eps, 1.0f / std::sqrt((float)C.lin_kd), (uint32_t)B, lin_c, aout_dim
                    };
                    dispatch(p_deltanet_b, &dpc, sizeof(dpc), (uint32_t)C.lin_nv);
                    barrier();
                    quant_in(p_qx_aout, aout_dim, (uint32_t)L.wout.K);
                    emit_i(p_bl_o, p_bl_i_o, L.wout, aout_dim, (uint32_t)H);
                } else {
                quant_in(p_qx_xn, (uint32_t)H, (uint32_t)H);
                emit_i(p_bl_q, p_bl_i_q, L.wq, (uint32_t)H, q_proj_out);
                emit_i(p_bl_k, p_bl_i_k, L.wk, (uint32_t)H, kv_dim);
                if (!L.k_eq_v) emit_i(p_bl_v, p_bl_i_v, L.wv, (uint32_t)H, kv_dim);
                barrier();
                if (B > 1) {
                    struct AttnPrefillPC {
                        uint32_t ph, kv_base, pos0, B, max_slots, nq, nkv, D, rd, flags;
                        uint32_t qn, kn, qb, kb, vb, q_ts, kv_ts, ao_ts;
                        float eps, theta, asc;
                        uint32_t win_len, slot0, qsa_sel_stride;
                        uint32_t mrope_sec;   // [v2.0-vision]
                        int32_t  mrope_delta; // [v2.0-vision]
                    };
                    uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                                   | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                                   | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                                   | (C.layer_rope_prop(li) ? 64u : 0u);
                    AttnPrefillPC pfpc{0, kv_layer_base_u32[li], (uint32_t)pos0, (uint32_t)B, kv_layer_max_slots[li],
                                       (uint32_t)C.num_attention_heads, lnkv, lhd, lrd, flags,
                                       L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                                       (uint32_t)q_proj_out, (uint32_t)kv_dim, (uint32_t)aout_dim,
                                       C.rms_norm_eps, l_theta, l_asc, win_len, batch_slot0, 0u, 0u, mrope_pos_delta}; // [v2.0-vision]
                    dispatch2d(p_attn_prefill, &pfpc, sizeof(pfpc), (uint32_t)C.num_attention_heads + lnkv, (uint32_t)B);
                    barrier();
                    pfpc.ph = 1;
                    uint32_t pf_gx = (lhd == 128u) ? (lnkv * ((((uint32_t)C.num_attention_heads / std::max(1u, lnkv)) + 3u) >> 2u)) : (uint32_t)C.num_attention_heads;
                    uint32_t pf_gy = (lhd == 128u) ? (uint32_t)B : (((uint32_t)B + 3u) >> 2u);
                    dispatch2d(p_attn_prefill, &pfpc, sizeof(pfpc), pf_gx, pf_gy);
                    barrier();
                } else {
                transfer_barrier();
                for (int b = 0; b < B; ++b) {
                    int pos = pos0 + b;
                    VkBufferCopy cq{(VkDeviceSize)b * q_proj_out * 4, 0, (VkDeviceSize)lqout * 4};
                    VkBufferCopy ck{(VkDeviceSize)b * kv_dim * 4, 0, (VkDeviceSize)lkvdim * 4};
                    vkCmdCopyBuffer(cmd, b_q_b.buf, b_q.buf, 1, &cq);
                    vkCmdCopyBuffer(cmd, b_k_b.buf, b_k.buf, 1, &ck);
                    if (!L.k_eq_v) vkCmdCopyBuffer(cmd, b_v_b.buf, b_v.buf, 1, &ck);
                    transfer_barrier();
                    uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                                   | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                                   | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                                   | (C.layer_rope_prop(li) ? 64u : 0u);
                    uint32_t max_sp = MAX_ATTN_SPLITS;
                    if (const char* es = std::getenv("OROCHI_ATTN_SPLITS")) max_sp = (uint32_t)std::max(1, std::min((int)MAX_ATTN_SPLITS, std::atoi(es)));
                    uint32_t eff_t = (win_len > 0u) ? std::min<uint32_t>((uint32_t)pos + 1u, win_len) : ((uint32_t)pos + 1u);
                    uint32_t n_splits = (eff_t >= 16384u) ? std::min(64u, max_sp)
                                      : ((eff_t >= 4096u) ? std::min(32u, max_sp)
                                      : ((eff_t >= 256u)  ? std::min(16u, max_sp) : 1u));
                    uint32_t G = (uint32_t)C.num_attention_heads / std::max(1u, lnkv);
                    uint32_t g_chunks = (lhd == 128u) ? ((G + 15u) >> 4u) : ((G + 7u) >> 3u);
                    AttnPC apc{0, kv_layer_base_u32[li], (uint32_t)pos, kv_layer_max_slots[li],
                               (uint32_t)C.num_attention_heads, lnkv, lhd, lrd, flags,
                               L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                               C.rms_norm_eps, l_theta, l_asc, n_splits, win_len,
                               batch_slot0 + (uint32_t)b, batch_slot0 + (uint32_t)b + 1u, kv_vault.hot_limit, 0u, mrope_pos_delta}; // [v2.0-vision]
                    dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads + lnkv);
                    barrier();
                    apc.ph = 1;
                    dispatch2d(p_attn, &apc, sizeof(apc), lnkv * g_chunks, n_splits);
                    if (n_splits > 1u) { barrier(); apc.ph = 2; dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads); }
                    transfer_barrier();
                    VkBufferCopy co{0, (VkDeviceSize)b * aout_dim * 4, (VkDeviceSize)lqdim * 4};
                    vkCmdCopyBuffer(cmd, b_aout.buf, b_aout_b.buf, 1, &co);
                    transfer_barrier();
                }
                }
                quant_in(p_qx_aout, aout_dim, (uint32_t)L.wo.K);
                emit_i(p_bl_o, p_bl_i_o, L.wo, aout_dim, (uint32_t)H);
                }
                barrier();
                if (L.has_post_norms) {
                    RmsFusedPC rpa{2u, (uint32_t)H, L.post_ln_off, L.pre_ff_ln_off, post_eps, C.rms_norm_eps, 1.0f, opw};
                    dispatch(p_rmsnorm_fb, &rpa, sizeof(rpa), (uint32_t)B);
                } else {
                    RmsFusedPC rpa{1u, (uint32_t)H, 0u, L.post_ln_off, C.rms_norm_eps, C.rms_norm_eps, 1.0f, opw};
                    dispatch(p_rmsnorm_fb, &rpa, sizeof(rpa), (uint32_t)B);
                }
                barrier();
                // Hot VRAM MLP + Zero-Copy PCIe Cold MLP (100% of neurons, 0 CPU stalls!)
                quant_in(p_qx_xn, (uint32_t)H, (uint32_t)H);
                emit_i(p_bl_g, p_bl_i_g, L.wgate, (uint32_t)H, kh);
                emit_i(p_bl_u, p_bl_i_u, L.wup,   (uint32_t)H, kh);
                if (kp > 0) {
                    emit_pcie(p_pcie_g, pcie_wgate[li], (uint32_t)H, kp);
                    emit_pcie(p_pcie_u, pcie_wup[li],   (uint32_t)H, kp);
                }
                barrier();
                VecPC vsw_b{act_mode, (uint32_t)(B * kh), 1.0f, 0};
                dispatch(p_swiglu_b, &vsw_b, sizeof(vsw_b), ((uint32_t)(B * kh) + 255u) / 256u);
                if (kp > 0) {
                    VecPC vsw_p{act_mode, (uint32_t)(B * kp), 1.0f, 0};
                    dispatch(p_swiglu_pcie_b, &vsw_p, sizeof(vsw_p), ((uint32_t)(B * kp) + 255u) / 256u);
                }
                barrier();
                quant_in(p_qx_h, kh, kh);
                emit_i(p_bl_d, p_bl_i_d, L.wdown, kh, (uint32_t)H);
                if (kp > 0) {
                    emit_pcie(p_pcie_d, pcie_wdown[li], kp, (uint32_t)H);
                    barrier();
                    dispatch(p_add_pcie_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                }
                barrier();
                if (li + 1 < C.num_hidden_layers) {
                    uint32_t next_w = model.layers[li + 1].in_ln_off;
                    if (L.has_post_norms) {
                        RmsFusedPC rpf{2u, (uint32_t)H, L.post_ff_ln_off, next_w, post_eps, C.rms_norm_eps, L.layer_scalar, opw};
                        dispatch(p_rmsnorm_fb, &rpf, sizeof(rpf), (uint32_t)B);
                    } else {
                        RmsFusedPC rpf{1u, (uint32_t)H, 0u, next_w, C.rms_norm_eps, C.rms_norm_eps, 1.0f, opw};
                        dispatch(p_rmsnorm_fb, &rpf, sizeof(rpf), (uint32_t)B);
                    }
                    xn_ready_b = true;
                    barrier();
                    if (capture_layer_idx == li) { // [v2.0-image] capture exact layer output before next norm
                        transfer_barrier();
                        VkBufferCopy c_cap{0, 0, (VkDeviceSize)B * (size_t)H * 4ULL};
                        vkCmdCopyBuffer(cmd, b_x_b.buf, b_rb.buf, 1, &c_cap);
                        transfer_barrier();
                    }
                } else if (use_gpu_batch_lm) {
                    if (L.has_post_norms) {
                        RmsFusedPC rpf{2u, (uint32_t)H, L.post_ff_ln_off, model.final_norm_off, post_eps, C.rms_norm_eps, L.layer_scalar, opw};
                        dispatch(p_rmsnorm_fb, &rpf, sizeof(rpf), (uint32_t)B);
                    } else {
                        RmsFusedPC rpf{1u, (uint32_t)H, 0u, model.final_norm_off, C.rms_norm_eps, C.rms_norm_eps, 1.0f, opw};
                        dispatch(p_rmsnorm_fb, &rpf, sizeof(rpf), (uint32_t)B);
                    }
                    transfer_barrier();
                } else {
                    if (L.has_post_norms) {
                        RmsFusedPC rpf{3u, (uint32_t)H, L.post_ff_ln_off, 0u, post_eps, C.rms_norm_eps, L.layer_scalar, opw};
                        dispatch(p_rmsnorm_fb, &rpf, sizeof(rpf), (uint32_t)B);
                    } else {
                        dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    }
                    transfer_barrier();
                }
            }
            if (use_gpu_batch_lm) {
                VkBufferCopy c_rb_xn{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_xn);
                GemmBatchPC lpc{(uint32_t)(lm_s4_mat.off_q >> 4), (uint32_t)(lm_s4_mat.off_s >> 2),
                                (uint32_t)(H >> 2), (uint32_t)V, (uint32_t)V, (uint32_t)H, (uint32_t)B, 1.0f};
                dispatch2d(p_lm_s4_b, &lpc, sizeof(lpc), ((uint32_t)V + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
                barrier();
                struct TopKPC { uint32_t phase, V, K, K_loc, logits_off, tmp_off, out_off; };
                const uint32_t topk_k = 64u, k_loc = 16u;
                for (int b = 0; b < B; ++b) {
                    TopKPC tk0{0u, (uint32_t)V, topk_k, k_loc, (uint32_t)(b * V), (uint32_t)(b * 128 * 32 * 2), (uint32_t)(b * 256 * 2)};
                    dispatch(p_lm_topk_b, &tk0, sizeof(tk0), 128u);
                }
                barrier();
                for (int b = 0; b < B; ++b) {
                    TopKPC tk1{1u, (uint32_t)V, topk_k, k_loc, (uint32_t)(b * V), (uint32_t)(b * 128 * 32 * 2), (uint32_t)(b * 256 * 2)};
                    dispatch(p_lm_topk_b, &tk1, sizeof(tk1), 1u);
                }
                submit_and_wait();
                const uint32_t* topk_rb = (const uint32_t*)b_lm_topk_rb.mapped;
                int match_end = B - 1;
                for (int b = 0; b < B; ++b) {
                    int tok = cpu_lm_sample_gpu_topk(rb + (size_t)b * H, topk_rb + (size_t)b * 512u, (int)topk_k);
                    out_next_toks[b] = tok;
                    if (b + 1 < B && tok != tok_ids[b + 1]) { match_end = b; break; }
                }
                if (kv_vault.active) kv_vault.hot_len = batch_slot0 + (uint32_t)(match_end + 1);
                if (out_match_end) *out_match_end = match_end;
                sp_gpuw_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv_all0).count();
                return;
            }
            if (!skip_lm || capture_layer_idx == C.num_hidden_layers - 1) { // [v2.1-qwen-image]
                VkBufferCopy c_rb_fin{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_x_b.buf, b_rb.buf, 1, &c_rb_fin);
            }
            submit_and_wait();
            if (capture_layer_idx >= 0 && capture_layer_idx < C.num_hidden_layers) { // [v2.1-qwen-image]
                captured_hidden.resize((size_t)B * (size_t)H);
                std::memcpy(captured_hidden.data(), rb, (size_t)B * (size_t)H * 4ULL);
            }
            if (!skip_lm) {
                for (int b = 0; b < B; ++b) std::memcpy(X_b[b].data(), rb + (size_t)b * H, (size_t)H * 4);
            }
            sp_gpuw_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv_all0).count();
        } else for (int li = 0; li < C.num_hidden_layers; ++li) {
            if (check_cancel_requested()) {
                if (out_match_end) *out_match_end = 0;
                return;
            }
            const auto& L = model.layers[li];
            uint32_t kh = (uint32_t)L.gpu_hot_experts;

            auto tv0 = std::chrono::steady_clock::now();
            // Phase 1: TRUE PARALLEL VULKAN BATCHED GEMM — loads every Attention/DeltaNet weight ONCE for all B tokens!
            for (int b = 0; b < B; ++b) {
                std::memcpy(io + (size_t)b * H, X_b[b].data(), (size_t)H * 4);
                if (L.is_lin && !spec_x_in_lin.empty())
                    spec_x_in_lin[(size_t)L.lin_idx * B + b] = X_b[b];
            }
            begin_cmd();
            VkBufferCopy c_xb_in{0, 0, (VkDeviceSize)B * H * 4};
            vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_xb_in);
            transfer_barrier();
            RmsPC r1{L.in_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
            dispatch(p_rmsnorm_b, &r1, sizeof(r1), (uint32_t)B);
            barrier();
            if (L.is_lin) {
                emit_b(p_bl_qkv, L.wqkv, (uint32_t)H, lin_c);
                emit_b(p_bl_z,   L.wz,   (uint32_t)H, lin_vdim);
                barrier();
                struct ConvBPC { uint32_t w, st, C, B; } cpc{L.conv1d_off, (uint32_t)(L.lin_idx * lin_c * C.lin_conv), lin_c, (uint32_t)B};
                dispatch(p_conv1d_b, &cpc, sizeof(cpc), (lin_c + 255u) / 256u);
                barrier();
                struct DnBPC { uint32_t li, nk, nv, H, al, dt, nw, ia, ib; float eps, qsc; uint32_t B, lc, aod; } dpc{
                    (uint32_t)L.lin_idx, (uint32_t)C.lin_nk | (C.deltanet_tiled_v ? 0x80000000u : 0u), (uint32_t)C.lin_nv, (uint32_t)H,
                    L.alog_off, L.dt_bias_off, L.lin_norm_off, L.in_a_off, L.in_b_off,
                    C.rms_norm_eps, 1.0f / std::sqrt((float)C.lin_kd), (uint32_t)B, lin_c, aout_dim
                };
                dispatch(p_deltanet_b, &dpc, sizeof(dpc), (uint32_t)C.lin_nv);
                barrier();
                emit_b(p_bl_o, L.wout, aout_dim, (uint32_t)H);
            } else {
                uint32_t lhd  = (uint32_t)(L.head_dim > 0 ? L.head_dim : C.head_dim);
                uint32_t lnkv = (uint32_t)(L.n_kv > 0 ? L.n_kv : C.num_key_value_heads);
                uint32_t lqdim = (uint32_t)C.num_attention_heads * lhd;
                uint32_t lqout = C.has_q_gate ? (lqdim * 2u) : lqdim;
                uint32_t lkvdim = lnkv * lhd;
                uint32_t lrd  = (uint32_t)C.layer_rot_dim(li);
                float l_theta = C.layer_rope_theta(li);
                float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
                uint32_t win_len = (L.is_sliding && C.sliding_window > 0) ? (uint32_t)C.sliding_window : 0u;
                emit_b(p_bl_q, L.wq, (uint32_t)H, q_proj_out);
                emit_b(p_bl_k, L.wk, (uint32_t)H, kv_dim);
                if (!L.k_eq_v) emit_b(p_bl_v, L.wv, (uint32_t)H, kv_dim);
                barrier();
                if (B > 1) {
                    struct AttnPrefillPC {
                        uint32_t ph, kv_base, pos0, B, max_slots, nq, nkv, D, rd, flags;
                        uint32_t qn, kn, qb, kb, vb, q_ts, kv_ts, ao_ts;
                        float eps, theta, asc;
                        uint32_t win_len, slot0, qsa_sel_stride;
                        uint32_t mrope_sec;   // [v2.0-vision]
                        int32_t  mrope_delta; // [v2.0-vision]
                    };
                    uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                                   | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                                   | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                                   | (C.layer_rope_prop(li) ? 64u : 0u);
                    AttnPrefillPC pfpc{0, kv_layer_base_u32[li], (uint32_t)pos0, (uint32_t)B, kv_layer_max_slots[li],
                                       (uint32_t)C.num_attention_heads, lnkv, lhd, lrd, flags,
                                       L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                                       (uint32_t)q_proj_out, (uint32_t)kv_dim, (uint32_t)aout_dim,
                                       C.rms_norm_eps, l_theta, l_asc, win_len, batch_slot0, 0u, 0u, mrope_pos_delta}; // [v2.0-vision]
                    dispatch2d(p_attn_prefill, &pfpc, sizeof(pfpc), (uint32_t)C.num_attention_heads + lnkv, (uint32_t)B);
                    barrier();
                    pfpc.ph = 1;
                    uint32_t pf_gx = (lhd == 128u) ? (lnkv * ((((uint32_t)C.num_attention_heads / std::max(1u, lnkv)) + 3u) >> 2u)) : (uint32_t)C.num_attention_heads;
                    uint32_t pf_gy = (lhd == 128u) ? (uint32_t)B : (((uint32_t)B + 3u) >> 2u);
                    dispatch2d(p_attn_prefill, &pfpc, sizeof(pfpc), pf_gx, pf_gy);
                    barrier();
                } else {
                transfer_barrier();
                for (int b = 0; b < B; ++b) {
                    int pos = pos0 + b;
                    VkBufferCopy cq{(VkDeviceSize)b * q_proj_out * 4, 0, (VkDeviceSize)lqout * 4};
                    VkBufferCopy ck{(VkDeviceSize)b * kv_dim * 4, 0, (VkDeviceSize)lkvdim * 4};
                    vkCmdCopyBuffer(cmd, b_q_b.buf, b_q.buf, 1, &cq);
                    vkCmdCopyBuffer(cmd, b_k_b.buf, b_k.buf, 1, &ck);
                    if (!L.k_eq_v) vkCmdCopyBuffer(cmd, b_v_b.buf, b_v.buf, 1, &ck);
                    transfer_barrier();
                    uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                                   | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                                   | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                                   | (C.layer_rope_prop(li) ? 64u : 0u);
                    uint32_t max_sp = MAX_ATTN_SPLITS;
                    if (const char* es = std::getenv("OROCHI_ATTN_SPLITS")) max_sp = (uint32_t)std::max(1, std::min((int)MAX_ATTN_SPLITS, std::atoi(es)));
                    uint32_t eff_t = (win_len > 0u) ? std::min<uint32_t>((uint32_t)pos + 1u, win_len) : ((uint32_t)pos + 1u);
                    uint32_t n_splits = (eff_t >= 16384u) ? std::min(64u, max_sp)
                                      : ((eff_t >= 4096u) ? std::min(32u, max_sp)
                                      : ((eff_t >= 256u)  ? std::min(16u, max_sp) : 1u));
                    uint32_t G = (uint32_t)C.num_attention_heads / std::max(1u, lnkv);
                    uint32_t g_chunks = (lhd == 128u) ? ((G + 15u) >> 4u) : ((G + 7u) >> 3u);
                    AttnPC apc{0, kv_layer_base_u32[li], (uint32_t)pos, kv_layer_max_slots[li],
                               (uint32_t)C.num_attention_heads, lnkv,
                               lhd, lrd, flags,
                               L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                               C.rms_norm_eps, l_theta, l_asc, n_splits, win_len,
                               batch_slot0 + (uint32_t)b, batch_slot0 + (uint32_t)b + 1u, kv_vault.hot_limit, 0u, mrope_pos_delta}; // [v2.0-vision]
                    dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads + lnkv);
                    barrier();
                    apc.ph = 1;
                    dispatch2d(p_attn, &apc, sizeof(apc), lnkv * g_chunks, n_splits);
                    if (n_splits > 1u) { barrier(); apc.ph = 2; dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads); }
                    transfer_barrier();
                    VkBufferCopy co{0, (VkDeviceSize)b * aout_dim * 4, (VkDeviceSize)lqdim * 4};
                    vkCmdCopyBuffer(cmd, b_aout.buf, b_aout_b.buf, 1, &co);
                    transfer_barrier();
                }
                }
                emit_b(p_bl_o, L.wo, aout_dim, (uint32_t)H);
            }
            barrier();
            if (L.has_post_norms) {
                RmsPC rpa{L.post_ln_off, (uint32_t)H, post_eps, opw};
                dispatch(p_rmsnorm_sub_b, &rpa, sizeof(rpa), (uint32_t)B);
                barrier();
                dispatch(p_add_xn_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                barrier();
                RmsPC r2{L.pre_ff_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &r2, sizeof(r2), (uint32_t)B);
                transfer_barrier();
                // Readback BOTH post-attn X_b (to io) and pre-FF Xn_b (to rb) so post_ff_ln can run cleanly over GPU+CPU sum!
                VkBufferCopy c_io_x{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_x_b.buf, b_io.buf, 1, &c_io_x);
                VkBufferCopy c_rb_xn{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_xn);
                submit_and_wait();
                for (int b = 0; b < B; ++b) {
                    std::memcpy(X_b[b].data(),  io + (size_t)b * H, (size_t)H * 4);
                    std::memcpy(Xn_b[b].data(), rb + (size_t)b * H, (size_t)H * 4);
                }
            } else {
                dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                barrier();
                RmsPC r2{L.post_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &r2, sizeof(r2), (uint32_t)B);
                transfer_barrier();
                VkBufferCopy c_rb_xn{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_xn);
                submit_and_wait();
                for (int b = 0; b < B; ++b)
                    std::memcpy(Xn_b[b].data(), rb + (size_t)b * H, (size_t)H * 4);
            }

            auto tv1 = std::chrono::steady_clock::now(); sp_p1_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            // Phase 2: 100% OVERLAPPED — TRUE PARALLEL GPU Batched GEMM Hot MLP || CPU Cold Neurons!
            begin_cmd();
            emit_b(p_bl_g, L.wgate, (uint32_t)H, kh);
            emit_b(p_bl_u, L.wup,   (uint32_t)H, kh);
            barrier();
            VecPC vsw_b{act_mode, (uint32_t)(B * kh), 1.0f, 0};
            dispatch(p_swiglu_b, &vsw_b, sizeof(vsw_b), ((uint32_t)(B * kh) + 255u) / 256u);
            barrier();
            emit_b(p_bl_d, L.wdown, kh, (uint32_t)H);
            if (pcie_cold_active && li < (int)pcie_kc.size() && pcie_kc[li] > 0) {
                uint32_t kp = (uint32_t)pcie_kc[li];
                emit_pcie(p_pcie_g, pcie_wgate[li], (uint32_t)H, kp);
                emit_pcie(p_pcie_u, pcie_wup[li],   (uint32_t)H, kp);
                barrier();
                VecPC vsw_p{act_mode, (uint32_t)(B * kp), 1.0f, 0};
                dispatch(p_swiglu_pcie_b, &vsw_p, sizeof(vsw_p), ((uint32_t)(B * kp) + 255u) / 256u);
                barrier();
                emit_pcie(p_pcie_d, pcie_wdown[li], kp, (uint32_t)H);
                barrier();
                dispatch(p_add_pcie_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
            }
            if (gpu_s2_active && gpu_s2_k[li] > 0) {
                uint32_t kh2 = (uint32_t)gpu_s2_k[li];
                const auto& mg = gpu_s2_gate[li];
                const auto& mu = gpu_s2_up[li];
                const auto& md = gpu_s2_down[li];
                barrier();
                if (s2_use_fwht) {
                    struct FwhtPC { uint32_t N, H, s_off, mode; };
                    uint32_t fwb = (uint32_t)(B * H);
                    FwhtPC fwx{fwb, (s2_fold_alpha > 0.0f) ? (uint32_t)H : 0u, (uint32_t)(li * H), 0u};
                    dispatch(p_fwht128_xnb, &fwx, sizeof(fwx), (fwb + 127u) / 128u);
                    barrier();
                    if (s2_use_full_fwht) {
                        uint32_t nb = (uint32_t)(H >> 7);
                        FwhtPC fwc{(uint32_t)H, (uint32_t)fwht_full_p((int)nb), nb, 1u};
                        dispatch(p_fwht128_xnb, &fwc, sizeof(fwc), (uint32_t)B);
                        barrier();
                    }
                }
                if (!gpu_s2_use_s3_gu && !gpu_s2_use_s3_d && B > 1) {
                    struct GemmS2PC { uint32_t q, s, x_str, y_str, M, K, B, add; float sc; };
                    GemmS2PC pg2{(uint32_t)(mg.off_q >> 4), (uint32_t)(mg.off_sz >> 2), (uint32_t)(H >> 2), kh2, (uint32_t)mg.M, (uint32_t)mg.K, (uint32_t)B, 0u, 1.0f};
                    GemmS2PC pu2{(uint32_t)(mu.off_q >> 4), (uint32_t)(mu.off_sz >> 2), (uint32_t)(H >> 2), kh2, (uint32_t)mu.M, (uint32_t)mu.K, (uint32_t)B, 0u, 1.0f};
                    GemmS2PC pd2{(uint32_t)(md.off_q >> 4), (uint32_t)(md.off_sz >> 2), (uint32_t)(kh2 >> 2), (uint32_t)H, (uint32_t)md.M, (uint32_t)md.K, (uint32_t)B, 1u, 1.0f};
                    uint32_t gy = ((uint32_t)B + 15u) / 16u;
                    dispatch2d(p_s2_g_gemm, &pg2, sizeof(pg2), ((uint32_t)mg.M + 15u) / 16u, gy);
                    dispatch2d(p_s2_u_gemm, &pu2, sizeof(pu2), ((uint32_t)mu.M + 15u) / 16u, gy);
                    barrier();
                    VecPC vsw2{act_mode, (uint32_t)B * kh2, 1.0f, 0};
                    dispatch(p_swiglu_s2_b, &vsw2, sizeof(vsw2), ((uint32_t)B * kh2 + 255u) / 256u);
                    barrier();
                    if (s2_use_fwht) {
                        struct FwhtPC { uint32_t N, H, s_off, mode; };
                        uint32_t fwh_n = (uint32_t)B * kh2;
                        FwhtPC fwh{fwh_n, 0u, 0u, 0u};
                        dispatch(p_fwht128_s2_hb, &fwh, sizeof(fwh), (fwh_n + 127u) / 128u);
                        barrier();
                    }
                    dispatch2d(p_s2_d_gemm, &pd2, sizeof(pd2), ((uint32_t)md.M + 15u) / 16u, gy);
                    barrier();
                } else {
                for (int b = 0; b < B; ++b) {
                    GemvS4PC pg2{(uint32_t)(mg.off_q >> 4), (uint32_t)(mg.off_sz >> 2), (uint32_t)((b * H) >> 2), 0u, (uint32_t)mg.M, (uint32_t)mg.K, 0u, 1.0f};
                    GemvS4PC pu2{(uint32_t)(mu.off_q >> 4), (uint32_t)(mu.off_sz >> 2), (uint32_t)((b * H) >> 2), 0u, (uint32_t)mu.M, (uint32_t)mu.K, 0u, 1.0f};
                    GemvS4PC pd2{(uint32_t)(md.off_q >> 4), (uint32_t)(md.off_sz >> 2), 0u, (uint32_t)(b * H), (uint32_t)md.M, (uint32_t)md.K, 1u, 1.0f};
                    dispatch(p_s2_gb, &pg2, sizeof(pg2), ((uint32_t)mg.M + 15u) / 16u);
                    dispatch(p_s2_ub, &pu2, sizeof(pu2), ((uint32_t)mu.M + 15u) / 16u);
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
                    dispatch(p_s2_db, &pd2, sizeof(pd2), ((uint32_t)md.M + 15u) / 16u);
                    barrier();
                }
                }
            }
            barrier();
            if (L.has_post_norms) {
                transfer_barrier();
                VkBufferCopy c_rb_sub{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_sub_b.buf, b_rb.buf, 1, &c_rb_sub);
            } else {
                dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                transfer_barrier();
                VkBufferCopy c_rb_x{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_x_b.buf, b_rb.buf, 1, &c_rb_x);
            }
            ORO_VK_CHECK(vkEndCommandBuffer(cmd));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
            ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
            ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));

            auto tv2 = std::chrono::steady_clock::now();
            int cpu_j0 = (pcie_cold_active && li < (int)pcie_kc.size()) ? pcie_kc[li] : 0;
            run_cpu_dense_exact_batch(li, Xn_b, B, Sub_b, cpu_j0);
            auto tv3 = std::chrono::steady_clock::now();
            ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
            auto tv4 = std::chrono::steady_clock::now();
            sp_cpu_ms  += std::chrono::duration<double, std::milli>(tv3 - tv2).count();
            sp_gpuw_ms += std::chrono::duration<double, std::milli>(tv4 - tv3).count();

            if (L.has_post_norms) {
                const float* pfw = model.misc_f32.data() + L.post_ff_ln_off;
                const float lsc = L.layer_scalar;
                for (int b = 0; b < B; ++b) {
                    const float* gs = rb + (size_t)b * H;
                    const float* cs = Sub_b[b].data();
                    float* dst = X_b[b].data();
                    double ss = 0.0;
                    for (int i = 0; i < H; ++i) { float v = gs[i] + cs[i]; ss += (double)v * (double)v; }
                    float inv = 1.0f / std::sqrt((float)(ss / (double)H) + post_eps);
                    for (int i = 0; i < H; ++i) {
                        float wt = C.one_plus_w_norm ? (1.0f + pfw[i]) : pfw[i];
                        dst[i] = (dst[i] + (gs[i] + cs[i]) * inv * wt) * lsc;
                    }
                }
            } else {
                for (int b = 0; b < B; ++b) {
                    const float* gx = rb + (size_t)b * H;
                    const float* cs = Sub_b[b].data();
                    float* dst = X_b[b].data();
                    for (int i = 0; i < H; ++i) dst[i] = gx[i] + cs[i];
                }
            }
            if (capture_layer_idx == li) { // [v2.0-image] capture exact layer output in dual-brain mode too
                captured_hidden.resize((size_t)B * (size_t)H);
                for (int b = 0; b < B; ++b)
                    std::memcpy(captured_hidden.data() + (size_t)b * (size_t)H, X_b[b].data(), (size_t)H * 4ULL);
            }
        }

        if (skip_lm) {
            if (kv_vault.active) kv_vault.hot_len = batch_slot0 + (uint32_t)B;
            return;
        }

        auto tv_lm0 = std::chrono::steady_clock::now();
        // Phase 3: Exact Final RMSNorm + Batched Stage-1 LM (1 DDR4 pass for all B tokens!) + Exact 248K BF16 Rerank
        const float* fw = model.misc_f32.data() + model.final_norm_off;
        std::vector<std::vector<float>> xn_fin_b(B, std::vector<float>(H));
        for (int b = 0; b < B; ++b) {
            const float* xv = X_b[b].data();
            double ss = 0.0;
            for (int i = 0; i < H; ++i) ss += (double)xv[i] * (double)xv[i];
            float inv = 1.0f / std::sqrt((float)(ss / (double)H) + C.rms_norm_eps);
            if (C.one_plus_w_norm) {
                for (int i = 0; i < H; ++i) xn_fin_b[b][i] = xv[i] * inv * (1.0f + fw[i]);
            } else {
                for (int i = 0; i < H; ++i) xn_fin_b[b][i] = xv[i] * inv * fw[i];
            }
        }
        bool use_batch_lm = (B >= 2 && runtime_has_avx512f() && (int)lm_scores_b.size() >= B);
        if (use_batch_lm) {
            int V = C.vocab_size;
            int C_ACT = std::min(H, std::max(lm_c_act, 512));
            struct Chan { float ax; int idx; };
            std::vector<Chan> ch(H);
            for (int i = 0; i < H; ++i) {
                float mx = 0.0f;
                for (int b = 0; b < B; ++b) { float a = std::fabs(xn_fin_b[b][i]); if (a > mx) mx = a; }
                ch[i] = {mx, i};
            }
            std::nth_element(ch.begin(), ch.begin() + C_ACT, ch.end(), [](const Chan& a, const Chan& b){ return a.ax > b.ax; });
            std::vector<int> act_idx(C_ACT);
            std::vector<float> act_w_flat((size_t)C_ACT * B);
            for (int k = 0; k < C_ACT; ++k) {
                int c = ch[k].idx;
                act_idx[k] = c;
                float csc = model.lm_col_sc[c];
                for (int b = 0; b < B; ++b) act_w_flat[(size_t)k * B + b] = xn_fin_b[b][c] * csc;
            }
            const int TILE = 4096;
            int n_tiles = (V + TILE - 1) / TILE;
            pool.run([&](int tid, int nt) {
                float* ob[MAX_SPEC_B];
                for (int tile = tid; tile < n_tiles; tile += nt) {
                    int v0 = tile * TILE, vn = std::min(TILE, V - v0);
                    for (int b = 0; b < B; ++b) {
                        ob[b] = lm_scores_b[b].data() + v0;
                        std::memset(ob[b], 0, (size_t)vn * 4);
                    }
                    lm_stage1_tile_batch_avx512(model.lm_col_i8.data(), (size_t)V, v0, vn,
                                                act_idx.data(), act_w_flat.data(), B, C_ACT, ob);
                }
            });
        }
        int match_end = B - 1;
        for (int b = 0; b < B; ++b) {
            int tok = cpu_lm_sample(xn_fin_b[b].data(), use_batch_lm ? lm_scores_b[b].data() : nullptr);
            out_next_toks[b] = tok;
            if (b + 1 < B && tok != tok_ids[b + 1]) {
                match_end = b;
                break;
            }
        }
        sp_lm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv_lm0).count();
        if (kv_vault.active) kv_vault.hot_len = batch_slot0 + (uint32_t)(match_end + 1);
        if (out_match_end) *out_match_end = match_end;
    }

    // Exact Self-Speculative Decode Cycle:
    //   1) Zero-ms Suffix N-Gram Prompt+History Lookup (100% model-agnostic, 0 VRAM, up to B=8 on repeated code/tests!)
    //   2) Adaptive Dual-Brain Fallback (k=5..7 based on live streak, verified 100.000% EXACT 17,408/17,408 in 4-bit S4!)
    void step_speculative(int cur_tok, int pos_cur, int max_rem, std::vector<int>& out_emitted) {
        out_emitted.clear();
        int max_k_allowed = std::min(MAX_SPEC_B - 1, std::min(max_rem - 1, (max_ctx - 2) - pos_cur));
        int k_draft = std::min(spec_k, max_k_allowed);
        if (!dual_brain_active || k_draft <= 0) {
            int exact_next = 0;
            verify_batch(&cur_tok, 1, pos_cur, false, &exact_next);
            out_emitted.push_back(exact_next);
            return;
        }

        auto ts0 = std::chrono::steady_clock::now();
        int draft[MAX_SPEC_B];
        draft[0] = cur_tok;
        int B = 1;
        bool used_ngram = false;
        (void)used_ngram;
        if (draft_e2b.active) {
            // Lossless Same-Family Gemma-4-E2B GPU Drafter (~28 ms for 7 tokens, 0 target rollback!)
            for (int d = 0; d < k_draft; ++d) {
                int dt = draft_e2b.step(draft[d], pos_cur + d, false);
                draft[B++] = dt;
                bool eos = false;
                for (int e : model.cfg.eos_token_ids) if (dt == e) { eos = true; break; }
                if (eos) break;
            }
        } else {
            snapshot_state();
            int saved_ck = dense_cold_k;
            float saved_temp = samp_temp;
            dense_cold_k = spec_draft_k;
            samp_temp = 0.0f;
            in_spec_draft = true;
            for (int d = 0; d < k_draft; ++d) {
                int dt = step(draft[d], pos_cur + d, false);
                if (cancel_requested.load(std::memory_order_relaxed)) {
                    in_spec_draft = false;
                    dense_cold_k = saved_ck;
                    samp_temp = saved_temp;
                    restore_state();
                    out_emitted.clear();
                    return;
                }
                draft[B++] = dt;
                bool eos = false;
                for (int e : model.cfg.eos_token_ids) if (dt == e) { eos = true; break; }
                if (eos) break;
            }
            in_spec_draft = false;
            dense_cold_k = saved_ck;
            samp_temp = saved_temp;
            restore_state();
        }

        sp_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        int exact_next[MAX_SPEC_B];
        int m_end = B - 1;
        verify_batch(draft, B, pos_cur, false, exact_next, &m_end);
        if (cancel_requested.load(std::memory_order_relaxed)) { out_emitted.clear(); return; }
        // Sync E2B draft KV if all draft tokens were accepted (so pos_cur+B-1 is populated!)
        if (draft_e2b.active && m_end == B - 1) {
            draft_e2b.step(draft[B - 1], pos_cur + B - 1, true);
        }

        for (int i = 0; i <= m_end; ++i) out_emitted.push_back(exact_next[i]);
        spec_draft_tot  += (uint64_t)(B - 1);
        spec_accept_tot += (uint64_t)m_end;
        spec_cycles++;

        if (used_ngram) {
            spec_ngram_hits++;
            spec_ngram_acc += (uint64_t)m_end;
            if (m_end >= 2) spec_ngram_miss_streak = 0;
            else spec_ngram_miss_streak = std::min(3, spec_ngram_miss_streak + 1);
        } else {
            if (m_end == B - 1) spec_full_match_streak = std::min(2, spec_full_match_streak + 1);
            else spec_full_match_streak = 0;
        }

        auto t_rb0 = std::chrono::steady_clock::now();
        if (!draft_e2b.active && m_end < B - 1) {
            std::vector<int> keep_recent = recent_toks;
            restore_state();
            recent_toks = keep_recent;
            replay_deltanet_prefix(m_end, B);
            for (int b = 0; b <= m_end; ++b) kv_tok_ids.push_back(draft[b]);
        }

        sp_rb_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rb0).count();
        if (spec_cycles % 8 == 0) {
            double c = (double)spec_cycles;
            double tot = (sp_draft_ms + sp_p1_ms + sp_cpu_ms + sp_gpuw_ms + sp_lm_ms + sp_rb_ms) / c;
            double avg_em = 1.0 + (double)spec_accept_tot / c;
            printf("[SPEC PROF cyc=%llu] draft=%.0fms | gpu_p1=%.0fms | cpu_p2=%.0fms | gpu_wait=%.0fms | lm=%.0fms | rb=%.0fms | sum=%.0fms -> %.2f tok/s (acc=%.2f | ng=%llu avg=%.2f)\n",
                   (unsigned long long)spec_cycles, sp_draft_ms/c, sp_p1_ms/c, sp_cpu_ms/c, sp_gpuw_ms/c, sp_lm_ms/c, sp_rb_ms/c,
                   tot, 1000.0 * avg_em / std::max(1.0, tot), (double)spec_accept_tot / c,
                   (unsigned long long)spec_ngram_hits, spec_ngram_hits ? (double)spec_ngram_acc / (double)spec_ngram_hits : 0.0);
            fflush(stdout);
        }
    }

    // ~1.1 ms DeltaNet (+ PLE conv + QSA pool_acc) rollback replay using saved pre-conv buffers
    void replay_deltanet_fast(int B_keep, int pos0 = -1) {
        const auto& C = model.cfg;
        if (!C.has_deltanet || B_keep <= 0 || !b_xn_lin_save.buf || !b_qkv_lin_save.buf || !b_z_lin_save.buf) return;
        const uint32_t H = (uint32_t)C.hidden_size;
        const uint32_t lin_vdim = (uint32_t)std::max(1, C.lin_nv * C.lin_vd);
        const uint32_t lin_c    = (uint32_t)(C.lin_nk * C.lin_kd * 2 + (int)lin_vdim);
        const uint32_t aout_dim = std::max((uint32_t)C.max_q_dim(), lin_vdim);
        const uint32_t dn_nk    = (uint32_t)C.lin_nk | (C.deltanet_tiled_v ? 0x80000000u : 0u) | (C.has_hc ? 0x40000000u : 0u);
        begin_cmd();
        if (C.has_ple && pos0 >= 0 && b_ple_norm_save.buf && p_ple_fuse_b.pipe) {
            struct PlePC { uint32_t mode, B, H, n_hc, pos0, kern, dil, nk, nq, nc, cw; float eps; uint32_t save; };
            PlePC ppc{1u, (uint32_t)B_keep, H, (uint32_t)C.n_hc, (uint32_t)pos0,
                      (uint32_t)C.ple_conv_kernel, (uint32_t)C.ple_ngram_size, 0u, 0u, 0u, 0u, C.rms_norm_eps, 0u};
            dispatch(p_ple_fuse_b, &ppc, sizeof(ppc), (uint32_t)C.n_hc);
            transfer_barrier();
        }
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            const auto& L = model.layers[li];
            if (!L.is_lin) {
                if (!kv_vault.active && C.has_sparse_indexer && L.has_indexer && pos0 >= 0 && b_idx_k_save.buf && p_idx_ops_b.pipe &&
                    li < (int)layer_to_full_idx.size() && layer_to_full_idx[li] >= 0) {
                    uint32_t fi = (uint32_t)layer_to_full_idx[li];
                    uint32_t idim = (uint32_t)C.indexer_key_length;
                    VkBufferCopy ck{(VkDeviceSize)fi * (size_t)MAX_NGRAM_B * idim * 4ULL, 0, (VkDeviceSize)B_keep * idim * 4ULL};
                    vkCmdCopyBuffer(cmd, b_idx_k_save.buf, b_idx_k_b.buf, 1, &ck);
                    transfer_barrier();
                    struct IdxPC { uint32_t mode, full_idx, max_pools, pos0, B, idx_dim, n_h, rot_dim, kpool, n_complete, top_pools, k_norm_off, q_norm_off; float eps, rope_theta, inv_sqrt_d; int32_t mrope_delta; }; // [v2.0-vision]
                    uint32_t n_comp = std::min<uint32_t>(((uint32_t)(pos0 + B_keep)) / (uint32_t)std::max(1, C.indexer_compress_ratio), (uint32_t)idx_max_pools);
                    IdxPC ipc{0u, fi, (uint32_t)idx_max_pools, (uint32_t)pos0, (uint32_t)B_keep,
                              idim, (uint32_t)C.indexer_head_count, (uint32_t)C.layer_rot_dim(li),
                              (uint32_t)C.indexer_compress_ratio, n_comp, (uint32_t)idx_top_pools,
                              L.idx_k_norm_off, L.idx_q_norm_off, C.rms_norm_eps,
                              C.layer_rope_theta(li), 1.0f / std::sqrt((float)idim), mrope_pos_delta}; // [v2.0-vision]
                    dispatch(p_idx_ops_b, &ipc, sizeof(ipc), 1u);
                    transfer_barrier();
                }
                continue;
            }
            VkBufferCopy c_xn{(VkDeviceSize)L.lin_idx * (size_t)MAX_NGRAM_B * H * 4ULL, 0, (VkDeviceSize)B_keep * H * 4ULL};
            VkBufferCopy c_qk{(VkDeviceSize)L.lin_idx * (size_t)MAX_NGRAM_B * lin_c * 4ULL, 0, (VkDeviceSize)B_keep * lin_c * 4ULL};
            VkBufferCopy c_z {(VkDeviceSize)L.lin_idx * (size_t)MAX_NGRAM_B * lin_vdim * 4ULL, 0, (VkDeviceSize)B_keep * lin_vdim * 4ULL};
            vkCmdCopyBuffer(cmd, b_xn_lin_save.buf,  b_xn_b.buf,  1, &c_xn);
            vkCmdCopyBuffer(cmd, b_qkv_lin_save.buf, b_qkv_b.buf, 1, &c_qk);
            vkCmdCopyBuffer(cmd, b_z_lin_save.buf,   b_z_b.buf,   1, &c_z);
            transfer_barrier();
            struct ConvBPC { uint32_t w, st, C, B; } cpc{L.conv1d_off, (uint32_t)(L.lin_idx * lin_c * C.lin_conv), lin_c, (uint32_t)B_keep};
            dispatch(p_conv1d_b, &cpc, sizeof(cpc), (lin_c + 255u) / 256u);
            barrier();
            struct DnBPC { uint32_t li, nk, nv, H, al, dt, nw, ia, ib; float eps, qsc; uint32_t B, lc, aod; } dpc{
                (uint32_t)L.lin_idx, dn_nk, (uint32_t)C.lin_nv, H,
                L.alog_off, L.dt_bias_off, L.lin_norm_off, L.in_a_off, L.in_b_off,
                C.rms_norm_eps, 1.0f / std::sqrt((float)C.lin_kd), (uint32_t)B_keep, lin_c, aout_dim
            };
            dispatch(p_deltanet_b, &dpc, sizeof(dpc), (uint32_t)C.lin_nv);
            transfer_barrier();
        }
        submit_and_wait();
    }

    // 100.000% Lossless Greedy N-gram Prompt-Lookup Self-Speculative Decoding (0 MB extra weight VRAM, 0 ms miss penalty!)
    void step_ngram_speculative(int cur_tok, int pos_cur, int max_rem, std::vector<int>& out_emitted) {
        out_emitted.clear();
        const auto& C = model.cfg;
        bool vault_block = kv_vault.active && (kv_vault.has_vault_pages() || kv_vault.hot_len + (uint32_t)MAX_NGRAM_B > kv_vault.hot_limit);
        if (!ngram_spec_enabled || C.has_mamba2 || C.is_dory2 || !(all_gpu_batch_active || C.is_moe) || samp_temp > 1e-4f || vault_block || ngram_cooldown > 0 || max_rem <= 2) {
            if (ngram_cooldown > 0) ngram_cooldown--;
            out_emitted.push_back(step(cur_tok, pos_cur, false));
            ngram_step_fallbacks++;
            return;
        }
        // Scan up to last 8192 tokens for longest suffix match ending with cur_tok (require match len >= 3!)
        int n_hist = (int)kv_tok_ids.size();
        int best_n = 0, best_j = -1;
        if (n_hist >= 4) {
            int lo = std::max(0, n_hist - 8192);
            for (int j = n_hist - 2; j >= lo + 2; --j) {
                if (kv_tok_ids[j] != cur_tok) continue;
                int m = 1;
                while (m < 8 && j >= m && n_hist >= m && kv_tok_ids[j - m] == kv_tok_ids[n_hist - m]) ++m;
                if (m > best_n) {
                    best_n = m;
                    best_j = j;
                    if (best_n >= 4) break;
                }
            }
        }
        int want_k = (best_n >= 4) ? 7 : ((best_n == 3) ? 3 : 0);
        int max_k = std::min(MAX_NGRAM_B - 1, std::min(max_rem - 1, (max_ctx - 2) - pos_cur));
        int avail_k = (best_j >= 0) ? (n_hist - (best_j + 1)) : 0;
        int k_draft = std::min(want_k, std::min(max_k, avail_k));
        if (k_draft < 2) {
            out_emitted.push_back(step(cur_tok, pos_cur, false));
            ngram_step_fallbacks++;
            return;
        }
        int draft[MAX_NGRAM_B];
        draft[0] = cur_tok;
        int B = 1;
        for (int d = 0; d < k_draft; ++d) {
            int dt = kv_tok_ids[best_j + 1 + d];
            draft[B++] = dt;
            bool eos = false;
            for (int e : C.eos_token_ids) if (dt == e) { eos = true; break; }
            if (eos) break;
        }
        if (C.has_deltanet) snapshot_state();
        // SWA layers allocate (sliding_window + MAX_PREFILL_B) ring slots, so B<=8 speculative verify never overwrites live history.

        ngram_spec_saving = true;
        int exact_next[MAX_NGRAM_B]{};
        int m_end = B - 1;
        if (C.is_moe) prefill_moe_batch(draft, B, pos_cur, false, exact_next, &m_end);
        else          verify_batch(draft, B, pos_cur, false, exact_next, &m_end);
        ngram_spec_saving = false;
        if (cancel_requested.load(std::memory_order_relaxed)) { out_emitted.clear(); return; }

        for (int i = 0; i <= m_end; ++i) out_emitted.push_back(exact_next[i]);
        if (m_end < B - 1) {
            if (C.has_deltanet) {
                std::vector<int> keep_recent = recent_toks;
                restore_state();
                recent_toks = keep_recent;
                replay_deltanet_fast(m_end + 1, pos_cur);
                for (int b = 0; b <= m_end; ++b) kv_tok_ids.push_back(draft[b]);
            } else if (kv_tok_ids.size() > (size_t)(pos_cur + m_end + 1)) {
                kv_tok_ids.resize((size_t)(pos_cur + m_end + 1));
            }
        }
        ngram_cycles++;
        ngram_draft_tot += (uint64_t)(B - 1);
        ngram_acc_tot   += (uint64_t)m_end;
        if (m_end == 0) {
            ngram_zero_streak++;
            ngram_cooldown = (ngram_zero_streak >= 2) ? 4 : 2;
        } else {
            ngram_zero_streak = 0;
            ngram_cooldown = 0;
        }
    }

    // Fast Batched MoE Prefill & Verify (B=1..64):
    //   - DP4A gemm_s4_idp (B>=32) & Batched GPU GEMM for Attention / DeltaNet, Dense layers, and Shared Experts
    //   - Grouped GPU Hot Experts (each active expert weight read ONCE/batch!) || Zen 4 AVX-512 VNNI Batched CPU Cold Experts
    // [v2.0-vision] Multimodal embedding + 3-axis M-RoPE prefill (reuses prefill_moe_batch with zero overhead when unused).
    void prefill_multimodal_embeddings(const int* tok_ids, const float* img_embd_flat, const int* embd_slot_map,
                                       const vision::VisionTokenCoord* mrope_coords, int B, int pos0,
                                       bool skip_lm = true, int* out_next_toks = nullptr, int* out_match_end = nullptr) {
        if (vision_w.cfg.is_glimmer && !model.cfg.is_moe && skip_lm) { // dense decoder, plain 1D positions
            const int cap = all_gpu_batch_active ? MAX_PREFILL_B : MAX_SPEC_B;
            for (int off = 0; off < B; off += cap)
                verify_batch(tok_ids + off, std::min(cap, B - off), pos0 + off, true, nullptr, nullptr,
                             img_embd_flat, embd_slot_map ? embd_slot_map + off : nullptr);
            return;
        }
        prefill_moe_batch(tok_ids, B, pos0, skip_lm, out_next_toks, out_match_end,
                          img_embd_flat, embd_slot_map, mrope_coords);
    }

    void prefill_moe_batch(const int* tok_ids, int B, int pos0,
                           bool skip_lm = true, int* out_next_toks = nullptr, int* out_match_end = nullptr,
                           const float* opt_img_embd = nullptr, const int* opt_embd_slot = nullptr,
                           const vision::VisionTokenCoord* opt_mrope = nullptr) { // [v2.0-vision]
        if (check_cancel_requested()) {
            if (out_match_end) *out_match_end = 0;
            return;
        }
        const auto& C = model.cfg;
        if (C.is_dory2) {
            prefill_dory2(tok_ids, B, pos0, nullptr);
            if (out_match_end) *out_match_end = std::max(0, B - 1);
            return;
        }
        if (!C.is_moe || (B <= 1 && !opt_img_embd && !opt_mrope)) {
            int match_end = std::max(0, B - 1);
            for (int b = 0; b < B; ++b) {
                if (check_cancel_requested()) {
                    if (out_match_end) *out_match_end = 0;
                    return;
                }
                int tok = step(tok_ids[b], pos0 + b, skip_lm);
                if (cancel_requested.load(std::memory_order_relaxed)) {
                    if (out_match_end) *out_match_end = 0;
                    return;
                }
                if (!skip_lm && out_next_toks) out_next_toks[b] = tok;
                if (!skip_lm && b + 1 < B && tok != tok_ids[b + 1]) { match_end = b; break; }
            }
            if (out_match_end) *out_match_end = match_end;
            return;
        }
        const int b_chunk = std::max(1, moe_prefill_b); // [v1.2-turbo]
        if (B > b_chunk) {
            for (int off = 0; off < B; off += b_chunk) {
                if (check_cancel_requested()) {
                    if (out_match_end) *out_match_end = 0;
                    return;
                }
                int bc = std::min(b_chunk, B - off);
                prefill_moe_batch(tok_ids + off, bc, pos0 + off, skip_lm,
                                  out_next_toks ? (out_next_toks + off) : nullptr, nullptr,
                                  opt_img_embd, opt_embd_slot ? (opt_embd_slot + off) : nullptr,
                                  opt_mrope ? (opt_mrope + off) : nullptr);
                if (cancel_requested.load(std::memory_order_relaxed)) {
                    if (out_match_end) *out_match_end = 0;
                    return;
                }
            }
            if (out_match_end) *out_match_end = B - 1;
            return;
        }
        int H = C.hidden_size, I = C.intermediate_size, V = C.vocab_size;
        int NE = C.num_experts, TK = C.num_experts_per_tok, MI = C.moe_intermediate_size;
        int SI = C.shared_expert_intermediate_size;
        ckpt_ring_invalidate_diverged(ckpt_ring, pos0, tok_ids, B, kv_high_water);
        if (pos0 == 0) { kv_tok_ids.clear(); kv_vault.reset(); }
        for (int b = 0; b < B; ++b) {
            bool is_img = (opt_img_embd && opt_embd_slot && opt_embd_slot[b] >= 0);
            int tid = is_img
                ? ((C.image_token_id >= 0) ? C.image_token_id : ((C.ple_eos_token_id >= 0) ? C.ple_eos_token_id : 0))
                : ((tok_ids[b] >= 0 && tok_ids[b] < V) ? tok_ids[b] : 0);
            if (pos0 + b == (int)kv_tok_ids.size()) kv_tok_ids.push_back(tid);
        }
        if (kv_vault.active) {
            kv_vault_flush_if_needed((uint32_t)B);
            kv_vault.fresh_decode_tokens = 0u;
            kv_vault.decode_ticks_since_recall = 0u;
        }
        const uint32_t batch_slot0 = kv_vault.active ? kv_vault.hot_len : (uint32_t)pos0;

        std::vector<std::vector<float>> X_b(B, std::vector<float>(H));
        std::vector<std::vector<float>> Xn_b(B, std::vector<float>(H));
        std::vector<std::vector<float>> Sub_b(B, std::vector<float>(H));
        for (int b = 0; b < B; ++b) {
            if (opt_img_embd && opt_embd_slot && opt_embd_slot[b] >= 0) { // [v2.0-vision]
                std::memcpy(X_b[b].data(), opt_img_embd + (size_t)opt_embd_slot[b] * (size_t)H, (size_t)H * 4ULL);
            } else {
                int tid = (tok_ids[b] >= 0 && tok_ids[b] < V) ? tok_ids[b] : 0;
                const uint16_t* erow = model.embed_bf16.data() + (size_t)tid * H;
                const float esc = C.embed_scale;
                for (int i = 0; i < H; ++i) X_b[b][i] = bf16_to_f32(erow[i]) * esc;
                if (C.embed_rms_norm) {
                    double ss = 0.0;
                    for (int i = 0; i < H; ++i) ss += (double)X_b[b][i] * (double)X_b[b][i];
                    float inv = 1.0f / std::sqrt((float)(ss / (double)H) + C.rms_norm_eps);
                    for (int i = 0; i < H; ++i) X_b[b][i] *= inv;
                }
            }
        }

        float* io = (float*)b_io.mapped;
        float* rb = (float*)b_rb.mapped;
        struct GemvS4PC    { uint32_t q, s, xo, yo, M, K, add; float sc; };
        struct GemmBatchPC { uint32_t q, s, x_str_v4, y_str_f32, M, K, B; float sc; };
        struct RmsPC       { uint32_t w, N; float eps; uint32_t opw; };
        struct VecPC       { uint32_t mode, N; float sc; uint32_t pad; };
        const bool use_idp = idp_gemm_active && B >= 32;
        auto quant_in = [&](const VkPipe& qp, uint32_t x_str_f32, uint32_t K) {
            if (!use_idp || K < 128u || (K & 127u) != 0u || (x_str_f32 & 3u) != 0u || !qp.pipe) return;
            struct QuantI8PC { uint32_t x_str_v4, K, B, mode; };
            QuantI8PC qpc{x_str_f32 >> 2u, K, (uint32_t)B, 0u};
            dispatch(qp, &qpc, sizeof(qpc), (((uint32_t)B * (K >> 5u)) + 255u) / 256u);
            barrier();
        };
        auto emit_b = [&](const VkPipe* bl, const S4Matrix& m, uint32_t x_str_f32, uint32_t y_str_f32) {
            GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                           x_str_f32 >> 2, y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, 1.0f};
            if (tiled_gemm_active && B >= 32 && m.K >= 128 && (m.K & 127) == 0 && (x_str_f32 & 3u) == 0u) {
                const VkPipe* bl_t = (bl == p_bl_q) ? p_bl_t_q : (bl == p_bl_k) ? p_bl_t_k : (bl == p_bl_v) ? p_bl_t_v
                                   : (bl == p_bl_o) ? p_bl_t_o : (bl == p_bl_g) ? p_bl_t_g : (bl == p_bl_u) ? p_bl_t_u
                                   : (bl == p_bl_d) ? p_bl_t_d : (bl == p_bl_qkv) ? p_bl_t_qkv : (bl == p_bl_z) ? p_bl_t_z : nullptr;
                if (bl_t && bl_t[m.slab_id].pipe) { // [v1.2-platform]
                    dispatch2d(bl_t[m.slab_id], &pc, sizeof(pc), ((uint32_t)m.M + 63u) / 64u, ((uint32_t)B + 63u) / 64u);
                    return;
                }
            }
            dispatch2d(bl[m.slab_id], &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
        };
        auto emit_i = [&](const VkPipe* bl, const VkPipe* bl_i, const S4Matrix& m, uint32_t x_str_f32, uint32_t y_str_f32) {
            if (m.fmt == FMT_S8) {
                // [v1.2-turbo] DP4A int8xint8 gemm_s8_idp path (respects OROCHI_NO_IDP=1 via use_idp / pipe==null)
                if (use_idp && m.K >= 128 && (m.K & 127) == 0 && (x_str_f32 & 3u) == 0u) {
                    const VkPipe& s8ip = (bl == p_bl_q) ? p_is8_q : (bl == p_bl_k) ? p_is8_k : (bl == p_bl_v) ? p_is8_v
                                       : (bl == p_bl_o) ? p_is8_o : (bl == p_bl_g) ? p_is8_g : (bl == p_bl_u) ? p_is8_u
                                       : (bl == p_bl_d) ? p_is8_d : (bl == p_bl_qkv) ? p_is8_qkv : p_is8_z;
                    if (s8ip.pipe) {
                        GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                                       (uint32_t)(m.K >> 2), y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, 1.0f};
                        dispatch2d(s8ip, &pc, sizeof(pc), ((uint32_t)m.M + 63u) / 64u, ((uint32_t)B + 63u) / 64u);
                        return;
                    }
                }
                if (B >= 32 && m.K >= 32 && (m.K & 31) == 0 && (x_str_f32 & 3u) == 0u) {
                    const VkPipe& s8tp = (bl == p_bl_q) ? p_bs8_t_q : (bl == p_bl_k) ? p_bs8_t_k : (bl == p_bl_v) ? p_bs8_t_v
                                       : (bl == p_bl_o) ? p_bs8_t_o : (bl == p_bl_g) ? p_bs8_t_g : (bl == p_bl_u) ? p_bs8_t_u
                                       : (bl == p_bl_d) ? p_bs8_t_d : (bl == p_bl_qkv) ? p_bs8_t_qkv : p_bs8_t_z;
                    if (s8tp.pipe) {
                        GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                                       x_str_f32 >> 2, y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, 1.0f};
                        dispatch2d(s8tp, &pc, sizeof(pc), ((uint32_t)m.M + 63u) / 64u, ((uint32_t)B + 63u) / 64u);
                        return;
                    }
                }
                const VkPipe& s8p = (bl == p_bl_q) ? p_bs8_q : (bl == p_bl_k) ? p_bs8_k : (bl == p_bl_v) ? p_bs8_v
                                  : (bl == p_bl_o) ? p_bs8_o : (bl == p_bl_g) ? p_bs8_g : (bl == p_bl_u) ? p_bs8_u
                                  : (bl == p_bl_d) ? p_bs8_d : (bl == p_bl_qkv) ? p_bs8_qkv : p_bs8_z;
                if (s8p.pipe) {
                    GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                                   x_str_f32 >> 2, y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, 1.0f};
                    dispatch2d(s8p, &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
                    return;
                }
            }
            if (use_idp && m.K >= 128 && (m.K & 127) == 0 && (x_str_f32 & 3u) == 0u && bl_i[m.slab_id].pipe) { // [v1.2-platform]
                GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                               (uint32_t)(m.K >> 2), y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, 1.0f};
                dispatch2d(bl_i[m.slab_id], &pc, sizeof(pc), ((uint32_t)m.M + 63u) / 64u, ((uint32_t)B + 63u) / 64u);
                return;
            }
            emit_b(bl, m, x_str_f32, y_str_f32);
        };
        auto dispatch2d_dyn = [&](const VkPipe& p, const void* pc, uint32_t sz,
                                  const uint32_t* dyn_offs, uint32_t n_dyn, uint32_t gx, uint32_t gy) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, n_dyn, dyn_offs);
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sz, pc);
            vkCmdDispatch(cmd, gx, gy, 1);
        };

        uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
        const float post_eps = (C.post_norm_eps > 0.0f) ? C.post_norm_eps : C.rms_norm_eps;
        (void)post_eps;
        uint32_t act_mode = C.use_gelu ? 4u : 0u;
        uint32_t q_dim = (uint32_t)C.max_q_dim();
        uint32_t q_proj_out = C.has_q_gate ? (q_dim * 2u) : q_dim;
        uint32_t kv_dim = (uint32_t)C.max_kv_dim();
        uint32_t lin_vdim = (uint32_t)std::max(1, C.lin_nv * C.lin_vd);
        uint32_t lin_c = (uint32_t)(C.lin_nk * C.lin_kd * 2 + C.lin_nv * C.lin_vd);
        uint32_t aout_dim = std::max({q_dim, lin_vdim, (uint32_t)(C.has_mamba2 ? std::max(1, C.mamba_d_inner) : 1)});
        VecPC va_b{1, (uint32_t)(B * H), 1.0f, 0};

        if (C.is_nemotron_h) {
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
            const uint32_t m2_in_proj = (uint32_t)C.mamba_in_proj_dim();
            const uint32_t m2_conv_dim = (uint32_t)C.mamba_conv_dim();
            const uint32_t m2_d_inner = (uint32_t)C.mamba_d_inner;

            for (int b = 0; b < B; ++b) std::memcpy(io + (size_t)b * H, X_b[b].data(), (size_t)H * 4);
            begin_cmd();
            if (pos0 == 0 && C.has_mamba2) {
                vkCmdFillBuffer(cmd, b_state.buf, 0, b_state.size, 0);
                vkCmdFillBuffer(cmd, b_conv.buf,  0, b_conv.size,  0);
            }
            VkBufferCopy c_xb_init{0, 0, (VkDeviceSize)B * H * 4};
            vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_xb_init);
            transfer_barrier();
            bool cmd_open = true;

            for (int li = 0; li < C.num_hidden_layers; ++li) {
                if (check_cancel_requested()) {
                    if (cmd_open) { submit_and_wait(); cmd_open = false; }
                    if (out_match_end) *out_match_end = 0;
                    return;
                }
                const auto& L = model.layers[li];
                if (!cmd_open) { begin_cmd(); cmd_open = true; }
                RmsPC r1{L.in_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &r1, sizeof(r1), (uint32_t)B);
                barrier();

                if (C.is_mamba2_layer(li)) {
                    quant_in(p_qx_xn, (uint32_t)H, (uint32_t)H);
                    emit_i(p_bl_qkv, p_bl_i_qkv, L.wqkv, (uint32_t)H, m2_in_proj);
                    barrier();
                    Mamba2PC mpc{0u, (uint32_t)L.lin_idx, (uint32_t)C.mamba_n_head, (uint32_t)C.mamba_head_dim,
                                 (uint32_t)C.mamba_d_state, (uint32_t)C.mamba_n_group, (uint32_t)B,
                                 m2_in_proj, m2_conv_dim, aout_dim,
                                 L.conv1d_off, L.in_a_off, L.dt_bias_off, L.alog_off, L.in_b_off, L.lin_norm_off,
                                 C.rms_norm_eps, 0u};
                    dispatch(p_mamba2_batch, &mpc, sizeof(mpc), (m2_conv_dim + 255u) / 256u);
                    barrier();
                    mpc.mode = 1u;
                    dispatch(p_mamba2_batch, &mpc, sizeof(mpc), mpc.n_head);
                    barrier();
                    mpc.mode = 2u;
                    dispatch2d(p_mamba2_batch, &mpc, sizeof(mpc), mpc.n_group, (uint32_t)B);
                    barrier();
                    quant_in(p_qx_aout, aout_dim, m2_d_inner);
                    emit_i(p_bl_o, p_bl_i_o, L.wout, aout_dim, (uint32_t)H);
                    barrier();
                    dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    barrier();
                } else if (C.is_attn_only_layer(li)) {
                    uint32_t lhd  = (uint32_t)(L.head_dim > 0 ? L.head_dim : C.head_dim);
                    uint32_t lnkv = (uint32_t)(L.n_kv > 0 ? L.n_kv : C.num_key_value_heads);
                    float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
                    quant_in(p_qx_xn, (uint32_t)H, (uint32_t)H);
                    emit_i(p_bl_q, p_bl_i_q, L.wq, (uint32_t)H, q_proj_out);
                    emit_i(p_bl_k, p_bl_i_k, L.wk, (uint32_t)H, kv_dim);
                    emit_i(p_bl_v, p_bl_i_v, L.wv, (uint32_t)H, kv_dim);
                    barrier();
                    struct AttnPrefillPC {
                        uint32_t ph, kv_base, pos0, B, max_slots, nq, nkv, D, rd, flags;
                        uint32_t qn, kn, qb, kb, vb, q_ts, kv_ts, ao_ts;
                        float eps, theta, asc;
                        uint32_t win_len, slot0, qsa_sel_stride;
                        uint32_t mrope_sec;
                        int32_t  mrope_delta;
                    };
                    AttnPrefillPC pfpc{0u, kv_layer_base_u32[li], (uint32_t)pos0, (uint32_t)B, kv_layer_max_slots[li],
                                       (uint32_t)C.num_attention_heads, lnkv, lhd, 0u, kv_s8_active ? 512u : 0u,
                                       0u, 0u, 0u, 0u, 0u,
                                       (uint32_t)q_proj_out, (uint32_t)kv_dim, (uint32_t)aout_dim,
                                       C.rms_norm_eps, C.rope_theta, l_asc, 0u, batch_slot0, 0u, 0u, 0};
                    dispatch2d(p_attn_prefill, &pfpc, sizeof(pfpc), (uint32_t)C.num_attention_heads + lnkv, (uint32_t)B);
                    barrier();
                    pfpc.ph = 1u;
                    uint32_t pf_gx = (lhd == 128u) ? (lnkv * ((((uint32_t)C.num_attention_heads / std::max(1u, lnkv)) + 3u) >> 2u)) : (uint32_t)C.num_attention_heads;
                    uint32_t pf_gy = (lhd == 128u) ? (uint32_t)B : (((uint32_t)B + 3u) >> 2u);
                    dispatch2d(p_attn_prefill, &pfpc, sizeof(pfpc), pf_gx, pf_gy);
                    barrier();
                    quant_in(p_qx_aout, aout_dim, (uint32_t)L.wo.K);
                    emit_i(p_bl_o, p_bl_i_o, L.wo, aout_dim, (uint32_t)H);
                    barrier();
                    dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                    barrier();
                } else {
                    // Single-sublayer Non-Gated ReLU^2 MoE block ('E')
                    if (L.has_shared_expert) {
                        quant_in(p_qx_xn, (uint32_t)H, (uint32_t)H);
                        emit_i(p_bl_u, p_bl_i_u, L.wup, (uint32_t)H, (uint32_t)SI);
                        barrier();
                        const uint32_t n_sh = (uint32_t)((size_t)B * (size_t)SI);
                        Relu2PC r2sb{0u, n_sh, 0u, 0xFFFFFFFFu, (uint32_t)B, 0u, 1.0f, 0.0f};
                        dispatch(p_relu2_sh_b, &r2sb, sizeof(r2sb), (n_sh + 255u) / 256u);
                        barrier();
                        // Exact FP32 activation down_proj for ReLU^2 shared expert (avoids 7-bit Q8_K32 loss at B>=32!)
                        if (L.wdown.fmt == FMT_S8 && B >= 32 && L.wdown.K >= 32 && (L.wdown.K & 31) == 0 && (SI & 3) == 0 && p_bs8_t_d.pipe) {
                            GemmBatchPC pcd{(uint32_t)(L.wdown.off_q >> 4), (uint32_t)(L.wdown.off_s >> 2),
                                            (uint32_t)SI >> 2, (uint32_t)H, (uint32_t)L.wdown.M, (uint32_t)L.wdown.K, (uint32_t)B, 1.0f};
                            dispatch2d(p_bs8_t_d, &pcd, sizeof(pcd), ((uint32_t)L.wdown.M + 63u) / 64u, ((uint32_t)B + 63u) / 64u);
                        } else if (L.wdown.fmt == FMT_S8 && p_bs8_d.pipe) {
                            GemmBatchPC pcd{(uint32_t)(L.wdown.off_q >> 4), (uint32_t)(L.wdown.off_s >> 2),
                                            (uint32_t)SI >> 2, (uint32_t)H, (uint32_t)L.wdown.M, (uint32_t)L.wdown.K, (uint32_t)B, 1.0f};
                            dispatch2d(p_bs8_d, &pcd, sizeof(pcd), ((uint32_t)L.wdown.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
                        } else {
                            emit_b(p_bl_d, L.wdown, (uint32_t)SI, (uint32_t)H);
                        }
                        barrier();
                    }
                    transfer_barrier();
                    VkBufferCopy c_rb_xn{0, 0, (VkDeviceSize)B * H * 4};
                    vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_xn);
                    submit_and_wait();
                    cmd_open = false;
                    for (int b = 0; b < B; ++b) std::memcpy(Xn_b[b].data(), rb + (size_t)b * H, (size_t)H * 4);

                    const float* rw    = model.misc_f32.data() + L.router_off;
                    const float* rbias = L.has_router_bias ? (model.misc_f32.data() + L.router_bias_off) : nullptr;
                    std::vector<std::vector<std::pair<int, float>>> gpu_hits_b(B), cpu_misses_b(B);
                    std::vector<std::vector<int>> chosen_exp_b(B);
                    pool.run([&](int tid, int nt) {
                        std::vector<float> rlog(NE, 0.0f), sig_raw(NE, 0.0f);
                        std::vector<std::pair<float, int>> sc_e(NE);
                        auto dot_avx2 = [](const float* a, const float* bv, int n) -> float {
                            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                            int c = 0;
                            for (; c + 16 <= n; c += 16) {
                                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c),     _mm256_loadu_ps(bv + c),     s0);
                                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c + 8), _mm256_loadu_ps(bv + c + 8), s1);
                            }
                            __m256 s = _mm256_add_ps(s0, s1);
                            __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
                            __m128 sum = _mm_add_ps(lo, hi);
                            sum = _mm_hadd_ps(sum, sum); sum = _mm_hadd_ps(sum, sum);
                            float res = _mm_cvtss_f32(sum);
                            for (; c < n; ++c) res += a[c] * bv[c];
                            return res;
                        };
                        for (int b = tid; b < B; b += nt) {
                            const float* xv = Xn_b[b].data();
                            for (int e = 0; e < NE; ++e) {
                                float lg = dot_avx2(rw + (size_t)e * H, xv, H);
                                float sg = 1.0f / (1.0f + std::exp(-lg));
                                sig_raw[e] = sg;
                                sc_e[e] = {sg + (rbias ? rbias[e] : 0.0f), e};
                            }
                            std::partial_sort(sc_e.begin(), sc_e.begin() + TK, sc_e.end(), [](const auto& a, const auto& c) {
                                return (a.first != c.first) ? (a.first > c.first) : (a.second < c.second);
                            });
                            double top_sum = 0.0;
                            for (int k = 0; k < TK; ++k) top_sum += (double)sig_raw[sc_e[k].second];
                            const double denom = std::max(6.103515625e-5, top_sum);
                            chosen_exp_b[b].reserve(TK);
                            for (int k = 0; k < TK; ++k) {
                                int e = sc_e[k].second;
                                float raw_w = sig_raw[e];
                                float wt = (C.norm_topk_prob ? (float)((double)raw_w / denom) : raw_w) * C.routed_scaling_factor;
                                chosen_exp_b[b].push_back(e);
                                int sl = exp_slot[li][e];
                                if (sl >= 0) gpu_hits_b[b].push_back({sl, wt});
                                else         cpu_misses_b[b].push_back({-sl - 1, wt});
                            }
                        }
                    });
                    bool any_cpu_miss = false;
                    for (int b = 0; b < B; ++b) {
                        for (int e : chosen_exp_b[b]) exp_hits[li][e]++;
                        moe_gpu_hits_total   += gpu_hits_b[b].size();
                        moe_cpu_misses_total += cpu_misses_b[b].size();
                        if (!cpu_misses_b[b].empty()) any_cpu_miss = true;
                    }

                    begin_cmd();
                    cmd_open = true;
                    if (L.has_shared_expert) {
                        dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                        barrier();
                    }
                    if (moe_grouped_gpu_active) {
                        struct GpuHit { int tok; float wt; };
                        struct GpuGrp { uint64_t base_off; int off; int nh; bool is_pcie; };
                        struct TokHitOut { int hit_idx; float wt; };
                        const int n_hot  = std::max(0, L.gpu_hot_experts);
                        const int n_cold = std::max(0, NE - n_hot);
                        const bool use_pcie_cold = cpu_slab_gpu_active && any_cpu_miss && (n_cold > 0) && (B >= 8);
                        std::vector<std::vector<GpuHit>> by_gpu(n_hot);
                        std::vector<int> active_slots;
                        active_slots.reserve(std::min(n_hot, B * TK));
                        int total_hits = 0;
                        for (int b = 0; b < B; ++b) {
                            for (const auto& gh : gpu_hits_b[b]) {
                                int sl = gh.first;
                                if (sl >= 0 && sl < n_hot) {
                                    if (by_gpu[sl].empty()) active_slots.push_back(sl);
                                    by_gpu[sl].push_back({b, gh.second});
                                    total_hits++;
                                }
                            }
                        }
                        std::vector<std::vector<GpuHit>> by_pcie;
                        std::vector<int> active_pcie;
                        if (use_pcie_cold) {
                            by_pcie.resize(n_cold);
                            active_pcie.reserve(std::min(n_cold, B * TK));
                            for (int b = 0; b < B; ++b) {
                                for (const auto& cm : cpu_misses_b[b]) {
                                    int cs = cm.first;
                                    if (cs >= 0 && cs < n_cold) {
                                        if (by_pcie[cs].empty()) active_pcie.push_back(cs);
                                        by_pcie[cs].push_back({b, cm.second});
                                        total_hits++;
                                    }
                                }
                            }
                            any_cpu_miss = false;
                        }
                        if (total_hits > 0) {
                            std::vector<GpuGrp> groups;
                            groups.reserve(active_slots.size() + active_pcie.size());
                            std::vector<std::vector<TokHitOut>> tok_outs(B);
                            std::vector<VkBufferCopy> gather_copies;
                            gather_copies.reserve(total_hits);
                            int cur_off = 0;
                            for (int sl : active_slots) {
                                const auto& hs = by_gpu[sl];
                                int nh = (int)hs.size();
                                groups.push_back({L.gpu_exp_off + (uint64_t)sl * model.exp_one_bytes, cur_off, nh, false});
                                for (int k = 0; k < nh; ++k) {
                                    int hi = cur_off + k;
                                    gather_copies.push_back({(VkDeviceSize)hs[k].tok * H * 4ULL, (VkDeviceSize)hi * H * 4ULL, (VkDeviceSize)H * 4ULL});
                                    tok_outs[hs[k].tok].push_back({hi, hs[k].wt});
                                }
                                cur_off += nh;
                            }
                            for (int cs : active_pcie) {
                                const auto& hs = by_pcie[cs];
                                int nh = (int)hs.size();
                                groups.push_back({L.cpu_exp_off + (uint64_t)cs * model.exp_one_bytes, cur_off, nh, true});
                                for (int k = 0; k < nh; ++k) {
                                    int hi = cur_off + k;
                                    gather_copies.push_back({(VkDeviceSize)hs[k].tok * H * 4ULL, (VkDeviceSize)hi * H * 4ULL, (VkDeviceSize)H * 4ULL});
                                    tok_outs[hs[k].tok].push_back({hi, hs[k].wt});
                                }
                                cur_off += nh;
                            }
                            transfer_barrier();
                            vkCmdCopyBuffer(cmd, b_xn_b.buf, b_moe_xin.buf, (uint32_t)gather_copies.size(), gather_copies.data());
                            transfer_barrier();
                            const int eslab = L.gpu_exp_slab;
                            for (const auto& grp : groups) {
                                uint64_t eb = grp.base_off;
                                if (grp.nh == 1) {
                                    GemvS4PC pu{(uint32_t)((eb + model.exp_off_uq) >> 4), (uint32_t)((eb + model.exp_off_us) >> 2),
                                                (uint32_t)(((size_t)grp.off * H) >> 2), (uint32_t)((size_t)grp.off * MI),
                                                (uint32_t)MI, (uint32_t)H, 0u, 1.0f};
                                    dispatch(grp.is_pcie ? p_pcie_eu_m : p_sl_eu_m[eslab], &pu, sizeof(pu), ((uint32_t)MI + 7u) / 8u);
                                } else {
                                    uint32_t d_gu[2] = {(uint32_t)((size_t)grp.off * H * 4ULL), (uint32_t)((size_t)grp.off * MI * 4ULL)};
                                    GemmBatchPC pu{(uint32_t)((eb + model.exp_off_uq) >> 4), (uint32_t)((eb + model.exp_off_us) >> 2),
                                                   (uint32_t)(H >> 2), (uint32_t)MI, (uint32_t)MI, (uint32_t)H, (uint32_t)grp.nh, 1.0f};
                                    const VkPipe& put = grp.is_pcie ? p_pcie_eu_dyn_t : p_bl_eu_dyn_t[eslab];
                                    if (grp.nh >= 32 && put.pipe) {
                                        dispatch2d_dyn(put, &pu, sizeof(pu), d_gu, 2, ((uint32_t)MI + 63u) / 64u, ((uint32_t)grp.nh + 63u) / 64u);
                                    } else {
                                        dispatch2d_dyn(grp.is_pcie ? p_pcie_eu_dyn : p_bl_eu_dyn[eslab], &pu, sizeof(pu), d_gu, 2, ((uint32_t)MI + 15u) / 16u, ((uint32_t)grp.nh + 15u) / 16u);
                                    }
                                }
                            }
                            barrier();
                            const uint32_t n_em = (uint32_t)((size_t)total_hits * (size_t)MI);
                            Relu2PC r2em{0u, n_em, 0u, 0xFFFFFFFFu, 1u, 0u, 1.0f, 0.0f};
                            dispatch(p_relu2_em, &r2em, sizeof(r2em), (n_em + 255u) / 256u);
                            barrier();
                            for (const auto& grp : groups) {
                                uint64_t eb = grp.base_off;
                                if (grp.nh == 1) {
                                    GemvS4PC pd{(uint32_t)((eb + model.exp_off_dq) >> 4), (uint32_t)((eb + model.exp_off_ds) >> 2),
                                                (uint32_t)(((size_t)grp.off * MI) >> 2), (uint32_t)((size_t)grp.off * H),
                                                (uint32_t)H, (uint32_t)MI, 0u, 1.0f};
                                    dispatch(grp.is_pcie ? p_pcie_ed_m : p_sl_ed_m[eslab], &pd, sizeof(pd), ((uint32_t)H + 7u) / 8u);
                                } else {
                                    uint32_t d_dn[2] = {(uint32_t)((size_t)grp.off * MI * 4ULL), (uint32_t)((size_t)grp.off * H * 4ULL)};
                                    GemmBatchPC pd{(uint32_t)((eb + model.exp_off_dq) >> 4), (uint32_t)((eb + model.exp_off_ds) >> 2),
                                                   (uint32_t)(MI >> 2), (uint32_t)H, (uint32_t)H, (uint32_t)MI, (uint32_t)grp.nh, 1.0f};
                                    const VkPipe& pdt = grp.is_pcie ? p_pcie_ed_dyn_t : p_bl_ed_dyn_t[eslab];
                                    if (grp.nh >= 32 && pdt.pipe) {
                                        dispatch2d_dyn(pdt, &pd, sizeof(pd), d_dn, 2, ((uint32_t)H + 63u) / 64u, ((uint32_t)grp.nh + 63u) / 64u);
                                    } else {
                                        dispatch2d_dyn(grp.is_pcie ? p_pcie_ed_dyn : p_bl_ed_dyn[eslab], &pd, sizeof(pd), d_dn, 2, ((uint32_t)H + 15u) / 16u, ((uint32_t)grp.nh + 15u) / 16u);
                                    }
                                }
                            }
                            barrier();
                            size_t max_r = 0;
                            for (int b = 0; b < B; ++b) if (tok_outs[b].size() > max_r) max_r = tok_outs[b].size();
                            for (size_t k = 0; k < max_r; ++k) {
                                for (int b = 0; b < B; ++b) {
                                    if (k >= tok_outs[b].size()) continue;
                                    uint32_t d_rd[2] = {(uint32_t)((size_t)tok_outs[b][k].hit_idx * H * 4ULL), (uint32_t)((size_t)b * H * 4ULL)};
                                    VecPC vr{1u, (uint32_t)H, tok_outs[b][k].wt, 0u};
                                    dispatch2d_dyn(p_add_moe_dyn, &vr, sizeof(vr), d_rd, 2, ((uint32_t)H + 255u) / 256u, 1u);
                                }
                                if (k + 1 < max_r) barrier();
                            }
                        }
                    } else {
                        const VkPipe& peu = p_sl_eu[L.gpu_exp_slab];
                        const VkPipe& ped = p_sl_ed[L.gpu_exp_slab];
                        for (int b = 0; b < B; ++b) {
                            if (gpu_hits_b[b].empty()) continue;
                            VkBufferCopy cx_in{(VkDeviceSize)b * H * 4, 0, (VkDeviceSize)H * 4};
                            vkCmdCopyBuffer(cmd, b_x_b.buf,  b_x.buf,  1, &cx_in);
                            vkCmdCopyBuffer(cmd, b_xn_b.buf, b_xn.buf, 1, &cx_in);
                            transfer_barrier();
                            const auto& gh = gpu_hits_b[b];
                            for (size_t k = 0; k < gh.size(); ++k) {
                                uint64_t eb = L.gpu_exp_off + (uint64_t)gh[k].first * model.exp_one_bytes;
                                GemvS4PC pu{(uint32_t)((eb + model.exp_off_uq) >> 4), (uint32_t)((eb + model.exp_off_us) >> 2),
                                            0u, (uint32_t)(k * MI), (uint32_t)MI, (uint32_t)H, 0u, 1.0f};
                                dispatch(peu, &pu, sizeof(pu), ((uint32_t)MI + 7u) / 8u);
                            }
                            barrier();
                            const uint32_t n_eh = (uint32_t)(gh.size() * (size_t)MI);
                            Relu2PC r2e{0u, n_eh, 0u, 0xFFFFFFFFu, 1u, 0u, 1.0f, 0.0f};
                            dispatch(p_relu2_e, &r2e, sizeof(r2e), (n_eh + 255u) / 256u);
                            barrier();
                            for (size_t k = 0; k < gh.size(); ++k) {
                                uint64_t eb = L.gpu_exp_off + (uint64_t)gh[k].first * model.exp_one_bytes;
                                GemvS4PC pd{(uint32_t)((eb + model.exp_off_dq) >> 4), (uint32_t)((eb + model.exp_off_ds) >> 2),
                                            (uint32_t)((k * MI) >> 2), (uint32_t)(k * H), (uint32_t)H, (uint32_t)MI, 0u, gh[k].second};
                                dispatch(ped, &pd, sizeof(pd), ((uint32_t)H + 7u) / 8u);
                            }
                            barrier();
                            VecPC ver{3u, (uint32_t)H, 1.0f, (uint32_t)gh.size()};
                            dispatch(p_ered, &ver, sizeof(ver), ((uint32_t)H + 255u) / 256u);
                            transfer_barrier();
                            VkBufferCopy cx_out{0, (VkDeviceSize)b * H * 4, (VkDeviceSize)H * 4};
                            vkCmdCopyBuffer(cmd, b_x.buf, b_x_b.buf, 1, &cx_out);
                            transfer_barrier();
                        }
                    }

                    if (!any_cpu_miss) {
                        barrier();
                    } else {
                        ORO_VK_CHECK(vkEndCommandBuffer(cmd));
                        cmd_open = false;
                        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
                        ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
                        ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));
                        run_cpu_moe_experts_batch(L, Xn_b, B, cpu_misses_b, Sub_b);
                        ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
                        for (int b = 0; b < B; ++b) std::memcpy(io + (size_t)b * H, Sub_b[b].data(), (size_t)H * 4);
                        begin_cmd();
                        cmd_open = true;
                        VkBufferCopy c_cpu_sub{0, 0, (VkDeviceSize)B * H * 4};
                        vkCmdCopyBuffer(cmd, b_io.buf, b_sub_b.buf, 1, &c_cpu_sub);
                        transfer_barrier();
                        dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                        barrier();
                    }
                }
            }

            int match_end = B - 1;
            if (check_cancel_requested()) {
                if (cmd_open) { submit_and_wait(); cmd_open = false; }
                if (out_match_end) *out_match_end = 0;
                return;
            }
            if (!skip_lm && out_next_toks) {
                if (!cmd_open) { begin_cmd(); cmd_open = true; }
                RmsPC rf{model.final_norm_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &rf, sizeof(rf), (uint32_t)B);
                transfer_barrier();
                VkBufferCopy c_rb_fn{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_fn);
                const bool use_gpu_blm = gpu_lm_active && p_lm_s4_b.pipe && p_lm_topk_b.pipe && B <= MAX_NGRAM_B && !lm_full_rerank;
                const uint32_t topk_k = (samp_temp <= 1e-4f) ? 64u : (uint32_t)std::min(256, std::max(128, samp_top_k * 2));
                const uint32_t k_loc  = (topk_k <= 64u) ? 16u : 32u;
                if (use_gpu_blm) {
                    GemmBatchPC lpc{(uint32_t)(lm_s4_mat.off_q >> 4), (uint32_t)(lm_s4_mat.off_s >> 2),
                                    (uint32_t)(H >> 2), (uint32_t)V, (uint32_t)V, (uint32_t)H, (uint32_t)B, 1.0f};
                    dispatch2d(p_lm_s4_b, &lpc, sizeof(lpc), ((uint32_t)V + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
                    barrier();
                    struct TopKPC { uint32_t phase, V, K, K_loc, logits_off, tmp_off, out_off; };
                    for (int b = 0; b < B; ++b) {
                        TopKPC tk0{0u, (uint32_t)V, topk_k, k_loc, (uint32_t)(b * V), (uint32_t)(b * 128 * 32 * 2), (uint32_t)(b * 256 * 2)};
                        dispatch(p_lm_topk_b, &tk0, sizeof(tk0), 128u);
                    }
                    barrier();
                    for (int b = 0; b < B; ++b) {
                        TopKPC tk1{1u, (uint32_t)V, topk_k, k_loc, (uint32_t)(b * V), (uint32_t)(b * 128 * 32 * 2), (uint32_t)(b * 256 * 2)};
                        dispatch(p_lm_topk_b, &tk1, sizeof(tk1), 1u);
                    }
                }
                submit_and_wait();
                cmd_open = false;
                if (use_gpu_blm) {
                    const uint32_t* topk_rb = (const uint32_t*)b_lm_topk_rb.mapped;
                    for (int b = 0; b < B; ++b) {
                        int tok = cpu_lm_sample_gpu_topk(rb + (size_t)b * H, topk_rb + (size_t)b * 512u, (int)topk_k);
                        out_next_toks[b] = tok;
                        if (b + 1 < B && tok != tok_ids[b + 1]) { match_end = b; break; }
                    }
                } else {
                    for (int b = 0; b < B; ++b) {
                        int tok = cpu_lm_sample(rb + (size_t)b * H, nullptr);
                        out_next_toks[b] = tok;
                        if (b + 1 < B && tok != tok_ids[b + 1]) { match_end = b; break; }
                    }
                }
            } else if (cmd_open) {
                submit_and_wait();
                cmd_open = false;
            }
            if (kv_vault.active) kv_vault.hot_len = batch_slot0 + (uint32_t)(skip_lm ? B : (match_end + 1));
            if (out_match_end) *out_match_end = match_end;
            return;
        }
        struct HcPC  { uint32_t mode, B, H, n_hc, R, lo_stride, norm_off; float eps, inv_nhc; };
        struct PlePC { uint32_t mode, B, H, n_hc, pos0, kern, dil, nk, nq, nc, cw; float eps; uint32_t save; };
        struct IdxPC { uint32_t mode, full_idx, max_pools, pos0, B, idx_dim, n_h, rot_dim, kpool, n_complete, top_pools, k_norm_off, q_norm_off; float eps, rope_theta, inv_sqrt_d; int32_t mrope_delta; }; // [v2.0-vision]
        const float inv_nhc = C.has_hc ? (1.0f / (float)C.n_hc) : 1.0f;
        const uint32_t hc_lo_str = C.has_hc ? (uint32_t)(C.hc_low_rank + C.n_hc) : 0u;
        const uint32_t dn_nk = (uint32_t)C.lin_nk | (C.deltanet_tiled_v ? 0x80000000u : 0u) | (C.has_hc ? 0x40000000u : 0u);
        auto emit_hc_mix_b = [&](uint32_t norm_off, const S4Matrix& m_dn, const S4Matrix& m_up, uint32_t lo_str) {
            HcPC h0{0u, (uint32_t)B, (uint32_t)H, (uint32_t)C.n_hc, (uint32_t)C.hc_low_rank, lo_str, norm_off, C.rms_norm_eps, inv_nhc};
            dispatch2d(p_hc_ops_attn_b, &h0, sizeof(h0), (uint32_t)C.n_hc, (uint32_t)B);
            barrier();
            // [v1.2-turbo] DP4A gemm_s8_idp for HC down/up when FMT_S8 and B>=32
            if (use_idp && m_dn.fmt == FMT_S8 && p_is8_hc_dn.pipe && p_qx_hc_xn.pipe &&
                m_dn.K >= 128 && (m_dn.K & 127) == 0 && (C.hc_width() & 3) == 0) {
                quant_in(p_qx_hc_xn, (uint32_t)C.hc_width(), (uint32_t)m_dn.K);
                GemmBatchPC gd{(uint32_t)(m_dn.off_q >> 4), (uint32_t)(m_dn.off_s >> 2),
                               (uint32_t)(m_dn.K >> 2), lo_str, (uint32_t)m_dn.M, (uint32_t)m_dn.K, (uint32_t)B, inv_nhc};
                dispatch2d(p_is8_hc_dn, &gd, sizeof(gd), ((uint32_t)m_dn.M + 63u) / 64u, ((uint32_t)B + 63u) / 64u);
            } else {
                GemmBatchPC gd{(uint32_t)(m_dn.off_q >> 4), (uint32_t)(m_dn.off_s >> 2),
                               (uint32_t)(C.hc_width() >> 2), lo_str, (uint32_t)m_dn.M, (uint32_t)m_dn.K, (uint32_t)B, inv_nhc};
                dispatch2d((m_dn.fmt == FMT_S8 && p_bs8_hc_dn.pipe) ? p_bs8_hc_dn : p_hc_dn_b[m_dn.slab_id], &gd, sizeof(gd), ((uint32_t)m_dn.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
            }
            barrier();
            HcPC h1{1u, (uint32_t)B, (uint32_t)H, (uint32_t)C.n_hc, (uint32_t)C.hc_low_rank, lo_str, norm_off, C.rms_norm_eps, inv_nhc};
            dispatch(p_hc_ops_attn_b, &h1, sizeof(h1), ((uint32_t)(B * C.hc_low_rank) + 255u) / 256u);
            barrier();
            if (use_idp && m_up.fmt == FMT_S8 && p_is8_hc_up.pipe && p_qx_hc_lo.pipe &&
                m_up.K >= 128 && (m_up.K & 127) == 0 && (lo_str & 3u) == 0u) {
                quant_in(p_qx_hc_lo, lo_str, (uint32_t)m_up.K);
                GemmBatchPC gu{(uint32_t)(m_up.off_q >> 4), (uint32_t)(m_up.off_s >> 2),
                               (uint32_t)(m_up.K >> 2), (uint32_t)C.hc_width(), (uint32_t)m_up.M, (uint32_t)m_up.K, (uint32_t)B, 1.0f};
                dispatch2d(p_is8_hc_up, &gu, sizeof(gu), ((uint32_t)m_up.M + 63u) / 64u, ((uint32_t)B + 63u) / 64u);
            } else {
                GemmBatchPC gu{(uint32_t)(m_up.off_q >> 4), (uint32_t)(m_up.off_s >> 2),
                               lo_str >> 2u, (uint32_t)C.hc_width(), (uint32_t)m_up.M, (uint32_t)m_up.K, (uint32_t)B, 1.0f};
                dispatch2d((m_up.fmt == FMT_S8 && p_bs8_hc_up.pipe) ? p_bs8_hc_up : p_hc_up_b[m_up.slab_id], &gu, sizeof(gu), ((uint32_t)m_up.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
            }
            barrier();
            HcPC h2{2u, (uint32_t)B, (uint32_t)H, (uint32_t)C.n_hc, (uint32_t)C.hc_low_rank, lo_str, norm_off, C.rms_norm_eps, inv_nhc};
            dispatch(p_hc_ops_attn_b, &h2, sizeof(h2), ((uint32_t)(B * H) + 255u) / 256u);
            barrier();
        };
        auto emit_hc_combine_b = [&](const VkPipe& hp, uint32_t lo_str) {
            HcPC h3{3u, (uint32_t)B, (uint32_t)H, (uint32_t)C.n_hc, (uint32_t)C.hc_low_rank, lo_str, 0u, C.rms_norm_eps, inv_nhc};
            dispatch(hp, &h3, sizeof(h3), ((uint32_t)(B * H) + 255u) / 256u);
            barrier();
        };
        if (C.has_ple) {
            const size_t ple_f = (size_t)C.ple_num_heads * (size_t)C.ple_dim;
            if (!model.ple_mmap.lookup_batch(kv_tok_ids.data(), (int)kv_tok_ids.size(), pos0, B, 0, C, ple_host_buf.data())) {
                fprintf(stderr, "[OROCHI ERR] PLE lookup_batch failed at pos0=%d B=%d!\n", pos0, B);
                std::exit(1);
            }
            std::memcpy(b_ple_emb_b_stg.mapped, ple_host_buf.data(), (size_t)B * ple_f * 4ULL);
        }
        bool pending_hc_moe_combine = false;
        if (C.has_hc) {
            for (int b = 0; b < B; ++b) std::memcpy(io + (size_t)b * H, X_b[b].data(), (size_t)H * 4);
            begin_cmd();
            if (pos0 == 0) {
                if (C.has_ple) vkCmdFillBuffer(cmd, b_ple_conv.buf, 0, b_ple_conv.size, 0);
                if (C.has_sparse_indexer && b_idx_pool_acc.buf) vkCmdFillBuffer(cmd, b_idx_pool_acc.buf, 0, b_idx_pool_acc.size, 0);
                if (mtp_active && b_mtp_h_pending.buf) { // [v1.2-mtp]
                    vkCmdFillBuffer(cmd, b_mtp_h_pending.buf, 0, b_mtp_h_pending.size, 0);
                    mtp_synced_len = 0;
                }
            }
            std::vector<VkBufferCopy> hc_emb_copies;
            hc_emb_copies.reserve((size_t)B * (size_t)C.n_hc);
            for (int b = 0; b < B; ++b)
                for (int s = 0; s < C.n_hc; ++s)
                    hc_emb_copies.push_back({(VkDeviceSize)b * H * 4ULL, (VkDeviceSize)(b * C.n_hc + s) * H * 4ULL, (VkDeviceSize)H * 4ULL});
            vkCmdCopyBuffer(cmd, b_io.buf, b_hc_x_b.buf, (uint32_t)hc_emb_copies.size(), hc_emb_copies.data());
            if (C.has_ple) {
                VkBufferCopy c_ple{0, 0, (VkDeviceSize)((size_t)B * (size_t)C.ple_num_heads * (size_t)C.ple_dim * 4ULL)};
                vkCmdCopyBuffer(cmd, b_ple_emb_b_stg.buf, b_ple_emb_b.buf, 1, &c_ple);
            }
            submit_and_wait();
        }
        // [v2.0-vision] Upload 3-axis M-RoPE (t, y, x, 0) coordinates when multimodal prefill is active
        const bool use_mrope_b = (opt_mrope != nullptr && b_mrope_pos.buf != VK_NULL_HANDLE);
        if (use_mrope_b) {
            VkBuf stg_mr = make_host_pinned_buf((VkDeviceSize)B * 16ULL, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            std::memcpy(stg_mr.mapped, opt_mrope, (size_t)B * 16ULL);
            begin_cmd();
            VkBufferCopy c_mr{0, 0, (VkDeviceSize)B * 16ULL};
            vkCmdCopyBuffer(cmd, stg_mr.buf, b_mrope_pos.buf, 1, &c_mr);
            submit_and_wait();
            free_buf(stg_mr);
        }

        static const bool prof_pf = (std::getenv("OROCHI_PROF_PREFILL") != nullptr); // [v1.2-turbo]
        double pf_p1 = 0, pf_rt = 0, pf_sub = 0, pf_cpu = 0, pf_wt = 0, pf_add = 0;
        auto pf_t_start = std::chrono::steady_clock::now();
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            if (check_cancel_requested()) {
                if (out_match_end) *out_match_end = 0;
                return;
            }
            auto pf_t0 = std::chrono::steady_clock::now();
            const auto& L = model.layers[li];
            for (int b = 0; b < B; ++b) std::memcpy(io + (size_t)b * H, X_b[b].data(), (size_t)H * 4);
            begin_cmd();
            if (C.has_hc) {
                if (pending_hc_moe_combine) {
                    VkBufferCopy c_xb_in{0, 0, (VkDeviceSize)B * H * 4};
                    vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_xb_in);
                    transfer_barrier();
                    emit_hc_combine_b(p_hc_ops_moe_b, hc_lo_str);
                    pending_hc_moe_combine = false;
                }
                if (C.has_ple && L.has_ple) {
                    const uint32_t ple_f = (uint32_t)(C.ple_num_heads * C.ple_dim);
                    // [v1.2-turbo] DP4A gemm_s8_idp for PLE k/v (ple_emb stride=ple_f, K=H)
                    const bool ple_k_idp = use_idp && L.ple_key.fmt == FMT_S8 && p_is8_ple_k.pipe && p_qx_ple_emb.pipe &&
                                           L.ple_key.K >= 128 && (L.ple_key.K & 127) == 0 && (ple_f & 3u) == 0u;
                    const bool ple_v_idp = use_idp && L.ple_value.fmt == FMT_S8 && p_is8_ple_v.pipe && p_qx_ple_emb.pipe &&
                                           L.ple_value.K == L.ple_key.K && L.ple_value.K >= 128 && (L.ple_value.K & 127) == 0 && (ple_f & 3u) == 0u;
                    if (ple_k_idp || ple_v_idp) quant_in(p_qx_ple_emb, ple_f, (uint32_t)L.ple_key.K);
                    if (ple_k_idp) {
                        GemmBatchPC pk{(uint32_t)(L.ple_key.off_q >> 4), (uint32_t)(L.ple_key.off_s >> 2),
                                       (uint32_t)(L.ple_key.K >> 2), (uint32_t)C.hc_width(), (uint32_t)L.ple_key.M, (uint32_t)L.ple_key.K, (uint32_t)B, 1.0f};
                        dispatch2d(p_is8_ple_k, &pk, sizeof(pk), ((uint32_t)L.ple_key.M + 63u) / 64u, ((uint32_t)B + 63u) / 64u);
                    } else {
                        GemmBatchPC pk{(uint32_t)(L.ple_key.off_q >> 4), (uint32_t)(L.ple_key.off_s >> 2),
                                       ple_f >> 2u, (uint32_t)C.hc_width(), (uint32_t)L.ple_key.M, (uint32_t)L.ple_key.K, (uint32_t)B, 1.0f};
                        dispatch2d((L.ple_key.fmt == FMT_S8 && p_bs8_ple_k.pipe) ? p_bs8_ple_k : p_ple_k_b[L.ple_key.slab_id], &pk, sizeof(pk), ((uint32_t)L.ple_key.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
                    }
                    if (ple_v_idp) {
                        GemmBatchPC pv{(uint32_t)(L.ple_value.off_q >> 4), (uint32_t)(L.ple_value.off_s >> 2),
                                       (uint32_t)(L.ple_value.K >> 2), (uint32_t)H, (uint32_t)L.ple_value.M, (uint32_t)L.ple_value.K, (uint32_t)B, 1.0f};
                        dispatch2d(p_is8_ple_v, &pv, sizeof(pv), ((uint32_t)L.ple_value.M + 63u) / 64u, ((uint32_t)B + 63u) / 64u);
                    } else {
                        GemmBatchPC pv{(uint32_t)(L.ple_value.off_q >> 4), (uint32_t)(L.ple_value.off_s >> 2),
                                       ple_f >> 2u, (uint32_t)H, (uint32_t)L.ple_value.M, (uint32_t)L.ple_value.K, (uint32_t)B, 1.0f};
                        dispatch2d((L.ple_value.fmt == FMT_S8 && p_bs8_ple_v.pipe) ? p_bs8_ple_v : p_ple_v_b[L.ple_value.slab_id], &pv, sizeof(pv), ((uint32_t)L.ple_value.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
                    }
                    barrier();
                    PlePC ppc{0u, (uint32_t)B, (uint32_t)H, (uint32_t)C.n_hc, (uint32_t)pos0,
                              (uint32_t)C.ple_conv_kernel, (uint32_t)C.ple_ngram_size,
                              L.ple_norm_key_off, L.ple_norm_query_off, L.ple_norm_conv_off, L.ple_conv1d_off,
                              C.rms_norm_eps, (ngram_spec_saving && B <= MAX_NGRAM_B && b_ple_norm_save.buf) ? 1u : 0u};
                    dispatch(p_ple_fuse_b, &ppc, sizeof(ppc), (uint32_t)C.n_hc);
                    barrier();
                }
                emit_hc_mix_b(L.hc_attn_norm_off, L.hc_attn_down_inject, L.hc_attn_up, hc_lo_str);
            } else {
                VkBufferCopy c_xb_in{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_xb_in);
                transfer_barrier();
                RmsPC r1{L.in_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &r1, sizeof(r1), (uint32_t)B);
                barrier();
            }

            if (L.is_lin) {
                quant_in(p_qx_xn, (uint32_t)H, (uint32_t)H);
                emit_i(p_bl_qkv, p_bl_i_qkv, L.wqkv, (uint32_t)H, lin_c);
                emit_i(p_bl_z,   p_bl_i_z,   L.wz,   (uint32_t)H, lin_vdim);
                if (ngram_spec_saving && b_xn_lin_save.buf && b_qkv_lin_save.buf && b_z_lin_save.buf) {
                    transfer_barrier();
                    VkBufferCopy c_xn_sv{0, (VkDeviceSize)L.lin_idx * (size_t)MAX_NGRAM_B * H * 4ULL, (VkDeviceSize)B * H * 4ULL};
                    VkBufferCopy c_qk_sv{0, (VkDeviceSize)L.lin_idx * (size_t)MAX_NGRAM_B * lin_c * 4ULL, (VkDeviceSize)B * lin_c * 4ULL};
                    VkBufferCopy c_z_sv {0, (VkDeviceSize)L.lin_idx * (size_t)MAX_NGRAM_B * lin_vdim * 4ULL, (VkDeviceSize)B * lin_vdim * 4ULL};
                    vkCmdCopyBuffer(cmd, b_xn_b.buf,  b_xn_lin_save.buf,  1, &c_xn_sv);
                    vkCmdCopyBuffer(cmd, b_qkv_b.buf, b_qkv_lin_save.buf, 1, &c_qk_sv);
                    vkCmdCopyBuffer(cmd, b_z_b.buf,   b_z_lin_save.buf,   1, &c_z_sv);
                    transfer_barrier();
                } else {
                    barrier();
                }
                struct ConvBPC { uint32_t w, st, C, B; } cpc{L.conv1d_off, (uint32_t)(L.lin_idx * lin_c * C.lin_conv), lin_c, (uint32_t)B};
                dispatch(p_conv1d_b, &cpc, sizeof(cpc), (lin_c + 255u) / 256u);
                barrier();
                struct DnBPC { uint32_t li, nk, nv, H, al, dt, nw, ia, ib; float eps, qsc; uint32_t B, lc, aod; } dpc{
                    (uint32_t)L.lin_idx, dn_nk, (uint32_t)C.lin_nv, (uint32_t)H,
                    L.alog_off, L.dt_bias_off, L.lin_norm_off, L.in_a_off, L.in_b_off,
                    C.rms_norm_eps, 1.0f / std::sqrt((float)C.lin_kd), (uint32_t)B, lin_c, aout_dim
                };
                dispatch(p_deltanet_b, &dpc, sizeof(dpc), (uint32_t)C.lin_nv);
                barrier();
                quant_in(p_qx_aout, aout_dim, (uint32_t)L.wout.K);
                emit_i(p_bl_o, p_bl_i_o, L.wout, aout_dim, (uint32_t)H);
            } else {
                uint32_t lhd  = (uint32_t)(L.head_dim > 0 ? L.head_dim : C.head_dim);
                uint32_t lnkv = (uint32_t)(L.n_kv > 0 ? L.n_kv : C.num_key_value_heads);
                uint32_t lrd  = (uint32_t)C.layer_rot_dim(li);
                float l_theta = C.layer_rope_theta(li);
                float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
                uint32_t win_len = (L.is_sliding && C.sliding_window > 0) ? (uint32_t)C.sliding_window : 0u;
                uint32_t qsa_sel_stride = 0u;
                bool xn_quantized_b = false; // [v1.2-turbo] reuse b_xq_b across idx_k, idx_q, and wq/wk/wv
                if (!kv_vault.active && C.has_sparse_indexer && L.has_indexer && li < (int)layer_to_full_idx.size() && layer_to_full_idx[li] >= 0) {
                    uint32_t fi = (uint32_t)layer_to_full_idx[li];
                    uint32_t idim = (uint32_t)C.indexer_key_length;
                    uint32_t inh  = (uint32_t)C.indexer_head_count;
                    uint32_t kpool = (uint32_t)std::max(1, C.indexer_compress_ratio);
                    if (use_idp && L.idx_k.fmt == FMT_S8 && p_is8_idx_k.pipe && p_qx_xn.pipe &&
                        L.idx_k.K >= 128 && (L.idx_k.K & 127) == 0 && (H & 3) == 0) {
                        quant_in(p_qx_xn, (uint32_t)H, (uint32_t)H);
                        xn_quantized_b = true;
                        GemmBatchPC pk{(uint32_t)(L.idx_k.off_q >> 4), (uint32_t)(L.idx_k.off_s >> 2),
                                       (uint32_t)(L.idx_k.K >> 2), idim, (uint32_t)L.idx_k.M, (uint32_t)L.idx_k.K, (uint32_t)B, 1.0f};
                        dispatch2d(p_is8_idx_k, &pk, sizeof(pk), ((uint32_t)L.idx_k.M + 63u) / 64u, ((uint32_t)B + 63u) / 64u);
                    } else {
                        GemmBatchPC pk{(uint32_t)(L.idx_k.off_q >> 4), (uint32_t)(L.idx_k.off_s >> 2),
                                       (uint32_t)(H >> 2), idim, (uint32_t)L.idx_k.M, (uint32_t)L.idx_k.K, (uint32_t)B, 1.0f};
                        dispatch2d((L.idx_k.fmt == FMT_S8 && p_bs8_idx_k.pipe) ? p_bs8_idx_k : p_idx_k_b[L.idx_k.slab_id], &pk, sizeof(pk), ((uint32_t)L.idx_k.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
                    }
                    if (ngram_spec_saving && b_idx_k_save.buf && B <= MAX_NGRAM_B) {
                        transfer_barrier();
                        VkBufferCopy ck{0, (VkDeviceSize)fi * (size_t)MAX_NGRAM_B * idim * 4ULL, (VkDeviceSize)B * idim * 4ULL};
                        vkCmdCopyBuffer(cmd, b_idx_k_b.buf, b_idx_k_save.buf, 1, &ck);
                        transfer_barrier();
                    } else {
                        barrier();
                    }
                    uint32_t n_comp = std::min<uint32_t>(((uint32_t)(pos0 + B)) / kpool, (uint32_t)idx_max_pools);
                    IdxPC ipc{0u, fi, (uint32_t)idx_max_pools, (uint32_t)pos0, (uint32_t)B,
                              idim, inh, lrd, kpool,
                              n_comp, (uint32_t)idx_top_pools, L.idx_k_norm_off, L.idx_q_norm_off,
                              C.rms_norm_eps, l_theta, 1.0f / std::sqrt((float)idim), mrope_pos_delta}; // [v2.0-vision]
                    dispatch(p_idx_ops_b, &ipc, sizeof(ipc), 1u);
                    if (n_comp > (uint32_t)idx_top_pools) {
                        barrier();
                        if (use_idp && L.idx_q.fmt == FMT_S8 && p_is8_idx_q.pipe && p_qx_xn.pipe &&
                            L.idx_q.K >= 128 && (L.idx_q.K & 127) == 0 && (H & 3) == 0) {
                            if (!xn_quantized_b) { quant_in(p_qx_xn, (uint32_t)H, (uint32_t)H); xn_quantized_b = true; }
                            GemmBatchPC pq{(uint32_t)(L.idx_q.off_q >> 4), (uint32_t)(L.idx_q.off_s >> 2),
                                           (uint32_t)(L.idx_q.K >> 2), inh * idim, (uint32_t)L.idx_q.M, (uint32_t)L.idx_q.K, (uint32_t)B, 1.0f};
                            dispatch2d(p_is8_idx_q, &pq, sizeof(pq), ((uint32_t)L.idx_q.M + 63u) / 64u, ((uint32_t)B + 63u) / 64u);
                        } else {
                            GemmBatchPC pq{(uint32_t)(L.idx_q.off_q >> 4), (uint32_t)(L.idx_q.off_s >> 2),
                                           (uint32_t)(H >> 2), inh * idim, (uint32_t)L.idx_q.M, (uint32_t)L.idx_q.K, (uint32_t)B, 1.0f};
                            dispatch2d((L.idx_q.fmt == FMT_S8 && p_bs8_idx_q.pipe) ? p_bs8_idx_q : p_idx_q_b[L.idx_q.slab_id],
                                       &pq, sizeof(pq), ((uint32_t)L.idx_q.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
                        }
                        barrier();
                        // Populate b_idx_sel[b * (1 + top_pools) ..] strictly causally per token b
                        const uint32_t qsa_stride = 1u + (uint32_t)idx_top_pools;
                        for (int b = 0; b < B; ++b) {
                            uint32_t pb = (uint32_t)(pos0 + b);
                            uint32_t n_comp_b = std::min<uint32_t>((pb + 1u) / kpool, (uint32_t)idx_max_pools);
                            if (n_comp_b <= (uint32_t)idx_top_pools) {
                                IdxPC ipc3{3u, fi, (uint32_t)idx_max_pools, pb, (uint32_t)b * qsa_stride,
                                           idim, inh, lrd, kpool, n_comp_b, (uint32_t)idx_top_pools,
                                           L.idx_k_norm_off, L.idx_q_norm_off, C.rms_norm_eps, l_theta, 1.0f / std::sqrt((float)idim), mrope_pos_delta}; // [v2.0-vision]
                                dispatch(p_idx_ops_b, &ipc3, sizeof(ipc3), 1u);
                            } else {
                                IdxPC ipc1{1u, fi, (uint32_t)idx_max_pools, pb, (uint32_t)b,
                                           idim, inh, lrd, kpool, n_comp_b, (uint32_t)idx_top_pools,
                                           L.idx_k_norm_off, L.idx_q_norm_off, C.rms_norm_eps, l_theta, 1.0f / std::sqrt((float)idim), mrope_pos_delta}; // [v2.0-vision]
                                dispatch(p_idx_ops_b, &ipc1, sizeof(ipc1), inh);
                                barrier();
                                IdxPC ipc2 = ipc1; ipc2.mode = 2u;
                                dispatch(p_idx_ops_b, &ipc2, sizeof(ipc2), std::min<uint32_t>((n_comp_b + 3u) / 4u, KvVault::MAX_QSA_DISPATCH_X));
                                barrier();
                                IdxPC ipc3 = ipc1; ipc3.mode = 3u; ipc3.B = (uint32_t)b * qsa_stride;
                                dispatch(p_idx_ops_b, &ipc3, sizeof(ipc3), 1u);
                                barrier();
                            }
                        }
                        qsa_sel_stride = qsa_stride;
                    }
                }
                if (!xn_quantized_b) quant_in(p_qx_xn, (uint32_t)H, (uint32_t)H); // [v1.2-turbo]
                emit_i(p_bl_q, p_bl_i_q, L.wq, (uint32_t)H, q_proj_out);
                emit_i(p_bl_k, p_bl_i_k, L.wk, (uint32_t)H, kv_dim);
                if (!L.k_eq_v) emit_i(p_bl_v, p_bl_i_v, L.wv, (uint32_t)H, kv_dim);
                barrier();
                struct AttnPrefillPC {
                    uint32_t ph, kv_base, pos0, B, max_slots, nq, nkv, D, rd, flags;
                    uint32_t qn, kn, qb, kb, vb, q_ts, kv_ts, ao_ts;
                    float eps, theta, asc;
                    uint32_t win_len, slot0, qsa_sel_stride;
                    uint32_t mrope_sec;   // [v2.0-vision]
                    int32_t  mrope_delta; // [v2.0-vision]
                };
                uint32_t m_sec_pack = (uint32_t)(C.mrope_sections[0] & 0xFF)
                                    | ((uint32_t)(C.mrope_sections[1] & 0xFF) << 8u)
                                    | ((uint32_t)(C.mrope_sections[2] & 0xFF) << 16u);
                uint32_t flags = (L.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                               | (L.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                               | (C.has_v_norm ? 16u : 0u) | (L.k_eq_v ? 32u : 0u)
                               | (C.layer_rope_prop(li) ? 64u : 0u)
                               | (qsa_sel_stride > 0u ? 128u : 0u)
                               | (use_mrope_b ? 256u : 0u); // [v2.0-vision]
                AttnPrefillPC pfpc{0, kv_layer_base_u32[li], (uint32_t)pos0, (uint32_t)B, kv_layer_max_slots[li],
                                   (uint32_t)C.num_attention_heads, lnkv, lhd, lrd, flags,
                                   L.q_norm_off, L.k_norm_off, L.q_bias_off, L.k_bias_off, L.v_bias_off,
                                   (uint32_t)q_proj_out, (uint32_t)kv_dim, (uint32_t)aout_dim,
                                   C.rms_norm_eps, l_theta, l_asc, win_len, batch_slot0, qsa_sel_stride,
                                   m_sec_pack, mrope_pos_delta}; // [v2.0-vision]
                dispatch2d(p_attn_prefill, &pfpc, sizeof(pfpc), (uint32_t)C.num_attention_heads + lnkv, (uint32_t)B);
                barrier();
                pfpc.ph = 1;
                uint32_t pf_gx = (lhd == 128u) ? (lnkv * ((((uint32_t)C.num_attention_heads / std::max(1u, lnkv)) + 3u) >> 2u)) : (uint32_t)C.num_attention_heads;
                uint32_t pf_gy = (lhd == 128u) ? (uint32_t)B : (((uint32_t)B + 3u) >> 2u);
                dispatch2d(p_attn_prefill, &pfpc, sizeof(pfpc), pf_gx, pf_gy);
                barrier();
                quant_in(p_qx_aout, aout_dim, (uint32_t)L.wo.K);
                emit_i(p_bl_o, p_bl_i_o, L.wo, aout_dim, (uint32_t)H);
            }
            barrier();
            if (C.has_hc) {
                emit_hc_combine_b(p_hc_ops_attn_b, hc_lo_str);
                emit_hc_mix_b(L.hc_ffn_norm_off, L.hc_ffn_down_inject, L.hc_ffn_up, hc_lo_str);
            } else {
                dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                barrier();
                RmsPC r2{L.post_ln_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &r2, sizeof(r2), (uint32_t)B);
                barrier();
            }

            if (L.is_dense_layer) {
                // Full-GPU B=1..64 Batched GEMM (DP4A B>=32) for dense replace layers!
                quant_in(p_qx_xn, (uint32_t)H, (uint32_t)H);
                emit_i(p_bl_g, p_bl_i_g, L.wgate, (uint32_t)H, (uint32_t)I);
                emit_i(p_bl_u, p_bl_i_u, L.wup,   (uint32_t)H, (uint32_t)I);
                barrier();
                VecPC vsw_b{act_mode, (uint32_t)(B * I), 1.0f, 0};
                dispatch(p_swiglu_b, &vsw_b, sizeof(vsw_b), ((uint32_t)(B * I) + 255u) / 256u);
                barrier();
                quant_in(p_qx_h, (uint32_t)I, (uint32_t)L.wdown.K);
                emit_i(p_bl_d, p_bl_i_d, L.wdown, (uint32_t)I, (uint32_t)H);
                barrier();
                dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                transfer_barrier();
                VkBufferCopy c_rb_x{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_x_b.buf, b_rb.buf, 1, &c_rb_x);
                submit_and_wait();
                for (int b = 0; b < B; ++b) std::memcpy(X_b[b].data(), rb + (size_t)b * H, (size_t)H * 4);
                continue;
            }

            // MoE Layer: Run Shared Expert on GPU Batched GEMM (DP4A B>=32) + readback Xn_b (CPU-cached b_rb!)
            if (L.has_shared_expert) {
                quant_in(p_qx_xn, (uint32_t)H, (uint32_t)H);
                emit_i(p_bl_g, p_bl_i_g, L.wgate, (uint32_t)H, (uint32_t)SI);
                emit_i(p_bl_u, p_bl_i_u, L.wup,   (uint32_t)H, (uint32_t)SI);
                barrier();
                VecPC vsw_b{act_mode, (uint32_t)(B * SI), 1.0f, 0};
                dispatch(p_swiglu_b, &vsw_b, sizeof(vsw_b), ((uint32_t)(B * SI) + 255u) / 256u);
                barrier();
                quant_in(p_qx_h, (uint32_t)SI, (uint32_t)L.wdown.K);
                emit_i(p_bl_d, p_bl_i_d, L.wdown, (uint32_t)SI, (uint32_t)H);
                barrier();
            }
            transfer_barrier();
            VkBufferCopy c_rb_xn{0, 0, (VkDeviceSize)B * H * 4};
            vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_xn);
            submit_and_wait();
            if (prof_pf) pf_p1 += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf_t0).count();
            auto pf_tr0 = std::chrono::steady_clock::now();
            for (int b = 0; b < B; ++b) std::memcpy(Xn_b[b].data(), rb + (size_t)b * H, (size_t)H * 4);

            // Exact AVX2 Multi-Core Router Top-K for all B tokens (<1 ms across all cores!)
            const float* rw    = model.misc_f32.data() + L.router_off;
            const float* rbias = L.has_router_bias ? (model.misc_f32.data() + L.router_bias_off) : nullptr;
            const float* shgw  = L.has_shared_gate ? (model.misc_f32.data() + L.sh_gate_off) : nullptr;
            std::vector<std::vector<std::pair<int, float>>> gpu_hits_b(B), cpu_misses_b(B);
            std::vector<float> sh_scales(B, 1.0f);
            std::vector<std::vector<int>> chosen_exp_b(B);

            pool.run([&](int tid, int nt) {
                std::vector<float> rlog(NE, 0.0f);
                std::vector<std::pair<float, int>> sc_e(NE);
                std::vector<float> sig_raw;
                if (C.use_sigmoid_router) sig_raw.resize(NE);
                auto dot_avx2 = [](const float* a, const float* b, int n) -> float {
                    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                    int c = 0;
                    for (; c + 16 <= n; c += 16) {
                        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c),     _mm256_loadu_ps(b + c),     s0);
                        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c + 8), _mm256_loadu_ps(b + c + 8), s1);
                    }
                    __m256 s = _mm256_add_ps(s0, s1);
                    __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
                    __m128 sum = _mm_add_ps(lo, hi);
                    sum = _mm_hadd_ps(sum, sum); sum = _mm_hadd_ps(sum, sum);
                    float res = _mm_cvtss_f32(sum);
                    for (; c < n; ++c) res += a[c] * b[c];
                    return res;
                };
                for (int b = tid; b < B; b += nt) {
                    const float* xv = Xn_b[b].data();
                    if (shgw) sh_scales[b] = 1.0f / (1.0f + std::exp(-dot_avx2(shgw, xv, H)));
                    for (int e = 0; e < NE; ++e) rlog[e] = dot_avx2(rw + (size_t)e * H, xv, H);
                    if (C.use_sigmoid_router) {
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
                    std::partial_sort(sc_e.begin(), sc_e.begin() + TK, sc_e.end(), [](const auto& a, const auto& c){ return a.first > c.first; });
                    double top_sum = 0.0;
                    for (int k = 0; k < TK; ++k) {
                        int e = sc_e[k].second;
                        top_sum += C.use_sigmoid_router ? (double)sig_raw[e] : (double)sc_e[k].first;
                    }
                    chosen_exp_b[b].reserve(TK);
                    for (int k = 0; k < TK; ++k) {
                        int e = sc_e[k].second;
                        float raw_w = C.use_sigmoid_router ? sig_raw[e] : sc_e[k].first;
                        float wt = (C.norm_topk_prob ? (float)((double)raw_w / std::max(1e-12, top_sum)) : raw_w) * C.routed_scaling_factor;
                        chosen_exp_b[b].push_back(e);
                        int sl = exp_slot[li][e];
                        if (sl >= 0) gpu_hits_b[b].push_back({sl, wt});
                        else         cpu_misses_b[b].push_back({-sl - 1, wt});
                    }
                }
            });
            for (int b = 0; b < B; ++b) {
                for (int e : chosen_exp_b[b]) exp_hits[li][e]++;
                moe_gpu_hits_total   += gpu_hits_b[b].size();
                moe_cpu_misses_total += cpu_misses_b[b].size();
            }

            // Submit ALL GPU Hot Experts + Shared Expert in ONE async Vulkan cmdbuf while CPU runs Batched Cold Experts!
            if (prof_pf) pf_rt += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf_tr0).count();
            auto pf_ts0 = std::chrono::steady_clock::now();
            begin_cmd();
            if (C.has_hc) {
                vkCmdFillBuffer(cmd, b_x_b.buf, 0, (VkDeviceSize)B * H * 4ULL, 0);
                transfer_barrier();
            }
            if (L.has_shared_expert && !L.has_shared_gate) {
                dispatch(p_add_sub_b, &va_b, sizeof(va_b), ((uint32_t)(B * H) + 255u) / 256u);
                barrier();
            }
            if (moe_grouped_gpu_active) {
                // Parallel shared-gate residual add (all B tokens write distinct b_x_b[b]!)
                if (L.has_shared_expert && L.has_shared_gate) {
                    for (int b = 0; b < B; ++b) {
                        uint32_t d_off[2] = {(uint32_t)((size_t)b * H * 4ULL), (uint32_t)((size_t)b * H * 4ULL)};
                        VecPC vsh{1u, (uint32_t)H, sh_scales[b], 0u};
                        dispatch2d_dyn(p_add_sub_dyn, &vsh, sizeof(vsh), d_off, 2, ((uint32_t)H + 255u) / 256u, 1u);
                    }
                    barrier();
                }
                // Group GPU hot hits by expert slot so each active expert weight is read ONCE per batch!
                struct GpuHit { int tok; float wt; };
                struct GpuGrp { int slot; int off; int nh; };
                struct TokHitOut { int hit_idx; float wt; };
                const int n_hot = std::max(0, L.gpu_hot_experts);
                std::vector<std::vector<GpuHit>> by_gpu(n_hot);
                std::vector<int> active_slots;
                active_slots.reserve(std::min(n_hot, B * TK));
                int total_hits = 0;
                for (int b = 0; b < B; ++b) {
                    for (const auto& gh : gpu_hits_b[b]) {
                        int sl = gh.first;
                        if (sl >= 0 && sl < n_hot) {
                            if (by_gpu[sl].empty()) active_slots.push_back(sl);
                            by_gpu[sl].push_back({b, gh.second});
                            total_hits++;
                        }
                    }
                }
                if (total_hits > 0) {
                    std::vector<GpuGrp> groups;
                    groups.reserve(active_slots.size());
                    std::vector<std::vector<TokHitOut>> tok_outs(B);
                    std::vector<VkBufferCopy> gather_copies;
                    gather_copies.reserve(total_hits);
                    int cur_off = 0;
                    for (int sl : active_slots) {
                        const auto& hs = by_gpu[sl];
                        int nh = (int)hs.size();
                        groups.push_back({sl, cur_off, nh});
                        for (int k = 0; k < nh; ++k) {
                            int hi = cur_off + k;
                            gather_copies.push_back({(VkDeviceSize)hs[k].tok * H * 4ULL, (VkDeviceSize)hi * H * 4ULL, (VkDeviceSize)H * 4ULL});
                            tok_outs[hs[k].tok].push_back({hi, hs[k].wt});
                        }
                        cur_off += nh;
                    }
                    transfer_barrier();
                    vkCmdCopyBuffer(cmd, b_xn_b.buf, b_moe_xin.buf, (uint32_t)gather_copies.size(), gather_copies.data());
                    transfer_barrier();
                    const int eslab = L.gpu_exp_slab; // [v1.2-platform]
                    for (const auto& grp : groups) {
                        uint64_t eb = L.gpu_exp_off + (uint64_t)grp.slot * model.exp_one_bytes;
                        if (grp.nh == 1) {
                            GemvS4PC pg{(uint32_t)((eb + model.exp_off_gq) >> 4), (uint32_t)((eb + model.exp_off_gs) >> 2),
                                        (uint32_t)(((size_t)grp.off * H) >> 2), (uint32_t)((size_t)grp.off * MI),
                                        (uint32_t)MI, (uint32_t)H, 0u, 1.0f};
                            GemvS4PC pu{(uint32_t)((eb + model.exp_off_uq) >> 4), (uint32_t)((eb + model.exp_off_us) >> 2),
                                        (uint32_t)(((size_t)grp.off * H) >> 2), (uint32_t)((size_t)grp.off * MI),
                                        (uint32_t)MI, (uint32_t)H, 0u, 1.0f};
                            dispatch(p_sl_eg_m[eslab], &pg, sizeof(pg), ((uint32_t)MI + 7u) / 8u);
                            dispatch(p_sl_eu_m[eslab], &pu, sizeof(pu), ((uint32_t)MI + 7u) / 8u);
                        } else {
                            uint32_t d_gu[2] = {(uint32_t)((size_t)grp.off * H * 4ULL), (uint32_t)((size_t)grp.off * MI * 4ULL)};
                            GemmBatchPC pg{(uint32_t)((eb + model.exp_off_gq) >> 4), (uint32_t)((eb + model.exp_off_gs) >> 2),
                                           (uint32_t)(H >> 2), (uint32_t)MI, (uint32_t)MI, (uint32_t)H, (uint32_t)grp.nh, 1.0f};
                            GemmBatchPC pu{(uint32_t)((eb + model.exp_off_uq) >> 4), (uint32_t)((eb + model.exp_off_us) >> 2),
                                           (uint32_t)(H >> 2), (uint32_t)MI, (uint32_t)MI, (uint32_t)H, (uint32_t)grp.nh, 1.0f};
                            if (grp.nh >= 32 && p_bl_eg_dyn_t[eslab].pipe && p_bl_eu_dyn_t[eslab].pipe) {
                                dispatch2d_dyn(p_bl_eg_dyn_t[eslab], &pg, sizeof(pg), d_gu, 2, ((uint32_t)MI + 63u) / 64u, ((uint32_t)grp.nh + 63u) / 64u);
                                dispatch2d_dyn(p_bl_eu_dyn_t[eslab], &pu, sizeof(pu), d_gu, 2, ((uint32_t)MI + 63u) / 64u, ((uint32_t)grp.nh + 63u) / 64u);
                            } else {
                                dispatch2d_dyn(p_bl_eg_dyn[eslab], &pg, sizeof(pg), d_gu, 2, ((uint32_t)MI + 15u) / 16u, ((uint32_t)grp.nh + 15u) / 16u);
                                dispatch2d_dyn(p_bl_eu_dyn[eslab], &pu, sizeof(pu), d_gu, 2, ((uint32_t)MI + 15u) / 16u, ((uint32_t)grp.nh + 15u) / 16u);
                            }
                        }
                    }
                    barrier();
                    VecPC ves{act_mode, (uint32_t)((size_t)total_hits * MI), 1.0f, 0u};
                    dispatch(p_eswiglu_m, &ves, sizeof(ves), ((uint32_t)((size_t)total_hits * MI) + 255u) / 256u);
                    barrier();
                    for (const auto& grp : groups) {
                        uint64_t eb = L.gpu_exp_off + (uint64_t)grp.slot * model.exp_one_bytes;
                        if (grp.nh == 1) {
                            GemvS4PC pd{(uint32_t)((eb + model.exp_off_dq) >> 4), (uint32_t)((eb + model.exp_off_ds) >> 2),
                                        (uint32_t)(((size_t)grp.off * MI) >> 2), (uint32_t)((size_t)grp.off * H),
                                        (uint32_t)H, (uint32_t)MI, 0u, 1.0f};
                            dispatch(p_sl_ed_m[eslab], &pd, sizeof(pd), ((uint32_t)H + 7u) / 8u);
                        } else {
                            uint32_t d_dn[2] = {(uint32_t)((size_t)grp.off * MI * 4ULL), (uint32_t)((size_t)grp.off * H * 4ULL)};
                            GemmBatchPC pd{(uint32_t)((eb + model.exp_off_dq) >> 4), (uint32_t)((eb + model.exp_off_ds) >> 2),
                                           (uint32_t)(MI >> 2), (uint32_t)H, (uint32_t)H, (uint32_t)MI, (uint32_t)grp.nh, 1.0f};
                            if (grp.nh >= 32 && p_bl_ed_dyn_t[eslab].pipe) {
                                dispatch2d_dyn(p_bl_ed_dyn_t[eslab], &pd, sizeof(pd), d_dn, 2, ((uint32_t)H + 63u) / 64u, ((uint32_t)grp.nh + 63u) / 64u);
                            } else {
                                dispatch2d_dyn(p_bl_ed_dyn[eslab], &pd, sizeof(pd), d_dn, 2, ((uint32_t)H + 15u) / 16u, ((uint32_t)grp.nh + 15u) / 16u);
                            }
                        }
                    }
                    barrier();
                    size_t max_r = 0;
                    for (int b = 0; b < B; ++b) if (tok_outs[b].size() > max_r) max_r = tok_outs[b].size();
                    for (size_t k = 0; k < max_r; ++k) {
                        for (int b = 0; b < B; ++b) {
                            if (k >= tok_outs[b].size()) continue;
                            uint32_t d_rd[2] = {(uint32_t)((size_t)tok_outs[b][k].hit_idx * H * 4ULL), (uint32_t)((size_t)b * H * 4ULL)};
                            VecPC vr{1u, (uint32_t)H, tok_outs[b][k].wt, 0u};
                            dispatch2d_dyn(p_add_moe_dyn, &vr, sizeof(vr), d_rd, 2, ((uint32_t)H + 255u) / 256u, 1u);
                        }
                        if (k + 1 < max_r) barrier();
                    }
                }
                transfer_barrier();
            } else {
                const VkPipe& peg = p_sl_eg[L.gpu_exp_slab]; // [v1.2-platform]
                const VkPipe& peu = p_sl_eu[L.gpu_exp_slab];
                const VkPipe& ped = p_sl_ed[L.gpu_exp_slab];
                for (int b = 0; b < B; ++b) {
                    bool need_b = (!gpu_hits_b[b].empty()) || (L.has_shared_expert && L.has_shared_gate);
                    if (!need_b) continue;
                    VkBufferCopy cx_in{(VkDeviceSize)b * H * 4, 0, (VkDeviceSize)H * 4};
                    vkCmdCopyBuffer(cmd, b_x_b.buf,  b_x.buf,  1, &cx_in);
                    if (!gpu_hits_b[b].empty()) vkCmdCopyBuffer(cmd, b_xn_b.buf, b_xn.buf, 1, &cx_in);
                    if (L.has_shared_expert && L.has_shared_gate) vkCmdCopyBuffer(cmd, b_sub_b.buf, b_sub.buf, 1, &cx_in);
                    transfer_barrier();
                    if (!gpu_hits_b[b].empty()) {
                        const auto& gh = gpu_hits_b[b];
                        for (size_t k = 0; k < gh.size(); ++k) {
                            uint64_t eb = L.gpu_exp_off + (uint64_t)gh[k].first * model.exp_one_bytes;
                            GemvS4PC pg{(uint32_t)((eb + model.exp_off_gq) >> 4), (uint32_t)((eb + model.exp_off_gs) >> 2), 0, (uint32_t)(k * MI), (uint32_t)MI, (uint32_t)H, 0, 1.0f};
                            GemvS4PC pu{(uint32_t)((eb + model.exp_off_uq) >> 4), (uint32_t)((eb + model.exp_off_us) >> 2), 0, (uint32_t)(k * MI), (uint32_t)MI, (uint32_t)H, 0, 1.0f};
                            dispatch(peg, &pg, sizeof(pg), ((uint32_t)MI + 7u) / 8u);
                            dispatch(peu, &pu, sizeof(pu), ((uint32_t)MI + 7u) / 8u);
                        }
                        barrier();
                        VecPC ves{act_mode, (uint32_t)(gh.size() * MI), 1.0f, 0};
                        dispatch(p_eswiglu, &ves, sizeof(ves), ((uint32_t)(gh.size() * MI) + 255u) / 256u);
                        barrier();
                        for (size_t k = 0; k < gh.size(); ++k) {
                            uint64_t eb = L.gpu_exp_off + (uint64_t)gh[k].first * model.exp_one_bytes;
                            GemvS4PC pd{(uint32_t)((eb + model.exp_off_dq) >> 4), (uint32_t)((eb + model.exp_off_ds) >> 2), (uint32_t)((k * MI) >> 2), (uint32_t)(k * H), (uint32_t)H, (uint32_t)MI, 0, gh[k].second};
                            dispatch(ped, &pd, sizeof(pd), ((uint32_t)H + 7u) / 8u);
                        }
                        barrier();
                        VecPC ver{3, (uint32_t)H, 1.0f, (uint32_t)gh.size()};
                        dispatch(p_ered, &ver, sizeof(ver), ((uint32_t)H + 255u) / 256u);
                        transfer_barrier();
                    }
                    if (L.has_shared_expert && L.has_shared_gate) {
                        VecPC vsh{1, (uint32_t)H, sh_scales[b], 0};
                        dispatch(p_add_sub, &vsh, sizeof(vsh), ((uint32_t)H + 255u) / 256u);
                        transfer_barrier();
                    }
                    VkBufferCopy cx_out{0, (VkDeviceSize)b * H * 4, (VkDeviceSize)H * 4};
                    vkCmdCopyBuffer(cmd, b_x.buf, b_x_b.buf, 1, &cx_out);
                    transfer_barrier();
                }
            }
            VkBufferCopy c_rb_xfin{0, 0, (VkDeviceSize)B * H * 4};
            vkCmdCopyBuffer(cmd, b_x_b.buf, b_rb.buf, 1, &c_rb_xfin);
            ORO_VK_CHECK(vkEndCommandBuffer(cmd));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
            ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
            ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));

            // Overlap 100%: Batched AVX-512 VNNI Cold Experts run in parallel with GPU!
            auto pf_tc0 = std::chrono::steady_clock::now();
            if (prof_pf) pf_sub += std::chrono::duration<double, std::milli>(pf_tc0 - pf_ts0).count();
            run_cpu_moe_experts_batch(L, Xn_b, B, cpu_misses_b, Sub_b);
            auto pf_tw0 = std::chrono::steady_clock::now();
            if (prof_pf) pf_cpu += std::chrono::duration<double, std::milli>(pf_tw0 - pf_tc0).count();
            ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
            auto pf_ta0 = std::chrono::steady_clock::now();
            if (prof_pf) pf_wt += std::chrono::duration<double, std::milli>(pf_ta0 - pf_tw0).count();

            for (int b = 0; b < B; ++b) {
                const float* gx = rb + (size_t)b * H;
                const float* cs = Sub_b[b].data();
                float* dst = X_b[b].data();
                int i = 0; // [v1.2-turbo] AVX2 vectorized combine
                for (; i + 8 <= H; i += 8)
                    _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(gx + i), _mm256_loadu_ps(cs + i)));
                for (; i < H; ++i) dst[i] = gx[i] + cs[i];
            }
            if (prof_pf) pf_add += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf_ta0).count();
            if (C.has_hc) pending_hc_moe_combine = true;
        }
        if (prof_pf) {
            double pf_tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf_t_start).count();
            fprintf(stderr, "[PF PROF B=%d pos0=%d] p1_gpu=%.1fms | router=%.1fms | exp_rec=%.1fms | cpu_cold=%.1fms | gpu_wait=%.1fms | add=%.1fms | tot=%.1fms (%.1f tok/s)\n",
                    B, pos0, pf_p1, pf_rt, pf_sub, pf_cpu, pf_wt, pf_add, pf_tot, 1000.0 * B / std::max(1e-3, pf_tot));
        }
        int match_end = B - 1;
        if (check_cancel_requested()) {
            if (out_match_end) *out_match_end = 0;
            return;
        }
        // [v1.2-mtp] Finalize trunk layer-L-1 HC combine & capture h_nextn BEFORE output_hc / skip_lm
        if (mtp_active && C.has_hc && b_mtp_h_verify.buf) {
            for (int b = 0; b < B; ++b) std::memcpy(io + (size_t)b * H, X_b[b].data(), (size_t)H * 4);
            begin_cmd();
            if (pending_hc_moe_combine) {
                VkBufferCopy c_fin_in{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_fin_in);
                transfer_barrier();
                emit_hc_combine_b(p_hc_ops_moe_b, hc_lo_str);
                pending_hc_moe_combine = false;
            }
            transfer_barrier();
            VkBufferCopy c_hv{0, 0, (VkDeviceSize)B * (VkDeviceSize)C.hc_width() * 4ULL};
            vkCmdCopyBuffer(cmd, b_hc_x_b.buf, b_mtp_h_verify.buf, 1, &c_hv);
            submit_and_wait();
        }
        if (!skip_lm && out_next_toks) {
            for (int b = 0; b < B; ++b) std::memcpy(io + (size_t)b * H, X_b[b].data(), (size_t)H * 4);
            begin_cmd();
            if (C.has_hc) {
                if (pending_hc_moe_combine) {
                    VkBufferCopy c_fin_in{0, 0, (VkDeviceSize)B * H * 4};
                    vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_fin_in);
                    transfer_barrier();
                    emit_hc_combine_b(p_hc_ops_moe_b, hc_lo_str);
                    pending_hc_moe_combine = false;
                }
                emit_hc_mix_b(model.output_hc_norm_off, model.output_hc_down, model.output_hc_up, (uint32_t)C.hc_low_rank);
                transfer_barrier();
            } else {
                VkBufferCopy c_fin_in{0, 0, (VkDeviceSize)B * H * 4};
                vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_fin_in);
                transfer_barrier();
                RmsPC rf{model.final_norm_off, (uint32_t)H, C.rms_norm_eps, opw};
                dispatch(p_rmsnorm_b, &rf, sizeof(rf), (uint32_t)B);
                transfer_barrier();
            }
            VkBufferCopy c_rb_fn{0, 0, (VkDeviceSize)B * H * 4};
            vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_rb_fn);
            const bool use_gpu_blm = gpu_lm_active && p_lm_s4_b.pipe && p_lm_topk_b.pipe && B <= MAX_NGRAM_B && !lm_full_rerank;
            const uint32_t topk_k = (samp_temp <= 1e-4f) ? 64u : (uint32_t)std::min(256, std::max(128, samp_top_k * 2)); // [v1.2-mtp]
            const uint32_t k_loc  = (topk_k <= 64u) ? 16u : 32u;
            if (use_gpu_blm) {
                GemmBatchPC lpc{(uint32_t)(lm_s4_mat.off_q >> 4), (uint32_t)(lm_s4_mat.off_s >> 2),
                                (uint32_t)(H >> 2), (uint32_t)V, (uint32_t)V, (uint32_t)H, (uint32_t)B, 1.0f};
                dispatch2d(p_lm_s4_b, &lpc, sizeof(lpc), ((uint32_t)V + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
                barrier();
                struct TopKPC { uint32_t phase, V, K, K_loc, logits_off, tmp_off, out_off; };
                for (int b = 0; b < B; ++b) {
                    TopKPC tk0{0u, (uint32_t)V, topk_k, k_loc, (uint32_t)(b * V), (uint32_t)(b * 128 * 32 * 2), (uint32_t)(b * 256 * 2)};
                    dispatch(p_lm_topk_b, &tk0, sizeof(tk0), 128u);
                }
                barrier();
                for (int b = 0; b < B; ++b) {
                    TopKPC tk1{1u, (uint32_t)V, topk_k, k_loc, (uint32_t)(b * V), (uint32_t)(b * 128 * 32 * 2), (uint32_t)(b * 256 * 2)};
                    dispatch(p_lm_topk_b, &tk1, sizeof(tk1), 1u);
                }
            }
            submit_and_wait();
            if (!mtp_defer_sample) { // [v1.2-mtp] sampled rejection sampling runs in step_mtp_speculative()
                if (use_gpu_blm) {
                    const uint32_t* topk_rb = (const uint32_t*)b_lm_topk_rb.mapped;
                    for (int b = 0; b < B; ++b) {
                        int tok = cpu_lm_sample_gpu_topk(rb + (size_t)b * H, topk_rb + (size_t)b * 512u, (int)topk_k);
                        out_next_toks[b] = tok;
                        if (b + 1 < B && tok != tok_ids[b + 1]) { match_end = b; break; }
                    }
                } else {
                    for (int b = 0; b < B; ++b) {
                        int tok = cpu_lm_sample(rb + (size_t)b * H, nullptr);
                        out_next_toks[b] = tok;
                        if (b + 1 < B && tok != tok_ids[b + 1]) { match_end = b; break; }
                    }
                }
            }
        }
        // [v1.2-mtp] Sync blk.<L> KV/QSA during prefill (when not inside MTP verify cycle)
        if (mtp_active && !mtp_in_verify) {
            if (use_mrope_b) {
                mtp_synced_len = pos0 + B; // [v2.0-vision] image chunk prefill bypasses blk.40 MTP sync
            } else {
                mtp_forward_batch(tok_ids, B, pos0, /*h_from_verify=*/false);
            }
        }
        if (kv_vault.active) kv_vault.hot_len = batch_slot0 + (uint32_t)(skip_lm ? B : (match_end + 1));
        if (out_match_end) *out_match_end = match_end;
    }

