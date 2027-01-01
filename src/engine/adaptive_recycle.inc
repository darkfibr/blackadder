// adaptive_recycle.inc — Prompt probing, online neuron/expert promotion, NLL eval, and state reset
    // Evaluate exact BF16 LM-head log-prob of target_tok & greedy top-1 at position pos (for scientific PPL/KL ablations!)
    std::pair<float, int> eval_step_nll(int tok_id, int pos, int target_tok) {
        if (model.cfg.is_dory2) return dory2_eval_step_nll(tok_id, pos, target_tok);
        // [v1.2-mtp] Suppress blk.40 catch-up during skip_lm so b_hc_x stays at exact trunk layer-(L-1) state
        const bool prev_mtp_v = mtp_in_verify;
        mtp_in_verify = true;
        step(tok_id, pos, true); // run full trunk layers, skip sampled LM head
        mtp_in_verify = prev_mtp_v;
        // Read final hidden state x (post final RMSNorm) from GPU -> exact BF16 dot against ALL V or top-2048 + target!
        const auto& C = model.cfg;
        int H = C.hidden_size, V = C.vocab_size;
        uint32_t opw = C.one_plus_w_norm ? 1u : 0u;
        struct RmsPC { uint32_t w, N; float eps; uint32_t opw; };
        begin_cmd();
        if (C.has_hc) {
            emit_output_hc_to_xn();
        } else {
            RmsPC rf{model.final_norm_off, (uint32_t)H, C.rms_norm_eps, opw};
            dispatch(p_rmsnorm, &rf, sizeof(rf), 1);
        }
        transfer_barrier();
        VkBufferCopy c_fn{0, 0, (VkDeviceSize)H * 4};
        vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_fn);
        submit_and_wait();
        const float* x = (const float*)b_rb.mapped;
        for (int i = 0; i < H; ++i) {
            if (!std::isfinite(x[i])) {
                fprintf(stderr, "[OROCHI ERR] eval_step_nll pos=%d: non-finite hidden state x[%d]=%f!\n", pos, i, x[i]);
                std::exit(1);
            }
        }
        const uint16_t* lmp = model.lm_bf16_ptr();
        std::vector<float> logits(V);
        pool.run([&](int tid, int nt) {
            int v0 = (tid * V) / nt, v1 = ((tid + 1) * V) / nt;
            for (int v = v0; v < v1; ++v) {
                const uint16_t* row = lmp + (size_t)v * H;
                float lv;
                if (runtime_has_avx512f()) lv = bf16_dot_avx512(row, x, H);
                else {
                    __m256 acc = _mm256_setzero_ps();
                    for (int c = 0; c < H; c += 8) {
                        __m128i u16 = _mm_loadu_si128((const __m128i*)(row + c));
                        __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
                        acc = _mm256_fmadd_ps(_mm256_castsi256_ps(u32), _mm256_loadu_ps(x + c), acc);
                    }
                    lv = hsum256(acc);
                }
                if (C.logit_scale != 1.0f) {
                    lv *= C.logit_scale;
                }
                if (C.final_logit_softcapping > 0.0f) {
                    lv = C.final_logit_softcapping * std::tanh(lv / C.final_logit_softcapping);
                }
                logits[v] = lv;
            }
        });
        float ml = -1e30f; int best_v = 0; bool any_fin = false;
        for (int v = 0; v < V; ++v) {
            if (std::isfinite(logits[v]) && (!any_fin || logits[v] > ml)) { ml = logits[v]; best_v = v; any_fin = true; }
        }
        if (!any_fin) {
            fprintf(stderr, "[OROCHI ERR] eval_step_nll pos=%d: all %d logits are NaN/Inf!\n", pos, V);
            std::exit(1);
        }
        if (!std::isfinite(logits[target_tok])) {
            fprintf(stderr, "[OROCHI ERR] eval_step_nll pos=%d: non-finite target logit (tok=%d)!\n", pos, target_tok);
            std::exit(1);
        }
        double sum_e = 0.0;
        for (int v = 0; v < V; ++v) {
            if (std::isfinite(logits[v])) sum_e += std::exp((double)(logits[v] - ml));
        }
        float nll = (float)(ml + std::log(sum_e) - (double)logits[target_tok]);
        if (std::getenv("OROCHI_CHECK_LM")) {
            float ot = samp_temp, orp = samp_rep_pen, opp = samp_pres_pen;
            samp_temp = 0.0f; samp_rep_pen = 1.0f; samp_pres_pen = 0.0f;
            int approx_v = cpu_lm_sample(x);
            recent_toks.pop_back();
            samp_temp = ot; samp_rep_pen = orp; samp_pres_pen = opp;
            if (approx_v != best_v) {
                printf("[LM MISS pos=%d] exact=%d (%.3f) vs approx=%d (%.3f) diff=%.3f\n",
                       pos, best_v, logits[best_v], approx_v, logits[approx_v], logits[best_v] - logits[approx_v]);
            }
        }
        return {nll, best_v};
    }

    void begin_prompt_probe() {
        if (!dual_brain_active) return;
        for (auto& v : prompt_hm) std::fill(v.begin(), v.end(), 0.0f);
        prompt_hm_toks = 0;
        probe_prompt_hm = false;
    }

    // Online Prompt-Adaptive Neuron Recycler:
    // Moves the hottest neurons for THIS exact user prompt into GPU VRAM (0% double-quant, 0 VkBuffer realloc, 0s re-prefill!)
    bool maybe_recycle_from_probe(float min_swap_frac = 0.08f) {
        if (!dual_brain_active || prompt_hm_toks < 4) return false;
        if (const char* dr = std::getenv("OROCHI_NO_RECYCLE")) { if (std::atoi(dr)) return false; }
        auto t0 = std::chrono::steady_clock::now();
        const auto& C = model.cfg;
        int H = C.hidden_size, I = C.intermediate_size, nb128 = H >> 7;
        size_t row_qb = recycle_row_qb, row_sb = recycle_row_sb;
        size_t nstr = cold_neuron_stride;

        // Compute blended prompt + baseline salience per layer and measure domain shift
        std::vector<std::vector<int>> perm_l(C.num_hidden_layers);
        std::vector<std::vector<float>> blend_l(C.num_hidden_layers);
        size_t tot_hot = 0, tot_swap = 0;
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            int lkh = model.layers[li].gpu_hot_experts;
            tot_hot += (size_t)lkh;
            const auto& ph = prompt_hm[li];
            const auto& cs = cur_salience[li];
            double mp = 1e-12, ms = 1e-12;
            for (int r = 0; r < I; ++r) { mp += ph[r]; ms += cs[r]; }
            float inv_p = (float)((double)I / mp), inv_s = (float)((double)I / ms);
            blend_l[li].resize(I);
            perm_l[li].resize(I);
            for (int r = 0; r < I; ++r) {
                float rb = 0.70f;
                if (const char* rbs = std::getenv("OROCHI_RECYCLE_BLEND")) rb = (float)std::atof(rbs);
                blend_l[li][r] = rb * (ph[r] * inv_p) + (1.0f - rb) * (cs[r] * inv_s);
                perm_l[li][r] = r;
            }
            std::sort(perm_l[li].begin(), perm_l[li].end(), [&](int a, int b){ return blend_l[li][a] > blend_l[li][b]; });
            for (int r = 0; r < lkh; ++r) if (perm_l[li][r] >= lkh) tot_swap++;
        }
        float swap_frac = (float)tot_swap / (float)std::max<size_t>(1, tot_hot);
        if (swap_frac < min_swap_frac) {
            printf("[OROCHI RECYCLE] Domain matched (shift=%.1f%% < %.1f%%) -> 0.0ms reuse!\n", 100.0f * swap_frac, 100.0f * min_swap_frac);
            fflush(stdout);
            return false;
        }

        // Rebuild layer weights in-place on 7 CPU threads (layer-local temp buffers -> tiny RAM, 0% double-quant!)
        auto slab_ptr = [&](int sid) -> uint8_t* { return model.gpu_slab_ptr(sid); };
        size_t w32_per_row = (size_t)(H >> 5);
        uint32_t tot_sh_u4 = simhash_off_u4.back() + (uint32_t)simhash_pool_l.back() * (uint32_t)(H >> 7);
        std::vector<uint32_t> new_sh((size_t)tot_sh_u4 * 4ULL, 0u);

        pool.run([&](int tid, int nt) {
            static constexpr int SH[8] = {0, 16, 4, 20, 8, 24, 12, 28};
            std::vector<uint8_t> tg_q, tg_s, tu_q, tu_s, th_dt, tc_buf;
            std::vector<float> dtile;
            for (int li = tid; li < C.num_hidden_layers; li += nt) {
                const auto& L = model.layers[li];
                int lkh = L.gpu_hot_experts;
                int lkc = I - lkh;
                int sp  = simhash_pool_l[li];
                const auto& perm = perm_l[li];

                uint8_t* gq = slab_ptr(L.wgate.slab_id) + L.wgate.off_q;
                uint8_t* gs = slab_ptr(L.wgate.slab_id) + L.wgate.off_s;
                uint8_t* uq = slab_ptr(L.wup.slab_id)   + L.wup.off_q;
                uint8_t* us = slab_ptr(L.wup.slab_id)   + L.wup.off_s;
                uint8_t* dq = slab_ptr(L.wdown.slab_id) + L.wdown.off_q;
                uint8_t* ds = slab_ptr(L.wdown.slab_id) + L.wdown.off_s;
                uint8_t* cl = model.cpu_slab.data() + dual_cold_layer_off[li];
                uint8_t* hdt_old = hot_wdown_T_host[li].data();

                tg_q.resize((size_t)lkh * row_qb); tg_s.resize((size_t)lkh * row_sb);
                tu_q.resize((size_t)lkh * row_qb); tu_s.resize((size_t)lkh * row_sb);
                th_dt.resize((size_t)lkh * (row_qb + row_sb));
                tc_buf.resize((size_t)lkc * nstr);
                std::vector<float> new_hdrms(lkh), new_sal(I);

                auto src_ptrs = [&](int s_idx, const uint8_t*& sgq, const uint8_t*& sgs,
                                    const uint8_t*& suq, const uint8_t*& sus,
                                    const uint8_t*& sdq, const uint8_t*& sds) {
                    if (s_idx < lkh) {
                        sgq = gq + (size_t)s_idx * row_qb; sgs = gs + (size_t)s_idx * row_sb;
                        suq = uq + (size_t)s_idx * row_qb; sus = us + (size_t)s_idx * row_sb;
                        sdq = hdt_old + (size_t)s_idx * (row_qb + row_sb); sds = sdq + row_qb;
                    } else {
                        const uint8_t* cp0 = cl + (size_t)(s_idx - lkh) * nstr;
                        sgq = cp0; sgs = cp0 + cold_off_gs;
                        suq = cp0 + cold_off_uq; sus = cp0 + cold_off_us;
                        sdq = cp0 + cold_off_dq; sds = cp0 + cold_off_ds;
                    }
                };

                for (int r = 0; r < I; ++r) {
                    int s_idx = perm[r];
                    const uint8_t *sgq, *sgs, *suq, *sus, *sdq, *sds;
                    src_ptrs(s_idx, sgq, sgs, suq, sus, sdq, sds);
                    new_sal[r] = cur_salience[li][s_idx];
                    if (r < lkh) {
                        std::memcpy(tg_q.data() + (size_t)r * row_qb, sgq, row_qb);
                        std::memcpy(tg_s.data() + (size_t)r * row_sb, sgs, row_sb);
                        std::memcpy(tu_q.data() + (size_t)r * row_qb, suq, row_qb);
                        std::memcpy(tu_s.data() + (size_t)r * row_sb, sus, row_sb);
                        uint8_t* hdt = th_dt.data() + (size_t)r * (row_qb + row_sb);
                        std::memcpy(hdt, sdq, row_qb); std::memcpy(hdt + row_qb, sds, row_sb);
                        const uint16_t* drp = (const uint16_t*)sds;
                        float sd2 = 0.0f; for (int b = 0; b < nb128; ++b) { float fd = fp16_to_f32(drp[b]); sd2 += fd * fd; }
                        new_hdrms[r] = std::sqrt(sd2 / (float)nb128 + 1e-12f);
                    } else {
                        int cj = r - lkh;
                        uint8_t* np = tc_buf.data() + (size_t)cj * nstr;
                        std::memcpy(np,               sgq, row_qb);
                        std::memcpy(np + cold_off_gs, sgs, row_sb);
                        std::memcpy(np + cold_off_uq, suq, row_qb);
                        std::memcpy(np + cold_off_us, sus, row_sb);
                        std::memcpy(np + cold_off_dq, sdq, row_qb);
                        std::memcpy(np + cold_off_ds, sds, row_sb);
                    }
                }
                std::memcpy(gq, tg_q.data(), tg_q.size()); std::memcpy(gs, tg_s.data(), tg_s.size());
                std::memcpy(uq, tu_q.data(), tu_q.size()); std::memcpy(us, tu_s.data(), tu_s.size());
                hot_wdown_T_host[li].swap(th_dt);
                hot_drms[li].swap(new_hdrms);
                cur_salience[li].swap(new_sal);
                std::memcpy(cl, tc_buf.data(), tc_buf.size());

                // Tiled row-major repack of new GPU hot W_down [H, lkh] from lossless hot_wdown_T_host!
                dtile.resize((size_t)128 * lkh);
                uint32_t* nd_q32 = (uint32_t*)dq;
                uint16_t* nd_s16 = (uint16_t*)ds;
                size_t d_sstr = s4_row_s16_stride(lkh);
                int d_ng128 = lkh >> 7;
                const uint8_t* hdt_new = hot_wdown_T_host[li].data();
                for (int b = 0; b < nb128; ++b) {
                    for (int r = 0; r < lkh; ++r) {
                        const uint8_t* rp = hdt_new + (size_t)r * (row_qb + row_sb);
                        const uint32_t* srq = (const uint32_t*)rp;
                        const uint16_t* srs = (const uint16_t*)(rp + row_qb);
                        float sc = fp16_to_f32(srs[b]);
                        const uint32_t* bq = srq + (size_t)b * 16ULL;
                        for (int u = 0; u < 16; ++u) {
                            uint32_t w = bq[u];
                            for (int k = 0; k < 8; ++k)
                                dtile[(size_t)(u * 8 + k) * lkh + r] = (float)((int)((w >> SH[k]) & 0xFu) - 8) * sc;
                        }
                    }
                    for (int lh = 0; lh < 128; ++lh) {
                        int h = b * 128 + lh;
                        const float* hrow = dtile.data() + (size_t)lh * lkh;
                        uint32_t* rq_out = nd_q32 + (size_t)h * (lkh / 8);
                        uint16_t* rs_out = nd_s16 + (size_t)h * d_sstr;
                        for (int g = 0; g < d_ng128; ++g)
                            quant128_s4_magic(hrow + (g << 7), rq_out + (g << 4), rs_out + g);
                    }
                }

                // Rebuild 100% Full-Cold SimHash + exact analytical cold_gmean + cold_prior + cold_drms!
                uint32_t* sh_layer = new_sh.data() + (size_t)simhash_off_u4[li] * 4ULL;
                std::fill(stp_trace[li].begin(), stp_trace[li].end(), 0.0f);
                for (int j = 0; j < lkc; ++j) {
                    const uint8_t*  np = cl + (size_t)j * nstr;
                    const uint32_t* rq = (const uint32_t*)np;
                    const uint16_t* gr = (const uint16_t*)(np + cold_off_gs);
                    const uint16_t* ur = (const uint16_t*)(np + cold_off_us);
                    const uint16_t* dr = (const uint16_t*)(np + cold_off_ds);
                    float su_s = 0.0f, sd_s = 0.0f;
                    double abs_g_sum = 0.0;
                    uint32_t* dst_w = (j < sp) ? (sh_layer + (size_t)j * w32_per_row) : nullptr;
                    for (int b = 0; b < nb128; ++b) {
                        float fg = fp16_to_f32(gr[b]);
                        float fu = fp16_to_f32(ur[b]); su_s += fu * fu;
                        float fd = fp16_to_f32(dr[b]); sd_s += fd * fd;
                        if (dst_w) {
                            const uint32_t* bq = rq + (size_t)b * 16ULL;
                            uint32_t bits[4] = {0u, 0u, 0u, 0u};
                            int blk_abs = 0;
                            for (int u = 0; u < 16; ++u) {
                                uint32_t w = bq[u];
                                int wi = u >> 2, bo = (u & 3) << 3;
                                for (int k = 0; k < 8; ++k) {
                                    int qv = (int)((w >> SH[k]) & 0xFu) - 8;
                                    if (qv >= 0) bits[wi] |= (1u << (bo + k));
                                    blk_abs += (qv >= 0) ? qv : -qv;
                                }
                            }
                            abs_g_sum += (double)blk_abs * (double)fg;
                            dst_w[b*4+0]=bits[0]; dst_w[b*4+1]=bits[1]; dst_w[b*4+2]=bits[2]; dst_w[b*4+3]=bits[3];
                        }
                    }
                    float inv_n = 1.0f / (float)nb128;
                    cold_gmean[li][j] = (dst_w && abs_g_sum > 0.0) ? (float)(abs_g_sum / (double)H) : 0.014f;
                    float dr_v = std::sqrt(sd_s * inv_n + 1e-12f);
                    cold_drms[li][j]  = dr_v;
                    float pr_v = std::sqrt(su_s * inv_n + 1e-12f) * dr_v;
                    float hm_mix = 0.50f;
                    if (const char* hms = std::getenv("OROCHI_COLD_HM_MIX")) hm_mix = (float)std::atof(hms);
                    if (hm_mix > 0.0f) {
                        float bv = std::sqrt(std::max(0.05f, blend_l[li][perm[lkh + j]]));
                        pr_v *= ((1.0f - hm_mix) + hm_mix * bv);
                    }
                    cold_prior[li][j] = pr_v;
                }
            }
        });

        // [v1.2-platform] Upload all dynamic S4 slabs straight to existing GPU buffers (0 VkBuffer realloc!)
        for (int s = 0; s < n_s4_slabs; ++s) {
            if (s == 0 || model.gpu_slabs[s].size() > 256)
                upload_chunked(b_slabs[s], model.gpu_slabs[s].data(), model.gpu_slabs[s].size());
        }
        if (has_simhash_gpu) upload_chunked(b_simhash, new_sh.data(), new_sh.size() * 4ULL);
        if (use_cold_s3) build_cold_s3();
        if (use_cold_s2) build_cold_s2(spec_k == 0 && s2_cand_k > 0);
        if (!use_cold_s3 && (!use_cold_s2 || (spec_k == 0 && s2_cand_k > 0)) && runtime_has_avx512vnni()) build_cold_wdown_vnni();
        prompt_recycled_once = true;

        double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("[OROCHI RECYCLE] Prompt-adapted %.1f%% GPU hot neurons (%zu/%zu) in %.1f ms (0%% double-quant, 0s re-prefill!)\n",
               100.0f * swap_frac, tot_swap, tot_hot, dt_ms);
        fflush(stdout);
        return true;
    }

    void reset(bool keep_checkpoints = false) {
        recent_toks.clear();
        kv_tok_ids.clear();
        kv_vault.reset();
        ngram_cooldown = 0;
        ngram_zero_streak = 0;
        mrope_pos_delta = 0; // [v2.0-vision]
        if (!keep_checkpoints) {
            ckpt_ring.clear();
            kv_high_water = 0;
        }
        for (auto& v : stp_trace) std::fill(v.begin(), v.end(), 0.0f);
        if (model.cfg.has_deltanet || model.cfg.has_mamba2 || model.cfg.has_gdp || model.cfg.has_ple || model.cfg.has_sparse_indexer) {
            begin_cmd();
            if (model.cfg.has_deltanet || model.cfg.has_mamba2 || model.cfg.has_gdp) {
                vkCmdFillBuffer(cmd, b_state.buf, 0, b_state.size, 0);
                vkCmdFillBuffer(cmd, b_conv.buf,  0, b_conv.size,  0);
            }
            if (model.cfg.has_ple && b_ple_conv.buf) vkCmdFillBuffer(cmd, b_ple_conv.buf, 0, b_ple_conv.size, 0);
            if (model.cfg.has_sparse_indexer && b_idx_pool_acc.buf) vkCmdFillBuffer(cmd, b_idx_pool_acc.buf, 0, b_idx_pool_acc.size, 0);
            submit_and_wait();
        }
        reset_mtp_state(); // [v1.2-mtp]
    }

    void promote_hot_experts(int max_swaps_per_layer = 8) {
        const auto& C = model.cfg;
        if (!C.is_moe || model.exp_one_bytes == 0 || !b_exp_stg.mapped) return;
        auto t0 = std::chrono::steady_clock::now();
        int total_swaps = 0;
        uint64_t eb = model.exp_one_bytes;
        uint8_t* stg_in  = (uint8_t*)b_exp_stg.mapped;
        uint8_t* stg_out = stg_in + eb;
        for (int li = 0; li < C.num_hidden_layers; ++li) {
            const auto& L = model.layers[li];
            if (L.is_dense_layer || L.gpu_hot_experts <= 0 || L.gpu_hot_experts >= C.num_experts) continue;
            std::vector<std::pair<uint32_t, int>> cold, hot;
            for (int e = 0; e < C.num_experts; ++e) {
                uint32_t h = exp_hits[li][e];
                if (exp_slot[li][e] >= 0) hot.push_back({h, e});
                else if (h >= 12)         cold.push_back({h, e});
            }
            if (cold.empty()) continue;
            std::sort(cold.begin(), cold.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            std::sort(hot.begin(),  hot.end(),  [](const auto& a, const auto& b){ return a.first < b.first; });
            VkBuffer slab = b_slabs[L.gpu_exp_slab].buf; // [v1.2-platform]
            int lim = std::min<int>(max_swaps_per_layer, std::min<int>((int)cold.size(), (int)hot.size()));
            for (int k = 0; k < lim; ++k) {
                if (cold[k].first < hot[k].first + 8) break;
                int e_cold = cold[k].second;
                int e_hot  = hot[k].second;
                int cslot  = -exp_slot[li][e_cold] - 1;
                int gslot  =  exp_slot[li][e_hot];
                uint8_t* cpu_ptr = model.cpu_slab.data() + L.cpu_exp_off + (uint64_t)cslot * eb;
                uint64_t gpu_off = L.gpu_exp_off + (uint64_t)gslot * eb;
                std::memcpy(stg_in, cpu_ptr, eb);
                begin_cmd();
                VkBufferCopy c_evict{gpu_off, eb, eb};
                vkCmdCopyBuffer(cmd, slab, b_exp_stg.buf, 1, &c_evict);
                transfer_barrier();
                VkBufferCopy c_prom{0, gpu_off, eb};
                vkCmdCopyBuffer(cmd, b_exp_stg.buf, slab, 1, &c_prom);
                submit_and_wait();
                std::memcpy(cpu_ptr, stg_out, eb);
                if (cpu_slab_gpu_active && b_cpu_slab_vk.mapped &&
                    L.cpu_exp_off + (uint64_t)(cslot + 1) * eb <= b_cpu_slab_vk.size) {
                    std::memcpy((uint8_t*)b_cpu_slab_vk.mapped + L.cpu_exp_off + (uint64_t)cslot * eb, stg_out, eb);
                }
                exp_slot[li][e_cold] = gslot;
                exp_slot[li][e_hot]  = -(cslot + 1);
                total_swaps++;
            }
        }
        if (total_swaps > 0) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            printf("[OROCHI HOT-EXPERT] Promoted %d hot experts onto GPU VRAM in %.1f ms (100%% bit-exact 4-bit S4!)\n",
                   total_swaps, ms);
            fflush(stdout);
        }
    }

