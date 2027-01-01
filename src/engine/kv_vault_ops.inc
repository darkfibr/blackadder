// kv_vault_ops.inc — GPU<->CPU Vault Flush, VRAM Compaction, and Quest Top-K Page Recall
    void kv_vault_flush_if_needed(uint32_t incoming_b) {
        if (!kv_vault.active || kv_vault.layers.empty()) return;
        if (!kv_vault.b_stg_k.buf || !kv_vault.b_stg_v.buf) return;
        const uint32_t sink = kv_vault.sink_len;
        const uint32_t fc   = kv_vault.flush_chunk;
        if (fc == 0u) return;

        while (kv_vault.hot_len + incoming_b > kv_vault.hot_limit) {
            const uint32_t hl = kv_vault.hot_len;
            if (hl < sink + fc) return;

            auto t0 = std::chrono::steady_clock::now();

            // 1. Copy oldest evictable chunk [sink .. sink+fc-1] from fast VRAM -> host-pinned staging
            // 2. Compact surviving tail [sink+fc .. hl-1] -> [sink .. hl-fc-1] in non-overlapping fc-sized steps!
            begin_cmd();
            size_t stg_off_u32 = 0;
            for (const auto& vl : kv_vault.layers) {
                const uint32_t kvs = vl.kv_stride ? vl.kv_stride : vl.s4_stride;
                for (uint32_t h = 0; h < vl.n_kv; ++h) {
                    VkDeviceSize src_off = ((VkDeviceSize)vl.kv_base_u32 + ((VkDeviceSize)h * (VkDeviceSize)vl.max_slots + (VkDeviceSize)sink) * (VkDeviceSize)kvs) * 4ULL;
                    VkDeviceSize dst_off = (VkDeviceSize)stg_off_u32 * 4ULL;
                    VkDeviceSize sz      = (VkDeviceSize)fc * (VkDeviceSize)kvs * 4ULL;
                    if (src_off + sz <= b_kcache.size && src_off + sz <= b_vcache.size &&
                        dst_off + sz <= kv_vault.b_stg_k.size && dst_off + sz <= kv_vault.b_stg_v.size) {
                        VkBufferCopy cp{src_off, dst_off, sz};
                        vkCmdCopyBuffer(cmd, b_kcache.buf, kv_vault.b_stg_k.buf, 1, &cp);
                        vkCmdCopyBuffer(cmd, b_vcache.buf, kv_vault.b_stg_v.buf, 1, &cp);
                    }
                    stg_off_u32 += (size_t)fc * kvs;
                }
            }
            auto transfer_barrier = [&]() {
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            };
            transfer_barrier();
            for (uint32_t off = sink + fc; off < hl; off += fc) {
                uint32_t cnt = std::min(fc, hl - off);
                for (const auto& vl : kv_vault.layers) {
                    const uint32_t kvs = vl.kv_stride ? vl.kv_stride : vl.s4_stride;
                    for (uint32_t h = 0; h < vl.n_kv; ++h) {
                        VkDeviceSize src_off = ((VkDeviceSize)vl.kv_base_u32 + ((VkDeviceSize)h * (VkDeviceSize)vl.max_slots + (VkDeviceSize)off) * (VkDeviceSize)kvs) * 4ULL;
                        VkDeviceSize dst_off = ((VkDeviceSize)vl.kv_base_u32 + ((VkDeviceSize)h * (VkDeviceSize)vl.max_slots + (VkDeviceSize)(off - fc)) * (VkDeviceSize)kvs) * 4ULL;
                        VkDeviceSize sz      = (VkDeviceSize)cnt * (VkDeviceSize)kvs * 4ULL;
                        if (src_off + sz <= b_kcache.size && dst_off + sz <= b_kcache.size) {
                            VkBufferCopy cp{src_off, dst_off, sz};
                            vkCmdCopyBuffer(cmd, b_kcache.buf, b_kcache.buf, 1, &cp);
                            vkCmdCopyBuffer(cmd, b_vcache.buf, b_vcache.buf, 1, &cp);
                        }
                    }
                }
                transfer_barrier();
            }
            submit_and_wait();

            // 3. Stage flushed chunk into lossless S8 / S4 (or optional 2-bit) CPU Vault pages
            uint64_t chunk_abs_pos0 = (uint64_t)sink + kv_vault.total_flushed_toks;
            kv_vault.compress_staged_chunk(pool, chunk_abs_pos0, fc);
            kv_vault.hot_len -= fc;
            kv_vault.total_flushed_toks += fc;
            kv_vault.recalled_len = 0u;
            for (auto& vl : kv_vault.layers) {
                vl.recalled_toks = 0u;
                for (auto& lr : vl.last_recalled) lr.clear();
            }

            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            printf("[OROCHI KV-VAULT] Flushed %u tok -> %u %ubit CPU pages (%u tok/pg) in %.1f ms "
                   "(vault=%u pages / %llu tok = %.1f MiB RAM | hot=%u tok in VRAM)\n",
                   fc, fc / kv_vault.page_size, kv_vault.v_bits, kv_vault.page_size, ms, kv_vault.num_pages(),
                   (unsigned long long)kv_vault.total_flushed_toks, kv_vault.vault_ram_mib(), kv_vault.hot_len);
            fflush(stdout);
        }
    }

    // Zero-alloc, full-G (no Geff=16 head truncation!) exact AVX2+F16C KV-Vault page selector.
    // Reuses caller-local scratch vectors across layers/tokens and avoids partial_sort O(np log K) overhead.
    uint32_t kv_vault_select_and_stage_fast(int li, const float* q_rot, uint32_t n_q, uint64_t& changed_mask) {
        changed_mask = 0ULL;
        int vi = (li >= 0 && li < (int)kv_vault.layer_to_vault.size()) ? kv_vault.layer_to_vault[li] : -1;
        if (vi < 0) return 0u;
        auto& vl = kv_vault.layers[vi];
        const uint32_t np = (uint32_t)vl.pages.size();
        if (np == 0u) return 0u;

        const uint32_t ps = kv_vault.page_size;
        const uint32_t K = std::min(kv_vault.recall_top_k, np);
        const uint32_t D = vl.head_dim;
        const uint32_t G = n_q / std::max(1u, vl.n_kv);
        const uint32_t ng = D >> 5u;
        const uint32_t kvs = vl.kv_stride ? vl.kv_stride : vl.s4_stride;
        const uint32_t s2s = vl.s2_stride;
        const uint32_t out_toks = K * ps;
        const bool is_s8 = kv_vault.kv_s8;
        const bool use_v2 = (!is_s8 && kv_vault.v_bits == 2u);
        uint32_t* stg_k = (uint32_t*)kv_vault.b_stg_k.mapped;
        uint32_t* stg_v = (uint32_t*)kv_vault.b_stg_v.mapped;
        if (!stg_k || !stg_v) return 0u;

        if (K == np) {
            return kv_vault.select_and_stage_recall(pool, li, q_rot, n_q, changed_mask);
        }

        struct Scratch {
            std::vector<float> q_local, qs, qb, page_scores;
            std::vector<int8_t> qx;
            std::vector<std::pair<float, int>> sc_buf;
            std::vector<int> picked;
        };
        thread_local Scratch sc_tls;
        Scratch& sc = sc_tls; // Bind reference so pool.run() workers capture main thread's initialized scratch!
        const size_t q_floats = (size_t)n_q * D;
        const size_t q_groups = (size_t)n_q * ng;
        if (sc.q_local.size() < q_floats) sc.q_local.resize(q_floats);
        std::memcpy(sc.q_local.data(), q_rot, q_floats * sizeof(float));
        if (!is_s8) {
            if (sc.qx.size() < q_floats) sc.qx.resize(q_floats);
            if (sc.qs.size() < q_groups) sc.qs.resize(q_groups);
            if (sc.qb.size() < q_groups) sc.qb.resize(q_groups);
            for (uint32_t qh = 0; qh < n_q; ++qh) {
                KvVault::quant_q_for_s4_kv(sc.q_local.data() + (size_t)qh * D, D,
                                           sc.qx.data() + (size_t)qh * D,
                                           sc.qs.data() + (size_t)qh * ng,
                                           sc.qb.data() + (size_t)qh * ng);
            }
        }

        const uint32_t total_hp = vl.n_kv * np;
        if (sc.page_scores.size() < total_hp) sc.page_scores.resize(total_hp);
        if (sc.sc_buf.size() < np)            sc.sc_buf.resize(np);
        if (sc.picked.size() < K)             sc.picked.resize(K);

        auto score_range = [&](uint32_t hp0, uint32_t hp1) {
            for (uint32_t hp = hp0; hp < hp1; ++hp) {
                uint32_t h = hp / np;
                uint32_t p = hp - h * np;
                const float* qf_h = sc.q_local.data() + (size_t)(h * G) * D;
                const uint32_t* pk = vl.pages[p].k_s4.data() + (size_t)h * ps * kvs;
                float best_tok = -1e30f;
                if (is_s8) {
                    for (uint32_t t = 0; t < ps; ++t) {
                        float sc_t = KvVault::max_g_dot_k_s8(pk + (size_t)t * kvs, D, G, qf_h);
                        if (sc_t > best_tok) best_tok = sc_t;
                    }
                } else {
                    const int8_t* qx_h = sc.qx.data() + (size_t)(h * G) * D;
                    const float*  qs_h = sc.qs.data() + (size_t)(h * G) * ng;
                    const float*  qb_h = sc.qb.data() + (size_t)(h * G) * ng;
                    for (uint32_t t = 0; t < ps; ++t) {
                        const uint32_t* tok_k = pk + (size_t)t * kvs;
                        float sc_t = -1e30f;
                        for (uint32_t g0 = 0; g0 < G; g0 += 16u) {
                            uint32_t gc = std::min<uint32_t>(16u, G - g0);
                            float sg = KvVault::max_g_dot_k_s4(tok_k, D, gc,
                                                               qx_h + (size_t)g0 * D,
                                                               qs_h + (size_t)g0 * ng,
                                                               qb_h + (size_t)g0 * ng,
                                                               qf_h + (size_t)g0 * D);
                            if (sg > sc_t) sc_t = sg;
                        }
                        if (sc_t > best_tok) best_tok = sc_t;
                    }
                }
                sc.page_scores[hp] = best_tok;
            }
        };

        if (pool.n_threads <= 1 || (uint64_t)total_hp * ps <= 4096ULL) {
            score_range(0u, total_hp);
        } else {
            pool.run([&](int tid, int nt) {
                uint32_t hp0 = (uint32_t)(((uint64_t)tid * total_hp) / (uint64_t)nt);
                uint32_t hp1 = (uint32_t)(((uint64_t)(tid + 1) * total_hp) / (uint64_t)nt);
                if (hp0 < hp1) score_range(hp0, hp1);
            });
        }

        int debug_picked_h0[6]{};
        uint32_t debug_n = 0u;
        float debug_top_score_h0 = -1e30f;

        for (uint32_t h = 0; h < vl.n_kv; ++h) {
            const float* h_sc = sc.page_scores.data() + (size_t)h * np;
            for (uint32_t p = 0; p < np; ++p) sc.sc_buf[p] = {h_sc[p], (int)p};
            std::nth_element(sc.sc_buf.begin(), sc.sc_buf.begin() + K, sc.sc_buf.begin() + np,
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            if (kv_vault.debug_recall && h == 0u) {
                std::sort(sc.sc_buf.begin(), sc.sc_buf.begin() + K,
                          [](const auto& a, const auto& b) { return a.first > b.first; });
                debug_top_score_h0 = sc.sc_buf[0].first;
                debug_n = std::min<uint32_t>(K, 6u);
                for (uint32_t i = 0; i < debug_n; ++i) debug_picked_h0[i] = sc.sc_buf[i].second;
            }
            for (uint32_t k = 0; k < K; ++k) sc.picked[k] = sc.sc_buf[k].second;
            std::sort(sc.picked.begin(), sc.picked.begin() + K);

            auto& last_h = vl.last_recalled[h];
            if (vl.recalled_toks == out_toks && last_h.size() == K &&
                std::memcmp(last_h.data(), sc.picked.data(), (size_t)K * sizeof(int)) == 0) {
                continue;
            }
            if (h < 64u) changed_mask |= (1ULL << h);
            last_h.assign(sc.picked.begin(), sc.picked.begin() + K);
            uint32_t* dst_hk = stg_k + (size_t)h * out_toks * kvs;
            uint32_t* dst_hv = stg_v + (size_t)h * out_toks * kvs;
            for (uint32_t k = 0; k < K; ++k) {
                const auto& pg = vl.pages[sc.picked[k]];
                const uint32_t* src_k = pg.k_s4.data() + (size_t)h * ps * kvs;
                std::memcpy(dst_hk + (size_t)(k * ps) * kvs, src_k, (size_t)ps * kvs * sizeof(uint32_t));
                if (!use_v2) {
                    const uint32_t* src_v = pg.v_s4.data() + (size_t)h * ps * kvs;
                    std::memcpy(dst_hv + (size_t)(k * ps) * kvs, src_v, (size_t)ps * kvs * sizeof(uint32_t));
                } else {
                    const uint32_t* src_v = pg.v_s2.data() + (size_t)h * ps * s2s;
                    for (uint32_t t = 0; t < ps; ++t)
                        KvVault::dequant_s2_to_s4(src_v + (size_t)t * s2s, D, dst_hv + (size_t)(k * ps + t) * kvs);
                }
            }
        }
        vl.recalled_toks = out_toks;

        if (kv_vault.debug_recall && kv_vault.fresh_decode_tokens < 4u &&
            (vi == 0 || vi == (int)kv_vault.layers.size() / 2 || vi == (int)kv_vault.layers.size() - 1)) {
            printf("[KV-VAULT DBG L%d tok=%u G=%u] np=%u top_score=%.2f top6_pos=[",
                   li, kv_vault.fresh_decode_tokens, G, np, debug_top_score_h0);
            for (uint32_t i = 0; i < debug_n; ++i)
                printf("%s%u", i ? "," : "", vl.pages[debug_picked_h0[i]].pos_start);
            printf("] chg=0x%llx\n", (unsigned long long)changed_mask);
            fflush(stdout);
        }
        return out_toks;
    }

    // Called during step() right after p_attn Phase 0 writes q_rot & current K/V.
    // Returns recalled token count staged at [kv_vault.hot_limit .. kv_vault.hot_limit + rlen - 1].
    uint32_t kv_vault_recall_for_layer(int li, uint32_t n_q, uint32_t head_dim, bool do_refresh) {
        if (!kv_vault.has_vault_pages()) return 0u;
        int vi = (li >= 0 && li < (int)kv_vault.layer_to_vault.size()) ? kv_vault.layer_to_vault[li] : -1;
        if (vi < 0) return 0u;
        const auto& vl_ro = kv_vault.layers[vi];
        if (!do_refresh && vl_ro.recalled_toks > 0u) { barrier(); return vl_ro.recalled_toks; }
        VkBuffer qrot_src = (model.cfg.is_dory2 || b_qrot.buf == VK_NULL_HANDLE) ? b_qrot_b.buf : b_qrot.buf;
        VkDeviceSize q_bytes = (VkDeviceSize)n_q * (VkDeviceSize)head_dim * 4ULL;
        if (qrot_src == VK_NULL_HANDLE || !kv_vault.b_q_rb.buf || !kv_vault.b_q_rb.mapped || q_bytes > kv_vault.b_q_rb.size) {
            barrier();
            return vl_ro.recalled_toks;
        }

        // Read rotated Q [n_q * head_dim] from GPU -> CPU
        auto tr0 = std::chrono::steady_clock::now();
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        VkBufferCopy cq{0, 0, q_bytes};
        vkCmdCopyBuffer(cmd, qrot_src, kv_vault.b_q_rb.buf, 1, &cq);
        submit_and_wait();
        auto tr1 = std::chrono::steady_clock::now();

        uint64_t changed_mask = 0ULL;
        uint32_t rlen = kv_vault_select_and_stage_fast(li, (const float*)kv_vault.b_q_rb.mapped, n_q, changed_mask);
        auto tr2 = std::chrono::steady_clock::now();

        begin_cmd();
        if (rlen > 0u && changed_mask != 0ULL) {
            const auto& vl = kv_vault.layers[vi];
            const uint32_t kvs = vl.kv_stride ? vl.kv_stride : vl.s4_stride;
            if (kv_vault.hot_limit + rlen <= vl.max_slots) {
                for (uint32_t h = 0; h < vl.n_kv; ++h) {
                    if (h < 64u && (changed_mask & (1ULL << h)) == 0ULL) continue;
                    VkDeviceSize src_off = (VkDeviceSize)h * (VkDeviceSize)rlen * (VkDeviceSize)kvs * 4ULL;
                    VkDeviceSize dst_off = ((VkDeviceSize)vl.kv_base_u32 + ((VkDeviceSize)h * (VkDeviceSize)vl.max_slots + (VkDeviceSize)kv_vault.hot_limit) * (VkDeviceSize)kvs) * 4ULL;
                    VkDeviceSize sz      = (VkDeviceSize)rlen * (VkDeviceSize)kvs * 4ULL;
                    if (src_off + sz <= kv_vault.b_stg_k.size && src_off + sz <= kv_vault.b_stg_v.size &&
                        dst_off + sz <= b_kcache.size && dst_off + sz <= b_vcache.size) {
                        VkBufferCopy cp{src_off, dst_off, sz};
                        vkCmdCopyBuffer(cmd, kv_vault.b_stg_k.buf, b_kcache.buf, 1, &cp);
                        vkCmdCopyBuffer(cmd, kv_vault.b_stg_v.buf, b_vcache.buf, 1, &cp);
                    }
                }
            }
            VkMemoryBarrier tb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            tb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            tb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &tb, 0, nullptr, 0, nullptr);
        }
        auto tr3 = std::chrono::steady_clock::now();
        if (kv_vault.prof_recall) {
            kv_vault.prof_qsync_ms  += std::chrono::duration<double, std::milli>(tr1 - tr0).count();
            kv_vault.prof_score_ms  += std::chrono::duration<double, std::milli>(tr2 - tr1).count();
            kv_vault.prof_upload_ms += std::chrono::duration<double, std::milli>(tr3 - tr2).count();
            kv_vault.prof_calls++;
            if (kv_vault.prof_calls % (kv_vault.layers.size() * 16ULL) == 0ULL) {
                double n_toks = (double)kv_vault.prof_calls / (double)std::max<size_t>(1, kv_vault.layers.size());
                printf("[KV-VAULT PROF /refreshed_tok] qsync=%.2fms | exact_score=%.2fms | cmd_upload=%.2fms | tot=%.2fms (np=%u)\n",
                       kv_vault.prof_qsync_ms / n_toks, kv_vault.prof_score_ms / n_toks,
                       kv_vault.prof_upload_ms / n_toks,
                       (kv_vault.prof_qsync_ms + kv_vault.prof_score_ms + kv_vault.prof_upload_ms) / n_toks,
                       kv_vault.num_pages());
                fflush(stdout);
            }
        }
        return rlen;
    }
