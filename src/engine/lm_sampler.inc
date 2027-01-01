// lm_sampler.inc — Two-stage LM head projection and top-k/top-p/min-p token sampling
    int cpu_lm_sample_gpu_topk(const float* x, const uint32_t* topk_pairs_u32, int n_cand, bool scores_are_exact = false) {
        const auto& C = model.cfg;
        int H = C.hidden_size, V = C.vocab_size;
        for (int i = 0; i < H; ++i) {
            if (!std::isfinite(x[i])) {
                fprintf(stderr, "[OROCHI ERR] Non-finite hidden state x[%d]=%f at cpu_lm_sample_gpu_topk entry!\n", i, x[i]);
                std::exit(1);
            }
        }
        std::vector<std::pair<float, int>> top;
        top.reserve((size_t)n_cand + C.eos_token_ids.size());
        for (int i = 0; i < n_cand; ++i) {
            float sc; uint32_t id;
            std::memcpy(&sc, topk_pairs_u32 + (size_t)i * 2u, 4);
            id = topk_pairs_u32[(size_t)i * 2u + 1u];
            if (id < (uint32_t)V && std::isfinite(sc)) top.push_back({sc, (int)id});
        }
        if (top.empty()) {
            fprintf(stderr, "[OROCHI ERR] GPU lm_topk returned zero finite candidates!\n");
            std::exit(1);
        }
        if (!scores_are_exact) {
            for (int eid : C.eos_token_ids) {
                if (eid < 0 || eid >= V) continue;
                bool seen = false;
                for (const auto& pr : top) if (pr.second == eid) { seen = true; break; }
                if (!seen) top.push_back({0.0f, eid});
            }
        }
        return finish_lm_rerank_and_sample(x, top, scores_are_exact);
    }

    int cpu_lm_sample(const float* x, const float* precomputed_scores = nullptr, bool scores_are_exact = false) {
        const auto& C = model.cfg;
        int H = C.hidden_size, V = C.vocab_size;
        for (int i = 0; i < H; ++i) {
            if (!std::isfinite(x[i])) {
                fprintf(stderr, "[OROCHI ERR] Non-finite hidden state x[%d]=%f at cpu_lm_sample entry!\n", i, x[i]);
                std::exit(1);
            }
        }
        const float* sc_buf = precomputed_scores;
        if (!sc_buf) {
            int max_c = std::min(H, in_spec_draft ? 384 : ((V > 200000) ? ((H > 5120) ? 1536 : 1024) : 640));
            int min_c = std::min(max_c, in_spec_draft ? std::min(lm_c_act, 256) : ((V > 200000) ? ((H > 5120) ? 768 : 512) : lm_c_act));
            struct Chan { float ax; int idx; };
            std::vector<Chan> ch(H);
            double tot_e = 1e-12;
            for (int i = 0; i < H; ++i) { float v = x[i]; tot_e += (double)v * (double)v; ch[i] = {std::fabs(v), i}; }
            std::partial_sort(ch.begin(), ch.begin() + max_c, ch.end(), [](const Chan& a, const Chan& b){ return a.ax > b.ax; });
            int C_ACT = min_c;
            if (!in_spec_draft) {
                double cum_e = 0.0;
                double e_tgt = (V > 200000) ? 0.90 : 0.72;
                for (int i = 0; i < max_c; ++i) {
                    cum_e += (double)ch[i].ax * (double)ch[i].ax;
                    if (i + 1 >= min_c && cum_e >= e_tgt * tot_e) { C_ACT = i + 1; break; }
                    C_ACT = i + 1;
                }
            }
            if (const char* ec = std::getenv("OROCHI_LM_C_ACT")) C_ACT = std::max(64, std::min(H, std::atoi(ec)));
            std::vector<int> act_idx(C_ACT);
            std::vector<float> act_w(C_ACT);
            for (int i = 0; i < C_ACT; ++i) { int c = ch[i].idx; act_idx[i] = c; act_w[i] = x[c] * model.lm_col_sc[c]; }
            const int TILE = 4096;
            int n_tiles = (V + TILE - 1) / TILE;
            pool.run([&](int tid, int nt) {
                for (int tile = tid; tile < n_tiles; tile += nt) {
                    int v0 = tile * TILE, vn = std::min(TILE, V - v0);
                    float* out = lm_scores.data() + v0;
                    std::memset(out, 0, (size_t)vn * 4);
                    if (runtime_has_avx512f()) {
                        lm_stage1_tile_avx512(model.lm_col_i8.data(), (size_t)V, v0, vn, act_idx.data(), act_w.data(), C_ACT, out);
                    } else {
                        for (int k = 0; k < C_ACT; ++k) {
                            const int8_t* col = model.lm_col_i8.data() + (size_t)act_idx[k] * V + v0;
                            int j = 0;
                            __m256 vw = _mm256_set1_ps(act_w[k]);
                            for (; j + 8 <= vn; j += 8) {
                                __m128i b8 = _mm_loadl_epi64((const __m128i*)(col + j));
                                __m256 f32 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
                                _mm256_storeu_ps(out + j, _mm256_fmadd_ps(f32, vw, _mm256_loadu_ps(out + j)));
                            }
                            for (; j < vn; ++j) out[j] += (float)col[j] * act_w[k];
                        }
                    }
                }
            });
            sc_buf = lm_scores.data();
        }
        const int K_RERANK = in_spec_draft ? 128 : ((V > 200000) ? 2048 : 512);
        const int K_LOC = in_spec_draft ? 32 : ((V > 200000) ? 256 : 96);
        std::vector<std::vector<std::pair<float, int>>> tl_top(pool.n_threads);
        pool.run([&](int tid, int nt) {
            auto& lt = tl_top[tid]; lt.reserve(K_LOC + 1);
            float mv = -1e30f;
            const int BLK = 256;
            for (int vb = tid * BLK; vb < V; vb += nt * BLK) {
                int ve = std::min(V, vb + BLK);
                for (int v = vb; v < ve; ++v) {
                    float sc = sc_buf[v];
                    if (!std::isfinite(sc)) continue;
                    if ((int)lt.size() < K_LOC) {
                        lt.push_back({sc, v});
                        if ((int)lt.size() == K_LOC) { std::make_heap(lt.begin(), lt.end(), std::greater<>()); mv = lt.front().first; }
                    } else if (sc > mv) {
                        std::pop_heap(lt.begin(), lt.end(), std::greater<>());
                        lt.back() = {sc, v};
                        std::push_heap(lt.begin(), lt.end(), std::greater<>());
                        mv = lt.front().first;
                    }
                }
            }
        });
        std::vector<std::pair<float, int>> top; top.reserve((size_t)pool.n_threads * K_LOC);
        for (int t = 0; t < pool.n_threads; ++t) top.insert(top.end(), tl_top[t].begin(), tl_top[t].end());
        if ((int)top.size() > K_RERANK) {
            std::nth_element(top.begin(), top.begin() + K_RERANK, top.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            top.resize(K_RERANK);
        }
        // Unconditionally include model-agnostic core syntax/ASCII/whitespace & EOS tokens in exact BF16 rerank (<0.15ms!)
        {
            auto ensure_pin = [&](int vid) {
                if (vid < 0 || vid >= V) return;
                for (const auto& pr : top) if (pr.second == vid) return;
                top.push_back({sc_buf[vid], vid});
            };
            if (!lm_pinned_ids.empty()) {
                for (int vid : lm_pinned_ids) ensure_pin(vid);
            } else {
                for (int v = 0; v < std::min(256, V); ++v) ensure_pin(v);
            }
            for (int eid : C.eos_token_ids) ensure_pin(eid);
        }
        if (top.empty()) {
            fprintf(stderr, "[OROCHI ERR] All LM stage-1 scores are non-finite (NaN/Inf)!\n");
            std::exit(1);
        }
        return finish_lm_rerank_and_sample(x, top, scores_are_exact && precomputed_scores != nullptr);
    }

    int finish_lm_rerank_and_sample(const float* x, std::vector<std::pair<float, int>>& top, bool scores_are_exact = false) {
        const auto& C = model.cfg;
        int H = C.hidden_size;
        const uint16_t* lmp = scores_are_exact ? nullptr : model.lm_bf16_ptr();
        const size_t n_top = top.size();
        float exact_sc_stk[256];
        std::vector<float> exact_sc_vec;
        float* exact_sc = exact_sc_stk;
        if (n_top > 256u) { exact_sc_vec.resize(n_top); exact_sc = exact_sc_vec.data(); }
        // Avoid waking sleeping CpuPool threads (futex cv.notify_all after 35ms GPU step) for tiny BF16 reranks (<=128 rows).
        static const int lm_st_max = []() {
            const char* e = std::getenv("OROCHI_LM_ST_MAX");
            return e ? std::max(0, std::atoi(e)) : 128;
        }();
        auto rerank_range = [&](size_t i0, size_t step) {
            const bool has_512 = runtime_has_avx512f();
            for (size_t i = i0; i < n_top; i += step) {
                const uint16_t* row = lmp + (size_t)top[i].second * H;
                float sc_v;
                if (has_512) {
                    sc_v = bf16_dot_avx512(row, x, H);
                } else {
                    __m256 acc = _mm256_setzero_ps();
                    for (int c = 0; c < H; c += 8) {
                        __m128i u16 = _mm_loadu_si128((const __m128i*)(row + c));
                        __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
                        acc = _mm256_fmadd_ps(_mm256_castsi256_ps(u32), _mm256_loadu_ps(x + c), acc);
                    }
                    sc_v = hsum256(acc);
                }
                if (C.logit_scale != 1.0f) sc_v *= C.logit_scale;
                if (C.final_logit_softcapping > 0.0f)
                    sc_v = C.final_logit_softcapping * std::tanh(sc_v / C.final_logit_softcapping);
                exact_sc[i] = sc_v;
            }
        };
        if (scores_are_exact) {
            for (size_t i = 0; i < n_top; ++i) exact_sc[i] = top[i].first;
        } else if ((int)n_top <= lm_st_max || pool.n_threads <= 1) {
            rerank_range(0, 1);
        } else {
            pool.run([&](int tid, int nt) { rerank_range((size_t)tid, (size_t)nt); });
        }
        if (!recent_toks.empty()) {
            size_t n_rec = recent_toks.size();
            if (samp_rep_pen > 1.0f || samp_pres_pen > 0.0f) {
                size_t ws = (n_rec > 192) ? (n_rec - 192) : 0;
                for (size_t i = 0; i < top.size(); ++i) {
                    int tid = top[i].second;
                    int cnt = 0;
                    for (size_t j = ws; j < n_rec; ++j) { if (recent_toks[j] == tid) cnt++; }
                    if (cnt > 0) {
                        if (samp_rep_pen > 1.0f) {
                            if (exact_sc[i] > 0.0f) exact_sc[i] /= samp_rep_pen; else exact_sc[i] *= samp_rep_pen;
                        }
                        exact_sc[i] -= samp_pres_pen;
                    }
                }
            }
            // Code/Path/Tekken-Digit-Safe Degenerate Runaway Loop Guard:
            // Never penalizes legitimate 4-digit runs (0000, 0x00000000), copying paths/code from <think>
            // into <tool_call>, or repeating paths 2-3x. Only breaks genuine infinite loops:
            //   - >=16 identical tokens back-to-back, or >=8 back-to-back AB cycles (16 tokens)
            //   - >=4 exact back-to-back periods for P=4..48, or >=3 exact back-to-back periods for P=49..256
            static const bool no_loop_guard = (std::getenv("OROCHI_NO_LOOP_GUARD") != nullptr &&
                                               std::atoi(std::getenv("OROCHI_NO_LOOP_GUARD")) != 0);
            if (!no_loop_guard) {
                if (n_rec >= 16) {
                    bool all16 = true;
                    int t_last = recent_toks[n_rec - 1];
                    for (size_t k = 2; k <= 16; ++k) {
                        if (recent_toks[n_rec - k] != t_last) { all16 = false; break; }
                    }
                    if (all16) {
                        for (size_t i = 0; i < top.size(); ++i) {
                            if (top[i].second == t_last) { exact_sc[i] -= 100.0f; break; }
                        }
                    }
                    bool ab8 = (recent_toks[n_rec - 1] != recent_toks[n_rec - 2]);
                    if (ab8) {
                        int tb = recent_toks[n_rec - 1], ta = recent_toks[n_rec - 2];
                        for (size_t k = 1; k < 8; ++k) {
                            if (recent_toks[n_rec - 1 - 2 * k] != tb || recent_toks[n_rec - 2 - 2 * k] != ta) {
                                ab8 = false;
                                break;
                            }
                        }
                        if (ab8) {
                            for (size_t i = 0; i < top.size(); ++i) {
                                if (top[i].second == ta) { exact_sc[i] -= 50.0f; break; }
                            }
                        }
                    }
                }
                if (n_rec >= 16) {
                    for (int P = 4; P <= 256; ++P) {
                        const int reps = (P <= 48) ? 4 : 3;
                        if ((size_t)(reps * P) > n_rec) continue;
                        bool exact_loop = true;
                        for (int k = 0; k < P && exact_loop; ++k) {
                            int t0 = recent_toks[n_rec - 1 - k];
                            for (int r = 1; r < reps; ++r) {
                                if (recent_toks[n_rec - 1 - k - r * P] != t0) { exact_loop = false; break; }
                            }
                        }
                        if (exact_loop) {
                            int ban_t = recent_toks[n_rec - P];
                            for (size_t i = 0; i < top.size(); ++i) {
                                if (top[i].second == ban_t) { exact_sc[i] -= 45.0f; break; }
                            }
                            break;
                        }
                    }
                }
            }
        }
        int chosen = top[0].second;
        bool has_finite = false;
        for (size_t i = 0; i < top.size(); ++i) {
            if (std::isfinite(exact_sc[i])) { has_finite = true; break; }
        }
        if (!has_finite) {
            fprintf(stderr, "[OROCHI ERR] Non-finite (NaN/Inf) logits across all %zu reranked candidates — refusing silent token-0 (<pad>) fallback!\n",
                    top.size());
            std::exit(1);
        }
        if (samp_temp <= 1e-4f) {
            float bs = -1e30f;
            for (size_t i = 0; i < top.size(); ++i)
                if (std::isfinite(exact_sc[i]) && exact_sc[i] > bs) { bs = exact_sc[i]; chosen = top[i].second; }
        } else {
            std::vector<std::pair<float, int>> cand;
            cand.reserve(top.size());
            for (size_t i = 0; i < top.size(); ++i) {
                if (std::isfinite(exact_sc[i])) cand.push_back({exact_sc[i], top[i].second});
            }
            int klim = std::min<int>((int)cand.size(), std::max(1, samp_top_k));
            std::partial_sort(cand.begin(), cand.begin() + klim, cand.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            float ml = cand[0].first, invt = 1.0f / samp_temp, sp = 0.0f;
            std::vector<float> pr(klim);
            for (int i = 0; i < klim; ++i) { pr[i] = std::exp((cand[i].first - ml) * invt); sp += pr[i]; }
            for (int i = 0; i < klim; ++i) pr[i] /= sp;
            float min_p_thresh = (samp_min_p > 0.0f) ? (pr[0] * samp_min_p) : 0.0f;
            float cum = 0.0f; int cut = klim;
            for (int i = 0; i < klim; ++i) {
                if (i > 0 && pr[i] < min_p_thresh) { cut = i; break; }
                cum += pr[i];
                if (cum >= samp_top_p) { cut = i + 1; break; }
            }
            float np = 0.0f; for (int i = 0; i < cut; ++i) np += pr[i];
            float r = std::uniform_real_distribution<float>(0.0f, np)(rng), acc = 0.0f;
            chosen = cand[cut - 1].second;
            for (int i = 0; i < cut; ++i) { acc += pr[i]; if (r <= acc) { chosen = cand[i].second; break; } }
        }
        recent_toks.push_back(chosen);
        return chosen;
    }

