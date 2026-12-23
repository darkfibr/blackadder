// vision_mmproj.inc — Pure Vulkan 1.2 GPU Qwen3-VL / Qwen4-35B-A3B Vision Encoder [v2.0-vision]
// Included directly into DenseVulkanEngine (zero vtable overhead, 100% teardown safe).
// Memory-aliased scratch keeps total mmproj VRAM ~595 MiB (weights ~466 MiB + scratch ~129 MiB).
// Muse Glimmer 1.5 (50L, H=1536): ~1.9 GiB weights, streamed from system RAM when VRAM is short (~0.35 GiB VRAM).
// Uses DP4A gemm_s8_idp for B >= 32 (and falls back cleanly to gemm_s8_batch for tiny images / non-IDP GPUs).

    // [v2.0-vision] Complete idempotent GPU teardown (called by teardown_vulkan_engine()!).
    void free_vision_vulkan() {
        if (!dev) { vision_active = false; return; }
        free_pipe(p_vit_patch);
        free_pipe(p_vit_ln_x);
        free_pipe(p_vit_ln_post);
        free_pipe(p_vit_bias_ffn);
        free_pipe(p_vit_bias_res_x);
        free_pipe(p_vit_bias_res_xn);
        free_pipe(p_vit_bias_out);
        free_pipe(p_vit_rope);
        free_pipe(p_vit_attn);
        free_pipe(p_vit_qx_xn);
        free_pipe(p_vit_qx_ffn);
        free_pipe(p_vit_s8i_ffn);
        free_pipe(p_vit_s8i_out_ffn);
        free_pipe(p_vit_s8i_out_xn);
        free_pipe(p_vit_s8b_ffn);
        free_pipe(p_vit_s8b_out_ffn);
        free_pipe(p_vit_s8b_out_xn);
        free_buf(b_vit_s8);
        free_buf(b_vit_s8_host);
        free_buf(b_vit_misc);
        free_buf(b_vit_x);
        free_buf(b_vit_xn);
        free_buf(b_vit_ffn);
        free_buf(b_vit_xq);
        free_buf(b_vit_xs);
        free_buf(b_vit_pos);
        free_buf(b_vit_rb);
        vision_w.pos_emb_table.clear();
        vision_w.layers.clear();
        vision_w.s8_slab.clear();
        vision_w.misc_f32.clear();
        vision_active = false;
    }

    bool init_vision_vulkan(const std::string& path) {
        free_vision_vulkan();
        if (path.empty()) return false;
        auto t0 = std::chrono::steady_clock::now();
        std::string err;
        if (!vision::load_mmproj_gguf(path, vision_w, err)) {
            fprintf(stderr, "[BLACKADDER VISION ERR] %s\n", err.c_str());
            return false;
        }
        const auto& vc = vision_w.cfg;
        if (vc.proj_dim != model.cfg.hidden_size) {
            fprintf(stderr, "[BLACKADDER VISION WARN] mmproj projection_dim=%d != model hidden_size=%d; disabling vision for this model.\n",
                    vc.proj_dim, model.cfg.hidden_size);
            vision_w = vision::MmprojPackedWeights{};
            return false;
        }

        if (vc.is_glimmer && !all_gpu_batch_active && !dual_brain_active) {
            // Image embeddings enter a dense decoder through verify_batch(), whose buffers only exist in these modes.
            fprintf(stderr, "[BLACKADDER VISION WARN] Muse Glimmer vision needs the batched dense decoder path; disabling vision.\n");
            vision_w = vision::MmprojPackedWeights{};
            return false;
        }

        const VkBufferUsageFlags S = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

        const size_t max_p = (size_t)vc.max_patches();          // 4096
        const size_t max_t = (size_t)vc.max_tokens;             // 1024
        const size_t H     = (size_t)vc.hidden_size;            // 1152
        const size_t FP    = (size_t)vc.ffn_pad;                // 4352
        const size_t Mdim  = H * (size_t)vc.spatial_merge_size * (size_t)vc.spatial_merge_size; // 4608
        const size_t pos_emb_max_f = max_p * H;                 // 4.7M floats reserved at end of b_vit_misc

        vision_pos_emb_misc_off = (uint32_t)vision_w.misc_f32.size();
        const size_t misc_bytes = (vision_w.misc_f32.size() + pos_emb_max_f) * 4ULL;

        // The Glimmer tower is ~1.9 GiB in S8. When it does not fit next to the text model, keep it in pinned system RAM
        // and copy one layer at a time into VRAM while encoding (OROCHI_VISION_STREAM=0/1 overrides).
        const uint64_t slab_bytes = vision_w.s8_slab.size();
        bool stream = false;
        if (vc.is_glimmer && !is_igpu) {
            uint64_t raw = 0, avail = 0;
            query_vram_budget(raw, avail);
            stream = avail < slab_bytes + (1536ULL << 20); // scratch + GPU LM head (uploaded later) + headroom
            if (const char* es = std::getenv("OROCHI_VISION_STREAM")) stream = std::atoi(es) != 0;
        }
        if (stream) {
            const uint64_t merger_bytes = slab_bytes - vision_w.layer_bytes * (uint64_t)vc.n_layers;
            b_vit_s8_host = make_host_pinned_buf(slab_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            std::memcpy(b_vit_s8_host.mapped, vision_w.s8_slab.data(), slab_bytes);
            b_vit_s8 = make_buf(std::max(vision_w.layer_bytes, merger_bytes), S, DL);
        } else {
            b_vit_s8 = make_weight_buf(slab_bytes, S);
            upload_chunked(b_vit_s8, vision_w.s8_slab.data(), slab_bytes);
        }
        b_vit_misc = make_buf(misc_bytes, S, DL);
        upload_chunked(b_vit_misc, vision_w.misc_f32.data(), vision_w.misc_f32.size() * 4ULL);

        // Free host copies of weight slabs immediately (keep only pos_emb_table on CPU for bilinear resize!).
        std::vector<uint8_t>().swap(vision_w.s8_slab);
        std::vector<float>().swap(vision_w.misc_f32);

        const size_t x_bytes   = std::max(max_p * H, max_t * (size_t)vc.proj_dim) * 4ULL;
        const size_t ffn_bytes = std::max({max_p * FP, max_t * (size_t)vc.proj_dim, max_p * ((size_t)3 * H), max_t * Mdim, max_p * (size_t)(3 * vc.patch_size * vc.patch_size)}) * 4ULL;
        const size_t max_k_q   = std::max(FP, Mdim);

        b_vit_x   = make_buf(x_bytes, S, DL);
        b_vit_xn  = make_buf(x_bytes, S, DL);
        b_vit_ffn = make_buf(ffn_bytes, S, DL);
        b_vit_xq  = make_buf(max_p * max_k_q, S, DL);
        b_vit_xs  = make_buf(max_p * (max_k_q >> 5) * 4ULL, S, DL);
        b_vit_pos = make_buf(max_p * 8ULL, S, DL);
        b_vit_rb  = make_host_cached_buf(max_t * (size_t)vc.proj_dim * 4ULL, S);

        // vit_ops.comp bindings: 0=buf_in, 1=misc, 2=buf_out, 3=pos_yx (PC = 40 bytes)
        p_vit_patch       = make_pipe_mem(vit_ops_spv, vit_ops_spv_len, {b_vit_ffn, b_vit_misc, b_vit_x,   b_vit_pos}, 40, true);
        p_vit_ln_x        = make_pipe_mem(vit_ops_spv, vit_ops_spv_len, {b_vit_x,   b_vit_misc, b_vit_xn,  b_vit_pos}, 40, true);
        p_vit_ln_post     = make_pipe_mem(vit_ops_spv, vit_ops_spv_len, {b_vit_x,   b_vit_misc, b_vit_xn,  b_vit_pos}, 40, true);
        p_vit_bias_ffn    = make_pipe_mem(vit_ops_spv, vit_ops_spv_len, {b_vit_ffn, b_vit_misc, b_vit_ffn, b_vit_pos}, 40, true);
        p_vit_bias_res_x  = make_pipe_mem(vit_ops_spv, vit_ops_spv_len, {b_vit_ffn, b_vit_misc, b_vit_x,   b_vit_pos}, 40, true);
        p_vit_bias_res_xn = make_pipe_mem(vit_ops_spv, vit_ops_spv_len, {b_vit_xn,  b_vit_misc, b_vit_x,   b_vit_pos}, 40, true);
        p_vit_bias_out    = make_pipe_mem(vit_ops_spv, vit_ops_spv_len, {b_vit_xn,  b_vit_misc, b_vit_xn,  b_vit_pos}, 40, true);
        p_vit_rope        = make_pipe_mem(vit_ops_spv, vit_ops_spv_len, {b_vit_ffn, b_vit_misc, b_vit_ffn, b_vit_pos}, 40, true);
        p_vit_attn        = make_pipe_mem(vit_ops_spv, vit_ops_spv_len, {b_vit_ffn, b_vit_misc, b_vit_xn,  b_vit_pos}, 40, true);

        // Quantizer & GEMM pipelines (DP4A gemm_s8_idp + gemm_s8_batch fallback)
        p_vit_qx_xn      = make_pipe_mem(quant_x_i8_spv,    quant_x_i8_spv_len,    {b_vit_xn,  b_vit_xq, b_vit_xs},            16, false);
        p_vit_qx_ffn     = make_pipe_mem(quant_x_i8_spv,    quant_x_i8_spv_len,    {b_vit_ffn, b_vit_xq, b_vit_xs},            16, false);
        p_vit_s8b_ffn    = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_vit_s8, b_vit_s8, b_vit_xn,  b_vit_ffn}, 32, true);
        p_vit_s8b_out_ffn= make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_vit_s8, b_vit_s8, b_vit_xn,  b_vit_ffn}, 32, true);
        p_vit_s8b_out_xn = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_vit_s8, b_vit_s8, b_vit_ffn, b_vit_xn},  32, true);
        if (idp_gemm_active) {
            p_vit_s8i_ffn     = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_vit_s8, b_vit_s8, b_vit_xq, b_vit_xs, b_vit_ffn}, 32, true);
            p_vit_s8i_out_ffn = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_vit_s8, b_vit_s8, b_vit_xq, b_vit_xs, b_vit_ffn}, 32, true);
            p_vit_s8i_out_xn  = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_vit_s8, b_vit_s8, b_vit_xq, b_vit_xs, b_vit_xn},  32, true);
        }

        vision_active = true;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("[BLACKADDER VISION] Loaded %s (%dL ViT, H=%d, FFN=%d, %d heads D=%d, proj=%d, S8+scratch=%.1f MiB, %s%s) in %.0f ms\n",
               path.c_str(), vc.n_layers, vc.hidden_size, vc.ffn_dim, vc.n_head, vc.d_head, vc.proj_dim,
               (double)(b_vit_s8.size + b_vit_misc.size + b_vit_x.size + b_vit_xn.size + b_vit_ffn.size + b_vit_xq.size + b_vit_xs.size + b_vit_pos.size) / 1048576.0,
               idp_gemm_active ? "DP4A gemm_s8_idp" : "gemm_s8_batch", stream ? ", weights streamed from RAM" : "", ms);
        fflush(stdout);
        return true;
    }

    bool encode_image_rgb(const vision::DecodedImageRGB& rgb, vision::EncodedImage& out, std::string& err) {
        out = vision::EncodedImage{};
        if (!vision_active) { err = "Vision encoder not loaded (--mmproj missing)"; return false; }
        auto t0 = std::chrono::steady_clock::now();
        const auto& vc = vision_w.cfg;
        auto pre = vision::preprocess_image_qwen3vl(rgb, vc);
        const int N = pre.n_patches();
        const int NT = pre.n_tokens();
        if (N <= 0 || N > vc.max_patches() || NT <= 0 || NT > vc.max_tokens) {
            err = "Preprocessed image exceeds ViT capacity";
            return false;
        }
        const uint32_t H    = (uint32_t)vc.hidden_size;
        const uint32_t F    = (uint32_t)vc.ffn_dim;
        const uint32_t FP   = (uint32_t)vc.ffn_pad;
        const uint32_t Kpat = (uint32_t)(3 * vc.patch_size * vc.patch_size);
        const uint32_t PD   = (uint32_t)vc.proj_dim;

        auto patches = vision::extract_patches_merged_order(pre, vc.patch_size, vc.spatial_merge_size);
        auto pos_yx  = vision::build_vit_positions_yx(pre.pw, pre.ph, vc.spatial_merge_size);
        auto pos_emb = vision::interpolate_pos_emb_bilinear(
            vision_w.pos_emb_table.data(), vision_w.pos_emb_per_side, vc.hidden_size,
            pre.grid_w, pre.grid_h, vc.spatial_merge_size, /*align_corners=*/!vc.is_glimmer);
        std::vector<std::pair<uint32_t, uint32_t>> windows;
        std::vector<int32_t> token_of;
        if (vc.is_glimmer) {
            auto gl  = vision::build_glimmer_layout(pre.pw, pre.ph, vc.spatial_merge_size, vc.window);
            patches  = vision::permute_merged_tokens(patches, gl.token_of);
            pos_emb  = vision::permute_merged_tokens(pos_emb, gl.token_of);
            pos_yx   = std::move(gl.pos_hw);
            windows  = std::move(gl.windows);
            token_of = std::move(gl.token_of);
        }
        const std::vector<std::pair<uint32_t, uint32_t>> full_attn{{0u, (uint32_t)N}};
        const uint32_t gelu_flag = vc.is_glimmer ? 4u : 1u; // erf vs tanh GELU

        // Upload patches -> b_vit_ffn, pos_yx -> b_vit_pos, pos_emb -> b_vit_misc[vision_pos_emb_misc_off..]
        {
            size_t stg_sz = std::max({patches.size() * 4ULL, pos_emb.size() * 4ULL, pos_yx.size() * 4ULL});
            VkBuf stg = make_host_pinned_buf(stg_sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            auto copy_stg = [&](const void* src, size_t bytes, const VkBuf& dst, VkDeviceSize dst_off) {
                std::memcpy(stg.mapped, src, bytes);
                begin_cmd();
                VkBufferCopy reg{0, dst_off, bytes};
                vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &reg);
                submit_and_wait();
            };
            copy_stg(patches.data(), patches.size() * 4ULL, b_vit_ffn, 0);
            copy_stg(pos_yx.data(),  pos_yx.size() * 4ULL,  b_vit_pos, 0);
            copy_stg(pos_emb.data(), pos_emb.size() * 4ULL, b_vit_misc, (VkDeviceSize)vision_pos_emb_misc_off * 4ULL);
            free_buf(stg);
        }

        struct VitPC       { uint32_t mode, N, dim0, dim1, off0, off1, off2, flags; float eps_or_sc, rope_theta; };
        struct GemmBatchPC { uint32_t q, s, x_str_v4, y_str_f32, M, K, B; float sc; };
        struct QuantI8PC   { uint32_t x_str_v4, K, B, mode; };

        // Streaming mode: copy [off, off + bytes) of the host slab to the start of b_vit_s8; offsets become relative to s8_base.
        uint64_t s8_base = 0;
        auto stage_weights = [&](uint64_t off, uint64_t bytes) {
            if (!b_vit_s8_host.buf) return;
            s8_base = off;
            transfer_barrier();
            VkBufferCopy cw{off, 0, bytes};
            vkCmdCopyBuffer(cmd, b_vit_s8_host.buf, b_vit_s8.buf, 1, &cw);
            transfer_barrier();
        };

        auto emit_gemm = [&](const vision::MmprojPackedWeights::MatDesc& m, uint32_t B_tok,
                             const VkPipe& qpipe, const VkPipe& ipipe, const VkPipe& bpipe, uint32_t y_str) {
            const bool use_i = idp_gemm_active && ipipe.pipe && B_tok >= 32u && (m.K >= 128) && ((m.K & 127) == 0);
            if (use_i) {
                QuantI8PC qpc{(uint32_t)(m.K >> 2), (uint32_t)m.K, B_tok, 0u};
                dispatch(qpipe, &qpc, sizeof(qpc), ((B_tok * ((uint32_t)m.K >> 5u)) + 255u) / 256u);
                barrier();
                GemmBatchPC gpc{(uint32_t)((m.off_q - s8_base) >> 4), (uint32_t)((m.off_s - s8_base) >> 2),
                                (uint32_t)(m.K >> 2), y_str, (uint32_t)m.M, (uint32_t)m.K, B_tok, 1.0f};
                dispatch2d(ipipe, &gpc, sizeof(gpc), ((uint32_t)m.M + 63u) / 64u, (B_tok + 63u) / 64u);
            } else {
                GemmBatchPC gpc{(uint32_t)((m.off_q - s8_base) >> 4), (uint32_t)((m.off_s - s8_base) >> 2),
                                (uint32_t)(m.K >> 2), y_str, (uint32_t)m.M, (uint32_t)m.K, B_tok, 1.0f};
                dispatch2d(bpipe, &gpc, sizeof(gpc), ((uint32_t)m.M + 15u) / 16u, (B_tok + 15u) / 16u);
            }
            barrier();
        };

        // Execute the ViT + merger (27-layer Qwen3-VL in a single command buffer, 50-layer Glimmer split every 8 layers)
        begin_cmd();
        {
            VitPC pc0{0u, (uint32_t)N, H, Kpat, vision_w.patch_w_off, vision_w.patch_b_off, vision_pos_emb_misc_off, 0u, 0.0f, 0.0f};
            dispatch(p_vit_patch, &pc0, sizeof(pc0), (uint32_t)N);
            barrier();
        }
        if (vc.is_glimmer) { // pre_ln: b_vit_x -> b_vit_xn -> b_vit_x
            VitPC pre_ln{1u, (uint32_t)N, H, 0u, vision_w.pre_ln_w, vision_w.pre_ln_b, 0u, 0u, vc.ln_eps, 0.0f};
            dispatch(p_vit_ln_x, &pre_ln, sizeof(pre_ln), (uint32_t)N);
            transfer_barrier();
            VkBufferCopy cx{0, 0, (VkDeviceSize)N * H * 4ULL};
            vkCmdCopyBuffer(cmd, b_vit_xn.buf, b_vit_x.buf, 1, &cx);
            transfer_barrier();
        }
        const float attn_sc = 1.0f / std::sqrt((float)vc.d_head);
        for (int il = 0; il < vc.n_layers; ++il) {
            const auto& L = vision_w.layers[il];
            if (vc.is_glimmer && il > 0 && il % 8 == 0) { submit_and_wait(); begin_cmd(); } // keep submissions short
            stage_weights((uint64_t)il * vision_w.layer_bytes, vision_w.layer_bytes);
            // ln1: b_vit_x -> b_vit_xn
            VitPC ln1{1u, (uint32_t)N, H, 0u, L.ln1_w, L.ln1_b, 0u, 0u, vc.ln_eps, 0.0f};
            dispatch(p_vit_ln_x, &ln1, sizeof(ln1), (uint32_t)N);
            barrier();
            // qkv: b_vit_xn [N, H] -> b_vit_ffn [N, 3*H]
            emit_gemm(L.qkv_w, (uint32_t)N, p_vit_qx_xn, p_vit_s8i_ffn, p_vit_s8b_ffn, 3u * H);
            // qkv bias (in-place on b_vit_ffn)
            VitPC qb{2u, (uint32_t)N, 3u * H, 3u * H, L.qkv_b, 0u, 0u, 0u, 0.0f, 0.0f};
            dispatch(p_vit_bias_ffn, &qb, sizeof(qb), ((uint32_t)N * 3u * H + 127u) / 128u);
            barrier();
            // 2D ViT RoPE on Q and K (in-place on b_vit_ffn)
            VitPC rp{4u, (uint32_t)N, H, (uint32_t)vc.n_head, vc.is_glimmer ? 1u : 0u, 0u, 0u, (uint32_t)vc.d_head, 0.0f, 10000.0f};
            dispatch2d(p_vit_rope, &rp, sizeof(rp), (uint32_t)(vc.n_head * 2), (uint32_t)N);
            barrier();
            // Bidirectional self-attention (full, or per window on Glimmer's sparse layers): b_vit_ffn [N, 3*H] -> b_vit_xn [N, H]
            for (const auto& w : (vc.is_global_layer(il) ? full_attn : windows)) {
                VitPC ap{5u, w.second, H, (uint32_t)vc.n_head, w.first, 0u, 0u, (uint32_t)vc.d_head, attn_sc, 0.0f};
                dispatch2d(p_vit_attn, &ap, sizeof(ap), (uint32_t)vc.n_head, (w.second + 3u) / 4u);
            }
            barrier();
            // attn_out: b_vit_xn [N, H] -> b_vit_ffn [N, H]
            emit_gemm(L.out_w, (uint32_t)N, p_vit_qx_xn, p_vit_s8i_out_ffn, p_vit_s8b_out_ffn, H);
            // b_vit_x += b_vit_ffn + out_b
            VitPC ob{2u, (uint32_t)N, H, H, L.out_b, 0u, 0u, 2u, 0.0f, 0.0f};
            dispatch(p_vit_bias_res_x, &ob, sizeof(ob), ((uint32_t)N * H + 127u) / 128u);
            barrier();
            // ln2: b_vit_x -> b_vit_xn
            VitPC ln2{1u, (uint32_t)N, H, 0u, L.ln2_w, L.ln2_b, 0u, 0u, vc.ln_eps, 0.0f};
            dispatch(p_vit_ln_x, &ln2, sizeof(ln2), (uint32_t)N);
            barrier();
            // ffn_up: b_vit_xn [N, H] -> b_vit_ffn [N, FP]
            emit_gemm(L.up_w, (uint32_t)N, p_vit_qx_xn, p_vit_s8i_ffn, p_vit_s8b_ffn, FP);
            // ffn_up bias + GELU + zero-pad [F..FP-1]
            VitPC ub{2u, (uint32_t)N, FP, F, L.up_b, 0u, 0u, gelu_flag, 0.0f, 0.0f};
            dispatch(p_vit_bias_ffn, &ub, sizeof(ub), ((uint32_t)N * FP + 127u) / 128u);
            barrier();
            // ffn_down: b_vit_ffn [N, FP] -> b_vit_xn [N, H]
            emit_gemm(L.down_w, (uint32_t)N, p_vit_qx_ffn, p_vit_s8i_out_xn, p_vit_s8b_out_xn, H);
            // b_vit_x += b_vit_xn + down_b
            VitPC db{2u, (uint32_t)N, H, H, L.down_b, 0u, 0u, 2u, 0.0f, 0.0f};
            dispatch(p_vit_bias_res_xn, &db, sizeof(db), ((uint32_t)N * H + 127u) / 128u);
            barrier();
        }
        // post_ln: b_vit_x [N, H] -> b_vit_xn [N, H] (already in (ty,tx,dy,dx) order == [NT, 4*H]!)
        {
            VitPC pln{1u, (uint32_t)N, H, 0u, vision_w.post_ln_w, vision_w.post_ln_b, 0u, 0u, vc.ln_eps, 0.0f};
            dispatch(p_vit_ln_post, &pln, sizeof(pln), (uint32_t)N);
            barrier();
        }
        stage_weights((uint64_t)vc.n_layers * vision_w.layer_bytes,
                      b_vit_s8_host.size - (b_vit_s8_host.size ? (uint64_t)vc.n_layers * vision_w.layer_bytes : 0ULL));
        // mm.0: b_vit_xn [NT, 4608] -> b_vit_ffn [NT, 4608] (Glimmer: 6144 -> 4096)
        const uint32_t MH = (uint32_t)vision_w.mm0_w.M;
        emit_gemm(vision_w.mm0_w, (uint32_t)NT, p_vit_qx_xn, p_vit_s8i_ffn, p_vit_s8b_ffn, MH);
        {
            VitPC m0b{2u, (uint32_t)NT, MH, MH, vision_w.mm0_b, 0u, 0u, gelu_flag, 0.0f, 0.0f};
            dispatch(p_vit_bias_ffn, &m0b, sizeof(m0b), ((uint32_t)NT * MH + 127u) / 128u);
            barrier();
        }
        if (vc.is_glimmer) { // mm.1 + GELU: b_vit_ffn [NT, 4096] -> b_vit_xn -> back to b_vit_ffn for mm.2
            emit_gemm(vision_w.mm1_w, (uint32_t)NT, p_vit_qx_ffn, p_vit_s8i_out_xn, p_vit_s8b_out_xn, MH);
            VitPC m1b{2u, (uint32_t)NT, MH, MH, vision_w.mm0_b, 0u, 0u, gelu_flag, 0.0f, 0.0f};
            dispatch(p_vit_bias_out, &m1b, sizeof(m1b), ((uint32_t)NT * MH + 127u) / 128u);
            transfer_barrier();
            VkBufferCopy cm{0, 0, (VkDeviceSize)NT * MH * 4ULL};
            vkCmdCopyBuffer(cmd, b_vit_xn.buf, b_vit_ffn.buf, 1, &cm);
            transfer_barrier();
        }
        // mm.2: b_vit_ffn [NT, 4608] -> b_vit_xn [NT, proj_dim]
        emit_gemm(vision_w.mm2_w, (uint32_t)NT, p_vit_qx_ffn, p_vit_s8i_out_xn, p_vit_s8b_out_xn, PD);
        {
            VitPC m2b{2u, (uint32_t)NT, PD, PD, vision_w.mm2_b, 0u, 0u, 0u, 0.0f, 0.0f};
            dispatch(p_vit_bias_out, &m2b, sizeof(m2b), ((uint32_t)NT * PD + 127u) / 128u);
            transfer_barrier();
        }
        VkBufferCopy cp_out{0, 0, (VkDeviceSize)NT * PD * 4ULL};
        vkCmdCopyBuffer(cmd, b_vit_xn.buf, b_vit_rb.buf, 1, &cp_out);
        submit_and_wait();

        out.pw = pre.pw;
        out.ph = pre.ph;
        out.n_tokens = NT;
        out.proj_dim = (int)PD;
        out.embd.resize((size_t)NT * PD);
        if (token_of.empty()) std::memcpy(out.embd.data(), b_vit_rb.mapped, (size_t)NT * PD * 4ULL);
        else for (int i = 0; i < NT; ++i) // Glimmer encodes window by window: back to raster order
            std::memcpy(out.embd.data() + (size_t)token_of[i] * PD, (const float*)b_vit_rb.mapped + (size_t)i * PD, PD * 4ULL);
        out.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    bool encode_image_file(const std::string& path, vision::EncodedImage& out, std::string& err) {
        vision::DecodedImageRGB rgb;
        if (!vision::decode_image_file(path, rgb, err)) return false;
        return encode_image_rgb(rgb, out, err);
    }

    bool encode_image_uri(const std::string& uri, vision::EncodedImage& out, std::string& err) {
        std::vector<uint8_t> bytes;
        std::string mime;
        if (!vision::parse_data_image_uri(uri, bytes, mime, err)) return false;
        vision::DecodedImageRGB rgb;
        if (!vision::decode_image_memory(bytes.data(), bytes.size(), rgb, err)) return false;
        return encode_image_rgb(rgb, out, err);
    }
