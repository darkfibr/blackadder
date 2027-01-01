// engine_loader.inc — Model loading, VRAM/KV-cache budget planner, and Vulkan pipeline setup
    // [v2.8] Configure Zero-Stall Autonomous All-GPU Single-Token MoE Decode pipelines
    // for both Nemotron-H ('E' non-gated ReLU^2 MoE) and standard gated MoE (Qwen4/Qwen3/Qwen3.5/GLM-4.5/Mixtral).
    // Returns number of MoE layers eligible for zero-sync All-GPU single-token decode (0 -> clean host fallback).
    int setup_allgpu_moe_step_pipelines(VkBufferUsageFlags S, VkMemoryPropertyFlags DL) {
        free_pipe(p_router_gpu);
        for (auto& p : p_nh_moe_gpu) free_pipe(p);
        p_nh_moe_gpu.clear();
        free_buf(b_rlog_gpu);
        free_buf(b_route_gpu);

        allgpu_moe_step_enabled = true;
        if (const char* e = std::getenv("OROCHI_ALLGPU_MOE_STEP")) {
            if (std::atoi(e) == 0) allgpu_moe_step_enabled = false;
        }
        const auto& C = model.cfg;
        if (!allgpu_moe_step_enabled || !C.is_moe || C.is_dory2 || !dev) return 0;

        const int H  = C.hidden_size;
        const int MI = C.moe_intermediate_size;
        const int NE = C.num_experts;
        const int TK = C.num_experts_per_tok;

        // Shared hardware / kernel invariants for router_fp32.comp + mtp_moe_allgpu.comp
        if (!(can_force_wave32 || default_subgroup_size == 32u)) return 0;
        if (NE <= 0 || NE > 256 || TK <= 0 || TK > 16 || TK > NE) return 0;
        if (H < 128 || (H % 128) != 0 || MI < 128 || (MI % 128) != 0) return 0;
        if (!C.is_nemotron_h && (C.moe_non_gated || C.use_gelu)) return 0;
        if (model.exp_one_bytes == 0ULL || (model.exp_one_bytes & 15ULL) != 0ULL) return 0;
        if ((model.exp_off_uq & 15ULL) != 0ULL || (model.exp_off_us & 3ULL) != 0ULL ||
            (model.exp_off_dq & 15ULL) != 0ULL || (model.exp_off_ds & 3ULL) != 0ULL) return 0;
        if (!C.moe_non_gated && ((model.exp_off_gq & 15ULL) != 0ULL || (model.exp_off_gs & 3ULL) != 0ULL)) return 0;

        // Verify bound activation / misc buffers cover shader access bounds
        if (!b_misc.buf || !b_xn.buf || !b_eh.buf || !b_sub.buf || !b_x.buf) return 0;
        if (b_misc.size < (VkDeviceSize)H * 4ULL) return 0;
        if (b_xn.size   < (VkDeviceSize)H * 4ULL) return 0;
        if (b_sub.size  < (VkDeviceSize)H * 4ULL) return 0;
        if (b_x.size    < (VkDeviceSize)H * 4ULL) return 0;
        if (b_eh.size   < (VkDeviceSize)TK * (VkDeviceSize)MI * 4ULL) return 0;

        const uint64_t all_exp_bytes = (uint64_t)NE * model.exp_one_bytes;
        const int avail_slabs = std::min(n_s4_slabs, (int)b_slabs.size());
        const size_t n_slabs_u = (size_t)std::max(0, avail_slabs);
        std::vector<uint8_t> need_slab(n_slabs_u, 0u);
        bool need_pcie_slab = false;
        int eligible_gpu_layers = 0;
        int eligible_pcie_layers = 0;
        int total_moe_layers = 0;

        for (int li = 0; li < (int)model.layers.size(); ++li) {
            const auto& L = model.layers[li];
            if (C.is_nemotron_h ? !C.is_moe_only_layer(li) : L.is_dense_layer) continue;
            total_moe_layers++;
            if (((uint64_t)L.router_off + (uint64_t)NE * (uint64_t)H) * 4ULL > b_misc.size) continue;
            if (L.has_shared_gate && (((uint64_t)L.sh_gate_off + (uint64_t)H) * 4ULL > b_misc.size)) continue;
            if (L.has_router_bias && (((uint64_t)L.router_bias_off + (uint64_t)NE) * 4ULL > b_misc.size)) continue;
            if (!C.is_nemotron_h && L.has_shared_expert && (C.shared_expert_intermediate_size <= 0 || !p_swiglu.pipe)) continue;

            if (L.gpu_hot_experts == NE &&
                L.gpu_exp_slab >= 0 && L.gpu_exp_slab < avail_slabs &&
                b_slabs[L.gpu_exp_slab].buf &&
                (L.gpu_exp_off & 15ULL) == 0ULL &&
                (L.gpu_exp_off + all_exp_bytes) <= b_slabs[L.gpu_exp_slab].size &&
                ((L.gpu_exp_off + all_exp_bytes) >> 2) <= 0xFFFFFFFFULL) {
                need_slab[(size_t)L.gpu_exp_slab] = 1u;
                eligible_gpu_layers++;
            } else if (C.is_nemotron_h && L.gpu_hot_experts == 0 && cpu_slab_gpu_active && b_cpu_slab_vk.buf &&
                       (L.cpu_exp_off & 15ULL) == 0ULL &&
                       (L.cpu_exp_off + all_exp_bytes) <= b_cpu_slab_vk.size &&
                       ((L.cpu_exp_off + all_exp_bytes) >> 2) <= 0xFFFFFFFFULL) {
                need_pcie_slab = true;
                eligible_pcie_layers++;
            }
        }

        const int total_eligible = eligible_gpu_layers + eligible_pcie_layers;
        if (total_eligible == 0) return 0;

        b_rlog_gpu  = make_buf(((size_t)H + (size_t)std::max(256, NE) + 16ULL) * 4ULL, S, DL);
        b_route_gpu = make_buf(32ULL * 8ULL, S, DL);
        p_router_gpu = make_pipe_mem(router_fp32_spv, router_fp32_spv_len, {b_misc, b_xn, b_rlog_gpu}, 16, true);
        p_nh_moe_gpu.resize(n_slabs_u + (need_pcie_slab ? 1u : 0u));
        for (int s = 0; s < avail_slabs; ++s) {
            if (!need_slab[(size_t)s]) continue;
            const VkBuf& sb = b_slabs[s];
            p_nh_moe_gpu[(size_t)s] = make_pipe_mem(
                mtp_moe_allgpu_spv, mtp_moe_allgpu_spv_len,
                {sb, sb, b_xn, b_rlog_gpu, b_route_gpu, b_eh, b_sub, b_x, b_misc, b_eh},
                76, true);
        }
        if (need_pcie_slab) {
            p_nh_moe_gpu[n_slabs_u] = make_pipe_mem(
                mtp_moe_allgpu_spv, mtp_moe_allgpu_spv_len,
                {b_cpu_slab_vk, b_cpu_slab_vk, b_xn, b_rlog_gpu, b_route_gpu, b_eh, b_sub, b_x, b_misc, b_eh},
                76, true);
        }
        printf("[OROCHI ALLGPU-MOE] Zero-stall 4-wave single-token MoE decode active on %d/%d MoE layers "
               "(%d VRAM-resident%s, NE=%d TK=%d, eliminates %d host syncs/tok!)\n",
               total_eligible, total_moe_layers, eligible_gpu_layers,
               eligible_pcie_layers ? ", +PCIe zero-copy tail" : "",
               NE, TK, total_eligible * 2);
        fflush(stdout);
        return total_eligible;
    }

    bool load_model(const std::string& meta_dir, const std::string& hf_repo, int ctx, int n_threads, bool use_cache = true) {
        pool.init(n_threads);
        if (!probe_gpu(false)) return false;
        // [v1.2-platform] Apply desktop-safe unified-memory iGPU reserve & host MemAvailable clamp.
        if (is_igpu) {
            uint64_t safe_b = calc_igpu_safe_budget(total_vram_bytes);
            if (safe_b < total_vram_bytes) {
                total_vram_bytes = safe_b;
                printf("[OROCHI iGPU UMA] Clamped budget to %.2f GiB (HostAvail=%.2f GiB, Reserve=%.2f GiB desktop headroom)\n",
                       (double)total_vram_bytes / 1073741824.0,
                       (double)host_avail_bytes / 1073741824.0,
                       (double)igpu_reserve_bytes / 1073741824.0);
                fflush(stdout);
            }
        }
        if (const char* vcap = std::getenv("OROCHI_VRAM_CAP_MB")) {
            uint64_t cap_b = (uint64_t)std::max(2048, std::atoi(vcap)) * 1048576ULL;
            uint64_t vlim = is_igpu ? avail_vram_bytes : total_vram_bytes;
            if (cap_b < vlim) {
                total_vram_bytes = cap_b;
                printf("[OROCHI VRAM CAP] Simulated VRAM budget capped to %.2f GiB (OROCHI_VRAM_CAP_MB=%s)\n",
                       (double)total_vram_bytes / 1073741824.0, vcap);
                fflush(stdout);
            }
        }

        const VkBufferUsageFlags S = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

        // Pre-read config.json or GGUF header to calculate exact 4-bit S4 KV (7.1x smaller!) + DeltaNet state reserve
        bool is_gguf = gguf::is_gguf_spec(meta_dir);
        ModelConfig tmp_cfg;
        if (is_gguf) {
            if (!gguf::load_config_from_gguf(meta_dir, tmp_cfg)) return false;
        } else {
            if (!tmp_cfg.load(meta_dir)) return false;
        }
        uint64_t est_mlp_s4 = (uint64_t)tmp_cfg.num_hidden_layers * (uint64_t)tmp_cfg.intermediate_size * (uint64_t)tmp_cfg.hidden_size * 3ULL * 17ULL / 32ULL;
        // [v1.2-mtp] Honor OROCHI_NO_MTP / OROCHI_MTP_DRAFT env overrides if not already disabled
        if (const char* emd = std::getenv("OROCHI_MTP_DRAFT")) {
            mtp_draft_max = std::max(0, std::min(MAX_MTP_DRAFT, std::atoi(emd)));
            if (mtp_draft_max == 0) mtp_disabled = true;
        }
        if (const char* enom = std::getenv("OROCHI_NO_MTP"); enom && std::atoi(enom) != 0) {
            mtp_disabled = true;
        }
        const bool mtp_cfg_ok = tmp_cfg.has_hc && tmp_cfg.is_moe && tmp_cfg.nextn_predict_layers > 0 && !mtp_disabled && mtp_draft_max > 0;
        if (ctx <= 0) {
            if (tmp_cfg.is_decision_model) ctx = 2048;
            else ctx = (!tmp_cfg.is_moe && est_mlp_s4 > total_vram_bytes) ? 32768 : 65536;
        }
        max_ctx = std::min(1048576, std::max(256, ctx));
        auto est_kv_bytes_fn = [&](const ModelConfig& cfg, int mctx) -> uint64_t {
            return KvVault::build_kv_layer_layout(cfg, (uint32_t)mctx, mtp_cfg_ok, 0ULL).total_kv_bytes;
        };
        const uint64_t max_slab_b = calc_max_slab_bytes();
        const uint64_t max_ssbo = std::min<uint64_t>(max_slab_b, 3800ULL * 1048576ULL);
        kv_vault.active = false;
        if (tmp_cfg.is_dory2 && !std::getenv("OROCHI_KV_HOT_LIMIT")) kv_vault.hot_limit = 8192u;
        kv_vault.configure_from_env(max_ctx);
        KvVault::ContextVramInputs cv_in;
        cv_in.total_vram_bytes = total_vram_bytes;
        cv_in.max_slab_bytes   = max_slab_b;
        cv_in.requested_ctx    = max_ctx;
        cv_in.moe_batch_cap    = (tmp_cfg.is_moe && total_vram_bytes >= 12ULL * 1024ULL * 1024ULL * 1024ULL) ? 128u : 64u;
        cv_in.mtp_cfg_ok       = mtp_cfg_ok;
        cv_in.has_mmproj       = !mmproj_path.empty();
        cv_in.vault_hot_limit  = kv_vault.hot_limit;
        cv_in.vault_hot_cap    = kv_vault.hot_cap;
        if (const char* kvv = std::getenv("OROCHI_KV_VAULT")) {
            int v = std::atoi(kvv);
            cv_in.allow_vault = (v != 0);
            cv_in.force_vault = (v != 0);
        }
        if (const char* kvh = std::getenv("OROCHI_KV_HOST")) {
            cv_in.kvh_env_set    = true;
            cv_in.kv_on_host_req = (std::atoi(kvh) != 0);
        }
        const KvVault::ContextVramPlan cv_plan = KvVault::plan_context_vram(tmp_cfg, cv_in);
        max_ctx         = cv_plan.max_ctx;
        kv_vault.active = cv_plan.kv_vault_active;
        kv_on_host      = cv_plan.kv_on_host;
        kv_vault.configure_from_env(max_ctx);
        if (cv_plan.qsa_blocked_vault) {
            printf("[OROCHI QSA] Ignoring OROCHI_KV_VAULT=1 (QSA sparse indexer requires contiguous physical KV slots).\n");
            fflush(stdout);
        }
        if (cv_plan.ctx_clamped_for_ssbo) {
            printf("[OROCHI KV-CACHE] Clamped ctx %d -> %d to stay within Vulkan maxSSBO (%.0f MiB) & uint32 index limits.\n",
                   cv_in.requested_ctx, max_ctx, (double)max_ssbo / 1048576.0);
            fflush(stdout);
        }
        const bool mtp_want = cv_plan.mtp_want; // [v1.2-mtp]
        const uint64_t weight_budget = cv_plan.weight_budget;

        bool ok = is_gguf
            ? gguf::jit_load_gguf(meta_dir, weight_budget, n_threads, use_cache, model, max_slab_b, lora_specs, mtp_want)
            : jit_compress_streaming(meta_dir, hf_repo, weight_budget, n_threads, use_cache, model, 75.0, max_slab_b, lora_specs);
        if (!ok) return false;
        if (model.cfg.is_dory2) {
            if (!load_dory2_gpu_runtime(S, DL, max_ssbo)) return false;
            return true;
        }
        if (!lora_specs.empty()) {
            std::ostringstream ls_os;
            for (size_t i = 0; i < lora_specs.size(); ++i) {
                if (i > 0) ls_os << ", ";
                ls_os << lora_specs[i];
            }
            lora_summary = ls_os.str();
        } else {
            lora_summary.clear();
        }
        if (mtp_cfg_ok && kv_vault.active) {
            printf("[OROCHI MTP] Disabled (KV-Vault active at ctx=%d).\n", max_ctx);
            fflush(stdout);
        }

        const auto& C = model.cfg;
        int H = C.hidden_size, I = C.intermediate_size;
        int q_dim = C.max_q_dim();
        int q_proj_out = C.has_q_gate ? (q_dim * 2) : q_dim;
        int kv_dim = C.max_kv_dim();
        int lin_vdim = std::max(1, C.lin_nv * C.lin_vd);
        int lin_c    = std::max(1, C.lin_nk * C.lin_kd * 2 + lin_vdim);
        int m2_in_proj  = C.has_mamba2 ? std::max(1, C.mamba_in_proj_dim()) : 1;
        int m2_conv_dim = C.has_mamba2 ? std::max(1, C.mamba_conv_dim()) : 1;
        int m2_d_inner  = C.has_mamba2 ? std::max(1, C.mamba_d_inner) : 1;
        int qkv_buf_dim = std::max(lin_c, m2_in_proj);
        int qkv_act_dim = std::max(lin_c, m2_conv_dim);
        int aout_dim = std::max({q_dim, lin_vdim, m2_d_inner});

        // Optional in-place Heat-Map GPU Hot-Neuron Promotion (swaps top K_HOT real heat-map neurons onto GPU before upload!)
        if (!C.is_moe) {
            std::vector<float> hm_in;
            if (const char* hmp = std::getenv("OROCHI_HEATMAP_LOAD")) {
                FILE* f = std::fopen(hmp, "rb");
                if (f) {
                    hm_in.resize((size_t)C.num_hidden_layers * I);
                    size_t nr = std::fread(hm_in.data(), sizeof(float), hm_in.size(), f);
                    std::fclose(f);
                    if (nr != hm_in.size()) hm_in.clear();
                }
            }
            size_t row_qb = (size_t)(H / 8) * 4ULL;
            size_t s_str  = s4_row_s16_stride(H);
            size_t row_sb = s_str * 2ULL;
            cold_prior.assign(C.num_hidden_layers, {});
            cold_hm.assign(C.num_hidden_layers, {});
            cold_drms.assign(C.num_hidden_layers, {});

            // Zero-Idle Dual-Brain + Rank-32 FNN/SVD Gate Predictor + STP (OROCHI_DUAL_KHOT=7680):
            // Packs 7,680 FULL 4-bit S4 Heat-Map neurons into GPU VRAM (~43ms) while keeping ALL remaining 9,728
            // cold neurons (W_gate + W_up + W_down_T) intact in Host RAM + a tiny 30 MB Rank-32 FNN/SVD predictor
            // so the idle CPU dynamically fires top-K cold neurons IN PARALLEL with GPU hot neurons (0% deleted!)
            model_cache_dir = meta_dir;
            recycle_row_qb = row_qb;
            recycle_row_sb = row_sb;
            int dual_khot = 0;
            int auto_allgpu_khot = 0;
            // Auto-detect same-family Gemma-4-E2B lossless speculative drafter (before VRAM auto-fit!)
            if (!C.is_moe && C.use_gelu && C.has_post_norms && C.vocab_size == 262144 && C.num_hidden_layers >= 40) {
                std::string cand_dir;
                if (const char* dd = std::getenv("OROCHI_DRAFT_DIR")) cand_dir = dd;
                else if (!meta_dir.empty()) {
                    size_t sl = meta_dir.find_last_of("/\\");
                    if (sl != std::string::npos) cand_dir = meta_dir.substr(0, sl) + "/google_gemma-4-E2B-it";
                }
                if (!cand_dir.empty()) {
                    if (FILE* fchk = std::fopen((cand_dir + "/model.safetensors").c_str(), "rb")) {
                        std::fclose(fchk);
                        draft_e2b_dir = cand_dir;
                        use_gpu_s2 = false;      // 100% pure 4-bit S4!
                        pcie_cold_frac = 1.0f;   // 100% Zero-Copy PCIe -> 1-cmdbuf fused verify!
                    }
                }
            }
            if (const char* dk = std::getenv("OROCHI_DUAL_KHOT")) {
                dual_khot = std::atoi(dk);
            } else if (!C.is_moe && model.layers[0].gpu_hot_experts < I) {
                // Automatic VRAM-aware Dual-Brain sizing for ANY Dense model on ANY GPU (0 hardcoded sizes!)
                uint64_t bb_bytes = (uint64_t)model.misc_f32.size() * 4ULL;
                for (int li = 0; li < C.num_hidden_layers; ++li) {
                    const auto& L = model.layers[li];
                    auto msz = [](const S4Matrix& m) -> uint64_t {
                        return (((uint64_t)m.M * (m.K / 2) + 15ULL) & ~15ULL) + s4_scale_bytes(m.M, m.K);
                    };
                    if (L.is_lin) bb_bytes += msz(L.wqkv) + msz(L.wz) + msz(L.wout);
                    else          bb_bytes += msz(L.wq) + msz(L.wk) + (L.k_eq_v ? 0ULL : msz(L.wv)) + msz(L.wo);
                }
                if (const char* gs2 = std::getenv("OROCHI_GPU_S2")) use_gpu_s2 = (std::atoi(gs2) != 0);
                if (use_gpu_s2 && !has_shader_f16) {
                    fprintf(stderr, "[OROCHI WARN] GPU lacks shaderFloat16; disabling GPU S2/S3 overflow shaders (falling back to pure 4-bit S4 / CPU tail).\n");
                    use_gpu_s2 = false;
                }
                uint64_t kv_bytes = kv_vault.active
                    ? KvVault::estimate_vram_bytes(C, kv_vault.hot_cap)
                    : (kv_on_host ? 0ULL : est_kv_bytes_fn(C, max_ctx));
                uint64_t st_bytes = C.has_deltanet ? ((uint64_t)std::max(1, C.n_lin_layers) * (uint64_t)C.lin_nv * 16384ULL * 4ULL) : 0ULL;
                if (use_gpu_s2) {
                    // 16 GiB-first precision planner: maximize exact 4-bit S4 neurons FIRST, then put ONLY the
                    // overflow into 3.25-bpw 3-bit OLS (S3 G/U/D -> S3 G/U + S2 D -> S2 fallback on tight 8 GB cards).
                    bool s3_gu_env = (std::getenv("OROCHI_GPU_S3_GU") != nullptr);
                    bool s3_d_env  = (std::getenv("OROCHI_GPU_S3_D")  != nullptr);
                    gpu_s2_use_s3_gu = s3_gu_env ? (std::atoi(std::getenv("OROCHI_GPU_S3_GU")) != 0) : true;
                    gpu_s2_use_s3_d  = s3_d_env  ? (std::atoi(std::getenv("OROCHI_GPU_S3_D"))  != 0) : gpu_s2_use_s3_gu;
                    cpu_s2_up_s4 = gpu_s2_use_s3_gu;
                    if (const char* cus = std::getenv("OROCHI_CPU_UP_S4")) cpu_s2_up_s4 = (std::atoi(cus) != 0);
                    uint64_t vram_pad_mb = 480ULL;
                    if (const char* vp = std::getenv("OROCHI_VRAM_PAD_MB")) vram_pad_mb = (uint64_t)std::max(128, std::atoi(vp));
                    uint64_t fixed_b = bb_bytes + kv_bytes + st_bytes * 2ULL + vram_pad_mb * 1048576ULL;
                    if (total_vram_bytes > fixed_b) {
                        uint64_t avail_mlp = total_vram_bytes - fixed_b;
                        uint64_t per_n4 = (uint64_t)C.num_hidden_layers * 3ULL * (row_qb + row_sb);
                        uint64_t s2_row_b = (uint64_t)(H / 4) + (uint64_t)(H / 128) * 4ULL;
                        uint64_t s3_row_b = (uint64_t)(H / 128) * 52ULL; // 48B 3-bit + 4B fp16 step/zero
                        uint64_t s2_max_b = std::min<uint64_t>(max_slab_b, 3800ULL * 1048576ULL);
                        uint64_t slab_slack = (avail_mlp > max_slab_b) ? (512ULL * 1048576ULL) : 0ULL;
                        uint64_t eff_mlp = (avail_mlp > slab_slack) ? (avail_mlp - slab_slack) : 0ULL;
                        uint64_t s4_slab_cap = ((uint64_t)MAX_S4_SLABS * max_slab_b > bb_bytes + slab_slack) // [v1.2-platform]
                                             ? ((uint64_t)MAX_S4_SLABS * max_slab_b - bb_bytes - slab_slack) : 0ULL;
                        int max_kh4_slab = (int)(((s4_slab_cap / std::max<uint64_t>(1ULL, per_n4)) / 128ULL) * 128ULL);

                        if ((I % 128 == 0) && (uint64_t)I * per_n4 <= eff_mlp && (uint64_t)I * per_n4 <= s4_slab_cap) {
                            // Full MLP fits in pure 4-bit S4 — route through 4-slab ALL-GPU repacker (0% 3-bit, 0% 2-bit!)
                            dual_khot = 0;
                            auto_allgpu_khot = I;
                            gpu_s2_k_auto = 0;
                            use_gpu_s2 = false;
                            printf("[OROCHI PLAN] VRAM=%.2f/%.2f GiB | ctx=%d | MLP=%d/L: 100%% 4-bit S4 (0%% 3-bit, 0%% 2-bit)\n",
                                   (double)total_vram_bytes / 1073741824.0, (double)raw_vram_bytes / 1073741824.0, max_ctx, I);
                            fflush(stdout);
                        } else {
                            auto calc_per_ovf = [&](bool s3_gu, bool s3_d) -> uint64_t {
                                uint64_t gu = s3_gu ? (2ULL * s3_row_b) : (2ULL * s2_row_b);
                                uint64_t dn = s3_d  ? s3_row_b          : s2_row_b;
                                return (uint64_t)C.num_hidden_layers * (gu + dn);
                            };
                            uint64_t per_n2 = calc_per_ovf(gpu_s2_use_s3_gu, gpu_s2_use_s3_d);
                            // If pure S3 doesn't cover the full MLP, gracefully step down S3-all -> S3-GU+S2-D -> S2-all (unless env-pinned)
                            if (eff_mlp <= (uint64_t)I * per_n2 && !s3_d_env && gpu_s2_use_s3_d) {
                                gpu_s2_use_s3_d = false;
                                per_n2 = calc_per_ovf(gpu_s2_use_s3_gu, gpu_s2_use_s3_d);
                            }
                            if (eff_mlp <= (uint64_t)I * per_n2 && !s3_gu_env && gpu_s2_use_s3_gu) {
                                gpu_s2_use_s3_gu = false;
                                cpu_s2_up_s4 = false;
                                per_n2 = calc_per_ovf(gpu_s2_use_s3_gu, gpu_s2_use_s3_d);
                            }
                            int kh4_hi = std::max(0, std::min(I - 128, max_kh4_slab));
                            int kh4 = 0, kh2 = 0;
                            if (eff_mlp > (uint64_t)I * per_n2 && per_n4 > per_n2) {
                                // Solve kh4 * per_n4 + (I - kh4) * per_n2 <= eff_mlp to MAXIMIZE exact 4-bit S4!
                                uint64_t num = eff_mlp - (uint64_t)I * per_n2;
                                kh4 = (int)(num / (per_n4 - per_n2));
                                kh4 = std::max(1024, std::min(kh4_hi, (kh4 / 128) * 128));
                                // Enforce single-SSBO cap on overflow slab: (I - kh4) * per_n2 <= s2_max_b
                                uint64_t max_kh2_ssbo = s2_max_b / std::max<uint64_t>(1ULL, per_n2);
                                int rem_ovf = I - kh4;
                                if ((uint64_t)rem_ovf > max_kh2_ssbo) {
                                    kh2 = (int)((max_kh2_ssbo / 128ULL) * 128ULL);
                                    // Reclaim any remaining VRAM budget into S4 once overflow SSBO is capped
                                    uint64_t ovf_used = (uint64_t)kh2 * per_n2;
                                    if (eff_mlp > ovf_used) {
                                        int kh4_re = (int)((eff_mlp - ovf_used) / std::max<uint64_t>(1ULL, per_n4));
                                        kh4 = std::max(kh4, std::min(std::min(I - kh2, kh4_hi), (kh4_re / 128) * 128));
                                    }
                                } else {
                                    kh2 = std::max(0, (rem_ovf / 128) * 128);
                                }
                            } else {
                                // Tight VRAM fallback (e.g., 30B+ on 8 GB card): keep 17% S4 hot + fill overflow slab
                                uint64_t s2_budget = std::min<uint64_t>(eff_mlp - (eff_mlp * 17ULL / 100ULL), s2_max_b);
                                uint64_t s4_budget = (eff_mlp > s2_budget) ? (eff_mlp - s2_budget) : (eff_mlp * 17ULL / 100ULL);
                                kh4 = (int)(s4_budget / std::max<uint64_t>(1ULL, per_n4));
                                kh4 = std::max(1024, std::min(kh4_hi, (kh4 / 128) * 128));
                                uint64_t used4 = (uint64_t)kh4 * per_n4;
                                uint64_t rem2  = (eff_mlp > used4) ? std::min<uint64_t>(eff_mlp - used4, s2_max_b) : 0ULL;
                                kh2 = std::max(0, std::min(I - kh4, (int)((rem2 / std::max<uint64_t>(1ULL, per_n2)) / 128ULL) * 128));
                            }
                            if (const char* kh4_env = std::getenv("OROCHI_KHOT_S4")) {
                                kh4 = std::max(1024, std::min(kh4_hi, (std::atoi(kh4_env) / 128) * 128));
                                uint64_t used4 = (uint64_t)kh4 * per_n4;
                                uint64_t rem2  = (eff_mlp > used4) ? std::min<uint64_t>(eff_mlp - used4, s2_max_b) : 0ULL;
                                kh2 = std::max(0, std::min(I - kh4, (int)((rem2 / std::max<uint64_t>(1ULL, per_n2)) / 128ULL) * 128));
                            }
                            // Final safety clamp: kh4 * per_n4 <= s4_slab_cap, kh2 * per_n2 <= s2_max_b, sum <= eff_mlp
                            while (kh4 > 0 && (uint64_t)kh4 * per_n4 > s4_slab_cap) {
                                kh4 = std::max(0, kh4 - 128);
                            }
                            while (kh2 > 0 && (((uint64_t)kh2 * per_n2 > s2_max_b) || ((uint64_t)kh4 * per_n4 + (uint64_t)kh2 * per_n2 > eff_mlp))) {
                                kh2 = std::max(0, kh2 - 128);
                            }
                            if (kh4 > 0 && (kh2 >= 1024 || (kh4 + kh2 == I && kh2 > 0))) {
                                dual_khot = kh4;
                                gpu_s2_k_auto = kh2;
                                const char* ovf_lbl = (gpu_s2_use_s3_gu && gpu_s2_use_s3_d) ? "S3 (3.25b G/U/D)"
                                                    : (gpu_s2_use_s3_gu ? "S3-GU+S2-D (2.92b)" : "S2 (2.25b)");
                                printf("[OROCHI PLAN] VRAM=%.2f/%.2f GiB | ctx=%d | MLP=%d/L: %d S4 (4-bit, %.1f%%) + %d %s (%.1f%%) + %d CPU-tail\n",
                                       (double)total_vram_bytes / 1073741824.0, (double)raw_vram_bytes / 1073741824.0, max_ctx, I,
                                       kh4, 100.0 * kh4 / std::max(1, I),
                                       kh2, ovf_lbl, 100.0 * kh2 / std::max(1, I),
                                       std::max(0, I - kh4 - kh2));
                                fflush(stdout);
                            } else {
                                use_gpu_s2 = false;
                            }
                        }
                    } else {
                        use_gpu_s2 = false;
                    }
                }
                if (!use_gpu_s2 && dual_khot == 0 && auto_allgpu_khot == 0) {
                    bool skip_sh = !draft_e2b_dir.empty();
                    uint64_t sh_all   = skip_sh ? 0ULL : ((uint64_t)C.num_hidden_layers * (uint64_t)I * (uint64_t)(H / 8));
                    uint64_t pad_mb   = !draft_e2b_dir.empty() ? 2200ULL : 520ULL; // Reserve 1.0 GiB for E2B + 1.2 GiB headroom (0 VRAM eviction!)
                    if (const char* vp = std::getenv("OROCHI_VRAM_PAD_MB")) pad_mb = (uint64_t)std::max(128, std::atoi(vp));
                    uint64_t fixed_b  = bb_bytes + kv_bytes + st_bytes * 2ULL + sh_all + pad_mb * 1048576ULL;
                    if (total_vram_bytes > fixed_b) {
                        uint64_t per_n4_only = (uint64_t)C.num_hidden_layers * 3ULL * (row_qb + row_sb);
                        uint64_t per_n = (uint64_t)C.num_hidden_layers * (3ULL * (row_qb + row_sb) - (skip_sh ? 0ULL : (uint64_t)(H / 8)));
                        uint64_t s4_slack = (total_vram_bytes - fixed_b > max_slab_b) ? (512ULL * 1048576ULL) : 0ULL;
                        uint64_t s4_slab_cap = ((uint64_t)MAX_S4_SLABS * max_slab_b > bb_bytes + s4_slack) // [v1.2-platform]
                                             ? ((uint64_t)MAX_S4_SLABS * max_slab_b - bb_bytes - s4_slack) : 0ULL;
                        int max_kh_slab = (int)(((s4_slab_cap / std::max<uint64_t>(1ULL, per_n4_only)) / 128ULL) * 128ULL);
                        int auto_kh = (int)((total_vram_bytes - fixed_b) / std::max<uint64_t>(1ULL, per_n));
                        auto_kh = std::min(auto_kh, max_kh_slab);
                        auto_kh = std::max(1024, std::min(I - 128, (auto_kh / 128) * 128));
                        while (auto_kh > 0 && (uint64_t)auto_kh * per_n4_only > s4_slab_cap) auto_kh = std::max(0, auto_kh - 128);
                        if (auto_kh > 0) {
                            dual_khot = auto_kh;
                            printf("[OROCHI DUAL-BRAIN] Pure 4-bit S4 auto-fitted: %d/%d hot S4/L + %d PCIe/CPU (%.2f/%.2f GiB VRAM, ctx=%d%s)\n",
                                   auto_kh, I, I - auto_kh,
                                   (double)total_vram_bytes / 1073741824.0, (double)raw_vram_bytes / 1073741824.0, max_ctx,
                                   !draft_e2b_dir.empty() ? ", +1.05 GiB E2B draft" : "");
                            fflush(stdout);
                        }
                    }
                }
            }
            if (dual_khot > 0 && hm_in.empty() && !meta_dir.empty()) {
                std::string cached_hm = meta_dir + "/heatmap_universal.bin";
                if (FILE* f = std::fopen(cached_hm.c_str(), "rb")) {
                    hm_in.resize((size_t)C.num_hidden_layers * I);
                    size_t nr = std::fread(hm_in.data(), sizeof(float), hm_in.size(), f);
                    std::fclose(f);
                    if (nr != hm_in.size()) hm_in.clear();
                    else { printf("[OROCHI HEATMAP] Loaded cached %s\n", cached_hm.c_str()); fflush(stdout); }
                }
            }
            int dual_adapt = (gpu_s2_k_auto > 0) ? 0 : 1;
            if (const char* da = std::getenv("OROCHI_DUAL_ADAPT")) dual_adapt = std::atoi(da);
            if (dual_khot > 0 && hm_in.empty()) {
                // Model-agnostic analytical weight salience (0.15s, ZERO external heatmap file required!):
                // scores every neuron r by ||W_gate[r]||_2 * ||W_up[r]||_2 (combined with ||W_down[:, r]||_2 below!)
                hm_in.assign((size_t)C.num_hidden_layers * I, 1.0f);
                int nb128_a = H >> 7;
                auto op_a = [&](int sid) -> const uint8_t* { return model.gpu_slab_ptr(sid); };
                pool.run([&](int tid, int nt) {
                    for (int li = tid; li < C.num_hidden_layers; li += nt) {
                        const auto& L = model.layers[li];
                        int okh = L.gpu_hot_experts;
                        const uint8_t* og_s  = op_a(L.wgate.slab_id) + L.wgate.off_s;
                        const uint8_t* ou_s  = op_a(L.wup.slab_id)   + L.wup.off_s;
                        const uint8_t* ocu_s = model.cpu_slab.data() + L.cpu_cold_up.off_s;
                        float* hl = hm_in.data() + (size_t)li * I;
                        for (int r = 0; r < I; ++r) {
                            const uint16_t* gs = (const uint16_t*)(og_s + (size_t)r * row_sb);
                            const uint16_t* us = (const uint16_t*)((r < okh) ? (ou_s + (size_t)r * row_sb) : (ocu_s + (size_t)(r - okh) * row_sb));
                            float sg = 0.0f, su = 0.0f;
                            for (int b = 0; b < nb128_a; ++b) {
                                float fg = fp16_to_f32(gs[b]); sg += fg * fg;
                                float fu = fp16_to_f32(us[b]); su += fu * fu;
                            }
                            hl[r] = std::sqrt((sg / (float)nb128_a + 1e-12f) * (su / (float)nb128_a + 1e-12f));
                        }
                    }
                });
                // Quiet: internal placement metrics computed without external files
            }
            if (dual_khot > 0 && !hm_in.empty()) {
                auto t_dp0 = std::chrono::steady_clock::now();
                int base_kh = std::min(I - 128, (dual_khot / 128) * 128);
                auto old_ptr_pre = [&](int sid) -> const uint8_t* { return model.gpu_slab_ptr(sid); };

                // Precompute true residual-stream neuron importance rscore[li][r] = hl[r] * ||W_down[:, r]||_2 (RMS of S4 scales)
                int nb128 = H >> 7;
                std::vector<std::vector<float>> rscore_all(C.num_hidden_layers, std::vector<float>(I, 0.0f));
                std::vector<std::vector<int>> perm_all(C.num_hidden_layers, std::vector<int>(I, 0));
                pool.run([&](int tid, int nt) {
                    for (int li = tid; li < C.num_hidden_layers; li += nt) {
                        const auto& L = model.layers[li];
                        int okh = L.gpu_hot_experts;
                        const float* hl = hm_in.data() + (size_t)li * I;
                        const uint8_t* od_s = old_ptr_pre(L.wdown.slab_id) + L.wdown.off_s;
                        const uint8_t* ocd_s = model.cpu_slab.data() + L.cpu_cold_downT.off_s;
                        for (int r = 0; r < I; ++r) {
                            const uint16_t* srs = (const uint16_t*)((r < okh) ? (od_s + (size_t)r * row_sb) : (ocd_s + (size_t)(r - okh) * row_sb));
                            float sd = 0.0f;
                            for (int b = 0; b < nb128; ++b) { float fd = fp16_to_f32(srs[b]); sd += fd * fd; }
                            rscore_all[li][r] = hl[r] * std::sqrt(sd / (float)nb128 + 1e-12f);
                            perm_all[li][r] = r;
                        }
                        std::sort(perm_all[li].begin(), perm_all[li].end(), [&](int a, int b){ return rscore_all[li][a] > rscore_all[li][b]; });
                    }
                });

                // Adaptive Per-Layer L2-Energy GPU VRAM Allocation (same total VRAM budget = L * base_kh!)
                std::vector<int> layer_kh(C.num_hidden_layers, base_kh);
                if (dual_adapt > 0) {
                    int min_kh = std::max(1024, std::min(base_kh, base_kh - 1536));
                    int max_kh = std::min(I - 1024, std::max(base_kh + 1536, 11264));
                    std::vector<std::vector<double>> s2_cum(C.num_hidden_layers);
                    std::vector<double> tot2(C.num_hidden_layers, 1e-12);
                    for (int li = 0; li < C.num_hidden_layers; ++li) {
                        s2_cum[li].resize(I + 1, 0.0);
                        for (int r = 0; r < I; ++r) {
                            double v = (double)rscore_all[li][perm_all[li][r]];
                            s2_cum[li][r + 1] = s2_cum[li][r] + v * v;
                        }
                        tot2[li] = std::max(1e-12, s2_cum[li][I]);
                        layer_kh[li] = min_kh;
                    }
                    int rem_blk = (C.num_hidden_layers * base_kh - C.num_hidden_layers * min_kh) / 128;
                    for (int step_b = 0; step_b < rem_blk; ++step_b) {
                        int best_l = -1; double best_g = -1.0;
                        for (int li = 0; li < C.num_hidden_layers; ++li) {
                            int k = layer_kh[li];
                            if (k + 128 > max_kh) continue;
                            double g = (s2_cum[li][k + 128] - s2_cum[li][k]) / tot2[li];
                            if (g > best_g) { best_g = g; best_l = li; }
                        }
                        if (best_l < 0) break;
                        layer_kh[best_l] += 128;
                    }
                }

                const uint64_t MAX_SLAB = max_slab_b;
                std::vector<uint64_t> cur_slabs; // [v1.2-platform] Dynamic multi-slab Dual-Brain repack
                uint64_t curc = 0;
                std::vector<ByteSlab> nslabs;
                ByteSlab ncpu;
                struct CopyPlan { S4Matrix* mat; int old_slab; uint64_t old_q, old_s; uint64_t qb, sb; };
                std::vector<CopyPlan> bb_copies;
                auto alloc_new = [&](int M, int K, S4Matrix& dst) {
                    dst.M = M; dst.K = K; dst.fmt = FMT_S4;
                    uint64_t qb = ((uint64_t)M * (K / 2) + 15ULL) & ~15ULL;
                    uint64_t sb = s4_scale_bytes(M, K);
                    uint64_t tot = qb + sb;
                    for (size_t s = 0; s < cur_slabs.size(); ++s) {
                        if (cur_slabs[s] + tot <= MAX_SLAB) {
                            dst.slab_id = (int)s; dst.off_q = cur_slabs[s]; dst.off_s = cur_slabs[s] + qb; cur_slabs[s] += tot;
                            return;
                        }
                    }
                    if ((int)cur_slabs.size() < MAX_S4_SLABS && tot <= MAX_SLAB) {
                        dst.slab_id = (int)cur_slabs.size(); dst.off_q = 0; dst.off_s = qb; cur_slabs.push_back(tot);
                        return;
                    }
                    fprintf(stderr, "[OROCHI ERR] Dual-Brain repack overflowed %d GPU slabs (need %llu B, MAX_SLAB=%llu B)\n",
                            MAX_S4_SLABS, (unsigned long long)tot, (unsigned long long)MAX_SLAB);
                    std::exit(1);
                };
                auto plan_bb = [&](S4Matrix& m) {
                    uint64_t qb = ((uint64_t)m.M * (m.K / 2) + 15ULL) & ~15ULL;
                    uint64_t sb = s4_scale_bytes(m.M, m.K);
                    CopyPlan cp{&m, m.slab_id, m.off_q, m.off_s, qb, sb};
                    alloc_new(m.M, m.K, m);
                    bb_copies.push_back(cp);
                };
                std::vector<S4Matrix> old_g(C.num_hidden_layers), old_u(C.num_hidden_layers), old_d(C.num_hidden_layers);
                std::vector<S4Matrix> old_cu(C.num_hidden_layers), old_cd(C.num_hidden_layers);
                std::vector<int> old_kh(C.num_hidden_layers, 0);
                dual_cold_gate.resize(C.num_hidden_layers);
                stp_trace.resize(C.num_hidden_layers);
                cold_prior.resize(C.num_hidden_layers);
                cold_hm.resize(C.num_hidden_layers);
                dual_cold_layer_off.resize(C.num_hidden_layers);
                dual_cold_ud_off.resize(C.num_hidden_layers);
                simhash_pool_l.resize(C.num_hidden_layers);
                simhash_off_u4.resize(C.num_hidden_layers);

                // Single contiguous 7,936 B interleaved cold neuron block [W_gate | W_up | W_downT] -> 1 TLB entry/neuron!
                cold_off_gs = row_qb;
                cold_off_uq = (row_qb + row_sb + 15ULL) & ~15ULL;
                cold_off_us = cold_off_uq + row_qb;
                cold_off_dq = (cold_off_us + row_sb + 15ULL) & ~15ULL;
                cold_off_ds = cold_off_dq + row_qb;
                cold_neuron_stride = (cold_off_ds + row_sb + 63ULL) & ~63ULL;
                cold_gate_stride = cold_neuron_stride;
                cold_ud_stride = cold_neuron_stride;

                // Compute remaining cold L2 energy fraction per layer -> drives BOTH Adaptive K_COLD & Adaptive SimHash pool!
                std::vector<double> rem_e(C.num_hidden_layers, 1.0);
                double sum_rem = 0.0;
                for (int li = 0; li < C.num_hidden_layers; ++li) {
                    int lkh = layer_kh[li];
                    double tot2 = 1e-12, cold2 = 0.0;
                    for (int r = 0; r < I; ++r) {
                        double v = (double)rscore_all[li][perm_all[li][r]];
                        tot2 += v * v;
                        if (r >= lkh) cold2 += v * v;
                    }
                    rem_e[li] = std::pow(cold2 / tot2 + 0.02, 0.75);
                    sum_rem += rem_e[li];
                }
                layer_kcold_w.assign(C.num_hidden_layers, 1.0f);
                double avg_rem = sum_rem / std::max(1, C.num_hidden_layers);
                for (int li = 0; li < C.num_hidden_layers; ++li) {
                    float w = (float)(rem_e[li] / avg_rem);
                    if (li < 2 || li >= C.num_hidden_layers - 2) w *= 1.45f; // Model-agnostic boundary layer boost
                    layer_kcold_w[li] = std::max(0.45f, std::min(1.85f, w));
                }
                double wsum = 0.0; for (float w : layer_kcold_w) wsum += w;
                float wnorm = (float)C.num_hidden_layers / (float)std::max(1e-6, wsum);
                for (float& w : layer_kcold_w) w *= wnorm;

                cold_gmean.resize(C.num_hidden_layers);
                hot_wdown_T_host.resize(C.num_hidden_layers);
                hot_drms.resize(C.num_hidden_layers);
                cur_salience.resize(C.num_hidden_layers);
                prompt_hm.assign(C.num_hidden_layers, std::vector<float>(I, 0.0f));
                dual_brain_active = true;
                uint32_t cur_sh_u4 = 0;
                uint32_t n_u4_row = (uint32_t)(H >> 7);
                int min_lkh = I, max_lkh = 0;
                int min_sp = I, max_sp = 0;
                for (int li = 0; li < C.num_hidden_layers; ++li) {
                    auto& L = model.layers[li];
                    if (L.is_lin) { plan_bb(L.wqkv); plan_bb(L.wz); plan_bb(L.wout); }
                    else          { plan_bb(L.wq);   plan_bb(L.wk); if (!L.k_eq_v) plan_bb(L.wv); plan_bb(L.wo); }
                    old_g[li] = L.wgate; old_u[li] = L.wup; old_d[li] = L.wdown;
                    old_cu[li] = L.cpu_cold_up; old_cd[li] = L.cpu_cold_downT;
                    old_kh[li] = L.gpu_hot_experts;
                    int lkh = layer_kh[li];
                    int lkc = I - lkh;
                    if (lkh < min_lkh) min_lkh = lkh;
                    if (lkh > max_lkh) max_lkh = lkh;
                    alloc_new(lkh, H, L.wgate);
                    alloc_new(lkh, H, L.wup);
                    alloc_new(H, lkh, L.wdown);
                    dual_cold_layer_off[li] = curc;
                    dual_cold_ud_off[li] = curc;
                    curc += (uint64_t)lkc * (uint64_t)cold_neuron_stride;
                    dual_cold_gate[li] = S4Matrix{}; L.cpu_cold_up = S4Matrix{}; L.cpu_cold_downT = S4Matrix{};
                    L.gpu_hot_experts = lkh;
                    L.gpu_exp_slab = 3;
                    L.mlp_on_gpu = true;
                    stp_trace[li].assign(lkc, 0.0f);
                    cold_prior[li].assign(lkc, 1.0f);
                    cold_gmean[li].assign(lkc, 0.014f);
                    cold_drms[li].assign(lkc, 1.0f);
                    int sp_target = (int)std::lrintf(4096.0f * layer_kcold_w[li]);
                    int sh_full = 1; if (const char* sf = std::getenv("OROCHI_SIMHASH_FULL")) sh_full = std::atoi(sf);
                    int sp = (gpu_s2_k_auto > 0 || !draft_e2b_dir.empty()) ? 0 : (sh_full ? lkc : std::max(2048, std::min(lkc, std::min(6144, sp_target))));
                    sp = (sp / 16) * 16;
                    if (sp < min_sp) min_sp = sp;
                    if (sp > max_sp) max_sp = sp;
                    simhash_pool_l[li] = sp;
                    simhash_off_u4[li] = cur_sh_u4;
                    cur_sh_u4 += (uint32_t)sp * n_u4_row;
                }
                simhash_host.assign((size_t)cur_sh_u4 * 4ULL, 0u);
                has_simhash_gpu = (cur_sh_u4 > 0);
                if (cur_slabs.empty()) cur_slabs.push_back(0);
                nslabs.resize(cur_slabs.size());
                for (size_t s = 0; s < cur_slabs.size(); ++s)
                    nslabs[s].resize(std::max<uint64_t>(256, cur_slabs[s]));
                ncpu.resize(std::max<uint64_t>(256, curc));
                auto old_ptr = [&](int sid) -> const uint8_t* { return model.gpu_slab_ptr(sid); };
                auto new_ptr = [&](int sid) -> uint8_t* { return nslabs[sid].data(); };
                for (const auto& cp : bb_copies) {
                    const uint8_t* os = old_ptr(cp.old_slab);
                    uint8_t* ns = new_ptr(cp.mat->slab_id);
                    std::memcpy(ns + cp.mat->off_q, os + cp.old_q, cp.qb);
                    std::memcpy(ns + cp.mat->off_s, os + cp.old_s, cp.sb);
                }
                // Precompute suffix minimum offsets per old slab so we can MADV_DONTNEED consumed pages
                // chunk-by-chunk as nslabs/ncpu demand-page in (cuts 30B+ peak RAM by ~11 GiB on 32 GB hosts!).
                const int n_old_s4 = model.num_s4_slabs();
                const int n_old_tot = n_old_s4 + 1;
                std::vector<std::vector<uint64_t>> suf_min(C.num_hidden_layers + 1, std::vector<uint64_t>(n_old_tot, 0));
                {
                    auto slab_idx = [n_old_s4](int sid) -> int { return (sid >= 0 && sid < n_old_s4) ? sid : n_old_s4; };
                    for (int s = 0; s < n_old_s4; ++s) suf_min[C.num_hidden_layers][s] = model.gpu_slabs[s].size();
                    suf_min[C.num_hidden_layers][n_old_s4] = model.cpu_slab.size();
                    for (int li = C.num_hidden_layers - 1; li >= 0; --li) {
                        suf_min[li] = suf_min[li + 1];
                        auto upd = [&](const S4Matrix& m) {
                            if (m.M <= 0 || m.K <= 0) return;
                            int s = slab_idx(m.slab_id);
                            uint64_t lo = std::min(m.off_q, m.off_s);
                            if (lo < suf_min[li][s]) suf_min[li][s] = lo;
                        };
                        upd(old_g[li]); upd(old_u[li]); upd(old_d[li]); upd(old_cu[li]); upd(old_cd[li]);
                    }
                }
                std::vector<uint64_t> released_end(n_old_tot, 0);
                const int CHUNK_L = 8;
                for (int li_base = 0; li_base < C.num_hidden_layers; li_base += CHUNK_L) {
                int li_end = std::min(C.num_hidden_layers, li_base + CHUNK_L);
                pool.run([&](int tid, int nt) {
                    static constexpr int SH[8] = {0, 16, 4, 20, 8, 24, 12, 28};
                    for (int li = li_base + tid; li < li_end; li += nt) {
                        const auto& L = model.layers[li];
                        int okh = old_kh[li];
                        int lkh = layer_kh[li];
                        int lkc = I - lkh;
                        int sp  = simhash_pool_l[li];
                        const auto& perm = perm_all[li];
                        const auto& rsc  = rscore_all[li];

                        const uint8_t* og_q = old_ptr(old_g[li].slab_id) + old_g[li].off_q;
                        const uint8_t* og_s = old_ptr(old_g[li].slab_id) + old_g[li].off_s;
                        const uint8_t* ou_q = old_ptr(old_u[li].slab_id) + old_u[li].off_q;
                        const uint8_t* ou_s = old_ptr(old_u[li].slab_id) + old_u[li].off_s;
                        const uint8_t* od_q = old_ptr(old_d[li].slab_id) + old_d[li].off_q;
                        const uint8_t* od_s = old_ptr(old_d[li].slab_id) + old_d[li].off_s;
                        const uint8_t* ocu_q = model.cpu_slab.data() + old_cu[li].off_q;
                        const uint8_t* ocu_s = model.cpu_slab.data() + old_cu[li].off_s;
                        const uint8_t* ocd_q = model.cpu_slab.data() + old_cd[li].off_q;
                        const uint8_t* ocd_s = model.cpu_slab.data() + old_cd[li].off_s;

                        uint8_t* ng_q  = new_ptr(L.wgate.slab_id) + L.wgate.off_q;
                        uint8_t* ng_s  = new_ptr(L.wgate.slab_id) + L.wgate.off_s;
                        uint8_t* nu_q  = new_ptr(L.wup.slab_id)   + L.wup.off_q;
                        uint8_t* nu_s  = new_ptr(L.wup.slab_id)   + L.wup.off_s;
                        uint8_t* nd_q  = new_ptr(L.wdown.slab_id) + L.wdown.off_q;
                        uint8_t* nd_s  = new_ptr(L.wdown.slab_id) + L.wdown.off_s;
                        uint8_t* ncl_g  = ncpu.data() + dual_cold_layer_off[li];
                        uint8_t* ncl_ud = ncpu.data() + dual_cold_ud_off[li];

                        for (int r = 0; r < I; ++r) {
                            int src = perm[r];
                            const uint8_t* suq = (src < okh) ? (ou_q + (size_t)src * row_qb) : (ocu_q + (size_t)(src - okh) * row_qb);
                            const uint8_t* sus = (src < okh) ? (ou_s + (size_t)src * row_sb) : (ocu_s + (size_t)(src - okh) * row_sb);
                            const uint8_t* sdq = (src < okh) ? (od_q + (size_t)src * row_qb) : (ocd_q + (size_t)(src - okh) * row_qb);
                            const uint8_t* sds = (src < okh) ? (od_s + (size_t)src * row_sb) : (ocd_s + (size_t)(src - okh) * row_sb);
                            if (r == 0) {
                                if (gpu_s2_k_auto <= 0) hot_wdown_T_host[li].resize((size_t)lkh * (row_qb + row_sb));
                                hot_drms[li].resize(lkh);
                                cur_salience[li].resize(I);
                            }
                            cur_salience[li][r] = rsc[src];
                            if (r < lkh) {
                                std::memcpy(ng_q + (size_t)r * row_qb, og_q + (size_t)src * row_qb, row_qb);
                                std::memcpy(ng_s + (size_t)r * row_sb, og_s + (size_t)src * row_sb, row_sb);
                                std::memcpy(nu_q + (size_t)r * row_qb, suq, row_qb);
                                std::memcpy(nu_s + (size_t)r * row_sb, sus, row_sb);
                                if (!hot_wdown_T_host[li].empty()) {
                                    uint8_t* hdt = hot_wdown_T_host[li].data() + (size_t)r * (row_qb + row_sb);
                                    std::memcpy(hdt,          sdq, row_qb);
                                    std::memcpy(hdt + row_qb, sds, row_sb);
                                }
                                const uint16_t* drp = (const uint16_t*)sds;
                                float sd2 = 0.0f; for (int b = 0; b < nb128; ++b) { float fd = fp16_to_f32(drp[b]); sd2 += fd * fd; }
                                hot_drms[li][r] = std::sqrt(sd2 / (float)nb128 + 1e-12f);
                            } else {
                                int cj = r - lkh;
                                uint8_t* ngp = ncl_g  + (size_t)cj * cold_gate_stride;
                                uint8_t* nud = ncl_ud + (size_t)cj * cold_ud_stride;
                                std::memcpy(ngp,               og_q + (size_t)src * row_qb, row_qb);
                                std::memcpy(ngp + cold_off_gs, og_s + (size_t)src * row_sb, row_sb);
                                std::memcpy(nud + cold_off_uq, suq, row_qb);
                                std::memcpy(nud + cold_off_us, sus, row_sb);
                                std::memcpy(nud + cold_off_dq, sdq, row_qb);
                                std::memcpy(nud + cold_off_ds, sds, row_sb);
                            }
                        }

                        // Tiled row-major repack of GPU hot W_down [H, lkh] -> 388 GB/s gemv_s4_off!
                        {
                            std::vector<float> dtile((size_t)128 * lkh);
                            uint32_t* nd_q32 = (uint32_t*)nd_q;
                            uint16_t* nd_s16 = (uint16_t*)nd_s;
                            size_t d_sstr = s4_row_s16_stride(lkh);
                            int d_ng128 = lkh >> 7;
                            for (int b = 0; b < nb128; ++b) {
                                for (int r = 0; r < lkh; ++r) {
                                    int src = perm[r];
                                    const uint32_t* srq = (const uint32_t*)((src < okh) ? (od_q + (size_t)src * row_qb) : (ocd_q + (size_t)(src - okh) * row_qb));
                                    const uint16_t* srs = (const uint16_t*)((src < okh) ? (od_s + (size_t)src * row_sb) : (ocd_s + (size_t)(src - okh) * row_sb));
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
                        }

                        // Build cold_hm prior + 1-bit SimHash + cold_prior (grms * urms * drms)
                        cold_hm[li].resize(lkc);
                        double hsum = 0.0;
                        for (int j = 0; j < lkc; ++j) { float v = rsc[perm[lkh + j]]; cold_hm[li][j] = v; hsum += v; }
                        float hmean = (float)(hsum / std::max(1, lkc)) + 1e-6f;
                        for (int j = 0; j < lkc; ++j) cold_hm[li][j] = std::sqrt(cold_hm[li][j] / hmean + 0.05f);

                        size_t w32_per_row = (size_t)(H >> 5);
                        uint32_t* sh_layer = simhash_host.data() + (size_t)simhash_off_u4[li] * 4ULL;
                        for (int j = 0; j < lkc; ++j) {
                            const uint8_t*  ngp = ncl_g  + (size_t)j * cold_gate_stride;
                            const uint8_t*  nud = ncl_ud + (size_t)j * cold_ud_stride;
                            const uint32_t* rq = (const uint32_t*)ngp;
                            const uint16_t* gr = (const uint16_t*)(ngp + cold_off_gs);
                            const uint16_t* ur = (const uint16_t*)(nud + cold_off_us);
                            const uint16_t* dr = (const uint16_t*)(nud + cold_off_ds);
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
                                        int wi = u >> 2;
                                        int bo = (u & 3) << 3;
                                        for (int k = 0; k < 8; ++k) {
                                            int qv = (int)((w >> SH[k]) & 0xFu) - 8;
                                            if (qv >= 0) bits[wi] |= (1u << (bo + k));
                                            blk_abs += (qv >= 0) ? qv : -qv;
                                        }
                                    }
                                    abs_g_sum += (double)blk_abs * (double)fg;
                                    dst_w[b * 4 + 0] = bits[0];
                                    dst_w[b * 4 + 1] = bits[1];
                                    dst_w[b * 4 + 2] = bits[2];
                                    dst_w[b * 4 + 3] = bits[3];
                                }
                            }
                            float inv_n = 1.0f / (float)nb128;
                            cold_gmean[li][j] = (dst_w && abs_g_sum > 0.0) ? (float)(abs_g_sum / (double)H) : 0.014f;
                            float dr_v = std::sqrt(sd_s * inv_n + 1e-12f);
                            cold_drms[li][j]  = dr_v;
                            cold_prior[li][j] = std::sqrt(su_s * inv_n + 1e-12f) * dr_v;
                        }
                    }
                });
#ifndef _WIN32
                {
                    for (int s = 0; s < n_old_tot; ++s) {
                        ByteSlab* sp = (s < n_old_s4) ? &model.gpu_slabs[s] : &model.cpu_slab;
                        uint64_t lim = suf_min[li_end][s];
                        if (lim > released_end[s] + 4096ULL && sp->data()) {
                            uintptr_t base = (uintptr_t)sp->data();
                            uintptr_t a = (base + released_end[s] + 4095ULL) & ~(uintptr_t)4095ULL;
                            uintptr_t b = (base + lim) & ~(uintptr_t)4095ULL;
                            if (b > a) madvise((void*)a, (size_t)(b - a), MADV_DONTNEED);
                            released_end[s] = lim;
                        }
                    }
                }
#endif
                }
                model.gpu_slabs.swap(nslabs); nslabs.clear();
                model.cpu_slab.swap(ncpu);    ncpu.clear();
                double dp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dp0).count();
                (void)min_lkh; (void)max_lkh; (void)base_kh; (void)min_sp; (void)max_sp;
                printf("[OROCHI DUAL-BRAIN] Packed GPU+RAM layout in %.1f ms\n", dp_ms);
                fflush(stdout);
                hm_in.clear();
            }

            // Optional ALL-GPU Heat-Map Repacker (OROCHI_ALLGPU_KHOT=7680..8576):
            // Supports non-uniform per-layer allocation (sparse edge layers L00..L07 & L56..L63 vs dense core L08..L55!),
            // true residual-stream ranking (hm[r] * ||W_down[:, r]||_2), and optional energy-preserving MLP scale!
            int allgpu_khot = auto_allgpu_khot;
            if (const char* agk = std::getenv("OROCHI_ALLGPU_KHOT")) allgpu_khot = std::atoi(agk);
            if (allgpu_khot > 0 && hm_in.empty()) hm_in.assign((size_t)C.num_hidden_layers * I, 1.0f);
            int allgpu_nonunif = 0;
            if (const char* nu = std::getenv("OROCHI_NONUNIF")) allgpu_nonunif = std::atoi(nu);
            float mlp_comp_pow = 0.0f;
            if (const char* mc = std::getenv("OROCHI_MLP_COMP")) mlp_comp_pow = (float)std::atof(mc);
            layer_mlp_scale.assign(C.num_hidden_layers, 1.0f);
            if (allgpu_khot > 0 && !hm_in.empty()) {
                auto t_rp0 = std::chrono::steady_clock::now();
                int base_kh = std::min(I, (allgpu_khot / 128) * 128);
                std::vector<int> layer_kh(C.num_hidden_layers, base_kh);
                if (allgpu_nonunif > 0 && C.num_hidden_layers >= 32) {
                    // Sparse edge layers (first 8 & last 8 = 25% of layers) donate neurons to dense core layers (75% of layers)!
                    int edge_kh = std::max(2048, ((base_kh - allgpu_nonunif * 3) / 128) * 128);
                    int core_kh = std::min(I, ((base_kh + allgpu_nonunif) / 128) * 128);
                    for (int li = 0; li < C.num_hidden_layers; ++li) {
                        bool is_edge = (li < 8 || li >= C.num_hidden_layers - 8);
                        layer_kh[li] = is_edge ? edge_kh : core_kh;
                    }
                }
                const uint64_t MAX_SLAB = max_slab_b;
                std::vector<uint64_t> cur_slabs; // [v1.2-platform] Dynamic multi-slab ALL-GPU repack
                std::vector<ByteSlab> nslabs;
                struct CopyPlan { S4Matrix* mat; int old_slab; uint64_t old_q, old_s; uint64_t qb, sb; };
                std::vector<CopyPlan> bb_copies;
                auto alloc_new = [&](int M, int K, S4Matrix& dst) {
                    dst.M = M; dst.K = K; dst.fmt = FMT_S4;
                    uint64_t qb = ((uint64_t)M * (K / 2) + 15ULL) & ~15ULL;
                    uint64_t sb = s4_scale_bytes(M, K);
                    uint64_t tot = qb + sb;
                    for (size_t s = 0; s < cur_slabs.size(); ++s) {
                        if (cur_slabs[s] + tot <= MAX_SLAB) {
                            dst.slab_id = (int)s; dst.off_q = cur_slabs[s]; dst.off_s = cur_slabs[s] + qb; cur_slabs[s] += tot;
                            return;
                        }
                    }
                    if ((int)cur_slabs.size() < MAX_S4_SLABS && tot <= MAX_SLAB) {
                        dst.slab_id = (int)cur_slabs.size(); dst.off_q = 0; dst.off_s = qb; cur_slabs.push_back(tot);
                        return;
                    }
                    fprintf(stderr, "[OROCHI ERR] ALL-GPU repack overflowed %d GPU slabs (need %llu B, MAX_SLAB=%llu B)\n",
                            MAX_S4_SLABS, (unsigned long long)tot, (unsigned long long)MAX_SLAB);
                    std::exit(1);
                };
                auto plan_bb = [&](S4Matrix& m) {
                    uint64_t qb = ((uint64_t)m.M * (m.K / 2) + 15ULL) & ~15ULL;
                    uint64_t sb = s4_scale_bytes(m.M, m.K);
                    CopyPlan cp{&m, m.slab_id, m.off_q, m.off_s, qb, sb};
                    alloc_new(m.M, m.K, m);
                    bb_copies.push_back(cp);
                };
                std::vector<S4Matrix> old_g(C.num_hidden_layers), old_u(C.num_hidden_layers), old_d(C.num_hidden_layers);
                std::vector<int> old_kh(C.num_hidden_layers, 0);
                for (int li = 0; li < C.num_hidden_layers; ++li) {
                    auto& L = model.layers[li];
                    if (L.is_lin) { plan_bb(L.wqkv); plan_bb(L.wz); plan_bb(L.wout); }
                    else          { plan_bb(L.wq);   plan_bb(L.wk); if (!L.k_eq_v) plan_bb(L.wv); plan_bb(L.wo); }
                    old_g[li] = L.wgate; old_u[li] = L.wup; old_d[li] = L.wdown;
                    old_kh[li] = L.gpu_hot_experts;
                    int lkh = layer_kh[li];
                    alloc_new(lkh, H, L.wgate);
                    alloc_new(lkh, H, L.wup);
                    alloc_new(H, lkh, L.wdown);
                    L.gpu_hot_experts = lkh;
                    L.gpu_exp_slab = (lkh == I && allgpu_nonunif == 0) ? 0 : 1;
                    L.mlp_on_gpu = true;
                }
                if (cur_slabs.empty()) cur_slabs.push_back(0);
                nslabs.resize(cur_slabs.size());
                for (size_t s = 0; s < cur_slabs.size(); ++s)
                    nslabs[s].resize(std::max<uint64_t>(256, cur_slabs[s]));
                auto old_ptr = [&](int sid) -> const uint8_t* { return model.gpu_slab_ptr(sid); };
                auto new_ptr = [&](int sid) -> uint8_t* { return nslabs[sid].data(); };
                for (const auto& cp : bb_copies) {
                    const uint8_t* os = old_ptr(cp.old_slab);
                    uint8_t* ns = new_ptr(cp.mat->slab_id);
                    std::memcpy(ns + cp.mat->off_q, os + cp.old_q, cp.qb);
                    std::memcpy(ns + cp.mat->off_s, os + cp.old_s, cp.sb);
                }
                int ng128 = H >> 7;
                pool.run([&](int tid, int nt) {
                    std::vector<int> perm(I);
                    std::vector<float> rscore(I);
                    for (int li = tid; li < C.num_hidden_layers; li += nt) {
                        const auto& L = model.layers[li];
                        int lkh = layer_kh[li];
                        int okh = old_kh[li];
                        const float* hl = hm_in.data() + (size_t)li * I;
                        const uint8_t* og_q = old_ptr(old_g[li].slab_id) + old_g[li].off_q;
                        const uint8_t* og_s = old_ptr(old_g[li].slab_id) + old_g[li].off_s;
                        const uint8_t* ou_q = old_ptr(old_u[li].slab_id) + old_u[li].off_q;
                        const uint8_t* ou_s = old_ptr(old_u[li].slab_id) + old_u[li].off_s;
                        const uint8_t* od_q = old_ptr(old_d[li].slab_id) + old_d[li].off_q;
                        const uint8_t* od_s = old_ptr(old_d[li].slab_id) + old_d[li].off_s;
                        const uint8_t* cu_q = model.cpu_slab.data() + L.cpu_cold_up.off_q;
                        const uint8_t* cu_s = model.cpu_slab.data() + L.cpu_cold_up.off_s;
                        const uint8_t* cd_q = model.cpu_slab.data() + L.cpu_cold_downT.off_q;
                        const uint8_t* cd_s = model.cpu_slab.data() + L.cpu_cold_downT.off_s;

                        // Rank by TRUE residual-stream impact: hm[r] * ||W_down[:, r]||_2!
                        double tot_e2 = 0.0;
                        for (int r = 0; r < I; ++r) {
                            const uint16_t* dr = (r < okh) ? ((const uint16_t*)od_s + (size_t)r * s_str)
                                                           : ((const uint16_t*)cd_s + (size_t)(r - okh) * s_str);
                            float sd = 0.0f;
                            for (int g = 0; g < ng128; ++g) { float f = fp16_to_f32(dr[g]); sd += f * f; }
                            float sc = hl[r] * std::sqrt(sd / (float)ng128);
                            rscore[r] = sc;
                            tot_e2 += (double)sc * sc;
                            perm[r] = r;
                        }
                        std::partial_sort(perm.begin(), perm.begin() + lkh, perm.end(), [&](int a, int b){ return rscore[a] > rscore[b]; });
                        if (mlp_comp_pow > 0.0f && tot_e2 > 1e-12) {
                            double keep_e2 = 0.0;
                            for (int r = 0; r < lkh; ++r) { double v = rscore[perm[r]]; keep_e2 += v * v; }
                            double frac = std::max(0.5, keep_e2 / tot_e2);
                            layer_mlp_scale[li] = std::min(1.18f, (float)std::pow(1.0 / frac, (double)mlp_comp_pow));
                        }

                        uint8_t* ng_q = new_ptr(L.wgate.slab_id) + L.wgate.off_q;
                        uint8_t* ng_s = new_ptr(L.wgate.slab_id) + L.wgate.off_s;
                        uint8_t* nu_q = new_ptr(L.wup.slab_id)   + L.wup.off_q;
                        uint8_t* nu_s = new_ptr(L.wup.slab_id)   + L.wup.off_s;
                        uint8_t* nd_q = new_ptr(L.wdown.slab_id) + L.wdown.off_q;
                        uint8_t* nd_s = new_ptr(L.wdown.slab_id) + L.wdown.off_s;
                        for (int r = 0; r < lkh; ++r) {
                            int src = perm[r];
                            std::memcpy(ng_q + (size_t)r * row_qb, og_q + (size_t)src * row_qb, row_qb);
                            std::memcpy(ng_s + (size_t)r * row_sb, og_s + (size_t)src * row_sb, row_sb);
                            if (src < okh) {
                                std::memcpy(nu_q + (size_t)r * row_qb, ou_q + (size_t)src * row_qb, row_qb);
                                std::memcpy(nu_s + (size_t)r * row_sb, ou_s + (size_t)src * row_sb, row_sb);
                            } else {
                                int cj = src - okh;
                                std::memcpy(nu_q + (size_t)r * row_qb, cu_q + (size_t)cj * row_qb, row_qb);
                                std::memcpy(nu_s + (size_t)r * row_sb, cu_s + (size_t)cj * row_sb, row_sb);
                            }
                        }
                        static constexpr int SH_RM[8] = {0, 16, 4, 20, 8, 24, 12, 28};
                        std::vector<float> dtile((size_t)128 * lkh);
                        uint32_t* nd_q32 = (uint32_t*)nd_q;
                        uint16_t* nd_s16 = (uint16_t*)nd_s;
                        size_t d_sstr = s4_row_s16_stride(lkh);
                        int d_ng128 = lkh >> 7;
                        for (int b = 0; b < ng128; ++b) {
                            for (int r = 0; r < lkh; ++r) {
                                int src = perm[r];
                                const uint32_t* srq = (const uint32_t*)((src < okh) ? (od_q + (size_t)src * row_qb) : (cd_q + (size_t)(src - okh) * row_qb));
                                const uint16_t* srs = (const uint16_t*)((src < okh) ? (od_s + (size_t)src * row_sb) : (cd_s + (size_t)(src - okh) * row_sb));
                                float sc = fp16_to_f32(srs[b]);
                                const uint32_t* bq = srq + (size_t)b * 16ULL;
                                for (int u = 0; u < 16; ++u) {
                                    uint32_t w = bq[u];
                                    for (int k = 0; k < 8; ++k)
                                        dtile[(size_t)(u * 8 + k) * lkh + r] = (float)((int)((w >> SH_RM[k]) & 0xFu) - 8) * sc;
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
                    }
                });
                model.gpu_slabs.swap(nslabs); nslabs.clear();
                model.cpu_slab.clear();
                double rp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rp0).count();
                printf("[OROCHI ALL-GPU HEATMAP] Packed edge=%d / core=%d (avg %d/%d = %.1f%%) FULL 4-bit S4 neurons/L into %.2f GiB GPU VRAM (%d slabs) in %.1f ms! (comp=%.2f)\n",
                       layer_kh[0], layer_kh[C.num_hidden_layers / 2], base_kh, I, 100.0 * base_kh / I,
                       (double)model.total_s4_bytes() / 1073741824.0, model.num_s4_slabs(), rp_ms, mlp_comp_pow);
                fflush(stdout);
                hm_in.clear(); // already applied
            }

            if (!hm_in.empty()) {
                auto t_hm0 = std::chrono::steady_clock::now();
                pool.run([&](int tid, int nt) {
                    std::vector<uint8_t> tmp_gq((size_t)I * row_qb), tmp_gs((size_t)I * row_sb);
                    std::vector<uint8_t> tmp_uq((size_t)I * row_qb), tmp_us((size_t)I * row_sb);
                    std::vector<uint8_t> tmp_dq((size_t)I * row_qb), tmp_ds((size_t)I * row_sb);
                    std::vector<int> perm(I);
                    for (int li = tid; li < C.num_hidden_layers; li += nt) {
                        const auto& L = model.layers[li];
                        if (!(L.mlp_on_gpu && L.gpu_exp_slab == 2)) continue;
                        int kh = L.gpu_hot_experts, kc = I - kh;
                        const float* hl = hm_in.data() + (size_t)li * I;
                        for (int r = 0; r < I; ++r) perm[r] = r;
                        std::sort(perm.begin(), perm.end(), [&](int a, int b){ return hl[a] > hl[b]; });

                        uint8_t* sg_slab = model.gpu_slab_ptr(L.wgate.slab_id);
                        uint8_t* su_slab = model.gpu_slab_ptr(L.wup.slab_id);
                        uint8_t* sd_slab = model.gpu_slab_ptr(L.wdown.slab_id);
                        uint8_t* cg_q = sg_slab + L.wgate.off_q; uint8_t* cg_s = sg_slab + L.wgate.off_s;
                        uint8_t* hu_q = su_slab + L.wup.off_q;   uint8_t* hu_s = su_slab + L.wup.off_s;
                        uint8_t* hd_q = sd_slab + L.wdown.off_q; uint8_t* hd_s = sd_slab + L.wdown.off_s;
                        uint8_t* cu_q = model.cpu_slab.data() + L.cpu_cold_up.off_q;
                        uint8_t* cu_s = model.cpu_slab.data() + L.cpu_cold_up.off_s;
                        uint8_t* cd_q = model.cpu_slab.data() + L.cpu_cold_downT.off_q;
                        uint8_t* cd_s = model.cpu_slab.data() + L.cpu_cold_downT.off_s;

                        for (int nr_i = 0; nr_i < I; ++nr_i) {
                            int old_r = perm[nr_i];
                            std::memcpy(tmp_gq.data() + (size_t)nr_i * row_qb, cg_q + (size_t)old_r * row_qb, row_qb);
                            std::memcpy(tmp_gs.data() + (size_t)nr_i * row_sb, cg_s + (size_t)old_r * row_sb, row_sb);
                            if (old_r < kh) {
                                std::memcpy(tmp_uq.data() + (size_t)nr_i * row_qb, hu_q + (size_t)old_r * row_qb, row_qb);
                                std::memcpy(tmp_us.data() + (size_t)nr_i * row_sb, hu_s + (size_t)old_r * row_sb, row_sb);
                                std::memcpy(tmp_dq.data() + (size_t)nr_i * row_qb, hd_q + (size_t)old_r * row_qb, row_qb);
                                std::memcpy(tmp_ds.data() + (size_t)nr_i * row_sb, hd_s + (size_t)old_r * row_sb, row_sb);
                            } else {
                                int cj = old_r - kh;
                                std::memcpy(tmp_uq.data() + (size_t)nr_i * row_qb, cu_q + (size_t)cj * row_qb, row_qb);
                                std::memcpy(tmp_us.data() + (size_t)nr_i * row_sb, cu_s + (size_t)cj * row_sb, row_sb);
                                std::memcpy(tmp_dq.data() + (size_t)nr_i * row_qb, cd_q + (size_t)cj * row_qb, row_qb);
                                std::memcpy(tmp_ds.data() + (size_t)nr_i * row_sb, cd_s + (size_t)cj * row_sb, row_sb);
                            }
                        }
                        std::memcpy(cg_q, tmp_gq.data(), (size_t)I * row_qb);
                        std::memcpy(cg_s, tmp_gs.data(), (size_t)I * row_sb);
                        std::memcpy(hu_q, tmp_uq.data(), (size_t)kh * row_qb);
                        std::memcpy(hu_s, tmp_us.data(), (size_t)kh * row_sb);
                        std::memcpy(hd_q, tmp_dq.data(), (size_t)kh * row_qb);
                        std::memcpy(hd_s, tmp_ds.data(), (size_t)kh * row_sb);
                        std::memcpy(cu_q, tmp_uq.data() + (size_t)kh * row_qb, (size_t)kc * row_qb);
                        std::memcpy(cu_s, tmp_us.data() + (size_t)kh * row_sb, (size_t)kc * row_sb);
                        std::memcpy(cd_q, tmp_dq.data() + (size_t)kh * row_qb, (size_t)kc * row_qb);
                        std::memcpy(cd_s, tmp_ds.data() + (size_t)kh * row_sb, (size_t)kc * row_sb);

                        cold_hm[li].resize(kc);
                        double hsum = 0.0;
                        for (int j = 0; j < kc; ++j) { float v = hl[perm[kh + j]]; cold_hm[li][j] = v; hsum += v; }
                        float hmean = (float)(hsum / std::max(1, kc)) + 1e-6f;
                        for (int j = 0; j < kc; ++j) cold_hm[li][j] = std::sqrt(cold_hm[li][j] / hmean + 0.05f);
                    }
                });
                double hm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hm0).count();
                printf("[OROCHI HEATMAP] Promoted real Heat-Map top-%d hot neurons/L onto GPU VRAM in %.1f ms (100%% 4-bit S4!)\n",
                       model.layers[0].gpu_hot_experts, hm_ms);
                fflush(stdout);
            }

            // Compute model-agnostic cold neuron weight salience (u_rms * d_rms) from S4 scales (<50 ms!)
            int ng128 = H >> 7;
            pool.run([&](int tid, int nt) {
                for (int li = tid; li < C.num_hidden_layers; li += nt) {
                    const auto& L = model.layers[li];
                    if (!(L.mlp_on_gpu && L.gpu_exp_slab == 2)) continue;
                    int kc = I - L.gpu_hot_experts;
                    cold_prior[li].resize(kc);
                    cold_drms[li].resize(kc);
                    const uint16_t* us = (const uint16_t*)(model.cpu_slab.data() + L.cpu_cold_up.off_s);
                    const uint16_t* ds = (const uint16_t*)(model.cpu_slab.data() + L.cpu_cold_downT.off_s);
                    for (int j = 0; j < kc; ++j) {
                        const uint16_t* ur = us + (size_t)j * s_str;
                        const uint16_t* dr = ds + (size_t)j * s_str;
                        float su = 0.0f, sd = 0.0f;
                        for (int g = 0; g < ng128; ++g) {
                            float fu = fp16_to_f32(ur[g]); su += fu * fu;
                            float fd = fp16_to_f32(dr[g]); sd += fd * fd;
                        }
                        float urms = std::sqrt(su / (float)ng128);
                        float drms = std::sqrt(sd / (float)ng128);
                        cold_drms[li][j]  = drms;
                        cold_prior[li][j] = urms * drms;
                    }
                }
            });
        }

        if (!model.cpu_slab.empty()) {
            madvise(model.cpu_slab.data(), model.cpu_slab.size(), MADV_HUGEPAGE);
        }
        // [v1.2-platform] Upload strictly the n_s4_slabs actually allocated (direct UMA memcpy on iGPU!).
        if (model.gpu_slabs.empty()) { model.gpu_slabs.resize(1); model.gpu_slabs[0].resize(256); }
        n_s4_slabs = model.num_s4_slabs();
        b_slabs.assign(n_s4_slabs, VkBuf{});
        for (int s = 0; s < n_s4_slabs; ++s) {
            uint64_t ssz = std::max<uint64_t>(256, model.gpu_slabs[s].size());
            if (model.gpu_slabs[s].empty()) model.gpu_slabs[s].resize(256);
            b_slabs[s] = make_weight_buf(ssz, S);
            upload_chunked(b_slabs[s], model.gpu_slabs[s].data(), model.gpu_slabs[s].size());
        }
        if (!dual_brain_active || gpu_s2_k_auto > 0) {
            for (auto& sl : model.gpu_slabs) sl.clear();
        }
        s8_active = (model.s8_slab.size() > 0);
        if (s8_active) {
            b_slab_s8 = make_weight_buf(model.s8_slab.size(), S);
            upload_chunked(b_slab_s8, model.s8_slab.data(), model.s8_slab.size());
            printf("[OROCHI S8] Planar 8-bit S8 backbone slab uploaded: %.2f MiB VRAM (lossless Q8_0 precision!)\n",
                   (double)model.s8_slab.size() / 1048576.0);
            fflush(stdout);
            model.s8_slab.clear();
        } else {
            b_slab_s8 = make_buf(256, S, DL);
        }

        b_misc = make_weight_buf((std::max<size_t>(256, model.misc_f32.size() * 4) + 15ULL) & ~15ULL, S);
        b_simhash = make_buf(std::max<size_t>(256, simhash_host.size() * 4), S, DL);
        if (!simhash_host.empty()) {
            upload_chunked(b_simhash, simhash_host.data(), simhash_host.size() * 4);
            std::vector<uint32_t>().swap(simhash_host);
        }
        upload_chunked(b_misc, model.misc_f32.data(), model.misc_f32.size() * 4);
        if (const char* fw = std::getenv("OROCHI_S2_FWHT")) s2_use_fwht = (std::atoi(fw) != 0);
        if (const char* ffw = std::getenv("OROCHI_S2_FULL_FWHT")) s2_use_full_fwht = (std::atoi(ffw) != 0);
        if (!s2_use_fwht) s2_use_full_fwht = false;
        // 3-Tier GPU-First: build Tier-2 GPU 2-bit OLS slab (b_slab_s2) + Tier-3 CPU 2-bit tail!
        if (dual_brain_active && gpu_s2_k_auto > 0) {
            build_gpu_s2_and_tail(S, DL);
        } else {
            b_slab_s2 = make_buf(256, S, DL);
            b_s2_inv_s = make_buf(256, S, DL);
        }

        const bool mtp_active_plan = model.mtp.present && !kv_vault.active && !mtp_disabled && mtp_draft_max > 0; // [v1.2-mtp]
        static_assert((uint32_t)MAX_PREFILL_B <= KvVault::SWA_RING_PAD, "KvVault::SWA_RING_PAD must cover MAX_PREFILL_B");
        const uint32_t full_kv_slots = kv_vault.active ? kv_vault.hot_cap : (uint32_t)max_ctx;
        const int mtp_d_ov   = mtp_active_plan ? model.mtp.layer.head_dim : 0;
        const int mtp_nkv_ov = mtp_active_plan ? model.mtp.layer.n_kv     : 0;
        // Nemotron-H has only 6 NoPE attention layers (no QK-norm); 4-bit KV degrades exact retrieval.
        // Auto-activate lossless 8-bit S8 KV (Q8_K32, 34 u32/head) whenever SSBO & VRAM budget fit.
        kv_s8_active = false;
        if (C.is_nemotron_h && !kv_vault.active && !std::getenv("OROCHI_KV_S4")) {
            bool all_d128 = true;
            for (int li = 0; li < C.num_hidden_layers; ++li)
                if (C.has_kv_cache_layer(li) && C.layer_head_dim(li) != 128) { all_d128 = false; break; }
            if (all_d128) {
                const KvVault::KvLayerLayout s8_try = KvVault::build_kv_layer_layout(
                    C, full_kv_slots, mtp_active_plan, max_ssbo, mtp_d_ov, mtp_nkv_ov, true);
                if (!s8_try.u32_overflow && !s8_try.ssbo_overflow) {
                    if (kv_on_host) {
                        kv_s8_active = true;
                    } else {
                        uint64_t live_raw = 0, live_avail = 0;
                        query_vram_budget(live_raw, live_avail);
                        uint64_t vram_cur_b = (uint64_t)(vram_used_gib * 1073741824.0);
                        uint64_t cap_free_b = (total_vram_bytes > vram_cur_b) ? (total_vram_bytes - vram_cur_b) : 0ULL;
                        uint64_t free_b = std::min(live_avail, cap_free_b);
                        if (free_b >= s8_try.total_kv_bytes + (320ULL << 20)) kv_s8_active = true;
                    }
                }
            }
        }
        const KvVault::KvLayerLayout kv_lay = KvVault::build_kv_layer_layout(
            C, full_kv_slots, mtp_active_plan, max_ssbo, mtp_d_ov, mtp_nkv_ov, kv_s8_active);
        if (kv_lay.u32_overflow || kv_lay.ssbo_overflow) {
            fprintf(stderr, "[OROCHI ERR] KV cache layout overflow (tot_u32=%llu, per_buf=%.1f MiB, max_ssbo=%.1f MiB, ctx=%d)!\n",
                    (unsigned long long)kv_lay.total_u32, (double)kv_lay.per_buf_bytes / 1048576.0,
                    (double)max_ssbo / 1048576.0, max_ctx);
            return false;
        }
        kv_layer_base_u32  = kv_lay.base_u32;
        kv_layer_max_slots = kv_lay.max_slots;
        uint64_t kv_sz = kv_lay.per_buf_bytes;
        b_kcache = kv_on_host ? make_host_pinned_buf(kv_sz, S) : make_buf(kv_sz, S, DL);
        b_vcache = kv_on_host ? make_host_pinned_buf(kv_sz, S) : make_buf(kv_sz, S, DL);
        if (kv_vault.active) {
            kv_vault.init_layers(C, kv_layer_base_u32, kv_layer_max_slots, kv_s8_active);
            // Staging buffer sized for full-layer flush_chunk OR single-layer recall_top_k * page_size
            uint64_t stg_sz = kv_vault.staging_bytes_required();
            kv_vault.b_stg_k = make_host_cached_buf(stg_sz, S);
            kv_vault.b_stg_v = make_host_cached_buf(stg_sz, S);
            kv_vault.b_q_rb  = make_host_cached_buf((VkDeviceSize)q_dim * 4ULL, S);
            printf("[OROCHI KV-VAULT] Tiered VRAM Hot Window (%u tok = %.1f MiB VRAM) + %ubit CPU Vault (%u tok/pg) + Exact AVX2 Top-%u Recall (ctx=%d · stride=%u)\n",
                   kv_vault.hot_limit, (double)(kv_sz * 2ULL) / 1048576.0,
                   kv_vault.v_bits, kv_vault.page_size, kv_vault.recall_top_k, max_ctx, kv_vault.recall_stride);
        } else {
            printf("[OROCHI KV-CACHE] %s KV: ctx=%d -> %.2f GiB (%s)\n",
                   kv_s8_active ? "8-bit S8 (Q8_K32)" : "4-bit S4",
                   max_ctx, (double)(kv_sz * 2ULL) / 1073741824.0,
                   kv_on_host ? "Zero-Copy Host-Mapped PCIe · 0.00 GiB VRAM stolen from weights!" : "100% GPU VRAM Resident");
        }
        fflush(stdout);
        uint64_t state_sz = 256ULL;
        uint64_t conv_sz  = 256ULL;
        if (C.has_deltanet) {
            state_sz = (uint64_t)C.n_lin_layers * C.lin_nv * 128ULL * 128ULL * 4ULL;
            conv_sz  = (uint64_t)C.n_lin_layers * lin_c * C.lin_conv * 4ULL;
        } else if (C.has_mamba2 && C.n_mamba2_layers > 0) {
            state_sz = (uint64_t)C.n_mamba2_layers * (uint64_t)C.mamba_n_head *
                       (uint64_t)C.mamba_head_dim * (uint64_t)C.mamba_d_state * 4ULL;
            conv_sz  = (uint64_t)C.n_mamba2_layers * (uint64_t)m2_conv_dim * 4ULL * 4ULL;
        }
        b_state      = make_buf(state_sz, S, DL);
        b_conv       = make_buf(conv_sz,  S, DL);
        if (C.has_mamba2) {
            begin_cmd();
            vkCmdFillBuffer(cmd, b_state.buf, 0, b_state.size, 0);
            vkCmdFillBuffer(cmd, b_conv.buf,  0, b_conv.size,  0);
            submit_and_wait();
        }
        if (!ngram_spec_enabled && std::getenv("OROCHI_NGRAM_SPEC") && std::atoi(std::getenv("OROCHI_NGRAM_SPEC")) != 0)
            ngram_spec_enabled = true;
        bool all_mlps_gpu = (!dual_brain_active && !C.is_moe && !gpu_s2_active);
        if (all_mlps_gpu) {
            for (int li = 0; li < C.num_hidden_layers; ++li)
                if (!model.layers[li].mlp_on_gpu || model.layers[li].gpu_exp_slab != 0) { all_mlps_gpu = false; break; }
        }
        all_gpu_batch_active = all_mlps_gpu;
        const bool need_spec_save = ngram_spec_enabled || mtp_active_plan; // [v1.2-mtp]
        const bool need_dn_snap = (dual_brain_active || (need_spec_save && (all_gpu_batch_active || C.is_moe))) && C.has_deltanet;
        b_state_snap = make_buf(need_dn_snap ? state_sz : 256ULL, S, DL);
        b_conv_snap  = make_buf(need_dn_snap ? conv_sz  : 256ULL, S, DL);

        b_x        = make_buf(H * 4, S, DL);
        b_xn       = make_buf(H * 4, S, DL);
        b_xn_rot   = make_buf(H * 4, S, DL);
        b_xn_rot_b = make_buf((size_t)MAX_SPEC_B * H * 4, S, DL);
        b_q        = make_buf(q_proj_out * 4, S, DL);
        b_k        = make_buf(kv_dim * 4, S, DL);
        b_v        = make_buf(kv_dim * 4, S, DL);
        b_qrot     = make_buf(q_dim * 4, S, DL);
        b_qkv      = make_buf((size_t)qkv_buf_dim * 4ULL, S, DL);
        b_qkv_act  = make_buf((size_t)qkv_act_dim * 4ULL, S, DL);
        b_z        = make_buf(lin_vdim * 4, S, DL);
        b_aout     = make_buf(aout_dim * 4, S, DL);
        b_attn_split = make_buf(std::max<size_t>(256, (size_t)C.num_attention_heads * (size_t)MAX_ATTN_SPLITS * ((size_t)C.max_head_dim() + 2ULL) * 4ULL), S, DL);
        b_sub      = make_buf(H * 4, S, DL);
        b_gate     = make_buf(C.moe_non_gated ? 256ULL : ((size_t)I * 4ULL), S, DL);
        b_up       = make_buf(I * 4, S, DL);
        b_h        = make_buf(I * 4, S, DL);
        if (need_spec_save && (all_gpu_batch_active || C.is_moe) && C.has_deltanet && C.n_lin_layers > 0) { // [v1.2-mtp]
            b_xn_lin_save  = make_buf((size_t)C.n_lin_layers * (size_t)MAX_NGRAM_B * H * 4ULL, S, DL);
            b_qkv_lin_save = make_buf((size_t)C.n_lin_layers * (size_t)MAX_NGRAM_B * lin_c * 4ULL, S, DL);
            b_z_lin_save   = make_buf((size_t)C.n_lin_layers * (size_t)MAX_NGRAM_B * lin_vdim * 4ULL, S, DL);
        }
        // [v1.2-turbo] Runtime MoE prefill batch cap (default 128 on >=12 GiB VRAM, 64 on <12 GiB or SWA models)
        bool any_swa_layer = false;
        for (int li = 0; li < C.num_hidden_layers; ++li)
            if (C.is_sliding_layer(li)) { any_swa_layer = true; break; }
        moe_prefill_b = (C.is_moe && !any_swa_layer && total_vram_bytes >= 12ULL * 1024ULL * 1024ULL * 1024ULL)
            ? ((C.is_nemotron_h && !is_igpu) ? 256 : 128) : 64;
        if (C.is_moe && !any_swa_layer) {
            if (const char* mpb = std::getenv("OROCHI_MOE_PREFILL_B"))
                moe_prefill_b = std::max(32, std::min(MAX_MOE_PREFILL_B, std::atoi(mpb)));
        }
        const size_t batch_cap = C.is_moe ? (size_t)moe_prefill_b : (all_gpu_batch_active ? (size_t)MAX_PREFILL_B : (size_t)MAX_SPEC_B);
        if (C.is_moe) {
            printf("[OROCHI MOE PREFILL] B_cap=%d (env OROCHI_MOE_PREFILL_B, max=%d, swa=%d)\n",
                   moe_prefill_b, MAX_MOE_PREFILL_B, (int)any_swa_layer);
            fflush(stdout);
        }
        size_t io_floats = std::max<size_t>((size_t)H * (batch_cap * 2 + 4), (size_t)H + (size_t)std::max(I, C.num_experts) + 64);
        b_io       = make_host_pinned_buf(io_floats * 4, S);
        // Dedicated small HOST_CACHED readback buffer (~90 KB) for 300x faster GPU->CPU readback (no WC stalls!)
        b_rb       = make_host_cached_buf((io_floats + (size_t)I) * 4, S);

        int moe_tk = std::max(1, C.num_experts_per_tok);
        int moe_mi = std::max(1, C.moe_intermediate_size);
        b_egate = make_buf((C.is_moe && !C.moe_non_gated) ? ((size_t)moe_tk * moe_mi * 4) : 256ULL, S, DL);
        b_eup   = make_buf(C.is_moe ? ((size_t)moe_tk * moe_mi * 4) : 256ULL, S, DL);
        b_eh    = make_buf(C.is_moe ? ((size_t)moe_tk * moe_mi * 4) : 256ULL, S, DL);
        b_eout  = make_buf(C.is_moe ? ((size_t)moe_tk * H * 4)      : 256ULL, S, DL);

        // [v1.2-platform] Full 4-bit S4 pipelines strictly for allocated slabs 0..n_s4_slabs-1 (zero descriptor waste!)
        for (int s = 0; s < n_s4_slabs; ++s) {
            const VkBuf& sb = b_slabs[s];
            p_sl_q[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_xn, b_q}, 32, true);
            p_sl_k[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_xn, b_k}, 32, true);
            p_sl_v[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_xn, b_v}, 32, true);
            p_sl_o[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_aout, b_sub}, 32, true);
            p_sl_g[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_xn, b_gate}, 32, true);
            p_sl_u[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_xn, b_up}, 32, true);
            p_sl_d[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_h, b_sub}, 32, true);
            p_sl_dt[s]  = make_pipe_mem(gemv_s4_trans_off_spv, gemv_s4_trans_off_spv_len, {sb, sb, b_h, b_sub}, 24, false);
            p_sl_qkv[s] = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_xn, b_qkv}, 32, true);
            p_sl_z[s]   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_xn, b_z}, 32, true);
        }
        {
            bool used_gu[MAX_S4_SLABS][MAX_S4_SLABS]{};
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                const auto& L = model.layers[li];
                if (!C.is_moe && L.mlp_on_gpu && L.wgate.M > 0 && L.wup.M > 0 &&
                    L.wgate.M == L.wup.M && L.wgate.K == L.wup.K && (L.wgate.K % 128 == 0) &&
                    valid_s4_slab(L.wgate.slab_id) && valid_s4_slab(L.wup.slab_id))
                    used_gu[L.wgate.slab_id][L.wup.slab_id] = true;
            }
            for (int gs = 0; gs < n_s4_slabs; ++gs)
                for (int us = 0; us < n_s4_slabs; ++us)
                    if (used_gu[gs][us])
                        p_sl_gu_act[gs][us] = make_pipe_mem(gemv_s4_gu_act_spv, gemv_s4_gu_act_spv_len,
                                                            {b_slabs[gs], b_slabs[gs], b_slabs[us], b_slabs[us], b_xn, b_h}, 28, true);
        }
        p_s0_q = p_sl_q[0]; p_s0_k = p_sl_k[0]; p_s0_v = p_sl_v[0]; p_s0_o = p_sl_o[0];
        p_s0_g = p_sl_g[0]; p_s0_u = p_sl_u[0]; p_s0_d = p_sl_d[0]; p_s0_dt = p_sl_dt[0];
        p_s0_qkv = p_sl_qkv[0]; p_s0_z = p_sl_z[0];
        p_s1_q = p_sl_q[1]; p_s1_k = p_sl_k[1]; p_s1_v = p_sl_v[1]; p_s1_o = p_sl_o[1];
        p_s1_g = p_sl_g[1]; p_s1_u = p_sl_u[1]; p_s1_d = p_sl_d[1]; p_s1_dt = p_sl_dt[1];
        p_s1_qkv = p_sl_qkv[1]; p_s1_z = p_sl_z[1];

        idx_top_pools = (C.has_sparse_indexer && C.indexer_compress_ratio > 0) ? std::max(1, C.indexer_top_k / C.indexer_compress_ratio) : 0;
        b_idx_sel = make_buf(idx_top_pools > 0 ? (batch_cap * (size_t)(1 + idx_top_pools) * 4ULL) : 256ULL, S, DL);
        b_mrope_pos = make_buf(std::max<size_t>(16ULL, batch_cap * 16ULL), S, DL); // [v2.0-vision]

        p_rmsnorm     = make_pipe_mem(rmsnorm_spv, rmsnorm_spv_len, {b_x, b_misc, b_xn}, 16, false);
        p_rmsnorm_sub = make_pipe_mem(rmsnorm_spv, rmsnorm_spv_len, {b_sub, b_misc, b_xn}, 16, false);
        p_rmsnorm_f   = make_pipe_mem(rmsnorm_fused_spv, rmsnorm_fused_spv_len, {b_x, b_sub, b_misc, b_xn}, 32, true);
        p_attn        = make_pipe_mem(attn_gqa_step_spv, attn_gqa_step_spv_len, {b_q, b_k, b_v, b_misc, b_qrot, b_kcache, b_vcache, b_aout, b_attn_split, b_idx_sel}, 96, true); // [v2.0-vision]
        p_conv1d      = make_pipe_mem(conv1d_silu_spv, conv1d_silu_spv_len, {b_qkv, b_misc, b_conv, b_qkv_act}, 12, false);
        p_deltanet    = make_pipe_mem(deltanet_off_spv, deltanet_off_spv_len, {b_state, b_qkv_act, b_z, b_xn, b_misc, b_aout}, 44, false);
        if (C.has_mamba2 || C.use_relu2) {
            if (C.has_mamba2) {
                p_mamba2_step = make_pipe_mem(mamba2_step_spv, mamba2_step_spv_len,
                                              {b_state, b_conv, b_qkv, b_qkv_act, b_misc, b_aout}, 72, true);
            }
            if (C.use_relu2) {
                p_relu2_sh = make_pipe_mem(relu2_moe_ops_spv, relu2_moe_ops_spv_len,
                                           {b_up, b_misc, b_h, b_idx_sel}, 32, false);
                if (C.is_moe) {
                    p_relu2_e = make_pipe_mem(relu2_moe_ops_spv, relu2_moe_ops_spv_len,
                                              {b_eup, b_misc, b_eh, b_idx_sel}, 32, false);
                }
            }
        }
        p_swiglu      = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_gate, b_up, b_h}, 16, false);
        p_add_sub     = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_sub, b_sub, b_x}, 16, false);
        p_add_xn      = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_xn, b_xn, b_x}, 16, false);
        p_add_io      = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_io, b_io, b_x}, 16, false);
        p_add_io_sub  = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_io, b_io, b_sub}, 16, false);
        p_scale_x     = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_x, b_x, b_x}, 16, false);
        p_simhash     = make_pipe_mem(simhash_1b_gate_spv, simhash_1b_gate_spv_len, {b_simhash, b_xn, b_gate}, 16, true);

        if (dual_brain_active || all_gpu_batch_active || C.is_moe) {
            max_hot_kh = (all_gpu_batch_active || C.is_moe) ? std::max(I, std::max(C.shared_expert_intermediate_size, C.moe_intermediate_size)) : 0;
            for (int li = 0; li < C.num_hidden_layers; ++li)
                if (model.layers[li].gpu_hot_experts > max_hot_kh) max_hot_kh = model.layers[li].gpu_hot_experts;
            max_hot_kh = std::max(128, max_hot_kh);
            b_x_b    = make_buf(batch_cap * H * 4, S, DL);
            b_xn_b   = make_buf(batch_cap * H * 4, S, DL);
            b_q_b    = make_buf(batch_cap * q_proj_out * 4, S, DL);
            b_k_b    = make_buf(batch_cap * kv_dim * 4, S, DL);
            b_v_b    = make_buf(batch_cap * kv_dim * 4, S, DL);
            b_qrot_b = make_buf(batch_cap * q_dim * 4, S, DL);
            b_qkv_b  = make_buf(batch_cap * (size_t)qkv_buf_dim * 4ULL, S, DL);
            b_qkv_act_b = make_buf(batch_cap * (size_t)qkv_act_dim * 4ULL, S, DL);
            b_z_b    = make_buf(batch_cap * lin_vdim * 4, S, DL);
            b_aout_b = make_buf(batch_cap * aout_dim * 4, S, DL);
            b_sub_b  = make_buf(batch_cap * H * 4, S, DL);
            b_gate_b = make_buf(C.moe_non_gated ? 256ULL : (batch_cap * (size_t)max_hot_kh * 4ULL), S, DL);
            b_up_b   = make_buf(batch_cap * max_hot_kh * 4, S, DL);
            b_h_b    = make_buf(batch_cap * max_hot_kh * 4, S, DL);

            for (int s = 0; s < n_s4_slabs; ++s) {
                const VkBuf& sb = b_slabs[s];
                p_bl_q[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_xn_b,   b_q_b},    32, true);
                p_bl_k[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_xn_b,   b_k_b},    32, true);
                p_bl_v[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_xn_b,   b_v_b},    32, true);
                p_bl_o[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_aout_b, b_sub_b},  32, true);
                p_bl_g[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_xn_b,   b_gate_b}, 32, true);
                p_bl_u[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_xn_b,   b_up_b},   32, true);
                p_bl_d[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_h_b,    b_sub_b},  32, true);
                p_bl_qkv[s] = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_xn_b,   b_qkv_b},  32, true);
                p_bl_z[s]   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_xn_b,   b_z_b},    32, true);
            }
            tiled_gemm_active = has_shader_f16 && (H % 128 == 0);
            if (tiled_gemm_active) {
                for (int s = 0; s < n_s4_slabs; ++s) {
                    const VkBuf& sb = b_slabs[s];
                    p_bl_t_q[s]   = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {sb, sb, b_xn_b,   b_q_b},    32, false);
                    p_bl_t_k[s]   = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {sb, sb, b_xn_b,   b_k_b},    32, false);
                    p_bl_t_v[s]   = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {sb, sb, b_xn_b,   b_v_b},    32, false);
                    p_bl_t_o[s]   = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {sb, sb, b_aout_b, b_sub_b},  32, false);
                    p_bl_t_g[s]   = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {sb, sb, b_xn_b,   b_gate_b}, 32, false);
                    p_bl_t_u[s]   = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {sb, sb, b_xn_b,   b_up_b},   32, false);
                    p_bl_t_d[s]   = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {sb, sb, b_h_b,    b_sub_b},  32, false);
                    p_bl_t_qkv[s] = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {sb, sb, b_xn_b,   b_qkv_b},  32, false);
                    p_bl_t_z[s]   = make_pipe_mem(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len, {sb, sb, b_xn_b,   b_z_b},    32, false);
                }
            }
            const bool nh_skip_idp = C.is_nemotron_h && !std::getenv("OROCHI_NEMOTRON_IDP");
            idp_gemm_active = has_int_dot_4x8_signed && !std::getenv("OROCHI_NO_IDP") && !nh_skip_idp && (H % 128 == 0);
            if (idp_gemm_active) {
                int max_k_idp = std::max({H, max_hot_kh, (int)aout_dim});
                if (C.has_hc)  max_k_idp = std::max({max_k_idp, C.hc_width(), (C.hc_low_rank + 127) & ~127}); // [v1.2-turbo]
                if (C.has_ple) max_k_idp = std::max(max_k_idp, C.ple_num_heads * C.ple_dim);                // [v1.2-turbo]
                max_k_idp = ((max_k_idp + 127) / 128) * 128;
                b_xq_b    = make_buf(batch_cap * (size_t)max_k_idp, S, DL);
                b_xs_b    = make_buf(batch_cap * (size_t)(max_k_idp >> 5) * 4ULL, S, DL);
                p_qx_xn   = make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_xn_b,   b_xq_b, b_xs_b}, 16, false);
                p_qx_aout = make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_aout_b, b_xq_b, b_xs_b}, 16, false);
                p_qx_h    = make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_h_b,    b_xq_b, b_xs_b}, 16, false);
                for (int s = 0; s < n_s4_slabs; ++s) {
                    const VkBuf& sb = b_slabs[s];
                    p_bl_i_q[s]   = make_pipe_mem(gemm_s4_idp_spv, gemm_s4_idp_spv_len, {sb, sb, b_xq_b, b_xs_b, b_q_b},    32, false);
                    p_bl_i_k[s]   = make_pipe_mem(gemm_s4_idp_spv, gemm_s4_idp_spv_len, {sb, sb, b_xq_b, b_xs_b, b_k_b},    32, false);
                    p_bl_i_v[s]   = make_pipe_mem(gemm_s4_idp_spv, gemm_s4_idp_spv_len, {sb, sb, b_xq_b, b_xs_b, b_v_b},    32, false);
                    p_bl_i_o[s]   = make_pipe_mem(gemm_s4_idp_spv, gemm_s4_idp_spv_len, {sb, sb, b_xq_b, b_xs_b, b_sub_b},  32, false);
                    p_bl_i_g[s]   = make_pipe_mem(gemm_s4_idp_spv, gemm_s4_idp_spv_len, {sb, sb, b_xq_b, b_xs_b, b_gate_b}, 32, false);
                    p_bl_i_u[s]   = make_pipe_mem(gemm_s4_idp_spv, gemm_s4_idp_spv_len, {sb, sb, b_xq_b, b_xs_b, b_up_b},   32, false);
                    p_bl_i_d[s]   = make_pipe_mem(gemm_s4_idp_spv, gemm_s4_idp_spv_len, {sb, sb, b_xq_b, b_xs_b, b_sub_b},  32, false);
                    p_bl_i_qkv[s] = make_pipe_mem(gemm_s4_idp_spv, gemm_s4_idp_spv_len, {sb, sb, b_xq_b, b_xs_b, b_qkv_b},  32, false);
                    p_bl_i_z[s]   = make_pipe_mem(gemm_s4_idp_spv, gemm_s4_idp_spv_len, {sb, sb, b_xq_b, b_xs_b, b_z_b},    32, false);
                }
                printf("[OROCHI IDP] VK_KHR_shader_integer_dot_product v_dot4c_i32_i8 prefill active (B>=32, Q8_K32, %.2f MiB scratch)\n",
                       (double)(b_xq_b.size + b_xs_b.size) / 1048576.0);
                fflush(stdout);
            } else if (nh_skip_idp && has_int_dot_4x8_signed && !std::getenv("OROCHI_NO_IDP")) {
                printf("[OROCHI S8-FP32] Nemotron-H exact FP32-activation gemm_s8_batch prefill active (Mamba-2 state stability; set OROCHI_NEMOTRON_IDP=1 to override)\n");
                fflush(stdout);
            }
            p_b0_q = p_bl_q[0]; p_b0_k = p_bl_k[0]; p_b0_v = p_bl_v[0]; p_b0_o = p_bl_o[0];
            p_b0_g = p_bl_g[0]; p_b0_u = p_bl_u[0]; p_b0_d = p_bl_d[0]; p_b0_qkv = p_bl_qkv[0]; p_b0_z = p_bl_z[0];
            p_b1_q = p_bl_q[1]; p_b1_k = p_bl_k[1]; p_b1_v = p_bl_v[1]; p_b1_o = p_bl_o[1];
            p_b1_g = p_bl_g[1]; p_b1_u = p_bl_u[1]; p_b1_d = p_bl_d[1]; p_b1_qkv = p_bl_qkv[1]; p_b1_z = p_bl_z[1];

            p_swiglu_b      = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_gate_b, b_up_b, b_h_b}, 16, false);
            p_add_sub_b     = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_sub_b, b_sub_b, b_x_b}, 16, false);
            p_add_xn_b      = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_xn_b, b_xn_b, b_x_b}, 16, false);
            p_rmsnorm_b     = make_pipe_mem(rmsnorm_spv, rmsnorm_spv_len, {b_x_b, b_misc, b_xn_b}, 16, false);
            p_rmsnorm_sub_b = make_pipe_mem(rmsnorm_spv, rmsnorm_spv_len, {b_sub_b, b_misc, b_xn_b}, 16, false);
            p_rmsnorm_fb    = make_pipe_mem(rmsnorm_fused_spv, rmsnorm_fused_spv_len, {b_x_b, b_sub_b, b_misc, b_xn_b}, 32, true);
            p_scale_xb      = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_x_b, b_x_b, b_x_b}, 16, false);
            p_conv1d_b      = make_pipe_mem(conv1d_batch_spv, conv1d_batch_spv_len, {b_qkv_b, b_misc, b_conv, b_qkv_act_b}, 16, false);
            p_deltanet_b    = make_pipe_mem(deltanet_batch_spv, deltanet_batch_spv_len, {b_state, b_qkv_act_b, b_z_b, b_xn_b, b_misc, b_aout_b}, 56, false);
            if (C.has_mamba2) {
                p_mamba2_batch = make_pipe_mem(mamba2_batch_spv, mamba2_batch_spv_len,
                                               {b_state, b_conv, b_qkv_b, b_qkv_act_b, b_misc, b_aout_b}, 72, true);
            }
            if (C.use_relu2) {
                p_relu2_sh_b = make_pipe_mem(relu2_moe_ops_spv, relu2_moe_ops_spv_len,
                                             {b_up_b, b_misc, b_h_b, b_idx_sel}, 32, false);
            }
            p_attn_prefill  = make_pipe_mem(attn_gqa_prefill_spv, attn_gqa_prefill_spv_len, {b_q_b, b_k_b, b_v_b, b_misc, b_qrot_b, b_kcache, b_vcache, b_aout_b, b_idx_sel, b_mrope_pos}, 104, true); // [v2.0-vision]
            if (gpu_s2_active) {
                VkBuf& s2_xn   = s2_use_fwht ? b_xn_rot   : b_xn;
                VkBuf& s2_xn_b = s2_use_fwht ? b_xn_rot_b : b_xn_b;
                const unsigned char* gu_spv = gpu_s2_use_s3_gu ? gemv_s3_off_spv     : gemv_s2_off_spv;
                unsigned int         gu_len = gpu_s2_use_s3_gu ? gemv_s3_off_spv_len : gemv_s2_off_spv_len;
                const unsigned char* dn_spv = gpu_s2_use_s3_d  ? gemv_s3_off_spv     : gemv_s2_off_spv;
                unsigned int         dn_len = gpu_s2_use_s3_d  ? gemv_s3_off_spv_len : gemv_s2_off_spv_len;
                p_s2_g  = make_pipe_mem(gu_spv, gu_len, {b_slab_s2, b_slab_s2, s2_xn,   b_gate},  32, true);
                p_s2_u  = make_pipe_mem(gu_spv, gu_len, {b_slab_s2, b_slab_s2, s2_xn,   b_up},    32, true);
                p_s2_d  = make_pipe_mem(dn_spv, dn_len, {b_slab_s2, b_slab_s2, b_h,     b_sub},   32, true);
                p_s2_gb = make_pipe_mem(gu_spv, gu_len, {b_slab_s2, b_slab_s2, s2_xn_b, b_gate},  32, true);
                p_s2_ub = make_pipe_mem(gu_spv, gu_len, {b_slab_s2, b_slab_s2, s2_xn_b, b_up},    32, true);
                p_s2_db = make_pipe_mem(dn_spv, dn_len, {b_slab_s2, b_slab_s2, b_h,     b_sub_b}, 32, true);
                p_fwht128_xn  = make_pipe_mem(fwht128_vec_spv, fwht128_vec_spv_len, {b_xn,   b_xn_rot,   b_s2_inv_s}, 16, false);
                p_fwht128_xnb = make_pipe_mem(fwht128_vec_spv, fwht128_vec_spv_len, {b_xn_b, b_xn_rot_b, b_s2_inv_s}, 16, false);
                p_fwht128_h   = make_pipe_mem(fwht128_vec_spv, fwht128_vec_spv_len, {b_h,    b_h,        b_s2_inv_s}, 16, false);
                int max_s2_kh = 128;
                for (int li = 0; li < C.num_hidden_layers; ++li)
                    if (li < (int)gpu_s2_k.size() && gpu_s2_k[li] > max_s2_kh) max_s2_kh = gpu_s2_k[li];
                b_s2_gate_b     = make_buf((size_t)MAX_SPEC_B * max_s2_kh * 4, S, DL);
                b_s2_up_b       = make_buf((size_t)MAX_SPEC_B * max_s2_kh * 4, S, DL);
                b_s2_h_b        = make_buf((size_t)MAX_SPEC_B * max_s2_kh * 4, S, DL);
                p_s2_g_gemm     = make_pipe_mem(gemm_s2_batch_spv, gemm_s2_batch_spv_len, {b_slab_s2, b_slab_s2, s2_xn_b,     b_s2_gate_b}, 36, true);
                p_s2_u_gemm     = make_pipe_mem(gemm_s2_batch_spv, gemm_s2_batch_spv_len, {b_slab_s2, b_slab_s2, s2_xn_b,     b_s2_up_b},   36, true);
                p_s2_d_gemm     = make_pipe_mem(gemm_s2_batch_spv, gemm_s2_batch_spv_len, {b_slab_s2, b_slab_s2, b_s2_h_b,    b_sub_b},     36, true);
                p_swiglu_s2_b   = make_pipe_mem(vec_ops_spv,       vec_ops_spv_len,       {b_s2_gate_b, b_s2_up_b, b_s2_h_b},               16, false);
                p_fwht128_s2_hb = make_pipe_mem(fwht128_vec_spv,   fwht128_vec_spv_len,   {b_s2_h_b,    b_s2_h_b,  b_s2_inv_s},             16, false);
            }

            // Zero-Copy PCIe Gen4/5 Host-Pinned 4-bit S4 Cold Verifier (0.00 GiB extra weight VRAM!)
            // [v1.2-platform] Disabled by default on unified-memory iGPU (no PCIe bus; avoids duplicate DDR5 split).
            if (is_igpu) pcie_cold_frac = 0.0f;
            if (const char* pf = std::getenv("OROCHI_PCIE_COLD_FRAC")) pcie_cold_frac = std::max(0.0f, std::min(1.0f, (float)std::atof(pf)));
            if (dual_brain_active && !C.is_moe && !gpu_s2_active && pcie_cold_frac > 0.01f && !model.cpu_slab.empty() && (H % 128 == 0)) {
                auto t_pc0 = std::chrono::steady_clock::now();
                uint64_t MAX_PSLAB = std::min<uint64_t>((3584ULL << 20), max_slab_b);
                pcie_wgate.assign(C.num_hidden_layers, S4Matrix{});
                pcie_wup.assign(C.num_hidden_layers, S4Matrix{});
                pcie_wdown.assign(C.num_hidden_layers, S4Matrix{});
                pcie_kc.assign(C.num_hidden_layers, 0);
                uint64_t pcur[MAX_PCIE_SLABS] = {0, 0, 0, 0};
                int cur_sid = 0;
                max_pcie_kc = 0;
                uint64_t tot_pcie_bytes = 0;
                auto alloc_pcie = [&](int M, int K, S4Matrix& dst) -> bool {
                    dst.M = M; dst.K = K; dst.fmt = FMT_S4;
                    uint64_t qb = ((uint64_t)M * (K / 2) + 15ULL) & ~15ULL;
                    uint64_t sb = s4_scale_bytes(M, K);
                    uint64_t tot = qb + sb;
                    if (pcur[cur_sid] + tot > MAX_PSLAB) {
                        cur_sid++;
                        if (cur_sid >= MAX_PCIE_SLABS) return false;
                    }
                    dst.slab_id = cur_sid; dst.off_q = pcur[cur_sid]; dst.off_s = pcur[cur_sid] + qb;
                    pcur[cur_sid] += tot;
                    tot_pcie_bytes += tot;
                    return true;
                };
                for (int li = 0; li < C.num_hidden_layers; ++li) {
                    int lkc = I - model.layers[li].gpu_hot_experts;
                    int kp = ((int)std::lrintf((float)lkc * pcie_cold_frac) / 128) * 128;
                    kp = std::max(0, std::min((lkc / 128) * 128, kp));
                    if (kp <= 0) continue;
                    S4Matrix mg{}, mu{}, md{};
                    int save_sid = cur_sid; uint64_t save_cur[MAX_PCIE_SLABS];
                    std::memcpy(save_cur, pcur, sizeof(pcur));
                    uint64_t save_tot = tot_pcie_bytes;
                    if (alloc_pcie(kp, H, mg) && alloc_pcie(kp, H, mu) && alloc_pcie(H, kp, md)) {
                        pcie_wgate[li] = mg; pcie_wup[li] = mu; pcie_wdown[li] = md;
                        pcie_kc[li] = kp;
                        if (kp > max_pcie_kc) max_pcie_kc = kp;
                    } else {
                        cur_sid = save_sid; std::memcpy(pcur, save_cur, sizeof(pcur)); tot_pcie_bytes = save_tot;
                        break;
                    }
                }
                num_pcie_slabs = 0;
                for (int s = 0; s < MAX_PCIE_SLABS; ++s) {
                    if (pcur[s] > 0) {
                        b_pcie_slabs[s] = make_host_pinned_buf(pcur[s], S);
                        num_pcie_slabs = s + 1;
                    }
                }
                if (num_pcie_slabs > 0 && max_pcie_kc > 0) {
                    const size_t row_qb = (size_t)(H / 2);
                    const size_t row_sb = (size_t)s4_row_s16_stride(H) * 2ULL;
                    const int nb128 = H >> 7;
                    pool.run([&](int tid, int nt) {
                        static constexpr int SH[8] = {0, 16, 4, 20, 8, 24, 12, 28};
                        std::vector<float> dtile;
                        for (int li = tid; li < C.num_hidden_layers; li += nt) {
                            int kp = pcie_kc[li];
                            if (kp <= 0) continue;
                            const uint8_t* cbase = model.cpu_slab.data() + dual_cold_layer_off[li];
                            uint8_t* g_base_dst = (uint8_t*)b_pcie_slabs[pcie_wgate[li].slab_id].mapped;
                            uint8_t* u_base_dst = (uint8_t*)b_pcie_slabs[pcie_wup[li].slab_id].mapped;
                            uint8_t* d_base_dst = (uint8_t*)b_pcie_slabs[pcie_wdown[li].slab_id].mapped;
                            uint8_t* gq = g_base_dst + pcie_wgate[li].off_q;
                            uint8_t* gs = g_base_dst + pcie_wgate[li].off_s;
                            uint8_t* uq = u_base_dst + pcie_wup[li].off_q;
                            uint8_t* us = u_base_dst + pcie_wup[li].off_s;
                            uint32_t* dq32 = (uint32_t*)(d_base_dst + pcie_wdown[li].off_q);
                            uint16_t* ds16 = (uint16_t*)(d_base_dst + pcie_wdown[li].off_s);
                            for (int j = 0; j < kp; ++j) {
                                const uint8_t* np = cbase + (size_t)j * cold_neuron_stride;
                                std::memcpy(gq + (size_t)j * row_qb, np,               row_qb);
                                std::memcpy(gs + (size_t)j * row_sb, np + cold_off_gs, row_sb);
                                std::memcpy(uq + (size_t)j * row_qb, np + cold_off_uq, row_qb);
                                std::memcpy(us + (size_t)j * row_sb, np + cold_off_us, row_sb);
                            }
                            dtile.resize((size_t)128 * kp);
                            size_t d_sstr = s4_row_s16_stride(kp);
                            int d_ng128 = kp >> 7;
                            for (int b = 0; b < nb128; ++b) {
                                for (int j = 0; j < kp; ++j) {
                                    const uint8_t* np = cbase + (size_t)j * cold_neuron_stride;
                                    const uint32_t* srq = (const uint32_t*)(np + cold_off_dq);
                                    const uint16_t* srs = (const uint16_t*)(np + cold_off_ds);
                                    float sc = fp16_to_f32(srs[b]);
                                    const uint32_t* bq = srq + (size_t)b * 16ULL;
                                    for (int u = 0; u < 16; ++u) {
                                        uint32_t w = bq[u];
                                        for (int k = 0; k < 8; ++k)
                                            dtile[(size_t)(u * 8 + k) * kp + j] = (float)((int)((w >> SH[k]) & 0xFu) - 8) * sc;
                                    }
                                }
                                for (int lh = 0; lh < 128; ++lh) {
                                    int h = b * 128 + lh;
                                    const float* hrow = dtile.data() + (size_t)lh * kp;
                                    uint32_t* rq_out = dq32 + (size_t)h * (kp / 8);
                                    uint16_t* rs_out = ds16 + (size_t)h * d_sstr;
                                    for (int g = 0; g < d_ng128; ++g)
                                        quant128_s4_magic(hrow + (g << 7), rq_out + (g << 4), rs_out + g);
                                }
                            }
                        }
                    });
                    b_pcie_gate_b = make_buf((size_t)MAX_SPEC_B * max_pcie_kc * 4, S, DL);
                    b_pcie_up_b   = make_buf((size_t)MAX_SPEC_B * max_pcie_kc * 4, S, DL);
                    b_pcie_h_b    = make_buf((size_t)MAX_SPEC_B * max_pcie_kc * 4, S, DL);
                    b_pcie_sub_b  = make_buf((size_t)MAX_SPEC_B * H * 4, S, DL);
                    for (int s = 0; s < num_pcie_slabs; ++s) {
                        p_pcie_g[s] = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {b_pcie_slabs[s], b_pcie_slabs[s], b_xn_b,     b_pcie_gate_b}, 32, true);
                        p_pcie_u[s] = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {b_pcie_slabs[s], b_pcie_slabs[s], b_xn_b,     b_pcie_up_b},   32, true);
                        p_pcie_d[s] = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {b_pcie_slabs[s], b_pcie_slabs[s], b_pcie_h_b, b_pcie_sub_b},  32, true);
                    }
                    p_swiglu_pcie_b  = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_pcie_gate_b, b_pcie_up_b, b_pcie_h_b}, 16, false);
                    p_add_pcie_sub_b = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_pcie_sub_b, b_pcie_sub_b, b_sub_b}, 16, false);
                    pcie_cold_active = true;
                    double pc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pc0).count();
                    printf("[OROCHI PCIE-ZERO-COPY] Packed %.2f GiB cold 4-bit S4 (%d/%d neurons/L = %.0f%%) across %d pinned host slabs in %.1f ms (0.00 GiB weight VRAM!)\n",
                           (double)tot_pcie_bytes / 1073741824.0, pcie_kc[0], I - model.layers[0].gpu_hot_experts,
                           100.0 * (double)pcie_kc[0] / std::max(1, I - model.layers[0].gpu_hot_experts),
                           num_pcie_slabs, pc_ms);
                    fflush(stdout);
                }
            }
        }

        if (C.is_moe) {
            p_router  = make_pipe_mem(router_fp32_spv, router_fp32_spv_len, {b_misc, b_xn, b_rb}, 16, true);
            for (int s = 0; s < n_s4_slabs; ++s) {
                const VkBuf& sb = b_slabs[s];
                if (!C.moe_non_gated)
                    p_sl_eg[s] = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_xn, b_egate}, 32, true);
                p_sl_eu[s] = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_xn, b_eup}, 32, true);
                p_sl_ed[s] = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_eh, b_eout}, 32, true);
            }
            p_s0_eg = p_sl_eg[0]; p_s0_eu = p_sl_eu[0]; p_s0_ed = p_sl_ed[0];
            p_s1_eg = p_sl_eg[1]; p_s1_eu = p_sl_eu[1]; p_s1_ed = p_sl_ed[1];
            if (!C.moe_non_gated)
                p_eswiglu = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_egate, b_eup, b_eh}, 16, false);
            p_ered    = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_eout, b_eout, b_x}, 16, false);
            b_exp_stg = make_host_pinned_buf(std::max<uint64_t>(256ULL, model.exp_one_bytes * 2ULL), S);
            VkPhysicalDeviceProperties moe_pr{};
            vkGetPhysicalDeviceProperties(phys, &moe_pr);
            VkDeviceSize ssbo_align = std::max<VkDeviceSize>(16ULL, moe_pr.limits.minStorageBufferOffsetAlignment);
            const bool moe_align_ok = (moe_mi > 0) && ((H & 3) == 0) && ((moe_mi & 31) == 0) &&
                                      (((VkDeviceSize)H * 4ULL) % ssbo_align == 0ULL) &&
                                      (((VkDeviceSize)moe_mi * 4ULL) % ssbo_align == 0ULL);
            if (moe_align_ok) {
                auto make_pipe_dyn = [&](const unsigned char* spv, unsigned int spv_len,
                                         const std::vector<VkBuf>& bufs,
                                         const std::vector<uint8_t>& is_dyn,
                                         const std::vector<VkDeviceSize>& ranges,
                                         uint32_t pc_sz, bool require_wave32) -> VkPipe {
                    VkPipe p{};
                    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
                    smci.codeSize = spv_len; smci.pCode = (const uint32_t*)spv;
                    VkShaderModule sm; ORO_VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));
                    std::vector<VkDescriptorSetLayoutBinding> binds(bufs.size());
                    std::vector<VkDescriptorPoolSize> psizes;
                    uint32_t n_st = 0, n_dy = 0;
                    for (size_t i = 0; i < bufs.size(); ++i) {
                        VkDescriptorType dt = is_dyn[i] ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        binds[i] = {(uint32_t)i, dt, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
                        if (is_dyn[i]) n_dy++; else n_st++;
                    }
                    if (n_st) psizes.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n_st});
                    if (n_dy) psizes.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, n_dy});
                    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
                    dslci.bindingCount = (uint32_t)binds.size(); dslci.pBindings = binds.data();
                    ORO_VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &p.dsl));
                    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz};
                    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
                    plci.setLayoutCount = 1; plci.pSetLayouts = &p.dsl;
                    plci.pushConstantRangeCount = pc_sz ? 1 : 0; plci.pPushConstantRanges = pc_sz ? &pcr : nullptr;
                    ORO_VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &p.layout));
                    VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT req_sg{
                        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT, nullptr, 32u
                    };
                    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = sm; cpci.stage.pName = "main";
                    if (require_wave32) {
                        if (can_force_wave32) {
                            cpci.stage.pNext = &req_sg;
                            if (has_compute_full_subgroups)
                                cpci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
                        } else if (default_subgroup_size != 32u) {
                            fprintf(stderr, "[OROCHI-VK ERR] MoE grouped pipeline requires Wave32!\n");
                            std::exit(1);
                        }
                    }
                    cpci.layout = p.layout;
                    ORO_VK_CHECK(vkCreateComputePipelines(dev, pipeline_cache, 1, &cpci, nullptr, &p.pipe));
                    pipeline_cache_dirty = true;
                    vkDestroyShaderModule(dev, sm, nullptr);
                    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
                    dpci.maxSets = 1; dpci.poolSizeCount = (uint32_t)psizes.size(); dpci.pPoolSizes = psizes.data();
                    ORO_VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &p.dpool));
                    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
                    dsai.descriptorPool = p.dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &p.dsl;
                    ORO_VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &p.dset));
                    std::vector<VkDescriptorBufferInfo> dbi(bufs.size());
                    std::vector<VkWriteDescriptorSet> wr(bufs.size());
                    for (size_t i = 0; i < bufs.size(); ++i) {
                        VkDescriptorType dt = is_dyn[i] ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        dbi[i] = {bufs[i].buf, 0, ranges[i]};
                        wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, p.dset, (uint32_t)i, 0, 1,
                                 dt, nullptr, &dbi[i], nullptr};
                    }
                    vkUpdateDescriptorSets(dev, (uint32_t)wr.size(), wr.data(), 0, nullptr);
                    return p;
                };
                const size_t max_hits = (size_t)moe_prefill_b * (size_t)moe_tk; // [v1.2-turbo]
                const size_t cap_hits = max_hits + (size_t)moe_prefill_b; // tail padding guarantees dyn_off + range <= buf.size
                b_moe_xin = make_buf(cap_hits * (size_t)H * 4ULL, S, DL);
                b_moe_g   = make_buf(C.moe_non_gated ? 256ULL : (cap_hits * (size_t)moe_mi * 4ULL), S, DL);
                b_moe_u   = make_buf(cap_hits * (size_t)moe_mi * 4ULL, S, DL);
                b_moe_h   = make_buf(cap_hits * (size_t)moe_mi * 4ULL, S, DL);
                b_moe_out = make_buf(cap_hits * (size_t)H * 4ULL, S, DL);
                const VkDeviceSize r_xin = (VkDeviceSize)moe_prefill_b * (VkDeviceSize)H * 4ULL;
                const VkDeviceSize r_mi  = (VkDeviceSize)moe_prefill_b * (VkDeviceSize)moe_mi * 4ULL;
                const VkDeviceSize r_h1  = (VkDeviceSize)H * 4ULL;
                const bool moe_tiled_ok  = tiled_gemm_active && (H >= 128) && ((H & 127) == 0) && (moe_mi >= 128) && ((moe_mi & 127) == 0);
                for (int s = 0; s < n_s4_slabs; ++s) {
                    const VkBuf& sb = b_slabs[s];
                    if (!C.moe_non_gated) {
                        p_sl_eg_m[s] = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_moe_xin, b_moe_g}, 32, true);
                        p_bl_eg_dyn[s] = make_pipe_dyn(gemm_s4_batch_spv, gemm_s4_batch_spv_len,
                                                       {sb, sb, b_moe_xin, b_moe_g}, {0, 0, 1, 1},
                                                       {sb.size, sb.size, r_xin, r_mi}, 32, true);
                        if (moe_tiled_ok) {
                            p_bl_eg_dyn_t[s] = make_pipe_dyn(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len,
                                                             {sb, sb, b_moe_xin, b_moe_g}, {0, 0, 1, 1},
                                                             {sb.size, sb.size, r_xin, r_mi}, 32, false);
                        }
                    }
                    p_sl_eu_m[s] = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_moe_xin, b_moe_u}, 32, true);
                    p_sl_ed_m[s] = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {sb, sb, b_moe_h, b_moe_out}, 32, true);
                    p_bl_eu_dyn[s] = make_pipe_dyn(gemm_s4_batch_spv, gemm_s4_batch_spv_len,
                                                   {sb, sb, b_moe_xin, b_moe_u}, {0, 0, 1, 1},
                                                   {sb.size, sb.size, r_xin, r_mi}, 32, true);
                    p_bl_ed_dyn[s] = make_pipe_dyn(gemm_s4_batch_spv, gemm_s4_batch_spv_len,
                                                   {sb, sb, b_moe_h, b_moe_out}, {0, 0, 1, 1},
                                                   {sb.size, sb.size, r_mi, r_xin}, 32, true);
                    if (moe_tiled_ok) {
                        p_bl_eu_dyn_t[s] = make_pipe_dyn(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len,
                                                         {sb, sb, b_moe_xin, b_moe_u}, {0, 0, 1, 1},
                                                         {sb.size, sb.size, r_xin, r_mi}, 32, false);
                        p_bl_ed_dyn_t[s] = make_pipe_dyn(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len,
                                                         {sb, sb, b_moe_h, b_moe_out}, {0, 0, 1, 1},
                                                         {sb.size, sb.size, r_mi, r_xin}, 32, false);
                    }
                }
                if (!C.moe_non_gated)
                    p_eswiglu_m = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_moe_g, b_moe_u, b_moe_h}, 16, false);
                if (C.use_relu2) {
                    p_relu2_em = make_pipe_mem(relu2_moe_ops_spv, relu2_moe_ops_spv_len,
                                               {b_moe_u, b_misc, b_moe_h, b_idx_sel}, 32, false);
                }
                p_add_sub_dyn = make_pipe_dyn(vec_ops_spv, vec_ops_spv_len,
                                              {b_sub_b, b_sub_b, b_x_b}, {1, 0, 1},
                                              {r_h1, b_sub_b.size, r_h1}, 16, false);
                p_add_moe_dyn = make_pipe_dyn(vec_ops_spv, vec_ops_spv_len,
                                              {b_moe_out, b_sub_b, b_x_b}, {1, 0, 1},
                                              {r_h1, b_sub_b.size, r_h1}, 16, false);
                moe_grouped_gpu_active = true;

                // [v2.3-nemotron] Zero-Copy PCIe Host-Pinned Cold Expert Slab (0.00 GiB VRAM, exact FP32 GPU prefill & 0-stall tail decode!)
                if (C.is_nemotron_h && !is_igpu && !model.cpu_slab.empty() &&
                    model.cpu_slab.size() > 256ULL && model.cpu_slab.size() <= max_slab_b &&
                    !std::getenv("OROCHI_NO_PCIE_MOE")) {
                    uint64_t avail_ram = 0;
#ifdef __linux__
                    if (FILE* mf = std::fopen("/proc/meminfo", "r")) {
                        char line[128];
                        while (std::fgets(line, sizeof(line), mf)) {
                            unsigned long long kb = 0;
                            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { avail_ram = kb * 1024ULL; break; }
                        }
                        std::fclose(mf);
                    }
#endif
                    if (avail_ram == 0 || avail_ram >= model.cpu_slab.size() + (2ULL << 30)) {
                        b_cpu_slab_vk = make_host_pinned_buf(model.cpu_slab.size(), S);
                        std::memcpy(b_cpu_slab_vk.mapped, model.cpu_slab.data(), model.cpu_slab.size());
                        p_pcie_eu_m   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_cpu_slab_vk, b_cpu_slab_vk, b_moe_xin, b_moe_u}, 32, true);
                        p_pcie_ed_m   = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_cpu_slab_vk, b_cpu_slab_vk, b_moe_h, b_moe_out}, 32, true);
                        p_pcie_eu_dyn = make_pipe_dyn(gemm_s4_batch_spv, gemm_s4_batch_spv_len,
                                                      {b_cpu_slab_vk, b_cpu_slab_vk, b_moe_xin, b_moe_u}, {0, 0, 1, 1},
                                                      {b_cpu_slab_vk.size, b_cpu_slab_vk.size, r_xin, r_mi}, 32, true);
                        p_pcie_ed_dyn = make_pipe_dyn(gemm_s4_batch_spv, gemm_s4_batch_spv_len,
                                                      {b_cpu_slab_vk, b_cpu_slab_vk, b_moe_h, b_moe_out}, {0, 0, 1, 1},
                                                      {b_cpu_slab_vk.size, b_cpu_slab_vk.size, r_mi, r_xin}, 32, true);
                        if (moe_tiled_ok) {
                            p_pcie_eu_dyn_t = make_pipe_dyn(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len,
                                                            {b_cpu_slab_vk, b_cpu_slab_vk, b_moe_xin, b_moe_u}, {0, 0, 1, 1},
                                                            {b_cpu_slab_vk.size, b_cpu_slab_vk.size, r_xin, r_mi}, 32, false);
                            p_pcie_ed_dyn_t = make_pipe_dyn(gemm_s4_tiled_spv, gemm_s4_tiled_spv_len,
                                                            {b_cpu_slab_vk, b_cpu_slab_vk, b_moe_h, b_moe_out}, {0, 0, 1, 1},
                                                            {b_cpu_slab_vk.size, b_cpu_slab_vk.size, r_mi, r_xin}, 32, false);
                        }
                        cpu_slab_gpu_active = true;
                        printf("[OROCHI PCIE-MOE] Zero-copy host-pinned cold slab active: %.2f GiB (0.00 GiB VRAM!)\n",
                               (double)model.cpu_slab.size() / 1073741824.0);
                        fflush(stdout);
                    }
                }
            }
            // [v2.8] Zero-Stall Autonomous All-GPU MoE Single-Token Decode Pipelines (Nemotron-H + Universal MoE: Qwen4/Qwen3/Qwen3.5/GLM-4.5/Mixtral!)
            setup_allgpu_moe_step_pipelines(S, DL);
            exp_slot.assign(C.num_hidden_layers, std::vector<int>(C.num_experts, 0));
            exp_hits.assign(C.num_hidden_layers, std::vector<uint32_t>(C.num_experts, 0));
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                if (model.layers[li].is_dense_layer) continue;
                int hot = model.layers[li].gpu_hot_experts;
                for (int e = 0; e < C.num_experts; ++e) {
                    exp_slot[li][e] = (e < hot) ? e : -(e - hot + 1);
                }
            }
        }

        if (C.has_hc) {
            const uint32_t W = (uint32_t)C.hc_width();
            const uint32_t R = (uint32_t)std::max(1, C.hc_low_rank);
            const uint32_t lo_cap = R + (uint32_t)std::max(1, C.n_hc);
            if ((W & 3u) != 0u || (lo_cap & 3u) != 0u || (R & 3u) != 0u) {
                fprintf(stderr, "[OROCHI ERR] qwen4exp HC requires W=%u, R=%u, R+n_hc=%u multiples of 4!\n", W, R, lo_cap);
                return false;
            }
            b_hc_x        = make_buf((size_t)W * 4ULL, S, DL);
            b_hc_xn       = make_buf((size_t)W * 4ULL, S, DL);
            b_hc_lo_inj   = make_buf((size_t)lo_cap * 4ULL, S, DL);
            b_hc_gate     = make_buf((size_t)W * 4ULL, S, DL);
            b_hc_x_b      = make_buf(batch_cap * (size_t)W * 4ULL, S, DL);
            b_hc_xn_b     = make_buf(batch_cap * (size_t)W * 4ULL, S, DL);
            b_hc_lo_inj_b = make_buf(batch_cap * (size_t)lo_cap * 4ULL, S, DL);
            b_hc_gate_b   = make_buf(batch_cap * (size_t)W * 4ULL, S, DL);
            p_hc_ops_attn   = make_pipe_mem(hc_ops_spv, hc_ops_spv_len, {b_hc_x,   b_hc_xn,   b_misc, b_hc_lo_inj,   b_hc_gate,   b_sub,   b_xn},   36, false);
            p_hc_ops_moe    = make_pipe_mem(hc_ops_spv, hc_ops_spv_len, {b_hc_x,   b_hc_xn,   b_misc, b_hc_lo_inj,   b_hc_gate,   b_x,     b_xn},   36, false);
            p_hc_ops_moe_io = make_pipe_mem(hc_ops_spv, hc_ops_spv_len, {b_hc_x,   b_hc_xn,   b_misc, b_hc_lo_inj,   b_hc_gate,   b_x,     b_io},   36, false); // [v1.2-turbo]
            p_hc_ops_attn_b = make_pipe_mem(hc_ops_spv, hc_ops_spv_len, {b_hc_x_b, b_hc_xn_b, b_misc, b_hc_lo_inj_b, b_hc_gate_b, b_sub_b, b_xn_b}, 36, false);
            p_hc_ops_moe_b  = make_pipe_mem(hc_ops_spv, hc_ops_spv_len, {b_hc_x_b, b_hc_xn_b, b_misc, b_hc_lo_inj_b, b_hc_gate_b, b_x_b,   b_xn_b}, 36, false);
            for (int s = 0; s < n_s4_slabs; ++s) {
                const VkBuf& sb = b_slabs[s];
                p_hc_dn[s]   = make_pipe_mem(gemv_s4_off_spv,   gemv_s4_off_spv_len,   {sb, sb, b_hc_xn,     b_hc_lo_inj},   32, true);
                p_hc_up[s]   = make_pipe_mem(gemv_s4_off_spv,   gemv_s4_off_spv_len,   {sb, sb, b_hc_lo_inj, b_hc_gate},     32, true);
                p_hc_dn_b[s] = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_hc_xn_b,   b_hc_lo_inj_b}, 32, true);
                p_hc_up_b[s] = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_hc_lo_inj_b, b_hc_gate_b}, 32, true);
            }
            printf("[OROCHI HC] Hyper-Connections active: n_hc=%d, R=%u, W=%u, output_hc=%d\n",
                   C.n_hc, R, W, (int)model.has_output_hc);
            fflush(stdout);
        }
        if (C.has_ple) {
            if (!model.ple_mmap.is_open()) {
                fprintf(stderr, "[OROCHI ERR] qwen4exp has_ple=true but shard-1 PleMmap is not open!\n");
                return false;
            }
            const size_t W = (size_t)C.hc_width();
            const size_t ple_f = (size_t)std::max(1, C.ple_num_heads * C.ple_dim);
            const size_t hist = (size_t)std::max(1, (C.ple_conv_kernel - 1) * C.ple_ngram_size);
            b_ple_emb_stg   = make_host_pinned_buf(ple_f * 4ULL, S);
            b_ple_emb       = make_buf(ple_f * 4ULL, S, DL);
            b_ple_k         = make_buf(W * 4ULL, S, DL);
            b_ple_v         = make_buf((size_t)H * 4ULL, S, DL);
            b_ple_emb_b_stg = make_host_pinned_buf(batch_cap * ple_f * 4ULL, S);
            b_ple_emb_b     = make_buf(batch_cap * ple_f * 4ULL, S, DL);
            b_ple_k_b       = make_buf(batch_cap * W * 4ULL, S, DL);
            b_ple_v_b       = make_buf(batch_cap * (size_t)H * 4ULL, S, DL);
            b_ple_conv      = make_buf(W * hist * 4ULL, S, DL);
            b_ple_conv_snap = make_buf(need_spec_save ? (W * hist * 4ULL) : 256ULL, S, DL); // [v1.2-mtp]
            b_ple_norm_save = make_buf(need_spec_save ? ((size_t)MAX_NGRAM_B * W * 4ULL) : 256ULL, S, DL);
            for (int s = 0; s < n_s4_slabs; ++s) {
                const VkBuf& sb = b_slabs[s];
                p_ple_k[s]   = make_pipe_mem(gemv_s4_off_spv,   gemv_s4_off_spv_len,   {sb, sb, b_ple_emb,   b_ple_k},   32, true);
                p_ple_v[s]   = make_pipe_mem(gemv_s4_off_spv,   gemv_s4_off_spv_len,   {sb, sb, b_ple_emb,   b_ple_v},   32, true);
                p_ple_k_b[s] = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_ple_emb_b, b_ple_k_b}, 32, true);
                p_ple_v_b[s] = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_ple_emb_b, b_ple_v_b}, 32, true);
            }
            p_ple_fuse   = make_pipe_mem(ple_fuse_spv, ple_fuse_spv_len, {b_hc_x,   b_ple_k,   b_ple_v,   b_misc, b_ple_conv, b_ple_norm_save}, 52, false);
            p_ple_fuse_b = make_pipe_mem(ple_fuse_spv, ple_fuse_spv_len, {b_hc_x_b, b_ple_k_b, b_ple_v_b, b_misc, b_ple_conv, b_ple_norm_save}, 52, false);
            ple_host_buf.assign(batch_cap * ple_f, 0.0f);
            begin_cmd();
            vkCmdFillBuffer(cmd, b_ple_conv.buf, 0, b_ple_conv.size, 0);
            submit_and_wait();
            printf("[OROCHI PLE] mmap active: %llu rows x %d (%u heads, conv k=%d d=%d hist=%zu, 0 MiB weight VRAM)\n",
                   (unsigned long long)model.ple_mmap.total_rows, C.ple_dim, (unsigned)C.ple_num_heads,
                   C.ple_conv_kernel, C.ple_ngram_size, hist);
            fflush(stdout);
        }
        if (C.has_sparse_indexer && C.indexer_compress_ratio > 0) {
            layer_to_full_idx.assign(C.num_hidden_layers, -1);
            int n_full = 0;
            for (int li = 0; li < C.num_hidden_layers; ++li) {
                if (!C.is_linear_layer(li)) layer_to_full_idx[li] = n_full++;
            }
            n_full = std::max(1, n_full);
            mtp_trunk_n_full = n_full; // [v1.2-mtp]
            mtp_full_idx = mtp_active_plan ? n_full : -1;
            const int n_full_alloc = n_full + (mtp_active_plan ? 1 : 0);
            const int idim = std::max(2, C.indexer_key_length);
            const int inh  = std::max(1, C.indexer_head_count);
            const int kpl  = std::max(1, C.indexer_compress_ratio);
            idx_max_pools  = std::max(1, max_ctx / kpl); // exact completed pools: p*kpl+(kpl-1) < max_ctx
            idx_top_pools  = std::max(1, C.indexer_top_k / kpl);
            const uint64_t pool_k_u32   = (uint64_t)n_full_alloc * (uint64_t)idx_max_pools * (uint64_t)(idim / 2);
            const uint64_t pool_k_bytes = pool_k_u32 * 4ULL;
            if (pool_k_u32 > (uint64_t)UINT32_MAX || pool_k_bytes > max_ssbo) {
                fprintf(stderr, "[OROCHI QSA ERR] pool_k buffer %.1f MiB exceeds Vulkan maxSSBO %.1f MiB (ctx=%d, pools=%d)!\n",
                        (double)pool_k_bytes / 1048576.0, (double)max_ssbo / 1048576.0, max_ctx, idx_max_pools);
                return false;
            }
            b_idx_q        = make_buf((size_t)inh * idim * 4ULL, S, DL);
            b_idx_k        = make_buf((size_t)idim * 4ULL, S, DL);
            b_idx_q_b      = make_buf(batch_cap * (size_t)inh * idim * 4ULL, S, DL);
            b_idx_k_b      = make_buf(batch_cap * (size_t)idim * 4ULL, S, DL);
            b_idx_qrot     = make_buf((size_t)inh * idim * 4ULL, S, DL);
            b_idx_pool_acc = make_buf((size_t)n_full_alloc * idim * 4ULL, S, DL);
            b_idx_pool_acc_snap = make_buf(need_spec_save ? ((size_t)n_full * idim * 4ULL) : 256ULL, S, DL);
            b_idx_k_save   = make_buf(need_spec_save ? ((size_t)n_full * (size_t)MAX_NGRAM_B * idim * 4ULL) : 256ULL, S, DL);
            b_idx_pool_k   = make_buf((VkDeviceSize)pool_k_bytes, S, DL);
            b_idx_scores   = make_buf((VkDeviceSize)((uint64_t)idx_max_pools * 4ULL), S, DL);
            // b_idx_sel already allocated upfront before p_attn / p_attn_prefill creation!
            for (int s = 0; s < n_s4_slabs; ++s) {
                const VkBuf& sb = b_slabs[s];
                p_idx_q[s]   = make_pipe_mem(gemv_s4_off_spv,   gemv_s4_off_spv_len,   {sb, sb, b_xn,   b_idx_q},   32, true);
                p_idx_k[s]   = make_pipe_mem(gemv_s4_off_spv,   gemv_s4_off_spv_len,   {sb, sb, b_xn,   b_idx_k},   32, true);
                p_idx_q_b[s] = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_xn_b, b_idx_q_b}, 32, true);
                p_idx_k_b[s] = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {sb, sb, b_xn_b, b_idx_k_b}, 32, true);
            }
            p_idx_ops   = make_pipe_mem(indexer_qsa_spv, indexer_qsa_spv_len,
                                        {b_idx_k,   b_idx_q,   b_misc, b_idx_pool_acc, b_idx_pool_k, b_idx_qrot, b_idx_scores, b_idx_sel}, 68, false); // [v2.0-vision]
            p_idx_ops_b = make_pipe_mem(indexer_qsa_spv, indexer_qsa_spv_len,
                                        {b_idx_k_b, b_idx_q_b, b_misc, b_idx_pool_acc, b_idx_pool_k, b_idx_qrot, b_idx_scores, b_idx_sel}, 68, false); // [v2.0-vision]
            begin_cmd();
            vkCmdFillBuffer(cmd, b_idx_pool_acc.buf, 0, b_idx_pool_acc.size, 0);
            submit_and_wait();
            printf("[OROCHI QSA] Sparse indexer pools allocated: %dL%s x %d pools x %d FP16 (%.1f MiB pool_k + %.2f MiB scratch, top_k=%d)\n",
                   n_full, mtp_active_plan ? "+1MTP" : "", idx_max_pools, idim,
                   (double)b_idx_pool_k.size / 1048576.0,
                   (double)(b_idx_scores.size + b_idx_sel.size) / 1048576.0, C.indexer_top_k);
            fflush(stdout);
        }

        if (s8_active) {
            p_s8_q   = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_xn,   b_q},    32, true);
            p_s8_k   = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_xn,   b_k},    32, true);
            p_s8_v   = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_xn,   b_v},    32, true);
            p_s8_o   = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_aout, b_sub},  32, true);
            p_s8_g   = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_xn,   b_gate}, 32, true);
            p_s8_u   = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_xn,   b_up},   32, true);
            p_s8_d   = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_h,    b_sub},  32, true);
            p_s8_qkv = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_xn,   b_qkv},  32, true);
            p_s8_z   = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_xn,   b_z},    32, true);
            if (C.has_hc) {
                p_s8_hc_dn = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_hc_xn,     b_hc_lo_inj}, 32, true);
                p_s8_hc_up = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_hc_lo_inj, b_hc_gate},   32, true);
            }
            if (C.has_ple) {
                p_s8_ple_k = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_ple_emb, b_ple_k}, 32, true);
                p_s8_ple_v = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_ple_emb, b_ple_v}, 32, true);
            }
            if (C.has_sparse_indexer && C.indexer_compress_ratio > 0) {
                p_s8_idx_q = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_xn, b_idx_q}, 32, true);
                p_s8_idx_k = make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_slab_s8, b_slab_s8, b_xn, b_idx_k}, 32, true);
            }
            if (dual_brain_active || all_gpu_batch_active || C.is_moe) {
                p_bs8_q   = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_xn_b,   b_q_b},    32, true);
                p_bs8_k   = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_xn_b,   b_k_b},    32, true);
                p_bs8_v   = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_xn_b,   b_v_b},    32, true);
                p_bs8_o   = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_aout_b, b_sub_b},  32, true);
                p_bs8_g   = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_xn_b,   b_gate_b}, 32, true);
                p_bs8_u   = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_xn_b,   b_up_b},   32, true);
                p_bs8_d   = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_h_b,    b_sub_b},  32, true);
                p_bs8_qkv = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_xn_b,   b_qkv_b},  32, true);
                p_bs8_z   = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_xn_b,   b_z_b},    32, true);
                if (has_shader_f16) {
                    p_bs8_t_q   = make_pipe_mem(gemm_s8_tiled_spv, gemm_s8_tiled_spv_len, {b_slab_s8, b_slab_s8, b_xn_b,   b_q_b},    32, false);
                    p_bs8_t_k   = make_pipe_mem(gemm_s8_tiled_spv, gemm_s8_tiled_spv_len, {b_slab_s8, b_slab_s8, b_xn_b,   b_k_b},    32, false);
                    p_bs8_t_v   = make_pipe_mem(gemm_s8_tiled_spv, gemm_s8_tiled_spv_len, {b_slab_s8, b_slab_s8, b_xn_b,   b_v_b},    32, false);
                    p_bs8_t_o   = make_pipe_mem(gemm_s8_tiled_spv, gemm_s8_tiled_spv_len, {b_slab_s8, b_slab_s8, b_aout_b, b_sub_b},  32, false);
                    p_bs8_t_g   = make_pipe_mem(gemm_s8_tiled_spv, gemm_s8_tiled_spv_len, {b_slab_s8, b_slab_s8, b_xn_b,   b_gate_b}, 32, false);
                    p_bs8_t_u   = make_pipe_mem(gemm_s8_tiled_spv, gemm_s8_tiled_spv_len, {b_slab_s8, b_slab_s8, b_xn_b,   b_up_b},   32, false);
                    p_bs8_t_d   = make_pipe_mem(gemm_s8_tiled_spv, gemm_s8_tiled_spv_len, {b_slab_s8, b_slab_s8, b_h_b,    b_sub_b},  32, false);
                    p_bs8_t_qkv = make_pipe_mem(gemm_s8_tiled_spv, gemm_s8_tiled_spv_len, {b_slab_s8, b_slab_s8, b_xn_b,   b_qkv_b},  32, false);
                    p_bs8_t_z   = make_pipe_mem(gemm_s8_tiled_spv, gemm_s8_tiled_spv_len, {b_slab_s8, b_slab_s8, b_xn_b,   b_z_b},    32, false);
                    printf("[OROCHI S8-TILED] Exact-FP32 BM=64xBN=64 gemm_s8_tiled active (B>=32, 0%% act quant!)\n");
                    fflush(stdout);
                }
                if (C.has_hc) {
                    p_bs8_hc_dn = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_hc_xn_b,     b_hc_lo_inj_b}, 32, true);
                    p_bs8_hc_up = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_hc_lo_inj_b, b_hc_gate_b},   32, true);
                }
                if (C.has_ple) {
                    p_bs8_ple_k = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_ple_emb_b, b_ple_k_b}, 32, true);
                    p_bs8_ple_v = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_ple_emb_b, b_ple_v_b}, 32, true);
                }
                if (C.has_sparse_indexer && C.indexer_compress_ratio > 0) {
                    p_bs8_idx_q = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_xn_b, b_idx_q_b}, 32, true);
                    p_bs8_idx_k = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_xn_b, b_idx_k_b}, 32, true);
                }
                // [v1.2-turbo] DP4A int8xint8 FMT_S8 prefill pipelines (forced Wave32, OROCHI_NO_IDP=1 falls back to gemm_s8_batch)
                if (idp_gemm_active && b_xq_b.buf && b_xs_b.buf) {
                    p_is8_q   = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_q_b},    32, true);
                    p_is8_k   = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_k_b},    32, true);
                    p_is8_v   = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_v_b},    32, true);
                    p_is8_o   = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_sub_b},  32, true);
                    p_is8_g   = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_gate_b}, 32, true);
                    p_is8_u   = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_up_b},   32, true);
                    p_is8_d   = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_sub_b},  32, true);
                    p_is8_qkv = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_qkv_b},  32, true);
                    p_is8_z   = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_z_b},    32, true);
                    if (C.has_hc) {
                        p_qx_hc_xn  = make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_hc_xn_b,     b_xq_b, b_xs_b}, 16, false);
                        p_qx_hc_lo  = make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_hc_lo_inj_b, b_xq_b, b_xs_b}, 16, false);
                        p_is8_hc_dn = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_hc_lo_inj_b}, 32, true);
                        p_is8_hc_up = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_hc_gate_b},   32, true);
                    }
                    if (C.has_ple) {
                        p_qx_ple_emb = make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_ple_emb_b, b_xq_b, b_xs_b}, 16, false);
                        p_is8_ple_k  = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_ple_k_b}, 32, true);
                        p_is8_ple_v  = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_ple_v_b}, 32, true);
                    }
                    if (C.has_sparse_indexer && C.indexer_compress_ratio > 0) {
                        p_is8_idx_q = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_idx_q_b}, 32, true);
                        p_is8_idx_k = make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_slab_s8, b_slab_s8, b_xq_b, b_xs_b, b_idx_k_b}, 32, true);
                    }
                    printf("[OROCHI S8-IDP] DP4A int8xint8 gemm_s8_idp active (B>=32, Wave32, %.2f MiB shared Q8_K32 scratch)\n",
                           (double)(b_xq_b.size + b_xs_b.size) / 1048576.0);
                    fflush(stdout);
                }
            }
        }
        if (mtp_active_plan) init_mtp_vulkan(S, DL, batch_cap); // [v1.2-mtp]
        if (!mmproj_path.empty()) init_vision_vulkan(mmproj_path); // [v2.0-vision]

        int max_h_dim = std::max(I, moe_tk * moe_mi);
        cpu_x.resize(H); cpu_x_rot.resize(H); cpu_h.resize(max_h_dim); cpu_sub.resize(H);
        cpu_cold_g.resize(I); cpu_cold_sg.resize(I); cpu_act_h.resize(I);
        cpu_act_idx.resize(I); cpu_cold_rank.resize(I);
        tl_out.assign(pool.n_threads, std::vector<float>(H, 0.0f));
        tl_rank.assign(pool.n_threads, std::vector<std::pair<float, int>>((I + pool.n_threads) / pool.n_threads + 64));
        tl_idx.assign(pool.n_threads, std::vector<int>((I + pool.n_threads) / pool.n_threads + 64));
        // When Dual-Brain cold CPU MLP slab is compact (e.g. Muse-Glimmer-1.5-30B: ~4.6 GiB RAM on 8 GB GPU),
        // default to 100% exact MLP neurons (0% pruning -> zero quality drift at ~15-16 tok/s!).
        if (!C.is_moe && dual_brain_active && model.cpu_slab.size() <= 6000ULL * 1024ULL * 1024ULL) {
            dense_cold_k = I;
        }
        if (const char* ck = std::getenv("OROCHI_COLD_K")) dense_cold_k = std::max(0, std::atoi(ck));
        if (const char* s2c = std::getenv("OROCHI_S2_CAND")) s2_cand_k = std::max(0, std::atoi(s2c));
        if (const char* pk = std::getenv("OROCHI_PREFILL_K")) dense_prefill_k = std::max(0, std::atoi(pk));
        if (const char* cm = std::getenv("OROCHI_COLD_MODE")) dense_cold_mode = std::atoi(cm);
        if (const char* sa = std::getenv("OROCHI_STP_ALPHA")) stp_alpha = (float)std::atof(sa);
        if (const char* cs = std::getenv("OROCHI_COLD_SCALE")) cold_scale = (float)std::atof(cs);
        if (const char* sm = std::getenv("OROCHI_S3_MODE")) cold_s3_mode = std::atoi(sm);
        if (const char* gc = std::getenv("OROCHI_GATE_CACT")) gate_c_act = std::max(32, std::atoi(gc));
        if (const char* lc = std::getenv("OROCHI_LM_CACT")) lm_c_act = std::max(32, std::atoi(lc));
        if (C.default_top_k > 0) samp_top_k = C.default_top_k;
        if (C.default_top_p > 0.0f) samp_top_p = C.default_top_p;
        if (const char* rp = std::getenv("OROCHI_REP_PEN")) samp_rep_pen = (float)std::atof(rp);
        if (const char* pp = std::getenv("OROCHI_PRES_PEN")) samp_pres_pen = (float)std::atof(pp);
        if (const char* mp = std::getenv("OROCHI_MIN_P")) samp_min_p = (float)std::atof(mp);
        if (std::getenv("OROCHI_PROFILE")) profile_dense = true;
        if (const char* sk = std::getenv("OROCHI_SPEC_K")) spec_k = std::max(0, std::min(MAX_SPEC_B - 1, std::atoi(sk)));
        if (const char* sdk = std::getenv("OROCHI_SPEC_DRAFT_K")) spec_draft_k = std::max(0, std::atoi(sdk));
        if (const char* dcf = std::getenv("OROCHI_DRAFT_COLD_FRAC")) spec_draft_cold_frac = std::max(0.0f, std::min(1.0f, (float)std::atof(dcf)));
        if (const char* gt = std::getenv("OROCHI_GATE_THR")) spec_gate_thr = (float)std::atof(gt);
        if (const char* s1t = std::getenv("OROCHI_S2_1TOK_THR")) s2_1tok_gate_thr = (float)std::atof(s1t);
        if (const char* stt = std::getenv("OROCHI_S2_SILU_THR")) { s2_1tok_silu_thr = std::max(0.0f, (float)std::atof(stt)); s2_silu_thr_explicit = true; }
        if (const char* srt = std::getenv("OROCHI_S2_REL_THR"))  { s2_1tok_rel_thr  = std::max(0.0f, (float)std::atof(srt)); }
        if (const char* at = std::getenv("OROCHI_ACT_THR"))  spec_act_thr  = std::max(0.0f, (float)std::atof(at));
        draft_cold_mask.assign(C.num_hidden_layers, 1u);
        if (dual_brain_active && !layer_kcold_w.empty() && spec_draft_cold_frac < 0.999f) {
            int Lc = C.num_hidden_layers;
            int keep = std::max(0, std::min(Lc, (int)std::lrintf((float)Lc * spec_draft_cold_frac)));
            draft_cold_mask.assign(Lc, 0u);
            if (keep > 0) {
                std::vector<std::pair<float, int>> ord(Lc);
                for (int li = 0; li < Lc; ++li) {
                    float bonus = (li == 0 || li == Lc - 1) ? 10.0f : 0.0f;
                    ord[li] = {layer_kcold_w[li] + bonus, li};
                }
                std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                for (int i = 0; i < keep; ++i) draft_cold_mask[ord[i].second] = 1u;
            }
        }
        const int cpu_batch_cap = C.is_moe ? moe_prefill_b : MAX_SPEC_B; // [v1.2-turbo]
        tl_out_b.assign((size_t)pool.n_threads * cpu_batch_cap, std::vector<float>(H, 0.0f));
        cpu_xq_b.assign(cpu_batch_cap, std::vector<int8_t>(H, 0));
        cpu_xs_b.assign(cpu_batch_cap, std::vector<float>(H >> 5, 0.0f));
        cpu_xbias_b.assign(cpu_batch_cap, std::vector<float>(H >> 5, 0.0f));
        cpu_xq512_b.assign(cpu_batch_cap, std::vector<int8_t>(H, 0));
        cpu_xs512_b.assign(cpu_batch_cap, std::vector<float>(H >> 2, 0.0f));
        cpu_xb128_b.assign(cpu_batch_cap, std::vector<float>(H >> 7, 0.0f));
        cpu_xs128_b.assign(cpu_batch_cap, std::vector<float>(H >> 7, 0.0f));
        cold_h_b.assign(MAX_SPEC_B, std::vector<float>(I, 0.0f));
        cold_hq_b.assign(MAX_SPEC_B, std::vector<int8_t>(I, 0));
        cold_hq512_b.assign(MAX_SPEC_B, std::vector<int8_t>(I, 0));
        cold_hs_b.assign(MAX_SPEC_B, std::vector<float>(I >> 5, 0.0f));
        cold_hbias_b.assign(MAX_SPEC_B, std::vector<float>(I >> 5, 0.0f));
        cold_hs512_b.assign(MAX_SPEC_B, std::vector<float>(I >> 2, 0.0f));
        cold_hb128_b.assign(MAX_SPEC_B, std::vector<float>(I >> 7, 0.0f));
        cold_hs128_b.assign(MAX_SPEC_B, std::vector<float>(I >> 7, 0.0f));
        lm_scores_b.assign(MAX_SPEC_B, std::vector<float>(C.vocab_size, 0.0f));
        if (const char* cs3 = std::getenv("OROCHI_COLD_S3")) use_cold_s3 = (std::atoi(cs3) != 0);
        if (const char* cs2 = std::getenv("OROCHI_COLD_S2")) use_cold_s2 = (std::atoi(cs2) != 0);
        if (use_cold_s3) use_cold_s2 = false;
        if (const char* dsm = std::getenv("OROCHI_DRAFT_SKIP_MLP")) spec_draft_skip_mlp = std::max(0, std::atoi(dsm));
        draft_skip_mlp_mask.assign(C.num_hidden_layers, 0u);
        if (spec_draft_skip_mlp > 0 && C.num_hidden_layers >= 16) {
            int Lc = C.num_hidden_layers;
            int lo = std::max(2, (int)(Lc * 0.0625f));
            int hi = std::min(Lc - 4, (int)(Lc * 0.45f));
            int n_skip = std::min(spec_draft_skip_mlp, std::max(0, hi - lo));
            for (int i = 0; i < n_skip; ++i) draft_skip_mlp_mask[lo + i] = 1u;
        }
        if (dual_brain_active && C.has_deltanet)
            spec_x_in_lin.assign((size_t)std::max(1, C.n_lin_layers) * MAX_SPEC_B, std::vector<float>(H, 0.0f));
        #ifdef MADV_HUGEPAGE
        if (!model.cpu_slab.empty()) madvise(model.cpu_slab.data(), model.cpu_slab.size(), MADV_HUGEPAGE);
#endif
        if (dual_brain_active && !gpu_s2_active) {
            if (use_cold_s3) build_cold_s3();
            if (use_cold_s2) build_cold_s2(spec_k == 0 && s2_cand_k > 0);
            if (!use_cold_s3 && (!use_cold_s2 || (spec_k == 0 && s2_cand_k > 0)) && runtime_has_avx512vnni()) build_cold_wdown_vnni();
        }
        if (!draft_e2b_dir.empty()) {
            if (draft_e2b.load(draft_e2b_dir, dev, queue, cmd, sync_fence, mem_props, &pool, max_ctx,
                               can_force_wave32, has_compute_full_subgroups, default_subgroup_size)) {
                vram_used_gib += draft_e2b.vram_gib;
                if (!std::getenv("OROCHI_SPEC_K")) spec_k = 15;
            }
        }
        // Model-Agnostic GPU 4-bit S4 LM Head (auto-activates when live VRAM budget fits LM Head + 640 MiB headroom!)
        {
            uint64_t lm_qb = ((uint64_t)C.vocab_size * (uint64_t)(H / 2) + 15ULL) & ~15ULL;
            uint64_t lm_sb = s4_scale_bytes(C.vocab_size, H);
            uint64_t lm_tot = lm_qb + lm_sb;
            uint64_t live_raw = 0, live_avail = 0;
            query_vram_budget(live_raw, live_avail);
            uint64_t vram_cur_b = (uint64_t)(vram_used_gib * 1073741824.0);
            uint64_t cap_free_b = (total_vram_bytes > vram_cur_b) ? (total_vram_bytes - vram_cur_b) : 0ULL;
            uint64_t free_b = std::min(live_avail, cap_free_b);
            const uint64_t lm_headroom = (C.is_nemotron_h && !is_igpu) ? (192ULL << 20) : (640ULL << 20);
            if (!std::getenv("OROCHI_NO_GPU_LM") && (H % 128 == 0) && lm_tot > 0 &&
                lm_tot <= max_slab_b && free_b >= lm_tot + lm_headroom) {
                auto t_lm0 = std::chrono::steady_clock::now();
                std::vector<uint8_t> lm_host(lm_tot, 0);
                const uint16_t* lmp = model.lm_bf16_ptr();
                uint32_t* q_dst = (uint32_t*)lm_host.data();
                uint16_t* s_dst = (uint16_t*)(lm_host.data() + lm_qb);
                int Vc = C.vocab_size, ng128 = H >> 7;
                size_t s_str = s4_row_s16_stride(H);
                pool.run([&](int tid, int nt) {
                    std::vector<float> row_f(H);
                    int r0 = (tid * Vc) / nt, r1 = ((tid + 1) * Vc) / nt;
                    for (int r = r0; r < r1; ++r) {
                        const uint16_t* src = lmp + (size_t)r * H;
                        for (int c = 0; c < H; ++c) row_f[c] = bf16_to_f32(src[c]);
                        uint32_t* rq = q_dst + (size_t)r * (H / 8);
                        uint16_t* rs = s_dst + (size_t)r * s_str;
                        for (int g = 0; g < ng128; ++g)
                            quant128_s4_magic(row_f.data() + (g << 7), rq + (g << 4), rs + g);
                    }
                });
                lm_s4_mat.M = Vc; lm_s4_mat.K = H; lm_s4_mat.slab_id = 0;
                lm_s4_mat.off_q = 0; lm_s4_mat.off_s = lm_qb; lm_s4_mat.fmt = FMT_S4;
                b_lm_s4  = make_weight_buf(lm_tot, S);
                upload_chunked(b_lm_s4, lm_host.data(), lm_tot);
                b_lm_out = make_buf((size_t)Vc * 4ULL, S, DL);
                b_lm_rb  = make_host_cached_buf((size_t)Vc * 4ULL, S);
                p_lm_s4  = make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_lm_s4, b_lm_s4, b_xn, b_lm_out}, 32, true);
                const size_t n_lm_b = (need_spec_save && (all_gpu_batch_active || C.is_moe)) ? (size_t)MAX_NGRAM_B : 1ULL; // [v1.2-mtp]
                b_lm_topk_tmp = make_buf(n_lm_b * 128ULL * 32ULL * 8ULL, S, DL);
                b_lm_topk_rb  = make_host_cached_buf(n_lm_b * 256ULL * 8ULL, S);
                p_lm_topk     = make_pipe_mem(lm_topk_spv, lm_topk_spv_len, {b_lm_out, b_lm_topk_tmp, b_lm_topk_rb}, 28, true);
                if (need_spec_save && (all_gpu_batch_active || C.is_moe)) {
                    b_lm_out_b  = make_buf((size_t)MAX_NGRAM_B * (size_t)Vc * 4ULL, S, DL);
                    p_lm_s4_b   = make_pipe_mem(gemm_s4_batch_spv, gemm_s4_batch_spv_len, {b_lm_s4, b_lm_s4, b_xn_b, b_lm_out_b}, 32, true);
                    p_lm_topk_b = make_pipe_mem(lm_topk_spv, lm_topk_spv_len, {b_lm_out_b, b_lm_topk_tmp, b_lm_topk_rb}, 28, true);
                }
                lm_full_rerank = (std::getenv("OROCHI_LM_FULL_RERANK") != nullptr);
                gpu_lm_active = true;
                double lm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
                printf("[OROCHI GPU-LM] Uploaded 4-bit S4 LM Head (%.2f GiB, V=%d) to VRAM in %.0f ms (%s + exact BF16 rerank!)\n",
                       (double)lm_tot / 1073741824.0, Vc, lm_ms, lm_full_rerank ? "full-2048" : "GPU lm_topk");
                fflush(stdout);
            }
        }
        if (std::getenv("OROCHI_HEATMAP")) {
            collect_heatmap = true;
            hm_sum.assign(C.num_hidden_layers, std::vector<double>(I, 0.0));
            hm_dyn_e1.assign(C.num_hidden_layers, 0.0);
            hm_dyn_e2.assign(C.num_hidden_layers, 0.0);
            hm_dyn_e4.assign(C.num_hidden_layers, 0.0);
            hm_dyn_e8.assign(C.num_hidden_layers, 0.0);
            hm_tot_e.assign(C.num_hidden_layers, 0.0);
            hm_prev_top.resize(C.num_hidden_layers);
            hm_jaccard_sum.assign(C.num_hidden_layers, 0.0);
        }
        cpu_xq.resize(H); cpu_xs.resize(H / 32); cpu_xbias.resize(H / 32);
        cpu_xq512.resize(H); cpu_xs512.resize((H / 32) * 8); cpu_xb128.resize(H / 128);
        cpu_hq.resize(max_h_dim); cpu_hs.resize(max_h_dim / 32); cpu_hbias.resize(max_h_dim / 32);
        lm_scores.resize(C.vocab_size);

        reset();
        save_pipeline_cache();
        if (C.is_moe) {
            printf("[OROCHI READY] GPU=%s | Pure Vulkan 1.2 MoE (0%% CUDA, 0%% Python!) | Active VRAM=%.2f / %.2f GiB | %d/%d hot experts/L | ctx=%d\n",
                   gpu_name.c_str(), vram_used_gib, (double)total_vram_bytes / 1073741824.0,
                   model.gpu_hot_per_layer, C.num_experts, max_ctx);
        } else {
            printf("[OROCHI READY] GPU=%s | Pure Vulkan 1.2 (0%% CUDA, 0%% Python!) | SIMD=%s | Active VRAM=%.2f / %.2f GiB | %d/%d GPU layers | ctx=%d\n",
                   gpu_name.c_str(), runtime_has_avx512vnni() ? "AVX-512 VNNI" : (runtime_has_avx512f() ? "AVX-512F" : "AVX2+FMA"), vram_used_gib, (double)total_vram_bytes / 1073741824.0,
                   model.gpu_mlp_layers, C.num_hidden_layers, max_ctx);
        }
        fflush(stdout);
        return true;
    }

    // Qwen4-exp final head helper (records output_hc -> b_xn on active cmdbuf; used by step() & eval_step_nll()).
    void emit_output_hc_to_xn() {
        const auto& C = model.cfg;
        if (!C.has_hc || !model.has_output_hc) return;
        const uint32_t H = (uint32_t)C.hidden_size;
        const uint32_t W = (uint32_t)C.hc_width();
        const uint32_t R = (uint32_t)C.hc_low_rank;
        const float inv_nhc = 1.0f / (float)C.n_hc;
        struct HcPC { uint32_t mode, B, H, n_hc, R, lo_stride, norm_off; float eps, inv_nhc; };
        struct GemvS4PC { uint32_t q, s, xo, yo, M, K, add; float sc; };
        HcPC h0{0u, 1u, H, (uint32_t)C.n_hc, R, R, model.output_hc_norm_off, C.rms_norm_eps, inv_nhc};
        dispatch2d(p_hc_ops_attn, &h0, sizeof(h0), (uint32_t)C.n_hc, 1u);
        barrier();
        const auto& md = model.output_hc_down;
        GemvS4PC gd{(uint32_t)(md.off_q >> 4), (uint32_t)(md.off_s >> 2), 0u, 0u, (uint32_t)md.M, (uint32_t)md.K, 0u, inv_nhc};
        dispatch((md.fmt == FMT_S8 && p_s8_hc_dn.pipe) ? p_s8_hc_dn : p_hc_dn[md.slab_id], &gd, sizeof(gd), ((uint32_t)md.M + 7u) / 8u);
        barrier();
        HcPC h1{1u, 1u, H, (uint32_t)C.n_hc, R, R, model.output_hc_norm_off, C.rms_norm_eps, inv_nhc};
        dispatch(p_hc_ops_attn, &h1, sizeof(h1), (R + 255u) / 256u);
        barrier();
        const auto& mu = model.output_hc_up;
        GemvS4PC gu{(uint32_t)(mu.off_q >> 4), (uint32_t)(mu.off_s >> 2), 0u, 0u, (uint32_t)mu.M, (uint32_t)mu.K, 0u, 1.0f};
        dispatch((mu.fmt == FMT_S8 && p_s8_hc_up.pipe) ? p_s8_hc_up : p_hc_up[mu.slab_id], &gu, sizeof(gu), ((uint32_t)mu.M + 7u) / 8u);
        barrier();
        HcPC h2{2u, 1u, H, (uint32_t)C.n_hc, R, R, model.output_hc_norm_off, C.rms_norm_eps, inv_nhc};
        dispatch(p_hc_ops_attn, &h2, sizeof(h2), (H + 255u) / 256u);
        (void)W;
    }

