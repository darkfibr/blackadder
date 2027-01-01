// dory2_engine.inc — Pure Vulkan 1.2 Native Looped Hybrid Gated DeltaProduct + ReLU^2 Sparse MoE Engine
// Supports:
//   - Dense NVIDIA-Nemotron-Labs-Dory2.0-4B (`dory2`, layer chars 'M', '*', '-')
//   - Upcycled Dory2-MoE (`dory2`, e.g. Dory2-13B-A5.3B, layer chars 'M', '*', 'E', '-')
//   - Multi-slab BF16 lossless, multi-slab S8, mixed S8-trunk + S4-MoE (`s8_s4`), surgical S8-trunk + S4-ShExp + S4-MoE (`s8_s4_sh4`), and multi-slab S4 JIT!
//   - All-GPU zero-sync B=1 S4 MoE fast path (reusing router_fp32.comp + mtp_moe_allgpu.comp act_mode=5)
//     AND exact grouped sparse MoE dispatch for B>1 batch prefill & BF16/S8 lossless verification!
// Included inside class DenseVulkanEngine (zero overhead on non-Dory2 models!).

    struct Dory2GdpPC {
        uint32_t mode;       // 0=GDP recurrence (write raw sub-step m-1), 1=silu(Z)+grouped RMSNorm(vd/hk)*ssm_norm
        uint32_t lin_idx;    // virtual GDP layer index (0..n_gdp_virt-1)
        uint32_t n_k_heads;  // 8
        uint32_t n_v_heads;  // 96
        uint32_t sk;         // 64
        uint32_t sv;         // 32
        uint32_t m_hh;       // 3
        uint32_t B;          // 1 for step, >=1 for batch
        uint32_t a_off;      // float offset in ABBuf
        uint32_t b_off;      // float offset in ABBuf
        uint32_t ssm_a_off;  // float offset in Misc
        uint32_t dtb_off;    // float offset in Misc
        uint32_t norm_off;   // float offset in Misc
        float    rms_eps;    // 1e-5
        float    q_scale;    // 1.0 / sqrt(sk)
        uint32_t flags;      // bit0=0: ssm_a is -exp(A_log) (GGUF); bit0=1: raw A_log
    };
    struct Dory2LoopPC {
        uint32_t mode;       // 0=conv1d_silu, 1=rmsnorm_film, 2=res_post_gate, 3=adapter_gate, 4=bias_act, 5=exit_blend, 6=bf16_linear
        uint32_t layer_idx;
        uint32_t B;
        uint32_t dim;
        uint32_t K;
        uint32_t off0;
        uint32_t off1;
        uint32_t off2;
        uint32_t norm_off;
        uint32_t x_off;
        uint32_t y_off;
        uint32_t out_off;
        float    eps;
        uint32_t flags;
        uint32_t pad0;
        uint32_t pad1;
    };
    static_assert(sizeof(Dory2GdpPC) == 64, "Dory2GdpPC must be 64 bytes");
    static_assert(sizeof(Dory2LoopPC) == 64, "Dory2LoopPC must be 64 bytes");

    struct Dory2MoeRoutePC {
        uint32_t mode;
        uint32_t B;
        uint32_t H;
        uint32_t MI;
        uint32_t NE;
        uint32_t TK;
        uint32_t router_off;
        uint32_t bias_off;
        uint32_t flags;
        float    routed_scale;
        float    norm_eps;
        uint32_t off_route_exp;
        uint32_t off_route_wt;
        uint32_t off_route_rank;
        uint32_t off_hit_to_tok;
        uint32_t off_tok_hit_idx;
        uint32_t off_tile_desc;
        uint32_t pad0;
        uint32_t pad1;
        uint32_t pad2;
    };
    struct Dory2MoeGemmPC {
        uint32_t exp_base_u4;
        uint32_t exp_base_s32;
        uint32_t exp_one_u4;
        uint32_t exp_one_s32;
        uint32_t M;
        uint32_t K;
        uint32_t off_tile_desc;
        uint32_t off_hit_to_tok;
        uint32_t flags;
        uint32_t pad0;
        uint32_t pad1;
        uint32_t pad2;
    };
    static_assert(sizeof(Dory2MoeRoutePC) == 80, "Dory2MoeRoutePC must be 80 bytes");
    static_assert(sizeof(Dory2MoeGemmPC) == 48, "Dory2MoeGemmPC must be 48 bytes");

    struct Dory2EngineState {
        bool initialized = false;
        dory2::PrecomputedLoopCond cond_plan;
        uint32_t su_aux_off = 0; // float offset in b_cond reserved for state_update logits [max_batch * H]
        int max_batch = 64;
        std::vector<VkBuf> bf16_slabs;
        std::vector<VkBuf> q_slabs;
        std::vector<uint8_t> q_slab_fmt;
        VkBuf b_cond{}, b_hin{}, b_lin{}, b_ssave{}, b_adap{};
        VkBuf b_qraw{}, b_qact{}, b_z{}, b_ab{};
        VkBuf b_tmp_v{}, b_tmp_k{}, b_tmp_q{}, b_tmp_b{}, b_tmp_adap{};
        VkBuf b_zero{};
        // MoE scratch buffers (allocated ONLY when cfg.is_moe == true!)
        bool moe_dyn_ok = false;
        bool moe_allgpu_ok = false;
        bool moe_batch_allgpu_ok = false;
        uint32_t moe_meta_cap_hits = 0;
        VkBuf b_moe_rb{}, b_moe_sh_sub{}, b_moe_rlog{}, b_moe_route{};
        VkBuf b_moe_xin{}, b_moe_eh{}, b_moe_out{};
        VkBuf b_moe_batch_meta{}, b_moe_indirect{};
        // GDP pipelines
        VkPipe p_gdp_step{}, p_gdp_batch{};
        // Fixed elementwise/conv/loop pipes (dory2_loop_ops.comp modes 0..7)
        VkPipe p_conv{}, p_norm{}, p_entry_norm{}, p_res{}, p_res_norm{}, p_agate{}, p_exit{};
        VkPipe p_relu2_h{}, p_bias_su{}, p_add_adap_xn{};
        // BF16 linear pipes per BF16 slab (mode 6)
        std::vector<VkPipe> p_mm_xn_q, p_mm_xn_k, p_mm_xn_v, p_mm_xn_h, p_mm_xn_adap;
        std::vector<VkPipe> p_mm_xn_qraw, p_mm_xn_tv, p_mm_xn_tk, p_mm_xn_tq, p_mm_xn_z, p_mm_xn_ab, p_mm_xn_lm;
        std::vector<VkPipe> p_mm_h_sub, p_mm_h_shsub, p_mm_aout_sub, p_mm_adap_xn, p_mm_lin_cond;
        std::vector<VkPipe> p_mm_moe_up, p_mm_moe_dn;
        struct DoryBatchPipe {
            std::vector<VkPipe> batch; // gemm_s8_batch / gemm_s4_batch (all B, small-B optimal)
            std::vector<VkPipe> tiled; // gemm_s8_tiled / gemm_s4_tiled (BM=64xBN=64 FP16-W LDS, exact FP32 X/accum)
        };
        bool tiled_gemm_ok = false;
        // Multi-slab S8/S4 JIT trunk linear pipes (indexed by W.slab_id in dory.q_slabs!)
        std::vector<VkPipe> p_q_xn_q, p_q_xn_k, p_q_xn_v, p_q_xn_h, p_q_xn_adap;
        std::vector<VkPipe> p_q_xn_qraw, p_q_xn_tv, p_q_xn_tk, p_q_xn_tq, p_q_xn_z, p_q_xn_ab, p_q_xn_lm;
        std::vector<VkPipe> p_q_h_sub, p_q_h_shsub, p_q_aout_sub, p_q_adap_xn, p_q_lin_cond;
        DoryBatchPipe p_qb_xn_q, p_qb_xn_k, p_qb_xn_v, p_qb_xn_h, p_qb_xn_adap;
        DoryBatchPipe p_qb_xn_tv, p_qb_xn_tk, p_qb_xn_tq, p_qb_xn_z, p_qb_xn_ab, p_qb_xn_tb, p_qb_xn_lm;
        DoryBatchPipe p_qb_h_sub, p_qb_aout_sub, p_qb_adap_xn, p_qb_lin_cond, p_qb_adap_tmp;
        // Multi-slab MoE expert pipelines (indexed by L.exp_slab_id in dory.q_slabs!)
        VkPipe p_moe_router{}, p_moe_relu2_eh{}, p_moe_add_dyn{}, p_moe_add_plain{};
        VkPipe p_moe_route_batch{};
        std::vector<VkPipe> p_moe_allgpu;
        std::vector<VkPipe> p_moe_gemm_up, p_moe_gemm_dn;
        std::vector<VkPipe> p_q_moe_up, p_q_moe_dn;
        std::vector<VkPipe> p_qb_moe_up_dyn, p_qb_moe_dn_dyn;
        std::vector<VkPipe> p_qbt_moe_up_dyn, p_qbt_moe_dn_dyn;
        // Self-speculation K=1 -> K=4 state backup (0.0 extra draft weights!)
        bool self_spec_enabled = false;
        VkBuf b_spec_state{}, b_spec_conv{};
        // Per-layer KV bases indexed by dory_kv_slot(virt_il) (either physical or virtual)
        std::vector<uint32_t> kv_base_u32, kv_max_slots;
        bool vault_per_loop_recall = false;
    };
    Dory2EngineState dory;

    void free_dory2_resources() {
        if (!dev) return;
        free_pipe(p_attn);
        free_buf(b_attn_split);
        free_buf(kv_vault.b_stg_k);
        free_buf(kv_vault.b_stg_v);
        free_buf(kv_vault.b_q_rb);
        kv_vault.reset();
        free_pipe(dory.p_gdp_step); free_pipe(dory.p_gdp_batch);
        free_pipe(dory.p_conv); free_pipe(dory.p_norm); free_pipe(dory.p_entry_norm);
        free_pipe(dory.p_res); free_pipe(dory.p_res_norm); free_pipe(dory.p_agate); free_pipe(dory.p_exit);
        free_pipe(p_lm_topk); free_buf(b_lm_topk_tmp); free_buf(b_lm_topk_rb);
        free_pipe(dory.p_relu2_h); free_pipe(dory.p_bias_su); free_pipe(dory.p_add_adap_xn);
        free_pipe(dory.p_moe_router); free_pipe(dory.p_moe_relu2_eh);
        free_pipe(dory.p_moe_add_dyn); free_pipe(dory.p_moe_add_plain);
        free_pipe(dory.p_moe_route_batch);
        auto free_pv = [&](std::vector<VkPipe>& v) { for (auto& p : v) free_pipe(p); v.clear(); };
        auto free_bp = [&](Dory2EngineState::DoryBatchPipe& bp) { free_pv(bp.batch); free_pv(bp.tiled); };
        free_pv(dory.p_mm_xn_q); free_pv(dory.p_mm_xn_k); free_pv(dory.p_mm_xn_v);
        free_pv(dory.p_mm_xn_h); free_pv(dory.p_mm_xn_adap);
        free_pv(dory.p_mm_xn_qraw); free_pv(dory.p_mm_xn_tv); free_pv(dory.p_mm_xn_tk); free_pv(dory.p_mm_xn_tq);
        free_pv(dory.p_mm_xn_z); free_pv(dory.p_mm_xn_ab); free_pv(dory.p_mm_xn_lm);
        free_pv(dory.p_mm_h_sub); free_pv(dory.p_mm_h_shsub); free_pv(dory.p_mm_aout_sub);
        free_pv(dory.p_mm_adap_xn); free_pv(dory.p_mm_lin_cond);
        free_pv(dory.p_mm_moe_up); free_pv(dory.p_mm_moe_dn);
        free_pv(dory.p_q_xn_q); free_pv(dory.p_q_xn_k); free_pv(dory.p_q_xn_v); free_pv(dory.p_q_xn_h); free_pv(dory.p_q_xn_adap);
        free_pv(dory.p_q_xn_qraw); free_pv(dory.p_q_xn_tv); free_pv(dory.p_q_xn_tk); free_pv(dory.p_q_xn_tq); free_pv(dory.p_q_xn_z); free_pv(dory.p_q_xn_ab); free_pv(dory.p_q_xn_lm);
        free_pv(dory.p_q_h_sub); free_pv(dory.p_q_h_shsub); free_pv(dory.p_q_aout_sub); free_pv(dory.p_q_adap_xn); free_pv(dory.p_q_lin_cond);
        free_bp(dory.p_qb_xn_q); free_bp(dory.p_qb_xn_k); free_bp(dory.p_qb_xn_v); free_bp(dory.p_qb_xn_h); free_bp(dory.p_qb_xn_adap);
        free_bp(dory.p_qb_xn_tv); free_bp(dory.p_qb_xn_tk); free_bp(dory.p_qb_xn_tq); free_bp(dory.p_qb_xn_z); free_bp(dory.p_qb_xn_ab); free_bp(dory.p_qb_xn_tb); free_bp(dory.p_qb_xn_lm);
        free_bp(dory.p_qb_h_sub); free_bp(dory.p_qb_aout_sub); free_bp(dory.p_qb_adap_xn); free_bp(dory.p_qb_lin_cond); free_bp(dory.p_qb_adap_tmp);
        free_pv(dory.p_moe_allgpu); free_pv(dory.p_moe_gemm_up); free_pv(dory.p_moe_gemm_dn);
        free_pv(dory.p_q_moe_up); free_pv(dory.p_q_moe_dn);
        free_pv(dory.p_qb_moe_up_dyn); free_pv(dory.p_qb_moe_dn_dyn);
        free_pv(dory.p_qbt_moe_up_dyn); free_pv(dory.p_qbt_moe_dn_dyn);
        dory.tiled_gemm_ok = false;
        free_buf(dory.b_cond); free_buf(dory.b_hin); free_buf(dory.b_lin); free_buf(dory.b_ssave); free_buf(dory.b_adap);
        free_buf(dory.b_qraw); free_buf(dory.b_qact); free_buf(dory.b_z); free_buf(dory.b_ab);
        free_buf(dory.b_tmp_v); free_buf(dory.b_tmp_k); free_buf(dory.b_tmp_q); free_buf(dory.b_tmp_b); free_buf(dory.b_tmp_adap); free_buf(dory.b_zero);
        free_buf(dory.b_moe_rb); free_buf(dory.b_moe_sh_sub); free_buf(dory.b_moe_rlog); free_buf(dory.b_moe_route);
        free_buf(dory.b_moe_xin); free_buf(dory.b_moe_eh); free_buf(dory.b_moe_out);
        free_buf(dory.b_moe_batch_meta); free_buf(dory.b_moe_indirect);
        free_buf(dory.b_spec_state); free_buf(dory.b_spec_conv);
        for (auto& b : dory.bf16_slabs) free_buf(b);
        dory.bf16_slabs.clear();
        for (auto& b : dory.q_slabs) free_buf(b);
        dory.q_slabs.clear();
        dory.q_slab_fmt.clear();
        dory.moe_dyn_ok = false;
        dory.moe_allgpu_ok = false;
        dory.moe_batch_allgpu_ok = false;
        dory.moe_meta_cap_hits = 0;
        dory.initialized = false;
    }

    void dory2_upload_loop_cond(int new_loops) {
        auto& C = model.cfg;
        if (!C.is_dory2 || !model.dory.present) return;
        int K = std::max(1, std::min(C.dory_max_loops, new_loops));
        C.dory_num_loops = K;
        dory.cond_plan = dory2::precompute_all_loop_conds(C, model.dory, K);
        if (dory.b_cond.buf != VK_NULL_HANDLE && !dory.cond_plan.flat.empty()) {
            upload_chunked(dory.b_cond, dory.cond_plan.flat.data(), dory.cond_plan.flat.size() * 4ULL);
        }
    }

    void dory2_set_loops(int K) {
        if (!model.cfg.is_dory2) return;
        dory2_upload_loop_cond(K);
        reset();
    }

    // Build exact KV layout for Dory2 (last_loop: physical attn layers; per_loop: virtual attn layers @ max_loops)
    bool dory2_build_kv_layout(uint32_t full_slots, uint64_t max_ssbo, bool kv_s8,
                               std::vector<uint32_t>& out_base, std::vector<uint32_t>& out_max_slots,
                               uint64_t& out_per_buf_bytes) const {
        const KvVault::KvLayerLayout lay = KvVault::build_dory2_kv_layout(model.cfg, full_slots, max_ssbo, kv_s8);
        if (lay.u32_overflow || lay.ssbo_overflow) return false;
        out_base = lay.base_u32;
        out_max_slots = lay.max_slots;
        out_per_buf_bytes = lay.per_buf_bytes;
        return true;
    }

    // Complete GPU setup for Dory2.0-4B & Dory2-MoE (called directly from engine_loader.inc right after jit_load_gguf)
    bool load_dory2_gpu_runtime(VkBufferUsageFlags S, VkMemoryPropertyFlags DL, uint64_t max_ssbo) {
        auto& C = model.cfg;
        if (!C.is_dory2 || !model.dory.present) return false;
        const int H = C.hidden_size, I = C.intermediate_size, V = C.vocab_size;
        const int SI = (C.is_moe && C.dory_has_shared_expert) ? C.shared_expert_intermediate_size : 0;
        const int MI = C.is_moe ? C.moe_intermediate_size : 0;
        const int NE = C.is_moe ? C.num_experts : 0;
        const int TK = C.is_moe ? C.num_experts_per_tok : 0;
        const int max_ffn_w = std::max({1, I, SI});
        const int R = std::max(1, C.dory_adapter_rank);
        const int hv = C.lin_nv, hk = C.lin_nk, sk = C.lin_kd, sv = C.lin_vd;
        const int m_hh = C.dory_m_hh;
        const int kd = hk * sk, vd = hv * sv, cd = C.dory_conv_dim();
        const int q_dim = C.num_attention_heads * C.head_dim;
        const int kv_dim = C.num_key_value_heads * C.head_dim;
        const int Bmax = MAX_PREFILL_B;
        dory.max_batch = Bmax;

        auto make_pipe_mem = [&](const unsigned char* spv, unsigned int spv_len,
                                 const std::vector<VkBuf>& bufs, uint32_t pc_sz, bool require_wave32) -> VkPipe {
            VkPipe p{};
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smci.codeSize = spv_len; smci.pCode = (const uint32_t*)spv;
            VkShaderModule sm; ORO_VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));
            std::vector<VkDescriptorSetLayoutBinding> binds(bufs.size());
            for (size_t i = 0; i < bufs.size(); ++i)
                binds[i] = {(uint32_t)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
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
                    fprintf(stderr, "[OROCHI DORY2 ERR] Wave32 required for attention/S8/S4/GDP pipeline!\n");
                    vkDestroyShaderModule(dev, sm, nullptr);
                    std::exit(1);
                }
            }
            cpci.layout = p.layout;
            ORO_VK_CHECK(vkCreateComputePipelines(dev, pipeline_cache, 1, &cpci, nullptr, &p.pipe));
            pipeline_cache_dirty = true;
            vkDestroyShaderModule(dev, sm, nullptr);
            VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)bufs.size()};
            VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
            ORO_VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &p.dpool));
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dsai.descriptorPool = p.dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &p.dsl;
            ORO_VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &p.dset));
            std::vector<VkDescriptorBufferInfo> dbi(bufs.size());
            std::vector<VkWriteDescriptorSet> wr(bufs.size());
            for (size_t i = 0; i < bufs.size(); ++i) {
                dbi[i] = {bufs[i].buf, 0, bufs[i].size};
                wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, p.dset, (uint32_t)i, 0, 1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi[i], nullptr};
            }
            vkUpdateDescriptorSets(dev, (uint32_t)wr.size(), wr.data(), 0, nullptr);
            return p;
        };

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
                    fprintf(stderr, "[OROCHI DORY2 ERR] Wave32 required for dynamic MoE pipeline!\n");
                    vkDestroyShaderModule(dev, sm, nullptr);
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

        // 1. Upload weight slabs (multi-slab BF16 and/or multi-slab S8/S4 quantized!)
        if (!model.dory.bf16_slabs.empty()) {
            dory.bf16_slabs.assign(model.dory.bf16_slabs.size(), VkBuf{});
            for (size_t s = 0; s < model.dory.bf16_slabs.size(); ++s) {
                uint64_t sz = std::max<uint64_t>(256ULL, model.dory.bf16_slabs[s].size());
                dory.bf16_slabs[s] = make_weight_buf(sz, S);
                upload_chunked(dory.bf16_slabs[s], model.dory.bf16_slabs[s].data(), model.dory.bf16_slabs[s].size());
                model.dory.bf16_slabs[s].clear();
            }
        } else {
            dory.bf16_slabs.push_back(make_buf(256ULL, S, DL));
        }

        dory.q_slab_fmt = model.dory.q_slab_fmt;
        if (!model.dory.q_slabs.empty()) {
            dory.q_slabs.assign(model.dory.q_slabs.size(), VkBuf{});
            for (size_t s = 0; s < model.dory.q_slabs.size(); ++s) {
                uint64_t sz = std::max<uint64_t>(256ULL, model.dory.q_slabs[s].size());
                dory.q_slabs[s] = make_weight_buf(sz, S);
                upload_chunked(dory.q_slabs[s], model.dory.q_slabs[s].data(), model.dory.q_slabs[s].size());
                model.dory.q_slabs[s].clear();
            }
        }
        b_slab_s8 = make_buf(256ULL, S, DL);
        b_slabs.assign(1, make_buf(256ULL, S, DL));
        n_s4_slabs = 1;
        s8_active = (model.dory.trunk_fmt == 1);

        b_misc = make_weight_buf((std::max<size_t>(256ULL, model.misc_f32.size() * 4ULL) + 15ULL) & ~15ULL, S);
        upload_chunked(b_misc, model.misc_f32.data(), model.misc_f32.size() * 4ULL);

        // 2. Plan & allocate KV cache (prefer lossless Q8_K32 S8 KV + optional S8 KV-Vault for 1M+ ctx!)
        {
            const char* kvv_env = std::getenv("OROCHI_KV_VAULT");
            const bool vault_explicit_off = (kvv_env != nullptr && std::atoi(kvv_env) == 0);
            const bool vault_explicit_on  = (kvv_env != nullptr && std::atoi(kvv_env) != 0);
            const char* kvh_env = std::getenv("OROCHI_KV_HOST");
            const bool host_kv_explicit   = (kvh_env != nullptr && std::atoi(kvh_env) != 0);
            if (!std::getenv("OROCHI_KV_HOT_LIMIT")) kv_vault.hot_limit = 8192u;
            kv_vault.configure_from_env(max_ctx);
            if (!vault_explicit_off && !host_kv_explicit && (uint32_t)max_ctx > kv_vault.hot_limit) {
                if (vault_explicit_on || max_ctx > 262144) {
                    kv_vault.active = true;
                    kv_on_host = false;
                }
            } else if (vault_explicit_off || host_kv_explicit || (uint32_t)max_ctx <= kv_vault.hot_limit) {
                kv_vault.active = false;
            }
        }
        const uint32_t kv_slots = kv_vault.active ? kv_vault.hot_cap : (uint32_t)max_ctx;
        kv_s8_active = false;
        uint64_t kv_sz = 256ULL;
        if (!std::getenv("OROCHI_KV_S4") && C.head_dim == 128) {
            std::vector<uint32_t> tb, tm; uint64_t pb = 0;
            if (dory2_build_kv_layout(kv_slots, max_ssbo, true, tb, tm, pb)) {
                uint64_t live_raw = 0, live_avail = 0;
                query_vram_budget(live_raw, live_avail);
                uint64_t cur_b = (uint64_t)(vram_used_gib * 1073741824.0);
                uint64_t cap_free = (total_vram_bytes > cur_b) ? (total_vram_bytes - cur_b) : 0ULL;
                if (kv_on_host || std::min(live_avail, cap_free) >= pb * 2ULL + (320ULL << 20)) {
                    kv_s8_active = true;
                    dory.kv_base_u32 = std::move(tb);
                    dory.kv_max_slots = std::move(tm);
                    kv_sz = pb;
                }
            }
        }
        if (!kv_s8_active) {
            if (!dory2_build_kv_layout(kv_slots, max_ssbo, false, dory.kv_base_u32, dory.kv_max_slots, kv_sz)) {
                fprintf(stderr, "[OROCHI DORY2 ERR] KV cache layout overflow (ctx=%d, slots=%u, mode=%s)\n",
                        max_ctx, kv_slots, C.dory_kv_last_loop ? "last_loop" : "per_loop");
                return false;
            }
        }
        kv_layer_base_u32  = dory.kv_base_u32;
        kv_layer_max_slots = dory.kv_max_slots;
        b_kcache = kv_on_host ? make_host_pinned_buf(kv_sz, S) : make_buf(kv_sz, S, DL);
        b_vcache = kv_on_host ? make_host_pinned_buf(kv_sz, S) : make_buf(kv_sz, S, DL);
        dory.vault_per_loop_recall = (std::getenv("OROCHI_KV_DORY_PER_LOOP_RECALL") != nullptr &&
                                      std::atoi(std::getenv("OROCHI_KV_DORY_PER_LOOP_RECALL")) != 0);
        if (kv_vault.active) {
            kv_vault.init_dory2(C, dory.kv_base_u32, dory.kv_max_slots, kv_s8_active);
            const uint64_t stg_sz = kv_vault.staging_bytes_required();
            kv_vault.b_stg_k = make_host_cached_buf(stg_sz, S);
            kv_vault.b_stg_v = make_host_cached_buf(stg_sz, S);
            kv_vault.b_q_rb  = make_host_cached_buf((VkDeviceSize)q_dim * 4ULL, S);
            printf("[OROCHI DORY2 KV-VAULT] %s Hot Window (%u tok / %u cap = %.1f MiB VRAM across %zu '*' slots) + %ubit CPU Vault (%u tok/pg, top-%u = %u recall, stg=%.1f MiB RAM, ctx=%d, stride=%u)\n",
                   kv_s8_active ? "Lossless 8-bit S8 (Q8_K32)" : "4-bit S4",
                   kv_vault.hot_limit, kv_vault.hot_cap, (double)(kv_sz * 2ULL) / 1048576.0,
                   kv_vault.layers.size(), kv_vault.v_bits, kv_vault.page_size,
                   kv_vault.recall_top_k, kv_vault.recall_top_k * kv_vault.page_size,
                   (double)(stg_sz * 2ULL) / 1048576.0, max_ctx, kv_vault.recall_stride);
            fflush(stdout);
        }

        // 3. Allocate GDP state & conv for max_loops (K=1..4 slider requires 0 reallocation!)
        const int n_gdp_max = C.dory_gdp_virt_count(C.dory_max_loops);
        const uint64_t state_sz = std::max<uint64_t>(256ULL, (uint64_t)n_gdp_max * (uint64_t)hv * (uint64_t)sk * (uint64_t)sv * 4ULL);
        const uint64_t conv_sz  = std::max<uint64_t>(256ULL, (uint64_t)n_gdp_max * (uint64_t)(C.lin_conv - 1) * (uint64_t)cd * 4ULL);
        b_state = make_buf(state_sz, S, DL);
        b_conv  = make_buf(conv_sz,  S, DL);

        // 4. Activation & conditioning buffers
        b_x_b      = make_buf((size_t)Bmax * H * 4ULL, S, DL);
        b_xn_b     = make_buf((size_t)Bmax * H * 4ULL, S, DL);
        b_sub_b    = make_buf((size_t)Bmax * H * 4ULL, S, DL);
        b_h_b      = make_buf((size_t)Bmax * max_ffn_w * 4ULL, S, DL);
        b_q_b      = make_buf((size_t)Bmax * q_dim * 4ULL, S, DL);
        b_k_b      = make_buf((size_t)Bmax * kv_dim * 4ULL, S, DL);
        b_v_b      = make_buf((size_t)Bmax * kv_dim * 4ULL, S, DL);
        b_qrot_b   = make_buf((size_t)Bmax * q_dim * 4ULL, S, DL);
        b_aout_b   = make_buf((size_t)Bmax * std::max(q_dim, vd) * 4ULL, S, DL);
        b_attn_split = make_buf(std::max<size_t>(256ULL, (size_t)C.num_attention_heads * (size_t)MAX_ATTN_SPLITS * ((size_t)C.head_dim + 2ULL) * 4ULL), S, DL);
        b_idx_sel  = make_buf(256ULL, S, DL);
        b_mrope_pos = make_buf(256ULL, S, DL);
        b_lm_out   = make_buf((size_t)V * 4ULL, S, DL);
        b_lm_rb    = make_host_cached_buf((size_t)V * 4ULL, S);
        b_lm_topk_tmp = make_buf(128ULL * 32ULL * 8ULL, S, DL);
        b_lm_topk_rb  = make_host_cached_buf(256ULL * 8ULL, S);
        lm_full_rerank = (std::getenv("OROCHI_LM_FULL_RERANK") != nullptr && std::atoi(std::getenv("OROCHI_LM_FULL_RERANK")) != 0);
        b_io       = make_host_pinned_buf((size_t)Bmax * H * 4ULL + 256ULL, S);
        b_rb       = make_host_cached_buf((size_t)H * 4ULL + 256ULL, S);

        const int n_cond_layers = std::max(0, C.num_hidden_layers - C.dory_n_input);
        const size_t max_loop_stride = (size_t)4 * H + (size_t)n_cond_layers * (size_t)(3 * H + R);
        const size_t max_cond_floats = (size_t)C.dory_max_loops * max_loop_stride;
        dory.su_aux_off = (uint32_t)max_cond_floats;
        dory.b_cond     = make_buf((max_cond_floats + (size_t)Bmax * H + 64ULL) * 4ULL, S, DL);
        dory.b_hin      = make_buf((size_t)Bmax * H * 4ULL, S, DL);
        dory.b_lin      = make_buf((size_t)Bmax * H * 4ULL, S, DL);
        dory.b_ssave    = make_buf((size_t)Bmax * H * 4ULL, S, DL);
        dory.b_adap     = make_buf((size_t)Bmax * R * 4ULL, S, DL);
        dory.b_tmp_adap = make_buf((size_t)Bmax * H * 4ULL, S, DL);
        dory.b_qraw     = make_buf((size_t)Bmax * cd * 4ULL, S, DL);
        dory.b_qact     = make_buf((size_t)Bmax * cd * 4ULL, S, DL);
        dory.b_z        = make_buf((size_t)Bmax * vd * 4ULL, S, DL);
        dory.b_ab       = make_buf((size_t)Bmax * (1 + m_hh) * hv * 4ULL, S, DL);
        dory.b_tmp_v    = make_buf((size_t)Bmax * m_hh * vd * 4ULL, S, DL);
        dory.b_tmp_k    = make_buf((size_t)Bmax * m_hh * kd * 4ULL, S, DL);
        dory.b_tmp_q    = make_buf((size_t)Bmax * kd * 4ULL, S, DL);
        dory.b_tmp_b    = make_buf((size_t)Bmax * m_hh * hv * 4ULL, S, DL);
        dory.b_zero     = make_buf(256ULL, S, DL);

        // MoE scratch buffers (ONLY when C.is_moe)
        if (C.is_moe) {
            const size_t cap_hits = (size_t)Bmax * (size_t)TK + (size_t)Bmax;
            const size_t meta_cap = std::max<size_t>(4ULL, (((size_t)Bmax * (size_t)TK) + 3ULL) & ~3ULL);
            const size_t rlog_elems = std::max<size_t>((size_t)H + (size_t)NE + 16ULL,
                                                       (size_t)Bmax * (size_t)NE + 16ULL);
            dory.moe_meta_cap_hits = (uint32_t)meta_cap;
            dory.b_moe_rb         = make_host_cached_buf((size_t)Bmax * (size_t)H * 4ULL + 256ULL, S);
            dory.b_moe_sh_sub     = make_buf((size_t)Bmax * (size_t)H * 4ULL, S, DL);
            dory.b_moe_rlog       = make_buf(rlog_elems * 4ULL, S, DL);
            dory.b_moe_route      = make_buf(((size_t)TK + 4ULL) * 8ULL, S, DL);
            dory.b_moe_xin        = make_buf(cap_hits * (size_t)H * 4ULL, S, DL);
            dory.b_moe_eh         = make_buf(cap_hits * (size_t)MI * 4ULL, S, DL);
            dory.b_moe_out        = make_buf(cap_hits * (size_t)H * 4ULL, S, DL);
            dory.b_moe_batch_meta = make_buf((512ULL + 9ULL * meta_cap) * 4ULL, S, DL);
            dory.b_moe_indirect   = make_buf(64ULL, S | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, DL);
        }

        dory2_upload_loop_cond(C.dory_num_loops);

        if (std::getenv("OROCHI_DORY_SELF_SPEC") && std::atoi(std::getenv("OROCHI_DORY_SELF_SPEC")) != 0) {
            dory.self_spec_enabled = true;
            dory.b_spec_state = make_buf(b_state.size, S, DL);
            dory.b_spec_conv  = make_buf(b_conv.size,  S, DL);
        }

        // 5. Create Vulkan compute pipelines
        p_attn         = make_pipe_mem(attn_gqa_step_spv, attn_gqa_step_spv_len,
                                       {b_q_b, b_k_b, b_v_b, b_misc, b_qrot_b, b_kcache, b_vcache, b_aout_b, b_attn_split, b_idx_sel}, 96, true);
        p_attn_prefill = make_pipe_mem(attn_gqa_prefill_spv, attn_gqa_prefill_spv_len,
                                       {b_q_b, b_k_b, b_v_b, b_misc, b_qrot_b, b_kcache, b_vcache, b_aout_b, b_idx_sel, b_mrope_pos}, 104, true);
        p_add_sub_b    = make_pipe_mem(vec_ops_spv, vec_ops_spv_len, {b_sub_b, b_sub_b, b_x_b}, 16, false);

        dory.p_gdp_step   = make_pipe_mem(dory2_gdp_step_spv, dory2_gdp_step_spv_len,
                                          {b_state, dory.b_qact, dory.b_z, dory.b_ab, b_misc, b_aout_b}, 64, true);
        dory.p_gdp_batch  = make_pipe_mem(dory2_gdp_batch_spv, dory2_gdp_batch_spv_len,
                                          {b_state, dory.b_qact, dory.b_z, dory.b_ab, b_misc, b_aout_b}, 64, true);
        VkBuf& wb0 = dory.bf16_slabs[0];
        dory.p_conv       = make_pipe_mem(dory2_loop_ops_spv, dory2_loop_ops_spv_len,
                                          {dory.b_qraw, dory.b_zero, dory.b_cond, b_misc, b_conv, wb0, dory.b_qact}, 64, false);
        dory.p_norm       = make_pipe_mem(dory2_loop_ops_spv, dory2_loop_ops_spv_len,
                                          {b_x_b, dory.b_hin, dory.b_cond, b_misc, b_conv, wb0, b_xn_b}, 64, false);
        dory.p_entry_norm = make_pipe_mem(dory2_loop_ops_spv, dory2_loop_ops_spv_len,
                                          {dory.b_lin, dory.b_hin, dory.b_cond, b_misc, dory.b_ssave, wb0, b_x_b}, 64, false);
        dory.p_res        = make_pipe_mem(dory2_loop_ops_spv, dory2_loop_ops_spv_len,
                                          {b_x_b, b_sub_b, dory.b_cond, b_misc, b_conv, wb0, b_x_b}, 64, false);
        dory.p_res_norm   = make_pipe_mem(dory2_loop_ops_spv, dory2_loop_ops_spv_len,
                                          {b_x_b, b_sub_b, dory.b_cond, b_misc, b_conv, wb0, b_xn_b}, 64, false);
        p_lm_topk         = make_pipe_mem(lm_topk_spv, lm_topk_spv_len,
                                          {b_lm_out, b_lm_topk_tmp, b_lm_topk_rb}, 28, true);
        dory.p_agate      = make_pipe_mem(dory2_loop_ops_spv, dory2_loop_ops_spv_len,
                                          {dory.b_adap, dory.b_zero, dory.b_cond, b_misc, b_conv, wb0, dory.b_adap}, 64, false);
        dory.p_exit       = make_pipe_mem(dory2_loop_ops_spv, dory2_loop_ops_spv_len,
                                          {dory.b_ssave, b_x_b, dory.b_cond, b_misc, b_conv, wb0, b_x_b}, 64, false);
        dory.p_relu2_h    = make_pipe_mem(dory2_loop_ops_spv, dory2_loop_ops_spv_len,
                                          {b_h_b, dory.b_zero, dory.b_cond, b_misc, b_conv, wb0, b_h_b}, 64, false);
        dory.p_bias_su    = make_pipe_mem(dory2_loop_ops_spv, dory2_loop_ops_spv_len,
                                          {dory.b_cond, dory.b_zero, dory.b_cond, b_misc, b_conv, wb0, dory.b_cond}, 64, false);
        dory.p_add_adap_xn = make_pipe_mem(dory2_loop_ops_spv, dory2_loop_ops_spv_len,
                                           {b_xn_b, dory.b_tmp_adap, dory.b_cond, b_misc, b_conv, wb0, b_xn_b}, 64, false);

        // 5a. Trunk linear pipelines (BF16 slabs OR multi-slab quantized S8/S4)
        if (model.dory.trunk_fmt == 0) {
            const size_t nsl = dory.bf16_slabs.size();
            auto make_mm = [&](std::vector<VkPipe>& dst, VkBuf& bx, VkBuf& bout) {
                dst.resize(nsl);
                for (size_t s = 0; s < nsl; ++s) {
                    dst[s] = make_pipe_mem(dory2_loop_ops_spv, dory2_loop_ops_spv_len,
                                           {bx, dory.b_zero, dory.b_cond, b_misc, b_conv, dory.bf16_slabs[s], bout}, 64, false);
                }
            };
            make_mm(dory.p_mm_xn_q,     b_xn_b,       b_q_b);
            make_mm(dory.p_mm_xn_k,     b_xn_b,       b_k_b);
            make_mm(dory.p_mm_xn_v,     b_xn_b,       b_v_b);
            make_mm(dory.p_mm_xn_h,     b_xn_b,       b_h_b);
            make_mm(dory.p_mm_xn_adap,  b_xn_b,       dory.b_adap);
            make_mm(dory.p_mm_xn_qraw,  b_xn_b,       dory.b_qraw);
            make_mm(dory.p_mm_xn_tv,    b_xn_b,       dory.b_tmp_v);
            make_mm(dory.p_mm_xn_tk,    b_xn_b,       dory.b_tmp_k);
            make_mm(dory.p_mm_xn_tq,    b_xn_b,       dory.b_tmp_q);
            make_mm(dory.p_mm_xn_z,     b_xn_b,       dory.b_z);
            make_mm(dory.p_mm_xn_ab,    b_xn_b,       dory.b_ab);
            make_mm(dory.p_mm_xn_lm,    b_xn_b,       b_lm_out);
            make_mm(dory.p_mm_h_sub,    b_h_b,        b_sub_b);
            if (C.is_moe) make_mm(dory.p_mm_h_shsub, b_h_b, dory.b_moe_sh_sub);
            make_mm(dory.p_mm_aout_sub, b_aout_b,     b_sub_b);
            make_mm(dory.p_mm_adap_xn,  dory.b_adap,  b_xn_b);
            make_mm(dory.p_mm_lin_cond, dory.b_lin,   dory.b_cond);
        } else {
            const size_t nqs = dory.q_slabs.size();
            // Identify which q_slabs actually hold trunk/shexp matrices (avoid allocating unused trunk pipes on expert-only slabs!)
            std::vector<uint8_t> trunk_used(nqs, 0);
            bool q_slab_ok = true;
            auto mark_q = [&](const S4Matrix& m) {
                if (m.M > 0) {
                    if (m.slab_id < 0 || (size_t)m.slab_id >= nqs || dory.q_slab_fmt[(size_t)m.slab_id] != m.fmt) {
                        fprintf(stderr, "[OROCHI DORY2 ERR] Q-slab format mismatch (slab=%d fmt=%u slab_fmt=%u)\n",
                                m.slab_id, (unsigned)m.fmt,
                                (m.slab_id >= 0 && (size_t)m.slab_id < nqs) ? (unsigned)dory.q_slab_fmt[(size_t)m.slab_id] : 255u);
                        q_slab_ok = false;
                        return;
                    }
                    trunk_used[(size_t)m.slab_id] = 1;
                }
            };
            mark_q(model.dory.state_update.q);
            mark_q(model.dory.lm_head_q);
            for (const auto& L : model.dory.layers) {
                mark_q(L.adapter_down_q); mark_q(L.adapter_up_q);
                mark_q(L.ffn_up_q); mark_q(L.ffn_down_q);
                mark_q(L.shexp_up_q); mark_q(L.shexp_down_q);
                mark_q(L.wq_q); mark_q(L.wk_q); mark_q(L.wv_q); mark_q(L.wo_q);
                mark_q(L.gq_q); mark_q(L.gk_q); mark_q(L.gv_q); mark_q(L.gz_q);
                mark_q(L.ga_q); mark_q(L.gb_q); mark_q(L.gout_q);
            }
            if (!q_slab_ok) return false;
            dory.tiled_gemm_ok = has_shader_f16 && !std::getenv("OROCHI_NO_TILED");
            auto make_qs = [&](std::vector<VkPipe>& dst, VkBuf& bx, VkBuf& bout) {
                dst.resize(nqs);
                for (size_t s = 0; s < nqs; ++s) {
                    if (!trunk_used[s]) continue;
                    const bool is_s8 = (dory.q_slab_fmt[s] == FMT_S8);
                    dst[s] = make_pipe_mem(is_s8 ? gemv_s8_off_spv : gemv_s4_off_spv,
                                           is_s8 ? gemv_s8_off_spv_len : gemv_s4_off_spv_len,
                                           {dory.q_slabs[s], dory.q_slabs[s], bx, bout}, 32, true);
                }
            };
            auto make_qb = [&](Dory2EngineState::DoryBatchPipe& dst, VkBuf& bx, VkBuf& bout) {
                dst.batch.resize(nqs);
                if (dory.tiled_gemm_ok) dst.tiled.resize(nqs);
                for (size_t s = 0; s < nqs; ++s) {
                    if (!trunk_used[s]) continue;
                    const bool is_s8 = (dory.q_slab_fmt[s] == FMT_S8);
                    dst.batch[s] = make_pipe_mem(is_s8 ? gemm_s8_batch_spv : gemm_s4_batch_spv,
                                                 is_s8 ? gemm_s8_batch_spv_len : gemm_s4_batch_spv_len,
                                                 {dory.q_slabs[s], dory.q_slabs[s], bx, bout}, 32, true);
                    if (dory.tiled_gemm_ok) {
                        dst.tiled[s] = make_pipe_mem(is_s8 ? gemm_s8_tiled_spv : gemm_s4_tiled_spv,
                                                     is_s8 ? gemm_s8_tiled_spv_len : gemm_s4_tiled_spv_len,
                                                     {dory.q_slabs[s], dory.q_slabs[s], bx, bout}, 32, false);
                    }
                }
            };
            make_qs(dory.p_q_xn_q, b_xn_b, b_q_b); make_qs(dory.p_q_xn_k, b_xn_b, b_k_b);
            make_qs(dory.p_q_xn_v, b_xn_b, b_v_b); make_qs(dory.p_q_xn_h, b_xn_b, b_h_b);
            // [v2.8-perf] dory.p_q_xn_adap uses dory2_loop_ops mode 9 (fused S8/S4 adapter_down + agate, 128 WGs for M=256!)
            dory.p_q_xn_adap.resize(nqs);
            for (size_t s = 0; s < nqs; ++s) {
                if (!trunk_used[s]) continue;
                dory.p_q_xn_adap[s] = make_pipe_mem(dory2_loop_ops_spv, dory2_loop_ops_spv_len,
                                                    {b_xn_b, dory.b_zero, dory.b_cond, b_misc, b_conv, dory.q_slabs[s], dory.b_adap},
                                                    64, false);
            }
            make_qs(dory.p_q_xn_qraw, b_xn_b, dory.b_qraw);
            make_qs(dory.p_q_xn_tv, b_xn_b, dory.b_tmp_v); make_qs(dory.p_q_xn_tk, b_xn_b, dory.b_tmp_k);
            make_qs(dory.p_q_xn_tq, b_xn_b, dory.b_tmp_q); make_qs(dory.p_q_xn_z, b_xn_b, dory.b_z);
            make_qs(dory.p_q_xn_ab, b_xn_b, dory.b_ab);    make_qs(dory.p_q_xn_lm, b_xn_b, b_lm_out);
            make_qs(dory.p_q_h_sub, b_h_b, b_sub_b);
            if (C.is_moe) make_qs(dory.p_q_h_shsub, b_h_b, dory.b_moe_sh_sub);
            make_qs(dory.p_q_aout_sub, b_aout_b, b_sub_b);
            make_qs(dory.p_q_adap_xn, dory.b_adap, b_xn_b);
            make_qs(dory.p_q_lin_cond, dory.b_lin, dory.b_cond);

            make_qb(dory.p_qb_xn_q, b_xn_b, b_q_b); make_qb(dory.p_qb_xn_k, b_xn_b, b_k_b);
            make_qb(dory.p_qb_xn_v, b_xn_b, b_v_b); make_qb(dory.p_qb_xn_h, b_xn_b, b_h_b);
            make_qb(dory.p_qb_xn_adap, b_xn_b, dory.b_adap);
            make_qb(dory.p_qb_xn_tv, b_xn_b, dory.b_tmp_v); make_qb(dory.p_qb_xn_tk, b_xn_b, dory.b_tmp_k);
            make_qb(dory.p_qb_xn_tq, b_xn_b, dory.b_tmp_q); make_qb(dory.p_qb_xn_z, b_xn_b, dory.b_z);
            make_qb(dory.p_qb_xn_ab, b_xn_b, dory.b_ab);    make_qb(dory.p_qb_xn_tb, b_xn_b, dory.b_tmp_b);
            make_qb(dory.p_qb_xn_lm, b_xn_b, b_lm_out);
            make_qb(dory.p_qb_h_sub, b_h_b, b_sub_b);
            make_qb(dory.p_qb_aout_sub, b_aout_b, b_sub_b);
            make_qb(dory.p_qb_adap_xn, dory.b_adap, b_xn_b);
            make_qb(dory.p_qb_lin_cond, dory.b_lin, dory.b_tmp_adap);
            make_qb(dory.p_qb_adap_tmp, dory.b_adap, dory.b_tmp_adap);
        }

        // 5b. Dory2-MoE routed expert pipelines (BF16 slabs OR multi-slab quantized S8/S4 + All-GPU S4 fast path!)
        if (C.is_moe) {
            VkPhysicalDeviceProperties moe_pr{};
            vkGetPhysicalDeviceProperties(phys, &moe_pr);
            VkDeviceSize ssbo_align = std::max<VkDeviceSize>(16ULL, moe_pr.limits.minStorageBufferOffsetAlignment);
            dory.moe_dyn_ok = (MI > 0) && ((H & 3) == 0) && ((MI & 31) == 0) &&
                              (((VkDeviceSize)H * 4ULL) % ssbo_align == 0ULL) &&
                              (((VkDeviceSize)MI * 4ULL) % ssbo_align == 0ULL);

            if (dory.moe_dyn_ok) {
                const VkDeviceSize r_h1 = (VkDeviceSize)H * 4ULL;
                dory.p_moe_add_dyn = make_pipe_dyn(vec_ops_spv, vec_ops_spv_len,
                                                   {dory.b_moe_out, dory.b_moe_out, b_sub_b}, {1, 0, 1},
                                                   {r_h1, dory.b_moe_out.size, r_h1}, 16, false);
            } else {
                dory.p_moe_add_plain = make_pipe_mem(vec_ops_spv, vec_ops_spv_len,
                                                     {dory.b_tmp_adap, dory.b_tmp_adap, dory.b_moe_sh_sub}, 16, false);
            }

            if (model.dory.moe_exp_fmt == 0) {
                const size_t nsl = dory.bf16_slabs.size();
                dory.p_mm_moe_up.resize(nsl);
                dory.p_mm_moe_dn.resize(nsl);
                for (size_t s = 0; s < nsl; ++s) {
                    dory.p_mm_moe_up[s] = make_pipe_mem(dory2_loop_ops_spv, dory2_loop_ops_spv_len,
                                                        {dory.b_moe_xin, dory.b_zero, dory.b_cond, b_misc, b_conv, dory.bf16_slabs[s], dory.b_moe_eh}, 64, false);
                    dory.p_mm_moe_dn[s] = make_pipe_mem(dory2_loop_ops_spv, dory2_loop_ops_spv_len,
                                                        {dory.b_moe_eh, dory.b_zero, dory.b_cond, b_misc, b_conv, dory.bf16_slabs[s], dory.b_moe_out}, 64, false);
                }
            } else {
                const size_t nqs = dory.q_slabs.size();
                std::vector<uint8_t> exp_used(nqs, 0);
                for (const auto& L : model.dory.layers) {
                    if (L.is_moe && L.exp_slab_id >= 0 && (size_t)L.exp_slab_id < nqs)
                        exp_used[(size_t)L.exp_slab_id] = 1;
                }
                dory.p_moe_relu2_eh = make_pipe_mem(relu2_moe_ops_spv, relu2_moe_ops_spv_len,
                                                    {dory.b_moe_eh, b_misc, dory.b_moe_eh, b_idx_sel}, 32, false);
                dory.p_q_moe_up.resize(nqs);
                dory.p_q_moe_dn.resize(nqs);
                dory.p_qb_moe_up_dyn.resize(nqs);
                dory.p_qb_moe_dn_dyn.resize(nqs);
                dory.p_qbt_moe_up_dyn.resize(nqs);
                dory.p_qbt_moe_dn_dyn.resize(nqs);
                dory.p_moe_allgpu.resize(nqs);
                dory.p_moe_gemm_up.resize(nqs);
                dory.p_moe_gemm_dn.resize(nqs);

                const bool wave32_ok = can_force_wave32 || (default_subgroup_size == 32u);
                const bool s4_allgpu_shape = wave32_ok && C.use_sigmoid_router &&
                                             (std::fabs(C.dory_router_norm_eps - 6.103515625e-5f) < 1e-7f) &&
                                             (H % 128 == 0) && (MI % 128 == 0) && (NE <= 256) && (TK <= 16);
                if (s4_allgpu_shape) {
                    dory.p_moe_router = make_pipe_mem(router_fp32_spv, router_fp32_spv_len,
                                                      {b_misc, b_xn_b, dory.b_moe_rlog}, 16, true);
                    dory.moe_allgpu_ok = true;
                }

                bool disable_allgpu_batch = false;
                if (const char* eb = std::getenv("OROCHI_DORY_MOE_ALLGPU_BATCH"); eb && eb[0] && std::atoi(eb) == 0)
                    disable_allgpu_batch = true;
                if (const char* en = std::getenv("OROCHI_NO_ALLGPU_MOE_BATCH"); en && en[0] && std::atoi(en) != 0)
                    disable_allgpu_batch = true;
                const bool batch_align_ok = (model.dory.moe_exp_fmt == 2)
                    ? ((H % 128 == 0) && (MI % 128 == 0))
                    : ((H % 32 == 0) && (MI % 32 == 0));
                if (!disable_allgpu_batch && wave32_ok && batch_align_ok &&
                    H > 0 && MI > 0 && NE >= 1 && NE <= 256 && TK >= 1 && TK <= 16 && TK <= NE) {
                    dory.p_moe_route_batch = make_pipe_mem(
                        dory2_moe_route_spv, dory2_moe_route_spv_len,
                        {b_misc, b_xn_b, dory.b_moe_rlog, dory.b_moe_batch_meta,
                         dory.b_moe_indirect, dory.b_moe_out, b_sub_b},
                        (uint32_t)sizeof(Dory2MoeRoutePC), true);
                    dory.moe_batch_allgpu_ok = true;
                }

                const VkDeviceSize r_xin = (VkDeviceSize)Bmax * (VkDeviceSize)H * 4ULL;
                const VkDeviceSize r_mi  = (VkDeviceSize)Bmax * (VkDeviceSize)MI * 4ULL;
                const bool moe_tiled_shape = has_shader_f16 && !std::getenv("OROCHI_NO_TILED") &&
                                             (H % 128 == 0) && (MI % 128 == 0);
                for (size_t s = 0; s < nqs; ++s) {
                    if (!exp_used[s]) continue;
                    const bool is_s8 = (dory.q_slab_fmt[s] == FMT_S8);
                    const VkBuf& qs = dory.q_slabs[s];
                    dory.p_q_moe_up[s] = make_pipe_mem(is_s8 ? gemv_s8_off_spv : gemv_s4_off_spv,
                                                       is_s8 ? gemv_s8_off_spv_len : gemv_s4_off_spv_len,
                                                       {qs, qs, dory.b_moe_xin, dory.b_moe_eh}, 32, true);
                    dory.p_q_moe_dn[s] = make_pipe_mem(is_s8 ? gemv_s8_off_spv : gemv_s4_off_spv,
                                                       is_s8 ? gemv_s8_off_spv_len : gemv_s4_off_spv_len,
                                                       {qs, qs, dory.b_moe_eh, dory.b_moe_out}, 32, true);
                    if (dory.moe_dyn_ok) {
                        dory.p_qb_moe_up_dyn[s] = make_pipe_dyn(is_s8 ? gemm_s8_batch_spv : gemm_s4_batch_spv,
                                                                is_s8 ? gemm_s8_batch_spv_len : gemm_s4_batch_spv_len,
                                                                {qs, qs, dory.b_moe_xin, dory.b_moe_eh}, {0, 0, 1, 1},
                                                                {qs.size, qs.size, r_xin, r_mi}, 32, true);
                        dory.p_qb_moe_dn_dyn[s] = make_pipe_dyn(is_s8 ? gemm_s8_batch_spv : gemm_s4_batch_spv,
                                                                is_s8 ? gemm_s8_batch_spv_len : gemm_s4_batch_spv_len,
                                                                {qs, qs, dory.b_moe_eh, dory.b_moe_out}, {0, 0, 1, 1},
                                                                {qs.size, qs.size, r_mi, r_xin}, 32, true);
                        if (moe_tiled_shape) {
                            dory.p_qbt_moe_up_dyn[s] = make_pipe_dyn(is_s8 ? gemm_s8_tiled_spv : gemm_s4_tiled_spv,
                                                                     is_s8 ? gemm_s8_tiled_spv_len : gemm_s4_tiled_spv_len,
                                                                     {qs, qs, dory.b_moe_xin, dory.b_moe_eh}, {0, 0, 1, 1},
                                                                     {qs.size, qs.size, r_xin, r_mi}, 32, false);
                            dory.p_qbt_moe_dn_dyn[s] = make_pipe_dyn(is_s8 ? gemm_s8_tiled_spv : gemm_s4_tiled_spv,
                                                                     is_s8 ? gemm_s8_tiled_spv_len : gemm_s4_tiled_spv_len,
                                                                     {qs, qs, dory.b_moe_eh, dory.b_moe_out}, {0, 0, 1, 1},
                                                                     {qs.size, qs.size, r_mi, r_xin}, 32, false);
                        }
                    }
                    if (!is_s8 && dory.moe_allgpu_ok) {
                        dory.p_moe_allgpu[s] = make_pipe_mem(mtp_moe_allgpu_spv, mtp_moe_allgpu_spv_len,
                            {qs, qs, b_xn_b, dory.b_moe_rlog, dory.b_moe_route,
                             dory.b_moe_eh, dory.b_moe_sh_sub, b_sub_b, b_misc, dory.b_moe_eh}, 76, true);
                    }
                    if (dory.moe_batch_allgpu_ok) {
                        const unsigned char* g_spv = is_s8 ? dory2_moe_gemm_s8_spv : dory2_moe_gemm_s4_spv;
                        const unsigned int   g_len = is_s8 ? dory2_moe_gemm_s8_spv_len : dory2_moe_gemm_s4_spv_len;
                        dory.p_moe_gemm_up[s] = make_pipe_mem(g_spv, g_len,
                            {qs, qs, b_xn_b, dory.b_moe_eh, dory.b_moe_batch_meta},
                            (uint32_t)sizeof(Dory2MoeGemmPC), true);
                        dory.p_moe_gemm_dn[s] = make_pipe_mem(g_spv, g_len,
                            {qs, qs, dory.b_moe_eh, dory.b_moe_out, dory.b_moe_batch_meta},
                            (uint32_t)sizeof(Dory2MoeGemmPC), true);
                    }
                }
            }
        }

        lm_scores.resize((size_t)V);
        cpu_xq.resize((size_t)H);
        dory.initialized = true;
        reset();
        save_pipeline_cache();
        auto fmt_str = [](uint8_t f) -> const char* { return (f == 0) ? "BF16" : ((f == 1) ? "S8" : "S4"); };
        if (C.is_moe) {
            printf("[OROCHI READY] Dory2-MoE GPU=%s | trunk=%s shexp=%s exp=%s (%dE top-%d, allgpu_b1=%d, allgpu_pf=%d, tiled_pf=%d) | K=%d/%d | KV=%s %s%s (%.2f GiB @ %d) | GDP+conv=%.2f MiB | VRAM=%.2f / %.2f GiB\n",
                   gpu_name.c_str(), fmt_str(model.dory.trunk_fmt), fmt_str(model.dory.shexp_fmt), fmt_str(model.dory.moe_exp_fmt),
                   NE, TK, (int)(dory.moe_allgpu_ok && model.dory.moe_exp_fmt == 2), (int)dory.moe_batch_allgpu_ok, (int)dory.tiled_gemm_ok,
                   C.dory_num_loops, C.dory_max_loops,
                   C.dory_kv_last_loop ? "last_loop" : "per_loop",
                   kv_s8_active ? "S8" : "S4",
                   kv_vault.active ? "+Vault" : "",
                   (double)(kv_sz * 2ULL) / 1073741824.0, max_ctx,
                   (double)(b_state.size + b_conv.size) / 1048576.0,
                   vram_used_gib, (double)total_vram_bytes / 1073741824.0);
        } else {
            printf("[OROCHI READY] Dory2.0-4B GPU=%s | %s | K=%d/%d | KV=%s %s%s (%.2f GiB @ %d) | GDP+conv=%.2f MiB | VRAM=%.2f / %.2f GiB\n",
                   gpu_name.c_str(),
                   model.dory.bf16_mode ? "BF16-lossless" : (s8_active ? "S8-JIT" : "S4-JIT"),
                   C.dory_num_loops, C.dory_max_loops,
                   C.dory_kv_last_loop ? "last_loop" : "per_loop",
                   kv_s8_active ? "S8" : "S4",
                   kv_vault.active ? "+Vault" : "",
                   (double)(kv_sz * 2ULL) / 1073741824.0, max_ctx,
                   (double)(b_state.size + b_conv.size) / 1048576.0,
                   vram_used_gib, (double)total_vram_bytes / 1073741824.0);
        }
        fflush(stdout);
        return true;
    }

    void dory2_emit_bf16_mm(const std::vector<VkPipe>& pipes, const JitPackedModel::Bf16Mat& W,
                            uint32_t B, uint32_t x_off = 0u, uint32_t out_off = 0u,
                            uint32_t bias_off = 0xFFFFFFFFu, uint32_t act = 0u, bool accumulate = false,
                            uint32_t agate_off = 0xFFFFFFFFu) {
        uint32_t flags = ((bias_off != 0xFFFFFFFFu) ? 1u : 0u) | ((act & 3u) << 1u) |
                         (accumulate ? 8u : 0u) | ((agate_off != 0xFFFFFFFFu) ? 16u : 0u);
        Dory2LoopPC pc{6u, 0u, B, (uint32_t)W.M, (uint32_t)W.K,
                       (uint32_t)W.off_u32, (bias_off != 0xFFFFFFFFu ? bias_off : 0u),
                       (agate_off != 0xFFFFFFFFu ? agate_off : 0u), 0u,
                       x_off, 0u, out_off, 0.0f, flags, 0u, 0u};
        dispatch2d(pipes[(size_t)W.slab_id], &pc, sizeof(pc), ((uint32_t)W.M + 3u) / 4u, B);
    }

    void dory2_emit_q_mm(const std::vector<VkPipe>& p_step, const Dory2EngineState::DoryBatchPipe& p_batch, const S4Matrix& W,
                         uint32_t B, uint32_t x_off_f = 0u, uint32_t y_off_f = 0u, uint32_t add_mode = 0u) {
        const size_t sid = (size_t)W.slab_id;
        if (B == 1u) {
            struct GemvPC { uint32_t q, s, xo, yo, M, K, add; float sc; };
            GemvPC pc{(uint32_t)(W.off_q >> 4), (uint32_t)(W.off_s >> 2), x_off_f >> 2, y_off_f,
                      (uint32_t)W.M, (uint32_t)W.K, add_mode, 1.0f};
            dispatch(p_step[sid], &pc, sizeof(pc), ((uint32_t)W.M + 7u) / 8u);
        } else {
            if (x_off_f != 0u || y_off_f != 0u) {
                fprintf(stderr, "[OROCHI DORY2 ERR] dory2_emit_q_mm B>1 does not support nonzero x_off_f/y_off_f (%u/%u)\n",
                        x_off_f, y_off_f);
                std::abort();
            }
            struct GemmPC { uint32_t q, s, xs, ys, M, K, B; float sc; };
            GemmPC pc{(uint32_t)(W.off_q >> 4), (uint32_t)(W.off_s >> 2), (uint32_t)W.K >> 2, (uint32_t)W.M,
                      (uint32_t)W.M, (uint32_t)W.K, B, 1.0f};
            const bool k_ok = (dory.q_slab_fmt[sid] == FMT_S8) ? ((W.K & 31) == 0) : ((W.K & 127) == 0);
            // BM=64xBN=64 tiled GEMM saturates 72+ CUs only on wide projections (M >= 8192, e.g. SI=12288, gv=9216);
            // narrower M <= 4096 matrices keep higher CU occupancy with 16x16 gemm_*_batch at B <= 64.
            if (B >= 32u && W.M >= 8192 && k_ok && sid < p_batch.tiled.size() && p_batch.tiled[sid].pipe != VK_NULL_HANDLE) {
                dispatch2d(p_batch.tiled[sid], &pc, sizeof(pc), ((uint32_t)W.M + 63u) / 64u, (B + 63u) / 64u);
            } else {
                dispatch2d(p_batch.batch[sid], &pc, sizeof(pc), ((uint32_t)W.M + 15u) / 16u, (B + 15u) / 16u);
            }
        }
    }

    void dory2_dispatch2d_dyn(const VkPipe& p, const void* pc, uint32_t sz,
                              const uint32_t* dyn_offs, uint32_t n_dyn, uint32_t gx, uint32_t gy) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, n_dyn, dyn_offs);
        if (sz) vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sz, pc);
        vkCmdDispatch(cmd, gx, gy, 1u);
    }

    inline void dory2_indirect_dispatch_barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    inline void dory2_dispatch_indirect(const VkPipe& p, const void* pc, uint32_t sz,
                                        const VkBuf& ind_buf, VkDeviceSize ind_off) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, 0, nullptr);
        if (sz) vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sz, pc);
        vkCmdDispatchIndirect(cmd, ind_buf.buf, ind_off);
    }

    // Dory2SparseMoE layer execution ('E'): writes exact (shared_out + routed_out) into b_sub_b [B, H]
    void dory2_record_moe(const JitPackedModel::DoryLayer& L, int B) {
        const auto& C = model.cfg;
        const bool bf16_trunk = (model.dory.trunk_fmt == 0);
        const uint32_t H  = (uint32_t)C.hidden_size;
        const uint32_t Bu = (uint32_t)B;
        const int NE = C.num_experts;
        const int TK = C.num_experts_per_tok;
        const int MI = C.moe_intermediate_size;
        const int SI = C.shared_expert_intermediate_size;

        // Fast Path: All-GPU Zero-Sync B == 1 S4 MoE (1 cmdbuf per entire token!)
        if (B == 1 && dory.moe_allgpu_ok && model.dory.moe_exp_fmt == 2 &&
            L.exp_slab_id >= 0 && (size_t)L.exp_slab_id < dory.p_moe_allgpu.size() &&
            dory.p_moe_allgpu[(size_t)L.exp_slab_id].pipe != VK_NULL_HANDLE) {
            struct RouterPC { uint32_t ro, so, H, ne; };
            struct MoeAllGpuPC {
                uint32_t mode, H, MI, NE, TK, flags, act_mode, rbias_off;
                uint32_t eb_u4, eb_s32, eo_u4, eo_s32;
                uint32_t ogq, ogs, ouq, ous, odq, ods;
                float scale;
            };
            const uint32_t mflags = (C.use_sigmoid_router ? 1u : 0u) |
                                    (C.norm_topk_prob ? 2u : 0u) |
                                    (L.has_shared_expert ? 8u : 0u) |
                                    (L.has_router_bias ? 16u : 0u) |
                                    32u /*nemotron_eps 6.103515625e-5*/ |
                                    128u /*rlog_off_H*/;
            MoeAllGpuPC mpc{
                0u, H, (uint32_t)MI, (uint32_t)NE, (uint32_t)TK,
                mflags, 5u /*Non-Gated ReLU^2*/, L.has_router_bias ? L.router_bias_off : 0u,
                (uint32_t)(L.exp_base_off >> 4), (uint32_t)(L.exp_base_off >> 2),
                (uint32_t)(model.dory.exp_one_bytes >> 4), (uint32_t)(model.dory.exp_one_bytes >> 2),
                0u, 0u,
                (uint32_t)(model.dory.exp_off_uq >> 4), (uint32_t)(model.dory.exp_off_us >> 2),
                (uint32_t)(model.dory.exp_off_dq >> 4), (uint32_t)(model.dory.exp_off_ds >> 2),
                C.routed_scaling_factor
            };
            const VkPipe& pm = dory.p_moe_allgpu[(size_t)L.exp_slab_id];
            // Wave 1: Router GEMV || Shared Expert Up (+ fused ReLU^2!)
            RouterPC rpc{L.router_off, 0u, H, (uint32_t)NE};
            dispatch(dory.p_moe_router, &rpc, sizeof(rpc), ((uint32_t)NE + 4u) / 4u);
            if (L.has_shared_expert) {
                if (bf16_trunk) dory2_emit_bf16_mm(dory.p_mm_xn_h, L.shexp_up_bf16, 1u, 0u, 0u, 0xFFFFFFFFu, 2u /*relu2*/);
                else            dory2_emit_q_mm(dory.p_q_xn_h, dory.p_qb_xn_h, L.shexp_up_q, 1u, 0u, 0u, 2u /*relu2*/);
            }
            barrier();
            // Wave 2: Top-K Sigmoid+Bias Router (1 WG) || Shared Expert Down -> b_moe_sh_sub (saturates 72 CUs & keeps b_h_b hot in L2!)
            dispatch(pm, &mpc, sizeof(mpc), 1u);
            if (L.has_shared_expert) {
                if (bf16_trunk) dory2_emit_bf16_mm(dory.p_mm_h_shsub, L.shexp_down_bf16, 1u);
                else            dory2_emit_q_mm(dory.p_q_h_shsub, dory.p_qb_h_sub, L.shexp_down_q, 1u);
            }
            barrier();
            // Wave 3: All TK Routed Experts Up+ReLU^2
            mpc.mode = 1u;
            dispatch2d(pm, &mpc, sizeof(mpc), ((uint32_t)MI + 7u) / 8u, (uint32_t)TK);
            barrier();
            // Wave 4: Fused TK Experts Down + Weighted Reduce + Shared Add -> b_sub_b (add_res=0)
            mpc.mode = 2u;
            dispatch(pm, &mpc, sizeof(mpc), (H + 7u) / 8u);
            barrier();
            return;
        }

        // Fast Path: All-GPU Zero-Sync Batched MoE Prefill (S4 & S8 experts; 0 host syncs per layer!)
        // Toggle off with OROCHI_DORY_MOE_ALLGPU_BATCH=0 for A/B benchmarking against CPU reference.
        if (dory.moe_batch_allgpu_ok && B >= 1 && B <= dory.max_batch &&
            model.dory.moe_exp_fmt != 0 && L.exp_slab_id >= 0 &&
            (size_t)L.exp_slab_id < dory.p_moe_gemm_up.size() &&
            dory.p_moe_gemm_up[(size_t)L.exp_slab_id].pipe != VK_NULL_HANDLE &&
            dory.p_moe_gemm_dn[(size_t)L.exp_slab_id].pipe != VK_NULL_HANDLE) {
            const size_t sid = (size_t)L.exp_slab_id;
            const uint32_t cap = dory.moe_meta_cap_hits;
            const uint32_t off_re  = 512u;
            const uint32_t off_rw  = 512u + cap;
            const uint32_t off_rk  = 512u + 2u * cap;
            const uint32_t off_h2t = 512u + 3u * cap;
            const uint32_t off_t2h = 512u + 4u * cap;
            const uint32_t off_td  = 512u + 5u * cap;
            const uint32_t rflags  = (C.use_sigmoid_router ? 1u : 0u) |
                                     (C.norm_topk_prob ? 2u : 0u) |
                                     (L.has_shared_expert ? 4u : 0u);
            Dory2MoeRoutePC rpc{
                0u, Bu, H, (uint32_t)MI, (uint32_t)NE, (uint32_t)TK,
                L.router_off, L.has_router_bias ? L.router_bias_off : 0xFFFFFFFFu,
                rflags, C.routed_scaling_factor, C.dory_router_norm_eps,
                off_re, off_rw, off_rk, off_h2t, off_t2h, off_td,
                0u, 0u, 0u
            };

            // Wave 1: Batched Router GEMM (+ zero exp_count) || Shared Expert Up
            dispatch2d(dory.p_moe_route_batch, &rpc, sizeof(rpc), ((uint32_t)NE + 3u) / 4u, (Bu + 1u) / 2u);
            if (L.has_shared_expert) {
                if (bf16_trunk) dory2_emit_bf16_mm(dory.p_mm_xn_h, L.shexp_up_bf16, Bu, 0u, 0u, 0xFFFFFFFFu, 2u /*relu2*/);
                else            dory2_emit_q_mm(dory.p_q_xn_h, dory.p_qb_xn_h, L.shexp_up_q, Bu);
            }
            barrier();

            // Wave 2: Batched Top-K Router + atomic histogram || Shared Expert ReLU^2 (if quantized)
            rpc.mode = 1u;
            dispatch(dory.p_moe_route_batch, &rpc, sizeof(rpc), Bu);
            if (L.has_shared_expert && !bf16_trunk) {
                Dory2LoopPC r2pc{4u, 0u, Bu, (uint32_t)SI, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 4u /*relu2*/, 0u, 0u};
                dispatch(dory.p_relu2_h, &r2pc, sizeof(r2pc), (Bu * (uint32_t)SI + 255u) / 256u);
            }
            barrier();

            // Wave 3: Prefix Sum + Tile Schedule + Permutations + Indirect Args || Shared Expert Down -> b_sub_b
            rpc.mode = 2u;
            dispatch(dory.p_moe_route_batch, &rpc, sizeof(rpc), 1u);
            if (L.has_shared_expert) {
                if (bf16_trunk) dory2_emit_bf16_mm(dory.p_mm_h_sub, L.shexp_down_bf16, Bu);
                else            dory2_emit_q_mm(dory.p_q_h_sub, dory.p_qb_h_sub, L.shexp_down_q, Bu);
            }
            dory2_indirect_dispatch_barrier();

            // Wave 4: Single Indirect Grouped Expert Up + Fused ReLU^2 (zero-copy indirect gather from b_xn_b -> b_moe_eh)
            Dory2MoeGemmPC gpc_up{
                (uint32_t)((L.exp_base_off + model.dory.exp_off_uq) >> 4),
                (uint32_t)((L.exp_base_off + model.dory.exp_off_us) >> 2),
                (uint32_t)(model.dory.exp_one_bytes >> 4),
                (uint32_t)(model.dory.exp_one_bytes >> 2),
                (uint32_t)MI, H, off_td, off_h2t,
                3u /*bit0=indirect_x, bit1=apply_relu2*/, 0u, 0u, 0u
            };
            dory2_dispatch_indirect(dory.p_moe_gemm_up[sid], &gpc_up, sizeof(gpc_up), dory.b_moe_indirect, 0ULL);
            barrier();

            // Wave 5: Single Indirect Grouped Expert Down (contiguous b_moe_eh -> b_moe_out)
            Dory2MoeGemmPC gpc_dn{
                (uint32_t)((L.exp_base_off + model.dory.exp_off_dq) >> 4),
                (uint32_t)((L.exp_base_off + model.dory.exp_off_ds) >> 2),
                (uint32_t)(model.dory.exp_one_bytes >> 4),
                (uint32_t)(model.dory.exp_one_bytes >> 2),
                H, (uint32_t)MI, off_td, off_h2t,
                0u /*contiguous_x, linear store*/, 0u, 0u, 0u
            };
            dory2_dispatch_indirect(dory.p_moe_gemm_dn[sid], &gpc_dn, sizeof(gpc_dn), dory.b_moe_indirect, 16ULL);
            barrier();

            // Wave 6: Fused Weighted Scatter-Reduce + Shared Expert Add -> b_sub_b
            rpc.mode = 3u;
            dispatch2d(dory.p_moe_route_batch, &rpc, sizeof(rpc), (H + 255u) / 256u, Bu);
            barrier();
            return;
        }

        // General Grouped Sparse MoE Path (B>1 batch prefill in all modes, plus B=1 in BF16/S8/custom modes):
        // 1. Compute Shared Expert -> b_sub_b (or zero b_sub_b if no shared expert)
        if (L.has_shared_expert) {
            if (bf16_trunk) {
                dory2_emit_bf16_mm(dory.p_mm_xn_h, L.shexp_up_bf16, Bu, 0u, 0u, 0xFFFFFFFFu, 2u /*relu2*/);
                barrier();
                dory2_emit_bf16_mm(dory.p_mm_h_sub, L.shexp_down_bf16, Bu);
            } else {
                dory2_emit_q_mm(dory.p_q_xn_h, dory.p_qb_xn_h, L.shexp_up_q, Bu);
                barrier();
                Dory2LoopPC r2pc{4u, 0u, Bu, (uint32_t)SI, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 4u /*relu2*/, 0u, 0u};
                dispatch(dory.p_relu2_h, &r2pc, sizeof(r2pc), (Bu * (uint32_t)SI + 255u) / 256u);
                barrier();
                dory2_emit_q_mm(dory.p_q_h_sub, dory.p_qb_h_sub, L.shexp_down_q, Bu);
            }
            barrier();
        } else {
            vkCmdFillBuffer(cmd, b_sub_b.buf, 0, (VkDeviceSize)B * (VkDeviceSize)H * 4ULL, 0);
            transfer_barrier();
        }

        // 2. Read normalized hidden states b_xn_b [B, H] -> host for exact FP32 routing
        transfer_barrier();
        VkBufferCopy c_rb{0, 0, (VkDeviceSize)B * (VkDeviceSize)H * 4ULL};
        vkCmdCopyBuffer(cmd, b_xn_b.buf, dory.b_moe_rb.buf, 1, &c_rb);
        submit_and_wait();

        const float* x_host = (const float*)dory.b_moe_rb.mapped;
        const float* rw     = model.misc_f32.data() + L.router_off;
        const float* rbias  = L.has_router_bias ? (model.misc_f32.data() + L.router_bias_off) : nullptr;
        const double norm_eps = (C.dory_router_norm_eps > 0.0f) ? (double)C.dory_router_norm_eps : 1e-12;

        struct TokRoute { int exp; float wt; };
        std::vector<std::vector<TokRoute>> tok_routes((size_t)B, std::vector<TokRoute>((size_t)TK));
        auto route_one = [&](int b) {
            const float* xv = x_host + (size_t)b * (size_t)H;
            std::vector<float> logits((size_t)NE, 0.0f);
            std::vector<float> raw((size_t)NE, 0.0f);
            std::vector<std::pair<float, int>> sel((size_t)NE);
            for (int e = 0; e < NE; ++e) {
                const float* wr = rw + (size_t)e * (size_t)H;
                double acc = 0.0;
                for (uint32_t j = 0; j < H; ++j) acc += (double)wr[j] * (double)xv[j];
                logits[(size_t)e] = (float)acc;
            }
            if (C.use_sigmoid_router) {
                for (int e = 0; e < NE; ++e) {
                    float s = 1.0f / (1.0f + std::exp(-logits[(size_t)e]));
                    raw[(size_t)e] = s;
                    sel[(size_t)e] = {rbias ? (s + rbias[e]) : s, e};
                }
            } else {
                float mx = logits[0];
                for (int e = 1; e < NE; ++e) mx = std::max(mx, logits[(size_t)e]);
                double esum = 0.0;
                for (int e = 0; e < NE; ++e) {
                    raw[(size_t)e] = std::exp(logits[(size_t)e] - mx);
                    esum += (double)raw[(size_t)e];
                }
                double inv = 1.0 / std::max(esum, 1e-30);
                for (int e = 0; e < NE; ++e) {
                    raw[(size_t)e] = (float)((double)raw[(size_t)e] * inv);
                    sel[(size_t)e] = {rbias ? (raw[(size_t)e] + rbias[e]) : raw[(size_t)e], e};
                }
            }
            std::partial_sort(sel.begin(), sel.begin() + TK, sel.end(),
                              [](const auto& a, const auto& c) { return (a.first != c.first) ? (a.first > c.first) : (a.second < c.second); });
            double top_sum = 0.0;
            for (int k = 0; k < TK; ++k) top_sum += (double)raw[(size_t)sel[(size_t)k].second];
            double denom = std::max(norm_eps, top_sum);
            for (int k = 0; k < TK; ++k) {
                int e = sel[(size_t)k].second;
                double rw_k = (double)raw[(size_t)e];
                float wt = (float)((C.norm_topk_prob ? (rw_k / denom) : rw_k) * (double)C.routed_scaling_factor);
                tok_routes[(size_t)b][(size_t)k] = {e, wt};
            }
        };
        if (B >= 8) {
            pool.run([&](int tid, int nt) {
                for (int b = tid; b < B; b += nt) route_one(b);
            });
        } else {
            for (int b = 0; b < B; ++b) route_one(b);
        }

        // 3. Group token hits by active expert -> sparse batched dispatch
        struct HitItem { int tok; float wt; };
        struct ExpGroup { int exp; int off; int nh; };
        struct TokOutHit { int hit_idx; float wt; };
        std::vector<std::vector<HitItem>> by_exp((size_t)NE);
        for (int b = 0; b < B; ++b) {
            for (int k = 0; k < TK; ++k) {
                by_exp[(size_t)tok_routes[(size_t)b][(size_t)k].exp].push_back({b, tok_routes[(size_t)b][(size_t)k].wt});
            }
        }
        std::vector<ExpGroup> groups;
        groups.reserve((size_t)std::min(NE, B * TK));
        std::vector<std::vector<TokOutHit>> tok_outs((size_t)B);
        std::vector<VkBufferCopy> gather_copies;
        gather_copies.reserve((size_t)B * (size_t)TK);
        int total_hits = 0;
        for (int e = 0; e < NE; ++e) {
            if (by_exp[(size_t)e].empty()) continue;
            int nh = (int)by_exp[(size_t)e].size();
            groups.push_back({e, total_hits, nh});
            for (int i = 0; i < nh; ++i) {
                int hi = total_hits + i;
                int tk_b = by_exp[(size_t)e][(size_t)i].tok;
                gather_copies.push_back({(VkDeviceSize)tk_b * (VkDeviceSize)H * 4ULL,
                                         (VkDeviceSize)hi * (VkDeviceSize)H * 4ULL,
                                         (VkDeviceSize)H * 4ULL});
                tok_outs[(size_t)tk_b].push_back({hi, by_exp[(size_t)e][(size_t)i].wt});
            }
            total_hits += nh;
        }

        begin_cmd();
        if (total_hits == 0) return;

        vkCmdCopyBuffer(cmd, b_xn_b.buf, dory.b_moe_xin.buf, (uint32_t)gather_copies.size(), gather_copies.data());
        transfer_barrier();

        if (model.dory.moe_exp_fmt == 0) {
            // Lossless BF16 experts: fused Up+ReLU^2 -> Down
            for (const auto& grp : groups) {
                dory2_emit_bf16_mm(dory.p_mm_moe_up, L.exp_up_bf16[(size_t)grp.exp], (uint32_t)grp.nh,
                                   (uint32_t)((size_t)grp.off * H), (uint32_t)((size_t)grp.off * (size_t)MI),
                                   0xFFFFFFFFu, 2u /*relu2*/);
            }
            barrier();
            for (const auto& grp : groups) {
                dory2_emit_bf16_mm(dory.p_mm_moe_dn, L.exp_down_bf16[(size_t)grp.exp], (uint32_t)grp.nh,
                                   (uint32_t)((size_t)grp.off * (size_t)MI), (uint32_t)((size_t)grp.off * H));
            }
            barrier();
        } else {
            // Quantized S8/S4 experts: Up -> ReLU^2 -> Down
            const size_t sid = (size_t)L.exp_slab_id;
            struct GemvPC { uint32_t q, s, xo, yo, M, K, add; float sc; };
            struct GemmPC { uint32_t q, s, xs, ys, M, K, B; float sc; };
            for (const auto& grp : groups) {
                uint64_t eb = L.exp_base_off + (uint64_t)grp.exp * model.dory.exp_one_bytes;
                if (grp.nh == 1 || !dory.moe_dyn_ok) {
                    for (int i = 0; i < grp.nh; ++i) {
                        uint32_t hi = (uint32_t)(grp.off + i);
                        GemvPC pu{(uint32_t)((eb + model.dory.exp_off_uq) >> 4), (uint32_t)((eb + model.dory.exp_off_us) >> 2),
                                  (hi * H) >> 2, hi * (uint32_t)MI, (uint32_t)MI, H, 0u, 1.0f};
                        dispatch(dory.p_q_moe_up[sid], &pu, sizeof(pu), ((uint32_t)MI + 7u) / 8u);
                    }
                } else {
                    uint32_t d_up[2] = {(uint32_t)((size_t)grp.off * H * 4ULL), (uint32_t)((size_t)grp.off * (size_t)MI * 4ULL)};
                    GemmPC pu{(uint32_t)((eb + model.dory.exp_off_uq) >> 4), (uint32_t)((eb + model.dory.exp_off_us) >> 2),
                              H >> 2, (uint32_t)MI, (uint32_t)MI, H, (uint32_t)grp.nh, 1.0f};
                    if (grp.nh >= 16 && sid < dory.p_qbt_moe_up_dyn.size() && dory.p_qbt_moe_up_dyn[sid].pipe != VK_NULL_HANDLE) {
                        dory2_dispatch2d_dyn(dory.p_qbt_moe_up_dyn[sid], &pu, sizeof(pu), d_up, 2,
                                             ((uint32_t)MI + 63u) / 64u, ((uint32_t)grp.nh + 63u) / 64u);
                    } else {
                        dory2_dispatch2d_dyn(dory.p_qb_moe_up_dyn[sid], &pu, sizeof(pu), d_up, 2,
                                             ((uint32_t)MI + 15u) / 16u, ((uint32_t)grp.nh + 15u) / 16u);
                    }
                }
            }
            barrier();
            struct Relu2PC { uint32_t mode, N, top_k, bias_off, B, flags; float scale, norm_eps; };
            uint32_t n_eh = (uint32_t)((size_t)total_hits * (size_t)MI);
            Relu2PC r2e{0u, n_eh, 0u, 0xFFFFFFFFu, 1u, 0u, 1.0f, 0.0f};
            dispatch(dory.p_moe_relu2_eh, &r2e, sizeof(r2e), (n_eh + 255u) / 256u);
            barrier();
            for (const auto& grp : groups) {
                uint64_t eb = L.exp_base_off + (uint64_t)grp.exp * model.dory.exp_one_bytes;
                if (grp.nh == 1 || !dory.moe_dyn_ok) {
                    for (int i = 0; i < grp.nh; ++i) {
                        uint32_t hi = (uint32_t)(grp.off + i);
                        GemvPC pd{(uint32_t)((eb + model.dory.exp_off_dq) >> 4), (uint32_t)((eb + model.dory.exp_off_ds) >> 2),
                                  (hi * (uint32_t)MI) >> 2, hi * H, H, (uint32_t)MI, 0u, 1.0f};
                        dispatch(dory.p_q_moe_dn[sid], &pd, sizeof(pd), (H + 7u) / 8u);
                    }
                } else {
                    uint32_t d_dn[2] = {(uint32_t)((size_t)grp.off * (size_t)MI * 4ULL), (uint32_t)((size_t)grp.off * H * 4ULL)};
                    GemmPC pd{(uint32_t)((eb + model.dory.exp_off_dq) >> 4), (uint32_t)((eb + model.dory.exp_off_ds) >> 2),
                              (uint32_t)MI >> 2, H, H, (uint32_t)MI, (uint32_t)grp.nh, 1.0f};
                    if (grp.nh >= 16 && sid < dory.p_qbt_moe_dn_dyn.size() && dory.p_qbt_moe_dn_dyn[sid].pipe != VK_NULL_HANDLE) {
                        dory2_dispatch2d_dyn(dory.p_qbt_moe_dn_dyn[sid], &pd, sizeof(pd), d_dn, 2,
                                             (H + 63u) / 64u, ((uint32_t)grp.nh + 63u) / 64u);
                    } else {
                        dory2_dispatch2d_dyn(dory.p_qb_moe_dn_dyn[sid], &pd, sizeof(pd), d_dn, 2,
                                             (H + 15u) / 16u, ((uint32_t)grp.nh + 15u) / 16u);
                    }
                }
            }
            barrier();
        }

        // 4. Weighted scatter-add routed expert outputs -> b_sub_b (per slot k to prevent intra-token write races)
        struct VecAddPC { uint32_t mode, N; float scale; uint32_t pad; };
        for (int k = 0; k < TK; ++k) {
            if (dory.moe_dyn_ok) {
                for (int b = 0; b < B; ++b) {
                    if ((size_t)k >= tok_outs[(size_t)b].size()) continue;
                    const auto& th = tok_outs[(size_t)b][(size_t)k];
                    uint32_t d_rd[2] = {(uint32_t)((size_t)th.hit_idx * H * 4ULL), (uint32_t)((size_t)b * H * 4ULL)};
                    VecAddPC vr{1u, H, th.wt, 0u};
                    dory2_dispatch2d_dyn(dory.p_moe_add_dyn, &vr, sizeof(vr), d_rd, 2, (H + 255u) / 256u, 1u);
                }
            } else {
                for (int b = 0; b < B; ++b) {
                    if ((size_t)k >= tok_outs[(size_t)b].size()) continue;
                    const auto& th = tok_outs[(size_t)b][(size_t)k];
                    VkBufferCopy c_in{(VkDeviceSize)th.hit_idx * H * 4ULL, 0, (VkDeviceSize)H * 4ULL};
                    VkBufferCopy c_sub{(VkDeviceSize)b * H * 4ULL, 0, (VkDeviceSize)H * 4ULL};
                    vkCmdCopyBuffer(cmd, dory.b_moe_out.buf, dory.b_tmp_adap.buf, 1, &c_in);
                    vkCmdCopyBuffer(cmd, b_sub_b.buf, dory.b_moe_sh_sub.buf, 1, &c_sub);
                    transfer_barrier();
                    VecAddPC vr{1u, H, th.wt, 0u};
                    dispatch(dory.p_moe_add_plain, &vr, sizeof(vr), (H + 255u) / 256u);
                    transfer_barrier();
                    VkBufferCopy c_back{0, (VkDeviceSize)b * H * 4ULL, (VkDeviceSize)H * 4ULL};
                    vkCmdCopyBuffer(cmd, dory.b_moe_sh_sub.buf, b_sub_b.buf, 1, &c_back);
                    transfer_barrier();
                }
            }
            barrier();
        }
    }

    struct Dory2NextNorm {
        bool valid = false;
        bool has_cond = false;
        uint32_t norm_off = 0;
        uint32_t gamma_off = 0;
        uint32_t beta_off = 0;
    };

    struct Dory2VaultStepCtx {
        uint32_t write_slot = 0u;
        uint32_t hot_len    = 0u;
        bool     do_refresh = false;
        bool     per_loop_recall = false;
        uint32_t recalled_len = 0u;
    };

    void dory2_record_layer(int virt_il, int phys_p, int loop_k, int B, int pos0, int& gdp_virt_cursor,
                            bool& xn_ready, const Dory2NextNorm& next_ln, Dory2VaultStepCtx* vctx = nullptr) {
        const auto& C = model.cfg;
        const auto& L = model.dory.layers[(size_t)phys_p];
        const auto& cp = dory.cond_plan;
        const bool bf16 = (model.dory.trunk_fmt == 0);
        const uint32_t H = (uint32_t)C.hidden_size;
        const uint32_t Bu = (uint32_t)B;
        const uint32_t R = (uint32_t)C.dory_adapter_rank;
        const uint32_t hv = (uint32_t)C.lin_nv, hk = (uint32_t)C.lin_nk;
        const uint32_t sk = (uint32_t)C.lin_kd, sv = (uint32_t)C.lin_vd;
        const uint32_t m_hh = (uint32_t)C.dory_m_hh;
        const uint32_t kd = hk * sk, vd = hv * sv, cd = (uint32_t)C.dory_conv_dim();

        // Conditioning slot: output block (loop_k >= K) uses final loop conditioning c_{K-1}
        const int ck = (loop_k < 0) ? 0 : std::min(loop_k, C.dory_num_loops - 1);
        const bool has_cond = L.has_cond && (loop_k >= 0);

        // 1. Pre-norm RMSNorm + FiLM (skipped when previous layer fused mode-7 directly into b_xn_b!)
        if (!xn_ready) {
            Dory2LoopPC npc{1u, 0u, Bu, H, 0u,
                            has_cond ? (uint32_t)cp.l_gamma_off(ck, phys_p, C.dory_n_input) : 0u,
                            has_cond ? (uint32_t)cp.l_beta_off(ck, phys_p, C.dory_n_input)  : 0u,
                            0u, L.attn_norm_off, 0u, 0u, 0u, C.rms_norm_eps, has_cond ? 1u : 0u, 0u, 0u};
            dispatch(dory.p_norm, &npc, sizeof(npc), Bu);
            barrier();
        }
        xn_ready = false;

        // 2. Rank-256 bottleneck loop adapter (added to normalized `cur` BEFORE mixer!)
        if (has_cond && R > 0u && ((bf16 && L.adapter_down_bf16.valid()) || (!bf16 && L.adapter_down_q.M > 0))) {
            const uint32_t agate_off = (uint32_t)cp.l_agate_off(ck, phys_p, C.dory_n_input);
            if (bf16) {
                dory2_emit_bf16_mm(dory.p_mm_xn_adap, L.adapter_down_bf16, Bu, 0u, 0u, 0xFFFFFFFFu, 0u, false, agate_off);
                barrier();
                dory2_emit_bf16_mm(dory.p_mm_adap_xn, L.adapter_up_bf16, Bu, 0u, 0u, 0xFFFFFFFFu, 0u, true);
            } else if (B == 1) {
                // [v2.8-perf] Fused S8/S4 adapter_down + agate (mode 9: 2 rows/WG = 128 WGs saturates 72 CUs & kills p_agate + barrier!)
                const size_t sid = (size_t)L.adapter_down_q.slab_id;
                const uint32_t q_flags = ((dory.q_slab_fmt[sid] == FMT_S8) ? 0u : 1u) | 2u /*agate*/;
                Dory2LoopPC pc9{9u, 0u, 1u, (uint32_t)L.adapter_down_q.M, (uint32_t)L.adapter_down_q.K,
                                (uint32_t)(L.adapter_down_q.off_q >> 2), (uint32_t)(L.adapter_down_q.off_s >> 2),
                                agate_off, 0u, 0u, 0u, 0u, 0.0f, q_flags, 0u, 0u};
                dispatch(dory.p_q_xn_adap[sid], &pc9, sizeof(pc9), ((uint32_t)L.adapter_down_q.M + 1u) / 2u);
                barrier();
                dory2_emit_q_mm(dory.p_q_adap_xn, dory.p_qb_adap_xn, L.adapter_up_q, 1u, 0u, 0u, 1u /*add*/);
            } else {
                dory2_emit_q_mm(dory.p_q_xn_adap, dory.p_qb_xn_adap, L.adapter_down_q, Bu);
                barrier();
                Dory2LoopPC apc{3u, 0u, Bu, R, 0u, agate_off, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 0u, 0u, 0u};
                dispatch(dory.p_agate, &apc, sizeof(apc), (Bu * R + 255u) / 256u);
                barrier();
                dory2_emit_q_mm(dory.p_q_adap_xn, dory.p_qb_adap_tmp, L.adapter_up_q, Bu);
                barrier();
                Dory2LoopPC add_pc{2u, 0u, Bu, H, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 0u, 0u, 0u};
                dispatch(dory.p_add_adap_xn, &add_pc, sizeof(add_pc), (Bu * H + 255u) / 256u);
            }
            barrier();
        }

        // 3. Mixer: '-' ReLU^2 MLP | 'E' ReLU^2 Sparse MoE | '*' NoPE GQA Attn | 'M' Gated DeltaProduct (m=3)
        if (L.kind == '-') {
            if (bf16) {
                dory2_emit_bf16_mm(dory.p_mm_xn_h, L.ffn_up_bf16, Bu, 0u, 0u, 0xFFFFFFFFu, 2u /*relu2*/);
                barrier();
                dory2_emit_bf16_mm(dory.p_mm_h_sub, L.ffn_down_bf16, Bu);
            } else if (B == 1) {
                dory2_emit_q_mm(dory.p_q_xn_h, dory.p_qb_xn_h, L.ffn_up_q, 1u, 0u, 0u, 2u /*relu2*/);
                barrier();
                dory2_emit_q_mm(dory.p_q_h_sub, dory.p_qb_h_sub, L.ffn_down_q, 1u);
            } else {
                dory2_emit_q_mm(dory.p_q_xn_h, dory.p_qb_xn_h, L.ffn_up_q, Bu);
                barrier();
                Dory2LoopPC r2pc{4u, 0u, Bu, (uint32_t)C.intermediate_size, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 4u /*relu2, no bias*/, 0u, 0u};
                dispatch(dory.p_relu2_h, &r2pc, sizeof(r2pc), (Bu * (uint32_t)C.intermediate_size + 255u) / 256u);
                barrier();
                dory2_emit_q_mm(dory.p_q_h_sub, dory.p_qb_h_sub, L.ffn_down_q, Bu);
            }
            barrier();
        } else if (L.kind == 'E') {
            dory2_record_moe(L, B);
        } else if (L.kind == '*') {
            const uint32_t lhd  = (uint32_t)C.head_dim;
            const uint32_t lnkv = (uint32_t)C.num_key_value_heads;
            const uint32_t nq   = (uint32_t)C.num_attention_heads;
            const uint32_t qdim = nq * lhd, kvdim = lnkv * lhd;
            const float l_asc = 1.0f / std::sqrt((float)lhd);
            const int kv_slot = C.dory_kv_slot(virt_il);
            if (bf16) {
                dory2_emit_bf16_mm(dory.p_mm_xn_q, L.wq_bf16, Bu);
                dory2_emit_bf16_mm(dory.p_mm_xn_k, L.wk_bf16, Bu);
                dory2_emit_bf16_mm(dory.p_mm_xn_v, L.wv_bf16, Bu);
            } else {
                dory2_emit_q_mm(dory.p_q_xn_q, dory.p_qb_xn_q, L.wq_q, Bu);
                dory2_emit_q_mm(dory.p_q_xn_k, dory.p_qb_xn_k, L.wk_q, Bu);
                dory2_emit_q_mm(dory.p_q_xn_v, dory.p_qb_xn_v, L.wv_q, Bu);
            }
            barrier();
            if (B == 1 && p_attn.pipe != VK_NULL_HANDLE) {
                struct AttnStepPC {
                    uint32_t ph, kv_base, pos, max_slots, nq, nkv, D, rd, flags;
                    uint32_t qn, kn, qb, kb, vb;
                    float eps, theta, asc;
                    uint32_t n_splits, win_len, write_slot, hot_len, recall_base, recall_len;
                    int32_t mrope_delta;
                };
                static_assert(sizeof(AttnStepPC) == 96, "AttnStepPC must be 96 bytes");
                const uint32_t wslot = vctx ? vctx->write_slot : (kv_vault.active ? kv_vault.hot_len : (uint32_t)pos0);
                const uint32_t hlen  = wslot + 1u;
                uint32_t max_sp = MAX_ATTN_SPLITS;
                if (const char* es = std::getenv("OROCHI_ATTN_SPLITS"))
                    max_sp = (uint32_t)std::max(1, std::min((int)MAX_ATTN_SPLITS, std::atoi(es)));
                const uint32_t G = nq / std::max(1u, lnkv);
                const uint32_t g_chunks = (lhd == 128u) ? ((G + 15u) >> 4u) : ((G + 7u) >> 3u);
                const uint32_t base_wg  = std::max(1u, lnkv * g_chunks);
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
                uint32_t n_splits = pick_splits(hlen);
                AttnStepPC apc{0u, kv_layer_base_u32[(size_t)kv_slot], (uint32_t)pos0, kv_layer_max_slots[(size_t)kv_slot],
                               nq, lnkv, lhd, 0u, kv_s8_active ? 512u : 0u,
                               0u, 0u, 0u, 0u, 0u,
                               C.rms_norm_eps, C.rope_theta, l_asc, n_splits, 0u,
                               wslot, hlen, kv_vault.hot_limit, 0u, 0};
                dispatch(p_attn, &apc, sizeof(apc), nq + lnkv);
                if (kv_vault.has_vault_pages() && kv_slot >= 0 && kv_slot < (int)kv_vault.layer_to_vault.size() &&
                    kv_vault.layer_to_vault[(size_t)kv_slot] >= 0) {
                    const bool is_revisit = KvVault::dory2_is_recurrent_revisit(C, loop_k);
                    const bool do_ref = vctx ? (vctx->do_refresh && (!is_revisit || vctx->per_loop_recall)) : false;
                    uint32_t rlen = kv_vault_recall_for_layer(kv_slot, nq, lhd, do_ref);
                    apc.recall_len = rlen;
                    if (vctx) vctx->recalled_len = rlen;
                    n_splits = pick_splits(apc.hot_len + rlen);
                    apc.n_splits = n_splits;
                } else {
                    barrier();
                }
                apc.ph = 1u;
                dispatch2d(p_attn, &apc, sizeof(apc), lnkv * g_chunks, n_splits);
                if (n_splits > 1u) {
                    barrier();
                    apc.ph = 2u;
                    dispatch(p_attn, &apc, sizeof(apc), nq);
                }
                barrier();
            } else {
                struct AttnPrefillPC {
                    uint32_t ph, kv_base, pos0, B, max_slots, nq, nkv, D, rd, flags;
                    uint32_t qn, kn, qb, kb, vb, q_ts, kv_ts, ao_ts;
                    float eps, theta, asc;
                    uint32_t win_len, slot0, qsa_sel_stride;
                    uint32_t mrope_sec;
                    int32_t  mrope_delta;
                };
                const uint32_t slot0 = vctx ? vctx->write_slot : (kv_vault.active ? kv_vault.hot_len : (uint32_t)pos0);
                AttnPrefillPC pfpc{0u, kv_layer_base_u32[(size_t)kv_slot], (uint32_t)pos0, Bu, kv_layer_max_slots[(size_t)kv_slot],
                                   nq, lnkv, lhd, 0u, kv_s8_active ? 512u : 0u,
                                   0u, 0u, 0u, 0u, 0u, qdim, kvdim, std::max(qdim, vd),
                                   C.rms_norm_eps, C.rope_theta, l_asc, 0u, slot0, 0u, 0u, 0};
                dispatch2d(p_attn_prefill, &pfpc, sizeof(pfpc), nq + lnkv, Bu);
                barrier();
                pfpc.ph = 1u;
                uint32_t pf_gx = (lhd == 128u) ? (lnkv * (((nq / std::max(1u, lnkv)) + 3u) >> 2u)) : nq;
                uint32_t pf_gy = (lhd == 128u) ? Bu : ((Bu + 3u) >> 2u);
                dispatch2d(p_attn_prefill, &pfpc, sizeof(pfpc), pf_gx, pf_gy);
                barrier();
            }
            if (bf16) dory2_emit_bf16_mm(dory.p_mm_aout_sub, L.wo_bf16, Bu);
            else      dory2_emit_q_mm(dory.p_q_aout_sub, dory.p_qb_aout_sub, L.wo_q, Bu);
            barrier();
        } else if (L.kind == 'M') {
            const uint32_t gdp_idx = (uint32_t)(gdp_virt_cursor++);
            bool defer_z = false;
            if (bf16) {
                if (B == 1) {
                    dory2_emit_bf16_mm(dory.p_mm_xn_qraw, L.gv_bf16, 1u, 0u, 0u);
                    dory2_emit_bf16_mm(dory.p_mm_xn_qraw, L.gk_bf16, 1u, 0u, m_hh * vd);
                    dory2_emit_bf16_mm(dory.p_mm_xn_qraw, L.gq_bf16, 1u, 0u, m_hh * (vd + kd));
                } else {
                    dory2_emit_bf16_mm(dory.p_mm_xn_tv, L.gv_bf16, Bu);
                    dory2_emit_bf16_mm(dory.p_mm_xn_tk, L.gk_bf16, Bu);
                    dory2_emit_bf16_mm(dory.p_mm_xn_tq, L.gq_bf16, Bu);
                }
                dory2_emit_bf16_mm(dory.p_mm_xn_z,  L.gz_bf16, Bu);
                dory2_emit_bf16_mm(dory.p_mm_xn_ab, L.ga_bf16, Bu, 0u, 0u);
                dory2_emit_bf16_mm(dory.p_mm_xn_ab, L.gb_bf16, Bu, 0u, Bu * hv);
            } else {
                if (B == 1) {
                    // [v2.7-perf] Zero-copy direct write to b_qraw + defer gz_q to overlap with p_gdp_step mode 0!
                    // [v2.8-perf] Defer ga_q (12 WGs) + gb_q (36 WGs) to overlap with 44-WG p_conv in Wave 2 (92 WGs total -> saturates 72 CUs!).
                    dory2_emit_q_mm(dory.p_q_xn_qraw, dory.p_qb_xn_tv, L.gv_q, 1u, 0u, 0u);
                    dory2_emit_q_mm(dory.p_q_xn_qraw, dory.p_qb_xn_tk, L.gk_q, 1u, 0u, m_hh * vd);
                    dory2_emit_q_mm(dory.p_q_xn_qraw, dory.p_qb_xn_tq, L.gq_q, 1u, 0u, m_hh * (vd + kd));
                    defer_z = true;
                } else {
                    dory2_emit_q_mm(dory.p_q_xn_tv, dory.p_qb_xn_tv, L.gv_q, Bu);
                    dory2_emit_q_mm(dory.p_q_xn_tk, dory.p_qb_xn_tk, L.gk_q, Bu);
                    dory2_emit_q_mm(dory.p_q_xn_tq, dory.p_qb_xn_tq, L.gq_q, Bu);
                    dory2_emit_q_mm(dory.p_q_xn_z,  dory.p_qb_xn_z,  L.gz_q, Bu);
                    dory2_emit_q_mm(dory.p_q_xn_ab, dory.p_qb_xn_ab, L.ga_q, Bu);
                    dory2_emit_q_mm(dory.p_q_xn_ab, dory.p_qb_xn_tb, L.gb_q, Bu);
                }
            }
            barrier();

            if (!bf16 && B > 1) {
                VkBufferCopy cb{0, (VkDeviceSize)Bu * hv * 4ULL, (VkDeviceSize)Bu * m_hh * hv * 4ULL};
                vkCmdCopyBuffer(cmd, dory.b_tmp_b.buf, dory.b_ab.buf, 1, &cb);
                transfer_barrier();
            }

            if (B > 1) {
                std::vector<VkBufferCopy> rv(Bu), rk(Bu), rq(Bu);
                for (uint32_t t = 0; t < Bu; ++t) {
                    rv[t] = {(VkDeviceSize)t * m_hh * vd * 4ULL, (VkDeviceSize)t * cd * 4ULL, (VkDeviceSize)m_hh * vd * 4ULL};
                    rk[t] = {(VkDeviceSize)t * m_hh * kd * 4ULL, (VkDeviceSize)(t * cd + m_hh * vd) * 4ULL, (VkDeviceSize)m_hh * kd * 4ULL};
                    rq[t] = {(VkDeviceSize)t * kd * 4ULL,        (VkDeviceSize)(t * cd + m_hh * (vd + kd)) * 4ULL, (VkDeviceSize)kd * 4ULL};
                }
                vkCmdCopyBuffer(cmd, dory.b_tmp_v.buf, dory.b_qraw.buf, Bu, rv.data());
                vkCmdCopyBuffer(cmd, dory.b_tmp_k.buf, dory.b_qraw.buf, Bu, rk.data());
                vkCmdCopyBuffer(cmd, dory.b_tmp_q.buf, dory.b_qraw.buf, Bu, rq.data());
                transfer_barrier();
            }

            // conv1d(k=4, dim=11264) + SiLU (overlap ga_q + gb_q in B==1 quantized decode: b_ab is not read until GDP mode 0!)
            Dory2LoopPC cpc{0u, gdp_idx, Bu, cd, (uint32_t)C.lin_conv,
                            L.conv1d_off, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 0u, 0u, 0u};
            dispatch(dory.p_conv, &cpc, sizeof(cpc), (cd + 255u) / 256u);
            if (defer_z) {
                dory2_emit_q_mm(dory.p_q_xn_ab, dory.p_qb_xn_ab, L.ga_q, 1u, 0u, 0u);
                dory2_emit_q_mm(dory.p_q_xn_ab, dory.p_qb_xn_ab, L.gb_q, 1u, 0u, hv);
            }
            barrier();

            // GDP recurrence (mode 0) + overlapped gz_q (Z not read until mode 1!) -> grouped RMSNorm * ssm_norm (mode 1)
            const uint32_t gdp_flags = model.dory.ssm_a_precomputed ? 0u : 1u;
            Dory2GdpPC gpc{0u, gdp_idx, hk, hv, sk, sv, m_hh, Bu,
                           0u, Bu * hv, L.ssm_a_off, L.dt_bias_off, L.ssm_norm_off,
                           C.rms_norm_eps, 1.0f / std::sqrt((float)sk), gdp_flags};
            VkPipe& gp = (B == 1) ? dory.p_gdp_step : dory.p_gdp_batch;
            dispatch(gp, &gpc, sizeof(gpc), hv);
            if (defer_z) {
                dory2_emit_q_mm(dory.p_q_xn_z, dory.p_qb_xn_z, L.gz_q, 1u);
            }
            barrier();
            gpc.mode = 1u;
            dispatch2d(gp, &gpc, sizeof(gpc), hk, Bu);
            barrier();

            if (bf16) dory2_emit_bf16_mm(dory.p_mm_aout_sub, L.gout_bf16, Bu);
            else      dory2_emit_q_mm(dory.p_q_aout_sub, dory.p_qb_aout_sub, L.gout_q, Bu);
            barrier();
        }

        // 4. Residual post-gate (optionally fused with next-layer RMSNorm+FiLM -> b_xn_b via mode 7!)
        if (next_ln.valid) {
            Dory2LoopPC rnpc{7u, 0u, Bu, H, 0u,
                             has_cond ? (uint32_t)cp.l_gate_off(ck, phys_p, C.dory_n_input) : 0u,
                             next_ln.has_cond ? next_ln.gamma_off : 0u,
                             next_ln.has_cond ? next_ln.beta_off  : 0u,
                             next_ln.norm_off, 0u, 0u, 0u, C.rms_norm_eps,
                             (has_cond ? 1u : 0u) | (next_ln.has_cond ? 2u : 0u), 0u, 0u};
            dispatch(dory.p_res_norm, &rnpc, sizeof(rnpc), Bu);
            barrier();
            xn_ready = true;
        } else {
            Dory2LoopPC rpc{2u, 0u, Bu, H, 0u,
                            has_cond ? (uint32_t)cp.l_gate_off(ck, phys_p, C.dory_n_input) : 0u,
                            0u, 0u, 0u, 0u, 0u, 0u, 0.0f, has_cond ? 1u : 0u, 0u, 0u};
            dispatch(dory.p_res, &rpc, sizeof(rpc), (Bu * H + 255u) / 256u);
            barrier();
        }
    }

    void dory2_record_forward(const int* tok_ids, int B, int pos0, bool fuse_final_norm = false,
                              Dory2VaultStepCtx* vctx = nullptr) {
        const auto& C = model.cfg;
        const bool bf16 = (model.dory.trunk_fmt == 0);
        const uint32_t H = (uint32_t)C.hidden_size;
        const uint32_t Bu = (uint32_t)B;
        const auto& cp = dory.cond_plan;
        const int K = C.dory_num_loops;

        float* io = (float*)b_io.mapped;
        for (int b = 0; b < B; ++b) {
            int tid = tok_ids[b];
            if (tid < 0 || tid >= C.vocab_size) tid = 0;
            const uint16_t* emb = model.embed_bf16.data() + (size_t)tid * (size_t)H;
            float* dst = io + (size_t)b * (size_t)H;
            for (uint32_t j = 0; j < H; ++j) dst[j] = bf16_to_f32(emb[j]);
        }
        if (pos0 == 0) {
            vkCmdFillBuffer(cmd, b_state.buf, 0, b_state.size, 0);
            vkCmdFillBuffer(cmd, b_conv.buf,  0, b_conv.size,  0);
        }
        VkBufferCopy c_in{0, 0, (VkDeviceSize)B * H * 4ULL};
        vkCmdCopyBuffer(cmd, b_io.buf, b_x_b.buf, 1, &c_in);
        transfer_barrier();

        int virt_il = 0;
        int gdp_cursor = 0;
        bool xn_ready = false;
        auto make_next_ln = [&](int next_p, int next_loop_k) -> Dory2NextNorm {
            const auto& nL = model.dory.layers[(size_t)next_p];
            const int nck = (next_loop_k < 0) ? 0 : std::min(next_loop_k, C.dory_num_loops - 1);
            const bool nhc = nL.has_cond && (next_loop_k >= 0);
            return Dory2NextNorm{
                true, nhc, nL.attn_norm_off,
                nhc ? (uint32_t)cp.l_gamma_off(nck, next_p, C.dory_n_input) : 0u,
                nhc ? (uint32_t)cp.l_beta_off(nck, next_p, C.dory_n_input)  : 0u
            };
        };

        // Block 1: Input block (unconditioned physical layers)
        for (int i = 0; i < C.dory_n_input; ++i) {
            Dory2NextNorm nln = (i + 1 < C.dory_n_input) ? make_next_ln(i + 1, -1) : Dory2NextNorm{};
            dory2_record_layer(virt_il++, i, -1, B, pos0, gdp_cursor, xn_ready, nln, vctx);
        }

        // Save h_in (output of input block)
        VkBufferCopy c_h{0, 0, (VkDeviceSize)B * H * 4ULL};
        vkCmdCopyBuffer(cmd, b_x_b.buf, dory.b_hin.buf, 1, &c_h);
        transfer_barrier();

        // Block 2: Shared recurrent block (recurrent layers x K loops)
        for (int k = 0; k < K; ++k) {
            // [v2.8-perf] Fused loop entry (mode 8): saves b_ssave=b_x_b, writes b_lin=b_x_b+b_hin,
            // and writes b_x_b = (k==0 ? b_lin : entry_norm_film_mix(b_lin, b_hin)) in 1 dispatch!
            Dory2LoopPC epc{8u, 0u, Bu, H, 0u,
                            (k > 0) ? (uint32_t)cp.entry_gamma_off(k) : 0u,
                            (k > 0) ? (uint32_t)cp.entry_beta_off(k)  : 0u,
                            (k > 0) ? (uint32_t)cp.input_mix_off(k)   : 0u,
                            (k > 0) ? model.dory.entry_norm_off       : 0u,
                            0u, 0u, 0u, C.rms_norm_eps,
                            (k > 0) ? (4u | 1u | (C.dory_input_mixing ? 2u : 0u)) : 0u, 0u, 0u};
            dispatch(dory.p_entry_norm, &epc, sizeof(epc), Bu);
            barrier();

            xn_ready = false;
            for (int i = 0; i < C.dory_n_recurrent; ++i) {
                Dory2NextNorm nln = (i + 1 < C.dory_n_recurrent) ? make_next_ln(C.dory_n_input + i + 1, k) : Dory2NextNorm{};
                dory2_record_layer(virt_il++, C.dory_n_input + i, k, B, pos0, gdp_cursor, xn_ready, nln, vctx);
            }

            // Exit blend: beta = sigmoid(state_update(loop_input)+bias)*softplus(state_alpha), gate = exit_gate+(k==0?1:0)
            // [v2.8-perf] Quantized state_update.bias is fused directly into mode 5 (flags&2, norm_off=bias_off), saving K dispatches + K barriers!
            if (bf16) {
                dory2_emit_bf16_mm(dory.p_mm_lin_cond, model.dory.state_update.bf16, Bu, 0u, dory.su_aux_off,
                                   model.dory.state_update.bias_off, 0u, false);
                barrier();
            } else {
                if (B == 1) {
                    dory2_emit_q_mm(dory.p_q_lin_cond, dory.p_qb_lin_cond, model.dory.state_update.q, 1u, 0u, dory.su_aux_off);
                    barrier();
                } else {
                    dory2_emit_q_mm(dory.p_q_lin_cond, dory.p_qb_lin_cond, model.dory.state_update.q, Bu, 0u, 0u);
                    transfer_barrier();
                    VkBufferCopy c_su{0, (VkDeviceSize)dory.su_aux_off * 4ULL, (VkDeviceSize)Bu * H * 4ULL};
                    vkCmdCopyBuffer(cmd, dory.b_tmp_adap.buf, dory.b_cond.buf, 1, &c_su);
                    transfer_barrier();
                }
            }
            Dory2LoopPC xpc{5u, 0u, Bu, H, 0u,
                            dory.su_aux_off,
                            (uint32_t)cp.exit_gate_off(k),
                            model.dory.state_alpha_off,
                            bf16 ? 0u : model.dory.state_update.bias_off,
                            0u, 0u, 0u, 0.0f,
                            ((k == 0) ? 1u : 0u) | (bf16 ? 0u : 2u), 0u, 0u};
            dispatch(dory.p_exit, &xpc, sizeof(xpc), (Bu * H + 255u) / 256u);
            barrier();
        }

        // Block 3: Output block (conditioned with c_{K-1})
        xn_ready = false;
        for (int i = 0; i < C.dory_n_output; ++i) {
            Dory2NextNorm nln{};
            if (i + 1 < C.dory_n_output) {
                nln = make_next_ln(C.dory_n_input + C.dory_n_recurrent + i + 1, K);
            } else if (fuse_final_norm) {
                nln = Dory2NextNorm{true, false, model.final_norm_off, 0u, 0u};
            }
            dory2_record_layer(virt_il++, C.dory_n_input + C.dory_n_recurrent + i, K, B, pos0, gdp_cursor, xn_ready, nln, vctx);
        }
    }

    int step_dory2(int tok_id, int pos, bool skip_lm = false) {
        const auto& C = model.cfg;
        const uint32_t H = (uint32_t)C.hidden_size;
        const uint32_t V = (uint32_t)C.vocab_size;
        const bool do_fuse_final = (!skip_lm && C.dory_n_output > 0);

        if (pos == 0) kv_vault.reset();
        if (kv_vault.active) kv_vault_flush_if_needed(1u);
        Dory2VaultStepCtx vctx;
        vctx.write_slot = kv_vault.active ? kv_vault.hot_len : (uint32_t)pos;
        vctx.hot_len    = vctx.write_slot + 1u;
        vctx.do_refresh = kv_vault.has_vault_pages() &&
            (kv_vault.recalled_len == 0u || kv_vault.fresh_decode_tokens < kv_vault.fresh_refresh_toks ||
             (kv_vault.decode_ticks_since_recall % kv_vault.recall_stride) == 0u);
        vctx.per_loop_recall = dory.vault_per_loop_recall;
        vctx.recalled_len    = kv_vault.has_vault_pages() ? kv_vault.recalled_len : 0u;
        auto commit_vault_step = [&]() {
            if (!kv_vault.active) return;
            kv_vault.hot_len = vctx.hot_len;
            if (kv_vault.has_vault_pages()) {
                kv_vault.recalled_len = vctx.recalled_len;
                kv_vault.decode_ticks_since_recall++;
                if (!skip_lm) kv_vault.fresh_decode_tokens++;
            }
        };

        begin_cmd();
        dory2_record_forward(&tok_id, 1, pos, do_fuse_final, &vctx);
        if (skip_lm) {
            submit_and_wait();
            commit_vault_step();
            return 0;
        }
        if (!do_fuse_final) {
            Dory2LoopPC fnpc{1u, 0u, 1u, H, 0u, 0u, 0u, 0u, model.final_norm_off, 0u, 0u, 0u, C.rms_norm_eps, 0u, 0u, 0u};
            dispatch(dory.p_norm, &fnpc, sizeof(fnpc), 1u);
            barrier();
        }
        if (model.dory.trunk_fmt == 0) dory2_emit_bf16_mm(dory.p_mm_xn_lm, model.dory.lm_head_bf16, 1u);
        else                           dory2_emit_q_mm(dory.p_q_xn_lm, dory.p_qb_xn_lm, model.dory.lm_head_q, 1u);
        if (!lm_full_rerank && p_lm_topk.pipe != VK_NULL_HANDLE) {
            const int topk_k = (samp_temp <= 1e-4f && samp_rep_pen <= 1.0f && samp_pres_pen <= 0.0f)
                ? 64
                : std::min(256, std::max(128, samp_top_k * 2));
            const uint32_t k_loc = (topk_k <= 64) ? 16u : 32u;
            struct TopKPC { uint32_t phase, V, K, K_loc, logits_off, tmp_off, out_off; };
            barrier();
            TopKPC tk0{0u, V, (uint32_t)topk_k, k_loc, 0u, 0u, 0u};
            dispatch(p_lm_topk, &tk0, sizeof(tk0), 128u);
            barrier();
            TopKPC tk1{1u, V, (uint32_t)topk_k, k_loc, 0u, 0u, 0u};
            dispatch(p_lm_topk, &tk1, sizeof(tk1), 1u);
            transfer_barrier();
            VkBufferCopy c_h{0, 0, (VkDeviceSize)H * 4ULL};
            vkCmdCopyBuffer(cmd, b_xn_b.buf, b_rb.buf, 1, &c_h);
            submit_and_wait();
            commit_vault_step();
            return cpu_lm_sample_gpu_topk((const float*)b_rb.mapped, (const uint32_t*)b_lm_topk_rb.mapped, topk_k, /*scores_are_exact=*/true);
        }
        transfer_barrier();
        VkBufferCopy c_lm{0, 0, (VkDeviceSize)V * 4ULL};
        VkBufferCopy c_h{0, 0, (VkDeviceSize)H * 4ULL};
        vkCmdCopyBuffer(cmd, b_lm_out.buf, b_lm_rb.buf, 1, &c_lm);
        vkCmdCopyBuffer(cmd, b_xn_b.buf,   b_rb.buf,    1, &c_h);
        submit_and_wait();
        commit_vault_step();
        return cpu_lm_sample((const float*)b_rb.mapped, (const float*)b_lm_rb.mapped, /*scores_are_exact=*/true);
    }

    std::pair<float, int> dory2_eval_step_nll(int tok_id, int pos, int target_tok) {
        const auto& C = model.cfg;
        const int V = C.vocab_size;
        const uint32_t H = (uint32_t)C.hidden_size;
        if (pos == 0) kv_vault.reset();
        if (kv_vault.active) kv_vault_flush_if_needed(1u);
        Dory2VaultStepCtx vctx;
        vctx.write_slot = kv_vault.active ? kv_vault.hot_len : (uint32_t)pos;
        vctx.hot_len    = vctx.write_slot + 1u;
        vctx.do_refresh = kv_vault.has_vault_pages() &&
            (kv_vault.recalled_len == 0u || kv_vault.fresh_decode_tokens < kv_vault.fresh_refresh_toks ||
             (kv_vault.decode_ticks_since_recall % kv_vault.recall_stride) == 0u);
        vctx.per_loop_recall = dory.vault_per_loop_recall;
        vctx.recalled_len    = kv_vault.has_vault_pages() ? kv_vault.recalled_len : 0u;
        begin_cmd();
        dory2_record_forward(&tok_id, 1, pos, false, &vctx);
        Dory2LoopPC fnpc{1u, 0u, 1u, H, 0u, 0u, 0u, 0u, model.final_norm_off, 0u, 0u, 0u, C.rms_norm_eps, 0u, 0u, 0u};
        dispatch(dory.p_norm, &fnpc, sizeof(fnpc), 1u);
        barrier();
        if (model.dory.trunk_fmt == 0) dory2_emit_bf16_mm(dory.p_mm_xn_lm, model.dory.lm_head_bf16, 1u);
        else                           dory2_emit_q_mm(dory.p_q_xn_lm, dory.p_qb_xn_lm, model.dory.lm_head_q, 1u);
        transfer_barrier();
        VkBufferCopy c_lm{0, 0, (VkDeviceSize)V * 4ULL};
        vkCmdCopyBuffer(cmd, b_lm_out.buf, b_lm_rb.buf, 1, &c_lm);
        submit_and_wait();
        if (kv_vault.active) {
            kv_vault.hot_len = vctx.hot_len;
            if (kv_vault.has_vault_pages()) {
                kv_vault.recalled_len = vctx.recalled_len;
                kv_vault.decode_ticks_since_recall++;
                kv_vault.fresh_decode_tokens++;
            }
        }
        const float* lg = (const float*)b_lm_rb.mapped;
        float mx = lg[0]; int best_v = 0;
        for (int v = 1; v < V; ++v) if (lg[v] > mx) { mx = lg[v]; best_v = v; }
        double se = 0.0;
        for (int v = 0; v < V; ++v) se += std::exp((double)lg[v] - (double)mx);
        float nll = (target_tok >= 0 && target_tok < V) ? (float)((double)mx + std::log(se) - (double)lg[target_tok]) : 0.0f;
        return {nll, best_v};
    }

    // Exact multi-token prefill (chunks by dory.max_batch, optionally returning final token FP32 logits [V])
    void prefill_dory2(const int* tok_ids, int n_toks, int pos0, std::vector<float>* out_last_logits = nullptr) {
        const auto& C = model.cfg;
        const uint32_t H = (uint32_t)C.hidden_size;
        const uint32_t V = (uint32_t)C.vocab_size;
        if (pos0 == 0) {
            kv_tok_ids.clear();
            kv_vault.reset();
        }
        int done = 0;
        while (done < n_toks) {
            if (check_cancel_requested()) return;
            int B = std::min(dory.max_batch, n_toks - done);
            const bool is_last = (done + B == n_toks);
            if (kv_vault.active) {
                kv_vault_flush_if_needed((uint32_t)B);
                kv_vault.fresh_decode_tokens = 0u;
                kv_vault.decode_ticks_since_recall = 0u;
            }
            Dory2VaultStepCtx vctx;
            vctx.write_slot = kv_vault.active ? kv_vault.hot_len : (uint32_t)(pos0 + done);
            vctx.hot_len    = vctx.write_slot + (uint32_t)B;
            vctx.do_refresh = (B == 1) && kv_vault.has_vault_pages();
            vctx.per_loop_recall = dory.vault_per_loop_recall;
            vctx.recalled_len    = kv_vault.has_vault_pages() ? kv_vault.recalled_len : 0u;
            begin_cmd();
            dory2_record_forward(tok_ids + done, B, pos0 + done, false, &vctx);
            if (is_last && out_last_logits) {
                Dory2LoopPC fnpc{1u, 0u, 1u, H, 0u, 0u, 0u, 0u, model.final_norm_off,
                                 (uint32_t)(B - 1) * H, 0u, 0u, C.rms_norm_eps, 0u, 0u, 0u};
                dispatch(dory.p_norm, &fnpc, sizeof(fnpc), 1u);
                barrier();
                if (model.dory.trunk_fmt == 0) dory2_emit_bf16_mm(dory.p_mm_xn_lm, model.dory.lm_head_bf16, 1u);
                else                           dory2_emit_q_mm(dory.p_q_xn_lm, dory.p_qb_xn_lm, model.dory.lm_head_q, 1u);
                transfer_barrier();
                VkBufferCopy c_lm{0, 0, (VkDeviceSize)V * 4ULL};
                vkCmdCopyBuffer(cmd, b_lm_out.buf, b_lm_rb.buf, 1, &c_lm);
            }
            submit_and_wait();
            if (kv_vault.active) {
                kv_vault.hot_len = vctx.hot_len;
                if (B == 1 && kv_vault.has_vault_pages()) kv_vault.recalled_len = vctx.recalled_len;
            }
            for (int b = 0; b < B; ++b) {
                int tid = tok_ids[done + b];
                if (tid < 0 || tid >= (int)V) tid = 0;
                if (pos0 + done + b == (int)kv_tok_ids.size()) kv_tok_ids.push_back(tid);
            }
            if (is_last && out_last_logits) {
                out_last_logits->assign((const float*)b_lm_rb.mapped, (const float*)b_lm_rb.mapped + V);
            }
            done += B;
        }
    }

    // Optional K=1 -> K=4 self-speculative snapshot/restore on the GDP+conv state
    void dory2_snapshot_spec() {
        if (!dory.self_spec_enabled) return;
        begin_cmd();
        VkBufferCopy cs{0, 0, b_state.size}, cc{0, 0, b_conv.size};
        vkCmdCopyBuffer(cmd, b_state.buf, dory.b_spec_state.buf, 1, &cs);
        vkCmdCopyBuffer(cmd, b_conv.buf,  dory.b_spec_conv.buf,  1, &cc);
        submit_and_wait();
    }
    void dory2_restore_spec() {
        if (!dory.self_spec_enabled) return;
        begin_cmd();
        VkBufferCopy cs{0, 0, b_state.size}, cc{0, 0, b_conv.size};
        vkCmdCopyBuffer(cmd, dory.b_spec_state.buf, b_state.buf, 1, &cs);
        vkCmdCopyBuffer(cmd, dory.b_spec_conv.buf,  b_conv.buf,  1, &cc);
        submit_and_wait();
    }
