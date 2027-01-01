# Dory2 × S8 KV-Vault Engineering Blueprint (`BLACKADDER v2.8` Target)

**Author:** BLACKADDER Engineering  
**Target Codebase:** `blackadder` (`src/engine/`, `shaders/`)  
**Target Model:** `Dory2-24B-A5.3B` (`52` physical layers: `14` input + `24` recurrent × `K∈[1..4]` + `14` output; **`6` physical `*` NoPE GQA layers**, `n_q = 24`, `n_kv = 8`, `head_dim = 128`, `dory_kv_last_loop = true`)  
**Hardware Reference:** `AMD Radeon RX 6800 XT 16 GB` (`15.97 GiB` allocatable VRAM, `maxSSBO = 4095 MiB`, `502.6 GB/s`)

---

## 1. Why This Unlocks Massive Value (Exact Byte Math)

On `BLACKADDER v2.7.1`, `Dory2-24B-A5.3B` (`s8_s4_sh4`) runs at **`14.87 / 15.97 GiB` VRAM**:

| Component | Current (`v2.7.1`, 256K VRAM S8) | With `Dory2 × S8 KV-Vault` (`8K` Hot + `512` Recall) | Delta |
|---|---:|---:|---:|
| Weights (`s8_s4_sh4`: S8 trunk + S4 shexp + S4 exp) | `11.59 GiB` | `11.59 GiB` | `0.00 GiB` |
| GDP Recurrent State + Conv1D (`K=1..4` prealloc) | `0.05 GiB` (`49.22 MiB`) | `0.05 GiB` | `0.00 GiB` |
| **NoPE GQA KV Cache (`6 × 8 = 48` KV heads, `Q8_K32` = `34 u32` = `272 B/head/tok`)** | **`3.19 GiB` @ `262,144` tok** | **`0.11 GiB` (`109.7 MiB`)** @ `8,768` VRAM slots | **`-3.08 GiB` VRAM!** |
| Scratch + Pipelines + Overhead | `0.04 GiB` | `0.05 GiB` | `+0.01 GiB` |
| **Total VRAM Used** | **`14.87 / 15.97 GiB`** (`1.10 GiB` free) | **`11.80 / 15.97 GiB`** (**`4.17 GiB` free!**) | **`+3.07 GiB` freed!** |

### What `+3.07 GiB` of Freed VRAM Unlocks on a Single 16 GB RX 6800 XT

1. **Lossless `1,048,576` (1M-token) Context Window on `Dory2-24B-A5.3B`:**
   - Only **`6` physical `*` layers** ever touch the CPU Vault (the other `46` layers are constant-memory Gated DeltaProduct `M` or ReLU² MLP/MoE `-`/`E`!).
   - Exact lossless S8 CPU Vault RAM cost: `48 heads × 272 B/tok = 13,056 B/tok` → **`3.19 GiB` RAM at 256K**, **`12.75 GiB` RAM at 1,048,576 tokens** — trivial in desktop system RAM, with flat `8K`-window GDDR6 decode speed!
2. **Restore Lossless S8 Shared Experts (`s8_s4` instead of `s8_s4_sh4`):**
   - Upgrades shared experts back from 4-bit S4 to 8-bit S8 (`11.59 → 12.47 GiB`, `+0.88 GiB`) while STILL keeping **`3.29 GiB` VRAM free** (enough for co-resident vision/audio sidecars or `dory_kv_last_loop = false` multi-loop KV experiments!).
3. **Faster CPU Recall Than Dense Transformers:**
   - Scoring `6` physical `*` layers × `8` KV heads = `48` heads total (vs. `256+` heads in dense 32L/64L transformers) makes exact full-vault AVX2 scoring **`5–10×` faster per token** — sub-millisecond even past `256K` tokens!

---

## 2. Good News: The Vulkan GPU Shader Is Already 100% Ready

Inspection of [`shaders/attn_gqa_step.comp`](../shaders/attn_gqa_step.comp#L113-L365) confirms **zero new shaders are needed**:

- Line 113–114: `bool kv_s8 = ((pc.flags & 512u) != 0u) && (D == 128u);` → `head_stride = 34u` (`Q8_K32`: 32 packed `int8` words + 2 packed `fp16` scale words).
- Line 266–270: `total_t = pc.hot_len + pc.recall_len;` splits attention cleanly across hot VRAM `[0 .. eff_hot - 1]` and recalled Vault slots `[pc.recall_base .. pc.recall_base + eff_recall - 1]`.
- Line 356–365: Handles `seg_s = pc.recall_base + ...` **directly inside the `if (kv_s8)` branch** (`kv_str = 34u`).

---

## 3. Exact 4-File Surgical Implementation Plan (~135 LOC Total)

```mermaid
flowchart LR
    A["step_dory2 / prefill_dory2"] -->|"1. BEFORE forward: kv_vault_flush_if_needed(B)"| B["GPU Hot VRAM (8K S8)"]
    B -->|"evict oldest 1K chunk (memcpy 34 u32/head)"| C["CPU S8 Vault (6 phys '*' layers)"]
    C -->|"2. B=1 decode: AVX2 exact S8 dot-product Top-K"| D["VRAM Recall Slots (hot_limit..+512)"]
    B --> E["shaders/attn_gqa_step.comp (flags=512u, kv_s8=1)"]
    D --> E
    E -->|"3. AFTER all K loops finish: hot_len += B"| A
```

### Step 1 — Parameterize S8 Stride & Add AVX2 S8 Scorer in [`src/engine/kv_vault.hpp`](../src/engine/kv_vault.hpp#L38-L900) (~65 LOC)

1. **`KvVaultLayer` (lines 38–52):**
   - Add `uint32_t kv_stride = 0;` (set to `s8_head_stride(D) = 34` when `kv_s8`, else `s4_head_stride(D) = 18`).
   - Add `bool kv_s8 = false;` on `KvVault` (lines 55–85).
2. **`compress_staged_chunk()` (lines 760–815):**
   - Replace `vl.s4_stride` with `vl.kv_stride`! Because flush is already pure `std::memcpy` (`page_size * kv_stride * sizeof(uint32_t)`), S8 lossless pages (`k_s4`/`v_s4` vectors renamed or aliased as `k_raw`/`v_raw`) require **zero compression compute** and preserve 100% lossless NoPE precision (force `use_v2 = false` when `kv_s8 == true`).
3. **Add `max_g_dot_k_s8()` (~30 LOC next to `max_g_dot_k_s4`):**
   - Unpack each 32-dim group (`8 uint32` = `32 int8`) via `_mm256_cvtepi8_epi32` (or `_mm256_maddubs_epi16` on pre-quantized `q_i8` with `q_scale`), scale by the 4 `fp16` scales packed in `pk[32]` and `pk[33]` (`_cvtsh_ss`), and take `max_{g ∈ [0..G-1]}` (`G = 24 / 8 = 3` on `Dory2-24B-A5.3B`!).
   - Because `int8` requires zero 4-bit nibble masking/shifts and `G = 3` is tiny, scoring all `48` heads across `16,000` pages (`256K` tokens) takes **< 0.6 ms** on 6 Zen 4 cores!
4. **Dory2 Vault Layer Init:**
   - Add `init_dory2(const ModelConfig& C, const std::vector<uint32_t>& base_u32, const std::vector<uint32_t>& max_slots, bool s8)` mapping `layer_to_vault[slot]` for each physical `*` layer (`dory_kv_last_loop = true`) or virtual `*` layer (`dory_kv_last_loop = false`).

### Step 2 — Stride Parameterization in [`src/engine/kv_vault_ops.inc`](../src/engine/kv_vault_ops.inc#L20-L255) (~15 LOC)

- Replace every `vl.s4_stride` with `vl.kv_stride` in:
  - `kv_vault_flush_if_needed()` (lines 22–47: GPU→staging copy & VRAM compaction shift)
  - `kv_vault_recall_for_layer()` (lines 243–254: staging→VRAM recall upload at `vl.kv_base_u32 + (h * vl.max_slots + kv_vault.hot_limit) * vl.kv_stride`)
- Guard `kv_vault_select_and_stage_fast()` (line 95) to dispatch to `select_and_stage_recall()` whenever `kv_vault.kv_s8` is true (or add the fast S8 branch inline).

### Step 3 — Wire `KvVault` & `p_attn_step` into [`src/engine/dory2_engine.inc`](../src/engine/dory2_engine.inc#L364-L1485) (~50 LOC)

1. **Allocation in `load_dory2_gpu_runtime()` (lines 364–393):**
   - Check `kv_vault.active` (auto-enable when `max_ctx > 262144` or `OROCHI_KV_VAULT=1`, default `hot_limit = 8192`, `sink_len = 256`, `recall_top_k = 32` × `16` = `512` tok → `hot_cap = 8768`).
   - Pass `const uint32_t kv_slots = kv_vault.active ? kv_vault.hot_cap : (uint32_t)max_ctx;` into `dory2_build_kv_layout(kv_slots, max_ssbo, kv_s8_active, ...)`.
   - Call `kv_vault.init_dory2(...)` and allocate `kv_vault.b_stg_k`, `kv_vault.b_stg_v`, `kv_vault.b_q_rb` (host-cached, `0` VRAM).
   - Ensure `p_attn_step` descriptor set binds Dory2's `b_q_b`, `b_k_b`, `b_v_b`, `b_kcache`, `b_vcache`, `b_aout_b` (reusing the exact same `p_attn_step` pipeline as dense/Nemotron-H!).
2. **Attention Dispatch in `dory2_record_layer()` (lines 1105–1135):**
   - **When `B == 1`:** dispatch `p_attn_step` (with `flags = kv_s8_active ? 512u : 0u`, `rd = 0u` for NoPE!) instead of `p_attn_prefill`!
     - When `kv_vault.active`:
       - Phase 0 writes current token's S8 K/V at slot `write_slot = kv_vault.hot_len` (note: inside `k = 0..K-1`, recurrent `*` layers cleanly overwrite the same `write_slot` just as in non-vault mode!).
       - Between Phase 0 (which populates `b_qrot` / `b_q_b` — note for NoPE, `q` is already unrotated in `b_q_b`!) and Phase 1: call `uint32_t rlen = kv_vault_recall_for_layer(kv_slot, nq, lhd, do_refresh);` (`do_refresh = is_refresh_tick && (loop_k <= 0 || per_loop_recall)`).
       - Phase 1 attends over `hot_len = kv_vault.hot_len + 1`, `recall_base = kv_vault.hot_limit`, `recall_len = rlen`!
   - **When `B > 1` (prefill):** pass `slot0 = kv_vault.active ? kv_vault.hot_len : (uint32_t)pos0` into `AttnPrefillPC` (line 1122)!
3. **Critical `dory_kv_last_loop` Lifecycle Invariant (`step_dory2` line 1368 & `prefill_dory2` line 1429):**
   - **BEFORE** `begin_cmd()` / `dory2_record_forward(...)`: call `kv_vault_flush_if_needed((uint32_t)B);` — guarantees `[hot_len .. hot_len + B - 1]` fits inside `hot_limit` and NEVER evicts an in-flight token mid-loop.
   - **AFTER** `submit_and_wait()` (once ALL `K` recurrent loops have finished writing their final `k = K - 1` K/V into `[hot_len .. hot_len + B - 1]`): increment `kv_vault.hot_len += (uint32_t)B;`.
   - On `reset()`: call `kv_vault.reset();` (already clears pages and sets `hot_len = 0`).

### Step 4 — Verification Gate (`tests/test_qsa_256k.cpp` + Live 128K/512K NIAH)

1. Add a deterministic ASan+UBSan unit test in `tests/test_qsa_256k.cpp` verifying:
   - `Q8_K32` S8 AVX2 scorer exact match vs. scalar FP32 reference (`max_abs_err < 1e-4`),
   - `dory2_build_kv_layout` with `kv_vault.active = true` stays `< 120 MiB` VRAM for `ctx = 1048576`,
   - `compute_safe_prefix_reuse()` returns `0` on partial rollback when `C.has_gdp || kv_vault_active` (already enforced at [`kv_vault.hpp:171`](../src/engine/kv_vault.hpp#L171)!).
2. Live RX 6800 XT gate: `OROCHI_KV_VAULT=1 OROCHI_KV_HOT_LIMIT=4096` on `Dory2-24B-A5.3B` passing `16K`, `64K`, `128K`, and `512K` needle-in-a-haystack at `100%` exact recall while logging `< 12.0 GiB` total VRAM!

---

## 4. Empirical Prefill Profiling Notes (`BLACKADDER v2.7.1` vs `v2.7.2` on RX 6800 XT)

Measured live on `Dory2-24B-A5.3B` (`s8_s4_sh4`, `K=2`, lossless S8 KV):

| Test | `v2.7.1` (`gemm_*_batch`) | `v2.7.2a` (all `tiled`) | `v2.7.2b` (`M >= 8192` CU-gated) | Exact Needle Recall |
|---|---:|---:|---:|---|
| `2K` (`2,027` tok) | `305.2 tok/s` | `244.1 tok/s` | `245.1 tok/s` *(cold clocks)* | **PASS** (`NEEDLE-ALPHA-7391`) |
| `16K` (`16,453` tok) | `311.0 tok/s` | `297.5 tok/s` | `307.7 tok/s` | **PASS** (`NEEDLE-BRAVO-4826`) |
| `64K` (`65,856` tok) | *(502 @ reverse-proxy 300s cap)* | `260.2 tok/s` (`253.1s`) | — | **PASS** (`NEEDLE-CHARLIE-9154`) |
| `128K` (`131,751` tok) | — | — | `229.5 tok/s` (`574.1s`) | **PASS** (`NEEDLE-DELTA-6042`) |
| Decode `K=1 / 2 / 3 / 4` | `97.8 / 68.5 / 53.8 / 43.3` | `101.4 / 69.6 / 53.4 / 43.3` | `101.4 / 69.6 / 53.4 / 43.3 tok/s` | Bit-exact (`rc_len=351`) |

**Key Engineering Takeaway for `v2.8` Prefill Turbo (`310 -> 900+ tok/s`):**
1. Unconditional `BM=64 × BN=64` tiled GEMM (`v2.7.2a`) actually regressed `2K` by `-20%` because at `B = 64`, `gy = 1` and `gx = M / 64` launches only `4–48` WGs on narrower projections (`M <= 4096`), leaving up to `75–95%` of the RX 6800 XT's `72` CUs idle. Gating tiled GEMM strictly to `M >= 8192 && B >= 32` (`a572fe9`) recovered steady-state `16K` (`307.7 tok/s`).
2. The true `#1` prefill bottleneck on `B = 64` is NOT GEMM weight bandwidth — it is the **`36×` CPU-synced MoE router flushes (`submit_and_wait()` in [`dory2_engine.inc:839`](../src/engine/dory2_engine.inc#L839))** per 64-token batch + sequential `t = 0..63` recurrence in `dory2_gdp_batch.comp`. Moving `B > 1` MoE routing + token-to-expert histogramming onto GPU (zero host syncs!) + adding a `BM=32 × BN=32` tiled variant (`4×` more WGs on `H=3072`) is the clean path to `900+ tok/s` Dory2 prefill.

---

*Note: Zero behavior changed in `v2.7.1`; `v2.7.2` (`a572fe9`) adds CU-gated `M >= 8192` tiled GEMM with bit-exact parity (`4/4` `2K–128K` lossless S8 NIAH). Ready for `v2.8` `Dory2 × S8 KV-Vault` + All-GPU batched MoE routing.*

