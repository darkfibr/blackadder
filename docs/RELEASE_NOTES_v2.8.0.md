# BLACKADDER v2.8.0 — RDNA2 Vulkan Turbo, Lossless S8 KV-Vault & Native Looped Dory2-MoE

> **Upstream Attribution & License (`AGPL-3.0`)**  
> **BLACKADDER** is an AMD RDNA2 / RDNA3 / Mesa RADV fork of **[`1picassoai/orochi`](https://github.com/1picassoai/orochi)** by **[@_Vinnj](https://github.com/1picassoai)**, built directly on **Vulkan 1.2 + Mesa RADV / ACO** (`0% CUDA · 0% ROCm · 0% Python` at runtime). Preserves the **GNU Affero General Public License v3.0 (`AGPL-3.0`)**.

**`BLACKADDER v2.8.0`** ships full native **Looped Recurrent-Depth MoE (`Dory2-24B-A5.3B` & `Dory2.0-4B`, `K = 1..4` dynamic depth)** alongside five bare-metal **Vulkan 1.2 / RADV ACO** performance and memory pillars:

1. **Lossless 8-Bit S8 (`Q8_K32`) KV-Vault with AVX2+F16C Top-K Recall & Loop-Safe Gating (`--kv-vault`):**
   - Extends `KvVault` to store lossless 8-bit `Q8_K32` KV pages in host RAM with exact AVX2+F16C (and portable scalar fallback) Top-K recall into a compact VRAM hot window (`--kv-vram-window 4096|8192`).
   - Wires `K = 1..4` loop-safe flush/commit lifecycle (`dory_kv_last_loop` and `per_loop`) and Split-KV `attn_gqa_step.comp` into Dory2 decode.
   - **Live RX 6800 XT (`256K` ctx on `Dory2-24B-A5.3B`):** shrinks VRAM KV cache from **`3.19 GiB` → `58.2 MiB` (`54.8×` smaller)**, freeing **`3.13 GiB` VRAM** (`14.87 → 11.74 GiB`) while passing **`25,740`-token** needle-in-a-haystack verbatim from CPU S8 Vault (`430.9 tok/s` prefill, `48.67 tok/s` decode).

2. **All-GPU Indirect Batched MoE Routing & Prefill Dispatch (`shaders/dory2_moe_{route,gemm_s4,gemm_s8}.comp`):**
   - Replaces per-layer CPU router `submit_and_wait()` flushes during batched Dory2 MoE prefill with a 6-wave all-GPU pipeline: `router_fp32` → 2-level subgroup exclusive prefix-scan & tile schedule → `vkCmdDispatchIndirect` zero-copy grouped S4/S8 GEMM with fused `ReLU²` and weighted scatter-reduce.
   - **Live RX 6800 XT (`25,740`-token prefill, `K=2`):** **`309.5 → 409.7 tok/s` (`+32.4%`, `-20.3 s` wall time)** with exact needle retrieval (`OROCHI_DORY_MOE_ALLGPU_BATCH=0|1` A/B toggle).

3. **Bare-Metal RDNA2 / ACO Decode Fusion (`shaders/dory2_loop_ops.comp`, `shaders/gemv_{s4,s8}_off.comp`, `shaders/router_fp32.comp`):**
   - Eliminated dynamic `float vals[16]` indexing in `dory2_loop_ops.comp` (removing `153` `s_waitcnt vmcnt(0)` stalls via coalesced 128-bit `vec4` loads + 1-barrier `wg_sum_256`: **`4.24×–5.18×`** faster).
   - Fused loop-entry copy+add+norm (`mode 8`: **`-12` DMA copies, `-11` barriers** at `K=4`, `5.14×` faster), fused 128-WG `adapter_down + agate` (`mode 9`: **`-110` dispatches, `-110` barriers**, `100%` 72-CU saturation), and fused exit `state_update.bias` (`mode 5`).
   - Universal GEMV + Router upgrades across **all** models: `gemv_s8_off.comp` dropped `80 → 64` VGPRs (`+33%` RDNA2 wave occupancy: `12 → 16` waves/SIMD), `gemv_s4_off.comp` widened L2/DRAM bank rotation to `K % 1024 == 0` with fused `add_mode = 2` (`ReLU²`), and `router_fp32.comp` vectorized to `2× vec4` (`1.44×–5.15×` faster across 32E–256E MoE models).
   - **Live RX 6800 XT (`Dory2-24B-A5.3B`, `K=1..4`):** **`+19.1% to +21.9%`** decode (`K=1: 117.67`, `K=2: 82.78`, `K=3: 64.11`, `K=4: 52.44 tok/s`) and **`+34.4% to +36.2%`** short-prompt prefill.

4. **Universal Zero-Host-Sync All-GPU Single-Token MoE Decode (`src/engine/forward_step.inc`, `src/engine/engine_loader.inc`):**
   - Wires `router_fp32.comp` + `mtp_moe_allgpu.comp` into standard single-token MoE decode (`step()`) for every VRAM-resident MoE layer (`L.gpu_hot_experts == NE`), including Hyper-Connections (`C.has_hc`), mixed GPU/CPU residency, and multi-slab layouts.
   - Eliminates `2 × L_gpu_moe` `submit_and_wait()` host stalls per token (up to **96 host syncs/tok** on 48L VRAM-resident MoE models such as Qwen3-MoE, Qwen3.5-MoE, Qwen4-MoE, GLM-4.5-Air, and Mixtral; zero allocation overhead on partial-offload models; `OROCHI_ALLGPU_MOE_STEP=0|1` A/B toggle).

5. **Universal `attn_gqa_step.comp` RDNA2/3 S8 + S4 + D256 + Phase-2 Turbo:**
   - Single-cycle `v_cvt_f32_ubyte0..3` decode (`w ^ 0x80808080u` for S8; even/odd nibble swizzle for S4/D256), wave-uniform 3-head fast path (`!has_h3` for `G <= 3`), triple-LDS merge (`8 → 1` barrier), and parallel Phase-2 reduction — preserving the exact 96B push-constant ABI, `VGPRs = 128`, `0` spills, `8` waves/SIMD.
   - **Live RADV A/B:** **`16 / 16`** benchmark shapes faster (`0` regressions, up to **`1.27×`** on `G=3` S8 and **`1.15×`** on `D=256`).

6. **Native Looped Dory2-MoE Stack (`v2.4 → v2.8.0` included in this release):**
   - Full Gated DeltaProduct (`m = 3`) + Looped Conditioning + Sparse `ReLU²` MoE (`dory2_gdp_{step,batch}.comp`, `dory2_loop_ops.comp`), hybrid `s8_s4_sh4` quantization (S8 trunk + S4 shared/routed experts), persistent `ORODORY2` v1 warm disk cache (`~75s → ~4s` warm boot), dynamic per-request `dory_loops` (`K = 1..4`), `<think>` budget forcing with sentence-boundary grace window, scratchpad cycle auto-exit, and `chat_template_kwargs.enable_thinking` + `<tool_call>` recovery.

---

## Live Hardware Benchmarks — AMD Radeon RX 6800 XT (`RADV NAVI21`, 502.3 GB/s GDDR6)

### 1. `Dory2-24B-A5.3B` (`s8_s4_sh4`, `ctx=32768`, 160-token greedy decode, `v2.7.2` vs `v2.8.0`)

| Recurrent Depth | `v2.7.2` Decode | `v2.8.0` Decode | Decode Gain | `v2.7.2` Prefill (70t) | `v2.8.0` Prefill (70t) | Prefill Gain |
|---|---:|---:|---:|---:|---:|---:|
| **`K = 1`** | `96.55 tok/s` | **`117.67 tok/s`** | **`+21.9%` (`1.219×`)** | `422.8 tok/s` | **`574.8 tok/s`** | **`+36.0%`** |
| **`K = 2`** | `69.31 tok/s` | **`82.78 tok/s`** | **`+19.4%` (`1.194×`)** | `295.0 tok/s` | **`396.6 tok/s`** | **`+34.4%`** |
| **`K = 3`** | `53.85 tok/s` | **`64.11 tok/s`** | **`+19.1%` (`1.191×`)** | `222.8 tok/s` | **`303.5 tok/s`** | **`+36.2%`** |
| **`K = 4`** | `43.64 tok/s` | **`52.44 tok/s`** | **`+20.2%` (`1.202×`)** | `180.8 tok/s` | **`244.1 tok/s`** | **`+35.0%`** |

### 2. `Dory2-24B-A5.3B` Long-Context (`25,740`-token Haystack, `K = 2`, Needle at 42% Depth)

| Configuration | Prefill Time | Prefill Speed | Decode Speed | VRAM Footprint | Exact NIAH |
|---|---:|---:|---:|---:|---|
| `v2.8.0` `OROCHI_DORY_MOE_ALLGPU_BATCH=0` (`ctx=32K`) | `83.17 s` | `309.5 tok/s` | `76.16 tok/s` | `12.08 GiB` | **PASS** |
| `v2.8.0` `OROCHI_DORY_MOE_ALLGPU_BATCH=1` (`ctx=32K`) | **`62.83 s`** | **`409.7 tok/s` (`+32.4%`)** | `75.66 tok/s` | `12.08 GiB` | **PASS** |
| `v2.8.0` `ctx=262144` (VRAM KV baseline) | — | — | `82.37 tok/s` | `14.87 GiB` (`KV=3.19 GiB`) | — |
| `v2.8.0` `ctx=262144 --kv-vault --kv-vram-window 4096` | **`59.74 s`** | **`430.9 tok/s` (`+39.2%`)** | `48.67 tok/s` | **`11.74 GiB` (`KV=58.2 MiB`, `-3.13 GiB`!)** | **PASS** |

### 3. Non-Dory2 MoE Regression & Sync-Elimination Check (`ctx=8192`, 96-token greedy)
- **`Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL`** (`114/128` hot/L → `22/23` All-GPU MoE layers, `44` host syncs/tok eliminated, `14.97 GiB` VRAM): **`99.76 tok/s`** (`OROCHI_ALLGPU_MOE_STEP=1`) vs `98.16 tok/s` (`=0`) vs `99.96 tok/s` (`v2.7.2`, zero regression).

---

## Quick Usage (`Dory2-MoE` & `--kv-vault`)

```bash
# 1. Dory2-24B-A5.3B server (s8_s4_sh4 hybrid quant, 256K lossless S8 KV, dynamic K=1..4 loops)
OROCHI_DORY_QUANT=s8_s4_sh4 OROCHI_DORY_LOOPS=2 OROCHI_DORY_KV_MODE=last_loop \
  ./build/blackadder run /path/to/dory2-24b-a5b-bf16.gguf \
  --host 0.0.0.0 --port 8099 --ctx 262144 --think-budget 2048

# Override recurrent depth per OpenAI API request ("dory_loops": 1..4):
curl http://127.0.0.1:8099/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dory2","dory_loops":4,"messages":[{"role":"user","content":"Verify this algorithm."}]}'

# 2. Lossless 8-bit S8 KV-Vault (frees >3.1 GiB VRAM at 256K or unlocks 512K–1M ctx on 16 GB GPUs!)
OROCHI_DORY_QUANT=s8_s4_sh4 OROCHI_DORY_LOOPS=2 OROCHI_DORY_KV_MODE=last_loop \
  ./build/blackadder run /path/to/dory2-24b-a5b-bf16.gguf \
  --host 0.0.0.0 --port 8099 --ctx 524288 --kv-vault --kv-vram-window 4096

# 3. A/B Benchmarking Toggles (both enabled by default in v2.8.0):
#   OROCHI_DORY_MOE_ALLGPU_BATCH=0   # Force legacy host-synced Dory2 MoE prefill
#   OROCHI_ALLGPU_MOE_STEP=0         # Force legacy host-routed single-token MoE decode
```

---

## Verification Summary (`0` Warnings · `52` Validated SPIR-V Shaders · `25 / 25` ASan+UBSan Suites PASS)
- `make clean && make -j$(nproc) all`: **0 compiler/shader warnings**, `6.1 MiB` static binary (`0% CUDA · 0% ROCm · 0% Python`).
- `make test_all`: **25 / 25** ASan+UBSan suites PASS on live Vulkan 1.2 Mesa RADV (`> 21.9M` checks):
  - `test_dory2_kernels` (`3,912,477` checks), `test_dory2_moe_batch` (`239,955` checks), `test_allgpu_moe_step` (`8,093` checks, `cos=1.000000`, `1L <= 3.70e-6`), `test_attn_gqa_step` (`36/36` cases, `252,151` checks, `FP64 <= 8.05e-7`), `test_qsa_256k` (`497,881` checks, AVX2+F16C & scalar), `test_mamba2_nemotron` (`17,049,773` checks, `0 B` VRAM leak), `test_dory2_engine` (`164` checks), `test_dory2_steering` (`6/6`), `test_disconnect_abort` (`148/148`), plus all 16 omnimodal & tool-calling suites.
