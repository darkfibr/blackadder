<div align="center">
  <img src="./assets/blackadder_patch.jpg" alt="BLACKADDER Tactical Patch" width="148" />

  <h1>BLACKADDER v2.8.0</h1>

  <p><strong>The 6.1 MB Zero-ROCm Omnimodal Bare-Metal C++17 + Vulkan 1.2 Engine for AMD RDNA2 / RDNA3 / Mesa RADV</strong><br />
  <strong>4 Modalities · 1 Static Binary · 52 Validated SPIR-V Shaders · 25 ASan+UBSan Suites · 0% CUDA · 0% ROCm · 0% Python</strong><br />
  <strong>Native Looped Recurrent MoE &amp; Lossless S8 KV-Vault (<code>v2.8.0</code>):</strong> <strong><code>Dory2-24B-A5.3B</code></strong> (<code>s8_s4_sh4</code>, Gated DeltaProduct + Sparse <code>ReLU&sup2;</code> MoE, dynamic <code>K=1..4</code> depth) at <strong>117.67 / 82.78 / 64.11 / 52.44 tok/s</strong> (<strong>+19–22%</strong> decode &amp; <strong>+32–39%</strong> prefill vs <code>v2.7.2</code>, <strong>409.7 tok/s</strong> all-GPU indirect batched MoE prefill @ 25.7K) · <strong>Lossless S8 (<code>Q8_K32</code>) KV-Vault</strong> cuts <code>256K</code> VRAM KV from <strong>3.19 GiB &rarr; 58.2 MiB</strong> (<strong>-3.13 GiB VRAM</strong>, exact 25.7K needle recall) · Universal 4-wave zero-host-sync All-GPU MoE decode (up to <strong>96 host syncs/tok eliminated</strong>) &amp; <code>v_cvt_f32_ubyte0..3</code> RDNA2/3 GQA turbo (up to <strong>1.27&times;</strong>)<br />
  <strong>Native Mamba-2 Hybrid &amp; 1M Context:</strong> <strong><code>Nemotron-Labs-Cascade-3-30B-A3B</code></strong> (<code>nemotron_h_moe</code>, 23L Mamba-2 SSM + 23L Non-Gated ReLU&sup2; MoE + 6L Pure NoPE GQA) at <strong>148.84 tok/s</strong> (All-S4 + PCIe zero-copy, <strong>+37.2% vs hand-tuned peak <code>llama.cpp</code></strong>) / <strong>108.95 tok/s</strong> (S8-BB) · <strong>64K &amp; 256K needle 100% exact</strong> (`0.11` / `0.42 GiB` KV) · <strong>1M context (`1,048,576`) live @ 78.14 tok/s</strong> (`1.69 GiB` 4-bit KV + `46 MiB` Mamba-2 state in `15.32 GiB` VRAM) · <strong>18/18 Tekken BPE</strong> &amp; native XML <code>tool_calls</code><br />
  <strong>Agent-Ready LLMs &amp; 256K QSA:</strong> Native OpenAI <code>tools</code> / <code>tool_calls</code> (streaming SSE + multi-turn <code>role:"tool"</code> for <strong>Nemotron-Cascade-3</strong>, <strong>Muse Harmony/Atem</strong> &amp; <strong>Qwen3/Qwen4</strong>) · <strong><code>14/14</code> bit-exact GPT-4o BPE</strong> (<code>heretic-q8</code> <strong>15/16</strong> bakeoff) · <code>Qwen4-35B-A3B</code> at <strong>74.5–95.3 tok/s native <code>blk.40</code> MTP</strong> &amp; <strong>256K QSA (`103K` dual-needle exact, `14.83 GiB`)</strong> · <code>Muse-Glimmer-1.5-30B</code> up to <strong>512K exact VRAM KV</strong> / <strong>1M KV-Vault</strong> · <strong>Phoenix Bouncer Drop-In (`199 ms` SIGTERM teardown)</strong><br />
  <strong>Native Vision (<code>--mmproj</code>):</strong> GPU 27L Qwen3-VL/Qwen4 ViT w/ Wave32 Flash-Attention 2 (<strong>1.03 s</strong> for 1,008 HD tokens, exact OCR, OpenAI <code>image_url</code> &amp; XSS-safe Web UI upload)<br />
  <strong>Native Image Gen &amp; I2I (<code>imagine</code>):</strong> <strong><code>FLUX.3-Image-Klein</code> + Flux2/MOSS VAE</strong> (<strong>2.35 s</strong> DiT @ 512&times;512 4-step <code>2.86 GiB</code> · <strong>44.22 s</strong> DiT @ 1024&times;1024 16-step <code>3.42 GiB</code> · Diffusers+Comfy <code>--lora</code> · <code>--ref</code> I2I) <strong>+ <code>Qwen-Image-2.1</code> + 64-ch RGBA VAE</strong> (<strong>16.90 s</strong> @ 512&times;512 · <strong>97.53 s</strong> @ 1024&times;1024 · DoRA <code>--lora</code>) <strong>+ <code>Z-Image-Turbo</code></strong> (<strong>6.80 s</strong> / <strong>36.03 s</strong>, all auto-detected)<br />
  <strong>Native 48 kHz Stereo Music (<code>compose</code>):</strong> <code>ACE-Step v1.5 Turbo</code> DiT + Vulkan 1D Oobleck VAE (<strong>749.2 ms</strong> DiT+VAE for 15.04 s stereo = <strong>20.1&times; realtime</strong>, <strong>12% faster than <code>ace-synth</code></strong>, <strong>1.60 GiB VRAM</strong>)</p>

  <p>
    <img src="https://img.shields.io/badge/Vulkan-1.2%20%7C%20Mesa%20RADV-E53935?style=for-the-badge&logo=vulkan&logoColor=white" alt="Vulkan 1.2 Mesa RADV" />
    <img src="https://img.shields.io/badge/C%2B%2B17-0%25%20CUDA%20%7C%200%25%20ROCm%20%7C%200%25%20Python-1B1916?style=for-the-badge" alt="Pure C++17" />
    <img src="https://img.shields.io/badge/License-AGPL--3.0-FF6B00?style=for-the-badge" alt="AGPL-3.0" />
    <a href="./docs/RELEASE_NOTES_v2.8.0.md"><img src="https://img.shields.io/badge/v2.8.0%20Release%20Notes-Read%20Shootout-215440?style=for-the-badge&logoColor=white" alt="v2.8.0 Release Notes" /></a>
    <a href="./BLACKADDER.md"><img src="https://img.shields.io/badge/Omnimodal%20Dossier-Read%20Receipts-1B3A4B?style=for-the-badge&logoColor=white" alt="Omnimodal Dossier" /></a>
  </p>

  <br />
  <img src="./assets/blackadder_hero.jpg" alt="BLACKADDER — Vulkan 1.2 AMD RDNA2 / RADV Hero Banner" width="100%" />
</div>

---

> **Upstream Attribution & License (`AGPL-3.0`)**
> **BLACKADDER** is an AMD RDNA2 / RDNA3 / Mesa RADV fork of **[`1picassoai/orochi`](https://github.com/1picassoai/orochi)** (`v0.2.3`, commit `3b83ead5`) by **[@_Vinnj](https://github.com/1picassoai)**. All original engine architecture, 4-bit S4 quantization, Dual-Brain execution, and KV-Vault concepts belong to upstream OROCHI. BLACKADDER preserves the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** — see [`LICENSE`](./LICENSE).

---

## What's New in BLACKADDER v2.8.0 (RDNA2 Vulkan Turbo, Lossless S8 KV-Vault & Native Looped `Dory2-MoE`)

Five bare-metal **Vulkan 1.2 / Mesa RADV ACO** pillars + full native **Looped Recurrent-Depth MoE (`Dory2-24B-A5.3B` & `Dory2.0-4B`)** verified on **AMD Radeon RX 6800 XT (`RADV NAVI21`, 502.3 GB/s GDDR6)** (`0` warnings, `52` validated SPIR-V shaders, `25 / 25` ASan+UBSan suites PASS):

- **Lossless 8-Bit S8 (`Q8_K32`) KV-Vault (`--kv-vault`, `--kv-vram-window`):** Host-RAM lossless S8 KV pages with exact AVX2+F16C (and scalar fallback) Top-K recall into a compact VRAM hot window, loop-safe for `K = 1..4` recurrent models. Cuts `Dory2-24B-A5.3B` `256K` VRAM KV from **`3.19 GiB` → `58.2 MiB` (`-3.13 GiB` VRAM freed: `14.87 → 11.74 GiB`)** while passing exact `25,740`-token NIAH from CPU Vault at **`430.9 tok/s` prefill**.
- **All-GPU Indirect Batched MoE Prefill (`shaders/dory2_moe_{route,gemm_s4,gemm_s8}.comp`):** 6-wave GPU router + 2-level subgroup exclusive prefix-scan + `vkCmdDispatchIndirect` zero-copy grouped S4/S8 GEMM with fused `ReLU²` — eliminates per-layer host syncs (`OROCHI_DORY_MOE_ALLGPU_BATCH=0|1`), jumping `25,740`-token prefill from **`309.5 → 409.7 tok/s` (`+32.4%`, `-20.3 s`)**.
- **Bare-Metal RDNA2 ACO Decode Fusion (`shaders/{dory2_loop_ops,gemv_s8_off,gemv_s4_off,router_fp32}.comp`):** Eliminated `153` `vmcnt(0)` stalls via `vec4` loads (`4.24×–5.18×` faster), fused `loop_entry` (`mode 8`: `-12` DMA copies, `-11` barriers) & 128-WG `adapter_down + agate` (`mode 9`: `-110` dispatches/barriers), dropped `gemv_s8_off` to `64` VGPRs (`16` waves/SIMD, `+33%` occupancy), widened `gemv_s4_off` swizzle to `K % 1024 == 0` with fused `ReLU²`, and vectorized `router_fp32` (`2× vec4`, `1.44×–5.15×` faster).
- **Universal Zero-Host-Sync All-GPU Single-Token MoE Decode (`src/engine/forward_step.inc`):** Wires `router_fp32` + `mtp_moe_allgpu` into standard MoE decode for every VRAM-resident MoE layer (`L.gpu_hot_experts == NE`), eliminating up to **`96` `submit_and_wait()` stalls/token** on 48L MoE models (Hyper-Connections, mixed GPU/CPU residency, multi-slab safe; `OROCHI_ALLGPU_MOE_STEP=0|1`).
- **Universal `attn_gqa_step.comp` RDNA2/3 S8 + S4 + D256 + Phase-2 Turbo:** Single-cycle `v_cvt_f32_ubyte0..3` decode (`w ^ 0x80808080u` S8 / nibble-swizzle S4), wave-uniform 3-head fast path (`!has_h3`), triple-LDS merge (`8 → 1` barrier), and parallel Phase 2 (`16 / 16` RADV microbenchmarks faster, up to **`1.27×`**, `0` spills).

### Live RX 6800 XT Shootout — `Dory2-24B-A5.3B` (`s8_s4_sh4`, `v2.7.2` vs `v2.8.0`)

| Benchmark (`AMD RX 6800 XT`, `RADV NAVI21`) | `v2.7.2` / Legacy | `v2.8.0` | Gain / Result |
|---|---:|---:|---|
| Decode **`K = 1`** (`ctx=32K`, 160t greedy) | `96.55 tok/s` | **`117.67 tok/s`** | **`+21.9%`** (`70t` prefill **`574.8 tok/s`**, `+36.0%`) |
| Decode **`K = 2`** (`ctx=32K`, 160t greedy) | `69.31 tok/s` | **`82.78 tok/s`** | **`+19.4%`** (`70t` prefill **`396.6 tok/s`**, `+34.4%`) |
| Decode **`K = 3`** (`ctx=32K`, 160t greedy) | `53.85 tok/s` | **`64.11 tok/s`** | **`+19.1%`** (`70t` prefill **`303.5 tok/s`**, `+36.2%`) |
| Decode **`K = 4`** (`ctx=32K`, 160t greedy) | `43.64 tok/s` | **`52.44 tok/s`** | **`+20.2%`** (`70t` prefill **`244.1 tok/s`**, `+35.0%`) |
| **`25.7K` Prefill** (`K=2`, `ALLGPU_BATCH=0` vs `1`) | `309.5 tok/s` (`83.17s`) | **`409.7 tok/s` (`62.83s`)** | **`+32.4%`**, NIAH **PASS** (`75.66 tok/s` decode) |
| **`256K` `--kv-vault`** (`window=4096`, `25.7K` NIAH) | `14.87 GiB` (`3.19 GiB` KV) | **`11.74 GiB` (`58.2 MiB` KV)** | **`-3.13 GiB` VRAM**, **`430.9 tok/s`** prefill, NIAH **PASS** |

See **[`docs/RELEASE_NOTES_v2.8.0.md`](./docs/RELEASE_NOTES_v2.8.0.md)**, **[`docs/BLACKADDER_V28_DECODE_AUDIT.md`](./docs/BLACKADDER_V28_DECODE_AUDIT.md)**, and **[`docs/DORY2_KV_VAULT_BLUEPRINT.md`](./docs/DORY2_KV_VAULT_BLUEPRINT.md)** for full technical details, ACO ISA tables, and A/B toggles.

---

## What's New in BLACKADDER v2.3.3 (Client-Disconnect Abort, Exact-FP32 S8 Tiled GEMM & RADV Tuning)

Hardened for long-running agentic tool-calling servers on **AMD RX 6800 XT (RDNA2, Mesa RADV Vulkan 1.2)** (`0` `-Wall -Wextra` warnings, **`46 / 46`** `spirv-val --target-env vulkan1.2`, **`0`** spilled VGPRs / `0 B` scratch):

- **Immediate Client-Disconnect Abort & Slot/KV Hygiene (`src/server/http_server.hpp`, `src/engine/{forward_step,forward_batch}.inc`, `src/engine/qwen4_mtp.inc`, `tests/test_disconnect_abort.cpp`):**
  - POSIX `poll(POLLIN | POLLRDHUP, 0)` + `MSG_PEEK | MSG_DONTWAIT` catches `FIN` (including unread trailing bytes), `RST` (`POLLERR | POLLHUP`), `POLLNVAL`, and server shutdown; `send_all()` handles `EINTR`/`EPIPE`/`ECONNRESET` cleanly with `MSG_NOSIGNAL`, and `reply_raw()`/`reply_http()` return `bool` so broken-pipe replies skip prompt caching and hot-expert promotion.
  - Closed the streaming silent-buffer blind spot (polling during UTF-8, `StopSeqFilter`, `<think>`, and multi-token `<tool_call>` buffering), added abort checks across all 4 streaming and 4 non-streaming decode paths, decoupled HTTP probes from sticky `bg.cancel_req`, and wired zero-overhead `thread_local ScopedCancelProbe` mid-layer cancel hooks (including `step_mtp_speculative` bailout), `HttpSlotGuard` `/slots` tracking, and conservative `attempted_end` SWA-safe post-cancel KV recovery (`decide_cancel_kv_action`).
  - **Verified:** **`148 / 148`** loopback TCP assertions in `test_disconnect_abort` (ASan+UBSan) and live **AMD RX 6800 XT (RDNA2, Mesa RADV Vulkan 1.2)** mid-stream abort releasing the GPU from **`91% -> 0%` in `50 ms`** (`slot_idle=50ms`, post-cancel verbatim parity PASS).
- **Exact-FP32 Tiled S8 GEMM & Grouped MoE Tiled Dispatch (`shaders/gemm_s8_tiled.comp`, `src/engine/{engine_loader,forward_batch}.inc`):**
  - New `BM=64xBN=64xBK=32` planar 8-bit S8 GEMM keeping `int8 [-128..127]` lossless in `float16_t s_W[32][68]` with exact FP32 activations, FP32 accumulation, and K-phase rotation (`64` VGPRs vs `128` in `gemm_s8_batch`, `0` spills, `13,312 B` LDS, `16` subgroups/SIMD; **`1.77-2.07x`** faster vs `gemm_s8_batch` on Radeon 780M `B=256`, worst FP64 err `1.436e-03`). Preserves Nemotron-H exact-FP32 `wdown` prefill when `!nemotron_idp`.
  - Reuses `gemm_s4_tiled_spv` for grouped MoE dynamic dispatches (`grp.nh >= 32`, guarded on `H` and `moe_mi` multiples of `128`).
- **4-Row `mtp_moe_allgpu.comp` & Zero-Bounce GPU MTP Router (`shaders/mtp_moe_allgpu.comp`, `src/engine/qwen4_mtp.inc`):**
  - Switched `local_size_x` `128 -> 64` (2 warps × 4 rows/warp, preserving the exact existing dispatch grid; `80` VGPRs, `0` spills, `3,072 B` LDS, `12` subgroups/SIMD, FP64 parity max err `<= 5.005e-04`).
  - Added `p_mtp_router_gpu` writing directly to resized VRAM `b_mtp_rlog` (flag bit 7 `rlog_off_H`), eliminating the host-cached bounce copy and two `transfer_barrier()`s, plus `thread_local` scratch reuse in `mtp_compute_dist()`.
- **Persistent `VkPipelineCache`, Queue Guard & CPU Spin Knob (`src/engine/{vk_context.inc,vk_types.hpp,cpu_pool.hpp}`):**
  - Atomic temp+rename disk cache under `~/.cache/blackadder/` keyed on `(vendorID, deviceID, driverVersion, pipelineCacheUUID)` (`64 MiB` cap, corrupt fail-open, `OROCHI_NO_PIPELINE_CACHE=1` opt-out; **`328,544 B`** verified live on RX 6800 XT).
  - Explicit universal graphics+compute queue family preference (`OROCHI_COMPUTE_QUEUE=1` fallback) and env-tunable `OROCHI_CPU_SPIN` (default `80000`, clamped `0..5000000`).
- **Live AMD RX 6800 XT (RDNA2, Mesa RADV Vulkan 1.2) Smoke Check (`nemotron_h_moe`, `kv_mode=gpu_vram_8bit`, `ctx=262144`, `15.243 / 15.481 GiB` VRAM):** `770.3 pp / 90.1 tg tok/s` end-to-end streaming TTFT/decode (cold `110/128` + PCIe slab; exact-FP32 S8 tiled active), `0.50 GiB` idle after stop. See [`docs/SPECULATIVE_ROADMAP_V24.md`](./docs/SPECULATIVE_ROADMAP_V24.md) for the ranked v2.4+ speculative & RADV roadmap.

---

## What's New in BLACKADDER v2.3 (Native Vulkan 1.2 Nemotron-H Mamba-2 + ReLU² MoE + 1M Context at `148.84 tok/s`)

Everything compiles into **one 5.0 MB native C++17 + Vulkan 1.2 binary** (`45 / 45` `spirv-val` Vulkan 1.2 shaders, **`16 / 16` ASan+UBSan unit test suites**, **`0` warnings**, **`MaxVGPR=64` Mamba-2 / `128` overall**, **`0` spilled VGPRs / `0 B` scratch**, **`0` VUID errors**, **`0.0000 GiB` VRAM leak** across all modalities):

1. **Native Vulkan 1.2 `nemotron_h_moe` Engine (`Nemotron-Labs-Cascade-3-30B-A3B-Heretic`, `shaders/mamba2_{step,batch}.comp`, `shaders/relu2_moe_ops.comp`, `shaders/mtp_moe_allgpu.comp`, `src/gguf_jit.hpp`, `src/engine/{forward_step,forward_batch,cpu_mlp_runners,cpu_simd_mlp_kernels}.inc`):**
   - **Dynamic 52-Layer Hybrid Architecture (`23` Mamba-2 SSM + `23` Non-Gated `ReLU²` MoE + `6` Pure NoPE GQA Attention):** Register-resident Wave32 Mamba-2 SSM scan (`64 × 64 × 128`, `MaxVGPR=64`, `MaxLDS=1024 B`, `0` spills, `17,049,773` GPU checks in `test_mamba2_nemotron`), pure NoPE attention (`rot_dim=0`, `32Q / 2KV × 128D`), non-gated 2-matrix `ReLU²` MoE (`MI 1856 -> 1920` zero-padded, sigmoid+bias top-6 router with unbiased `2.5` norm scaling), and exact FP32-activation AVX-512/AVX2 S4 cold kernels.
   - **Layer-Packed `128/128` All-GPU Zero-Stall MoE + Zero-Copy PCIe Cold Slab:** `4000 MiB` slab packing fits 6 full `128/128` MoE layers/slab (**`21/23` full GPU** in `S8-BB`, **`22/23` full GPU** in `OROCHI_S8_MODE=off`), eliminating per-layer CPU router stalls via 4-wave autonomous GPU dispatch (`mtp_moe_allgpu.comp` `act_mode=5`), while wrapping the cold tail in a `0.00 GiB`-VRAM host-pinned PCIe SSBO for `B_cap=256` GPU prefill.
   - **RX 6800 XT Head-to-Head vs Upstream `llama.cpp-b13146-vulkan` (`16.74 GiB` `IQ4_NL`):** **`148.84 tok/s` `tg128`** (`OROCHI_S8_MODE=off`, **`+37.2%` faster than hand-tuned peak `llama.cpp` `108.49 tok/s`!**), **`108.95 tok/s` `tg128`** (`S8-BB` CPU tail) / **`105.25 tok/s`** (`S8-BB` default PCIe) & **`972.7–1,057.7 tok/s` `pp2048`**, `15.33 GiB` VRAM, **`0.0000 GiB` leak**.
   - **Live 16 GiB Long-Context Scaling (`64K -> 1M`):** Because only 6 of 52 layers allocate KV cache, 4-bit S4 KV fits **100% in VRAM up to 1,048,576 tokens** (`64K` needle **`65,280` tok EXACT** in `0.11 GiB` KV · `256K` needle **`261,888` tok EXACT** in `0.42 GiB` KV · `512K` live **`93.65 tok/s`** in `0.84 GiB` KV · **`1M` (`1,048,576`) live `78.14 tok/s`** in `1.69 GiB` KV + `46 MiB` Mamba-2 state, `15.32 GiB` VRAM, `0.0000 GiB` leak).
2. **Exact Tekken BPE (`18/18` Parity), Cascade-3 Jinja Template, XML Tool Calling & Non-Rewindable Mamba-2 Prefix Cache (`src/bpe_tokenizer.hpp`, `src/server/chat_format.hpp`, `src/engine/kv_vault.hpp`, `tests/test_nemotron_chat.cpp`):**
   - Exact `LLAMA_VOCAB_PRE_TYPE_TEKKEN` pre-tokenizer (`18/18` + `P1..P4` **100% bit-exact** vs `llama.cpp-b13146`, `64 KB` in `45.3 ms`), exact `chat_template.jinja` parity with `enable_thinking` & `reasoning_effort`, non-streaming & streaming SSE parallel `<tool_call><function=...>` parsing (`sha256_file` + `lookup_cve` live verified), and Mamba-2-safe exact full-prefix cache reuse (`537/633` cached multi-turn `role:"tool"` tokens reused at `0s` re-prefill, never corrupting recurrent Mamba-2 state).
3. **All v2.2 Pillars Retained (`0` Regressions on RX 6800 XT):** Agent-Ready OpenAI `tools`/`tool_calls` + GPT-4o BPE (`14/14` exact, Muse `15/16` bakeoff, OMP `3.0×` SWA-LCP caching), `Qwen4-35B-A3B` (`95.27 tok/s` `IQ3_XXS` MTP, `256K QSA` `103K` dual-needle exact), `Muse-Glimmer-1.5-30B` (`29.73 tok/s`, `512K` exact VRAM KV / `1M` KV-Vault), Phoenix Bouncer drop-in (`199 ms` `SIGTERM`), `FLUX.3-Image-Klein` + Flux2/MOSS VAE (`2.35 s` @ 512² / `44.22 s` @ 1024²), Universal C++17 LoRA/DoRA/LoHa/LoKr + `--loras-dir` HTTP API & Web UI Stack Picker, `Qwen-Image-2.1` + 64-ch RGBA VAE (`16.90 s` / `97.53 s`), `Z-Image-Turbo` (`6.80 s` / `36.03 s`), `ACE-Step v1.5 Turbo` Music (`749.2 ms` = `20.1×` RT), and `27L` ViT Vision (`1.03 s` HD OCR).

<div align="center">
  <img src="./assets/blackadder_v2_2_flux3_1024.jpg" alt="1024x1024 Native Vulkan 1.2 Image Generated by BLACKADDER v2.2 (FLUX.3-Image-Klein SD-Q4_K_M + Qwen3-VL-4B + Flux2 VAE on RX 6800 XT, 3.42 GiB VRAM, 44.22s DiT, MaxVGPR=128)" width="32%" />
  &nbsp;
  <img src="./assets/blackadder_v2_1_qwen21_1024.jpg" alt="1024x1024 Native Vulkan 1.2 Image Generated by BLACKADDER (Qwen-Image-2.1 Q4_K_M + Qwen3-VL-8B-Heretic + 64-ch RGBA VAE on RX 6800 XT, 5.33 GiB VRAM, 1.18s VAE)" width="32%" />
  &nbsp;
  <img src="./assets/blackadder_v2_0_zimage_1024.jpg" alt="1024x1024 Native Vulkan 1.2 Image Generated by BLACKADDER (Z-Image-Turbo Q4_K + Flux 2D VAE on RX 6800 XT, 36.03s, 3.88 GiB VRAM)" width="32%" />
  <br />
  <sub><em>All three <code>1024&times;1024</code> renders generated natively on AMD RX 6800 XT via <code>./build/blackadder imagine</code> (0% CUDA · 0% ROCm · 0% Python · 0 spills · 0 VUID). Left: <strong><code>FLUX.3-Image-Klein SD-Q4_K_M</code> + Flux2 VAE</strong> (<code>44.22 s</code> DiT, <code>2.61 s</code> VAE, <code>3.42 GiB</code> VRAM, <code>MaxVGPR=128</code>). Center: <strong><code>Qwen-Image-2.1 Q4_K_M</code> + 64-ch RGBA VAE</strong> (<code>97.53 s</code>, <code>1.18 s</code> VAE, <code>5.33 GiB</code>). Right: <strong><code>Z-Image-Turbo Q4_K</code> + Flux VAE</strong> (<code>36.03 s</code>, <code>2.60 s</code> VAE, <code>3.88 GiB</code>).</em></sub>
</div>

---

## Live-Verified v2.3 Omnimodal AMD Silicon Scoreboard (Mesa RADV 26.2.4)

*Primary dGPU: AMD Radeon RX 6800 XT (`RADV NAVI21`, `15.83 / 15.98 GiB` avail VRAM, `ReBAR=ON`, `502.8 GB/s` probe) + Ryzen 5 7600X (`AVX-512 VNNI`, `-march=native`). Local iGPU: AMD Radeon 780M (`RADV PHOENIX`, `Reserve=2.00 GiB`, `Direct-upload=ON`). Verified with `RADV_DEBUG=shaderstats` (**`MaxVGPR=64` Mamba-2 / `128` overall on all v2.3 pipelines, `0` spills, `0 B` scratch**) and `VK_LAYER_KHRONOS_validation` (**`0` VUID errors**).*

### `Nemotron-Labs-Cascade-3-30B-A3B` (`nemotron_h_moe`, `IQ4_NL` `16.74 GiB`) — RX 6800 XT Head-to-Head & 1M Context

| Engine / Config (`RX 6800 XT` `16 GiB`) | Active VRAM | GPU Residency / KV | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | Verification |
|---|---:|---|---:|---:|---:|---|
| Upstream `llama.cpp-b13146-vulkan` `-ngl 99` *(ReBAR spill)* | `15.93 GiB` | all GPU *(GTT spill)* | `701.7` | — | `80.51` | `0.0000 GiB` leak |
| Upstream `llama.cpp-b13146-vulkan` `llama-fit-params` | `14.87 GiB` | 19.5/23L GPU | `1,087.7` | `1,090.3` | `95.52` | `0.0000 GiB` leak |
| Upstream `llama.cpp-b13146-vulkan` hand-tuned PEAK *(`-ot blk.(49\|51)=CPU`)* | `15.88 GiB` | 21/23L GPU, 2L CPU | `1,399.7` | `1,395.1` | `108.49` | `2K PPL 6.4884` · `0.0000 GiB` leak |
| **BLACKADDER v2.3 `S8-BB` + PCIe Zero-Copy (default)** | **`15.33 GiB`** | `21` full + `1` partial(`29`) + `1` PCIe | `867.6` | **`972.7`** | **`105.25`** (`9.50 ms`) | `0` VUID · `0` spills · `P4` 32/32 exact |
| **BLACKADDER v2.3 `S8-BB` + `OROCHI_NO_PCIE_MOE=1`** | **`15.33 GiB`** | `21` full + `1` partial(`29`) + `1` CPU | — | `627.6` | **`108.95`** (`9.18 ms`) | Beats peak `llama.cpp` `tg` · bit-exact |
| **BLACKADDER v2.3 `OROCHI_S8_MODE=off` (All-S4 + PCIe)** | **`15.33 GiB`** | `22` full + `1` partial(`54`) + `0` tail | — | **`1,057.7`** | **`148.84`** (**`+37.2%` vs PEAK `llama.cpp`!**) | `0` VUID · `0` spills · `0.0000 GiB` leak |
| **BLACKADDER v2.3 `64K` / `256K` Live Needle (`S8-BB`)** | **`15.37 / 15.31 GiB`** | `0.11` / `0.42 GiB` 4-bit S4 KV (VRAM) | `687.3` *(65K eff)* | `346.4` *(262K eff)* | **100% EXACT** (`749281` / `381645`) | 50% depth · `0.0000 GiB` leak |
| **BLACKADDER v2.3 `512K` / `1M` (`1,048,576`) Live Context** | **`15.36 / 15.32 GiB`** | `0.84` / `1.69 GiB` 4-bit S4 KV + `46 MiB` Mamba-2 | — | — | **`93.65`** *(512K)* / **`78.14 tok/s`** *(**1M**)* | `17 × 23 = 391` exact · `0.0000 GiB` leak |

### Omnimodal Generative & Vision Head-to-Head (`RX 6800 XT`, Unified `v2.3` Binary)

| Modality & Workload | BLACKADDER v2.2 (`Vulkan 1.2`) | Reference Vulkan Engine | Peak VRAM | Validation & Fidelity |
|---|---|---|---:|---|
| **`FLUX.3-Image-Klein` T2I `512×512`** *(`SD-Q4_K_M` + Qwen3-VL-4B + Flux2 VAE, 4st)* | **DiT `2.35 s` (`587.3 ms/st`) · VAE `510.4 ms` · Total `9.38 s`** | — | **`2.86 GiB`** | `26/26` `MaxVGPR=128` (`16 KiB` LDS) · `0` spills · `0` VUID · `0.0000 GiB` leak |
| **`FLUX.3-Image-Klein` T2I `1024×1024`** *(`SD-Q4_K_M` + Qwen3-VL-4B + Flux2 VAE, 16st)* | **DiT `44.22 s` (`2.76 s/st`) · VAE `2.61 s` · Total `53.01 s`** | — | **`3.42 GiB`** | `MaxVGPR=128` (4 WGs/CU) · `0` spills · `0` VUID · razor-sharp 35mm PNG |
| **`FLUX.3-Image-Klein` `--ref` I2I + Multi-LoRA / HTTP** *(`512×512`)* | **CLI 2×LoRA (`258/258 × 2`, 8st): DiT `8.54 s`** · **HTTP `data:image/png` I2I+LoRA: `17.73 s`** · **Base `Q8_0` (`CFG=4.0`, 6st): `6.55 s`** | — | **`3.07 / 5.59 GiB`** | `28/28` `MaxVGPR=128` · `0` spills · `0` VUID · `0.0000 GiB` leak |
| **Universal LoRA Audio & Image DoRA** *(`ACE-Step` PEFT DoRA & `Qwen-Image-2.1` DoRA)* | **`ACE-Step` (`264/264`): DiT+VAE `524.6 ms` (`19.1×` RT)** · **`Qwen21` (`154/154`): DiT `16.53 s`, VAE `258.2 ms`** | — | **`1.59 / 4.71 GiB`** | `0%` runtime overhead · `0` VUID · `0.0000 GiB` leak |
| **`Qwen-Image-2.1` T2I `512×512`** *(`Q4_K_M` + Heretic 8B + 64-ch VAE, 12st, cfg 4)* | **TE `99.3 ms` · DiT `16.54 s` · VAE `255.9 ms` · Compute `16.90 s`** (**`1.45×` faster**) | `sd-cli`: TE `1.78 s` · DiT `21.69 s` · VAE `0.97 s` · **`24.45 s`** | **`4.72 GiB`** *(`-49%` vs `9.34 GB`)* | `27/27` `0` spills · `0` VUID · `0.0000 GiB` leak · razor-sharp PNG |
| **`Qwen-Image-2.1` T2I `1024×1024`** *(`Q4_K_M` + Heretic 8B + 64-ch VAE, 12st, cfg 4)* | **TE `99.6 ms` · DiT `96.25 s` · VAE `1.176 s` (`4.8×`!) · Compute `97.53 s`** (**`+9.12 s` faster**) | `sd-cli`: TE `1.36 s` · DiT `99.64 s` · VAE `5.64 s` *(9-tile OOM)* · **`106.65 s`** | **`5.33 GiB`** *(`-43%`, ZERO OOM!)* | `27/27` `0` spills · `0` VUID · `0.0000 GiB` leak · single-pass VAE |
| **`Qwen-Image-2.1` DoRA LoRA / `--ref` I2I** *(`512×512`)* | **DoRA `154/154` fused: `16.91 s` (`0%` overhead)** · **I2I (`str 0.65`): `11.59 s` (`VAE enc+dec 319.7 ms`)** | — | **`4.72–4.73 GiB`** | `0` VUID · `0.0000 GiB` leak · exact pose preserved on I2I |
| **`Z-Image-Turbo` `512×512`** *(`Q4_K`, 8 steps, `seed=42`)* | **TE `25.7 ms` · DiT `6.27 s` · VAE `504.8 ms` · Compute `6.80 s`** (**`1.36×` faster**) | `sd-cli`: TE `1.19 s` · DiT `7.53 s` · VAE `0.55 s` · **`9.27 s`** | **`3.47 GiB`** *(`-44%` vs `6.22 GiB`)* | `26/26` `0` spills · `0` VUID · `0.0000 GiB` leak · razor-sharp PNG |
| **`Z-Image-Turbo` `1024×1024`** *(`Q4_K`, 8 steps, `seed=42`)* | **TE `25.6 ms` · DiT `33.40 s` · VAE `2.60 s` · Compute `36.03 s`** (**`+11.5%` faster**) | `sd-cli`: TE `0.87 s` · DiT `27.46 s` · VAE `11.84 s` *(OOM)* · **`40.18 s`** | **`3.88 GiB`** *(ZERO OOM!)* | `26/26` `0` spills · `0` VUID · `0.0000 GiB` leak · VAE **`4.55×`** faster |
| **Music Gen `15.04 s` 48 kHz Stereo** *(`ACE-Step v1.5 Turbo Q8_0`, 8 steps)* | **DiT `350.1 ms` · VAE `399.2 ms` · Compute `749.2 ms` (`20.1×` RT!)** (**`+12%` faster**) | `ace-synth`: DiT `334.2 ms` · VAE `508.4 ms` · **`852.1 ms` (`17.6×` RT)** | **`1.60 GiB`** | `15/15` `0` spills (`MaxVGPR=112`) · `0` VUID · **`r = 0.9884`** parity |
| **HD Vision + 35B MoE** *(`Qwen4-35B-A3B` + `mmproj-BF16`, `1344×756` = `1,008` tok)* | **ViT `1,025.2 ms`** *(3.0× FA2)* · **Prefill `266.1 tok/s`** · **Decode `57.65 tok/s`** | `llama-mtmd-cli`: ViT `612 ms` | **`14.78 GiB`** *(`+597.8 MiB` ViT)* | `30/30` `0` spills (`MaxVGPR=128`) · `0` VUID · **exact HD OCR** |

### LLM Inference Scoreboard (`RX 6800 XT` & `Radeon 780M` vs `llama.cpp` Vulkan)

| Model & Mode (`RX 6800 XT` unless noted) | Active VRAM | Prefill (`pp`) | `llama.cpp` `pp` | Decode (`tg`, plain / MTP) | `--spec` / Selective `tg` | `llama.cpp` `tg` |
|---|---:|---:|---:|---:|---:|---:|
| **`Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL`** *(`nemotron_h_moe`, `S8-BB` / `S4-BB`)* | `15.33 GiB` | **`972.7–1,057.7 tok/s`** *(pp2048)* | `1,395.1 tok/s` | **`105.25–108.95`** *(`S8-BB`)* · **`148.84`** *(`S4-BB`, **+37.2%**)* | **`93.65`** *(512K)* · **`78.14`** *(**1M ctx**, `1.69 GiB` KV)* | `108.49 tok/s` |
| **`Qwen4-35B-A3B-UD-IQ4_XS`** *(`ctx=2048`, native `blk.40` MTP)* | `14.78–14.83 GiB` | **`286.7 tok/s`** *(810t)* · **`321.1`** *(2110t)* | — | **Code `74.50–82.50`** *(**+56% to +73%**)* · **Prose `63.73`** · **Temp 0.7 `63.76`** | **`82.67` code / `65.36` prose** *(`selective`+MTP, **+73.1%**)* · **`87.17`** *(`--spec`)* | `47.76 tok/s` |
| **`Qwen4-35B-A3B-UD-IQ4_XS`** *(`256K QSA + MTP`, **`103,413t` dual-needle exact**)* | `14.83 GiB` | **`250.7 tok/s`** | — | **`38.3 tok/s`** *(`171/256` hot/L + `256/256` MTP, `65,536` pools)* | `VmRSS = 7.43 GiB` · `0` spills · `0` VUID | — |
| **`Qwen4-35B-A3B-UD-IQ4_XS`** *(`64K QSA + MTP`, `6,870t` needle exact)* | `14.81 GiB` | **`328.2 tok/s`** | — | **`74.44 tok/s`** *(`192/256` hot/L, `0%` reg)* · `ORCHID-FALCON-9472-AMBER` | `VmRSS = 6.19 GiB` · `0` VUID | — |
| **`Qwen4-35B-A3B-SC117-GSQ-RCO-IQ3_XXS`** *(6 IQ dequants + MTP)* | `14.76 GiB` | **`268.2 tok/s`** *(810t)* | — | **Code `77.32`** · **Prose `61.80`** · `PPL 9.5658` | **`83.26 tok/s`** *(`selective`+MTP, **+24.6%**)* | `66.80 tok/s` |
| **`Muse-Glimmer-1.5-30B-OBLITERATED-Q8`** *(52/52 L, `ctx=65536`)* | `12.80–13.01 GiB` | **`441.2 tok/s`** | `440.79 tok/s` | **`29.56–29.68 tok/s`** *(prof `29.94–29.98`)* | **`61.47 tok/s`** *(2.09×)* | `29.47 tok/s` |
| **`Muse-Glimmer-1.5-30B-OBLITERATED-Q8`** *(`512K` exact VRAM KV)* | `14.61 GiB` | **`426.1 tok/s`** | — | **`29.59 tok/s`** *(prof `29.95`)* | — | `29.47 tok/s` *(64K)* |
| **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** *(`1M` KV-Vault, needle **exact**)* | `12.80 GiB` | **`353.5 tok/s`** *(6,826t)* | — | **`25.57 tok/s`** | — | — |
| **`Qwen3.8-27B-IQ4_XS`** *(49 DeltaNet + 16 Attn, 100% GPU S4)* | `13.70 GiB` | **`372.7 tok/s`** | `436.67 tok/s` | **`29.3–31.60 tok/s`** *(**+12.1%**)* | **`54.97 tok/s`** *(1373/1373 exact)* | `28.20 tok/s` |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(36/36 L, RX 6800 XT)* | `4.48 GiB` | **`2,098.2 tok/s`** | `2,080.98 tok/s` | **`167.20 tok/s`** *(**+16.4%**)* | **`236.29 tok/s`** *(1.65×)* | `143.63 tok/s` |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(**Radeon 780M iGPU**, `--lora`)* | `2.11–2.46 GiB` | Direct-upload `ON` | — | **`35.27 tok/s`** *(`ctx=4096`)* · `34.81` *(base)* | **`34.52 tok/s`** *(live PEFT `--lora`, **0.00% overhead**)* | — |
| **`Gemma-4 12B`** *(`humanizer-12b-Q4_K_M`, GeGLU)* | `6.12 GiB` | **`778.7 tok/s`** | — | **`61.92 tok/s`** *(**+17.8%**)* | — | `52.52 tok/s` |

<div align="center">
  <img src="./assets/blackadder_ui_desktop.png" alt="BLACKADDER Tactical Web Chat UI (Desktop)" width="78%" />
  &nbsp;
  <img src="./assets/blackadder_ui_mobile.png" alt="BLACKADDER Tactical Web Chat UI (Mobile)" width="19%" />
</div>

---

## Build & Run in 30 Seconds (Linux / Mesa RADV)

**Prerequisites:** `g++` (C++17), `glslangValidator`, Vulkan headers (`vulkan-headers` / `libvulkan-dev`), `python3` (build-time `.spv` embedding only; runtime binary is 0% Python).

```bash
git clone https://github.com/darkfibr/blackadder.git
cd blackadder

# Host-tuned build (unlocks AVX-512 VNNI on Zen 4 / Ryzen 7000+ for MoE cold experts, LM rerank & KV-Vault)
make ARCH_FLAGS=-march=native -j$(nproc)
ln -sf orochi build/blackadder

# Inspect GPU VRAM budget, ReBAR, Wave32 control, FP16, DP4A (idp), and live GDDR6/unified-RAM bandwidth
./build/blackadder probe
```

### Run All 4 Modalities From One Single 5.0 MB Binary

```bash
# 0. Native Looped Dory2-24B-A5.3B (K=1..4 dynamic depth + optional Lossless S8 --kv-vault)
OROCHI_DORY_QUANT=s8_s4_sh4 OROCHI_DORY_LOOPS=2 OROCHI_DORY_KV_MODE=last_loop \
  ./build/blackadder run /path/to/dory2-24b-a5b-bf16.gguf \
  --host 0.0.0.0 --port 8099 --ctx 262144 --think-budget 2048
# With Lossless S8 KV-Vault (frees >3.1 GiB VRAM @ 256K or unlocks 512K–1M ctx on 16 GB GPUs):
OROCHI_DORY_QUANT=s8_s4_sh4 OROCHI_DORY_LOOPS=2 OROCHI_DORY_KV_MODE=last_loop \
  ./build/blackadder run /path/to/dory2-24b-a5b-bf16.gguf \
  --host 0.0.0.0 --port 8099 --ctx 524288 --kv-vault --kv-vram-window 4096

# 0a. Native Nemotron-Cascade-3-30B-A3B (Mamba-2 + ReLU^2 MoE + NoPE up to 1M ctx on 16 GiB VRAM!)
./build/blackadder run /path/to/Nemotron-Labs-Cascade-3-30B-A3B-Heretic-IQ4_NL.gguf \
  --gpu 1 --ctx 262144 --temp 0.0 --max-tokens 256 --prompt "Compute 17 * 23."
# Optional maximum-speed All-S4 mode (148.84 tok/s on RX 6800 XT):
OROCHI_S8_MODE=off ./build/blackadder run /path/to/Nemotron-Labs-Cascade-3-30B-A3B-Heretic-IQ4_NL.gguf --gpu 1 --ctx 65536 --prompt "..."

# 0b. Native FLUX.3-Image-Klein + Flux2 VAE (auto-detected; supports --lora & --ref I2I)
./build/blackadder imagine \
  --dit /path/to/flux3_image_klein_sd-Q4_K_M.gguf \
  --vae /path/to/flux2-vae.safetensors \
  --te  /path/to/Qwen3VL-4B-Q8_0.gguf \
  --prompt "A sleek matte-black sports car parked on a rain-slicked Tokyo street at night, neon reflections, 35mm film photography" \
  --width 1024 --height 1024 --steps 16 --seed 42 --gpu 1 -o flux3.png

# 1. Native Qwen-Image-2.1 + Qwen3-VL-8B-Heretic (auto-detected; supports ComfyUI DoRA --lora, --ref I2I, --rgba)
./build/blackadder imagine \
  --dit /path/to/qwen-image-2.1-Q4_K_M.gguf \
  --vae /path/to/qwen_image_2.1_vae_bf16.safetensors \
  --te  /path/to/qwen3vl_8b_heretic-Q4_K_M.gguf \
  --lora /path/to/qwen-image-2.1-fix-1.0-comfy.safetensors \
  --prompt "A photorealistic cybernetic black viper coiled around an AMD graphics card on a dark workbench, neon emerald accents" \
  --width 1024 --height 1024 --steps 12 --cfg 4.0 --seed 42 --gpu 1 -o out.png

# 1b. Image-to-Image / Re-styling (--ref + --strength)
./build/blackadder imagine \
  --dit /path/to/qwen-image-2.1-Q4_K_M.gguf --vae /path/to/qwen_image_2.1_vae_bf16.safetensors \
  --te /path/to/qwen3vl_8b_heretic-Q4_K_M.gguf --ref out.png --strength 0.65 \
  --prompt "metallic crimson and gold scales, molten amber LEDs" --width 512 --height 512 --steps 12 --cfg 4.0 --gpu 1 -o edit.png

# 2. Native Z-Image-Turbo 1024x1024 Image Generation (auto-detected)
./build/blackadder imagine \
  --dit /path/to/z_image_turbo-Q4_K.gguf --vae /path/to/ae.safetensors --te /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --prompt "..." --width 1024 --height 1024 --steps 8 --seed 42 --gpu 1 -o zimage.png

# 3. Native 48 kHz Stereo Music Generation (ACE-Step v1.5 Turbo DiT + Vulkan Oobleck 1D VAE -> WAV, 20.1x realtime!)
./build/blackadder compose \
  --dit /path/to/acestep-v15-turbo-Q8_0.gguf --vae /path/to/vae-BF16.gguf --te /path/to/Qwen3-Embedding-0.6B-Q8_0.gguf \
  --caption "dark cinematic synthwave, pulsing analog bassline, crisp arpeggios, 118 bpm" \
  --duration 15 --steps 8 --seed 42 --gpu 1 -o out.wav

# 4. Native Vision + Qwen4-35B-A3B (CLI HD OCR / multimodal reasoning)
./build/blackadder run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf --image /path/to/image.jpg \
  --gpu 1 --ctx 8192 --temp 0.0 --max-tokens 256 --prompt "Read all text in this image."

# 5. Drop-In Omnimodal Server (Web UI + LoRA Stack Picker + Vision image_url + /v1/images/generations + OpenAI + Ollama + llama-server)
./build/blackadder run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf \
  --dit /path/to/flux3_image_klein_sd-Q4_K_M.gguf --vae /path/to/flux2-vae.safetensors --te /path/to/Qwen3VL-4B-Q8_0.gguf \
  --host 0.0.0.0 --port 8099 --gpu 1 --ctx 65536 --models-dir /path/to/models --loras-dir /path/to/loras
```

- **Web Chat UI (with Vision drag-and-drop/paste, Hot Switcher, LoRA Stack Picker & Image Studio):** `http://127.0.0.1:8099/`
- **OpenAI Clients (`Open WebUI`, `Cline`, `Roo Code`, `Continue`, `Aider`, `Cursor`, `OMP`):** `http://127.0.0.1:8099/v1` (`/v1/chat/completions` incl. `tools`/`tool_calls` & `image_url`, `/v1/images/generations` incl. `FLUX.3` / `Qwen-Image-2.1` / `Z-Image`, per-request `loras` & base64 `data:image/*` `ref`, `/v1/loras`, `/v1/models`, `/v1/models/load`, `/v1/completions`)
- **Ollama Clients:** `http://127.0.0.1:8099` (`/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/version`)
- **`llama-server` / Bouncer Health & Introspection:** `/health` (`status:"ok"`, `vision:true|false`, `spec_mode:"mtp"|"ngram"|"off"`), `/props` (`vision`, `loras`, `build_info`), `/slots`

---

## Documentation & Roadmaps

- **[`docs/RELEASE_NOTES_v2.8.0.md`](./docs/RELEASE_NOTES_v2.8.0.md)** — BLACKADDER v2.8.0 release notes, RX 6800 XT shootout tables (`Dory2-24B-A5.3B` `K=1..4`, 25.7K All-GPU MoE prefill, 256K lossless S8 `--kv-vault`), usage guide, and A/B toggles.
- **[`docs/BLACKADDER_V28_DECODE_AUDIT.md`](./docs/BLACKADDER_V28_DECODE_AUDIT.md)** — Bare-metal RDNA2 / ACO ISA roofline, barrier-topology, and zero-drift RADV A/B decode audit.
- **[`docs/DORY2_KV_VAULT_BLUEPRINT.md`](./docs/DORY2_KV_VAULT_BLUEPRINT.md)** — Lossless S8 (`Q8_K32`) KV-Vault × Looped Dory2 engineering design & profiling notes.
- **[`BLACKADDER.md`](./BLACKADDER.md)** — Full omnimodal technical dossier (`Nemotron-Labs-Cascade-3-30B-A3B` Mamba-2 + ReLU² MoE `148.84 tok/s` & `64K`/`256K` exact needle + `1M` live ctx, Tekken `18/18` BPE & XML `tool_calls`, `FLUX.3-Image-Klein`, Agent-Ready OpenAI `tools`, `256K QSA`, Bouncer drop-in, `Qwen-Image-2.1`, `Z-Image-Turbo`, `ACE-Step` `20.1×` RT, Vision FA2, `blk.40` MTP, and teardown proof).
- **[`docs/BOUNCER_DROPIN.md`](./docs/BOUNCER_DROPIN.md)** — Verified Phoenix Bouncer / `llama-server` drop-in contract, zero-edit launch recipe, and 64K/128K/256K RX 6800 XT VRAM budget tables.
- **[`QWEN4_ROADMAP.md`](./QWEN4_ROADMAP.md)** — `Qwen4-35B-A3B` (`qwen4exp`) architecture & completed **M1–M4 + v2.0 Vision** receipts.
- **[`SECURITY.md`](./SECURITY.md)** · **[`LICENSE`](./LICENSE)** (`GNU AGPL-3.0`) · **[`COMMERCIAL_LICENSE.md`](./COMMERCIAL_LICENSE.md)** (upstream OROCHI licensing).
