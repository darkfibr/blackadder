// main.cpp — OROCHI Native Single-Binary CLI Entrypoint
// Modular layout:
//   src/vk_dense_engine.hpp + src/engine/*   - Pure Vulkan 1.2 + Dual-Brain inference engine
//   src/server/chat_format.hpp               - Chat template formatting & JSON message parser
//   src/server/http_server.hpp               - OpenAI SSE server, prefix cache, Web UI
//   src/safetensors_jit.hpp                  - Zero-copy JIT safetensors loader
//   src/bpe_tokenizer.hpp                    - Native C++ BPE tokenizer
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <sys/stat.h>
#endif

#include "server/http_server.hpp"
#include "dit_audio_engine.hpp" // [v2.0-audio]
#include "dit_flux3_engine.hpp" // [v2.2-flux3]

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using namespace orochi;

static bool dir_exists(const std::string& p) {
#ifdef _WIN32
    DWORD a = GetFileAttributesA(p.c_str());
    return (a != INVALID_FILE_ATTRIBUTES) && ((a & FILE_ATTRIBUTE_DIRECTORY) != 0);
#else
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

static bool file_exists(const std::string& p) {
#ifdef _WIN32
    DWORD a = GetFileAttributesA(p.c_str());
    return (a != INVALID_FILE_ATTRIBUTES) && ((a & FILE_ATTRIBUTE_DIRECTORY) == 0);
#else
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
#endif
}

static std::string ensure_hf_meta(const std::string& spec, std::string& out_hf_repo) {
    if (dir_exists(spec)) { out_hf_repo.clear(); return spec; }
    out_hf_repo = spec;
    std::string slug = spec;
    for (char& c : slug) if (c == '/' || c == '\\') c = '_';
#ifdef _WIN32
    const char* home = std::getenv("USERPROFILE");
    if (!home || !*home) home = std::getenv("LOCALAPPDATA");
    std::string cache_dir = std::string(home && *home ? home : ".") + "/.cache/orochi/models/" + slug;
#else
    const char* home = std::getenv("HOME");
    std::string cache_dir = std::string(home ? home : "/tmp") + "/.cache/orochi/models/" + slug;
#endif
    std::error_code ec;
    std::filesystem::create_directories(cache_dir, ec);
    if (ec) {
        fprintf(stderr, "[OROCHI ERR] Cannot create cache dir %s: %s\n", cache_dir.c_str(), ec.message().c_str());
        std::exit(1);
    }

    auto dl = [&](const std::string& fn, bool required) -> bool {
        (void)required;
        std::string dst = cache_dir + "/" + fn;
        if (file_exists(dst)) return true;
        std::string url = "https://huggingface.co/" + spec + "/resolve/main/" + fn;
        printf("[OROCHI HF] Fetching metadata %s/%s ...\n", spec.c_str(), fn.c_str());
        fflush(stdout);
#ifdef _WIN32
        std::string part = dst + ".part";
        std::string cmd = "curl.exe -fsSL \"" + url + "\" -o \"" + part + "\" 2>NUL";
        if (std::system(cmd.c_str()) != 0) { std::remove(part.c_str()); return false; }
        return MoveFileExA(part.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
        std::string cmd = "curl -fsSL \"" + url + "\" -o \"" + dst + ".part\" && mv \"" + dst + ".part\" \"" + dst + "\" 2>/dev/null";
        return std::system(cmd.c_str()) == 0;
#endif
    };

    if (!dl("config.json", true) || !dl("tokenizer.json", true)) {
        fprintf(stderr, "[OROCHI ERR] Failed downloading config.json or tokenizer.json from huggingface.co/%s\n", spec.c_str());
        std::exit(1);
    }
    dl("generation_config.json", false);
    dl("tokenizer_config.json", false);
    dl("model.safetensors.index.json", false);
    dl("decision.json", false);
    dl("decision_template.jinja", false);
    return cache_dir;
}


int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#else
    if (std::getenv("OROCHI_PREFER_NVIDIA") && !std::getenv("VK_ICD_FILENAMES") &&
        file_exists("/etc/vulkan/icd.d/nvidia_icd.json")) {
        setenv("VK_ICD_FILENAMES", "/etc/vulkan/icd.d/nvidia_icd.json", 0);
    }
#endif

    int cli_gpu_idx = -1;
    bool has_explicit_gpu = false;
    int main_gpu_idx = -1;
    if (const char* eg = std::getenv("OROCHI_GPU")) { cli_gpu_idx = std::atoi(eg); has_explicit_gpu = true; }
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gpu" && i + 1 < argc) { cli_gpu_idx = std::atoi(argv[++i]); has_explicit_gpu = true; }
        else if (a.rfind("--gpu=", 0) == 0) { cli_gpu_idx = std::atoi(a.c_str() + 6); has_explicit_gpu = true; }
        else if (a == "--main-gpu" && i + 1 < argc) { main_gpu_idx = std::atoi(argv[++i]); }
        else if (a.rfind("--main-gpu=", 0) == 0) { main_gpu_idx = std::atoi(a.c_str() + 11); }
    }
    cli_gpu_idx = orochi::bouncer::resolve_vk_device_index(
        cli_gpu_idx, has_explicit_gpu, main_gpu_idx, std::getenv("GGML_VK_VISIBLE_DEVICES"));

    if (argc >= 2 && std::string(argv[1]) == "probe") {
        DenseVulkanEngine eng;
        eng.requested_gpu_idx = cli_gpu_idx;
        return eng.probe_gpu(true) ? 0 : 1;
    }

    // [v2.0-audio] Pure Vulkan 1.2 ACE-Step v1.5 Turbo Music/Audio DiT synthesis subcommand
    if (argc >= 2 && std::string(argv[1]) == "compose") {
        audio_dit::ComposeParams cp;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--dit" && i + 1 < argc) cp.dit_path = argv[++i];
            else if (a == "--vae" && i + 1 < argc) cp.vae_path = argv[++i];
            else if (a == "--te" && i + 1 < argc) cp.te_path = argv[++i];
            else if (a == "--caption" && i + 1 < argc) cp.caption = argv[++i];
            else if (a == "--lyrics" && i + 1 < argc) cp.lyrics = argv[++i];
            else if (a == "--keyscale" && i + 1 < argc) cp.keyscale = argv[++i];
            else if (a == "--timesignature" && i + 1 < argc) cp.timesignature = argv[++i];
            else if (a == "--language" && i + 1 < argc) cp.vocal_language = argv[++i];
            else if (a == "--bpm" && i + 1 < argc) cp.bpm = std::atoi(argv[++i]);
            else if (a == "--duration" && i + 1 < argc) cp.duration = std::strtof(argv[++i], nullptr);
            else if (a == "--shift" && i + 1 < argc) cp.shift = std::strtof(argv[++i], nullptr);
            else if (a == "--steps" && i + 1 < argc) cp.steps = std::max(1, std::atoi(argv[++i]));
            else if (a == "--seed" && i + 1 < argc) cp.seed = std::strtoll(argv[++i], nullptr, 10);
            else if (a == "--lora" && i + 1 < argc) cp.lora_specs.push_back(argv[++i]);
            else if (a == "--vae-chunk" && i + 1 < argc) { cp.vae_chunk = std::max(32, std::atoi(argv[++i])); cp.vae_chunk_explicit = true; }
            else if (a == "--vae-overlap" && i + 1 < argc) cp.vae_overlap = std::max(0, std::atoi(argv[++i]));
            else if ((a == "-o" || a == "--out") && i + 1 < argc) cp.out_wav = argv[++i];
            else if (a == "--gpu" && i + 1 < argc) cli_gpu_idx = std::atoi(argv[++i]);
        }
        if (cp.dit_path.empty() || cp.vae_path.empty() || cp.te_path.empty() || cp.caption.empty()) {
            fprintf(stderr, "Usage: %s compose --dit <acestep-v15-turbo-Q8_0.gguf> --vae <vae-BF16.gguf> --te <Qwen3-Embedding-0.6B-Q8_0.gguf> --caption \"...\" [--lyrics \"...\"] [--duration 15] [--steps 8] [--seed 42] [--shift 3.0] [--bpm N] [--lora <path[:scale]>] [--gpu <idx>] -o out.wav\n", argv[0]);
            return 1;
        }
        DenseVulkanEngine vk;
        vk.requested_gpu_idx = cli_gpu_idx;
        if (!vk.init_vulkan()) return 1;
        audio_dit::ComposeStats cst;
        bool ok = AudioDitEngine::compose(vk, cp, cst);
        AudioDitEngine::destroy_vk_engine_base(vk);
        return ok ? 0 : 1;
    }

    std::string subcmd = (argc >= 2) ? std::string(argv[1]) : "";
    bool is_decide_cmd = (subcmd == "decide");
    bool is_imagine_cmd = (subcmd == "imagine"); // [v2.0-image]
    bool has_subcmd = (subcmd == "run" || subcmd == "serve" || is_decide_cmd || is_imagine_cmd);
    if (is_imagine_cmd) { // [v2.0-image]
        ZImageRequest ireq;
        std::string out_path = "out.png";
        ireq.gpu_idx = cli_gpu_idx;
        ireq.threads = std::min(8, std::max(1, (int)std::thread::hardware_concurrency()));
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--dit" && i + 1 < argc) ireq.dit_path = argv[++i];
            else if (a == "--vae" && i + 1 < argc) ireq.vae_path = argv[++i];
            else if (a == "--te" && i + 1 < argc) ireq.te_path = argv[++i];
            else if (a == "--prompt" && i + 1 < argc) ireq.prompt = argv[++i];
            else if (a == "--width" && i + 1 < argc) ireq.width = std::atoi(argv[++i]);
            else if (a == "--height" && i + 1 < argc) ireq.height = std::atoi(argv[++i]);
            else if (a == "--steps" && i + 1 < argc) { ireq.steps = std::atoi(argv[++i]); ireq.steps_explicit = true; } // [v2.1-qwen-image]
            else if (a == "--seed" && i + 1 < argc) ireq.seed = (uint64_t)std::strtoull(argv[++i], nullptr, 10);
            else if (a == "--shift" && i + 1 < argc) { ireq.shift = std::strtof(argv[++i], nullptr); ireq.shift_explicit = true; } // [v2.1-qwen-image]
            else if (a == "--cfg" && i + 1 < argc) ireq.cfg = std::strtof(argv[++i], nullptr); // [v2.1-qwen-image]
            else if (a == "--neg-prompt" && i + 1 < argc) ireq.neg_prompt = argv[++i]; // [v2.1-qwen-image]
            else if (a == "--ref" && i + 1 < argc) ireq.ref_paths.push_back(argv[++i]); // [v2.1-qwen-image]
            else if (a == "--strength" && i + 1 < argc) { ireq.strength = std::strtof(argv[++i], nullptr); ireq.strength_explicit = true; } // [v2.1-qwen-image] [v2.2-flux3]
            else if (a == "--mmproj" && i + 1 < argc) ireq.mmproj_path = argv[++i]; // [v2.1-qwen-image]
            else if (a == "--rgba") ireq.rgba = true; // [v2.1-qwen-image]
            else if (a == "--no-prefix-cache") ireq.use_prefix_cache = false; // [v2.1-qwen-image]
            else if (a == "--lora" && i + 1 < argc) ireq.lora_specs.push_back(argv[++i]);
            else if ((a == "--threads" || a == "-t") && i + 1 < argc) ireq.threads = std::atoi(argv[++i]);
            else if (a == "--gpu" && i + 1 < argc) ireq.gpu_idx = std::atoi(argv[++i]);
            else if (a == "--no-cache") ireq.use_cache = false;
            else if ((a == "-o" || a == "--output") && i + 1 < argc) out_path = argv[++i];
        }
        if (ireq.prompt.empty()) ireq.prompt = "A photorealistic cybernetic black viper coiled around an AMD graphics card on a dark workbench, neon emerald accents, dramatic studio lighting";
        ZImageResult ires = run_z_image_pipeline(ireq);
        if (!ires.ok) {
            fprintf(stderr, "[IMAGINE ERR] %s\n", ires.error.c_str());
            return 1;
        }
        FILE* f = std::fopen(out_path.c_str(), "wb");
        if (!f || std::fwrite(ires.png_bytes.data(), 1, ires.png_bytes.size(), f) != ires.png_bytes.size()) {
            if (f) std::fclose(f);
            fprintf(stderr, "[IMAGINE ERR] Failed writing PNG: %s\n", out_path.c_str());
            return 1;
        }
        std::fclose(f);
        bool is_f3 = (ires.arch.rfind("flux3", 0) == 0);
        int eff_steps = ireq.steps_explicit ? ireq.steps
            : (ires.arch == "qwen-image-2.1" ? 20 : (ires.arch == "flux3-klein-sd" ? 16 : (ires.arch == "flux3-klein" ? 20 : 8)));
        float eff_shift = ireq.shift_explicit ? ireq.shift : (is_f3 ? FLUX3_DEFAULT_SHIFT : ireq.shift);
        printf("[IMAGINE:%s] %dx%d steps=%d cfg=%.2f seed=%llu shift=%.2f pfx_cache=%s | TE=%.1fms (%d/%d tok) | DiT=%.1fms (%.1f ms/step) | VAE=%.1fms | Total=%.2fs | PeakVRAM=%.2f GiB | Leak=%.4f GiB | PNG=%zu B -> %s\n",
               ires.arch.c_str(), ireq.width, ireq.height, eff_steps, ires.cfg_used,
               (unsigned long long)ireq.seed, eff_shift, ires.prefix_cache_used ? (is_f3 ? "COND" : "FP16") : "OFF",
               ires.te_ms, ires.n_txt, ires.n_uncond_txt, ires.dit_ms, ires.dit_ms / std::max(1, eff_steps),
               ires.vae_ms, ires.total_s, ires.peak_vram_gib, ires.leak_gib, ires.png_bytes.size(), out_path.c_str());
        return 0;
    }
    std::string spec;
    int parse_start = has_subcmd ? 2 : 1;
    if (has_subcmd && argc >= 3 && argv[2][0] != '-') {
        spec = argv[2];
        parse_start = 3;
    } else if (!is_decide_cmd) {
        for (int i = parse_start; i < argc; ++i) {
            std::string a = argv[i];
            if ((a == "-m" || a == "--model") && i + 1 < argc) { spec = argv[i + 1]; break; }
            if (a.rfind("--model=", 0) == 0) { spec = a.substr(8); break; }
            if (a.rfind("-m=", 0) == 0) { spec = a.substr(3); break; }
        }
    }
    if (spec.empty()) {
        printf("BLACKADDER v2.8.0 (Based on 1picassoai/orochi · Pure C++17 + Vulkan 1.2 · AGPL-3.0 · 0%% CUDA · 0%% ROCm · 0%% Python)\n");
        printf("Usage:\n");
        printf("  %s probe [--gpu <idx>]\n", argv[0]);
        printf("  %s run <model.gguf|hf-repo|local-dir> --prompt \"...\" [--max-tokens 256] [--temp 0.0] [--mmproj <mmproj.gguf> --image <img.jpg>] [--lora <path[:scale]>] [--gpu <idx>] [--mtp-draft N] [--no-mtp]\n", argv[0]); // [v2.0-vision]
        printf("  %s run <model.gguf|hf-repo|local-dir> --port 8080 [--host 0.0.0.0] [--alias name] [--api-key key] [--ctx 6144] [--kv-vault] [--kv-vram-window 8192] [--models-dir <dir>] [--loras-dir <dir>]\n", argv[0]);
        printf("  %s [--host 0.0.0.0] [--port 8080] -m <model.gguf> [--ctx-size 32768] [--alias name] [--jinja] [...]\n", argv[0]);
        printf("  %s decide <hf-repo-or-local-dir> --request '<json-or-@file>' [--repeat 1] [--gpu <idx>]\n", argv[0]);
        printf("  %s compose --dit <acestep.gguf> --vae <vae.gguf> --te <qwen3-emb.gguf> --caption \"...\" [--lyrics \"...\"] [--duration 15] [--steps 8] [--seed 42] [--lora <path[:scale]>] [--gpu <idx>] -o out.wav\n", argv[0]); // [v2.0-audio]
        printf("  %s imagine --dit <z_image|qwen21|flux3.gguf> --vae <ae|qwen21|flux2_vae.safetensors> --te <qwen3.gguf> --prompt \"...\" [--neg-prompt \"...\"] [--cfg F] [--ref img.png] [--strength 0.75] [--rgba] [--no-prefix-cache] [--width 1024] [--height 1024] [--steps N] [--seed 42] [--shift F] [--lora <p[:s]>] [--gpu <idx>] -o out.png\n", argv[0]); // [v2.0-image] [v2.1-qwen-image] [v2.2-flux3]
        return 0;
    }

    std::string prompt, dec_req, models_dir, loras_dir, host = "0.0.0.0", alias, api_key;
    if (const char* ek = std::getenv("OROCHI_API_KEY")) api_key = ek;
    if (const char* el = std::getenv("OROCHI_LORAS_DIR")) loras_dir = el;
    int port = 0, ctx = 0, max_tok = 32768, dec_repeat = 1;
    int threads = std::min(8, std::max(1, (int)std::thread::hardware_concurrency()));
    float temp = 0.0f;
    bool has_cli_temp = false;
    float top_p = 0.95f;
    bool has_cli_top_p = false;
    int top_k = 40;
    bool has_cli_top_k = false;
    float min_p = 0.05f;
    bool has_cli_min_p = false;
    float rep_pen = 1.0f;
    bool has_cli_rep_pen = false;
    float pres_pen = 0.0f;
    bool has_cli_pres_pen = false;
    bool use_cache = true;
    bool default_think = false;
    bool has_cli_reasoning = false;
    bool has_cli_think_budget = (std::getenv("OROCHI_THINK_BUDGET") != nullptr); // [v2.7-dory2-deploy]
    int  default_think_budget = std::getenv("OROCHI_THINK_BUDGET") ? std::max(0, std::atoi(std::getenv("OROCHI_THINK_BUDGET"))) : 0; // [v2.6-dory2-steering]
    bool has_cli_think_loop_exit = false;
    bool default_think_loop_exit = false;
    bool dory_auto_loops = (std::getenv("OROCHI_DORY_AUTO_LOOPS") != nullptr && std::atoi(std::getenv("OROCHI_DORY_AUTO_LOOPS")) != 0);
    bool ngram_spec = (std::getenv("OROCHI_NGRAM_SPEC") != nullptr && std::atoi(std::getenv("OROCHI_NGRAM_SPEC")) != 0);
    std::vector<std::string> lora_specs; // [v1.2-platform] repeatable --lora path[:scale]
    std::string dit_path, vae_path, te_path; // [v2.0-image]
    std::string mmproj_path;                 // [v2.0-vision] --mmproj <path>
    std::vector<std::string> image_paths;    // [v2.0-vision] repeatable --image <path>
    // [v1.2-mtp] Native NextN/MTP speculative drafting controls (default draft_max=2 + p_min=0.35 on Qwen4 blk.40)
    int  mtp_draft = std::getenv("OROCHI_MTP_DRAFT") ? std::max(0, std::min(DenseVulkanEngine::MAX_MTP_DRAFT, std::atoi(std::getenv("OROCHI_MTP_DRAFT")))) : 2;
    bool no_mtp    = (std::getenv("OROCHI_NO_MTP") != nullptr && std::atoi(std::getenv("OROCHI_NO_MTP")) != 0) || (mtp_draft == 0);
    int compat_ignored = 0;
    orochi::bouncer::CompatCliOptions bouncer_opt; // [v2.2-bouncer]

    for (int i = parse_start; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](std::string& dst) -> bool { if (i + 1 < argc) { dst = argv[++i]; return true; } return false; };
        std::string tmpv;
        if ((a == "-m" || a == "--model") && i + 1 < argc) { spec = argv[++i]; }
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--request" && i + 1 < argc) dec_req = argv[++i];
        else if (a == "--repeat" && i + 1 < argc) dec_repeat = std::max(1, std::atoi(argv[++i]));
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--alias" && i + 1 < argc) alias = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
        else if ((a == "--ctx" || a == "--ctx-size" || a == "-c") && i + 1 < argc) ctx = std::atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) max_tok = std::atoi(argv[++i]);
        else if ((a == "--threads" || a == "-t") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) { temp = std::strtof(argv[++i], nullptr); has_cli_temp = true; }
        else if (a == "--gpu" && i + 1 < argc) cli_gpu_idx = std::atoi(argv[++i]);
        else if (a == "--models-dir" && i + 1 < argc) models_dir = argv[++i];
        else if (a == "--loras-dir" && i + 1 < argc) loras_dir = argv[++i]; // [v2.2-lora-api]
        else if (a.rfind("--loras-dir=", 0) == 0) loras_dir = a.substr(12); // [v2.2-lora-api]
        else if (a == "--lora" && i + 1 < argc) lora_specs.push_back(argv[++i]); // [v1.2-platform]
        else if (a == "--dit" && i + 1 < argc) dit_path = argv[++i]; // [v2.0-image]
        else if (a == "--vae" && i + 1 < argc) vae_path = argv[++i]; // [v2.0-image]
        else if (a == "--te" && i + 1 < argc) te_path = argv[++i];   // [v2.0-image]
        else if (a == "--mmproj" && i + 1 < argc) { mmproj_path = argv[++i]; bouncer_opt.no_mmproj = false; } // [v2.0-vision]
        else if (a == "--image" && i + 1 < argc) image_paths.push_back(argv[++i]); // [v2.0-vision]
        else if (a == "--spec") ngram_spec = true;
        else if (a == "--mtp-draft" && i + 1 < argc) { // [v1.2-mtp]
            mtp_draft = std::max(0, std::min(DenseVulkanEngine::MAX_MTP_DRAFT, std::atoi(argv[++i])));
            if (mtp_draft == 0) no_mtp = true;
        }
        else if (a == "--no-mtp") no_mtp = true; // [v1.2-mtp]
        else if (a == "--dory-loops" && need_val(tmpv)) { setenv("OROCHI_DORY_LOOPS", tmpv.c_str(), 1); } // [v2.4-dory2]
        else if (a == "--dory-kv-mode" && need_val(tmpv)) { setenv("OROCHI_DORY_KV_MODE", tmpv.c_str(), 1); } // [v2.4-dory2]
        else if (a == "--dory-quant" && need_val(tmpv)) { setenv("OROCHI_DORY_QUANT", tmpv.c_str(), 1); } // [v2.4-dory2]
        else if (a == "--dory-auto-loops") { dory_auto_loops = true; } // [v2.6-dory2-steering]
        else if (a == "--kv-vault") { bouncer_opt.has_kv_vault = true; bouncer_opt.kv_vault = true; } // [v2.8-kv-vault]
        else if (a == "--no-kv-vault") { bouncer_opt.has_kv_vault = true; bouncer_opt.kv_vault = false; } // [v2.8-kv-vault]
        else if ((a == "--kv-vram-window" || a == "--kv-hot-limit") && need_val(tmpv)) {
            bouncer_opt.kv_vram_window = std::max(1024, std::atoi(tmpv.c_str()));
        } // [v2.8-kv-vault]
        else if (a == "--think-budget" && need_val(tmpv)) { has_cli_think_budget = true; default_think_budget = std::max(0, std::atoi(tmpv.c_str())); } // [v2.6-dory2-steering]
        else if (a == "--think-loop-exit") { has_cli_think_loop_exit = true; default_think_loop_exit = true; } // [v2.6-dory2-steering]
        else if (a == "--no-think-loop-exit") { has_cli_think_loop_exit = true; default_think_loop_exit = false; } // [v2.6-dory2-steering]
        else if (a == "--no-cache") use_cache = false;
        else if (a == "--reasoning" && need_val(tmpv)) {
            has_cli_reasoning = true;
            default_think = (tmpv != "off" && tmpv != "none" && tmpv != "0");
        }
        // Full Phoenix Bouncer / llama-server drop-in compatibility parser (incl. --flag=val forms)
        else if (orochi::bouncer::parse_bouncer_cli_flag(argc, argv, i, bouncer_opt)) {
            // handled via bouncer_opt
        }
    }
    if (!bouncer_opt.model_path.empty() && spec.empty()) spec = bouncer_opt.model_path;
    if (bouncer_opt.port > 0 && port == 0) port = bouncer_opt.port;
    if (bouncer_opt.host != "0.0.0.0" && host == "0.0.0.0") host = bouncer_opt.host;
    if (!bouncer_opt.alias.empty() && alias.empty()) alias = bouncer_opt.alias;
    if (!bouncer_opt.api_key.empty() && api_key.empty()) api_key = bouncer_opt.api_key;
    if (bouncer_opt.ctx_size > 0 && ctx == 0) ctx = bouncer_opt.ctx_size;
    if (bouncer_opt.threads > 0) threads = bouncer_opt.threads;
    if (bouncer_opt.has_temp && !has_cli_temp) { temp = bouncer_opt.temp; has_cli_temp = true; }
    if (bouncer_opt.has_top_p && !has_cli_top_p) { top_p = bouncer_opt.top_p; has_cli_top_p = true; }
    if (bouncer_opt.has_top_k && !has_cli_top_k) { top_k = bouncer_opt.top_k; has_cli_top_k = true; }
    if (bouncer_opt.has_min_p && !has_cli_min_p) { min_p = bouncer_opt.min_p; has_cli_min_p = true; }
    if (bouncer_opt.has_repeat_penalty && !has_cli_rep_pen) { rep_pen = bouncer_opt.repeat_penalty; has_cli_rep_pen = true; }
    if (bouncer_opt.has_presence_penalty && !has_cli_pres_pen) { pres_pen = bouncer_opt.presence_penalty; has_cli_pres_pen = true; }
    if (!bouncer_opt.models_dir.empty() && models_dir.empty()) models_dir = bouncer_opt.models_dir;
    if (!bouncer_opt.mmproj_path.empty() && mmproj_path.empty()) mmproj_path = bouncer_opt.mmproj_path;
    if (bouncer_opt.no_mmproj) mmproj_path.clear();
    if (bouncer_opt.has_mtp_draft) {
        mtp_draft = std::max(0, std::min(DenseVulkanEngine::MAX_MTP_DRAFT, bouncer_opt.mtp_draft_max));
        if (mtp_draft == 0) no_mtp = true;
    }
    if (bouncer_opt.has_reasoning && !has_cli_reasoning) {
        has_cli_reasoning = true;
        default_think = bouncer_opt.default_think;
    }
    if (bouncer_opt.reasoning_budget > 0 && !has_cli_think_budget) { // [v2.7-dory2-deploy]
        default_think_budget = bouncer_opt.reasoning_budget;
        has_cli_think_budget = true;
    }
    if (bouncer_opt.kv_vram_window > 0) { // [v2.8-kv-vault]
        std::string w_str = std::to_string(bouncer_opt.kv_vram_window);
#ifdef _WIN32
        _putenv_s("OROCHI_KV_HOT_LIMIT", w_str.c_str());
#else
        setenv("OROCHI_KV_HOT_LIMIT", w_str.c_str(), 1);
#endif
        if (!bouncer_opt.has_kv_vault && !std::getenv("OROCHI_KV_VAULT")) {
#ifdef _WIN32
            _putenv_s("OROCHI_KV_VAULT", "1");
#else
            setenv("OROCHI_KV_VAULT", "1", 1);
#endif
        }
    }
    if (bouncer_opt.has_kv_vault) { // [v2.8-kv-vault]
#ifdef _WIN32
        _putenv_s("OROCHI_KV_VAULT", bouncer_opt.kv_vault ? "1" : "0");
#else
        setenv("OROCHI_KV_VAULT", bouncer_opt.kv_vault ? "1" : "0", 1);
#endif
    }
    compat_ignored += bouncer_opt.compat_accepted;
    if (compat_ignored > 0) {
        printf("[BLACKADDER COMPAT] Accepted %d llama-server/Bouncer flag(s) cleanly.\n", compat_ignored);
        fflush(stdout);
    }

    std::string hf_repo;
    std::string model_dir;
    auto tok_uptr = std::make_unique<BpeTokenizer>();
    if (gguf::is_gguf_spec(spec)) {
        model_dir = spec;
        if (!gguf::load_tokenizer_from_gguf(spec, *tok_uptr)) return 1;
    } else {
        model_dir = ensure_hf_meta(spec, hf_repo);
        if (!tok_uptr->load(model_dir)) return 1;
    }

    auto eng_uptr = std::make_unique<DenseVulkanEngine>();
    eng_uptr->requested_gpu_idx = cli_gpu_idx;
    eng_uptr->ngram_spec_enabled = ngram_spec;
    eng_uptr->lora_specs = lora_specs;   // [v1.2-platform]
    eng_uptr->mmproj_path = mmproj_path; // [v2.0-vision]
    eng_uptr->mtp_draft_max = mtp_draft; // [v1.2-mtp]
    eng_uptr->mtp_disabled = no_mtp;     // [v1.2-mtp]
    if (!eng_uptr->load_model(model_dir, hf_repo, ctx, threads, use_cache)) return 1;
    if (!eng_uptr->lora_summary.empty()) {
        printf("[OROCHI LORA ACTIVE] %s (JIT-fused FP32, 0%% runtime overhead, 0 MiB extra VRAM)\n",
               eng_uptr->lora_summary.c_str());
        fflush(stdout);
    }
    register_eos_tokens(*tok_uptr, eng_uptr->model.cfg);
    // Model-agnostic core syntax/ASCII/whitespace/control token pinning for Stage-2 exact BF16 LM rerank
    pin_core_tokens(*tok_uptr, *eng_uptr);
    DenseVulkanEngine& eng = *eng_uptr;
    const BpeTokenizer& tok = *tok_uptr;

    if (is_decide_cmd) {
        if (dec_req.empty()) {
            dec_req = "{\"state\":\"Since 09:12 every checkout on our store returns a 500 error. Customers can't pay.\",\"questions\":{\"urgent\":{\"type\":\"noul\",\"instructions\":\"Is this ticket urgent?\"}}}";
        } else if (!dec_req.empty() && dec_req[0] == '@') {
            dec_req = ModelConfig::read_file_str(dec_req.substr(1));
        }
        int code = 200;
        std::string resp;
        for (int r = 0; r < dec_repeat; ++r) {
            resp = execute_decision_json(eng, tok, spec, dec_req, code);
        }
        printf("%s\n", resp.c_str());
        fflush(stdout);
        return (code == 200) ? 0 : 1;
    }

    if (const char* evp = std::getenv("OROCHI_EVAL_FILE")) {
        FILE* ef = std::fopen(evp, "rb");
        if (ef) {
            std::fseek(ef, 0, SEEK_END); size_t sz = (size_t)std::ftell(ef); std::fseek(ef, 0, SEEK_SET);
            std::string txt(sz, '\0'); size_t nr = std::fread(&txt[0], 1, sz, ef); std::fclose(ef); txt.resize(nr);
            std::vector<int> ids = tok.encode(txt);
            int n_eval = std::min<int>((int)ids.size() - 1, 140);
            int start_eval = std::max(1, n_eval - 48);
            eng.reset();
            eng.mtp_active = false; // [v1.2-mtp] NLL eval scores trunk logits only; skip unused blk.40 catchups
            auto t0 = std::chrono::steady_clock::now();
            double nll_sum = 0.0; int n_cnt = 0;
            std::string top1_csv;
            bool ev_rec = (std::getenv("OROCHI_EVAL_RECYCLE") != nullptr);
            if (ev_rec) eng.begin_prompt_probe();
            int ev_stride = std::max(1, start_eval / 8);
            for (int i = 0; i < n_eval; ++i) {
                if (i < start_eval) {
                    if (ev_rec && (i % ev_stride == 0) && eng.prompt_hm_toks < 8) {
                        eng.probe_prompt_hm = true; eng.step(ids[i], i, true); eng.probe_prompt_hm = false; eng.prompt_hm_toks++;
                    } else {
                        eng.step(ids[i], i, true);
                    }
                } else {
                    if (ev_rec && i == start_eval) eng.maybe_recycle_from_probe(0.05f);
                    auto [nll, best_v] = eng.eval_step_nll(ids[i], i, ids[i + 1]);
                    nll_sum += nll; n_cnt++;
                    if (!top1_csv.empty()) top1_csv += ",";
                    top1_csv += std::to_string(best_v);
                }
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double avg_nll = nll_sum / std::max(1, n_cnt);
            printf("[EVAL PPL] n=%d | NLL=%.4f | PPL=%.4f | wall=%.2fs\n", n_cnt, avg_nll, std::exp(avg_nll), dt);
            printf("[EVAL TOP1] %s\n", top1_csv.c_str());
            fflush(stdout);
            return 0;
        }
    }
    if (port > 0) {
        HttpServerConfig scfg;
        scfg.host = host;
        scfg.port = port;
        scfg.alias = alias;
        scfg.api_key = api_key;
        scfg.has_default_temp = has_cli_temp;
        scfg.default_temp = temp;
        scfg.has_default_top_p = has_cli_top_p;
        scfg.default_top_p = top_p;
        scfg.has_default_top_k = has_cli_top_k;
        scfg.default_top_k = top_k;
        scfg.has_default_min_p = has_cli_min_p;
        scfg.default_min_p = min_p;
        scfg.has_default_rep_pen = has_cli_rep_pen;
        scfg.default_rep_pen = rep_pen;
        scfg.has_default_pres_pen = has_cli_pres_pen;
        scfg.default_pres_pen = pres_pen;
        scfg.has_default_think = has_cli_reasoning;
        scfg.default_think = default_think;
        scfg.has_default_think_budget = has_cli_think_budget;           // [v2.7-dory2-deploy]
        scfg.default_think_budget = default_think_budget;               // [v2.6-dory2-steering]
        scfg.has_default_think_loop_exit = has_cli_think_loop_exit;     // [v2.6-dory2-steering]
        scfg.default_think_loop_exit = default_think_loop_exit;         // [v2.6-dory2-steering]
        scfg.dory_auto_loops = dory_auto_loops;                         // [v2.6-dory2-steering]
        scfg.initial_model_spec = spec;
        scfg.models_dir = models_dir;
        scfg.loras_dir = loras_dir;     // [v2.2-lora-api]
        scfg.ctx = ctx;
        scfg.threads = threads;
        scfg.use_cache = use_cache;
        scfg.gpu_idx = cli_gpu_idx;
        scfg.ngram_spec = ngram_spec;
        scfg.lora_specs = lora_specs;   // [v1.2-platform]
        scfg.mmproj_path = mmproj_path; // [v2.0-vision]
        scfg.mtp_draft_max = mtp_draft; // [v1.2-mtp]
        scfg.no_mtp = no_mtp;           // [v1.2-mtp]
        scfg.dit_path = dit_path;       // [v2.0-image]
        scfg.vae_path = vae_path;       // [v2.0-image]
        scfg.te_path  = te_path;        // [v2.0-image]
        scfg.display_name = !alias.empty() ? alias : make_display_name(spec, derive_models_root(spec, models_dir));
        run_http_server_managed(std::move(eng_uptr), std::move(tok_uptr), scfg);
        return 0;
    }

    if (prompt.empty()) prompt = "Write a clean TypeScript class RingBuffer<T> with push and pop.";
    eng.reset();
    eng.samp_temp = std::max(0.0f, std::min(2.5f, temp));
    if (has_cli_top_p) eng.samp_top_p = std::max(0.01f, std::min(1.0f, top_p));
    else if (eng.model.cfg.default_top_p > 0.0f) eng.samp_top_p = std::max(0.01f, std::min(1.0f, eng.model.cfg.default_top_p));
    if (has_cli_top_k) eng.samp_top_k = std::max(1, std::min(2048, top_k));
    else if (eng.model.cfg.default_top_k > 0) eng.samp_top_k = std::max(1, std::min(2048, eng.model.cfg.default_top_k));
    if (has_cli_min_p) eng.samp_min_p = std::max(0.0f, std::min(1.0f, min_p));
    if (has_cli_rep_pen) eng.samp_rep_pen = std::max(1.0f, std::min(2.0f, rep_pen));
    if (has_cli_pres_pen) eng.samp_pres_pen = std::max(0.0f, std::min(2.0f, pres_pen));
    std::string chat = format_chat(tok, eng.model.cfg, prompt);
    std::vector<int> ids = tok.encode(chat);

    auto tp0 = std::chrono::steady_clock::now();
    int nxt = 0;
    bool saved_mtp = eng.mtp_active;
    if (!image_paths.empty()) { // [v2.0-vision]
        if (!eng.vision_active) {
            fprintf(stderr, "[BLACKADDER VISION ERR] --image requires --mmproj <mmproj.gguf>!\n");
            return 1;
        }
        std::vector<vision::EncodedImage> enc_imgs;
        enc_imgs.reserve(image_paths.size());
        double vit_ms_tot = 0.0;
        for (const auto& ip : image_paths) {
            vision::EncodedImage ei;
            std::string verr;
            if (!eng.encode_image_file(ip, ei, verr)) {
                fprintf(stderr, "[BLACKADDER VISION ERR] %s\n", verr.c_str());
                return 1;
            }
            vit_ms_tot += ei.encode_ms;
            printf("[OROCHI VISION] Encoded %s -> %dx%d = %d img tokens in %.1f ms\n",
                   ip.c_str(), ei.pw, ei.ph, ei.n_tokens, ei.encode_ms);
            fflush(stdout);
            enc_imgs.push_back(std::move(ei));
        }
        auto plan = vision::build_multimodal_prompt_plan(tok, eng.model.cfg, chat, enc_imgs, eng.model.cfg.hidden_size);
        if (plan.tok_ids.empty()) { fprintf(stderr, "[BLACKADDER VISION ERR] Empty multimodal prompt\n"); return 1; }
        ids = plan.tok_ids;
        eng.mrope_pos_delta = plan.mrope_pos_delta;
        eng.mtp_active = false; // [v2.0-vision] vision turn bypasses blk.40 MTP (keeps KV/RoPE 100% aligned)
        int n_pf = (int)ids.size() - 1;
        if (n_pf > 0) {
            eng.prefill_multimodal_embeddings(ids.data(), plan.img_embd_flat.data(),
                                              plan.embd_slot.data(), plan.mrope.data(), n_pf, 0, true);
        }
        nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
        (void)vit_ms_tot;
    } else if ((eng.dual_brain_active && eng.spec_k > 0) || eng.all_gpu_batch_active) {
        int BMAX = eng.all_gpu_batch_active ? orochi::DenseVulkanEngine::MAX_PREFILL_B : orochi::DenseVulkanEngine::MAX_SPEC_B;
        int n_pf = (int)ids.size() - 1;
        int batch_end = eng.kv_vault.active ? std::max(0, n_pf - 64) : n_pf;
        int dummy[orochi::DenseVulkanEngine::MAX_PREFILL_B];
        for (int off = 0; off < batch_end; off += BMAX) {
            int bc = std::min(BMAX, batch_end - off);
            eng.verify_batch(ids.data() + off, bc, off, true, dummy);
        }
        if (eng.kv_vault.active && eng.kv_vault.has_vault_pages()) {
            for (int off = batch_end; off < n_pf; ++off) eng.step(ids[off], off, true);
            eng.kv_vault.fresh_decode_tokens = 0u;
            eng.kv_vault.decode_ticks_since_recall = 0u;
        } else {
            for (int off = batch_end; off < n_pf; off += BMAX) {
                int bc = std::min(BMAX, n_pf - off);
                eng.verify_batch(ids.data() + off, bc, off, true, dummy);
            }
        }
        int last_id = ids.back();
        if (eng.dual_brain_active && eng.spec_k > 0 && !eng.kv_vault.active)
            eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
        else
            nxt = eng.step(last_id, (int)ids.size() - 1, false);
    } else if (eng.model.cfg.is_dory2) {
        int n_pf = (int)ids.size() - 1;
        int batch_end = eng.kv_vault.active ? std::max(0, n_pf - 64) : n_pf;
        if (batch_end > 0) eng.prefill_dory2(ids.data(), batch_end, 0, nullptr);
        if (batch_end < n_pf) {
            if (eng.kv_vault.has_vault_pages()) {
                for (int off = batch_end; off < n_pf; ++off) eng.step(ids[off], off, true);
                eng.kv_vault.fresh_decode_tokens = 0u;
                eng.kv_vault.decode_ticks_since_recall = 0u;
            } else {
                eng.prefill_dory2(ids.data() + batch_end, n_pf - batch_end, batch_end, nullptr);
            }
        }
        nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
    } else if (eng.model.cfg.is_moe) {
        int BMAX = orochi::DenseVulkanEngine::MAX_MOE_PREFILL_B;
        int n_pf = (int)ids.size() - 1;
        for (int off = 0; off < n_pf; off += BMAX) {
            int bc = std::min(BMAX, n_pf - off);
            eng.prefill_moe_batch(ids.data() + off, bc, off, true);
        }
        nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
    } else {
        for (size_t i = 0; i + 1 < ids.size(); ++i) eng.step(ids[i], (int)i, true);
        nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
    }
    double dt_pf = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

    auto td0 = std::chrono::steady_clock::now();
    int n_gen = 0;
    if (eng.dual_brain_active && eng.spec_k > 0) {
        std::vector<int> emitted;
        int pos_cur = (int)ids.size();
        bool stop_hit = false;
        while (n_gen < max_tok && pos_cur < eng.max_ctx - 1 && !stop_hit) {
            if (is_eos(eng.model.cfg, nxt)) break;
            std::string piece = tok.decode_token(nxt);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            n_gen++;
            if (n_gen >= max_tok || pos_cur >= eng.max_ctx - 2) break;
            eng.step_speculative(nxt, pos_cur, max_tok - n_gen + 1, emitted);
            pos_cur += (int)emitted.size();
            for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                int t_em = emitted[ei];
                if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                std::string ep = tok.decode_token(t_em);
                std::fwrite(ep.data(), 1, ep.size(), stdout);
                std::fflush(stdout);
                n_gen++;
                if (n_gen >= max_tok) { stop_hit = true; break; }
            }
            nxt = emitted.back();
        }
    } else if (eng.mtp_active) { // [v1.2-mtp] Lossless native blk.40 NextN/MTP (both greedy & sampled!)
        std::vector<int> emitted;
        int pos_cur = (int)ids.size();
        bool stop_hit = false;
        while (n_gen < max_tok && pos_cur < eng.max_ctx - 1 && !stop_hit) {
            if (is_eos(eng.model.cfg, nxt)) break;
            std::string piece = tok.decode_token(nxt);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            n_gen++;
            if (n_gen >= max_tok || pos_cur >= eng.max_ctx - 2) break;
            eng.step_mtp_speculative(nxt, pos_cur, max_tok - n_gen + 1, emitted);
            pos_cur += (int)emitted.size();
            for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                int t_em = emitted[ei];
                if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                std::string ep = tok.decode_token(t_em);
                std::fwrite(ep.data(), 1, ep.size(), stdout);
                std::fflush(stdout);
                n_gen++;
                if (n_gen >= max_tok) { stop_hit = true; break; }
            }
            nxt = emitted.back();
        }
    } else if (eng.ngram_spec_enabled && (eng.all_gpu_batch_active || eng.model.cfg.is_moe) && eng.samp_temp <= 1e-4f) {
        std::vector<int> emitted;
        int pos_cur = (int)ids.size();
        bool stop_hit = false;
        while (n_gen < max_tok && pos_cur < eng.max_ctx - 1 && !stop_hit) {
            if (is_eos(eng.model.cfg, nxt)) break;
            std::string piece = tok.decode_token(nxt);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            n_gen++;
            if (n_gen >= max_tok || pos_cur >= eng.max_ctx - 2) break;
            eng.step_ngram_speculative(nxt, pos_cur, max_tok - n_gen + 1, emitted);
            pos_cur += (int)emitted.size();
            for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                int t_em = emitted[ei];
                if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                std::string ep = tok.decode_token(t_em);
                std::fwrite(ep.data(), 1, ep.size(), stdout);
                std::fflush(stdout);
                n_gen++;
                if (n_gen >= max_tok) { stop_hit = true; break; }
            }
            nxt = emitted.back();
        }
    } else {
        for (int k = 0; k < max_tok && (int)(ids.size() + k) < eng.max_ctx - 1; ++k) {
            if (is_eos(eng.model.cfg, nxt)) break;
            std::string piece = tok.decode_token(nxt);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            n_gen++;
            nxt = eng.step(nxt, (int)ids.size() + k, false);
        }
    }
    double dt_dec = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count());
    if (eng.mtp_active && eng.mtp_cycles > 0) { // [v1.2-mtp]
        printf("\n[MTP SPEC] cycles=%llu | acc=%llu/%llu (%.1f%%) | avg_tok/cyc=%.2f | draft_max=%d |",
               (unsigned long long)eng.mtp_cycles,
               (unsigned long long)eng.mtp_acc_tot, (unsigned long long)eng.mtp_draft_tot,
               eng.mtp_draft_tot ? 100.0 * (double)eng.mtp_acc_tot / (double)eng.mtp_draft_tot : 0.0,
               (double)(eng.mtp_cycles + eng.mtp_acc_tot) / (double)eng.mtp_cycles,
               eng.mtp_draft_max);
        for (int d = 0; d < eng.mtp_draft_max && d < 7; ++d) {
            if (eng.mtp_pos_draft[d] == 0) continue;
            printf(" d%d=%.1f%%(%llu/%llu)", d,
                   100.0 * (double)eng.mtp_pos_acc[d] / (double)eng.mtp_pos_draft[d],
                   (unsigned long long)eng.mtp_pos_acc[d], (unsigned long long)eng.mtp_pos_draft[d]);
        }
        if (eng.mtp_prof_cyc > 0) {
            double n = (double)eng.mtp_prof_cyc;
            double tot = eng.mtp_prof_draft_ms + eng.mtp_prof_snap_ms + eng.mtp_prof_verify_ms +
                         eng.mtp_prof_restore_ms + eng.mtp_prof_catchup_ms;
            printf("\n[MTP PROF] avg/%llu cyc: draft=%.2fms | snap=%.2fms | verify=%.2fms | restore=%.2fms | catchup=%.2fms | tot=%.2fms",
                   (unsigned long long)eng.mtp_prof_cyc,
                   eng.mtp_prof_draft_ms / n, eng.mtp_prof_snap_ms / n, eng.mtp_prof_verify_ms / n,
                   eng.mtp_prof_restore_ms / n, eng.mtp_prof_catchup_ms / n, tot / n);
        }
    } else if (eng.ngram_spec_enabled && eng.ngram_cycles > 0) {
        printf("\n[NGRAM SPEC] cycles=%llu | acc=%llu/%llu (%.1f%%) | avg_tok/cyc=%.2f | step_fallbacks=%llu",
               (unsigned long long)eng.ngram_cycles,
               (unsigned long long)eng.ngram_acc_tot, (unsigned long long)eng.ngram_draft_tot,
               eng.ngram_draft_tot ? 100.0 * (double)eng.ngram_acc_tot / (double)eng.ngram_draft_tot : 0.0,
               (double)(eng.ngram_cycles + eng.ngram_acc_tot) / (double)eng.ngram_cycles,
               (unsigned long long)eng.ngram_step_fallbacks);
    }
    printf("\n\n[OROCHI BENCH] %s: %.2fs | Prefill: %zu tok @ %.1f tok/s | Decode: %d tok in %.2fs = %.2f tok/s (%.2f ms/tok) | VRAM: %.2f GiB | 0%% CUDA | 0%% Python\n",
           eng.model.loaded_from_cache ? "Cache Boot" : "JIT Compress",
           eng.model.jit_compress_sec, ids.size(), (double)ids.size() / std::max(1e-6, dt_pf),
           n_gen, dt_dec, (double)n_gen / dt_dec, 1000.0 * dt_dec / std::max(1, n_gen), eng.vram_used_gib);
    eng.mtp_active = saved_mtp;
    return 0;
}
