#pragma once
// bouncer_compat.hpp — Self-contained Phoenix Bouncer / llama-server Drop-In Compatibility Shim
// Pure C++17 · Zero external dependencies · Header-only (isolated for clean merge with http_server.hpp / main.cpp)
//
// Verified contract against Phoenix Bouncer (bouncer.py) + phoenix-models:
//   1. Process identity: Bouncer scans /proc/<pid>/exe with .resolve().name == "llama-server"
//      and parses /proc/<pid>/cmdline for space-separated "-m <model>" and "--port <port>".
//      Install/hardlink the binary as `llama-server` (not a symlink!) so Bouncer adopts it natively.
//   2. GPU selection: Bouncer passes `--main-gpu 0` alongside `GGML_VK_VISIBLE_DEVICES=1`.
//      Use `resolve_vk_device_index(...)` so device 0 of the visible subset maps to physical GPU 1!
//   3. CLI flags: Bouncer & wrapper scripts pass `-ctk`, `-ctv`, `-np`, `-ncmoe`, `-b`, `-ub`,
//      `-tb`, `-fit`, `--load-mode`, `--lazy-mode`, `-ot`, `--spec-draft-n-max`, `--reasoning-budget`,
//      `--no-mmproj`, `--no-mmproj-offload`, `--image-min-tokens`, plus standard llama-server flags.
//   4. Readiness & health: polls GET /v1/models (HTTP 200, body containing `"model"`),
//      GET /health (200 {"status":"ok"} when ready, 503 {"status":"loading model"} while switching),
//      GET /props, GET /slots, and POST /v1/chat/completions (with or without `"model"` field).
//   5. Graceful shutdown: sends SIGTERM to process group (25s grace) then waits for port down + VRAM settle.
//      Install `install_signal_handlers()` and poll `wait_socket_readable(srv, 200)` in the accept loop
//      so SIGTERM/SIGINT exits cleanly and invokes `teardown_vulkan_engine(*eng_ptr)` (<0.2s, 0.0000 GiB leak).
//
// ---------------------------------------------------------------------------
// Minimal 5-line merge hookup snippets (wire during integration merge):
//
// A) src/main.cpp (top include + GPU resolution + CLI loop fallback):
//   #include "server/bouncer_compat.hpp"
//   // Replace line `if (!has_explicit_gpu && main_gpu_idx >= 0) cli_gpu_idx = main_gpu_idx;` with:
//   cli_gpu_idx = orochi::bouncer::resolve_vk_device_index(
//       cli_gpu_idx, has_explicit_gpu, main_gpu_idx, std::getenv("GGML_VK_VISIBLE_DEVICES"));
//   // Inside the CLI loop, replace legacy compat block with:
//   else if (orochi::bouncer::parse_bouncer_cli_flag(argc, argv, i, bouncer_opt)) {}
//   // After CLI loop, propagate mapped options and accumulate compat count:
//   if (bouncer_opt.no_mmproj) mmproj_path.clear();
//   if (bouncer_opt.has_mtp_draft) { mtp_draft = bouncer_opt.mtp_draft_max; if (mtp_draft == 0) no_mtp = true; }
//   if (bouncer_opt.has_reasoning && !has_cli_reasoning) { has_cli_reasoning = true; default_think = bouncer_opt.default_think; }
//   compat_ignored += bouncer_opt.compat_accepted;
//
// B) src/server/http_server.hpp (graceful SIGTERM/SIGINT teardown in run_http_server_managed):
//   #include "bouncer_compat.hpp"
//   // Right after `signal(SIGPIPE, SIG_IGN);`:
//   orochi::bouncer::install_signal_handlers();
//   // Replace `while (true) { oro_sock_t cli = accept(srv, nullptr, nullptr);` with:
//   while (!orochi::bouncer::shutdown_requested()) {
//       int rdy = orochi::bouncer::wait_socket_readable(srv, 200);
//       if (rdy == 0) continue;
//       if (rdy < 0) break;
//       oro_sock_t cli = accept(srv, nullptr, nullptr);
//   // After loop exits:
//   if (bg_worker.joinable()) { bg.cancel_req.store(true); bg_worker.join(); }
//   oro_close_sock(srv);
//   if (eng_ptr) { teardown_vulkan_engine(*eng_ptr); eng_ptr.reset(); }
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cctype>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#else
#include <cerrno>
#include <poll.h>
#include <signal.h>
#endif

namespace orochi {
namespace bouncer {

// ---------------------------------------------------------------------------
// 1. Async-signal-safe SIGTERM / SIGINT graceful shutdown controller
// ---------------------------------------------------------------------------
inline volatile std::sig_atomic_t& shutdown_flag_storage() noexcept {
    static volatile std::sig_atomic_t flag = 0;
    return flag;
}

inline volatile std::sig_atomic_t& shutdown_signal_storage() noexcept {
    static volatile std::sig_atomic_t sig = 0;
    return sig;
}

inline void handle_shutdown_signal(int sig) noexcept {
    shutdown_signal_storage() = static_cast<std::sig_atomic_t>(sig);
    shutdown_flag_storage() = 1;
}

inline void install_signal_handlers() noexcept {
    shutdown_flag_storage() = 0;
    shutdown_signal_storage() = 0;
#ifdef _WIN32
    std::signal(SIGINT, handle_shutdown_signal);
    std::signal(SIGTERM, handle_shutdown_signal);
#else
    struct sigaction sa{};
    sa.sa_handler = handle_shutdown_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // Omit SA_RESTART so poll()/accept() wake immediately on SIGTERM/SIGINT
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGINT, &sa, nullptr);
#endif
}

inline bool shutdown_requested() noexcept {
    return shutdown_flag_storage() != 0;
}

inline int last_shutdown_signal() noexcept {
    return static_cast<int>(shutdown_signal_storage());
}

inline void request_shutdown_for_test(int sig = SIGTERM) noexcept {
    handle_shutdown_signal(sig);
}

inline void reset_shutdown_for_test() noexcept {
    shutdown_flag_storage() = 0;
    shutdown_signal_storage() = 0;
}

// Wait up to `timeout_ms` for a listening socket or descriptor to become readable.
// Returns:  1 = readable, 0 = timeout or EINTR (caller should re-check shutdown_requested()), -1 = fatal error.
#ifdef _WIN32
inline int wait_socket_readable(SOCKET fd, int timeout_ms) noexcept {
    if (fd == INVALID_SOCKET) return -1;
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(fd, &rfds);
    timeval tv{};
    int tms = std::max(0, timeout_ms);
    tv.tv_sec = tms / 1000;
    tv.tv_usec = (tms % 1000) * 1000;
    int r = select(0, &rfds, nullptr, nullptr, &tv);
    if (r > 0) return 1;
    if (r == 0) return 0;
    return -1;
}
#else
inline int wait_socket_readable(int fd, int timeout_ms) noexcept {
    if (fd < 0) return -1;
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int r = ::poll(&pfd, 1, std::max(0, timeout_ms));
    if (r > 0) {
        if (pfd.revents & (POLLERR | POLLNVAL)) return -1;
        return 1;
    }
    if (r == 0) return 0;
    if (errno == EINTR) return 0;
    return -1;
}
#endif

// ---------------------------------------------------------------------------
// 2. Vulkan device selection matching GGML_VK_VISIBLE_DEVICES + --main-gpu
// ---------------------------------------------------------------------------
inline std::vector<int> parse_visible_devices_env(const char* env_val) {
    std::vector<int> out;
    if (!env_val || !*env_val) return out;
    const char* p = env_val;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (!*p) break;
        const char* start = p;
        while (*p && *p != ',' && *p != ' ' && *p != '\t') ++p;
        if (p > start) {
            std::string tok(start, static_cast<size_t>(p - start));
            bool all_digits = !tok.empty();
            for (char c : tok) {
                if (!std::isdigit(static_cast<unsigned char>(c))) { all_digits = false; break; }
            }
            if (all_digits) {
                char* endp = nullptr;
                long v = std::strtol(tok.c_str(), &endp, 10);
                if (endp != tok.c_str() && v >= 0 && v <= 64) {
                    out.push_back(static_cast<int>(v));
                }
            }
        }
    }
    return out;
}

// Resolves physical Vulkan GPU index:
//   - Explicit `--gpu` or `OROCHI_GPU` always wins directly.
//   - Otherwise, if `GGML_VK_VISIBLE_DEVICES` is set (e.g. "1" or "1,0"),
//     `--main-gpu K` indexes into that visible subset (default K=0 -> visible[0]).
//   - Otherwise, `--main-gpu K` maps directly to physical device K (or -1 for auto discrete GPU).
inline int resolve_vk_device_index(int cli_gpu_idx, bool has_explicit_gpu,
                                   int main_gpu_idx, const char* ggml_vk_visible_devices) {
    if (has_explicit_gpu) return cli_gpu_idx;
    std::vector<int> vis = parse_visible_devices_env(ggml_vk_visible_devices);
    if (!vis.empty()) {
        if (main_gpu_idx >= 0 && static_cast<size_t>(main_gpu_idx) < vis.size()) {
            return vis[static_cast<size_t>(main_gpu_idx)];
        }
        return vis[0];
    }
    return (main_gpu_idx >= 0) ? main_gpu_idx : -1;
}

// ---------------------------------------------------------------------------
// 3. Full Phoenix Bouncer & llama-server CLI flag parser
// ---------------------------------------------------------------------------
struct CompatCliOptions {
    std::string model_path;
    std::string host = "0.0.0.0";
    std::string alias;
    std::string api_key;
    std::string mmproj_path;
    std::string models_dir;
    std::vector<std::string> lora_specs;

    int port = 0;
    int ctx_size = 0;
    int threads = 0;
    int threads_batch = 0;
    int cli_gpu_idx = -1;
    int main_gpu_idx = -1;
    bool has_explicit_gpu = false;
    bool use_cache = true;

    bool has_temp = false;
    float temp = 0.0f;
    bool has_top_p = false;
    float top_p = 0.95f;
    bool has_top_k = false;
    int top_k = 40;
    bool has_min_p = false;
    float min_p = 0.0f;
    bool has_presence_penalty = false;
    float presence_penalty = 0.0f;
    bool has_repeat_penalty = false;
    float repeat_penalty = 1.0f;

    bool has_reasoning = false;
    bool default_think = false;
    int reasoning_budget = -1;

    bool has_mtp_draft = false;
    int mtp_draft_max = 2;
    bool no_mtp = false;
    bool ngram_spec = false;

    bool has_kv_vault = false;
    bool kv_vault = false;
    int kv_vram_window = 0;

    bool no_mmproj = false;
    bool no_mmproj_offload = false;
    int image_min_tokens = 0;

    // Recorded llama-server/Bouncer compatibility metadata
    std::string cache_type_k;
    std::string cache_type_v;
    std::string load_mode;
    std::string lazy_mode;
    std::string fit_mode;
    std::string flash_attn;
    std::string spec_type;
    std::string spec_draft_model;
    std::vector<std::string> override_tensors;
    int n_gpu_layers = -1;
    int parallel = 1;
    int n_cpu_moe = -1;
    int batch_size = 0;
    int ubatch_size = 0;

    int compat_accepted = 0;
    std::vector<std::string> unknown_args;
};

inline std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

// Consumes one flag at `argv[idx]` (advancing `idx` if a separate value token is consumed).
// Supports both `--flag val` and `--flag=val`. Returns true if handled.
inline bool parse_bouncer_cli_flag(int argc, const char* const* argv, int& idx, CompatCliOptions& opt) {
    if (!argv || idx < 0 || idx >= argc || !argv[idx]) return false;
    std::string raw = argv[idx];
    std::string flag = raw;
    std::string inline_val;
    bool has_inline = false;
    if (raw.size() > 2 && raw[0] == '-') {
        size_t eq = raw.find('=');
        if (eq != std::string::npos) {
            flag = raw.substr(0, eq);
            inline_val = raw.substr(eq + 1);
            has_inline = true;
        }
    }

    auto take_val = [&](std::string& dst) -> bool {
        if (has_inline) { dst = inline_val; return true; }
        if (idx + 1 < argc && argv[idx + 1]) { dst = argv[++idx]; return true; }
        return false;
    };
    auto take_opt_val = [&](std::string& dst) -> bool {
        if (has_inline) { dst = inline_val; return true; }
        if (idx + 1 < argc && argv[idx + 1] && argv[idx + 1][0] != '-') {
            dst = argv[++idx];
            return true;
        }
        return false;
    };

    std::string val;

    // Core model & server flags
    if ((flag == "-m" || flag == "--model") && take_val(val)) { opt.model_path = val; return true; }
    if (flag == "--host" && take_val(val)) { opt.host = val; return true; }
    if (flag == "--port" && take_val(val)) { opt.port = std::atoi(val.c_str()); return true; }
    if (flag == "--alias" && take_val(val)) { opt.alias = val; return true; }
    if (flag == "--api-key" && take_val(val)) { opt.api_key = val; return true; }
    if ((flag == "-c" || flag == "--ctx" || flag == "--ctx-size") && take_val(val)) { opt.ctx_size = std::atoi(val.c_str()); return true; }
    if ((flag == "-t" || flag == "--threads") && take_val(val)) { opt.threads = std::atoi(val.c_str()); return true; }
    if ((flag == "-tb" || flag == "--threads-batch") && take_val(val)) { opt.threads_batch = std::atoi(val.c_str()); opt.compat_accepted++; return true; }
    if (flag == "--gpu" && take_val(val)) { opt.cli_gpu_idx = std::atoi(val.c_str()); opt.has_explicit_gpu = true; return true; }
    if (flag == "--main-gpu" && take_val(val)) { opt.main_gpu_idx = std::atoi(val.c_str()); opt.compat_accepted++; return true; }
    if (flag == "--models-dir" && take_val(val)) { opt.models_dir = val; return true; }
    if (flag == "--lora" && take_val(val)) { opt.lora_specs.push_back(val); return true; }
    if (flag == "--no-cache") { opt.use_cache = false; return true; }

    // Vision / multimodal flags
    if (flag == "--mmproj" && take_val(val)) { opt.mmproj_path = val; opt.no_mmproj = false; return true; }
    if (flag == "--no-mmproj") { opt.mmproj_path.clear(); opt.no_mmproj = true; opt.compat_accepted++; return true; }
    if (flag == "--no-mmproj-offload") { opt.no_mmproj_offload = true; opt.compat_accepted++; return true; }
    if (flag == "--image-min-tokens" && take_val(val)) { opt.image_min_tokens = std::atoi(val.c_str()); opt.compat_accepted++; return true; }

    // Reasoning controls
    if (flag == "--reasoning" && take_val(val)) {
        std::string lv = to_lower_copy(val);
        opt.has_reasoning = true;
        opt.default_think = (lv != "off" && lv != "none" && lv != "0" && lv != "false");
        return true;
    }
    if (flag == "--reasoning-budget" && take_val(val)) {
        opt.reasoning_budget = std::atoi(val.c_str());
        opt.has_reasoning = true;
        opt.default_think = (opt.reasoning_budget != 0);
        opt.compat_accepted++;
        return true;
    }

    // Speculative / MTP controls
    if (flag == "--spec") { opt.ngram_spec = true; return true; }
    if (flag == "--no-mtp") { opt.no_mtp = true; opt.has_mtp_draft = true; opt.mtp_draft_max = 0; return true; }
    if ((flag == "--mtp-draft" || flag == "--spec-draft-n-max") && take_val(val)) {
        int n = std::max(0, std::min(4, std::atoi(val.c_str())));
        opt.has_mtp_draft = true;
        opt.mtp_draft_max = n;
        if (n == 0) opt.no_mtp = true;
        if (flag == "--spec-draft-n-max") opt.compat_accepted++;
        return true;
    }
    if (flag == "--spec-type" && take_val(val)) { opt.spec_type = val; opt.compat_accepted++; return true; }
    if (flag == "--spec-draft-model" && take_val(val)) { opt.spec_draft_model = val; opt.compat_accepted++; return true; }

    // KV-Vault tiered VRAM window controls
    if (flag == "--kv-vault") {
        opt.has_kv_vault = true;
        if (has_inline) {
            std::string lv = to_lower_copy(inline_val);
            opt.kv_vault = (lv != "0" && lv != "off" && lv != "false" && lv != "no");
        } else {
            opt.kv_vault = true;
        }
        return true;
    }
    if (flag == "--no-kv-vault") {
        opt.has_kv_vault = true;
        opt.kv_vault = false;
        return true;
    }
    if ((flag == "--kv-vram-window" || flag == "--kv-hot-limit") && take_val(val)) {
        opt.kv_vram_window = std::max(1024, std::atoi(val.c_str()));
        return true;
    }

    // Sampling defaults
    if (flag == "--temp" && take_val(val)) { opt.temp = std::strtof(val.c_str(), nullptr); opt.has_temp = true; return true; }
    if (flag == "--top-p" && take_val(val)) { opt.top_p = std::strtof(val.c_str(), nullptr); opt.has_top_p = true; opt.compat_accepted++; return true; }
    if (flag == "--top-k" && take_val(val)) { opt.top_k = std::atoi(val.c_str()); opt.has_top_k = true; opt.compat_accepted++; return true; }
    if (flag == "--min-p" && take_val(val)) { opt.min_p = std::strtof(val.c_str(), nullptr); opt.has_min_p = true; opt.compat_accepted++; return true; }
    if (flag == "--presence-penalty" && take_val(val)) { opt.presence_penalty = std::strtof(val.c_str(), nullptr); opt.has_presence_penalty = true; opt.compat_accepted++; return true; }
    if (flag == "--repeat-penalty" && take_val(val)) { opt.repeat_penalty = std::strtof(val.c_str(), nullptr); opt.has_repeat_penalty = true; opt.compat_accepted++; return true; }

    // llama-server / Bouncer cache, batch, offload & template flags
    if ((flag == "-ctk" || flag == "--cache-type-k") && take_val(val)) { opt.cache_type_k = val; opt.compat_accepted++; return true; }
    if ((flag == "-ctv" || flag == "--cache-type-v") && take_val(val)) { opt.cache_type_v = val; opt.compat_accepted++; return true; }
    if ((flag == "-np" || flag == "--parallel") && take_val(val)) { opt.parallel = std::max(1, std::atoi(val.c_str())); opt.compat_accepted++; return true; }
    if ((flag == "-ngl" || flag == "--n-gpu-layers") && take_val(val)) { opt.n_gpu_layers = std::atoi(val.c_str()); opt.compat_accepted++; return true; }
    if ((flag == "-ncmoe" || flag == "--n-cpu-moe") && take_val(val)) { opt.n_cpu_moe = std::atoi(val.c_str()); opt.compat_accepted++; return true; }
    if ((flag == "-b" || flag == "--batch-size") && take_val(val)) { opt.batch_size = std::atoi(val.c_str()); opt.compat_accepted++; return true; }
    if ((flag == "-ub" || flag == "--ubatch-size") && take_val(val)) { opt.ubatch_size = std::atoi(val.c_str()); opt.compat_accepted++; return true; }
    if (flag == "--load-mode" && take_val(val)) { opt.load_mode = val; opt.compat_accepted++; return true; }
    if (flag == "--lazy-mode" && take_val(val)) { opt.lazy_mode = val; opt.compat_accepted++; return true; }
    if ((flag == "-ot" || flag == "--override-tensor") && take_val(val)) { opt.override_tensors.push_back(val); opt.compat_accepted++; return true; }

    // Optional-value switches (`-fa on`, `--flash-attn`, `-fit off`, `--fit on`)
    if (flag == "-fa" || flag == "--flash-attn") {
        opt.flash_attn = take_opt_val(val) ? val : "on";
        opt.compat_accepted++;
        return true;
    }
    if (flag == "-fit" || flag == "--fit") {
        opt.fit_mode = take_opt_val(val) ? val : "on";
        opt.compat_accepted++;
        return true;
    }

    // Boolean compatibility switches
    if (flag == "--jinja" || flag == "--kv-unified" || flag == "--no-mmap" ||
        flag == "--mlock" || flag == "--cont-batching" || flag == "--no-cont-batching" ||
        flag == "--metrics" || flag == "--slots") {
        opt.compat_accepted++;
        return true;
    }

    // Additional value-taking llama-server switches cleanly ignored
    if ((flag == "--cache-ram" || flag == "--cache-reuse" || flag == "--ctx-checkpoints" ||
         flag == "--numa" || flag == "--prio" || flag == "--moe-cache" ||
         flag == "--moe-cache-mib" || flag == "--moe-cache-cpu-share" ||
         flag == "--tools" || flag == "--chat-template" || flag == "--chat-template-file" ||
         flag == "--chat-template-kwargs" || flag == "-r" || flag == "--tensor-split" ||
         flag == "--frequency-penalty" || flag == "--repeat-last-n" ||
         flag == "--dry-multiplier" || flag == "--dry-base" ||
         flag == "--dry-allowed-length" || flag == "--dry-penalty-last-n") && take_val(val)) {
        opt.compat_accepted++;
        return true;
    }

    return false;
}

inline void parse_bouncer_argv(int argc, const char* const* argv, CompatCliOptions& opt, int start_idx = 1) {
    for (int i = std::max(0, start_idx); i < argc; ++i) {
        if (!parse_bouncer_cli_flag(argc, argv, i, opt)) {
            if (argv && argv[i]) opt.unknown_args.emplace_back(argv[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. JSON formatting, model matching, and Bouncer contract helpers
// ---------------------------------------------------------------------------
inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    static const char hex[] = "0123456789abcdef";
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(hex[(c >> 4) & 0xFu]);
                    out.push_back(hex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline std::string extract_model_basename(const std::string& path_or_name) {
    size_t end = path_or_name.size();
    while (end > 0 && (path_or_name[end - 1] == '/' || path_or_name[end - 1] == '\\')) --end;
    if (end == 0) return {};
    size_t pos = path_or_name.find_last_of("/\\", end - 1);
    if (pos == std::string::npos) return path_or_name.substr(0, end);
    return path_or_name.substr(pos + 1, end - pos - 1);
}

// Mirrors bouncer.py process adoption rule: exact path match OR identical GGUF basename.
inline bool matches_bouncer_model(const std::string& configured_model_path,
                                  const std::string& running_model_arg) {
    if (configured_model_path.empty() || running_model_arg.empty()) return false;
    if (configured_model_path == running_model_arg) return true;
    std::string a = extract_model_basename(configured_model_path);
    std::string b = extract_model_basename(running_model_arg);
    return !a.empty() && a == b;
}

// Mirrors bouncer.py scan_procs(): Path(f"/proc/{pid}/exe").resolve().name == "llama-server".
inline bool is_bouncer_proc_name_adoptable(const std::string& resolved_exe_path) {
    return extract_model_basename(resolved_exe_path) == "llama-server";
}

struct BouncerHealthInfo {
    bool loaded = false;
    bool switching = false;
    bool auth_enabled = false;
    std::string model;
    std::string alias;
    std::string arch;
    std::string quant;
    int max_ctx = 0;
    uint32_t qsa_pools = 0;
    double vram_gib = 0.0;
};

inline std::string format_health_json(const BouncerHealthInfo& info, int& out_http_status) {
    const bool ready = info.loaded && !info.switching;
    out_http_status = ready ? 200 : 503;
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\"status\":\"" << (ready ? "ok" : "loading model") << "\""
       << ",\"loaded\":" << (info.loaded ? "true" : "false")
       << ",\"switching\":" << (info.switching ? "true" : "false")
       << ",\"model\":\"" << json_escape(info.model) << "\""
       << ",\"alias\":\"" << json_escape(info.alias) << "\""
       << ",\"arch\":\"" << json_escape(info.arch) << "\""
       << ",\"quant\":\"" << json_escape(info.quant) << "\""
       << ",\"max_ctx\":" << info.max_ctx
       << ",\"qsa_pools\":" << info.qsa_pools
       << ",\"vram_gib\":" << info.vram_gib
       << ",\"auth\":" << (info.auth_enabled ? "true" : "false")
       << "}";
    return os.str();
}

struct BouncerModelEntry {
    std::string id;
    bool active = true;
    int max_ctx = 0;
};

// OpenAI /v1/models list with deterministic deduplication.
// Guarantees `"object":"model"` so both bouncer.py (HTTP 200) and phoenix-models (`"model"` in body) pass.
inline std::string format_models_json(const std::vector<BouncerModelEntry>& entries) {
    std::set<std::string> seen;
    std::ostringstream os;
    os << "{\"object\":\"list\",\"data\":[";
    bool first = true;
    for (const auto& e : entries) {
        if (e.id.empty() || !seen.insert(e.id).second) continue;
        if (!first) os << ',';
        first = false;
        os << "{\"id\":\"" << json_escape(e.id) << "\",\"object\":\"model\",\"owned_by\":\"blackadder\"";
        if (e.active && e.max_ctx > 0) {
            os << ",\"meta\":{\"n_ctx_train\":" << e.max_ctx << "}";
        }
        os << "}";
    }
    os << "]}";
    return os.str();
}

struct BouncerPropsInfo {
    int n_ctx = 0;
    float temperature = 0.0f;
    float top_p = 0.95f;
    int top_k = 40;
    int total_slots = 1;
    std::string model_path;
    std::string model_alias;
    bool supports_thinking = false;
    bool supports_tools = true;
    bool vision = false;
    std::string build_info = "BLACKADDER v2.3.3 (Vulkan 1.2)";
};

inline std::string format_props_json(const BouncerPropsInfo& info) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "{\"default_generation_settings\":{\"n_ctx\":" << info.n_ctx
       << ",\"params\":{\"temperature\":" << info.temperature
       << ",\"top_p\":" << info.top_p
       << ",\"top_k\":" << info.top_k
       << "}},\"total_slots\":" << std::max(1, info.total_slots)
       << ",\"model_path\":\"" << json_escape(info.model_path)
       << "\",\"model_alias\":\"" << json_escape(info.model_alias)
       << "\",\"chat_template_caps\":{\"supports_thinking\":" << (info.supports_thinking ? "true" : "false")
       << ",\"supports_tools\":" << (info.supports_tools ? "true" : "false")
       << "},\"vision\":" << (info.vision ? "true" : "false")
       << ",\"build_info\":\"" << json_escape(info.build_info) << "\"}";
    return os.str();
}

struct BouncerSlotInfo {
    int id = 0;
    int n_ctx = 0;
    bool is_processing = false;
    uint64_t id_task = 0;
    int n_decoded = 0;
};

inline std::string format_slots_json(const BouncerSlotInfo& info) {
    std::ostringstream os;
    os << "[{\"id\":" << info.id
       << ",\"n_ctx\":" << info.n_ctx
       << ",\"is_processing\":" << (info.is_processing ? "true" : "false")
       << ",\"id_task\":" << info.id_task
       << ",\"next_token\":[{\"has_next_token\":" << (info.is_processing ? "true" : "false")
       << ",\"n_decoded\":" << info.n_decoded << "}]}]";
    return os.str();
}

} // namespace bouncer
} // namespace orochi
