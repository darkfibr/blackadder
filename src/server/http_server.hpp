#pragma once
// http_server.hpp — OpenAI-compatible HTTP/SSE server, prefix cache, safe hot model switcher, and BLACKADDER v1.1 Web UI
// Based on 1picassoai/orochi (AGPL-3.0). Pure C++17 + Vulkan 1.2 (0% CUDA · 0% Python).
#include "chat_format.hpp"
#include "bouncer_compat.hpp" // [v2.2-bouncer]
#include "dory2_steering.hpp" // [v2.6-dory2-steering]
#include "../chat_ui.hpp"
#include "../decision.hpp"
#include "../dit_image_engine.hpp" // [v2.0-image]
#include "../dit_qwen21_engine.hpp" // [v2.1-qwen-image]
#include "../vk_dense_engine.hpp"
#include "../dit_flux3_engine.hpp" // [v2.2-flux3]

#ifdef _WIN32
using oro_sock_t = SOCKET;
static constexpr oro_sock_t ORO_INVALID_SOCK = INVALID_SOCKET;
static inline void oro_close_sock(oro_sock_t s) { closesocket(s); }
static constexpr int ORO_SEND_FLAGS = 0;
static inline bool oro_client_disconnected(oro_sock_t fd) {
    return (fd == ORO_INVALID_SOCK);
}
static inline bool oro_should_abort_request(oro_sock_t fd) {
    return orochi::bouncer::shutdown_requested() || oro_client_disconnected(fd);
}
static inline void oro_set_recv_timeout(oro_sock_t fd, int ms) {
    DWORD tv = (DWORD)ms;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tv, sizeof(tv));
}
#else
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using oro_sock_t = int;
static constexpr oro_sock_t ORO_INVALID_SOCK = -1;
static inline void oro_close_sock(oro_sock_t s) { close(s); }
static constexpr int ORO_SEND_FLAGS = MSG_NOSIGNAL;
static inline bool oro_client_disconnected(oro_sock_t fd) {
    if (fd == ORO_INVALID_SOCK) return true;
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
#ifdef POLLRDHUP
    pfd.events |= POLLRDHUP;
#endif
    pfd.revents = 0;
    int pr = ::poll(&pfd, 1, 0);
    if (pr < 0) {
        return (errno != EINTR);
    }
    if (pr > 0) {
        short dead_mask = POLLERR | POLLHUP | POLLNVAL;
#ifdef POLLRDHUP
        dead_mask |= POLLRDHUP;
#endif
        if (pfd.revents & dead_mask) return true;
        if (pfd.revents & POLLIN) {
            char b = 0;
            ssize_t r = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
            if (r == 0) return true;
            if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
        }
    }
    return false;
}
static inline bool oro_should_abort_request(oro_sock_t fd) {
    return orochi::bouncer::shutdown_requested() || oro_client_disconnected(fd);
}
static inline void oro_set_recv_timeout(oro_sock_t fd, int ms) {
    timeval tv{};
    tv.tv_sec = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace orochi {

namespace fs = std::filesystem;

static constexpr size_t ORO_MAX_HDR_BYTES  = 65536ULL;
static constexpr size_t ORO_MAX_BODY_BYTES = 16ULL * 1024ULL * 1024ULL; // 16 MiB cap (supports attached files)
static constexpr size_t ORO_MAX_SCAN_MODELS = 256ULL;

struct HttpServerConfig {
    std::string host = "0.0.0.0";
    int port = 8080;
    std::string alias;
    std::string api_key;
    bool has_default_temp = false;
    float default_temp = 0.0f;
    bool has_default_top_p = false;
    float default_top_p = 0.95f;
    bool has_default_top_k = false;
    int default_top_k = 40;
    bool has_default_min_p = false;
    float default_min_p = 0.05f;
    bool has_default_rep_pen = false;
    float default_rep_pen = 1.0f;
    bool has_default_pres_pen = false;
    float default_pres_pen = 0.0f;
    bool has_default_think = false;
    bool default_think = false;
    bool has_default_think_budget = false;    // [v2.7-dory2-deploy] unset => 2048 default on Dory2 when thinking
    int  default_think_budget = 0;            // [v2.6-dory2-steering] 0 = unlimited; >0 forces </think> after N tokens
    bool has_default_think_loop_exit = false; // [v2.6-dory2-steering] unset => auto-enabled on Dory2 models
    bool default_think_loop_exit = false;     // [v2.6-dory2-steering]
    bool dory_auto_loops = false;             // [v2.6-dory2-steering] map reasoning_effort low/med/high -> K=1/2/4
    std::string display_name;
    std::string initial_model_spec;
    std::string models_dir; // optional explicit --models-dir / OROCHI_MODELS_DIR override
    std::string loras_dir;  // [v2.2-lora-api] optional explicit --loras-dir / OROCHI_LORAS_DIR override
    int ctx = 0;
    int threads = 8;
    bool use_cache = true;
    int gpu_idx = -1;
    bool ngram_spec = false;
    std::vector<std::string> lora_specs; // [v1.2-platform]
    std::string mmproj_path;             // [v2.0-vision]
    int  mtp_draft_max = 2;              // [v1.2-mtp]
    bool no_mtp = false;                 // [v1.2-mtp]
    std::string dit_path, vae_path, te_path; // [v2.0-image]
};

struct SamplerInputs {
    bool has_req_temp = false;     double req_temp = 0.0;
    bool has_req_top_p = false;    double req_top_p = 0.0;
    bool has_req_top_k = false;    int    req_top_k = 0;
    bool has_req_min_p = false;    double req_min_p = 0.0;
    bool has_req_rep_pen = false;  double req_rep_pen = 1.0;
    bool has_req_pres_pen = false; double req_pres_pen = 0.0;
};

struct ResolvedSampler {
    float temp = 0.6f;
    float top_p = 0.95f;
    int   top_k = 40;
    float min_p = 0.05f;
    float rep_pen = 1.0f;
    float pres_pen = 0.0f;
};

// Fallback order: per-request JSON -> CLI server flag (HttpServerConfig) -> GGUF model.cfg.default_* -> sane defaults.
static inline ResolvedSampler resolve_sampler_params(const SamplerInputs& in,
                                                     const HttpServerConfig& cfg,
                                                     const ModelConfig& mcfg) {
    ResolvedSampler out;
    const double t = in.has_req_temp ? in.req_temp
                   : (cfg.has_default_temp ? (double)cfg.default_temp
                   : (mcfg.default_temp > 0.0f ? (double)mcfg.default_temp : 0.6));
    const double tp = in.has_req_top_p ? in.req_top_p
                    : (cfg.has_default_top_p ? (double)cfg.default_top_p
                    : (mcfg.default_top_p > 0.0f ? (double)mcfg.default_top_p : 0.95));
    const int tk = in.has_req_top_k ? in.req_top_k
                 : (cfg.has_default_top_k ? cfg.default_top_k
                 : (mcfg.default_top_k > 0 ? mcfg.default_top_k : 40));
    const double mp = in.has_req_min_p ? in.req_min_p
                    : (cfg.has_default_min_p ? (double)cfg.default_min_p : 0.05);
    const double rp = in.has_req_rep_pen ? in.req_rep_pen
                    : (cfg.has_default_rep_pen ? (double)cfg.default_rep_pen : 1.0);
    const double pp = in.has_req_pres_pen ? in.req_pres_pen
                    : (cfg.has_default_pres_pen ? (double)cfg.default_pres_pen : 0.0);

    out.temp     = (float)std::max(0.0, std::min(2.5, t));
    out.top_p    = (float)std::max(0.01, std::min(1.0, tp));
    out.top_k    = std::max(1, std::min(2048, tk));
    out.min_p    = (float)std::max(0.0, std::min(1.0, mp));
    out.rep_pen  = (float)std::max(1.0, std::min(2.0, rp));
    out.pres_pen = (float)std::max(0.0, std::min(2.0, pp));
    return out;
}

static const char* http_reason(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "OK";
    }
}

static std::string iso_now_utc() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tmv{};
#ifdef _WIN32
    gmtime_s(&tmv, &tt);
#else
    gmtime_r(&tt, &tmv);
#endif
    char buf[80];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                  tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday,
                  tmv.tm_hour, tmv.tm_min, tmv.tm_sec);
    return buf;
}

static bool resolve_host_ipv4(const std::string& host, in_addr& out_addr) {
    if (host.empty() || host == "0.0.0.0" || host == "*") {
        out_addr.s_addr = htonl(INADDR_ANY);
        return true;
    }
    if (host == "localhost") {
        out_addr.s_addr = htonl(INADDR_LOOPBACK);
        return true;
    }
    return inet_pton(AF_INET, host.c_str(), &out_addr) == 1;
}

static std::string extract_http_header(const std::string& hdrs_raw, const std::string& hdrs_low, const std::string& name_low) {
    std::string pat = "\r\n" + name_low + ":";
    size_t p = hdrs_low.find(pat);
    if (p == std::string::npos) return "";
    size_t v0 = p + pat.size();
    while (v0 < hdrs_raw.size() && (hdrs_raw[v0] == ' ' || hdrs_raw[v0] == '\t')) ++v0;
    size_t v1 = hdrs_raw.find("\r\n", v0);
    if (v1 == std::string::npos) v1 = hdrs_raw.size();
    while (v1 > v0 && (hdrs_raw[v1 - 1] == ' ' || hdrs_raw[v1 - 1] == '\t')) --v1;
    return hdrs_raw.substr(v0, v1 - v0);
}

static bool check_api_key_auth(const std::string& hdrs_raw, const std::string& hdrs_low, const std::string& expected_key) {
    if (expected_key.empty()) return true;
    std::string auth = extract_http_header(hdrs_raw, hdrs_low, "authorization");
    if (auth.size() >= 7) {
        std::string pfx = auth.substr(0, 7);
        for (char& c : pfx) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        if (pfx == "bearer ") {
            std::string tok = trim_ws(auth.substr(7));
            if (constant_time_eq(tok, expected_key)) return true;
        }
    }
    std::string xk = extract_http_header(hdrs_raw, hdrs_low, "x-api-key");
    if (!xk.empty() && constant_time_eq(xk, expected_key)) return true;
    return false;
}

static std::string ollama_fake_digest(const std::string& id, double size_gib) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : id) { h ^= c; h *= 1099511628211ULL; }
    char buf[80];
    std::snprintf(buf, sizeof(buf), "sha256:%016llx%016llx",
                  (unsigned long long)h, (unsigned long long)(size_gib * 1048576.0));
    return buf;
}

static std::string sse_cors_headers() {
    return "Access-Control-Allow-Origin: *\r\n"
           "Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key\r\n"
           "Access-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\n";
}

static bool send_all(oro_sock_t fd, const char* data, size_t len) {
    if (fd == ORO_INVALID_SOCK) return false;
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        int chunk = (int)std::min<size_t>(len - sent, 1 << 20);
        int n = send(fd, data + sent, chunk, ORO_SEND_FLAGS);
        if (n <= 0) return false;
#else
        ssize_t n = send(fd, data + sent, len - sent, ORO_SEND_FLAGS);
        if (n < 0) {
            if (errno == EINTR && !orochi::bouncer::shutdown_requested()) continue;
            return false;
        }
        if (n == 0) return false;
#endif
        sent += (size_t)n;
    }
    return true;
}

enum class CancelKvAction {
    PreserveSwaPrefix,   // dense model, SWA ring slack proven safe: resize kv_tok_ids to start_pos, clear recent_toks
    PreserveCompleted,   // decode stopped between complete forward steps, non-MM, !partial_abort
    FullResetKeepCkpts,  // prefill abort on recurrent/vault/unsafe-SWA, or partial mid-layer abort
    FullResetDropCkpts,  // multimodal abort (mrope/image slots)
};

static inline CancelKvAction decide_cancel_kv_action(const ModelConfig& cfg,
                                                     const std::vector<uint32_t>& kv_layer_max_slots,
                                                     bool kv_vault_active,
                                                     bool has_mm,
                                                     bool in_prefill,
                                                     bool partial_step_abort,
                                                     size_t start_pos,
                                                     size_t attempted_end) {
    if (has_mm) return CancelKvAction::FullResetDropCkpts;
    if (!in_prefill && !partial_step_abort) {
        return CancelKvAction::PreserveCompleted;
    }
    if (!kv_vault_active &&
        KvVault::is_dense_cancel_swa_safe(cfg, kv_layer_max_slots, start_pos, attempted_end)) {
        return CancelKvAction::PreserveSwaPrefix;
    }
    return CancelKvAction::FullResetKeepCkpts;
}

struct SockCancelProbeCtx {
    oro_sock_t sock = ORO_INVALID_SOCK;
    const std::atomic<bool>* extra_cancel = nullptr;
};

static inline bool sock_cancel_probe_cb(void* ctx) noexcept {
    const auto* c = static_cast<const SockCancelProbeCtx*>(ctx);
    if (!c) return false;
    if (c->extra_cancel && c->extra_cancel->load(std::memory_order_relaxed)) return true;
    return oro_should_abort_request(c->sock);
}

static std::string to_lower_ascii(const std::string& s) {
    std::string o = s;
    for (char& c : o) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return o;
}

static bool ends_with_ascii(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static bool starts_with_ascii(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

static bool has_ctrl_chars(const std::string& s) {
    for (unsigned char c : s) if (c < 0x20 || c == 0x7f) return true;
    return false;
}

static bool has_dotdot_segment(const std::string& raw) {
    size_t i = 0;
    while (i <= raw.size()) {
        size_t j = raw.find_first_of("/\\", i);
        if (j == std::string::npos) j = raw.size();
        if (j - i == 2 && raw[i] == '.' && raw[i + 1] == '.') return true;
        if (j == raw.size()) break;
        i = j + 1;
    }
    return false;
}

static bool is_path_within_root(const fs::path& cand_canon, const fs::path& root_canon) {
    auto ci = cand_canon.begin();
    auto ce = cand_canon.end();
    auto ri = root_canon.begin();
    auto re = root_canon.end();
    for (; ri != re; ++ri, ++ci) {
        if (ci == ce) return false;
        if (*ci != *ri) return false;
    }
    return true;
}

static bool parse_gguf_shard_info(const std::string& fname_low, int& out_part, int& out_total, std::string& out_stem) {
    out_part = 0; out_total = 0; out_stem.clear();
    // Matches "...-00001-of-00002.gguf" (flexible digit length >= 1)
    if (!ends_with_ascii(fname_low, ".gguf")) return false;
    std::string base = fname_low.substr(0, fname_low.size() - 5);
    size_t of_pos = base.rfind("-of-");
    if (of_pos == std::string::npos) return false;
    size_t tot_s = of_pos + 4;
    if (tot_s >= base.size()) return false;
    for (size_t k = tot_s; k < base.size(); ++k) if (!std::isdigit((unsigned char)base[k])) return false;
    size_t part_e = of_pos;
    size_t part_s = part_e;
    while (part_s > 0 && std::isdigit((unsigned char)base[part_s - 1])) --part_s;
    if (part_s == part_e || part_s == 0 || base[part_s - 1] != '-') return false;
    out_part  = std::atoi(base.substr(part_s, part_e - part_s).c_str());
    out_total = std::atoi(base.substr(tot_s).c_str());
    out_stem  = base.substr(0, part_s - 1);
    return (out_part >= 1 && out_total >= 1);
}

static bool is_excluded_gguf_name(const std::string& fname_low, int* out_shards = nullptr) {
    if (!ends_with_ascii(fname_low, ".gguf")) return true;
    if (starts_with_ascii(fname_low, "mmproj") ||
        fname_low.find("-mmproj") != std::string::npos ||
        fname_low.find("_mmproj") != std::string::npos ||
        fname_low.find(".mmproj") != std::string::npos) return true;
    int part = 0, total = 0;
    std::string stem;
    if (parse_gguf_shard_info(fname_low, part, total, stem)) {
        if (part != 1) return true;
        if (out_shards) *out_shards = total;
    } else if (out_shards) {
        *out_shards = 1;
    }
    return false;
}

static uint64_t calc_model_total_bytes(const fs::path& primary_path, int shard_count) {
    std::error_code ec;
    uint64_t tot = fs::file_size(primary_path, ec);
    if (ec) return 0;
    if (shard_count <= 1) return tot;
    std::string p_name = primary_path.filename().string();
    std::string p_low = to_lower_ascii(p_name);
    int part = 0, total = 0;
    std::string stem;
    if (!parse_gguf_shard_info(p_low, part, total, stem)) return tot;
    fs::path dir = primary_path.parent_path();
    for (const auto& entry : fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec)) {
        if (ec) break;
        std::error_code e2;
        if (!entry.is_regular_file(e2) || e2) continue;
        std::string fn_low = to_lower_ascii(entry.path().filename().string());
        int ep = 0, et = 0; std::string estem;
        if (parse_gguf_shard_info(fn_low, ep, et, estem) && estem == stem && ep >= 2) {
            uint64_t fsz = entry.file_size(e2);
            if (!e2) tot += fsz;
        }
    }
    return tot;
}

struct WarmCacheInfo {
    bool warm = false;
    int count = 0;
    std::string label;
    std::string latest_name;
};

static WarmCacheInfo find_warm_cache(const fs::path& primary_path) {
    WarmCacheInfo info;
    std::error_code ec;
    fs::path dir = primary_path.parent_path();
    std::string p_name = primary_path.filename().string();
    std::string pfx_dory = p_name + ".orochi_dory2.v1."; // [v2.7-dory2-cache]
    std::string pfx_v11 = p_name + ".orochi_s4.v11."; // [v1.2-platform]
    std::string pfx_v10 = p_name + ".orochi_s4.v10.";
    std::string pfx_any = p_name + ".orochi_s4.";
    for (const auto& entry : fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec)) {
        if (ec) break;
        std::error_code e2;
        if (!entry.is_regular_file(e2) || e2) continue;
        std::string fn = entry.path().filename().string();
        uint64_t fsz = entry.file_size(e2);
        if (e2 || fsz == 0) continue;
        if (starts_with_ascii(fn, pfx_dory) && ends_with_ascii(fn, ".cache")) {
            info.warm = true;
            info.count++;
            info.label = "dory2.v1.cache";
            info.latest_name = fn;
        } else if (starts_with_ascii(fn, pfx_v11) && ends_with_ascii(fn, ".cache")) {
            info.warm = true;
            info.count++;
            info.label = "v11.cache";
            info.latest_name = fn;
        } else if ((starts_with_ascii(fn, pfx_v10) && ends_with_ascii(fn, ".cache")) ||
                   (starts_with_ascii(fn, p_name) && ends_with_ascii(fn, ".v10.cache"))) {
            info.warm = true;
            info.count++;
            info.label = "v10.cache";
            info.latest_name = fn;
        } else if (!info.warm && starts_with_ascii(fn, pfx_any) && ends_with_ascii(fn, ".cache")) {
            info.warm = true;
            info.count++;
            info.label = "cache";
            info.latest_name = fn;
        }
    }
    return info;
}

static fs::path derive_models_root(const std::string& model_spec, const std::string& explicit_dir) {
    std::error_code ec;
    if (!explicit_dir.empty()) {
        fs::path c = fs::canonical(fs::path(explicit_dir), ec);
        if (!ec && fs::is_directory(c, ec) && !ec) return c;
        fprintf(stderr, "[OROCHI WARN] --models-dir '%s' is invalid; falling back to model parent directory.\n",
                explicit_dir.c_str());
    }
    if (!model_spec.empty()) {
        fs::path p = fs::canonical(fs::path(model_spec), ec);
        if (!ec) {
            fs::path p1 = fs::is_regular_file(p, ec) ? p.parent_path() : p.parent_path();
            auto fname_low = [](const fs::path& x) { return to_lower_ascii(x.filename().string()); };
            if (fname_low(p1) == "models") return p1;
            fs::path p2 = p1.parent_path();
            if (!p2.empty() && p2 != p1 && fname_low(p2) == "models") return p2;
            fs::path p3 = p2.parent_path();
            if (!p3.empty() && p3 != p2 && fname_low(p3) == "models") return p3;
            return p1;
        }
    }
    return fs::current_path(ec);
}

struct ScannedModel {
    std::string id;          // relative POSIX path inside allowed models_root
    std::string name;        // basename
    std::string group;       // subdir group ("." for root)
    std::string canon_path;
    double size_gib = 0.0;
    int shard_count = 1;
    bool warm_cache = false;
    std::string cache_label;
    std::string cache_file;
    int cache_count = 0;
    bool active = false;
};

static std::string path_to_posix_rel(const fs::path& canon, const fs::path& root) {
    std::error_code ec;
    fs::path rel = fs::relative(canon, root, ec);
    if (ec || rel.empty()) return canon.filename().string();
    return rel.generic_string();
}

static std::vector<ScannedModel> scan_models_dir(const fs::path& root_canon, const fs::path& current_canon) {
    std::vector<ScannedModel> out;
    if (root_canon.empty()) return out;
    std::set<std::string> seen;

    auto walk = [&](auto&& self, const fs::path& dir, int depth) -> void {
        if (out.size() >= ORO_MAX_SCAN_MODELS) return;
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec)) {
            if (ec || out.size() >= ORO_MAX_SCAN_MODELS) break;
            std::error_code e2;
            fs::file_status lst = entry.symlink_status(e2);
            if (e2) continue;
            if (fs::is_directory(lst)) {
                if (fs::is_symlink(lst)) continue; // never recurse through symlinks
                if (depth < 2) {
                    std::string dname = entry.path().filename().string();
                    if (!dname.empty() && dname[0] == '.') continue;
                    self(self, entry.path(), depth + 1);
                }
                continue;
            }
            if (!fs::is_regular_file(lst) && !fs::is_symlink(lst)) continue;
            std::string fn = entry.path().filename().string();
            int shard_cnt = 1;
            if (is_excluded_gguf_name(to_lower_ascii(fn), &shard_cnt)) continue;
            fs::path canon = fs::canonical(entry.path(), e2);
            if (e2 || !fs::is_regular_file(canon, e2) || e2) continue;
            if (!is_path_within_root(canon, root_canon)) continue;
            // Also re-check canonical target filename (defends against symlink named foo.gguf -> bar-00002-of-00002.gguf or mmproj)
            int c_shards = 1;
            if (is_excluded_gguf_name(to_lower_ascii(canon.filename().string()), &c_shards)) continue;
            std::string cs = canon.string();
            if (!seen.insert(cs).second) continue;

            ScannedModel m;
            m.canon_path = cs;
            m.id = path_to_posix_rel(canon, root_canon);
            m.name = canon.filename().string();
            fs::path rel_parent = fs::path(m.id).parent_path();
            m.group = rel_parent.empty() ? "root" : rel_parent.generic_string();
            m.shard_count = std::max(shard_cnt, c_shards);
            uint64_t total_b = calc_model_total_bytes(canon, m.shard_count);
            m.size_gib = (double)total_b / 1073741824.0;
            WarmCacheInfo wc = find_warm_cache(canon);
            m.warm_cache = wc.warm;
            m.cache_label = wc.label;
            m.cache_file = wc.latest_name;
            m.cache_count = wc.count;
            m.active = (!current_canon.empty() && canon == current_canon);
            out.push_back(std::move(m));
        }
    };
    walk(walk, root_canon, 0);
    std::sort(out.begin(), out.end(), [](const ScannedModel& a, const ScannedModel& b) {
        if (a.active != b.active) return a.active > b.active;
        if (a.group != b.group) return a.group < b.group;
        return a.name < b.name;
    });
    return out;
}

static bool validate_switch_target(const fs::path& root_canon, const std::string& req_id,
                                   const std::string& req_path, fs::path& out_canon, std::string& out_err) {
    if (root_canon.empty()) { out_err = "Models root unavailable"; return false; }
    fs::path candidate;
    if (!req_id.empty()) {
        if (req_id.size() > 4096 || has_ctrl_chars(req_id) || has_dotdot_segment(req_id) ||
            req_id.find('\\') != std::string::npos || req_id[0] == '/') {
            out_err = "Rejected invalid model id";
            return false;
        }
        fs::path rel(req_id);
        if (rel.is_absolute()) { out_err = "Model id must be relative"; return false; }
        candidate = root_canon / rel;
    } else if (!req_path.empty()) {
        if (req_path.size() > 4096 || has_ctrl_chars(req_path) || has_dotdot_segment(req_path)) {
            out_err = "Rejected invalid model path";
            return false;
        }
        fs::path abs(req_path);
        if (!abs.is_absolute()) { out_err = "Model path must be absolute"; return false; }
        candidate = abs;
    } else {
        out_err = "Missing 'id' or 'path' field";
        return false;
    }

    std::error_code ec;
    fs::path canon = fs::canonical(candidate, ec);
    if (ec || !fs::is_regular_file(canon, ec) || ec) {
        out_err = "Model file rejected or unavailable";
        return false;
    }
    if (!is_path_within_root(canon, root_canon)) {
        out_err = "Model path outside allowed models root";
        return false;
    }
    if (is_excluded_gguf_name(to_lower_ascii(canon.filename().string()))) {
        out_err = "Target must be a primary .gguf model file";
        return false;
    }
    out_canon = canon;
    return true;
}

static std::string make_display_name(const std::string& spec, const fs::path& models_root) {
    std::error_code ec;
    fs::path canon = fs::canonical(fs::path(spec), ec);
    if (!ec && !models_root.empty() && is_path_within_root(canon, models_root)) {
        return path_to_posix_rel(canon, models_root);
    }
    std::string disp = spec;
    if (disp.find("/models/") != std::string::npos) {
        disp = disp.substr(disp.rfind("/models/") + 8);
        bool is_gguf_file = (disp.size() > 5 && to_lower_ascii(disp.substr(disp.size() - 5)) == ".gguf");
        if (!is_gguf_file) {
            size_t us = disp.find('_');
            if (us != std::string::npos) disp[us] = '/';
        }
    }
    return disp;
}

// =========================================================================
// [v2.2-lora-api] Universal LoRA Catalog, Safe Resolution & Request Parsing
// =========================================================================

static constexpr size_t ORO_MAX_SCAN_LORAS    = 256ULL;
static constexpr size_t ORO_MAX_REQUEST_LORAS = 16ULL;

struct ActiveLoraInfo {
    std::string name;
    float scale = 1.0f;
};

struct LoraRequestSpec {
    std::string name;
    float scale = 1.0f;
};

struct HttpLoraItem {
    std::string name;
    std::string format = "unknown";
    std::string arch   = "unknown";
    std::string algo   = "unknown";
    int         rank   = 0;
    float       alpha  = 0.0f;
    uint64_t    bytes  = 0;
    size_t      n_tensors = 0;
    bool        valid  = false;
};

static inline std::string format_lora_scale_compact(float scale) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.4f", (double)scale);
    std::string s = buf;
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    if (s == "-0") s = "0";
    return s;
}

static inline ActiveLoraInfo sanitize_lora_spec_info(const std::string& raw_spec, const fs::path& loras_root) {
    lora::LoraSpec sp;
    if (!lora::parse_lora_spec(raw_spec, sp)) {
        return ActiveLoraInfo{"", 1.0f};
    }
    std::string disp;
    std::error_code ec;
    fs::path p(sp.path);
    fs::path canon = fs::canonical(p, ec);
    if (!ec && !loras_root.empty() && is_path_within_root(canon, loras_root) && canon != loras_root) {
        disp = path_to_posix_rel(canon, loras_root);
    } else {
        fs::path fn = p.filename();
        if (fn.empty() && p.has_parent_path()) fn = p.parent_path().filename();
        disp = fn.string();
    }
    return ActiveLoraInfo{disp, sp.scale};
}

static inline std::string format_active_lora_display(const ActiveLoraInfo& info) {
    if (std::fabs(info.scale - 1.0f) <= 1e-5f) return info.name;
    return info.name + ":" + format_lora_scale_compact(info.scale);
}

static inline std::string format_active_loras_json_array(const std::vector<ActiveLoraInfo>& loras) {
    std::ostringstream os;
    os << '[';
    for (size_t i = 0; i < loras.size(); ++i) {
        if (i > 0) os << ',';
        os << "{\"name\":\"" << json_escape(loras[i].name)
           << "\",\"scale\":" << format_lora_scale_compact(loras[i].scale) << '}';
    }
    os << ']';
    return os.str();
}

static inline fs::path resolve_loras_root_dir(const std::string& explicit_dir) {
    if (explicit_dir.empty()) return {};
    std::error_code ec;
    fs::path c = fs::canonical(fs::path(explicit_dir), ec);
    if (!ec && fs::is_directory(c, ec) && !ec) return c;
    fprintf(stderr, "[OROCHI WARN] --loras-dir '%s' is invalid or unavailable; LoRA catalog disabled.\n",
            explicit_dir.c_str());
    return {};
}

static inline bool is_valid_lora_filename_ext(const std::string& fname) {
    std::string low = to_lower_ascii(fname);
    return ends_with_ascii(low, ".safetensors") || ends_with_ascii(low, ".gguf");
}

static inline bool check_lora_name_syntax_strict(const std::string& name, std::string& out_err, bool& out_forbidden) {
    out_forbidden = false;
    if (name.empty()) {
        out_err = "LoRA name cannot be empty";
        return false;
    }
    if (name.size() > 512 || has_ctrl_chars(name) || name.find('\0') != std::string::npos ||
        name[0] == '.' || name[0] == '/' || name[0] == '~' ||
        name.find('/') != std::string::npos || name.find('\\') != std::string::npos ||
        name.find(':') != std::string::npos || has_dotdot_segment(name)) {
        out_err = "Rejected invalid or unsafe LoRA name";
        out_forbidden = true;
        return false;
    }
    return true;
}

#ifndef OROCHI_LORA_META_API
namespace http_lora_fallback {

static inline bool parse_shape_first_two(const std::string& obj, int64_t& d0, int64_t& d1) {
    d0 = 0; d1 = 0;
    size_t vp = 0;
    if (!cf_find_top_level_key(obj, "shape", vp)) return false;
    cf_skip_ws(obj, vp);
    if (vp >= obj.size() || obj[vp] != '[') return false;
    ++vp;
    auto read_i64 = [&](int64_t& out) -> bool {
        cf_skip_ws(obj, vp);
        if (vp >= obj.size() || !std::isdigit((unsigned char)obj[vp])) return false;
        char* ep = nullptr;
        long long v = std::strtoll(obj.c_str() + vp, &ep, 10);
        if (ep == obj.c_str() + vp || v < 0) return false;
        out = (int64_t)v;
        vp = (size_t)(ep - obj.c_str());
        return true;
    };
    if (!read_i64(d0)) return false;
    cf_skip_ws(obj, vp);
    if (vp < obj.size() && obj[vp] == ',') {
        ++vp;
        read_i64(d1);
    }
    return true;
}

static inline std::string detect_arch_from_key(const std::string& k) {
    if (k.find("content_mode_blocks.") != std::string::npos || k.find("single_stream_modulations.") != std::string::npos ||
        k.find("image_blocks.") != std::string::npos || k.find("txt_blocks.") != std::string::npos ||
        k.find("image_cond") != std::string::npos || k.find("ref_time_in") != std::string::npos ||
        k.find("early_stream") != std::string::npos) return "flux3";
    if (k.find("transformer_blocks.") != std::string::npos &&
        (k.find("img_mlp") != std::string::npos || k.find("txt_mlp") != std::string::npos ||
         k.find("img_mod") != std::string::npos || k.find("add_k_proj") != std::string::npos)) return "qwen21";
    if (k.find("context_refiner") != std::string::npos || k.find("noise_refiner") != std::string::npos ||
        (k.find("layers.") != std::string::npos && k.find("adaLN_modulation") != std::string::npos)) return "z_image";
    if (k.find("decoder.layers.") != std::string::npos || k.find("acestep") != std::string::npos) return "acestep";
    if (k.find("double_blocks.") != std::string::npos || k.find("single_blocks.") != std::string::npos) return "flux3";
    if (k.find("model.layers.") != std::string::npos || k.find("base_model.model.") != std::string::npos ||
        starts_with_ascii(k, "blk.")) return "llm";
    return "";
}

static inline HttpLoraItem inspect_lora_file(const fs::path& target_canon, const std::string& disp_name) {
    HttpLoraItem item;
    item.name = disp_name;
    std::error_code ec;
    fs::path st_path = target_canon;
    fs::path cfg_path;
    bool is_peft_dir = false;
    if (fs::is_directory(target_canon, ec) && !ec) {
        st_path = target_canon / "adapter_model.safetensors";
        if (!fs::is_regular_file(st_path, ec) || ec) return item;
        is_peft_dir = true;
        fs::path cp = target_canon / "adapter_config.json";
        if (fs::is_regular_file(cp, ec) && !ec) cfg_path = cp;
    }
    if (!fs::is_regular_file(st_path, ec) || ec) return item;
    item.bytes = fs::file_size(st_path, ec);
    if (ec) item.bytes = 0;

    std::string fn_low = to_lower_ascii(st_path.filename().string());
    if (ends_with_ascii(fn_low, ".gguf")) {
        item.format = "gguf";
        gguf::GgufIndex idx;
        if (!gguf::parse_single_gguf_header(st_path.string(), 0, false, idx)) return item;
        item.n_tensors = idx.tensors.size();
        bool has_adapter = (idx.get_s("general.type") == "adapter");
        bool has_dora = false;
        int rep_rank = 0;
        std::string arch = idx.get_s("general.architecture");
        for (const auto& kv : idx.tensors) {
            const std::string& tn = kv.first;
            const auto& ti = kv.second;
            if (ends_with_ascii(tn, ".lora_a")) {
                has_adapter = true;
                if (rep_rank == 0 && ti.ndims >= 2) rep_rank = (int)ti.dims[1];
            } else if (ends_with_ascii(tn, ".lora_b")) {
                has_adapter = true;
                if (rep_rank == 0 && ti.ndims >= 2) rep_rank = (int)ti.dims[0];
            } else if (ends_with_ascii(tn, ".lora_A.weight") || ends_with_ascii(tn, ".lora_B.weight")) {
                has_adapter = true;
                if (rep_rank == 0 && ti.ndims >= 2) rep_rank = (int)std::min(ti.dims[0], ti.dims[1]);
            } else if (tn.find("dora") != std::string::npos || tn.find("lora_magnitude") != std::string::npos) {
                has_dora = true;
            }
            if (arch.empty()) {
                std::string da = detect_arch_from_key(tn);
                if (!da.empty()) arch = da;
            }
        }
        if (!has_adapter || item.n_tensors == 0) return item;
        item.algo  = has_dora ? "dora" : "lora";
        item.rank  = rep_rank;
        item.alpha = (float)idx.get_f("adapter.lora.alpha", (double)rep_rank);
        std::string al = to_lower_ascii(arch);
        if (al == "llama" || al == "qwen2" || al == "qwen3" || al == "qwen35" || al == "qwen35moe" ||
            al == "qwen3moe" || al == "gemma2" || al == "gemma3" || al == "gemma4" || al == "mistral" || al == "llm" ||
            al == "nemotron_h" || al == "nemotron_h_moe") {
            item.arch = "llm";
        } else if (!arch.empty()) {
            item.arch = al;
        } else {
            item.arch = "llm";
        }
        item.valid = true;
        return item;
    }

    if (ends_with_ascii(fn_low, ".safetensors")) {
        item.format = is_peft_dir ? "peft-dir" : "safetensors";
        FILE* f = std::fopen(st_path.string().c_str(), "rb");
        if (!f) return item;
        uint8_t lb[8]{};
        if (std::fread(lb, 1, 8, f) != 8) { std::fclose(f); return item; }
        uint64_t hlen = 0;
        for (int i = 0; i < 8; ++i) hlen |= (uint64_t)lb[i] << (8 * i);
        if (hlen < 2 || hlen > (16ULL << 20)) { std::fclose(f); return item; }
        std::string hdr((size_t)hlen, '\0');
        if (std::fread(hdr.data(), 1, (size_t)hlen, f) != (size_t)hlen) { std::fclose(f); return item; }
        std::fclose(f);

        size_t p = 0;
        cf_skip_ws(hdr, p);
        if (p >= hdr.size() || hdr[p] != '{') return item;
        ++p;
        bool has_lora = false, has_dora = false, has_loha = false, has_lokr = false, has_diff = false;
        int rep_rank = 0;
        float rep_alpha = 0.0f;
        std::string arch;
        while (p < hdr.size()) {
            cf_skip_ws(hdr, p);
            if (p >= hdr.size() || hdr[p] == '}') break;
            std::string key;
            if (!BpeTokenizer::parse_json_str(hdr, p, key)) break;
            cf_skip_ws(hdr, p);
            if (p >= hdr.size() || hdr[p] != ':') break;
            ++p;
            cf_skip_ws(hdr, p);
            size_t vs = p;
            if (!cf_skip_json_value(hdr, p)) break;
            size_t ve = p;
            if (key == "__metadata__") {
                std::string meta_obj = hdr.substr(vs, ve - vs);
                double ma = 0.0;
                if (parse_json_double_field(meta_obj, "ss_network_alpha", ma) && std::isfinite(ma) && ma > 0.0)
                    rep_alpha = (float)ma;
                double mr = 0.0;
                if (rep_rank == 0 && parse_json_double_field(meta_obj, "ss_network_dim", mr) && std::isfinite(mr) && mr > 0.0)
                    rep_rank = (int)std::llround(mr);
                std::string ml = to_lower_ascii(meta_obj);
                if (arch.empty()) {
                    if (ml.find("flux3") != std::string::npos || ml.find("klein") != std::string::npos) arch = "flux3";
                    else if (ml.find("qwen-image") != std::string::npos || ml.find("qwen21") != std::string::npos) arch = "qwen21";
                    else if (ml.find("z-image") != std::string::npos || ml.find("z_image") != std::string::npos) arch = "z_image";
                }
            } else {
                item.n_tensors++;
                if (key.find(".hada_w1_a") != std::string::npos || key.find(".hada_w2_a") != std::string::npos) {
                    has_loha = true;
                    if (rep_rank == 0) {
                        int64_t d0 = 0, d1 = 0;
                        if (parse_shape_first_two(hdr.substr(vs, ve - vs), d0, d1) && d0 > 0 && d1 > 0)
                            rep_rank = (int)std::min(d0, d1);
                    }
                } else if (key.find(".lokr_w1") != std::string::npos || key.find(".lokr_w2") != std::string::npos) {
                    has_lokr = true;
                    if (rep_rank == 0 && (key.find(".lokr_w2_b") != std::string::npos || key.find(".lokr_w1_b") != std::string::npos)) {
                        int64_t d0 = 0, d1 = 0;
                        if (parse_shape_first_two(hdr.substr(vs, ve - vs), d0, d1) && d0 > 0 && d1 > 0)
                            rep_rank = (int)std::min(d0, d1);
                    }
                } else if (key.find(".dora_scale") != std::string::npos || key.find(".lora_magnitude_vector") != std::string::npos) {
                    has_dora = true;
                } else if (key.find(".lora_A") != std::string::npos || key.find(".lora_down") != std::string::npos ||
                           key.find(".lora.down") != std::string::npos || key.find(".lora_B") != std::string::npos ||
                           key.find(".lora_up") != std::string::npos || key.find(".lora.up") != std::string::npos) {
                    has_lora = true;
                    if (rep_rank == 0) {
                        int64_t d0 = 0, d1 = 0;
                        if (parse_shape_first_two(hdr.substr(vs, ve - vs), d0, d1)) {
                            if (key.find(".lora_A") != std::string::npos || key.find(".lora_down") != std::string::npos ||
                                key.find(".lora.down") != std::string::npos) {
                                if (d0 > 0) rep_rank = (int)d0;
                            } else if (d1 > 0) {
                                rep_rank = (int)d1;
                            }
                        }
                    }
                } else if (ends_with_ascii(key, ".diff") || ends_with_ascii(key, ".diff_b")) {
                    has_diff = true;
                }
                if (arch.empty()) {
                    std::string da = detect_arch_from_key(key);
                    if (!da.empty()) arch = da;
                }
            }
            cf_skip_ws(hdr, p);
            if (p < hdr.size() && hdr[p] == ',') ++p;
        }
        if (!cfg_path.empty()) {
            std::string cfg_js = lora::detail::read_text_file(cfg_path.string());
            if (!cfg_js.empty()) {
                double cr = 0.0, ca = 0.0;
                if (rep_rank == 0 && parse_json_double_field(cfg_js, "r", cr) && cr > 0.0) rep_rank = (int)std::llround(cr);
                if (rep_alpha <= 0.0f && parse_json_double_field(cfg_js, "lora_alpha", ca) && ca > 0.0) rep_alpha = (float)ca;
            }
        }
        bool any_adapter = has_lora || has_dora || has_loha || has_lokr || has_diff;
        if (!any_adapter || item.n_tensors == 0) return item;
        int algo_kinds = (has_loha ? 1 : 0) + (has_lokr ? 1 : 0) + (has_diff ? 1 : 0) + ((has_lora || has_dora) ? 1 : 0);
        if (algo_kinds > 1) item.algo = "mixed";
        else if (has_loha) item.algo = "loha";
        else if (has_lokr) item.algo = "lokr";
        else if (has_dora) item.algo = "dora";
        else if (has_lora) item.algo = "lora";
        else item.algo = "diff";
        item.rank  = rep_rank;
        item.alpha = (rep_alpha > 0.0f) ? rep_alpha : (float)rep_rank;
        item.arch  = arch.empty() ? "unknown" : arch;
        item.valid = true;
        return item;
    }
    return item;
}

static inline std::vector<HttpLoraItem> scan_loras_dir(const fs::path& root_canon) {
    std::vector<HttpLoraItem> out;
    if (root_canon.empty()) return out;
    std::error_code ec;
    std::set<std::string> seen;
    for (const auto& entry : fs::directory_iterator(root_canon, fs::directory_options::skip_permission_denied, ec)) {
        if (ec || out.size() >= ORO_MAX_SCAN_LORAS) break;
        std::error_code e2;
        fs::file_status lst = entry.symlink_status(e2);
        if (e2) continue;
        std::string fn = entry.path().filename().string();
        if (fn.empty() || fn[0] == '.') continue;
        fs::path canon = fs::canonical(entry.path(), e2);
        if (e2 || !is_path_within_root(canon, root_canon) || canon == root_canon) continue;

        if (fs::is_directory(canon, e2) && !e2) {
            if (fs::is_symlink(lst)) continue; // never traverse symlinked dirs
            fs::path st = canon / "adapter_model.safetensors";
            fs::path st_canon = fs::canonical(st, e2);
            if (e2 || !fs::is_regular_file(st_canon, e2) || e2 || !is_path_within_root(st_canon, root_canon)) continue;
            if (!seen.insert(canon.string()).second) continue;
            HttpLoraItem it = inspect_lora_file(canon, fn);
            if (it.valid) out.push_back(std::move(it));
        } else if (fs::is_regular_file(canon, e2) && !e2) {
            if (!is_valid_lora_filename_ext(fn) || !is_valid_lora_filename_ext(canon.filename().string())) continue;
            if (!seen.insert(canon.string()).second) continue;
            HttpLoraItem it = inspect_lora_file(canon, fn);
            if (it.valid) out.push_back(std::move(it));
        }
    }
    std::sort(out.begin(), out.end(), [](const HttpLoraItem& a, const HttpLoraItem& b) { return a.name < b.name; });
    return out;
}

static inline bool resolve_lora_in_dir(const fs::path& root_canon, const std::string& name, float scale,
                                       std::string& out_resolved_spec, std::string& out_err, bool& out_forbidden) {
    out_resolved_spec.clear();
    out_forbidden = false;
    if (root_canon.empty()) {
        out_err = "Per-request LoRAs disabled (start server with --loras-dir <dir>)";
        return false;
    }
    if (!check_lora_name_syntax_strict(name, out_err, out_forbidden)) return false;
    if (!std::isfinite(scale) || scale < -4.0f || scale > 4.0f) {
        out_err = "LoRA scale must be finite in [-4.0, 4.0]";
        return false;
    }
    fs::path candidate = root_canon / fs::path(name);
    std::error_code ec;
    fs::file_status lst = fs::symlink_status(candidate, ec);
    if (ec || !fs::exists(lst)) {
        out_err = "LoRA not found: " + name;
        return false;
    }
    fs::path canon = fs::canonical(candidate, ec);
    if (ec || !is_path_within_root(canon, root_canon) || canon == root_canon) {
        out_err = "LoRA path escapes --loras-dir";
        out_forbidden = true;
        return false;
    }
    if (fs::is_directory(canon, ec) && !ec) {
        if (fs::is_symlink(lst)) {
            out_err = "Symlinked LoRA directory rejected";
            out_forbidden = true;
            return false;
        }
        fs::path st = canon / "adapter_model.safetensors";
        fs::path st_canon = fs::canonical(st, ec);
        if (ec || !fs::is_regular_file(st_canon, ec) || ec) {
            out_err = "Directory is not a valid PEFT LoRA adapter";
            out_forbidden = true;
            return false;
        }
        if (!is_path_within_root(st_canon, root_canon)) {
            out_err = "PEFT adapter_model.safetensors escapes --loras-dir";
            out_forbidden = true;
            return false;
        }
    } else if (fs::is_regular_file(canon, ec) && !ec) {
        if (!is_valid_lora_filename_ext(name) || !is_valid_lora_filename_ext(canon.filename().string())) {
            out_err = "LoRA file must have .safetensors or .gguf extension";
            out_forbidden = true;
            return false;
        }
    } else {
        out_err = "Unsupported LoRA filesystem entry";
        out_forbidden = true;
        return false;
    }
    out_resolved_spec = (std::fabs(scale - 1.0f) <= 1e-6f)
        ? canon.string()
        : (canon.string() + ":" + format_lora_scale_compact(scale));
    return true;
}

} // namespace http_lora_fallback
#endif // !OROCHI_LORA_META_API

static inline std::vector<HttpLoraItem> scan_loras_catalog(const fs::path& loras_root) {
    if (loras_root.empty()) return {};
#ifdef OROCHI_LORA_META_API
    std::vector<HttpLoraItem> out;
    auto metas = lora::scan_loras_dir(loras_root.string());
    out.reserve(metas.size());
    for (const auto& m : metas) {
        if (!m.valid) continue;
        HttpLoraItem it;
        it.name      = m.name;
        it.format    = m.format;
        it.arch      = m.arch;
        it.algo      = m.algo;
        it.rank      = m.rank;
        it.alpha     = m.alpha;
        it.bytes     = m.bytes;
        it.n_tensors = m.n_tensors;
        it.valid     = true;
        out.push_back(std::move(it));
        if (out.size() >= ORO_MAX_SCAN_LORAS) break;
    }
    return out;
#else
    return http_lora_fallback::scan_loras_dir(loras_root);
#endif
}

static inline bool resolve_lora_name_in_dir(const fs::path& loras_root, const std::string& name, float scale,
                                            std::string& out_resolved_spec, std::string& out_err, bool& out_forbidden) {
    out_resolved_spec.clear();
    out_forbidden = false;
    if (loras_root.empty()) {
        out_err = "Per-request LoRAs disabled (start server with --loras-dir <dir>)";
        return false;
    }
    if (!check_lora_name_syntax_strict(name, out_err, out_forbidden)) return false;
    if (!std::isfinite(scale) || scale < -4.0f || scale > 4.0f) {
        out_err = "LoRA scale must be finite in [-4.0, 4.0]";
        return false;
    }
#ifdef OROCHI_LORA_META_API
    std::string spec = (std::fabs(scale - 1.0f) <= 1e-6f)
        ? name
        : (name + ":" + format_lora_scale_compact(scale));
    if (lora::resolve_lora_in_dir(loras_root.string(), spec, out_resolved_spec, out_err)) {
        return true;
    }
    std::error_code ec;
    fs::file_status lst = fs::symlink_status(loras_root / fs::path(name), ec);
    std::string elow = to_lower_ascii(out_err);
    if ((!ec && fs::is_symlink(lst)) ||
        elow.find("escape") != std::string::npos || elow.find("outside") != std::string::npos ||
        elow.find("traversal") != std::string::npos || elow.find("symlink") != std::string::npos ||
        elow.find("invalid") != std::string::npos || elow.find("reject") != std::string::npos ||
        elow.find("forbidden") != std::string::npos || elow.find("extension") != std::string::npos ||
        elow.find("non-lora") != std::string::npos || elow.find("not a valid") != std::string::npos ||
        elow.find("not a peft") != std::string::npos || elow.find("not allowed") != std::string::npos) {
        out_forbidden = true;
    }
    return false;
#else
    return http_lora_fallback::resolve_lora_in_dir(loras_root, name, scale, out_resolved_spec, out_err, out_forbidden);
#endif
}

static inline std::string format_loras_list_json(const std::vector<HttpLoraItem>& items, bool loras_dir_configured) {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(2);
    os << "{\"object\":\"list\",\"loras_dir_configured\":" << (loras_dir_configured ? "true" : "false")
       << ",\"data\":[";
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        if (i > 0) os << ',';
        os << "{\"name\":\"" << json_escape(it.name) << "\""
           << ",\"format\":\"" << json_escape(it.format) << "\""
           << ",\"arch\":\"" << json_escape(it.arch) << "\""
           << ",\"algo\":\"" << json_escape(it.algo) << "\""
           << ",\"rank\":" << it.rank
           << ",\"alpha\":" << it.alpha
           << ",\"bytes\":" << (unsigned long long)it.bytes << "}";
    }
    os << "]}";
    return os.str();
}

static inline bool parse_loras_request_field(const std::string& body,
                                             std::vector<LoraRequestSpec>& out_specs,
                                             bool& out_has_field,
                                             std::string& out_err,
                                             size_t max_items = ORO_MAX_REQUEST_LORAS) {
    out_specs.clear();
    out_has_field = false;
    out_err.clear();

    size_t vp = 0;
    if (!cf_find_top_level_key(body, "loras", vp)) {
        return true; // omitted
    }
    out_has_field = true;
    cf_skip_ws(body, vp);
    if (vp >= body.size()) {
        out_err = "Malformed JSON for 'loras'";
        return false;
    }
    if (body.compare(vp, 4, "null") == 0) {
        return true; // treat null as empty stack
    }
    if (body[vp] != '[') {
        out_err = "Field 'loras' must be an array";
        return false;
    }
    ++vp;
    cf_skip_ws(body, vp);
    if (vp < body.size() && body[vp] == ']') {
        return true; // explicit empty stack []
    }

    while (vp < body.size()) {
        cf_skip_ws(body, vp);
        if (vp >= body.size()) { out_err = "Unterminated 'loras' array"; return false; }
        if (out_specs.size() >= max_items) {
            out_err = "Too many LoRAs in request (max " + std::to_string(max_items) + ")";
            return false;
        }
        LoraRequestSpec spec;
        if (body[vp] == '"') {
            std::string raw;
            if (!BpeTokenizer::parse_json_str(body, vp, raw)) {
                out_err = "Malformed string entry in 'loras'";
                return false;
            }
            if (raw.empty()) {
                out_err = "Empty string entry in 'loras'";
                return false;
            }
            size_t colon = raw.rfind(':');
            size_t slash = raw.find_last_of("/\\");
            if (colon != std::string::npos && colon > 0 &&
                (slash == std::string::npos || colon > slash) &&
                !(colon == 1 && std::isalpha((unsigned char)raw[0]))) {
                std::string s_name = raw.substr(0, colon);
                std::string s_num  = raw.substr(colon + 1);
                if (s_num.empty()) {
                    out_err = "Missing scale after ':' in LoRA spec";
                    return false;
                }
                char* ep = nullptr;
                double sv = std::strtod(s_num.c_str(), &ep);
                if (ep != s_num.c_str() + s_num.size() || !std::isfinite(sv)) {
                    out_err = "Invalid numeric scale in LoRA spec";
                    return false;
                }
                if (sv < -4.0 || sv > 4.0) {
                    out_err = "LoRA scale out of range [-4.0, 4.0]";
                    return false;
                }
                spec.name  = std::move(s_name);
                spec.scale = (float)sv;
            } else {
                spec.name  = std::move(raw);
                spec.scale = 1.0f;
            }
        } else if (body[vp] == '{') {
            size_t os_pos = vp;
            if (!cf_skip_json_value(body, vp)) {
                out_err = "Malformed object entry in 'loras'";
                return false;
            }
            std::string obj = body.substr(os_pos, vp - os_pos);
            if (!parse_json_string_field(obj, "name", spec.name) || spec.name.empty()) {
                if (!parse_json_string_field(obj, "id", spec.name) || spec.name.empty()) {
                    out_err = "Each object in 'loras' must have a non-empty 'name' string";
                    return false;
                }
            }
            const char* scale_keys[3] = { "scale", "strength", "weight" };
            for (const char* sk : scale_keys) {
                size_t sp_pos = 0;
                if (cf_find_top_level_key(obj, sk, sp_pos)) {
                    double sv = 1.0;
                    if (!parse_json_double_field(obj, sk, sv) || !std::isfinite(sv)) {
                        out_err = std::string("Invalid numeric '") + sk + "' in LoRA object";
                        return false;
                    }
                    if (sv < -4.0 || sv > 4.0) {
                        out_err = "LoRA scale out of range [-4.0, 4.0]";
                        return false;
                    }
                    spec.scale = (float)sv;
                    break;
                }
            }
        } else {
            out_err = "Entries in 'loras' must be strings or objects";
            return false;
        }
        out_specs.push_back(std::move(spec));
        cf_skip_ws(body, vp);
        if (vp < body.size() && body[vp] == ',') { ++vp; continue; }
        if (vp < body.size() && body[vp] == ']') return true;
        out_err = "Malformed 'loras' array (expected ',' or ']')";
        return false;
    }
    out_err = "Unterminated 'loras' array";
    return false;
}

static inline bool resolve_lora_request_stack(const fs::path& loras_root,
                                              const std::vector<LoraRequestSpec>& req_specs,
                                              std::vector<std::string>& out_resolved_specs,
                                              std::vector<ActiveLoraInfo>& out_display_loras,
                                              std::string& out_err,
                                              int& out_http_code) {
    out_resolved_specs.clear();
    out_display_loras.clear();
    out_err.clear();
    out_http_code = 200;
    if (req_specs.empty()) return true;
    if (loras_root.empty()) {
        for (const auto& sp : req_specs) {
            bool forb = false;
            std::string serr;
            if (!check_lora_name_syntax_strict(sp.name, serr, forb) && forb) {
                out_http_code = 403;
                out_err = serr;
                return false;
            }
        }
        out_http_code = 400;
        out_err = "Per-request LoRAs disabled (start server with --loras-dir <dir>)";
        return false;
    }
    for (const auto& sp : req_specs) {
        std::string resolved;
        bool forbidden = false;
        if (!resolve_lora_name_in_dir(loras_root, sp.name, sp.scale, resolved, out_err, forbidden)) {
            out_http_code = forbidden ? 403 : 400;
            return false;
        }
        out_resolved_specs.push_back(resolved);
        out_display_loras.push_back(ActiveLoraInfo{sp.name, sp.scale});
    }
    return true;
}

// Exhaustive Vulkan + draft teardown before destroying unique_ptr<DenseVulkanEngine> (zero VRAM/FD leak on hot switch).
// Note: intentionally skips shallow alias copies (p_s0_*, p_s1_*, p_b0_*, p_b1_*, p_s0_eg/eu/ed, p_s1_eg/eu/ed).
static void teardown_vulkan_engine(DenseVulkanEngine& eng) {
    if (!eng.dev) {
        if (eng.instance) { vkDestroyInstance(eng.instance, nullptr); eng.instance = VK_NULL_HANDLE; }
        eng.vram_used_gib = 0.0;
        return;
    }
    vkDeviceWaitIdle(eng.dev);

    // 1. Optional Gemma-4-E2B speculative drafter (separate VkBuf/VkPipe wrappers + mmap shard)
    {
        auto& d = eng.draft_e2b;
        auto fp = [&](Gemma4DraftEngine::Pipe& p) {
            if (p.pipe)   { vkDestroyPipeline(eng.dev, p.pipe, nullptr); p.pipe = VK_NULL_HANDLE; }
            if (p.layout) { vkDestroyPipelineLayout(eng.dev, p.layout, nullptr); p.layout = VK_NULL_HANDLE; }
            if (p.dpool)  { vkDestroyDescriptorPool(eng.dev, p.dpool, nullptr); p.dpool = VK_NULL_HANDLE; }
            if (p.dsl)    { vkDestroyDescriptorSetLayout(eng.dev, p.dsl, nullptr); p.dsl = VK_NULL_HANDLE; }
        };
        fp(d.p_ple_proj); fp(d.p_q); fp(d.p_k); fp(d.p_v); fp(d.p_o);
        fp(d.p_g); fp(d.p_u); fp(d.p_d); fp(d.p_ple_g); fp(d.p_ple_p);
        fp(d.p_rms_x); fp(d.p_rms_sub); fp(d.p_rms_ple); fp(d.p_attn);
        fp(d.p_geglu_mlp); fp(d.p_geglu_ple); fp(d.p_add_xn); fp(d.p_add_ple);
        fp(d.p_scale_x); fp(d.p_scale_ple);
        auto fb = [&](Gemma4DraftEngine::Buf& b) {
            if (b.mapped) { vkUnmapMemory(eng.dev, b.mem); b.mapped = nullptr; }
            if (b.buf)    { vkDestroyBuffer(eng.dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
            if (b.mem)    { vkFreeMemory(eng.dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
            b.size = 0;
        };
        fb(d.b_slab); fb(d.b_misc); fb(d.b_kcache); fb(d.b_vcache);
        fb(d.b_x); fb(d.b_xn); fb(d.b_q); fb(d.b_k); fb(d.b_v); fb(d.b_qrot);
        fb(d.b_aout); fb(d.b_sub); fb(d.b_gate); fb(d.b_up); fb(d.b_h);
        fb(d.b_ple_all); fb(d.b_ple_norm); fb(d.b_tok_ple); fb(d.b_ple_cur);
        fb(d.b_ple_g); fb(d.b_ple_h); fb(d.b_io); fb(d.b_rb); fb(d.b_attn_split);
        d.st_shard.close_file();
        d.active = false;
        d.vram_gib = 0.0;
    }

    // 2. Primary + MoE + batched + tiled + IDP + S2/S3 + LM + PCIe + bidir pipelines [v1.2-platform: MAX_S4_SLABS]
    for (int s = 0; s < orochi::MAX_S4_SLABS; ++s) {
        eng.free_pipe(eng.p_sl_q[s]); eng.free_pipe(eng.p_sl_k[s]); eng.free_pipe(eng.p_sl_v[s]); eng.free_pipe(eng.p_sl_o[s]);
        eng.free_pipe(eng.p_sl_g[s]); eng.free_pipe(eng.p_sl_u[s]); eng.free_pipe(eng.p_sl_d[s]); eng.free_pipe(eng.p_sl_dt[s]);
        eng.free_pipe(eng.p_sl_qkv[s]); eng.free_pipe(eng.p_sl_z[s]);
        for (int us = 0; us < orochi::MAX_S4_SLABS; ++us) eng.free_pipe(eng.p_sl_gu_act[s][us]);
        eng.free_pipe(eng.p_sl_eg[s]); eng.free_pipe(eng.p_sl_eu[s]); eng.free_pipe(eng.p_sl_ed[s]);
        eng.free_pipe(eng.p_bl_q[s]); eng.free_pipe(eng.p_bl_k[s]); eng.free_pipe(eng.p_bl_v[s]); eng.free_pipe(eng.p_bl_o[s]);
        eng.free_pipe(eng.p_bl_g[s]); eng.free_pipe(eng.p_bl_u[s]); eng.free_pipe(eng.p_bl_d[s]);
        eng.free_pipe(eng.p_bl_qkv[s]); eng.free_pipe(eng.p_bl_z[s]);
        eng.free_pipe(eng.p_bl_t_q[s]); eng.free_pipe(eng.p_bl_t_k[s]); eng.free_pipe(eng.p_bl_t_v[s]); eng.free_pipe(eng.p_bl_t_o[s]);
        eng.free_pipe(eng.p_bl_t_g[s]); eng.free_pipe(eng.p_bl_t_u[s]); eng.free_pipe(eng.p_bl_t_d[s]);
        eng.free_pipe(eng.p_bl_t_qkv[s]); eng.free_pipe(eng.p_bl_t_z[s]);
        eng.free_pipe(eng.p_bl_i_q[s]); eng.free_pipe(eng.p_bl_i_k[s]); eng.free_pipe(eng.p_bl_i_v[s]); eng.free_pipe(eng.p_bl_i_o[s]);
        eng.free_pipe(eng.p_bl_i_g[s]); eng.free_pipe(eng.p_bl_i_u[s]); eng.free_pipe(eng.p_bl_i_d[s]);
        eng.free_pipe(eng.p_bl_i_qkv[s]); eng.free_pipe(eng.p_bl_i_z[s]);
        eng.free_pipe(eng.p_bd_q[s]); eng.free_pipe(eng.p_bd_k[s]); eng.free_pipe(eng.p_bd_v[s]); eng.free_pipe(eng.p_bd_o[s]);
        eng.free_pipe(eng.p_bd_g[s]); eng.free_pipe(eng.p_bd_u[s]); eng.free_pipe(eng.p_bd_d[s]);
    }
    for (int s = 0; s < DenseVulkanEngine::MAX_PCIE_SLABS; ++s) {
        eng.free_pipe(eng.p_pcie_g[s]); eng.free_pipe(eng.p_pcie_u[s]); eng.free_pipe(eng.p_pcie_d[s]);
    }
    eng.free_pipe(eng.p_router); eng.free_pipe(eng.p_eswiglu); eng.free_pipe(eng.p_ered);
    eng.free_pipe(eng.p_rmsnorm); eng.free_pipe(eng.p_rmsnorm_sub); eng.free_pipe(eng.p_rmsnorm_f); eng.free_pipe(eng.p_rmsnorm_fb);
    eng.free_pipe(eng.p_attn); eng.free_pipe(eng.p_attn_prefill); eng.free_pipe(eng.p_conv1d); eng.free_pipe(eng.p_deltanet);
    eng.free_pipe(eng.p_swiglu); eng.free_pipe(eng.p_add_sub); eng.free_pipe(eng.p_add_xn);
    eng.free_pipe(eng.p_add_io); eng.free_pipe(eng.p_add_io_sub); eng.free_pipe(eng.p_scale_x); eng.free_pipe(eng.p_simhash);
    eng.free_pipe(eng.p_bd_rms); eng.free_pipe(eng.p_bd_attn); eng.free_pipe(eng.p_bd_swiglu); eng.free_pipe(eng.p_bd_add);
    eng.free_pipe(eng.p_qx_xn); eng.free_pipe(eng.p_qx_aout); eng.free_pipe(eng.p_qx_h);
    eng.free_pipe(eng.p_swiglu_b); eng.free_pipe(eng.p_add_sub_b); eng.free_pipe(eng.p_add_xn_b);
    eng.free_pipe(eng.p_rmsnorm_b); eng.free_pipe(eng.p_rmsnorm_sub_b); eng.free_pipe(eng.p_scale_xb);
    eng.free_pipe(eng.p_conv1d_b); eng.free_pipe(eng.p_deltanet_b);
    eng.free_pipe(eng.p_s2_g); eng.free_pipe(eng.p_s2_u); eng.free_pipe(eng.p_s2_d);
    eng.free_pipe(eng.p_s2_gb); eng.free_pipe(eng.p_s2_ub); eng.free_pipe(eng.p_s2_db);
    eng.free_pipe(eng.p_s2_g_gemm); eng.free_pipe(eng.p_s2_u_gemm); eng.free_pipe(eng.p_s2_d_gemm);
    eng.free_pipe(eng.p_swiglu_s2_b); eng.free_pipe(eng.p_fwht128_s2_hb);
    eng.free_pipe(eng.p_fwht128_xn); eng.free_pipe(eng.p_fwht128_xnb); eng.free_pipe(eng.p_fwht128_h);
    eng.free_pipe(eng.p_lm_s4); eng.free_pipe(eng.p_lm_topk); eng.free_pipe(eng.p_lm_s4_b); eng.free_pipe(eng.p_lm_topk_b);
    eng.free_pipe(eng.p_swiglu_pcie_b); eng.free_pipe(eng.p_add_pcie_sub_b);
    // Qwen4-exp / MoE grouped GPU / HC / PLE / Indexer / S8 pipelines
    for (int s = 0; s < orochi::MAX_S4_SLABS; ++s) { // [v1.2-platform]
        eng.free_pipe(eng.p_sl_eg_m[s]); eng.free_pipe(eng.p_sl_eu_m[s]); eng.free_pipe(eng.p_sl_ed_m[s]);
        eng.free_pipe(eng.p_bl_eg_dyn[s]); eng.free_pipe(eng.p_bl_eu_dyn[s]); eng.free_pipe(eng.p_bl_ed_dyn[s]);
        eng.free_pipe(eng.p_hc_dn[s]); eng.free_pipe(eng.p_hc_up[s]); eng.free_pipe(eng.p_hc_dn_b[s]); eng.free_pipe(eng.p_hc_up_b[s]);
        eng.free_pipe(eng.p_ple_k[s]); eng.free_pipe(eng.p_ple_v[s]); eng.free_pipe(eng.p_ple_k_b[s]); eng.free_pipe(eng.p_ple_v_b[s]);
        eng.free_pipe(eng.p_idx_q[s]); eng.free_pipe(eng.p_idx_k[s]); eng.free_pipe(eng.p_idx_q_b[s]); eng.free_pipe(eng.p_idx_k_b[s]);
    }
    eng.free_pipe(eng.p_eswiglu_m); eng.free_pipe(eng.p_add_sub_dyn); eng.free_pipe(eng.p_add_moe_dyn);
    eng.free_pipe(eng.p_hc_ops_attn); eng.free_pipe(eng.p_hc_ops_moe); eng.free_pipe(eng.p_hc_ops_attn_b); eng.free_pipe(eng.p_hc_ops_moe_b);
    eng.free_pipe(eng.p_ple_fuse); eng.free_pipe(eng.p_ple_fuse_b);
    eng.free_pipe(eng.p_idx_ops); eng.free_pipe(eng.p_idx_ops_b);
    eng.free_pipe(eng.p_s8_q); eng.free_pipe(eng.p_s8_k); eng.free_pipe(eng.p_s8_v); eng.free_pipe(eng.p_s8_o);
    eng.free_pipe(eng.p_s8_g); eng.free_pipe(eng.p_s8_u); eng.free_pipe(eng.p_s8_d); eng.free_pipe(eng.p_s8_qkv); eng.free_pipe(eng.p_s8_z);
    eng.free_pipe(eng.p_s8_hc_dn); eng.free_pipe(eng.p_s8_hc_up); eng.free_pipe(eng.p_s8_ple_k); eng.free_pipe(eng.p_s8_ple_v);
    eng.free_pipe(eng.p_s8_idx_q); eng.free_pipe(eng.p_s8_idx_k);
    eng.free_pipe(eng.p_bs8_q); eng.free_pipe(eng.p_bs8_k); eng.free_pipe(eng.p_bs8_v); eng.free_pipe(eng.p_bs8_o);
    eng.free_pipe(eng.p_bs8_g); eng.free_pipe(eng.p_bs8_u); eng.free_pipe(eng.p_bs8_d); eng.free_pipe(eng.p_bs8_qkv); eng.free_pipe(eng.p_bs8_z);
    eng.free_pipe(eng.p_bs8_hc_dn); eng.free_pipe(eng.p_bs8_hc_up); eng.free_pipe(eng.p_bs8_ple_k); eng.free_pipe(eng.p_bs8_ple_v);
    eng.free_pipe(eng.p_bs8_idx_q); eng.free_pipe(eng.p_bs8_idx_k);
    eng.free_v12_turbo_resources();

    // 3. All VkBuf allocations (KV-Vault staging, dynamic slabs, caches, scratch, batch, MoE, S2, LM, ngram, PCIe, bidir)
    eng.free_buf(eng.kv_vault.b_stg_k); eng.free_buf(eng.kv_vault.b_stg_v); eng.free_buf(eng.kv_vault.b_q_rb);
    for (auto& sb : eng.b_slabs) eng.free_buf(sb); // [v1.2-platform]
    eng.b_slabs.clear();
    eng.n_s4_slabs = 0;
    eng.free_buf(eng.b_slab_s2); eng.free_buf(eng.b_misc); eng.free_buf(eng.b_kcache); eng.free_buf(eng.b_vcache);
    eng.free_buf(eng.b_state); eng.free_buf(eng.b_conv); eng.free_buf(eng.b_state_snap); eng.free_buf(eng.b_conv_snap);
    eng.free_buf(eng.b_x); eng.free_buf(eng.b_xn); eng.free_buf(eng.b_q); eng.free_buf(eng.b_k); eng.free_buf(eng.b_v);
    eng.free_buf(eng.b_qrot); eng.free_buf(eng.b_qkv); eng.free_buf(eng.b_qkv_act); eng.free_buf(eng.b_z);
    eng.free_buf(eng.b_aout); eng.free_buf(eng.b_sub); eng.free_buf(eng.b_gate); eng.free_buf(eng.b_up); eng.free_buf(eng.b_h);
    eng.free_buf(eng.b_io); eng.free_buf(eng.b_rb); eng.free_buf(eng.b_simhash); eng.free_buf(eng.b_attn_split);
    eng.free_buf(eng.b_x_b); eng.free_buf(eng.b_xn_b); eng.free_buf(eng.b_q_b); eng.free_buf(eng.b_k_b); eng.free_buf(eng.b_v_b);
    eng.free_buf(eng.b_qrot_b); eng.free_buf(eng.b_qkv_b); eng.free_buf(eng.b_qkv_act_b); eng.free_buf(eng.b_z_b);
    eng.free_buf(eng.b_aout_b); eng.free_buf(eng.b_sub_b); eng.free_buf(eng.b_gate_b); eng.free_buf(eng.b_up_b); eng.free_buf(eng.b_h_b);
    eng.free_buf(eng.b_egate); eng.free_buf(eng.b_eup); eng.free_buf(eng.b_eh); eng.free_buf(eng.b_eout); eng.free_buf(eng.b_exp_stg);
    eng.free_buf(eng.b_bd_x); eng.free_buf(eng.b_bd_xn); eng.free_buf(eng.b_bd_q); eng.free_buf(eng.b_bd_k); eng.free_buf(eng.b_bd_v);
    eng.free_buf(eng.b_bd_aout); eng.free_buf(eng.b_bd_sub); eng.free_buf(eng.b_bd_mxn); eng.free_buf(eng.b_bd_msub);
    eng.free_buf(eng.b_bd_gate); eng.free_buf(eng.b_bd_up); eng.free_buf(eng.b_bd_h);
    eng.free_buf(eng.b_bd_freq); eng.free_buf(eng.b_bd_pos); eng.free_buf(eng.b_bd_io);
    eng.free_buf(eng.b_xq_b); eng.free_buf(eng.b_xs_b);
    eng.free_buf(eng.b_xn_rot); eng.free_buf(eng.b_xn_rot_b); eng.free_buf(eng.b_s2_inv_s);
    eng.free_buf(eng.b_s2_gate_b); eng.free_buf(eng.b_s2_up_b); eng.free_buf(eng.b_s2_h_b);
    eng.free_buf(eng.b_lm_s4); eng.free_buf(eng.b_lm_out); eng.free_buf(eng.b_lm_rb);
    eng.free_buf(eng.b_lm_topk_tmp); eng.free_buf(eng.b_lm_topk_rb); eng.free_buf(eng.b_lm_out_b);
    eng.free_buf(eng.b_xn_lin_save); eng.free_buf(eng.b_qkv_lin_save); eng.free_buf(eng.b_z_lin_save);
    for (int s = 0; s < DenseVulkanEngine::MAX_PCIE_SLABS; ++s) eng.free_buf(eng.b_pcie_slabs[s]);
    eng.free_buf(eng.b_pcie_gate_b); eng.free_buf(eng.b_pcie_up_b); eng.free_buf(eng.b_pcie_h_b); eng.free_buf(eng.b_pcie_sub_b);
    // Qwen4-exp / MoE grouped GPU / HC / PLE / Indexer / S8 buffers + shard-1 PLE mmap
    eng.free_buf(eng.b_slab_s8);
    eng.free_buf(eng.b_moe_xin); eng.free_buf(eng.b_moe_g); eng.free_buf(eng.b_moe_u); eng.free_buf(eng.b_moe_h); eng.free_buf(eng.b_moe_out);
    eng.free_buf(eng.b_hc_x); eng.free_buf(eng.b_hc_xn); eng.free_buf(eng.b_hc_lo_inj); eng.free_buf(eng.b_hc_gate);
    eng.free_buf(eng.b_hc_x_b); eng.free_buf(eng.b_hc_xn_b); eng.free_buf(eng.b_hc_lo_inj_b); eng.free_buf(eng.b_hc_gate_b);
    eng.free_buf(eng.b_ple_emb_stg); eng.free_buf(eng.b_ple_emb); eng.free_buf(eng.b_ple_k); eng.free_buf(eng.b_ple_v);
    eng.free_buf(eng.b_ple_emb_b_stg); eng.free_buf(eng.b_ple_emb_b); eng.free_buf(eng.b_ple_k_b); eng.free_buf(eng.b_ple_v_b);
    eng.free_buf(eng.b_ple_conv); eng.free_buf(eng.b_ple_conv_snap); eng.free_buf(eng.b_ple_norm_save);
    eng.free_buf(eng.b_idx_q); eng.free_buf(eng.b_idx_k); eng.free_buf(eng.b_idx_q_b); eng.free_buf(eng.b_idx_k_b);
    eng.free_buf(eng.b_idx_qrot); eng.free_buf(eng.b_idx_pool_acc); eng.free_buf(eng.b_idx_pool_acc_snap);
    eng.free_buf(eng.b_idx_k_save); eng.free_buf(eng.b_idx_pool_k); eng.free_buf(eng.b_idx_scores); eng.free_buf(eng.b_idx_sel);
    eng.free_buf(eng.b_mrope_pos); // [v2.0-vision]
    eng.free_mtp_vulkan(); // [v1.2-mtp]
    eng.free_vision_vulkan(); // [v2.0-vision]
    eng.model.ple_mmap.close();

    // 4. Destroy sync/command/device/instance
    if (eng.sync_fence) { vkDestroyFence(eng.dev, eng.sync_fence, nullptr); eng.sync_fence = VK_NULL_HANDLE; }
    if (eng.cmd_pool)   { vkDestroyCommandPool(eng.dev, eng.cmd_pool, nullptr); eng.cmd_pool = VK_NULL_HANDLE; eng.cmd = VK_NULL_HANDLE; }
    vkDestroyDevice(eng.dev, nullptr);
    eng.dev = VK_NULL_HANDLE;
    eng.queue = VK_NULL_HANDLE;
    if (eng.instance)   { vkDestroyInstance(eng.instance, nullptr); eng.instance = VK_NULL_HANDLE; }
    eng.vram_used_gib = 0.0;
}

struct BgJobState {
    std::mutex state_mu;
    uint64_t job_id = 0;
    std::string phase = "idle"; // idle, prefill, stream, done, stopped, switching, error
    int pf_done = 0, pf_total = 0, pf_cached = 0;
    double pf_ms = 0.0, pf_tps = 0.0;
    int tok_count = 0;
    double tps = 0.0, sec = 0.0;
    double vram_gib = 0.0, vram_total_gib = 0.0;
    int max_ctx = 0;
    std::string kv_mode;
    bool spec_enabled = false;
    std::string spec_mode = "off";
    uint64_t spec_acc = 0, spec_draft = 0;
    bool think_started = false;
    int dory_loops = 0;          // [v2.7-dory2-deploy]
    bool think_forced = false;   // [v2.7-dory2-deploy]
    std::string text;
    std::string error;
    std::atomic<bool> cancel_req{false};
    std::atomic<bool> http_busy{false};
    std::atomic<uint64_t> http_job_id{0};
    std::atomic<int> http_n_decoded{0};
};

struct HttpSlotGuard {
    BgJobState& bg;
    std::atomic<bool>& eng_cancel;
    HttpSlotGuard(BgJobState& b, std::atomic<bool>& ec, uint64_t jid) noexcept : bg(b), eng_cancel(ec) {
        eng_cancel.store(false, std::memory_order_relaxed);
        bg.http_job_id.store(jid, std::memory_order_relaxed);
        bg.http_n_decoded.store(0, std::memory_order_relaxed);
        bg.http_busy.store(true, std::memory_order_release);
    }
    ~HttpSlotGuard() noexcept {
        eng_cancel.store(false, std::memory_order_relaxed);
        bg.http_n_decoded.store(0, std::memory_order_relaxed);
        bg.http_busy.store(false, std::memory_order_release);
    }
    HttpSlotGuard(const HttpSlotGuard&) = delete;
    HttpSlotGuard& operator=(const HttpSlotGuard&) = delete;
};

struct HealthSnapshot {
    bool loaded = false;
    std::string model;
    std::string id;
    std::string quant = "4-bit S4";
    std::string arch;
    std::string gpu_name;
    bool is_moe = false;
    bool is_dory2 = false;                   // [v2.7-dory2-deploy]
    int dory_loops = 0;                      // [v2.7-dory2-deploy]
    int dory_default_loops = 0;              // [v2.7-dory2-deploy]
    int dory_max_loops = 0;                  // [v2.7-dory2-deploy]
    bool dory_auto_loops = false;            // [v2.7-dory2-deploy]
    int default_think_budget = 0;            // [v2.7-dory2-deploy]
    bool default_think_loop_exit = false;    // [v2.7-dory2-deploy]
    float default_rep_pen = 1.0f;            // [v2.7-dory2-deploy]
    bool decision_model = false;
    bool supports_muse_rs = false;
    bool supports_thinking = false;
    bool vision = false; // [v2.0-vision]
    bool warm_cache = false;
    double vram_gib = 0.0;
    double vram_total_gib = 0.0;
    int max_ctx = 0;
    std::string kv_mode = "gpu_vram_4bit";
    std::vector<std::string> loras;          // [v1.2-platform] sanitized display specs
    std::vector<ActiveLoraInfo> active_loras; // [v2.2-lora-api] structured sanitized active LoRAs
    bool loras_enabled = false;               // [v2.2-lora-api] --loras-dir configured
    bool image_gen_enabled = false;           // [v2.2-lora-api] --dit/--vae/--te configured
    std::string image_arch;                   // [v2.2-lora-api] flux3 | qwen-image-2.1 | z-image-turbo
    float default_temp = 0.0f;
    float default_top_p = 0.95f;
    int default_top_k = 20;
    bool spec_enabled = false;
    std::string spec_mode = "off";
    uint64_t spec_acc = 0;
    uint64_t spec_draft = 0;
};

// [v2.0-image] Shared zero-ROCm image generation pipeline (Z-Image-Turbo + [v2.1-qwen-image] Qwen-Image-2.1)
struct ZImageRequest {
    std::string dit_path, vae_path, te_path, prompt;
    int width = 1024, height = 1024, steps = 8, threads = 8, gpu_idx = -1;
    float shift = 3.0f;
    uint64_t seed = 42;
    bool use_cache = true;
    std::vector<std::string> lora_specs;
    // [v2.1-qwen-image] Optional Qwen-Image-2.1 controls
    std::string neg_prompt;
    std::string mmproj_path;
    std::vector<std::string> ref_paths;                // CLI-only local file paths
    std::vector<std::vector<uint8_t>> ref_encoded_mem; // HTTP-safe in-memory decoded data:image/* bytes
    float cfg = -1.0f;          // < 0 -> auto (4.0 for Qwen-Image-2.1, 1.0 for Z-Image-Turbo)
    float strength = 0.75f;     // latent img2img strength when --ref is used without --mmproj
    bool steps_explicit = false;
    bool shift_explicit = false;
    bool strength_explicit = false; // [v2.2-flux3]
    bool rgba = false;
    bool use_prefix_cache = true;
};

struct ZImageResult {
    bool ok = false;
    std::string error;
    std::vector<uint8_t> png_bytes;
    double te_ms = 0.0, dit_ms = 0.0, vae_ms = 0.0, total_s = 0.0;
    double peak_vram_gib = 0.0, leak_gib = 0.0;
    int n_txt = 0;
    // [v2.1-qwen-image]
    std::string arch = "z-image-turbo";
    bool prefix_cache_used = false;
    int n_uncond_txt = 0;
    float cfg_used = 1.0f;
};

// [v2.1-qwen-image] Native Zero-ROCm Qwen-Image-2.1 + Qwen3-VL-8B-Heretic pipeline (TE -> DiT -> VAE)
static inline ZImageResult run_qwen21_pipeline(const ZImageRequest& req) {
    ZImageResult res;
    res.arch = "qwen-image-2.1";
    if (req.dit_path.empty() || req.vae_path.empty() || req.te_path.empty()) {
        res.error = "Missing required --dit, --vae, or --te path";
        return res;
    }
    if (req.width < 64 || req.height < 64 || req.width > 2048 || req.height > 2048 ||
        (req.width % 32) != 0 || (req.height % 32) != 0) {
        res.error = "Qwen-Image-2.1 width and height must be multiples of 32 in [64, 2048]";
        return res;
    }
#if !BLACKADDER_HAS_QWEN21_VAE
    res.error = "Qwen21Vae (src/vae_qwen21.hpp) not present in this build — merge feat/v21-qwen-vae first";
    return res;
#else
    auto wall0 = std::chrono::steady_clock::now();
    int steps = std::max(1, std::min(100, req.steps_explicit ? req.steps : 20));
    float cfg_scale = (req.cfg >= 0.0f) ? req.cfg : 4.0f;
    float mu_override = req.shift_explicit ? req.shift : -1.0f;
    bool use_pfx = req.use_prefix_cache;
    if (const char* env_np = std::getenv("OROCHI_NO_PREFIX_CACHE")) {
        if (std::atoi(env_np) != 0) use_pfx = false;
    }
    const bool do_cfg = (std::fabs(cfg_scale - 1.0f) > 1e-4f);
    res.cfg_used = cfg_scale;

    // Preload reference images (CLI paths OR HTTP in-memory data:image/* bytes) before spinning up GPU stages
    std::vector<std::vector<uint8_t>> ref_rgba_list;
    for (const auto& bytes : req.ref_encoded_mem) {
        std::vector<uint8_t> rgba;
        std::string rerr;
        if (!qwen21_load_image_rgba_mem(bytes.data(), bytes.size(), req.width, req.height, rgba, rerr)) {
            res.error = rerr;
            return res;
        }
        ref_rgba_list.push_back(std::move(rgba));
    }
    for (const auto& rp : req.ref_paths) {
        std::vector<uint8_t> rgba;
        std::string rerr;
        if (!qwen21_load_image_rgba(rp, req.width, req.height, rgba, rerr)) {
            res.error = rerr;
            return res;
        }
        ref_rgba_list.push_back(std::move(rgba));
    }
    if (!ref_rgba_list.empty() && req.mmproj_path.empty()) {
        fprintf(stderr, "[QWEN21] Note: --ref passed without --mmproj; using VAE latent img2img mode (strength=%.2f)\n",
                std::max(0.01f, std::min(1.0f, req.strength)));
    } else if (!ref_rgba_list.empty() && !req.mmproj_path.empty()) {
        fprintf(stderr, "[QWEN21] Note: --mmproj edit slot injection requires raw-layer multimodal capture; falling back to VAE latent img2img (strength=%.2f)\n",
                std::max(0.01f, std::min(1.0f, req.strength)));
    }

    // Stage 1: Qwen3-VL-8B-Heretic text encoder (out_layers={36} = capture layer 35 pre-output_norm, drop system prefix)
    std::vector<float> cond_hidden, uncond_hidden;
    int n_cond_txt = 0, n_uncond_txt = 0;
    {
        auto te_tok = std::make_unique<BpeTokenizer>();
        if (!gguf::is_gguf_spec(req.te_path) || !gguf::load_tokenizer_from_gguf(req.te_path, *te_tok)) {
            res.error = "Failed loading Qwen3-VL TE GGUF tokenizer: " + req.te_path;
            return res;
        }
        std::vector<int> sys_ids = te_tok->encode(qwen21_system_prefix());
        int drop_prefix = (int)sys_ids.size();
        std::vector<int> cond_ids = te_tok->encode(qwen21_prompt_wrap(req.prompt));
        if ((int)cond_ids.size() <= drop_prefix) {
            res.error = "Tokenized positive prompt is shorter than Qwen-Image-2.1 system prefix";
            return res;
        }
        std::vector<int> uncond_ids;
        if (do_cfg) {
            uncond_ids = te_tok->encode(qwen21_prompt_wrap(req.neg_prompt));
            if ((int)uncond_ids.size() <= drop_prefix) {
                res.error = "Tokenized negative prompt is shorter than Qwen-Image-2.1 system prefix";
                return res;
            }
        }
        int max_ids = (int)std::max(cond_ids.size(), uncond_ids.size());

        auto te_eng = std::make_unique<DenseVulkanEngine>();
        te_eng->requested_gpu_idx = req.gpu_idx;
        te_eng->mtp_disabled = true;
        int te_ctx = std::max(512, max_ids + 64);
        if (!te_eng->load_model(req.te_path, "", te_ctx, req.threads, req.use_cache)) {
            teardown_vulkan_engine(*te_eng);
            res.error = "Failed loading Qwen3-VL TE model: " + req.te_path;
            return res;
        }
        int H_te = te_eng->model.cfg.hidden_size;
        if (H_te != 4096 || te_eng->model.cfg.num_hidden_layers < 1) {
            teardown_vulkan_engine(*te_eng);
            res.error = "Qwen-Image-2.1 requires Qwen3-VL-8B TE (hidden_size=4096, got " + std::to_string(H_te) + ")";
            return res;
        }
        auto encode_one = [&](const std::vector<int>& ids, std::vector<float>& out_h, int& out_n) -> bool {
            te_eng->reset();
            te_eng->capture_layer_idx = te_eng->model.cfg.num_hidden_layers - 1; // layer 35 == sd.cpp out_layers={36}
            int dummy[DenseVulkanEngine::MAX_PREFILL_B]{};
            const int te_bmax = te_eng->all_gpu_batch_active ? DenseVulkanEngine::MAX_PREFILL_B : DenseVulkanEngine::MAX_SPEC_B;
            std::vector<float> full_h;
            full_h.reserve(ids.size() * (size_t)H_te);
            for (int off = 0; off < (int)ids.size(); off += te_bmax) {
                int bc = std::min(te_bmax, (int)ids.size() - off);
                te_eng->captured_hidden.clear();
                te_eng->verify_batch(ids.data() + off, bc, off, true, dummy);
                if ((int)te_eng->captured_hidden.size() != bc * H_te) return false;
                full_h.insert(full_h.end(), te_eng->captured_hidden.begin(), te_eng->captured_hidden.end());
            }
            out_n = (int)ids.size() - drop_prefix;
            out_h.assign(full_h.begin() + (ptrdiff_t)((size_t)drop_prefix * (size_t)H_te), full_h.end());
            return true;
        };

        auto t_te0 = std::chrono::steady_clock::now();
        bool ok_te = encode_one(cond_ids, cond_hidden, n_cond_txt);
        if (ok_te && do_cfg) ok_te = encode_one(uncond_ids, uncond_hidden, n_uncond_txt);
        res.te_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_te0).count();
        res.peak_vram_gib = std::max(res.peak_vram_gib, te_eng->vram_used_gib);
        teardown_vulkan_engine(*te_eng);
        res.leak_gib = std::max(res.leak_gib, std::fabs(te_eng->vram_used_gib));
        if (!ok_te) {
            res.error = "Qwen3-VL-8B hidden-state capture failed";
            return res;
        }
    }

    // Stage 2 (optional VAE encode for --ref) -> DiT -> Stage 3 (VAE decode) sharing one VkDevice sequentially
    {
        auto img_eng = std::make_unique<DenseVulkanEngine>();
        img_eng->requested_gpu_idx = req.gpu_idx;
        if (!img_eng->init_vulkan()) {
            teardown_vulkan_engine(*img_eng);
            res.error = "Failed initializing Vulkan 1.2 device for Qwen-Image-2.1";
            return res;
        }

        std::vector<float> init_latent;
        if (!ref_rgba_list.empty()) {
            Qwen21Vae enc_vae;
            if (!enc_vae.load(*img_eng, req.vae_path, true)) {
                enc_vae.destroy();
                teardown_vulkan_engine(*img_eng);
                res.error = "Failed loading Qwen21Vae encoder: " + req.vae_path;
                return res;
            }
            int lh = 0, lw = 0;
            double ems = 0.0;
            bool ok_enc = enc_vae.encode(ref_rgba_list[0].data(), req.width, req.height, init_latent, lh, lw, &ems);
            res.vae_ms += ems;
            res.peak_vram_gib = std::max(res.peak_vram_gib, img_eng->vram_used_gib);
            enc_vae.destroy();
            if (!ok_enc || init_latent.empty()) {
                teardown_vulkan_engine(*img_eng);
                res.error = "Qwen21Vae encode failed for reference image";
                return res;
            }
        }

        QwenImage21Engine dit;
        if (!dit.load(*img_eng, req.dit_path, req.lora_specs, req.threads)) {
            dit.free_vulkan(*img_eng);
            teardown_vulkan_engine(*img_eng);
            res.error = "Failed loading Qwen-Image-2.1 DiT: " + req.dit_path;
            return res;
        }
        std::vector<float> latent;
        std::vector<int32_t> empty_slots;
        std::vector<std::vector<float>> empty_refs;
        std::vector<std::pair<int64_t, int64_t>> empty_shapes;
        bool ok_dit = dit.generate_latent(
            *img_eng,
            cond_hidden.data(), n_cond_txt, empty_slots,
            do_cfg ? uncond_hidden.data() : nullptr, n_uncond_txt, empty_slots,
            empty_refs, empty_shapes,
            init_latent.empty() ? nullptr : init_latent.data(), req.strength,
            req.width, req.height, steps, cfg_scale, mu_override,
            req.seed, use_pfx,
            latent, res.dit_ms, res.prefix_cache_used);
        res.peak_vram_gib = std::max(res.peak_vram_gib, img_eng->vram_used_gib);
        dit.free_vulkan(*img_eng);
        if (!ok_dit) {
            teardown_vulkan_engine(*img_eng);
            res.error = "Qwen-Image-2.1 DiT latent generation failed";
            return res;
        }

        Qwen21Vae vae;
        if (!vae.load(*img_eng, req.vae_path, false)) {
            vae.destroy();
            teardown_vulkan_engine(*img_eng);
            res.error = "Failed loading Qwen21Vae decoder: " + req.vae_path;
            return res;
        }
        std::vector<uint8_t> rgba;
        int out_w = 0, out_h = 0;
        double dms = 0.0;
        bool ok_vae = vae.decode(latent, req.height / 16, req.width / 16, rgba, out_w, out_h, &dms);
        res.vae_ms += dms;
        res.peak_vram_gib = std::max(res.peak_vram_gib, img_eng->vram_used_gib);
        vae.destroy();
        teardown_vulkan_engine(*img_eng);
        res.leak_gib = std::max(res.leak_gib, std::fabs(img_eng->vram_used_gib));
        if (!ok_vae) { res.error = "Qwen21Vae decode failed"; return res; }
        res.png_bytes = qwen21_encode_png_rgba(out_w, out_h, rgba.data(), req.rgba);
        if (res.png_bytes.empty()) { res.error = "PNG encoding failed"; return res; }
    }

    res.n_txt = n_cond_txt;
    res.n_uncond_txt = n_uncond_txt;
    res.total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    res.ok = true;
    return res;
#endif
}

static inline ZImageResult run_z_image_pipeline(const ZImageRequest& req) {
    if (is_flux3_dit_gguf(req.dit_path)) { // [v2.2-flux3] auto-detect FLUX.3-Image-Klein
        return run_flux3_pipeline_impl<ZImageRequest, ZImageResult>(req, req.strength_explicit, teardown_vulkan_engine);
    }
    if (is_qwen21_dit_gguf(req.dit_path)) { // [v2.1-qwen-image] auto-detect Qwen-Image-2.1
        return run_qwen21_pipeline(req);
    }
    ZImageResult res;
    auto wall0 = std::chrono::steady_clock::now();
    if (req.dit_path.empty() || req.vae_path.empty() || req.te_path.empty()) {
        res.error = "Missing required --dit, --vae, or --te path";
        return res;
    }
    if (req.width < 64 || req.height < 64 || req.width > 2048 || req.height > 2048 ||
        (req.width % 16) != 0 || (req.height % 16) != 0) {
        res.error = "Width and height must be multiples of 16 in [64, 2048]";
        return res;
    }
    int steps = std::max(1, std::min(50, req.steps));

    // Stage 1: Built-in Qwen3-4B penultimate layer (-2) text encoder
    std::vector<float> txt_hidden;
    int n_txt = 0;
    {
        auto te_tok = std::make_unique<BpeTokenizer>();
        if (!gguf::is_gguf_spec(req.te_path) || !gguf::load_tokenizer_from_gguf(req.te_path, *te_tok)) {
            res.error = "Failed loading TE GGUF tokenizer: " + req.te_path;
            return res;
        }
        std::string wrapped = z_image_prompt_wrap(req.prompt);
        std::vector<int> ids = te_tok->encode(wrapped);
        if (ids.empty()) { res.error = "Empty tokenized prompt"; return res; }
        n_txt = (int)ids.size();

        auto te_eng = std::make_unique<DenseVulkanEngine>();
        te_eng->requested_gpu_idx = req.gpu_idx;
        te_eng->mtp_disabled = true;
        int te_ctx = std::max(512, n_txt + 64);
        if (!te_eng->load_model(req.te_path, "", te_ctx, req.threads, req.use_cache)) {
            teardown_vulkan_engine(*te_eng);
            res.error = "Failed loading TE model: " + req.te_path;
            return res;
        }
        int H_te = te_eng->model.cfg.hidden_size;
        if (H_te != 2560 || te_eng->model.cfg.num_hidden_layers < 2) {
            teardown_vulkan_engine(*te_eng);
            res.error = "Z-Image-Turbo requires Qwen3-4B TE (hidden_size=2560, got " + std::to_string(H_te) + ")";
            return res;
        }
        auto t_te0 = std::chrono::steady_clock::now();
        te_eng->reset();
        te_eng->capture_layer_idx = te_eng->model.cfg.num_hidden_layers - 2; // layer 34 (sd.cpp out_layers={35})
        int dummy[DenseVulkanEngine::MAX_PREFILL_B]{};
        const int te_bmax = te_eng->all_gpu_batch_active ? DenseVulkanEngine::MAX_PREFILL_B : DenseVulkanEngine::MAX_SPEC_B;
        txt_hidden.reserve((size_t)n_txt * (size_t)H_te);
        for (int off = 0; off < n_txt; off += te_bmax) {
            int bc = std::min(te_bmax, n_txt - off);
            te_eng->captured_hidden.clear();
            te_eng->verify_batch(ids.data() + off, bc, off, true, dummy);
            if ((int)te_eng->captured_hidden.size() != bc * H_te) {
                teardown_vulkan_engine(*te_eng);
                res.error = "TE penultimate layer capture failed";
                return res;
            }
            txt_hidden.insert(txt_hidden.end(), te_eng->captured_hidden.begin(), te_eng->captured_hidden.end());
        }
        res.te_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_te0).count();
        res.peak_vram_gib = std::max(res.peak_vram_gib, te_eng->vram_used_gib);
        teardown_vulkan_engine(*te_eng);
        res.leak_gib = std::max(res.leak_gib, std::fabs(te_eng->vram_used_gib));
    }

    // Stage 2: Z-Image-Turbo S3-DiT + Flux.1 2D VAE decoder (sequentially shares one VkDevice, low peak VRAM!)
    {
        auto img_eng = std::make_unique<DenseVulkanEngine>();
        img_eng->requested_gpu_idx = req.gpu_idx;
        if (!img_eng->init_vulkan()) {
            teardown_vulkan_engine(*img_eng);
            res.error = "Failed initializing Vulkan 1.2 device for DiT/VAE";
            return res;
        }
        ZImageDiTEngine dit;
        if (!dit.load(*img_eng, req.dit_path, req.lora_specs, req.threads)) {
            dit.free_vulkan(*img_eng);
            teardown_vulkan_engine(*img_eng);
            res.error = "Failed loading DiT model: " + req.dit_path;
            return res;
        }
        std::vector<float> latent;
        bool ok_dit = dit.generate_latent(*img_eng, txt_hidden.data(), n_txt,
                                          req.width, req.height, steps, req.shift, req.seed,
                                          latent, res.dit_ms);
        res.peak_vram_gib = std::max(res.peak_vram_gib, img_eng->vram_used_gib);
        dit.free_vulkan(*img_eng);
        if (!ok_dit) {
            teardown_vulkan_engine(*img_eng);
            res.error = "DiT latent generation failed";
            return res;
        }

        FluxVaeDecoder vae;
        if (!vae.load(*img_eng, req.vae_path, (uint32_t)req.height, (uint32_t)req.width)) {
            vae.free_vulkan(*img_eng);
            teardown_vulkan_engine(*img_eng);
            res.error = "Failed loading Flux VAE: " + req.vae_path;
            return res;
        }
        auto t_v0 = std::chrono::steady_clock::now();
        std::vector<uint8_t> rgb;
        bool ok_vae = vae.decode(*img_eng, latent.data(), (uint32_t)req.height, (uint32_t)req.width, rgb);
        res.vae_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_v0).count();
        res.peak_vram_gib = std::max(res.peak_vram_gib, img_eng->vram_used_gib);
        vae.free_vulkan(*img_eng);
        teardown_vulkan_engine(*img_eng);
        res.leak_gib = std::max(res.leak_gib, std::fabs(img_eng->vram_used_gib));
        if (!ok_vae) { res.error = "Flux VAE decode failed"; return res; }
        res.png_bytes = encode_png_rgb24(req.width, req.height, rgb.data());
        if (res.png_bytes.empty()) { res.error = "PNG encoding failed"; return res; }
    }

    res.n_txt = n_txt;
    res.total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    res.ok = true;
    return res;
}

// [v2.2-lora-api] Shared, unit-testable HTTP parsers for POST /v1/images/generations & POST /v1/models/load
static inline bool parse_image_generation_request(const std::string& body_str,
                                                  const HttpServerConfig& cfg,
                                                  const fs::path& loras_root,
                                                  ZImageRequest& ireq,
                                                  std::vector<ActiveLoraInfo>& out_active_loras,
                                                  std::string& out_err,
                                                  int& out_http_code) {
    out_active_loras.clear();
    out_err.clear();
    out_http_code = 200;
    if (cfg.dit_path.empty() || cfg.vae_path.empty() || cfg.te_path.empty()) {
        out_http_code = 503;
        out_err = "Image generation not configured (pass --dit, --vae, --te)";
        return false;
    }
    ireq = ZImageRequest{};
    ireq.dit_path   = cfg.dit_path;
    ireq.vae_path   = cfg.vae_path;
    ireq.te_path    = cfg.te_path;
    ireq.threads    = cfg.threads;
    ireq.gpu_idx    = cfg.gpu_idx;
    ireq.use_cache  = cfg.use_cache;
    ireq.lora_specs = cfg.lora_specs;

    if (!parse_json_string_field(body_str, "prompt", ireq.prompt) || ireq.prompt.empty()) {
        out_http_code = 400;
        out_err = "Missing required field 'prompt'";
        return false;
    }
    std::string sz_str;
    if (parse_json_string_field(body_str, "size", sz_str)) {
        int w = 0, h = 0;
        if (std::sscanf(sz_str.c_str(), "%dx%d", &w, &h) == 2 || std::sscanf(sz_str.c_str(), "%dX%d", &w, &h) == 2) {
            ireq.width = w; ireq.height = h;
        }
    } else {
        int w = 0, h = 0;
        if (parse_json_int_field(body_str, "width", w) && w > 0) ireq.width = w;
        if (parse_json_int_field(body_str, "height", h) && h > 0) ireq.height = h;
    }
    if (parse_json_int_field(body_str, "steps", ireq.steps)) ireq.steps_explicit = true;
    double sh_d = 3.0;
    if (parse_json_double_field(body_str, "shift", sh_d)) { ireq.shift = (float)sh_d; ireq.shift_explicit = true; }
    double sd_d = 42.0;
    if (parse_json_double_field(body_str, "seed", sd_d)) ireq.seed = (uint64_t)(sd_d >= 0.0 ? sd_d : 42.0);
    parse_json_string_field(body_str, "negative_prompt", ireq.neg_prompt);
    if (ireq.neg_prompt.empty()) parse_json_string_field(body_str, "neg_prompt", ireq.neg_prompt);
    double cfg_d = -1.0;
    if (parse_json_double_field(body_str, "cfg_scale", cfg_d) || parse_json_double_field(body_str, "cfg", cfg_d))
        ireq.cfg = (float)cfg_d;
    double st_d = 0.75;
    if (parse_json_double_field(body_str, "strength", st_d)) {
        ireq.strength = (float)st_d;
        ireq.strength_explicit = true;
    }
    parse_json_bool_field(body_str, "rgba", ireq.rgba);
    bool no_pc = false;
    if (parse_json_bool_field(body_str, "no_prefix_cache", no_pc) && no_pc) ireq.use_prefix_cache = false;
    bool pc_en = true;
    if (parse_json_bool_field(body_str, "prefix_cache", pc_en)) ireq.use_prefix_cache = pc_en;
    ireq.mmproj_path = cfg.mmproj_path; // never accept server filesystem paths from HTTP JSON

    std::vector<LoraRequestSpec> req_loras;
    bool has_loras_field = false;
    std::string lerr;
    if (!parse_loras_request_field(body_str, req_loras, has_loras_field, lerr)) {
        out_http_code = 400;
        out_err = lerr;
        return false;
    }
    if (has_loras_field) {
        std::vector<std::string> resolved_specs;
        if (!resolve_lora_request_stack(loras_root, req_loras, resolved_specs, out_active_loras, out_err, out_http_code)) {
            return false;
        }
        ireq.lora_specs = std::move(resolved_specs);
    } else {
        for (const auto& s : cfg.lora_specs) {
            ActiveLoraInfo ai = sanitize_lora_spec_info(s, loras_root);
            if (!ai.name.empty()) out_active_loras.push_back(std::move(ai));
        }
    }

    std::vector<std::string> raw_refs;
    parse_json_string_array_field(body_str, "ref_images", raw_refs, 4);
    if (raw_refs.empty()) {
        std::string single_ref;
        if (parse_json_string_field(body_str, "ref", single_ref) && !single_ref.empty())
            raw_refs.push_back(single_ref);
    }
    if (raw_refs.empty()) {
        std::string single_img;
        if (parse_json_string_field(body_str, "image", single_img) && !single_img.empty()) {
            raw_refs.push_back(single_img);
        } else {
            parse_json_string_array_field(body_str, "image", raw_refs, 4);
        }
    }
    for (const auto& uri : raw_refs) {
        std::vector<uint8_t> img_bytes;
        std::string mime, rerr;
        if (!vision::parse_data_image_uri(uri, img_bytes, mime, rerr)) {
            out_http_code = 400;
            out_err = rerr;
            return false;
        }
        if (mime != "image/png" && mime != "image/jpeg" && mime != "image/jpg" &&
            mime != "image/webp" && mime != "image/gif") {
            out_http_code = 400;
            out_err = "Unsupported ref image MIME type (allowed: png, jpeg, webp, gif)";
            return false;
        }
        ireq.ref_encoded_mem.push_back(std::move(img_bytes));
    }
    return true;
}

struct ModelLoadParsedRequest {
    std::string model_id;
    std::string model_path;
    bool has_model = false;
    bool has_loras = false;
    std::vector<LoraRequestSpec> lora_reqs;
    std::vector<std::string> resolved_lora_specs;
    std::vector<ActiveLoraInfo> display_loras;
};

static inline bool parse_model_load_request(const std::string& body_str,
                                            const fs::path& loras_root,
                                            ModelLoadParsedRequest& out,
                                            std::string& out_err,
                                            int& out_http_code) {
    out = ModelLoadParsedRequest{};
    out_err.clear();
    out_http_code = 200;

    parse_json_string_field(body_str, "id", out.model_id);
    if (out.model_id.empty()) parse_json_string_field(body_str, "model", out.model_id);
    parse_json_string_field(body_str, "path", out.model_path);
    out.has_model = (!out.model_id.empty() || !out.model_path.empty());

    std::string lerr;
    if (!parse_loras_request_field(body_str, out.lora_reqs, out.has_loras, lerr)) {
        out_http_code = 400;
        out_err = lerr;
        return false;
    }
    if (!out.has_model && !out.has_loras) {
        out_http_code = 400;
        out_err = "Request must specify 'model'/'id'/'path' and/or 'loras'";
        return false;
    }
    if (out.has_loras) {
        if (!resolve_lora_request_stack(loras_root, out.lora_reqs,
                                        out.resolved_lora_specs, out.display_loras,
                                        out_err, out_http_code)) {
            return false;
        }
    }
    return true;
}

static std::string execute_decision_json(DenseVulkanEngine& eng, const BpeTokenizer& tok,
                                         const std::string& model_name, const std::string& body,
                                         int& out_http_code) {
    DecisionRequest dreq;
    std::string err;
    if (!parse_decision_request(body, eng.model.cfg, tok, dreq, err)) {
        out_http_code = 400;
        return "{\"error\":\"" + json_escape(err) + "\"}";
    }
    auto t0 = std::chrono::steady_clock::now();
    auto batches = prepare_decision_batches(dreq, eng.model.cfg, tok);
    std::vector<DecisionAnswer> answers(dreq.questions.size());
    int total_in_toks = 0;

    for (const auto& b : batches) {
        total_in_toks += (int)b.input_ids.size();
        auto hiddens = eng.forward_bidir_hidden(b.input_ids, b.pos_ids, b.seg_ids, b.layout_mode, b.readout_indices);
        for (size_t ri = 0; ri < b.question_indices.size(); ++ri) {
            int qi = b.question_indices[ri];
            const auto& q = dreq.questions[qi];
            std::vector<float> probs = eng.score_candidate_tokens(hiddens[ri].data(), q.candidate_tok_ids, q.temperature);
            int best = 0;
            double exp_sc = 0.0;
            for (size_t k = 0; k < probs.size(); ++k) {
                if (probs[k] > probs[best]) best = (int)k;
                exp_sc += (double)k * (double)probs[k];
            }
            DecisionAnswer ans;
            ans.name = q.name;
            ans.type = q.type;
            ans.options = q.options;
            ans.probs = std::move(probs);
            ans.best_idx = best;
            ans.expected_score = exp_sc;
            answers[qi] = std::move(ans);
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    out_http_code = 200;
    return format_decision_response_json(model_name, answers, total_in_toks, ms, eng.vram_used_gib);
}

static inline void read_spec_stats(const DenseVulkanEngine& eng, bool& out_en, const char*& out_mode, uint64_t& out_acc, uint64_t& out_draft) {
    if (eng.mtp_active) { // [v1.2-mtp]
        out_en = true;
        out_mode = "mtp";
        out_acc = eng.mtp_acc_tot;
        out_draft = eng.mtp_draft_tot;
    } else if (eng.dual_brain_active && eng.spec_k > 0) {
        out_en = true;
        out_mode = "draft";
        out_acc = eng.spec_accept_tot;
        out_draft = eng.spec_draft_tot;
    } else if (eng.ngram_spec_enabled && !eng.model.cfg.is_dory2 && (eng.all_gpu_batch_active || eng.model.cfg.is_moe)) {
        out_en = true;
        out_mode = "ngram";
        out_acc = eng.ngram_acc_tot;
        out_draft = eng.ngram_draft_tot;
    } else if (eng.ngram_spec_enabled) {
        out_en = true;
        out_mode = "ngram_standby";
        out_acc = eng.ngram_acc_tot;
        out_draft = eng.ngram_draft_tot;
    } else {
        out_en = false;
        out_mode = "off";
        out_acc = 0;
        out_draft = 0;
    }
}

static inline const char* read_kv_mode(const DenseVulkanEngine& eng) {
    if (eng.kv_vault.active) return "kv_vault_vram";
    if (eng.kv_s8_active) return eng.kv_on_host ? "host_pcie_8bit" : "gpu_vram_8bit";
    return eng.kv_on_host ? "host_pcie_4bit" : "gpu_vram_4bit";
}

static inline const char* read_quant_label(const DenseVulkanEngine& eng) {
    if (eng.model.cfg.is_dory2 && eng.model.dory.present) {
        const uint8_t tf = eng.model.dory.trunk_fmt;
        const uint8_t sf = eng.model.dory.shexp_fmt;
        const uint8_t ef = eng.model.dory.moe_exp_fmt;
        if (tf == 0 && ef == 0) return "BF16-lossless";
        if (eng.model.cfg.is_moe) {
            if (tf == 1 && sf == 2 && ef == 2) return "S8-Trunk + S4-ShExp + S4-MoE";
            if (tf == 1 && sf == 1 && ef == 2) return "S8-Trunk + S4-MoE";
            if (tf == 1 && sf == 1 && ef == 1) return "S8-All";
            if (tf == 2 && sf == 2 && ef == 2) return "4-bit S4";
        } else {
            if (tf == 1) return "S8-JIT";
            if (tf == 2) return "4-bit S4";
        }
    }
    if (eng.s8_active) return "S8-BB + S4-MoE";
    if (eng.gpu_s2_active || (eng.dual_brain_active && eng.use_cold_s2)) return "Mixed 4-bit / 2-bit";
    if (eng.dual_brain_active && eng.use_cold_s3) return "Mixed 4-bit / 3-bit";
    return "4-bit S4";
}

static bool match_model_in_catalog(const std::vector<ScannedModel>& list, const std::string& req_model,
                                   ScannedModel& out_match, bool& out_traversal) {
    out_traversal = false;
    if (req_model.empty()) return false;
    if (req_model.size() > 4096 || has_ctrl_chars(req_model) || has_dotdot_segment(req_model)) {
        out_traversal = true;
        return false;
    }
    std::string rl = to_lower_ascii(req_model);
    if (ends_with_ascii(rl, ":latest")) rl.resize(rl.size() - 7);
    auto strip_gguf = [](std::string s) {
        if (ends_with_ascii(s, ".gguf")) s.resize(s.size() - 5);
        return s;
    };
    std::string rl_stem = strip_gguf(rl);
    for (const auto& m : list) {
        if (m.id == req_model || m.name == req_model || m.canon_path == req_model) {
            out_match = m; return true;
        }
    }
    for (const auto& m : list) {
        std::string nl = to_lower_ascii(m.name);
        std::string il = to_lower_ascii(m.id);
        if (il == rl || nl == rl || strip_gguf(nl) == rl_stem || strip_gguf(il) == rl_stem) {
            out_match = m; return true;
        }
    }
    return false;
}

static std::string format_health_json(const HealthSnapshot& hs, bool switching, const std::string& alias, bool auth_req) {
    std::ostringstream os;
    os.setf(std::ios::fixed);
    os.precision(3);
    const char* st_str = switching ? "loading model" : (hs.loaded ? "ok" : "no model loaded");
    os << "{\"status\":\"" << st_str << "\""
       << ",\"ok\":" << ((hs.loaded && !switching) ? "true" : "false")
       << ",\"switching\":" << (switching ? "true" : "false")
       << ",\"auth_required\":" << (auth_req ? "true" : "false")
       << ",\"model\":\"" << json_escape(hs.model) << "\""
       << ",\"alias\":\"" << json_escape(alias) << "\""
       << ",\"id\":\"" << json_escape(hs.id) << "\""
       << ",\"arch\":\"" << json_escape(hs.arch) << "\""
       << ",\"gpu_name\":\"" << json_escape(hs.gpu_name) << "\""
       << ",\"is_moe\":" << (hs.is_moe ? "true" : "false")
       << ",\"is_dory2\":" << (hs.is_dory2 ? "true" : "false")
       << ",\"dory_loops\":" << hs.dory_loops
       << ",\"dory_default_loops\":" << hs.dory_default_loops
       << ",\"dory_max_loops\":" << hs.dory_max_loops
       << ",\"dory_auto_loops\":" << (hs.dory_auto_loops ? "true" : "false")
       << ",\"default_think_budget\":" << hs.default_think_budget
       << ",\"default_think_loop_exit\":" << (hs.default_think_loop_exit ? "true" : "false")
       << ",\"default_rep_pen\":" << hs.default_rep_pen
       << ",\"decision_model\":" << (hs.decision_model ? "true" : "false")
       << ",\"supports_muse_rs\":" << (hs.supports_muse_rs ? "true" : "false")
       << ",\"supports_thinking\":" << (hs.supports_thinking ? "true" : "false")
       << ",\"vision\":" << (hs.vision ? "true" : "false") // [v2.0-vision]
       << ",\"warm_cache\":" << (hs.warm_cache ? "true" : "false")
       << ",\"quant\":\"" << json_escape(hs.quant) << "\""
       << ",\"backend\":\"Vulkan 1.2 (0% CUDA, 0% Python)\""
       << ",\"vram_gib\":" << hs.vram_gib
       << ",\"vram_total_gib\":" << hs.vram_total_gib
       << ",\"max_ctx\":" << hs.max_ctx
       << ",\"kv_mode\":\"" << json_escape(hs.kv_mode) << "\""
       << ",\"default_temp\":" << hs.default_temp
       << ",\"default_top_p\":" << hs.default_top_p
       << ",\"default_top_k\":" << hs.default_top_k
       << ",\"spec_enabled\":" << (hs.spec_enabled ? "true" : "false")
       << ",\"spec_mode\":\"" << json_escape(hs.spec_mode) << "\""
       << ",\"spec_acc\":" << hs.spec_acc
       << ",\"spec_draft\":" << hs.spec_draft
       << ",\"loras_enabled\":" << (hs.loras_enabled ? "true" : "false")
       << ",\"loras\":" << format_active_loras_json_array(hs.active_loras)
       << ",\"image_gen_enabled\":" << (hs.image_gen_enabled ? "true" : "false")
       << ",\"image_arch\":\"" << json_escape(hs.image_arch) << "\"";
    os.precision(1);
    if (hs.spec_draft > 0) os << ",\"spec_pct\":" << (100.0 * (double)hs.spec_acc / (double)hs.spec_draft);
    else os << ",\"spec_pct\":null";
    os << "}";
    return os.str();
}

static bool parse_http_request_line(const std::string& req, std::string& out_method, std::string& out_path) {
    size_t sp1 = req.find(' ');
    if (sp1 == std::string::npos || sp1 == 0) return false;
    size_t sp2 = req.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    out_method = req.substr(0, sp1);
    std::string target = req.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qm = target.find('?');
    out_path = (qm == std::string::npos) ? target : target.substr(0, qm);
    return true;
}

static void run_http_server_managed(std::unique_ptr<DenseVulkanEngine> eng_ptr,
                                    std::unique_ptr<BpeTokenizer> tok_ptr,
                                    const HttpServerConfig& cfg) {
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[OROCHI ERR] WSAStartup failed\n"); std::exit(1);
    }
#else
    signal(SIGPIPE, SIG_IGN);
#endif
    orochi::bouncer::install_signal_handlers(); // [v2.2-bouncer] graceful SIGTERM/SIGINT teardown
    in_addr bind_addr{};
    if (!resolve_host_ipv4(cfg.host, bind_addr)) {
        fprintf(stderr, "[OROCHI ERR] Invalid --host IPv4 address '%s'\n", cfg.host.c_str()); std::exit(1);
    }
    oro_sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == ORO_INVALID_SOCK) {
        fprintf(stderr, "[OROCHI ERR] Cannot create socket\n"); std::exit(1);
    }
    int opt = 1; setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));
    sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_addr = bind_addr; addr.sin_port = htons((uint16_t)cfg.port);
    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(srv, 32) != 0) {
        fprintf(stderr, "[OROCHI ERR] Cannot bind %s:%d\n", cfg.host.c_str(), cfg.port); std::exit(1);
    }

    const char* env_models_dir = std::getenv("OROCHI_MODELS_DIR");
    std::string explicit_models_dir = !cfg.models_dir.empty() ? cfg.models_dir : (env_models_dir ? env_models_dir : "");
    fs::path models_root = derive_models_root(cfg.initial_model_spec, explicit_models_dir);
    const char* env_loras_dir = std::getenv("OROCHI_LORAS_DIR");
    std::string explicit_loras_dir = !cfg.loras_dir.empty() ? cfg.loras_dir : (env_loras_dir ? env_loras_dir : "");
    fs::path loras_root = resolve_loras_root_dir(explicit_loras_dir); // [v2.2-lora-api]
    const bool image_gen_enabled = (!cfg.dit_path.empty() && !cfg.vae_path.empty() && !cfg.te_path.empty());
    std::string image_arch_label;
    if (image_gen_enabled) {
        if (is_flux3_dit_gguf(cfg.dit_path)) image_arch_label = "flux3";
        else if (is_qwen21_dit_gguf(cfg.dit_path)) image_arch_label = "qwen-image-2.1";
        else image_arch_label = "z-image-turbo";
    }
    std::error_code ec0;
    fs::path current_canon = fs::canonical(fs::path(cfg.initial_model_spec), ec0);
    if (ec0) current_canon.clear();
    const fs::path initial_canon = current_canon;
    std::string model_name = !cfg.display_name.empty() ? cfg.display_name : make_display_name(cfg.initial_model_spec, models_root);
    std::string current_rel_id = (!current_canon.empty() && !models_root.empty() && is_path_within_root(current_canon, models_root))
                               ? path_to_posix_rel(current_canon, models_root) : model_name;
    bool can_hot_switch = !models_root.empty() && fs::is_directory(models_root, ec0) && !ec0;
    const bool auth_enabled = !cfg.api_key.empty();
    std::vector<std::string> active_lora_specs = cfg.lora_specs; // [v2.2-lora-api]

    printf("[BLACKADDER HTTP] Live on http://%s:%d | model=%s | alias=%s | auth=%s | root=%s | loras=%s | 0%% Python · 0%% CUDA\n",
           cfg.host.c_str(), cfg.port, model_name.c_str(),
           cfg.alias.empty() ? "-" : cfg.alias.c_str(),
           auth_enabled ? "ON" : "OFF",
           can_hot_switch ? models_root.string().c_str() : "(disabled)",
           !loras_root.empty() ? loras_root.string().c_str() : "(disabled)");
    fflush(stdout);

    std::mutex gpu_mu;
    std::mutex meta_mu;
    std::atomic<bool> is_switching{false};
    HealthSnapshot health;
    BgJobState bg;
    std::thread bg_worker;
    uint64_t next_job_id = 1;

    std::vector<std::pair<std::string, std::string>> cached_msgs;
    std::vector<ChatMessage> cached_rich_msgs;
    std::string cached_tools_raw;
    std::string cached_tool_choice_raw;
    std::vector<int> cached_tok_ids;
    bool cached_think = false;
    int cached_rs = -1;
    int server_default_dory_loops = eng_ptr ? eng_ptr->model.cfg.dory_num_loops : 2; // [v2.6-dory2-steering]

    auto clear_prompt_cache = [&]() {
        cached_msgs.clear();
        cached_rich_msgs.clear();
        cached_tools_raw.clear();
        cached_tool_choice_raw.clear();
        cached_tok_ids.clear();
        cached_think = false;
        cached_rs = -1;
    };

    auto refresh_health_locked = [&]() {
        HealthSnapshot hs;
        if (eng_ptr && tok_ptr) {
            hs.loaded = true;
            hs.model = model_name;
            hs.id = current_rel_id;
            hs.quant = read_quant_label(*eng_ptr);
            hs.arch = eng_ptr->model.cfg.model_type;
            hs.gpu_name = eng_ptr->gpu_name;
            hs.is_moe = eng_ptr->model.cfg.is_moe;
            hs.is_dory2 = eng_ptr->model.cfg.is_dory2;
            hs.dory_loops = eng_ptr->model.cfg.is_dory2 ? eng_ptr->model.cfg.dory_num_loops : 0;
            hs.dory_default_loops = eng_ptr->model.cfg.is_dory2 ? server_default_dory_loops : 0;
            hs.dory_max_loops = eng_ptr->model.cfg.is_dory2 ? eng_ptr->model.cfg.dory_max_loops : 0;
            hs.dory_auto_loops = cfg.dory_auto_loops;
            hs.default_think_budget = cfg.has_default_think_budget ? cfg.default_think_budget
                                    : (eng_ptr->model.cfg.is_dory2 ? 2048 : 0);
            hs.default_think_loop_exit = cfg.has_default_think_loop_exit ? cfg.default_think_loop_exit
                                       : eng_ptr->model.cfg.is_dory2;
            hs.default_rep_pen = cfg.has_default_rep_pen ? cfg.default_rep_pen : 1.0f;
            hs.decision_model = eng_ptr->model.cfg.is_decision_model;
            hs.supports_muse_rs = is_muse_template(*tok_ptr);
            hs.supports_thinking = eng_ptr->model.cfg.supports_thinking || hs.supports_muse_rs ||
                                   is_nemotron_cascade_template(*tok_ptr, eng_ptr->model.cfg) ||
                                   (tok_ptr->token_to_id("<|turn>") >= 0);
            hs.vision = eng_ptr->vision_active; // [v2.0-vision]
            hs.warm_cache = !current_canon.empty() && find_warm_cache(current_canon).warm;
            hs.vram_gib = eng_ptr->vram_used_gib;
            hs.vram_total_gib = (double)eng_ptr->total_vram_bytes / 1073741824.0;
            hs.max_ctx = eng_ptr->max_ctx;
            hs.kv_mode = read_kv_mode(*eng_ptr);
            hs.loras.clear();
            hs.active_loras.clear();
            for (const auto& sp : eng_ptr->lora_specs) { // [v2.2-lora-api] sanitized (never leak host paths)
                ActiveLoraInfo ai = sanitize_lora_spec_info(sp, loras_root);
                if (!ai.name.empty()) {
                    hs.loras.push_back(format_active_lora_display(ai));
                    hs.active_loras.push_back(std::move(ai));
                }
            }
            hs.loras_enabled = !loras_root.empty();
            hs.image_gen_enabled = image_gen_enabled;
            hs.image_arch = image_arch_label;
            hs.default_temp = cfg.has_default_temp ? cfg.default_temp
                            : (eng_ptr->model.cfg.default_temp > 0.0f ? eng_ptr->model.cfg.default_temp : 0.6f);
            hs.default_top_p = cfg.has_default_top_p ? cfg.default_top_p
                             : (eng_ptr->model.cfg.default_top_p > 0.0f ? eng_ptr->model.cfg.default_top_p : 0.95f);
            hs.default_top_k = cfg.has_default_top_k ? cfg.default_top_k
                             : (eng_ptr->model.cfg.default_top_k > 0 ? eng_ptr->model.cfg.default_top_k : 40);
            const char* sm = "off";
            read_spec_stats(*eng_ptr, hs.spec_enabled, sm, hs.spec_acc, hs.spec_draft);
            hs.spec_mode = sm;
        }
        std::lock_guard<std::mutex> mlk(meta_mu);
        health = std::move(hs);
    };
    refresh_health_locked();

    auto update_bg_engine_telemetry = [&](DenseVulkanEngine& eng) {
        bool sp_en = false; const char* sp_m = "off"; uint64_t sp_a = 0, sp_d = 0;
        read_spec_stats(eng, sp_en, sp_m, sp_a, sp_d);
        double vt = (double)eng.total_vram_bytes / 1073741824.0;
        const char* kvm = read_kv_mode(eng);
        {
            std::lock_guard<std::mutex> lk(bg.state_mu);
            bg.vram_gib = eng.vram_used_gib;
            bg.vram_total_gib = vt;
            bg.max_ctx = eng.max_ctx;
            bg.kv_mode = kvm;
            bg.spec_enabled = sp_en;
            bg.spec_mode = sp_m;
            bg.spec_acc = sp_a;
            bg.spec_draft = sp_d;
        }
        {
            std::lock_guard<std::mutex> mlk(meta_mu);
            health.vram_gib = eng.vram_used_gib;
            health.spec_enabled = sp_en;
            health.spec_mode = sp_m;
            health.spec_acc = sp_a;
            health.spec_draft = sp_d;
        }
    };

    auto build_prompt_ids_locked = [&](const std::vector<std::pair<std::string, std::string>>& msgs, bool think, int rs) -> std::vector<int> {
        DenseVulkanEngine& eng = *eng_ptr;
        const BpeTokenizer& tok = *tok_ptr;
        if (!cached_msgs.empty() && msgs.size() > cached_msgs.size() &&
            cached_think == think && cached_rs == rs &&
            !cached_tok_ids.empty() && cached_tok_ids.size() == eng.kv_tok_ids.size()) {
            bool match = true;
            for (size_t i = 0; i < cached_msgs.size(); ++i) {
                if (msgs[i].first != cached_msgs[i].first) { match = false; break; }
                if (msgs[i].second != cached_msgs[i].second) {
                    if (msgs[i].first == "assistant" && strip_think_block(msgs[i].second) == strip_think_block(cached_msgs[i].second)) continue;
                    match = false; break;
                }
            }
            if (match) {
                std::vector<int> out = cached_tok_ids;
                std::string sfx = format_chat_suffix(tok, eng.model.cfg, msgs, cached_msgs.size(), think, rs);
                std::vector<int> s_ids = tok.encode(sfx);
                out.insert(out.end(), s_ids.begin(), s_ids.end());
                return out;
            }
        }
        std::string chat = format_chat_msgs(tok, eng.model.cfg, msgs, think, rs);
        return tok.encode(chat);
    };

    auto build_rich_prompt_ids_locked = [&](const std::vector<ChatMessage>& rmsgs,
                                            const std::vector<ToolDef>& tools,
                                            const ToolChoiceSpec& tc,
                                            const std::string& t_raw,
                                            const std::string& tc_raw,
                                            bool think, int rs) -> std::vector<int> {
        DenseVulkanEngine& eng = *eng_ptr;
        const BpeTokenizer& tok = *tok_ptr;
        auto norm_tc = [](const std::string& s) -> std::string {
            std::string m = cf_minify_json_ws(s);
            return (m.empty() || m == "null") ? std::string("\"auto\"") : m;
        };
        if (!cached_rich_msgs.empty() &&
            cf_minify_json_ws(cached_tools_raw) == cf_minify_json_ws(t_raw) &&
            norm_tc(cached_tool_choice_raw) == norm_tc(tc_raw) &&
            cached_think == think && cached_rs == rs &&
            !cached_tok_ids.empty() && cached_tok_ids.size() == eng.kv_tok_ids.size() &&
            chat_messages_match_for_cache(rmsgs, cached_rich_msgs)) {
            int eos_id = is_muse_template(tok) ? tok.token_to_id("<|eot|>") : tok.token_to_id("<|im_end|>");
            bool prev_ended_eos = (eos_id >= 0 && cached_tok_ids.back() == eos_id);
            std::string sfx;
            if (format_chat_suffix_ex(tok, eng.model.cfg, rmsgs, cached_rich_msgs.size(),
                                      tools, tc, think, rs, prev_ended_eos, sfx)) {
                std::vector<int> out = cached_tok_ids;
                std::vector<int> s_ids = tok.encode(sfx);
                out.insert(out.end(), s_ids.begin(), s_ids.end());
                return out;
            }
        }
        std::string chat_txt = format_chat_msgs_ex(tok, eng.model.cfg, rmsgs, tools, tc, think, rs);
        return tok.encode(chat_txt);
    };

    auto load_model_pair = [&](const fs::path& target_canon, const std::vector<std::string>& next_lora_specs,
                               std::unique_ptr<DenseVulkanEngine>& out_eng,
                               std::unique_ptr<BpeTokenizer>& out_tok, std::string& out_err) -> bool {
        std::string spec = target_canon.string();
        auto nt = std::make_unique<BpeTokenizer>();
        bool tok_ok = gguf::is_gguf_spec(spec)
            ? gguf::load_tokenizer_from_gguf(spec, *nt)
            : nt->load(spec);
        if (!tok_ok) {
            out_err = "Failed to load model tokenizer";
            return false;
        }
        auto ne = std::make_unique<DenseVulkanEngine>();
        ne->requested_gpu_idx = cfg.gpu_idx;
        ne->ngram_spec_enabled = cfg.ngram_spec;
        ne->lora_specs = next_lora_specs;      // [v2.2-lora-api] per-load multi-LoRA stack
        ne->mmproj_path = cfg.mmproj_path;     // [v2.0-vision]
        ne->mtp_draft_max = cfg.mtp_draft_max; // [v1.2-mtp]
        ne->mtp_disabled = cfg.no_mtp;         // [v1.2-mtp]
        if (!ne->load_model(spec, "", cfg.ctx, cfg.threads, cfg.use_cache)) {
            teardown_vulkan_engine(*ne);
            out_err = "Engine load_model failed (check VRAM / GGUF / LoRA compatibility)";
            return false;
        }
        register_eos_tokens(*nt, ne->model.cfg);
        pin_core_tokens(*nt, *ne);
        out_eng = std::move(ne);
        out_tok = std::move(nt);
        return true;
    };

    auto perform_model_switch = [&](const fs::path& target_canon, const std::vector<std::string>& next_lora_specs,
                                    std::string& out_err, bool& out_restored,
                                    double& out_sw_sec, std::string& out_prev_name) -> bool {
        // Cancel and join any running generation thread BEFORE locking gpu_mu (zero UAF / deadlock!)
        bg.cancel_req.store(true);
        if (bg_worker.joinable()) bg_worker.join();
        bg.cancel_req.store(false);

        auto t_sw0 = std::chrono::steady_clock::now();
        is_switching.store(true);
        {
            std::lock_guard<std::mutex> lk(bg.state_mu);
            bg.phase = "switching";
            bg.error.clear();
        }

        fs::path prev_canon = current_canon;
        out_prev_name = model_name;
        std::string prev_rel = current_rel_id;
        std::vector<std::string> prev_loras = active_lora_specs;
        out_err.clear();
        out_restored = false;
        bool ok = false;
        {
            std::lock_guard<std::mutex> glk(gpu_mu);
            clear_prompt_cache();

            if (eng_ptr) {
                teardown_vulkan_engine(*eng_ptr);
                eng_ptr.reset();
            }
            tok_ptr.reset();

            printf("[BLACKADDER SWITCH] Unloaded '%s' -> loading '%s' (loras=%zu) ...\n",
                   out_prev_name.c_str(), target_canon.string().c_str(), next_lora_specs.size());
            fflush(stdout);

            std::unique_ptr<DenseVulkanEngine> next_eng;
            std::unique_ptr<BpeTokenizer> next_tok;
            if (load_model_pair(target_canon, next_lora_specs, next_eng, next_tok, out_err)) {
                eng_ptr = std::move(next_eng);
                tok_ptr = std::move(next_tok);
                server_default_dory_loops = eng_ptr ? eng_ptr->model.cfg.dory_num_loops : 2;
                current_canon = target_canon;
                active_lora_specs = next_lora_specs;
                current_rel_id = (!models_root.empty() && is_path_within_root(current_canon, models_root))
                               ? path_to_posix_rel(current_canon, models_root)
                               : make_display_name(current_canon.string(), models_root);
                model_name = (!cfg.alias.empty() && !initial_canon.empty() && current_canon == initial_canon) ? cfg.alias : current_rel_id;
                ok = true;
            } else {
                fprintf(stderr, "[BLACKADDER SWITCH ERR] %s — attempting rollback to '%s'\n",
                        out_err.c_str(), prev_canon.string().c_str());
                if (!prev_canon.empty()) {
                    std::string rb_err;
                    std::unique_ptr<DenseVulkanEngine> rb_eng;
                    std::unique_ptr<BpeTokenizer> rb_tok;
                    if (load_model_pair(prev_canon, prev_loras, rb_eng, rb_tok, rb_err)) {
                        eng_ptr = std::move(rb_eng);
                        tok_ptr = std::move(rb_tok);
                        server_default_dory_loops = eng_ptr ? eng_ptr->model.cfg.dory_num_loops : 2;
                        current_canon = prev_canon;
                        current_rel_id = prev_rel;
                        model_name = out_prev_name;
                        active_lora_specs = prev_loras;
                        out_restored = true;
                    }
                }
            }
            refresh_health_locked();
        }
        out_sw_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sw0).count();
        {
            std::lock_guard<std::mutex> lk(bg.state_mu);
            bg.phase = "idle";
            bg.job_id = 0;
            bg.pf_done = 0; bg.pf_total = 0; bg.pf_cached = 0;
            bg.pf_ms = 0.0; bg.pf_tps = 0.0;
            bg.tok_count = 0; bg.tps = 0.0; bg.sec = 0.0;
            bg.text.clear();
            bg.error = ok ? "" : out_err;
            if (eng_ptr) {
                bool sp_en = false; const char* sp_m = "off"; uint64_t sp_a = 0, sp_d = 0;
                read_spec_stats(*eng_ptr, sp_en, sp_m, sp_a, sp_d);
                bg.vram_gib = eng_ptr->vram_used_gib;
                bg.vram_total_gib = (double)eng_ptr->total_vram_bytes / 1073741824.0;
                bg.max_ctx = eng_ptr->max_ctx;
                bg.kv_mode = read_kv_mode(*eng_ptr);
                bg.spec_enabled = sp_en;
                bg.spec_mode = sp_m;
                bg.spec_acc = sp_a;
                bg.spec_draft = sp_d;
            }
        }
        is_switching.store(false);
        return ok;
    };

    auto maybe_autoswitch_model = [&](const std::string& req_model, int& out_err_code, std::string& out_err_json) -> bool {
        if (req_model.empty()) return true;
        if (req_model == model_name || req_model == current_rel_id || (!cfg.alias.empty() && req_model == cfg.alias)) return true;
        if (!current_canon.empty() && req_model == current_canon.filename().string()) return true;
        if (!can_hot_switch) return true;
        std::vector<ScannedModel> catalog = scan_models_dir(models_root, current_canon);
        ScannedModel hit; bool is_trav = false;
        if (!match_model_in_catalog(catalog, req_model, hit, is_trav)) {
            if (is_trav) {
                out_err_code = 403;
                out_err_json = "{\"error\":{\"message\":\"Invalid model identifier\",\"type\":\"invalid_request_error\"}}";
                return false;
            }
            return true; // unknown external name (e.g. "gpt-4") -> serve on active model
        }
        if (hit.active) return true;
        fs::path target_canon;
        std::string val_err;
        if (!validate_switch_target(models_root, hit.id, "", target_canon, val_err)) {
            out_err_code = 403;
            out_err_json = "{\"error\":{\"message\":\"" + json_escape(val_err) + "\",\"type\":\"invalid_request_error\"}}";
            return false;
        }
        std::string sw_err, prev_name; bool restored = false; double sw_sec = 0.0;
        if (!perform_model_switch(target_canon, cfg.lora_specs, sw_err, restored, sw_sec, prev_name)) {
            out_err_code = 500;
            out_err_json = "{\"error\":{\"message\":\"Auto-switch failed: " + json_escape(sw_err) + "\",\"type\":\"server_error\"}}";
            return false;
        }
        printf("[BLACKADDER AUTO-SWITCH] Switched to '%s' in %.2fs\n", model_name.c_str(), sw_sec);
        fflush(stdout);
        return true;
    };

    while (!orochi::bouncer::shutdown_requested()) {
        int rdy = orochi::bouncer::wait_socket_readable(srv, 200);
        if (rdy == 0) continue;
        if (rdy < 0) {
            if (orochi::bouncer::shutdown_requested()) break;
            continue;
        }
        oro_sock_t cli = accept(srv, nullptr, nullptr);
        if (cli == ORO_INVALID_SOCK) continue;
        int nd = 1; setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, (const char*)&nd, sizeof(nd));
        oro_set_recv_timeout(cli, 15000);

        auto reply_raw = [&](int code, const char* ctype, const std::string& body, bool head_only = false) -> bool {
            std::ostringstream os;
            os << "HTTP/1.1 " << code << " " << http_reason(code)
               << "\r\nContent-Type: " << ctype
               << "\r\nCache-Control: no-store\r\n" << sse_cors_headers()
               << "Content-Length: " << body.size() << "\r\nConnection: close\r\n\r\n";
            if (!head_only) os << body;
            std::string s = os.str();
            bool ok = send_all(cli, s.data(), s.size());
            oro_close_sock(cli);
            return ok;
        };
        auto reply_http = [&](int code, const std::string& body, bool head_only = false) -> bool {
            return reply_raw(code, "application/json", body, head_only);
        };

        std::string req;
        char buf[8192];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos && req.size() < ORO_MAX_HDR_BYTES) {
            auto n = recv(cli, buf, (int)sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, (size_t)n);
            hdr_end = req.find("\r\n\r\n");
        }
        if (hdr_end == std::string::npos) {
            oro_close_sock(cli);
            continue;
        }
        std::string method, req_path;
        if (!parse_http_request_line(req.substr(0, hdr_end), method, req_path)) {
            reply_http(400, "{\"error\":\"bad request line\"}");
            continue;
        }

        std::string body_str;
        std::string hdrs_raw = req.substr(0, hdr_end);
        std::string hdrs_low = to_lower_ascii(hdrs_raw);
        bool body_too_large = false;
        {
            size_t clp = hdrs_low.find("\r\ncontent-length:");
            if (clp != std::string::npos) {
                const char* nump = hdrs_low.c_str() + clp + 17;
                while (*nump == ' ' || *nump == '\t') ++nump;
                char* endp = nullptr;
                unsigned long long cl = std::strtoull(nump, &endp, 10);
                if (endp == nump || *nump == '-') {
                    reply_http(400, "{\"error\":\"invalid content-length\"}");
                    continue;
                }
                if (cl > ORO_MAX_BODY_BYTES) {
                    body_too_large = true;
                } else {
                    while (req.size() < hdr_end + 4 + (size_t)cl) {
                        auto m = recv(cli, buf, (int)sizeof(buf), 0);
                        if (m <= 0) break;
                        req.append(buf, (size_t)m);
                    }
                    if (req.size() >= hdr_end + 4) {
                        body_str = req.substr(hdr_end + 4, std::min<size_t>((size_t)cl, req.size() - (hdr_end + 4)));
                    }
                }
            } else if (hdrs_low.find("transfer-encoding: chunked") != std::string::npos) {
                while (req.find("\r\n0\r\n", hdr_end) == std::string::npos &&
                       req.find("0\r\n\r\n", hdr_end) == std::string::npos &&
                       req.size() < ORO_MAX_BODY_BYTES + ORO_MAX_HDR_BYTES) {
                    auto m = recv(cli, buf, (int)sizeof(buf), 0);
                    if (m <= 0) break;
                    req.append(buf, (size_t)m);
                }
                std::string raw = req.substr(hdr_end + 4);
                size_t p = 0;
                while (p < raw.size()) {
                    size_t crlf = raw.find("\r\n", p);
                    if (crlf == std::string::npos) break;
                    std::string sz_tok = raw.substr(p, crlf - p);
                    size_t semi = sz_tok.find(';');
                    if (semi != std::string::npos) sz_tok.resize(semi);
                    while (!sz_tok.empty() && (sz_tok.front() == ' ' || sz_tok.front() == '\t')) sz_tok.erase(sz_tok.begin());
                    if (sz_tok.empty() || !std::isxdigit((unsigned char)sz_tok[0])) break;
                    errno = 0;
                    char* sz_end = nullptr;
                    unsigned long long csz = std::strtoull(sz_tok.c_str(), &sz_end, 16);
                    if (errno == ERANGE || sz_end == sz_tok.c_str()) { body_too_large = true; break; }
                    p = crlf + 2;
                    if (csz == 0) break;
                    if (csz > ORO_MAX_BODY_BYTES || body_str.size() > ORO_MAX_BODY_BYTES - (size_t)csz) {
                        body_too_large = true;
                        break;
                    }
                    if (raw.size() - p < (size_t)csz) break;
                    body_str.append(raw, p, (size_t)csz);
                    p += (size_t)csz;
                    if (raw.size() - p < 2) break;
                    p += 2;
                }
            } else {
                body_str = req.substr(hdr_end + 4);
            }
        }
        if (body_too_large) {
            reply_http(413, "{\"error\":\"request body too large (max 16 MiB)\"}");
            continue;
        }

        if (method == "OPTIONS") {
            std::string r = "HTTP/1.1 204 No Content\r\n" + sse_cors_headers() + "Connection: close\r\n\r\n";
            send_all(cli, r.data(), r.size()); oro_close_sock(cli); continue;
        }
        bool is_head = (method == "HEAD");
        if ((method == "GET" || is_head) && (req_path == "/" || req_path == "/index.html")) {
            reply_raw(200, "text/html; charset=utf-8", OROCHI_CHAT_UI_HTML, is_head); continue;
        }
        if ((method == "GET" || is_head) && req_path == "/health") {
            HealthSnapshot hs;
            { std::lock_guard<std::mutex> mlk(meta_mu); hs = health; }
            bool sw = is_switching.load();
            int hcode = (!sw && hs.loaded) ? 200 : 503;
            reply_http(hcode, format_health_json(hs, sw, cfg.alias, auth_enabled), is_head);
            continue;
        }
        // Optional --api-key bearer enforcement on /v1/* and /api/* routes (keeps / and /health open for probes)
        if (auth_enabled && (starts_with_ascii(req_path, "/v1/") || starts_with_ascii(req_path, "/api/"))) {
            if (!check_api_key_auth(hdrs_raw, hdrs_low, cfg.api_key)) {
                reply_http(401, "{\"error\":{\"message\":\"Invalid or missing API key\",\"type\":\"authentication_error\"}}", is_head);
                continue;
            }
        }
        if (method == "GET" && req_path == "/props") {
            HealthSnapshot hs;
            { std::lock_guard<std::mutex> mlk(meta_mu); hs = health; }
            std::ostringstream os;
            os.setf(std::ios::fixed);
            os.precision(2);
            os << "{\"default_generation_settings\":{\"n_ctx\":" << hs.max_ctx
               << ",\"params\":{\"temperature\":" << (cfg.has_default_temp ? cfg.default_temp : hs.default_temp)
               << ",\"top_p\":" << hs.default_top_p
               << ",\"top_k\":" << hs.default_top_k
               << "}},\"total_slots\":1,\"model_path\":\"" << json_escape(hs.id)
               << "\",\"model_alias\":\"" << json_escape(cfg.alias.empty() ? hs.model : cfg.alias)
               << "\",\"chat_template_caps\":{\"supports_thinking\":" << (hs.supports_thinking ? "true" : "false")
               << ",\"supports_tools\":true},\"vision\":" << (hs.vision ? "true" : "false") << ",\"loras\":["; // [v2.0-vision]
            for (size_t li = 0; li < hs.loras.size(); ++li) {
                if (li > 0) os << ',';
                os << '"' << json_escape(hs.loras[li]) << '"';
            }
            os << "],\"active_loras\":" << format_active_loras_json_array(hs.active_loras)
               << ",\"loras_dir_configured\":" << (hs.loras_enabled ? "true" : "false")
               << ",\"is_dory2\":" << (hs.is_dory2 ? "true" : "false")
               << ",\"dory_loops\":" << hs.dory_loops
               << ",\"dory_max_loops\":" << hs.dory_max_loops
               << ",\"default_think_budget\":" << hs.default_think_budget
               << ",\"default_think_loop_exit\":" << (hs.default_think_loop_exit ? "true" : "false")
               << ",\"build_info\":\"BLACKADDER v2.8.0 (Vulkan 1.2)\"}";
            reply_http(200, os.str());
            continue;
        }
        if (method == "GET" && req_path == "/slots") {
            HealthSnapshot hs;
            { std::lock_guard<std::mutex> mlk(meta_mu); hs = health; }
            bool busy = false; uint64_t tid = 0; int n_dec = 0;
            {
                std::lock_guard<std::mutex> lk(bg.state_mu);
                busy = (bg.phase == "prefill" || bg.phase == "stream" || bg.phase == "switching");
                tid = bg.job_id;
                n_dec = bg.tok_count;
            }
            if (!busy && bg.http_busy.load(std::memory_order_acquire)) {
                busy = true;
                tid = bg.http_job_id.load(std::memory_order_relaxed);
                n_dec = bg.http_n_decoded.load(std::memory_order_relaxed);
            }
            std::ostringstream os;
            os << "[{\"id\":0,\"n_ctx\":" << hs.max_ctx
               << ",\"is_processing\":" << (busy ? "true" : "false")
               << ",\"id_task\":" << tid
               << ",\"next_token\":[{\"has_next_token\":" << (busy ? "true" : "false")
               << ",\"n_decoded\":" << n_dec << "}]}]";
            reply_http(200, os.str());
            continue;
        }
        if ((method == "GET" || is_head) && req_path == "/v1/models") {
            HealthSnapshot hs;
            { std::lock_guard<std::mutex> mlk(meta_mu); hs = health; }
            std::set<std::string> emitted;
            std::ostringstream os;
            os << "{\"object\":\"list\",\"data\":[";
            bool first = true;
            auto emit_model = [&](const std::string& id, bool is_active) {
                if (id.empty() || !emitted.insert(id).second) return;
                if (!first) os << ',';
                first = false;
                os << "{\"id\":\"" << json_escape(id) << "\",\"object\":\"model\",\"owned_by\":\"blackadder\"";
                if (is_active) {
                    os << ",\"meta\":{\"n_ctx_train\":" << hs.max_ctx
                       << ",\"is_dory2\":" << (hs.is_dory2 ? "true" : "false");
                    if (hs.is_dory2) {
                        os << ",\"dory_loops\":" << hs.dory_loops
                           << ",\"dory_max_loops\":" << hs.dory_max_loops
                           << ",\"default_think_budget\":" << hs.default_think_budget;
                    }
                    os << "}"
                       << ",\"loras\":" << format_active_loras_json_array(hs.active_loras);
                }
                os << "}";
            };
            emit_model(hs.model, true);
            if (!cfg.alias.empty()) emit_model(cfg.alias, true);
            emit_model(current_rel_id, true);
            if (can_hot_switch) {
                for (const auto& m : scan_models_dir(models_root, current_canon)) {
                    emit_model(m.id, m.active);
                }
            }
            os << "]}";
            reply_http(200, os.str(), is_head);
            continue;
        }
        if ((method == "GET" || is_head) && req_path == "/v1/loras") { // [v2.2-lora-api]
            auto items = scan_loras_catalog(loras_root);
            reply_http(200, format_loras_list_json(items, !loras_root.empty()), is_head);
            continue;
        }
        if (method == "POST" && req_path == "/v1/models/load") { // [v2.2-lora-api] Hot-swap LLM + Multi-LoRA stack
            if (is_switching.load()) {
                reply_http(409, "{\"ok\":false,\"error\":\"Model switch already in progress\"}");
                continue;
            }
            ModelLoadParsedRequest lreq;
            std::string perr;
            int pcode = 200;
            if (!parse_model_load_request(body_str, loras_root, lreq, perr, pcode)) {
                reply_http(pcode, "{\"ok\":false,\"error\":\"" + json_escape(perr) + "\"}");
                continue;
            }
            fs::path target_canon;
            if (!lreq.has_model) {
                if (current_canon.empty()) {
                    reply_http(503, "{\"ok\":false,\"error\":\"No active model available to reload\"}");
                    continue;
                }
                target_canon = current_canon;
            } else {
                bool matches_current = (!current_canon.empty() && lreq.model_path.empty() &&
                    (lreq.model_id == model_name || lreq.model_id == current_rel_id ||
                     (!cfg.alias.empty() && lreq.model_id == cfg.alias) ||
                     lreq.model_id == current_canon.filename().string()));
                if (matches_current) {
                    target_canon = current_canon;
                } else if (!can_hot_switch) {
                    reply_http(403, "{\"ok\":false,\"error\":\"Hot model switching disabled (no models root)\"}");
                    continue;
                } else {
                    std::string val_err;
                    if (!validate_switch_target(models_root, lreq.model_id, lreq.model_path, target_canon, val_err)) {
                        bool resolved_cat = false;
                        if (!lreq.model_id.empty() && lreq.model_path.empty()) {
                            ScannedModel hit; bool is_trav = false;
                            auto cat = scan_models_dir(models_root, current_canon);
                            if (match_model_in_catalog(cat, lreq.model_id, hit, is_trav) && !is_trav) {
                                resolved_cat = validate_switch_target(models_root, hit.id, "", target_canon, val_err);
                            }
                        }
                        if (!resolved_cat) {
                            reply_http(403, "{\"ok\":false,\"error\":\"" + json_escape(val_err) + "\"}");
                            continue;
                        }
                    }
                }
            }
            std::vector<std::string> next_loras = lreq.has_loras
                ? lreq.resolved_lora_specs
                : ((!current_canon.empty() && target_canon == current_canon) ? active_lora_specs : cfg.lora_specs);

            if (!current_canon.empty() && target_canon == current_canon && next_loras == active_lora_specs && eng_ptr && tok_ptr) {
                HealthSnapshot hs;
                { std::lock_guard<std::mutex> mlk(meta_mu); hs = health; }
                std::ostringstream os;
                os << "{\"ok\":true,\"already_active\":true,\"switch_sec\":0"
                   << ",\"model\":\"" << json_escape(hs.model) << "\""
                   << ",\"id\":\"" << json_escape(hs.id) << "\""
                   << ",\"loras\":" << format_active_loras_json_array(hs.active_loras)
                   << ",\"health\":" << format_health_json(hs, false, cfg.alias, auth_enabled) << "}";
                reply_http(200, os.str());
                continue;
            }
            std::string load_err, prev_name;
            bool restored = false;
            double sw_sec = 0.0;
            bool ok = perform_model_switch(target_canon, next_loras, load_err, restored, sw_sec, prev_name);
            if (ok) {
                HealthSnapshot hs;
                { std::lock_guard<std::mutex> mlk(meta_mu); hs = health; }
                std::ostringstream os;
                os.setf(std::ios::fixed);
                os.precision(2);
                os << "{\"ok\":true,\"switch_sec\":" << sw_sec
                   << ",\"model\":\"" << json_escape(hs.model) << "\""
                   << ",\"id\":\"" << json_escape(hs.id) << "\""
                   << ",\"warm_cache\":" << (hs.warm_cache ? "true" : "false")
                   << ",\"loras\":" << format_active_loras_json_array(hs.active_loras)
                   << ",\"health\":" << format_health_json(hs, false, cfg.alias, auth_enabled) << "}";
                printf("[BLACKADDER LOAD] Ready '%s' (loras=%zu) in %.2fs (VRAM %.2f GiB)\n",
                       hs.model.c_str(), hs.active_loras.size(), sw_sec, hs.vram_gib);
                fflush(stdout);
                reply_http(200, os.str());
            } else {
                reply_http(500, "{\"ok\":false,\"error\":\"" + json_escape(load_err) +
                           "\",\"restored\":" + (restored ? "true" : "false") +
                           ",\"model\":\"" + json_escape(restored ? prev_name : "") + "\"}");
            }
            continue;
        }
        // Ollama Drop-In REST Compatibility (zero collision with /api/start|poll|stop|models|switch|reset_cache)
        if ((method == "GET" || is_head) && req_path == "/api/version") {
            reply_http(200, "{\"version\":\"0.6.8-blackadder-1.1\"}", is_head);
            continue;
        }
        if ((method == "GET" || is_head) && req_path == "/api/tags") {
            HealthSnapshot hs;
            { std::lock_guard<std::mutex> mlk(meta_mu); hs = health; }
            std::string now_s = iso_now_utc();
            std::set<std::string> emitted;
            std::ostringstream os;
            os << "{\"models\":[";
            bool first = true;
            auto emit_tag = [&](const std::string& name, double sz_gib, const std::string& fam, const std::string& quant) {
                if (name.empty() || !emitted.insert(name).second) return;
                if (!first) os << ',';
                first = false;
                uint64_t sz_b = (uint64_t)std::max(0.0, sz_gib * 1073741824.0);
                os << "{\"name\":\"" << json_escape(name) << "\""
                   << ",\"model\":\"" << json_escape(name) << "\""
                   << ",\"modified_at\":\"" << now_s << "\""
                   << ",\"size\":" << sz_b
                   << ",\"digest\":\"" << ollama_fake_digest(name, sz_gib) << "\""
                   << ",\"details\":{\"format\":\"gguf\",\"family\":\"" << json_escape(fam)
                   << "\",\"quantization_level\":\"" << json_escape(quant) << "\"}}";
            };
            if (hs.loaded) emit_tag(cfg.alias.empty() ? hs.model : cfg.alias, hs.vram_gib, hs.arch.empty() ? "llm" : hs.arch, hs.quant);
            if (can_hot_switch) {
                for (const auto& m : scan_models_dir(models_root, current_canon)) {
                    emit_tag(m.id, m.size_gib, hs.arch.empty() ? "llm" : hs.arch, m.active ? hs.quant : "GGUF");
                }
            }
            os << "]}";
            reply_http(200, os.str(), is_head);
            continue;
        }
        if (method == "GET" && req_path == "/api/ps") {
            HealthSnapshot hs;
            { std::lock_guard<std::mutex> mlk(meta_mu); hs = health; }
            std::ostringstream os;
            os << "{\"models\":[";
            if (hs.loaded && !is_switching.load()) {
                uint64_t vram_b = (uint64_t)std::max(0.0, hs.vram_gib * 1073741824.0);
                std::string nm = cfg.alias.empty() ? hs.model : cfg.alias;
                os << "{\"name\":\"" << json_escape(nm) << "\""
                   << ",\"model\":\"" << json_escape(nm) << "\""
                   << ",\"size\":" << vram_b
                   << ",\"size_vram\":" << vram_b
                   << ",\"context_length\":" << hs.max_ctx
                   << ",\"expires_at\":\"2099-01-01T00:00:00Z\""
                   << ",\"details\":{\"format\":\"gguf\",\"family\":\"" << json_escape(hs.arch.empty() ? "llm" : hs.arch)
                   << "\",\"quantization_level\":\"" << json_escape(hs.quant) << "\"}}";
            }
            os << "]}";
            reply_http(200, os.str());
            continue;
        }
        if (method == "POST" && req_path == "/api/show") {
            HealthSnapshot hs;
            { std::lock_guard<std::mutex> mlk(meta_mu); hs = health; }
            std::string req_m;
            parse_json_string_field(body_str, "model", req_m);
            if (req_m.empty()) parse_json_string_field(body_str, "name", req_m);
            std::string shown = req_m.empty() ? hs.model : req_m;
            if (can_hot_switch && !req_m.empty()) {
                ScannedModel hit; bool is_trav = false;
                auto cat = scan_models_dir(models_root, current_canon);
                if (match_model_in_catalog(cat, req_m, hit, is_trav)) shown = hit.id;
                else if (is_trav) { reply_http(403, "{\"error\":\"Invalid model name\"}"); continue; }
            }
            std::ostringstream os;
            os << "{\"modelfile\":\"FROM " << json_escape(shown) << "\""
               << ",\"parameters\":\"num_ctx " << hs.max_ctx << "\\ntemperature " << hs.default_temp << "\""
               << ",\"template\":\"BLACKADDER native multi-family chat formatter\""
               << ",\"details\":{\"format\":\"gguf\",\"family\":\"" << json_escape(hs.arch.empty() ? "llm" : hs.arch)
               << "\",\"quantization_level\":\"" << json_escape(hs.quant) << "\"}"
               << ",\"model_info\":{\"general.architecture\":\"" << json_escape(hs.arch.empty() ? "llm" : hs.arch)
               << "\",\"context_length\":" << hs.max_ctx << "}"
               << ",\"capabilities\":[\"completion\",\"tools\"" << (hs.supports_thinking ? ",\"thinking\"" : "") << "]}";
            reply_http(200, os.str());
            continue;
        }
        if (method == "GET" && req_path == "/api/models") {
            std::vector<ScannedModel> list = can_hot_switch ? scan_models_dir(models_root, current_canon) : std::vector<ScannedModel>{};
            std::ostringstream os;
            os.setf(std::ios::fixed);
            os << "{\"ok\":true,\"hot_switch\":" << (can_hot_switch ? "true" : "false")
               << ",\"switching\":" << (is_switching.load() ? "true" : "false")
               << ",\"current\":\"" << json_escape(current_rel_id) << "\""
               << ",\"root_name\":\"" << json_escape(models_root.filename().string()) << "\""
               << ",\"models\":[";
            for (size_t i = 0; i < list.size(); ++i) {
                const auto& m = list[i];
                if (i > 0) os << ',';
                os.precision(2);
                os << "{\"id\":\"" << json_escape(m.id) << "\""
                   << ",\"name\":\"" << json_escape(m.name) << "\""
                   << ",\"group\":\"" << json_escape(m.group) << "\""
                   << ",\"size_gib\":" << m.size_gib
                   << ",\"shard_count\":" << m.shard_count
                   << ",\"warm_cache\":" << (m.warm_cache ? "true" : "false")
                   << ",\"cache_label\":\"" << json_escape(m.cache_label) << "\""
                   << ",\"cache_count\":" << m.cache_count
                   << ",\"active\":" << (m.active ? "true" : "false") << "}";
            }
            os << "]}";
            reply_http(200, os.str());
            continue;
        }
        if (method == "POST" && req_path == "/api/switch") {
            if (!can_hot_switch) {
                reply_http(403, "{\"ok\":false,\"error\":\"Hot model switching disabled (no models root)\"}");
                continue;
            }
            if (is_switching.load()) {
                reply_http(409, "{\"ok\":false,\"error\":\"Model switch already in progress\"}");
                continue;
            }
            ModelLoadParsedRequest lreq;
            std::string perr;
            int pcode = 200;
            if (!parse_model_load_request(body_str, loras_root, lreq, perr, pcode)) {
                reply_http(pcode, "{\"ok\":false,\"error\":\"" + json_escape(perr) + "\"}");
                continue;
            }
            fs::path target_canon;
            if (!lreq.has_model) {
                if (current_canon.empty()) {
                    reply_http(403, "{\"ok\":false,\"error\":\"Missing 'id' or 'path' field\"}");
                    continue;
                }
                target_canon = current_canon;
            } else {
                std::string val_err;
                if (!validate_switch_target(models_root, lreq.model_id, lreq.model_path, target_canon, val_err)) {
                    reply_http(403, "{\"ok\":false,\"error\":\"" + json_escape(val_err) + "\"}");
                    continue;
                }
            }
            std::vector<std::string> next_loras = lreq.has_loras
                ? lreq.resolved_lora_specs
                : ((!current_canon.empty() && target_canon == current_canon) ? active_lora_specs : cfg.lora_specs);

            if (!current_canon.empty() && target_canon == current_canon && next_loras == active_lora_specs && eng_ptr && tok_ptr) {
                HealthSnapshot hs;
                { std::lock_guard<std::mutex> mlk(meta_mu); hs = health; }
                reply_http(200, "{\"ok\":true,\"already_active\":true,\"switch_sec\":0,\"model\":\"" +
                           json_escape(hs.model) + "\",\"id\":\"" + json_escape(hs.id) +
                           "\",\"loras\":" + format_active_loras_json_array(hs.active_loras) + "}");
                continue;
            }

            std::string load_err, prev_name;
            bool restored = false;
            double sw_sec = 0.0;
            bool ok = perform_model_switch(target_canon, next_loras, load_err, restored, sw_sec, prev_name);
            if (ok) {
                HealthSnapshot hs;
                { std::lock_guard<std::mutex> mlk(meta_mu); hs = health; }
                std::ostringstream os;
                os.setf(std::ios::fixed);
                os.precision(2);
                os << "{\"ok\":true,\"switch_sec\":" << sw_sec
                   << ",\"model\":\"" << json_escape(hs.model) << "\""
                   << ",\"id\":\"" << json_escape(hs.id) << "\""
                   << ",\"warm_cache\":" << (hs.warm_cache ? "true" : "false")
                   << ",\"loras\":" << format_active_loras_json_array(hs.active_loras)
                   << ",\"health\":" << format_health_json(hs, false, cfg.alias, auth_enabled) << "}";
                printf("[BLACKADDER SWITCH] Ready '%s' (loras=%zu) in %.2fs (VRAM %.2f GiB)\n",
                       hs.model.c_str(), hs.active_loras.size(), sw_sec, hs.vram_gib);
                fflush(stdout);
                reply_http(200, os.str());
            } else {
                reply_http(500, "{\"ok\":false,\"error\":\"" + json_escape(load_err) +
                           "\",\"restored\":" + (restored ? "true" : "false") +
                           ",\"model\":\"" + json_escape(restored ? prev_name : "") + "\"}");
            }
            continue;
        }
        if (method == "POST" && req_path == "/v1/decisions") {
            std::lock_guard<std::mutex> lk(gpu_mu);
            if (!eng_ptr || !tok_ptr) { reply_http(503, "{\"error\":\"No model loaded\"}"); continue; }
            int code = 200;
            std::string resp = execute_decision_json(*eng_ptr, *tok_ptr, model_name, body_str, code);
            reply_http(code, resp);
            continue;
        }
        if (method == "POST" && req_path == "/v1/images/generations") { // [v2.0-image] [v2.2-flux3] [v2.2-lora-api]
            ZImageRequest ireq;
            std::vector<ActiveLoraInfo> used_loras;
            std::string perr;
            int pcode = 200;
            if (!parse_image_generation_request(body_str, cfg, loras_root, ireq, used_loras, perr, pcode)) {
                const char* etype = (pcode == 503) ? "server_error" : "invalid_request_error";
                reply_http(pcode, "{\"error\":{\"message\":\"" + json_escape(perr) + "\",\"type\":\"" + etype + "\"}}");
                continue;
            }
            std::lock_guard<std::mutex> lk(gpu_mu);
            ZImageResult ires = run_z_image_pipeline(ireq);
            if (!ires.ok) {
                reply_http(500, "{\"error\":{\"message\":\"" + json_escape(ires.error) + "\",\"type\":\"server_error\"}}");
                continue;
            }
            std::string b64 = base64_encode_bytes(ires.png_bytes.data(), ires.png_bytes.size());
            std::ostringstream os;
            os << "{\"created\":" << (long long)std::time(nullptr)
               << ",\"arch\":\"" << json_escape(ires.arch) << "\""
               << ",\"loras\":" << format_active_loras_json_array(used_loras)
               << ",\"data\":[{\"b64_json\":\"" << b64 << "\"}]}";
            reply_http(200, os.str());
            continue;
        }
        if (method == "POST" && req_path == "/api/stop") {
            bg.cancel_req.store(true);
            reply_http(200, "{\"ok\":true}"); continue;
        }
        if (method == "POST" && req_path == "/api/reset_cache") {
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            bg.cancel_req.store(false);
            std::lock_guard<std::mutex> glk(gpu_mu);
            clear_prompt_cache();
            if (eng_ptr) eng_ptr->reset();
            {
                std::lock_guard<std::mutex> lk(bg.state_mu);
                bg.phase = "idle"; bg.pf_done = 0; bg.pf_total = 0; bg.pf_cached = 0;
                bg.pf_ms = 0.0; bg.pf_tps = 0.0; bg.tok_count = 0; bg.tps = 0.0; bg.sec = 0.0;
                bg.text.clear(); bg.error.clear();
            }
            reply_http(200, "{\"ok\":true}");
            continue;
        }
        if (method == "GET" && req_path == "/api/poll") {
            std::lock_guard<std::mutex> lk(bg.state_mu);
            std::ostringstream os;
            os.setf(std::ios::fixed);
            os << "{\"job_id\":" << bg.job_id
               << ",\"phase\":\"" << json_escape(bg.phase) << "\""
               << ",\"switching\":" << (is_switching.load() ? "true" : "false")
               << ",\"think_started\":" << (bg.think_started ? "true" : "false")
               << ",\"dory_loops\":" << bg.dory_loops
               << ",\"think_forced\":" << (bg.think_forced ? "true" : "false")
               << ",\"pf_done\":" << bg.pf_done
               << ",\"pf_total\":" << bg.pf_total
               << ",\"pf_cached\":" << bg.pf_cached
               << ",\"prefix_hit\":" << (bg.pf_cached > 0 ? "true" : "false");
            os.precision(1);
            os << ",\"pf_ms\":" << bg.pf_ms
               << ",\"pf_tps\":" << bg.pf_tps;
            os.precision(2);
            os << ",\"tok\":" << bg.tok_count
               << ",\"tps\":" << bg.tps
               << ",\"sec\":" << bg.sec;
            os.precision(3);
            os << ",\"vram_gib\":" << bg.vram_gib
               << ",\"vram_total_gib\":" << bg.vram_total_gib
               << ",\"max_ctx\":" << bg.max_ctx
               << ",\"kv_mode\":\"" << json_escape(bg.kv_mode) << "\""
               << ",\"spec_enabled\":" << (bg.spec_enabled ? "true" : "false")
               << ",\"spec_mode\":\"" << json_escape(bg.spec_mode) << "\""
               << ",\"spec_acc\":" << bg.spec_acc
               << ",\"spec_draft\":" << bg.spec_draft;
            os.precision(1);
            if (bg.spec_draft > 0) os << ",\"spec_pct\":" << (100.0 * (double)bg.spec_acc / (double)bg.spec_draft);
            else os << ",\"spec_pct\":null";
            os << ",\"error\":\"" << json_escape(bg.error) << "\""
               << ",\"text\":\"" << json_escape(bg.text) << "\"}";
            reply_http(200, os.str());
            continue;
        }
        if (method == "POST" && req_path == "/api/start") {
            if (is_switching.load()) {
                reply_http(409, "{\"error\":\"Model switch in progress\"}");
                continue;
            }
            bg.cancel_req.store(true);
            if (bg_worker.joinable()) bg_worker.join();
            {
                std::lock_guard<std::mutex> glk(gpu_mu);
                if (!eng_ptr || !tok_ptr) { reply_http(503, "{\"error\":\"No model loaded\"}"); continue; }
            }

            auto msgs = parse_messages(body_str);
            std::vector<std::string> req_images; // [v2.0-vision]
            parse_json_string_array_field(body_str, "images", req_images, 8);
            if (msgs.empty()) {
                reply_http(400, "{\"error\":\"Missing or empty messages\"}");
                continue;
            }
            bool think = cfg.has_default_think ? cfg.default_think : false;
            int rs = -1;
            bool explicit_think = false;
            parse_reasoning_params(body_str, think, rs, &explicit_think);
            if (cfg.has_default_think && !explicit_think) think = cfg.default_think;
            Dory2RequestSteering bg_dory_st; // [v2.7-dory2-deploy]
            bg_dory_st.has_req_dory_loops = parse_json_int_field(body_str, "dory_loops", bg_dory_st.req_dory_loops);
            if (parse_json_int_field(body_str, "max_thinking_tokens", bg_dory_st.req_think_budget)) bg_dory_st.has_req_think_budget = true;
            else if (parse_json_int_field(body_str, "think_budget", bg_dory_st.req_think_budget)) bg_dory_st.has_req_think_budget = true;
            bg_dory_st.has_req_think_loop_exit = parse_json_bool_field(body_str, "think_loop_exit", bg_dory_st.req_think_loop_exit);
            parse_json_string_field(body_str, "reasoning_effort", bg_dory_st.reasoning_effort);
            int max_tok_req = 0;
            bool has_max_tok = parse_json_int_field(body_str, "max_tokens", max_tok_req);
            SamplerInputs bg_si;
            bg_si.has_req_temp = parse_json_double_field(body_str, "temperature", bg_si.req_temp);
            bg_si.has_req_top_p = parse_json_double_field(body_str, "top_p", bg_si.req_top_p);
            bg_si.has_req_top_k = parse_json_int_field(body_str, "top_k", bg_si.req_top_k);
            bg_si.has_req_min_p = parse_json_double_field(body_str, "min_p", bg_si.req_min_p);
            bg_si.has_req_rep_pen = parse_json_double_field(body_str, "repeat_penalty", bg_si.req_rep_pen);
            bg_si.has_req_pres_pen = parse_json_double_field(body_str, "presence_penalty", bg_si.req_pres_pen);

            uint64_t jid = next_job_id++;
            {
                std::lock_guard<std::mutex> lk(bg.state_mu);
                bg.job_id = jid;
                bg.phase = "prefill";
                bg.pf_done = 0; bg.pf_total = 0; bg.pf_cached = 0;
                bg.pf_ms = 0.0; bg.pf_tps = 0.0;
                bg.tok_count = 0; bg.tps = 0.0; bg.sec = 0.0;
                bg.think_started = think;
                bg.dory_loops = 0;
                bg.think_forced = false;
                bg.text.clear();
                bg.error.clear();
                bg.cancel_req.store(false);
            }

            bg_worker = std::thread([&, msgs, req_images, max_tok_req, has_max_tok, bg_si, bg_dory_st, think, rs, jid]() {
                (void)jid;
                std::lock_guard<std::mutex> glk(gpu_mu);
                if (!eng_ptr || !tok_ptr) {
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.phase = "error"; bg.error = "No model loaded"; return;
                }
                DenseVulkanEngine& eng = *eng_ptr;
                const BpeTokenizer& tok = *tok_ptr;
                auto t_all = std::chrono::steady_clock::now();

                // [v2.7-dory2-deploy] Per-request dynamic K=1..4 loop switch in /api/start (<1ms cond upload)
                if (eng.model.cfg.is_dory2) {
                    const int target_k = resolve_target_dory_loops(
                        bg_dory_st, server_default_dory_loops, eng.model.cfg.dory_max_loops, cfg.dory_auto_loops);
                    if (target_k != eng.model.cfg.dory_num_loops) {
                        eng.dory2_set_loops(target_k);
                        clear_prompt_cache();
                        {
                            std::lock_guard<std::mutex> mlk(meta_mu);
                            health.dory_loops = target_k;
                        }
                        printf("[OROCHI DORY2] Dynamic loop switch (/api/start) -> K=%d (0ms VRAM reload)\n", target_k);
                        fflush(stdout);
                    }
                    {
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        bg.dory_loops = eng.model.cfg.dory_num_loops;
                    }
                }

                int max_tok = has_max_tok ? std::max(1, std::min(eng.max_ctx, max_tok_req)) : eng.max_ctx;
                ResolvedSampler rsamp = resolve_sampler_params(bg_si, cfg, eng.model.cfg);
                eng.samp_temp     = rsamp.temp;
                eng.samp_top_p    = rsamp.top_p;
                eng.samp_top_k    = rsamp.top_k;
                eng.samp_min_p    = rsamp.min_p;
                eng.samp_rep_pen  = rsamp.rep_pen;
                eng.samp_pres_pen = rsamp.pres_pen;

                const bool saved_mtp_bg = eng.mtp_active; // [v2.0-vision]
                struct BgMtpGuard { bool& f; bool v; ~BgMtpGuard() { f = v; } } bg_mtp_guard{eng.mtp_active, saved_mtp_bg};
                const bool has_mm = !req_images.empty();
                std::vector<int> ids;
                vision::MultimodalPromptPlan mm_plan;
                if (has_mm) {
                    if (!eng.vision_active) {
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        bg.phase = "error"; bg.error = "Vision encoder not loaded (--mmproj required)"; return;
                    }
                    std::vector<vision::EncodedImage> enc_imgs;
                    for (const auto& uri : req_images) {
                        vision::EncodedImage ei;
                        std::string verr;
                        if (!eng.encode_image_uri(uri, ei, verr)) {
                            std::lock_guard<std::mutex> lk(bg.state_mu);
                            bg.phase = "error"; bg.error = verr; return;
                        }
                        enc_imgs.push_back(std::move(ei));
                    }
                    std::string chat_txt = format_chat_msgs(tok, eng.model.cfg, msgs, think, rs);
                    mm_plan = vision::build_multimodal_prompt_plan(tok, eng.model.cfg, chat_txt, enc_imgs, eng.model.cfg.hidden_size);
                    ids = mm_plan.tok_ids;
                } else {
                    ids = build_prompt_ids_locked(msgs, think, rs);
                }
                if (ids.empty()) {
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.phase = "error"; bg.error = "Prompt tokenized to 0 tokens"; return;
                }
                if (!has_mm && (int)ids.size() >= eng.max_ctx - 128) {
                    int drop = (int)ids.size() - std::max(64, eng.max_ctx - 512);
                    if (drop > 0 && drop < (int)ids.size()) ids.erase(ids.begin(), ids.begin() + drop);
                }
                size_t pf_start = has_mm ? 0 : eng.match_prefix(ids);
                if (pf_start == 0) eng.reset(/*keep_checkpoints=*/!has_mm);
                else printf("[OROCHI PREFIX CACHE HIT] Reused %zu/%zu cached KV+DeltaNet tokens (0s re-prefill!)\n", pf_start, ids.size());
                fflush(stdout);
                update_bg_engine_telemetry(eng);
                {
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.pf_total = (int)ids.size();
                    bg.pf_done = (int)pf_start;
                    bg.pf_cached = (int)pf_start;
                }
                eng.cancel_requested.store(false, std::memory_order_relaxed);
                SockCancelProbeCtx bg_probe_ctx{ORO_INVALID_SOCK, &bg.cancel_req};
                auto bg_probe_fn = [](void* ctx) noexcept -> bool {
                    const auto* c = static_cast<const SockCancelProbeCtx*>(ctx);
                    return orochi::bouncer::shutdown_requested() ||
                           (c && c->extra_cancel && c->extra_cancel->load(std::memory_order_relaxed));
                };
                DenseVulkanEngine::ScopedCancelProbe bg_probe_guard(bg_probe_fn, &bg_probe_ctx);
                auto t_pf0 = std::chrono::steady_clock::now();
                size_t pf_new = (ids.size() > pf_start + 1) ? (ids.size() - 1 - pf_start) : 0;
                bool do_probe = (!has_mm && eng.dual_brain_active && !eng.gpu_s2_active && !eng.pcie_cold_active && pf_new >= 64 && (!eng.prompt_recycled_once || pf_start == 0));
                int p_target = (pf_new >= 256) ? 24 : 12;
                if (const char* pt = std::getenv("OROCHI_PROBE_TOKS")) p_target = std::max(4, std::atoi(pt));
                size_t p_stride = do_probe ? std::max<size_t>(1, pf_new / (size_t)p_target) : 1;
                if (do_probe) eng.begin_prompt_probe();
                if (has_mm) { // [v2.0-vision]
                    eng.mrope_pos_delta = mm_plan.mrope_pos_delta;
                    eng.mtp_active = false;
                    size_t pf_end = ids.size() - 1;
                    size_t i = 0;
                    int bs_cap = eng.model.cfg.is_moe ? std::max(1, eng.moe_prefill_b) : DenseVulkanEngine::MAX_PREFILL_B;
                    while (i < pf_end && !bg.cancel_req.load()) {
                        int bs = (int)std::min<size_t>((size_t)bs_cap, pf_end - i);
                        eng.prefill_multimodal_embeddings(&ids[i], mm_plan.img_embd_flat.data(),
                                                          &mm_plan.embd_slot[i], &mm_plan.mrope[i], bs, (int)i, true);
                        i += (size_t)bs;
                        double pf_sec = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        bg.pf_done = (int)i; bg.pf_ms = pf_sec * 1000.0; bg.pf_tps = (double)i / pf_sec;
                        bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                    }
                } else if (eng.model.cfg.is_dory2) {
                    size_t pf_end = ids.size() - 1;
                    size_t batch_end = eng.kv_vault.active
                        ? ((pf_end > pf_start + 64) ? (pf_end - 64) : (eng.kv_vault.has_vault_pages() ? pf_start : pf_end))
                        : pf_end;
                    size_t i = pf_start;
                    while (i < batch_end && !bg.cancel_req.load()) {
                        int bs = (int)std::min<size_t>((size_t)eng.dory.max_batch, batch_end - i);
                        eng.prefill_dory2(&ids[i], bs, (int)i, nullptr);
                        i += (size_t)bs;
                        double pf_sec = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        bg.pf_done = (int)i; bg.pf_ms = pf_sec * 1000.0; bg.pf_tps = (double)(i - pf_start) / pf_sec;
                        bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                    }
                    if (!bg.cancel_req.load() && i < pf_end) {
                        if (eng.kv_vault.has_vault_pages()) {
                            for (; i < pf_end && !bg.cancel_req.load(); ++i) {
                                eng.step(ids[i], (int)i, true);
                                if (((i + 1) & 7u) == 0u || i + 1 == pf_end) {
                                    double pf_sec = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
                                    std::lock_guard<std::mutex> lk(bg.state_mu);
                                    bg.pf_done = (int)(i + 1); bg.pf_ms = pf_sec * 1000.0; bg.pf_tps = (double)((i + 1) - pf_start) / pf_sec;
                                    bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                                }
                            }
                            eng.kv_vault.fresh_decode_tokens = 0u;
                            eng.kv_vault.decode_ticks_since_recall = 0u;
                        } else {
                            while (i < pf_end && !bg.cancel_req.load()) {
                                int bs = (int)std::min<size_t>((size_t)eng.dory.max_batch, pf_end - i);
                                eng.prefill_dory2(&ids[i], bs, (int)i, nullptr);
                                i += (size_t)bs;
                                double pf_sec = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
                                std::lock_guard<std::mutex> lk(bg.state_mu);
                                bg.pf_done = (int)i; bg.pf_ms = pf_sec * 1000.0; bg.pf_tps = (double)(i - pf_start) / pf_sec;
                                bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                            }
                        }
                    }
                } else if (eng.dual_brain_active || eng.all_gpu_batch_active || eng.model.cfg.is_moe) {
                    size_t pf_end = ids.size() - 1;
                    size_t batch_end = eng.kv_vault.active
                        ? ((pf_end > pf_start + 64) ? (pf_end - 64) : (eng.kv_vault.has_vault_pages() ? pf_start : pf_end))
                        : pf_end;
                    size_t i = pf_start;
                    while (i < batch_end && !bg.cancel_req.load()) {
                        if (do_probe && ((i - pf_start) % std::max<size_t>(1, p_stride) < 8) && eng.prompt_hm_toks < p_target) {
                            eng.probe_prompt_hm = true; eng.step(ids[i], (int)i, true); eng.probe_prompt_hm = false; eng.prompt_hm_toks++;
                            i++;
                        } else {
                            int bs = (int)std::min<size_t>(eng.model.cfg.is_moe ? DenseVulkanEngine::MAX_MOE_PREFILL_B : (eng.all_gpu_batch_active ? DenseVulkanEngine::MAX_PREFILL_B : DenseVulkanEngine::MAX_SPEC_B), batch_end - i);
                            if (eng.model.cfg.is_moe) eng.prefill_moe_batch(&ids[i], bs, (int)i);
                            else                      eng.verify_batch(&ids[i], bs, (int)i, true, nullptr);
                            i += (size_t)bs;
                        }
                        double pf_sec = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        bg.pf_done = (int)i;
                        bg.pf_ms = pf_sec * 1000.0;
                        bg.pf_tps = (double)(i - pf_start) / pf_sec;
                        bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                    }
                    if (!bg.cancel_req.load() && i < pf_end) {
                        if (eng.kv_vault.has_vault_pages()) {
                            for (; i < pf_end && !bg.cancel_req.load(); ++i) {
                                eng.step(ids[i], (int)i, true);
                                if (((i + 1) & 7u) == 0u || i + 1 == pf_end) {
                                    double pf_sec = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
                                    std::lock_guard<std::mutex> lk(bg.state_mu);
                                    bg.pf_done = (int)(i + 1);
                                    bg.pf_ms = pf_sec * 1000.0;
                                    bg.pf_tps = (double)((i + 1) - pf_start) / pf_sec;
                                    bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                                }
                            }
                            eng.kv_vault.fresh_decode_tokens = 0u;
                            eng.kv_vault.decode_ticks_since_recall = 0u;
                        } else {
                            while (i < pf_end && !bg.cancel_req.load()) {
                                int bs = (int)std::min<size_t>(eng.model.cfg.is_moe ? DenseVulkanEngine::MAX_MOE_PREFILL_B : (eng.all_gpu_batch_active ? DenseVulkanEngine::MAX_PREFILL_B : DenseVulkanEngine::MAX_SPEC_B), pf_end - i);
                                if (eng.model.cfg.is_moe) eng.prefill_moe_batch(&ids[i], bs, (int)i);
                                else                      eng.verify_batch(&ids[i], bs, (int)i, true, nullptr);
                                i += (size_t)bs;
                                double pf_sec = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
                                std::lock_guard<std::mutex> lk(bg.state_mu);
                                bg.pf_done = (int)i;
                                bg.pf_ms = pf_sec * 1000.0;
                                bg.pf_tps = (double)(i - pf_start) / pf_sec;
                                bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                            }
                        }
                    }
                } else {
                    for (size_t i = pf_start; i + 1 < ids.size(); ++i) {
                        if (bg.cancel_req.load()) break;
                        if (do_probe && (i % p_stride == 0) && eng.prompt_hm_toks < p_target) {
                            eng.probe_prompt_hm = true; eng.step(ids[i], (int)i, true); eng.probe_prompt_hm = false; eng.prompt_hm_toks++;
                        } else {
                            eng.step(ids[i], (int)i, true);
                        }
                        if (((i + 1) & 15u) == 0u || i + 2 == ids.size()) {
                            double pf_sec = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count());
                            std::lock_guard<std::mutex> lk(bg.state_mu);
                            bg.pf_done = (int)(i + 1);
                            bg.pf_ms = pf_sec * 1000.0;
                            bg.pf_tps = (double)((i + 1) - pf_start) / pf_sec;
                            bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                        }
                    }
                }
                if (do_probe && !bg.cancel_req.load()) eng.maybe_recycle_from_probe();
                if (bg.cancel_req.load() || eng.cancel_requested.load(std::memory_order_relaxed)) {
                    eng.cancel_requested.store(false, std::memory_order_relaxed);
                    eng.reset(/*keep_checkpoints=*/!has_mm);
                    clear_prompt_cache();
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.phase = "stopped"; return;
                }
                if (!has_mm) eng.save_recurrent_checkpoint(/*pinned=*/(pf_start == 0 && ids.size() >= 2048));
                int nxt = 0;
                if (eng.dual_brain_active && eng.spec_k > 0 && !eng.kv_vault.active) {
                    int last_id = ids.back();
                    eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
                } else {
                    nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
                }
                auto t_dec = std::chrono::steady_clock::now();
                double pf_sec_tot = std::max(1e-4, std::chrono::duration<double>(t_dec - t_pf0).count());
                int n_gen = 0;

                {
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.phase = "stream";
                    bg.pf_done = (int)ids.size();
                    bg.pf_ms = pf_sec_tot * 1000.0;
                    bg.pf_tps = (double)(ids.size() - pf_start) / pf_sec_tot;
                }
                int pos_cur = (int)ids.size();
                auto emit_piece = [&](int tid) {
                    std::string piece = tok.decode_token(tid);
                    n_gen++;
                    double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec).count());
                    bool sp_en = false; const char* sp_m = "off"; uint64_t sp_a = 0, sp_d = 0;
                    read_spec_stats(eng, sp_en, sp_m, sp_a, sp_d);
                    std::lock_guard<std::mutex> lk(bg.state_mu);
                    bg.text += piece;
                    bg.tok_count = n_gen;
                    bg.tps = (double)n_gen / dt;
                    bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                    bg.spec_enabled = sp_en;
                    bg.spec_mode = sp_m;
                    bg.spec_acc = sp_a;
                    bg.spec_draft = sp_d;
                };
                if (eng.dual_brain_active && eng.spec_k > 0) {
                    std::vector<int> emitted;
                    bool stop_hit = false;
                    while (n_gen < max_tok && pos_cur < eng.max_ctx - 1 && !bg.cancel_req.load() && !stop_hit) {
                        if (is_eos(eng.model.cfg, nxt)) break;
                        emit_piece(nxt);
                        if (n_gen >= max_tok || pos_cur >= eng.max_ctx - 2 || bg.cancel_req.load()) break;
                        eng.step_speculative(nxt, pos_cur, max_tok - n_gen + 1, emitted);
                        if (emitted.empty()) break;
                        pos_cur += (int)emitted.size();
                        for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                            int t_em = emitted[ei];
                            if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                            emit_piece(t_em);
                            if (n_gen >= max_tok) { stop_hit = true; break; }
                        }
                        nxt = emitted.back();
                    }
                } else if (eng.mtp_active) { // [v1.2-mtp] Web UI async loop (greedy & sampled)
                    std::vector<int> emitted;
                    bool stop_hit = false;
                    while (n_gen < max_tok && pos_cur < eng.max_ctx - 1 && !bg.cancel_req.load() && !stop_hit) {
                        if (is_eos(eng.model.cfg, nxt)) break;
                        emit_piece(nxt);
                        if (n_gen >= max_tok || pos_cur >= eng.max_ctx - 2 || bg.cancel_req.load()) break;
                        eng.step_mtp_speculative(nxt, pos_cur, max_tok - n_gen + 1, emitted);
                        if (emitted.empty()) break;
                        pos_cur += (int)emitted.size();
                        for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                            int t_em = emitted[ei];
                            if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                            emit_piece(t_em);
                            if (n_gen >= max_tok) { stop_hit = true; break; }
                        }
                        nxt = emitted.back();
                    }
                } else if (eng.ngram_spec_enabled && !eng.model.cfg.is_dory2 && (eng.all_gpu_batch_active || eng.model.cfg.is_moe) && eng.samp_temp <= 1e-4f) {
                    std::vector<int> emitted;
                    bool stop_hit = false;
                    while (n_gen < max_tok && pos_cur < eng.max_ctx - 1 && !bg.cancel_req.load() && !stop_hit) {
                        if (is_eos(eng.model.cfg, nxt)) break;
                        emit_piece(nxt);
                        if (n_gen >= max_tok || pos_cur >= eng.max_ctx - 2 || bg.cancel_req.load()) break;
                        eng.step_ngram_speculative(nxt, pos_cur, max_tok - n_gen + 1, emitted);
                        if (emitted.empty()) break;
                        pos_cur += (int)emitted.size();
                        for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                            int t_em = emitted[ei];
                            if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                            emit_piece(t_em);
                            if (n_gen >= max_tok) { stop_hit = true; break; }
                        }
                        nxt = emitted.back();
                    }
                } else {
                    ThinkBudgetGuard bg_think_guard;
                    {
                        const int def_tb = cfg.has_default_think_budget ? cfg.default_think_budget
                                         : ((eng.model.cfg.is_dory2 && think) ? 2048 : 0);
                        const int eff_tb = resolve_think_budget(bg_dory_st, def_tb);
                        const bool def_le = cfg.has_default_think_loop_exit ? cfg.default_think_loop_exit : eng.model.cfg.is_dory2;
                        const bool eff_le = resolve_think_loop_exit(bg_dory_st, def_le);
                        const int open_tid = tok.token_to_id("<think>");
                        const int close_tid = tok.token_to_id("</think>");
                        const bool starts_in_think = prompt_ends_in_open_think(ids, open_tid, close_tid);
                        bg_think_guard.init(/*is_raw=*/false, starts_in_think, open_tid, close_tid,
                                            eff_tb, eff_le, build_think_force_seq(tok, close_tid));
                    }
                    while (n_gen < max_tok && pos_cur < eng.max_ctx - 1) {
                        if (bg.cancel_req.load()) break;
                        if (is_eos(eng.model.cfg, nxt)) break;
                        emit_piece(nxt);
                        if (n_gen >= max_tok || bg.cancel_req.load()) break;
                        ThinkForceReason fr = bg_think_guard.observe(nxt, ThinkBudgetGuard::is_clean_boundary_piece(tok.decode_token(nxt)));
                        if (fr != ThinkForceReason::None && !bg_think_guard.force_seq.empty()) {
                            printf("[OROCHI THINK GUARD] Forced </think> close (/api/start reason=%s, think_toks=%d, loop_P=%d)\n",
                                   think_force_reason_str(fr), bg_think_guard.think_toks, bg_think_guard.detected_loop_period);
                            fflush(stdout);
                            {
                                std::lock_guard<std::mutex> lk(bg.state_mu);
                                bg.think_forced = true;
                            }
                            eng.step(nxt, pos_cur++, /*skip_lm=*/true);
                            if (bg.cancel_req.load() || eng.cancel_requested.load(std::memory_order_relaxed)) break;
                            bool forced_stop = false;
                            for (size_t fi = 0; fi < bg_think_guard.force_seq.size(); ++fi) {
                                if (pos_cur >= eng.max_ctx - 1 || n_gen >= max_tok || bg.cancel_req.load()) {
                                    forced_stop = true;
                                    break;
                                }
                                int ft = bg_think_guard.force_seq[fi];
                                emit_piece(ft);
                                const bool is_last = (fi + 1 == bg_think_guard.force_seq.size());
                                if (is_last && n_gen >= max_tok) { forced_stop = true; break; }
                                int step_out = eng.step(ft, pos_cur++, /*skip_lm=*/!is_last);
                                if (bg.cancel_req.load() || eng.cancel_requested.load(std::memory_order_relaxed)) { forced_stop = true; break; }
                                if (is_last) nxt = step_out;
                            }
                            if (forced_stop) break;
                            continue;
                        }
                        nxt = eng.step(nxt, pos_cur++, false);
                    }
                }
                {
                    std::string final_gen;
                    {
                        std::lock_guard<std::mutex> lk(bg.state_mu);
                        final_gen = bg.text;
                        bg.phase = bg.cancel_req.load() ? "stopped" : "done";
                        bg.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
                    }
                    if (bg.cancel_req.load() || eng.cancel_requested.load(std::memory_order_relaxed)) {
                        const bool partial = eng.cancel_requested.load(std::memory_order_relaxed);
                        eng.cancel_requested.store(false, std::memory_order_relaxed);
                        clear_prompt_cache();
                        if (has_mm || partial) eng.reset(/*keep_checkpoints=*/!has_mm);
                        else eng.recent_toks.clear();
                    } else if (!final_gen.empty() && !has_mm) {
                        clear_prompt_cache();
                        cached_msgs = msgs;
                        cached_msgs.push_back({"assistant", final_gen});
                        cached_tok_ids = eng.kv_tok_ids;
                        cached_think = think;
                        cached_rs = rs;
                    } else {
                        clear_prompt_cache();
                    }
                }
                update_bg_engine_telemetry(eng);
                eng.promote_hot_experts(2);
            });

            char resp[64];
            std::snprintf(resp, sizeof(resp), "{\"job_id\":%llu}", (unsigned long long)jid);
            reply_http(200, resp);
            continue;
        }

        const bool is_oai_chat = (method == "POST" && req_path == "/v1/chat/completions");
        const bool is_oai_comp = (method == "POST" && req_path == "/v1/completions");
        const bool is_oll_chat = (method == "POST" && req_path == "/api/chat");
        const bool is_oll_gen  = (method == "POST" && req_path == "/api/generate");

        if (is_oai_chat || is_oai_comp || is_oll_chat || is_oll_gen) {
            if (is_switching.load()) {
                reply_http(503, "{\"error\":{\"message\":\"Model switch in progress\",\"type\":\"server_error\"}}");
                continue;
            }
            const std::string& body = body_str;

            // Optional auto-hot-switch when requested model matches a GGUF in models_dir
            std::string req_model;
            parse_json_string_field(body, "model", req_model);
            {
                int sw_code = 200; std::string sw_err;
                if (!maybe_autoswitch_model(req_model, sw_code, sw_err)) {
                    reply_http(sw_code, sw_err);
                    continue;
                }
            }

            // Parse prompt / messages + tools + options (supporting both OpenAI & Ollama schemas)
            std::vector<std::pair<std::string, std::string>> msgs;
            std::vector<ChatMessage> rich_msgs; // [v2.2-agent-tools]
            std::vector<std::string> mm_image_uris; // [v2.0-vision]
            std::string raw_prompt;
            bool is_raw_mode = is_oai_comp;
            std::vector<std::string> stop_seqs;
            int max_tok_req = 0; bool has_max_tok = false;
            SamplerInputs samp_in;
            bool think = cfg.has_default_think ? cfg.default_think : false;
            int rs = -1;
            bool stream = (is_oll_chat || is_oll_gen); // Ollama defaults stream=true; OpenAI defaults stream=false
            parse_json_bool_field(body, "stream", stream);

            std::string tools_raw, tool_choice_raw;
            parse_json_raw_field(body, "tools", tools_raw);
            parse_json_raw_field(body, "tool_choice", tool_choice_raw);
            std::vector<ToolDef> parsed_tools = parse_tools_array(tools_raw);
            ToolChoiceSpec parsed_tool_choice = parse_tool_choice(tool_choice_raw);
            bool uses_rich_tools = !parsed_tools.empty();

            parse_json_string_array_field(body, "stop", stop_seqs);
            if (parse_json_int_field(body, "max_completion_tokens", max_tok_req)) has_max_tok = true;
            else if (parse_json_int_field(body, "max_tokens", max_tok_req)) has_max_tok = true;
            samp_in.has_req_temp     = parse_json_double_field(body, "temperature",      samp_in.req_temp);
            samp_in.has_req_top_p    = parse_json_double_field(body, "top_p",            samp_in.req_top_p);
            samp_in.has_req_top_k    = parse_json_int_field   (body, "top_k",            samp_in.req_top_k);
            samp_in.has_req_min_p    = parse_json_double_field(body, "min_p",            samp_in.req_min_p);
            samp_in.has_req_rep_pen  = parse_json_double_field(body, "repeat_penalty",   samp_in.req_rep_pen);
            samp_in.has_req_pres_pen = parse_json_double_field(body, "presence_penalty", samp_in.req_pres_pen);
            bool explicit_think = false;
            parse_reasoning_params(body, think, rs, &explicit_think);
            Dory2RequestSteering dory_st; // [v2.6-dory2-steering]
            dory_st.has_req_dory_loops = parse_json_int_field(body, "dory_loops", dory_st.req_dory_loops);
            if (parse_json_int_field(body, "max_thinking_tokens", dory_st.req_think_budget)) dory_st.has_req_think_budget = true;
            else if (parse_json_int_field(body, "think_budget", dory_st.req_think_budget)) dory_st.has_req_think_budget = true;
            dory_st.has_req_think_loop_exit = parse_json_bool_field(body, "think_loop_exit", dory_st.req_think_loop_exit);
            parse_json_string_field(body, "reasoning_effort", dory_st.reasoning_effort);
            if (cfg.has_default_think && !explicit_think) {
                think = cfg.default_think;
            }

            // Ollama nested "options": { temperature, top_p, top_k, min_p, repeat_penalty, presence_penalty, num_predict, stop }
            if (is_oll_chat || is_oll_gen) {
                std::string opts_raw;
                if (parse_json_raw_field(body, "options", opts_raw) && !opts_raw.empty() && opts_raw[0] == '{') {
                    { double v = 0.0; if (parse_json_double_field(opts_raw, "temperature", v))      { samp_in.req_temp = v;     samp_in.has_req_temp = true; } }
                    { double v = 0.0; if (parse_json_double_field(opts_raw, "top_p", v))            { samp_in.req_top_p = v;    samp_in.has_req_top_p = true; } }
                    { int    v = 0;   if (parse_json_int_field   (opts_raw, "top_k", v))            { samp_in.req_top_k = v;    samp_in.has_req_top_k = true; } }
                    { double v = 0.0; if (parse_json_double_field(opts_raw, "min_p", v))            { samp_in.req_min_p = v;    samp_in.has_req_min_p = true; } }
                    { double v = 1.0; if (parse_json_double_field(opts_raw, "repeat_penalty", v))   { samp_in.req_rep_pen = v;  samp_in.has_req_rep_pen = true; } }
                    { double v = 0.0; if (parse_json_double_field(opts_raw, "presence_penalty", v)) { samp_in.req_pres_pen = v; samp_in.has_req_pres_pen = true; } }
                    int np = 0; if (parse_json_int_field(opts_raw, "num_predict", np) && np > 0) { max_tok_req = np; has_max_tok = true; }
                    std::vector<std::string> ostops;
                    if (parse_json_string_array_field(opts_raw, "stop", ostops) && !ostops.empty()) stop_seqs = std::move(ostops);
                }
            }

            if (is_oai_comp) {
                if (!parse_json_string_field(body, "prompt", raw_prompt)) {
                    std::vector<std::string> parr;
                    if (parse_json_string_array_field(body, "prompt", parr, 1) && !parr.empty()) raw_prompt = parr[0];
                }
                if (raw_prompt.empty()) { reply_http(400, "{\"error\":\"Missing or empty prompt\"}"); continue; }
            } else if (is_oll_gen) {
                parse_json_string_field(body, "prompt", raw_prompt);
                bool raw_flag = false;
                parse_json_bool_field(body, "raw", raw_flag);
                is_raw_mode = raw_flag;
                if (raw_prompt.empty()) { reply_http(400, "{\"error\":\"Missing or empty prompt\"}"); continue; }
                if (!is_raw_mode) {
                    std::string sys_txt;
                    parse_json_string_field(body, "system", sys_txt);
                    if (!sys_txt.empty()) {
                        msgs.push_back({"system", sys_txt});
                        rich_msgs.push_back(ChatMessage{"system", sys_txt, "", "", "", {}});
                    }
                    msgs.push_back({"user", raw_prompt});
                    rich_msgs.push_back(ChatMessage{"user", raw_prompt, "", "", "", {}});
                }
            } else {
                rich_msgs = parse_chat_messages(body, &mm_image_uris); // [v2.2-agent-tools + v2.0-vision]
                if (rich_msgs.empty()) {
                    std::string prompt;
                    if (!parse_json_string_field(body, "prompt", prompt)) {
                        size_t cp = body.rfind("\"content\"");
                        if (cp != std::string::npos) {
                            size_t colon = body.find(':', cp + 9);
                            if (colon != std::string::npos) {
                                size_t q = body.find('"', colon + 1);
                                if (q != std::string::npos) BpeTokenizer::parse_json_str(body, q, prompt);
                            }
                        }
                    }
                    if (!prompt.empty()) rich_msgs.push_back(ChatMessage{"user", prompt, "", "", "", {}});
                }
                if (rich_msgs.empty()) { reply_http(400, "{\"error\":\"Missing or empty messages\"}"); continue; }
                msgs.reserve(rich_msgs.size());
                for (const auto& rm : rich_msgs) {
                    if (rm.role == "tool" || !rm.tool_calls.empty() || !rm.reasoning_content.empty()) {
                        uses_rich_tools = true;
                    }
                    msgs.push_back({rm.role, rm.content});
                }
            }

            std::lock_guard<std::mutex> lk(gpu_mu);
            if (!eng_ptr || !tok_ptr) { reply_http(503, "{\"error\":\"No model loaded\"}"); continue; }
            DenseVulkanEngine& eng = *eng_ptr;
            const BpeTokenizer& tok = *tok_ptr;

            // [v2.6-dory2-steering] Per-request dynamic K=1..4 loop switch (<1ms cond upload, 0 VRAM reload!)
            if (eng.model.cfg.is_dory2) {
                const int target_k = resolve_target_dory_loops(
                    dory_st, server_default_dory_loops, eng.model.cfg.dory_max_loops, cfg.dory_auto_loops);
                if (target_k != eng.model.cfg.dory_num_loops) {
                    eng.dory2_set_loops(target_k);
                    clear_prompt_cache();
                    {
                        std::lock_guard<std::mutex> mlk(meta_mu);
                        health.dory_loops = target_k;
                    }
                    printf("[OROCHI DORY2] Dynamic loop switch -> K=%d (0ms VRAM reload)\n", target_k);
                    fflush(stdout);
                }
            }

            int max_tok = has_max_tok ? std::max(1, std::min(eng.max_ctx, max_tok_req)) : eng.max_ctx;
            ResolvedSampler rsamp = resolve_sampler_params(samp_in, cfg, eng.model.cfg);
            eng.samp_temp     = rsamp.temp;
            eng.samp_top_p    = rsamp.top_p;
            eng.samp_top_k    = rsamp.top_k;
            eng.samp_min_p    = rsamp.min_p;
            eng.samp_rep_pen  = rsamp.rep_pen;
            eng.samp_pres_pen = rsamp.pres_pen;

            const bool is_muse_model = is_muse_template(tok);
            const bool tools_active = !is_raw_mode && !parsed_tools.empty() && parsed_tool_choice.mode != ToolChoiceMode::None;
            const std::string muse_start_recip = muse_started_recipient_for_prompt(tok, parsed_tools, parsed_tool_choice, think, rs);

            const bool has_mm_oai = !mm_image_uris.empty(); // [v2.0-vision]
            const bool saved_mtp_oai = eng.mtp_active;      // [v2.0-vision]
            struct MtpGuard { bool& f; bool v; ~MtpGuard() { f = v; } } mtp_guard{eng.mtp_active, saved_mtp_oai};
            vision::MultimodalPromptPlan mm_plan_oai;
            std::vector<int> ids;
            if (has_mm_oai) {
                if (!eng.vision_active) {
                    reply_http(400, "{\"error\":{\"message\":\"Vision encoder not loaded (--mmproj required)\",\"type\":\"invalid_request_error\"}}");
                    continue;
                }
                std::vector<vision::EncodedImage> enc_imgs;
                std::string verr;
                bool mm_ok = true;
                for (const auto& uri : mm_image_uris) {
                    vision::EncodedImage ei;
                    if (!eng.encode_image_uri(uri, ei, verr)) { mm_ok = false; break; }
                    enc_imgs.push_back(std::move(ei));
                }
                if (!mm_ok) {
                    reply_http(400, "{\"error\":{\"message\":\"" + json_escape(verr) + "\",\"type\":\"invalid_request_error\"}}");
                    continue;
                }
                std::string chat_txt = uses_rich_tools
                    ? format_chat_msgs_ex(tok, eng.model.cfg, rich_msgs, parsed_tools, parsed_tool_choice, think, rs)
                    : format_chat_msgs(tok, eng.model.cfg, msgs, think, rs);
                mm_plan_oai = vision::build_multimodal_prompt_plan(tok, eng.model.cfg, chat_txt, enc_imgs, eng.model.cfg.hidden_size);
                ids = mm_plan_oai.tok_ids;
            } else if (is_raw_mode) {
                ids = tok.encode(raw_prompt);
            } else if (uses_rich_tools) {
                ids = build_rich_prompt_ids_locked(rich_msgs, parsed_tools, parsed_tool_choice,
                                                   tools_raw, tool_choice_raw, think, rs);
            } else {
                ids = build_prompt_ids_locked(msgs, think, rs);
            }
            if (ids.empty()) { reply_http(400, "{\"error\":\"Prompt tokenized to 0 tokens\"}"); continue; }
            if (!has_mm_oai && (int)ids.size() >= eng.max_ctx - 64) {
                int drop = (int)ids.size() - std::max(64, eng.max_ctx - 256);
                if (drop > 0 && drop < (int)ids.size()) ids.erase(ids.begin(), ids.begin() + drop);
            }
            size_t pf_start = has_mm_oai ? 0 : eng.match_prefix(ids);
            if (pf_start == 0) eng.reset(/*keep_checkpoints=*/!has_mm_oai);
            else printf("[OROCHI PREFIX CACHE HIT] Reused %zu/%zu cached KV+DeltaNet tokens (0s re-prefill!)\n", pf_start, ids.size());
            fflush(stdout);

            size_t sys_ckpt_pos = 0;
            if (!has_mm_oai && pf_start == 0 && ids.size() >= 4096 &&
                (eng.model.cfg.has_deltanet || eng.model.cfg.has_mamba2)) {
                std::string sys_txt;
                if (uses_rich_tools && rich_msgs.size() >= 2) {
                    sys_txt = format_chat_msgs_ex(tok, eng.model.cfg, {rich_msgs[0]}, parsed_tools, parsed_tool_choice, think, rs);
                } else if (!uses_rich_tools && msgs.size() >= 2) {
                    sys_txt = format_chat_msgs(tok, eng.model.cfg, {msgs[0]}, think, rs);
                }
                if (!sys_txt.empty()) {
                    std::vector<int> sys_ids = tok.encode(sys_txt);
                    size_t lcp = 0;
                    const size_t lim = std::min(sys_ids.size(), ids.size());
                    while (lcp < lim && sys_ids[lcp] == ids[lcp]) ++lcp;
                    if (lcp >= 2048 && lcp + 64 < ids.size()) sys_ckpt_pos = lcp;
                }
            }

            HttpSlotGuard slot_guard(bg, eng.cancel_requested, next_job_id++);
            // HTTP requests are served inline on the accept thread, so /api/stop cannot arrive mid-request;
            // keep extra_cancel=nullptr so a prior idle /api/stop, /api/reset_cache, or /api/switch never poisons HTTP calls.
            SockCancelProbeCtx http_probe_ctx{cli, nullptr};
            DenseVulkanEngine::ScopedCancelProbe http_probe_guard(sock_cancel_probe_cb, &http_probe_ctx);

            auto apply_cancel_kv_cleanup = [&](bool has_mm, bool in_prefill, bool partial_abort,
                                               size_t start_pos, size_t attempted_end) {
                const CancelKvAction act = decide_cancel_kv_action(
                    eng.model.cfg, eng.kv_layer_max_slots, eng.kv_vault.active,
                    has_mm, in_prefill, partial_abort, start_pos, attempted_end);
                switch (act) {
                    case CancelKvAction::PreserveSwaPrefix:
                        if (eng.kv_tok_ids.size() > start_pos) eng.kv_tok_ids.resize(start_pos);
                        eng.recent_toks.clear();
                        break;
                    case CancelKvAction::PreserveCompleted:
                        eng.recent_toks.clear();
                        clear_prompt_cache();
                        break;
                    case CancelKvAction::FullResetKeepCkpts:
                        eng.reset(/*keep_checkpoints=*/true);
                        clear_prompt_cache();
                        break;
                    case CancelKvAction::FullResetDropCkpts:
                        eng.reset(/*keep_checkpoints=*/false);
                        clear_prompt_cache();
                        break;
                }
                eng.cancel_requested.store(false, std::memory_order_relaxed);
            };

            auto prefill_prompt = [&](oro_sock_t sock, const std::vector<int>& tok_ids, size_t start_pos, bool& cancelled) {
                cancelled = false;
                eng.cancel_requested.store(false, std::memory_order_relaxed);
                if (oro_should_abort_request(sock)) {
                    cancelled = true;
                    printf("[OROCHI CANCEL] Client disconnected before prefill — releasing GPU cleanly!\n");
                    fflush(stdout);
                    apply_cancel_kv_cleanup(has_mm_oai, /*in_prefill=*/true, /*partial_abort=*/false, start_pos, start_pos);
                    return;
                }
                if (has_mm_oai) { // [v2.0-vision]
                    eng.mrope_pos_delta = mm_plan_oai.mrope_pos_delta;
                    eng.mtp_active = false;
                    size_t pf_end = tok_ids.size() - 1;
                    size_t i = 0;
                    int bs_cap = eng.model.cfg.is_moe ? std::max(1, eng.moe_prefill_b) : DenseVulkanEngine::MAX_PREFILL_B;
                    while (i < pf_end) {
                        if (oro_should_abort_request(sock)) { cancelled = true; break; }
                        int bs = (int)std::min<size_t>((size_t)bs_cap, pf_end - i);
                        eng.prefill_multimodal_embeddings(&tok_ids[i], mm_plan_oai.img_embd_flat.data(),
                                                          &mm_plan_oai.embd_slot[i], &mm_plan_oai.mrope[i], bs, (int)i, true);
                        if (eng.cancel_requested.load(std::memory_order_relaxed)) { cancelled = true; break; }
                        i += (size_t)bs;
                    }
                    if (cancelled) {
                        printf("[OROCHI CANCEL] Client disconnected mid-prefill — releasing GPU cleanly!\n");
                        fflush(stdout);
                        apply_cancel_kv_cleanup(/*has_mm=*/true, /*in_prefill=*/true, /*partial_abort=*/true, start_pos, i);
                    }
                    return;
                }
                bool sys_ckpt_saved = (sys_ckpt_pos == 0 || sys_ckpt_pos <= start_pos);
                size_t pf_new = (tok_ids.size() > start_pos + 1) ? (tok_ids.size() - 1 - start_pos) : 0;
                bool do_probe = (eng.dual_brain_active && !eng.gpu_s2_active && !eng.pcie_cold_active && pf_new >= 64 && (!eng.prompt_recycled_once || start_pos == 0));
                int p_target = (pf_new >= 256) ? 24 : 12;
                if (const char* pt = std::getenv("OROCHI_PROBE_TOKS")) p_target = std::max(4, std::atoi(pt));
                size_t p_stride = do_probe ? std::max<size_t>(1, pf_new / (size_t)p_target) : 1;
                if (do_probe) eng.begin_prompt_probe();
                size_t attempted_end = start_pos;
                if (eng.model.cfg.is_dory2) {
                    size_t pf_end = tok_ids.size() - 1;
                    size_t batch_end = eng.kv_vault.active
                        ? ((pf_end > start_pos + 64) ? (pf_end - 64) : (eng.kv_vault.has_vault_pages() ? start_pos : pf_end))
                        : pf_end;
                    size_t i = start_pos;
                    while (i < batch_end) {
                        if (oro_should_abort_request(sock)) { cancelled = true; break; }
                        int bs = (int)std::min<size_t>((size_t)eng.dory.max_batch, batch_end - i);
                        attempted_end = i + (size_t)bs;
                        eng.prefill_dory2(&tok_ids[i], bs, (int)i, nullptr);
                        if (eng.cancel_requested.load(std::memory_order_relaxed)) { cancelled = true; break; }
                        i += (size_t)bs;
                    }
                    if (!cancelled && i < pf_end) {
                        if (eng.kv_vault.has_vault_pages()) {
                            for (; i < pf_end; ++i) {
                                if (oro_should_abort_request(sock)) { cancelled = true; break; }
                                attempted_end = i + 1;
                                eng.step(tok_ids[i], (int)i, true);
                                if (eng.cancel_requested.load(std::memory_order_relaxed)) { cancelled = true; break; }
                            }
                            if (!cancelled) {
                                eng.kv_vault.fresh_decode_tokens = 0u;
                                eng.kv_vault.decode_ticks_since_recall = 0u;
                            }
                        } else {
                            while (i < pf_end) {
                                if (oro_should_abort_request(sock)) { cancelled = true; break; }
                                int bs = (int)std::min<size_t>((size_t)eng.dory.max_batch, pf_end - i);
                                attempted_end = i + (size_t)bs;
                                eng.prefill_dory2(&tok_ids[i], bs, (int)i, nullptr);
                                if (eng.cancel_requested.load(std::memory_order_relaxed)) { cancelled = true; break; }
                                i += (size_t)bs;
                            }
                        }
                    }
                } else if (eng.dual_brain_active || eng.all_gpu_batch_active || eng.model.cfg.is_moe) {
                    size_t pf_end = tok_ids.size() - 1;
                    size_t batch_end = eng.kv_vault.active
                        ? ((pf_end > start_pos + 64) ? (pf_end - 64) : (eng.kv_vault.has_vault_pages() ? start_pos : pf_end))
                        : pf_end;
                    size_t i = start_pos;
                    while (i < batch_end) {
                        if (oro_should_abort_request(sock)) { cancelled = true; break; }
                        if (do_probe && ((i - start_pos) % std::max<size_t>(1, p_stride) < 8) && eng.prompt_hm_toks < p_target) {
                            attempted_end = i + 1;
                            eng.probe_prompt_hm = true; eng.step(tok_ids[i], (int)i, true); eng.probe_prompt_hm = false;
                            if (eng.cancel_requested.load(std::memory_order_relaxed)) { cancelled = true; break; }
                            eng.prompt_hm_toks++;
                            i++;
                        } else {
                            size_t cap_end = (!sys_ckpt_saved && i < sys_ckpt_pos && sys_ckpt_pos < batch_end) ? sys_ckpt_pos : batch_end;
                            int bs = (int)std::min<size_t>(eng.model.cfg.is_moe ? DenseVulkanEngine::MAX_MOE_PREFILL_B : (eng.all_gpu_batch_active ? DenseVulkanEngine::MAX_PREFILL_B : DenseVulkanEngine::MAX_SPEC_B), cap_end - i);
                            attempted_end = i + (size_t)bs;
                            if (eng.model.cfg.is_moe) eng.prefill_moe_batch(&tok_ids[i], bs, (int)i);
                            else                      eng.verify_batch(&tok_ids[i], bs, (int)i, true, nullptr);
                            if (eng.cancel_requested.load(std::memory_order_relaxed)) { cancelled = true; break; }
                            i += (size_t)bs;
                        }
                        if (!sys_ckpt_saved && i == sys_ckpt_pos) {
                            eng.save_recurrent_checkpoint(/*pinned=*/true);
                            sys_ckpt_saved = true;
                        }
                    }
                    if (!cancelled && i < pf_end) {
                        if (eng.kv_vault.has_vault_pages()) {
                            for (; i < pf_end; ++i) {
                                if (oro_should_abort_request(sock)) { cancelled = true; break; }
                                attempted_end = i + 1;
                                eng.step(tok_ids[i], (int)i, true);
                                if (eng.cancel_requested.load(std::memory_order_relaxed)) { cancelled = true; break; }
                            }
                            if (!cancelled) {
                                eng.kv_vault.fresh_decode_tokens = 0u;
                                eng.kv_vault.decode_ticks_since_recall = 0u;
                            }
                        } else {
                            while (i < pf_end) {
                                if (oro_should_abort_request(sock)) { cancelled = true; break; }
                                size_t cap_end = (!sys_ckpt_saved && i < sys_ckpt_pos && sys_ckpt_pos < pf_end) ? sys_ckpt_pos : pf_end;
                                int bs = (int)std::min<size_t>(eng.model.cfg.is_moe ? DenseVulkanEngine::MAX_MOE_PREFILL_B : (eng.all_gpu_batch_active ? DenseVulkanEngine::MAX_PREFILL_B : DenseVulkanEngine::MAX_SPEC_B), cap_end - i);
                                attempted_end = i + (size_t)bs;
                                if (eng.model.cfg.is_moe) eng.prefill_moe_batch(&tok_ids[i], bs, (int)i);
                                else                      eng.verify_batch(&tok_ids[i], bs, (int)i, true, nullptr);
                                if (eng.cancel_requested.load(std::memory_order_relaxed)) { cancelled = true; break; }
                                i += (size_t)bs;
                                if (!sys_ckpt_saved && i == sys_ckpt_pos) {
                                    eng.save_recurrent_checkpoint(/*pinned=*/true);
                                    sys_ckpt_saved = true;
                                }
                            }
                        }
                    }
                } else {
                    for (size_t i = start_pos; i + 1 < tok_ids.size(); ++i) {
                        if (oro_should_abort_request(sock)) { cancelled = true; break; }
                        attempted_end = i + 1;
                        if (do_probe && (i % p_stride == 0) && eng.prompt_hm_toks < p_target) {
                            eng.probe_prompt_hm = true; eng.step(tok_ids[i], (int)i, true); eng.probe_prompt_hm = false;
                            if (eng.cancel_requested.load(std::memory_order_relaxed)) { cancelled = true; break; }
                            eng.prompt_hm_toks++;
                        } else {
                            eng.step(tok_ids[i], (int)i, true);
                            if (eng.cancel_requested.load(std::memory_order_relaxed)) { cancelled = true; break; }
                        }
                        if (!sys_ckpt_saved && i + 1 == sys_ckpt_pos) {
                            eng.save_recurrent_checkpoint(/*pinned=*/true);
                            sys_ckpt_saved = true;
                        }
                    }
                }
                if (cancelled) {
                    printf("[OROCHI CANCEL] Client disconnected mid-prefill — releasing GPU cleanly!\n");
                    fflush(stdout);
                    const bool partial = eng.cancel_requested.load(std::memory_order_relaxed);
                    apply_cancel_kv_cleanup(/*has_mm=*/false, /*in_prefill=*/true, partial, start_pos, attempted_end);
                    return;
                }
                if (do_probe) eng.maybe_recycle_from_probe();
                eng.save_recurrent_checkpoint(/*pinned=*/(start_pos == 0 && tok_ids.size() >= 2048));
            };

            const std::string created_at = iso_now_utc();
            const std::string resp_model = !req_model.empty() ? req_model : model_name;
            const bool is_ollama = (is_oll_chat || is_oll_gen);
            const bool split_think = !is_raw_mode;

            StopSeqFilter stop_flt(stop_seqs);
            ChatStreamParser stream_parser(is_muse_model, tools_active, split_think && think, parsed_tools, muse_start_recip);

            // [v2.6-dory2-steering] Native <think> budget forcing + scratchpad cycle auto-exit
            ThinkBudgetGuard think_guard;
            {
                const int def_tb = cfg.has_default_think_budget ? cfg.default_think_budget
                                 : ((eng.model.cfg.is_dory2 && think) ? 2048 : 0);
                const int eff_tb = resolve_think_budget(dory_st, def_tb);
                const bool def_le = cfg.has_default_think_loop_exit ? cfg.default_think_loop_exit : eng.model.cfg.is_dory2;
                const bool eff_le = resolve_think_loop_exit(dory_st, def_le);
                const int open_tid = tok.token_to_id("<think>");
                const int close_tid = tok.token_to_id("</think>");
                const bool starts_in_think = !is_raw_mode && prompt_ends_in_open_think(ids, open_tid, close_tid);
                think_guard.init(is_raw_mode, starts_in_think, open_tid, close_tid,
                                 eff_tb, eff_le, build_think_force_seq(tok, close_tid));
            }

            if (stream) {
                std::string hdr = is_ollama
                    ? ("HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n" + sse_cors_headers() + "Connection: close\r\n\r\n")
                    : ("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n" + sse_cors_headers() + "Connection: close\r\n\r\n");
                if (!send_all(cli, hdr.data(), hdr.size())) { oro_close_sock(cli); continue; }
                bool alive = true;
                bool cancelled = false;
                auto t_pf0 = std::chrono::steady_clock::now();
                prefill_prompt(cli, ids, pf_start, cancelled);
                if (cancelled) { oro_close_sock(cli); continue; }
                if (oro_should_abort_request(cli)) {
                    printf("[OROCHI CANCEL] Client disconnected before first decode token — releasing GPU cleanly!\n");
                    fflush(stdout);
                    apply_cancel_kv_cleanup(has_mm_oai, /*in_prefill=*/false, /*partial_abort=*/false, pf_start, ids.size() - 1);
                    oro_close_sock(cli);
                    continue;
                }
                int nxt = 0;
                if (eng.dual_brain_active && eng.spec_k > 0 && !eng.kv_vault.active) {
                    int last_id = ids.back();
                    eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
                } else {
                    nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
                }
                if (eng.cancel_requested.load(std::memory_order_relaxed)) {
                    printf("[OROCHI CANCEL] Client disconnected during first decode token — releasing GPU cleanly!\n");
                    fflush(stdout);
                    apply_cancel_kv_cleanup(has_mm_oai, /*in_prefill=*/false, /*partial_abort=*/true, pf_start, ids.size());
                    oro_close_sock(cli);
                    continue;
                }
                auto t0 = std::chrono::steady_clock::now();
                double pf_ms = std::chrono::duration<double, std::milli>(t0 - t_pf0).count();
                double pf_tps = (double)(ids.size() - pf_start) / std::max(1e-4, pf_ms / 1000.0);
                int n_gen = 0;
                bool hit_length = false;
                int streamed_tc_count = 0;
                bool streamed_any_delta = false;
                std::string final_raw;
                ChatMessage streamed_asst{"assistant", "", "", "", "", {}};

                auto make_oai_sse_tail = [&]() -> std::string {
                    double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    char tail[384];
                    std::snprintf(tail, sizeof(tail),
                                  ",\"finish_reason\":null}],\"orochi_tps\":%.2f,\"orochi_tok\":%d,\"orochi_vram_gib\":%.3f,\"orochi_cached_tokens\":%zu,\"orochi_prompt_tokens\":%zu,\"orochi_prefill_ms\":%.1f,\"orochi_pf_tps\":%.1f,\"orochi_kv_mode\":\"%s\",\"orochi_max_ctx\":%d}\n\n",
                                  (double)n_gen / dt, n_gen, eng.vram_used_gib, pf_start, ids.size(), pf_ms, pf_tps, read_kv_mode(eng), eng.max_ctx);
                    return std::string(tail);
                };

                auto send_split_delta = [&](const std::string& d_reason, const std::string& d_cont,
                                            const std::vector<ToolCall>& d_calls) -> bool {
                    if (d_reason.empty() && d_cont.empty() && d_calls.empty()) return true;
                    if (uses_rich_tools) {
                        streamed_asst.reasoning_content += d_reason;
                        streamed_asst.content += d_cont;
                        for (const auto& tc : d_calls) streamed_asst.tool_calls.push_back(tc);
                    }
                    double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    if (is_oll_chat) {
                        std::string line = "{\"model\":\"" + json_escape(resp_model) + "\",\"created_at\":\"" + created_at +
                                           "\",\"message\":{\"role\":\"assistant\",\"content\":\"" + json_escape(d_cont) + "\"";
                        if (!d_reason.empty()) line += ",\"thinking\":\"" + json_escape(d_reason) + "\"";
                        if (!d_calls.empty()) {
                            line += ",\"tool_calls\":" + format_tool_calls_json_array(d_calls);
                            streamed_tc_count += (int)d_calls.size();
                        }
                        line += "},\"done\":false}\n";
                        return send_all(cli, line.data(), line.size());
                    }
                    if (is_oll_gen) {
                        if (d_reason.empty() && d_cont.empty()) return true;
                        std::string line = "{\"model\":\"" + json_escape(resp_model) + "\",\"created_at\":\"" + created_at +
                                           "\",\"response\":\"" + json_escape(d_cont) + "\"";
                        if (!d_reason.empty()) line += ",\"thinking\":\"" + json_escape(d_reason) + "\"";
                        line += ",\"done\":false}\n";
                        return send_all(cli, line.data(), line.size());
                    }
                    if (is_oai_comp) {
                        if (d_cont.empty()) return true;
                        char tail[320];
                        std::snprintf(tail, sizeof(tail),
                                      "\"}],\"orochi_tps\":%.2f,\"orochi_tok\":%d,\"orochi_vram_gib\":%.3f,\"orochi_cached_tokens\":%zu,\"orochi_prefill_ms\":%.1f,\"orochi_pf_tps\":%.1f}\n\n",
                                      (double)n_gen / dt, n_gen, eng.vram_used_gib, pf_start, pf_ms, pf_tps);
                        std::string ev = "data: {\"id\":\"cmpl-blackadder\",\"object\":\"text_completion\",\"model\":\"" + json_escape(resp_model) +
                                         "\",\"choices\":[{\"index\":0,\"finish_reason\":null,\"text\":\"" + json_escape(d_cont) + tail;
                        return send_all(cli, ev.data(), ev.size());
                    }
                    // OpenAI chat SSE chunk(s)
                    if (!d_reason.empty() || !d_cont.empty()) {
                        std::string delta = "{";
                        bool need_comma = false;
                        if (!d_reason.empty()) {
                            delta += "\"reasoning_content\":\"" + json_escape(d_reason) + "\"";
                            need_comma = true;
                        }
                        if (!d_cont.empty()) {
                            if (need_comma) delta += ',';
                            delta += "\"content\":\"" + json_escape(d_cont) + "\"";
                        }
                        delta += "}";
                        std::string ev = "data: {\"id\":\"chatcmpl-blackadder\",\"object\":\"chat.completion.chunk\",\"model\":\"" + json_escape(resp_model) +
                                         "\",\"choices\":[{\"index\":0,\"delta\":" + delta + make_oai_sse_tail();
                        streamed_any_delta = true;
                        if (!send_all(cli, ev.data(), ev.size())) return false;
                    }
                    for (const auto& tc : d_calls) {
                        auto evs = format_oai_sse_tool_call_events(resp_model, tc, streamed_tc_count++, !streamed_any_delta, make_oai_sse_tail());
                        streamed_any_delta = true;
                        for (const auto& ev : evs) {
                            if (!send_all(cli, ev.data(), ev.size())) return false;
                        }
                    }
                    return true;
                };

                Utf8StreamBuffer utf8_buf;
                auto send_tok_chunk = [&](int tid) -> bool {
                    // Poll socket even while buffering UTF-8, stop prefixes, <think>, or multi-token <tool_call> blocks
                    if (oro_should_abort_request(cli)) return false;
                    std::string piece = tok.decode_token(tid);
                    final_raw += piece;
                    n_gen++;
                    bg.http_n_decoded.store(n_gen, std::memory_order_relaxed);
                    std::string utf8_piece = utf8_buf.push(piece);
                    if (utf8_piece.empty()) return true;
                    std::string safe = stop_flt.push(utf8_piece);
                    if (safe.empty()) return true;
                    if (split_think) {
                        StreamDelta sd = stream_parser.push(safe);
                        return send_split_delta(sd.reasoning, sd.content, sd.tool_calls);
                    }
                    static const std::vector<ToolCall> kNoCalls;
                    return send_split_delta("", safe, kNoCalls);
                };

                int pos_cur = (int)ids.size();
                if (eng.dual_brain_active && eng.spec_k > 0) {
                    std::vector<int> emitted;
                    bool stop_hit = false;
                    while (n_gen < max_tok && pos_cur < eng.max_ctx - 1 && alive && !stop_hit) {
                        if (oro_should_abort_request(cli)) { alive = false; break; }
                        if (is_eos(eng.model.cfg, nxt)) break;
                        if (!send_tok_chunk(nxt)) { alive = false; break; }
                        if (stop_flt.hit) break;
                        if (n_gen >= max_tok || pos_cur >= eng.max_ctx - 2) { hit_length = (n_gen >= max_tok); break; }
                        if (oro_should_abort_request(cli)) { alive = false; break; }
                        eng.step_speculative(nxt, pos_cur, max_tok - n_gen + 1, emitted);
                        if (eng.cancel_requested.load(std::memory_order_relaxed)) { alive = false; break; }
                        if (emitted.empty()) break;
                        pos_cur += (int)emitted.size();
                        for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                            int t_em = emitted[ei];
                            if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                            if (!send_tok_chunk(t_em)) { alive = false; stop_hit = true; break; }
                            if (stop_flt.hit) { stop_hit = true; break; }
                            if (n_gen >= max_tok) { hit_length = true; stop_hit = true; break; }
                        }
                        nxt = emitted.back();
                    }
                } else if (eng.mtp_active) { // [v1.2-mtp] Streaming OpenAI/Ollama loop (greedy & sampled)
                    std::vector<int> emitted;
                    bool stop_hit = false;
                    while (n_gen < max_tok && pos_cur < eng.max_ctx - 1 && alive && !stop_hit) {
                        if (oro_should_abort_request(cli)) { alive = false; break; }
                        if (is_eos(eng.model.cfg, nxt)) break;
                        if (!send_tok_chunk(nxt)) { alive = false; break; }
                        if (stop_flt.hit) break;
                        if (n_gen >= max_tok || pos_cur >= eng.max_ctx - 2) { hit_length = (n_gen >= max_tok); break; }
                        if (oro_should_abort_request(cli)) { alive = false; break; }
                        eng.step_mtp_speculative(nxt, pos_cur, max_tok - n_gen + 1, emitted);
                        if (eng.cancel_requested.load(std::memory_order_relaxed)) { alive = false; break; }
                        if (emitted.empty()) break;
                        pos_cur += (int)emitted.size();
                        for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                            int t_em = emitted[ei];
                            if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                            if (!send_tok_chunk(t_em)) { alive = false; stop_hit = true; break; }
                            if (stop_flt.hit) { stop_hit = true; break; }
                            if (n_gen >= max_tok) { hit_length = true; stop_hit = true; break; }
                        }
                        nxt = emitted.back();
                    }
                } else if (eng.ngram_spec_enabled && !eng.model.cfg.is_dory2 && (eng.all_gpu_batch_active || eng.model.cfg.is_moe) && eng.samp_temp <= 1e-4f) {
                    std::vector<int> emitted;
                    bool stop_hit = false;
                    while (n_gen < max_tok && pos_cur < eng.max_ctx - 1 && alive && !stop_hit) {
                        if (oro_should_abort_request(cli)) { alive = false; break; }
                        if (is_eos(eng.model.cfg, nxt)) break;
                        if (!send_tok_chunk(nxt)) { alive = false; break; }
                        if (stop_flt.hit) break;
                        if (n_gen >= max_tok || pos_cur >= eng.max_ctx - 2) { hit_length = (n_gen >= max_tok); break; }
                        if (oro_should_abort_request(cli)) { alive = false; break; }
                        eng.step_ngram_speculative(nxt, pos_cur, max_tok - n_gen + 1, emitted);
                        if (eng.cancel_requested.load(std::memory_order_relaxed)) { alive = false; break; }
                        if (emitted.empty()) break;
                        pos_cur += (int)emitted.size();
                        for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                            int t_em = emitted[ei];
                            if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                            if (!send_tok_chunk(t_em)) { alive = false; stop_hit = true; break; }
                            if (stop_flt.hit) { stop_hit = true; break; }
                            if (n_gen >= max_tok) { hit_length = true; stop_hit = true; break; }
                        }
                        nxt = emitted.back();
                    }
                } else {
                    while (n_gen < max_tok && pos_cur < eng.max_ctx - 1) {
                        if (oro_should_abort_request(cli)) { alive = false; break; }
                        if (is_eos(eng.model.cfg, nxt)) break;
                        if (!send_tok_chunk(nxt)) { alive = false; break; }
                        if (stop_flt.hit) break;
                        if (n_gen >= max_tok) { hit_length = true; break; }
                        if (oro_should_abort_request(cli)) { alive = false; break; }
                        ThinkForceReason fr = think_guard.observe(nxt, ThinkBudgetGuard::is_clean_boundary_piece(tok.decode_token(nxt)));
                        if (fr != ThinkForceReason::None && !think_guard.force_seq.empty()) {
                            printf("[OROCHI THINK GUARD] Forced </think> close (reason=%s, think_toks=%d, loop_P=%d)\n",
                                   think_force_reason_str(fr), think_guard.think_toks, think_guard.detected_loop_period);
                            fflush(stdout);
                            eng.step(nxt, pos_cur++, /*skip_lm=*/true);
                            if (eng.cancel_requested.load(std::memory_order_relaxed)) { alive = false; break; }
                            bool forced_stop = false;
                            for (size_t fi = 0; fi < think_guard.force_seq.size(); ++fi) {
                                if (pos_cur >= eng.max_ctx - 1 || n_gen >= max_tok) {
                                    hit_length = (n_gen >= max_tok);
                                    forced_stop = true;
                                    break;
                                }
                                int ft = think_guard.force_seq[fi];
                                if (!send_tok_chunk(ft)) { alive = false; forced_stop = true; break; }
                                if (stop_flt.hit) { forced_stop = true; break; }
                                const bool is_last = (fi + 1 == think_guard.force_seq.size());
                                if (is_last && n_gen >= max_tok) { hit_length = true; forced_stop = true; break; }
                                int step_out = eng.step(ft, pos_cur++, /*skip_lm=*/!is_last);
                                if (eng.cancel_requested.load(std::memory_order_relaxed)) { alive = false; forced_stop = true; break; }
                                if (is_last) nxt = step_out;
                            }
                            if (forced_stop || !alive) break;
                            continue;
                        }
                        nxt = eng.step(nxt, pos_cur++, false);
                        if (eng.cancel_requested.load(std::memory_order_relaxed)) { alive = false; break; }
                    }
                }
                if (alive && oro_should_abort_request(cli)) alive = false;
                if (alive) {
                    std::string utf8_tail = utf8_buf.finish();
                    std::string tail_s;
                    if (!utf8_tail.empty()) tail_s = stop_flt.push(utf8_tail);
                    if (!stop_flt.hit) tail_s += stop_flt.finish();
                    if (split_think) {
                        StreamDelta f1 = stream_parser.push(tail_s);
                        StreamDelta f2 = stream_parser.finish();
                        std::vector<ToolCall> fin_calls = std::move(f1.tool_calls);
                        fin_calls.insert(fin_calls.end(),
                                         std::make_move_iterator(f2.tool_calls.begin()),
                                         std::make_move_iterator(f2.tool_calls.end()));
                        if (!send_split_delta(f1.reasoning + f2.reasoning, f1.content + f2.content, fin_calls)) alive = false;
                    } else if (!tail_s.empty()) {
                        static const std::vector<ToolCall> kNoCalls;
                        if (!send_split_delta("", tail_s, kNoCalls)) alive = false;
                    }
                }
                if (alive) {
                    double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    const char* freason = hit_length ? "length" : (streamed_tc_count > 0 ? "tool_calls" : "stop");
                    std::ostringstream fos;
                    fos.setf(std::ios::fixed);
                    if (is_ollama) {
                        uint64_t pf_ns = (uint64_t)(pf_ms * 1e6);
                        uint64_t ev_ns = (uint64_t)(dt * 1e9);
                        fos << "{\"model\":\"" << json_escape(resp_model)
                            << "\",\"created_at\":\"" << created_at << "\",";
                        if (is_oll_chat) fos << "\"message\":{\"role\":\"assistant\",\"content\":\"\"}";
                        else             fos << "\"response\":\"\"";
                        fos << ",\"done\":true,\"done_reason\":\"" << freason
                            << "\",\"total_duration\":" << (pf_ns + ev_ns)
                            << ",\"prompt_eval_count\":" << ids.size()
                            << ",\"prompt_eval_duration\":" << pf_ns
                            << ",\"eval_count\":" << n_gen
                            << ",\"eval_duration\":" << ev_ns << "}\n";
                    } else if (is_oai_comp) {
                        fos << "data: {\"id\":\"cmpl-blackadder\",\"object\":\"text_completion\",\"model\":\""
                            << json_escape(resp_model)
                            << "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" << freason
                            << "\"}],\"usage\":{\"prompt_tokens\":" << ids.size()
                            << ",\"completion_tokens\":" << n_gen
                            << ",\"total_tokens\":" << (ids.size() + (size_t)n_gen) << "}";
                        fos.precision(2); fos << ",\"orochi_tps\":" << ((double)n_gen / dt);
                        fos.precision(3); fos << ",\"orochi_vram_gib\":" << eng.vram_used_gib;
                        if (eng.model.cfg.is_dory2) fos << ",\"orochi_dory_loops\":" << eng.model.cfg.dory_num_loops;
                        if (think_guard.forced) fos << ",\"orochi_think_forced\":\"" << think_force_reason_str(think_guard.force_reason) << "\"";
                        fos << "}\n\ndata: [DONE]\n\n";
                    } else {
                        fos << "data: {\"id\":\"chatcmpl-blackadder\",\"object\":\"chat.completion.chunk\",\"model\":\""
                            << json_escape(resp_model)
                            << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << freason
                            << "\"}],\"usage\":{\"prompt_tokens\":" << ids.size()
                            << ",\"completion_tokens\":" << n_gen
                            << ",\"total_tokens\":" << (ids.size() + (size_t)n_gen)
                            << ",\"prompt_tokens_details\":{\"cached_tokens\":" << pf_start
                            << "}},\"orochi_cached_tokens\":" << pf_start;
                        fos.precision(1); fos << ",\"orochi_prefill_ms\":" << pf_ms
                            << ",\"orochi_pf_tps\":" << pf_tps;
                        fos.precision(2); fos << ",\"orochi_tps\":" << ((double)n_gen / dt);
                        fos.precision(3); fos << ",\"orochi_vram_gib\":" << eng.vram_used_gib;
                        if (eng.model.cfg.is_dory2) fos << ",\"orochi_dory_loops\":" << eng.model.cfg.dory_num_loops;
                        if (think_guard.forced) fos << ",\"orochi_think_forced\":\"" << think_force_reason_str(think_guard.force_reason) << "\"";
                        fos << "}\n\ndata: [DONE]\n\n";
                    }
                    std::string fin_s = fos.str();
                    if (!send_all(cli, fin_s.data(), fin_s.size())) alive = false;
                }
                oro_close_sock(cli);
                if (!alive) {
                    const bool partial = eng.cancel_requested.load(std::memory_order_relaxed);
                    printf("[OROCHI CANCEL] Client disconnected mid-stream (tok=%d, partial=%d) — releasing GPU cleanly!\n",
                           n_gen, partial ? 1 : 0);
                    fflush(stdout);
                    apply_cancel_kv_cleanup(has_mm_oai, /*in_prefill=*/false, partial, pf_start, (size_t)pos_cur);
                    update_bg_engine_telemetry(eng);
                    continue;
                }
                if (!is_raw_mode && !hit_length && !stop_flt.hit && !final_raw.empty() && !has_mm_oai) { // [v2.0-vision + v2.2-agent-tools]
                    clear_prompt_cache();
                    if (uses_rich_tools) {
                        cached_rich_msgs = rich_msgs;
                        cached_rich_msgs.push_back(std::move(streamed_asst));
                        cached_tools_raw = tools_raw;
                        cached_tool_choice_raw = tool_choice_raw;
                    } else {
                        cached_msgs = msgs; cached_msgs.push_back({"assistant", final_raw});
                    }
                    cached_tok_ids = eng.kv_tok_ids; cached_think = think; cached_rs = rs;
                } else {
                    clear_prompt_cache();
                }
                update_bg_engine_telemetry(eng);
                eng.promote_hot_experts(2);
                continue;
            }

            // Non-streaming path
            bool cancelled = false;
            auto t_pf0 = std::chrono::steady_clock::now();
            prefill_prompt(cli, ids, pf_start, cancelled);
            if (cancelled) { oro_close_sock(cli); continue; }
            if (oro_should_abort_request(cli)) {
                printf("[OROCHI CANCEL] Client disconnected before first decode token — releasing GPU cleanly!\n");
                fflush(stdout);
                apply_cancel_kv_cleanup(has_mm_oai, /*in_prefill=*/false, /*partial_abort=*/false, pf_start, ids.size() - 1);
                oro_close_sock(cli);
                continue;
            }
            int nxt = 0;
            if (eng.dual_brain_active && eng.spec_k > 0 && !eng.kv_vault.active) {
                int last_id = ids.back();
                eng.verify_batch(&last_id, 1, (int)ids.size() - 1, false, &nxt);
            } else {
                nxt = eng.step(ids.back(), (int)ids.size() - 1, false);
            }
            if (eng.cancel_requested.load(std::memory_order_relaxed)) {
                printf("[OROCHI CANCEL] Client disconnected during first decode token — releasing GPU cleanly!\n");
                fflush(stdout);
                apply_cancel_kv_cleanup(has_mm_oai, /*in_prefill=*/false, /*partial_abort=*/true, pf_start, ids.size());
                oro_close_sock(cli);
                continue;
            }
            std::vector<int> gen;
            std::string raw_acc;
            bool hit_length = false;
            bool alive = true;
            int pos_cur_ns = (int)ids.size();
            auto t0 = std::chrono::steady_clock::now();
            auto push_nonstream_tok = [&](int tid) -> bool {
                gen.push_back(tid);
                bg.http_n_decoded.store((int)gen.size(), std::memory_order_relaxed);
                std::string piece = tok.decode_token(tid);
                raw_acc += piece;
                stop_flt.push(piece);
                return !stop_flt.hit;
            };
            if (eng.dual_brain_active && eng.spec_k > 0) {
                std::vector<int> emitted;
                int pos_cur = (int)ids.size();
                bool stop_hit = false;
                while ((int)gen.size() < max_tok && pos_cur < eng.max_ctx - 1 && alive && !stop_hit) {
                    if (oro_should_abort_request(cli)) { alive = false; break; }
                    if (is_eos(eng.model.cfg, nxt)) break;
                    if (!push_nonstream_tok(nxt)) break;
                    if ((int)gen.size() >= max_tok || pos_cur >= eng.max_ctx - 2) { hit_length = ((int)gen.size() >= max_tok); break; }
                    if (oro_should_abort_request(cli)) { alive = false; break; }
                    eng.step_speculative(nxt, pos_cur, max_tok - (int)gen.size() + 1, emitted);
                    if (eng.cancel_requested.load(std::memory_order_relaxed)) { alive = false; break; }
                    if (emitted.empty()) break;
                    pos_cur += (int)emitted.size();
                    pos_cur_ns = pos_cur;
                    for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                        int t_em = emitted[ei];
                        if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                        if (!push_nonstream_tok(t_em)) { stop_hit = true; break; }
                        if ((int)gen.size() >= max_tok) { hit_length = true; stop_hit = true; break; }
                    }
                    nxt = emitted.back();
                }
            } else if (eng.mtp_active) { // [v1.2-mtp] Non-streaming OpenAI/Ollama loop (greedy & sampled)
                std::vector<int> emitted;
                int pos_cur = (int)ids.size();
                bool stop_hit = false;
                while ((int)gen.size() < max_tok && pos_cur < eng.max_ctx - 1 && alive && !stop_hit) {
                    if (oro_should_abort_request(cli)) { alive = false; break; }
                    if (is_eos(eng.model.cfg, nxt)) break;
                    if (!push_nonstream_tok(nxt)) break;
                    if ((int)gen.size() >= max_tok || pos_cur >= eng.max_ctx - 2) { hit_length = ((int)gen.size() >= max_tok); break; }
                    if (oro_should_abort_request(cli)) { alive = false; break; }
                    eng.step_mtp_speculative(nxt, pos_cur, max_tok - (int)gen.size() + 1, emitted);
                    if (eng.cancel_requested.load(std::memory_order_relaxed)) { alive = false; break; }
                    if (emitted.empty()) break;
                    pos_cur += (int)emitted.size();
                    pos_cur_ns = pos_cur;
                    for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                        int t_em = emitted[ei];
                        if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                        if (!push_nonstream_tok(t_em)) { stop_hit = true; break; }
                        if ((int)gen.size() >= max_tok) { hit_length = true; stop_hit = true; break; }
                    }
                    nxt = emitted.back();
                }
            } else if (eng.ngram_spec_enabled && !eng.model.cfg.is_dory2 && (eng.all_gpu_batch_active || eng.model.cfg.is_moe) && eng.samp_temp <= 1e-4f) {
                std::vector<int> emitted;
                int pos_cur = (int)ids.size();
                bool stop_hit = false;
                while ((int)gen.size() < max_tok && pos_cur < eng.max_ctx - 1 && alive && !stop_hit) {
                    if (oro_should_abort_request(cli)) { alive = false; break; }
                    if (is_eos(eng.model.cfg, nxt)) break;
                    if (!push_nonstream_tok(nxt)) break;
                    if ((int)gen.size() >= max_tok || pos_cur >= eng.max_ctx - 2) { hit_length = ((int)gen.size() >= max_tok); break; }
                    if (oro_should_abort_request(cli)) { alive = false; break; }
                    eng.step_ngram_speculative(nxt, pos_cur, max_tok - (int)gen.size() + 1, emitted);
                    if (eng.cancel_requested.load(std::memory_order_relaxed)) { alive = false; break; }
                    if (emitted.empty()) break;
                    pos_cur += (int)emitted.size();
                    pos_cur_ns = pos_cur;
                    for (size_t ei = 0; ei + 1 < emitted.size(); ++ei) {
                        int t_em = emitted[ei];
                        if (is_eos(eng.model.cfg, t_em)) { stop_hit = true; break; }
                        if (!push_nonstream_tok(t_em)) { stop_hit = true; break; }
                        if ((int)gen.size() >= max_tok) { hit_length = true; stop_hit = true; break; }
                    }
                    nxt = emitted.back();
                }
            } else {
                while ((int)gen.size() < max_tok && pos_cur_ns < eng.max_ctx - 1) {
                    if (oro_should_abort_request(cli)) { alive = false; break; }
                    if (is_eos(eng.model.cfg, nxt)) break;
                    if (!push_nonstream_tok(nxt)) break;
                    if ((int)gen.size() >= max_tok) { hit_length = true; break; }
                    if (oro_should_abort_request(cli)) { alive = false; break; }
                    ThinkForceReason fr = think_guard.observe(nxt, ThinkBudgetGuard::is_clean_boundary_piece(tok.decode_token(nxt)));
                    if (fr != ThinkForceReason::None && !think_guard.force_seq.empty()) {
                        printf("[OROCHI THINK GUARD] Forced </think> close (reason=%s, think_toks=%d, loop_P=%d)\n",
                               think_force_reason_str(fr), think_guard.think_toks, think_guard.detected_loop_period);
                        fflush(stdout);
                        eng.step(nxt, pos_cur_ns++, /*skip_lm=*/true);
                        if (eng.cancel_requested.load(std::memory_order_relaxed)) { alive = false; break; }
                        bool forced_stop = false;
                        for (size_t fi = 0; fi < think_guard.force_seq.size(); ++fi) {
                            if (pos_cur_ns >= eng.max_ctx - 1 || (int)gen.size() >= max_tok) {
                                hit_length = ((int)gen.size() >= max_tok);
                                forced_stop = true;
                                break;
                            }
                            int ft = think_guard.force_seq[fi];
                            if (!push_nonstream_tok(ft)) { forced_stop = true; break; }
                            const bool is_last = (fi + 1 == think_guard.force_seq.size());
                            if (is_last && (int)gen.size() >= max_tok) { hit_length = true; forced_stop = true; break; }
                            int step_out = eng.step(ft, pos_cur_ns++, /*skip_lm=*/!is_last);
                            if (eng.cancel_requested.load(std::memory_order_relaxed)) { alive = false; forced_stop = true; break; }
                            if (is_last) nxt = step_out;
                        }
                        if (forced_stop || !alive) break;
                        continue;
                    }
                    nxt = eng.step(nxt, pos_cur_ns++, false);
                    if (eng.cancel_requested.load(std::memory_order_relaxed)) { alive = false; break; }
                }
            }
            if (!alive || oro_should_abort_request(cli)) {
                const bool partial = eng.cancel_requested.load(std::memory_order_relaxed);
                printf("[OROCHI CANCEL] Client disconnected mid-decode (tok=%zu, partial=%d) — releasing GPU cleanly!\n",
                       gen.size(), partial ? 1 : 0);
                fflush(stdout);
                apply_cancel_kv_cleanup(has_mm_oai, /*in_prefill=*/false, partial, pf_start, (size_t)pos_cur_ns);
                oro_close_sock(cli);
                update_bg_engine_telemetry(eng);
                continue;
            }
            double dt = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            double pf_ms = std::chrono::duration<double, std::milli>(t0 - t_pf0).count();
            double pf_tps = (double)(ids.size() - pf_start) / std::max(1e-4, pf_ms / 1000.0);
            if (!stop_seqs.empty()) {
                size_t best_pos = std::string::npos;
                for (const auto& st : stop_seqs) {
                    if (st.empty()) continue;
                    size_t p = raw_acc.find(st);
                    if (p != std::string::npos && p < best_pos) best_pos = p;
                }
                if (best_pos != std::string::npos) raw_acc.resize(best_pos);
            }
            ParsedAssistantOutput parsed_out = split_think
                ? parse_assistant_output(raw_acc, is_muse_model, tools_active, think, parsed_tools, muse_start_recip)
                : ParsedAssistantOutput{"", raw_acc, {}};
            bool sp_en = false; const char* sp_m = "off"; uint64_t sp_a = 0, sp_d = 0;
            read_spec_stats(eng, sp_en, sp_m, sp_a, sp_d);
            const char* freason = hit_length ? "length" : (parsed_out.has_tool_calls() ? "tool_calls" : "stop");

            std::string resp;
            if (is_oll_chat) {
                uint64_t pf_ns = (uint64_t)(pf_ms * 1e6), ev_ns = (uint64_t)(dt * 1e9);
                std::ostringstream os;
                os << "{\"model\":\"" << json_escape(resp_model) << "\",\"created_at\":\"" << created_at
                   << "\",\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(parsed_out.content) << "\"";
                if (!parsed_out.reasoning.empty()) os << ",\"thinking\":\"" << json_escape(parsed_out.reasoning) << "\"";
                if (parsed_out.has_tool_calls()) os << ",\"tool_calls\":" << format_tool_calls_json_array(parsed_out.tool_calls);
                os << "},\"done\":true,\"done_reason\":\"" << freason << "\",\"total_duration\":" << (pf_ns + ev_ns)
                   << ",\"prompt_eval_count\":" << ids.size() << ",\"prompt_eval_duration\":" << pf_ns
                   << ",\"eval_count\":" << gen.size() << ",\"eval_duration\":" << ev_ns << "}";
                resp = os.str();
            } else if (is_oll_gen) {
                uint64_t pf_ns = (uint64_t)(pf_ms * 1e6), ev_ns = (uint64_t)(dt * 1e9);
                std::ostringstream os;
                os << "{\"model\":\"" << json_escape(resp_model) << "\",\"created_at\":\"" << created_at
                   << "\",\"response\":\"" << json_escape(parsed_out.content) << "\"";
                if (!parsed_out.reasoning.empty()) os << ",\"thinking\":\"" << json_escape(parsed_out.reasoning) << "\"";
                os << ",\"done\":true,\"done_reason\":\"" << freason << "\",\"total_duration\":" << (pf_ns + ev_ns)
                   << ",\"prompt_eval_count\":" << ids.size() << ",\"prompt_eval_duration\":" << pf_ns
                   << ",\"eval_count\":" << gen.size() << ",\"eval_duration\":" << ev_ns << "}";
                resp = os.str();
            } else if (is_oai_comp) {
                char meta[448];
                std::snprintf(meta, sizeof(meta),
                              ",\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"total_tokens\":%zu},\"orochi_cached_tokens\":%zu,\"orochi_prefill_ms\":%.1f,\"orochi_pf_tps\":%.1f,\"orochi_tps\":%.2f,\"orochi_vram_gib\":%.3f}",
                              ids.size(), gen.size(), ids.size() + gen.size(), pf_start, pf_ms, pf_tps, (double)gen.size() / dt, eng.vram_used_gib);
                resp = "{\"id\":\"cmpl-blackadder\",\"object\":\"text_completion\",\"model\":\"" + json_escape(resp_model) +
                       "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(parsed_out.content) +
                       "\",\"finish_reason\":\"" + freason + "\"}]" + meta;
            } else {
                char meta[640];
                std::snprintf(meta, sizeof(meta),
                              ",\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"total_tokens\":%zu,\"prompt_tokens_details\":{\"cached_tokens\":%zu}},\"orochi_cached_tokens\":%zu,\"orochi_prefill_ms\":%.1f,\"orochi_pf_tps\":%.1f,\"orochi_tps\":%.2f,\"orochi_vram_gib\":%.3f,\"orochi_spec_acc\":%llu,\"orochi_spec_draft\":%llu,\"orochi_dory_loops\":%d,\"orochi_think_forced\":\"%s\"}",
                              ids.size(), gen.size(), ids.size() + gen.size(), pf_start, pf_start, pf_ms, pf_tps, (double)gen.size() / dt, eng.vram_used_gib,
                              (unsigned long long)sp_a, (unsigned long long)sp_d,
                              eng.model.cfg.is_dory2 ? eng.model.cfg.dory_num_loops : 0,
                              think_force_reason_str(think_guard.force_reason));
                std::string msg_json = format_oai_assistant_message_json(parsed_out);
                resp = "{\"id\":\"chatcmpl-blackadder\",\"object\":\"chat.completion\",\"model\":\"" + json_escape(resp_model) +
                       "\",\"choices\":[{\"index\":0,\"message\":" + msg_json +
                       ",\"finish_reason\":\"" + freason + "\"}]" + meta;
            }
            const bool sent_ok = reply_http(200, resp);
            if (!sent_ok) {
                printf("[OROCHI CANCEL] Client broken pipe writing non-streaming reply — clearing prompt cache!\n");
                fflush(stdout);
                apply_cancel_kv_cleanup(has_mm_oai, /*in_prefill=*/false, /*partial_abort=*/false, pf_start, (size_t)pos_cur_ns);
                update_bg_engine_telemetry(eng);
                continue;
            }
            if (!is_raw_mode && !hit_length && !stop_flt.hit && !raw_acc.empty() && !has_mm_oai) { // [v2.0-vision + v2.2-agent-tools]
                clear_prompt_cache();
                if (uses_rich_tools) {
                    ChatMessage asst_m;
                    asst_m.role = "assistant";
                    asst_m.content = parsed_out.content;
                    asst_m.reasoning_content = parsed_out.reasoning;
                    asst_m.tool_calls = parsed_out.tool_calls;
                    cached_rich_msgs = rich_msgs;
                    cached_rich_msgs.push_back(std::move(asst_m));
                    cached_tools_raw = tools_raw;
                    cached_tool_choice_raw = tool_choice_raw;
                } else {
                    cached_msgs = msgs; cached_msgs.push_back({"assistant", raw_acc});
                }
                cached_tok_ids = eng.kv_tok_ids; cached_think = think; cached_rs = rs;
            } else {
                clear_prompt_cache();
            }
            update_bg_engine_telemetry(eng);
            eng.promote_hot_experts(2);
            continue;
        }
        reply_http(404, "{\"error\":\"not found\"}");
    }
    printf("[BLACKADDER HTTP] Signal %d received — draining active job and releasing Vulkan VRAM...\n",
           orochi::bouncer::last_shutdown_signal());
    fflush(stdout);
    {
        bg.cancel_req.store(true);
        if (bg_worker.joinable()) bg_worker.join();
    }
    oro_close_sock(srv);
    {
        std::lock_guard<std::mutex> lk(gpu_mu);
        if (eng_ptr) {
            teardown_vulkan_engine(*eng_ptr);
            eng_ptr.reset();
        }
        tok_ptr.reset();
    }
#ifdef _WIN32
    WSACleanup();
#endif
    printf("[BLACKADDER HTTP] Shutdown complete (0.0000 GiB VRAM retained).\n");
    fflush(stdout);
}

// Backwards-compatible wrapper (disables hot switch since caller owns stack references)
[[maybe_unused]] static void run_http_server(DenseVulkanEngine& eng, const BpeTokenizer& tok, int port, const std::string& model_name) {
    (void)eng; (void)tok; (void)port; (void)model_name;
    fprintf(stderr, "[OROCHI ERR] Use run_http_server_managed() with unique_ptr ownership.\n");
    std::exit(1);
}

} // namespace orochi
