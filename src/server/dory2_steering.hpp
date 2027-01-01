#pragma once
// dory2_steering.hpp — Dory2-Native Inference Steering for BLACKADDER v2.6
//   1. Per-request dynamic Dory2 loop count (dory_loops: 1..4 + optional reasoning_effort auto-mapping)
//   2. Native <think> Budget Forcing (--think-budget / max_thinking_tokens / think_budget)
//   3. Smart <think> Scratchpad Loop Auto-Exit (detects verbatim N-gram cycles inside <think> and closes </think>)
// Pure header-only C++17, zero GPU dependency, 100% unit-testable.

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

namespace orochi {

enum class ThinkForceReason {
    None = 0,
    BudgetHit = 1,
    LoopDetected = 2,
};

static inline const char* think_force_reason_str(ThinkForceReason r) {
    switch (r) {
        case ThinkForceReason::BudgetHit:    return "budget";
        case ThinkForceReason::LoopDetected: return "loop";
        default:                             return "none";
    }
}

struct Dory2RequestSteering {
    bool has_req_dory_loops = false;
    int  req_dory_loops = 0;
    bool has_req_think_budget = false;
    int  req_think_budget = 0;
    bool has_req_think_loop_exit = false;
    bool req_think_loop_exit = false;
    std::string reasoning_effort;
};

static inline int resolve_target_dory_loops(const Dory2RequestSteering& st,
                                            int server_default_loops,
                                            int max_loops,
                                            bool auto_loops) {
    const int ml = std::max(1, max_loops);
    if (st.has_req_dory_loops && st.req_dory_loops > 0) {
        return std::max(1, std::min(ml, st.req_dory_loops));
    }
    if (auto_loops && !st.reasoning_effort.empty()) {
        std::string lo;
        lo.reserve(st.reasoning_effort.size());
        for (unsigned char c : st.reasoning_effort) lo.push_back((char)std::tolower(c));
        if (lo == "low" || lo == "minimal" || lo == "none" || lo == "fast") return 1;
        if (lo == "medium" || lo == "med" || lo == "balanced") return std::min(2, ml);
        if (lo == "high" || lo == "max" || lo == "xhigh" || lo == "deep") return std::min(4, ml);
    }
    return std::max(1, std::min(ml, server_default_loops));
}

static inline int resolve_think_budget(const Dory2RequestSteering& st, int default_think_budget) {
    if (st.has_req_think_budget) return std::max(0, st.req_think_budget);
    return std::max(0, default_think_budget);
}

static inline bool resolve_think_loop_exit(const Dory2RequestSteering& st, bool default_think_loop_exit) {
    if (st.has_req_think_loop_exit) return st.req_think_loop_exit;
    return default_think_loop_exit;
}

// Inspect the last few prompt tokens to determine if the chat template opened <think> without closing it.
static inline bool prompt_ends_in_open_think(const std::vector<int>& prompt_ids,
                                             int open_think_tid,
                                             int close_think_tid) {
    if (open_think_tid < 0 || prompt_ids.empty()) return false;
    const size_t n = prompt_ids.size();
    const size_t scan_lo = (n > 8) ? (n - 8) : 0;
    for (size_t i = n; i-- > scan_lo;) {
        if (close_think_tid >= 0 && prompt_ids[i] == close_think_tid) return false;
        if (prompt_ids[i] == open_think_tid) return true;
    }
    return false;
}

// Build a clean closing token sequence that is guaranteed to include close_think_tid.
template <typename TokT>
static inline std::vector<int> build_think_force_seq(const TokT& tok, int close_think_tid) {
    if (close_think_tid < 0) return {};
    std::vector<int> seq = tok.encode("\n</think>\n");
    bool has_close = false;
    for (int id : seq) {
        if (id == close_think_tid) { has_close = true; break; }
    }
    if (has_close && seq.size() <= 6) return seq;
    std::vector<int> fb;
    std::vector<int> nl = tok.encode("\n");
    if (nl.size() == 1 && nl[0] >= 0) fb.push_back(nl[0]);
    fb.push_back(close_think_tid);
    if (nl.size() == 1 && nl[0] >= 0) fb.push_back(nl[0]);
    return fb;
}

// Stateful per-request guard for <think> budget forcing and verbatim scratchpad cycle auto-exit.
struct ThinkBudgetGuard {
    bool enabled = false;
    bool in_think = false;
    bool closed = false;
    bool forced = false;
    ThinkForceReason force_reason = ThinkForceReason::None;
    int open_tid = -1;
    int close_tid = -1;
    int budget = 0;
    int budget_grace = 32; // wait up to +32 tokens for a clean sentence/newline boundary before forcing </think>
    bool loop_exit = false;
    int think_toks = 0;
    int detected_loop_period = 0;
    std::vector<int> think_hist;
    std::vector<int> force_seq;

    void init(bool is_raw_mode,
              bool starts_in_think,
              int open_id,
              int close_id,
              int max_think_toks,
              bool enable_loop_exit,
              std::vector<int> close_seq) {
        enabled = false;
        in_think = false;
        closed = false;
        forced = false;
        force_reason = ThinkForceReason::None;
        open_tid = open_id;
        close_tid = close_id;
        budget = std::max(0, max_think_toks);
        loop_exit = enable_loop_exit;
        think_toks = 0;
        detected_loop_period = 0;
        think_hist.clear();
        force_seq.clear();

        if (is_raw_mode || close_id < 0 || (budget <= 0 && !loop_exit)) return;
        bool has_close = false;
        for (int id : close_seq) {
            if (id == close_id) { has_close = true; break; }
        }
        if (has_close && !close_seq.empty()) force_seq = std::move(close_seq);
        else force_seq = {close_id};

        enabled = true;
        in_think = starts_in_think;
        think_hist.reserve((budget > 0) ? (size_t)std::min(budget + budget_grace + 16, 2048) : 512u);
    }

    static inline bool is_clean_boundary_piece(const std::string& piece) {
        if (piece.empty()) return false;
        for (size_t i = piece.size(); i-- > 0;) {
            char c = piece[i];
            if (c == ' ' || c == '\t' || c == '\r') continue;
            return (c == '\n' || c == '.' || c == '!' || c == '?' || c == ';');
        }
        return false;
    }

    // Observe a newly emitted token tid. Returns Non-None ONCE when caller should immediately
    // feed force_seq (</think>) to transition cleanly into the final answer.
    ThinkForceReason observe(int tid, bool at_boundary = true) {
        if (!enabled || forced) return ThinkForceReason::None;
        if (!in_think) {
            if (!closed && open_tid >= 0 && tid == open_tid) {
                in_think = true;
                think_toks = 0;
                think_hist.clear();
            }
            return ThinkForceReason::None;
        }
        if (tid == close_tid) {
            in_think = false;
            closed = true;
            return ThinkForceReason::None;
        }
        think_toks++;
        think_hist.push_back(tid);

        if (budget > 0 && think_toks >= budget && (at_boundary || think_toks >= budget + budget_grace)) {
            forced = true;
            in_think = false;
            closed = true;
            force_reason = ThinkForceReason::BudgetHit;
            return force_reason;
        }

        // Scratchpad verbatim cycle detector (inside <think> ONLY):
        //   - Period P in [12..160]: 2 exact back-to-back copies (catches repeated reasoning sentences!)
        //   - Period P in [4..11]:   3 exact back-to-back copies (catches tight phrase chanting without
        //                            false-tripping on brief 2x math expressions)
        if (loop_exit && think_toks >= 48) {
            const size_t n = think_hist.size();
            for (int P = 4; P <= 160; ++P) {
                const int reps = (P < 12) ? 3 : 2;
                if ((size_t)(reps * P) > n) continue;
                bool match = true;
                for (int k = 0; k < P && match; ++k) {
                    const int t0 = think_hist[n - 1 - (size_t)k];
                    for (int r = 1; r < reps; ++r) {
                        if (think_hist[n - 1 - (size_t)k - (size_t)(r * P)] != t0) {
                            match = false;
                            break;
                        }
                    }
                }
                if (match) {
                    forced = true;
                    in_think = false;
                    closed = true;
                    detected_loop_period = P;
                    force_reason = ThinkForceReason::LoopDetected;
                    return force_reason;
                }
            }
        }
        return ThinkForceReason::None;
    }
};

} // namespace orochi
