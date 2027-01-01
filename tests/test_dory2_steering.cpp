// test_dory2_steering.cpp — ASan/UBSan unit tests for BLACKADDER v2.6 Dory2-Native Steering
// Tests dynamic per-request loop resolution, prompt open-think detection, <think> budget forcing,
// and verbatim scratchpad cycle auto-exit without requiring a GPU.

#include "server/dory2_steering.hpp"
#include <cassert>
#include <cstdio>
#include <vector>

using namespace orochi;

struct FakeTok {
    int open_id = 100;
    int close_id = 101;
    int nl_id = 10;
    std::vector<int> encode(const std::string& s) const {
        if (s == "\n</think>\n") return {nl_id, close_id, nl_id};
        if (s == "\n") return {nl_id};
        return {};
    }
};

static void test_loop_resolution() {
    Dory2RequestSteering st;
    assert(resolve_target_dory_loops(st, 2, 4, false) == 2);
    assert(resolve_target_dory_loops(st, 9, 4, false) == 4);
    assert(resolve_target_dory_loops(st, 0, 4, false) == 1);

    st.has_req_dory_loops = true;
    st.req_dory_loops = 4;
    assert(resolve_target_dory_loops(st, 2, 4, false) == 4);
    st.req_dory_loops = 99;
    assert(resolve_target_dory_loops(st, 2, 4, false) == 4);

    // reasoning_effort only maps when auto_loops=true and explicit dory_loops is absent
    Dory2RequestSteering st2;
    st2.reasoning_effort = "high";
    assert(resolve_target_dory_loops(st2, 2, 4, false) == 2);
    assert(resolve_target_dory_loops(st2, 2, 4, true) == 4);
    st2.reasoning_effort = "low";
    assert(resolve_target_dory_loops(st2, 2, 4, true) == 1);
    st2.reasoning_effort = "medium";
    assert(resolve_target_dory_loops(st2, 4, 4, true) == 2);
    printf("[PASS] test_loop_resolution\n");
}

static void test_prompt_open_think_detection() {
    const int OPEN = 100, CLOSE = 101, NL = 10;
    // Dory2 think=true ends with <think>\n
    assert(prompt_ends_in_open_think({1, 2, 3, OPEN, NL}, OPEN, CLOSE) == true);
    // Dory2 think=false ends with <think></think>
    assert(prompt_ends_in_open_think({1, 2, 3, OPEN, CLOSE}, OPEN, CLOSE) == false);
    // Previous turn had <think>...</think>, current turn has no <think>
    assert(prompt_ends_in_open_think({1, OPEN, 5, 6, CLOSE, 7, 8, 9}, OPEN, CLOSE) == false);
    // Empty or invalid token IDs
    assert(prompt_ends_in_open_think({}, OPEN, CLOSE) == false);
    assert(prompt_ends_in_open_think({1, 2, OPEN}, -1, CLOSE) == false);
    printf("[PASS] test_prompt_open_think_detection\n");
}

static void test_budget_forcing() {
    FakeTok tok;
    auto fseq = build_think_force_seq(tok, tok.close_id);
    assert(fseq.size() == 3 && fseq[1] == tok.close_id);

    ThinkBudgetGuard g;
    g.init(/*is_raw=*/false, /*starts_in_think=*/true, tok.open_id, tok.close_id,
           /*budget=*/5, /*loop_exit=*/false, fseq);
    assert(g.enabled && g.in_think && !g.forced);
    for (int i = 0; i < 4; ++i) {
        assert(g.observe(200 + i, false) == ThinkForceReason::None);
    }
    // At token 5 without boundary, grace window holds cleanly until punctuation/newline!
    assert(g.observe(204, false) == ThinkForceReason::None);
    assert(g.observe(205, false) == ThinkForceReason::None);
    assert(ThinkBudgetGuard::is_clean_boundary_piece("391.\n") == true);
    assert(ThinkBudgetGuard::is_clean_boundary_piece("39") == false);
    assert(g.observe(206, true) == ThinkForceReason::BudgetHit);
    assert(g.forced && !g.in_think && g.closed);
    // Never fires twice
    assert(g.observe(207, true) == ThinkForceReason::None);
    printf("[PASS] test_budget_forcing\n");
}

static void test_natural_close_disarms_guard() {
    FakeTok tok;
    ThinkBudgetGuard g;
    g.init(false, true, tok.open_id, tok.close_id, 10, true, {tok.close_id});
    assert(g.observe(50) == ThinkForceReason::None);
    assert(g.observe(51) == ThinkForceReason::None);
    assert(g.observe(tok.close_id) == ThinkForceReason::None);
    assert(!g.in_think && g.closed && !g.forced);
    // Even long verbatim loops AFTER </think> (e.g. code/tables) MUST NEVER trigger think guard!
    for (int r = 0; r < 5; ++r) {
        for (int p = 0; p < 20; ++p) {
            assert(g.observe(300 + p) == ThinkForceReason::None);
        }
    }
    assert(!g.forced);
    printf("[PASS] test_natural_close_disarms_guard\n");
}

static void test_think_loop_auto_exit() {
    FakeTok tok;
    ThinkBudgetGuard g;
    g.init(false, true, tok.open_id, tok.close_id, /*budget=*/0, /*loop_exit=*/true, {tok.nl_id, tok.close_id, tok.nl_id});
    // Emit 40 distinct useful reasoning tokens first (like Dory2 nailing both HMAC bugs in sentences 1-3!)
    for (int i = 0; i < 40; ++i) {
        assert(g.observe(1000 + i) == ThinkForceReason::None);
    }
    // Emit a 24-token sentence once: must NOT trip
    for (int i = 0; i < 24; ++i) {
        assert(g.observe(2000 + i) == ThinkForceReason::None);
    }
    // Repeat that exact 24-token sentence a second time: trips on the final token!
    ThinkForceReason fired = ThinkForceReason::None;
    for (int i = 0; i < 24; ++i) {
        fired = g.observe(2000 + i);
        if (i < 23) assert(fired == ThinkForceReason::None);
    }
    assert(fired == ThinkForceReason::LoopDetected);
    assert(g.detected_loop_period == 24);
    assert(g.forced && !g.in_think);
    printf("[PASS] test_think_loop_auto_exit\n");
}

static void test_raw_mode_disabled() {
    FakeTok tok;
    ThinkBudgetGuard g;
    g.init(/*is_raw=*/true, true, tok.open_id, tok.close_id, 5, true, {tok.close_id});
    assert(!g.enabled);
    for (int i = 0; i < 20; ++i) assert(g.observe(999) == ThinkForceReason::None);
    printf("[PASS] test_raw_mode_disabled\n");
}

int main() {
    test_loop_resolution();
    test_prompt_open_think_detection();
    test_budget_forcing();
    test_natural_close_disarms_guard();
    test_think_loop_auto_exit();
    test_raw_mode_disabled();
    printf("[DORY2 STEERING UNIT TESTS] ALL 6/6 PASS!\n");
    return 0;
}
