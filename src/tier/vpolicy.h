// vpolicy.h - the pure parts of game mode (src/tier/vmode.h): the automatic trigger's decision and the test plan of
// `nc run --vram-test`. Header only, no GPU, no engine: tests/t_ops_game.cpp checks them on their own.
#pragma once
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace nc::vmode {

// ---- automatic trigger (--game-mode auto). Every poll (2 s) the caller passes whether a full-screen application runs
// (SHQueryUserNotificationState: QUNS_RUNNING_D3D_FULL_SCREEN or QUNS_BUSY), the time, whether the current mode is
// "normal", and whether the current mode was set by this trigger (not by a manual request in between), or is about to be:
// its request for the reduced mode still waits for the running answer.
// Returns "reduced" (ask for the reduced mode), "normal" (give the VRAM back) or "" (nothing to do).
struct AutoState {
    bool engaged = false;          // the trigger asked for the reduced mode and has not released it yet
    long long last_full_ms = 0;    // last poll that saw a full-screen application
};
inline const char* auto_decide(AutoState& st, bool full_screen, long long now_ms, bool mode_is_normal, bool auto_owned,
                               long long release_ms = 30000) {
    if (full_screen) {
        st.last_full_ms = now_ms;
        if (!st.engaged && mode_is_normal) { st.engaged = true; return "reduced"; }
        return "";
    }
    if (st.engaged && now_ms - st.last_full_ms >= release_ms) {
        st.engaged = false;
        return auto_owned ? "normal" : "";      // a manual request took over in between: leave its mode alone. ("normal" replaces a "reduced" that still waits)
    }
    return "";
}

// Whose is the mode in use? A request of the trigger waits until the running answer ends, in a queue that keeps only the newest.
struct AutoOwner {
    std::atomic<bool> pending{false};      // the trigger's request for the reduced mode has not run yet
    std::atomic<bool> owned{false};        // the reduced mode in use is the trigger's
    std::atomic<bool> waits{false};        // a request of the trigger, of either mode, has not run yet: nothing may replace it
    void asked(bool reduced) { pending.store(reduced); waits.store(true); }
    void ran(bool reduced) { owned.store(pending.exchange(false) && reduced); waits.store(false); }       // any mode change
    bool mine() const { return owned.load() || pending.load(); }
};

// ---- test plan: "N:MODE[:GB],N:MODE,..." = after generated token N, switch to MODE ("normal", "reduced" with GB,
// "freed") or "regrow" (Engine::regrow_slab, which must respect the mode's limit). Returns false with a message on a
// malformed plan.
struct PlanStep { int after = 0; std::string mode; double gb = 0; };
inline bool parse_plan(const std::string& spec, std::vector<PlanStep>& out, std::string& err) {
    out.clear();
    size_t i = 0;
    while (i <= spec.size()) {
        size_t j = spec.find(',', i);
        if (j == std::string::npos) j = spec.size();
        const std::string item = spec.substr(i, j - i);
        PlanStep st;
        const size_t c1 = item.find(':');
        if (c1 == std::string::npos) { err = "\"" + item + "\": expected N:MODE[:GB]"; return false; }
        char* end = nullptr;
        const long n = strtol(item.c_str(), &end, 10);
        if (end != item.c_str() + c1 || n < 1 || n > 100000000) { err = "\"" + item + "\": N must be a token number >= 1"; return false; }
        st.after = (int)n;
        const size_t c2 = item.find(':', c1 + 1);
        st.mode = item.substr(c1 + 1, c2 == std::string::npos ? std::string::npos : c2 - c1 - 1);
        if (st.mode != "normal" && st.mode != "reduced" && st.mode != "freed" && st.mode != "regrow") {
            err = "\"" + item + "\": MODE must be normal, reduced, freed or regrow";
            return false;
        }
        if (st.mode == "reduced") {
            if (c2 == std::string::npos) { err = "\"" + item + "\": reduced needs :GB"; return false; }
            const std::string g = item.substr(c2 + 1);
            st.gb = strtod(g.c_str(), &end);
            if (g.empty() || *end || !(st.gb >= 0) || !std::isfinite(st.gb)) { err = "\"" + item + "\": GB must be a number >= 0"; return false; }
        } else if (c2 != std::string::npos) { err = "\"" + item + "\": only reduced takes :GB"; return false; }
        out.push_back(st);
        i = j + 1;
    }
    return !out.empty();
}

} // namespace nc::vmode
