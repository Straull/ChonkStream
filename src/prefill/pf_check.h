// pf_check.h — validation of an ingestion pass against a per-token reference that has the intermediates of every
// block (ref/ncref.py dumps, or the token engine's trace stacked token by token): the hooks of a prefill::Request
// (capture, route_hook) compare every intermediate row as it is computed, with `nc check`'s gate (check.cpp: array-
// relative error max|a-b|/max|b| AND l2 error |a-b|_2/|b|_2 <= tol per (key, block, token)), expert ids exact or a
// followed near-tie (route_follow), and the first divergence named by token, block and key.
#pragma once
#include <functional>
#include <map>
#include <string>

#include "prefill.h"

namespace nc::prefill {

struct CheckConfig {
    double tol = 1e-3;             // intermediates and final logits
    f32 follow_tol = 2e-5f;        // largest key gap of a followed routing difference
    bool follow = true;            // follow near-ties (else any id difference fails)
    bool quiet = false;
    int max_notes = 20;            // routing notes printed
};

class Checker {
  public:
    // get(key, t, out): row t of the reference array `key` ("b3.x", "h", "logits"; t = -1: the whole array); false if absent
    typedef std::function<bool(const std::string& key, int t, std::vector<f32>& out)> GetF;
    typedef std::function<bool(const std::string& key, int t, std::vector<int>& out)> GetI;
    Checker(const ModelRef& m, GetF getf, GetI geti, const CheckConfig& cc, FILE* out = stderr);

    // hooks to put into a prefill::Request
    void capture(const char* key, int block, int t0, int nt, gpu::dptr src, int cols, int ld);
    void route_hook(int block, int t, const f32* logits, int* ids, f32* w);
    // final logits of row t (computed by the caller from h)
    void final_logits(int t, const f32* logits, int vocab);
    // GDP state of block b after the pass against "b{b}.gdpS" / "b{b}.gdpH" when present
    void gdp_state(int block, gpu::GdpCore* core);

    bool pass() const { return first_fail_.empty() && mismatch_ == 0; }
    const std::string& first_fail() const { return first_fail_; }
    void report(FILE* f) const;
    int followed() const { return followed_; }
    int mismatches() const { return mismatch_; }
    double worst(const std::string& fam) const { auto it = fam_.find(fam); return it == fam_.end() ? -1.0 : it->second.array; }
    long compared() const { return compared_; }

  private:
    void cmp_row(const std::string& fam, int block, int t, const std::string& key, const f32* a, size_t n);
    const ModelRef& m_;
    GetF getf_;
    GetI geti_;
    CheckConfig cc_;
    FILE* out_;
    struct Fam { double array = 0, l2 = 0; int block = -1, t = -1; long n = 0; };
    std::map<std::string, Fam> fam_;
    std::string first_fail_;
    int followed_ = 0, order_only_ = 0, mismatch_ = 0, notes_ = 0;
    long compared_ = 0;
    std::map<std::pair<int, int>, std::vector<f32>> routed_;   // (block, t) -> routed row until "shared" arrives
};

} // namespace nc::prefill
