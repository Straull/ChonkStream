// diff.cpp - see diff.h. Myers' O(ND) comparison on lines, after the common start and end were cut off.
#include "diff.h"

#include <algorithm>
#include <unordered_map>

namespace nc::agent {

std::vector<std::string_view> split_lines(std::string_view s) {
    std::vector<std::string_view> v;
    while (!s.empty()) {
        const size_t e = s.find('\n'), n = e == std::string_view::npos ? s.size() : e + 1;
        v.push_back(s.substr(0, n));
        s.remove_prefix(n);
    }
    return v;
}

namespace {
struct Op { char mark; size_t a, b; };                       // line numbers in both texts at this point

// the shortest edit script of a[lo..a1) -> b[lo..b1); false: too many changes for this method
bool myers(const std::vector<int>& a, const std::vector<int>& b, size_t lo, size_t a1, size_t b1, std::vector<Op>& out) {
    const long long n = (long long)(a1 - lo), m = (long long)(b1 - lo), max_d = std::min<long long>(n + m, 4000), off = max_d + 1;
    std::vector<int> v((size_t)(2 * max_d + 3), 0);          // v[off + k]: the furthest x on diagonal k = x - y
    std::vector<std::vector<int>> before;                     // before[d][k + d]: v as step d found it
    size_t cells = 0;
    long long d = 0;
    for (bool found = false; !found; d++) {
        if (d > max_d || (cells += (size_t)(2 * d + 1)) > 24000000) return false;
        before.emplace_back(v.begin() + off - d, v.begin() + off + d + 1);
        for (long long k = -d; k <= d && !found; k += 2) {
            long long x = k == -d || (k != d && v[(size_t)(off + k - 1)] < v[(size_t)(off + k + 1)]) ? v[(size_t)(off + k + 1)] : v[(size_t)(off + k - 1)] + 1;
            while (x < n && x - k < m && a[lo + (size_t)x] == b[lo + (size_t)(x - k)]) x++;
            v[(size_t)(off + k)] = (int)x;
            found = x >= n && x - k >= m;
        }
    }
    std::vector<Op> r;
    long long x = n, y = m;
    for (long long s = d - 1; s >= 0; s--) {                  // back through the steps
        const long long k = x - y;
        const auto& p = before[(size_t)s];
        long long px = 0, py = 0;
        if (s > 0) {
            const long long pk = k == -s || (k != s && p[(size_t)(k - 1 + s)] < p[(size_t)(k + 1 + s)]) ? k + 1 : k - 1;
            px = p[(size_t)(pk + s)];
            py = px - pk;
        }
        while (x > px && y > py) { x--; y--; r.push_back({' ', lo + (size_t)x, lo + (size_t)y}); }
        if (s == 0) break;
        const bool plus = x == px;
        if (plus) y--;
        else x--;
        r.push_back({plus ? '+' : '-', lo + (size_t)x, lo + (size_t)y});
    }
    out.insert(out.end(), r.rbegin(), r.rend());
    return true;
}
} // namespace

Diff diff_lines(std::string_view a, std::string_view b, size_t context) {
    Diff d;
    const std::vector<std::string_view> la = split_lines(a), lb = split_lines(b);
    std::unordered_map<std::string_view, int> ids;
    auto number = [&](const std::vector<std::string_view>& l) {
        std::vector<int> v;
        v.reserve(l.size());
        for (auto s : l) v.push_back(ids.emplace(s, (int)ids.size()).first->second);
        return v;
    };
    const std::vector<int> ia = number(la), ib = number(lb);
    size_t lo = 0, a1 = la.size(), b1 = lb.size();
    while (lo < a1 && lo < b1 && ia[lo] == ib[lo]) lo++;
    while (a1 > lo && b1 > lo && ia[a1 - 1] == ib[b1 - 1]) { a1--; b1--; }
    if (lo == a1 && lo == b1) return d;
    std::vector<Op> ops;
    for (size_t i = lo > context ? lo - context : 0; i < lo; i++) ops.push_back({' ', i, i});
    if (!myers(ia, ib, lo, a1, b1, ops)) {
        d.whole = true;
        for (size_t i = lo; i < a1; i++) ops.push_back({'-', i, lo});
        for (size_t i = lo; i < b1; i++) ops.push_back({'+', a1, i});
    }
    for (size_t i = 0; i < context && a1 + i < la.size(); i++) ops.push_back({' ', a1 + i, b1 + i});
    // the removed lines of one change before the added ones
    for (size_t i = 0; i < ops.size();) {
        if (ops[i].mark == ' ') { i++; continue; }
        size_t e = i;
        while (e < ops.size() && ops[e].mark != ' ') e++;
        std::stable_partition(ops.begin() + (long long)i, ops.begin() + (long long)e, [](const Op& o) { return o.mark == '-'; });
        i = e;
    }
    for (size_t i = 0; i < ops.size();) {
        while (i < ops.size() && ops[i].mark == ' ') i++;
        if (i == ops.size()) break;
        size_t s = i;
        while (s > 0 && ops[s - 1].mark == ' ' && i - s < context) s--;
        size_t e = i, last = i;                              // last: one past the last changed line of this hunk
        while (e < ops.size() && (ops[e].mark != ' ' || e - last < 2 * context + 1)) { e++; if (ops[e - 1].mark != ' ') last = e; }
        e = std::min(ops.size(), last + context);
        Hunk h;
        // where the hunk begins in each text: from its first line that exists there
        h.old_start = ops[s].a;
        h.new_start = ops[s].b;
        for (size_t k = s; k < e; k++) {
            const Op& o = ops[k];
            h.lines.push_back({o.mark, o.mark == '+' ? lb[o.b] : la[o.a]});
            if (o.mark != '+') h.old_lines++;
            if (o.mark != '-') h.new_lines++;
            if (o.mark == '+') d.added++;
            if (o.mark == '-') d.removed++;
        }
        if (ops[s].mark != ' ') {                            // no context before: the partition may have moved the counters
            for (size_t k = s; k < e; k++) { h.old_start = std::min(h.old_start, ops[k].a); h.new_start = std::min(h.new_start, ops[k].b); }
        }
        d.hunks.push_back(std::move(h));
        i = e;
    }
    return d;
}

std::string apply_hunks(std::string_view a, const Diff& d, const std::vector<bool>& take) {
    const std::vector<std::string_view> la = split_lines(a);
    std::string o;
    size_t at = 0;
    for (size_t k = 0; k < d.hunks.size(); k++) {
        const Hunk& h = d.hunks[k];
        for (; at < h.old_start && at < la.size(); at++) o += la[at];
        const bool yes = k < take.size() && take[k];
        for (const DiffLine& l : h.lines) if (l.mark == ' ' || (l.mark == '+') == yes) o += l.text;
        at = h.old_start + h.old_lines;
    }
    for (; at < la.size(); at++) o += la[at];
    return o;
}

} // namespace nc::agent
