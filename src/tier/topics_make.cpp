// topics_make.cpp - see topics_make.h
#include "topics_make.h"
#include "../load/json.h"      // widen_path

namespace nc::topics {
int make_library(const ModelConfig& c, u64 ident, const std::vector<std::string>& rlogs, const std::string& out) {
    std::vector<int> moe;                                // engine block of every MoE ordinal
    for (int b = 0; b < c.n_blocks; b++) if (c.blocks[(size_t)b].moe_ord >= 0 && c.blocks[(size_t)b].moe_ord < c.n_moe) moe.push_back(b);
    if ((int)moe.size() != c.n_moe) die("nc topics: %zu MoE blocks, %d expected", moe.size(), c.n_moe);
    Library l;
    l.n_ord = c.n_moe;
    l.n_exp = c.n_experts;
    l.ident = ident;
    for (const std::string& path : rlogs) {
        if (path.empty()) continue;
        if (l.rows >= MAX_ROWS) die("nc topics: more than %d files", MAX_ROWS);
        FILE* f = _wfopen(widen_path(path).c_str(), L"rb");
        if (!f) die("nc topics: cannot read %s", path.c_str());
        std::vector<i32> rec((size_t)c.top_k + 1);
        std::vector<u32> counts(l.n(), 0);
        u64 n = 0;
        size_t got;
        while ((got = fread(rec.data(), 4, rec.size(), f)) == rec.size()) {
            const int o = (int)(n % (u64)c.n_moe);
            if (rec[0] != moe[(size_t)o]) die("nc topics: %s: record %llu names block %d, %d expected", path.c_str(), (unsigned long long)n, rec[0], moe[(size_t)o]);
            for (int i = 1; i <= c.top_k; i++) {
                const int e = rec[(size_t)i];
                if (e < 0 || e >= c.n_experts) die("nc topics: %s: record %llu: expert id %d", path.c_str(), (unsigned long long)n, e);
                if (n >= (u64)c.n_moe) counts[(size_t)o * (size_t)c.n_experts + (size_t)e]++;
            }
            n++;
        }
        fclose(f);
        if (got || n % (u64)c.n_moe || n < 2 * (u64)c.n_moe) die("nc topics: %s: %llu complete records, not whole tokens of %d MoE blocks (at least 2)", path.c_str(), (unsigned long long)n, c.n_moe);
        add_row(l, counts.data(), n / (u64)c.n_moe - 1);
        printf("topics: row %d: %llu tokens\n", l.rows, (unsigned long long)(n / (u64)c.n_moe - 1));
    }
    std::string why;
    if (!save(out, l, &why)) die("nc topics: %s", why.c_str());
    printf("topics: %d rows written to %s\n", l.rows, out.c_str());
    return 0;
}
} // namespace nc::topics
