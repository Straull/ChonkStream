// routepred.h - which experts the next MoE block will use, guessed on the host from what the router of this block (and of the
// two before it) sent anyway: a linear map, no work on the card. Only a hint for what idle threads read ahead (ek::Pool::warm).
// The map file ("WMP1", rank, then the arrays below in the order of load()) belongs to one shape of model, the constants of
// RoutePred; it holds weights fitted to routings, no text.
// A step of two tokens guesses for both (row 1 is the token on trial). What row 1 routed counts for later guesses only once
// keep() says that its token stays.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "../common/base.h"
#include "../load/json.h"      // widen_path

namespace nc {
struct RoutePred {
    static constexpr int O = 28, E = 512, K = 10, NV = 48, H = 3072;
    struct Ord { f32 c[E]; f32 sc[3]; signed char w[3][E][E]; };
    int rank = 0;
    std::vector<f32> c0, U, P;
    std::vector<Ord> t;
    std::vector<f32> ew = std::vector<f32>((size_t)O * E, 0.f), prev = std::vector<f32>((size_t)O * E, 0.f);
    u16 ids[2][O][K] = {};                                          // [row]: the experts of the step
    std::unordered_map<int, std::array<u16, K>> seen;               // the experts of ordinal 0 when a token was last met
    int token[2] = {-1, -1};
    alignas(64) f32 s[2][E];
    // false with *why: missing, damaged or of another size; the object is then not to be used
    bool load(const std::string& path, std::string* why) {
        std::unique_ptr<FILE, int (*)(FILE*)> file(_wfopen(widen_path(path).c_str(), L"rb"), fclose);
        FILE* const f = file.get();
        if (!f) { *why = "the file cannot be opened"; return false; }
        char m[4];
        if (fread(m, 1, 4, f) != 4 || memcmp(m, "WMP1", 4) || fread(&rank, 4, 1, f) != 1 || rank < 8 || rank > E || rank % 8) { *why = "it is not such a map"; return false; }
        const size_t head = 8 + 4 * ((size_t)E + (size_t)(H + E) * (size_t)rank), size = head + sizeof(Ord) * (size_t)(O - 1);
        if (_fseeki64(f, 0, SEEK_END) || _ftelli64(f) != (i64)size || _fseeki64(f, 8, SEEK_SET)) { *why = strf("its size is not %zu bytes", size); return false; }
        c0.resize(E); U.resize((size_t)H * (size_t)rank); P.resize((size_t)rank * E); t.resize(O - 1);
        auto finite = [](const f32* v, size_t n) { for (size_t i = 0; i < n; i++) if (!std::isfinite(v[i])) return false; return true; };
        bool ok = fread(c0.data(), 4, E, f) == E && fread(U.data(), 4, U.size(), f) == U.size() && fread(P.data(), 4, P.size(), f) == P.size() &&
                  fread(t.data(), sizeof(Ord), O - 1, f) == O - 1;
        if (!ok) { *why = "read error"; return false; }
        ok = finite(c0.data(), E) && finite(U.data(), U.size()) && finite(P.data(), P.size());
        for (const Ord& o : t) ok = ok && finite(o.c, E) && finite(o.sc, 3);
        if (!ok) *why = "damaged (values that are not numbers)";
        return ok;
    }
    static void add_row(f32* s, const signed char* r, f32 w) {
        const __m256 k = _mm256_set1_ps(w);
        for (int e = 0; e < E; e += 8)
            _mm256_store_ps(s + e, _mm256_fmadd_ps(k, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(r + e)))), _mm256_load_ps(s + e)));
    }
    void history(f32* s, int o) const {
        const __m256 a = _mm256_set1_ps(.15f), b = _mm256_set1_ps(.6f);
        for (int e = 0; e < E; e += 8)
            _mm256_store_ps(s + e, _mm256_fmadd_ps(a, _mm256_loadu_ps(&prev[(size_t)o * E + e]), _mm256_fmadd_ps(b, _mm256_loadu_ps(&ew[(size_t)o * E + e]), _mm256_load_ps(s + e))));
    }
    void note(int o, const int* id, int row = 0) {                  // the routing of ordinal o is known
        for (int i = 0; i < K; i++) ids[row][o][i] = (u16)id[i];
        if (row == 0) count(o, 0);
    }
    void keep() { for (int o = 0; o < O; o++) count(o, 1); }        // the token of row 1 stays
    void count(int o, int row) {
        const u16* id = ids[row][o];
        f32 *w = &ew[(size_t)o * E], *p = &prev[(size_t)o * E];
        const __m256 k = _mm256_set1_ps(.98f);
        for (int e = 0; e < E; e += 8) { _mm256_storeu_ps(w + e, _mm256_mul_ps(k, _mm256_loadu_ps(w + e))); _mm256_storeu_ps(p + e, _mm256_setzero_ps()); }
        for (int i = 0; i < K; i++) { w[id[i]] += .02f; p[id[i]] = 1.f; }
        if (o == 0 && token[row] >= 0) memcpy(seen[token[row]].data(), id, sizeof ids[row][o]);
    }
    const f32* next(int o, const f32* logits, int row = 0) {        // scores of ordinal o + 1; logits: the router output of ordinal o
        const Ord& q = t[(size_t)o];
        f32* const s = this->s[row];
        memcpy(s, q.c, sizeof q.c);
        f32 top[NV + 1];                                            // the NV + 1 largest, as a small heap
        for (int i = 0; i <= NV; i++) top[i] = logits[i];
        auto gt = [](f32 a, f32 b) { return a > b; };
        std::make_heap(top, top + NV + 1, gt);
        for (int e = NV + 1; e < E; e += 8) {
            if (e + 8 <= E && !_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(logits + e), _mm256_set1_ps(top[0]), _CMP_GT_OQ))) continue;
            for (int i = e; i < std::min(E, e + 8); i++)
                if (logits[i] > top[0]) { std::pop_heap(top, top + NV + 1, gt); top[NV] = logits[i]; std::push_heap(top, top + NV + 1, gt); }
        }
        const f32 th = top[0];
        for (int e = 0; e < E; e += 8)
            for (unsigned m = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(logits + e), _mm256_set1_ps(th), _CMP_GT_OQ)); m; m &= m - 1) {
                const int i = e + (int)_tzcnt_u32(m);
                add_row(s, q.w[0][i], q.sc[0] * (logits[i] - th));
            }
        for (int d = 1; d <= 2 && o - d >= 0; d++)
            for (int i = 0; i < K; i++) add_row(s, q.w[d][ids[row][o - d][i]], q.sc[d]);
        history(s, o + 1);
        return s;
    }
    const f32* first(int tok, const f32* emb, int row = 0) {        // scores of ordinal 0 of the step of token tok
        token[row] = tok;
        f32* const s = this->s[row];
        memcpy(s, c0.data(), (size_t)E * sizeof(f32));
        alignas(32) f32 z[E] = {};
        for (int h = 0; h < H; h += 4) {
            const __m256 a = _mm256_set1_ps(emb[h]), b = _mm256_set1_ps(emb[h + 1]), c = _mm256_set1_ps(emb[h + 2]), d = _mm256_set1_ps(emb[h + 3]);
            const f32* u = &U[(size_t)h * (size_t)rank];
            for (int r = 0; r < rank; r += 8) {
                __m256 v = _mm256_fmadd_ps(a, _mm256_loadu_ps(u + r), _mm256_load_ps(z + r));
                v = _mm256_fmadd_ps(b, _mm256_loadu_ps(u + rank + r), v);
                v = _mm256_fmadd_ps(c, _mm256_loadu_ps(u + 2 * rank + r), v);
                _mm256_store_ps(z + r, _mm256_fmadd_ps(d, _mm256_loadu_ps(u + 3 * rank + r), v));
            }
        }
        for (int r = 0; r < rank; r++) {
            const __m256 k = _mm256_set1_ps(z[r]);
            const f32* p = &P[(size_t)r * E];
            for (int e = 0; e < E; e += 8) _mm256_store_ps(s + e, _mm256_fmadd_ps(k, _mm256_loadu_ps(p + e), _mm256_load_ps(s + e)));
        }
        history(s, 0);
        auto it = seen.find(tok);
        if (it != seen.end()) for (u16 e : it->second) s[e] += .3f;
        return s;
    }
    const f32* either() {                                           // after next() or first() of both rows: the better score of each expert
        for (int e = 0; e < E; e += 8) _mm256_store_ps(s[0] + e, _mm256_max_ps(_mm256_load_ps(s[0] + e), _mm256_load_ps(s[1] + e)));
        return s[0];
    }
};
} // namespace nc
