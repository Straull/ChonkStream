// topics.cpp - see topics.h
#define NOMINMAX
#include <windows.h>

#include "topics.h"

#include <algorithm>
#include <numeric>

namespace nc::topics {
namespace {
struct Header {
    char magic[8];
    u32 version, n_ord, n_exp, rows;
    u64 ident, hash, zero;
};
static_assert(sizeof(Header) == 48, "library file header");

std::wstring widen(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}
u64 mix(u64 h, const u8* p, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { u64 v; memcpy(&v, p + i, 8); h = (h ^ v) * 0x100000001B3ull; h ^= h >> 29; }
    for (; i < n; i++) h = (h ^ p[i]) * 0x100000001B3ull;
    return h ^ (h >> 32);
}
u64 file_hash(Header h, const std::vector<u8>& q) {
    h.hash = 0;
    return mix(mix(0xCBF29CE484222325ull, (const u8*)&h, sizeof h), q.data(), q.size());
}
struct Handle {
    HANDLE h;
    ~Handle() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
};
} // namespace

void add_row(Library& l, const u32* counts, u64 tokens) {
    const size_t n = l.n(), at = l.q.size();
    l.q.resize(at + n);
    for (size_t g = 0; g < n; g++) {
        const double f = tokens ? std::min(1.0, (double)counts[g] / (double)tokens) : 0.0;
        l.q[at + g] = (u8)std::lround(255.0 * std::sqrt(f));
    }
    l.rows++;
}

bool save(const std::string& path, const Library& l, std::string* why) {
    if (l.rows < 1 || l.rows > MAX_ROWS || l.q.size() != (size_t)l.rows * l.n() || !l.n()) { *why = "nothing to write, or too many rows"; return false; }
    Header hd;
    memcpy(hd.magic, "NCTOPIC1", 8);
    hd.version = 1;
    hd.n_ord = (u32)l.n_ord; hd.n_exp = (u32)l.n_exp; hd.rows = (u32)l.rows;
    hd.ident = l.ident;
    hd.hash = hd.zero = 0;
    hd.hash = file_hash(hd, l.q);
    const std::string tmp = path + ".tmp";
    {
        Handle f{CreateFileW(widen(tmp).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr)};
        DWORD put = 0;
        if (f.h == INVALID_HANDLE_VALUE || !WriteFile(f.h, &hd, sizeof hd, &put, nullptr) || put != sizeof hd ||
            !WriteFile(f.h, l.q.data(), (DWORD)l.q.size(), &put, nullptr) || put != l.q.size() || !FlushFileBuffers(f.h)) {
            *why = strf("cannot write %s (error %lu)", tmp.c_str(), GetLastError());
            return false;
        }
    }
    if (!MoveFileExW(widen(tmp).c_str(), widen(path).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        *why = strf("cannot rename %s (error %lu)", tmp.c_str(), GetLastError());
        return false;
    }
    return true;
}

LibraryPtr load(const std::string& path, int n_ord, int n_exp, u64 ident, std::string* why) {
    Handle f{CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr)};
    if (f.h == INVALID_HANDLE_VALUE) { *why = strf("cannot open it (error %lu)", GetLastError()); return nullptr; }
    Header hd;
    DWORD got = 0;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f.h, &sz) || !ReadFile(f.h, &hd, sizeof hd, &got, nullptr) || got != sizeof hd) { *why = "too short"; return nullptr; }
    if (memcmp(hd.magic, "NCTOPIC1", 8) != 0 || hd.version != 1 || hd.zero != 0) { *why = "not a library of a known version (1)"; return nullptr; }
    if (n_ord < 1 || n_exp < 1 || hd.n_ord != (u32)n_ord || hd.n_exp != (u32)n_exp) { *why = "made for a different number of experts"; return nullptr; }
    if (hd.rows < 1 || hd.rows > (u32)MAX_ROWS) { *why = strf("%u rows (1 to %d)", hd.rows, MAX_ROWS); return nullptr; }
    const u64 bytes = (u64)hd.rows * (u64)n_ord * (u64)n_exp;
    if (bytes > 0x40000000ull || (u64)sz.QuadPart != sizeof hd + bytes) { *why = "unexpected file size"; return nullptr; }
    if (hd.ident != ident) { *why = "made for a different checkpoint"; return nullptr; }
    auto l = std::make_shared<Library>();
    l->n_ord = n_ord; l->n_exp = n_exp; l->rows = (int)hd.rows;
    l->ident = hd.ident;
    l->q.resize((size_t)bytes);
    if (!ReadFile(f.h, l->q.data(), (DWORD)bytes, &got, nullptr) || got != (DWORD)bytes) { *why = "cannot read the rows"; return nullptr; }
    if (file_hash(hd, l->q) != hd.hash) { *why = "damaged (its hash does not match)"; return nullptr; }
    return l;
}

// ------------------------------------------------------------------------------------------------ model
static f32 rate(int b) { const f32 x = (f32)b * (1.0f / 255.0f); return x * x; }

Model::Model(LibraryPtr l) : l_(std::move(l)), lp_((size_t)l_->rows * 256) {
    const size_t n = l_->n();
    for (int b = 0; b < 256; b++) seen_[b] = 1.0f - std::exp(-500.0f * rate(b));
    for (int r = 0; r < l_->rows; r++) {
        const u8* q = l_->q.data() + (size_t)r * n;
        double mean = 0;
        for (size_t g = 0; g < n; g++) mean += rate(q[g]);
        mean /= (double)n;
        for (int b = 0; b < 256; b++) lp_[(size_t)r * 256 + (size_t)b] = (f32)std::log(0.9 * rate(b) + 0.1 * mean + 1e-4);
    }
}

std::vector<double> Model::weights(const std::vector<u32>& counts) const {
    const size_t n = l_->n();
    if (counts.size() != n) die("topics: %zu counts for %zu experts", counts.size(), n);
    std::vector<std::pair<u32, u32>> used;               // (expert, uses)
    double sum = 0;
    for (size_t g = 0; g < n; g++) if (counts[g]) { used.push_back({(u32)g, counts[g]}); sum += counts[g]; }
    std::vector<double> w((size_t)l_->rows, 0.0);
    for (int r = 0; r < l_->rows && sum > 0; r++) {
        const u8* q = l_->q.data() + (size_t)r * n;
        const f32* t = lp_.data() + (size_t)r * 256;
        double s = 0;
        for (const auto& u : used) s += (double)u.second * t[q[u.first]];
        w[(size_t)r] = s / sum;
    }
    const double top = *std::max_element(w.begin(), w.end());
    double z = 0;
    for (double& x : w) z += x = std::exp((x - top) / 0.2);
    for (double& x : w) x /= z;
    return w;
}

std::vector<f32> Model::predict(const std::vector<double>& w) const {
    const size_t n = l_->n();
    if (w.size() != (size_t)l_->rows) die("topics: %zu weights for %d rows", w.size(), l_->rows);
    std::vector<f32> p(n, 0.0f);
    for (int r = 0; r < l_->rows; r++) {
        const f32 x = (f32)w[(size_t)r];
        if (!(x > 1e-6f)) continue;
        const u8* q = l_->q.data() + (size_t)r * n;
        f32 t[256];
        for (int b = 0; b < 256; b++) t[b] = x * seen_[b];
        for (size_t g = 0; g < n; g++) p[g] += t[q[g]];
    }
    return p;
}

std::vector<f32> prior_of(const std::vector<f32>& score) {
    const size_t n = score.size();
    std::vector<int> o(n);
    std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return score[(size_t)a] > score[(size_t)b]; });
    std::vector<f32> p(n);
    for (size_t i = 0; i < n; i++) p[(size_t)o[i]] = (f32)(0.5 * (1.0 - (double)i / (double)n));
    return p;
}

// ------------------------------------------------------------------------------------------------ worker
Worker::Worker(LibraryPtr l) : m_(std::move(l)), th_([this] { run(); }) {}
Worker::~Worker() {
    { std::lock_guard<std::mutex> g(mu_); quit_ = true; }
    cv_.notify_one();
    th_.join();
}
void Worker::post(std::vector<u32> counts, std::vector<f32> history) {
    if (counts.size() != m_.lib().n() || history.size() != counts.size()) die("topics: counts of %zu experts, %zu expected", counts.size(), m_.lib().n());
    { std::lock_guard<std::mutex> g(mu_); counts_.swap(counts); history_.swap(history); job_ = true; ready_ = false; gen_++; }
    cv_.notify_one();
}
bool Worker::take(std::vector<f32>& prior) {
    std::unique_lock<std::mutex> g(mu_, std::try_to_lock);
    if (!g.owns_lock() || !ready_) return false;
    prior.swap(out_);
    ready_ = false;
    return true;
}
void Worker::cancel() { std::lock_guard<std::mutex> g(mu_); job_ = ready_ = false; gen_++; }
void Worker::run() {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);       // the engine's threads come first
    std::vector<u32> c;
    std::vector<f32> history;
    std::unique_lock<std::mutex> g(mu_);
    for (;;) {
        cv_.wait(g, [&] { return quit_ || job_; });
        if (quit_) return;
        job_ = false;
        const u64 id = gen_;
        c.swap(counts_);
        history.swap(history_);
        g.unlock();
        std::vector<f32> p = m_.predict(m_.weights(c));
        for (size_t i = 0; i < p.size(); i++) p[i] = history[i] + LIBRARY_WEIGHT * p[i];
        p = prior_of(p);
        g.lock();
        if (id == gen_) { out_.swap(p); ready_ = true; }
    }
}

} // namespace nc::topics
