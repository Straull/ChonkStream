// cpuexp.cpp — see cpuexp.h.
//
// Dispatches the vectorized record converters and the expert thread pool between AVX-512 and AVX2
// at run time via CPUID + XCR0 (src/common/cpudispatch.h).
#include "cpuexp.h"

#include "cpuexp_avx512.h"
#include "cpuexp_avx2.h"
#include "expert_kernel.h"
#include "canon.h"
#include "../common/cpudispatch.h"

namespace nc {

namespace {

// ------------------------------------------------------------------------------------------------ generic path
const f32 CODE[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// s * 2^(byte - 127), exact, as two factors: finite for every byte unless the product itself overflows
inline f32 scale_mul(f32 s, u8 byte) {
    const int e = (int)byte - 127;
    const int e1 = e / 2, e2 = e - e1;
    return s * bits_f32((u32)(e1 + 127) << 23) * bits_f32((u32)(e2 + 127) << 23);
}

// y[rows] = W x for one MXFP4 matrix (codes [rows][cols/2], scales [rows][cols/32])
void mxfp4_mv(const u8* codes, const u8* scales, int rows, int cols, const f32* x, f32* y) {
    const int nb = cols / 32;
    for (int r = 0; r < rows; r++) {
        const u8* rc = codes + (size_t)r * (cols / 2);
        const u8* rs = scales + (size_t)r * nb;
        f32 acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const u8* c = rc + 16 * b;
            const f32* xb = x + 32 * b;
            f32 s0 = 0.0f, s1 = 0.0f;
            for (int i = 0; i < 16; i++) {
                s0 += CODE[c[i] & 15] * xb[2 * i];
                s1 += CODE[c[i] >> 4] * xb[2 * i + 1];
            }
            acc += scale_mul(s0 + s1, rs[b]);
        }
        y[r] = acc;
    }
}

} // namespace

struct CpuExperts::Impl {
    ek::Pool* pool = nullptr;
    bool use_avx512 = false;
    bool vec_quant = true, tail = false;            // set_pool_tuning
    std::vector<f32> h, y;
    std::vector<u8> ones;          // evaluate_each_alt without a per-record mask
};

CpuExperts::CpuExperts(const ModelConfig& cfg, int threads, bool leave_first_core) : impl_(new Impl) {
    latent_ = cfg.latent;
    hidden_ = cfg.exp_hidden;
    clamp_ = cfg.act_clamp;
    if (latent_ < 32 || latent_ % 32 || hidden_ < 32 || hidden_ % 32)
        die("CpuExperts: latent = %d and hidden = %d must be positive multiples of 32", latent_, hidden_);
    if (!(clamp_ > 0.0f)) die("CpuExperts: act_clamp = %g must be > 0", (double)clamp_);
    rec_bytes_ = (size_t)hidden_ * (latent_ / 2) + (size_t)hidden_ * (latent_ / 32) + (size_t)latent_ * (hidden_ / 2) +
                 (size_t)latent_ * (hidden_ / 32);
    // Both AVX-512 and AVX2 (x86-64-v3) support the fast path for Nano dimensions.
    fast_ = latent_ == ek::NI && latent_ == ek::NO && hidden_ == ek::NH && clamp_ == 16.0f;
    leave_first_core_ = leave_first_core;
    if (fast_) {
        NC_ASSERT(rec_bytes_ == ek::RECORD_BYTES);
        impl_->use_avx512 = cpu_use_avx512();
        ek::Pool::Options po;
        po.threads = threads > 0 ? threads : 0;
        po.leave_first_core = leave_first_core;
        po.kernel = impl_->use_avx512 ? ek::Kernel::AVX512 : ek::Kernel::AVX2;
        impl_->pool = new ek::Pool(po);
    } else {
        impl_->h.resize((size_t)hidden_);
        impl_->y.resize((size_t)latent_);
    }
}

CpuExperts::~CpuExperts() {
    delete impl_->pool;
    delete impl_;
}

bool CpuExperts::avx512() const { return fast_ && impl_->use_avx512; }
const char* CpuExperts::kernel_name() const { return fast_ ? impl_->pool->kernel_name() : "generic"; }

void CpuExperts::reset_pool(int threads, bool leave_first_core) {
    if (!fast_) return;
    delete impl_->pool;          // joins the helpers and gives the calling thread its earlier affinity back
    impl_->pool = nullptr;
    ek::Pool::Options po;
    po.threads = threads > 0 ? threads : 0;
    po.leave_first_core = leave_first_core;
    po.kernel = impl_->use_avx512 ? ek::Kernel::AVX512 : ek::Kernel::AVX2;   // the kernel chosen by the constructor
    impl_->pool = new ek::Pool(po);
    leave_first_core_ = leave_first_core;
    set_pool_tuning(impl_->vec_quant, impl_->tail);
}

void CpuExperts::set_pool_tuning(bool vec_quant, bool tail) {
    impl_->vec_quant = vec_quant;
    impl_->tail = tail;
    if (impl_->pool) { impl_->pool->tuning.vec_quant = vec_quant; impl_->pool->tuning.tail = tail; }
}

int CpuExperts::threads() const { return fast_ ? impl_->pool->threads() : 1; }
std::string CpuExperts::placement() const { return fast_ ? std::string(impl_->pool->placement()) : std::string(); }

size_t CpuExperts::to_record(const u8* canonical, u8* record, bool streaming) const {
    if (fast_) {
        const bool nt = streaming && ((uintptr_t)record & 63) == 0;
        return impl_->use_avx512 ? convert_fast_avx512(canonical, record, nt) : convert_fast_avx2(canonical, record, nt);
    }
    memcpy(record, canonical, rec_bytes_);
    size_t bad = 0;
    const size_t s1 = (size_t)hidden_ * (latent_ / 2), n1 = (size_t)hidden_ * (latent_ / 32);
    const size_t s2 = s1 + n1 + (size_t)latent_ * (hidden_ / 2), n2 = (size_t)latent_ * (hidden_ / 32);
    for (size_t i = 0; i < n1; i++) bad += canonical[s1 + i] == 255;
    for (size_t i = 0; i < n2; i++) bad += canonical[s2 + i] == 255;
    return bad;
}

void CpuExperts::from_record(const u8* record, u8* canonical) const {
    if (fast_) {
        if (impl_->use_avx512) unconvert_fast_avx512(record, canonical);
        else unconvert_fast_avx2(record, canonical);
    } else {
        memcpy(canonical, record, rec_bytes_);
    }
}

void CpuExperts::evaluate_canonical(const f32* r, const u8* const* canonical, const f32* weights, int n, f32* z) const {
    std::vector<f32> h((size_t)hidden_), y((size_t)latent_);
    for (int o = 0; o < latent_; o++) z[o] = 0.0f;
    const size_t w1s = (size_t)hidden_ * (latent_ / 2), w2c = w1s + (size_t)hidden_ * (latent_ / 32);
    const size_t w2s = w2c + (size_t)latent_ * (hidden_ / 2);
    for (int k = 0; k < n; k++) {
        const u8* c = canonical[k];
        mxfp4_mv(c, c + w1s, hidden_, latent_, r, h.data());
        for (int j = 0; j < hidden_; j++) h[(size_t)j] = clamped_relu2(h[(size_t)j], clamp_);
        mxfp4_mv(c + w2c, c + w2s, latent_, hidden_, h.data(), y.data());
        const f32 w = weights[k];
        for (int o = 0; o < latent_; o++) z[o] += w * y[(size_t)o];
    }
}

void CpuExperts::evaluate_each_canonical(const f32* r, const u8* const* canonical, int n, f32* const* y) const {
    std::vector<f32> h((size_t)hidden_);
    for (int k = 0; k < n; k++) canon::eval_canonical(canonical[k], latent_, hidden_, clamp_, r, y[k], h.data());
}

void CpuExperts::evaluate_each(const f32* r, const u8* const* records, int n, f32* const* y) {
    if (n < 0) die("CpuExperts::evaluate_each: n = %d", n);
    if (fast_) {
        ek::Stats st{};
        impl_->pool->evaluate_each(r, records, n, y, &st);
        last_active_ = st.active_columns;
        return;
    }
    u64 active = 0;
    for (int k = 0; k < n; k++) {
        canon::eval_canonical(records[k], latent_, hidden_, clamp_, r, y[k], impl_->h.data());
        for (int j = 0; j < hidden_; j++) active += impl_->h[(size_t)j] != 0.0f;
    }
    last_active_ = active;
}


void CpuExperts::evaluate_each_alt(const f32* r, const u8* const* records, const u8* alt, const ek::AltKernel* ak, int n, f32* const* y) {
    if (n < 0) die("CpuExperts::evaluate_each_alt: n = %d", n);
    if (!fast_ || !ak || !impl_->use_avx512)
        die("CpuExperts::evaluate_each_alt: the second record layout needs the fast kernel with AVX-512 (Nano dimensions) and its kernel");
    if (!alt) {                                      // every record is of the second layout
        if (impl_->ones.size() < (size_t)n) impl_->ones.assign((size_t)n, 1);
        alt = impl_->ones.data();
    }
    ek::Stats st{};
    impl_->pool->evaluate_each(r, records, alt, ak, n, y, &st);
    last_active_ = st.active_columns;
}
void CpuExperts::evaluate_each_start(const f32* r, const u8* const* records, const u8* alt, const ek::AltKernel* ak, int n, f32* const* y) {
    if (n < 1) die("CpuExperts::evaluate_each_start: n = %d (at least 1)", n);
    if (started_) die("CpuExperts::evaluate_each_start: the previous start was not joined");
    if (fast_) {
        if (ak && !impl_->use_avx512) die("CpuExperts::evaluate_each_start: the second record layout needs the AVX-512 kernel");
        if (ak && !alt) {                                // every record is of the second layout
            if (impl_->ones.size() < (size_t)n) impl_->ones.assign((size_t)n, 1);
            alt = impl_->ones.data();
        }
        impl_->pool->evaluate_each_start(r, records, alt, ak, n, y);
    } else {
        if (ak) die("CpuExperts::evaluate_each_start: the second record layout needs the fast kernel (Nano dimensions, AVX-512)");
        st_r_ = r; st_rec_ = records; st_n_ = n; st_y_ = y;     // the generic path evaluates everything in the join
    }
    started_ = true;
}
void CpuExperts::evaluate_pair_start(const f32* r0, const f32* r1, const u8* const* records, const ek::AltKernel* ak, int n, f32* const* y) {
    if (n < 1) die("CpuExperts::evaluate_pair_start: n = %d (at least 1)", n);
    if (started_) die("CpuExperts::evaluate_pair_start: the previous start was not joined");
    if (fast_) {
        if (ak && !impl_->use_avx512) die("CpuExperts::evaluate_pair_start: the second record layout needs the AVX-512 kernel");
        if (ak && impl_->ones.size() < (size_t)n) impl_->ones.assign((size_t)n, 1);
        impl_->pool->evaluate_pair_start(r0, r1, records, ak ? impl_->ones.data() : nullptr, ak, n, y);
    } else {
        if (ak) die("CpuExperts::evaluate_pair_start: the second record layout needs the fast kernel (Nano dimensions, AVX-512)");
        st_r_ = r0; st_r1_ = r1; st_rec_ = records; st_n_ = n; st_y_ = y;
    }
    started_ = true;
}
void CpuExperts::warm(const ek::WarmRange* r, int n) { if (fast_) impl_->pool->warm(r, n); }
void CpuExperts::warm_stop() { if (fast_) impl_->pool->warm_stop(); }
void CpuExperts::warm_quiesce() { if (fast_) impl_->pool->warm_quiesce(); }
void CpuExperts::warm_resume() { if (fast_) impl_->pool->warm_resume(); }
void CpuExperts::evaluate_each_join() {
    if (!started_) die("CpuExperts::evaluate_each_join without evaluate_each_start");
    started_ = false;
    if (fast_) {
        ek::Stats st{};
        impl_->pool->evaluate_each_join(&st);
        last_active_ = st.active_columns;
        return;
    }
    if (st_r1_) {                                        // evaluate_pair_start
        for (int k = 0; k < 2 * st_n_; k++)
            if (st_y_[k]) canon::eval_canonical(st_rec_[k / 2], latent_, hidden_, clamp_, k & 1 ? st_r1_ : st_r_, st_y_[k], impl_->h.data());
        st_r1_ = nullptr;
        return;
    }
    evaluate_each(st_r_, st_rec_, st_n_, st_y_);
}
void CpuExperts::evaluate(const f32* r, const u8* const* records, const f32* weights, int n, f32* z) {
    if (n < 0) die("CpuExperts::evaluate: n = %d", n);
    if (fast_) {
        ek::Stats st{};
        impl_->pool->evaluate(r, records, weights, n, z, &st);
        last_active_ = st.active_columns;
        return;
    }
    for (int o = 0; o < latent_; o++) z[o] = 0.0f;
    const size_t w1s = (size_t)hidden_ * (latent_ / 2), w2c = w1s + (size_t)hidden_ * (latent_ / 32);
    const size_t w2s = w2c + (size_t)latent_ * (hidden_ / 2);
    f32* h = impl_->h.data();
    f32* y = impl_->y.data();
    u64 active = 0;
    for (int k = 0; k < n; k++) {
        const u8* c = records[k];
        mxfp4_mv(c, c + w1s, hidden_, latent_, r, h);
        for (int j = 0; j < hidden_; j++) {
            h[j] = clamped_relu2(h[j], clamp_);
            active += h[j] != 0.0f;
        }
        mxfp4_mv(c + w2c, c + w2s, latent_, hidden_, h, y);
        const f32 w = weights[k];
        for (int o = 0; o < latent_; o++) z[o] += w * y[o];
    }
    last_active_ = active;
}

} // namespace nc
