// cpuexp.cpp — see cpuexp.h.
//
// Vectorised converters (fast path). Both directions are pure byte/nibble permutations built from two primitives:
//   * a 16x16 dword transpose (W1: 16 rows x 64 canonical bytes -> the 16 code lines of one "quad"), followed by a
//     per-dword nibble permutation done with two vpmultishiftqb;
//   * a 64x64 byte transpose (W2: the checkpoint stores W2 row-major, the kernel wants it column-major; one call
//     turns 64 row segments of 64 bytes into 64 whole cache lines of the record). The even/odd-column nibbles of the
//     row pairs (32m+n, 32m+16+n) are merged before the transpose, so every destination line is written exactly once.
// The W2 source is visited in blocks of 128 rows (262 KB) that are first pulled into L2 with a sequential read: the
// transposes read it with a stride of 2048 bytes, which no hardware prefetcher follows.
#include "cpuexp.h"

#include "expert_kernel.h"
#include "canon.h"

namespace nc {

namespace {

using namespace ek;
#define NC_INL inline __attribute__((always_inline))

NC_INL __m512i sel(__m512i mask, __m512i a, __m512i b) { return _mm512_ternarylogic_epi64(mask, a, b, 0xCA); }   // mask ? a : b
NC_INL __m512i ld(const u8* p) { return _mm512_loadu_si512((const void*)p); }
NC_INL void put(u8* p, __m512i v, bool nt) {
    if (nt) _mm512_stream_si512((__m512i*)p, v);
    else _mm512_storeu_si512((void*)p, v);
}

// o_l = [x0.lane l, x1.lane l, x2.lane l, x3.lane l]   (128-bit lanes)
NC_INL void lanes4x4(__m512i x0, __m512i x1, __m512i x2, __m512i x3, __m512i& o0, __m512i& o1, __m512i& o2, __m512i& o3) {
    const __m512i a = _mm512_shuffle_i32x4(x0, x1, 0x44), b = _mm512_shuffle_i32x4(x0, x1, 0xEE);
    const __m512i c = _mm512_shuffle_i32x4(x2, x3, 0x44), d = _mm512_shuffle_i32x4(x2, x3, 0xEE);
    o0 = _mm512_shuffle_i32x4(a, c, 0x88);
    o1 = _mm512_shuffle_i32x4(a, c, 0xDD);
    o2 = _mm512_shuffle_i32x4(b, d, 0x88);
    o3 = _mm512_shuffle_i32x4(b, d, 0xDD);
}

// o[j].dword[L] = r[L].dword[j]   (16 x 16 dwords; its own inverse)
NC_INL void tr16_dwords(const __m512i* r, __m512i* o) {
    __m512i a[16], b[16];
    for (int p = 0; p < 8; p++) {
        a[2 * p] = _mm512_unpacklo_epi32(r[2 * p], r[2 * p + 1]);
        a[2 * p + 1] = _mm512_unpackhi_epi32(r[2 * p], r[2 * p + 1]);
    }
    for (int qd = 0; qd < 4; qd++)
        for (int h = 0; h < 2; h++) {
            b[4 * qd + 2 * h] = _mm512_unpacklo_epi64(a[4 * qd + h], a[4 * qd + 2 + h]);
            b[4 * qd + 2 * h + 1] = _mm512_unpackhi_epi64(a[4 * qd + h], a[4 * qd + 2 + h]);
        }
    for (int c4 = 0; c4 < 4; c4++) lanes4x4(b[c4], b[4 + c4], b[8 + c4], b[12 + c4], o[c4], o[4 + c4], o[8 + c4], o[12 + c4]);
}

// 16 rows of 64 bytes -> o[k], lane l = column 16l + k (its 16 bytes = rows 0..15)
NC_INL void tr16_bytes(const __m512i* r, __m512i* o) {
    __m512i a[16], b[16];
    for (int p = 0; p < 8; p++) {
        a[2 * p] = _mm512_unpacklo_epi8(r[2 * p], r[2 * p + 1]);
        a[2 * p + 1] = _mm512_unpackhi_epi8(r[2 * p], r[2 * p + 1]);
    }
    for (int qd = 0; qd < 4; qd++)
        for (int h = 0; h < 2; h++) {
            b[4 * qd + 2 * h] = _mm512_unpacklo_epi16(a[4 * qd + h], a[4 * qd + 2 + h]);
            b[4 * qd + 2 * h + 1] = _mm512_unpackhi_epi16(a[4 * qd + h], a[4 * qd + 2 + h]);
        }
    for (int o8 = 0; o8 < 2; o8++)
        for (int cq = 0; cq < 4; cq++) {
            a[8 * o8 + 2 * cq] = _mm512_unpacklo_epi32(b[8 * o8 + cq], b[8 * o8 + 4 + cq]);
            a[8 * o8 + 2 * cq + 1] = _mm512_unpackhi_epi32(b[8 * o8 + cq], b[8 * o8 + 4 + cq]);
        }
    for (int ce = 0; ce < 8; ce++) {
        o[2 * ce] = _mm512_unpacklo_epi64(a[ce], a[8 + ce]);
        o[2 * ce + 1] = _mm512_unpackhi_epi64(a[ce], a[8 + ce]);
    }
}

// out[c].byte[n] = in[n].byte[c]   (64 x 64 bytes; its own inverse)
NC_INL void tr64_bytes(const __m512i* in, __m512i* out) {
    __m512i t[4][16];
    for (int g = 0; g < 4; g++) tr16_bytes(in + 16 * g, t[g]);
    for (int k = 0; k < 16; k++) lanes4x4(t[0][k], t[1][k], t[2][k], t[3][k], out[k], out[16 + k], out[32 + k], out[48 + k]);
}

NC_INL void touch(const u8* p, size_t n) {
    __m512i a = _mm512_setzero_si512();
    for (size_t k = 0; k + 64 <= n; k += 64) a = _mm512_xor_si512(a, ld(p + k));
    volatile int sink = _mm512_cvtsi512_si32(a);
    (void)sink;
}

struct Tables {
    alignas(64) u8 sc_fwd[64];   // W1 scale line: byte 16j + L <- gathered byte 4L + j
    alignas(64) u8 sc_inv[64];
    alignas(64) i32 row24[16];   // L * NB1
    constexpr Tables() : sc_fwd(), sc_inv(), row24() {
        for (int j = 0; j < 4; j++)
            for (int L = 0; L < 16; L++) { sc_fwd[16 * j + L] = (u8)(4 * L + j); sc_inv[4 * L + j] = (u8)(16 * j + L); }
        for (int L = 0; L < 16; L++) row24[L] = L * NB1;
    }
};
constexpr Tables TB{};

// canonical W1 dword (nibble k at bits 4k = input 8q + k) <-> record dword (byte t = n_t | n_{t+4} << 4)
NC_INL __m512i w1_nib_fwd(__m512i v) {
    const __m512i cl = _mm512_set1_epi64(0x2C2824200C080400ll), ch = _mm512_set1_epi64(0x3834302C1814100Cll);
    return sel(_mm512_set1_epi8(0x0F), _mm512_multishift_epi64_epi8(cl, v), _mm512_multishift_epi64_epi8(ch, v));
}
NC_INL __m512i w1_nib_inv(__m512i v) {
    const __m512i cl = _mm512_set1_epi64(0x3424302014041000ll), ch = _mm512_set1_epi64(0x3828342418081404ll);
    return sel(_mm512_set1_epi8(0x0F), _mm512_multishift_epi64_epi8(cl, v), _mm512_multishift_epi64_epi8(ch, v));
}

size_t convert_fast(const u8* can, u8* rec, bool nt) {
    const u8* w1n = can;
    const u8* w1s = w1n + CANON_W1_NIB;
    const u8* w2n = w1s + CANON_W1_SCALE;
    const u8* w2s = w2n + CANON_W2_NIB;
    const __m512i m0f = _mm512_set1_epi8(0x0F), ff = _mm512_set1_epi8((char)0xFF);
    size_t bad = 0;

    // ---- W1
    const size_t row1 = NI / 2;                                   // canonical bytes per row (384)
    const __m512i sidx = _mm512_load_si512(TB.row24), sperm = _mm512_load_si512(TB.sc_fwd);
    for (int G = 0; G < NG1; G++) {
        const u8* rows = w1n + (size_t)16 * G * row1;
        u8* gp = rec + (size_t)G * W1_GROUP_BYTES;
        for (int k = 0; k < NB1 / 4; k++) {
            __m512i r[16], o[16];
            for (int L = 0; L < 16; L++) r[L] = ld(rows + (size_t)L * row1 + 64 * k);
            tr16_dwords(r, o);
            u8* qp = gp + (size_t)k * W1_QUAD_BYTES;
            const __m512i sc = _mm512_i32gather_epi32(sidx, (const void*)(w1s + (size_t)16 * G * NB1 + 4 * k), 1);
            bad += (size_t)_mm_popcnt_u64(_mm512_cmpeq_epi8_mask(sc, ff));
            put(qp, _mm512_permutexvar_epi8(sperm, sc), nt);
            for (int j = 0; j < 16; j++) put(qp + 64 + 64 * j, w1_nib_fwd(o[j]), nt);
        }
    }

    // ---- W2 codes
    u8* w2 = rec + W1_BYTES;
    const size_t row2 = NH / 2;                                   // canonical bytes per row (2048)
    for (int ml = 0; ml < NO / 128; ml++) {
        const u8* rows = w2n + (size_t)128 * ml * row2;
        touch(rows, 128 * row2);
        for (int s = 0; s < (int)(row2 / 64); s++) {
            __m512i e[64], od[64], te[64], to[64];
            for (int mm = 0; mm < 4; mm++)
                for (int n = 0; n < 16; n++) {
                    const __m512i x = ld(rows + (size_t)(32 * mm + n) * row2 + 64 * s);
                    const __m512i y = ld(rows + (size_t)(32 * mm + 16 + n) * row2 + 64 * s);
                    e[16 * mm + n] = sel(m0f, x, _mm512_slli_epi16(y, 4));
                    od[16 * mm + n] = sel(m0f, _mm512_srli_epi16(x, 4), y);
                }
            tr64_bytes(e, te);
            tr64_bytes(od, to);
            for (int c = 0; c < 64; c++) {
                u8* dst = w2 + (size_t)(4 * s + (c >> 4)) * W2_BLOCK_BYTES + NO + (size_t)((2 * c) & 31) * W2_COL_BYTES + 64 * ml;
                put(dst, te[c], nt);
                put(dst + W2_COL_BYTES, to[c], nt);
            }
        }
    }
    // ---- W2 scales: [NO][NB2] row-major -> per block NO bytes
    for (int u = 0; u < NO / 64; u++)
        for (int s = 0; s < NB2 / 64; s++) {
            __m512i in[64], out[64];
            for (int n = 0; n < 64; n++) {
                in[n] = ld(w2s + (size_t)(64 * u + n) * NB2 + 64 * s);
                bad += (size_t)_mm_popcnt_u64(_mm512_cmpeq_epi8_mask(in[n], ff));
            }
            tr64_bytes(in, out);
            for (int c = 0; c < 64; c++) put(w2 + (size_t)(64 * s + c) * W2_BLOCK_BYTES + 64 * u, out[c], nt);
        }
    if (nt) _mm_sfence();
    return bad;
}

void unconvert_fast(const u8* rec, u8* can) {
    u8* w1n = can;
    u8* w1s = w1n + CANON_W1_NIB;
    u8* w2n = w1s + CANON_W1_SCALE;
    u8* w2s = w2n + CANON_W2_NIB;
    const __m512i m0f = _mm512_set1_epi8(0x0F);

    const size_t row1 = NI / 2;
    const __m512i sperm = _mm512_load_si512(TB.sc_inv);
    for (int G = 0; G < NG1; G++) {
        u8* rows = w1n + (size_t)16 * G * row1;
        const u8* gp = rec + (size_t)G * W1_GROUP_BYTES;
        for (int k = 0; k < NB1 / 4; k++) {
            const u8* qp = gp + (size_t)k * W1_QUAD_BYTES;
            __m512i o[16], r[16];
            for (int j = 0; j < 16; j++) o[j] = w1_nib_inv(ld(qp + 64 + 64 * j));
            tr16_dwords(o, r);
            for (int L = 0; L < 16; L++) _mm512_storeu_si512((void*)(rows + (size_t)L * row1 + 64 * k), r[L]);
            alignas(64) u32 sc[16];
            _mm512_store_si512((void*)sc, _mm512_permutexvar_epi8(sperm, ld(qp)));
            u8* sp = w1s + (size_t)16 * G * NB1 + 4 * k;
            for (int L = 0; L < 16; L++) memcpy(sp + (size_t)L * NB1, &sc[L], 4);
        }
    }

    const u8* w2 = rec + W1_BYTES;
    const size_t row2 = NH / 2;
    for (int ml = 0; ml < NO / 128; ml++) {
        u8* rows = w2n + (size_t)128 * ml * row2;
        for (int s = 0; s < (int)(row2 / 64); s++) {
            __m512i e[64], od[64], te[64], to[64];
            for (int c = 0; c < 64; c++) {
                const u8* src = w2 + (size_t)(4 * s + (c >> 4)) * W2_BLOCK_BYTES + NO + (size_t)((2 * c) & 31) * W2_COL_BYTES + 64 * ml;
                te[c] = ld(src);
                to[c] = ld(src + W2_COL_BYTES);
            }
            tr64_bytes(te, e);
            tr64_bytes(to, od);
            for (int mm = 0; mm < 4; mm++)
                for (int n = 0; n < 16; n++) {
                    const __m512i ev = e[16 * mm + n], ov = od[16 * mm + n];
                    _mm512_storeu_si512((void*)(rows + (size_t)(32 * mm + n) * row2 + 64 * s), sel(m0f, ev, _mm512_slli_epi16(ov, 4)));
                    _mm512_storeu_si512((void*)(rows + (size_t)(32 * mm + 16 + n) * row2 + 64 * s), sel(m0f, _mm512_srli_epi16(ev, 4), ov));
                }
        }
    }
    for (int u = 0; u < NO / 64; u++)
        for (int s = 0; s < NB2 / 64; s++) {
            __m512i in[64], out[64];
            for (int c = 0; c < 64; c++) in[c] = ld(w2 + (size_t)(64 * s + c) * W2_BLOCK_BYTES + 64 * u);
            tr64_bytes(in, out);
            for (int n = 0; n < 64; n++) _mm512_storeu_si512((void*)(w2s + (size_t)(64 * u + n) * NB2 + 64 * s), out[n]);
        }
}

static_assert(NO % 128 == 0 && NH % 128 == 0 && NB2 % 64 == 0 && NO % 64 == 0 && NB1 % 4 == 0, "converter tiling");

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
    std::vector<f32> h, y;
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
    const bool cpu_ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
                        __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx512vnni");
    fast_ = latent_ == ek::NI && latent_ == ek::NO && hidden_ == ek::NH && clamp_ == 16.0f && cpu_ok;
    if (fast_) {
        NC_ASSERT(rec_bytes_ == ek::RECORD_BYTES);
        ek::Pool::Options po;
        po.threads = threads > 0 ? threads : 0;
        po.leave_first_core = leave_first_core;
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

int CpuExperts::threads() const { return fast_ ? impl_->pool->threads() : 1; }
std::string CpuExperts::placement() const { return fast_ ? std::string(impl_->pool->placement()) : std::string(); }
u64 CpuExperts::thread_mask(int t) const { return fast_ ? impl_->pool->thread_mask(t) : 0; }

size_t CpuExperts::to_record(const u8* canonical, u8* record, bool streaming) const {
    if (fast_) return convert_fast(canonical, record, streaming && ((uintptr_t)record & 63) == 0);
    memcpy(record, canonical, rec_bytes_);
    size_t bad = 0;
    const size_t s1 = (size_t)hidden_ * (latent_ / 2), n1 = (size_t)hidden_ * (latent_ / 32);
    const size_t s2 = s1 + n1 + (size_t)latent_ * (hidden_ / 2), n2 = (size_t)latent_ * (hidden_ / 32);
    for (size_t i = 0; i < n1; i++) bad += canonical[s1 + i] == 255;
    for (size_t i = 0; i < n2; i++) bad += canonical[s2 + i] == 255;
    return bad;
}

void CpuExperts::from_record(const u8* record, u8* canonical) const {
    if (fast_) unconvert_fast(record, canonical);
    else memcpy(canonical, record, rec_bytes_);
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

void CpuExperts::evaluate_each(const f32* r, const u8* const* records, int n, f32* const* y, bool reuse_xq) {
    if (n < 0) die("CpuExperts::evaluate_each: n = %d", n);
    if (fast_) {
        ek::Stats st{};
        impl_->pool->evaluate_each(r, records, n, y, &st, reuse_xq);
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

void CpuExperts::evaluate_each_start(const f32* r, const u8* const* records, int n, f32* const* y, bool reuse_xq) {
    if (n <= 0 || !fast_) return;
    impl_->pool->evaluate_each_start(r, records, n, y, reuse_xq);
}

void CpuExperts::evaluate_each_join() {
    if (!fast_) return;
    ek::Stats st{};
    impl_->pool->evaluate_each_join(&st);
    last_active_ = st.active_columns;
}

void CpuExperts::evaluate_groups(const f32* const* rs, int B, const Group* groups, int ng, bool reuse_xq) {
    if (ng < 0) die("CpuExperts::evaluate_groups: ng = %d", ng);
    if (ng == 0) return;
    if (fast_) {
        static_assert(sizeof(Group) == sizeof(ek::CpuGroup), "CpuGroup layout mismatch");
        ek::Stats st{};
        impl_->pool->evaluate_groups(rs, B, (const ek::CpuGroup*)groups, ng, &st, reuse_xq);
        last_active_ = st.active_columns;
        return;
    }
    u64 active = 0;
    for (int g = 0; g < ng; g++) {
        for (int j = 0; j < groups[g].m; j++) {
            canon::eval_canonical(groups[g].rec, latent_, hidden_, clamp_, rs[groups[g].tok[j]], groups[g].out[j], impl_->h.data());
            for (int c = 0; c < hidden_; c++) active += impl_->h[(size_t)c] != 0.0f;
        }
    }
    last_active_ = active;
}

void CpuExperts::evaluate_groups_start(const f32* const* rs, int B, const Group* groups, int ng, bool reuse_xq) {
    if (ng <= 0 || !fast_) return;
    static_assert(sizeof(Group) == sizeof(ek::CpuGroup), "CpuGroup layout mismatch");
    impl_->pool->evaluate_groups_start(rs, B, (const ek::CpuGroup*)groups, ng, reuse_xq);
}

void CpuExperts::evaluate_groups_join() {
    if (!fast_) return;
    ek::Stats st{};
    impl_->pool->evaluate_groups_join(&st);
    last_active_ = st.active_columns;
}

void CpuExperts::warm_l3_begin(const u8* const* records, int n, bool include_w2) {
    if (fast_ && n > 0) impl_->pool->warm_l3_begin(records, n, include_w2);
}

void CpuExperts::warm_l3_abort() {
    if (fast_) impl_->pool->warm_l3_abort();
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
