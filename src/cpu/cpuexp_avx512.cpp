// cpuexp_avx512.cpp — AVX-512 vectorized canonical <-> ek-record converters (see cpuexp.cpp).
#include "cpuexp_avx512.h"

#include "expert_kernel.h"

#include <cstring>
#include <immintrin.h>

namespace nc {

namespace {

using namespace ek;
#define NC_INL inline __attribute__((always_inline))

NC_INL __m512i sel(__m512i mask, __m512i a, __m512i b) { return _mm512_ternarylogic_epi64(mask, a, b, 0xCA); }
NC_INL __m512i ld(const u8* p) { return _mm512_loadu_si512((const void*)p); }
NC_INL void put(u8* p, __m512i v, bool nt) {
    if (nt) _mm512_stream_si512((__m512i*)p, v);
    else _mm512_storeu_si512((void*)p, v);
}

NC_INL void lanes4x4(__m512i x0, __m512i x1, __m512i x2, __m512i x3, __m512i& o0, __m512i& o1, __m512i& o2, __m512i& o3) {
    const __m512i a = _mm512_shuffle_i32x4(x0, x1, 0x44), b = _mm512_shuffle_i32x4(x0, x1, 0xEE);
    const __m512i c = _mm512_shuffle_i32x4(x2, x3, 0x44), d = _mm512_shuffle_i32x4(x2, x3, 0xEE);
    o0 = _mm512_shuffle_i32x4(a, c, 0x88);
    o1 = _mm512_shuffle_i32x4(a, c, 0xDD);
    o2 = _mm512_shuffle_i32x4(b, d, 0x88);
    o3 = _mm512_shuffle_i32x4(b, d, 0xDD);
}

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
    alignas(64) u8 sc_fwd[64];
    alignas(64) u8 sc_inv[64];
    alignas(64) i32 row24[16];
    constexpr Tables() : sc_fwd(), sc_inv(), row24() {
        for (int j = 0; j < 4; j++)
            for (int L = 0; L < 16; L++) { sc_fwd[16 * j + L] = (u8)(4 * L + j); sc_inv[4 * L + j] = (u8)(16 * j + L); }
        for (int L = 0; L < 16; L++) row24[L] = L * NB1;
    }
};
constexpr Tables TB{};

NC_INL __m512i w1_nib_fwd(__m512i v) {
    const __m512i cl = _mm512_set1_epi64(0x2C2824200C080400ll), ch = _mm512_set1_epi64(0x3834302C1814100Cll);
    return sel(_mm512_set1_epi8(0x0F), _mm512_multishift_epi64_epi8(cl, v), _mm512_multishift_epi64_epi8(ch, v));
}
NC_INL __m512i w1_nib_inv(__m512i v) {
    const __m512i cl = _mm512_set1_epi64(0x3424302014041000ll), ch = _mm512_set1_epi64(0x3828342418081404ll);
    return sel(_mm512_set1_epi8(0x0F), _mm512_multishift_epi64_epi8(cl, v), _mm512_multishift_epi64_epi8(ch, v));
}

static_assert(NO % 128 == 0 && NH % 128 == 0 && NB2 % 64 == 0 && NO % 64 == 0 && NB1 % 4 == 0, "converter tiling");

} // namespace

size_t convert_fast_avx512(const u8* can, u8* rec, bool nt) {
    const u8* w1n = can;
    const u8* w1s = w1n + CANON_W1_NIB;
    const u8* w2n = w1s + CANON_W1_SCALE;
    const u8* w2s = w2n + CANON_W2_NIB;
    const __m512i m0f = _mm512_set1_epi8(0x0F), ff = _mm512_set1_epi8((char)0xFF);
    size_t bad = 0;

    // ---- W1
    const size_t row1 = NI / 2;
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
    const size_t row2 = NH / 2;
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
    // ---- W2 scales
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

void unconvert_fast_avx512(const u8* rec, u8* can) {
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

} // namespace nc
