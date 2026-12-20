// cpuexp_avx2.cpp — AVX2 vectorized canonical <-> ek-record converters (compiled with -march=x86-64-v3).
#include "cpuexp_avx2.h"

#include "expert_kernel.h"

#include <cstring>
#include <immintrin.h>

namespace nc {

namespace {

using namespace ek;
#define NC_INL inline __attribute__((always_inline))

NC_INL __m256i ld(const u8* p) { return _mm256_loadu_si256((const __m256i*)p); }
NC_INL void put(u8* p, __m256i v, bool nt) {
    if (nt) _mm256_stream_si256((__m256i*)p, v);
    else _mm256_storeu_si256((__m256i*)p, v);
}
// mask ? a : b (bitwise)
NC_INL __m256i sel(__m256i mask, __m256i a, __m256i b) {
    return _mm256_or_si256(_mm256_and_si256(mask, a), _mm256_andnot_si256(mask, b));
}

// 8 x 8 dword transpose: o[j].dword[L] = r[L].dword[j] (its own inverse)
NC_INL void tr8_dwords(const __m256i* r, __m256i* o) {
    __m256i a[8], b[8];
    for (int p = 0; p < 4; p++) {
        a[2 * p] = _mm256_unpacklo_epi32(r[2 * p], r[2 * p + 1]);
        a[2 * p + 1] = _mm256_unpackhi_epi32(r[2 * p], r[2 * p + 1]);
    }
    for (int q = 0; q < 2; q++)
        for (int h = 0; h < 2; h++) {
            b[4 * q + 2 * h] = _mm256_unpacklo_epi64(a[4 * q + h], a[4 * q + 2 + h]);
            b[4 * q + 2 * h + 1] = _mm256_unpackhi_epi64(a[4 * q + h], a[4 * q + 2 + h]);
        }
    for (int k = 0; k < 4; k++) {
        o[k] = _mm256_permute2x128_si256(b[k], b[4 + k], 0x20);
        o[4 + k] = _mm256_permute2x128_si256(b[k], b[4 + k], 0x31);
    }
}

// 16 rows of 32 bytes -> o[k], 128-bit lane l = column 16*l + k (its 16 bytes = rows 0..15)
NC_INL void tr16_bytes(const __m256i* r, __m256i* o) {
    __m256i a[16], b[16];
    for (int p = 0; p < 8; p++) {
        a[2 * p] = _mm256_unpacklo_epi8(r[2 * p], r[2 * p + 1]);
        a[2 * p + 1] = _mm256_unpackhi_epi8(r[2 * p], r[2 * p + 1]);
    }
    for (int qd = 0; qd < 4; qd++)
        for (int h = 0; h < 2; h++) {
            b[4 * qd + 2 * h] = _mm256_unpacklo_epi16(a[4 * qd + h], a[4 * qd + 2 + h]);
            b[4 * qd + 2 * h + 1] = _mm256_unpackhi_epi16(a[4 * qd + h], a[4 * qd + 2 + h]);
        }
    for (int o8 = 0; o8 < 2; o8++)
        for (int cq = 0; cq < 4; cq++) {
            a[8 * o8 + 2 * cq] = _mm256_unpacklo_epi32(b[8 * o8 + cq], b[8 * o8 + 4 + cq]);
            a[8 * o8 + 2 * cq + 1] = _mm256_unpackhi_epi32(b[8 * o8 + cq], b[8 * o8 + 4 + cq]);
        }
    for (int ce = 0; ce < 8; ce++) {
        o[2 * ce] = _mm256_unpacklo_epi64(a[ce], a[8 + ce]);
        o[2 * ce + 1] = _mm256_unpackhi_epi64(a[ce], a[8 + ce]);
    }
}

// 32 x 32 byte transpose: out[c].byte[n] = in[n].byte[c] (its own inverse)
NC_INL void tr32_bytes(const __m256i* in, __m256i* out) {
    __m256i t0[16], t1[16];
    tr16_bytes(in, t0);
    tr16_bytes(in + 16, t1);
    for (int k = 0; k < 16; k++) {
        out[k] = _mm256_permute2x128_si256(t0[k], t1[k], 0x20);
        out[16 + k] = _mm256_permute2x128_si256(t0[k], t1[k], 0x31);
    }
}

NC_INL void touch(const u8* p, size_t n) {
    __m256i a = _mm256_setzero_si256();
    for (size_t k = 0; k + 64 <= n; k += 64) a = _mm256_xor_si256(a, ld(p + k));
    volatile int sink = _mm_cvtsi128_si32(_mm256_castsi256_si128(a));
    (void)sink;
}

// Canonical W1 dword (nibble k at bits 4k = input 8q + k) -> record dword (byte t = n_t | (n_{t+4} << 4)).
NC_INL __m256i w1_nib_fwd(__m256i v) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i ev = _mm256_and_si256(v, m0f);                         // per dword: [n0, n2, n4, n6]
    const __m256i od = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f);   // per dword: [n1, n3, n5, n7]
    const __m256i p_le = _mm256_setr_epi8(
        0, -1, 1, -1, 4, -1, 5, -1, 8, -1, 9, -1, 12, -1, 13, -1,
        0, -1, 1, -1, 4, -1, 5, -1, 8, -1, 9, -1, 12, -1, 13, -1);
    const __m256i p_lo = _mm256_setr_epi8(
        -1, 0, -1, 1, -1, 4, -1, 5, -1, 8, -1, 9, -1, 12, -1, 13,
        -1, 0, -1, 1, -1, 4, -1, 5, -1, 8, -1, 9, -1, 12, -1, 13);
    const __m256i p_he = _mm256_setr_epi8(
        2, -1, 3, -1, 6, -1, 7, -1, 10, -1, 11, -1, 14, -1, 15, -1,
        2, -1, 3, -1, 6, -1, 7, -1, 10, -1, 11, -1, 14, -1, 15, -1);
    const __m256i p_ho = _mm256_setr_epi8(
        -1, 2, -1, 3, -1, 6, -1, 7, -1, 10, -1, 11, -1, 14, -1, 15,
        -1, 2, -1, 3, -1, 6, -1, 7, -1, 10, -1, 11, -1, 14, -1, 15);
    const __m256i lo = _mm256_or_si256(_mm256_shuffle_epi8(ev, p_le), _mm256_shuffle_epi8(od, p_lo));
    const __m256i hi = _mm256_or_si256(_mm256_shuffle_epi8(ev, p_he), _mm256_shuffle_epi8(od, p_ho));
    return _mm256_or_si256(lo, _mm256_slli_epi16(hi, 4));
}

// Inverse of w1_nib_fwd: record dword (byte t = n_t | (n_{t+4} << 4)) -> canonical W1 dword.
NC_INL __m256i w1_nib_inv(__m256i v) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i lo = _mm256_and_si256(v, m0f);                         // per dword: [n0, n1, n2, n3]
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f);   // per dword: [n4, n5, n6, n7]
    const __m256i p_el = _mm256_setr_epi8(
        0, 2, -1, -1, 4, 6, -1, -1, 8, 10, -1, -1, 12, 14, -1, -1,
        0, 2, -1, -1, 4, 6, -1, -1, 8, 10, -1, -1, 12, 14, -1, -1);
    const __m256i p_eh = _mm256_setr_epi8(
        -1, -1, 0, 2, -1, -1, 4, 6, -1, -1, 8, 10, -1, -1, 12, 14,
        -1, -1, 0, 2, -1, -1, 4, 6, -1, -1, 8, 10, -1, -1, 12, 14);
    const __m256i p_ol = _mm256_setr_epi8(
        1, 3, -1, -1, 5, 7, -1, -1, 9, 11, -1, -1, 13, 15, -1, -1,
        1, 3, -1, -1, 5, 7, -1, -1, 9, 11, -1, -1, 13, 15, -1, -1);
    const __m256i p_oh = _mm256_setr_epi8(
        -1, -1, 1, 3, -1, -1, 5, 7, -1, -1, 9, 11, -1, -1, 13, 15,
        -1, -1, 1, 3, -1, -1, 5, 7, -1, -1, 9, 11, -1, -1, 13, 15);
    const __m256i ev = _mm256_or_si256(_mm256_shuffle_epi8(lo, p_el), _mm256_shuffle_epi8(hi, p_eh));
    const __m256i od = _mm256_or_si256(_mm256_shuffle_epi8(lo, p_ol), _mm256_shuffle_epi8(hi, p_oh));
    return _mm256_or_si256(ev, _mm256_slli_epi16(od, 4));
}

static_assert(NO % 64 == 0 && NH % 64 == 0 && NB2 % 32 == 0 && NO % 32 == 0 && NB1 % 4 == 0, "avx2 converter tiling");

} // namespace

size_t convert_fast_avx2(const u8* can, u8* rec, bool nt) {
    const u8* w1n = can;
    const u8* w1s = w1n + CANON_W1_NIB;
    const u8* w2n = w1s + CANON_W1_SCALE;
    const u8* w2s = w2n + CANON_W2_NIB;
    const __m256i m0f = _mm256_set1_epi8(0x0F), ff = _mm256_set1_epi8((char)0xFF);
    size_t bad = 0;

    // ---- W1
    const size_t row1 = NI / 2;
    for (int G = 0; G < NG1; G++) {
        const u8* rows = w1n + (size_t)16 * G * row1;
        u8* gp = rec + (size_t)G * W1_GROUP_BYTES;
        for (int k = 0; k < NB1 / 4; k++) {
            u8* qp = gp + (size_t)k * W1_QUAD_BYTES;
            alignas(32) u8 sc[64];
            const u8* sp = w1s + (size_t)16 * G * NB1 + 4 * k;
            for (int L = 0; L < 16; L++) {
                const u8* sr = sp + (size_t)L * NB1;
                sc[L] = sr[0];
                sc[16 + L] = sr[1];
                sc[32 + L] = sr[2];
                sc[48 + L] = sr[3];
            }
            const __m256i sc0 = _mm256_load_si256((const __m256i*)sc);
            const __m256i sc1 = _mm256_load_si256((const __m256i*)(sc + 32));
            bad += (size_t)_mm_popcnt_u32((u32)_mm256_movemask_epi8(_mm256_cmpeq_epi8(sc0, ff)));
            bad += (size_t)_mm_popcnt_u32((u32)_mm256_movemask_epi8(_mm256_cmpeq_epi8(sc1, ff)));
            put(qp, sc0, nt);
            put(qp + 32, sc1, nt);

            for (int ch = 0; ch < 2; ch++) {
                __m256i r0[8], r1[8], o0[8], o1[8];
                for (int L = 0; L < 8; L++) {
                    r0[L] = ld(rows + (size_t)L * row1 + 64 * k + 32 * ch);
                    r1[L] = ld(rows + (size_t)(8 + L) * row1 + 64 * k + 32 * ch);
                }
                tr8_dwords(r0, o0);
                tr8_dwords(r1, o1);
                for (int j = 0; j < 8; j++) {
                    u8* dst = qp + 64 + 64 * (8 * ch + j);
                    put(dst, w1_nib_fwd(o0[j]), nt);
                    put(dst + 32, w1_nib_fwd(o1[j]), nt);
                }
            }
        }
    }

    // ---- W2 codes: 64 output rows per strip (h = 0..11), 32 canonical bytes per tile (s = 0..63 = 64 W2 cols)
    u8* w2 = rec + W1_BYTES;
    const size_t row2 = NH / 2;
    for (int h = 0; h < NO / 64; h++) {
        const u8* rows = w2n + (size_t)64 * h * row2;
        touch(rows, 64 * row2);
        for (int s = 0; s < (int)(row2 / 32); s++) {
            __m256i e[32], od[32], te[32], to[32];
            for (int mm = 0; mm < 2; mm++)
                for (int n = 0; n < 16; n++) {
                    const __m256i x = ld(rows + (size_t)(32 * mm + n) * row2 + 32 * s);
                    const __m256i y = ld(rows + (size_t)(32 * mm + 16 + n) * row2 + 32 * s);
                    e[16 * mm + n] = sel(m0f, x, _mm256_slli_epi16(y, 4));
                    od[16 * mm + n] = sel(m0f, _mm256_srli_epi16(x, 4), y);
                }
            tr32_bytes(e, te);
            tr32_bytes(od, to);
            for (int c = 0; c < 32; c++) {
                u8* dst = w2 + (size_t)(2 * s + (c >> 4)) * W2_BLOCK_BYTES + NO + (size_t)((2 * c) & 31) * W2_COL_BYTES + 32 * h;
                put(dst, te[c], nt);
                put(dst + W2_COL_BYTES, to[c], nt);
            }
        }
    }

    // ---- W2 scales: [NO][NB2] row-major -> per block NO bytes (32x32 byte tiles)
    for (int u = 0; u < NO / 32; u++)
        for (int s = 0; s < NB2 / 32; s++) {
            __m256i in[32], out[32];
            for (int n = 0; n < 32; n++) {
                in[n] = ld(w2s + (size_t)(32 * u + n) * NB2 + 32 * s);
                bad += (size_t)_mm_popcnt_u32((u32)_mm256_movemask_epi8(_mm256_cmpeq_epi8(in[n], ff)));
            }
            tr32_bytes(in, out);
            for (int c = 0; c < 32; c++) put(w2 + (size_t)(32 * s + c) * W2_BLOCK_BYTES + 32 * u, out[c], nt);
        }

    if (nt) _mm_sfence();
    return bad;
}

void unconvert_fast_avx2(const u8* rec, u8* can) {
    u8* w1n = can;
    u8* w1s = w1n + CANON_W1_NIB;
    u8* w2n = w1s + CANON_W1_SCALE;
    u8* w2s = w2n + CANON_W2_NIB;
    const __m256i m0f = _mm256_set1_epi8(0x0F);

    // ---- W1
    const size_t row1 = NI / 2;
    for (int G = 0; G < NG1; G++) {
        u8* rows = w1n + (size_t)16 * G * row1;
        const u8* gp = rec + (size_t)G * W1_GROUP_BYTES;
        for (int k = 0; k < NB1 / 4; k++) {
            const u8* qp = gp + (size_t)k * W1_QUAD_BYTES;
            for (int ch = 0; ch < 2; ch++) {
                __m256i o0[8], o1[8], r0[8], r1[8];
                for (int j = 0; j < 8; j++) {
                    const u8* src = qp + 64 + 64 * (8 * ch + j);
                    o0[j] = w1_nib_inv(ld(src));
                    o1[j] = w1_nib_inv(ld(src + 32));
                }
                tr8_dwords(o0, r0);
                tr8_dwords(o1, r1);
                for (int L = 0; L < 8; L++) {
                    _mm256_storeu_si256((__m256i*)(rows + (size_t)L * row1 + 64 * k + 32 * ch), r0[L]);
                    _mm256_storeu_si256((__m256i*)(rows + (size_t)(8 + L) * row1 + 64 * k + 32 * ch), r1[L]);
                }
            }
            u8* sp = w1s + (size_t)16 * G * NB1 + 4 * k;
            for (int L = 0; L < 16; L++) {
                u8* dr = sp + (size_t)L * NB1;
                dr[0] = qp[L];
                dr[1] = qp[16 + L];
                dr[2] = qp[32 + L];
                dr[3] = qp[48 + L];
            }
        }
    }

    // ---- W2 codes
    const u8* w2 = rec + W1_BYTES;
    const size_t row2 = NH / 2;
    for (int h = 0; h < NO / 64; h++) {
        u8* rows = w2n + (size_t)64 * h * row2;
        for (int s = 0; s < (int)(row2 / 32); s++) {
            __m256i e[32], od[32], te[32], to[32];
            for (int c = 0; c < 32; c++) {
                const u8* src = w2 + (size_t)(2 * s + (c >> 4)) * W2_BLOCK_BYTES + NO + (size_t)((2 * c) & 31) * W2_COL_BYTES + 32 * h;
                te[c] = ld(src);
                to[c] = ld(src + W2_COL_BYTES);
            }
            tr32_bytes(te, e);
            tr32_bytes(to, od);
            for (int mm = 0; mm < 2; mm++)
                for (int n = 0; n < 16; n++) {
                    const __m256i ev = e[16 * mm + n], ov = od[16 * mm + n];
                    _mm256_storeu_si256((__m256i*)(rows + (size_t)(32 * mm + n) * row2 + 32 * s), sel(m0f, ev, _mm256_slli_epi16(ov, 4)));
                    _mm256_storeu_si256((__m256i*)(rows + (size_t)(32 * mm + 16 + n) * row2 + 32 * s), sel(m0f, _mm256_srli_epi16(ev, 4), ov));
                }
        }
    }

    // ---- W2 scales
    for (int u = 0; u < NO / 32; u++)
        for (int s = 0; s < NB2 / 32; s++) {
            __m256i in[32], out[32];
            for (int c = 0; c < 32; c++) in[c] = ld(w2 + (size_t)(32 * s + c) * W2_BLOCK_BYTES + 32 * u);
            tr32_bytes(in, out);
            for (int n = 0; n < 32; n++) _mm256_storeu_si256((__m256i*)(w2s + (size_t)(32 * u + n) * NB2 + 32 * s), out[n]);
        }
}

} // namespace nc
