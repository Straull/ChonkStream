// cpuexp_avx512.cpp — AVX-512 vectorized canonical <-> ek-record converters (see cpuexp.cpp).
#include "cpuexp_avx512.h"

#include "conv_avx512.h"
#include "expert_kernel.h"

#include <cstring>
#include <immintrin.h>

namespace nc {

namespace {

using namespace ek;
using namespace conv512;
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
