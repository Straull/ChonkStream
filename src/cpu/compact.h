// compact.h — the COMPACT expert record (layout version 1): an exact, smaller form of the CPU kernel's record
// (src/cpu/expert_kernel.h, "IN-RAM EXPERT RECORD", called the RAW record below), its encoder, its expander, a scalar
// evaluator in the canonical arithmetic and the AVX-512 and AVX2 kernels that evaluate it directly. Nano dimensions only
// (latent 768, hidden 4096), like the raw record. The tier manager keeps its RAM arena in this form when the compact
// file is in use (src/tier/tier.h "COMPACT ARENA"; the kernel runs on ek::Pool through alt_kernel()).
//
// Two exact transformations (proofs: docs/EXPFILE.md, "Version 2 file", section "Exactness"):
//  1. DEAD hidden units are removed. A unit j is dead when its W2 column holds only zero codes, of either sign (every
//     code & 7 == 0). Its W1 row (codes and scales) and its W2 column are not stored. Nothing else qualifies: a unit
//     is never dropped because its contribution is small.
//  2. SCALE BYTES are stored with a per-unit palette: a unit lists its distinct scale bytes (1, 2, 4, 8 or 16 of them,
//     sorted) and every scale becomes a w-bit index (w = 0, 1, 2, 3, 4); a unit with more than 16 distinct bytes is
//     stored raw (w = 8). The decoded byte is the original byte; the kernel converts it exactly as for a raw record.
// What is KEPT: the original MXFP4 scale groups of W1 (one byte per row and block of 32 inputs) and of W2 (one byte per
// output row and block of 32 hidden units), the canonical tasks (hidden blocks 2u and 2u+1 = units 64u .. 64u+63),
// and inside every W2 block the ascending order of the units, so that every floating-point reduction of
// src/cpu/canon.h is performed in the same order on the same operands, the dead units' +-0 terms excepted.
//
// ---------------------------------------------------------------------------------------------------------------
// LAYOUT (all offsets in bytes from the record start; the record should be 64-byte aligned; little-endian)
//   [0, 64)        Header (below)
//   [64, 576)      live mask: u64 mask[64]; bit k of word u = unit 64u + k is live (word u = task u)
//   [576, 768)     u16 prefix[65]: live units before task u (prefix[64] = n_live), zero padding to 768
//   [768, 1088)    u32 soff[65]: start of task u's scale units, relative to scales_off (soff[64] = end), zero padding
//   [1088, w2_off) W1 CODES (codes_off = 1088). Task u (n live units) at codes_off + 384 * prefix[u], 384 * n bytes:
//                    its n live rows in ascending unit order, packed in groups of 16 rows (group gi = rows 16 gi ..;
//                    the last group may hold r = n mod 16 rows). A tile (input block b of one group) is 4 lines of
//                    64 B in exactly the raw record's tile format (expert_kernel.h): byte 4L + t of line q = the code
//                    bytes of packed row L. The full groups come first, in PAIRS (0, 1) and (2, 3) whose tiles are
//                    interleaved: pair p at 12288 p, tile b of its first group at 512 b, of its second at 512 b + 256.
//                    An unpaired full group gi (n = 48 .. 63) follows at 6144 gi with its tiles at 256 b, and the short
//                    group gi = n / 16 at 6144 gi with lines of 4r bytes (tile b at 16r b, line q at 4r q). The scale
//                    lines are NOT here (SCALES). As in the raw record, the W1 codes of consecutive tasks are one stream.
//   [w2_off, scales_off)  W2 CODES (w2_off = codes_off + 384 * n_live). Task u at w2_off + 384 * prefix[u]: its n live
//                    columns (384 B each, the raw column format), those of block 2u then those of block 2u+1, ascending.
//   [scales_off, scales_off + scale_bytes)   SCALES: for every task u in order, one W1 UNIT per group of the task (in
//                    group order) then one W2 UNIT per block of the task that has at least one live column (2u, 2u+1).
//                    UNIT = [w: 1 byte][palette][indices]:
//                      w = 0: palette = 1 byte (every scale of the unit), no index;
//                      w = 1..4: palette = 2^w bytes (ascending, distinct), indices = V vectors of 16 w-bit fields, 2w
//                                bytes per vector, field L at bits w*L of the vector's little-endian bytes;
//                      w = 8: no palette, V vectors of 16 raw scale bytes.
//                    A W1 unit has V = 24 vectors: vector b = the scales of the group's rows L = 0..15 for input block
//                    b (rows L >= r of a short group: index 0, or byte 127 when raw). A W2 unit has V = 48 vectors:
//                    vector v = the scales of output rows 16v .. 16v+15 of that block.
//   then 16 zero bytes (the kernel reads 8 bytes at an index vector), and zero padding to a multiple of 64 = total_bytes.
// No scale byte may be 255 (2^128 is not representable; the raw loaders refuse such an expert too).
// ---------------------------------------------------------------------------------------------------------------
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ek { struct AltKernel; }

namespace nc::cx {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

constexpr u32 MAGIC = 0x31525843u;              // bytes "CXR1"
constexpr u16 LAYOUT_VERSION = 1;
constexpr int NI = 768, NH = 4096, NO = 768, NB1 = 24, NB2 = 128, NTASK = 64;
constexpr size_t RAW_BYTES = 3342336;           // ek::RECORD_BYTES
constexpr u32 MASK_OFF = 64, PREFIX_OFF = 576, SOFF_OFF = 768, CODES_OFF = 1088;
constexpr size_t TAIL_PAD = 16;
// the largest possible compact record: every unit live, every scale unit raw
constexpr size_t MAX_BYTES = ((size_t)CODES_OFF + 768ull * NH + (size_t)256 * (1 + 16 * NB1) + (size_t)NB2 * (1 + 16 * 48) + TAIL_PAD + 63) & ~(size_t)63;

#pragma pack(push, 1)
struct Header {
    u32 magic;            //  0 MAGIC
    u16 layout_version;   //  4 LAYOUT_VERSION
    u16 header_bytes;     //  6 64
    u32 total_bytes;      //  8 record length (multiple of 64)
    u16 n_live;           // 12 live units (0 .. 4096)
    u16 n_dead;           // 14 4096 - n_live
    u32 codes_off;        // 16 CODES_OFF (W1 codes)
    u32 scales_off;       // 20 codes_off + 768 * n_live
    u32 scale_bytes;      // 24 bytes of the scale units (without the tail padding)
    u32 w1_units;         // 28 W1 scale units (groups)
    u32 w2_units;         // 32 W2 scale units (blocks with a live column)
    u32 w2_off;           // 36 codes_off + 384 * n_live (W2 codes)
    u32 reserved[6];      // 40 zeros
};
#pragma pack(pop)
static_assert(sizeof(Header) == 64, "header = 64 bytes");

// ---- encoder / expander ----------------------------------------------------------------------------------------
struct Info {
    int n_live = 0, n_dead = 0;
    int w1_units = 0, w2_units = 0;
    int w1_w[9] = {}, w2_w[9] = {};             // units per width
    size_t scale_bytes = 0, total = 0;
    int n255 = 0;                               // scale bytes equal to 255 (the record is refused if > 0)
};
// Dead-unit mask of a RAW record: dead[j] = 1 when every code of W2 column j is +0 or -0.
void dead_units(const u8* raw, u8* dead /* [4096] */);
// Exact size of the compact form of a RAW record.
size_t encoded_size(const u8* raw, Info* info = nullptr);
// RAW -> compact. `out` must hold encoded_size(raw) bytes (at most MAX_BYTES); returns that size, 0 if the record has a
// scale byte equal to 255 (nothing usable is written then). `drop_override` (tests only): units to treat as dead
// instead of the measured mask (a negative control uses it to drop a live unit).
// `min_width` (measurements only): store every scale unit at least this wide (8 = every unit raw).
// With AVX-512 a vector form writes the same bytes; either of the last two arguments selects the scalar one.
size_t encode(const u8* raw, u8* out, Info* info = nullptr, const u8* drop_override = nullptr, int min_width = 0);
// compact -> RAW record. Live rows and columns and every scale byte of a live unit are restored exactly; a dead unit's
// W1 row is restored as zero codes with scale byte 127 and its W2 column as +0 codes (the original signs of its zero
// codes and its W1 row are not stored). dead (optional, [4096]) receives the dead mask.
void expand(const u8* cx, u8* raw, u8* dead = nullptr);
// compact -> CANONICAL (checkpoint) bytes [RAW_BYTES] in one pass: exactly the bytes that expand() followed by the raw
// record's inverse conversion (ek::unconvert_expert) gives. `canonical` should be 64-byte aligned: the AVX-512 form then
// writes it past the caches (streaming stores), so that a record made for a copy to the GPU leaves nothing in them. Without
// AVX-512: the two steps, through a buffer of the thread. Thread-safe.
void to_canonical(const u8* cx, u8* canonical);
// Compares a compact record with the RAW record it claims to represent, byte for byte on everything the compact form
// stores (the codes and scale bytes of every live W1 row, every live W2 column, the W2 scale bytes of every block that
// has a live column), and checks on every unit it does NOT store the condition that makes dropping it exact: its raw
// W2 column holds only zero codes (+0 or -0). A record without dead units must expand to the raw record exactly.
struct RawCheck { int n_dead = 0; size_t bytes_compared = 0; bool full_identity = false; };
bool check_against_raw(const u8* cx, const u8* raw, std::string* why, RawCheck* st = nullptr);
// Structural check of a compact record of `len` bytes (header fields, offsets, mask / prefix agreement, unit widths,
// palettes sorted and distinct, no scale byte 255, padding zero). Does not prove anything about the values.
bool validate(const u8* cx, size_t len, std::string* why);

// ---- scalar evaluation in the canonical arithmetic (src/cpu/canon.h) directly on a compact record -----------------
// y[768] = W2 act(W1 x), unweighted; h (optional, [4096]) receives the activations of the LIVE units in unit order
// (dead units: 0). Bit-identical to canon::eval_canonical on the original record (see the header comment).
void eval_canonical(const u8* cx, const float* x, float* y, float* h = nullptr);

// ---- fast kernels ----------------------------------------------------------------------------------------------------
// outs[k][768] = W2_k act(W1_k x) for k < n, unweighted, in the canonical arithmetic, on compact records: the same
// tasks (expert, units 64u .. 64u+63), each writing its own partial, and the partials of an expert added in task order,
// as ek::Pool::evaluate_each on the raw records, whose results it reproduces bit for bit. Persistent pinned pool.
class Pool {
  public:
    struct Options {
        std::vector<u64> masks;   // affinity mask of thread t (t = 0: the caller); empty = threads unpinned
        int threads = 0;          // with empty masks: total threads including the caller (0 = 1)
        unsigned spin_us = 20000; // idle workers spin this long before blocking
    };
    explicit Pool(const Options& opt);
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    int threads() const;
    void evaluate_each(const float* x, const u8* const* records, int n, float* const* outs);
    bool touch_w2 = true;         // dense pre-load of the task's active W2 lines (as ek::Tuning::touch_w2)
    int next_w1_prefetch = 8192;  // bytes of the next task's code stream prefetched (as ek::Tuning::next_w1_prefetch)
    bool prefetch_scales = true;  // prefetch the scale units of the current and of the next task (AVX2 kernel: of the current one always)
    bool pair_w1 = true;          // the two groups of a W1 pair in one loop (same results; off: one after the other; AVX-512 kernel only)

  private:
    struct Impl;
    Impl* impl_;
};

// The compact record as the second layout of ek::Pool::evaluate_each (expert_kernel.h, AltKernel): the same canonical
// task as cx::Pool (prefetch_scales and pair_w1 on, touch_w2 as the calling pool's tuning), on the raw kernel's pool,
// so that one pinned pool serves both layouts. Rows bit-identical to cx::Pool::evaluate_each (tests/t_compact).
// Never null: the AVX-512 kernel when cpu_use_avx512() (common/cpudispatch.h), else the AVX2 one.
const ek::AltKernel* alt_kernel();

// memcpy with streaming stores: the copy of a record into the RAM arena leaves nothing in the caches.
void copy_nt(u8* dst, const u8* src, size_t n);

} // namespace nc::cx
