// session.h — save a conversation's model state to disk and restore it, so that a long context (up to max_ctx
// tokens) can be reopened without re-ingesting it.
//
// What is saved (everything the model needs to continue the sequence bit for bit):
//   * every GDP core: S[H][dv][dk] and the conv history hist[C][W-1] (gdp_S / gdp_hist, fp32, raw bits);
//   * every attention core: its attn_len() and the first attn_len() rows of each cache array (attn_export: fp32 or
//     FP8 rows, raw bytes — K, V and the indexer keys, FP8 scale bytes included);
//   * SessionMeta: position, the token ids fed so far, the sampled-but-not-fed token, the sampler RNG state and an
//     opaque blob for the caller (chat state, sampler settings, the last hidden vector of an MTP loop, ...).
// The cores are given as lists of pointers in a fixed order (the engine passes its own, in block order); a session is
// restored into cores of the SAME shapes and cache mode (fp32 / FP8 and the FP8-query flag), each with attn_max_ctx >=
// its saved row count; progressive reservation, chunk size and max_ctx may differ between the saving and the loading
// cores. All GDP cores have one shape and all attention cores one shape and one cache mode (at most SESSION_MAX_ATT
// attention cores). The row count is stored PER attention core: the trunk's cores hold exactly meta.pos rows; the last
// SessionSaveOpts::aux_att cores of the list may hold fewer (the cache of the MTP draft head, src/model/mtp.h, holds
// one row per TRUE pair, i.e. pos or pos - 1 rows once its speculative slots are truncated).
//
// File format (version 2, little-endian), fully determined by its 1024-byte header:
//   header  : magic "NCSESS1\n", version, checkpoint identity, file size, piece size, rows per chunk, the shapes of
//             the cores, cache mode, the largest row count, pos, token count, pending token, RNG, extra size, creation
//             time, the row count of every attention core, CRC32C of the header;
//   pieces  : tokens (i32), extra bytes, the state of every GDP core (S | hist), then per attention core its rows in
//             chunks of `rows_per_chunk` rows (all arrays of those rows, array by array). Every piece is at most
//             `piece_bytes` (default 16 MB) of payload followed by its CRC32C, seeded with the header's CRC and the
//             piece's serial number: crc = crc32c(seed, payload), seed = crc32c(header_crc XOR 0x5E55105E, serial as 8
//             little-endian bytes), serial = 0, 1, ... in file order. A piece moved to another place of the file, or
//             taken from another session file (same shapes, same sizes), does not verify.
//   Header fields and their byte offsets: struct Hdr in session.cpp (tests/t_session.cpp reads a file back from that
//   description alone, with a bitwise CRC).
//   Size: 1024 + payload + 4 per piece. Nano: GDP 32 x 0.99 MB = 31.7 MB; per token 8 x 648 B = 5,184 B (FP8) or
//   8 x 2,560 B = 20,480 B (fp32), + 4 B of token id.
//
// Robustness:
//   * save writes "<path>.tmp" (created exclusively; a leftover of a killed process is overwritten by the next save)
//     then renames it over <path> (MoveFileEx, replace + write-through); by default the data is flushed to the disk
//     before the rename (SessionSaveOpts::durable). On any failure the temporary file is deleted and <path> untouched.
//   * load refuses (returns false with a message, cores untouched) a missing / short / oversized file, a bad magic,
//     version or header CRC, a header whose sizes are absurd or do not add up to the file size (checked arithmetically
//     BEFORE anything proportional to the announced sizes is built), another checkpoint identity, other shapes or
//     cache mode, a row count larger than a core's max_ctx — all of that BEFORE touching any core. A payload piece
//     whose CRC fails is detected while streaming: then every core is reset (gdp_reset / attn_reset: empty state,
//     attn_len 0), so a corrupted file never leaves a half-loaded state behind; with SessionLoadOpts::verify_first the
//     whole file is verified before any core is touched (one more read pass).
//   * streaming: two pinned host buffers of one piece each and an I/O thread (disk I/O overlaps with the GPU copies and
//     the CRC); host memory used = 2 x piece_bytes + the token ids + the extra blob, independent of the context.
//     By default the file is written and read UNBUFFERED (FILE_FLAG_NO_BUFFERING, 4 KB blocks): the OS file cache
//     never holds a second copy of the session (a 1.3 GB buffered save parks 1.3 GB of dirty pages in RAM until the
//     disk has taken them). If the volume refuses unbuffered access the buffered path is used (SessionStats tells).
//   * both functions first wait for ALL queued GPU work (gpu::sync: every stream, not only the caller's).
//   * paths are UTF-8, '/' or '\\', any length (widen_path of src/load/json.h).
// Errors are returned (false + *err), never fatal, except a misuse of the API (core lists with null pointers,
// inconsistent attention lengths in session_save) which die() like the rest of the engine, and a failed VRAM growth
// while importing into progressive caches (attn_import dies like attn_reserve).
#pragma once
#include <string>
#include <vector>

#include "../gpu/attn.h"
#include "../gpu/gdp.h"

namespace nc {

struct Checkpoint;

constexpr u32 SESSION_VERSION = 2;
constexpr int SESSION_MAX_ATT = 64;    // attention cores per session (Nano: 8 + 1 for the MTP head)

struct SessionMeta {
    int pos = 0;                   // tokens fed to the model (= attn_len of every trunk attention core)
    std::vector<i32> tokens;       // exactly pos ids: the tokens fed so far (prompt and generated), in order
    i32 pending = -1;              // last sampled token not fed yet (-1: none)
    bool has_rng = false;          // rng holds the sampler's generator state
    u64 rng[4] = {0, 0, 0, 0};     // Rng::s of src/model/sampler.h (xoshiro256**)
    std::vector<u8> extra;         // opaque bytes for the caller (at most 1 GB)
};

// What the header says (session_peek): enough to build cores of the right kind before session_load.
struct SessionInfo {
    u32 version = 0;
    u64 identity = 0;
    u64 file_bytes = 0;
    int n_gdp = 0;
    gpu::GdpDims gdp{};            // norm_eps is not stored (0)
    u64 gdp_floats = 0;            // gdp_state_floats of one core
    int n_att = 0;
    gpu::AttDims att{};            // idx_eps is not stored (0)
    bool fp8 = false, fp8_query = false;
    gpu::AttCacheLayout layout{};
    int n_ctx = 0;                 // the largest row count of an attention cache (= pos for a trunk core)
    std::vector<int> att_rows;     // rows of every attention core, in list order
    int pos = 0, n_tokens = 0, pending = -1;
    bool has_rng = false;
    u64 extra_bytes = 0;
    u64 created_unix = 0;          // seconds since 1970 (informative)
};

struct SessionSaveOpts {
    size_t piece_bytes = (size_t)16 << 20;   // payload bytes per piece (4 KB .. 1 GB; rounded down to a multiple of 4)
    bool durable = true;                     // FlushFileBuffers before the rename
    bool unbuffered = true;                  // write without the OS file cache (falls back to buffered if refused)
    int aux_att = 0;                         // the LAST aux_att attention cores may hold fewer rows than meta.pos
    long long dbg_fail_after = -1;           // test seam: fail (as a write error) once this many bytes were written
};
struct SessionLoadOpts {
    // the last skip_att attention cores of the file (the MTP head's cache, SessionSaveOpts::aux_att) are verified, not loaded:
    // the file has that many more cores than the list given to session_load
    int skip_att = 0;
    bool verify_first = false;               // verify every CRC before touching a core (one more read pass)
    bool unbuffered = true;                  // read without the OS file cache (falls back to buffered if refused)
    int vocab = 0;                           // > 0: refuse token ids outside 0..vocab-1 (a crafted file; the CRCs find damage)
};

struct SessionStats {
    u64 file_bytes = 0, gdp_bytes = 0, att_bytes = 0;
    double sec = 0;                          // whole call
    double sec_verify = 0;                   // load with verify_first: the verification pass
    double sec_flush = 0;                    // save: FlushFileBuffers + rename
    bool unbuffered = false;                 // the file was really written / read without the OS cache
    double mb_s() const { return sec > 0 ? file_bytes / 1048576.0 / sec : 0; }
};

// Checkpoint identity (layout + content samples, the idea of the tier manager's usage file, src/tier/tier.h): the
// model config, the number and sizes of the shards, every tensor's name / dtype / shape / shard / offset; 3 x 64 KB of
// data of every shard (start of its data, middle, end); and 1 KB from the middle of tensors spread evenly over the
// header order, per dtype: up to 4,096 of each dtype but U8 (Nano: all 1,469 dense weights, norms and scales) and 256
// of the U8 tensors (the packed experts). Sampling the dense tensors one by one is what tells a fine-tune of the same
// architecture apart: its shards have the same sizes and offsets, and its first / middle / last 64 KB can be scale
// tables or experts that the fine-tune did not touch. Nano: ~1,750 positional reads.
u64 session_identity(const Checkpoint& ck);

// File size of a session with these cores when every attention core holds n_ctx rows (what session_save writes then).
u64 session_file_bytes(const std::vector<gpu::GdpCore*>& gdp, const std::vector<gpu::AttCore*>& att, int n_ctx,
                       size_t n_tokens, size_t extra_bytes, size_t piece_bytes = (size_t)16 << 20);

// Saves. Requirements (die() otherwise: API misuse): no null core; meta.tokens.size() == meta.pos; every attention
// core holds exactly meta.pos rows, except the last opts.aux_att ones which may hold fewer (never more).
// Waits for all queued GPU work first. Returns false + *err on an I/O error (disk full, bad directory, ...) or with
// more than SESSION_MAX_ATT attention cores: <path> is then untouched.
bool session_save(const std::string& path, u64 identity, const SessionMeta& meta,
                  const std::vector<gpu::GdpCore*>& gdp, const std::vector<gpu::AttCore*>& att, std::string* err,
                  const SessionSaveOpts& opts = {}, SessionStats* stats = nullptr);

// Reads the header only (validated: magic, version, CRC, sizes, file size). false + *err if it is not a usable
// session file.
bool session_peek(const std::string& path, SessionInfo* info, std::string* err);

// Restores into the given cores (same counts, shapes, cache mode; attn_max_ctx >= the core's saved rows) and fills
// *meta. On success every attention core holds its saved rows (attn_len: meta.pos for the trunk's cores) and the GDP
// cores the saved state. On failure returns false + *err and leaves *meta alone; the cores are untouched when the
// failure is found before streaming (see the header comment), reset otherwise. Waits for all queued GPU work first.
bool session_load(const std::string& path, u64 identity, const std::vector<gpu::GdpCore*>& gdp,
                  const std::vector<gpu::AttCore*>& att, SessionMeta* meta, std::string* err,
                  const SessionLoadOpts& opts = {}, SessionStats* stats = nullptr);

// CRC32C (Castagnoli), hardware instruction; crc32c(0, "123456789", 9) == 0xE3069283. Exposed for the tests.
u32 crc32c(u32 crc, const void* data, size_t n);

} // namespace nc
