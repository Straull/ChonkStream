// expfile.h — the derived expert-record file data/experts.ncx (docs/EXPFILE.md): format constants, the reader the
// tier manager opens, and helpers shared with the build tool (tools/expfile) and the test (tests/t_expfile.cpp).
//
// One record per routed expert, in the CPU kernel's record layout (the output of CpuExperts::to_record, ek layout of
// src/cpu/expert_kernel.h), at a sector-aligned offset: a miss becomes ONE unbuffered read of 816 sectors straight into
// the RAM arena slot, with no staging buffer and no conversion.
//
// Include paths: this header includes nothing from the engine; expfile.cpp includes "cpu/cpuexp.h", "load/ckpt.h" and
// "load/dense.h" through the -I root (src).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nc {
struct CpuExperts;
struct Checkpoint;
}

namespace nc::expfile {

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;

// ---- format constants (docs/EXPFILE.md §2) ---------------------------------------------------------------------
constexpr char MAGIC[8] = {'N', 'C', 'E', 'X', 'P', 'R', 'E', 'C'};
constexpr u32 FORMAT_VERSION = 1;
constexpr u32 ENDIAN_MARK = 0x01020304u;          // stored little-endian: bytes 04 03 02 01
constexpr u64 SECTOR = 4096;
constexpr u32 HEADER_BYTES = 4096;
constexpr u32 KIND_FULL = 1;                      // every routed expert of the checkpoint, record index = global id
constexpr u32 KIND_PARTIAL = 2;                   // a test file with a subset (refused by the engine reader)
constexpr u32 STATE_BUILDING = 0x4C495542u;       // bytes "BUIL": created, records being written
constexpr u32 STATE_COMPLETE = 0x504D4F43u;       // bytes "COMP": written LAST, after every record and the table are durable
constexpr u32 HASH_XXH64 = 1;                     // per-record checksum: XXH64, seed 0
constexpr u32 ENTRY_DONE = 0x454E4F44u;           // "DONE": the record and its checksum are on the disk
constexpr u32 ENTRY_BYTES = 32;

// RECORD LAYOUT VERSION: the version of CpuExperts::to_record's output layout (src/cpu/expert_kernel.h "IN-RAM EXPERT
// RECORD"). It MUST be incremented whenever that layout changes; an engine whose value differs refuses the file and
// reads the shards. The layout-probe hash (below) catches a change mechanically even if this constant is forgotten.
// Version 1 = the layout of src/cpu/expert_kernel.h ("IN-RAM EXPERT RECORD"): W1 = 256 row groups x 6 quads of 1088 B, W2 = 128 column
// blocks of 13056 B (768 scale bytes + 32 columns x 384 B), 3,342,336 bytes.
constexpr u32 RECORD_LAYOUT_VERSION = 1;

#pragma pack(push, 1)
struct Header {                       // sector 0, little-endian; every field at its natural alignment
    char magic[8];                    //   0  "NCEXPREC"
    u32 format_version;               //   8  FORMAT_VERSION
    u32 endian;                       //  12  ENDIAN_MARK
    u32 header_bytes;                 //  16  4096
    u32 kind;                         //  20  KIND_FULL / KIND_PARTIAL
    u32 state;                        //  24  STATE_BUILDING / STATE_COMPLETE
    u32 layout_version;               //  28  RECORD_LAYOUT_VERSION of the builder
    u64 layout_probe;                 //  32  XXH64(to_record(probe canonical record)) of the builder
    u64 ident_full;                   //  40  checkpoint identity with the content part (tier.cpp ident after add_content_identity)
    u64 ident_layout;                 //  48  checkpoint identity without the content part (tier.cpp ident after the constructor)
    u32 n_ord;                        //  56  MoE ordinals in the file (29 = 28 trunk + the MTP head)
    u32 n_trunk_ord;                  //  60  cfg.n_moe (28); ordinal n_trunk_ord is the MTP block when n_ord > n_trunk_ord
    u32 n_experts;                    //  64  routed experts per ordinal (512)
    u32 latent;                       //  68  768
    u32 hidden;                       //  72  4096
    u32 hash_algo;                    //  76  HASH_XXH64
    u64 record_bytes;                 //  80  3,342,336
    u64 record_stride;                //  88  record_bytes rounded up to SECTOR (= record_bytes for Nano)
    u64 n_records;                    //  96  14,848 (full: n_ord * n_experts)
    u64 table_offset;                 // 104  4096
    u32 entry_bytes;                  // 112  32
    u32 reserved0;                    // 116
    u64 data_offset;                  // 120  1 MiB: first record
    u64 file_bytes;                   // 128  data_offset + n_records * record_stride
    u64 table_hash;                   // 136  XXH64 of the table bytes [table_offset, table_offset + n_records*32); 0 until complete
    u64 complete_time;                // 144  Unix time of completion (0 until complete)
    u64 n_scale255;                   // 152  scale bytes equal to 255 over all records (to_record's count)
    char tool[96];                    // 160  builder id, NUL-terminated
    u8 reserved[4088 - 256];          // 256  zeros
    u64 header_hash;                  // 4088 XXH64 of bytes [0, 4088)
};
struct Entry {                        // table entry i describes record i
    u64 hash;                         // XXH64 (seed 0) of the record_bytes bytes of record i
    u32 g;                            // global expert id = ordinal * n_experts + expert (== i in a full file)
    u32 n255;                         // scale bytes equal to 255 in this expert (to_record's return value)
    u32 state;                        // ENTRY_DONE, or 0 = not written yet
    u32 reserved;                     // 0
    u64 check;                        // XXH64 of the 24 bytes above (detects a torn or foreign entry)
};
#pragma pack(pop)
static_assert(sizeof(Header) == HEADER_BYTES, "header = one sector");
static_assert(sizeof(Entry) == ENTRY_BYTES, "entry = 32 bytes");

// ---- shared helpers -----------------------------------------------------------------------------------------------
u64 xxh64(const void* data, size_t n, u64 seed = 0);
u64 header_hash(const Header& h);                 // XXH64 of bytes [0, 4088)
u64 entry_check(const Entry& e);                  // XXH64 of bytes [0, 24)
u64 data_offset_for(u64 n_records);               // round_up(4096 + 32 n, 1 MiB)
u64 round_sector(u64 n);

// The layout probe: a fixed pseudo-random canonical record (splitmix64 stream, seed "NCXPROBE"), converted with the
// caller's to_record, hashed. Equal probe hashes <=> the converter produces the same layout (and the same bytes) for
// that input. The record is record_bytes long (3,342,336 for Nano).
void make_probe_canonical(u8* dst, size_t n);
u64 layout_probe(const CpuExperts& cpu);          // allocates 2 records temporarily

// Checkpoint identity, exactly as the tier manager computes it (a replica of src/tier/tier.cpp's own: the layout part,
// and add_content_identity for the content part, which reads experts 0, n/2, n-1 of ordinal 0
// through unbuffered reads). n_ord_all = cfg.n_moe + has_mtp. For tools and tests; the engine passes its own I.ident.
struct Identity { u64 layout = 0, full = 0; };
Identity checkpoint_identity(const Checkpoint& ck);

// ---- the reader -------------------------------------------------------------------------------------------------
struct Expect {
    u64 ident = 0;                    // the caller's checkpoint identity
    bool ident_has_content = true;    // true: compared with ident_full (recommended); false: with ident_layout
    u32 n_ord = 0;                    // ordinals the caller may request (<= the file's n_ord): 28 trunk or 29 with MTP
    u32 n_experts = 0, latent = 0, hidden = 0;
    u64 record_bytes = 0;
    u32 layout_version = RECORD_LAYOUT_VERSION;
    u64 layout_probe = 0;             // layout_probe(cpu) of the caller's converter
};

class File {
  public:
    File() = default;
    ~File();
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    // Opens `path` with FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED (GENERIC_READ, FILE_SHARE_READ) and validates it.
    // On any mismatch returns false, closes the handle and sets *why (the caller then reads the shards). Checks, in
    // order: the file opens; header sector readable; magic; endianness; format version; header hash; kind == FULL;
    // record layout version; layout probe; identity; geometry (n_ord >= expected, n_experts, latent, hidden,
    // record_bytes, stride, n_records, offsets); state == COMPLETE; file size == file_bytes (truncation); table hash;
    // every entry DONE, with entry_check ok and g == index; n255 == 0 for every record (a record with a 255 scale byte
    // is refused as a whole, like the engine refuses such an expert) and n_scale255 == 0 in the header.
    // NOT checked: the record data itself (see spot_check and check below).
    bool open(const std::string& path, const Expect& want, std::string* why);
    void close();
    bool is_open() const { return h_ != nullptr; }

    // The handle (a Windows HANDLE), ready to be bound to an I/O completion port. Reads must be sector-aligned:
    // offset(), read_bytes() and a page-aligned destination satisfy this.
    void* handle() const { return h_; }
    u64 offset(int ord, int e) const { return hd_.data_offset + ((u64)ord * hd_.n_experts + (u64)e) * hd_.record_stride; }
    u64 offset_g(int g) const { return hd_.data_offset + (u64)g * hd_.record_stride; }
    u32 read_bytes() const { return (u32)hd_.record_stride; }        // bytes to read per record (816 sectors)
    // Optional integrity check of a record after its read: XXH64 of record_bytes bytes against the table.
    // Measured (a benchmark of 240 records, one core, the record just read and therefore in the CPU
    // cache): median 0.14-0.16 ms, p90 0.22-0.28 ms. That is as much as the conversion the file saves (0.14-0.16 ms):
    // on the critical path of a miss it cancels the gain.
    bool check(int g, const u8* record) const;
    // open() validates the header and the table but never reads a record (49.6 GB): a file whose head is
    // intact and whose record data is not (a copy that was interrupted after the size was set, a zeroed or overwritten
    // region) OPENS. spot_check reads the first record, the last record and n_random pseudo-random ones (synchronously,
    // through this handle, into a temporary page-aligned buffer; works whether or not the handle is bound to a
    // completion port) and checks each against its stored checksum (measured: 8 records in 7.6 ms). It catches a file whose
    // tail or large regions are damaged; it does NOT replace `xf_expfile verify --checksums` (8 s): one damaged record
    // among 14,848 is found with probability (n_random + 2) / 14,848. Returns false and sets *why on a read error or a
    // mismatch; the caller then closes the file and reads the shards.
    bool spot_check(int n_random, u64 seed, std::string* why) const;
    u64 stored_hash(int g) const { return table_[(size_t)g].hash; }
    const Header& header() const { return hd_; }

  private:
    void* h_ = nullptr;
    Header hd_{};
    std::vector<Entry> table_;
};

// Writes a COMPLETE, FULL file for `ck`: every routed expert of its cfg.n_moe + has_mtp ordinals, converted by
// `cpu`'s to_record, with the header, table and checksums of §2 (the same format the build tool writes; tool id "nc
// write_full"). Meant for tests and small checkpoints: one expert at a time through Checkpoint::read_bytes, unbuffered
// write-through writes, the head (header with state COMPLETE + table) written LAST. A record with a scale byte equal to
// 255 is written and counted (the reader then refuses the file, as it must). Returns false and sets *why on an error;
// the file is then left incomplete (state BUILDING), never taken for a finished one.
bool write_full(const Checkpoint& ck, const CpuExperts& cpu, const std::string& path, std::string* why);

// Low-level helpers (tool and test): synchronous unbuffered positional read / write on a handle opened with
// FILE_FLAG_OVERLAPPED (an event is used per call). dst/src page-aligned, off and n sector multiples.
bool read_at(void* h, u64 off, void* dst, u32 n, u32* got = nullptr);
bool write_at(void* h, u64 off, const void* src, u32 n);

} // namespace nc::expfile
