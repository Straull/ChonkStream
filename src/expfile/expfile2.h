// expfile2.h — the second derived expert file data/experts2.ncx (docs/EXPFILE.md, "Version 2 file"): every routed
// expert once as a COMPACT record (src/cpu/compact.h), sector-aligned, variable length, with a table that gives the
// offset, length, size class and checksum of every record, and the identity rules of the version-1 file
// (src/expfile/expfile.h: checkpoint identity, layout version and probe, FULL / PARTIAL, completion flag written last).
// The tier manager reads it for its compact RAM arena (src/tier/tier.h "COMPACT ARENA").
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nc::expfile2 {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

constexpr char MAGIC[8] = {'N', 'C', 'E', 'X', 'P', 'R', 'C', '2'};
constexpr u32 FORMAT_VERSION = 2;
constexpr u32 ENDIAN_MARK = 0x01020304u;
constexpr u64 SECTOR = 4096;
constexpr u32 HEADER_BYTES = 4096;
constexpr u32 KIND_FULL = 1, KIND_PARTIAL = 2;
constexpr u32 STATE_BUILDING = 0x4C495542u;      // "BUIL"
constexpr u32 STATE_COMPLETE = 0x504D4F43u;      // "COMP", written last
constexpr u32 HASH_XXH64 = 1;
constexpr u32 ENTRY_DONE = 0x454E4F44u;          // "DONE"
constexpr u32 ENTRY_BYTES = 48;
constexpr u16 REC_COMPACT = 1;                   // the only record kind of layout version 1
constexpr int MAX_CLASSES = 8;

#pragma pack(push, 1)
struct Header {
    char magic[8];             //    0 "NCEXPRC2"
    u32 format_version;        //    8 2
    u32 endian;                //   12 ENDIAN_MARK
    u32 header_bytes;          //   16 4096
    u32 kind;                  //   20 KIND_FULL / KIND_PARTIAL
    u32 state;                 //   24 STATE_BUILDING / STATE_COMPLETE
    u32 layout_version;        //   28 cx::LAYOUT_VERSION of the encoder
    u64 layout_probe;          //   32 compact_probe(): XXH64 of the encoder's output for two fixed synthetic records
    u64 ident_full;            //   40 checkpoint identity with its content part (as in version 1)
    u64 ident_layout;          //   48 the same without the content part
    u32 n_ord;                 //   56 29 (28 trunk ordinals + the MTP head)
    u32 n_trunk_ord;           //   60 28
    u32 n_experts;             //   64 512
    u32 latent;                //   68 768
    u32 hidden;                //   72 4096
    u32 hash_algo;             //   76 HASH_XXH64
    u64 raw_record_bytes;      //   80 3,342,336: the record the compact one replaces
    u64 n_records;             //   88 14,848 (FULL: n_ord * n_experts, index = global id)
    u64 table_offset;          //   96 4096
    u32 entry_bytes;           //  104 48
    u32 n_classes;             //  108 size classes in class_bytes (1 .. 8), set at completion
    u64 data_offset;           //  112 round_up(4096 + 48 n, 1 MiB): first record
    u64 file_bytes;            //  120 end of the last record (sector multiple); 0 until complete
    u64 table_hash;            //  128 XXH64 of the n x 48 table bytes; 0 until complete
    u64 complete_time;         //  136 Unix time of completion
    u64 n_scale255;            //  144 scale bytes equal to 255 in the source records (must be 0)
    u64 source_header_hash;    //  152 header_hash of the version-1 file the records were encoded from
    u64 source_table_hash;     //  160 table_hash of that file
    u64 total_record_bytes;    //  168 sum of the record lengths
    u64 class_bytes[MAX_CLASSES];   //  176 ascending slot sizes (multiples of 4096); the last one holds every record
    u64 class_count[MAX_CLASSES];   //  240 records per class
    char tool[96];             //  304 builder id
    u8 reserved[4088 - 400];   //  400 zeros
    u64 header_hash;           // 4088 XXH64 of bytes [0, 4088)
};
struct Entry {
    u64 offset;                //  0 absolute file offset of the record (sector multiple)
    u32 length;                //  8 record bytes (multiple of 64; cx::Header::total_bytes); a read covers round_sector(length)
    u32 g;                     // 12 global expert id (== index in a FULL file)
    u64 hash;                  // 16 XXH64 of the `length` bytes
    u32 n_live;                // 24 live hidden units
    u16 size_class;            // 28 index into class_bytes (set at completion)
    u16 rec_kind;              // 30 REC_COMPACT
    u32 state;                 // 32 ENTRY_DONE or 0
    u32 reserved;              // 36 0
    u64 check;                 // 40 XXH64 of bytes [0, 40)
};
#pragma pack(pop)
static_assert(sizeof(Header) == HEADER_BYTES, "header = one sector");
static_assert(sizeof(Entry) == ENTRY_BYTES, "entry = 48 bytes");

u64 header_hash(const Header& h);
u64 entry_check(const Entry& e);
u64 data_offset_for(u64 n_records);
inline u64 round_sector(u64 n) { return (n + SECTOR - 1) & ~(SECTOR - 1); }
// The encoder probe: XXH64 of cx::encode() of two fixed synthetic raw records (pseudo-random codes, scale bytes in
// 112..123 and in {120, 121}, dead units with zero codes of both signs). Equal probes <=> the encoder writes the same
// bytes for those inputs.
u64 compact_probe();
// Size classes: the k ascending slot sizes (multiples of 4096, the last = the largest size) minimising the sum over the
// records of their class size (exact dynamic programme over the distinct sizes). Returns the classes.
std::vector<u64> best_classes(const std::vector<u64>& sizes, int k);

struct Expect {
    u64 ident = 0;
    bool ident_has_content = true;
    u32 n_ord = 0, n_experts = 0, latent = 0, hidden = 0;
    u64 raw_record_bytes = 0;
    u32 layout_version = 0;
    u64 layout_probe = 0;
    bool allow_partial = false;      // tools and tests only: accept a PARTIAL file (records 0 .. n_records-1)
};

class File {
  public:
    File() = default;
    ~File();
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    // Opens unbuffered (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, FILE_SHARE_READ) and checks, in order: header
    // readable, magic, byte order, format version, header size, header hash, kind FULL, layout version, encoder probe,
    // identity, geometry, state COMPLETE, file size, table hash, every entry (DONE, check, g == index, kind, offsets
    // contiguous from data_offset in index order, length a multiple of 64 within the largest possible record, size
    // class valid and large enough), n_scale255 == 0, the class table and the total. Does NOT read the records.
    bool open(const std::string& path, const Expect& want, std::string* why);
    void close();
    bool is_open() const { return h_ != nullptr; }
    void* handle() const { return h_; }
    const Header& header() const { return hd_; }
    const Entry& entry(int g) const { return table_[(size_t)g]; }
    u64 offset(int g) const { return table_[(size_t)g].offset; }
    u32 read_bytes(int g) const { return (u32)round_sector(table_[(size_t)g].length); }
    // XXH64 of a record after its read against the table, and cx::validate.
    bool check(int g, const u8* record, std::string* why = nullptr) const;
    // Reads the first, the last and n_random pseudo-random records and checks each (check()).
    bool spot_check(int n_random, u64 seed, std::string* why) const;

  private:
    void* h_ = nullptr;
    Header hd_{};
    std::vector<Entry> table_;
};

} // namespace nc::expfile2
