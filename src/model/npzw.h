// npzw.h — NPZ writer and the per-row statistics of `nc score` (its score.npz archive: see the usage text of nc score).
//
// NpzWriter: a ZIP archive of STORED (uncompressed) members "<name>.npy", NPY format version 1.0 (header padded to a
// multiple of 64 bytes, as numpy writes it), CRC-32 IEEE 802.3 (the ZIP polynomial 0xEDB88320; NOT the CRC32C of
// session.h). ZIP64 extensions are used for a member whose size or offset reaches 0xFFFFFFFF (and for the archive
// end records when needed), or for every member with force_zip64 (tests). A member is either given whole (add) or
// streamed (begin / write / end: its size is known from the shape, its CRC is patched into the local header at end(),
// so the file must be seekable). The archive is written to "<path>.tmp" and renamed over <path> by close(); on any
// I/O error the temporary file is deleted and the error returned (never fatal). Readable by numpy.load / zipfile.
//
// score_row: statistics of one fp32 logits row, computed in double from the row as given:
//   m = max, s = sum exp(l - m), logsumexp = m + log(s),
//   entropy = log(s) - (sum exp(l - m) (l - m)) / s   (= -sum p log p),
//   logprob_target = l[target] - logsumexp, min_logprob = min(l) - logsumexp,
//   top-K ids: descending logit, ascending id among equal logits (also at the cut), with their fp32 logits.
// Returns false (nothing else defined) if the row holds a non-finite value.
#pragma once
#include <cstdio>
#include <string>
#include <vector>

#include "../common/base.h"

namespace nc {

u32 crc32_ieee(u32 crc, const void* data, size_t n);     // crc32_ieee(0, "123456789", 9) == 0xCBF43926

class NpzWriter {
  public:
    NpzWriter() = default;
    ~NpzWriter();                                        // an archive not closed is discarded (temporary file deleted)
    NpzWriter(const NpzWriter&) = delete;
    NpzWriter& operator=(const NpzWriter&) = delete;

    bool force_zip64 = false;

    bool open(const std::string& path, std::string* err);
    // descr: numpy dtype string ("<f4", "<f8", "<i4"); shape: the array shape (C order); bytes must equal its size.
    bool add(const std::string& name, const char* descr, const std::vector<u64>& shape, const void* data, size_t bytes);
    bool begin(const std::string& name, const char* descr, const std::vector<u64>& shape);
    bool write(const void* data, size_t bytes);
    bool end();
    bool close();                                        // central directory, rename; false + error() on failure
    const std::string& error() const { return err_; }

  private:
    struct Entry { std::string name; u32 crc = 0; u64 size = 0, offset = 0; bool z64 = false; };
    bool fail(const std::string& e);
    bool put(const void* p, size_t n);
    static size_t itemsize(const char* descr);
    std::string path_, tmp_, err_;
    FILE* f_ = nullptr;
    std::vector<Entry> entries_;
    bool open_member_ = false;
    u64 member_left_ = 0;
    u32 member_crc_ = 0;
    u64 pos_ = 0;
};

struct RowStats {
    double logsumexp = 0, entropy = 0, logprob_target = 0, min_logprob = 0;
};
bool score_row(const f32* logits, int V, int target, int K, i32* topk_ids, f32* topk_logits, RowStats* out);

} // namespace nc
