// npz.h — reader for the .npz files written by numpy.savez (uncompressed): a ZIP archive of STORED "<key>.npy"
// members, each a .npy v1/v2/v3 file. Supports little-endian float32 / float64 / int32 / int64 / uint8 arrays in C
// order, ZIP64 archives, and reads arrays (or row ranges) on demand so that a large dump never sits in memory.
// Anything else (compression, Fortran order, other dtypes) dies with a precise message.
#pragma once
#include <map>
#include <string>
#include <vector>

#include "../common/base.h"

namespace nc {

struct NpzArray {
    std::string descr;            // "<f4", "<f8", "<i4", "<i8", "|u1"
    std::vector<i64> shape;
    u64 data_offset = 0;          // absolute file offset of the first element
    int item = 0;                 // bytes per element
    i64 numel() const { i64 n = 1; for (i64 d : shape) n *= d; return n; }
    i64 row_elems() const { i64 n = 1; for (size_t i = 1; i < shape.size(); i++) n *= shape[i]; return n; }   // elements per index of axis 0
    bool is_float() const { return descr[1] == 'f'; }
};

class Npz {
  public:
    explicit Npz(const std::string& path);        // dies if the file is not a readable .npz
    ~Npz();
    Npz(const Npz&) = delete;
    Npz& operator=(const Npz&) = delete;

    bool has(const std::string& key) const { return arrays_.count(key) != 0; }
    const NpzArray& info(const std::string& key) const;                 // dies if missing
    std::vector<std::string> keys() const;

    // Elements [first, first + count) of the flattened array, converted to the requested type. Float arrays convert to
    // f32 (f64 is rounded); integer arrays convert to i64. Asking floats from an integer array (or the reverse) dies.
    std::vector<f32> read_f32(const std::string& key, i64 first = 0, i64 count = -1) const;
    std::vector<i64> read_int(const std::string& key, i64 first = 0, i64 count = -1) const;
    // Row t along axis 0 (shape[1:] flattened).
    std::vector<f32> row_f32(const std::string& key, i64 t) const;
    std::vector<i64> row_int(const std::string& key, i64 t) const;

  private:
    void read_raw(const NpzArray& a, const std::string& key, i64 first, i64 count, std::vector<u8>& buf) const;
    std::string path_;
    FILE* f_ = nullptr;
    std::map<std::string, NpzArray> arrays_;
};

} // namespace nc
