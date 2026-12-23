// img_decode.h — image decoding (base64, data URLs, WIC on Windows) and Pixtral preprocessing.
// Platform-specific decoding (Windows Imaging Component) is isolated in img_decode.cpp under #ifdef _WIN32 so a
// future Linux port can drop in a portable decoder without changing any caller.
#pragma once
#include <string>
#include <string_view>
#include <vector>

#include "../common/base.h"
#include "../load/config.h"

namespace nc::vision {

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<u8> rgb;       // row-major [height][width][3], values 0..255
};

struct PreprocessedImage {
    int width = 0, height = 0;           // resized pixel dimensions (multiples of patch_size * merge_size)
    int grid_h = 0, grid_w = 0;          // patch grid dimensions (height / patch_size, width / patch_size)
    int merged_h = 0, merged_w = 0;      // post-patch-merger grid (grid_h / merge_size, grid_w / merge_size)
    std::vector<f32> chw;                // [3][height][width] CLIP-normalized fp32
    int num_patches() const { return grid_h * grid_w; }
    int num_merged_tokens() const { return merged_h * merged_w; }
};

// Standard Base64 decoder (ignores ASCII whitespace; validates alphabet and padding).
bool base64_decode(std::string_view in, std::vector<u8>& out, std::string* err = nullptr);

// Parses "data:<mime>;base64,<payload>" (or rejects non-base64 / malformed data URLs).
bool parse_data_url(std::string_view url, std::string& mime, std::vector<u8>& bytes, std::string* err = nullptr);

// Container allow-list: true when the bytes start like a PNG, JPEG, GIF, BMP or WebP file (and a PNG holds its
// IEND chunk). decode_image_bytes() checks this first and then uses only that container's WIC decoder.
bool image_container_ok(const u8* data, size_t len, std::string* err = nullptr);

// Decodes PNG / JPEG / BMP / GIF / WebP bytes into RGB8 (transparent pixels composited over white).
// A JPEG or WebP that says how the camera was held (EXIF orientation) is turned upright, as a browser shows it.
// Guards against decompression bombs (dimensions > 16384 or > 64 MP).
bool decode_image_bytes(const u8* data, size_t len, RgbImage& out, std::string* err = nullptr);

// Pixtral aspect-preserving target dimensions: <= max_size on both sides, multiples of patch_size * merge_size.
void pixtral_target_size(int src_w, int src_h, int patch_size, int merge_size, int max_size, int& out_w, int& out_h);

// Resizes (Catmull-Rom bicubic with area pre-downscale for >2x reductions) and applies CLIP RGB normalization.
PreprocessedImage preprocess_pixtral(const RgbImage& img, const VisionConfig& cfg);

// FNV-1a 64-bit content hash (for image embedding cache and multimodal prefix-cache keys).
u64 content_hash64(const void* data, size_t len);

} // namespace nc::vision
