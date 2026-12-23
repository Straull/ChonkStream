// img_decode.cpp — see img_decode.h.
#include "img_decode.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#endif

namespace nc::vision {

// ================================================================================================ content hash
u64 content_hash64(const void* data, size_t len) {
    const u8* p = (const u8*)data;
    u64 h = 14695981039346656037ull;
    for (size_t i = 0; i < len; i++) {
        h ^= (u64)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// ================================================================================================ base64 & data URLs
bool base64_decode(std::string_view in, std::vector<u8>& out, std::string* err) {
    static const signed char kLut[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-2,-2,-1,-1,-2,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63, 52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-3,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14, 15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40, 41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((in.size() * 3) / 4);
    u32 acc = 0;
    int bits = 0;
    int pad = 0;
    for (size_t i = 0; i < in.size(); i++) {
        const signed char v = kLut[(u8)in[i]];
        if (v == -2) continue;            // whitespace
        if (v == -3) {                    // '='
            pad++;
            if (pad > 2) { if (err) *err = "invalid base64 padding"; return false; }
            continue;
        }
        if (v < 0 || pad > 0) {
            if (err) *err = "invalid character in base64 payload";
            return false;
        }
        acc = (acc << 6) | (u32)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((u8)((acc >> bits) & 0xFF));
        }
    }
    if (bits >= 6) {
        if (err) *err = "truncated base64 payload";
        return false;
    }
    return true;
}

bool parse_data_url(std::string_view url, std::string& mime, std::vector<u8>& bytes, std::string* err) {
    if (url.size() < 5 || url.substr(0, 5) != "data:") {
        if (err) *err = "image URL must be a base64 data: URL (remote HTTP image URLs are not fetched for privacy)";
        return false;
    }
    size_t comma = url.find(',');
    if (comma == std::string_view::npos) {
        if (err) *err = "malformed data: URL (missing comma)";
        return false;
    }
    std::string_view meta = url.substr(5, comma - 5);
    size_t semi = meta.find(';');
    if (semi == std::string_view::npos || meta.substr(semi) != ";base64") {
        if (err) *err = "data: URL must use ;base64 encoding";
        return false;
    }
    mime = std::string(meta.substr(0, semi));
    if (mime.compare(0, 6, "image/") != 0) {
        if (err) *err = "data: URL MIME type must start with image/";
        return false;
    }
    std::string_view payload = url.substr(comma + 1);
    if (payload.empty()) {
        if (err) *err = "empty image data: URL payload";
        return false;
    }
    return base64_decode(payload, bytes, err);
}

// ================================================================================================ platform decode
#ifdef _WIN32
namespace {
template <class T> struct ComPtr {
    T* p = nullptr;
    ~ComPtr() { if (p) p->Release(); }
    T** put() { if (p) { p->Release(); p = nullptr; } return &p; }
    T* operator->() const { return p; }
    explicit operator bool() const { return p != nullptr; }
};
} // namespace

namespace {
// Container allow-list: the image is sniffed from its first bytes and decoded only by the WIC codec of that container
// (PNG, JPEG, GIF, BMP, WebP: the store's image list), never by whatever other codec happens to be installed.
// Own GUID constants (the values of wincodec.h), so no INITGUID / uuid library is needed.
const GUID kFmtPng  = {0x1b7cfaf4, 0x713f, 0x473c, {0xbb, 0xcd, 0x61, 0x37, 0x42, 0x5f, 0xae, 0xaf}};
const GUID kFmtJpeg = {0x19e4a5aa, 0x5662, 0x4fc5, {0xa0, 0xc0, 0x17, 0x58, 0x02, 0x8e, 0x10, 0x57}};
const GUID kFmtGif  = {0x1f8a5601, 0x7d4d, 0x4cbd, {0x9c, 0x82, 0x1b, 0xc8, 0xd4, 0xee, 0xb9, 0xa5}};
const GUID kFmtBmp  = {0x0af1d87e, 0xfcfe, 0x4188, {0xbd, 0xeb, 0xa7, 0x90, 0x64, 0x71, 0xcb, 0xe3}};
const GUID kFmtWebp = {0xe094b0e2, 0x67f2, 0x45b3, {0xb0, 0xea, 0x11, 0x53, 0x37, 0xca, 0x7c, 0xf3}};
const GUID* sniff_container(const u8* d, size_t n, const char** name) {
    if (n >= 8 && memcmp(d, "\x89PNG\r\n\x1a\n", 8) == 0) { *name = "PNG"; return &kFmtPng; }
    if (n >= 3 && d[0] == 0xFF && d[1] == 0xD8 && d[2] == 0xFF) { *name = "JPEG"; return &kFmtJpeg; }
    if (n >= 6 && (memcmp(d, "GIF87a", 6) == 0 || memcmp(d, "GIF89a", 6) == 0)) { *name = "GIF"; return &kFmtGif; }
    if (n >= 14 && d[0] == 'B' && d[1] == 'M') { *name = "BMP"; return &kFmtBmp; }
    if (n >= 12 && memcmp(d, "RIFF", 4) == 0 && memcmp(d + 8, "WEBP", 4) == 0) { *name = "WebP"; return &kFmtWebp; }
    return nullptr;
}
// A PNG must hold its IEND chunk (a truncated upload is refused instead of being decoded with a grey tail). What some programs
// leave behind it is no part of the picture.
bool png_complete(const u8* d, size_t n) {
    for (size_t p = 8; p + 12 <= n;) {                       // length, type, data, checksum
        const size_t len = (size_t)d[p] << 24 | (size_t)d[p + 1] << 16 | (size_t)d[p + 2] << 8 | d[p + 3];
        if (memcmp(d + p + 4, "IEND", 4) == 0) return len == 0;
        if (len > n - p - 12) return false;
        p += 12 + len;
    }
    return false;
}
// How a camera was held: the EXIF orientation of a JPEG or WebP picture (1 = upright, or nothing is said). Browsers show the
// picture turned that way, WIC does not turn it.
int orientation_of(IWICBitmapFrameDecode* frame) {
    ComPtr<IWICMetadataQueryReader> q;
    if (FAILED(frame->GetMetadataQueryReader(q.put())) || !q) return 1;
    int o = 1;
    for (const wchar_t* name : {L"/app1/ifd/{ushort=274}", L"/ifd/{ushort=274}"}) {
        PROPVARIANT v;
        PropVariantInit(&v);
        const bool found = SUCCEEDED(q->GetMetadataByName(name, &v)) && v.vt == VT_UI2;
        if (found) o = v.uiVal;
        PropVariantClear(&v);
        if (found) break;
    }
    return o >= 1 && o <= 8 ? o : 1;
}
// Turns the picture so that it is seen upright.
void turn_upright(RgbImage& m, int o) {
    if (o < 2) return;
    const int w = m.width, h = m.height, W = o >= 5 ? h : w, H = o >= 5 ? w : h;
    std::vector<u8> t(m.rgb.size());
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const int a = o >= 5 ? y : x, b = o >= 5 ? x : y;
            const int sx = o == 2 || o == 3 || o == 7 || o == 8 ? w - 1 - a : a, sy = o == 3 || o == 4 || o == 6 || o == 7 ? h - 1 - b : b;
            memcpy(&t[((size_t)y * W + x) * 3], &m.rgb[((size_t)sy * w + sx) * 3], 3);
        }
    m.rgb.swap(t);
    m.width = W;
    m.height = H;
}
} // namespace

bool image_container_ok(const u8* data, size_t len, std::string* err) {
    const char* name = nullptr;
    if (!data || !sniff_container(data, len, &name)) {
        if (err) *err = "unsupported image format (accepted: PNG, JPEG, GIF, BMP, WebP)";
        return false;
    }
    if (name && strcmp(name, "PNG") == 0 && !png_complete(data, len)) {
        if (err) *err = "truncated PNG image (no IEND chunk)";
        return false;
    }
    return true;
}

bool decode_image_bytes(const u8* data, size_t len, RgbImage& out, std::string* err) {
    auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
    if (!data || len == 0) return fail("empty image data");
    if (len > (size_t)128 * 1024 * 1024) return fail("encoded image exceeds 128 MB limit");
    if (!image_container_ok(data, len, err)) return false;
    const char* cname = nullptr;
    const GUID* container = sniff_container(data, len, &cname);

    HRESULT hr_co = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool did_init = SUCCEEDED(hr_co);
    if (FAILED(hr_co) && hr_co != RPC_E_CHANGED_MODE)
        return fail("COM initialization failed for image decoding");
    struct CoGuard { bool on; ~CoGuard() { if (on) CoUninitialize(); } } cg{did_init};

    ComPtr<IWICImagingFactory> factory;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_IWICImagingFactory, (void**)factory.put());
    if (FAILED(hr)) return fail("failed to create Windows Imaging Component factory");

    ComPtr<IWICStream> stream;
    hr = factory->CreateStream(stream.put());
    if (FAILED(hr)) return fail("WIC CreateStream failed");
    hr = stream->InitializeFromMemory(const_cast<BYTE*>(data), (DWORD)len);
    if (FAILED(hr)) return fail("WIC InitializeFromMemory failed");

    ComPtr<IWICBitmapDecoder> decoder;
    hr = factory->CreateDecoder(*container, nullptr, decoder.put());
    if (FAILED(hr)) return fail(std::string("no ") + cname + " decoder is installed");
    hr = decoder->Initialize(stream.p, WICDecodeMetadataCacheOnDemand);
    if (FAILED(hr)) return fail(std::string("corrupted ") + cname + " image");

    ComPtr<IWICBitmapFrameDecode> frame;
    hr = decoder->GetFrame(0, frame.put());
    if (FAILED(hr)) return fail("failed to decode image frame");

    UINT w = 0, h = 0;
    hr = frame->GetSize(&w, &h);
    if (FAILED(hr) || w == 0 || h == 0) return fail("image has invalid dimensions");
    if (w > 16384 || h > 16384 || (u64)w * (u64)h > 64ull * 1024 * 1024)
        return fail("image dimensions exceed safety limit (16384 px / 64 MP)");

    ComPtr<IWICFormatConverter> conv;
    hr = factory->CreateFormatConverter(conv.put());
    if (FAILED(hr)) return fail("WIC CreateFormatConverter failed");

    // Convert to straight 32-bit RGBA so alpha channels composite cleanly over white.
    hr = conv->Initialize(frame.p, GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0.0,
                          WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) return fail("WIC pixel format conversion failed");

    const u64 npix = (u64)w * (u64)h;
    std::vector<u8> rgba((size_t)(npix * 4));
    hr = conv->CopyPixels(nullptr, w * 4, (UINT)rgba.size(), rgba.data());
    if (FAILED(hr)) return fail("WIC CopyPixels failed");

    out.width = (int)w;
    out.height = (int)h;
    out.rgb.resize((size_t)(npix * 3));
    for (u64 i = 0; i < npix; i++) {
        const u32 r = rgba[(size_t)(i * 4 + 0)];
        const u32 g = rgba[(size_t)(i * 4 + 1)];
        const u32 b = rgba[(size_t)(i * 4 + 2)];
        const u32 a = rgba[(size_t)(i * 4 + 3)];
        if (a == 255) {
            out.rgb[(size_t)(i * 3 + 0)] = (u8)r;
            out.rgb[(size_t)(i * 3 + 1)] = (u8)g;
            out.rgb[(size_t)(i * 3 + 2)] = (u8)b;
        } else {
            const u32 inv = 255 - a;
            out.rgb[(size_t)(i * 3 + 0)] = (u8)((r * a + 255 * inv + 127) / 255);
            out.rgb[(size_t)(i * 3 + 1)] = (u8)((g * a + 255 * inv + 127) / 255);
            out.rgb[(size_t)(i * 3 + 2)] = (u8)((b * a + 255 * inv + 127) / 255);
        }
    }
    if (container == &kFmtJpeg || container == &kFmtWebp) turn_upright(out, orientation_of(frame.p));
    return true;
}
#else
bool image_container_ok(const u8*, size_t, std::string* err) {
    if (err) *err = "image decoding is only implemented on Windows (WIC) in this build";
    return false;
}
bool decode_image_bytes(const u8*, size_t, RgbImage&, std::string* err) {
    if (err) *err = "image decoding is only implemented on Windows (WIC) in this build";
    return false;
}
#endif

// ================================================================================================ Pixtral preprocessing
void pixtral_target_size(int src_w, int src_h, int patch_size, int merge_size, int max_size, int& out_w, int& out_h) {
    const int mult = std::max(1, patch_size * merge_size);
    const int cap = std::max(mult, (max_size / mult) * mult);
    double w = std::max(1, src_w);
    double h = std::max(1, src_h);
    if (w > (double)cap || h > (double)cap) {
        const double scale = (double)cap / std::max(w, h);
        w *= scale;
        h *= scale;
    }
    // Round up to a multiple of patch_size * merge_size, clamped to [mult, cap]
    auto round_mult = [&](double v) {
        int r = (int)std::ceil(v / (double)mult) * mult;
        return std::max(mult, std::min(cap, r));
    };
    out_w = round_mult(w);
    out_h = round_mult(h);
}

namespace {
// Keys / Catmull-Rom cubic kernel (a = -0.5), matching PIL's BICUBIC filter closely.
inline f32 cubic_weight(f32 x) {
    x = std::fabs(x);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

// Separable antialiased bicubic resize (RGB8 -> fp32 HWC in [0, 1]).
std::vector<f32> resize_rgb_bicubic(const RgbImage& src, int dst_w, int dst_h) {
    const int sw = src.width, sh = src.height;
    std::vector<f32> tmp((size_t)sh * (size_t)dst_w * 3);
    std::vector<f32> dst((size_t)dst_h * (size_t)dst_w * 3);

    // Horizontal pass: [sh, sw, 3] -> [sh, dst_w, 3]
    {
        const f32 scale = (f32)sw / (f32)dst_w;
        const f32 filter_scale = scale > 1.0f ? scale : 1.0f;
        const f32 support = 2.0f * filter_scale;
        std::vector<f32> weights;
        for (int dx = 0; dx < dst_w; dx++) {
            const f32 center = ((f32)dx + 0.5f) * scale - 0.5f;
            const int x0 = std::max(0, (int)std::floor(center - support));
            const int x1 = std::min(sw - 1, (int)std::ceil(center + support));
            const int nw = x1 - x0 + 1;
            weights.resize((size_t)nw);
            f32 wsum = 0.0f;
            for (int i = 0; i < nw; i++) {
                const f32 w = cubic_weight(((f32)(x0 + i) - center) / filter_scale);
                weights[(size_t)i] = w;
                wsum += w;
            }
            const f32 inv = wsum != 0.0f ? 1.0f / wsum : 0.0f;
            for (int i = 0; i < nw; i++) weights[(size_t)i] *= inv;
            for (int y = 0; y < sh; y++) {
                const u8* row = src.rgb.data() + ((size_t)y * (size_t)sw) * 3;
                f32 r = 0, g = 0, b = 0;
                for (int i = 0; i < nw; i++) {
                    const f32 w = weights[(size_t)i];
                    const u8* px = row + (size_t)(x0 + i) * 3;
                    r += w * (f32)px[0];
                    g += w * (f32)px[1];
                    b += w * (f32)px[2];
                }
                f32* o = tmp.data() + ((size_t)y * (size_t)dst_w + (size_t)dx) * 3;
                o[0] = r; o[1] = g; o[2] = b;
            }
        }
    }

    // Vertical pass: [sh, dst_w, 3] -> [dst_h, dst_w, 3]
    {
        const f32 scale = (f32)sh / (f32)dst_h;
        const f32 filter_scale = scale > 1.0f ? scale : 1.0f;
        const f32 support = 2.0f * filter_scale;
        std::vector<f32> weights;
        for (int dy = 0; dy < dst_h; dy++) {
            const f32 center = ((f32)dy + 0.5f) * scale - 0.5f;
            const int y0 = std::max(0, (int)std::floor(center - support));
            const int y1 = std::min(sh - 1, (int)std::ceil(center + support));
            const int nw = y1 - y0 + 1;
            weights.resize((size_t)nw);
            f32 wsum = 0.0f;
            for (int i = 0; i < nw; i++) {
                const f32 w = cubic_weight(((f32)(y0 + i) - center) / filter_scale);
                weights[(size_t)i] = w;
                wsum += w;
            }
            const f32 inv = wsum != 0.0f ? 1.0f / wsum : 0.0f;
            for (int i = 0; i < nw; i++) weights[(size_t)i] *= inv;
            f32* drow = dst.data() + ((size_t)dy * (size_t)dst_w) * 3;
            for (int x = 0; x < dst_w; x++) {
                f32 r = 0, g = 0, b = 0;
                for (int i = 0; i < nw; i++) {
                    const f32 w = weights[(size_t)i];
                    const f32* px = tmp.data() + ((size_t)(y0 + i) * (size_t)dst_w + (size_t)x) * 3;
                    r += w * px[0];
                    g += w * px[1];
                    b += w * px[2];
                }
                drow[(size_t)x * 3 + 0] = std::max(0.0f, std::min(1.0f, r * (1.0f / 255.0f)));
                drow[(size_t)x * 3 + 1] = std::max(0.0f, std::min(1.0f, g * (1.0f / 255.0f)));
                drow[(size_t)x * 3 + 2] = std::max(0.0f, std::min(1.0f, b * (1.0f / 255.0f)));
            }
        }
    }
    return dst;
}
} // namespace

PreprocessedImage preprocess_pixtral(const RgbImage& img, const VisionConfig& cfg) {
    if (img.width <= 0 || img.height <= 0 || img.rgb.size() != (size_t)img.width * (size_t)img.height * 3)
        die("vision: invalid RgbImage (%dx%d, %zu bytes)", img.width, img.height, img.rgb.size());
    PreprocessedImage out;
    pixtral_target_size(img.width, img.height, cfg.patch_size, cfg.spatial_merge_size, cfg.max_image_size, out.width, out.height);
    out.grid_h = out.height / cfg.patch_size;
    out.grid_w = out.width / cfg.patch_size;
    out.merged_h = out.grid_h / cfg.spatial_merge_size;
    out.merged_w = out.grid_w / cfg.spatial_merge_size;

    static constexpr f32 kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    static constexpr f32 kInvStd[3] = {1.0f / 0.26862954f, 1.0f / 0.26130258f, 1.0f / 0.27577711f};

    const size_t hw = (size_t)out.height * (size_t)out.width;
    out.chw.resize(3 * hw);

    if (img.width == out.width && img.height == out.height) {
        for (size_t i = 0; i < hw; i++) {
            out.chw[0 * hw + i] = ((f32)img.rgb[i * 3 + 0] * (1.0f / 255.0f) - kMean[0]) * kInvStd[0];
            out.chw[1 * hw + i] = ((f32)img.rgb[i * 3 + 1] * (1.0f / 255.0f) - kMean[1]) * kInvStd[1];
            out.chw[2 * hw + i] = ((f32)img.rgb[i * 3 + 2] * (1.0f / 255.0f) - kMean[2]) * kInvStd[2];
        }
    } else {
        std::vector<f32> hwc = resize_rgb_bicubic(img, out.width, out.height);
        for (size_t i = 0; i < hw; i++) {
            out.chw[0 * hw + i] = (hwc[i * 3 + 0] - kMean[0]) * kInvStd[0];
            out.chw[1 * hw + i] = (hwc[i * 3 + 1] - kMean[1]) * kInvStd[1];
            out.chw[2 * hw + i] = (hwc[i * 3 + 2] - kMean[2]) * kInvStd[2];
        }
    }
    return out;
}

} // namespace nc::vision
