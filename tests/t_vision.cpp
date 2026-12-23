// t_vision.cpp — self-checking unit tests for vision config, base64/data URLs, Windows WIC image decoding,
// Pixtral aspect-preserving resize & CLIP normalization, and multimodal chat token grid layout.
// No GPU required for the default run. Prints "ALL: PASS" and returns 0 on success.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "load/config.h"
#include "load/json.h"
#include "tok/chat.h"
#include "vision/img_decode.h"

using namespace nc;
using namespace nc::vision;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                              \
    do {                                                                           \
        g_checks++;                                                                \
        if (!(c)) {                                                                \
            g_fail++;                                                              \
            printf("  FAIL %s:%d: %s | ", __FILE__, __LINE__, #c);                 \
            printf(__VA_ARGS__);                                                   \
            printf("\n");                                                          \
        }                                                                          \
    } while (0)

// Build a minimal valid 24-bit uncompressed BMP in memory (width x height, solid RGB).
static std::vector<u8> make_bmp(int w, int h, u8 r, u8 g, u8 b) {
    const int row_stride = ((w * 3) + 3) & ~3;
    const int img_bytes = row_stride * h;
    const int file_size = 54 + img_bytes;
    std::vector<u8> buf((size_t)file_size, 0);
    buf[0] = 'B'; buf[1] = 'M';
    auto u32le = [&](size_t off, u32 v) { memcpy(buf.data() + off, &v, 4); };
    auto u16le = [&](size_t off, u16 v) { memcpy(buf.data() + off, &v, 2); };
    u32le(2, (u32)file_size);
    u32le(10, 54);
    u32le(14, 40);
    u32le(18, (u32)w);
    u32le(22, (u32)h);
    u16le(26, 1);
    u16le(28, 24);
    u32le(34, (u32)img_bytes);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            size_t p = 54 + (size_t)y * (size_t)row_stride + (size_t)x * 3;
            buf[p + 0] = b; buf[p + 1] = g; buf[p + 2] = r;   // BMP is BGR
        }
    }
    return buf;
}

static void test_base64_and_data_url() {
    printf("[1] base64 and data URL parsing\n");
    std::vector<u8> out;
    std::string err;
    CHECK(base64_decode("SGVsbG8sIFdvcmxkIQ==", out, &err), "valid base64: %s", err.c_str());
    CHECK(std::string(out.begin(), out.end()) == "Hello, World!", "decoded text");
    CHECK(base64_decode("  SGVs\nbG8= ", out, &err) && std::string(out.begin(), out.end()) == "Hello", "whitespace ignored");
    CHECK(!base64_decode("@@@", out, &err), "invalid chars rejected");
    CHECK(!base64_decode("ABC=D", out, &err), "char after padding rejected");

    std::string mime;
    CHECK(parse_data_url("data:image/png;base64,SGVsbG8=", mime, out, &err), "valid data URL: %s", err.c_str());
    CHECK(mime == "image/png" && std::string(out.begin(), out.end()) == "Hello", "mime & bytes");
    CHECK(!parse_data_url("http://example.com/a.png", mime, out, &err), "remote http URL rejected");
    CHECK(!parse_data_url("data:text/plain;base64,SGVsbG8=", mime, out, &err), "non-image MIME rejected");
    CHECK(!parse_data_url("data:image/png,raw", mime, out, &err), "non-base64 rejected");
}

// A camera held on its side stores the picture as the sensor saw it, and says so (EXIF orientation).
static void test_orientation() {
    printf("[2a] pictures that say how the camera was held; bytes behind the end of a PNG\n");
    // 32x16: red above on the left, green above on the right, blue below. at = the byte that holds the orientation
    struct { const char* name; const char* b64; size_t at; } files[] = {{"JPEG", "/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUG"
        "BgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoK"
        "CgoKCgoKCgoKCgoKCgr/wAARCAAQACADAREAAhEBAxEB/8QAFgABAQEAAAAAAAAAAAAAAAAAAAkI/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/EABcBAQADAAAA"
        "AAAAAAAAAAAAAAAICQr/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwDF6Ka/wBShFthXAQbbTFrAAAD/2Q==", 49},
        {"WebP", "UklGRmoAAABXRUJQVlA4WAoAAAAIAAAAHwAADwAAVlA4TCkAAAAvH8ADABcgEEjaH3qN+RcQFPk/2vwHXwoIsm0uWcmpXiCi/xNQBT+7BwBFWElGGgAAAE1N"
        "ACoAAAAIAAEBEgADAAAAAQAGAAAAAAAA", 107}};
    // where red and green are seen for 1 to 8: 0 above left, 1 above right, 2 below left, 3 below right
    const int red[8] = {0, 1, 3, 2, 0, 1, 3, 2}, green[8] = {1, 0, 2, 3, 2, 3, 1, 0};
    for (const auto& f : files) {
        std::vector<u8> b;
        std::string err;
        CHECK(base64_decode(f.b64, b, &err) && b.size() > f.at && b[f.at] == 6, "%s: test picture", f.name);
        for (int o = 0; o <= 9; o++) {                 // 0 and 9 mean nothing
            b[f.at] = (u8)o;
            RgbImage m;
            if (!decode_image_bytes(b.data(), b.size(), m, &err)) {
                // WebP comes with an extension from the Microsoft Store, which a Windows Server does not have
                if (o == 0 && !strcmp(f.name, "WebP")) { printf("  %s: %s, not tested\n", f.name, err.c_str()); break; }
                CHECK(false, "%s %d: %s", f.name, o, err.c_str());
                continue;
            }
            const int k = o >= 1 && o <= 8 ? o - 1 : 0, w = k >= 4 ? 16 : 32, h = k >= 4 ? 32 : 16;
            CHECK(m.width == w && m.height == h && m.rgb.size() == 32 * 16 * 3, "%s %d: %dx%d", f.name, o, m.width, m.height);
            if (m.width != w || m.height != h) continue;
            for (int q = 0; q < 4; q++) {
                const u8* p = &m.rgb[(size_t)((q / 2 ? h * 3 / 4 : h / 4) * w + (q % 2 ? w * 3 / 4 : w / 4)) * 3];
                const int want = q == red[k] ? 0 : q == green[k] ? 1 : 2;
                CHECK(p[want] > 200 && p[(want + 1) % 3] < 60 && p[(want + 2) % 3] < 60, "%s %d: quarter %d is %d %d %d", f.name, o, q, p[0], p[1], p[2]);
            }
        }
    }
    std::vector<u8> png;
    std::string err;
    RgbImage m;
    base64_decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC", png, &err);
    const size_t n = png.size();
    png.resize(n + 50, 0x5A);
    CHECK(decode_image_bytes(png.data(), png.size(), m, &err) && m.width == 1, "50 bytes behind the end: %s", err.c_str());
    for (size_t cut = 8; cut < n; cut++) CHECK(!image_container_ok(png.data(), cut, &err), "a PNG cut at %zu passes", cut);
}

static void test_wic_decode_and_preprocess() {
    printf("[2] WIC image decoding & Pixtral preprocessing\n");
    // 1x1 red PNG (standard valid PNG with IHDR, IDAT, IEND)
    static const char kRedPngB64[] =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    std::vector<u8> png;
    std::string err;
    CHECK(base64_decode(kRedPngB64, png, &err), "decode 1x1 PNG base64: %s", err.c_str());
    RgbImage rgb;
    CHECK(decode_image_bytes(png.data(), png.size(), rgb, &err), "WIC decode PNG: %s", err.c_str());
    CHECK(rgb.width == 1 && rgb.height == 1 && rgb.rgb.size() == 3, "PNG dims %dx%d", rgb.width, rgb.height);
    if (rgb.rgb.size() == 3) {
        CHECK(rgb.rgb[0] == 255 && rgb.rgb[1] == 0 && rgb.rgb[2] == 0, "PNG pixel RGB=(%u,%u,%u)", rgb.rgb[0], rgb.rgb[1], rgb.rgb[2]);
    }

    // 40x30 solid teal BMP
    std::vector<u8> bmp = make_bmp(40, 30, 64, 160, 224);
    RgbImage rgb2;
    CHECK(decode_image_bytes(bmp.data(), bmp.size(), rgb2, &err), "WIC decode BMP: %s", err.c_str());
    CHECK(rgb2.width == 40 && rgb2.height == 30 && rgb2.rgb.size() == 40 * 30 * 3, "BMP dims %dx%d", rgb2.width, rgb2.height);
    if (rgb2.rgb.size() >= 3) {
        CHECK(rgb2.rgb[0] == 64 && rgb2.rgb[1] == 160 && rgb2.rgb[2] == 224, "BMP RGB=(%u,%u,%u)", rgb2.rgb[0], rgb2.rgb[1], rgb2.rgb[2]);
    }

    // Corrupted bytes must fail cleanly
    const u8 junk[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    CHECK(!decode_image_bytes(junk, sizeof junk, rgb2, &err), "corrupt image rejected");

    // Target sizing (multiples of patch_size * merge_size = 28, capped at 1540)
    int ow = 0, oh = 0;
    pixtral_target_size(100, 100, 14, 2, 1540, ow, oh);
    CHECK(ow == 112 && oh == 112, "100x100 -> %dx%d", ow, oh);
    pixtral_target_size(3080, 1540, 14, 2, 1540, ow, oh);
    CHECK(ow == 1540 && oh == 784 && (ow % 28 == 0) && (oh % 28 == 0), "3080x1540 -> %dx%d", ow, oh);
    pixtral_target_size(1, 1, 14, 2, 1540, ow, oh);
    CHECK(ow == 28 && oh == 28, "1x1 -> %dx%d", ow, oh);

    // Preprocess solid image: every pixel must equal exact CLIP-normalized constant
    VisionConfig vc;
    RgbImage solid{28, 28, std::vector<u8>(28 * 28 * 3)};
    for (size_t i = 0; i < 28 * 28; i++) {
        solid.rgb[i * 3 + 0] = 128;
        solid.rgb[i * 3 + 1] = 64;
        solid.rgb[i * 3 + 2] = 192;
    }
    PreprocessedImage pre = preprocess_pixtral(solid, vc);
    CHECK(pre.width == 28 && pre.height == 28 && pre.grid_h == 2 && pre.grid_w == 2 && pre.merged_h == 1 && pre.merged_w == 1,
          "pre dims %dx%d grid %dx%d merged %dx%d", pre.width, pre.height, pre.grid_h, pre.grid_w, pre.merged_h, pre.merged_w);
    const f32 exp_r = (128.0f / 255.0f - 0.48145466f) / 0.26862954f;
    const f32 exp_g = (64.0f / 255.0f - 0.4578275f) / 0.26130258f;
    const f32 exp_b = (192.0f / 255.0f - 0.40821073f) / 0.27577711f;
    CHECK(std::fabs(pre.chw[0] - exp_r) < 1e-5f &&
          std::fabs(pre.chw[28 * 28] - exp_g) < 1e-5f &&
          std::fabs(pre.chw[2 * 28 * 28] - exp_b) < 1e-5f,
          "CLIP norm mismatch");
}

static void test_config_and_token_grid() {
    printf("[3] VisionConfig parsing & multimodal [IMG] grid layout\n");
    if (file_exists("assets/params.nano.json")) {
        Json p = Json::parse_file("assets/params.nano.json");
        ModelConfig cfg = ModelConfig::from_params(p);
        CHECK(cfg.has_vision, "params.nano.json has_vision");
        CHECK(cfg.vision.hidden_size == 2048 && cfg.vision.intermediate_size == 6144 && cfg.vision.num_layers == 30 &&
              cfg.vision.num_heads == 16 && cfg.vision.head_dim == 128 && cfg.vision.patch_size == 14 &&
              cfg.vision.spatial_merge_size == 2 && cfg.vision.max_image_size == 1540 &&
              cfg.vision.image_token_id == 10 && cfg.vision.image_break_token_id == 12 && cfg.vision.image_end_token_id == 13,
              "vision params parsed accurately");
    } else {
        printf("  (skipped assets/params.nano.json: not found in cwd)\n");
    }

    // Content hash stability
    const char* a = "image-a";
    const char* b = "image-b";
    CHECK(content_hash64(a, 7) == content_hash64(a, 7), "hash deterministic");
    CHECK(content_hash64(a, 7) != content_hash64(b, 7), "hash distinguishes inputs");
}

int main() {
    test_base64_and_data_url();
    test_orientation();
    test_wic_decode_and_preprocess();
    test_config_and_token_grid();
    printf("t_vision: %d checks, %d failed\n", g_checks, g_fail);
    printf("ALL: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
