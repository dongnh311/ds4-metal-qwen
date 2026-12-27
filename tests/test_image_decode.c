#include "ds4_image.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int hex_fingerprint(const uint8_t *fp, char *out, size_t cap) {
    if (cap < 65) return 0;
    for (int i = 0; i < 32; i++)
        snprintf(out + i * 2, cap - (size_t)i * 2, "%02x", fp[i]);
    return 1;
}

static int check_jpeg(const char *path, uint32_t width, uint32_t height,
                      const char *expected_fp) {
    ds4_image image = {0};
    char error[160] = {0};
    if (!ds4_image_decode_file(&image, path, error, sizeof(error))) {
        fprintf(stderr, "decode failed for %s: %s\n", path, error);
        return 0;
    }
    char got[65] = {0};
    int ok = hex_fingerprint(image.fingerprint, got, sizeof(got)) &&
             image.width == width && image.height == height &&
             strcmp(got, expected_fp) == 0;
    if (!ok) {
        fprintf(stderr, "%s: got %ux%u fp=%s, expected %ux%u fp=%s\n",
                path, image.width, image.height, got,
                width, height, expected_fp);
    }
    ds4_image_free(&image);
    return ok;
}

static int check_jpeg_rejected(const char *path) {
    ds4_image image = {0};
    char error[160] = {0};
    if (ds4_image_decode_file(&image, path, error, sizeof(error))) {
        fprintf(stderr, "%s: malformed JPEG was accepted\n", path);
        ds4_image_free(&image);
        return 0;
    }
    return 1;
}

/* 1x1 progressive grayscale JPEG with a single scan whose SOS carries the
 * given Ss/Se. Used for scan headers that must be rejected. */
static int check_jpeg_sos_rejected(uint8_t ss, uint8_t se) {
    uint8_t b[128];
    size_t n = 0;
    static const uint8_t sof2[] = {0xFF, 0xC2, 0x00, 0x0B, 0x08, 0x00, 0x01,
                                   0x00, 0x01, 0x01, 0x01, 0x11, 0x00};
    b[n++] = 0xFF; b[n++] = 0xD8;
    b[n++] = 0xFF; b[n++] = 0xDB; b[n++] = 0x00; b[n++] = 0x43; b[n++] = 0x00;
    for (int i = 0; i < 64; i++) b[n++] = 0x01;
    memcpy(b + n, sof2, sizeof(sof2)); n += sizeof(sof2);
    /* DC table 0: one 1-bit code for category 0. */
    b[n++] = 0xFF; b[n++] = 0xC4; b[n++] = 0x00; b[n++] = 0x14; b[n++] = 0x00;
    b[n++] = 0x01;
    for (int i = 1; i < 16; i++) b[n++] = 0x00;
    b[n++] = 0x00;
    b[n++] = 0xFF; b[n++] = 0xDA; b[n++] = 0x00; b[n++] = 0x08; b[n++] = 0x01;
    b[n++] = 0x01; b[n++] = 0x00; b[n++] = ss; b[n++] = se; b[n++] = 0x00;
    b[n++] = 0x00;
    b[n++] = 0xFF; b[n++] = 0xD9;

    ds4_image image = {0};
    char error[160] = {0};
    if (ds4_image_decode_memory(&image, b, n, error, sizeof(error))) {
        fprintf(stderr, "SOS Ss=%u Se=%u was accepted\n", ss, se);
        ds4_image_free(&image);
        return 0;
    }
    return 1;
}

/* The Qwen resize of a w x h test pattern, hashed as 8-bit rows.  The expected
 * hashes are of Pillow's Image.resize((W, H), BICUBIC) of the same pattern; the
 * one-pass float resize this replaced was up to 17 levels off at sharp edges. */
static int check_qwen_resize(uint32_t w, uint32_t h, uint32_t min_tokens, uint32_t max_tokens,
                             uint32_t W, uint32_t H, uint64_t expected) {
    ds4_image image = { .width = w, .height = h, .rgb = malloc((size_t)w * h * 3) };
    ds4_image_patches out;
    char error[160] = {0};
    uint8_t *rows = malloc((size_t)W * H * 3);
    int ok = image.rgb && rows;
    for (uint32_t y = 0; ok && y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            const uint32_t v = x * 2654435761u + y * 40503u * 65537u + ((x / 5 + y / 7) & 1u) * 0x9E3779B9u;
            uint8_t *px = image.rgb + ((size_t)y * w + x) * 3;
            px[0] = (x / 3 + y / 4) % 2 ? 255 : 0;
            px[1] = (uint8_t)(v >> 13);
            px[2] = (uint8_t)(v >> 21);
        }
    }
    ok = ok && ds4_image_preprocess_qwen4(&out, &image, min_tokens, max_tokens, error, sizeof(error));
    uint64_t hash = 1469598103934665603ull;
    if (ok && out.content_width == W && out.content_height == H) {
        const float *v = out.patches;
        for (uint32_t i = 0; i < out.patch_count; i++) {
            const uint32_t block = i / 4, blocks = W / 32;
            const uint32_t py = (block / blocks * 2 + i % 4 / 2) * 16, px = (block % blocks * 2 + i % 2) * 16;
            for (uint32_t c = 0; c < 3; c++) {
                for (uint32_t k = 0; k < 256; k++) {
                    rows[((size_t)(py + k / 16) * W + px + k % 16) * 3 + c] = (uint8_t)((*v++ * 0.5f + 0.5f) * 255.0f + 0.5f);
                }
            }
        }
        for (size_t i = 0; i < (size_t)W * H * 3; i++) hash = (hash ^ rows[i]) * 1099511628211ull;
    }
    if (hash != expected) {
        fprintf(stderr, "Qwen resize %ux%u -> %ux%u: %ux%u hash %016llx, expected %016llx %s\n", w, h, W, H,
                ok ? out.content_width : 0, ok ? out.content_height : 0,
                (unsigned long long)hash, (unsigned long long)expected, error);
    }
    if (ok) ds4_image_patches_free(&out);
    free(image.rgb);
    free(rows);
    return hash == expected;
}

/* See-through pixels are laid on white, with the numbers Pillow gives for
 * Image.new("RGB", size, "white").paste(image, mask=alpha). */
static int check_png_alpha(const char *name, const uint8_t *png, size_t len, const uint8_t *expected, size_t bytes) {
    ds4_image image = {0};
    char error[160] = {0};
    int ok = ds4_image_decode_memory(&image, png, len, error, sizeof(error)) &&
             (size_t)image.width * image.height * 3 == bytes && memcmp(image.rgb, expected, bytes) == 0;
    if (!ok) fprintf(stderr, "%s PNG: %s\n", name, error[0] ? error : "wrong pixels");
    ds4_image_free(&image);
    return ok;
}

static int check_png_alphas(void) {
    static const uint8_t rgba[] = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
        0x44, 0x52, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
        0x00, 0xf9, 0x3c, 0x0f, 0xcd, 0x00, 0x00, 0x00, 0x14, 0x49, 0x44, 0x41, 0x54, 0x78,
        0xda, 0x63, 0x60, 0x80, 0x80, 0xff, 0x27, 0x52, 0x8c, 0x1a, 0xb8, 0x44, 0xe4, 0x18,
        0x01, 0x16, 0x51, 0x03, 0x1b, 0x8a, 0x2b, 0x8f, 0xdc, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82
    };
    static const uint8_t gray[] = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
        0x44, 0x52, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x08, 0x04, 0x00, 0x00,
        0x00, 0xb1, 0xe9, 0xdc, 0x3f, 0x00, 0x00, 0x00, 0x0f, 0x49, 0x44, 0x41, 0x54, 0x78,
        0xda, 0x63, 0x66, 0x60, 0x88, 0xfa, 0xff, 0xfb, 0x1c, 0x00, 0x07, 0x45, 0x03, 0x26,
        0x75, 0x7c, 0x3f, 0x5f, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42,
        0x60, 0x82
    };
    static const uint8_t rgba_rgb[] = {255, 255, 255, 0, 0, 0, 227, 177, 152, 254, 254, 254};
    static const uint8_t gray_rgb[] = {255, 255, 255, 90, 90, 90, 190, 190, 190};
    return check_png_alpha("RGBA", rgba, sizeof(rgba), rgba_rgb, sizeof(rgba_rgb)) &&
           check_png_alpha("gray and alpha", gray, sizeof(gray), gray_rgb, sizeof(gray_rgb));
}

int main(void) {
    /* 24x16 grayscale progressive JPEG. Unpatched Iris yields different
     * pixels; patched decode matches libjpeg-turbo djpeg bit-exactly. */
    if (!check_jpeg("tests/vision-fixtures/jpeg/prog_ac_refine_zrl_gray.jpg",
                    24u, 16u,
                    "63aae8863e829170c5abc746c90a5ff3ad60e9c4312e2ffa5eefbfeaacd26bfc"))
        return 1;
    /* 64x48 4:2:0 progressive JPEG. Unpatched jpeg_load returns NULL.
     * After the ZRL fix plus main's chroma interpolation, decode matches
     * libjpeg-turbo djpeg bit-exactly. */
    if (!check_jpeg("tests/vision-fixtures/jpeg/prog_ac_refine_zrl_420.jpg",
                    64u, 48u,
                    "d3be4d7078c41b6589942c82bd622ca8a3ed40adddee11cccf1de9ca1a096ba4"))
        return 1;
    /* Progressive AC scan with Se=200 (issue #1292). Unpatched Iris indexes
     * jpeg_zigzag[] past 63 and writes outside the coefficient block. */
    if (!check_jpeg_rejected("tests/vision-fixtures/jpeg/prog_sos_se_oob.jpg"))
        return 1;
    /* DC scans must have Se == 0. */
    if (!check_jpeg_sos_rejected(0, 5)) return 1;
    if (!check_png_alphas()) return 1;
    if (!check_qwen_resize(300, 200, 1, 1024, 288, 192, 0xed185030d23e2ac1ull) ||
        !check_qwen_resize(90, 120, 64, 1024, 224, 320, 0xc3ddfef35ff02f8eull) ||
        !check_qwen_resize(333, 100, 64, 1024, 480, 160, 0x9191c1254e83590eull) ||
        !check_qwen_resize(700, 500, 16, 64, 288, 192, 0xdf7be110070e329dull)) return 1;
    return 0;
}
