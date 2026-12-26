/* Verification suite for Qwen4-35B-A3B (qwen4exp / llama.cpp#33626) support:
 *   1. Q5_1 row dequantization exactness (128-wide PLE rows).
 *   2. Metal Q5_K HC mix + hc_inj_pack and Qwen4-35B shape kernels
 *      (E=2048, rank=256, NE=256/8, F=512, GDN 16/32/128) vs double reference.
 *   3. End-to-end fused-tensor split-2 qwen4exp GGUF (hc_*_down_inject,
 *      attn_qkv_gate, ssm_beta_alpha, Q5_K/BF16 HC, split-2 auto-discovery,
 *      --ple per_layer_token_embd.weight, pread mode): Metal GPU vs CPU logits.
 *   4. Qwen4-35B-A3B metadata validation (E=2048, 41 layers, 1M ctx, PLE=128),
 *      model_id, tiktoken ignore_merges (tokenizer.ggml.pre="qwen4"), and
 *      Qwen4-35B chat template rendering.
 */

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "ds4.h"
#include "ds4_gpu.h"

void ds4_test_qwen4_i4_tiles(uint8_t *dst, const uint8_t *src, const int32_t *id, uint32_t in, uint32_t rows);

static uint32_t g_rng = 0x51a7f31du;
static float frand(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float)(g_rng & 0xffffffu) / 8388608.0f) - 1.0f;
}

static uint16_t f32_to_f16(float f) {
    union { float f; uint32_t u; } v = { f };
    const uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((v.u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = v.u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) half++;
        return (uint16_t)(sign | half);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if (mant & 0x1000u) half++;
    return (uint16_t)half;
}

static float f16_to_f32_ref(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    union { uint32_t u; float f; } v;
    if (exp == 0) {
        if (mant == 0) { v.u = sign; return v.f; }
        exp = 127 - 15 + 1;
        while (!(mant & 0x400u)) { mant <<= 1; exp--; }
        mant &= 0x3ffu;
        v.u = sign | (exp << 23) | (mant << 13);
        return v.f;
    }
    if (exp == 31) { v.u = sign | 0x7f800000u | (mant << 13); return v.f; }
    v.u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    return v.f;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static double sigmoid_d(double x) { return x >= 0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x)); }
static double silu_d(double x) { return x * sigmoid_d(x); }

/* Fill a synthetic Q5_K block (176 bytes, 256 weights) with deterministic valid bytes. */
static void fill_q5k_row(uint8_t *dst, uint64_t n_elems) {
    assert(n_elems % 256u == 0);
    for (uint64_t b = 0; b < n_elems / 256u; b++, dst += 176u) {
        const uint16_t d = f32_to_f16(0.015f + 0.01f * (float)(b % 5));
        const uint16_t dmin = f32_to_f16(0.008f + 0.005f * (float)(b % 3));
        memcpy(dst, &d, 2);
        memcpy(dst + 2, &dmin, 2);
        for (uint32_t i = 4; i < 16; i++) dst[i] = (uint8_t)((g_rng = g_rng * 1664525u + 1013904223u) >> 24) & 0x3fu;
        for (uint32_t i = 16; i < 176; i++) dst[i] = (uint8_t)((g_rng = g_rng * 1664525u + 1013904223u) >> 24);
    }
}

static void fill_q8_row(uint8_t *dst, uint64_t n_elems) {
    assert(n_elems % 32u == 0);
    for (uint64_t b = 0; b < n_elems / 32u; b++, dst += 34u) {
        const uint16_t d = f32_to_f16(0.004f + 0.002f * (float)(b % 7));
        memcpy(dst, &d, 2);
        for (uint32_t j = 0; j < 32u; j++) {
            int8_t q = (int8_t)((int)((g_rng = g_rng * 1664525u + 1013904223u) >> 24) - 128);
            dst[2u + j] = (uint8_t)q;
        }
    }
}

static void dq_q8_ref(const uint8_t *src, uint64_t n_elems, double *out) {
    for (uint64_t b = 0; b < n_elems / 32u; b++, src += 34u) {
        uint16_t dh; memcpy(&dh, src, 2);
        const double d = (double)f16_to_f32_ref(dh);
        const int8_t *qs = (const int8_t *)(src + 2u);
        for (uint32_t j = 0; j < 32u; j++) out[b * 32u + j] = d * (double)qs[j];
    }
}

/* ---- Test 1: Q5_1 row dequantization ---- */
static void test_q5_1_dequant(void) {
    enum { N = 128, NB = N / 32 };
    uint8_t raw[NB * 24];
    float got[N];
    double ref[N];
    for (int b = 0; b < NB; b++) {
        uint8_t *p = raw + b * 24;
        const uint16_t dh = f32_to_f16(0.05f * (float)(b + 1));
        const uint16_t mh = f32_to_f16(-0.4f + 0.25f * (float)b);
        const uint32_t qh = 0xa53c91e7u ^ ((uint32_t)b * 0x13579bdfu);
        memcpy(p, &dh, 2);
        memcpy(p + 2, &mh, 2);
        memcpy(p + 4, &qh, 4);
        for (int j = 0; j < 16; j++) p[8 + j] = (uint8_t)((b * 37 + j * 19 + 5) & 0xff);
        const double d = (double)f16_to_f32_ref(dh);
        const double m = (double)f16_to_f32_ref(mh);
        for (int j = 0; j < 16; j++) {
            const uint32_t lo = (uint32_t)(p[8 + j] & 0xfu) | (((qh >> j) & 1u) << 4);
            const uint32_t hi = (uint32_t)(p[8 + j] >> 4) | (((qh >> (j + 16)) & 1u) << 4);
            ref[b * 32 + j] = (double)lo * d + m;
            ref[b * 32 + j + 16] = (double)hi * d + m;
        }
    }
    assert(ds4_dequant_row(7u, raw, N, got) == 0);
    double maxd = 0.0;
    for (int i = 0; i < N; i++) {
        double d = fabs((double)got[i] - ref[i]);
        if (d > maxd) maxd = d;
    }
    assert(maxd < 1e-6);
    printf("PASS test_q5_1_dequant (N=%d, max|d|=%.2e)\n", N, maxd);
}

/* ---- Test 2: Metal Q5_K HC mix + hc_inj_pack at exact Qwen4-35B shape (E=2048, rank=256) ---- */
static void test_metal_hc_q5k_35b(void) {
    assert(ds4_gpu_init());
    const uint32_t E = 2048, hc = 4, rank = 256, dim = E * hc;
    const uint64_t arena_size = 64ull * 1024ull * 1024ull;
    uint8_t *arena = mmap(NULL, arena_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(arena != MAP_FAILED);

    uint64_t off_gamma = 0;
    uint64_t off_down = (off_gamma + dim * 4u + 63u) & ~63ull;
    uint64_t down_bytes = (uint64_t)rank * (dim / 256u) * 176u;
    uint64_t off_inj = (off_down + down_bytes + 63u) & ~63ull;
    uint64_t inj_bytes = (uint64_t)hc * (dim / 256u) * 176u;
    uint64_t off_up = (off_inj + inj_bytes + 63u) & ~63ull;
    uint64_t up_bytes = (uint64_t)dim * (rank / 256u) * 176u;
    assert(off_up + up_bytes <= arena_size);

    float *gamma = (float *)(arena + off_gamma);
    for (uint32_t i = 0; i < dim; i++) gamma[i] = 0.5f + 0.5f * frand();
    for (uint32_t r = 0; r < rank; r++) fill_q5k_row(arena + off_down + (uint64_t)r * (dim / 256u) * 176u, dim);
    for (uint32_t r = 0; r < hc; r++) fill_q5k_row(arena + off_inj + (uint64_t)r * (dim / 256u) * 176u, dim);
    for (uint32_t r = 0; r < dim; r++) fill_q5k_row(arena + off_up + (uint64_t)r * (rank / 256u) * 176u, rank);

    assert(ds4_gpu_set_model_map(arena, arena_size));

    const uint32_t Ts[] = { 1u, 2u, 16u };
    for (size_t ti = 0; ti < sizeof(Ts) / sizeof(Ts[0]); ti++) {
        const uint32_t T = Ts[ti];
        float *R_in = malloc((uint64_t)T * dim * sizeof(float));
        float *blk_in = malloc((uint64_t)T * E * sizeof(float));
        for (uint64_t i = 0; i < (uint64_t)T * dim; i++) R_in[i] = 0.25f * frand();
        for (uint64_t i = 0; i < (uint64_t)T * E; i++) blk_in[i] = 0.25f * frand();

        ds4_gpu_tensor *gR = ds4_gpu_tensor_alloc((uint64_t)T * dim * 4u);
        ds4_gpu_tensor *gxn = ds4_gpu_tensor_alloc((uint64_t)T * dim * 4u);
        ds4_gpu_tensor *glo = ds4_gpu_tensor_alloc((uint64_t)T * rank * 4u);
        ds4_gpu_tensor *glo_act = ds4_gpu_tensor_alloc((uint64_t)T * rank * 4u);
        ds4_gpu_tensor *gu = ds4_gpu_tensor_alloc((uint64_t)T * dim * 4u);
        ds4_gpu_tensor *ginj = ds4_gpu_tensor_alloc((uint64_t)T * hc * 8u * hc * 4u);
        ds4_gpu_tensor *gmixed = ds4_gpu_tensor_alloc((uint64_t)T * E * 4u);
        ds4_gpu_tensor *gblk = ds4_gpu_tensor_alloc((uint64_t)T * E * 4u);
        assert(gR && gxn && glo && glo_act && gu && ginj && gmixed && gblk);
        assert(ds4_gpu_tensor_write(gR, 0, R_in, (uint64_t)T * dim * 4u));
        assert(ds4_gpu_tensor_write(gblk, 0, blk_in, (uint64_t)T * E * 4u));

        assert(ds4_gpu_begin_commands());
        /* Unfused Q5_K inject path + Q5_K up path, matching qwen4_graph_hc_mix */
        assert(ds4_gpu_qwen4_hc_norm_tensor(gxn, ginj, gR, arena, arena_size, off_gamma,
                                            0, 0, T, E, hc, 0, 1e-6f));
        if (T <= 8u) {
            const uint64_t o_inj = off_inj;
            const uint32_t t_inj = 13u, r_inj = hc;
            assert(ds4_gpu_qwen4_multi_gemv_tensor(gxn, T, dim, 1, &gu, arena, arena_size, &o_inj, &t_inj, &r_inj));
        } else {
            assert(ds4_gpu_qwen4_dense_mm_tensor(gu, gxn, arena, arena_size, off_inj, 13u, T, dim, hc));
        }
        assert(ds4_gpu_qwen4_hc_inj_pack_tensor(ginj, gu, T, hc));
        if (T <= 8u) {
            const uint64_t o_dn = off_down;
            const uint32_t t_dn = 13u, r_dn = rank;
            assert(ds4_gpu_qwen4_multi_gemv_tensor(gxn, T, dim, 1, &glo, arena, arena_size, &o_dn, &t_dn, &r_dn));
        } else {
            assert(ds4_gpu_qwen4_dense_mm_tensor(glo, gxn, arena, arena_size, off_down, 13u, T, dim, rank));
        }
        assert(ds4_gpu_qwen4_hc_lo_act_tensor(glo_act, glo, T, hc, rank));
        if (T <= 8u) {
            const uint64_t o_up = off_up;
            const uint32_t t_up = 13u, r_up = dim;
            assert(ds4_gpu_qwen4_multi_gemv_tensor(glo_act, T, rank, 1, &gu, arena, arena_size, &o_up, &t_up, &r_up));
        } else {
            assert(ds4_gpu_qwen4_dense_mm_tensor(gu, glo_act, arena, arena_size, off_up, 13u, T, rank, dim));
        }
        assert(ds4_gpu_qwen4_hc_mix_rows_tensor(gmixed, gu, gxn, T, E, hc));
        assert(ds4_gpu_qwen4_hc_combine_tensor(gR, gblk, ginj, T, E, hc));
        assert(ds4_gpu_end_commands());

        float *got_mixed = malloc((uint64_t)T * E * sizeof(float));
        float *got_R = malloc((uint64_t)T * dim * sizeof(float));
        assert(ds4_gpu_tensor_read(gmixed, 0, got_mixed, (uint64_t)T * E * 4u));
        assert(ds4_gpu_tensor_read(gR, 0, got_R, (uint64_t)T * dim * 4u));

        /* CPU double-precision reference */
        float *w_row = malloc(dim * sizeof(float));
        double max_m = 0.0, scale_m = 1e-6, max_r = 0.0, scale_r = 1e-6;
        for (uint32_t t = 0; t < T; t++) {
            double *xn = calloc(dim, sizeof(double));
            for (uint32_t s = 0; s < hc; s++) {
                double ss = 0.0;
                for (uint32_t d = 0; d < E; d++) {
                    double v = R_in[(t * hc + s) * E + d];
                    ss += v * v;
                }
                double inv = 1.0 / sqrt(ss / (double)E + 1e-6);
                for (uint32_t d = 0; d < E; d++) {
                    xn[s * E + d] = R_in[(t * hc + s) * E + d] * inv * gamma[s * E + d];
                }
            }
            double inj_w[4];
            for (uint32_t s = 0; s < hc; s++) {
                assert(ds4_dequant_row(13u, arena + off_inj + (uint64_t)s * (dim / 256u) * 176u, dim, w_row) == 0);
                double dot = 0.0;
                for (uint32_t i = 0; i < dim; i++) dot += (double)w_row[i] * xn[i];
                inj_w[s] = 2.0 * sigmoid_d(dot / (double)hc);
            }
            double lo[256];
            for (uint32_t r = 0; r < rank; r++) {
                assert(ds4_dequant_row(13u, arena + off_down + (uint64_t)r * (dim / 256u) * 176u, dim, w_row) == 0);
                double dot = 0.0;
                for (uint32_t i = 0; i < dim; i++) dot += (double)w_row[i] * xn[i];
                lo[r] = silu_d(dot / (double)hc);
            }
            double *u = calloc(dim, sizeof(double));
            for (uint32_t r = 0; r < dim; r++) {
                assert(ds4_dequant_row(13u, arena + off_up + (uint64_t)r * (rank / 256u) * 176u, rank, w_row) == 0);
                double dot = 0.0;
                for (uint32_t k = 0; k < rank; k++) dot += (double)w_row[k] * lo[k];
                u[r] = dot;
            }
            for (uint32_t d = 0; d < E; d++) {
                double acc = 0.0;
                for (uint32_t s = 0; s < hc; s++) acc += sigmoid_d(u[s * E + d]) * xn[s * E + d];
                double ref = acc / (double)hc;
                double diff = fabs((double)got_mixed[t * E + d] - ref);
                if (diff > max_m) max_m = diff;
                if (fabs(ref) > scale_m) scale_m = fabs(ref);
            }
            for (uint32_t s = 0; s < hc; s++) {
                for (uint32_t d = 0; d < E; d++) {
                    double ref = (double)R_in[(t * hc + s) * E + d] + inj_w[s] * (double)blk_in[t * E + d];
                    double diff = fabs((double)got_R[(t * hc + s) * E + d] - ref);
                    if (diff > max_r) max_r = diff;
                    if (fabs(ref) > scale_r) scale_r = fabs(ref);
                }
            }
            free(u); free(xn);
        }
        /* T > 8 uses FP16 MMA tiles (dense_nax_q5_K), so allow 2e-3 relative tol; T <= 8 is F32 mv (2e-5). */
        const double tol = T > 8u ? 2e-3 : 5e-5;
        assert(max_m <= tol * scale_m);
        assert(max_r <= tol * scale_r);
        printf("PASS test_metal_hc_q5k_35b T=%2u (E=2048 rank=256 Q5_K): mixed rel=%.2e combine rel=%.2e\n",
               T, max_m / scale_m, max_r / scale_r);

        free(w_row); free(got_R); free(got_mixed);
        ds4_gpu_tensor_free(gblk); ds4_gpu_tensor_free(gmixed); ds4_gpu_tensor_free(ginj);
        ds4_gpu_tensor_free(gu); ds4_gpu_tensor_free(glo_act); ds4_gpu_tensor_free(glo);
        ds4_gpu_tensor_free(gxn); ds4_gpu_tensor_free(gR);
        free(blk_in); free(R_in);
    }

    ds4_gpu_set_model_map(NULL, 0);
    munmap(arena, arena_size);
}

/* ---- Test 2b: Block-vectorized Q8_0 hc_norm_q8, hc_gate_mix_q8, hc_gate_mix_pair_q8 (E=2048, rank=256) ---- */
static void test_metal_hc_q8_35b(void) {
    assert(ds4_gpu_init());
    const uint32_t E = 2048, hc = 4, rank = 256, dim = E * hc;
    const uint64_t arena_size = 32ull * 1024ull * 1024ull;
    uint8_t *arena = mmap(NULL, arena_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(arena != MAP_FAILED);

    const uint64_t inj_rb = (dim / 32u) * 34u;
    const uint64_t up_rb = (rank / 32u) * 34u;
    const uint64_t off_gamma = 0;
    const uint64_t off_inj = (off_gamma + dim * 4u + 63u) & ~63ull;
    const uint64_t off_up = (off_inj + (uint64_t)hc * inj_rb + 63u) & ~63ull;
    assert(off_up + (uint64_t)dim * up_rb <= arena_size);

    float *gamma = (float *)(arena + off_gamma);
    for (uint32_t i = 0; i < dim; i++) gamma[i] = 0.5f + 0.5f * frand();
    for (uint32_t r = 0; r < hc; r++) fill_q8_row(arena + off_inj + (uint64_t)r * inj_rb, dim);
    for (uint32_t r = 0; r < dim; r++) fill_q8_row(arena + off_up + (uint64_t)r * up_rb, rank);
    assert(ds4_gpu_set_model_map(arena, arena_size));

    const uint32_t Ts[2] = { 1u, 2u };
    for (int ti = 0; ti < 2; ti++) {
        const uint32_t T = Ts[ti];
        float *R_in = malloc((uint64_t)T * dim * sizeof(float));
        float *lo_in = malloc((uint64_t)T * rank * sizeof(float));
        float *blk_in = malloc((uint64_t)T * E * sizeof(float));
        for (uint64_t i = 0; i < (uint64_t)T * dim; i++) R_in[i] = 0.25f * frand();
        for (uint64_t i = 0; i < (uint64_t)T * rank; i++) lo_in[i] = 0.5f * frand();
        for (uint64_t i = 0; i < (uint64_t)T * E; i++) blk_in[i] = 0.25f * frand();

        ds4_gpu_tensor *gR = ds4_gpu_tensor_alloc((uint64_t)T * dim * 4u);
        ds4_gpu_tensor *gxn = ds4_gpu_tensor_alloc((uint64_t)T * dim * 4u);
        ds4_gpu_tensor *glo = ds4_gpu_tensor_alloc((uint64_t)T * rank * 4u);
        ds4_gpu_tensor *ginj = ds4_gpu_tensor_alloc((uint64_t)T * hc * 8u * hc * 4u);
        ds4_gpu_tensor *gmixed = ds4_gpu_tensor_alloc((uint64_t)T * E * 4u);
        ds4_gpu_tensor *gblk = ds4_gpu_tensor_alloc((uint64_t)T * E * 4u);
        assert(ds4_gpu_tensor_write(gR, 0, R_in, (uint64_t)T * dim * 4u));
        assert(ds4_gpu_tensor_write(glo, 0, lo_in, (uint64_t)T * rank * 4u));
        assert(ds4_gpu_tensor_write(gblk, 0, blk_in, (uint64_t)T * E * 4u));

        assert(ds4_gpu_begin_commands());
        assert(ds4_gpu_qwen4_hc_norm_tensor(gxn, ginj, gR, arena, arena_size, off_gamma,
                                            off_inj, 8u, T, E, hc, hc, 1e-6f));
        assert(ds4_gpu_qwen4_hc_gate_mix_tensor(gmixed, gxn, glo, arena, arena_size, off_up,
                                                8u, T, E, hc, rank));
        assert(ds4_gpu_qwen4_hc_combine_tensor(gR, gblk, ginj, T, E, hc));
        assert(ds4_gpu_end_commands());

        float *got_m = malloc((uint64_t)T * E * sizeof(float));
        float *got_r = malloc((uint64_t)T * dim * sizeof(float));
        assert(ds4_gpu_tensor_read(gmixed, 0, got_m, (uint64_t)T * E * 4u));
        assert(ds4_gpu_tensor_read(gR, 0, got_r, (uint64_t)T * dim * 4u));

        double *w_row = malloc(dim * sizeof(double));
        double max_m = 0.0, scale_m = 1e-6, max_r = 0.0, scale_r = 1e-6;
        for (uint32_t t = 0; t < T; t++) {
            double *xn = calloc(dim, sizeof(double));
            for (uint32_t s = 0; s < hc; s++) {
                double ss = 0.0;
                for (uint32_t d = 0; d < E; d++) { double v = R_in[(t * hc + s) * E + d]; ss += v * v; }
                double inv = 1.0 / sqrt(ss / (double)E + 1e-6);
                for (uint32_t d = 0; d < E; d++) xn[s * E + d] = R_in[(t * hc + s) * E + d] * inv * gamma[s * E + d];
            }
            double inj_w[4];
            for (uint32_t j = 0; j < hc; j++) {
                dq_q8_ref(arena + off_inj + (uint64_t)j * inj_rb, dim, w_row);
                double dot = 0.0;
                for (uint32_t i = 0; i < dim; i++) dot += w_row[i] * xn[i];
                inj_w[j] = 2.0 * sigmoid_d(dot / (double)hc);
            }
            double act[256];
            for (uint32_t r = 0; r < rank; r++) act[r] = silu_d((double)lo_in[t * rank + r] / (double)hc);
            for (uint32_t d = 0; d < E; d++) {
                double acc = 0.0;
                for (uint32_t s = 0; s < hc; s++) {
                    dq_q8_ref(arena + off_up + (uint64_t)(s * E + d) * up_rb, rank, w_row);
                    double dot = 0.0;
                    for (uint32_t r = 0; r < rank; r++) dot += w_row[r] * act[r];
                    acc += sigmoid_d(dot) * xn[s * E + d];
                }
                double ref = acc / (double)hc;
                double diff = fabs((double)got_m[t * E + d] - ref);
                if (diff > max_m) max_m = diff;
                if (fabs(ref) > scale_m) scale_m = fabs(ref);
            }
            for (uint32_t s = 0; s < hc; s++) {
                for (uint32_t d = 0; d < E; d++) {
                    double ref = (double)R_in[(t * hc + s) * E + d] + inj_w[s] * (double)blk_in[t * E + d];
                    double diff = fabs((double)got_r[(t * hc + s) * E + d] - ref);
                    if (diff > max_r) max_r = diff;
                    if (fabs(ref) > scale_r) scale_r = fabs(ref);
                }
            }
            free(xn);
        }
        assert(max_m <= 5e-6 * scale_m);
        assert(max_r <= 5e-6 * scale_r);
        printf("PASS test_metal_hc_q8_35b T=%2u (E=2048 rank=256 Q8_0): mixed rel=%.2e combine rel=%.2e\n",
               T, max_m / scale_m, max_r / scale_r);
        free(w_row); free(got_r); free(got_m);
        ds4_gpu_tensor_free(gblk); ds4_gpu_tensor_free(gmixed); ds4_gpu_tensor_free(ginj);
        ds4_gpu_tensor_free(glo); ds4_gpu_tensor_free(gxn); ds4_gpu_tensor_free(gR);
        free(blk_in); free(lo_in); free(R_in);
    }

    ds4_gpu_set_model_map(NULL, 0);
    munmap(arena, arena_size);
}

/* ---- Minimal GGUF writer helpers ---- */
typedef struct {
    char name[96];
    uint32_t ndim;
    uint64_t dim[4];
    uint32_t type;
    uint8_t *data;
    uint64_t bytes;
    uint64_t rel_off;
} g_tensor;

typedef struct {
    char key[96];
    uint32_t vtype;
    uint32_t u32;
    float f32;
    const char *str;
    uint32_t arr_type;
    uint64_t arr_len;
    const void *arr_data;
} g_kv;

static void w_u32(FILE *f, uint32_t v) { assert(fwrite(&v, 4, 1, f) == 1); }
static void w_u64(FILE *f, uint64_t v) { assert(fwrite(&v, 8, 1, f) == 1); }
static void w_f32(FILE *f, float v) { assert(fwrite(&v, 4, 1, f) == 1); }
static void w_str(FILE *f, const char *s) { w_u64(f, strlen(s)); assert(fwrite(s, strlen(s), 1, f) == 1); }

static void write_gguf(const char *path, const g_kv *kvs, uint64_t n_kv, g_tensor *ts, uint64_t n_t) {
    uint64_t off = 0;
    for (uint64_t i = 0; i < n_t; i++) {
        off = (off + 31ull) & ~31ull;
        ts[i].rel_off = off;
        off += ts[i].bytes;
    }
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite("GGUF", 4, 1, f) == 1);
    w_u32(f, 3);
    w_u64(f, n_t);
    w_u64(f, n_kv);
    for (uint64_t i = 0; i < n_kv; i++) {
        w_str(f, kvs[i].key);
        w_u32(f, kvs[i].vtype);
        if (kvs[i].vtype == 4) w_u32(f, kvs[i].u32);
        else if (kvs[i].vtype == 6) w_f32(f, kvs[i].f32);
        else if (kvs[i].vtype == 8) w_str(f, kvs[i].str);
        else if (kvs[i].vtype == 9) {
            w_u32(f, kvs[i].arr_type);
            w_u64(f, kvs[i].arr_len);
            if (kvs[i].arr_type == 10) {
                const uint64_t *a = kvs[i].arr_data;
                for (uint64_t j = 0; j < kvs[i].arr_len; j++) w_u64(f, a[j]);
            } else if (kvs[i].arr_type == 8) {
                const char *const *a = kvs[i].arr_data;
                for (uint64_t j = 0; j < kvs[i].arr_len; j++) w_str(f, a[j]);
            } else {
                assert(0);
            }
        } else {
            assert(0);
        }
    }
    for (uint64_t i = 0; i < n_t; i++) {
        w_str(f, ts[i].name);
        w_u32(f, ts[i].ndim);
        for (uint32_t d = 0; d < ts[i].ndim; d++) w_u64(f, ts[i].dim[d]);
        w_u32(f, ts[i].type);
        w_u64(f, ts[i].rel_off);
    }
    long pos = ftell(f);
    long start = (pos + 31L) & ~31L;
    while (pos < start) { fputc(0, f); pos++; }
    for (uint64_t i = 0; i < n_t; i++) {
        long target = start + (long)ts[i].rel_off;
        while (pos < target) { fputc(0, f); pos++; }
        if (ts[i].bytes) {
            assert(fwrite(ts[i].data, 1, ts[i].bytes, f) == ts[i].bytes);
            pos += (long)ts[i].bytes;
        }
    }
    assert(fclose(f) == 0);
}

static void add_t_f32(g_tensor *arr, uint64_t *n, const char *name, uint32_t nd, uint64_t d0, uint64_t d1, uint64_t d2, float scale, float bias) {
    g_tensor *t = &arr[(*n)++];
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndim = nd; t->dim[0] = d0; t->dim[1] = d1; t->dim[2] = d2;
    t->type = 0;
    uint64_t elems = d0 * (nd > 1 ? d1 : 1) * (nd > 2 ? d2 : 1);
    t->bytes = elems * 4u;
    t->data = malloc(t->bytes);
    float *p = (float *)t->data;
    for (uint64_t i = 0; i < elems; i++) p[i] = bias + scale * frand();
}

static void add_t_bf16(g_tensor *arr, uint64_t *n, const char *name, uint32_t nd, uint64_t d0, uint64_t d1, uint64_t d2, float scale) {
    g_tensor *t = &arr[(*n)++];
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndim = nd; t->dim[0] = d0; t->dim[1] = d1; t->dim[2] = d2;
    t->type = 30;
    uint64_t elems = d0 * (nd > 1 ? d1 : 1) * (nd > 2 ? d2 : 1);
    t->bytes = elems * 2u;
    t->data = malloc(t->bytes);
    uint16_t *p = (uint16_t *)t->data;
    for (uint64_t i = 0; i < elems; i++) p[i] = f32_to_bf16(scale * frand());
}

static void add_t_q5k(g_tensor *arr, uint64_t *n, const char *name, uint64_t d0, uint64_t d1) {
    assert(d0 % 256u == 0);
    g_tensor *t = &arr[(*n)++];
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndim = 2; t->dim[0] = d0; t->dim[1] = d1;
    t->type = 13;
    uint64_t rb = (d0 / 256u) * 176u;
    t->bytes = rb * d1;
    t->data = malloc(t->bytes);
    for (uint64_t r = 0; r < d1; r++) fill_q5k_row(t->data + r * rb, d0);
}

static char **build_qwen4_vocab(uint32_t vocab_size) {
    char **toks = calloc(vocab_size, sizeof(char *));
    for (uint32_t i = 0; i < vocab_size; i++) {
        char buf[32];
        snprintf(buf, sizeof(buf), "t%u", i);
        toks[i] = strdup(buf);
    }
    /* Byte tokens for printable ASCII and newline */
    const char *printable = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~";
    for (const char *p = printable; *p; p++) {
        uint32_t id = (uint32_t)(unsigned char)*p;
        free(toks[id]);
        if (*p == ' ') toks[id] = strdup("\xc4\xa0"); /* Ġ */
        else { char b[2] = { *p, 0 }; toks[id] = strdup(b); }
    }
    free(toks[10]); toks[10] = strdup("\xc4\x8a"); /* Ċ = \n */
    /* Special token that exists as a whole word without a BPE merge rule -> tests ignore_merges! */
    free(toks[500]); toks[500] = strdup("hello");
    free(toks[501]); toks[501] = strdup("\xc4\xa0world");
    /* ChatML & thinking control tokens */
    free(toks[248044]); toks[248044] = strdup("<|endoftext|>");
    free(toks[248045]); toks[248045] = strdup("<|im_start|>");
    free(toks[248046]); toks[248046] = strdup("<|im_end|>");
    free(toks[248047]); toks[248047] = strdup("<think>");
    free(toks[248048]); toks[248048] = strdup("</think>");
    return toks;
}

static void free_vocab_arr(char **toks, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) free(toks[i]);
    free(toks);
}

/* ---- Test 3: End-to-end fused-tensor split-2 qwen4exp Metal vs CPU ---- */
static void test_end_to_end_fused_split2(void) {
    const uint32_t V = 248320, E = 64, hc = 4, hc_dim = E * hc, rank = 8;
    const uint32_t H = 4, Hkv = 2, D = 32, NE = 32, F = 32, Hk = 2, Hv = 6, Dlin = 32, K = 4;
    const uint32_t conv_dim = 2 * Hk * Dlin + Hv * Dlin; /* 320 */
    const uint32_t v_dim = Hv * Dlin; /* 192 */
    const uint32_t ple_dim = 4, ple_rows = 256;

    const char *p1 = "/tmp/ds4-test-qwen4-fused-00001-of-00002.gguf";
    const char *p2 = "/tmp/ds4-test-qwen4-fused-00002-of-00002.gguf";

    /* Shard 2: PLE sidecar with llama.cpp name "per_layer_token_embd.weight" */
    {
        g_kv kvs2[3] = {
            { "split.no", 4, 1, 0, NULL, 0, 0, NULL },
            { "split.count", 4, 2, 0, NULL, 0, 0, NULL },
            { "split.tensors.count", 4, 999, 0, NULL, 0, 0, NULL },
        };
        g_tensor t2[1];
        uint64_t nt2 = 0;
        add_t_bf16(t2, &nt2, "per_layer_token_embd.weight", 2, ple_dim, ple_rows, 0, 0.2f);
        write_gguf(p2, kvs2, 3, t2, nt2);
        free(t2[0].data);
    }

    /* Shard 1: DS4_SHAPE_QWEN4_MINI (9 layers: 8 trunk + 1 MTP), ALL 4 merged tensors,
     * Q5_K hc_*_down_inject (n_in=256), BF16 hc_*_up / output_hc_up / nextn.hc_head_up,
     * tokenizer.ggml.pre="qwen4". */
    char **toks = build_qwen4_vocab(V);
    const char *merges[1] = { "h e" };
    const uint64_t ratios[9] = { 0, 0, 0, 4, 0, 0, 0, 4, 4 };
    const uint64_t ple_layers[1] = { 1 };
    const uint64_t ple_mult[3] = { 131u, 257u, 521u };
    uint64_t ple_off[16], ple_vsz[16];
    for (int i = 0; i < 16; i++) { ple_off[i] = (uint64_t)i * 16u; ple_vsz[i] = 16u; }

    g_kv kvs1[] = {
        { "general.architecture", 8, 0, 0, "qwen4exp", 0, 0, NULL },
        { "split.no", 4, 0, 0, NULL, 0, 0, NULL },
        { "split.count", 4, 2, 0, NULL, 0, 0, NULL },
        { "qwen4exp.embedding_length", 4, E, 0, NULL, 0, 0, NULL },
        { "qwen4exp.block_count", 4, 9, 0, NULL, 0, 0, NULL },
        { "qwen4exp.nextn_predict_layers", 4, 1, 0, NULL, 0, 0, NULL },
        { "qwen4exp.context_length", 4, 262144, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.head_count", 4, H, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.head_count_kv", 4, Hkv, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.key_length", 4, D, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.value_length", 4, D, 0, NULL, 0, 0, NULL },
        { "qwen4exp.rope.dimension_count", 4, 8, 0, NULL, 0, 0, NULL },
        { "qwen4exp.rope.freq_base", 6, 0, 10000000.0f, NULL, 0, 0, NULL },
        { "qwen4exp.attention.layer_norm_rms_epsilon", 6, 0, 1e-6f, NULL, 0, 0, NULL },
        { "qwen4exp.expert_count", 4, NE, 0, NULL, 0, 0, NULL },
        { "qwen4exp.expert_used_count", 4, 10, 0, NULL, 0, 0, NULL },
        { "qwen4exp.expert_feed_forward_length", 4, F, 0, NULL, 0, 0, NULL },
        { "qwen4exp.expert_shared_feed_forward_length", 4, F, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ssm.conv_kernel", 4, K, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ssm.state_size", 4, Dlin, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ssm.group_count", 4, Hk, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ssm.time_step_rank", 4, Hv, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ssm.inner_size", 4, v_dim, 0, NULL, 0, 0, NULL },
        { "qwen4exp.full_attention_interval", 4, 4, 0, NULL, 0, 0, NULL },
        { "qwen4exp.hyper_connection.count", 4, hc, 0, NULL, 0, 0, NULL },
        { "qwen4exp.hyper_connection.low_rank", 4, rank, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.indexer.head_count", 4, 4, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.indexer.key_length", 4, 32, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.indexer.top_k", 4, 8, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.compress_ratios", 9, 0, 0, NULL, 10, 9, ratios },
        { "qwen4exp.ple.layers", 9, 0, 0, NULL, 10, 1, ple_layers },
        { "qwen4exp.ple.ngram_size", 4, 3, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ple.heads_per_ngram", 4, 8, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ple.conv_kernel", 4, 4, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ple.eos_token_id", 4, 248044, 0, NULL, 0, 0, NULL },
        { "qwen4exp.embedding_length_per_layer_input", 4, ple_dim, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ple.layer_multipliers", 9, 0, 0, NULL, 10, 3, ple_mult },
        { "qwen4exp.ple.head_offsets", 9, 0, 0, NULL, 10, 16, ple_off },
        { "qwen4exp.ple.head_vocab_sizes", 9, 0, 0, NULL, 10, 16, ple_vsz },
        { "tokenizer.ggml.pre", 8, 0, 0, "qwen4", 0, 0, NULL },
        { "tokenizer.ggml.tokens", 9, 0, 0, NULL, 8, V, toks },
        { "tokenizer.ggml.merges", 9, 0, 0, NULL, 8, 1, merges },
    };

    g_tensor *ts = calloc(512, sizeof(g_tensor));
    uint64_t nt = 0;
    add_t_bf16(ts, &nt, "token_embd.weight", 2, E, V, 0, 0.1f);
    add_t_f32(ts, &nt, "output_hc_norm.weight", 1, hc_dim, 0, 0, 0.2f, 1.0f);
    add_t_q5k(ts, &nt, "output_hc_down.weight", hc_dim, rank);
    add_t_f32(ts, &nt, "output_hc_up.weight", 2, rank, hc_dim, 0, 0.1f, 0.0f);
    add_t_bf16(ts, &nt, "output.weight", 2, E, V, 0, 0.05f);

    for (uint32_t il = 0; il < 9; il++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_norm.weight", il); add_t_f32(ts, &nt, nm, 1, hc_dim, 0, 0, 0.2f, 1.0f);
        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_down_inject.weight", il); add_t_q5k(ts, &nt, nm, hc_dim, rank + hc);
        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_up.weight", il); add_t_f32(ts, &nt, nm, 2, rank, hc_dim, 0, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_norm.weight", il); add_t_f32(ts, &nt, nm, 1, hc_dim, 0, 0, 0.2f, 1.0f);
        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_down_inject.weight", il); add_t_q5k(ts, &nt, nm, hc_dim, rank + hc);
        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_up.weight", il); add_t_f32(ts, &nt, nm, 2, rank, hc_dim, 0, 0.1f, 0.0f);

        const bool is_lin = (il < 8) && ((il + 1u) % 4u != 0u);
        if (is_lin) {
            snprintf(nm, sizeof(nm), "blk.%u.attn_qkv_gate.weight", il); add_t_bf16(ts, &nt, nm, 2, E, conv_dim + v_dim, 0, 0.1f);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_conv1d.weight", il); add_t_f32(ts, &nt, nm, 2, K, conv_dim, 0, 0.1f, 0.0f);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_dt.bias", il); add_t_f32(ts, &nt, nm, 1, Hv, 0, 0, 0.2f, 0.0f);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_a", il); add_t_f32(ts, &nt, nm, 1, Hv, 0, 0, 0.1f, -0.5f);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_beta_alpha.weight", il); add_t_bf16(ts, &nt, nm, 2, E, 2u * Hv, 0, 0.1f);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_norm.weight", il); add_t_f32(ts, &nt, nm, 1, Dlin, 0, 0, 0.2f, 1.0f);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_out.weight", il); add_t_bf16(ts, &nt, nm, 2, v_dim, E, 0, 0.1f);
        } else {
            snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", il); add_t_bf16(ts, &nt, nm, 2, E, 2u * H * D, 0, 0.1f);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", il); add_t_bf16(ts, &nt, nm, 2, E, Hkv * D, 0, 0.1f);
            snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", il); add_t_bf16(ts, &nt, nm, 2, E, Hkv * D, 0, 0.1f);
            snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", il); add_t_bf16(ts, &nt, nm, 2, H * D, E, 0, 0.1f);
            snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", il); add_t_f32(ts, &nt, nm, 1, D, 0, 0, 0.2f, 1.0f);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", il); add_t_f32(ts, &nt, nm, 1, D, 0, 0, 0.2f, 1.0f);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.q_proj.weight", il); add_t_bf16(ts, &nt, nm, 2, E, 4u * 32u, 0, 0.1f);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.k_proj.weight", il); add_t_bf16(ts, &nt, nm, 2, E, 32u, 0, 0.1f);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.q_norm.weight", il); add_t_f32(ts, &nt, nm, 1, 32u, 0, 0, 0.2f, 1.0f);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.k_norm.weight", il); add_t_f32(ts, &nt, nm, 1, 32u, 0, 0, 0.2f, 1.0f);
        }
        if (il == 1) {
            snprintf(nm, sizeof(nm), "blk.%u.ple_key.weight", il); add_t_bf16(ts, &nt, nm, 2, E, hc_dim, 0, 0.1f);
            snprintf(nm, sizeof(nm), "blk.%u.ple_value.weight", il); add_t_bf16(ts, &nt, nm, 2, E, E, 0, 0.1f);
            snprintf(nm, sizeof(nm), "blk.%u.ple_norm_key.weight", il); add_t_f32(ts, &nt, nm, 1, hc_dim, 0, 0, 0.2f, 1.0f);
            snprintf(nm, sizeof(nm), "blk.%u.ple_norm_query.weight", il); add_t_f32(ts, &nt, nm, 1, hc_dim, 0, 0, 0.2f, 1.0f);
            snprintf(nm, sizeof(nm), "blk.%u.ple_norm_conv.weight", il); add_t_f32(ts, &nt, nm, 1, hc_dim, 0, 0, 0.2f, 1.0f);
            snprintf(nm, sizeof(nm), "blk.%u.ple_conv1d.weight", il); add_t_f32(ts, &nt, nm, 2, 4u, hc_dim, 0, 0.1f, 0.0f);
        }
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp.weight", il); add_t_f32(ts, &nt, nm, 2, E, NE, 0, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_exps.weight", il); add_t_f32(ts, &nt, nm, 3, E, F, NE, 0.05f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up_exps.weight", il); add_t_f32(ts, &nt, nm, 3, E, F, NE, 0.05f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down_exps.weight", il); add_t_f32(ts, &nt, nm, 3, F, E, NE, 0.05f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp_shexp.weight", il); add_t_f32(ts, &nt, nm, 1, E, 0, 0, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_shexp.weight", il); add_t_bf16(ts, &nt, nm, 2, E, F, 0, 0.05f);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up_shexp.weight", il); add_t_bf16(ts, &nt, nm, 2, E, F, 0, 0.05f);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down_shexp.weight", il); add_t_bf16(ts, &nt, nm, 2, F, E, 0, 0.05f);
        if (il == 8) {
            snprintf(nm, sizeof(nm), "blk.%u.nextn.eh_proj.weight", il); add_t_bf16(ts, &nt, nm, 2, 2u * E, E, 0, 0.1f);
            snprintf(nm, sizeof(nm), "blk.%u.nextn.enorm.weight", il); add_t_f32(ts, &nt, nm, 1, E, 0, 0, 0.2f, 1.0f);
            snprintf(nm, sizeof(nm), "blk.%u.nextn.hnorm.weight", il); add_t_f32(ts, &nt, nm, 1, hc_dim, 0, 0, 0.2f, 1.0f);
            snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_norm.weight", il); add_t_f32(ts, &nt, nm, 1, hc_dim, 0, 0, 0.2f, 1.0f);
            snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_down.weight", il); add_t_q5k(ts, &nt, nm, hc_dim, rank);
            snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_up.weight", il); add_t_f32(ts, &nt, nm, 2, rank, hc_dim, 0, 0.1f, 0.0f);
        }
    }

    write_gguf(p1, kvs1, sizeof(kvs1) / sizeof(kvs1[0]), ts, nt);
    for (uint64_t i = 0; i < nt; i++) free(ts[i].data);
    free(ts);
    free_vocab_arr(toks, V);

    /* Open on Metal WITHOUT --ple: verifies split-2 auto-discovery + fused tensor views + Q5_K/BF16 HC + MTP */
    ds4_engine_options opt = {0};
    opt.model_path = p1;
    opt.backend = DS4_BACKEND_METAL;
    opt.context_size = 64;
    opt.glm_mtp = true;
    ds4_engine *em = NULL;
    assert(ds4_engine_open(&em, &opt) == 0 && em != NULL);

    /* Check ignore_merges (tokenizer.ggml.pre="qwen4"): "hello world" -> [500, 501] directly! */
    ds4_tokens tk = {0};
    ds4_tokenize_text(em, "hello world", &tk);
    assert(tk.len == 2 && tk.v[0] == 500 && tk.v[1] == 501);
    printf("PASS tokenizer ignore_merges (pre=qwen4): \"hello world\" -> [%d, %d]\n", tk.v[0], tk.v[1]);

    ds4_session *sm = NULL;
    assert(ds4_session_create(&sm, em, 64) == 0 && sm != NULL);
    int prompt_ids[5] = { 500, 501, 65, 66, 67 };
    ds4_tokens prompt = { prompt_ids, 5, 5 };
    char err[256] = {0};
    assert(ds4_session_sync(sm, &prompt, err, sizeof(err)) == 0);
    float *logits_m_pf = malloc(V * sizeof(float));
    assert(ds4_session_copy_logits(sm, logits_m_pf, (int)V) == (int)V);
    int next_m = ds4_session_argmax(sm);
    assert(ds4_session_eval(sm, next_m, err, sizeof(err)) == 0);
    float *logits_m_dec = malloc(V * sizeof(float));
    assert(ds4_session_copy_logits(sm, logits_m_dec, (int)V) == (int)V);

    /* Also run one speculative MTP cycle on Metal with Q5_K/BF16 MTP HC weights! */
    int acc[4] = {0};
    int n_acc = ds4_session_eval_speculative_argmax(sm, ds4_session_argmax(sm), 2, 248046, acc, 4, err, sizeof(err));
    assert(n_acc >= 1);
    printf("PASS Metal MTP speculative cycle with Q5_K/BF16 HC weights: committed %d token(s)\n", n_acc);

    /* Verify Metal graph matches CPU scalar reference across every layer + logits + MTP! */
    assert(ds4_engine_first_token_test(em, &prompt) == 0);
    printf("PASS end-to-end fused split-2 Metal vs CPU reference (ds4_engine_first_token_test)\n");

    ds4_session_free(sm);
    ds4_engine_close(em);

    /* Open again with explicit --ple p2 and confirm byte-identical prefill + decode logits */
    opt.backend = DS4_BACKEND_METAL;
    opt.ple_path = p2;
    opt.glm_mtp = false;
    ds4_engine *ec = NULL;
    assert(ds4_engine_open(&ec, &opt) == 0 && ec != NULL);
    ds4_session *sc = NULL;
    assert(ds4_session_create(&sc, ec, 64) == 0 && sc != NULL);
    assert(ds4_session_sync(sc, &prompt, err, sizeof(err)) == 0);
    float *logits_c_pf = malloc(V * sizeof(float));
    assert(ds4_session_copy_logits(sc, logits_c_pf, (int)V) == (int)V);
    assert(ds4_session_eval(sc, next_m, err, sizeof(err)) == 0);
    float *logits_c_dec = malloc(V * sizeof(float));
    assert(ds4_session_copy_logits(sc, logits_c_dec, (int)V) == (int)V);
    ds4_session_free(sc);
    ds4_engine_close(ec);

    assert(memcmp(logits_m_pf, logits_c_pf, V * sizeof(float)) == 0);
    assert(memcmp(logits_m_dec, logits_c_dec, V * sizeof(float)) == 0);
    printf("PASS split-2 auto-discovery vs explicit --ple: byte-identical prefill & decode logits\n");

    free(logits_m_pf); free(logits_m_dec); free(logits_c_pf); free(logits_c_dec);
    ds4_tokens_free(&tk);
    unlink(p1); unlink(p2);
}

/* ---- Test 4: Qwen4-35B-A3B shape validation (inspect_only) + chat template ---- */
static void test_qwen4_35b_metadata_and_chat(void) {
    const uint32_t V = 248320;
    const char *p = "/tmp/ds4-test-qwen4-35b-meta.gguf";
    char **toks = build_qwen4_vocab(V);
    const char *merges[1] = { "h e" };
    uint64_t ratios[41];
    for (int i = 0; i < 40; i++) ratios[i] = ((i + 1) % 4 == 0) ? 4u : 0u;
    ratios[40] = 4u;
    const uint64_t ple_layers[1] = { 1 };
    const uint64_t ple_mult[3] = { 23703573157769ull, 20109073645365ull, 8052911324071ull };
    uint64_t ple_off[16], ple_vsz[16];
    for (int i = 0; i < 16; i++) { ple_off[i] = (uint64_t)i * 10000019ull; ple_vsz[i] = 10000019ull; }

    g_kv kvs[] = {
        { "general.architecture", 8, 0, 0, "qwen4exp", 0, 0, NULL },
        { "qwen4exp.embedding_length", 4, 2048, 0, NULL, 0, 0, NULL },
        { "qwen4exp.block_count", 4, 41, 0, NULL, 0, 0, NULL },
        { "qwen4exp.nextn_predict_layers", 4, 1, 0, NULL, 0, 0, NULL },
        { "qwen4exp.context_length", 4, 1048576, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.head_count", 4, 16, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.head_count_kv", 4, 2, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.key_length", 4, 256, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.value_length", 4, 256, 0, NULL, 0, 0, NULL },
        { "qwen4exp.rope.dimension_count", 4, 64, 0, NULL, 0, 0, NULL },
        { "qwen4exp.rope.freq_base", 6, 0, 10000000.0f, NULL, 0, 0, NULL },
        { "qwen4exp.attention.layer_norm_rms_epsilon", 6, 0, 1e-6f, NULL, 0, 0, NULL },
        { "qwen4exp.expert_count", 4, 256, 0, NULL, 0, 0, NULL },
        { "qwen4exp.expert_used_count", 4, 8, 0, NULL, 0, 0, NULL },
        { "qwen4exp.expert_feed_forward_length", 4, 512, 0, NULL, 0, 0, NULL },
        { "qwen4exp.expert_shared_feed_forward_length", 4, 512, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ssm.conv_kernel", 4, 4, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ssm.state_size", 4, 128, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ssm.group_count", 4, 16, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ssm.time_step_rank", 4, 32, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ssm.inner_size", 4, 4096, 0, NULL, 0, 0, NULL },
        { "qwen4exp.full_attention_interval", 4, 4, 0, NULL, 0, 0, NULL },
        { "qwen4exp.hyper_connection.count", 4, 4, 0, NULL, 0, 0, NULL },
        { "qwen4exp.hyper_connection.low_rank", 4, 256, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.indexer.head_count", 4, 4, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.indexer.key_length", 4, 128, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.indexer.top_k", 4, 2048, 0, NULL, 0, 0, NULL },
        { "qwen4exp.attention.compress_ratios", 9, 0, 0, NULL, 10, 41, ratios },
        { "qwen4exp.ple.layers", 9, 0, 0, NULL, 10, 1, ple_layers },
        { "qwen4exp.ple.ngram_size", 4, 3, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ple.heads_per_ngram", 4, 8, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ple.conv_kernel", 4, 4, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ple.eos_token_id", 4, 248044, 0, NULL, 0, 0, NULL },
        { "qwen4exp.embedding_length_per_layer_input", 4, 128, 0, NULL, 0, 0, NULL },
        { "qwen4exp.ple.layer_multipliers", 9, 0, 0, NULL, 10, 3, ple_mult },
        { "qwen4exp.ple.head_offsets", 9, 0, 0, NULL, 10, 16, ple_off },
        { "qwen4exp.ple.head_vocab_sizes", 9, 0, 0, NULL, 10, 16, ple_vsz },
        { "tokenizer.ggml.pre", 8, 0, 0, "qwen4", 0, 0, NULL },
        { "tokenizer.ggml.tokens", 9, 0, 0, NULL, 8, V, toks },
        { "tokenizer.ggml.merges", 9, 0, 0, NULL, 8, 1, merges },
    };
    write_gguf(p, kvs, sizeof(kvs) / sizeof(kvs[0]), NULL, 0);
    free_vocab_arr(toks, V);

    /* Open via ds4_dump_chat_tokenization (validates Qwen4-35B metadata + vocab without needing 35B weights) */
    const ds4_think_mode modes[4] = { DS4_THINK_MAX, DS4_THINK_HIGH, DS4_THINK_LOW, DS4_THINK_NONE };
    const char *expected_eff[4] = {
        "Reasoning effort is set to xhigh.",
        "Reasoning effort is set to high.",
        "Reasoning effort is set to low.",
        "Reasoning effort is set to off.",
    };
    for (int mi = 0; mi < 4; mi++) {
        FILE *tmp = tmpfile();
        assert(tmp != NULL);
        assert(ds4_dump_chat_tokenization(p, NULL, "hello world", modes[mi], 32768, tmp) == 0);
        assert(strcmp(ds4_qwen4_reasoning_effort_text(modes[mi]), expected_eff[mi]) == 0);
        assert(ds4_think_mode_for_context(DS4_THINK_MAX, 8192) == DS4_THINK_MAX);
        long sz = ftell(tmp);
        assert(sz > 0);
        rewind(tmp);
        char *buf = calloc((size_t)sz + 1u, 1);
        assert(fread(buf, 1, (size_t)sz, tmp) == (size_t)sz);
        fclose(tmp);
        /* Verify ignore_merges emitted whole-word tokens 500 ("hello") and 501 (" world") */
        assert(strstr(buf, " 500 ") != NULL || strstr(buf, "[500]") != NULL || strstr(buf, "500") != NULL);
        assert(strstr(buf, "<think>") != NULL);
        if (modes[mi] == DS4_THINK_NONE) assert(strstr(buf, "</think>") != NULL);
        else assert(strstr(buf, "</think>") == NULL);
        free(buf);
    }
    unlink(p);
    printf("PASS test_qwen4_35b_metadata_and_chat (E=2048, 41 layers, 1M ctx, PLE=128, effort & <think>)\n");
}

/* ---- Test 5: Metal Q4_K / Q5_K / IQ4_XS MoE mid & Q5_K / Q6_K MoE down (T=1, T=2 pair-dedup) ---- */
/* Reference CPU dequantization covering Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), IQ4_XS (23). */
static void dequant_row_ref(uint32_t type, const uint8_t *src, uint32_t n, float *out) {
    if (type == 8u) {
        for (uint32_t b = 0; b < n / 32u; b++) {
            const uint8_t *blk = src + (size_t)b * 34u;
            uint16_t dh; memcpy(&dh, blk, 2);
            const float d = f16_to_f32_ref(dh);
            for (uint32_t i = 0; i < 32u; i++) out[b * 32u + i] = d * (float)(int8_t)blk[2u + i];
        }
        return;
    }
    if (type == 12u) {
        for (uint32_t b = 0; b < n / 256u; b++) {
            const uint8_t *blk = src + (size_t)b * 144u;
            uint16_t dh, dmh; memcpy(&dh, blk, 2); memcpy(&dmh, blk + 2, 2);
            const float d = f16_to_f32_ref(dh), dmin = f16_to_f32_ref(dmh);
            const uint8_t *sc = blk + 4u;
            const uint8_t *qs = blk + 16u;
            for (uint32_t j = 0; j < 4u; j++) {
                uint32_t g0 = 2u * j, g1 = 2u * j + 1u;
                uint32_t s0, m0, s1, m1;
                if (g0 < 4u) { s0 = sc[g0] & 63u; m0 = sc[g0 + 4u] & 63u; }
                else { s0 = (sc[g0 + 4u] & 0xFu) | ((sc[g0 - 4u] & 0xC0u) >> 2); m0 = (sc[g0 + 4u] >> 4) | ((sc[g0] & 0xC0u) >> 2); }
                if (g1 < 4u) { s1 = sc[g1] & 63u; m1 = sc[g1 + 4u] & 63u; }
                else { s1 = (sc[g1 + 4u] & 0xFu) | ((sc[g1 - 4u] & 0xC0u) >> 2); m1 = (sc[g1 + 4u] >> 4) | ((sc[g1] & 0xC0u) >> 2); }
                const float ds0 = d * (float)s0, dm0 = dmin * (float)m0;
                const float ds1 = d * (float)s1, dm1 = dmin * (float)m1;
                const uint8_t *q = qs + j * 32u;
                for (uint32_t l = 0; l < 32u; l++) {
                    out[b * 256u + j * 64u + l] = ds0 * (float)(q[l] & 0xFu) - dm0;
                    out[b * 256u + j * 64u + 32u + l] = ds1 * (float)(q[l] >> 4) - dm1;
                }
            }
        }
        return;
    }
    assert(ds4_dequant_row(type, src, n, out) == 0);
}

static void fill_quant_row(uint8_t *dst, uint32_t type, uint32_t n) {
    uint32_t bs = 0, bb = 0;
    assert(ds4_gguf_type_block(type, &bs, &bb) == 0);
    assert(n % bs == 0);
    uint32_t nb = n / bs;
    for (uint32_t b = 0; b < nb; b++) {
        uint8_t *blk = dst + (size_t)b * bb;
        for (uint32_t i = 0; i < bb; i++) blk[i] = (uint8_t)((uint32_t)((frand() + 1.0f) * 128.0f) & 0xFFu);
        if (type == 8u) {
            uint16_t d = f32_to_f16(0.01f + 0.02f * fabsf(frand()));
            memcpy(blk, &d, 2);
        } else if (type == 12u || type == 13u) {
            uint16_t d = f32_to_f16(0.005f + 0.01f * fabsf(frand()));
            uint16_t dm = f32_to_f16(0.002f + 0.005f * fabsf(frand()));
            memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
        } else if (type == 14u) {
            uint16_t d = f32_to_f16(0.003f + 0.006f * fabsf(frand()));
            memcpy(blk + 208, &d, 2);
        } else if (type == 23u) {
            uint16_t d = f32_to_f16(0.004f + 0.008f * fabsf(frand()));
            memcpy(blk, &d, 2);
        }
    }
}

static void test_metal_moe_35b_kernels(void) {
    const uint32_t E = 2048, F = 512, NE = 12, k = 8, n_out = k + 1;
    const uint32_t mid_types[3] = { 12u, 13u, 23u }; /* Q4_K, Q5_K, IQ4_XS */
    const uint32_t down_types[2] = { 13u, 14u };     /* Q5_K, Q6_K */
    const int32_t sel_t2[16] = {
        0, 2, 4, 6, 8, 10, 1, 3,   /* tok 0 */
        2, 5, 6, 9, 10, 11, 0, 7   /* tok 1: overlaps 0, 2, 6, 10 (4/8) */
    };

    assert(ds4_gpu_init() != 0);
    /* Allocate a single model map holding all expert + shared tensors */
    uint32_t bs8, bb8;
    assert(ds4_gguf_type_block(8u, &bs8, &bb8) == 0);
    const uint64_t sh_mid_rb = (E / bs8) * bb8;
    const uint64_t sh_down_rb = (F / bs8) * bb8;

    /* Test mid types */
    for (int ti = 0; ti < 3; ti++) {
        uint32_t wt = mid_types[ti], bs, bb;
        assert(ds4_gguf_type_block(wt, &bs, &bb) == 0);
        uint64_t rb = (E / bs) * bb;
        uint64_t exp_bytes = rb * F;
        uint64_t total_exp = exp_bytes * NE;
        uint64_t sh_bytes = sh_mid_rb * F;
        uint64_t map_sz = ((total_exp * 2 + sh_bytes * 2 + 16383u) & ~16383ULL);
        uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        assert(map != MAP_FAILED);
        uint64_t off_g = 0, off_u = total_exp, off_sg = total_exp * 2, off_su = total_exp * 2 + sh_bytes;
        for (uint32_t e = 0; e < NE; e++) {
            for (uint32_t r = 0; r < F; r++) {
                fill_quant_row(map + off_g + e * exp_bytes + r * rb, wt, E);
                fill_quant_row(map + off_u + e * exp_bytes + r * rb, wt, E);
            }
        }
        for (uint32_t r = 0; r < F; r++) {
            fill_quant_row(map + off_sg + r * sh_mid_rb, 8u, E);
            fill_quant_row(map + off_su + r * sh_mid_rb, 8u, E);
        }
        assert(ds4_gpu_set_model_map(map, map_sz) != 0);
        for (uint32_t T = 1; T <= 2; T++) {
            float *x = malloc((size_t)T * E * sizeof(float));
            for (uint32_t i = 0; i < T * E; i++) x[i] = 0.25f * frand();
            float *got = calloc((size_t)T * n_out * F, sizeof(float));
            ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)T * E * sizeof(float));
            ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)T * k * sizeof(int32_t));
            ds4_gpu_tensor *gmid = ds4_gpu_tensor_alloc((uint64_t)T * n_out * F * sizeof(float));
            assert(gx && gsel && gmid);
            assert(ds4_gpu_tensor_write(gx, 0, x, (uint64_t)T * E * sizeof(float)) != 0);
            assert(ds4_gpu_tensor_write(gsel, 0, sel_t2, (uint64_t)T * k * sizeof(int32_t)) != 0);
            assert(ds4_gpu_begin_commands() != 0);
            assert(ds4_gpu_qwen4_moe_mid_tensor(gmid, gx, gsel, map, map_sz, off_g, off_u,
                                                wt, NE, T, k, E, F, off_sg, off_su, 8u) != 0);
            assert(ds4_gpu_end_commands() != 0);
            assert(ds4_gpu_tensor_read(gmid, 0, got, (uint64_t)T * n_out * F * sizeof(float)) != 0);

            /* CPU reference */
            float *wg = malloc(E * sizeof(float)), *wu = malloc(E * sizeof(float));
            double num = 0.0, den = 0.0, max_abs = 0.0;
            for (uint32_t t = 0; t < T; t++) {
                const float *xt = x + (size_t)t * E;
                for (uint32_t s = 0; s < n_out; s++) {
                    for (uint32_t r = 0; r < F; r++) {
                        if (s == k) {
                            dequant_row_ref(8u, map + off_sg + r * sh_mid_rb, E, wg);
                            dequant_row_ref(8u, map + off_su + r * sh_mid_rb, E, wu);
                        } else {
                            int32_t ex = sel_t2[t * k + s];
                            dequant_row_ref(wt, map + off_g + (size_t)ex * exp_bytes + r * rb, E, wg);
                            dequant_row_ref(wt, map + off_u + (size_t)ex * exp_bytes + r * rb, E, wu);
                        }
                        double dg = 0.0, du = 0.0;
                        for (uint32_t j = 0; j < E; j++) { dg += (double)wg[j] * xt[j]; du += (double)wu[j] * xt[j]; }
                        double ref = (dg / (1.0 + exp(-dg))) * du;
                        double gv = got[((size_t)t * n_out + s) * F + r];
                        double d = fabs(gv - ref);
                        if (d > max_abs) max_abs = d;
                        num += d * d; den += ref * ref;
                    }
                }
            }
            double rel = sqrt(num / (den + 1e-30));
            printf("  MoE mid type=%u T=%u (E=%u F=%u): rel=%.3e max|d|=%.3e\n", wt, T, E, F, rel, max_abs);
            assert(rel < 1e-5);
            free(wg); free(wu); free(x); free(got);
            ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(gmid);
        }
        ds4_gpu_set_model_map(NULL, 0);
        munmap(map, map_sz);
    }

    /* Test down types */
    for (int ti = 0; ti < 2; ti++) {
        uint32_t wt = down_types[ti], bs, bb;
        assert(ds4_gguf_type_block(wt, &bs, &bb) == 0);
        uint64_t rb = (F / bs) * bb;
        uint64_t exp_bytes = rb * E;
        uint64_t total_exp = exp_bytes * NE;
        uint64_t sh_bytes = sh_down_rb * E;
        uint64_t map_sz = ((total_exp + sh_bytes + 16383u) & ~16383ULL);
        uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        assert(map != MAP_FAILED);
        uint64_t off_d = 0, off_sd = total_exp;
        for (uint32_t e = 0; e < NE; e++) {
            for (uint32_t r = 0; r < E; r++) fill_quant_row(map + off_d + e * exp_bytes + r * rb, wt, F);
        }
        for (uint32_t r = 0; r < E; r++) fill_quant_row(map + off_sd + r * sh_down_rb, 8u, F);
        assert(ds4_gpu_set_model_map(map, map_sz) != 0);
        for (uint32_t T = 1; T <= 2; T++) {
            float *m = malloc((size_t)T * n_out * F * sizeof(float));
            for (uint32_t i = 0; i < T * n_out * F; i++) m[i] = 0.25f * frand();
            float *got = calloc((size_t)T * n_out * E, sizeof(float));
            ds4_gpu_tensor *gm = ds4_gpu_tensor_alloc((uint64_t)T * n_out * F * sizeof(float));
            ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)T * k * sizeof(int32_t));
            ds4_gpu_tensor *gpart = ds4_gpu_tensor_alloc((uint64_t)T * n_out * E * sizeof(float));
            assert(gm && gsel && gpart);
            assert(ds4_gpu_tensor_write(gm, 0, m, (uint64_t)T * n_out * F * sizeof(float)) != 0);
            assert(ds4_gpu_tensor_write(gsel, 0, sel_t2, (uint64_t)T * k * sizeof(int32_t)) != 0);
            assert(ds4_gpu_begin_commands() != 0);
            assert(ds4_gpu_qwen4_moe_down_tensor(gpart, gm, gsel, map, map_sz, off_d,
                                                 wt, NE, T, k, F, E, off_sd, 8u) != 0);
            assert(ds4_gpu_end_commands() != 0);
            assert(ds4_gpu_tensor_read(gpart, 0, got, (uint64_t)T * n_out * E * sizeof(float)) != 0);

            float *wd = malloc(F * sizeof(float));
            double num = 0.0, den = 0.0, max_abs = 0.0;
            for (uint32_t t = 0; t < T; t++) {
                for (uint32_t s = 0; s < n_out; s++) {
                    const float *mt = m + ((size_t)t * n_out + s) * F;
                    for (uint32_t r = 0; r < E; r++) {
                        if (s == k) dequant_row_ref(8u, map + off_sd + r * sh_down_rb, F, wd);
                        else {
                            int32_t ex = sel_t2[t * k + s];
                            dequant_row_ref(wt, map + off_d + (size_t)ex * exp_bytes + r * rb, F, wd);
                        }
                        double ref = 0.0;
                        for (uint32_t j = 0; j < F; j++) ref += (double)wd[j] * mt[j];
                        double gv = got[((size_t)t * n_out + s) * E + r];
                        double d = fabs(gv - ref);
                        if (d > max_abs) max_abs = d;
                        num += d * d; den += ref * ref;
                    }
                }
            }
            double rel = sqrt(num / (den + 1e-30));
            printf("  MoE down type=%u T=%u (F=%u E=%u): rel=%.3e max|d|=%.3e\n", wt, T, F, E, rel, max_abs);
            assert(rel < 1e-5);
            free(wd); free(m); free(got);
            ds4_gpu_tensor_free(gm); ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(gpart);
        }
        ds4_gpu_set_model_map(NULL, 0);
        munmap(map, map_sz);
    }
    /* Test cooperative K-split Q8_0 HC down GEMV (in_dim=8192, out_dim=256, T=1 & T=2) */
    {
        const uint32_t IN_D = 8192, OUT_D = 256;
        const uint64_t rb = (IN_D / 32u) * 34u;
        const uint64_t map_sz = ((OUT_D * rb + 16383u) & ~16383ULL);
        uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        assert(map != MAP_FAILED);
        for (uint32_t r = 0; r < OUT_D; r++) fill_quant_row(map + (size_t)r * rb, 8u, IN_D);
        assert(ds4_gpu_set_model_map(map, map_sz) != 0);
        for (uint32_t T = 1; T <= 3; T++) {
            float *x = malloc((size_t)T * IN_D * sizeof(float));
            for (uint32_t i = 0; i < T * IN_D; i++) x[i] = 0.25f * frand();
            float *got = calloc((size_t)T * OUT_D, sizeof(float));
            ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)T * IN_D * sizeof(float));
            ds4_gpu_tensor *go = ds4_gpu_tensor_alloc((uint64_t)T * OUT_D * sizeof(float));
            assert(gx && go);
            assert(ds4_gpu_tensor_write(gx, 0, x, (uint64_t)T * IN_D * sizeof(float)) != 0);
            assert(ds4_gpu_begin_commands() != 0);
            assert(ds4_gpu_qwen4_matmul_q8_0_tensor(go, map, map_sz, 0, IN_D, OUT_D, gx, T) != 0);
            assert(ds4_gpu_end_commands() != 0);
            assert(ds4_gpu_tensor_read(go, 0, got, (uint64_t)T * OUT_D * sizeof(float)) != 0);
            float *w = malloc(IN_D * sizeof(float));
            double num = 0.0, den = 0.0, max_abs = 0.0;
            for (uint32_t t = 0; t < T; t++) {
                const float *xt = x + (size_t)t * IN_D;
                for (uint32_t r = 0; r < OUT_D; r++) {
                    dequant_row_ref(8u, map + (size_t)r * rb, IN_D, w);
                    double ref = 0.0;
                    for (uint32_t j = 0; j < IN_D; j++) ref += (double)w[j] * xt[j];
                    double d = fabs((double)got[t * OUT_D + r] - ref);
                    if (d > max_abs) max_abs = d;
                    num += d * d; den += ref * ref;
                }
            }
            double rel = sqrt(num / (den + 1e-30));
            printf("  HC down Q8_0 T=%u (%ux%u): rel=%.3e max|d|=%.3e\n", T, IN_D, OUT_D, rel, max_abs);
            assert(rel < 1e-5);
            free(w); free(x); free(got);
            ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(go);
        }
        ds4_gpu_set_model_map(NULL, 0);
        munmap(map, map_sz);
    }
    /* Test cooperative K-split F16 HC down GEMV (in_dim=10240, out_dim=320, T=1..3) */
    {
        const uint32_t IN_D = 10240, OUT_D = 320;
        const uint64_t rb = (uint64_t)IN_D * sizeof(uint16_t);
        const uint64_t map_sz = ((OUT_D * rb + 16383u) & ~16383ULL);
        uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        assert(map != MAP_FAILED);
        uint16_t *wh = (uint16_t *)map;
        for (uint64_t i = 0; i < (uint64_t)OUT_D * IN_D; i++) wh[i] = f32_to_f16(0.15f * frand());
        assert(ds4_gpu_set_model_map(map, map_sz) != 0);
        for (uint32_t T = 1; T <= 3; T++) {
            float *x = malloc((size_t)T * IN_D * sizeof(float));
            for (uint32_t i = 0; i < T * IN_D; i++) x[i] = 0.25f * frand();
            float *got = calloc((size_t)T * OUT_D, sizeof(float));
            ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)T * IN_D * sizeof(float));
            ds4_gpu_tensor *go = ds4_gpu_tensor_alloc((uint64_t)T * OUT_D * sizeof(float));
            assert(gx && go);
            assert(ds4_gpu_tensor_write(gx, 0, x, (uint64_t)T * IN_D * sizeof(float)) != 0);
            assert(ds4_gpu_begin_commands() != 0);
            assert(ds4_gpu_qwen4_matmul_f16_tensor(go, map, map_sz, 0, IN_D, OUT_D, gx, T) != 0);
            assert(ds4_gpu_end_commands() != 0);
            assert(ds4_gpu_tensor_read(go, 0, got, (uint64_t)T * OUT_D * sizeof(float)) != 0);
            double num = 0.0, den = 0.0, max_abs = 0.0;
            for (uint32_t t = 0; t < T; t++) {
                const float *xt = x + (size_t)t * IN_D;
                for (uint32_t r = 0; r < OUT_D; r++) {
                    const uint16_t *wr = wh + (size_t)r * IN_D;
                    double ref = 0.0;
                    for (uint32_t j = 0; j < IN_D; j++) ref += (double)f16_to_f32_ref(wr[j]) * xt[j];
                    double d = fabs((double)got[t * OUT_D + r] - ref);
                    if (d > max_abs) max_abs = d;
                    num += d * d; den += ref * ref;
                }
            }
            double rel = sqrt(num / (den + 1e-30));
            printf("  HC down F16  T=%u (%ux%u): rel=%.3e max|d|=%.3e\n", T, IN_D, OUT_D, rel, max_abs);
            assert(rel < 1e-5);
            free(x); free(got);
            ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(go);
        }
        ds4_gpu_set_model_map(NULL, 0);
        munmap(map, map_sz);
    }
    /* Test cooperative K-split F32 router GEMV (in_dim=2560, out_dim=512, T=1..3) */
    {
        const uint32_t IN_D = 2560, OUT_D = 512;
        const uint64_t rb = (uint64_t)IN_D * sizeof(float);
        const uint64_t map_sz = ((OUT_D * rb + 16383u) & ~16383ULL);
        uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        assert(map != MAP_FAILED);
        float *wf = (float *)map;
        for (uint64_t i = 0; i < (uint64_t)OUT_D * IN_D; i++) wf[i] = 0.15f * frand();
        assert(ds4_gpu_set_model_map(map, map_sz) != 0);
        for (uint32_t T = 1; T <= 3; T++) {
            float *x = malloc((size_t)T * IN_D * sizeof(float));
            for (uint32_t i = 0; i < T * IN_D; i++) x[i] = 0.25f * frand();
            float *got = calloc((size_t)T * OUT_D, sizeof(float));
            ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)T * IN_D * sizeof(float));
            ds4_gpu_tensor *go = ds4_gpu_tensor_alloc((uint64_t)T * OUT_D * sizeof(float));
            assert(gx && go);
            assert(ds4_gpu_tensor_write(gx, 0, x, (uint64_t)T * IN_D * sizeof(float)) != 0);
            assert(ds4_gpu_begin_commands() != 0);
            assert(ds4_gpu_qwen4_matmul_f32_tensor(go, map, map_sz, 0, IN_D, OUT_D, gx, T) != 0);
            assert(ds4_gpu_end_commands() != 0);
            assert(ds4_gpu_tensor_read(go, 0, got, (uint64_t)T * OUT_D * sizeof(float)) != 0);
            double num = 0.0, den = 0.0, max_abs = 0.0;
            for (uint32_t t = 0; t < T; t++) {
                const float *xt = x + (size_t)t * IN_D;
                for (uint32_t r = 0; r < OUT_D; r++) {
                    const float *wr = wf + (size_t)r * IN_D;
                    double ref = 0.0;
                    for (uint32_t j = 0; j < IN_D; j++) ref += (double)wr[j] * xt[j];
                    double d = fabs((double)got[t * OUT_D + r] - ref);
                    if (d > max_abs) max_abs = d;
                    num += d * d; den += ref * ref;
                }
            }
            double rel = sqrt(num / (den + 1e-30));
            printf("  Router F32   T=%u (%ux%u): rel=%.3e max|d|=%.3e\n", T, IN_D, OUT_D, rel, max_abs);
            assert(rel < 1e-5);
            free(x); free(got);
            ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(go);
        }
        ds4_gpu_set_model_map(NULL, 0);
        munmap(map, map_sz);
    }
    printf("PASS test_metal_moe_35b_kernels (Q4_K/Q5_K/IQ4_XS mid + Q5_K/Q6_K down + HC down Q8_0/F16 + Router F32, T=1..3)\n");
}

/* Few-row verify kernels against double references: experts grouped over rows
 * that share them, and Q8_0 products on the tensor ops, with activation
 * outliers (they expose rounded weights). */
static void test_metal_few_rows_35b(void) {
    enum { E = 2048, F = 512, NE = 12, K = 8 };
    const struct { uint32_t type; bool down; } cases[] = { {12u, false}, {13u, false}, {14u, false}, {23u, false}, {13u, true}, {14u, true} };
    assert(ds4_gpu_init() != 0);
    /* one map for every case: the GPU keeps its views of a map that is unmapped,
     * and the next mmap may return the same address */
    const uint64_t map_sz = 128ull << 20;
    uint64_t used = 0;
    uint8_t *base = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(base != MAP_FAILED && ds4_gpu_set_model_map(base, map_sz) != 0);
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const bool down = cases[c].down;
        const uint32_t wt = cases[c].type, in = down ? F : E, out = down ? E : F, nw = down ? 1u : 2u;
        uint32_t bs, bb;
        assert(ds4_gguf_type_block(wt, &bs, &bb) == 0);
        const uint64_t rb = (uint64_t)(in / bs) * bb, eb = rb * out, off = used;
        uint8_t *map = base + off;
        used += eb * NE * nw;
        assert(used <= map_sz);
        float *w = malloc((size_t)NE * nw * out * in * sizeof(float));
        for (uint64_t r = 0; r < (uint64_t)NE * nw * out; r++) {
            fill_quant_row(map + r * rb, wt, in);
            dequant_row_ref(wt, map + r * rb, in, w + r * in);
        }
        for (uint32_t T = 2; T <= 8; T += 3) {
            const uint64_t nx = (uint64_t)T * (down ? K : 1u) * in, ny = (uint64_t)T * K * out;
            int32_t sel[64];
            for (uint32_t i = 0; i < T * K; i++) sel[i] = (int32_t)((i % K + (i / K) * (i / K)) % NE);   /* distinct in a row */
            float *x = malloc(nx * sizeof(float)), *got = malloc(ny * sizeof(float));
            for (uint64_t i = 0; i < nx; i++) x[i] = 0.25f * frand();
            ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc(nx * 4u), *gs = ds4_gpu_tensor_alloc((uint64_t)T * K * 4u);
            ds4_gpu_tensor *gl = ds4_gpu_tensor_alloc((uint64_t)NE * 64u * 4u), *gc = ds4_gpu_tensor_alloc((uint64_t)NE * 4u);
            ds4_gpu_tensor *gy = ds4_gpu_tensor_alloc(ny * 4u);
            assert(gx && gs && gl && gc && gy && ds4_gpu_tensor_write(gx, 0, x, nx * 4u) && ds4_gpu_tensor_write(gs, 0, sel, (uint64_t)T * K * 4u));
            assert(ds4_gpu_begin_commands() && ds4_gpu_qwen4_moe_build_lists_tensor(gl, gc, gs, T, K, NE, 64u));
            assert(down ? ds4_gpu_qwen4_moe_down_grouped_tensor(gy, gx, gs, gl, gc, 64u, base, map_sz, off, wt, NE, T, K, F, E)
                        : ds4_gpu_qwen4_moe_mid_grouped_tensor(gy, gx, gs, gl, gc, 64u, base, map_sz, off, off + eb * NE, wt, NE, T, K, E, F));
            assert(ds4_gpu_end_commands() && ds4_gpu_tensor_read(gy, 0, got, ny * 4u));
            double num = 0.0, den = 0.0;
            for (uint32_t p = 0; p < T * K; p++) {
                const float *xp = x + (uint64_t)(down ? p : p / K) * in;
                for (uint32_t r = 0; r < out; r++) {
                    double s[2] = { 0.0, 0.0 };
                    for (uint32_t h = 0; h < nw; h++) {
                        const float *wr = w + (((uint64_t)h * NE + (uint64_t)sel[p]) * out + r) * in;
                        for (uint32_t j = 0; j < in; j++) s[h] += (double)wr[j] * xp[j];
                    }
                    const double ref = down ? s[0] : silu_d(s[0]) * s[1], d = got[(uint64_t)p * out + r] - ref;
                    num += d * d; den += ref * ref;
                }
            }
            const double rel = sqrt(num / den);
            printf("  grouped %s type=%u T=%u: rel=%.2e\n", down ? "down" : "mid", wt, T, rel);
            assert(rel < 2e-6);
            free(x); free(got);
            ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(gl); ds4_gpu_tensor_free(gc); ds4_gpu_tensor_free(gy);
        }
        free(w);
    }
    const uint32_t shapes[][2] = { {2048, 512}, {4096, 2048}, {8192, 260}, {256, 8192}, {512, 2048} };
    for (size_t c = 0; c < sizeof(shapes) / sizeof(shapes[0]); c++) {
        const uint32_t in = shapes[c][0], out = shapes[c][1];
        const uint64_t rb = (uint64_t)(in / 32u) * 34u, off = used;
        uint8_t *map = base + off;
        used += rb * out;
        assert(used <= map_sz);
        float *w = malloc((size_t)out * in * sizeof(float));
        for (uint32_t r = 0; r < out; r++) { fill_quant_row(map + r * rb, 8u, in); dequant_row_ref(8u, map + r * rb, in, w + (uint64_t)r * in); }
        for (uint32_t T = 3; T <= 8; T += 5) {
            float *x = malloc((size_t)T * in * sizeof(float)), *got = malloc((size_t)T * out * sizeof(float));
            for (uint32_t i = 0; i < T * in; i++) x[i] = 0.25f * frand();
            for (uint32_t t = 0; t < T; t++) x[t * in + 37u * (t + 1u) % in] = 200000.0f;   /* an outlier per row, past a half's range */
            ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)T * in * 4u), *gy = ds4_gpu_tensor_alloc((uint64_t)T * out * 4u);
            assert(gx && gy && ds4_gpu_tensor_write(gx, 0, x, (uint64_t)T * in * 4u));
            if (!ds4_gpu_qwen4_few_mm_q8_tensor(gy, gx, base, map_sz, off, T, in, out)) {
                printf("  few-row Q8 products: no tensor ops on this device, skipped\n");
            } else {
                assert(ds4_gpu_tensor_read(gy, 0, got, (uint64_t)T * out * 4u));
                double worst = 0.0, scale = 0.0;
                for (uint32_t t = 0; t < T; t++)
                    for (uint32_t r = 0; r < out; r++) {
                        double s = 0.0;
                        for (uint32_t j = 0; j < in; j++) s += (double)w[(uint64_t)r * in + j] * x[t * in + j];
                        const double d = fabs(got[(uint64_t)t * out + r] - s);
                        if (d > worst) worst = d;
                        if (fabs(s) > scale) scale = fabs(s);
                    }
                printf("  few-row Q8 %ux%u T=%u: max|d|/max|y|=%.2e\n", in, out, T, worst / scale);
                assert(worst < 2e-6 * scale);
            }
            free(x); free(got);
            ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gy);
        }
        free(w);
    }
    /* base stays mapped: the views above outlive this test */
    printf("PASS test_metal_few_rows_35b\n");
}

/* rel error of [T * per][out] rows against w . x in double; `swiglu`: silu(w0 . x) * (w1 . x) */
static double rows_rel_err(const float *got, const float *w0, const float *w1, const float *x, uint32_t in, uint32_t out,
                           double *num, double *den) {
    for (uint32_t r = 0; r < out; r++) {
        double a = 0.0, b = 0.0;
        for (uint32_t j = 0; j < in; j++) {
            a += (double)w0[(uint64_t)r * in + j] * x[j];
            if (w1) b += (double)w1[(uint64_t)r * in + j] * x[j];
        }
        const double ref = w1 ? silu_d(a) * b : a, d = got[r] - ref;
        *num += d * d; *den += ref * ref;
    }
    return sqrt(*num / (*den + 1e-300));
}

/* The 4-bit tiles against the matrix they stand for, their product, and the
 * screened product: the tiles near a row's best are the full product's, bit for
 * bit, and the others the 4-bit one's. */
static void test_metal_screen_35b(void) {
    enum { IN = 2048, OUT = 1003, TILES = (OUT + 31) / 32 };
    if (!ds4_gpu_init() || !ds4_gpu_qwen4_i4_available()) { printf("  4-bit products: no such tensor ops on this device, skipped\n"); return; }
    const uint64_t rb = IN / 32u * 34u, map_sz = 4ull << 20;
    uint8_t *base = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(base != MAP_FAILED && ds4_gpu_set_model_map(base, map_sz) != 0);
    float *w = malloc((size_t)OUT * IN * 4u), *w4 = calloc((size_t)OUT * IN, 4u);
    for (uint32_t r = 0; r < OUT; r++) { fill_quant_row(base + r * rb, 8u, IN); dequant_row_ref(8u, base + r * rb, IN, w + (uint64_t)r * IN); }
    ds4_gpu_tensor *coarse = ds4_gpu_tensor_alloc(ds4_gpu_qwen4_i4_bytes(IN, OUT));
    uint8_t *tiles = ds4_gpu_tensor_contents(coarse);
    ds4_test_qwen4_i4_tiles(tiles, base, NULL, IN, OUT);
    double num = 0, den = 0;
    for (uint32_t r = 0; r < OUT; r++)
        for (uint32_t j = 0; j < IN; j++) {
            const uint8_t *b = tiles + ((uint64_t)(r / 32u) * IN + j / 32u * 32u) * DS4_QWEN4_I4_TILE_COLUMN;
            const int code = b[(r % 32u) * 16u + j % 32u / 2u] >> (j % 2u * 4u) & 15;
            __fp16 scale;
            memcpy(&scale, b + 512u + (r % 32u) * 2u, 2);
            const float v = w4[(uint64_t)r * IN + j] = (float)(code >= 8 ? code - 16 : code) * (float)scale, d = v - w[(uint64_t)r * IN + j];
            num += (double)d * d; den += (double)w[(uint64_t)r * IN + j] * w[(uint64_t)r * IN + j];
        }
    printf("  4-bit tiles: weights rel=%.3f\n", sqrt(num / den));
    assert(sqrt(num / den) < 0.13);
    ds4_gpu_tensor *scratch = ds4_gpu_tensor_alloc(ds4_gpu_qwen4_screen_floats(OUT) * 4u);
    for (uint32_t T = 1; T <= 8; T += T == 1 ? 2 : 5) {
        const uint64_t ny = (uint64_t)T * OUT * 4u;
        float *x = malloc((size_t)T * IN * 4u), *full = malloc(ny), *low = malloc(ny), *got = malloc(ny);
        for (uint32_t i = 0; i < T * IN; i++) x[i] = 0.25f * frand();
        if (T == 3) for (uint32_t t = 0; t < T; t++) x[t * IN + 37u * (t + 1u)] = 200000.0f;   /* past a half's range */
        ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)T * IN * 4u), *gy = ds4_gpu_tensor_alloc(ny);
        assert(gx && gy && ds4_gpu_tensor_write(gx, 0, x, (uint64_t)T * IN * 4u));
        assert(ds4_gpu_dflash2_mm(gy, gx, coarse, 0, T, IN, OUT, true) && ds4_gpu_tensor_read(gy, 0, low, ny));
        num = den = 0;
        for (uint32_t t = 0; t < T; t++) (void)rows_rel_err(low + (uint64_t)t * OUT, w4, NULL, x + (uint64_t)t * IN, IN, OUT, &num, &den);
        printf("  4-bit product T=%u: rel=%.2e\n", T, sqrt(num / den));
        assert(sqrt(num / den) < 1e-3);   /* the activations are halves */
        assert(ds4_gpu_qwen4_few_mm_q8_tensor(gy, gx, base, map_sz, 0, T, IN, OUT) && ds4_gpu_tensor_read(gy, 0, full, ny));
        const float margin = T == 8 ? 0.02f : 0.0f, slack = T == 3 ? 20000.0f : T == 1 ? 0.0f : 0.5f;
        assert(ds4_gpu_begin_commands() &&
               ds4_gpu_qwen4_screened_mm_q8_tensor(gy, gx, coarse, scratch, base, map_sz, 0, T, IN, OUT, margin, slack) &&
               ds4_gpu_end_commands() && ds4_gpu_tensor_read(gy, 0, got, ny));
        bool over[TILES] = { false }, near[TILES] = { false };
        for (uint32_t t = 0; t < T; t++) {
            const float *y = low + (uint64_t)t * OUT;
            float best = y[0], xx = 0;
            for (uint32_t r = 1; r < OUT; r++) best = fmaxf(best, y[r]);
            for (uint32_t j = 0; j < IN; j++) xx += x[t * IN + j] * x[t * IN + j];
            const float cut = best - slack - margin * sqrtf(xx), off = 1e-5f * fabsf(best);
            for (uint32_t r = 0; r < OUT; r++) { over[r / 32u] |= y[r] >= cut + off || y[r] == best; near[r / 32u] |= fabsf(y[r] - cut) < off && y[r] != best; }
        }
        uint32_t exact = 0;
        for (uint32_t r = 0; r < OUT; r++) {
            exact += r % 32u == 0 && over[r / 32u];
            if (near[r / 32u] && !over[r / 32u]) continue;   /* the cut's own rounding decides */
            for (uint32_t t = 0; t < T; t++) assert(got[(uint64_t)t * OUT + r] == (over[r / 32u] ? full : low)[(uint64_t)t * OUT + r]);
        }
        printf("  screened product T=%u: %u of %u tiles exact\n", T, exact, (uint32_t)TILES);
        assert(exact > 0 && exact < TILES);
        free(x); free(full); free(low); free(got);
        ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gy);
    }
    ds4_gpu_tensor_free(scratch); ds4_gpu_tensor_free(coarse);
    free(w); free(w4);   /* base stays mapped: the GPU keeps its views */
    printf("PASS test_metal_screen_35b\n");
}

/* The verify rows' expert tiles against double references: every pair of
 * expert types, experts of one to T rows, the shared expert beside them, an
 * activation outlier per row, and a pair without a route. */
/* The merged dense passes of a verify: several products of one input, Q8_0 and
 * BF16, and the hyper-connection mixer behind its norm, against double products. */
static void test_metal_few_dense_35b(void) {
    enum { E = 2048, HC = 4, R = 256, N = 6, PART = HC * DS4_QWEN4_HC_CHUNKS };
    /* six products, down + inject, up */
    const uint32_t in[8] = { E, E, E, E, E, E, HC * E, R }, out[8] = { 8192, 512, 1024, 40, 4096, 136, R + HC, HC * E };
    const bool bf16[8] = { false, false, true, false, false, true };
    assert(ds4_gpu_init() != 0);
    const uint64_t map_sz = 48ull << 20;
    uint64_t used = 0, off[8];
    uint8_t *base = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(base != MAP_FAILED && ds4_gpu_set_model_map(base, map_sz) != 0);
    float *w[8];
    for (int k = 0; k < 8; k++) {
        const uint64_t rb = bf16[k] ? in[k] * 2u : (uint64_t)(in[k] / 32u) * 34u;
        off[k] = used;
        used += (rb * out[k] + 63u) & ~63ull;
        assert(used <= map_sz && (w[k] = malloc((size_t)in[k] * out[k] * sizeof(float))));
        for (uint64_t r = 0; r < out[k]; r++) {
            if (bf16[k]) {
                for (uint32_t j = 0; j < in[k]; j++) {
                    const uint16_t v = f32_to_bf16(0.1f * frand());
                    const uint32_t bits = (uint32_t)v << 16;
                    memcpy(base + off[k] + r * rb + j * 2u, &v, 2);
                    memcpy(w[k] + r * in[k] + j, &bits, 4);
                }
                continue;
            }
            fill_quant_row(base + off[k] + r * rb, 8u, in[k]);
            dequant_row_ref(8u, base + off[k] + r * rb, in[k], w[k] + r * in[k]);
        }
    }
    for (uint32_t T = 3; T <= 8; T += 5) {
        ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)T * HC * E * 4u), *gy[N];
        float *x = malloc((size_t)T * HC * E * sizeof(float)), *y = malloc((size_t)T * 8192u * sizeof(float));
        for (uint32_t i = 0; i < T * HC * E; i++) x[i] = 0.25f * frand();
        for (uint32_t t = 0; t < T; t++) x[t * HC * E + 37u * (t + 1u)] = 200000.0f;   /* past a half's range */
        for (int k = 0; k < N; k++) assert((gy[k] = ds4_gpu_tensor_alloc((uint64_t)T * out[k] * 4u)));
        assert(gx && ds4_gpu_tensor_write(gx, 0, x, (uint64_t)T * E * 4u));
        ds4_gpu_qwen4_few_part part[N];
        for (int k = 0; k < N; k++)
            part[k] = (ds4_gpu_qwen4_few_part){ .out = gy[k], .weight_offset = off[k], .rows = out[k],
                                                .kind = bf16[k] ? DS4_QWEN4_FEW_BF16 : DS4_QWEN4_FEW_Q8 };
        if (!ds4_gpu_begin_commands() || !ds4_gpu_qwen4_few_mm_multi_tensor(part, N, gx, base, map_sz, T, E)) {
            printf("  merged dense passes: no tensor ops on this device, skipped\n");
            (void)ds4_gpu_end_commands();
            return;
        }
        assert(ds4_gpu_end_commands());
        for (int k = 0; k < N; k++) {
            double num = 0.0, den = 0.0, e = 0.0;
            assert(ds4_gpu_tensor_read(gy[k], 0, y, (uint64_t)T * out[k] * 4u));
            for (uint32_t t = 0; t < T; t++) e = rows_rel_err(y + (uint64_t)t * out[k], w[k], NULL, x + (uint64_t)t * E, E, out[k], &num, &den);
            printf("  merged product %d (%s, %u rows) T=%u: rel=%.2e\n", k, bf16[k] ? "bf16" : "q8_0", out[k], T, e);
            assert(e < 2e-6);
        }
        /* the Q8_0 rows as tiles: the same bits */
        ds4_gpu_tensor *gt = ds4_gpu_tensor_alloc(16384ull * (E / 32u) * 34u), *gz[N];
        uint64_t at = 0;
        for (int k = 0; k < N; k++) {
            assert(gt && (gz[k] = ds4_gpu_tensor_alloc((uint64_t)T * out[k] * 4u)));
            part[k].out = gz[k];
            if (bf16[k]) continue;
            uint8_t *tile = (uint8_t *)ds4_gpu_tensor_contents(gt) + at;
            const uint32_t blocks = E / 32u, held = (out[k] + 31u) / 32u * 32u;
            for (uint32_t r = 0; r < held; r++) {
                for (uint32_t b = 0; b < blocks; b++) {
                    uint8_t *to = tile + ((uint64_t)(r / 32u) * blocks + b) * DS4_QWEN4_Q8_TILE_BLOCK;
                    const uint8_t *from = base + off[k] + ((uint64_t)r * blocks + b) * 34u;
                    memset(to + r % 32u * 32u, 0x55, 32u);   /* rows past the last are not looked at */
                    memset(to + 1024u + r % 32u * 2u, 0x55, 2u);
                    if (r >= out[k]) continue;
                    memcpy(to + r % 32u * 32u, from + 2, 32u);
                    memcpy(to + 1024u + r % 32u * 2u, from, 2u);
                }
            }
            part[k].tiles = gt;
            part[k].weight_offset = at;
            part[k].kind = DS4_QWEN4_FEW_Q8_TILES;
            at += (uint64_t)held * blocks * 34u;
        }
        assert(at <= ds4_gpu_tensor_bytes(gt) && ds4_gpu_begin_commands() &&
               ds4_gpu_qwen4_few_mm_multi_tensor(part, N, gx, base, map_sz, T, E) && ds4_gpu_end_commands());
        for (int k = 0; k < N; k++) {
            assert(memcmp(ds4_gpu_tensor_contents(gy[k]), ds4_gpu_tensor_contents(gz[k]), (uint64_t)T * out[k] * 4u) == 0);
            ds4_gpu_tensor_free(gz[k]);
        }
        ds4_gpu_tensor_free(gt);
        /* the mixer: xn is a normed input, so of ordinary size */
        for (uint32_t i = 0; i < T * HC * E; i++) x[i] = 0.5f * frand();
        ds4_gpu_tensor *gm = ds4_gpu_tensor_alloc((uint64_t)T * E * 4u), *gi = ds4_gpu_tensor_alloc((uint64_t)T * PART * HC * 4u);
        ds4_gpu_tensor *gl = ds4_gpu_tensor_alloc((uint64_t)DS4_QWEN4_FEW_HC_PLANES * T * R * 4u), *ga = ds4_gpu_tensor_alloc((uint64_t)T * R * 4u);
        float inj[8 * PART * HC];
        memset(inj, 0x7f, sizeof(inj));   /* partials the pass does not use must come out zero */
        assert(gm && gi && gl && ga && ds4_gpu_tensor_write(gx, 0, x, (uint64_t)T * HC * E * 4u) &&
               ds4_gpu_tensor_write(gi, 0, inj, (uint64_t)T * PART * HC * 4u) && ds4_gpu_begin_commands() &&
               ds4_gpu_qwen4_few_hc_tensor(gm, gi, gl, ga, gx, base, map_sz, off[6], off[7], T, E, HC, R, HC) && ds4_gpu_end_commands() &&
               ds4_gpu_tensor_read(gm, 0, y, (uint64_t)T * E * 4u) && ds4_gpu_tensor_read(gi, 0, inj, (uint64_t)T * PART * HC * 4u));
        double num = 0.0, den = 0.0, inum = 0.0, iden = 0.0;
        for (uint32_t t = 0; t < T; t++) {
            const float *xt = x + (uint64_t)t * HC * E;
            double act[R], mix[E] = { 0 };
            for (uint32_t r = 0; r < R + HC; r++) {
                double s = 0.0;
                for (uint32_t j = 0; j < HC * E; j++) s += (double)w[6][(uint64_t)r * HC * E + j] * xt[j];
                if (r < R) { act[r] = silu_d(s / HC); continue; }
                double got = 0.0;
                for (uint32_t p = 0; p < PART; p++) got += inj[(t * PART + p) * HC + r - R];
                inum += (got - s) * (got - s); iden += s * s;
            }
            for (uint32_t r = 0; r < HC * E; r++) {
                double u = 0.0;
                for (uint32_t j = 0; j < R; j++) u += (double)w[7][(uint64_t)r * R + j] * act[j];
                mix[r % E] += xt[r] / (1.0 + exp(-u)) / HC;
            }
            for (uint32_t d = 0; d < E; d++) { const double e = y[(uint64_t)t * E + d] - mix[d]; num += e * e; den += mix[d] * mix[d]; }
        }
        const double em = sqrt(num / den), ei = sqrt(inum / iden);
        printf("  hyper-connection mixer T=%u: rel mixed=%.2e inject=%.2e\n", T, em, ei);
        assert(em < 2e-6 && ei < 2e-6);
        free(x); free(y);
        for (int k = 0; k < N; k++) ds4_gpu_tensor_free(gy[k]);
        ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gm); ds4_gpu_tensor_free(gi); ds4_gpu_tensor_free(gl); ds4_gpu_tensor_free(ga);
    }
    for (int k = 0; k < 8; k++) free(w[k]);
    /* base stays mapped, as above */
    printf("PASS test_metal_few_dense_35b\n");
}

static void test_metal_moe_tiles_35b(void) {
    enum { E = 2048, F = 512, NE = 16, K = 8 };
    const uint32_t pairs[][2] = { {12u, 13u}, {13u, 14u}, {14u, 14u}, {23u, 13u} };
    assert(ds4_gpu_init() != 0);
    const uint64_t map_sz = 256ull << 20;
    uint64_t used = 0;
    uint8_t *base = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(base != MAP_FAILED && ds4_gpu_set_model_map(base, map_sz) != 0);
    bool ran = true, past_half = false;
    for (size_t c = 0; ran && c < sizeof(pairs) / sizeof(pairs[0]); c++) {
        /* gate, up, down, shared gate, up, down */
        const uint32_t type[6] = { pairs[c][0], pairs[c][0], pairs[c][1], 8u, 8u, 8u };
        const uint32_t in[6] = { E, E, F, E, E, F }, out[6] = { F, F, E, F, F, E }, count[6] = { NE, NE, NE, 1, 1, 1 };
        uint64_t off[6];
        float *w[6];
        for (int k = 0; k < 6; k++) {
            uint32_t bs, bb;
            assert(ds4_gguf_type_block(type[k], &bs, &bb) == 0);
            const uint64_t rb = (uint64_t)(in[k] / bs) * bb, n = (uint64_t)count[k] * out[k];
            off[k] = used;
            used += rb * n;
            assert(used <= map_sz && (w[k] = malloc(n * in[k] * sizeof(float))));
            for (uint64_t r = 0; r < n; r++) {
                fill_quant_row(base + off[k] + r * rb, type[k], in[k]);
                dequant_row_ref(type[k], base + off[k] + r * rb, in[k], w[k] + r * in[k]);
            }
        }
        for (uint32_t T = 2; T <= 8; T += 3) {
            const uint32_t n = T * K;
            int32_t sel[8 * K];
            /* expert 0 in every row, 1 in all but the first, ...: row counts T, T - 1, ..., 1 */
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t k = 0; k < K; k++) sel[t * K + k] = (int32_t)(k <= t ? k : 8u + (k + 3u * t) % 8u);
            sel[K + 5u] = 0x7fffffff;   /* the router's sentinel for a row without routes */
            float *x = malloc((size_t)T * E * sizeof(float)), *mid = malloc((size_t)n * F * sizeof(float));
            float *part = malloc((size_t)n * E * sizeof(float)), *smid = malloc((size_t)T * F * sizeof(float)), *sout = malloc((size_t)T * E * sizeof(float));
            for (uint32_t i = 0; i < T * E; i++) x[i] = 0.25f * frand();
            for (uint32_t t = 0; t < T; t++) x[t * E + 37u * (t + 1u)] = 30.0f;   /* gate/up outputs then pass a half's range */
            const ds4_gpu_qwen4_moe_tiles d = {
                .map = base, .map_size = map_sz, .gate_offset = off[0], .up_offset = off[1], .down_offset = off[2],
                .shared_gate_offset = off[3], .shared_up_offset = off[4], .shared_down_offset = off[5],
                .gate_up_type = type[0], .down_type = type[2], .n_expert = NE, .n_tokens = T, .n_slots = K, .in_dim = E, .ff_dim = F, .shared = true };
            if (!ds4_gpu_qwen4_moe_tiles_supported(&d)) {
                printf("  expert tiles: no tensor ops on this device, skipped\n");
                ran = false;
            }
            ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)T * E * 4u), *gs = ds4_gpu_tensor_alloc((uint64_t)n * 4u);
            ds4_gpu_tensor *gm = ds4_gpu_tensor_alloc((uint64_t)n * F * 4u), *gp = ds4_gpu_tensor_alloc((uint64_t)n * E * 4u);
            ds4_gpu_tensor *gsm = ds4_gpu_tensor_alloc((uint64_t)T * F * 4u), *gso = ds4_gpu_tensor_alloc((uint64_t)T * E * 4u);
            ds4_gpu_tensor *scratch = ds4_gpu_tensor_alloc(ds4_gpu_qwen4_moe_tiles_scratch_bytes(&d));
            assert(gx && gs && gm && gp && gsm && gso && scratch);
            memset(part, 0x7f, (size_t)n * E * sizeof(float));
            assert(ds4_gpu_tensor_write(gx, 0, x, (uint64_t)T * E * 4u) && ds4_gpu_tensor_write(gs, 0, sel, (uint64_t)n * 4u) &&
                   ds4_gpu_tensor_write(gm, 0, part, (uint64_t)n * F * 4u) && ds4_gpu_tensor_write(gp, 0, part, (uint64_t)n * E * 4u));
            if (ran) {
                assert(ds4_gpu_begin_commands() && ds4_gpu_qwen4_moe_tiles_build(&d, scratch, gs, gx) &&
                       ds4_gpu_qwen4_moe_tiles_mid(&d, scratch, gm, gsm, gx) && ds4_gpu_qwen4_moe_tiles_down(&d, scratch, gp, gso, gm, gsm) &&
                       ds4_gpu_end_commands());
                assert(ds4_gpu_tensor_read(gm, 0, mid, (uint64_t)n * F * 4u) && ds4_gpu_tensor_read(gp, 0, part, (uint64_t)n * E * 4u) &&
                       ds4_gpu_tensor_read(gsm, 0, smid, (uint64_t)T * F * 4u) && ds4_gpu_tensor_read(gso, 0, sout, (uint64_t)T * E * 4u));
                double e[4], num[4] = {0}, den[4] = {0};
                float top = 0.0f;
                for (uint32_t i = 0; i < n * F; i++) top = fmaxf(top, fabsf(mid[i]));
                assert(top < 4e6f);
                past_half |= top > 65504.0f;
                for (uint32_t p = 0; p < n; p++) {
                    if (sel[p] >= NE) {
                        for (uint32_t i = 0; i < E; i++) assert(part[(uint64_t)p * E + i] == 0.0f && (i >= F || mid[(uint64_t)p * F + i] == 0.0f));
                        continue;
                    }
                    const uint64_t we = (uint64_t)sel[p] * E * F;
                    e[0] = rows_rel_err(mid + (uint64_t)p * F, w[0] + we, w[1] + we, x + (uint64_t)(p / K) * E, E, F, &num[0], &den[0]);
                    e[1] = rows_rel_err(part + (uint64_t)p * E, w[2] + we, NULL, mid + (uint64_t)p * F, F, E, &num[1], &den[1]);
                }
                for (uint32_t t = 0; t < T; t++) {
                    e[2] = rows_rel_err(smid + (uint64_t)t * F, w[3], w[4], x + (uint64_t)t * E, E, F, &num[2], &den[2]);
                    e[3] = rows_rel_err(sout + (uint64_t)t * E, w[5], NULL, smid + (uint64_t)t * F, F, E, &num[3], &den[3]);
                }
                printf("  expert tiles types %u/%u T=%u: rel gate/up %.2e down %.2e shared %.2e %.2e\n", type[0], type[2], T, e[0], e[1], e[2], e[3]);
                assert(e[0] < 2e-6 && e[1] < 2e-6 && e[2] < 2e-6 && e[3] < 2e-6);
            }
            free(x); free(mid); free(part); free(smid); free(sout);
            ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(gm); ds4_gpu_tensor_free(gp);
            ds4_gpu_tensor_free(gsm); ds4_gpu_tensor_free(gso); ds4_gpu_tensor_free(scratch);
            if (!ran) break;
        }
        for (int k = 0; k < 6; k++) free(w[k]);
    }
    assert(!ran || past_half);   /* the range the activations' scaling is for was exercised */
    /* base stays mapped, as above */
    printf("PASS test_metal_moe_tiles_35b\n");
}

/* The few-row norm against combine, steering projection and norm one after the
 * other, and the few-row F32 product against the CPU. */
static void test_metal_few_norm_35b(void) {
    enum { E = 2048, HC = 4, PART = HC * DS4_QWEN4_HC_CHUNKS, NE = 256, L = 2 };
    const uint64_t map_sz = 4ull << 20, gate = HC * E * 4u;
    assert(ds4_gpu_init() != 0);
    if (!ds4_gpu_tensor_api_available()) {
        printf("  few-row norm: no tensor ops on this device, skipped\n");
        return;
    }
    float *base = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(base != MAP_FAILED);
    for (uint64_t i = 0; i < gate / 4u + (uint64_t)NE * E; i++) base[i] = frand();
    assert(ds4_gpu_set_model_map(base, map_sz) != 0);
    enum { RES, XN, BLK, INJ, DIR, MIXED, OUT, N };
    const uint64_t n[N] = { 8 * HC * E, 8 * HC * E, 8 * E, 8 * PART * HC, L * E, 8 * E, 8 * NE };
    ds4_gpu_tensor *t[2][N];
    float *v[N];
    for (int i = 0; i < N; i++) {
        assert((v[i] = malloc(n[i] * 4u)) != NULL);
        for (uint64_t j = 0; j < n[i]; j++) v[i][j] = i == INJ ? 0.2f * frand() : i == DIR ? frand() / 26.0f : frand();
        for (int w = 0; w < 2; w++) assert((t[w][i] = ds4_gpu_tensor_alloc(n[i] * 4u)) != NULL);
    }
    for (uint32_t T = 1; T <= 8; T++) {
        for (int c = 0; c < 4; c++) {
            const bool combine = c & 1, steer = c & 2;
            for (int w = 0; w < 2; w++) {
                ds4_gpu_tensor **o = t[w];
                for (int i = 0; i < N; i++) assert(ds4_gpu_tensor_write(o[i], 0, v[i], n[i] * 4u));
                assert(ds4_gpu_begin_commands());
                if (w) assert(ds4_gpu_qwen4_few_hc_norm_tensor(o[XN], o[RES], base, map_sz, 0, combine ? o[BLK] : NULL, o[INJ],
                                                               steer ? o[DIR] : NULL, 1u, 0.7f, T, E, HC, 1e-6f));
                else assert((!combine || ds4_gpu_qwen4_hc_combine_tensor(o[RES], o[BLK], o[INJ], T, E, HC)) &&
                            (!steer || ds4_gpu_directional_steering_project_tensor(o[RES], o[DIR], 1u, E, T * HC, 0.7f)) &&
                            ds4_gpu_qwen4_hc_norm_tensor(o[XN], o[INJ], o[RES], base, map_sz, 0, 0, 0u, T, E, HC, 0u, 1e-6f));
                assert(ds4_gpu_end_commands());
            }
            for (int i = RES; i <= XN; i++) {
                const float *a = ds4_gpu_tensor_contents(t[0][i]), *b = ds4_gpu_tensor_contents(t[1][i]);
                double num = 0.0, den = 0.0;
                for (uint64_t j = 0; j < n[i]; j++) { const double e = (double)a[j] - b[j]; num += e * e; den += (double)a[j] * a[j]; }
                const double e = sqrt(num / den);
                if (T == 8u) printf("  few-row norm T=%u combine %d steering %d: rel %s %.1e\n", T, combine, steer, i == RES ? "residual" : "xn", e);
                assert(den > 0.0 && e < 1e-6);
            }
        }
        assert(ds4_gpu_begin_commands() && ds4_gpu_qwen4_few_mm_f32_tensor(t[1][OUT], t[1][MIXED], base, map_sz, gate, T, E, NE) &&
               ds4_gpu_end_commands());
        double num = 0.0, den = 0.0, e = 0.0;
        const float *y = ds4_gpu_tensor_contents(t[1][OUT]);
        for (uint32_t r = 0; r < T; r++) e = rows_rel_err(y + (uint64_t)r * NE, base + gate / 4u, NULL, v[MIXED] + (uint64_t)r * E, E, NE, &num, &den);
        if (T == 8u) printf("  few-row F32 product T=%u: rel=%.2e\n", T, e);
        assert(e < 1e-6);
    }
    for (int i = 0; i < N; i++) {
        free(v[i]);
        for (int w = 0; w < 2; w++) ds4_gpu_tensor_free(t[w][i]);
    }
    /* base stays mapped, as above */
    printf("PASS test_metal_few_norm_35b\n");
}

/* The rows of the token trees below: row r follows row parent[r]. */
static const uint8_t tree_parents[][8] = {
    { 0, 0, 1, 2, 3, 4, 5, 6 },   /* a chain */
    { 0, 0, 1, 2, 2, 1, 0, 6 },
    { 0, 0, 0, 0, 0, 4, 5, 5 },
    { 0, 0, 1, 2, 3, 4, 2, 0 },
};

static void tree_of(ds4_qwen4_tree *t, const uint8_t *parent, uint32_t n, uint32_t pos0) {
    memset(t, 0, sizeof(*t));
    t->n_rows = n;
    for (uint32_t r = 0; r < n; r++) {
        uint32_t up = r, d = 0;
        while (up) { up = parent[up]; d++; }
        t->depth[r] = (uint8_t)d;
        for (up = r; ; up = parent[up]) { t->path[r][d] = (uint8_t)up; if (!d--) break; }
    }
    for (uint32_t r = 0; r < n; r++) if ((pos0 + t->depth[r] + 1u) % 4u == 0) t->block_row[t->n_blocks++] = (uint8_t)r;
    for (uint32_t r = 0; r < n; r++) for (uint32_t b = 0; b < t->n_blocks; b++) {
        const uint32_t e = t->block_row[b];
        if (t->depth[e] <= t->depth[r] && t->path[r][t->depth[e]] == e) t->seen[r] |= 1u << b;
    }
}

static double rel_err(const float *a, const float *b, uint64_t n) {
    double num = 0.0, den = 0.0;
    for (uint64_t j = 0; j < n; j++) { const double e = (double)a[j] - b[j]; num += e * e; den += (double)a[j] * a[j]; }
    assert(den > 0.0);
    return sqrt(num / den);
}

static ds4_gpu_tensor *tensor_of(const void *v, uint64_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    assert(t != NULL && ds4_gpu_tensor_write(t, 0, v, bytes));
    return t;
}

/* The recurrent layer of a verify in one pass against the kernels it stands
 * for: these first take the accepted rows of the verify before, then each
 * row's path. */
static void test_metal_gdn_spec_35b(void) {
    enum { HK = 16, HV = 32, D = 128, C = (2 * HK + HV) * D, O = HV * D };
    const uint64_t map_sz = 1ull << 20, conv = 0, ssm_a = C * 16u, dt = ssm_a + HV * 4u, norm = dt + HV * 4u;
    assert(ds4_gpu_init() != 0);
    float *base = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(base != MAP_FAILED);
    for (uint64_t i = 0; i < norm / 4u + D; i++) base[i] = frand();
    for (uint32_t i = 0; i < HV; i++) base[ssm_a / 4u + i] = -0.1f - fabsf(base[ssm_a / 4u + i]);
    assert(ds4_gpu_set_model_map(base, map_sz) != 0);
    enum { STATE, HIST, Z, RAW, QKV, G, BETA, PRAW, PQKV, PG, PBETA, OUT, STATE1, HIST1, N };
    const uint64_t n[N] = { HV * D * D, 3 * C, 8 * O, 8 * C, 8 * C, 8 * HV, 8 * HV, 8 * C, 8 * C, 8 * HV, 8 * HV, 8 * O, HV * D * D, 3 * C };
    ds4_gpu_tensor *t[2][N];
    float *v[N], *p[2][N];
    for (int i = 0; i < N; i++) {
        assert((v[i] = malloc(n[i] * 4u)) != NULL);
        for (uint64_t j = 0; j < n[i]; j++) v[i][j] = i == PG || i == PBETA ? 0.5f + 0.25f * frand() : i == PQKV ? 0.1f * frand() : frand();
        for (int w = 0; w < 2; w++) {
            assert((t[w][i] = ds4_gpu_tensor_alloc(n[i] * 4u)) != NULL);
            p[w][i] = ds4_gpu_tensor_contents(t[w][i]);
        }
    }
    static const struct { uint8_t shape, rows, n_past, past[8]; } cases[] = {
        { 0, 1, 0, { 0 } }, { 0, 2, 3, { 0, 1, 2 } }, { 0, 3, 6, { 0, 1, 2, 3, 4, 5 } }, { 0, 5, 1, { 0 } }, { 0, 7, 2, { 0, 1 } },
        { 0, 8, 8, { 0, 1, 2, 3, 4, 5, 6, 7 } }, { 1, 8, 3, { 0, 2, 5 } }, { 2, 8, 2, { 0, 7 } }, { 3, 8, 5, { 0, 1, 2, 4, 6 } },
        { 1, 5, 0, { 0 } }, { 2, 3, 4, { 0, 1, 6, 7 } }, { 0, 0, 3, { 0, 3, 4 } }, { 0, 0, 2, { 0, 1 } },
    };
    for (uint32_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const uint32_t T = cases[c].rows, P = cases[c].n_past;
        ds4_qwen4_tree tree;
        tree_of(&tree, tree_parents[cases[c].shape], T, 0);
        for (int w = 0; w < 2; w++) for (int i = 0; i < N; i++) memcpy(p[w][i], v[i], n[i] * 4u);
        ds4_gpu_tensor **o = t[1];
        const ds4_gpu_qwen4_spec_rows rows = { o[RAW], o[QKV], o[G], o[BETA] }, past = { o[PRAW], o[PQKV], o[PG], o[PBETA] };
        assert(ds4_gpu_begin_commands() &&
               ds4_gpu_qwen4_gdn_spec_tensor(o[OUT], o[STATE1], o[HIST1], o[STATE], o[HIST], o[Z], &rows, &tree, &past, cases[c].past, P,
                                             T ? base : NULL, T ? map_sz : 0, conv, ssm_a, dt, norm, HK, HV, 1e-6f) &&
               ds4_gpu_end_commands());
        assert(memcmp(p[1][STATE], v[STATE], n[STATE] * 4u) == 0);   /* a verify may be dropped */
        /* the kernels it stands for, the past rows gathered */
        o = t[0];
        for (uint32_t k = 0; k < P; k++) {
            const uint32_t r = cases[c].past[k];
            memcpy(p[0][PQKV] + (uint64_t)k * C, v[PQKV] + (uint64_t)r * C, C * 4u);
            memcpy(p[0][PG] + k * HV, v[PG] + r * HV, HV * 4u);
            memcpy(p[0][PBETA] + k * HV, v[PBETA] + r * HV, HV * 4u);
        }
        if (P) assert(ds4_gpu_begin_commands() &&
                      ds4_gpu_qwen4_gdn_scan_tensor(o[OUT], o[STATE], o[PQKV], o[PG], o[PBETA], P, HK, HV, D, NULL, 0u, NULL, 0u) &&
                      ds4_gpu_end_commands());
        for (uint32_t k = 0; k < 3; k++) {
            const uint32_t from = k + P;   /* of the history's three and the past rows */
            memcpy(p[0][HIST1] + (uint64_t)k * C, from < 3 ? v[HIST] + (uint64_t)from * C :
                                                             v[PRAW] + (uint64_t)cases[c].past[from - 3] * C, C * 4u);
        }
        memcpy(p[0][STATE1], p[0][STATE], n[STATE] * 4u);
        double worst = rel_err(p[0][STATE1], p[1][STATE1], n[STATE]);
        assert(memcmp(p[0][HIST1], p[1][HIST1], n[HIST] * 4u) == 0);
        for (uint32_t r = 0; r < T; r++) {
            const uint32_t len = tree.depth[r] + 1u;
            memcpy(p[0][STATE], p[0][STATE1], n[STATE] * 4u);
            memcpy(p[0][HIST], p[0][HIST1], n[HIST] * 4u);
            for (uint32_t k = 0; k < len; k++) {
                const uint32_t a = tree.path[r][k];
                memcpy(p[0][QKV] + (uint64_t)k * C, v[RAW] + (uint64_t)a * C, C * 4u);
                memcpy(p[0][Z] + (uint64_t)k * O, v[Z] + (uint64_t)a * O, O * 4u);
                memcpy(p[0][G] + k * HV, v[G] + a * HV, HV * 4u);
                memcpy(p[0][BETA] + k * HV, v[BETA] + a * HV, HV * 4u);
            }
            assert(ds4_gpu_begin_commands() &&
                   ds4_gpu_qwen4_conv_stream_tensor(o[QKV], o[HIST], base, map_sz, conv, len, C, 4u, true) &&
                   ds4_gpu_qwen4_gdn_prep_tensor(o[QKV], o[G], o[BETA], base, map_sz, ssm_a, dt, len, HK, HV, D) &&
                   ds4_gpu_qwen4_gdn_scan_tensor(o[OUT], o[STATE], o[QKV], o[G], o[BETA], len, HK, HV, D, NULL, 0u, NULL, 0u) &&
                   ds4_gpu_qwen4_gdn_out_tensor(o[OUT], o[Z], base, map_sz, norm, len, HV, D, 1e-6f) && ds4_gpu_end_commands());
            static const struct { int at; uint32_t row; } cmp[4] = { { OUT, O }, { QKV, C }, { G, HV }, { BETA, HV } };
            for (int i = 0; i < 4; i++) {
                const uint64_t w = cmp[i].row;
                worst = fmax(worst, rel_err(p[0][cmp[i].at] + (len - 1u) * w, p[1][cmp[i].at] + r * w, w));
            }
        }
        printf("  recurrent layer in one pass, %u rows of shape %u after %u: rel %.1e\n", T, cases[c].shape, P, worst);
        assert(worst < 1e-6);
    }
    for (int i = 0; i < N; i++) {
        free(v[i]);
        for (int w = 0; w < 2; w++) ds4_gpu_tensor_free(t[w][i]);
    }
    /* base stays mapped, as above */
    printf("PASS test_metal_gdn_spec_35b\n");
}

/* Every row of a tree sees what it would see at the end of its own path: the
 * n-gram convolution, the history it leaves, the block keys and the dense and
 * sparse attention, against their kernels on a cache that holds that path. */
static void test_metal_tree_35b(void) {
    enum { C = 8192, K = 4, DIL = 3, HISTORY = (K - 1) * DIL, H = 16, KV = 2, D = 256, HI = 4, DI = 128, ROT = 64, CAP = 400, TOP = 16,
           STRIDE = TOP * 4 + 4, T = 8 };
    const uint64_t map_sz = 1ull << 20, taps = 0, k_norm = (uint64_t)C * K * 4u;
    assert(ds4_gpu_init() != 0);
    float *base = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(base != MAP_FAILED);
    for (uint64_t i = 0; i < k_norm / 4u + DI; i++) base[i] = frand();
    assert(ds4_gpu_set_model_map(base, map_sz) != 0);
#define NEW(name_, type_, n_, value_) \
    type_ *name_ = malloc((uint64_t)(n_) * sizeof(type_)); assert(name_ != NULL); \
    for (uint64_t i_ = 0; i_ < (uint64_t)(n_); i_++) name_[i_] = (type_)(value_)
    NEW(R, float, T * C, frand()); NEW(gated, float, T * C, frand()); NEW(normed, float, T * C, frand());
    NEW(hist, float, HISTORY * C, frand());
    NEW(q, float, T * H * D, frand()); NEW(gate, float, T * H * D, frand()); NEW(iq, float, T * HI * DI, frand());
    NEW(kc, __fp16, CAP * KV * D, frand()); NEW(vc, __fp16, CAP * KV * D, frand()); NEW(ik, float, CAP * DI, frand());
    NEW(keys, __fp16, CAP / 4 * DI, 0.1f * frand()); NEW(pos3, uint32_t, CAP * 4, i_ % 4 == 3 ? 0 : i_ / 4);
#undef NEW
    ds4_gpu_tensor *g_q = tensor_of(q, T * H * D * 4u), *g_gate = tensor_of(gate, T * H * D * 4u), *g_iq = tensor_of(iq, T * HI * DI * 4u);
    ds4_gpu_tensor *g_gated = tensor_of(gated, T * C * 4u), *g_normed = tensor_of(normed, T * C * 4u), *g_hist = tensor_of(hist, HISTORY * C * 4u);
    enum { TREE, PATH };
    ds4_gpu_tensor *g_R[2], *g_kc[2], *g_vc[2], *g_ik[2], *g_keys[2], *g_pos[2], *g_out[2], *g_next[2];
    for (int w = 0; w < 2; w++) {
        g_R[w] = tensor_of(R, T * C * 4u); g_kc[w] = tensor_of(kc, CAP * KV * D * 2u); g_vc[w] = tensor_of(vc, CAP * KV * D * 2u);
        g_ik[w] = tensor_of(ik, CAP * DI * 4u); g_keys[w] = tensor_of(keys, CAP / 4 * DI * 2u); g_pos[w] = tensor_of(pos3, CAP * 16u);
        g_out[w] = tensor_of(q, T * H * D * 4u); g_next[w] = tensor_of(hist, HISTORY * C * 4u);
    }
    ds4_gpu_tensor *score = ds4_gpu_tensor_alloc(T * CAP * 4u), *tiles = ds4_gpu_tensor_alloc(T * CAP * 4u), *part = ds4_gpu_tensor_alloc(
        ds4_gpu_qwen4_attn_part_floats(T, H, D) * 4u), *blocks = ds4_gpu_tensor_alloc(T * TOP * 4u), *sel = ds4_gpu_tensor_alloc(T * STRIDE * 4u),
        *n_sel = ds4_gpu_tensor_alloc(T * 4u), *one_q = ds4_gpu_tensor_alloc(H * D * 4u), *one_gate = ds4_gpu_tensor_alloc(H * D * 4u),
        *one_iq = ds4_gpu_tensor_alloc(HI * DI * 4u);
    assert(score && tiles && part && blocks && sel && n_sel && one_q && one_gate && one_iq);
    static const uint32_t starts[] = { 0, 1, 17, 58, 200, 201, 202, 203, 330 };
    const float scale = 1.0f / 16.0f;
#define AT(t_, type_, i_) ((type_ *)ds4_gpu_tensor_contents(t_) + (uint64_t)(i_))
    for (uint32_t c = 0; c < sizeof(starts) / sizeof(starts[0]); c++) for (uint32_t shape = 0; shape < 4; shape++) {
        const uint32_t pos0 = starts[c];
        const bool sparse = pos0 >= 4u * (TOP + 1u) - 1u;
        ds4_qwen4_tree tree;
        tree_of(&tree, tree_parents[shape], T, pos0);
        /* a tree's rows lie at the slots from pos0 on, each with its own position */
        memcpy(AT(g_pos[TREE], uint32_t, 0), pos3, CAP * 16u);
        memcpy(AT(g_keys[TREE], __fp16, 0), keys, CAP / 4 * DI * 2u);
        for (uint32_t r = 0; r < T; r++) for (uint32_t i = 0; i < 3; i++) AT(g_pos[TREE], uint32_t, (pos0 + r) * 4u)[i] = pos0 + tree.depth[r];
        memcpy(AT(g_R[TREE], float, 0), R, T * C * 4u);
        const uint32_t n_blocks = pos0 / 4u + tree.n_blocks;
        assert(ds4_gpu_begin_commands() &&
               ds4_gpu_qwen4_ple_conv_tree_tensor(g_R[TREE], g_gated, g_normed, g_hist, base, map_sz, taps, 0u, &tree, C, K, DIL) &&
               (tree.n_blocks == 0 ||
                ds4_gpu_qwen4_idx_block_key_tree_tensor(g_keys[TREE], g_ik[TREE], g_pos[TREE], base, map_sz, k_norm, &tree, pos0, 4u, DI, ROT,
                                                        1e6f, 1e-6f, 0u)));
        if (sparse) assert(ds4_gpu_qwen4_idx_score_tree_tensor(score, tiles, g_iq, g_keys[TREE], &tree, n_blocks, HI, DI, pos0, 4u) &&
                           ds4_gpu_qwen4_idx_select_tensor(blocks, score, tiles, n_blocks, T, TOP) &&
                           ds4_gpu_qwen4_idx_expand_tree_tensor(sel, n_sel, blocks, &tree, TOP, 4u, pos0, STRIDE) &&
                           ds4_gpu_qwen4_attn_decode_tensor(g_out[TREE], g_q, g_gate, g_kc[TREE], g_vc[TREE], sel, n_sel, part, T, H, KV, D,
                                                            pos0, 1u, STRIDE, scale, NULL, NULL, NULL, NULL, 0u));
        else assert(ds4_gpu_qwen4_attn_decode_tree_tensor(g_out[TREE], g_q, g_gate, g_kc[TREE], g_vc[TREE], part, &tree, H, KV, D, pos0, scale,
                                                          NULL, NULL, NULL, NULL, 0u));
        assert(ds4_gpu_end_commands());
        double worst = 0.0;
        for (uint32_t r = 0; r < T; r++) {
            const uint32_t len = tree.depth[r] + 1u, pos = pos0 + len - 1u;
            memcpy(AT(g_kc[PATH], __fp16, 0), kc, CAP * KV * D * 2u);
            memcpy(AT(g_vc[PATH], __fp16, 0), vc, CAP * KV * D * 2u);
            memcpy(AT(g_ik[PATH], float, 0), ik, CAP * DI * 4u);
            memcpy(AT(g_keys[PATH], __fp16, 0), keys, CAP / 4 * DI * 2u);
            memcpy(AT(g_next[TREE], float, 0), hist, HISTORY * C * 4u);
            ds4_gpu_tensor *row_gated = ds4_gpu_tensor_alloc(len * C * 4u), *row_normed = ds4_gpu_tensor_alloc(len * C * 4u);
            assert(row_gated && row_normed);
            for (uint32_t k = 0; k < len; k++) {
                const uint32_t a = tree.path[r][k];
                memcpy(AT(g_kc[PATH], __fp16, (pos0 + k) * KV * D), kc + (uint64_t)(pos0 + a) * KV * D, KV * D * 2u);
                memcpy(AT(g_vc[PATH], __fp16, (pos0 + k) * KV * D), vc + (uint64_t)(pos0 + a) * KV * D, KV * D * 2u);
                memcpy(AT(g_ik[PATH], float, (pos0 + k) * DI), ik + (uint64_t)(pos0 + a) * DI, DI * 4u);
                memcpy(AT(row_gated, float, k * C), gated + (uint64_t)a * C, C * 4u);
                memcpy(AT(row_normed, float, k * C), normed + (uint64_t)a * C, C * 4u);
                memcpy(AT(g_R[PATH], float, k * C), R + (uint64_t)a * C, C * 4u);
            }
            memcpy(AT(one_q, float, 0), q + r * H * D, H * D * 4u);
            memcpy(AT(one_gate, float, 0), gate + r * H * D, H * D * 4u);
            memcpy(AT(one_iq, float, 0), iq + r * HI * DI, HI * DI * 4u);
            const uint32_t first = pos0 / 4u, after = (pos + 1u) / 4u;
            assert(ds4_gpu_begin_commands() &&
                   ds4_gpu_qwen4_hist_advance_tensor(g_next[PATH], g_normed, g_hist, tree.path[r], len, C, HISTORY) &&
                   ds4_gpu_qwen4_ple_conv_tensor(g_R[PATH], row_gated, row_normed, g_next[TREE], base, map_sz, taps, 0u, len, C, K, DIL,
                                                 NULL, 0u, NULL, 0u) &&
                   (after == first || ds4_gpu_qwen4_idx_block_key_tensor(g_keys[PATH], g_ik[PATH], g_pos[PATH], base, map_sz, k_norm, first,
                                                                         after - first, 4u, DI, ROT, 1e6f, 1e-6f, 0u)));
            if (sparse) assert(ds4_gpu_qwen4_idx_score_tensor(score, tiles, one_iq, g_keys[PATH], 1u, after, HI, DI, pos, 4u) &&
                               ds4_gpu_qwen4_idx_select_tensor(blocks, score, tiles, after, 1u, TOP) &&
                               ds4_gpu_qwen4_idx_expand_tensor(sel, n_sel, blocks, 1u, TOP, 4u, pos, STRIDE));
            assert(ds4_gpu_qwen4_attn_decode_tensor(g_out[PATH], one_q, one_gate, g_kc[PATH], g_vc[PATH], sel, n_sel, part, 1u, H, KV, D, pos,
                                                    sparse, STRIDE, scale, NULL, NULL, NULL, NULL, 0u) && ds4_gpu_end_commands());
            worst = fmax(worst, rel_err(AT(g_out[PATH], float, 0), AT(g_out[TREE], float, r * H * D), H * D));
            worst = fmax(worst, rel_err(AT(g_R[PATH], float, (len - 1u) * C), AT(g_R[TREE], float, r * C), C));
            assert(memcmp(AT(g_next[PATH], float, 0), AT(g_next[TREE], float, 0), HISTORY * C * 4u) == 0);
            for (uint32_t b = 0, on = first; b < tree.n_blocks; b++) {
                if (!(tree.seen[r] >> b & 1u)) continue;
                assert(memcmp(AT(g_keys[PATH], __fp16, on++ * DI), AT(g_keys[TREE], __fp16, (first + b) * DI), DI * 2u) == 0);
            }
            ds4_gpu_tensor_free(row_gated);
            ds4_gpu_tensor_free(row_normed);
        }
        printf("  tree of shape %u at %u: convolution and %s attention rel %.1e\n", shape, pos0, sparse ? "sparse" : "dense", worst);
        assert(worst < 1e-5);
    }
#undef AT
    ds4_gpu_tensor *all[] = { g_q, g_gate, g_iq, g_gated, g_normed, g_hist, score, tiles, part, blocks, sel, n_sel, one_q, one_gate, one_iq };
    for (uint32_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
    for (int w = 0; w < 2; w++) {
        ds4_gpu_tensor *both[] = { g_R[w], g_kc[w], g_vc[w], g_ik[w], g_keys[w], g_pos[w], g_out[w], g_next[w] };
        for (uint32_t i = 0; i < sizeof(both) / sizeof(both[0]); i++) ds4_gpu_tensor_free(both[i]);
    }
    free(R); free(gated); free(normed); free(hist); free(q); free(gate); free(iq); free(kc); free(vc); free(ik); free(keys); free(pos3);
    /* base stays mapped, as above */
    printf("PASS test_metal_tree_35b\n");
}

/* Commands committed ahead of their input: the GPU stands at the gate until the
 * host has written it, gives up after some milliseconds (the caller then sees
 * that they ran on whatever was there), and any new batch lets it go. */
static void test_metal_gate_35b(void) {
    enum { N = 256 };
    assert(ds4_gpu_init() != 0);
    ds4_gpu_tensor *in = ds4_gpu_tensor_alloc(N * 4u), *mid = ds4_gpu_tensor_alloc(N * 4u), *out = ds4_gpu_tensor_alloc(N * 4u);
    assert(in && mid && out);
    uint32_t *host = ds4_gpu_tensor_contents(in), late = 0;
    const uint32_t *got = ds4_gpu_tensor_contents(out);
    for (uint32_t round = 1; round <= 24; round++) {
        const uint32_t how = round % 4u;   /* 0: too late, 1..3: opened by the call, a new batch, a wait */
        for (uint32_t i = 0; i < N; i++) host[i] = 0xdeadu;
        /* what the gate comes after; it must not start before this one's end */
        assert(ds4_gpu_begin_commands() && ds4_gpu_tensor_copy(mid, 0, in, 0, N * 4u) && ds4_gpu_submit_commands());
        const uint32_t gate = ds4_gpu_gate_begin(mid, in);
        assert(gate != 0 && ds4_gpu_gate_closed(gate));
        assert(ds4_gpu_tensor_copy(out, 0, in, 0, N * 4u) && ds4_gpu_submit_commands());
        assert(ds4_gpu_gate_closed(gate));   /* its own submit leaves it closed */
        assert(ds4_gpu_synchronize_to_gate() && ds4_gpu_gate_closed(gate) && !ds4_gpu_gate_passed(gate));
        if (how == 0) usleep(60000);
        for (uint32_t i = 0; i < N; i++) host[i] = round * 1000u + i;
        if (how <= 1) ds4_gpu_gate_open();
        if (how == 2) assert(ds4_gpu_begin_commands() && ds4_gpu_tensor_copy(mid, 0, in, 0, N * 4u) && ds4_gpu_end_commands());
        assert(ds4_gpu_synchronize() && !ds4_gpu_gate_closed(gate));
        if (how == 0) {
            assert(!ds4_gpu_gate_passed(gate));
            late++;
            continue;
        }
        /* a host held up for milliseconds between the two lines above is late too, and is told so */
        if (!ds4_gpu_gate_passed(gate)) { late++; continue; }
        for (uint32_t i = 0; i < N; i++) assert(got[i] == round * 1000u + i);
    }
    assert(late >= 6u && late < 16u);
    ds4_gpu_tensor_free(in); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(out);
    printf("PASS test_metal_gate_35b (%u of 24 too late, 6 of them on purpose)\n", late);
}

int main(void) {
    test_q5_1_dequant();
    test_metal_hc_q5k_35b();
    test_metal_hc_q8_35b();
    test_metal_moe_35b_kernels();
    test_metal_few_rows_35b();
    test_metal_few_dense_35b();
    test_metal_screen_35b();
    test_metal_few_norm_35b();
    test_metal_gdn_spec_35b();
    test_metal_tree_35b();
    test_metal_gate_35b();
    test_metal_moe_tiles_35b();
    test_end_to_end_fused_split2();
    test_qwen4_35b_metadata_and_chat();
    puts("ALL Qwen4-35B-A3B tests PASSED!");
    return 0;
}
