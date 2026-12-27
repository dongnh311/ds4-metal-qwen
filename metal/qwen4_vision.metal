/* Qwen3.8-Flash-Next vision tower glue around kernel_qwen4_dense_mm:
 * layernorm, bias/activation, 2D rope and the attention over one image.
 * Rows are patches in 2x2 merge-window order, so the merger is a plain
 * reshape and a row's grid position follows from its window index. */

struct ds4_metal_args_qwen4_vis {
    uint32_t rows;
    uint32_t width;
    uint32_t grid_w;     /* patch grid width (rope) */
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t mode;       /* bias_act: 0 tanh gelu, 1 erf gelu, 2 bias only */
    float    eps;
    float    scale;
};

/* x = a0 + a1 + bias + pos: both temporal conv taps see the same frame */
kernel void kernel_qwen4_vis_patch_finish(
        constant ds4_metal_args_qwen4_vis & args,
        device const float *a0,
        device const float *a1,
        device const float *bias,
        device const float *pos,
        device float       *x,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.rows * args.width) return;
    x[gid] = a0[gid] + a1[gid] + bias[gid % args.width] + pos[gid];
}

/* LayerNorm of one row per 256-thread threadgroup */
kernel void kernel_qwen4_vis_layernorm(
        constant ds4_metal_args_qwen4_vis & args,
        device const float *x,
        device const float *w,
        device const float *b,
        device float       *out,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (row >= args.rows) return;
    device const float *src = x + (uint64_t)row * args.width;
    threadgroup float red[8];
    float s = 0.0f;
    for (uint i = tid; i < args.width; i += 256) s += src[i];
    s = simd_sum(s);
    if (tiisg == 0) red[sgitg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0.0f;
    for (uint i = 0; i < 8; i++) s += red[i];
    const float mean = s / (float)args.width;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0.0f;
    for (uint i = tid; i < args.width; i += 256) { const float d = src[i] - mean; ss += d * d; }
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint i = 0; i < 8; i++) ss += red[i];
    const float r = rsqrt(ss / (float)args.width + args.eps);
    device float *dst = out + (uint64_t)row * args.width;
    for (uint i = tid; i < args.width; i += 256) dst[i] = (src[i] - mean) * r * w[i] + b[i];
}

/* qkv rows (+bias) -> q, k, v [rows][n_head*head_dim].  q and k get the 2D
 * rope: pair (i, i + D/2) rotates by hpos*inv(i) for i < D/4 and by
 * wpos*inv(i - D/4) above, inv(j) = 10000^(-2j/(D/2)). */
kernel void kernel_qwen4_vis_qkv_rope(
        constant ds4_metal_args_qwen4_vis & args,
        device const float *qkv,
        device const float *bias,
        device float       *q,
        device float       *k,
        device float       *v,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    if (row >= args.rows) return;
    const uint D = args.head_dim, H = args.n_head, W = H * D;
    const uint hd = D / 2, qd = D / 4;
    const uint blk = row / 4, within = row % 4, w2 = args.grid_w / 2;
    const float hpos = (float)((blk / w2) * 2 + within / 2);
    const float wpos = (float)((blk % w2) * 2 + within % 2);
    device const float *src = qkv + (uint64_t)row * 3 * W;
    const uint64_t o = (uint64_t)row * W;
    for (uint idx = tid; idx < 2 * H * hd; idx += 256) {
        const uint part = idx / (H * hd), rem = idx % (H * hd);
        const uint h = rem / hd, i = rem % hd;
        const uint base = part * W + h * D;
        const float x0 = src[base + i] + bias[base + i];
        const float x1 = src[base + i + hd] + bias[base + i + hd];
        const uint j = i < qd ? i : i - qd;
        const float theta = (i < qd ? hpos : wpos) * pow(10000.0f, -2.0f * (float)j / (float)hd);
        const float c = cos(theta), s = sin(theta);
        device float *dst = part == 0 ? q : k;
        dst[o + h * D + i] = x0 * c - x1 * s;
        dst[o + h * D + i + hd] = x0 * s + x1 * c;
    }
    for (uint i = tid; i < W; i += 256) v[o + i] = src[2 * W + i] + bias[2 * W + i];
}

/* Bidirectional attention over the image rows, one simdgroup per
 * (row, head); lanes hold dims lane, lane+32 and (head_dim > 64) lane+64. */
kernel void kernel_qwen4_vis_attention(
        constant ds4_metal_args_qwen4_vis & args,
        device const float *q,
        device const float *k,
        device const float *v,
        device float       *out,
        uint2 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x, head = tg.y;
    if (row >= args.rows) return;
    const uint D = args.head_dim, W = args.n_head * D;
    const bool has2 = D > 64 && lane < D - 64;
    const uint64_t qb = (uint64_t)row * W + head * D;
    const float q0 = q[qb + lane], q1 = q[qb + lane + 32], q2 = has2 ? q[qb + lane + 64] : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, m = -INFINITY, denom = 0.0f;
    for (uint key = 0; key < args.rows; key++) {
        const uint64_t kb = (uint64_t)key * W + head * D;
        const float k2 = has2 ? k[kb + lane + 64] : 0.0f;
        const float score = simd_sum(q0 * k[kb + lane] + q1 * k[kb + lane + 32] + q2 * k2) * args.scale;
        const float nm = max(m, score);
        const float old = m == -INFINITY ? 0.0f : exp(m - nm);
        const float p = exp(score - nm);
        denom = denom * old + p;
        acc0 = acc0 * old + p * v[kb + lane];
        acc1 = acc1 * old + p * v[kb + lane + 32];
        acc2 = acc2 * old + p * (has2 ? v[kb + lane + 64] : 0.0f);
        m = nm;
    }
    out[qb + lane] = acc0 / denom;
    out[qb + lane + 32] = acc1 / denom;
    if (has2) out[qb + lane + 64] = acc2 / denom;
}

#ifdef DS4_METAL_HAS_TENSOR
/* The same attention on the M5 neural accelerators: q, k and v come packed by
 * head, [head][rows padded to 32][QWEN4_VIS_DP], k with every 32 rows turned to
 * [QWEN4_VIS_DP][32]; zeros where nothing is.  All of it fp32. */
#define QWEN4_VIS_DP 80u

/* kernel_qwen4_vis_qkv_rope with that output; q takes the scale and log2(e). */
kernel void kernel_qwen4_vis_qkv_rope_packed(
        constant ds4_metal_args_qwen4_vis & args,
        device const float *qkv,
        device const float *bias,
        device float       *q,
        device float       *k,
        device float       *v,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint D = args.head_dim, H = args.n_head, W = H * D, pad = (args.rows + 31u) & ~31u;
    if (row >= pad) return;
    const bool live = row < args.rows;
    const uint hd = D / 2, qd = D / 4;
    const uint blk = row / 4, within = row % 4, w2 = args.grid_w / 2;
    const float hpos = (float)((blk / w2) * 2 + within / 2);
    const float wpos = (float)((blk % w2) * 2 + within % 2);
    const float qscale = args.scale * 1.4426950408889634f;
    device const float *src = qkv + (uint64_t)row * 3 * W;
    for (uint idx = tid; idx < H * QWEN4_VIS_DP; idx += 256) {
        const uint h = idx / QWEN4_VIS_DP, i = idx % QWEN4_VIS_DP;
        const uint64_t head = (uint64_t)h * pad * QWEN4_VIS_DP, at = head + (uint64_t)row * QWEN4_VIS_DP + i;
        const uint64_t at_k = head + (uint64_t)(row / 32u) * 32u * QWEN4_VIS_DP + i * 32u + row % 32u;
        if (!live || i >= D) { q[at] = 0.0f; k[at_k] = 0.0f; v[at] = 0.0f; continue; }
        const uint p = i % hd, b = h * D + p, j = p < qd ? p : p - qd;
        const float theta = (p < qd ? hpos : wpos) * pow(10000.0f, -2.0f * (float)j / (float)hd);
        const float c = cos(theta), s = i < hd ? -sin(theta) : sin(theta);
        /* the pair's value at i, and its other one */
        const uint own = h * D + i, other = i < hd ? b + hd : b;
        q[at] = ((src[own] + bias[own]) * c + (src[other] + bias[other]) * s) * qscale;
        k[at_k] = (src[W + own] + bias[W + own]) * c + (src[W + other] + bias[W + other]) * s;
        v[at] = src[2 * W + own] + bias[2 * W + own];
    }
}

/* How a 16x32x16 fp32 product lies in the lanes (as the hardware wants it, other
 * than for halves): a lane has columns c + {0, 1, 8, 9} of rows r and r + 8, and
 * of the 32-wide operands those 16 further on as well. */
static inline short2 qwen4_vis_coord(ushort lane) {
    return short2((lane & 1) * 2 + ((lane >> 3) & 1) * 4,
                  ((lane >> 1) & 1) + ((lane >> 2) & 1) * 2 + ((lane >> 4) & 1) * 4);
}

static inline float4 qwen4_vis_load4(device const float *p) {
    return float4(*(device const packed_float2 *)p, *(device const packed_float2 *)(p + 8));
}

/* One simdgroup per head and 16 rows.  Keys go by in blocks of 32, scores in
 * log2 units; the softmax keeps the highest score so far and rescales what it
 * has summed when that rises.  The lanes that share a row differ in bits 0 and 3. */
kernel void kernel_qwen4_vis_attention_nax(
        constant ds4_metal_args_qwen4_vis & args,
        device const float *q,
        device const float *k,
        device const float *v,
        device float       *out,          /* [rows][n_head*head_dim] */
        uint2 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint DP = QWEN4_VIS_DP;
    constexpr short NK = DP / 16u, NV = (DP + 31u) / 32u;
    constexpr float NEG = -3.0e38f;       /* finite: this file builds under fast math */
    const uint row0 = tg.x * 16u, head = tg.y, N = args.rows, D = args.head_dim;
    if (row0 >= N) return;
    const uint64_t base = (uint64_t)head * ((N + 31u) & ~31u) * DP;
    const short2 c = qwen4_vis_coord(lane);
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ca = op.get_left_input_cooperative_tensor<float, float, float>();
    auto cb = op.get_right_input_cooperative_tensor<float, float, float>();
    auto cc = op.get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
    float4 O[NV][4];
QWEN35_NAX_UNROLL
    for (short n = 0; n < NV; n++) {
QWEN35_NAX_UNROLL
        for (short i = 0; i < 4; i++) O[n][i] = float4(0.0f);
    }
    float m[2] = { NEG, NEG }, l[2] = { 0.0f, 0.0f };
    device const float *qr = q + base + (uint64_t)(row0 + (uint)c.y) * DP + c.x;
    for (uint kb0 = 0; kb0 < N; kb0 += 32u) {
        device const float *kp = k + base + (uint64_t)kb0 * DP + (uint)c.y * 32u + c.x;
        device const float *vp = v + base + (uint64_t)(kb0 + (uint)c.y) * DP + c.x;
        float4 p[4];                      /* [row][16 keys] */
QWEN35_NAX_UNROLL
        for (short i = 0; i < 16; i++) cc[i] = 0.0f;
QWEN35_NAX_UNROLL
        for (short id = 0; id < NK; id++) {
QWEN35_NAX_UNROLL
            for (short r = 0; r < 2; r++) {
                device const float *kr = kp + (uint)(id * 16 + r * 8) * 32u;
                const float4 x = qwen4_vis_load4(qr + (uint)(r * 8) * DP + id * 16);
                const float4 y0 = qwen4_vis_load4(kr), y1 = qwen4_vis_load4(kr + 16);
QWEN35_NAX_UNROLL
                for (short i = 0; i < 4; i++) { ca[r * 4 + i] = x[i]; cb[r * 8 + i] = y0[i]; cb[r * 8 + 4 + i] = y1[i]; }
            }
            op.run(ca, cb, cc);
        }
QWEN35_NAX_UNROLL
        for (short i = 0; i < 16; i++) p[i >> 2][i & 3] = cc[i];
        if (kb0 + 32u > N) {
            const uint4 key = kb0 + (uint)c.x + uint4(0u, 1u, 8u, 9u);
QWEN35_NAX_UNROLL
            for (short i = 0; i < 4; i++) p[i] = select(p[i], float4(NEG), key + (uint)(i & 1) * 16u >= N);
        }
QWEN35_NAX_UNROLL
        for (short r = 0; r < 2; r++) {
            const float4 h = max(p[r * 2], p[r * 2 + 1]);
            float mx = max(max(h.x, h.y), max(h.z, h.w));
            mx = max(mx, simd_shuffle_xor(mx, 1));
            mx = max(mx, simd_shuffle_xor(mx, 8));
            const float mn = max(m[r], mx);
            p[r * 2] = select(exp2(p[r * 2] - mn), float4(0.0f), p[r * 2] <= NEG);
            p[r * 2 + 1] = select(exp2(p[r * 2 + 1] - mn), float4(0.0f), p[r * 2 + 1] <= NEG);
            const float4 t = p[r * 2] + p[r * 2 + 1];
            float s = t.x + t.y + t.z + t.w;
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 8);
            const float f = m[r] > NEG ? exp2(m[r] - mn) : 0.0f;
            l[r] = l[r] * f + s;
            m[r] = mn;
QWEN35_NAX_UNROLL
            for (short n = 0; n < NV; n++) { O[n][r * 2] *= f; O[n][r * 2 + 1] *= f; }
        }
QWEN35_NAX_UNROLL
        for (short n = 0; n < NV; n++) {
QWEN35_NAX_UNROLL
            for (short i = 0; i < 16; i++) cc[i] = O[n][i >> 2][i & 3];
QWEN35_NAX_UNROLL
            for (short ik = 0; ik < 2; ik++) {
QWEN35_NAX_UNROLL
                for (short r = 0; r < 2; r++) {
                    device const float *vr = vp + (uint)(ik * 16 + r * 8) * DP + n * 32;
                    const float4 y0 = qwen4_vis_load4(vr);
                    const float4 y1 = (uint)(n * 32 + 16) < DP ? qwen4_vis_load4(vr + 16) : float4(0.0f);
QWEN35_NAX_UNROLL
                    for (short i = 0; i < 4; i++) { ca[r * 4 + i] = p[r * 2 + ik][i]; cb[r * 8 + i] = y0[i]; cb[r * 8 + 4 + i] = y1[i]; }
                }
                op.run(ca, cb, cc);
            }
QWEN35_NAX_UNROLL
            for (short i = 0; i < 16; i++) O[n][i >> 2][i & 3] = cc[i];
        }
    }
QWEN35_NAX_UNROLL
    for (short i = 0; i < 16; i++) {
        const uint row = row0 + (uint)(c.y + (i >> 3) * 8);
        const uint col = (uint)(c.x + (i & 1) + ((i >> 1) & 1) * 8 + ((i >> 2) & 1) * 16);
        if (row >= N) continue;
QWEN35_NAX_UNROLL
        for (short n = 0; n < NV; n++) {
            const uint d = (uint)n * 32u + col;
            if (d < D) out[((uint64_t)row * args.n_head + head) * D + d] = O[n][i >> 2][i & 3] / l[i >> 3];
        }
    }
}

/* out [rows][n_out] = x [rows][n_in] times the F16 matrix w [n_out][n_in], in
 * fp32: one simdgroup per 16 rows and 32 outputs. */
struct ds4_metal_args_qwen4_vis_mm { uint32_t rows, n_in, n_out, pad; };
kernel void kernel_qwen4_vis_mm_nax(
        constant ds4_metal_args_qwen4_vis_mm & args,
        device const half  *w,
        device const float *x,
        device float       *out,
        uint2 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row0 = tg.x * 16u, out0 = tg.y * 32u, C = args.n_in;
    if (row0 >= args.rows || out0 >= args.n_out) return;
    const short2 c = qwen4_vis_coord(lane);
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ca = op.get_left_input_cooperative_tensor<float, half, float>();
    auto cb = op.get_right_input_cooperative_tensor<float, half, float>();
    auto cc = op.get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
QWEN35_NAX_UNROLL
    for (short i = 0; i < 16; i++) cc[i] = 0.0f;
    /* rows and outputs past the end read the last one; what comes of them is not written */
    device const float *x0 = x + (uint64_t)min(row0 + (uint)c.y, args.rows - 1u) * C + c.x;
    device const float *x1 = x + (uint64_t)min(row0 + (uint)c.y + 8u, args.rows - 1u) * C + c.x;
    device const half *w0 = w + (uint64_t)out0 * C + c.y;
    uint at[8];
QWEN35_NAX_UNROLL
    for (short i = 0; i < 8; i++) {
        at[i] = min((uint)(c.x + (i & 1) + ((i >> 1) & 1) * 8 + (i >> 2) * 16), args.n_out - 1u - out0) * C;
    }
    for (uint k = 0; k < C; k += 16u) {
        const float4 a0 = qwen4_vis_load4(x0 + k), a1 = qwen4_vis_load4(x1 + k);
QWEN35_NAX_UNROLL
        for (short i = 0; i < 4; i++) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
QWEN35_NAX_UNROLL
        for (short i = 0; i < 8; i++) { cb[i] = w0[at[i] + k]; cb[8 + i] = w0[at[i] + k + 8u]; }
        op.run(ca, cb, cc);
    }
QWEN35_NAX_UNROLL
    for (short i = 0; i < 16; i++) {
        const uint row = row0 + (uint)(c.y + (i >> 3) * 8);
        const uint o = out0 + (uint)(c.x + (i & 1) + ((i >> 1) & 1) * 8 + ((i >> 2) & 1) * 16);
        if (row < args.rows && o < args.n_out) out[(uint64_t)row * args.n_out + o] = cc[i];
    }
}
#endif

/* x += add + bias */
kernel void kernel_qwen4_vis_bias_residual(
        constant ds4_metal_args_qwen4_vis & args,
        device float       *x,
        device const float *add,
        device const float *bias,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.rows * args.width) return;
    x[gid] += add[gid] + bias[gid % args.width];
}

/* Abramowitz-Stegun 7.1.26 erf (|err| < 1.5e-7); Metal has no erf */
static inline float qwen4_vis_erf(float x) {
    const float sgn = x < 0.0f ? -1.0f : 1.0f;
    x = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * x);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t +
                            0.254829592f) * t * exp(-x * x);
    return sgn * y;
}

/* x = act(x + bias) */
kernel void kernel_qwen4_vis_bias_act(
        constant ds4_metal_args_qwen4_vis & args,
        device float       *x,
        device const float *bias,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.rows * args.width) return;
    float t = x[gid] + bias[gid % args.width];
    if (args.mode == 0) {
        /* fast-math tanh overflows past ~44; the result is saturated there anyway */
        const float u = clamp(0.7978845608f * (t + 0.044715f * t * t * t), -30.0f, 30.0f);
        t = 0.5f * t * (1.0f + tanh(u));
    } else if (args.mode == 1) {
        t = 0.5f * t * (1.0f + qwen4_vis_erf(t * 0.70710678f));
    }
    x[gid] = t;
}
