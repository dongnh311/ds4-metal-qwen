// Inkling 2 Mini kernels.  Appended last to the single Metal library, so the
// qwen4/qwen35 helpers are in scope.  This file starts with the pieces the
// reference forward already pins down; the rest of the graph lands on top.
//
// Every Inkling layer uses a causal short convolution with kernel 4:
//   out[t,c] = (x[t,c] + sum_lag w[c,lag] * x[t-(3-lag),c]
//               + [dynamic] sum_lag tap[t,h,lag] * x[t-lag,c])
//              / sqrt((dynamic ? 2 : 1)*4 + 1)
// For a fresh prefill the missing history is zero, which the t-lag guard
// supplies.  K/V use the dynamic taps on full-attention layers; the attention
// and FFN post-convolutions are static.

/* Conv-history rings are 8 rows so a T<=6 verify chunk can append the whole
 * batch and still leave the 3 older taps a rolled-back decode reads intact. */
#define INK_HIST_MASK 7

struct ds4_metal_args_inkling2_conv {
    int32_t T;
    int32_t C;
    int32_t n_conv;
    int32_t n_heads;
    int32_t use_dynamic;
    int32_t use_hist;
    int32_t hist_pos;
    int32_t has_resid;
    float   scale;
};

kernel void kernel_inkling2_conv(
        constant ds4_metal_args_inkling2_conv & args,
        device const float * x    [[buffer(1)]],
        device const float * w    [[buffer(2)]],
        device const float * dyn  [[buffer(3)]],
        device       float * out  [[buffer(4)]],
        device const float * hist [[buffer(5)]],
        device const float * resid[[buffer(6)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int c = (int) gid.x;
    const int t = (int) gid.y;
    if (c >= args.C || t >= args.T) return;

    if (args.use_hist == 1) {
        // One new token: history holds the previous positions in a 4-row ring.
        float srcv[4];
        for (int i = 0; i < 3; ++i) {
            const int src = args.hist_pos - 3 + i;
            srcv[i] = src >= 0 ? hist[(src & INK_HIST_MASK) * args.C + c] : 0.0f;
        }
        srcv[3] = x[c];
        float acc = 0.0f;
        for (int lag = 0; lag < args.n_conv; ++lag) {
            acc += w[c * args.n_conv + lag] * srcv[lag];
        }
        if (args.use_dynamic && args.n_heads > 0) {
            const int h = c / (args.C / args.n_heads);
            for (int lag = 0; lag < args.n_conv; ++lag) {
                acc += dyn[h * args.n_conv + lag] * srcv[3 - lag];
            }
        }
        out[c] = (args.has_resid ? resid[c] : 0.0f) + (x[c] + acc) * args.scale;
        return;
    }

    if (args.use_hist == 2) {
        // Chunked prefill: t is local to the chunk, hist_pos is the absolute
        // position of x[0]; older taps come from the 4-row history ring.
        const int t0 = (int) gid.y;
        const int h = args.n_heads > 0 ? c / (args.C / args.n_heads) : 0;
        float acc = 0.0f;
        for (int lag = 0; lag < args.n_conv; ++lag) {
            const int src = args.hist_pos + t0 - (args.n_conv - 1 - lag);
            if (src < 0) continue;
            const float v = src < args.hist_pos
                                ? hist[(src & INK_HIST_MASK) * args.C + c]
                                : x[(src - args.hist_pos) * args.C + c];
            acc += w[c * args.n_conv + lag] * v;
        }
        if (args.use_dynamic && args.n_heads > 0) {
            for (int lag = 0; lag < args.n_conv; ++lag) {
                const int src = args.hist_pos + t0 - lag;
                if (src < 0) continue;
                const float v = src < args.hist_pos
                                    ? hist[(src & INK_HIST_MASK) * args.C + c]
                                    : x[(src - args.hist_pos) * args.C + c];
                acc += dyn[((uint64_t) t0 * args.n_heads + h) * args.n_conv + lag] * v;
            }
        }
        out[(uint64_t) t0 * args.C + c] = (x[(uint64_t) t0 * args.C + c] + acc) * args.scale;
        return;
    }

    float acc = 0.0f;
    for (int lag = 0; lag < args.n_conv; ++lag) {
        const int src = t - (args.n_conv - 1 - lag);
        if (src < 0) continue;
        acc += w[c * args.n_conv + lag] * x[src * args.C + c];
    }
    if (args.use_dynamic && args.n_heads > 0) {
        const int h = c / (args.C / args.n_heads);
        for (int lag = 0; lag < args.n_conv; ++lag) {
            const int src = t - lag;
            if (src < 0) continue;
            acc += dyn[(t * args.n_heads + h) * args.n_conv + lag] *
                   x[src * args.C + c];
        }
    }
    out[t * args.C + c] = (x[t * args.C + c] + acc) * args.scale;
}

// Decode K/V short-conv pair: identical work for the two halves of a visit,
// so one dispatch covers both with gid.z selecting the side.
kernel void kernel_inkling2_conv_pair(
        constant ds4_metal_args_inkling2_conv & args,
        device const float * x0   [[buffer(1)]],
        device const float * w0   [[buffer(2)]],
        device const float * dyn0 [[buffer(3)]],
        device       float * out0 [[buffer(4)]],
        device const float * hist0[[buffer(5)]],
        device const float * x1   [[buffer(6)]],
        device const float * w1   [[buffer(7)]],
        device const float * dyn1 [[buffer(8)]],
        device       float * out1 [[buffer(9)]],
        device const float * hist1[[buffer(10)]],
        uint3 gid [[thread_position_in_grid]]) {
    const int c = (int) gid.x;
    const int t = (int) gid.y;
    if (c >= args.C || t >= args.T) return;
    if (args.use_hist != 1) return;
    const int which = (int) gid.z;
    device const float * x    = which ? x1 : x0;
    device const float * w    = which ? w1 : w0;
    device const float * dyn  = which ? dyn1 : dyn0;
    device       float * out  = which ? out1 : out0;
    device const float * hist = which ? hist1 : hist0;

    float srcv[4];
    for (int i = 0; i < 3; ++i) {
        const int src = args.hist_pos - 3 + i;
        srcv[i] = src >= 0 ? hist[(src & INK_HIST_MASK) * args.C + c] : 0.0f;
    }
    srcv[3] = x[c];
    float acc = 0.0f;
    for (int lag = 0; lag < args.n_conv; ++lag) {
        acc += w[c * args.n_conv + lag] * srcv[lag];
    }
    if (args.use_dynamic && args.n_heads > 0) {
        const int h = c / (args.C / args.n_heads);
        for (int lag = 0; lag < args.n_conv; ++lag) {
            acc += dyn[h * args.n_conv + lag] * srcv[3 - lag];
        }
    }
    out[c] = (x[c] + acc) * args.scale;
}

// FFN post-conv with the residual add and the attention/FFN history stores
// fused: one dispatch replaces conv + ahist/fhist ring writes.
kernel void kernel_inkling2_conv_ffn(
        constant ds4_metal_args_inkling2_conv & args,
        device const float * src  [[buffer(1)]],
        device const float * w    [[buffer(2)]],
        device       float * x    [[buffer(3)]],
        device const float * hist [[buffer(4)]],
        device const float * asrc [[buffer(5)]],
        device       float * adst [[buffer(6)]],
        device       float * fdst [[buffer(7)]],
        uint gid [[thread_position_in_grid]]) {
    const int c = (int) gid;
    if (c >= args.C) return;
    float srcv[4];
    for (int i = 0; i < 3; ++i) {
        const int s = args.hist_pos - 3 + i;
        srcv[i] = s >= 0 ? hist[(s & INK_HIST_MASK) * args.C + c] : 0.0f;
    }
    srcv[3] = src[c];
    float acc = 0.0f;
    for (int lag = 0; lag < args.n_conv; ++lag) {
        acc += w[c * args.n_conv + lag] * srcv[lag];
    }
    x[c] = x[c] + (src[c] + acc) * args.scale;
    const int slot = (int) (args.hist_pos & INK_HIST_MASK);
    adst[(uint64_t) slot * args.C + c] = asrc[c];
    fdst[(uint64_t) slot * args.C + c] = src[c];
}

// L2 clip with an optional per-head channel scale:
//   x_i *= scale[h][i]; f = min(1, threshold / |x|); out_i = x_i * f
// Used for Q (128 channels x 24 heads), K (128 x 8), V (no scale) and the
// relative bias (16 x 24).  The reference applies the same scale rows.

struct ds4_metal_args_inkling2_clip {
    int32_t rows;
    int32_t n;
    int32_t n_heads;
    int32_t has_scale;
    int32_t use_tau;
    float   threshold;
};

kernel void kernel_inkling2_clip(
        constant ds4_metal_args_inkling2_clip & args,
        device const float * src   [[buffer(1)]],
        device const float * scale [[buffer(2)]],
        device       float * dst   [[buffer(3)]],
        device const float * tau   [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    if ((int) gid >= args.rows) return;
    const int n = args.n;
    const int h = args.n_heads > 0 ? ((int) gid % args.n_heads) : 0;
    device const float * x = src + (uint64_t) gid * n;
    device const float * s = scale + (uint64_t) h * n;
    device float * y = dst + (uint64_t) gid * n;

    float ss = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float v = args.has_scale ? x[i] * s[i] : x[i];
        ss += v * v;
    }
    const float norm = sqrt(ss);
    const float f = norm > args.threshold ? args.threshold / norm : 1.0f;
    const float tf = args.use_tau
                         ? tau[(args.n_heads > 0 ? (int) gid / args.n_heads : (int) gid)]
                         : 1.0f;
    for (int i = 0; i < n; ++i) {
        const float v = args.has_scale ? x[i] * s[i] : x[i];
        y[i] = v * f * tf;
    }
}

// Fused pre-attention pass: Q clip, K-cache clip, relative-bias clip and the
// V per-head RMS norm in one dispatch.  Clips keep the original kernel's
// single-thread sequential reduction order; the V norm keeps the plain
// RMS norm's one-float4-per-lane tree so results are bit-for-bit identical.
struct ds4_metal_args_inkling2_pre_attn {
    int32_t q_rows;
    int32_t q_n;
    int32_t q_heads;
    int32_t k_rows;
    int32_t k_n;
    int32_t r_rows;
    int32_t r_n;
    int32_t r_heads;
    int32_t v_rows;
    int32_t v_n;
    float   q_threshold;
    float   r_threshold;
    float   eps;
    int32_t kv_dim;
    int32_t kv_slot;
    int32_t hist_slot;
    int32_t kv_f16;
};

kernel void kernel_inkling2_pre_attn(
        constant ds4_metal_args_inkling2_pre_attn & args,
        device       float * q   [[buffer(1)]],
        device       float * kc  [[buffer(2)]],
        device       float * r   [[buffer(3)]],
        device       float * vc  [[buffer(4)]],
        device const float * q_scale [[buffer(5)]],
        device const float * r_scale [[buffer(6)]],
        device const float * kraw [[buffer(7)]],
        device const float * vraw [[buffer(8)]],
        device       float * kcache [[buffer(9)]],
        device       float * vcache [[buffer(10)]],
        device       float * khist  [[buffer(11)]],
        device       float * vhist  [[buffer(12)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort warp [[simdgroup_index_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]]) {
    /* One warp per row: the norm and the writeback are strided across the
     * lanes, so the row's 128 values load and store as contiguous lines.  The
     * old form owned a whole row per thread and ran one thread per group. */
    const int g = (int) tgpig * (int) (ntg / 32u) + (int) warp;
    if (g < args.q_rows) {
        device float *x = q + (uint64_t) g * args.q_n;
        device const float *s = q_scale + (uint64_t) (g % args.q_heads) * args.q_n;
        float ss = 0.0f;
        for (int i = (int) lane; i < args.q_n; i += 32) {
            const float v = x[i] * s[i];
            ss += v * v;
        }
        ss = simd_sum(ss);
        const float norm = sqrt(ss);
        const float f = norm > args.q_threshold ? args.q_threshold / norm : 1.0f;
        for (int i = (int) lane; i < args.q_n; i += 32) x[i] = (x[i] * s[i]) * f;
        return;
    }
    int base = args.q_rows;
    if (g < base + args.k_rows) {
        const int row = g - base;
        device float *x = kc + (uint64_t) row * args.k_n;
        float ss = 0.0f;
        for (int i = (int) lane; i < args.k_n; i += 32) ss += x[i] * x[i];
        ss = simd_sum(ss);
        const float norm = sqrt(ss);
        const float f = norm > args.q_threshold ? args.q_threshold / norm : 1.0f;
        const uint64_t kvb = (uint64_t) args.kv_slot * args.kv_dim +
                             (uint64_t) row * args.k_n;
        const uint64_t hb = (uint64_t) args.hist_slot * args.kv_dim +
                            (uint64_t) row * args.k_n;
        for (int i = (int) lane; i < args.k_n; i += 32) {
            const float v = x[i] * f;
            x[i] = v;
            if (args.kv_f16) ((device half *) kcache)[kvb + i] = (half) v;
            else kcache[kvb + i] = v;
            khist[hb + i] = kraw[(uint64_t) row * args.k_n + i];
        }
        return;
    }
    base += args.k_rows;
    if (g < base + args.r_rows) {
        const int row = g - base;
        device float *x = r + (uint64_t) row * args.r_n;
        device const float *s =
            r_scale + (uint64_t) (row % args.r_heads) * args.r_n;
        float ss = 0.0f;
        for (int i = (int) lane; i < args.r_n; i += 32) {
            const float v = x[i] * s[i];
            ss += v * v;
        }
        ss = simd_sum(ss);
        const float norm = sqrt(ss);
        const float f = norm > args.r_threshold ? args.r_threshold / norm : 1.0f;
        for (int i = (int) lane; i < args.r_n; i += 32) x[i] = (x[i] * s[i]) * f;
        return;
    }
    base += args.r_rows;
    const int row = g - base;
    if (row < 0 || row >= args.v_rows) return;
    device float *x = vc + (uint64_t) row * args.v_n;
    const int n4 = args.v_n / 4;
    float sumf = 0.0f;
    if ((int) lane < n4) {
        const float4 v = ((device const float4 *) x)[lane];
        sumf = dot(v, v);
    }
    sumf = simd_sum(sumf);
    const float mean = sumf / (float) args.v_n;
    const float scale = 1.0f / sqrt(mean + args.eps);
    if ((int) lane < n4) {
        float4 v = ((device float4 *) x)[lane];
        v *= scale;
        ((device float4 *) x)[lane] = v;
        const uint64_t base_off = (uint64_t) row * args.v_n + (uint64_t) lane * 4u;
        const uint64_t kvb = (uint64_t) args.kv_slot * args.kv_dim + base_off;
        const uint64_t hb = (uint64_t) args.hist_slot * args.kv_dim + base_off;
        if (args.kv_f16) {
            ((device half *) vcache)[kvb + 0] = (half) v.x;
            ((device half *) vcache)[kvb + 1] = (half) v.y;
            ((device half *) vcache)[kvb + 2] = (half) v.z;
            ((device half *) vcache)[kvb + 3] = (half) v.w;
        } else {
            vcache[kvb + 0] = v.x;
            vcache[kvb + 1] = v.y;
            vcache[kvb + 2] = v.z;
            vcache[kvb + 3] = v.w;
        }
        vhist[hb + 0] = vraw[base_off + 0];
        vhist[hb + 1] = vraw[base_off + 1];
        vhist[hb + 2] = vraw[base_off + 2];
        vhist[hb + 3] = vraw[base_off + 3];
    }
}

// Relative-position bias attention with a zero-value attention sink.
//   score(t,j) = q_t . k_j / sqrt(hd) + sum_r bias[r][t-j] * R[r,h,t] - sink
// The sink is the softmax entry (score 0, value 0), so the maximum includes
// 0 and the denominator starts at exp(-max).  SWA limits the window; full
// layers use every key.  One thread per (token, head); the 128-value output
// row uses a fixed local accumulator (correctness first).

struct ds4_metal_args_inkling2_attn {
    int32_t T;
    int32_t H;
    int32_t KV;
    int32_t hd;
    int32_t n_rel;
    int32_t extent;
    int32_t window;
    int32_t full;
    int32_t use_tau;
    int32_t log_floor;
    int32_t pos0;
    int32_t n_kv;
    int32_t kv_cap;
    int32_t kv_base;
    int32_t kv_linear;
    int32_t split;
    int32_t kv_f16;
    float   log_alpha;
};

static inline float inkling2_kv_get(device const char *p, uint64_t i, int f16) {
    return f16 ? (float) ((device const half *) p)[i]
               : ((device const float *) p)[i];
}

kernel void kernel_inkling2_attn(
        constant ds4_metal_args_inkling2_attn & args,
        device const float * q    [[buffer(1)]],
        device const float * k    [[buffer(2)]],
        device const float * v    [[buffer(3)]],
        device const float * r    [[buffer(4)]],
        device const float * sink [[buffer(5)]],
        device const float * bias [[buffer(6)]],
        device       float * out  [[buffer(7)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int t = (int) gid.x;
    const int h = (int) gid.y;
    if (t >= args.T || h >= args.H || args.hd > 128) return;

    const int kv_per = args.H / args.KV;
    const int kvh = h / kv_per;
    const int pos = args.pos0 + t;
    if (pos < 0 || pos >= args.n_kv) return;
    device const float * qv = q + ((uint64_t) t * args.H + h) * args.hd;
    device const float * rv = r + ((uint64_t) t * args.H + h) * args.n_rel;
    const float sk = sink[t * args.H + h];
    const int first = (args.full || pos + 1 <= args.window)
                          ? 0 : pos + 1 - args.window;
    const float inv_sqrt = 1.0f / sqrt((float) args.hd);
    const float tau = (args.full && args.use_tau)
                          ? 1.0f + args.log_alpha *
                                   log(fmax(1.0f, (float)(pos + 1) / (float) args.log_floor))
                          : 1.0f;

    float mx = 0.0f; // the sink
    for (int j = first; j <= pos; ++j) {
        const int jj = args.kv_linear ? (j - args.kv_base) : (j % args.kv_cap);
        device const char * kj = (device const char *) k + ((uint64_t) jj * args.KV + kvh) * args.hd * (args.kv_f16 ? 2 : 4);
        float dot = 0.0f;
        for (int d = 0; d < args.hd; ++d) dot += qv[d] * inkling2_kv_get(kj, d, args.kv_f16);
        float score = dot * inv_sqrt;
        const int dist = pos - j;
        if (dist < args.extent) {
            float tb = 0.0f;
            for (int rr = 0; rr < args.n_rel; ++rr) {
                tb += bias[rr + (uint64_t) dist * args.n_rel] * rv[rr];
            }
            score += tb;
        }
        score = score * tau - sk;
        mx = max(mx, score);
    }

    float acc[128];
    for (int d = 0; d < 128; ++d) acc[d] = 0.0f;
    float denom = exp(-mx); // the zero-value sink
    for (int j = first; j <= pos; ++j) {
        const int jj = args.kv_linear ? (j - args.kv_base) : (j % args.kv_cap);
        device const char * kj = (device const char *) k + ((uint64_t) jj * args.KV + kvh) * args.hd * (args.kv_f16 ? 2 : 4);
        float dot = 0.0f;
        for (int d = 0; d < args.hd; ++d) dot += qv[d] * inkling2_kv_get(kj, d, args.kv_f16);
        float score = dot * inv_sqrt;
        const int dist = pos - j;
        if (dist < args.extent) {
            float tb = 0.0f;
            for (int rr = 0; rr < args.n_rel; ++rr) {
                tb += bias[rr + (uint64_t) dist * args.n_rel] * rv[rr];
            }
            score += tb;
        }
        score = score * tau - sk;
        const float e = exp(score - mx);
        denom += e;
        device const char * vj = (device const char *) v + ((uint64_t) jj * args.KV + kvh) * args.hd * (args.kv_f16 ? 2 : 4);
        for (int d = 0; d < args.hd; ++d) acc[d] += e * inkling2_kv_get(vj, d, args.kv_f16);
    }
    const float inv = 1.0f / denom;
    device float * dst = out + ((uint64_t) t * args.H + h) * args.hd;
    for (int d = 0; d < args.hd; ++d) dst[d] = acc[d] * inv;
}

// Decode attention: one warp per query head, four value dims per lane.
// The old kernel kept a 128-float accumulator in one thread, which spilled and
// made the cost grow badly with context.  Keys are walked by the warp; the
// online softmax state is computed in lane 0 and broadcast.
kernel void kernel_inkling2_attn_decode(
        constant ds4_metal_args_inkling2_attn & args,
        device const float * q    [[buffer(1)]],
        device const float * k    [[buffer(2)]],
        device const float * v    [[buffer(3)]],
        device const float * r    [[buffer(4)]],
        device const float * sink [[buffer(5)]],
        device const float * bias [[buffer(6)]],
        device       float * out  [[buffer(7)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort warp [[simdgroup_index_in_threadgroup]]) {
    const int h = (int) tgpig * 4 + (int) warp;
    if (h >= args.H || args.hd != 128 || args.T != 1) return;
    const int kv_per = args.H / args.KV;
    const int kvh = h / kv_per;
    const int pos = args.pos0;
    if (pos < 0 || pos >= args.n_kv) return;
    device const float * qv = q + (uint64_t) h * 128u;
    device const float * rv = r + (uint64_t) h * args.n_rel;
    const float sk = sink[h];
    const int first = (args.full || pos + 1 <= args.window)
                          ? 0 : pos + 1 - args.window;
    const float inv_sqrt = 1.0f / sqrt(128.0f);
    const float tau = (args.full && args.use_tau)
                          ? 1.0f + args.log_alpha *
                                   log(fmax(1.0f, (float)(pos + 1) / (float) args.log_floor))
                          : 1.0f;
    const float q0 = qv[lane * 4u + 0u];
    const float q1 = qv[lane * 4u + 1u];
    const float q2 = qv[lane * 4u + 2u];
    const float q3 = qv[lane * 4u + 3u];
    const float rv_lane = lane < 16u ? rv[lane] : 0.0f;

    float m = 0.0f;          // sink logit
    float l = 1.0f;          // sink denominator
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int j = first; j <= pos; ++j) {
        const int jj = args.kv_linear ? (j - args.kv_base) : (j % args.kv_cap);
        device const char * kj = (device const char *) k + ((uint64_t) jj * args.KV + kvh) * 128u * (args.kv_f16 ? 2 : 4);
        const float dot = q0 * inkling2_kv_get(kj, lane * 4u + 0u, args.kv_f16) +
                          q1 * inkling2_kv_get(kj, lane * 4u + 1u, args.kv_f16) +
                          q2 * inkling2_kv_get(kj, lane * 4u + 2u, args.kv_f16) +
                          q3 * inkling2_kv_get(kj, lane * 4u + 3u, args.kv_f16);
        float score = simd_sum(dot) * inv_sqrt;
        const int dist = pos - j;
        if (dist < args.extent) {
            const float rb = lane < 16u
                                 ? bias[(uint64_t) dist * args.n_rel + lane] *
                                       rv_lane
                                 : 0.0f;
            score += simd_sum(rb);
        }
        score = score * tau - sk;

        float m_new = 0.0f, e = 0.0f, scale = 0.0f;
        if (lane == 0u) {
            m_new = max(m, score);
            e = exp(score - m_new);
            scale = exp(m - m_new);
        }
        m_new = simd_shuffle(m_new, 0u);
        e = simd_shuffle(e, 0u);
        scale = simd_shuffle(scale, 0u);
        m = m_new;
        l = l * scale + e;
        device const char * vj = (device const char *) v + ((uint64_t) jj * args.KV + kvh) * 128u * (args.kv_f16 ? 2 : 4);
        a0 = a0 * scale + e * inkling2_kv_get(vj, lane * 4u + 0u, args.kv_f16);
        a1 = a1 * scale + e * inkling2_kv_get(vj, lane * 4u + 1u, args.kv_f16);
        a2 = a2 * scale + e * inkling2_kv_get(vj, lane * 4u + 2u, args.kv_f16);
        a3 = a3 * scale + e * inkling2_kv_get(vj, lane * 4u + 3u, args.kv_f16);
        (void) m_new;
        (void) e;
        (void) scale;
    }
    const float inv = 1.0f / l;
    device float * dst = out + (uint64_t) h * 128u;
    dst[lane * 4u + 0u] = a0 * inv;
    dst[lane * 4u + 1u] = a1 * inv;
    dst[lane * 4u + 2u] = a2 * inv;
    dst[lane * 4u + 3u] = a3 * inv;
}

// Key-split decode attention: one threadgroup per query head, eight warps
// splitting the key range, then one threadgroup combine.  Keeps the cost
// flat as the context grows instead of walking every key on one warp.
kernel void kernel_inkling2_attn_decode_split(
        constant ds4_metal_args_inkling2_attn & args,
        device const float * q    [[buffer(1)]],
        device const float * k    [[buffer(2)]],
        device const float * v    [[buffer(3)]],
        device const float * r    [[buffer(4)]],
        device const float * sink [[buffer(5)]],
        device const float * bias [[buffer(6)]],
        device       float * out  [[buffer(7)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort warp [[simdgroup_index_in_threadgroup]],
        ushort nwarps [[simdgroups_per_threadgroup]]) {
    threadgroup float pm[32];
    threadgroup float pl[32];
    threadgroup float pa[32][32][4];

    const int h = (int) tgpig;
    if (h >= args.H || args.hd != 128 || args.T != 1) return;
    const int kv_per = args.H / args.KV;
    const int kvh = h / kv_per;
    const int pos = args.pos0;
    if (pos < 0 || pos >= args.n_kv) return;
    device const float * qv = q + (uint64_t) h * 128u;
    device const float * rv = r + (uint64_t) h * args.n_rel;
    const float sk = sink[h];
    const int first = (args.full || pos + 1 <= args.window)
                          ? 0 : pos + 1 - args.window;
    const float inv_sqrt = 1.0f / sqrt(128.0f);
    const float tau = (args.full && args.use_tau)
                          ? 1.0f + args.log_alpha *
                                   log(fmax(1.0f, (float)(pos + 1) / (float) args.log_floor))
                          : 1.0f;
    const float q0 = qv[lane * 4u + 0u];
    const float q1 = qv[lane * 4u + 1u];
    const float q2 = qv[lane * 4u + 2u];
    const float q3 = qv[lane * 4u + 3u];
    const float rv_lane = lane < 16u ? rv[lane] : 0.0f;

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int j = first + (int) warp; j <= pos; j += (int) nwarps) {
        const int jj = args.kv_linear ? (j - args.kv_base) : (j % args.kv_cap);
        device const char * kj = (device const char *) k + ((uint64_t) jj * args.KV + kvh) * 128u * (args.kv_f16 ? 2 : 4);
        const float dot = q0 * inkling2_kv_get(kj, lane * 4u + 0u, args.kv_f16) +
                          q1 * inkling2_kv_get(kj, lane * 4u + 1u, args.kv_f16) +
                          q2 * inkling2_kv_get(kj, lane * 4u + 2u, args.kv_f16) +
                          q3 * inkling2_kv_get(kj, lane * 4u + 3u, args.kv_f16);
        float score = simd_sum(dot) * inv_sqrt;
        const int dist = pos - j;
        if (dist < args.extent) {
            const float rb = lane < 16u
                                 ? bias[(uint64_t) dist * args.n_rel + lane] *
                                       rv_lane
                                 : 0.0f;
            score += simd_sum(rb);
        }
        score = score * tau - sk;

        float m_new = 0.0f, e = 0.0f, sc = 0.0f;
        if (lane == 0u) {
            m_new = max(m, score);
            e = exp(score - m_new);
            sc = exp(m - m_new);
        }
        m_new = simd_shuffle(m_new, 0u);
        e = simd_shuffle(e, 0u);
        sc = simd_shuffle(sc, 0u);
        m = m_new;
        l = l * sc + e;
        device const char * vj = (device const char *) v + ((uint64_t) jj * args.KV + kvh) * 128u * (args.kv_f16 ? 2 : 4);
        a0 = a0 * sc + e * inkling2_kv_get(vj, lane * 4u + 0u, args.kv_f16);
        a1 = a1 * sc + e * inkling2_kv_get(vj, lane * 4u + 1u, args.kv_f16);
        a2 = a2 * sc + e * inkling2_kv_get(vj, lane * 4u + 2u, args.kv_f16);
        a3 = a3 * sc + e * inkling2_kv_get(vj, lane * 4u + 3u, args.kv_f16);
    }

    if (lane == 0u) { pm[warp] = m; pl[warp] = l; }
    pa[warp][lane][0] = a0;
    pa[warp][lane][1] = a1;
    pa[warp][lane][2] = a2;
    pa[warp][lane][3] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        float M = 0.0f;                 // the sink score
        for (uint w = 0; w < nwarps; w++) {
            if (pl[w] > 0.0f) M = max(M, pm[w]);
        }
        float L = exp(-M);
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        for (uint w = 0; w < nwarps; w++) {
            if (pl[w] <= 0.0f) continue;
            const float s = exp(pm[w] - M);
            L += pl[w] * s;
            c0 += pa[w][lane][0] * s;
            c1 += pa[w][lane][1] * s;
            c2 += pa[w][lane][2] * s;
            c3 += pa[w][lane][3] * s;
        }
        const float inv = 1.0f / L;
        device float * dst = out + (uint64_t) h * 128u;
        dst[lane * 4u + 0u] = c0 * inv;
        dst[lane * 4u + 1u] = c1 * inv;
        dst[lane * 4u + 2u] = c2 * inv;
        dst[lane * 4u + 3u] = c3 * inv;
    }
}

// Three-query-head variant of the key-split decode attention: Inkling has
// 24 query heads over 8 KV heads, so one threadgroup handles the three query
// heads that share a KV head and reads each K/V vector once.  The per-head
// warp split and reduction order match the one-head kernel exactly.
#define INK_ATTN3_WARPS 8

kernel void kernel_inkling2_attn_decode_part3(
        constant ds4_metal_args_inkling2_attn & args,
        device const float * q    [[buffer(1)]],
        device const float * k    [[buffer(2)]],
        device const float * v    [[buffer(3)]],
        device const float * r    [[buffer(4)]],
        device const float * sink [[buffer(5)]],
        device const float * bias [[buffer(6)]],
        device       float * part [[buffer(7)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort warp [[simdgroup_index_in_threadgroup]],
        ushort nwarps [[simdgroups_per_threadgroup]]) {
    threadgroup float pm[3][INK_ATTN3_WARPS];
    threadgroup float pl[3][INK_ATTN3_WARPS];
    threadgroup float pa[3][INK_ATTN3_WARPS][32][4];

    const int split = args.split > 0 ? args.split : 1;
    const int g = (int) tgpig / split;
    const int s = (int) tgpig - g * split;
    if (g >= args.KV || args.hd != 128 || args.T != 1 ||
        nwarps > INK_ATTN3_WARPS || args.H != 3 * args.KV) {
        return;
    }
    const int h0 = g * 3;
    const int pos = args.pos0;
    if (pos < 0 || pos >= args.n_kv) return;
    device const float * q0p = q + (uint64_t) (h0 + 0) * 128u;
    device const float * q1p = q + (uint64_t) (h0 + 1) * 128u;
    device const float * q2p = q + (uint64_t) (h0 + 2) * 128u;
    device const float * r0p = r + (uint64_t) (h0 + 0) * args.n_rel;
    device const float * r1p = r + (uint64_t) (h0 + 1) * args.n_rel;
    device const float * r2p = r + (uint64_t) (h0 + 2) * args.n_rel;
    const float sk0 = sink[h0 + 0];
    const float sk1 = sink[h0 + 1];
    const float sk2 = sink[h0 + 2];
    const int first = (args.full || pos + 1 <= args.window)
                          ? 0 : pos + 1 - args.window;
    const int total = pos + 1 - first;
    const int chunk = (total + split - 1) / split;
    const int begin = first + s * chunk;
    const int end = min(pos + 1, begin + chunk);
    const float inv_sqrt = 1.0f / sqrt(128.0f);
    const float tau = (args.full && args.use_tau)
                          ? 1.0f + args.log_alpha *
                                   log(fmax(1.0f, (float)(pos + 1) / (float) args.log_floor))
                          : 1.0f;

    const float4 q0v = ((device const float4 *) q0p)[lane];
    const float4 q1v = ((device const float4 *) q1p)[lane];
    const float4 q2v = ((device const float4 *) q2p)[lane];
    const float rv0 = lane < 16u ? r0p[lane] : 0.0f;
    const float rv1 = lane < 16u ? r1p[lane] : 0.0f;
    const float rv2 = lane < 16u ? r2p[lane] : 0.0f;

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;

    int j = begin + (int) warp;
    int jj = args.kv_linear ? (j - args.kv_base) : (j % args.kv_cap);
    for (; j < end; ) {
        device const char * kj = (device const char *) k + ((uint64_t) jj * args.KV + g) * 128u * (args.kv_f16 ? 2 : 4);
        float4 k4;
        if (args.kv_f16) k4 = float4(((device const half4 *) kj)[lane]);
        else k4 = ((device const float4 *) kj)[lane];
        /* The relative-bias contribution is linear, so it rides the same
         * warp reduction as the QK dot (score = (q.k)/sqrt(d) + bias.r). */
        const int dist = pos - j;
        const float b = (dist < args.extent && lane < 16u)
                            ? bias[(uint64_t) dist * args.n_rel + lane]
                            : 0.0f;
        float d0 = q0v.x * k4.x + q0v.y * k4.y + q0v.z * k4.z + q0v.w * k4.w;
        float d1 = q1v.x * k4.x + q1v.y * k4.y + q1v.z * k4.z + q1v.w * k4.w;
        float d2 = q2v.x * k4.x + q2v.y * k4.y + q2v.z * k4.z + q2v.w * k4.w;
        d0 = simd_sum(d0 * inv_sqrt + b * rv0);
        d1 = simd_sum(d1 * inv_sqrt + b * rv1);
        d2 = simd_sum(d2 * inv_sqrt + b * rv2);
        d0 = d0 * tau - sk0;
        d1 = d1 * tau - sk1;
        d2 = d2 * tau - sk2;

        float mn = 0.0f, e = 0.0f, sc = 0.0f;
        if (lane == 0u) { mn = max(m0, d0); e = exp(d0 - mn); sc = exp(m0 - mn); }
        mn = simd_shuffle(mn, 0u);
        e = simd_shuffle(e, 0u);
        sc = simd_shuffle(sc, 0u);
        m0 = mn;
        l0 = l0 * sc + e;
        device const char * vj = (device const char *) v + ((uint64_t) jj * args.KV + g) * 128u * (args.kv_f16 ? 2 : 4);
        float4 v4;
        if (args.kv_f16) v4 = float4(((device const half4 *) vj)[lane]);
        else v4 = ((device const float4 *) vj)[lane];
        a00 = a00 * sc + e * v4.x;
        a01 = a01 * sc + e * v4.y;
        a02 = a02 * sc + e * v4.z;
        a03 = a03 * sc + e * v4.w;

        if (lane == 0u) { mn = max(m1, d1); e = exp(d1 - mn); sc = exp(m1 - mn); }
        mn = simd_shuffle(mn, 0u);
        e = simd_shuffle(e, 0u);
        sc = simd_shuffle(sc, 0u);
        m1 = mn;
        l1 = l1 * sc + e;
        a10 = a10 * sc + e * v4.x;
        a11 = a11 * sc + e * v4.y;
        a12 = a12 * sc + e * v4.z;
        a13 = a13 * sc + e * v4.w;

        if (lane == 0u) { mn = max(m2, d2); e = exp(d2 - mn); sc = exp(m2 - mn); }
        mn = simd_shuffle(mn, 0u);
        e = simd_shuffle(e, 0u);
        sc = simd_shuffle(sc, 0u);
        m2 = mn;
        l2 = l2 * sc + e;
        a20 = a20 * sc + e * v4.x;
        a21 = a21 * sc + e * v4.y;
        a22 = a22 * sc + e * v4.z;
        a23 = a23 * sc + e * v4.w;

        j += (int) nwarps;
        jj += (int) nwarps;
        if (!args.kv_linear && jj >= args.kv_cap) jj -= args.kv_cap;
    }

    if (lane == 0u) {
        pm[0][warp] = m0; pl[0][warp] = l0;
        pm[1][warp] = m1; pl[1][warp] = l1;
        pm[2][warp] = m2; pl[2][warp] = l2;
    }
    pa[0][warp][lane][0] = a00; pa[0][warp][lane][1] = a01;
    pa[0][warp][lane][2] = a02; pa[0][warp][lane][3] = a03;
    pa[1][warp][lane][0] = a10; pa[1][warp][lane][1] = a11;
    pa[1][warp][lane][2] = a12; pa[1][warp][lane][3] = a13;
    pa[2][warp][lane][0] = a20; pa[2][warp][lane][1] = a21;
    pa[2][warp][lane][2] = a22; pa[2][warp][lane][3] = a23;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        for (int hh = 0; hh < 3; ++hh) {
            float M = -INFINITY;
            for (uint w = 0; w < nwarps; w++) {
                if (pl[hh][w] > 0.0f) M = max(M, pm[hh][w]);
            }
            float L = 0.0f;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            if (M > -INFINITY) {
                for (uint w = 0; w < nwarps; w++) {
                    if (pl[hh][w] <= 0.0f) continue;
                    const float sc = exp(pm[hh][w] - M);
                    L += pl[hh][w] * sc;
                    c0 += pa[hh][w][lane][0] * sc;
                    c1 += pa[hh][w][lane][1] * sc;
                    c2 += pa[hh][w][lane][2] * sc;
                    c3 += pa[hh][w][lane][3] * sc;
                }
            }
            device float *dst = part +
                (uint64_t) ((h0 + hh) * split + s) * 130u;
            dst[0] = M;
            dst[1] = L;
            dst[2 + lane * 4u + 0u] = c0;
            dst[2 + lane * 4u + 1u] = c1;
            dst[2 + lane * 4u + 2u] = c2;
            dst[2 + lane * 4u + 3u] = c3;
        }
    }
}

// Batched (prefill) attention: one threadgroup per (query token, KV head)
// covering the three query heads of that KV head.  Eight warps split the
// causal key range and merge with an online softmax, so the old
// one-thread-per-(token, head) scan (and its 128-float local accumulator)
// is replaced by a warp-parallel flash-style pass.
kernel void kernel_inkling2_attn_prefill3(
        constant ds4_metal_args_inkling2_attn & args,
        device const float * q    [[buffer(1)]],
        device const float * k    [[buffer(2)]],
        device const float * v    [[buffer(3)]],
        device const float * r    [[buffer(4)]],
        device const float * sink [[buffer(5)]],
        device const float * bias [[buffer(6)]],
        device       float * out  [[buffer(7)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort warp [[simdgroup_index_in_threadgroup]],
        ushort nwarps [[simdgroups_per_threadgroup]]) {
    threadgroup float pm[3][INK_ATTN3_WARPS];
    threadgroup float pl[3][INK_ATTN3_WARPS];
    threadgroup float pa[3][INK_ATTN3_WARPS][32][4];

    const int t = (int) tgpig.x;
    const int g = (int) tgpig.y;
    if (t >= args.T || g >= args.KV || args.hd != 128 ||
        nwarps > INK_ATTN3_WARPS || args.H != 3 * args.KV) {
        return;
    }
    const int pos = args.pos0 + t;
    if (pos < 0 || pos >= args.n_kv) return;
    const int h0 = g * 3;
    device const float * q0p = q + ((uint64_t) t * args.H + h0 + 0) * 128u;
    device const float * q1p = q + ((uint64_t) t * args.H + h0 + 1) * 128u;
    device const float * q2p = q + ((uint64_t) t * args.H + h0 + 2) * 128u;
    device const float * r0p = r + ((uint64_t) t * args.H + h0 + 0) * args.n_rel;
    device const float * r1p = r + ((uint64_t) t * args.H + h0 + 1) * args.n_rel;
    device const float * r2p = r + ((uint64_t) t * args.H + h0 + 2) * args.n_rel;
    const float sk0 = sink[t * args.H + h0 + 0];
    const float sk1 = sink[t * args.H + h0 + 1];
    const float sk2 = sink[t * args.H + h0 + 2];
    const int first = (args.full || pos + 1 <= args.window)
                          ? 0 : pos + 1 - args.window;
    const float inv_sqrt = 1.0f / sqrt(128.0f);
    const float tau = (args.full && args.use_tau)
                          ? 1.0f + args.log_alpha *
                                   log(fmax(1.0f, (float)(pos + 1) / (float) args.log_floor))
                          : 1.0f;

    const float4 q0v = ((device const float4 *) q0p)[lane];
    const float4 q1v = ((device const float4 *) q1p)[lane];
    const float4 q2v = ((device const float4 *) q2p)[lane];
    const float rv0 = lane < 16u ? r0p[lane] : 0.0f;
    const float rv1 = lane < 16u ? r1p[lane] : 0.0f;
    const float rv2 = lane < 16u ? r2p[lane] : 0.0f;

    /* Per-warp partials exclude the sink; the combine adds it once. */
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;

    int j = first + (int) warp;
    int jj = args.kv_linear ? (j - args.kv_base) : (j % args.kv_cap);
    for (; j <= pos; ) {
        device const char * kj = (device const char *) k + ((uint64_t) jj * args.KV + g) * 128u * (args.kv_f16 ? 2 : 4);
        float4 k4;
        if (args.kv_f16) k4 = float4(((device const half4 *) kj)[lane]);
        else k4 = ((device const float4 *) kj)[lane];
        const int dist = pos - j;
        const float b = (dist < args.extent && lane < 16u)
                            ? bias[(uint64_t) dist * args.n_rel + lane]
                            : 0.0f;
        float d0 = q0v.x * k4.x + q0v.y * k4.y + q0v.z * k4.z + q0v.w * k4.w;
        float d1 = q1v.x * k4.x + q1v.y * k4.y + q1v.z * k4.z + q1v.w * k4.w;
        float d2 = q2v.x * k4.x + q2v.y * k4.y + q2v.z * k4.z + q2v.w * k4.w;
        d0 = simd_sum(d0 * inv_sqrt + b * rv0) * tau - sk0;
        d1 = simd_sum(d1 * inv_sqrt + b * rv1) * tau - sk1;
        d2 = simd_sum(d2 * inv_sqrt + b * rv2) * tau - sk2;

        float mn = 0.0f, e = 0.0f, sc = 0.0f;
        if (lane == 0u) { mn = max(m0, d0); e = exp(d0 - mn); sc = exp(m0 - mn); }
        mn = simd_shuffle(mn, 0u);
        e = simd_shuffle(e, 0u);
        sc = simd_shuffle(sc, 0u);
        m0 = mn;
        l0 = l0 * sc + e;
        device const char * vj = (device const char *) v + ((uint64_t) jj * args.KV + g) * 128u * (args.kv_f16 ? 2 : 4);
        float4 v4;
        if (args.kv_f16) v4 = float4(((device const half4 *) vj)[lane]);
        else v4 = ((device const float4 *) vj)[lane];
        a00 = a00 * sc + e * v4.x;
        a01 = a01 * sc + e * v4.y;
        a02 = a02 * sc + e * v4.z;
        a03 = a03 * sc + e * v4.w;

        if (lane == 0u) { mn = max(m1, d1); e = exp(d1 - mn); sc = exp(m1 - mn); }
        mn = simd_shuffle(mn, 0u);
        e = simd_shuffle(e, 0u);
        sc = simd_shuffle(sc, 0u);
        m1 = mn;
        l1 = l1 * sc + e;
        a10 = a10 * sc + e * v4.x;
        a11 = a11 * sc + e * v4.y;
        a12 = a12 * sc + e * v4.z;
        a13 = a13 * sc + e * v4.w;

        if (lane == 0u) { mn = max(m2, d2); e = exp(d2 - mn); sc = exp(m2 - mn); }
        mn = simd_shuffle(mn, 0u);
        e = simd_shuffle(e, 0u);
        sc = simd_shuffle(sc, 0u);
        m2 = mn;
        l2 = l2 * sc + e;
        a20 = a20 * sc + e * v4.x;
        a21 = a21 * sc + e * v4.y;
        a22 = a22 * sc + e * v4.z;
        a23 = a23 * sc + e * v4.w;

        j += (int) nwarps;
        jj += (int) nwarps;
        if (!args.kv_linear && jj >= args.kv_cap) jj -= args.kv_cap;
    }

    if (lane == 0u) {
        pm[0][warp] = m0; pl[0][warp] = l0;
        pm[1][warp] = m1; pl[1][warp] = l1;
        pm[2][warp] = m2; pl[2][warp] = l2;
    }
    pa[0][warp][lane][0] = a00; pa[0][warp][lane][1] = a01;
    pa[0][warp][lane][2] = a02; pa[0][warp][lane][3] = a03;
    pa[1][warp][lane][0] = a10; pa[1][warp][lane][1] = a11;
    pa[1][warp][lane][2] = a12; pa[1][warp][lane][3] = a13;
    pa[2][warp][lane][0] = a20; pa[2][warp][lane][1] = a21;
    pa[2][warp][lane][2] = a22; pa[2][warp][lane][3] = a23;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        for (int hh = 0; hh < 3; ++hh) {
            float M = 0.0f;          // the sink score
            for (uint w = 0; w < nwarps; w++) M = max(M, pm[hh][w]);
            float L = exp(-M);
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            for (uint w = 0; w < nwarps; w++) {
                if (pl[hh][w] <= 0.0f) continue;
                const float sc = exp(pm[hh][w] - M);
                L += pl[hh][w] * sc;
                c0 += pa[hh][w][lane][0] * sc;
                c1 += pa[hh][w][lane][1] * sc;
                c2 += pa[hh][w][lane][2] * sc;
                c3 += pa[hh][w][lane][3] * sc;
            }
            const float inv = 1.0f / L;
            device float *dst = out + ((uint64_t) t * args.H + h0 + hh) * 128u;
            dst[lane * 4u + 0u] = c0 * inv;
            dst[lane * 4u + 1u] = c1 * inv;
            dst[lane * 4u + 2u] = c2 * inv;
            dst[lane * 4u + 3u] = c3 * inv;
        }
    }
}

// Two-stage key split: `split` threadgroups per head compute partial
// softmax/values over contiguous key ranges, then a combine kernel adds the
// sink once.  This keeps full-attention visits flat at 32K.
#define INK_ATTN_PART_FLOATS 130

kernel void kernel_inkling2_attn_decode_part(
        constant ds4_metal_args_inkling2_attn & args,
        device const float * q    [[buffer(1)]],
        device const float * k    [[buffer(2)]],
        device const float * v    [[buffer(3)]],
        device const float * r    [[buffer(4)]],
        device const float * sink [[buffer(5)]],
        device const float * bias [[buffer(6)]],
        device       float * part [[buffer(7)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort warp [[simdgroup_index_in_threadgroup]],
        ushort nwarps [[simdgroups_per_threadgroup]]) {
    threadgroup float pm[32];
    threadgroup float pl[32];
    threadgroup float pa[32][32][4];

    const int split = args.split > 0 ? args.split : 1;
    const int h = (int) tgpig / split;
    const int s = (int) tgpig - h * split;
    if (h >= args.H || args.hd != 128 || args.T != 1) return;
    const int kv_per = args.H / args.KV;
    const int kvh = h / kv_per;
    const int pos = args.pos0;
    if (pos < 0 || pos >= args.n_kv) return;
    device const float * qv = q + (uint64_t) h * 128u;
    device const float * rv = r + (uint64_t) h * args.n_rel;
    const float sk = sink[h];
    const int first = (args.full || pos + 1 <= args.window)
                          ? 0 : pos + 1 - args.window;
    const int total = pos + 1 - first;
    const int chunk = (total + split - 1) / split;
    const int begin = first + s * chunk;
    const int end = min(pos + 1, begin + chunk);
    const float inv_sqrt = 1.0f / sqrt(128.0f);
    const float tau = (args.full && args.use_tau)
                          ? 1.0f + args.log_alpha *
                                   log(fmax(1.0f, (float)(pos + 1) / (float) args.log_floor))
                          : 1.0f;
    const float q0 = qv[lane * 4u + 0u];
    const float q1 = qv[lane * 4u + 1u];
    const float q2 = qv[lane * 4u + 2u];
    const float q3 = qv[lane * 4u + 3u];
    const float rv_lane = lane < 16u ? rv[lane] : 0.0f;

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int j = begin + (int) warp; j < end; j += (int) nwarps) {
        const int jj = args.kv_linear ? (j - args.kv_base) : (j % args.kv_cap);
        device const char * kj = (device const char *) k + ((uint64_t) jj * args.KV + kvh) * 128u * (args.kv_f16 ? 2 : 4);
        const float dot = q0 * inkling2_kv_get(kj, lane * 4u + 0u, args.kv_f16) +
                          q1 * inkling2_kv_get(kj, lane * 4u + 1u, args.kv_f16) +
                          q2 * inkling2_kv_get(kj, lane * 4u + 2u, args.kv_f16) +
                          q3 * inkling2_kv_get(kj, lane * 4u + 3u, args.kv_f16);
        float score = simd_sum(dot) * inv_sqrt;
        const int dist = pos - j;
        if (dist < args.extent) {
            const float rb = lane < 16u
                                 ? bias[(uint64_t) dist * args.n_rel + lane] *
                                       rv_lane
                                 : 0.0f;
            score += simd_sum(rb);
        }
        score = score * tau - sk;
        float m_new = 0.0f, e = 0.0f, sc = 0.0f;
        if (lane == 0u) {
            m_new = max(m, score);
            e = exp(score - m_new);
            sc = exp(m - m_new);
        }
        m_new = simd_shuffle(m_new, 0u);
        e = simd_shuffle(e, 0u);
        sc = simd_shuffle(sc, 0u);
        m = m_new;
        l = l * sc + e;
        device const char * vj = (device const char *) v + ((uint64_t) jj * args.KV + kvh) * 128u * (args.kv_f16 ? 2 : 4);
        a0 = a0 * sc + e * inkling2_kv_get(vj, lane * 4u + 0u, args.kv_f16);
        a1 = a1 * sc + e * inkling2_kv_get(vj, lane * 4u + 1u, args.kv_f16);
        a2 = a2 * sc + e * inkling2_kv_get(vj, lane * 4u + 2u, args.kv_f16);
        a3 = a3 * sc + e * inkling2_kv_get(vj, lane * 4u + 3u, args.kv_f16);
    }

    if (lane == 0u) { pm[warp] = m; pl[warp] = l; }
    pa[warp][lane][0] = a0;
    pa[warp][lane][1] = a1;
    pa[warp][lane][2] = a2;
    pa[warp][lane][3] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        float M = -INFINITY;
        for (uint w = 0; w < nwarps; w++) {
            if (pl[w] > 0.0f) M = max(M, pm[w]);
        }
        float L = 0.0f;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        if (M > -INFINITY) {
            for (uint w = 0; w < nwarps; w++) {
                if (pl[w] <= 0.0f) continue;
                const float sc = exp(pm[w] - M);
                L += pl[w] * sc;
                c0 += pa[w][lane][0] * sc;
                c1 += pa[w][lane][1] * sc;
                c2 += pa[w][lane][2] * sc;
                c3 += pa[w][lane][3] * sc;
            }
        }
        device float *dst = part + (uint64_t)(h * split + s) * INK_ATTN_PART_FLOATS;
        dst[0] = M;
        dst[1] = L;
        dst[2 + lane * 4u + 0u] = c0;
        dst[2 + lane * 4u + 1u] = c1;
        dst[2 + lane * 4u + 2u] = c2;
        dst[2 + lane * 4u + 3u] = c3;
    }
}

kernel void kernel_inkling2_attn_decode_combine(
        constant ds4_metal_args_inkling2_attn & args,
        device const float * part [[buffer(1)]],
        device const float * sink [[buffer(2)]],
        device       float * out  [[buffer(3)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const int h = (int) tgpig;
    const int split = args.split > 0 ? args.split : 1;
    if (h >= args.H) return;
    const float sk = sink[h];
    float M = 0.0f;   // sink score
    for (int s = 0; s < split; s++) {
        const device float *p = part + (uint64_t)(h * split + s) * INK_ATTN_PART_FLOATS;
        if (p[1] > 0.0f) M = max(M, p[0]);
    }
    float L = exp(-M);
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (int s = 0; s < split; s++) {
        const device float *p = part + (uint64_t)(h * split + s) * INK_ATTN_PART_FLOATS;
        if (p[1] <= 0.0f) continue;
        const float e = exp(p[0] - M);
        L += p[1] * e;
        c0 += p[2 + lane * 4u + 0u] * e;
        c1 += p[2 + lane * 4u + 1u] * e;
        c2 += p[2 + lane * 4u + 2u] * e;
        c3 += p[2 + lane * 4u + 3u] * e;
    }
    const float inv = 1.0f / L;
    device float *dst = out + (uint64_t) h * 128u;
    dst[lane * 4u + 0u] = c0 * inv;
    dst[lane * 4u + 1u] = c1 * inv;
    dst[lane * 4u + 2u] = c2 * inv;
    dst[lane * 4u + 3u] = c3 * inv;
}

// Depth mix: RMS-normalize every block state and the current row, score them
// against 1..3 learned queries, softmax over states and return the weighted
// sum for each query.  states is [n_states][T][E] with cur as the last plane.

struct ds4_metal_args_inkling2_mix {
    int32_t n_states;
    int32_t T;
    int32_t E;
    int32_t nq;
    float   eps;
    float   score_scale;
};

kernel void kernel_inkling2_mix(
        constant ds4_metal_args_inkling2_mix & args,
        device const float * states [[buffer(1)]],
        device const float * query  [[buffer(2)]],
        device       float * out    [[buffer(3)]],
        uint tgpig  [[threadgroup_position_in_grid]],
        ushort ti   [[thread_index_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]]) {
    threadgroup float red[256];
    threadgroup float norm_scale[8];
    threadgroup float scores[8];
    threadgroup float weights[8];

    const int t  = (int) (tgpig / (uint) args.nq);
    const int qi = (int) (tgpig % (uint) args.nq);
    const int E  = args.E;
    const int ns = args.n_states;

    // RMS scale of each state at this token.
    for (int s = 0; s < ns; ++s) {
        float ss = 0.0f;
        device const float * row = states + ((uint64_t) s * args.T + t) * E;
        for (int e = ti; e < E; e += ntg) ss += row[e] * row[e];
        red[ti] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int stride = ntg / 2; stride > 0; stride >>= 1) {
            if (ti < stride) red[ti] += red[ti + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (ti == 0) norm_scale[s] = rsqrt(red[0] / (float) E + args.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Query scores against the normalized states.
    device const float * qv = query + (uint64_t) qi * E;
    for (int s = 0; s < ns; ++s) {
        float dot = 0.0f;
        device const float * row = states + ((uint64_t) s * args.T + t) * E;
        for (int e = ti; e < E; e += ntg) dot += row[e] * norm_scale[s] * qv[e];
        red[ti] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int stride = ntg / 2; stride > 0; stride >>= 1) {
            if (ti < stride) red[ti] += red[ti + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (ti == 0) scores[s] = red[0] * args.score_scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (ti == 0) {
        float mx = -1e30f;
        for (int s = 0; s < ns; ++s) mx = max(mx, scores[s]);
        float sum = 0.0f;
        for (int s = 0; s < ns; ++s) {
            weights[s] = exp(scores[s] - mx);
            sum += weights[s];
        }
        const float inv = 1.0f / sum;
        for (int s = 0; s < ns; ++s) weights[s] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float * dst = out + ((uint64_t) qi * args.T + t) * E;
    for (int e = ti; e < E; e += ntg) {
        float acc = 0.0f;
        for (int s = 0; s < ns; ++s) {
            acc += weights[s] * norm_scale[s] *
                   states[((uint64_t) s * args.T + t) * E + e];
        }
        dst[e] = acc;
    }
}

// Decode variant of the depth mix: the <=4 residual banks and the current
// row live in separate one-row buffers, so the kernel gathers them directly
// instead of the host copying every bank into a contiguous staging tensor.
kernel void kernel_inkling2_mix_multi(
        constant ds4_metal_args_inkling2_mix & args,
        device const float * s0 [[buffer(1)]],
        device const float * s1 [[buffer(2)]],
        device const float * s2 [[buffer(3)]],
        device const float * s3 [[buffer(4)]],
        device const float * s4 [[buffer(5)]],
        device const float * query [[buffer(6)]],
        device       float * out   [[buffer(7)]],
        uint tgpig  [[threadgroup_position_in_grid]],
        ushort ti   [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort warp [[simdgroup_index_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]]) {
    /* One pass per token: each state's RMS and its query dot share the same
     * row, so both partial sums ride one strided read and are reduced with
     * warp shuffles instead of a barrier per tree step (the old form ran ten
     * such reductions, each with eight barriers, on a single threadgroup). */
    threadgroup float red_ss[8][32];
    threadgroup float red_dot[8][32];
    threadgroup float norm_scale[8];
    threadgroup float weights[8];

    const int qi = (int) (tgpig % (uint) args.nq);
    const int E  = args.E;
    const int ns = min(args.n_states, 8);
    const int nwarp = ntg / 32u;

    device const float *row0 = s0;
    device const float *row1 = s1;
    device const float *row2 = s2;
    device const float *row3 = s3;
    device const float *row4 = s4;
#define INK_MIX_ROW(S) ((S) == 0 ? row0 : (S) == 1 ? row1 : \
                        (S) == 2 ? row2 : (S) == 3 ? row3 : row4)

    float ss[8], dt[8];
    for (int s = 0; s < ns; ++s) { ss[s] = 0.0f; dt[s] = 0.0f; }
    device const float *qv = query + (uint64_t) qi * E;
    for (int e = ti; e < E; e += ntg) {
        const float q = qv[e];
        for (int s = 0; s < ns; ++s) {
            const float r = INK_MIX_ROW(s)[e];
            ss[s] += r * r;
            dt[s] += r * q;
        }
    }
    for (int s = 0; s < ns; ++s) {
        const float a = simd_sum(ss[s]), b = simd_sum(dt[s]);
        if (lane == 0) { red_ss[s][warp] = a; red_dot[s][warp] = b; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti == 0) {
        float scores[8], mx = -1e30f;
        for (int s = 0; s < ns; ++s) {
            float a = 0.0f, b = 0.0f;
            for (int w = 0; w < nwarp; ++w) { a += red_ss[s][w]; b += red_dot[s][w]; }
            norm_scale[s] = rsqrt(a / (float) E + args.eps);
            scores[s] = b * norm_scale[s] * args.score_scale;
            mx = max(mx, scores[s]);
        }
        float sum = 0.0f;
        for (int s = 0; s < ns; ++s) {
            weights[s] = exp(scores[s] - mx);
            sum += weights[s];
        }
        const float inv = 1.0f / sum;
        for (int s = 0; s < ns; ++s) weights[s] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *dst = out + (uint64_t) qi * E;
    for (int e = ti; e < E; e += ntg) {
        float acc = 0.0f;
        for (int s = 0; s < ns; ++s) {
            acc += weights[s] * norm_scale[s] * INK_MIX_ROW(s)[e];
        }
        dst[e] = acc;
    }
#undef INK_MIX_ROW
}

// Loop control: concatenated RMS over [cur; message], a rank-64 bottleneck,
// then out = (1 - tanh(forget . g)) * cur + tanh(gain . g) * message.

struct ds4_metal_args_inkling2_control {
    int32_t E;
    int32_t rank;
    int32_t T;
    float   eps;
};

kernel void kernel_inkling2_control(
        constant ds4_metal_args_inkling2_control & args,
        device const float * cur    [[buffer(1)]],
        device const float * msg    [[buffer(2)]],
        device const float * down   [[buffer(3)]],
        device const float * gain   [[buffer(4)]],
        device const float * forget [[buffer(5)]],
        device       float * out    [[buffer(6)]],
        uint tgpig  [[threadgroup_position_in_grid]],
        ushort ti   [[thread_index_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]]) {
    threadgroup float red[1024];
    threadgroup float gate[64];

    const uint64_t row = (uint64_t) tgpig * args.E;
    const int E = args.E;
    const int R = args.rank;

    float ss = 0.0f;
    for (int i = ti; i < E; i += ntg) {
        ss += cur[row + i] * cur[row + i] + msg[row + i] * msg[row + i];
    }
    red[ti] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int stride = ntg / 2; stride > 0; stride >>= 1) {
        if (ti < stride) red[ti] += red[ti + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float scale;
    if (ti == 0) scale = rsqrt(red[0] / (float)(2 * E) + args.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int r = ti; r < R; r += ntg) {
        float acc = 0.0f;
        device const float * dr = down + (uint64_t) r * 2 * E;
        for (int i = 0; i < E; ++i) {
            acc += dr[i] * cur[row + i];
            acc += dr[E + i] * msg[row + i];
        }
        gate[r] = acc * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int e = ti; e < E; e += ntg) {
        float ag = 0.0f, af = 0.0f;
        for (int r = 0; r < R; ++r) {
            ag += gain[(uint64_t) e * R + r] * gate[r];
            af += forget[(uint64_t) e * R + r] * gate[r];
        }
        out[row + e] = (1.0f - tanh(af)) * cur[row + e] + tanh(ag) * msg[row + e];
    }
}

// Split loop control for decode: the old kernel ran one threadgroup per
// token, so each control read ~2.4 MB of gain/forget/down weights on one SM.
// Stage 1 computes the 64 rank gates across 8 groups; stage 2 applies the
// gain/forget rows across the full E with 9 groups.
kernel void kernel_inkling2_control_gate(
        constant ds4_metal_args_inkling2_control & args,
        device const float * cur   [[buffer(1)]],
        device const float * msg   [[buffer(2)]],
        device const float * down  [[buffer(3)]],
        device       float * gates [[buffer(4)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort ti  [[thread_index_in_threadgroup]],
        ushort lane[[thread_index_in_simdgroup]],
        ushort warp[[simdgroup_index_in_threadgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    /* One rank per threadgroup: four warps per half (cur, msg), each reading a
     * quarter of E.  The old form put four ranks in the group with two warps
     * each, so a decoded token's whole rank reduction ran on 16 threadgroups
     * and stalled on load latency. */
    threadgroup float dots[8];
    threadgroup float norm2[8];
    const int E = args.E;
    const int r = (int) tgpig;
    const int part = (int) warp & 3;
    const int khalf = (int) warp >> 2;
    const int lo = part * (E / 4);
    const int hi = part == 3 ? E : (part + 1) * (E / 4);
    if (r >= args.rank) return;
    device const float *dr = down + (uint64_t) r * 2 * E + (uint64_t) khalf * E;
    device const float *src = khalf ? msg : cur;
    float acc = 0.0f, ss = 0.0f;
    for (int i = lo + (int) lane; i < hi; i += 32) {
        acc += dr[i] * src[i];
        ss += src[i] * src[i];
    }
    acc = simd_sum(acc);
    ss = simd_sum(ss);
    if (lane == 0) { dots[warp] = acc; norm2[warp] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti == 0) {
        const float scale = rsqrt((norm2[0] + norm2[1] + norm2[2] + norm2[3] +
                                   norm2[4] + norm2[5] + norm2[6] + norm2[7]) /
                                  (float)(2 * E) + args.eps);
        gates[r] = (dots[0] + dots[1] + dots[2] + dots[3] +
                    dots[4] + dots[5] + dots[6] + dots[7]) * scale;
    }
}

kernel void kernel_inkling2_control_apply(
        constant ds4_metal_args_inkling2_control & args,
        device const float * cur    [[buffer(1)]],
        device const float * msg    [[buffer(2)]],
        device const float * gain   [[buffer(3)]],
        device const float * forget [[buffer(4)]],
        device const float * gates  [[buffer(5)]],
        device       float * out    [[buffer(6)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort warp [[simdgroup_index_in_threadgroup]]) {
    /* One warp per output element: the rank dimension is spread across the
     * lanes so the gain/forget rows are read as contiguous 128-byte lines
     * (the old one-thread-per-row form fetched 32 sectors per load). */
    const int e = (int) tgpig * 8 + (int) warp;
    if (e >= args.E) return;
    const int R = args.rank;
    const uint64_t row = (uint64_t) e * R;
    float ag = 0.0f, af = 0.0f;
    for (int r = (int) lane; r < R; r += 32) {
        const float g = gates[r];
        ag += gain[row + r] * g;
        af += forget[row + r] * g;
    }
    ag = simd_sum(ag);
    af = simd_sum(af);
    if (lane == 0) {
        out[e] = (1.0f - tanh(af)) * cur[e] + tanh(ag) * msg[e];
    }
}

// Batched gate/apply for verification rows: the rank weights are read once and
// reused for every token of the batch, instead of once per row.
kernel void kernel_inkling2_control_gate_batch(
        constant ds4_metal_args_inkling2_control & args,
        device const float * cur   [[buffer(1)]],
        device const float * msg   [[buffer(2)]],
        device const float * down  [[buffer(3)]],
        device       float * gates [[buffer(4)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort ti  [[thread_index_in_threadgroup]],
        ushort lane[[thread_index_in_simdgroup]],
        ushort warp[[simdgroup_index_in_threadgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float dots[8 * 8];
    threadgroup float norm2[8 * 8];
    const int E = args.E;
    const int R = args.rank;
    const int T = args.T;
    const int r = (int) tgpig;
    const int part = (int) warp & 3;
    const int khalf = (int) warp >> 2;
    const int lo = part * (E / 4);
    const int hi = part == 3 ? E : (part + 1) * (E / 4);
    if (r >= R) return;
    device const float *dr = down + (uint64_t) r * 2 * E + (uint64_t) khalf * E;
    float acc[8], ss[8];
    for (int t = 0; t < T; ++t) { acc[t] = 0.0f; ss[t] = 0.0f; }
    for (int i = lo + (int) lane; i < hi; i += 32) {
        const float dv = dr[i];
        for (int t = 0; t < T; ++t) {
            device const float *src = (khalf ? msg : cur) + (uint64_t) t * E;
            acc[t] += dv * src[i];
            ss[t] += src[i] * src[i];
        }
    }
    for (int t = 0; t < T; ++t) {
        acc[t] = simd_sum(acc[t]);
        ss[t] = simd_sum(ss[t]);
        if (lane == 0) { dots[warp * T + t] = acc[t]; norm2[warp * T + t] = ss[t]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti == 0) {
        for (int t = 0; t < T; ++t) {
            float n2 = 0.0f;
            for (int k = 0; k < 8; ++k) n2 += norm2[k * T + t];
            const float scale = rsqrt(n2 / (float)(2 * E) + args.eps);
            float s = 0.0f;
            for (int k = 0; k < 8; ++k) s += dots[k * T + t];
            gates[t * R + r] = s * scale;
        }
    }
}

kernel void kernel_inkling2_control_apply_batch(
        constant ds4_metal_args_inkling2_control & args,
        device const float * cur    [[buffer(1)]],
        device const float * msg    [[buffer(2)]],
        device const float * gain   [[buffer(3)]],
        device const float * forget [[buffer(4)]],
        device const float * gates  [[buffer(5)]],
        device       float * out    [[buffer(6)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort warp [[simdgroup_index_in_threadgroup]]) {
    const int e = (int) tgpig * 8 + (int) warp;
    if (e >= args.E) return;
    const int R = args.rank;
    const int T = args.T;
    const uint64_t row = (uint64_t) e * R;
    float ag[8], af[8];
    for (int t = 0; t < T; ++t) { ag[t] = 0.0f; af[t] = 0.0f; }
    for (int r = (int) lane; r < R; r += 32) {
        const float gv = gain[row + r], fv = forget[row + r];
        for (int t = 0; t < T; ++t) {
            const float g = gates[t * R + r];
            ag[t] += gv * g;
            af[t] += fv * g;
        }
    }
    for (int t = 0; t < T; ++t) { ag[t] = simd_sum(ag[t]); af[t] = simd_sum(af[t]); }
    if (lane == 0) {
        for (int t = 0; t < T; ++t) {
            const uint64_t off = (uint64_t) t * args.E;
            out[off + e] = (1.0f - tanh(af[t])) * cur[off + e] +
                           tanh(ag[t]) * msg[off + e];
        }
    }
}

// ---------------------------------------------------------------------------
// IQ4_NL routed-expert MoE.
//
// Router: sigmoid(logit) + exp_probs_b, top-k by that score, weights are the
// raw sigmoid probabilities renormalized over the selected set and scaled by
// route_scale.  Experts: gate_up rows are [2*ff] (gate then up), SiTU on the
// gate half, linear (beta-scaled tanh) on the up half, then the down matvec.
// Blocks are 18 bytes / 32 values: f16 scale followed by 16 packed nibbles.

static inline float inkling2_iq4_dot_device(device const char *row,
                                            device const float *x,
                                            uint32_t n) {
    float acc = 0.0f;
    for (uint32_t b = 0; b < n / 32u; b++) {
        device const uchar *p = (device const uchar *) (row + (uint64_t) b * 18u);
        const float d = (float) as_type<half>(*(device const ushort *) p);
        device const uchar *qs = p + 2u;
        const uint32_t xb = b * 32u;
        for (uint32_t j = 0; j < 16u; j++) {
            acc += d * (float) ds4_metal_kvalues_iq4nl[qs[j] & 0x0fu] * x[xb + j];
            acc += d * (float) ds4_metal_kvalues_iq4nl[qs[j] >> 4] * x[xb + 16u + j];
        }
    }
    return acc;
}

static inline float inkling2_iq4_dot_tg(device const char *row,
                                        threadgroup const float *x,
                                        uint32_t n) {
    float acc = 0.0f;
    for (uint32_t b = 0; b < n / 32u; b++) {
        device const uchar *p = (device const uchar *) (row + (uint64_t) b * 18u);
        const float d = (float) as_type<half>(*(device const ushort *) p);
        device const uchar *qs = p + 2u;
        const uint32_t xb = b * 32u;
        for (uint32_t j = 0; j < 16u; j++) {
            acc += d * (float) ds4_metal_kvalues_iq4nl[qs[j] & 0x0fu] * x[xb + j];
            acc += d * (float) ds4_metal_kvalues_iq4nl[qs[j] >> 4] * x[xb + 16u + j];
        }
    }
    return acc;
}

struct ds4_metal_args_inkling2_router {
    int32_t T;
    int32_t E;
    int32_t n_expert;
    int32_t n_used;
    int32_t quantize;
    float   route_scale;
};

kernel void kernel_inkling2_router(
        constant ds4_metal_args_inkling2_router & args,
        device const float * x      [[buffer(1)]],
        device const float * router [[buffer(2)]],
        device const float * bias   [[buffer(3)]],
        device       int   * ids    [[buffer(4)]],
        device       float * weights[[buffer(5)]],
        device       char  * xq     [[buffer(6)]],
        device       float * xs     [[buffer(7)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort ti  [[thread_index_in_threadgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float probs[256];
    threadgroup float scores[256];

    const int t = (int) tgpig;
    device const float *xr = x + (uint64_t) t * args.E;
    if (ti < args.n_expert) {
        device const float *wr = router + (uint64_t) ti * args.E;
        float acc = 0.0f;
        for (int i = 0; i < args.E; i++) acc += wr[i] * xr[i];
        const float p = 1.0f / (1.0f + exp(-acc));
        probs[ti] = p;
        scores[ti] = p + bias[ti];
    }
    if (args.quantize) {
        const int blocks = args.E / 32;
        for (int b = ti; b < blocks; b += ntg) {
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                amax = max(amax, fabs(xr[b * 32 + j]));
            }
            const float d = amax / 127.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            device signed char *q = (device signed char *)
                (xq + (uint64_t) t * args.E + (uint64_t) b * 32);
            for (int j = 0; j < 32; j++) {
                q[j] = (signed char) rint(clamp(xr[b * 32 + j] * id,
                                                -128.0f, 127.0f));
            }
            xs[(uint64_t) t * blocks + b] = d;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ti == 0) {
        int sel[16];
        for (int k = 0; k < args.n_used; k++) {
            int best = -1;
            float bestv = -1e30f;
            for (int e = 0; e < args.n_expert; e++) {
                bool used = false;
                for (int j = 0; j < k; j++) {
                    if (sel[j] == e) { used = true; break; }
                }
                if (!used && scores[e] > bestv) { bestv = scores[e]; best = e; }
            }
            sel[k] = best;
        }
        float sum = 1e-20f;
        for (int k = 0; k < args.n_used; k++) sum += probs[sel[k]];
        for (int k = 0; k < args.n_used; k++) {
            ids[(uint64_t) t * args.n_used + k] = sel[k];
            weights[(uint64_t) t * args.n_used + k] =
                probs[sel[k]] / sum * args.route_scale;
        }
    }
}

// Split router for IQ4 decode: 8 groups compute 16 expert scores each, so the
// 1.18 MB router matrix is read across SMs instead of one threadgroup.
struct ds4_metal_args_inkling2_router_split {
    int32_t n_expert;
    int32_t n_used;
    int32_t T;
    float   route_scale;
};

kernel void kernel_inkling2_router_scores(
        constant ds4_metal_args_inkling2_router_split & args,
        device const float * x      [[buffer(1)]],
        device const float * router [[buffer(2)]],
        device const float * bias   [[buffer(3)]],
        device       float * scores [[buffer(4)]],
        device       float * probs  [[buffer(5)]],
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort ti  [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort warp [[simdgroup_index_in_threadgroup]]) {
    /* Eight warps per expert: four quarters of the K half, one warp per half,
     * so the 2304-wide dot is nine loads per lane and the 1.18 MB router
     * matrix is spread over far more warps than the old two-per-expert form. */
    threadgroup float part[32];
    const int tok = (int) tgpig.y;
    if (tok >= args.T) return;
    const int n = 2304, hs = n / 2, chunk = hs / 4;
    const int khalf = (int) warp & 1;
    const int wrel = (int) warp >> 1;
    const int e = (int) tgpig.x * 4 + (wrel >> 2);
    const int qpart = wrel & 3;
    float acc = 0.0f;
    if (e < args.n_expert) {
        const int lo = qpart * chunk;
        device const float *wr = router + (uint64_t) e * (uint64_t) n +
                                 (uint64_t) khalf * (uint64_t) hs;
        device const float *xr = x + (uint64_t) tok * (uint64_t) n +
                                 (uint64_t) khalf * (uint64_t) hs;
        for (int i = lo + (int) lane; i < lo + chunk; i += 32) acc += wr[i] * xr[i];
    }
    const float total = simd_sum(acc);
    if (lane == 0u) part[warp] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti == 0) {
        device float *scores_t = scores + (uint64_t) tok * (uint64_t) args.n_expert;
        device float *probs_t  = probs  + (uint64_t) tok * (uint64_t) args.n_expert;
        for (int k = 0; k < 4; ++k) {
            const int ee = (int) tgpig.x * 4 + k;
            if (ee >= args.n_expert) continue;
            float t = 0.0f;
            for (int w = 0; w < 8; ++w) t += part[8 * k + w];
            const float p = 1.0f / (1.0f + exp(-t));
            probs_t[ee] = p;
            scores_t[ee] = p + bias[ee];
        }
    }
}

inline void inkling2_router_topk_body(
        const constant ds4_metal_args_inkling2_router_split & args,
        device const float * scores,
        device const float * probs,
        device       int   * ids,
        device       float * weights,
        ushort lane);

// Q8_0 activation copy for the Q8 expert layers (same blocks/scales as the
// old fused router quantizer).  Warp 0 also runs the router top-k, so one
// dispatch covers quantize + top-k.
kernel void kernel_inkling2_quantize_x_q8(
        constant ds4_metal_args_inkling2_router_split & args,
        device const float * x      [[buffer(1)]],
        device       char  * xq     [[buffer(2)]],
        device       float * xs     [[buffer(3)]],
        device const float * scores [[buffer(4)]],
        device const float * probs  [[buffer(5)]],
        device       int   * ids    [[buffer(6)]],
        device       float * weights[[buffer(7)]],
        uint gid [[thread_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort warp [[simdgroup_index_in_threadgroup]]) {
    if (warp == 0) {
        inkling2_router_topk_body(args, scores, probs, ids, weights, lane);
        return;
    }
    const int b = (int) gid - 32;
    const int E = 2304;
    if (b < 0 || b * 32 >= E) return;
    float amax = 0.0f;
    for (int j = 0; j < 32; j++) amax = max(amax, fabs(x[b * 32 + j]));
    const float d = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    for (int j = 0; j < 32; j++) {
        xq[b * 32 + j] = (char) rint(clamp(x[b * 32 + j] * id, -128.0f, 127.0f));
    }
    xs[b] = d;
}

inline void inkling2_router_topk_body(
        const constant ds4_metal_args_inkling2_router_split & args,
        device const float * scores,
        device const float * probs,
        device       int   * ids,
        device       float * weights,
        ushort lane) {
    uint4 used = uint4(0);
    int sel[16];
    const int per_lane = (args.n_expert + 31) / 32;
    for (int k = 0; k < args.n_used; k++) {
        float bv = -INFINITY;
        int bi = -1;
        for (int j = 0; j < per_lane; j++) {
            const int e = (int) lane * per_lane + j;
            if (e >= args.n_expert) break;
            const uint bit = 1u << (e & 31);
            const uint word = (uint) (e >> 5);
            const bool is_used = (word == 0 && (used.x & bit)) ||
                                 (word == 1 && (used.y & bit)) ||
                                 (word == 2 && (used.z & bit)) ||
                                 (word == 3 && (used.w & bit));
            if (!is_used && scores[e] > bv) { bv = scores[e]; bi = e; }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sel[k] = bi;
        if (bi < 0) break;
        const uint bit = 1u << (bi & 31);
        const uint word = (uint) (bi >> 5);
        if (word == 0) used.x |= bit;
        else if (word == 1) used.y |= bit;
        else if (word == 2) used.z |= bit;
        else used.w |= bit;
    }
    if (lane == 0) {
        float sum = 1e-20f;
        for (int k = 0; k < args.n_used; k++) sum += probs[sel[k]];
        for (int k = 0; k < args.n_used; k++) {
            ids[k] = sel[k];
            weights[k] = probs[sel[k]] / sum * args.route_scale;
        }
    }
}

kernel void kernel_inkling2_router_topk(
        constant ds4_metal_args_inkling2_router_split & args,
        device const float * scores [[buffer(1)]],
        device const float * probs  [[buffer(2)]],
        device       int   * ids    [[buffer(3)]],
        device       float * weights[[buffer(4)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint64_t off = (uint64_t) tgpig * (uint64_t) args.n_expert;
    inkling2_router_topk_body(args, scores + off, probs + off,
                              ids + (uint64_t) tgpig * (uint64_t) args.n_used,
                              weights + (uint64_t) tgpig * (uint64_t) args.n_used,
                              lane);
}

struct ds4_metal_args_inkling2_moe_expert {
    int32_t n_used;
    int32_t E;
    int32_t ff;
    int32_t q8_0;
    float   situ_beta;
    float   situ_linear_beta;
};

// Q8_0: 34-byte blocks, f16 scale then 32 signed bytes.
static inline float inkling2_q8_dot_device(device const char *row,
                                           device const float *x,
                                           uint32_t n) {
    float acc = 0.0f;
    for (uint32_t b = 0; b < n / 32u; b++) {
        device const char *p = row + (uint64_t) b * 34u;
        const float d = (float) as_type<half>(*(device const ushort *) p);
        device const signed char *q = (device const signed char *) (p + 2u);
        const uint32_t xb = b * 32u;
        for (uint32_t j = 0; j < 32u; j++) {
            acc += d * (float) q[j] * x[xb + j];
        }
    }
    return acc;
}

static inline float inkling2_q8_dot_tg(device const char *row,
                                       threadgroup const float *x,
                                       uint32_t n) {
    float acc = 0.0f;
    for (uint32_t b = 0; b < n / 32u; b++) {
        device const char *p = row + (uint64_t) b * 34u;
        const float d = (float) as_type<half>(*(device const ushort *) p);
        device const signed char *q = (device const signed char *) (p + 2u);
        const uint32_t xb = b * 32u;
        for (uint32_t j = 0; j < 32u; j++) {
            acc += d * (float) q[j] * x[xb + j];
        }
    }
    return acc;
}

// Q8_0 weights against Q8_0-quantized activations, matching the CPU
// prequantized path: dw * dx * sum(qw * qx) per 32-value block.
static inline float inkling2_q8_dot_q8_device(device const char *row,
                                              device const signed char *xq,
                                              device const float *xs,
                                              uint32_t n) {
    float acc = 0.0f;
    for (uint32_t b = 0; b < n / 32u; b++) {
        device const char *p = row + (uint64_t) b * 34u;
        const float dw = (float) as_type<half>(*(device const ushort *) p);
        device const signed char *q = (device const signed char *) (p + 2u);
        device const signed char *x = xq + (uint64_t) b * 32u;
        int isum = 0;
        for (uint32_t j = 0; j < 32u; j++) {
            isum += (int) q[j] * (int) x[j];
        }
        acc += dw * xs[b] * (float) isum;
    }
    return acc;
}

static inline float inkling2_q8_dot_q8_tg(device const char *row,
                                          threadgroup const signed char *xq,
                                          threadgroup const float *xs,
                                          uint32_t n) {
    float acc = 0.0f;
    for (uint32_t b = 0; b < n / 32u; b++) {
        device const char *p = row + (uint64_t) b * 34u;
        const float dw = (float) as_type<half>(*(device const ushort *) p);
        device const signed char *q = (device const signed char *) (p + 2u);
        threadgroup const signed char *x = xq + (uint64_t) b * 32u;
        int isum = 0;
        for (uint32_t j = 0; j < 32u; j++) {
            isum += (int) q[j] * (int) x[j];
        }
        acc += dw * xs[b] * (float) isum;
    }
    return acc;
}

kernel void kernel_inkling2_moe_expert(
        constant ds4_metal_args_inkling2_moe_expert & args,
        device const float * x        [[buffer(1)]],
        device const int   * ids      [[buffer(2)]],
        device const float * weights  [[buffer(3)]],
        device const char  * gate_up  [[buffer(4)]],
        device const char  * down     [[buffer(5)]],
        device       float * part     [[buffer(6)]],
        device const char  * xq       [[buffer(7)]],
        device const float * xs       [[buffer(8)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort ti  [[thread_index_in_threadgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float gu[2304];
    threadgroup signed char guq[1152];
    threadgroup float gus[36];

    const int t = (int) (tgpig / (uint) args.n_used);
    const int k = (int) (tgpig % (uint) args.n_used);
    const int e = ids[(uint64_t) t * args.n_used + k];
    const float w = weights[(uint64_t) t * args.n_used + k];
    const uint32_t E = (uint32_t) args.E;
    const uint32_t ff = (uint32_t) args.ff;
    const uint32_t up_rows = 2u * ff;

    const uint64_t block_bytes = args.q8_0 ? 34u : 18u;
    const uint64_t up_row_bytes = (uint64_t) (E / 32u) * block_bytes;
    const uint64_t dn_row_bytes = (uint64_t) (ff / 32u) * block_bytes;
    device const char *up = gate_up + (uint64_t) e * up_rows * up_row_bytes;
    device const char *dn = down + (uint64_t) e * E * dn_row_bytes;
    device const float *xr = x + (uint64_t) t * E;

    const uint32_t blocks = E / 32u;
    device const signed char *xrow_q = (device const signed char *)
        (xq + (uint64_t) t * E);
    device const float *xrow_s = xs + (uint64_t) t * blocks;
    for (uint32_t o = ti; o < up_rows; o += ntg) {
        gu[o] = args.q8_0
                    ? inkling2_q8_dot_q8_device(up + (uint64_t) o * up_row_bytes,
                                                xrow_q, xrow_s, E)
                    : inkling2_iq4_dot_device(up + (uint64_t) o * up_row_bytes, xr, E);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = ti; i < ff; i += ntg) {
        const float g = gu[i];
        const float u = gu[ff + i];
        const float ga = args.situ_beta * tanh(g / args.situ_beta) *
                         (1.0f / (1.0f + exp(-g)));
        const float ua = args.situ_linear_beta > 0.0f
                             ? args.situ_linear_beta * tanh(u / args.situ_linear_beta)
                             : u;
        gu[i] = ga * ua;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (args.q8_0) {
        const uint32_t fblocks = ff / 32u;
        for (uint32_t b = ti; b < fblocks; b += ntg) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32u; j++) {
                amax = max(amax, fabs(gu[b * 32u + j]));
            }
            const float d = amax / 127.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            for (uint32_t j = 0; j < 32u; j++) {
                guq[b * 32u + j] = (signed char) rint(clamp(
                    gu[b * 32u + j] * id, -128.0f, 127.0f));
            }
            gus[b] = d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *dst = part + (uint64_t) t * args.n_used * E + (uint64_t) k * E;
    for (uint32_t o = ti; o < E; o += ntg) {
        dst[o] = w * (args.q8_0
                          ? inkling2_q8_dot_q8_tg(dn + (uint64_t) o * dn_row_bytes,
                                                  guq, gus, ff)
                          : inkling2_iq4_dot_tg(dn + (uint64_t) o * dn_row_bytes, gu, ff));
    }
}

// Port of llama.cpp's kernel_mul_mv_iq4_nl_f32 for the grouped MoE decode:
// four simdgroups per threadgroup, two output rows per simdgroup, K split
// across the warp, IQ4 table in threadgroup memory, float4 activation loads.
// One tgpig.z selects a (token, expert) pair from `ids`.
struct ds4_metal_args_inkling2_gemv_iq4 {
    int32_t out_rows;
    int32_t in_dim;
    uint64_t row_bytes;
    uint64_t expert_stride;
    int32_t n_used;
    int32_t per_pair;
    int32_t debug;
    int32_t nsg;
};

template <int NR0>
static inline void inkling2_gemv_iq4_body(
        constant ds4_metal_args_inkling2_gemv_iq4 & args,
        device const char  * src0,
        device const float * x,
        device const int   * ids,
        device       float * dst,
        threadgroup  float * tab,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const int pair = (int) tgpig.z;
    const int e = ids[pair];
    const int t = pair / args.n_used;
    device const char *w = src0 + (uint64_t) e * args.expert_stride;
    device const float *y = args.per_pair
                                ? x + (uint64_t) pair * args.in_dim
                                : x + (uint64_t) t * args.in_dim;
    const int first_row = ((int) tgpig.x * args.nsg + (int) sgitg) * NR0;
    const int nb = args.in_dim / 32;

    const short ix = tiisg / 2;
    const short it = tiisg % 2;
    device const float *yb = y + ix * 32 + it * 8;

    float4 yl[4];
    float sumf[NR0];
    for (int i = 0; i < NR0; i++) sumf[i] = 0.0f;
    uint32_t aux32[2];
    thread const uint8_t *q8 = (thread const uint8_t *) aux32;
    float4 qf1, qf2;

    for (int ib = ix; ib < nb; ib += 16) {
        device const float4 *y4 = (device const float4 *) yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];
        for (short row = 0; row < NR0; row++) {
            const int orow = first_row + row;
            device const char *xrow = w + (uint64_t) orow * args.row_bytes +
                                      (uint64_t) ib * 18u;
            device const uint16_t *q4 =
                (device const uint16_t *) (xrow + 2u + 8u * it);
            const float d = (float) as_type<half>(*(device const ushort *) xrow);
            float4 acc1 = {0.f}, acc2 = {0.f};
            aux32[0] = (uint32_t) q4[0] | ((uint32_t) q4[1] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {tab[q8[0]], tab[q8[1]], tab[q8[2]], tab[q8[3]]};
            qf2 = {tab[q8[4]], tab[q8[5]], tab[q8[6]], tab[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;
            aux32[0] = (uint32_t) q4[2] | ((uint32_t) q4[3] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {tab[q8[0]], tab[q8[1]], tab[q8[2]], tab[q8[3]]};
            qf2 = {tab[q8[4]], tab[q8[5]], tab[q8[6]], tab[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;
            acc1 += acc2;
            sumf[row] += d * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }
        yb += 16 * 32;
    }

    device float *dst_pair = dst + (uint64_t) pair * args.out_rows;
    for (short row = 0; row < NR0; row++) {
        const int orow = first_row + row;
        if (orow >= args.out_rows) continue;
        const float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0u) dst_pair[orow] = sum_all;
    }
}

kernel void kernel_inkling2_moe_gemv_iq4(
        constant ds4_metal_args_inkling2_gemv_iq4 & args,
        device const char  * src0 [[buffer(1)]],
        device const float * x    [[buffer(2)]],
        device const int   * ids  [[buffer(3)]],
        device       float * dst  [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tab[16];
    if (tiisg < 16u) tab[tiisg] = (float) ds4_metal_kvalues_iq4nl[tiisg];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    inkling2_gemv_iq4_body<2>(args, src0, x, ids, dst, tab, tgpig, tiisg, sgitg);
}

kernel void kernel_inkling2_moe_gemv_iq4_nr4(
        constant ds4_metal_args_inkling2_gemv_iq4 & args,
        device const char  * src0 [[buffer(1)]],
        device const float * x    [[buffer(2)]],
        device const int   * ids  [[buffer(3)]],
        device       float * dst  [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tab[16];
    if (tiisg < 16u) tab[tiisg] = (float) ds4_metal_kvalues_iq4nl[tiisg];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    inkling2_gemv_iq4_body<4>(args, src0, x, ids, dst, tab, tgpig, tiisg, sgitg);
}

// Q8_0 grouped expert GEMV: same row tiling as the IQ4 kernel, but the
// weights and activations are Q8_0 blocks (34 bytes / 32 values).  One lane
// owns a whole block, so the inner loop is exact int8 MACs and the block
// scales are applied once per block.
template <int NR0>
static inline void inkling2_gemv_q8_body(
        constant ds4_metal_args_inkling2_gemv_iq4 & args,
        device const char  * src0,
        device const char  * xq,
        device const float * xs,
        device const int   * ids,
        device       float * dst,
        uint3  tgpig,
        ushort lane,
        ushort warp) {
    const int pair = (int) tgpig.z;
    const int e = ids[pair];
    const int t = pair / args.n_used;
    device const char *w = src0 + (uint64_t) e * args.expert_stride;
    const uint32_t xrow = args.per_pair ? (uint32_t) pair : (uint32_t) t;
    device const char *xq_row = xq + (uint64_t) xrow * args.in_dim;
    device const float *xs_row = xs + (uint64_t) xrow * (args.in_dim / 32);
    const int first_row = ((int) tgpig.x * args.nsg + (int) warp) * NR0;
    const int nb = args.in_dim / 32;
    float sumf[NR0];
    for (int row = 0; row < NR0; row++) sumf[row] = 0.0f;
    for (int b = (int) lane; b < nb; b += 32) {
        const float dx = xs_row[b];
        device const char *xb = xq_row + (uint64_t) b * 32u;
        for (int row = 0; row < NR0; row++) {
            const int orow = first_row + row;
            device const char *wb = w + (uint64_t) orow * args.row_bytes +
                                    (uint64_t) b * 34u;
            const float d = (float) as_type<half>(*(device const ushort *) wb);
            device const char *qs = wb + 2u;
            int acc = 0;
            for (int j = 0; j < 32; j++) {
                acc += (int) qs[j] * (int) xb[j];
            }
            sumf[row] += d * dx * (float) acc;
        }
    }
    device float *dst_pair = dst + (uint64_t) pair * args.out_rows;
    for (int row = 0; row < NR0; row++) {
        const int orow = first_row + row;
        if (orow >= args.out_rows) continue;
        const float sum_all = simd_sum(sumf[row]);
        if (lane == 0u) dst_pair[orow] = sum_all;
    }
}

kernel void kernel_inkling2_moe_gemv_q8(
        constant ds4_metal_args_inkling2_gemv_iq4 & args,
        device const char  * src0 [[buffer(1)]],
        device const char  * xq   [[buffer(2)]],
        device const float * xs   [[buffer(3)]],
        device const int   * ids  [[buffer(4)]],
        device       float * dst  [[buffer(5)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort warp [[simdgroup_index_in_threadgroup]]) {
    inkling2_gemv_q8_body<2>(args, src0, xq, xs, ids, dst, tgpig, lane, warp);
}

struct ds4_metal_args_inkling2_moe_situ {
    int32_t n_pairs;
    int32_t ff;
    float   situ_beta;
    float   situ_linear_beta;
    int32_t q8;
};

kernel void kernel_inkling2_moe_situ(
        constant ds4_metal_args_inkling2_moe_situ & args,
        device const float * gate_up [[buffer(1)]],
        device       float * mid     [[buffer(2)]],
        device       char  * midq    [[buffer(3)]],
        device       float * mids    [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const int i = (int) gid.x;
    const int pair = (int) gid.y;
    if (i >= args.ff || pair >= args.n_pairs) return;
    const uint64_t base = (uint64_t) pair * 2u * args.ff;
    const float g = gate_up[base + i];
    const float u = gate_up[base + args.ff + i];
    const float ga = args.situ_beta * tanh(g / args.situ_beta) *
                     (1.0f / (1.0f + exp(-g)));
    const float ua = args.situ_linear_beta > 0.0f
                         ? args.situ_linear_beta * tanh(u / args.situ_linear_beta)
                         : u;
    const float v = ga * ua;
    mid[(uint64_t) pair * args.ff + i] = v;
    if (args.q8) {
        /* One warp covers one 32-value block (ff is a multiple of 128). */
        const float cmax = simd_max(fabs(v));
        const float d = cmax / 127.0f;
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        const int q = (int) rint(clamp(v * inv, -128.0f, 127.0f));
        device signed char *qb = (device signed char *) midq +
                                 (uint64_t) pair * args.ff + i;
        *qb = (signed char) q;
        if (lane == 0u) {
            mids[(uint64_t) pair * (args.ff / 32u) + (uint32_t) (i / 32)] = d;
        }
    }
}

// Combine scaled by the router weight; used when the grouped GEMV no longer
// folds the weight into the down result.
kernel void kernel_inkling2_moe_combine_scaled(
        device const float * part    [[buffer(0)]],
        device       float * out     [[buffer(1)]],
        device const float * weights [[buffer(2)]],
        constant int32_t   & n_used  [[buffer(3)]],
        constant int32_t   & E       [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int e = (int) gid.x;
    const int t = (int) gid.y;
    if (e >= E) return;
    float acc = 0.0f;
    for (int k = 0; k < n_used; k++) {
        acc += weights[t * n_used + k] *
               part[((uint64_t) t * n_used + k) * E + e];
    }
    out[(uint64_t) t * E + e] = acc;
}

// Split decode MoE: gate/up and down are separate kernels, and each expert is
// divided into `split` threadgroups.  Every output row still uses the same
// serial dot as the fused kernel, so the arithmetic is bit-identical; the
// extra groups only raise occupancy for the 8-expert decode shape.
struct ds4_metal_args_inkling2_moe_split {
    int32_t n_used;
    int32_t E;
    int32_t ff;
    int32_t q8_0;
    int32_t split;
    float   situ_beta;
    float   situ_linear_beta;
};

kernel void kernel_inkling2_moe_up(
        constant ds4_metal_args_inkling2_moe_split & args,
        device const float * x        [[buffer(1)]],
        device const int   * ids      [[buffer(2)]],
        device const float * weights  [[buffer(3)]],
        device const char  * gate_up  [[buffer(4)]],
        device       float * mid      [[buffer(5)]],
        device       char  * midq     [[buffer(6)]],
        device       float * mids     [[buffer(7)]],
        device const char  * xq       [[buffer(8)]],
        device const float * xs       [[buffer(9)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort ti  [[thread_index_in_threadgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    const uint32_t split = (uint32_t) args.split;
    const int t = (int) (tgpig / (uint32_t) (args.n_used * (int32_t) split));
    const uint32_t rem = tgpig - (uint32_t) t * (uint32_t) args.n_used * split;
    const int k = (int) (rem / split);
    const uint32_t s = rem - (uint32_t) k * split;
    const int e = ids[(uint64_t) t * args.n_used + k];
    const uint32_t E = (uint32_t) args.E;
    const uint32_t ff = (uint32_t) args.ff;
    const uint32_t fblocks = ff / 32u;
    const uint32_t b0 = fblocks * s / split;
    const uint32_t b1 = fblocks * (s + 1u) / split;
    const uint64_t block_bytes = args.q8_0 ? 34u : 18u;
    const uint64_t up_row_bytes = (uint64_t) (E / 32u) * block_bytes;
    device const char *up = gate_up + (uint64_t) e * 2u * ff * up_row_bytes;
    device const float *xr = x + (uint64_t) t * E;
    const uint32_t blocks = E / 32u;
    device const signed char *xrow_q = (device const signed char *)
        (xq + (uint64_t) t * E);
    device const float *xrow_s = xs + (uint64_t) t * blocks;
    const uint64_t base = (uint64_t) (t * args.n_used + k) * ff;
    device float *m = mid + base;
    for (uint32_t i = b0 * 32u + ti; i < b1 * 32u; i += ntg) {
        float g;
        float u;
        if (args.q8_0) {
            g = inkling2_q8_dot_q8_device(up + (uint64_t) i * up_row_bytes,
                                          xrow_q, xrow_s, E);
            u = inkling2_q8_dot_q8_device(
                    up + (uint64_t) (ff + i) * up_row_bytes,
                    xrow_q, xrow_s, E);
        } else {
            g = inkling2_iq4_dot_device(up + (uint64_t) i * up_row_bytes, xr, E);
            u = inkling2_iq4_dot_device(up + (uint64_t) (ff + i) * up_row_bytes,
                                        xr, E);
        }
        const float ga = args.situ_beta * tanh(g / args.situ_beta) *
                         (1.0f / (1.0f + exp(-g)));
        const float ua = args.situ_linear_beta > 0.0f
                             ? args.situ_linear_beta * tanh(u / args.situ_linear_beta)
                             : u;
        m[i] = ga * ua;
    }
    if (args.q8_0) {
        threadgroup_barrier(mem_flags::mem_device);
        device signed char *mq = (device signed char *) midq + base;
        device float *ms = mids + (uint64_t) (t * args.n_used + k) * fblocks;
        for (uint32_t b = b0 + ti; b < b1; b += ntg) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32u; j++) {
                amax = max(amax, fabs(m[b * 32u + j]));
            }
            const float d = amax / 127.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            for (uint32_t j = 0; j < 32u; j++) {
                mq[b * 32u + j] = (signed char) rint(clamp(
                    m[b * 32u + j] * id, -128.0f, 127.0f));
            }
            ms[b] = d;
        }
    }
}

kernel void kernel_inkling2_moe_down(
        constant ds4_metal_args_inkling2_moe_split & args,
        device const char  * down     [[buffer(1)]],
        device const float * mid      [[buffer(2)]],
        device const char  * midq     [[buffer(3)]],
        device const float * mids     [[buffer(4)]],
        device const int   * ids      [[buffer(5)]],
        device const float * weights  [[buffer(6)]],
        device       float * part     [[buffer(7)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort ti  [[thread_index_in_threadgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    const uint32_t split = (uint32_t) args.split;
    const int t = (int) (tgpig / (uint32_t) (args.n_used * (int32_t) split));
    const uint32_t rem = tgpig - (uint32_t) t * (uint32_t) args.n_used * split;
    const int k = (int) (rem / split);
    const uint32_t s = rem - (uint32_t) k * split;
    const int e = ids[(uint64_t) t * args.n_used + k];
    const float w = weights[(uint64_t) t * args.n_used + k];
    const uint32_t E = (uint32_t) args.E;
    const uint32_t ff = (uint32_t) args.ff;
    const uint32_t fblocks = ff / 32u;
    const uint64_t block_bytes = args.q8_0 ? 34u : 18u;
    const uint64_t dn_row_bytes = (uint64_t) (ff / 32u) * block_bytes;
    device const char *dn = down + (uint64_t) e * E * dn_row_bytes;
    const uint64_t base = (uint64_t) (t * args.n_used + k) * ff;
    device const float *m = mid + base;
    device const signed char *mq = (device const signed char *) midq + base;
    device const float *ms = mids + (uint64_t) (t * args.n_used + k) * fblocks;
    const uint32_t o0 = E * s / split;
    const uint32_t o1 = E * (s + 1u) / split;
    device float *dst = part + (uint64_t) t * args.n_used * E + (uint64_t) k * E;
    for (uint32_t o = o0 + ti; o < o1; o += ntg) {
        float acc;
        if (args.q8_0) {
            acc = inkling2_q8_dot_q8_device(dn + (uint64_t) o * dn_row_bytes,
                                            mq, ms, ff);
        } else {
            acc = inkling2_iq4_dot_device(dn + (uint64_t) o * dn_row_bytes, m, ff);
        }
        dst[o] = w * acc;
    }
}

kernel void kernel_inkling2_moe_combine(
        device const float * part [[buffer(0)]],
        device       float * out  [[buffer(1)]],
        constant int32_t   & n_used [[buffer(2)]],
        constant int32_t   & E      [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int e = (int) gid.x;
    const int t = (int) gid.y;
    if (e >= E) return;
    float acc = 0.0f;
    for (int k = 0; k < n_used; k++) {
        acc += part[((uint64_t) t * n_used + k) * E + e];
    }
    out[(uint64_t) t * E + e] = acc;
}

// Sigmoid gate: attn[i] *= sigmoid(gate[i]).
struct ds4_metal_args_inkling2_gate {
    int32_t n;
};

kernel void kernel_inkling2_gate_mul(
        constant ds4_metal_args_inkling2_gate & args,
        device       float * attn [[buffer(1)]],
        device const float * gate [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    if ((int) gid >= args.n) return;
    attn[gid] *= 1.0f / (1.0f + exp(-gate[gid]));
}

// Runtime refusal steering on the attention output:
//   y -= sum_r dirs[r] * (dirs[r] . y)
// One threadgroup per token; rank <= 8.
struct ds4_metal_args_inkling2_steer {
    int32_t T;
    int32_t E;
    int32_t rank;
};

kernel void kernel_inkling2_steer(
        constant ds4_metal_args_inkling2_steer & args,
        device       float * y    [[buffer(1)]],
        device const float * dirs [[buffer(2)]],
        uint tgpig [[threadgroup_position_in_grid]],
        ushort ti  [[thread_index_in_threadgroup]],
        ushort ntg [[threads_per_threadgroup]]) {
    threadgroup float red[256];
    threadgroup float dots[8];
    const int E = args.E;
    device float *row = y + (uint64_t) tgpig * E;

    for (int r = 0; r < args.rank; r++) {
        device const float *v = dirs + (uint64_t) r * E;
        float ss = 0.0f;
        for (int i = ti; i < E; i += ntg) ss += v[i] * row[i];
        red[ti] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int stride = ntg / 2; stride > 0; stride >>= 1) {
            if (ti < stride) red[ti] += red[ti + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (ti == 0) dots[r] = red[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = ti; i < E; i += ntg) {
        float v = row[i];
        for (int r = 0; r < args.rank; r++) {
            v -= dots[r] * dirs[(uint64_t) r * E + i];
        }
        row[i] = v;
    }
}

// Build a linear sliding-window view for chunked prefill:
//   dst[r] = (base + r < pos0) ? ring[(base + r) % cap] : chunk[base + r - pos0]
// so the attention kernel can read absolute positions without wrapping.
struct ds4_metal_args_inkling2_gather {
    int32_t rows;
    int32_t width;
    int32_t cap;
    int32_t base;
    int32_t pos0;
    int32_t kv_f16;
};

kernel void kernel_inkling2_gather(
        constant ds4_metal_args_inkling2_gather & args,
        device const float * chunk [[buffer(1)]],
        device const float * ring  [[buffer(2)]],
        device       float * dst   [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int c = (int) gid.x;
    const int r = (int) gid.y;
    if (r >= args.rows || c >= args.width) return;
    const int abs = args.base + r;
    const int src = abs < args.pos0 ? (abs % args.cap) : (abs - args.pos0);
    float v;
    if (abs < args.pos0) {
        v = args.kv_f16 ? (float) ((device const half *) ring)[(uint64_t) src * args.width + c]
                        : ring[(uint64_t) src * args.width + c];
    } else {
        v = chunk[(uint64_t) src * args.width + c];
    }
    const uint64_t di = (uint64_t) r * args.width + c;
    if (args.kv_f16) ((device half *) dst)[di] = (half) v;
    else dst[di] = v;
}

// One-token fused ring store: KV cache rows plus the four 4-row history
// rings in a single dispatch (six small dispatches per visit otherwise).
struct ds4_metal_args_inkling2_ring_all {
    int32_t kv_dim;
    int32_t E;
    int32_t cap_kv;
    int32_t pos;
    int32_t slot4;
    int32_t mode;
};

kernel void kernel_inkling2_ring_store_all(
        constant ds4_metal_args_inkling2_ring_all & args,
        device const float * kc [[buffer(1)]],
        device const float * vc [[buffer(2)]],
        device const float * k  [[buffer(3)]],
        device const float * v  [[buffer(4)]],
        device const float * a  [[buffer(5)]],
        device const float * f  [[buffer(6)]],
        device       float * kcache [[buffer(7)]],
        device       float * vcache [[buffer(8)]],
        device       float * khist  [[buffer(9)]],
        device       float * vhist  [[buffer(10)]],
        device       float * ahist  [[buffer(11)]],
        device       float * fhist  [[buffer(12)]],
        uint gid [[thread_position_in_grid]]) {
    const uint32_t kv = (uint32_t) args.kv_dim;
    const uint32_t E = (uint32_t) args.E;
    if (args.mode == 0) {
        if (gid < kv) {
            kcache[(uint64_t)(args.pos % args.cap_kv) * kv + gid] = kc[gid];
        } else if (gid < 2u * kv) {
            const uint32_t i = gid - kv;
            vcache[(uint64_t)(args.pos % args.cap_kv) * kv + i] = vc[i];
        } else if (gid < 3u * kv) {
            const uint32_t i = gid - 2u * kv;
            khist[(uint64_t) args.slot4 * kv + i] = k[i];
        } else if (gid < 4u * kv) {
            const uint32_t i = gid - 3u * kv;
            vhist[(uint64_t) args.slot4 * kv + i] = v[i];
        }
    } else {
        if (gid >= 4u * kv && gid < 4u * kv + E) {
            const uint32_t i = gid - 4u * kv;
            ahist[(uint64_t) args.slot4 * E + i] = a[i];
        } else if (gid >= 4u * kv + E && gid < 4u * kv + 2u * E) {
            const uint32_t i = gid - 4u * kv - E;
            fhist[(uint64_t) args.slot4 * E + i] = f[i];
        }
    }
}

// Ring store: dst[(pos0 + r) % cap][wid] = src[r][wid].  Used to seed the
// per-visit KV caches (cap = ctx or the sliding window) and the 4-row history
// rings from a prefill chunk.
struct ds4_metal_args_inkling2_ring_store {
    int32_t rows;
    int32_t width;
    int32_t cap;
    int32_t pos0;
    int32_t src0;
    int32_t dst_f16;
};

kernel void kernel_inkling2_ring_store(
        constant ds4_metal_args_inkling2_ring_store & args,
        device const float * src [[buffer(1)]],
        device       float * dst [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int c = (int) gid.x;
    const int r = (int) gid.y;
    if (r >= args.rows || c >= args.width) return;
    const int slot = (args.pos0 + r) % args.cap;
    const float v = src[(uint64_t) (args.src0 + r) * args.width + c];
    const uint64_t di = (uint64_t) slot * args.width + c;
    if (args.dst_f16) ((device half *) dst)[di] = (half) v;
    else dst[di] = v;
}
