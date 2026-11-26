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

struct ds4_metal_args_inkling2_conv {
    int32_t T;
    int32_t C;
    int32_t n_conv;
    int32_t n_heads;
    int32_t use_dynamic;
    float   scale;
};

kernel void kernel_inkling2_conv(
        constant ds4_metal_args_inkling2_conv & args,
        device const float * x   [[buffer(1)]],
        device const float * w   [[buffer(2)]],
        device const float * dyn [[buffer(3)]],
        device       float * out [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int c = (int) gid.x;
    const int t = (int) gid.y;
    if (c >= args.C || t >= args.T) return;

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

// L2 clip with an optional per-head channel scale:
//   x_i *= scale[h][i]; f = min(1, threshold / |x|); out_i = x_i * f
// Used for Q (128 channels x 24 heads), K (128 x 8), V (no scale) and the
// relative bias (16 x 24).  The reference applies the same scale rows.

struct ds4_metal_args_inkling2_clip {
    int32_t rows;
    int32_t n;
    int32_t n_heads;
    int32_t has_scale;
    float   threshold;
};

kernel void kernel_inkling2_clip(
        constant ds4_metal_args_inkling2_clip & args,
        device const float * src   [[buffer(1)]],
        device const float * scale [[buffer(2)]],
        device       float * dst   [[buffer(3)]],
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
    for (int i = 0; i < n; ++i) {
        const float v = args.has_scale ? x[i] * s[i] : x[i];
        y[i] = v * f;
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
};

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
    device const float * qv = q + ((uint64_t) t * args.H + h) * args.hd;
    device const float * rv = r + ((uint64_t) t * args.H + h) * args.n_rel;
    const float sk = sink[t * args.H + h];
    const int first = (args.full || t + 1 <= args.window)
                          ? 0 : t + 1 - args.window;
    const float inv_sqrt = 1.0f / sqrt((float) args.hd);

    float mx = 0.0f; // the sink
    for (int j = first; j <= t; ++j) {
        device const float * kj = k + ((uint64_t) j * args.KV + kvh) * args.hd;
        float dot = 0.0f;
        for (int d = 0; d < args.hd; ++d) dot += qv[d] * kj[d];
        float score = dot * inv_sqrt;
        const int dist = t - j;
        if (dist < args.extent) {
            float tb = 0.0f;
            for (int rr = 0; rr < args.n_rel; ++rr) {
                tb += bias[rr + (uint64_t) dist * args.n_rel] * rv[rr];
            }
            score += tb - sk;
        } else {
            score -= sk;
        }
        mx = max(mx, score);
    }

    float acc[128];
    for (int d = 0; d < 128; ++d) acc[d] = 0.0f;
    float denom = exp(-mx); // the zero-value sink
    for (int j = first; j <= t; ++j) {
        device const float * kj = k + ((uint64_t) j * args.KV + kvh) * args.hd;
        float dot = 0.0f;
        for (int d = 0; d < args.hd; ++d) dot += qv[d] * kj[d];
        float score = dot * inv_sqrt;
        const int dist = t - j;
        if (dist < args.extent) {
            float tb = 0.0f;
            for (int rr = 0; rr < args.n_rel; ++rr) {
                tb += bias[rr + (uint64_t) dist * args.n_rel] * rv[rr];
            }
            score += tb - sk;
        } else {
            score -= sk;
        }
        const float e = exp(score - mx);
        denom += e;
        device const float * vj = v + ((uint64_t) j * args.KV + kvh) * args.hd;
        for (int d = 0; d < args.hd; ++d) acc[d] += e * vj[d];
    }
    const float inv = 1.0f / denom;
    device float * dst = out + ((uint64_t) t * args.H + h) * args.hd;
    for (int d = 0; d < args.hd; ++d) dst[d] = acc[d] * inv;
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

// Loop control: concatenated RMS over [cur; message], a rank-64 bottleneck,
// then out = (1 - tanh(forget . g)) * cur + tanh(gain . g) * message.

struct ds4_metal_args_inkling2_control {
    int32_t E;
    int32_t rank;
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
    threadgroup float red[256];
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
