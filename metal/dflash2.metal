/* The DFlash2 drafter of Qwen4-35B-A3B (ds4_dflash2.inc): five causal layers
 * over a ring of the target's last 2,048 context rows and a block of eight
 * rows, the anchor and seven masks. Activations are fp32; the projections run
 * on kernel_qwen4_few_mm_q8. */
constant uint DFL_WINDOW = 2048, DFL_HEAD = 128, DFL_ROWS = 8;

struct ds4_metal_args_dflash2 {
    uint32_t n_tokens, dim;
    uint32_t stage;       /* conv: 0 before a mixer, 1 after it (adds the residual) */
    uint32_t slot;        /* tap: which of the target's tapped layers */
    uint32_t pos;         /* first position (store); context length (attention) */
    uint32_t valid_from;  /* the ring holds positions valid_from .. pos - 1 */
    uint32_t src_row;
    float    eps;
};

/* The rows a tapped layer reads, side by side with the other taps: [T][5][E]. */
kernel void kernel_dflash2_tap(constant ds4_metal_args_dflash2 &args, device const float *x, device float *taps,
                               uint2 p [[thread_position_in_grid]]) {
    if (p.y >= args.n_tokens) return;
    const uint n4 = args.dim / 4;
    ((device float4 *)taps)[((ulong)p.y * 5 + args.slot) * n4 + p.x] =
        ((device const float4 *)x)[(ulong)(args.src_row + p.y) * n4 + p.x];
}

kernel void kernel_dflash2_norm(constant ds4_metal_args_dflash2 &args, device const float *x, device const float *w,
                                device float *out, threadgroup float *parts [[threadgroup(0)]],
                                uint row [[threadgroup_position_in_grid]], uint ti [[thread_index_in_threadgroup]],
                                uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint nsg [[simdgroups_per_threadgroup]]) {
    device const float4 *xr = (device const float4 *)(x + (ulong)row * args.dim);
    device float4 *o = (device float4 *)(out + (ulong)row * args.dim);
    float s = 0;
    for (uint i = ti; i < args.dim / 4; i += nt) s += dot(xr[i], xr[i]);
    s = simd_sum(s);
    if (simd_is_first()) parts[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint i = 0; i < nsg; i++) total += parts[i];
    const float inv = rsqrt(total / args.dim + args.eps);
    for (uint i = ti; i < args.dim / 4; i += nt) o[i] = xr[i] * inv * ((device const float4 *)w)[i];
}

/* A channel's row and the row before it, each weighed by a base weight plus
 * the row's dynamic weight of the channel's group of 16. */
kernel void kernel_dflash2_conv(constant ds4_metal_args_dflash2 &args, device const float *x, device const float *dyn,
                                device const float *base, device const float *res, device float *out,
                                uint2 p [[thread_position_in_grid]]) {
    const uint n4 = args.dim / 4, groups = args.dim / 16;
    const ulong i = (ulong)p.y * n4 + p.x;
    device const float4 *x4 = (device const float4 *)x, *b = (device const float4 *)base + args.stage * 2 * n4;
    device const float *d = dyn + (ulong)p.y * 4 * groups + args.stage * 2 * groups + p.x / 4;
    float4 v = x4[i] * (b[p.x] + d[0]);
    if (p.y > 0) v += x4[i - n4] * (b[n4 + p.x] + d[groups]);
    if (args.stage) v += ((device const float4 *)res)[i];
    ((device float4 *)out)[i] = v;
}

kernel void kernel_dflash2_glu(constant ds4_metal_args_dflash2 &args, device const float *x, device float *out,
                               uint2 p [[thread_position_in_grid]]) {
    const uint n4 = args.dim / 4;
    device const float4 *r = (device const float4 *)x + (ulong)p.y * 2 * n4;
    const float4 g = r[p.x];
    ((device float4 *)out)[(ulong)p.y * n4 + p.x] = g / (1.0f + exp(-g)) * r[n4 + p.x];
}

/* One head row: normalized by w and rotated by its position's cosines and
 * sines (rope[0..63], rope[64..127]). 64 threads, a pair each. */
static inline void dflash2_norm_rope(device const float *src, device const float *w, device const float *rope, float eps,
                                     device float *dst, threadgroup float *parts, uint ti, uint sg, uint nsg) {
    float a = src[ti], b = src[ti + 64];
    const float s = simd_sum(a * a + b * b);
    if (simd_is_first()) parts[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint i = 0; i < nsg; i++) total += parts[i];
    const float inv = rsqrt(total / 128 + eps), c = rope[ti], n = rope[ti + 64];
    a *= inv * w[ti];
    b *= inv * w[ti + 64];
    dst[ti] = a * c - b * n;
    dst[ti + 64] = b * c + a * n;
}

/* q|k|v rows of the block to q [16][8][128], k and v [2][8][128]. */
kernel void kernel_dflash2_prep(constant ds4_metal_args_dflash2 &args, device const float *qkv, device const float *qn,
                                device const float *kn, device const float *rope, device float *q, device float *k,
                                device float *v, threadgroup float *parts [[threadgroup(0)]],
                                uint2 g [[threadgroup_position_in_grid]], uint ti [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    device const float *row = qkv + (ulong)g.y * 2560;
    const bool query = g.x < 16;
    const uint h = query ? g.x : g.x - 16;
    dflash2_norm_rope(row + (query ? 0 : 2048) + h * 128, query ? qn : kn, rope + (ulong)g.y * 128, args.eps,
                      (query ? q : k) + (h * DFL_ROWS + g.y) * 128, parts, ti, sg, nsg);
    if (!query) {
        v[(h * DFL_ROWS + g.y) * 128 + ti] = row[2304 + h * 128 + ti];
        v[(h * DFL_ROWS + g.y) * 128 + ti + 64] = row[2304 + h * 128 + ti + 64];
    }
}

/* Context rows' k|v of the five layers ([T][5][512]) into the rings
 * [5][2][2048][128], a position's slot its remainder. */
kernel void kernel_dflash2_store(constant ds4_metal_args_dflash2 &args, device const float *kv, device const float *kn,
                                 device const float *rope, device float *ring_k, device float *ring_v,
                                 threadgroup float *parts [[threadgroup(0)]],
                                 uint2 g [[threadgroup_position_in_grid]], uint ti [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    const uint layer = g.x / 2, h = g.x % 2;
    device const float *row = kv + (ulong)g.y * 2560 + layer * 512 + h * 128;
    const ulong slot = ((ulong)g.x * DFL_WINDOW + (args.pos + g.y) % DFL_WINDOW) * 128;
    dflash2_norm_rope(row, kn + layer * 128, rope + (ulong)g.y * 128, args.eps, ring_k + slot, parts, ti, sg, nsg);
    ring_v[slot + ti] = row[256 + ti];
    ring_v[slot + ti + 64] = row[256 + ti + 64];
}

/* One query head over its KV head's ring and block, a threadgroup of four
 * simdgroups: each keeps a running softmax of its tiles of 32 keys, a key per
 * lane for the scores and four channels per lane for the values. */
kernel void kernel_dflash2_attn(constant ds4_metal_args_dflash2 &args, device const float *q, device const float *k,
                                device const float *v, device const float *ring_k, device const float *ring_v,
                                device float *out, threadgroup float *tg [[threadgroup(0)]],
                                uint head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    const uint kvh = head / 8, len = args.pos;
    q += (ulong)head * DFL_ROWS * 128;
    k += (ulong)kvh * DFL_ROWS * 128;
    v += (ulong)kvh * DFL_ROWS * 128;
    ring_k += (ulong)kvh * DFL_WINDOW * 128;
    ring_v += (ulong)kvh * DFL_WINDOW * 128;
    threadgroup float *prob = tg + sg * DFL_ROWS * 32;                       /* [nsg][8][32] */
    threadgroup float *peak = tg + nsg * DFL_ROWS * 32;                      /* [nsg][8] */
    threadgroup float4 *sums = (threadgroup float4 *)(peak + nsg * DFL_ROWS); /* [nsg][8][33], the mass last */
    device const float4 *q4 = (device const float4 *)q;
    float m[DFL_ROWS], z[DFL_ROWS];
    float4 acc[DFL_ROWS];
    for (uint r = 0; r < DFL_ROWS; r++) { m[r] = -INFINITY; z[r] = 0; acc[r] = 0; }
    const uint tiles = len > args.valid_from ? (min(len, DFL_WINDOW) + 31) / 32 : 0;
    for (uint t = sg; t < tiles + nsg; t += nsg) {
        const bool block = t >= tiles;
        if (block && t != tiles) break;     /* the block's own rows are the last tile */
        const uint key = block ? min(lane, DFL_ROWS - 1) : t * 32 + lane;
        device const float4 *kr = (device const float4 *)((block ? k : ring_k) + (ulong)key * 128);
        float s[DFL_ROWS];
        for (uint r = 0; r < DFL_ROWS; r++) s[r] = 0;
        for (uint d = 0; d < 32; d++) {
            const float4 kv4 = kr[d];
            for (uint r = 0; r < DFL_ROWS; r++) s[r] += dot(q4[r * 32 + d], kv4);
        }
        /* the ring's slot holds the last position below len of its remainder */
        const uint back = (len - 1 - key) % DFL_WINDOW;
        const bool live = !block && back < len && len - 1 - back >= args.valid_from;
        for (uint r = 0; r < DFL_ROWS; r++) {
            const bool see = block ? lane <= r : live && back + 1 + r < DFL_WINDOW;
            const float e = see ? s[r] * 0.08838834764831845f : -INFINITY;
            const float top = max(m[r], simd_max(e));
            const float keep = m[r] == -INFINITY ? 0.0f : exp(m[r] - top);
            const float p = see ? exp(e - top) : 0.0f;
            m[r] = top;
            z[r] = z[r] * keep + simd_sum(p);
            acc[r] *= keep;
            prob[r * 32 + lane] = p;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device const float4 *vr = (device const float4 *)((block ? v : ring_v + (ulong)t * 32 * 128)) + lane;
        for (uint j = 0; j < (block ? DFL_ROWS : 32u); j++) {
            const float4 v4 = vr[j * 32];
            for (uint r = 0; r < DFL_ROWS; r++) acc[r] += prob[r * 32 + j] * v4;
        }
    }
    if (lane < DFL_ROWS) peak[sg * DFL_ROWS + lane] = m[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < DFL_ROWS; r++) {
        float top = -INFINITY;
        for (uint i = 0; i < nsg; i++) top = max(top, peak[i * DFL_ROWS + r]);
        const float keep = m[r] == -INFINITY ? 0.0f : exp(m[r] - top);
        sums[(sg * DFL_ROWS + r) * 33 + lane] = acc[r] * keep;
        if (lane == 0) sums[(sg * DFL_ROWS + r) * 33 + 32] = z[r] * keep;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < DFL_ROWS; r += nsg) {
        float4 o = 0;
        float mass = 0;
        for (uint i = 0; i < nsg; i++) {
            o += sums[(i * DFL_ROWS + r) * 33 + lane];
            mass += sums[(i * DFL_ROWS + r) * 33 + 32].x;
        }
        ((device float4 *)out)[((ulong)r * 16 + head) * 32 + lane] = o / mass;
    }
}
