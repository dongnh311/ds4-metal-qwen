/* Qwen3.8-Flash-Next kernels: hyper-connection mix/combine, gated delta net
 * (conv, scan, gated norm), PLE n-gram gate + dilated conv, softmax top-k
 * router, QSA indexer, gated GQA attention, routed/dense expert matmuls and
 * the MTP input.  Transients are f32; the GDN state is f32 [head][dv][dk]
 * so each simdgroup lane owns a contiguous dk slice.  Math mirrors the
 * qwen4_ref_* scalar reference in ds4.c. */

static inline float qwen4_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

static inline float qwen4_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    /* Accurate log(1+e) via the Kahan correction (this Metal target has no log1p
     * builtin): recovers the precision that log(1.0f + e) loses to the +1 when e
     * is small, matching the CPU reference qwen4_ref_softplus (log1pf) over the
     * recurrent GDN decay gate to long context. */
    const float e = exp(x);
    const float u = 1.0f + e;
    return u == 1.0f ? e : log(u) * (e / (u - 1.0f));
}

static inline float qwen4_silu(float x) {
    return x * qwen4_sigmoid(x);
}

/* Trimmed Q2_K routed down rows: the last, partial super-block keeps a 16-byte
 * header whose free tail holds d/dmin, then only the qs bytes of the real
 * values.  Full blocks keep the standard 84-byte layout. */
static inline uint qwen4_q2k_qs_bytes(uint in_dim) {
    return ((in_dim % 256u) / 16u) <= 8u ? 32u : 64u;
}

static inline uint qwen4_q2k_d_off(uint in_dim) {
    return ((in_dim % 256u) / 16u) <= 8u ? 8u : 12u;
}

static inline bool qwen4_q2k_trimmed(uint in_dim, uint row_bytes) {
    if ((in_dim % 256u) == 0u) return false;
    return row_bytes == in_dim / 256u * 84u + 16u + qwen4_q2k_qs_bytes(in_dim);
}

static inline float qwen4_row_dot(device const char *row, device const float *x,
                                  uint weight_type, uint in_dim, ushort tiisg, bool trimmed);

/* --- hyper-connections -------------------------------------------------- */

/* The rows of a speculative verify (ds4_qwen4_tree in ds4_gpu.h): each follows
 * its ancestors, not the rows before it. */
#define QWEN4_TREE_ROWS 16
struct ds4_metal_qwen4_tree {
    uint32_t n_rows;
    uint32_t n_blocks;                             /* indexer blocks that end at a row */
    uchar    depth[QWEN4_TREE_ROWS];               /* steps from the block's first position */
    uchar    path[QWEN4_TREE_ROWS][QWEN4_TREE_ROWS];   /* [r][d]: r's ancestor at depth d, r at its own */
    uchar    block_row[QWEN4_TREE_ROWS];           /* those rows */
    uint32_t seen[QWEN4_TREE_ROWS];                /* [r]: which of the blocks end on r's path */
};

/* Where position p of row's path lies: row r of the tree is at slot pos0 + r. */
static inline uint qwen4_tree_slot(constant ds4_metal_qwen4_tree &tree, uint pos0, uint row, uint p) {
    return p < pos0 ? p : pos0 + tree.path[row][p - pos0];
}

struct ds4_metal_args_qwen4_hc_norm {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t n_inject;     /* 0 or n_hc: inject rows dotted with this stream's xn */
    float    eps;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

#define QWEN4_HC_CHUNKS 8   /* threadgroups per stream; each recomputes the stream RMS */

/* element readers for the hc mixer weights: f16, f32 and q8_0 rows */
struct qwen4_w_f16 {
    device const half *p;
    qwen4_w_f16(device const char *base) : p((device const half *)base) {}
    float at(uint64_t i) const { return (float)p[i]; }
    float4 at4(uint64_t i) const { return float4(*(device const half4 *)(p + i)); }
};
struct qwen4_w_f32 {
    device const float *p;
    qwen4_w_f32(device const char *base) : p((device const float *)base) {}
    float at(uint64_t i) const { return p[i]; }
    float4 at4(uint64_t i) const { return *(device const float4 *)(p + i); }
};
struct qwen4_w_q8 {
    device const char *p;
    qwen4_w_q8(device const char *base) : p(base) {}
    float at(uint64_t i) const {
        device const char *b = p + (i >> 5) * 34;
        return (float)(*(device const half *)b) * (float)b[2 + (i & 31u)];
    }
};

/* Grouped RMSNorm of one (stream chunk, token): xn = R * rsqrt(mean(R^2)
 * + eps) * gamma over the chunk, plus the chunk's partial dot with each
 * inject row (consumers sum the hc*chunks partials and apply
 * 2*sigmoid(./hc)).  The low-rank projection itself is a GEMV on xn. */
template <typename W>
kernel void kernel_qwen4_hc_norm(
        constant ds4_metal_args_qwen4_hc_norm & args,
        device const float *R,          /* [T][hc*E] */
        device const float *gamma,      /* [hc*E] */
        device const char  *w_inject,   /* [n_inject][hc*E] */
        device float       *xn,         /* [T][hc*E] */
        device float       *inj_part,   /* [T][hc*chunks][n_inject] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x / QWEN4_HC_CHUNKS;
    const uint chunk = tgpig.x % QWEN4_HC_CHUNKS;
    const uint tok = tgpig.y;
    if (s >= args.n_hc || tok >= args.n_tokens) return;
    const uint E = args.n_embd, dim = E * args.n_hc;
    const uint nth = ntg.x, nsg = nth / 32;
    threadgroup float red[5][32];
    device const float *r = R + ((uint64_t)tok * args.n_hc + s) * E;
    device const float *g = gamma + s * E;
    device float *o = xn + ((uint64_t)tok * args.n_hc + s) * E;
    const W w(w_inject);
    float ss = 0.0f;
    if ((E & 31u) == 0u) {
        for (uint i = tid * 4u; i < E; i += nth * 4u) {
            const float4 rv = *(device const float4 *)(r + i);
            ss += dot(rv, rv);
        }
    } else {
        for (uint i = tid; i < E; i += nth) ss += r[i] * r[i];
    }
    ss = simd_sum(ss);
    if (tiisg == 0) red[0][sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[0][q];
    const float inv = rsqrt(tot / (float)E + args.eps);
    const uint per = (E + QWEN4_HC_CHUNKS - 1) / QWEN4_HC_CHUNKS;
    const uint i0 = chunk * per, i1 = min(E, i0 + per);
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if ((E & 31u) == 0u) {
        for (uint i = i0 + tid * 4u; i < i1; i += nth * 4u) {
            const float4 v = (*(device const float4 *)(r + i)) * inv * (*(device const float4 *)(g + i));
            *(device float4 *)(o + i) = v;
            for (uint j = 0; j < 4; j++) {
                if (j < args.n_inject) acc[j] += dot(w.at4((uint64_t)j * dim + s * E + i), v);
            }
        }
    } else {
        for (uint i = i0 + tid; i < i1; i += nth) {
            const float v = r[i] * inv * g[i];
            o[i] = v;
            for (uint j = 0; j < 4; j++) {
                if (j < args.n_inject) acc[j] += w.at((uint64_t)j * dim + s * E + i) * v;
            }
        }
    }
    for (uint j = 0; j < 4; j++) {
        if (j >= args.n_inject) break;
        const float a = simd_sum(acc[j]);
        if (tiisg == 0) red[1 + j][sgitg] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < args.n_inject) {
        float a = 0.0f;
        for (uint q = 0; q < nsg; q++) a += red[1 + tid][q];
        inj_part[((uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS + s * QWEN4_HC_CHUNKS + chunk) * args.n_inject + tid] = a;
    }
}

#define QWEN4_HC_NORM_INSTANCE(SUFFIX, W) \
template [[host_name("kernel_qwen4_hc_norm_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_norm<W>(constant ds4_metal_args_qwen4_hc_norm &, device const float *, \
        device const float *, device const char *, device float *, device float *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_HC_NORM_INSTANCE(f16, qwen4_w_f16)
QWEN4_HC_NORM_INSTANCE(f32, qwen4_w_f32)

/* Block-vectorized Q8_0 hc_norm: when E is a multiple of 256 (per = E/8 is a
 * multiple of 32, e.g. Qwen4-35B E=2048 and Qwen3.8 E=2560), each 32-lane
 * simdgroup maps 1-to-1 onto one Q8_0 block so the half scale is read once per
 * block and int8 weights load as one coalesced 32-byte transaction. */
kernel void kernel_qwen4_hc_norm_q8(
        constant ds4_metal_args_qwen4_hc_norm & args,
        device const float *R,
        device const float *gamma,
        device const char  *w_inject,
        device float       *xn,
        device float       *inj_part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x / QWEN4_HC_CHUNKS;
    const uint chunk = tgpig.x % QWEN4_HC_CHUNKS;
    const uint tok = tgpig.y;
    if (s >= args.n_hc || tok >= args.n_tokens) return;
    const uint E = args.n_embd, dim = E * args.n_hc;
    const uint nth = ntg.x, nsg = nth / 32;
    threadgroup float red[5][32];
    device const float *r = R + ((uint64_t)tok * args.n_hc + s) * E;
    device const float *g = gamma + s * E;
    device float *o = xn + ((uint64_t)tok * args.n_hc + s) * E;
    float ss = 0.0f;
    if ((E & 3u) == 0u) {
        device const float4 *r4 = (device const float4 *)r;
        const uint e4 = E >> 2;
        for (uint i = tid; i < e4; i += nth) { const float4 v4 = r4[i]; ss += dot(v4, v4); }
    } else {
        for (uint i = tid; i < E; i += nth) ss += r[i] * r[i];
    }
    ss = simd_sum(ss);
    if (tiisg == 0) red[0][sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[0][q];
    const float inv = rsqrt(tot / (float)E + args.eps);
    const uint per = (E + QWEN4_HC_CHUNKS - 1) / QWEN4_HC_CHUNKS;
    const uint i0 = chunk * per, i1 = min(E, i0 + per);
    if ((E & 255u) == 0u && (nth & 31u) == 0u) {
        const uint nb_dim = dim >> 5;
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint base_i = i0 + (uint)sgitg * 32u; base_i < i1; base_i += nth) {
            const uint i = base_i + tiisg;
            const float v = r[i] * inv * g[i];
            o[i] = v;
            const uint b = (s * E + base_i) >> 5;
            for (uint j = 0; j < 4; j++) {
                if (j >= args.n_inject) break;
                device const char *blk = w_inject + ((uint64_t)j * nb_dim + b) * 34u;
                const float sc = (float)(*(device const half *)blk);
                acc[j] += sc * simd_sum((float)blk[2u + tiisg] * v);
            }
        }
        for (uint j = 0; j < 4; j++) {
            if (j >= args.n_inject) break;
            if (tiisg == 0) red[1 + j][sgitg] = acc[j];
        }
    } else {
        const qwen4_w_q8 w(w_inject);
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint i = i0 + tid; i < i1; i += nth) {
            const float v = r[i] * inv * g[i];
            o[i] = v;
            for (uint j = 0; j < 4; j++) {
                if (j < args.n_inject) acc[j] += w.at((uint64_t)j * dim + s * E + i) * v;
            }
        }
        for (uint j = 0; j < 4; j++) {
            if (j >= args.n_inject) break;
            const float a = simd_sum(acc[j]);
            if (tiisg == 0) red[1 + j][sgitg] = a;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < args.n_inject) {
        float a = 0.0f;
        for (uint q = 0; q < nsg; q++) a += red[1 + tid][q];
        inj_part[((uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS + s * QWEN4_HC_CHUNKS + chunk) * args.n_inject + tid] = a;
    }
}

/* Large batches have enough (token, stream) groups to compute the stream RMS
 * once and reuse it for all eight chunks.  Keep the 128-thread RMS reduction,
 * each chunk's injection reduction, and the partial layout identical to the
 * original kernel: combining the chunk dots would change rounding. */
template <typename W>
kernel void kernel_qwen4_hc_norm_reuse(
        constant ds4_metal_args_qwen4_hc_norm & args,
        device const float *R,
        device const float *gamma,
        device const char  *w_inject,
        device float       *xn,
        device float       *inj_part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x;
    const uint tok = tgpig.y;
    if (s >= args.n_hc || tok >= args.n_tokens) return;
    const uint E = args.n_embd, dim = E * args.n_hc;
    const uint nth = ntg.x, nsg = nth / 32;
    threadgroup float red[32];
    /* This kernel uses 128 threads. Keep each chunk's four SIMD partials
     * separate so its readers need no barrier before the next chunk writes. */
    threadgroup float inject_red[QWEN4_HC_CHUNKS][4][4];
    device const float *r = R + ((uint64_t)tok * args.n_hc + s) * E;
    device const float *g = gamma + s * E;
    device float *o = xn + ((uint64_t)tok * args.n_hc + s) * E;
    const W w(w_inject);
    float ss = 0.0f;
    for (uint i = tid; i < E; i += nth) ss += r[i] * r[i];
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[q];
    const float inv = rsqrt(tot / (float)E + args.eps);
    const uint per = (E + QWEN4_HC_CHUNKS - 1) / QWEN4_HC_CHUNKS;
    for (uint chunk = 0; chunk < QWEN4_HC_CHUNKS; chunk++) {
        const uint i0 = chunk * per, i1 = min(E, i0 + per);
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint i = i0 + tid; i < i1; i += nth) {
            const float v = r[i] * inv * g[i];
            o[i] = v;
            for (uint j = 0; j < 4; j++) {
                if (j < args.n_inject) acc[j] += w.at((uint64_t)j * dim + s * E + i) * v;
            }
        }
        for (uint j = 0; j < 4; j++) {
            if (j >= args.n_inject) break;
            const float a = simd_sum(acc[j]);
            if (tiisg == 0) inject_red[chunk][j][sgitg] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < args.n_inject) {
            float a = 0.0f;
            for (uint q = 0; q < nsg; q++) a += inject_red[chunk][tid][q];
            inj_part[((uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS + s * QWEN4_HC_CHUNKS + chunk) * args.n_inject + tid] = a;
        }
    }
}

#define QWEN4_HC_NORM_REUSE_INSTANCE(SUFFIX, W) \
template [[host_name("kernel_qwen4_hc_norm_reuse_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_norm_reuse<W>(constant ds4_metal_args_qwen4_hc_norm &, device const float *, \
        device const float *, device const char *, device float *, device float *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_HC_NORM_REUSE_INSTANCE(f16, qwen4_w_f16)
QWEN4_HC_NORM_REUSE_INSTANCE(f32, qwen4_w_f32)
QWEN4_HC_NORM_REUSE_INSTANCE(q8, qwen4_w_q8)

/* 2*sigmoid(inj/hc) with inj[s] = sum of the hc*chunks norm partials for s */
static inline float qwen4_hc_inject_weight(device const float *inj_part, uint hc, uint s) {
    float a = 0.0f;
    for (uint src = 0; src < hc * QWEN4_HC_CHUNKS; src++) a += inj_part[src * hc + s];
    return 2.0f * qwen4_sigmoid(a / (float)hc);
}

struct ds4_metal_args_qwen4_hc_gate_mix {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t n_rank;
};

/* mixed[d] = mean over streams of sigmoid(w_up[s*E+d] . silu(lo/hc)) *
 * xn[s*E+d], lo being the raw low-rank projection.  One simdgroup per d:
 * the four 8-lane groups stream the four stream rows (contiguous n_rank
 * weights each) and shuffle-reduce, first within the group, then across
 * the streams. */
template <typename W>
kernel void kernel_qwen4_hc_gate_mix(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,       /* [T][hc*E] */
        device const float *lo,       /* [T][n_rank] raw */
        device const char  *w_up,     /* [hc*E][n_rank] */
        device float       *mixed,    /* [T][E] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint hc = args.n_hc;
    const uint E = args.n_embd;
    const uint nsg = ntg.x / 32;
    const uint d = tgpig.x * nsg + sgitg;
    const uint tok = tgpig.y;
    if (d >= E || tok >= args.n_tokens) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    device const float *l = lo + (uint64_t)tok * args.n_rank;
    const W w(w_up);
    const uint64_t row = (uint64_t)(s * E + d) * args.n_rank;
    float acc = 0.0f;
    for (uint r = lane; r < args.n_rank; r += 8) acc += w.at(row + r) * qwen4_silu(l[r] / (float)hc);
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float g = qwen4_sigmoid(acc) * xn[(uint64_t)tok * E * hc + s * E + d];
    g += simd_shuffle_xor(g, 8);
    g += simd_shuffle_xor(g, 16);
    if (tiisg == 0) mixed[(uint64_t)tok * E + d] = g / (float)hc;
}

#define QWEN4_HC_MIX_INSTANCE(SUFFIX, W) \
template [[host_name("kernel_qwen4_hc_gate_mix_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_gate_mix<W>(constant ds4_metal_args_qwen4_hc_gate_mix &, device const float *, \
        device const float *, device const char *, device float *, uint3, ushort3, ushort, ushort);
QWEN4_HC_MIX_INSTANCE(f16, qwen4_w_f16)
QWEN4_HC_MIX_INSTANCE(f32, qwen4_w_f32)

/* Block-vectorized Q8_0 gate/mix: precomputes silu(lo/hc) once per threadgroup
 * and streams each 32-weight Q8_0 block with 1 half scale + 4 contiguous int8
 * weights per lane (8 lanes cover all 32 weights of the block). */
kernel void kernel_qwen4_hc_gate_mix_q8(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char  *w_up,
        device float       *mixed,
        threadgroup float  *activated [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    const uint hc = args.n_hc, E = args.n_embd, rank = args.n_rank;
    device const float *l = lo + (uint64_t)tok * rank;
    const float inv_hc = 1.0f / (float)hc;
    for (uint r = tid; r < rank; r += ntg.x) activated[r] = qwen4_silu(l[r] * inv_hc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nsg = ntg.x / 32;
    const uint d = tgpig.x * nsg + sgitg;
    if (d >= E) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    const uint nb = rank >> 5;
    device const char *row_p = w_up + (uint64_t)(s * E + d) * nb * 34u;
    float acc = 0.0f;
    for (uint b = 0; b < nb; b++) {
        device const char *blk = row_p + (uint64_t)b * 34u;
        const float sc = (float)(*(device const half *)blk);
        const char4 q4 = char4(*(device const packed_char4 *)(blk + 2u + lane * 4u));
        const uint r0 = b * 32u + lane * 4u;
        const float4 a4 = *(threadgroup const float4 *)(activated + r0);
        acc += sc * dot(float4(q4), a4);
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float g = qwen4_sigmoid(acc) * xn[(uint64_t)tok * E * hc + s * E + d];
    g += simd_shuffle_xor(g, 8);
    g += simd_shuffle_xor(g, 16);
    if (tiisg == 0) mixed[(uint64_t)tok * E + d] = g * inv_hc;
}

/* F16 gate/mix with eight terms loaded ahead per lane round.  Under the
 * library's fast math the shipped loop compiles to x = l*(1/hc);
 * sig = sigmoid(x); acc += (x*w)*sig (the compiler reassociates
 * w*silu(x)) with no fused multiply-add; this kernel spells that op order
 * out with reassociation and contraction pinned off, so its rows are
 * byte-identical to kernel_qwen4_hc_gate_mix_f16 (tests/test_qwen4_kernels.c
 * pins it) while the loads overlap the sigmoid chain. */
kernel void kernel_qwen4_hc_gate_mix_f16_pf(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char  *w_up,
        device float       *mixed,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint hc = args.n_hc;
    const uint E = args.n_embd;
    const uint nsg = ntg.x / 32;
    const uint d = tgpig.x * nsg + sgitg;
    const uint tok = tgpig.y;
    if (d >= E || tok >= args.n_tokens) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    device const float *l = lo + (uint64_t)tok * args.n_rank;
    device const half *wr = (device const half *)w_up + (uint64_t)(s * E + d) * args.n_rank;
    const float inv_hc = 1.0f / (float)hc;
    float acc = 0.0f;
    uint r = lane;
    for (; r + 56u < args.n_rank; r += 64u) {
        float wv[8], lv[8];
        for (uint i = 0; i < 8; i++) { wv[i] = (float)wr[r + 8u * i]; lv[i] = l[r + 8u * i]; }
        for (uint i = 0; i < 8; i++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            const float x = lv[i] * inv_hc;
            const float sig = qwen4_sigmoid(x);
            const float t = x * wv[i];
            const float u = t * sig;
            acc = acc + u;
        }
    }
    for (; r < args.n_rank; r += 8u) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
        const float x = l[r] * inv_hc;
        const float sig = qwen4_sigmoid(x);
        const float t = x * (float)wr[r];
        const float u = t * sig;
        acc = acc + u;
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float g = qwen4_sigmoid(acc) * xn[(uint64_t)tok * E * hc + s * E + d];
    g += simd_shuffle_xor(g, 8);
    g += simd_shuffle_xor(g, 16);
    if (tiisg == 0) mixed[(uint64_t)tok * E + d] = g / (float)hc;
}

/* Two-token MTP verification: reuse each up-projection weight for both
 * rows, and activate the low-rank inputs once per threadgroup. */
template <typename W>
kernel void kernel_qwen4_hc_gate_mix_pair(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char *w_up,
        device float *mixed,
        threadgroup float2 *activated [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint E = args.n_embd, hc = args.n_hc, rank = args.n_rank;
    const uint d = tgpig.x * (ntg.x / 32) + sgitg;
    for (uint r = tid; r < rank; r += ntg.x) {
        activated[r] = float2(qwen4_silu(lo[r] / (float)hc),
                              qwen4_silu(lo[rank + r] / (float)hc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= E) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    const W w(w_up);
    const uint64_t row = (uint64_t)(s * E + d) * rank;
    float2 acc = 0.0f;
    for (uint r = lane; r < rank; r += 8) acc += w.at(row + r) * activated[r];
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float2 v = float2(qwen4_sigmoid(acc.x) * xn[s * E + d],
                      qwen4_sigmoid(acc.y) * xn[E * hc + s * E + d]);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 16);
    if (tiisg == 0) {
        mixed[d] = v.x / (float)hc;
        mixed[E + d] = v.y / (float)hc;
    }
}

/* Paired F16 gate/mix with eight weights and eight activated pairs loaded
 * ahead per lane round.  The shipped pair loop runs as a fused multiply-add
 * chain acc = fma(w, act, acc) per element (unlike the single-row mixer,
 * which the backend leaves unfused); that chain is spelled out here with
 * reassociation pinned off, so both rows are byte-identical to
 * kernel_qwen4_hc_gate_mix_pair_f16 (tests/test_qwen4_kernels.c pins them). */
kernel void kernel_qwen4_hc_gate_mix_pair_f16_pf(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char *w_up,
        device float *mixed,
        threadgroup float2 *activated [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint E = args.n_embd, hc = args.n_hc, rank = args.n_rank;
    const uint d = tgpig.x * (ntg.x / 32) + sgitg;
    for (uint r = tid; r < rank; r += ntg.x) {
        activated[r] = float2(qwen4_silu(lo[r] / (float)hc),
                              qwen4_silu(lo[rank + r] / (float)hc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= E) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    device const half *wr = (device const half *)w_up + (uint64_t)(s * E + d) * rank;
    float2 acc = 0.0f;
    uint r = lane;
    for (; r + 56u < rank; r += 64u) {
        float wv[8];
        float2 av[8];
        for (uint i = 0; i < 8; i++) { wv[i] = (float)wr[r + 8u * i]; av[i] = activated[r + 8u * i]; }
        for (uint i = 0; i < 8; i++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            acc = fma(float2(wv[i]), av[i], acc);
        }
    }
    for (; r < rank; r += 8u) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
        acc = fma(float2((float)wr[r]), activated[r], acc);
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float2 v = float2(qwen4_sigmoid(acc.x) * xn[s * E + d],
                      qwen4_sigmoid(acc.y) * xn[E * hc + s * E + d]);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 16);
    if (tiisg == 0) {
        mixed[d] = v.x / (float)hc;
        mixed[E + d] = v.y / (float)hc;
    }
}

#define QWEN4_HC_MIX_PAIR_INSTANCE(SUFFIX, W) \
template [[host_name("kernel_qwen4_hc_gate_mix_pair_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_gate_mix_pair<W>(constant ds4_metal_args_qwen4_hc_gate_mix &, device const float *, \
        device const float *, device const char *, device float *, threadgroup float2 *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_HC_MIX_PAIR_INSTANCE(f16, qwen4_w_f16)
QWEN4_HC_MIX_PAIR_INSTANCE(f32, qwen4_w_f32)

/* Block-vectorized two-token Q8_0 gate/mix for MTP verification.
 * Stores activated token 0 and token 1 as contiguous float arrays in
 * threadgroup memory so each lane uses a single packed_char4 weight load and
 * two float4 threadgroup loads + hardware dot4 per block. */
kernel void kernel_qwen4_hc_gate_mix_pair_q8(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char *w_up,
        device float *mixed,
        threadgroup float *activated [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint E = args.n_embd, hc = args.n_hc, rank = args.n_rank;
    const float inv_hc = 1.0f / (float)hc;
    threadgroup float *act0 = activated;
    threadgroup float *act1 = activated + rank;
    for (uint r = tid; r < rank; r += ntg.x) {
        act0[r] = qwen4_silu(lo[r] * inv_hc);
        act1[r] = qwen4_silu(lo[rank + r] * inv_hc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d = tgpig.x * (ntg.x / 32) + sgitg;
    if (d >= E) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    const uint nb = rank >> 5;
    device const char *row_p = w_up + (uint64_t)(s * E + d) * nb * 34u;
    float2 acc = 0.0f;
    for (uint b = 0; b < nb; b++) {
        device const char *blk = row_p + (uint64_t)b * 34u;
        const float sc = (float)(*(device const half *)blk);
        const float4 qf = float4(char4(*(device const packed_char4 *)(blk + 2u + lane * 4u)));
        const uint r0 = b * 32u + lane * 4u;
        const float4 a0 = *(threadgroup const float4 *)(act0 + r0);
        const float4 a1 = *(threadgroup const float4 *)(act1 + r0);
        acc += sc * float2(dot(qf, a0), dot(qf, a1));
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float2 v = float2(qwen4_sigmoid(acc.x) * xn[s * E + d],
                      qwen4_sigmoid(acc.y) * xn[E * hc + s * E + d]);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 16);
    if (tiisg == 0) {
        mixed[d] = v.x * inv_hc;
        mixed[E + d] = v.y * inv_hc;
    }
}

/* Cooperative K-split Q8_0 GEMV for short-output / wide-input projections
 * (such as HC down [8192, 256] and GDN/Attn out [6144, 2560]) at T=1..3.
 * Four SIMD groups per threadgroup split K across NR=2 rows and reuse each
 * input float4 across both rows and all tokens with packed_char4 weight loads. */
struct ds4_metal_args_qwen4_hc_down_q8 {
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t n_tokens;
    uint32_t row_bytes;
};

kernel void kernel_qwen4_hc_down_q8(
        constant ds4_metal_args_qwen4_hc_down_q8 & args,
        device const char  *w,
        device const float *x,
        device float       *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr uint NSG = 4u;
    constexpr uint NR  = 2u;
    const uint row0 = tgpig.x * NR;
    if (row0 >= args.out_dim) return;
    const uint nb = args.in_dim >> 5;
    const uint blk_in_sg = tiisg >> 2;   /* 0..7: 8 contiguous Q8_0 blocks per SIMD group */
    const uint lane4     = tiisg & 3u;   /* 0..3: 8 contiguous int8s (2x char4) per lane */
    const uint row_bytes = args.row_bytes;
    const bool r1_ok = (row0 + 1u) < args.out_dim;
    device const char *w0 = w + (uint64_t)row0 * row_bytes;
    device const char *w1 = r1_ok ? (w0 + row_bytes) : w0;
    threadgroup float red[NR * 3u][NSG];

    if (args.n_tokens == 3u) {
        device const float *x0 = x;
        device const float *x1 = x + args.in_dim;
        device const float *x2 = x + 2u * args.in_dim;
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;
        for (uint b = (uint)sgitg * 8u + blk_in_sg; b < nb; b += NSG * 8u) {
            const uint xoff = b * 32u + lane4 * 8u;
            const float4 y0a = *(device const float4 *)(x0 + xoff), y0b = *(device const float4 *)(x0 + xoff + 4u);
            const float4 y1a = *(device const float4 *)(x1 + xoff), y1b = *(device const float4 *)(x1 + xoff + 4u);
            const float4 y2a = *(device const float4 *)(x2 + xoff), y2b = *(device const float4 *)(x2 + xoff + 4u);
            const uint64_t boff = (uint64_t)b * 34u;
            {
                device const char *blk = w0 + boff;
                const float d = (float)(*(device const half *)blk);
                device const char *qp = blk + 2u + lane4 * 8u;
                const float4 qa = float4(char4(*(device const packed_char4 *)qp));
                const float4 qb = float4(char4(*(device const packed_char4 *)(qp + 4u)));
                a00 += d * (dot(qa, y0a) + dot(qb, y0b));
                a01 += d * (dot(qa, y1a) + dot(qb, y1b));
                a02 += d * (dot(qa, y2a) + dot(qb, y2b));
            }
            if (r1_ok) {
                device const char *blk = w1 + boff;
                const float d = (float)(*(device const half *)blk);
                device const char *qp = blk + 2u + lane4 * 8u;
                const float4 qa = float4(char4(*(device const packed_char4 *)qp));
                const float4 qb = float4(char4(*(device const packed_char4 *)(qp + 4u)));
                a10 += d * (dot(qa, y0a) + dot(qb, y0b));
                a11 += d * (dot(qa, y1a) + dot(qb, y1b));
                a12 += d * (dot(qa, y2a) + dot(qb, y2b));
            }
        }
        a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02);
        a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12);
        if (tiisg == 0) {
            red[0][sgitg] = a00; red[1][sgitg] = a01; red[2][sgitg] = a02;
            red[3][sgitg] = a10; red[4][sgitg] = a11; red[5][sgitg] = a12;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && tiisg == 0) {
            out[row0] = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
            out[args.out_dim + row0] = (red[1][0] + red[1][1]) + (red[1][2] + red[1][3]);
            out[2u * args.out_dim + row0] = (red[2][0] + red[2][1]) + (red[2][2] + red[2][3]);
            if (r1_ok) {
                out[row0 + 1u] = (red[3][0] + red[3][1]) + (red[3][2] + red[3][3]);
                out[args.out_dim + row0 + 1u] = (red[4][0] + red[4][1]) + (red[4][2] + red[4][3]);
                out[2u * args.out_dim + row0 + 1u] = (red[5][0] + red[5][1]) + (red[5][2] + red[5][3]);
            }
        }
        return;
    }

    if (args.n_tokens == 2u) {
        device const float *x0 = x;
        device const float *x1 = x + args.in_dim;
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        for (uint b = (uint)sgitg * 8u + blk_in_sg; b < nb; b += NSG * 8u) {
            const uint xoff = b * 32u + lane4 * 8u;
            const float4 y0a = *(device const float4 *)(x0 + xoff);
            const float4 y0b = *(device const float4 *)(x0 + xoff + 4u);
            const float4 y1a = *(device const float4 *)(x1 + xoff);
            const float4 y1b = *(device const float4 *)(x1 + xoff + 4u);
            const uint64_t boff = (uint64_t)b * 34u;
            {
                device const char *blk = w0 + boff;
                const float d = (float)(*(device const half *)blk);
                device const char *qp = blk + 2u + lane4 * 8u;
                const float4 qa = float4(char4(*(device const packed_char4 *)qp));
                const float4 qb = float4(char4(*(device const packed_char4 *)(qp + 4u)));
                a00 += d * (dot(qa, y0a) + dot(qb, y0b));
                a01 += d * (dot(qa, y1a) + dot(qb, y1b));
            }
            if (r1_ok) {
                device const char *blk = w1 + boff;
                const float d = (float)(*(device const half *)blk);
                device const char *qp = blk + 2u + lane4 * 8u;
                const float4 qa = float4(char4(*(device const packed_char4 *)qp));
                const float4 qb = float4(char4(*(device const packed_char4 *)(qp + 4u)));
                a10 += d * (dot(qa, y0a) + dot(qb, y0b));
                a11 += d * (dot(qa, y1a) + dot(qb, y1b));
            }
        }
        a00 = simd_sum(a00); a01 = simd_sum(a01);
        a10 = simd_sum(a10); a11 = simd_sum(a11);
        if (tiisg == 0) {
            red[0][sgitg] = a00; red[1][sgitg] = a01;
            red[2][sgitg] = a10; red[3][sgitg] = a11;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && tiisg == 0) {
            out[row0] = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
            out[args.out_dim + row0] = (red[1][0] + red[1][1]) + (red[1][2] + red[1][3]);
            if (r1_ok) {
                out[row0 + 1u] = (red[2][0] + red[2][1]) + (red[2][2] + red[2][3]);
                out[args.out_dim + row0 + 1u] = (red[3][0] + red[3][1]) + (red[3][2] + red[3][3]);
            }
        }
        return;
    }

    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = (uint)sgitg * 8u + blk_in_sg; b < nb; b += NSG * 8u) {
        const uint xoff = b * 32u + lane4 * 8u;
        const float4 ya = *(device const float4 *)(x + xoff);
        const float4 yb = *(device const float4 *)(x + xoff + 4u);
        const uint64_t boff = (uint64_t)b * 34u;
        {
            device const char *blk = w0 + boff;
            const float d = (float)(*(device const half *)blk);
            device const char *qp = blk + 2u + lane4 * 8u;
            const float4 qa = float4(char4(*(device const packed_char4 *)qp));
            const float4 qb = float4(char4(*(device const packed_char4 *)(qp + 4u)));
            a0 += d * (dot(qa, ya) + dot(qb, yb));
        }
        if (r1_ok) {
            device const char *blk = w1 + boff;
            const float d = (float)(*(device const half *)blk);
            device const char *qp = blk + 2u + lane4 * 8u;
            const float4 qa = float4(char4(*(device const packed_char4 *)qp));
            const float4 qb = float4(char4(*(device const packed_char4 *)(qp + 4u)));
            a1 += d * (dot(qa, ya) + dot(qb, yb));
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (tiisg == 0) {
        red[0][sgitg] = a0;
        red[1][sgitg] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg == 0) {
        out[row0] = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
        if (r1_ok) out[row0 + 1u] = (red[1][0] + red[1][1]) + (red[1][2] + red[1][3]);
    }
}

/* Cooperative K-split F16 GEMV for short-output / wide-input projections
 * (such as Qwen3.8 HC down [10240, 320]) at T=1..3. NSG=4 measured faster
 * than NSG=8 on M5 Pro (2.888 vs 2.951 ms/call). */
kernel void kernel_qwen4_hc_down_f16(
        constant ds4_metal_args_qwen4_hc_down_q8 & args,
        device const half  *w,
        device const float *x,
        device float       *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr uint NSG = 4u;
    constexpr uint NR  = 2u;
    const uint row0 = tgpig.x * NR;
    if (row0 >= args.out_dim) return;
    const uint K = args.in_dim;
    const bool r1_ok = (row0 + 1u) < args.out_dim;
    device const half *w0 = w + (uint64_t)row0 * K;
    device const half *w1 = r1_ok ? (w0 + K) : w0;
    threadgroup float red[NR * 3u][NSG];

    if (args.n_tokens == 3u) {
        device const float *x0 = x, *x1 = x + K, *x2 = x + 2u * K;
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;
        for (uint k = (uint)sgitg * 256u + (uint)tiisg * 8u; k < K; k += NSG * 256u) {
            const float4 y0a = *(device const float4 *)(x0 + k), y0b = *(device const float4 *)(x0 + k + 4u);
            const float4 y1a = *(device const float4 *)(x1 + k), y1b = *(device const float4 *)(x1 + k + 4u);
            const float4 y2a = *(device const float4 *)(x2 + k), y2b = *(device const float4 *)(x2 + k + 4u);
            const float4 wa0 = float4(*(device const half4 *)(w0 + k));
            const float4 wb0 = float4(*(device const half4 *)(w0 + k + 4u));
            a00 += dot(wa0, y0a) + dot(wb0, y0b);
            a01 += dot(wa0, y1a) + dot(wb0, y1b);
            a02 += dot(wa0, y2a) + dot(wb0, y2b);
            if (r1_ok) {
                const float4 wa1 = float4(*(device const half4 *)(w1 + k));
                const float4 wb1 = float4(*(device const half4 *)(w1 + k + 4u));
                a10 += dot(wa1, y0a) + dot(wb1, y0b);
                a11 += dot(wa1, y1a) + dot(wb1, y1b);
                a12 += dot(wa1, y2a) + dot(wb1, y2b);
            }
        }
        a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02);
        a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12);
        if (tiisg == 0) {
            red[0][sgitg] = a00; red[1][sgitg] = a01; red[2][sgitg] = a02;
            red[3][sgitg] = a10; red[4][sgitg] = a11; red[5][sgitg] = a12;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && tiisg == 0) {
            out[row0] = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
            out[args.out_dim + row0] = (red[1][0] + red[1][1]) + (red[1][2] + red[1][3]);
            out[2u * args.out_dim + row0] = (red[2][0] + red[2][1]) + (red[2][2] + red[2][3]);
            if (r1_ok) {
                out[row0 + 1u] = (red[3][0] + red[3][1]) + (red[3][2] + red[3][3]);
                out[args.out_dim + row0 + 1u] = (red[4][0] + red[4][1]) + (red[4][2] + red[4][3]);
                out[2u * args.out_dim + row0 + 1u] = (red[5][0] + red[5][1]) + (red[5][2] + red[5][3]);
            }
        }
        return;
    }

    if (args.n_tokens == 2u) {
        device const float *x0 = x, *x1 = x + K;
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        for (uint k = (uint)sgitg * 256u + (uint)tiisg * 8u; k < K; k += NSG * 256u) {
            const float4 y0a = *(device const float4 *)(x0 + k), y0b = *(device const float4 *)(x0 + k + 4u);
            const float4 y1a = *(device const float4 *)(x1 + k), y1b = *(device const float4 *)(x1 + k + 4u);
            const float4 wa0 = float4(*(device const half4 *)(w0 + k));
            const float4 wb0 = float4(*(device const half4 *)(w0 + k + 4u));
            a00 += dot(wa0, y0a) + dot(wb0, y0b);
            a01 += dot(wa0, y1a) + dot(wb0, y1b);
            if (r1_ok) {
                const float4 wa1 = float4(*(device const half4 *)(w1 + k));
                const float4 wb1 = float4(*(device const half4 *)(w1 + k + 4u));
                a10 += dot(wa1, y0a) + dot(wb1, y0b);
                a11 += dot(wa1, y1a) + dot(wb1, y1b);
            }
        }
        a00 = simd_sum(a00); a01 = simd_sum(a01);
        a10 = simd_sum(a10); a11 = simd_sum(a11);
        if (tiisg == 0) {
            red[0][sgitg] = a00; red[1][sgitg] = a01;
            red[2][sgitg] = a10; red[3][sgitg] = a11;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && tiisg == 0) {
            out[row0] = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
            out[args.out_dim + row0] = (red[1][0] + red[1][1]) + (red[1][2] + red[1][3]);
            if (r1_ok) {
                out[row0 + 1u] = (red[2][0] + red[2][1]) + (red[2][2] + red[2][3]);
                out[args.out_dim + row0 + 1u] = (red[3][0] + red[3][1]) + (red[3][2] + red[3][3]);
            }
        }
        return;
    }

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = (uint)sgitg * 256u + (uint)tiisg * 8u; k < K; k += NSG * 256u) {
        const float4 ya = *(device const float4 *)(x + k), yb = *(device const float4 *)(x + k + 4u);
        const float4 wa0 = float4(*(device const half4 *)(w0 + k));
        const float4 wb0 = float4(*(device const half4 *)(w0 + k + 4u));
        a0 += dot(wa0, ya) + dot(wb0, yb);
        if (r1_ok) {
            const float4 wa1 = float4(*(device const half4 *)(w1 + k));
            const float4 wb1 = float4(*(device const half4 *)(w1 + k + 4u));
            a1 += dot(wa1, ya) + dot(wb1, yb);
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (tiisg == 0) { red[0][sgitg] = a0; red[1][sgitg] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg == 0) {
        out[row0] = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
        if (r1_ok) out[row0 + 1u] = (red[1][0] + red[1][1]) + (red[1][2] + red[1][3]);
    }
}

/* Cooperative K-split F32 GEMV for short-output projections (router [2560, 512])
 * at T=1..3. */
kernel void kernel_qwen4_router_f32(
        constant ds4_metal_args_qwen4_hc_down_q8 & args,
        device const float *w,
        device const float *x,
        device float       *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr uint NSG = 4u;
    constexpr uint NR  = 2u;
    const uint row0 = tgpig.x * NR;
    if (row0 >= args.out_dim) return;
    const uint K = args.in_dim;
    const bool r1_ok = (row0 + 1u) < args.out_dim;
    device const float *w0 = w + (uint64_t)row0 * K;
    device const float *w1 = r1_ok ? (w0 + K) : w0;
    threadgroup float red[NR * 3u][NSG];

    if (args.n_tokens == 3u) {
        device const float *x0 = x, *x1 = x + K, *x2 = x + 2u * K;
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;
        for (uint k = (uint)sgitg * 256u + (uint)tiisg * 8u; k < K; k += NSG * 256u) {
            const float4 y0a = *(device const float4 *)(x0 + k), y0b = *(device const float4 *)(x0 + k + 4u);
            const float4 y1a = *(device const float4 *)(x1 + k), y1b = *(device const float4 *)(x1 + k + 4u);
            const float4 y2a = *(device const float4 *)(x2 + k), y2b = *(device const float4 *)(x2 + k + 4u);
            const float4 wa0 = *(device const float4 *)(w0 + k), wb0 = *(device const float4 *)(w0 + k + 4u);
            a00 += dot(wa0, y0a) + dot(wb0, y0b);
            a01 += dot(wa0, y1a) + dot(wb0, y1b);
            a02 += dot(wa0, y2a) + dot(wb0, y2b);
            if (r1_ok) {
                const float4 wa1 = *(device const float4 *)(w1 + k), wb1 = *(device const float4 *)(w1 + k + 4u);
                a10 += dot(wa1, y0a) + dot(wb1, y0b);
                a11 += dot(wa1, y1a) + dot(wb1, y1b);
                a12 += dot(wa1, y2a) + dot(wb1, y2b);
            }
        }
        a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02);
        a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12);
        if (tiisg == 0) {
            red[0][sgitg] = a00; red[1][sgitg] = a01; red[2][sgitg] = a02;
            red[3][sgitg] = a10; red[4][sgitg] = a11; red[5][sgitg] = a12;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && tiisg == 0) {
            out[row0] = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
            out[args.out_dim + row0] = (red[1][0] + red[1][1]) + (red[1][2] + red[1][3]);
            out[2u * args.out_dim + row0] = (red[2][0] + red[2][1]) + (red[2][2] + red[2][3]);
            if (r1_ok) {
                out[row0 + 1u] = (red[3][0] + red[3][1]) + (red[3][2] + red[3][3]);
                out[args.out_dim + row0 + 1u] = (red[4][0] + red[4][1]) + (red[4][2] + red[4][3]);
                out[2u * args.out_dim + row0 + 1u] = (red[5][0] + red[5][1]) + (red[5][2] + red[5][3]);
            }
        }
        return;
    }

    if (args.n_tokens == 2u) {
        device const float *x0 = x, *x1 = x + K;
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        for (uint k = (uint)sgitg * 256u + (uint)tiisg * 8u; k < K; k += NSG * 256u) {
            const float4 y0a = *(device const float4 *)(x0 + k), y0b = *(device const float4 *)(x0 + k + 4u);
            const float4 y1a = *(device const float4 *)(x1 + k), y1b = *(device const float4 *)(x1 + k + 4u);
            const float4 wa0 = *(device const float4 *)(w0 + k), wb0 = *(device const float4 *)(w0 + k + 4u);
            a00 += dot(wa0, y0a) + dot(wb0, y0b);
            a01 += dot(wa0, y1a) + dot(wb0, y1b);
            if (r1_ok) {
                const float4 wa1 = *(device const float4 *)(w1 + k), wb1 = *(device const float4 *)(w1 + k + 4u);
                a10 += dot(wa1, y0a) + dot(wb1, y0b);
                a11 += dot(wa1, y1a) + dot(wb1, y1b);
            }
        }
        a00 = simd_sum(a00); a01 = simd_sum(a01);
        a10 = simd_sum(a10); a11 = simd_sum(a11);
        if (tiisg == 0) {
            red[0][sgitg] = a00; red[1][sgitg] = a01;
            red[2][sgitg] = a10; red[3][sgitg] = a11;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && tiisg == 0) {
            out[row0] = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
            out[args.out_dim + row0] = (red[1][0] + red[1][1]) + (red[1][2] + red[1][3]);
            if (r1_ok) {
                out[row0 + 1u] = (red[2][0] + red[2][1]) + (red[2][2] + red[2][3]);
                out[args.out_dim + row0 + 1u] = (red[3][0] + red[3][1]) + (red[3][2] + red[3][3]);
            }
        }
        return;
    }

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = (uint)sgitg * 256u + (uint)tiisg * 8u; k < K; k += NSG * 256u) {
        const float4 ya = *(device const float4 *)(x + k), yb = *(device const float4 *)(x + k + 4u);
        const float4 wa0 = *(device const float4 *)(w0 + k), wb0 = *(device const float4 *)(w0 + k + 4u);
        a0 += dot(wa0, ya) + dot(wb0, yb);
        if (r1_ok) {
            const float4 wa1 = *(device const float4 *)(w1 + k), wb1 = *(device const float4 *)(w1 + k + 4u);
            a1 += dot(wa1, ya) + dot(wb1, yb);
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (tiisg == 0) { red[0][sgitg] = a0; red[1][sgitg] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg == 0) {
        out[row0] = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
        if (r1_ok) out[row0 + 1u] = (red[1][0] + red[1][1]) + (red[1][2] + red[1][3]);
    }
}

struct ds4_metal_args_qwen4_hc_combine {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t pad0;
};

/* R[s][d] += 2*sigmoid(inj[s]/hc) * out[d]; the inject weights are reduced
 * once per threadgroup. */
kernel void kernel_qwen4_hc_combine(
        constant ds4_metal_args_qwen4_hc_combine & args,
        device float       *R,        /* [T][hc*E] */
        device const float *out,      /* [T][E] */
        device const float *inj,      /* [T][hc*chunks][hc] norm partials */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint d = tgpig.x * ntg.x + tid;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    threadgroup float wgt[8];
    if (tid < args.n_hc) {
        wgt[tid] = qwen4_hc_inject_weight(inj + (uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS * args.n_hc, args.n_hc, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= args.n_embd) return;
    const float o = out[(uint64_t)tok * args.n_embd + d];
    device float *r = R + (uint64_t)tok * args.n_embd * args.n_hc;
    for (uint s = 0; s < args.n_hc; s++) r[s * args.n_embd + d] += wgt[s] * o;
}

/* --- gated delta net ---------------------------------------------------- */

struct ds4_metal_args_qwen4_conv_stream {
    uint32_t n_tokens;
    uint32_t n_channels;
    uint32_t conv_kernel;   /* <= 4 */
    uint32_t apply_silu;
};

/* Depthwise causal conv over the token axis.  x holds the raw inputs for
 * all tokens and is overwritten with the (optionally silu'd) output; state
 * holds the K-1 previous raw inputs oldest first and is advanced past the
 * processed tokens.  One thread per channel, tokens sequential. */
kernel void kernel_qwen4_conv_stream(
        constant ds4_metal_args_qwen4_conv_stream & args,
        device float       *x,        /* [T][C] */
        device float       *state,    /* [K-1][C] */
        device const float *weight,   /* [C][K] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint c = tgpig.x * ntg.x + tid;
    if (c >= args.n_channels) return;
    const uint C = args.n_channels;
    const uint K = args.conv_kernel;

    float win[3];
    for (uint t = 0; t + 1 < K; t++) win[t] = state[t * C + c];
    float taps[4];
    for (uint t = 0; t < K; t++) taps[t] = weight[c * K + t];

    for (uint tok = 0; tok < args.n_tokens; tok++) {
        const float raw = x[tok * C + c];
        float acc = taps[K - 1] * raw;
        for (uint t = 0; t + 1 < K; t++) acc += taps[t] * win[t];
        for (uint t = 0; t + 2 < K; t++) win[t] = win[t + 1];
        win[K - 2] = raw;
        x[tok * C + c] = args.apply_silu ? qwen4_silu(acc) : acc;
    }
    for (uint t = 0; t + 1 < K; t++) state[t * C + c] = win[t];
}

struct ds4_metal_args_qwen4_hist_advance { uint32_t n_tokens, n_channels, n_hist, pad;     uchar row[QWEN4_TREE_ROWS];   /* which rows of x */
};

struct ds4_metal_args_qwen4_ple_conv_tree {
    uint32_t n_channels, conv_kernel, dilation, weight_f16;
    ds4_metal_qwen4_tree tree;
};

/* kernel_qwen4_ple_conv for the rows of a tree, each after its own path; the
 * history is left as it was. */
kernel void kernel_qwen4_ple_conv_tree(
        constant ds4_metal_args_qwen4_ple_conv_tree & args,
        device float       *R,          /* [T][C] */
        device const float *gated,      /* [T][C] */
        device const float *normed,     /* [T][C] */
        device const float *history,    /* [(K-1)*dil][C] */
        device const char  *weight,     /* [C][K] taps, f32 or f16 */
        uint2 p [[thread_position_in_grid]]) {
    const uint c = p.x, tok = p.y, C = args.n_channels, K = args.conv_kernel;
    const int H = (int)((K - 1) * args.dilation), depth = args.tree.depth[tok];
    float acc = 0.0f;
    for (uint i = 0; i < K; i++) {   /* the row itself first, as above */
        const uint k = i ? i - 1 : K - 1;
        const int d = depth - (int)((K - 1 - k) * args.dilation);
        const float tap = args.weight_f16 ? (float)((device const half *)weight)[c * K + k] : ((device const float *)weight)[c * K + k];
        acc += tap * (d < 0 ? history[(uint)(H + d) * C + c] : normed[args.tree.path[tok][d] * C + c]);
    }
    R[tok * C + c] += gated[tok * C + c] + qwen4_silu(acc);
}

/* next = the last n_hist rows of history followed by n_tokens rows of x. */
kernel void kernel_qwen4_hist_advance(
        constant ds4_metal_args_qwen4_hist_advance & args,
        device const float *x,
        device const float *history,
        device float       *next,
        uint2 p [[thread_position_in_grid]]) {
    const uint n4 = args.n_channels / 4, from = args.n_tokens + p.y;
    ((device float4 *)next)[p.y * n4 + p.x] = from < args.n_hist ? ((device const float4 *)history)[from * n4 + p.x]
                                                                 : ((device const float4 *)x)[args.row[from - args.n_hist] * n4 + p.x];
}

struct ds4_metal_args_qwen4_conv_stream_rows {
    uint32_t n_rows;
    uint32_t n_channels;
    uint32_t conv_kernel;
    uint32_t apply_silu;
    uint32_t state_stride;   /* floats between two slots of the history pool */
    uint32_t x_stride;       /* floats between two rows of the batch arena */
    uint32_t pad0;
    uint32_t pad1;
};

/* One decode token for every row of a batch, each against its own slot of the
 * convolution history.  Identical arithmetic to kernel_qwen4_conv_stream with
 * n_tokens = 1, so the two agree bit for bit; the rows merely share a
 * dispatch instead of taking one each. */
kernel void kernel_qwen4_conv_stream_rows(
        constant ds4_metal_args_qwen4_conv_stream_rows & args,
        device float       *x,
        device float       *state,
        device const float *weight,
        device const uint  *slots,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint c = tgpig.x * ntg.x + tid;
    const uint row = tgpig.y;
    if (c >= args.n_channels || row >= args.n_rows) return;
    const uint C = args.n_channels;
    const uint K = args.conv_kernel;

    device float *st = state + (uint64_t)slots[row] * args.state_stride;
    device float *xr = x + (uint64_t)row * args.x_stride;

    float win[3];
    for (uint t = 0; t + 1 < K; t++) win[t] = st[t * C + c];
    float taps[4];
    for (uint t = 0; t < K; t++) taps[t] = weight[c * K + t];

    const float raw = xr[c];
    float acc = taps[K - 1] * raw;
    for (uint t = 0; t + 1 < K; t++) acc += taps[t] * win[t];
    for (uint t = 0; t + 2 < K; t++) win[t] = win[t + 1];
    win[K - 2] = raw;
    xr[c] = args.apply_silu ? qwen4_silu(acc) : acc;
    for (uint t = 0; t + 1 < K; t++) st[t * C + c] = win[t];
}

/* One entry per session of a batch for the *_rows2 kernels: its recurrent
 * state and convolution history by GPU address (the caches stay private,
 * so a session's snapshot can keep swapping places with its state), its
 * first batch row and how many consecutive rows it owns (its token, then
 * its draft).  A non-zero snapshot address receives the state after the
 * first token, as the verify kernels write it. */
struct ds4_metal_qwen4_gdn_row {
    uint64_t state;
    uint64_t hist;
    uint64_t snap_state;
    uint64_t snap_hist;
    uint32_t row0;
    uint32_t n_tok;
    uint32_t pad0;
    uint32_t pad1;
};

/* kernel_qwen4_conv_stream_rows over the table: one or two tokens in order
 * per entry against its own history, the window after the first token
 * written to the entry's snapshot when it has one. */
kernel void kernel_qwen4_conv_stream_rows2(
        constant ds4_metal_args_qwen4_conv_stream_rows & args,
        device float       *x,
        device const float *weight,
        device const ds4_metal_qwen4_gdn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint c = tgpig.x * ntg.x + tid;
    const uint r = tgpig.y;
    if (c >= args.n_channels || r >= args.n_rows) return;
    const ds4_metal_qwen4_gdn_row e = rows[r];
    const uint C = args.n_channels;
    const uint K = args.conv_kernel;
    device float *st = reinterpret_cast<device float *>(e.hist);
    float win[3];
    for (uint t = 0; t + 1 < K; t++) win[t] = st[t * C + c];
    float taps[4];
    for (uint t = 0; t < K; t++) taps[t] = weight[c * K + t];
    for (uint tok = 0; tok < e.n_tok; tok++) {
        device float *xr = x + (uint64_t)(e.row0 + tok) * args.x_stride;
        const float raw = xr[c];
        float acc = taps[K - 1] * raw;
        for (uint t = 0; t + 1 < K; t++) acc += taps[t] * win[t];
        for (uint t = 0; t + 2 < K; t++) win[t] = win[t + 1];
        win[K - 2] = raw;
        xr[c] = args.apply_silu ? qwen4_silu(acc) : acc;
        if (tok == 0 && e.snap_hist) {
            device float *sh = reinterpret_cast<device float *>(e.snap_hist);
            for (uint t = 0; t + 1 < K; t++) sh[t * C + c] = win[t];
        }
    }
    for (uint t = 0; t + 1 < K; t++) st[t * C + c] = win[t];
}

#define QWEN4_CONV_BLOCK 64u
/* Only incoming block windows need a snapshot; raw rows inside each block
 * stay private to its channel thread until they have entered the window. */
kernel void kernel_qwen4_conv_halo(
        constant ds4_metal_args_qwen4_conv_stream &args,
        device const float *x, device const float *state, device float *halo,
        uint gid [[thread_position_in_grid]]) {
    const uint C = args.n_channels, H = args.conv_kernel - 1u;
    const uint blocks = 1u + (args.n_tokens - 1u) / QWEN4_CONV_BLOCK;
    if (gid >= (uint64_t)blocks * H * C) return;
    const uint block = gid / (H * C), t = gid / C % H, c = gid % C;
    halo[gid] = block == 0 ? state[t * C + c] : x[(uint64_t)(block * QWEN4_CONV_BLOCK - H + t) * C + c];
}

kernel void kernel_qwen4_conv_blocked(
        constant ds4_metal_args_qwen4_conv_stream &args,
        device float *x, device float *state, device const float *weight,
        device const float *halo,
        uint gid [[thread_position_in_grid]]) {
    const uint C = args.n_channels, K = args.conv_kernel;
    const uint c = gid % C, block = gid / C, start = block * QWEN4_CONV_BLOCK;
    if (start >= args.n_tokens) return;
    float win[3], taps[4];
    for (uint t = 0; t + 1u < K; t++) win[t] = halo[((uint64_t)block * (K - 1u) + t) * C + c];
    for (uint t = 0; t < K; t++) taps[t] = weight[c * K + t];
    const uint end = start + min(QWEN4_CONV_BLOCK, args.n_tokens - start);
    for (uint tok = start; tok < end; tok++) {
        const float raw = x[(uint64_t)tok * C + c];
        float acc = taps[K - 1u] * raw;
        for (uint t = 0; t + 1u < K; t++) acc += taps[t] * win[t];
        for (uint t = 0; t + 2u < K; t++) win[t] = win[t + 1u];
        win[K - 2u] = raw;
        x[(uint64_t)tok * C + c] = args.apply_silu ? qwen4_silu(acc) : acc;
    }
    if (end == args.n_tokens) for (uint t = 0; t + 1u < K; t++) state[t * C + c] = win[t];
}

struct ds4_metal_args_qwen4_gdn_prep {
    uint32_t n_tokens;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t head_dim;
};

/* After the conv: L2-normalize each q and k head (q also scaled by
 * 1/sqrt(D)), turn the alpha/beta projections into the decay g =
 * exp(ssm_a * softplus(a + dt_bias)) and beta = sigmoid(b).  One simdgroup
 * per (token, k-head); the v-head scalars are handled by the first head. */
kernel void kernel_qwen4_gdn_prep(
        constant ds4_metal_args_qwen4_gdn_prep & args,
        device float       *qkv,      /* [T][2*Hk*D + Hv*D], conv output, q/k normalized in place */
        device float       *a,        /* [T][Hv]: alpha in, g out */
        device float       *b,        /* [T][Hv]: b in, beta out */
        device const float *ssm_a,    /* [Hv] = -exp(A_log) */
        device const float *dt_bias,  /* [Hv] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint tok = tgpig.y;
    if (h >= args.n_k_head || tok >= args.n_tokens) return;
    const uint D = args.head_dim;
    const uint npt = D / 32;
    const uint conv_dim = 2 * args.n_k_head * D + args.n_v_head * D;
    device float *q = qkv + (uint64_t)tok * conv_dim + h * D + tiisg * npt;
    device float *k = q + args.n_k_head * D;

    float sq = 0.0f, sk = 0.0f;
    for (uint i = 0; i < npt; i++) {
        sq += q[i] * q[i];
        sk += k[i] * k[i];
    }
    sq = simd_sum(sq);
    sk = simd_sum(sk);
    const float qs = rsqrt(sq + 1e-6f) * rsqrt((float)D);
    const float ks = rsqrt(sk + 1e-6f);
    for (uint i = 0; i < npt; i++) {
        q[i] *= qs;
        k[i] *= ks;
    }
    if (h == 0) {
        device float *ga = a + (uint64_t)tok * args.n_v_head;
        device float *gb = b + (uint64_t)tok * args.n_v_head;
        for (uint j = tiisg; j < args.n_v_head; j += 32) {
            ga[j] = exp(ssm_a[j] * qwen4_softplus(ga[j] + dt_bias[j]));
            gb[j] = qwen4_sigmoid(gb[j]);
        }
    }
}

struct ds4_metal_args_qwen4_gdn_scan {
    uint32_t n_tokens;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t head_dim;
    uint32_t snap_tok;     /* copy the state after this token into snap_state (UINT32_MAX: never) */
    uint32_t snap2_tok;    /* second snapshot point for 3-row MTP verifies (UINT32_MAX: never) */
    uint32_t keep_state;   /* r4: leave state as it was (the snapshot takes the new one) */
    uint32_t no_out;       /* r4: the state only */
};

/* Sequential gated delta scan.  One simdgroup per (v-head, dv) state row;
 * lane j owns S[dk = j*npt .. +npt-1] in registers for the whole token
 * loop.  Value head h reads key head h % Hk (tiled GGUF order).  Per token:
 * S *= g, u = S k, delta = beta (v - u), S += k delta, o = S q. */
kernel void kernel_qwen4_gdn_scan(
        constant ds4_metal_args_qwen4_gdn_scan & args,
        device const float *qkv,      /* [T][2*Hk*D + Hv*D], q/k normalized */
        device const float *ga,       /* [T][Hv] decay g */
        device const float *gb,       /* [T][Hv] beta */
        device float       *state,    /* [Hv][D][D] as [dv][dk] */
        device float       *out,      /* [T][Hv*D] */
        device float       *snap_state,
        device float       *snap2_state,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint dv = tgpig.x;
    const uint h = tgpig.y;
    if (dv >= args.head_dim || h >= args.n_v_head) return;
    const uint D = args.head_dim;
    const uint npt = D / 32;
    const uint dk0 = tiisg * npt;
    const uint kh = h % args.n_k_head;
    const uint conv_dim = 2 * args.n_k_head * D + args.n_v_head * D;

    float s[4];
    device float *srow = state + ((uint64_t)h * D + dv) * D + dk0;
    device float *snaprow = snap_state + ((uint64_t)h * D + dv) * D + dk0;
    device float *snap2row = snap2_state + ((uint64_t)h * D + dv) * D + dk0;
    for (uint i = 0; i < npt; i++) s[i] = srow[i];

    for (uint tok = 0; tok < args.n_tokens; tok++) {
        device const float *q = qkv + (uint64_t)tok * conv_dim + kh * D + dk0;
        device const float *k = q + args.n_k_head * D;
        device const float *v = qkv + (uint64_t)tok * conv_dim + 2 * args.n_k_head * D + h * D;
        const float g = ga[(uint64_t)tok * args.n_v_head + h];
        const float beta = gb[(uint64_t)tok * args.n_v_head + h];

        float u = 0.0f;
        for (uint i = 0; i < npt; i++) {
            s[i] *= g;
            u += s[i] * k[i];
        }
        u = simd_sum(u);
        const float delta = (v[dv] - u) * beta;
        float o = 0.0f;
        for (uint i = 0; i < npt; i++) {
            s[i] += k[i] * delta;
            o += s[i] * q[i];
        }
        o = simd_sum(o);
        if (tiisg == 0) out[((uint64_t)tok * args.n_v_head + h) * D + dv] = o;
        if (tok == args.snap_tok) {
            for (uint i = 0; i < npt; i++) snaprow[i] = s[i];
        }
        if (tok == args.snap2_tok) {
            for (uint i = 0; i < npt; i++) snap2row[i] = s[i];
        }
    }
    for (uint i = 0; i < npt; i++) srow[i] = s[i];
}

/* Scan for head_dim 128: one simdgroup per (v-head, 4 consecutive dv
 * rows), so k/q/g/beta are loaded once per four state rows and the eight
 * reductions per token overlap.  Same math and state layout as above. */
struct ds4_metal_args_qwen4_gdn_scan_rows {
    uint32_t n_rows;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t head_dim;
    uint32_t state_stride;   /* floats between two slots of the pool */
    uint32_t qkv_stride;     /* floats between two rows of the batch arena */
    uint32_t out_stride;
    uint32_t pad0;
};

/* One decode step for every row of a batch, each against its own slot of the
 * recurrent state pool.  Same arithmetic as kernel_qwen4_gdn_scan_r4 with
 * n_tokens = 1, so the result is bit-identical to running that kernel once per
 * row; what changes is that the rows share one dispatch, which is long enough
 * to reach steady state where sixteen short ones were not.  head_dim is 128,
 * as in kernel_qwen4_gdn_scan_r4. */
kernel void kernel_qwen4_gdn_scan_rows(
        constant ds4_metal_args_qwen4_gdn_scan_rows & args,
        device const float *qkv,
        device const float *ga,
        device const float *gb,
        device float       *state,
        device float       *out,
        device const uint  *slots,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint dv0 = (tgpig.x * (ntg.x / 32) + sgitg) * 4;
    const uint h = tgpig.y;
    const uint row = tgpig.z;
    if (dv0 >= args.head_dim || h >= args.n_v_head || row >= args.n_rows) return;
    const uint D = 128, dk0 = tiisg * 4;
    const uint kh = h % args.n_k_head;

    device float *srow = state + (uint64_t)slots[row] * args.state_stride +
                         ((uint64_t)h * D + dv0) * D + dk0;
    device const float *base = qkv + (uint64_t)row * args.qkv_stride;
    const float4 q = *(device const float4 *)(base + kh * D + dk0);
    const float4 k = *(device const float4 *)(base + (args.n_k_head + kh) * D + dk0);
    const float4 v = *(device const float4 *)(base + 2 * args.n_k_head * D + h * D + dv0);
    const float g = ga[(uint64_t)row * args.n_v_head + h];
    const float beta = gb[(uint64_t)row * args.n_v_head + h];

    float4 s[4];
    for (uint r = 0; r < 4; r++) s[r] = *(device const float4 *)(srow + r * D);
    float u[4], o[4];
    for (uint r = 0; r < 4; r++) { s[r] *= g; u[r] = dot(s[r], k); }
    for (uint r = 0; r < 4; r++) u[r] = simd_sum(u[r]);
    for (uint r = 0; r < 4; r++) { s[r] += k * ((v[r] - u[r]) * beta); o[r] = dot(s[r], q); }
    for (uint r = 0; r < 4; r++) o[r] = simd_sum(o[r]);
    if (tiisg == 0) {
        *(device float4 *)(out + (uint64_t)row * args.out_stride + (uint64_t)h * D + dv0) =
            float4(o[0], o[1], o[2], o[3]);
    }
    for (uint r = 0; r < 4; r++) *(device float4 *)(srow + r * D) = s[r];
}

/* kernel_qwen4_gdn_scan_rows over the table: the per-token arithmetic of
 * kernel_qwen4_gdn_scan_r4, one or two tokens in order per entry, the
 * state after the first written to the entry's snapshot when it has one. */
kernel void kernel_qwen4_gdn_scan_rows2(
        constant ds4_metal_args_qwen4_gdn_scan_rows & args,
        device const float *qkv,
        device const float *ga,
        device const float *gb,
        device float       *out,
        device const ds4_metal_qwen4_gdn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint dv0 = (tgpig.x * (ntg.x / 32) + sgitg) * 4;
    const uint h = tgpig.y;
    const uint r = tgpig.z;
    if (dv0 >= args.head_dim || h >= args.n_v_head || r >= args.n_rows) return;
    const ds4_metal_qwen4_gdn_row e = rows[r];
    const uint D = 128, dk0 = tiisg * 4;
    const uint kh = h % args.n_k_head;
    const uint64_t at = ((uint64_t)h * D + dv0) * D + dk0;
    device float *srow = reinterpret_cast<device float *>(e.state) + at;
    float4 s[4];
    for (uint i = 0; i < 4; i++) s[i] = *(device const float4 *)(srow + i * D);
    for (uint tok = 0; tok < e.n_tok; tok++) {
        const uint row = e.row0 + tok;
        device const float *base = qkv + (uint64_t)row * args.qkv_stride;
        const float4 q = *(device const float4 *)(base + kh * D + dk0);
        const float4 k = *(device const float4 *)(base + (args.n_k_head + kh) * D + dk0);
        const float4 v = *(device const float4 *)(base + 2 * args.n_k_head * D + h * D + dv0);
        const float g = ga[(uint64_t)row * args.n_v_head + h];
        const float beta = gb[(uint64_t)row * args.n_v_head + h];
        float u[4], o[4];
        for (uint i = 0; i < 4; i++) { s[i] *= g; u[i] = dot(s[i], k); }
        for (uint i = 0; i < 4; i++) u[i] = simd_sum(u[i]);
        for (uint i = 0; i < 4; i++) { s[i] += k * ((v[i] - u[i]) * beta); o[i] = dot(s[i], q); }
        for (uint i = 0; i < 4; i++) o[i] = simd_sum(o[i]);
        if (tiisg == 0) {
            *(device float4 *)(out + (uint64_t)row * args.out_stride + (uint64_t)h * D + dv0) =
                float4(o[0], o[1], o[2], o[3]);
        }
        if (tok == 0 && e.snap_state) {
            device float *snaprow = reinterpret_cast<device float *>(e.snap_state) + at;
            for (uint i = 0; i < 4; i++) *(device float4 *)(snaprow + i * D) = s[i];
        }
    }
    for (uint i = 0; i < 4; i++) *(device float4 *)(srow + i * D) = s[i];
}

kernel void kernel_qwen4_gdn_scan_r4(
        constant ds4_metal_args_qwen4_gdn_scan & args,
        device const float *qkv,
        device const float *ga,
        device const float *gb,
        device float       *state,
        device float       *out,
        device float       *snap_state,
        device float       *snap2_state,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint dv0 = (tgpig.x * (ntg.x / 32) + sgitg) * 4;
    const uint h = tgpig.y;
    if (dv0 >= args.head_dim || h >= args.n_v_head) return;
    const uint D = 128, dk0 = tiisg * 4;
    const uint kh = h % args.n_k_head;
    const uint conv_dim = 2 * args.n_k_head * D + args.n_v_head * D;

    float4 s[4];
    device float *srow = state + ((uint64_t)h * D + dv0) * D + dk0;
    device float *snaprow = snap_state + ((uint64_t)h * D + dv0) * D + dk0;
    device float *snap2row = snap2_state + ((uint64_t)h * D + dv0) * D + dk0;
    for (uint r = 0; r < 4; r++) s[r] = *(device const float4 *)(srow + r * D);

    for (uint tok = 0; tok < args.n_tokens; tok++) {
        device const float *base = qkv + (uint64_t)tok * conv_dim;
        const float4 q = *(device const float4 *)(base + kh * D + dk0);
        const float4 k = *(device const float4 *)(base + (args.n_k_head + kh) * D + dk0);
        const float4 v = *(device const float4 *)(base + 2 * args.n_k_head * D + h * D + dv0);
        const float g = ga[(uint64_t)tok * args.n_v_head + h];
        const float beta = gb[(uint64_t)tok * args.n_v_head + h];
        float u[4], o[4];
        for (uint r = 0; r < 4; r++) { s[r] *= g; u[r] = dot(s[r], k); }
        for (uint r = 0; r < 4; r++) u[r] = simd_sum(u[r]);
        for (uint r = 0; r < 4; r++) { s[r] += k * ((v[r] - u[r]) * beta); o[r] = dot(s[r], q); }
        for (uint r = 0; r < 4; r++) o[r] = simd_sum(o[r]);
        if (tiisg == 0 && !args.no_out) {
            *(device float4 *)(out + ((uint64_t)tok * args.n_v_head + h) * D + dv0) = float4(o[0], o[1], o[2], o[3]);
        }
        if (tok == args.snap_tok) {
            for (uint r = 0; r < 4; r++) *(device float4 *)(snaprow + r * D) = s[r];
        }
        if (tok == args.snap2_tok) {
            for (uint r = 0; r < 4; r++) *(device float4 *)(snap2row + r * D) = s[r];
        }
    }
    if (args.keep_state) return;
    for (uint r = 0; r < 4; r++) *(device float4 *)(srow + r * D) = s[r];
}

struct ds4_metal_args_qwen4_gdn_out {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t head_dim;
    float    eps;
};

/* Per-head RMSNorm of the scan output, scaled by ssm_norm and gated by
 * sigmoid(z). */
kernel void kernel_qwen4_gdn_out(
        constant ds4_metal_args_qwen4_gdn_out & args,
        device float       *o,        /* [T][H*D], in place */
        device const float *z,        /* [T][H*D] */
        device const float *weight,   /* [D] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint tok = tgpig.y;
    if (h >= args.n_head || tok >= args.n_tokens) return;
    const uint D = args.head_dim;
    const uint npt = D / 32;
    const uint64_t base = ((uint64_t)tok * args.n_head + h) * D + tiisg * npt;
    float ss = 0.0f;
    for (uint i = 0; i < npt; i++) ss += o[base + i] * o[base + i];
    ss = simd_sum(ss);
    const float r = rsqrt(ss / (float)D + args.eps);
    for (uint i = 0; i < npt; i++) {
        o[base + i] = o[base + i] * r * weight[tiisg * npt + i] * qwen4_sigmoid(z[base + i]);
    }
}

struct ds4_metal_args_qwen4_gdn_spec {
    uint32_t n_past;       /* 0..8 */
    uint32_t n_k_head;
    uint32_t n_v_head;
    float    eps;
    uchar    past_row[QWEN4_TREE_ROWS];   /* the accepted rows of the past block */
    ds4_metal_qwen4_tree tree;            /* the block's 0..8 rows */
};

struct qwen4_gdn_spec_shared {
    float4 q[8][32], k[16][32], v[16][32], o[8][32];   /* k and v: the past rows' first */
    float  g[16], beta[16];
    float  of_v[8][8];   /* what row t's output takes of the v of the row d steps down its path */
};

static inline void qwen4_gdn_advance(thread float4 (&s)[4], float4 k, float4 v, float g, float beta) {
    float4 u;
    for (uint i = 0; i < 4; i++) { s[i] *= g; u[i] = dot(s[i], k); }
    u = simd_sum(u);
    for (uint i = 0; i < 4; i++) s[i] += k * ((v[i] - u[i]) * beta);
}

/* A speculative verify's recurrent layer (kernel_qwen4_conv_stream, _gdn_prep,
 * _gdn_scan_r4 and _gdn_out in one pass), each row after its path through the
 * tree.  Which of its rows are accepted is known only afterwards, so it writes
 * the state before them and leaves what they scanned in qkv, a and b: the next
 * verify takes the accepted ones as its past rows and moves the state over
 * them first.  Without rows of its own it does just that.  A row's own steps
 * are not taken on the state S but on its query: with S' = g S (I - beta k k^T)
 * + beta v k^T, S' q = S g (q - beta (k.q) k) + beta (k.q) v, back up the path.
 * A threadgroup of eight simdgroups takes one value head all the way, the steps
 * handing over in threadgroup memory.  Four taps, heads of 128. */
kernel void kernel_qwen4_gdn_spec(
        constant ds4_metal_args_qwen4_gdn_spec & args,
        device const float *x,           /* [T][C] */
        device const float *hist,        /* [3][C], before the past rows */
        device const float4 *taps,       /* [C] */
        device const float *ssm_a,       /* [Hv] */
        device const float *dt_bias,     /* [Hv] */
        device const float *state,       /* [Hv][D][D], before the past rows */
        device const float *z,           /* [T][Hv*D] */
        device const float *weight,      /* [D] */
        device float       *a,           /* [T][Hv]: alpha in, g out */
        device float       *b,           /* [T][Hv]: b in, beta out */
        device float       *qkv,         /* [T][C]: what the scan read */
        device float       *next_hist,   /* [3][C], after the past rows */
        device float       *next_state,  /* [Hv][D][D], after the past rows */
        device float       *out,         /* [T][Hv*D] */
        device const float *past_x,      /* the past block's x, [..][C] */
        device const float *past_qkv,    /* its qkv, [..][C] */
        device const float *past_g,      /* its a and b, [..][Hv] */
        device const float *past_beta,
        threadgroup qwen4_gdn_spec_shared & sh [[threadgroup(0)]],
        uint h [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constant ds4_metal_qwen4_tree &tree = args.tree;
    const uint D = 128, T = tree.n_rows, P = args.n_past, Hk = args.n_k_head, Hv = args.n_v_head;
    const uint C = (2 * Hk + Hv) * D, kh = h % Hk;
    const uint at[3] = { kh * D + lane * 4, (Hk + kh) * D + lane * 4, (2 * Hk + h) * D + lane * 4 };   /* q, k, v */
    const uint first = h < Hk ? 0u : 2u;   /* the first value head of a key head writes its q and k */
    /* the raw row i steps after the last one before the block, i <= 0 */
    const auto before = [&](int i, uint c) -> float4 {
        i += (int)P - 1;
        return *(device const float4 *)((i < 0 ? hist + (3 + i) * C : past_x + args.past_row[i] * C) + c);
    };

    if (sg < P) {   /* a row a simdgroup */
        const uint r = args.past_row[sg];
        sh.k[sg][lane] = *(device const float4 *)(past_qkv + r * C + at[1]);
        sh.v[sg][lane] = *(device const float4 *)(past_qkv + r * C + at[2]);
        if (lane == 0) {
            sh.g[sg] = past_g[r * Hv + h];
            sh.beta[sg] = past_beta[r * Hv + h];
        }
    }
    if (sg < T) {
        const int depth = tree.depth[sg];
        float4 r[3];
        for (uint i = 0; i < 3; i++) {
            float4 w[4];
            for (uint j = 0; j < 4; j++) w[j] = taps[at[i] + j];
            float4 acc = 0.0f;
            for (int t = 0; t < 4; t++) {
                const int d = depth - 3 + t;
                acc += float4(w[0][t], w[1][t], w[2][t], w[3][t]) *
                       (d < 0 ? before(d + 1, at[i]) : *(device const float4 *)(x + tree.path[sg][d] * C + at[i]));
            }
            for (uint j = 0; j < 4; j++) r[i][j] = qwen4_silu(acc[j]);
        }
        const float sq = simd_sum(dot(r[0], r[0])), sk = simd_sum(dot(r[1], r[1]));
        r[0] *= rsqrt(sq + 1e-6f) * rsqrt((float)D);
        r[1] *= rsqrt(sk + 1e-6f);
        sh.q[sg][lane] = r[0];
        sh.k[8 + sg][lane] = r[1];
        sh.v[8 + sg][lane] = r[2];
        for (uint i = first; i < 3; i++) *(device float4 *)(qkv + sg * C + at[i]) = r[i];
        if (lane == 0) {
            const uint i = sg * Hv + h;
            const float g = exp(ssm_a[h] * qwen4_softplus(a[i] + dt_bias[h])), beta = qwen4_sigmoid(b[i]);
            a[i] = sh.g[8 + sg] = g;
            b[i] = sh.beta[8 + sg] = beta;
        }
    }
    if (sg < 3)
        for (uint i = first; i < 3; i++) *(device float4 *)(next_hist + sg * C + at[i]) = before((int)sg - 2, at[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < T) {
        float4 q = sh.q[sg][lane];
        float scale = 1.0f;
        for (int d = tree.depth[sg]; d >= 0; d--) {
            const uint r = 8 + tree.path[sg][d];
            const float4 k = sh.k[r][lane];
            const float along = sh.beta[r] * simd_sum(dot(k, q));
            if (lane == 0) sh.of_v[sg][d] = scale * along;
            q -= along * k;
            scale *= sh.g[r];
        }
        sh.q[sg][lane] = q * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint dv = sg; dv < 32; dv += 8) {   /* four state rows at a time */
        const uint base = (h * D + dv * 4) * D + lane * 4;
        float4 s[4];
        for (uint i = 0; i < 4; i++) s[i] = *(device const float4 *)(state + base + i * D);
        for (uint t = 0; t < P; t++) qwen4_gdn_advance(s, sh.k[t][lane], sh.v[t][dv], sh.g[t], sh.beta[t]);
        for (uint i = 0; i < 4; i++) *(device float4 *)(next_state + base + i * D) = s[i];
        for (uint t = 0; t < T; t++) {
            const float4 q = sh.q[t][lane];
            float4 o;
            for (uint i = 0; i < 4; i++) o[i] = dot(s[i], q);
            o = simd_sum(o);
            if (lane == 0) sh.o[t][dv] = o;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < T) {
        const uint i = (sg * Hv + h) * D + lane * 4;
        float4 o = sh.o[sg][lane];
        for (uint d = 0; d <= tree.depth[sg]; d++) o += sh.of_v[sg][d] * sh.v[8 + tree.path[sg][d]][lane];
        const float4 gate = *(device const float4 *)(z + i);
        const float r = rsqrt(simd_sum(dot(o, o)) / (float)D + args.eps);
        float4 y = o * r * *(device const float4 *)(weight + lane * 4);
        for (uint j = 0; j < 4; j++) y[j] *= qwen4_sigmoid(gate[j]);
        *(device float4 *)(out + i) = y;
    }
}

/* --- PLE ---------------------------------------------------------------- */

struct ds4_metal_args_qwen4_ple_gate {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    float    eps;
};

/* Per token: grouped norms of the projected n-gram key and of the residual,
 * per-stream signed-sqrt sigmoid gate, gated value (kept raw for the
 * residual) and its grouped norm (conv input). */
kernel void kernel_qwen4_ple_gate(
        constant ds4_metal_args_qwen4_ple_gate & args,
        device const float *R,          /* [T][hc*E] */
        device const float *key,        /* [T][hc*E] raw key projection */
        device const float *value,      /* [T][E] */
        device const float *g_key,      /* [hc*E] */
        device const float *g_query,    /* [hc*E] */
        device const float *g_conv,     /* [hc*E] */
        device float       *gated,      /* [T][hc*E] */
        device float       *normed,     /* [T][hc*E] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.x;
    if (tok >= args.n_tokens) return;
    const uint E = args.n_embd;
    const uint nth = ntg.x;
    const uint nsg = nth / 32;
    threadgroup float red[3][32];

    for (uint s = 0; s < args.n_hc; s++) {
        device const float *kr = key + ((uint64_t)tok * args.n_hc + s) * E;
        device const float *rr = R + ((uint64_t)tok * args.n_hc + s) * E;
        device const float *gk = g_key + s * E;
        device const float *gq = g_query + s * E;
        float sk = 0.0f, sr = 0.0f;
        for (uint i = tid; i < E; i += nth) {
            sk += kr[i] * kr[i];
            sr += rr[i] * rr[i];
        }
        sk = simd_sum(sk);
        sr = simd_sum(sr);
        if (tiisg == 0) { red[0][sgitg] = sk; red[1][sgitg] = sr; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tk = 0.0f, tr = 0.0f;
        for (uint g = 0; g < nsg; g++) { tk += red[0][g]; tr += red[1][g]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ik = rsqrt(tk / (float)E + args.eps);
        const float ir = rsqrt(tr / (float)E + args.eps);
        float dot = 0.0f;
        for (uint i = tid; i < E; i += nth) dot += (kr[i] * ik * gk[i]) * (rr[i] * ir * gq[i]);
        dot = simd_sum(dot);
        if (tiisg == 0) red[2][sgitg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float td = 0.0f;
        for (uint g = 0; g < nsg; g++) td += red[2][g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gsc = td * rsqrt((float)E);
        const float mag = sqrt(max(fabs(gsc), 1e-6f));
        gsc = qwen4_sigmoid(gsc > 0.0f ? mag : (gsc < 0.0f ? -mag : 0.0f));

        device float *gd = gated + ((uint64_t)tok * args.n_hc + s) * E;
        device const float *val = value + (uint64_t)tok * E;
        float sg = 0.0f;
        for (uint i = tid; i < E; i += nth) {
            const float v = gsc * val[i];
            gd[i] = v;
            sg += v * v;
        }
        sg = simd_sum(sg);
        if (tiisg == 0) red[0][sgitg] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tg = 0.0f;
        for (uint g = 0; g < nsg; g++) tg += red[0][g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ig = rsqrt(tg / (float)E + args.eps);
        device float *nd = normed + ((uint64_t)tok * args.n_hc + s) * E;
        device const float *gc = g_conv + s * E;
        for (uint i = tid; i < E; i += nth) nd[i] = gd[i] * ig * gc[i];
    }
}

struct ds4_metal_args_qwen4_ple_conv {
    uint32_t n_tokens;
    uint32_t n_channels;
    uint32_t conv_kernel;
    uint32_t dilation;
    uint32_t weight_f16;   /* taps stored as half */
    uint32_t snap_tok;     /* copy the history after this token into snap_history */
    uint32_t snap2_tok;    /* second snapshot point for 3-row MTP verifies */
    uint32_t pad0;
};

/* R += gated + silu(dilated depthwise conv of normed).  history holds the
 * (K-1)*dilation previous normed rows oldest first and is advanced.  One
 * thread per channel, tokens sequential. */
kernel void kernel_qwen4_ple_conv(
        constant ds4_metal_args_qwen4_ple_conv & args,
        device float       *R,          /* [T][C] */
        device const float *gated,      /* [T][C] */
        device const float *normed,     /* [T][C] */
        device float       *history,    /* [(K-1)*dil][C] */
        device const char  *weight,     /* [C][K] taps, f32 or f16 */
        device float       *snap_history,
        device float       *snap2_history,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint c = tgpig.x * ntg.x + tid;
    if (c >= args.n_channels) return;
    const uint C = args.n_channels;
    const uint K = args.conv_kernel;
    const uint dil = args.dilation;
    const uint H = (K - 1) * dil;   /* <= 9 */

    float hist[9];
    for (uint t = 0; t < H; t++) hist[t] = history[t * C + c];
    float taps[4];
    for (uint t = 0; t < K; t++) taps[t] = (args.weight_f16 ? (float)((device const half *)weight)[c * K + t] : ((device const float *)weight)[c * K + t]);

    for (uint tok = 0; tok < args.n_tokens; tok++) {
        const float cur = normed[tok * C + c];
        float acc = taps[K - 1] * cur;
        for (uint k = 0; k + 1 < K; k++) acc += taps[k] * hist[H - (K - 1 - k) * dil];
        for (uint t = 0; t + 1 < H; t++) hist[t] = hist[t + 1];
        hist[H - 1] = cur;
        R[tok * C + c] += gated[tok * C + c] + qwen4_silu(acc);
        if (tok == args.snap_tok) {
            for (uint t = 0; t < H; t++) snap_history[t * C + c] = hist[t];
        }
        if (tok == args.snap2_tok) {
            for (uint t = 0; t < H; t++) snap2_history[t * C + c] = hist[t];
        }
    }
    for (uint t = 0; t < H; t++) history[t * C + c] = hist[t];
}

/* --- router ------------------------------------------------------------- */

struct ds4_metal_args_qwen4_router {
    uint32_t n_tokens;
    uint32_t n_expert;
    uint32_t n_used;
    uint32_t gate_type;    /* shared-expert gate row type; in_dim 0 disables */
    uint32_t in_dim;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

#define QWEN4_ROUTER_MAX_EXPERT 512
#define QWEN4_ROUTER_MAX_USED 16
#define QWEN4_ROUTER_LANE_MAX 2      /* experts per lane: 512 / (8 simdgroups * 32) */

/* softmax over the router logits, top-k by probability (lower index wins
 * ties), renormalized weights, plus the shared expert's gate logit (one row
 * dotted with x).  One 256-thread threadgroup per token; every lane keeps
 * its LANE_MAX logits in registers, each simdgroup ranks its own experts by
 * repeated simd argmax and simdgroup 0 merges the candidates. */
kernel void kernel_qwen4_router_topk(
        constant ds4_metal_args_qwen4_router & args,
        device const float *logits,     /* [T][n_expert] */
        device int32_t     *selected,   /* [T][n_used] */
        device float       *weights,    /* [T][n_used] */
        device const float *x,          /* [T][in_dim] */
        device const char  *w_gate,     /* [in_dim] shared gate row */
        device float       *shared_gate,/* [T] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.x;
    if (tok >= args.n_tokens) return;
    const uint NE = args.n_expert;
    const uint nth = ntg.x;
    const uint nsg = nth / 32;
    threadgroup float redf[32];
    threadgroup float redg[32];
    threadgroup float cand_v[8 * QWEN4_ROUTER_MAX_USED];
    threadgroup int cand_i[8 * QWEN4_ROUTER_MAX_USED];
    device const float *lg = logits + (uint64_t)tok * NE;
    /* shared gate logit: f32 rows as float4 over the whole threadgroup, other
     * types through the generic row dot on the last simdgroup */
    float gpart = 0.0f;
    if (args.in_dim && args.gate_type == 0 && (args.in_dim % 4) == 0) {
        device const float4 *w4 = (device const float4 *)w_gate;
        device const float4 *x4 = (device const float4 *)(x + (uint64_t)tok * args.in_dim);
        const uint n4 = args.in_dim / 4;
        float4 acc4 = 0.0f;
        for (uint i = tid; i < n4; i += nth) acc4 += w4[i] * x4[i];
        gpart = acc4.x + acc4.y + acc4.z + acc4.w;
        gpart = simd_sum(gpart);
    } else if (args.in_dim && sgitg == nsg - 1) {
        gpart = qwen4_row_dot(w_gate, x + (uint64_t)tok * args.in_dim, args.gate_type, args.in_dim, tiisg, false);
    }
    if (args.in_dim && tiisg == 0) redg[sgitg] = gpart;

    /* lane-owned logits: e = sgitg*32 + tiisg + 32*nsg*k */
    float mine[QWEN4_ROUTER_LANE_MAX];
    float mx = -3.0e38f;
    for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) {
        const uint e = (uint)sgitg * 32 + tiisg + 32 * nsg * k;
        const float raw = e < NE ? lg[e] : -3.0e38f;
        /* A single non-finite logit poisons the whole token: exp(raw - mx)
         * turns every lane NaN, so no candidate ever beats the -1.0f seed in
         * the ranking below and selected[] is written as the 0x7fffffff
         * sentinel, routing the token to no expert. max() hides it (fmax
         * drops the NaN) while the value stays in mine[], so the poison has
         * to be removed here. A non-finite logit means "no opinion", which is
         * what the out-of-range sentinel already means. */
        mine[k] = isfinite(raw) ? raw : -3.0e38f;
        mx = max(mx, mine[k]);
    }
    mx = simd_max(mx);
    if (tiisg == 0) redf[sgitg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = redf[0];
    for (uint g = 1; g < nsg; g++) mx = max(mx, redf[g]);
    if (args.in_dim && tid == 0) {
        float gl = 0.0f;
        for (uint g = 0; g < nsg; g++) gl += redg[g];
        shared_gate[tok] = gl;
    }
    float sum = 0.0f;
    for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) {
        const uint e = (uint)sgitg * 32 + tiisg + 32 * nsg * k;
        mine[k] = e < NE ? exp(mine[k] - mx) : -1.0f;
        if (e < NE) sum += mine[k];
    }
    sum = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) redf[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
    for (uint g = 0; g < nsg; g++) sum += redf[g];
    const float inv = 1.0f / sum;
    for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) if (mine[k] >= 0.0f) mine[k] *= inv;

    /* local ranking per simdgroup */
    for (uint r = 0; r < args.n_used; r++) {
        float bv = -1.0f;
        int bi = 0x7fffffff;
        for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) {
            if (mine[k] > bv) { bv = mine[k]; bi = (int)((uint)sgitg * 32 + tiisg + 32 * nsg * k); }
        }
        for (uint off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (tiisg == 0) { cand_v[sgitg * args.n_used + r] = bv; cand_i[sgitg * args.n_used + r] = bi; }
        for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) {
            if ((int)((uint)sgitg * 32 + tiisg + 32 * nsg * k) == bi) mine[k] = -1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        const uint n_cand = nsg * args.n_used;
        float cv[4];
        int ci[4];
        for (uint j = 0; j < 4; j++) {
            const uint c = tiisg + 32 * j;
            cv[j] = c < n_cand ? cand_v[c] : -1.0f;
            ci[j] = c < n_cand ? cand_i[c] : 0x7fffffff;
        }
        float wsum = 0.0f;
        for (uint r = 0; r < args.n_used; r++) {
            float bv = -1.0f;
            int bi = 0x7fffffff;
            for (uint j = 0; j < 4; j++) {
                if (cv[j] > bv || (cv[j] == bv && ci[j] < bi)) { bv = cv[j]; bi = ci[j]; }
            }
            for (uint off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const int oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            for (uint j = 0; j < 4; j++) if (ci[j] == bi) cv[j] = -1.0f;
            if (tiisg == 0) {
                selected[(uint64_t)tok * args.n_used + r] = bi;
                weights[(uint64_t)tok * args.n_used + r] = bv;
            }
            wsum += bv;
        }
        if (tiisg < args.n_used) weights[(uint64_t)tok * args.n_used + tiisg] /= wsum;
    }
}

/* --- gated GQA attention + QSA indexer ---------------------------------- */

struct ds4_metal_args_qwen4_attn_prep {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t n_rot;
    uint32_t n_idx_head;
    uint32_t idx_dim;
    uint32_t pos0;
    uint32_t cache_cap;
    float    rope_base;
    float    eps;
    uint32_t fp8;              /* 1: write E4M3 bytes + per-64-block scale to *_fp8/*_scale */
    float    rope_mscale;      /* YaRN magnitude scale on cos/sin (1 without) */
    float    rope_freq[32];    /* per-pair inverse frequencies (YaRN-adjusted) */
    uint32_t ik_ring;          /* raw indexer key rows kept (pos % ik_ring); 0: one per position */
    uint32_t kv_simq;          /* research: fake-quantize K/V to (kv_simq & 15) bits before the FP8
                                * store; bit 8 rotates each 64-block by a Hadamard first */
};

/* SCALE-3 KV research: quantize-dequantize this lane's 8 values of a 64-wide
 * block (8 lanes x 8) to `bits` signed levels with a per-block absmax scale,
 * optionally inside a 64-point Walsh-Hadamard rotation (8-point in-lane times
 * 8-point across the block's lanes, orthonormal). The result is what a packed
 * low-bit cache would return, so the FP8 store after it measures that quality. */
static inline void qwen4_wht8_lane(thread float *x) {
    for (uint h = 1; h < 8; h <<= 1)
        for (uint i = 0; i < 8; i++)
            if ((i & h) == 0) { const float a = x[i], b = x[i + h]; x[i] = a + b; x[i + h] = a - b; }
}
static inline void qwen4_wht64_block(thread float *x, ushort tiisg) {
    qwen4_wht8_lane(x);
    for (ushort o = 1; o < 8; o <<= 1) {
        for (uint i = 0; i < 8; i++) {
            const float p = simd_shuffle_xor(x[i], o);
            x[i] = (tiisg & o) ? (p - x[i]) : (x[i] + p);
        }
    }
    for (uint i = 0; i < 8; i++) x[i] *= 0.125f;
}
static inline void qwen4_kv_simq(thread float *x, uint mode, ushort tiisg) {
    const uint bits = mode & 15u;
    const bool rot = (mode & 256u) != 0u;
    if (rot) qwen4_wht64_block(x, tiisg);
    float a = 0.0f;
    for (uint i = 0; i < 8; i++) a = max(a, abs(x[i]));
    for (ushort o = 1; o < 8; o <<= 1) a = max(a, simd_shuffle_xor(a, o));
    const float L = (float)((1u << (bits - 1u)) - 1u);
    const float s = a > 0.0f ? a / L : 1.0f;
    for (uint i = 0; i < 8; i++) x[i] = clamp(rint(x[i] / s), -L, L) * s;
    if (rot) qwen4_wht64_block(x, tiisg);
}

/* Interleaved multimodal NeoX rope: pair i takes the (t, h, w) position
 * component i % 3.  Text tokens carry one position in all three lanes. */
static inline void qwen4_rope_neox(thread float *x, uint n_rot, uint4 p3, constant float *freq, float mscale) {
    const uint nh = n_rot / 2;
    for (uint i = 0; i < nh; i++) {
        const uint m = i % 3;
        const uint pos = m == 0 ? p3.x : (m == 1 ? p3.y : p3.z);
        const float theta = (float)pos * freq[i];
        const float c = cos(theta) * mscale, s = sin(theta) * mscale;
        const float x0 = x[i], x1 = x[i + nh];
        x[i] = x0 * c - x1 * s;
        x[i + nh] = x0 * s + x1 * c;
    }
}

/* One row of a decode batch for the *_rows attention kernels.  The caches
 * stay per session, so a row reaches its own through GPU addresses instead
 * of bound buffers; its transients are row r of the batch arena. */
struct ds4_metal_qwen4_attn_row {
    uint64_t k_cache;      /* [cap][Hkv*D] half (or E4M3 bytes aliased when fp8) */
    uint64_t v_cache;      /* [cap][Hkv*D] half (or E4M3 bytes aliased when fp8) */
    uint64_t ik_cache;     /* [cap][Di] float */
    uint64_t block_key;    /* [n_block_cap][Di] half */
    uint64_t pos3;         /* [cap] uint4 rope positions */
    uint64_t k_cache_fp8;  /* [cap][Hkv*D] E4M3 bytes (fp8 only) */
    uint64_t v_cache_fp8;  /* [cap][Hkv*D] E4M3 bytes (fp8 only) */
    uint64_t k_scale;      /* [cap][Hkv][D/64] per-block scale (fp8 only) */
    uint64_t v_scale;      /* [cap][Hkv][D/64] per-block scale (fp8 only) */
    uint32_t pos;          /* the row's token position */
    uint32_t n_blocks;     /* complete indexer blocks at pos: (pos + 1) / ratio */
    uint32_t use_sel;      /* 1: block-sparse attention, 0: dense over 0..pos */
    uint32_t fp8;          /* 1: K/V are E4M3 bytes with per-64-block scale */
};

/* Per (token, head) simdgroup: RMSNorm + NeoX rope of one query head (from
 * the [q|gate] interleaved projection, gate copied out raw), of one kv head
 * (written to the f16 cache at pos0+tok) or of one indexer query head; the
 * raw indexer key is copied to its cache.  Heads are enumerated
 * q(0..H-1), k(H..H+Hkv-1), iq(H+Hkv..+Hi-1), ik(last). */
static inline void qwen4_attn_prep_slot(
        constant ds4_metal_args_qwen4_attn_prep &args, uint slot, uint tok, uint pos, uint4 p3,
        device const float *qg, device const float *kproj, device const float *vproj,
        device const float *iq, device const float *ik,
        device const float *g_q, device const float *g_k, device const float *g_iq,
        device float *q_out, device float *gate_out, device half *k_cache, device half *v_cache,
        device float *iq_out, device float *ik_cache,
        device uchar *k_cache_fp8, device uchar *v_cache_fp8, device half *k_scale, device half *v_scale,
        threadgroup float *row, ushort tiisg) {
    const uint H = args.n_head, Hkv = args.n_head_kv, D = args.head_dim;
    const uint Hi = args.n_idx_head, Di = args.idx_dim;
    float v[8];   /* D/32 <= 8 */
    float tmp[64];

    if (slot < H) {
        const uint npt = D / 32;
        device const float *src = qg + ((uint64_t)tok * H + slot) * 2 * D;
        float ss = 0.0f;
        for (uint i = 0; i < npt; i++) { v[i] = src[tiisg * npt + i]; ss += v[i] * v[i]; }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / (float)D + args.eps);
        for (uint i = 0; i < npt; i++) v[i] = v[i] * r * g_q[tiisg * npt + i];
        /* rope needs the pairs (i, i+n_rot/2): stage through threadgroup memory */
        for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            for (uint i = 0; i < args.n_rot; i++) tmp[i] = row[i];
            qwen4_rope_neox(tmp, args.n_rot, p3, args.rope_freq, args.rope_mscale);
            for (uint i = 0; i < args.n_rot; i++) row[i] = tmp[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device float *dq = q_out + ((uint64_t)tok * H + slot) * D;
        device float *dg = gate_out + ((uint64_t)tok * H + slot) * D;
        for (uint i = 0; i < npt; i++) {
            dq[tiisg * npt + i] = row[tiisg * npt + i];
            dg[tiisg * npt + i] = src[D + tiisg * npt + i];
        }
        return;
    }
    if (slot < H + Hkv) {
        const uint h = slot - H;
        const uint npt = D / 32;
        device const float *src = kproj + ((uint64_t)tok * Hkv + h) * D;
        device const float *vs = vproj + ((uint64_t)tok * Hkv + h) * D;
        float ss = 0.0f;
        for (uint i = 0; i < npt; i++) { v[i] = src[tiisg * npt + i]; ss += v[i] * v[i]; }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / (float)D + args.eps);
        for (uint i = 0; i < npt; i++) v[i] = v[i] * r * g_k[tiisg * npt + i];
        for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            for (uint i = 0; i < args.n_rot; i++) tmp[i] = row[i];
            qwen4_rope_neox(tmp, args.n_rot, p3, args.rope_freq, args.rope_mscale);
            for (uint i = 0; i < args.n_rot; i++) row[i] = tmp[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (args.fp8) {
            /* E4M3 byte-pack, per-64-block power-of-2 scale (mirrors the CPU
             * reference): block blk=tiisg>>3 spans this lane's 8 elems over 8
             * lanes; reduce block absmax across those 8 lanes. */
            const uint blk = tiisg >> 3;
            float kx[8], vx[8];
            for (uint i = 0; i < npt; i++) { kx[i] = row[tiisg * npt + i]; vx[i] = vs[tiisg * npt + i]; }
            if (args.kv_simq != 0u && npt == 8u) {
                qwen4_kv_simq(kx, args.kv_simq, tiisg);
                qwen4_kv_simq(vx, args.kv_simq, tiisg);
            }
            float ka = 0.0f, va = 0.0f;
            for (uint i = 0; i < npt; i++) {
                ka = max(ka, abs(kx[i]));
                va = max(va, abs(vx[i]));
            }
            for (ushort o = 1; o < 8; o <<= 1) {
                ka = max(ka, simd_shuffle_xor(ka, o));
                va = max(va, simd_shuffle_xor(va, o));
            }
            ka = max(ka, 1.0e-4f);
            va = max(va, 1.0e-4f);
            if (args.fp8 == 2u && npt == 8u) {
                /* 4-bit KV: this lane's 8 elems as 8 nibbles of one word, signed
                 * levels -7..7 (+8) on a per-64-block absmax/7 fp16 scale. */
                const half ksh = (half)(ka / 7.0f), vsh = (half)(va / 7.0f);
                const float ksq = (float)ksh, vsq = (float)vsh;
                uint kw = 0u, vw = 0u;
                for (uint i = 0; i < 8u; i++) {
                    kw |= (uint)(clamp(rint(kx[i] / ksq), -7.0f, 7.0f) + 8.0f) << (4u * i);
                    vw |= (uint)(clamp(rint(vx[i] / vsq), -7.0f, 7.0f) + 8.0f) << (4u * i);
                }
                reinterpret_cast<device uint *>(k_cache_fp8)[((uint64_t)pos * Hkv + h) * (D / 8u) + tiisg] = kw;
                reinterpret_cast<device uint *>(v_cache_fp8)[((uint64_t)pos * Hkv + h) * (D / 8u) + tiisg] = vw;
                if ((tiisg & 7u) == 0u) {
                    k_scale[((uint64_t)pos * Hkv + h) * (D / 64u) + blk] = ksh;
                    v_scale[((uint64_t)pos * Hkv + h) * (D / 64u) + blk] = vsh;
                }
                return;
            }
            const float ks  = exp2(ceil(log2(ka  / 448.0f)));
            const float vsc = exp2(ceil(log2(va  / 448.0f)));
            device uchar *dkf = k_cache_fp8 + ((uint64_t)pos * Hkv + h) * D;
            device uchar *dvf = v_cache_fp8 + ((uint64_t)pos * Hkv + h) * D;
            for (uint i = 0; i < npt; i++) {
                dkf[tiisg * npt + i] = dsv4_e4m3fn_encode(clamp(kx[i] / ks,  -448.0f, 448.0f));
                dvf[tiisg * npt + i] = dsv4_e4m3fn_encode(clamp(vx[i] / vsc, -448.0f, 448.0f));
            }
            if ((tiisg & 7u) == 0u) {
                k_scale[((uint64_t)pos * Hkv + h) * (D / 64u) + blk] = (half)ks;
                v_scale[((uint64_t)pos * Hkv + h) * (D / 64u) + blk] = (half)vsc;
            }
            return;
        }
        device half *dk = k_cache + ((uint64_t)pos * Hkv + h) * D;
        device half *dv = v_cache + ((uint64_t)pos * Hkv + h) * D;
        for (uint i = 0; i < npt; i++) {
            dk[tiisg * npt + i] = (half)row[tiisg * npt + i];
            dv[tiisg * npt + i] = (half)vs[tiisg * npt + i];
        }
        return;
    }
    if (slot < H + Hkv + Hi) {
        const uint h = slot - H - Hkv;
        const uint npt = Di / 32;
        device const float *src = iq + ((uint64_t)tok * Hi + h) * Di;
        float ss = 0.0f;
        for (uint i = 0; i < npt; i++) { v[i] = src[tiisg * npt + i]; ss += v[i] * v[i]; }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / (float)Di + args.eps);
        for (uint i = 0; i < npt; i++) v[i] = v[i] * r * g_iq[tiisg * npt + i];
        for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            for (uint i = 0; i < args.n_rot; i++) tmp[i] = row[i];
            qwen4_rope_neox(tmp, args.n_rot, p3, args.rope_freq, args.rope_mscale);
            for (uint i = 0; i < args.n_rot; i++) row[i] = tmp[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device float *dq = iq_out + ((uint64_t)tok * Hi + h) * Di;
        for (uint i = 0; i < npt; i++) dq[tiisg * npt + i] = row[tiisg * npt + i];
        return;
    }
    {
        const uint npt = Di / 32;
        device const float *src = ik + (uint64_t)tok * Di;
        device float *dst = ik_cache + (uint64_t)(args.ik_ring ? pos % args.ik_ring : pos) * Di;
        for (uint i = 0; i < npt; i++) dst[tiisg * npt + i] = src[tiisg * npt + i];
    }
}

kernel void kernel_qwen4_attn_prep(
        constant ds4_metal_args_qwen4_attn_prep & args,
        device const float *qg,        /* [T][H*2*D] */
        device const float *kproj,     /* [T][Hkv*D] */
        device const float *vproj,     /* [T][Hkv*D] */
        device const float *iq,        /* [T][Hi*Di] */
        device const float *ik,        /* [T][Di] */
        device const float *g_q,       /* [D] */
        device const float *g_k,       /* [D] */
        device const float *g_iq,      /* [Di] */
        device float       *q_out,     /* [T][H*D] */
        device float       *gate_out,  /* [T][H*D] */
        device half        *k_cache,   /* [cap][Hkv*D] */
        device half        *v_cache,   /* [cap][Hkv*D] */
        device float       *iq_out,    /* [T][Hi*Di] */
        device float       *ik_cache,  /* [cap][Di] raw */
        device const uint4 *pos3,      /* [cap] rope positions (t, h, w) */
        device uchar       *k_cache_fp8,/* [cap][Hkv*D] E4M3 bytes (fp8 only) */
        device uchar       *v_cache_fp8,/* [cap][Hkv*D] E4M3 bytes (fp8 only) */
        device half        *k_scale,    /* [cap][Hkv][D/64] per-block scale (fp8 only) */
        device half        *v_scale,    /* [cap][Hkv][D/64] per-block scale (fp8 only) */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {

    const uint slot = tgpig.x;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    const uint pos = args.pos0 + tok;
    threadgroup float row[576];
    qwen4_attn_prep_slot(args, slot, tok, pos, pos3[pos], qg, kproj, vproj, iq, ik, g_q, g_k, g_iq,
                         q_out, gate_out, k_cache, v_cache, iq_out, ik_cache,
                         k_cache_fp8, v_cache_fp8, k_scale, v_scale, row, tiisg);
}

/* The same per (row, head) work for a decode batch: row r's projections and
 * outputs are row r of the batch transients, its caches and position come
 * from its table entry.  n_tokens counts the rows. */
kernel void kernel_qwen4_attn_prep_rows(
        constant ds4_metal_args_qwen4_attn_prep & args,
        device const float *qg,        /* [R][H*2*D] */
        device const float *kproj,     /* [R][Hkv*D] */
        device const float *vproj,     /* [R][Hkv*D] */
        device const float *iq,        /* [R][Hi*Di] */
        device const float *ik,        /* [R][Di] */
        device const float *g_q,
        device const float *g_k,
        device const float *g_iq,
        device float       *q_out,     /* [R][H*D] */
        device float       *gate_out,  /* [R][H*D] */
        device float       *iq_out,    /* [R][Hi*Di] */
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint r = tgpig.y;
    if (r >= args.n_tokens) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    threadgroup float row[576];
    qwen4_attn_prep_slot(args, tgpig.x, r, e.pos, reinterpret_cast<device const uint4 *>(e.pos3)[e.pos],
                         qg, kproj, vproj, iq, ik, g_q, g_k, g_iq, q_out, gate_out,
                         reinterpret_cast<device half *>(e.k_cache), reinterpret_cast<device half *>(e.v_cache),
                         iq_out, reinterpret_cast<device float *>(e.ik_cache),
                         reinterpret_cast<device uchar *>(e.k_cache_fp8), reinterpret_cast<device uchar *>(e.v_cache_fp8),
                         reinterpret_cast<device half *>(e.k_scale), reinterpret_cast<device half *>(e.v_scale),
                         row, tiisg);
}

struct ds4_metal_args_qwen4_idx_block {
    uint32_t block0;      /* first block to (re)build */
    uint32_t n_blocks;
    uint32_t ratio;
    uint32_t idx_dim;
    uint32_t n_rot;
    float    rope_base;
    float    eps;
    uint32_t ik_ring;     /* raw indexer key rows kept (pos % ik_ring); 0: one per position */
    float    rope_mscale;
    float    rope_freq[32];
};

struct ds4_metal_args_qwen4_idx_block_tree {
    ds4_metal_args_qwen4_idx_block one;
    uint32_t pos0, pad;
    ds4_metal_qwen4_tree tree;
};

/* Block key b: mean of its ratio raw indexer keys, RMSNorm (gamma), NeoX
 * rope at the block's first token position.  One simdgroup per block. */
/* b: the key's place; slot(t): where the block's token t lies in the cache. */
template <typename F>
static inline void qwen4_idx_block_key_at(
        constant ds4_metal_args_qwen4_idx_block &args, uint b, F slot,
        device const float *ik_cache, device const float *g_ik, device const uint4 *pos3,
        device half *block_key, threadgroup float *row, ushort tiisg) {
    const uint Di = args.idx_dim;
    const uint npt = Di / 32;
    float v[4];
    float tmp[64];
    for (uint i = 0; i < npt; i++) {
        float acc = 0.0f;
        for (uint t = 0; t < args.ratio; t++) {
            const uint key = slot(t);
            acc += ik_cache[(uint64_t)(args.ik_ring ? key % args.ik_ring : key) * Di + tiisg * npt + i];
        }
        v[i] = acc / (float)args.ratio;
    }
    float ss = 0.0f;
    for (uint i = 0; i < npt; i++) ss += v[i] * v[i];
    ss = simd_sum(ss);
    const float r = rsqrt(ss / (float)Di + args.eps);
    for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i] * r * g_ik[tiisg * npt + i];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        for (uint i = 0; i < args.n_rot; i++) tmp[i] = row[i];
        qwen4_rope_neox(tmp, args.n_rot, pos3[slot(0)], args.rope_freq, args.rope_mscale);
        for (uint i = 0; i < args.n_rot; i++) row[i] = tmp[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device half *dst = block_key + (uint64_t)b * Di;
    for (uint i = 0; i < npt; i++) dst[tiisg * npt + i] = (half)row[tiisg * npt + i];
}

static inline void qwen4_idx_block_key_one(
        constant ds4_metal_args_qwen4_idx_block &args, uint b,
        device const float *ik_cache, device const float *g_ik, device const uint4 *pos3,
        device half *block_key, threadgroup float *row, ushort tiisg) {
    const uint first = b * args.ratio;
    qwen4_idx_block_key_at(args, b, [first](uint t) { return first + t; }, ik_cache, g_ik, pos3, block_key, row, tiisg);
}

/* The blocks that end at a tree's rows, one after the other from block0 on. */
kernel void kernel_qwen4_idx_block_key_tree(
        constant ds4_metal_args_qwen4_idx_block_tree & args,
        device const float *ik_cache,   /* [cap][Di] */
        device const float *g_ik,       /* [Di] */
        device const uint4 *pos3,       /* [cap] */
        device half        *block_key,  /* [n_blocks_cap][Di] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (tgpig.x >= args.tree.n_blocks) return;
    threadgroup float buf[128];
    const uint row = args.tree.block_row[tgpig.x], pos0 = args.pos0, first = pos0 + args.tree.depth[row] + 1 - args.one.ratio;
    constant ds4_metal_qwen4_tree &tree = args.tree;
    qwen4_idx_block_key_at(args.one, args.one.block0 + tgpig.x,
                           [&tree, row, pos0, first](uint t) { return qwen4_tree_slot(tree, pos0, row, first + t); },
                           ik_cache, g_ik, pos3, block_key, buf, tiisg);
}

kernel void kernel_qwen4_idx_block_key(
        constant ds4_metal_args_qwen4_idx_block & args,
        device const float *ik_cache,   /* [cap][Di] */
        device const float *g_ik,       /* [Di] */
        device const uint4 *pos3,       /* [cap] */
        device half        *block_key,  /* [n_blocks_cap][Di] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (tgpig.x >= args.n_blocks) return;
    threadgroup float row[128];
    qwen4_idx_block_key_one(args, args.block0 + tgpig.x, ik_cache, g_ik, pos3, block_key, row, tiisg);
}

/* Decode batch: a row whose position ends a block completes that block's
 * key in its own cache; the others have nothing to do.  n_blocks counts the
 * rows. */
kernel void kernel_qwen4_idx_block_key_rows(
        constant ds4_metal_args_qwen4_idx_block & args,
        device const float *g_ik,       /* [Di] */
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    if (tgpig.x >= args.n_blocks) return;
    const ds4_metal_qwen4_attn_row e = rows[tgpig.x];
    if ((e.pos + 1u) % args.ratio != 0u) return;
    threadgroup float row[128];
    qwen4_idx_block_key_one(args, e.pos / args.ratio, reinterpret_cast<device const float *>(e.ik_cache), g_ik,
                            reinterpret_cast<device const uint4 *>(e.pos3),
                            reinterpret_cast<device half *>(e.block_key), row, tiisg);
}

struct ds4_metal_args_qwen4_idx_score {
    uint32_t n_tokens;
    uint32_t n_blocks;    /* scored per token: blocks < n_visible(tok) */
    uint32_t n_idx_head;
    uint32_t idx_dim;
    uint32_t pos0;
    uint32_t ratio;
    uint32_t tree;        /* rows of a token tree: they see every block before pos0 */
    uint32_t pad1;
    uint32_t seen[QWEN4_TREE_ROWS];   /* and those of the tree's own on their path, a bit each */
};

static inline bool qwen4_idx_visible(constant ds4_metal_args_qwen4_idx_score &args, uint tok, uint b) {
    const uint first = args.pos0 / args.ratio;
    if (args.tree) return b < first || (args.seen[tok] >> (b - first) & 1u) != 0u;
    return b < (args.pos0 + tok + 1) / args.ratio;
}

/* score[tok][b] = sum over indexer heads of relu(q_h . key_b); blocks not
 * yet complete for the token's position score -inf.  One lane per block. */
kernel void kernel_qwen4_idx_score(
        constant ds4_metal_args_qwen4_idx_score & args,
        device const float *iq,          /* [T][Hi*Di] */
        device const half  *block_key,   /* [n_blocks][Di] */
        device float       *score,       /* [T][n_blocks] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint b = tgpig.x * ntg.x + tid;
    const uint tok = tgpig.y;
    if (b >= args.n_blocks || tok >= args.n_tokens) return;
    const uint Di = args.idx_dim;
    if (!qwen4_idx_visible(args, tok, b)) {
        score[(uint64_t)tok * args.n_blocks + b] = -3.0e38f;
        return;
    }
    device const half *key = block_key + (uint64_t)b * Di;
    device const float *q = iq + (uint64_t)tok * args.n_idx_head * Di;
    float sum = 0.0f;
    for (uint h = 0; h < args.n_idx_head; h++) {
        float dot = 0.0f;
        for (uint d = 0; d < Di; d++) dot += q[h * Di + d] * (float)key[d];
        sum += max(dot, 0.0f);
    }
    score[(uint64_t)tok * args.n_blocks + b] = sum;
}

/* Same scores with the token's query rows staged once per threadgroup and
 * the block key read as half4 vectors; every dot still adds its 128 terms
 * in index order, so the sums are bit-identical to kernel_qwen4_idx_score. */
static inline void qwen4_idx_score_vec_row(
        constant ds4_metal_args_qwen4_idx_score &args, uint b, uint n_blocks, bool visible,
        device const float *q, device const half *block_key, device float *score, device uint *tile_max,
        threadgroup float *qs, ushort tid, ushort3 ntg, ushort tiisg) {
    const uint Di = args.idx_dim;
    const uint nq = args.n_idx_head * Di;
    for (uint i = tid; i < nq; i += ntg.x) qs[i] = q[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool live = b < n_blocks && visible;
    float sum = -3.0e38f;
    if (live) {
        device const half4 *key = (device const half4 *)(block_key + (uint64_t)b * Di);
        sum = 0.0f;
        for (uint h = 0; h < args.n_idx_head; h++) {
            const threadgroup float *qh = qs + h * Di;
            float dot = 0.0f;
            for (uint d = 0; d < Di; d += 4) {
                const half4 k = key[d >> 2];
                dot += qh[d] * (float)k.x;
                dot += qh[d + 1] * (float)k.y;
                dot += qh[d + 2] * (float)k.z;
                dot += qh[d + 3] * (float)k.w;
            }
            sum += max(dot, 0.0f);
        }
    }
    if (b < n_blocks) score[b] = sum;
    /* the selector's key of this block (-inf and missing blocks map to 0),
     * reduced over the aligned eight-lane group; every lane joins the
     * shuffles */
    uint key = live ? as_type<uint>(max(sum, 0.0f)) : 0u;
    key = max(key, simd_shuffle_xor(key, 1));
    key = max(key, simd_shuffle_xor(key, 2));
    key = max(key, simd_shuffle_xor(key, 4));
    const uint n_tiles = (n_blocks + 7u) / 8u;
    if ((tiisg & 7u) == 0u && (b >> 3) < n_tiles) tile_max[b >> 3] = key;
}

kernel void kernel_qwen4_idx_score_vec(
        constant ds4_metal_args_qwen4_idx_score & args,
        device const float *iq,          /* [T][Hi*Di] */
        device const half  *block_key,   /* [n_blocks][Di] */
        device float       *score,       /* [T][n_blocks] */
        device uint        *tile_max,    /* [T][(n_blocks+7)/8] score keys */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float qs[4 * 128];
    const uint tok = tgpig.y;
    const uint nq = args.n_idx_head * args.idx_dim;
    if (tok >= args.n_tokens || nq > 4u * 128u || (args.idx_dim & 3u) != 0u) return;
    const uint n_tiles = (args.n_blocks + 7u) / 8u;
    const uint b = tgpig.x * ntg.x + tid;
    qwen4_idx_score_vec_row(args, b, args.n_blocks, qwen4_idx_visible(args, tok, b),
                            iq + (uint64_t)tok * nq, block_key, score + (uint64_t)tok * args.n_blocks,
                            tile_max + (uint64_t)tok * n_tiles, qs, tid, ntg, tiisg);
}

/* Decode batch: row r scores its own block keys against its query row.
 * n_blocks is the score row stride (the widest row); each row's own count
 * comes from its table entry.  n_tokens counts the rows. */
kernel void kernel_qwen4_idx_score_rows(
        constant ds4_metal_args_qwen4_idx_score & args,
        device const float *iq,          /* [R][Hi*Di] */
        device float       *score,       /* [R][n_blocks] */
        device uint        *tile_max,    /* [R][(n_blocks+7)/8] */
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float qs[4 * 128];
    const uint r = tgpig.y;
    const uint nq = args.n_idx_head * args.idx_dim;
    if (r >= args.n_tokens || nq > 4u * 128u || (args.idx_dim & 3u) != 0u) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    if (!e.use_sel) return;
    const uint n_tiles = (args.n_blocks + 7u) / 8u;
    const uint b = tgpig.x * ntg.x + tid;
    qwen4_idx_score_vec_row(args, b, args.n_blocks, b < e.n_blocks, iq + (uint64_t)r * nq,
                            reinterpret_cast<device const half *>(e.block_key), score + (uint64_t)r * args.n_blocks,
                            tile_max + (uint64_t)r * n_tiles, qs, tid, ntg, tiisg);
}

/* Matrix-unit block scorer for 4 heads x 128 dims: a threadgroup scores 16
 * tokens x 64 blocks.  Per K half the 64 keys and the 64 query rows (16
 * tokens x 4 heads, rounded to half, stored transposed) are staged so both
 * operands load straight; each simdgroup accumulates a 32 x 32 quarter of
 * the blocks x rows product, then the relu'd head rows are summed per
 * token.  Same output as kernel_qwen4_idx_score. */
kernel void kernel_qwen4_idx_score_mm(
        constant ds4_metal_args_qwen4_idx_score & args,
        device const float *iq,          /* [T][4*128] */
        device const half  *block_key,   /* [n_blocks][128] */
        device float       *score,       /* [T][n_blocks] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint b0 = tgpig.x * 64, t0 = tgpig.y * 16;
    if (b0 >= args.n_blocks || t0 >= args.n_tokens) return;
    threadgroup uint4 buf[1040];
    threadgroup half *Bk = (threadgroup half *)buf;          /* [block][k half] */
    threadgroup half *Qt = Bk + 64 * 64;                     /* [k half][row], stride 66 */
    threadgroup float *C = (threadgroup float *)buf;         /* [row][block] after the loop */
    const uint sb = (sgitg >> 1) * 32, sr = (sgitg & 1) * 32;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < 128; k0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 64 * 8; i += 128) {
            const uint blk = i >> 3, seg = i & 7, gb = b0 + blk;
            const uint4 v = gb < args.n_blocks ? ((device const uint4 *)(block_key + (uint64_t)gb * 128 + k0))[seg] : uint4(0u);
            ((threadgroup uint4 *)(Bk + blk * 64))[seg] = v;
        }
        for (uint i = tid; i < 64 * 64; i += 128) {
            const uint kx = i >> 6, r = i & 63, tok = t0 + (r >> 2), h = r & 3;
            Qt[kx * 66 + r] = tok < args.n_tokens ? (half)iq[(uint64_t)tok * 512 + h * 128 + k0 + kx] : (half)0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 a[4], b[4];
            for (uint i = 0; i < 4; i++) simdgroup_load(a[i], Bk + (sb + i * 8) * 64 + kk, 64, 0, false);
            for (uint j = 0; j < 4; j++) simdgroup_load(b[j], Qt + kk * 66 + sr + j * 8, 66, 0, false);
            for (uint i = 0; i < 4; i++) {
                for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 4; i++) {
        for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], C + (sr + j * 8) * 64 + sb + i * 8, 64, 0, true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 16 * 64; i += 128) {
        const uint lt = i >> 6, lb = i & 63, tok = t0 + lt, gb = b0 + lb;
        if (tok >= args.n_tokens || gb >= args.n_blocks) continue;
        const uint visible = (args.pos0 + tok + 1) / args.ratio;
        float sum = -3.0e38f;
        if (gb < visible) {
            sum = 0.0f;
            for (uint h = 0; h < 4; h++) sum += max(C[(lt * 4 + h) * 64 + lb], 0.0f);
        }
        score[(uint64_t)tok * args.n_blocks + gb] = sum;
    }
}

struct ds4_metal_args_qwen4_idx_select {
    uint32_t n_tokens;
    uint32_t n_blocks;    /* row stride of score */
    uint32_t top_k;
    uint32_t pad0;
};

/* Exact top-k per token row without sorting: scores are >= 0 or -inf, so
 * their float bits order them and a 4-pass radix select over 8-bit digits
 * finds the k-th largest key and how many of its equals to take.  The gather
 * then keeps every block above that key and, among equals, the lowest block
 * indices (invisible blocks score -inf and sit above every visible one, so
 * they never win a tie).  One threadgroup per token; blocks above the key
 * come out in ascending block order, the equals after them. */
kernel void kernel_qwen4_idx_select(
        constant ds4_metal_args_qwen4_idx_select & args,
        device const float *score,     /* [T][n_blocks] */
        device int32_t     *sel,       /* [T][top_k] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.x;
    if (tok >= args.n_tokens) return;
    const uint nth = ntg.x;
    device const float *row = score + (uint64_t)tok * args.n_blocks;
    device int32_t *out = sel + (uint64_t)tok * args.top_k;
    const uint n = args.n_blocks;
    threadgroup atomic_uint hist[256];
    threadgroup uint scan[32];
    threadgroup uint found[2];
    uint prefix = 0, need = args.top_k;
    for (uint pass = 0; pass < 4; pass++) {
        const uint shift = 24 - 8 * pass;
        const uint mask_hi = pass == 0 ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (uint i = tid; i < 256; i += nth) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        /* 16 loads per thread in flight before the counting */
        for (uint b = tid; b < n; b += 16u * nth) {
            float v[16];
            for (uint u = 0; u < 16; u++) { const uint i = b + u * nth; v[u] = i < n ? row[i] : -1.0f; }
            for (uint u = 0; u < 16; u++) {
                if (b + u * nth >= n) break;
                const uint key = as_type<uint>(max(v[u], 0.0f));
                if ((key & mask_hi) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        /* suffix sums from the top digit down: the first 256 threads hold one
         * digit each, higher threads contribute zeros */
        const uint c = tid < 256 ? atomic_load_explicit(&hist[255 - tid], memory_order_relaxed) : 0u;
        const uint p = simd_prefix_inclusive_sum(c);
        if (tiisg == 31 && sgitg < 8) scan[sgitg] = p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            uint above = p - c;                     /* elements in digits above this one */
            for (uint g = 0; g < sgitg; g++) above += scan[g];
            if (above < need && above + c >= need) {
                found[0] = prefix | ((255u - tid) << shift);
                found[1] = need - above;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = found[0]; need = found[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    /* gather: contiguous chunk per thread, ranks by exclusive scan */
    const uint chunk = (n + nth - 1) / nth;
    const uint b0 = min((uint)tid * chunk, n), b1 = min(b0 + chunk, n);
    uint n_gt = 0, n_eq = 0;
    for (uint b = b0; b < b1; b += 8) {
        float v[8];
        for (uint u = 0; u < 8; u++) v[u] = b + u < b1 ? row[b + u] : -1.0f;
        for (uint u = 0; u < 8 && b + u < b1; u++) {
            const uint key = as_type<uint>(max(v[u], 0.0f));
            n_gt += key > prefix; n_eq += key == prefix;
        }
    }
    uint r_gt, r_eq;
    for (uint which = 0; which < 2; which++) {
        const uint v = which == 0 ? n_gt : n_eq;
        const uint p = simd_prefix_exclusive_sum(v);
        if (tiisg == 31) scan[sgitg] = p + v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const uint nsg = (nth + 31) / 32;
            const uint sv = tiisg < nsg ? scan[tiisg] : 0u;
            const uint sp = simd_prefix_exclusive_sum(sv);
            if (tiisg < nsg) scan[tiisg] = sp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (which == 0) r_gt = p + scan[sgitg]; else r_eq = p + scan[sgitg];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint eq_base = args.top_k - need;
    for (uint b = b0; b < b1; b += 8) {
        float v[8];
        for (uint u = 0; u < 8; u++) v[u] = b + u < b1 ? row[b + u] : -1.0f;
        for (uint u = 0; u < 8 && b + u < b1; u++) {
            const uint key = as_type<uint>(max(v[u], 0.0f));
            if (key > prefix) out[r_gt++] = (int32_t)(b + u);
            else if (key == prefix) { if (r_eq < need) out[eq_base + r_eq] = (int32_t)(b + u); r_eq++; }
        }
    }
}

#define QWEN4_IDX_PRE_TILES 512   /* surviving tiles held in threadgroup memory */
#define QWEN4_IDX_PRE_MAX_TILES 8192

/* Key of entry e of the compact set: tile tiles[e>>3], block e&7. */
static inline uint qwen4_idx_pre_block(threadgroup const ushort *tiles, uint e) {
    return (uint)tiles[e >> 3] * 8u + (e & 7u);
}

/* Radix pass shared by the tile bound and the compact select: the k-th
 * largest key among n keys, same digit order and suffix-sum ranking as
 * kernel_qwen4_idx_select.  MODE 0 reads tile maxima, MODE 1 the compact
 * keys (entries past the last block are skipped), MODE 2 a full score row. */
template <int MODE>
static inline void qwen4_idx_radix(device const uint *tm, threadgroup const uint *keys,
                                   threadgroup const ushort *tiles, device const float *row,
                                   uint n_blocks, uint n, uint k, uint nth, ushort tid, ushort sgitg, ushort tiisg,
                                   threadgroup atomic_uint *hist, threadgroup uint *scan, threadgroup uint *found,
                                   thread uint &prefix_out, thread uint &need_out) {
    uint prefix = 0, need = k;
    for (uint pass = 0; pass < 4; pass++) {
        const uint shift = 24 - 8 * pass;
        const uint mask_hi = pass == 0 ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (uint i = tid; i < 256; i += nth) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < n; e += nth) {
            uint key;
            if (MODE == 0) key = tm[e];
            else if (MODE == 1) { if (qwen4_idx_pre_block(tiles, e) >= n_blocks) continue; key = keys[e]; }
            else key = as_type<uint>(max(row[e], 0.0f));
            if ((key & mask_hi) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = tid < 256 ? atomic_load_explicit(&hist[255 - tid], memory_order_relaxed) : 0u;
        const uint p = simd_prefix_inclusive_sum(c);
        if (tiisg == 31 && sgitg < 8) scan[sgitg] = p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            uint above = p - c;
            for (uint g = 0; g < sgitg; g++) above += scan[g];
            if (above < need && above + c >= need) {
                found[0] = prefix | ((255u - tid) << shift);
                found[1] = need - above;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = found[0]; need = found[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    prefix_out = prefix;
    need_out = need;
}

/* Prefiltered top-k for one or two decode tokens (see the host comment):
 * tau = k-th largest tile maximum, survivors = tiles with maximum >= tau,
 * then the full-row radix select and gather over the survivors' blocks in
 * threadgroup memory.  Rows with more than QWEN4_IDX_PRE_TILES survivors or
 * more than QWEN4_IDX_PRE_MAX_TILES tiles run the full-row algorithm. */
static inline void qwen4_idx_select_pre_row(
        uint n, uint top_k, device const float *row, device const uint *tm, device int32_t *out,
        uint nth, ushort tid, ushort sgitg, ushort tiisg,
        threadgroup atomic_uint *hist, threadgroup uint *scan, threadgroup uint *found,
        threadgroup uint *keys, threadgroup ushort *tiles, threadgroup uint &total_surv) {
    const uint n_tiles = (n + 7u) / 8u;
    /* 1. tau: the k-th largest tile maximum (every tile survives when there
     *    are at most k tiles) */
    uint tau = 0, tau_need = 0;
    bool compact = n_tiles <= QWEN4_IDX_PRE_MAX_TILES;
    if (compact && n_tiles > top_k) {
        qwen4_idx_radix<0>(tm, keys, tiles, row, n, n_tiles, top_k, nth, tid, sgitg, tiisg,
                           hist, scan, found, tau, tau_need);
    }
    /* 2. survivors in ascending tile order: contiguous tile chunk per thread,
     *    ranks by exclusive scan */
    uint n_surv = 0;
    const uint tchunk = (n_tiles + nth - 1) / nth;
    const uint t0 = min((uint)tid * tchunk, n_tiles), t1 = min(t0 + tchunk, n_tiles);
    if (compact) {
        for (uint t = t0; t < t1; t++) n_surv += tm[t] >= tau;
    }
    uint rank = simd_prefix_exclusive_sum(n_surv);
    if (tiisg == 31) scan[sgitg] = rank + n_surv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        const uint nsg = (nth + 31) / 32;
        const uint sv = tiisg < nsg ? scan[tiisg] : 0u;
        const uint sp = simd_prefix_exclusive_sum(sv);
        if (tiisg < nsg) scan[tiisg] = sp;
        if (tiisg == nsg - 1) total_surv = sp + sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rank += scan[sgitg];
    compact = compact && total_surv <= QWEN4_IDX_PRE_TILES;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (compact) {
        for (uint t = t0; t < t1; t++) {
            if (tm[t] < tau) continue;
            tiles[rank] = (ushort)t;
            for (uint j = 0; j < 8; j++) {
                const uint b = t * 8u + j;
                keys[rank * 8u + j] = b < n ? as_type<uint>(max(row[b], 0.0f)) : 0u;
            }
            rank++;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_c = compact ? total_surv * 8u : n;

    /* 3. k-th key and equal count over the compact set (or the full row) */
    uint prefix, need;
    if (compact) {
        qwen4_idx_radix<1>(tm, keys, tiles, row, n, n_c, top_k, nth, tid, sgitg, tiisg,
                           hist, scan, found, prefix, need);
    } else {
        qwen4_idx_radix<2>(tm, keys, tiles, row, n, n, top_k, nth, tid, sgitg, tiisg,
                           hist, scan, found, prefix, need);
    }
    /* Missing blocks of the last tile carry key 0 and must not count as
     * equals when the k-th key is 0; the block test excludes them below. */

    /* 4. gather: contiguous entry chunk per thread, ranks by exclusive scan */
    const uint chunk = (n_c + nth - 1) / nth;
    const uint e0 = min((uint)tid * chunk, n_c), e1 = min(e0 + chunk, n_c);
    uint n_gt = 0, n_eq = 0;
    for (uint e = e0; e < e1; e++) {
        const uint b = compact ? qwen4_idx_pre_block(tiles, e) : e;
        if (b >= n) continue;
        const uint key = compact ? keys[e] : as_type<uint>(max(row[e], 0.0f));
        n_gt += key > prefix; n_eq += key == prefix;
    }
    uint r_gt, r_eq;
    for (uint which = 0; which < 2; which++) {
        const uint v = which == 0 ? n_gt : n_eq;
        const uint p = simd_prefix_exclusive_sum(v);
        if (tiisg == 31) scan[sgitg] = p + v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const uint nsg = (nth + 31) / 32;
            const uint sv = tiisg < nsg ? scan[tiisg] : 0u;
            const uint sp = simd_prefix_exclusive_sum(sv);
            if (tiisg < nsg) scan[tiisg] = sp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (which == 0) r_gt = p + scan[sgitg]; else r_eq = p + scan[sgitg];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint eq_base = top_k - need;
    for (uint e = e0; e < e1; e++) {
        const uint b = compact ? qwen4_idx_pre_block(tiles, e) : e;
        if (b >= n) continue;
        const uint key = compact ? keys[e] : as_type<uint>(max(row[e], 0.0f));
        if (key > prefix) out[r_gt++] = (int32_t)b;
        else if (key == prefix) { if (r_eq < need) out[eq_base + r_eq] = (int32_t)b; r_eq++; }
    }
}

kernel void kernel_qwen4_idx_select_pre(
        constant ds4_metal_args_qwen4_idx_select & args,
        device const float *score,     /* [T][n_blocks] */
        device const uint  *tile_max,  /* [T][n_tiles] */
        device int32_t     *sel,       /* [T][top_k] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.x;
    if (tok >= args.n_tokens) return;
    const uint n = args.n_blocks;
    const uint n_tiles = (n + 7u) / 8u;
    threadgroup atomic_uint hist[256];
    threadgroup uint scan[32];
    threadgroup uint found[2];
    threadgroup uint keys[QWEN4_IDX_PRE_TILES * 8];
    threadgroup ushort tiles[QWEN4_IDX_PRE_TILES];
    threadgroup uint total_surv;
    qwen4_idx_select_pre_row(n, args.top_k, score + (uint64_t)tok * n, tile_max + (uint64_t)tok * n_tiles,
                             sel + (uint64_t)tok * args.top_k, ntg.x, tid, sgitg, tiisg,
                             hist, scan, found, keys, tiles, total_surv);
}

/* Decode batch: the prefiltered select of each sparse row over its own
 * block count; n_blocks is the score row stride.  n_tokens counts the rows. */
kernel void kernel_qwen4_idx_select_rows(
        constant ds4_metal_args_qwen4_idx_select & args,
        device const float *score,     /* [R][n_blocks] */
        device const uint  *tile_max,  /* [R][(n_blocks+7)/8] */
        device int32_t     *sel,       /* [R][top_k] */
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint r = tgpig.x;
    if (r >= args.n_tokens) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    if (!e.use_sel) return;
    const uint stride = args.n_blocks, tiles_stride = (stride + 7u) / 8u;
    threadgroup atomic_uint hist[256];
    threadgroup uint scan[32];
    threadgroup uint found[2];
    threadgroup uint keys[QWEN4_IDX_PRE_TILES * 8];
    threadgroup ushort tiles[QWEN4_IDX_PRE_TILES];
    threadgroup uint total_surv;
    qwen4_idx_select_pre_row(e.n_blocks, args.top_k, score + (uint64_t)r * stride,
                             tile_max + (uint64_t)r * tiles_stride, sel + (uint64_t)r * args.top_k,
                             ntg.x, tid, sgitg, tiisg, hist, scan, found, keys, tiles, total_surv);
}

struct ds4_metal_args_qwen4_idx_expand {
    uint32_t n_tokens;
    uint32_t n_sel_blocks;   /* k_eff */
    uint32_t ratio;
    uint32_t pos0;
    uint32_t sel_stride;     /* row stride of sel_tokens */
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

/* Selected blocks -> token list (block tokens, then the incomplete tail up
 * to and including the query position); n_sel[tok] gets the count.  The
 * host only routes tokens with more complete blocks than the budget here. */
static inline void qwen4_idx_expand_row(
        uint pos, uint n_blk, uint ratio, device const int32_t *blk, device int32_t *dst,
        device uint32_t *n_sel, ushort tid, ushort3 ntg) {
    const uint tail_start = ((pos + 1) / ratio) * ratio;
    for (uint i = tid; i < n_blk * ratio; i += ntg.x) {
        dst[i] = blk[i / ratio] * (int32_t)ratio + (int32_t)(i % ratio);
    }
    for (uint t = tail_start + tid; t <= pos; t += ntg.x) {
        dst[n_blk * ratio + (t - tail_start)] = (int32_t)t;
    }
    if (tid == 0) *n_sel = n_blk * ratio + (pos + 1 - tail_start);
}

kernel void kernel_qwen4_idx_expand(
        constant ds4_metal_args_qwen4_idx_expand & args,
        device const int32_t *sel_blocks,   /* [T][n_sel_blocks] */
        device int32_t       *sel_tokens,   /* [T][sel_stride] */
        device uint32_t      *n_sel,        /* [T] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint tok = tgpig.x;
    if (tok >= args.n_tokens) return;
    qwen4_idx_expand_row(args.pos0 + tok, args.n_sel_blocks, args.ratio,
                         sel_blocks + (uint64_t)tok * args.n_sel_blocks,
                         sel_tokens + (uint64_t)tok * args.sel_stride, n_sel + tok, tid, ntg);
}

struct ds4_metal_args_qwen4_idx_tree {
    uint32_t n_sel_blocks, ratio, pos0, sel_stride;
    ds4_metal_qwen4_tree tree;
};

/* The token lists of a tree's rows, as cache slots: row r of the tree lies at
 * pos0 + r whatever its position. */
kernel void kernel_qwen4_idx_expand_tree(
        constant ds4_metal_args_qwen4_idx_tree & args,
        device const int32_t *sel_blocks,   /* [T][n_sel_blocks] */
        device int32_t       *sel_tokens,   /* [T][sel_stride] */
        device uint32_t      *n_sel,        /* [T] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint tok = tgpig.x, ratio = args.ratio, first = args.pos0 / ratio, n = args.n_sel_blocks * ratio;
    if (tok >= args.tree.n_rows) return;
    device const int32_t *blk = sel_blocks + (uint64_t)tok * args.n_sel_blocks;
    device int32_t *dst = sel_tokens + (uint64_t)tok * args.sel_stride;
    const uint pos = args.pos0 + args.tree.depth[tok], tail = (pos + 1) / ratio * ratio;
    for (uint i = tid; i < n + pos + 1 - tail; i += ntg.x) {
        uint row = tok, p = tail + i - n;
        if (i < n) {
            uint b = (uint)blk[i / ratio];
            if (b >= first) {   /* a block of the tree's own, by the row that ends it */
                row = args.tree.block_row[b - first];
                b = (args.pos0 + args.tree.depth[row]) / ratio;
            }
            p = b * ratio + i % ratio;
        }
        dst[i] = (int32_t)qwen4_tree_slot(args.tree, args.pos0, row, p);
    }
    if (tid == 0) n_sel[tok] = n + pos + 1 - tail;
}

/* Decode batch: each sparse row's token list at its own position; n_tokens
 * counts the rows. */
kernel void kernel_qwen4_idx_expand_rows(
        constant ds4_metal_args_qwen4_idx_expand & args,
        device const int32_t *sel_blocks,   /* [R][n_sel_blocks] */
        device int32_t       *sel_tokens,   /* [R][sel_stride] */
        device uint32_t      *n_sel,        /* [R] */
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint r = tgpig.x;
    if (r >= args.n_tokens) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    if (!e.use_sel) return;
    qwen4_idx_expand_row(e.pos, args.n_sel_blocks, args.ratio,
                         sel_blocks + (uint64_t)r * args.n_sel_blocks,
                         sel_tokens + (uint64_t)r * args.sel_stride, n_sel + r, tid, ntg);
}

/* P1 compact selected-KV gather: copy the QSA-selected rows out of the full
 * K/V cache into a contiguous per-token buffer so the sparse decode reads
 * them sequentially instead of scattered.  One threadgroup per (idx, kv head,
 * token); its head_dim threads copy one K and one V element each.  Rows past
 * n_sel[tok] are skipped (the decode caps its loop at n_sel).  Output layout
 * matches the cache the decode expects with p = tok*sel_stride + idx. */
struct ds4_metal_args_qwen4_kv_gather {
    uint32_t n_tokens;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t sel_stride;
};

kernel void kernel_qwen4_kv_gather(
        constant ds4_metal_args_qwen4_kv_gather &args,
        device const half     *k_cache,     /* [cap][Hkv*D] */
        device const half     *v_cache,     /* [cap][Hkv*D] */
        device const int32_t  *sel_tokens,  /* [T][sel_stride] */
        device const uint32_t *n_sel,       /* [T] */
        device half           *kc_g,        /* [T][sel_stride][Hkv*D] */
        device half           *vc_g,        /* [T][sel_stride][Hkv*D] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tpitg [[thread_position_in_threadgroup]],
        uint3 ntg   [[threads_per_threadgroup]]) {
    const uint idx = tgpig.x;
    const uint kvh = tgpig.y;
    const uint tok = tgpig.z;
    if (idx >= args.sel_stride || kvh >= args.n_head_kv || tok >= args.n_tokens) return;
    if (idx >= n_sel[tok]) return;
    const uint D = args.head_dim, Hkv = args.n_head_kv;
    const uint p = (uint)sel_tokens[(uint64_t)tok * args.sel_stride + idx];
    const uint64_t src = ((uint64_t)p * Hkv + kvh) * D;
    const uint64_t dst = (((uint64_t)tok * args.sel_stride + idx) * Hkv + kvh) * D;
    for (uint i = tpitg.x; i < D; i += ntg.x) {
        kc_g[dst + i] = k_cache[src + i];
        vc_g[dst + i] = v_cache[src + i];
    }
}

struct ds4_metal_args_qwen4_attn_decode {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t pos0;        /* dense mode: token attends positions 0..pos0+tok */
    uint32_t use_sel;     /* 1: read sel_tokens/n_sel */
    uint32_t sel_stride;
    float    scale;
    uint32_t n_splits;    /* key ranges per (token, kv head); > 1 writes partials */
    uint32_t keys_per_split;
    uint32_t fp8;         /* 1: k/v_cache are E4M3 bytes with per-64-block k/v_scale */
    uint32_t pad1;
};

#define QWEN4_ATTN_NSG 4          /* simdgroups per threadgroup, each owning a slice of the q-head group */
#define QWEN4_ATTN_HPS 3          /* q heads per simdgroup: group <= NSG * HPS */

/* Decode attention for one (key split, kv head, token); path: where a tree's
 * row finds the keys from pos0 on.  The simdgroups of
 * a threadgroup share the K/V rows but own disjoint query heads, so every
 * lane keeps at most HPS heads in registers; lane j owns dims j*NPT..+NPT-1
 * (NPT = D/32 is a template constant so the per-lane arrays stay in
 * registers).  With one split the gated output is written directly;
 * otherwise each head leaves (m, l, acc) partials for the merge kernel. */
template <uint NPT, bool TREE = false>
static inline void qwen4_attn_decode_tile(
        constant ds4_metal_args_qwen4_attn_decode &args, uint split, uint kvh, uint tok,
        uint n, uint n_splits, uint keys_per_split, uint part_splits, uint use_sel,
        device const float *q, device const float *gate,
        device const half *k_cache, device const half *v_cache, device const int32_t *sel,
        device const uchar *k_cache_fp8, device const uchar *v_cache_fp8,
        device const half *k_scale, device const half *v_scale, uint fp8,
        device float *out, device float *part, ushort sgitg, ushort tiisg, constant uchar *path = nullptr) {
    const uint H = args.n_head, Hkv = args.n_head_kv;
    constexpr uint D = NPT * 32;
    const uint group = H / Hkv;
    const uint hps = (group + QWEN4_ATTN_NSG - 1) / QWEN4_ATTN_NSG;
    const uint g0 = (uint)sgitg * hps;
    if (g0 >= group) return;
    const uint ng = min(hps, group - g0);
    const uint k0 = split * keys_per_split;
    const uint k1 = min(n, k0 + keys_per_split);

    float qv[QWEN4_ATTN_HPS][NPT];
    float m[QWEN4_ATTN_HPS], l[QWEN4_ATTN_HPS], acc[QWEN4_ATTN_HPS][NPT];
#pragma clang loop unroll(full)
    for (uint g = 0; g < QWEN4_ATTN_HPS; g++) {
        const uint h = kvh * group + g0 + min(g, ng - 1u);
        device const float *qh = q + ((uint64_t)tok * H + h) * D + tiisg * NPT;
#pragma clang loop unroll(full)
        for (uint i = 0; i < NPT; i++) qv[g][i] = qh[i] * args.scale;
        m[g] = -3.0e38f;
        l[g] = 0.0f;
#pragma clang loop unroll(full)
        for (uint i = 0; i < NPT; i++) acc[g][i] = 0.0f;
    }
    for (uint idx = k0; idx < k1; idx++) {
        const uint p = TREE ? (idx < args.pos0 ? idx : args.pos0 + path[idx - args.pos0]) :
                       (use_sel == 1u) ? (uint)sel[idx] : (use_sel == 2u) ? (tok * args.sel_stride + idx) : idx;
        const uint64_t kvbase = ((uint64_t)p * Hkv + kvh) * D + tiisg * NPT;
        float kv[NPT], vv[NPT];
        if (fp8 == 2u && NPT == 8u) {
            /* 4-bit KV: one word of 8 nibbles per lane */
            const uint64_t sidx = ((uint64_t)p * Hkv + kvh) * (D / 64u) + (tiisg * NPT) / 64u;
            const float ksc = (float)k_scale[sidx];
            const float vsc = (float)v_scale[sidx];
            const uint kw = reinterpret_cast<device const uint *>(k_cache_fp8)[kvbase >> 3];
            const uint vw = reinterpret_cast<device const uint *>(v_cache_fp8)[kvbase >> 3];
#pragma clang loop unroll(full)
            for (uint i = 0; i < NPT; i++) {
                kv[i] = (float)(half)((float)((int)((kw >> (4u * i)) & 15u) - 8) * ksc);
                vv[i] = (float)(half)((float)((int)((vw >> (4u * i)) & 15u) - 8) * vsc);
            }
        } else if (fp8) {
            /* one scale per lane: this lane's NPT elems share one 64-block */
            const uint64_t sidx = ((uint64_t)p * Hkv + kvh) * (D / 64u) + (tiisg * NPT) / 64u;
            const float ksc = (float)k_scale[sidx];
            const float vsc = (float)v_scale[sidx];
#pragma clang loop unroll(full)
            for (uint i = 0; i < NPT; i++) {
                kv[i] = (float)(half)(dsv4_e4m3fn_decode(k_cache_fp8[kvbase + i]) * ksc);
                vv[i] = (float)(half)(dsv4_e4m3fn_decode(v_cache_fp8[kvbase + i]) * vsc);
            }
        } else {
            device const half *kr = k_cache + kvbase;
            device const half *vr = v_cache + kvbase;
#pragma clang loop unroll(full)
            for (uint i = 0; i < NPT; i++) { kv[i] = (float)kr[i]; vv[i] = (float)vr[i]; }
        }
#pragma clang loop unroll(full)
        for (uint g = 0; g < QWEN4_ATTN_HPS; g++) {
            if (g < ng) {
                float s = 0.0f;
#pragma clang loop unroll(full)
                for (uint i = 0; i < NPT; i++) s += qv[g][i] * kv[i];
                s = simd_sum(s);
                const float m_new = max(m[g], s);
                const float corr = exp(m[g] - m_new);
                const float w = exp(s - m_new);
                l[g] = l[g] * corr + w;
#pragma clang loop unroll(full)
                for (uint i = 0; i < NPT; i++) acc[g][i] = acc[g][i] * corr + w * vv[i];
                m[g] = m_new;
            }
        }
    }
#pragma clang loop unroll(full)
    for (uint g = 0; g < QWEN4_ATTN_HPS; g++) {
        if (g >= ng) break;
        const uint h = kvh * group + g0 + g;
        if (n_splits == 1) {
            device float *dst = out + ((uint64_t)tok * H + h) * D + tiisg * NPT;
            device const float *gt = gate + ((uint64_t)tok * H + h) * D + tiisg * NPT;
            const float inv = l[g] > 0.0f ? 1.0f / l[g] : 0.0f;
#pragma clang loop unroll(full)
            for (uint i = 0; i < NPT; i++) dst[i] = acc[g][i] * inv * qwen4_sigmoid(gt[i]);
        } else {
            device float *dst = part + ((((uint64_t)tok * Hkv + kvh) * part_splits + split) * group + g0 + g) * (2u + D);
            if (tiisg == 0) { dst[0] = m[g]; dst[1] = l[g]; }
#pragma clang loop unroll(full)
            for (uint i = 0; i < NPT; i++) dst[2u + tiisg * NPT + i] = acc[g][i];
        }
    }
}

template <uint NPT>
kernel void kernel_qwen4_attn_decode(
        constant ds4_metal_args_qwen4_attn_decode & args,
        device const float   *q,          /* [T][H*D] */
        device const float   *gate,       /* [T][H*D] */
        device const half    *k_cache,    /* [cap][Hkv*D] */
        device const half    *v_cache,    /* [cap][Hkv*D] */
        device const int32_t *sel_tokens, /* [T][sel_stride] */
        device const uint32_t *n_sel,     /* [T] */
        device float         *out,        /* [T][H*D] */
        device float         *part,       /* [T][Hkv][n_splits][group][2+D] */
        device const uchar   *k_cache_fp8,/* [cap][Hkv*D] E4M3 bytes (fp8 only) */
        device const uchar   *v_cache_fp8,/* [cap][Hkv*D] E4M3 bytes (fp8 only) */
        device const half    *k_scale,    /* [cap][Hkv][D/64] scale (fp8 only) */
        device const half    *v_scale,    /* [cap][Hkv][D/64] scale (fp8 only) */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint split = tgpig.x;
    const uint kvh = tgpig.y;
    const uint tok = tgpig.z;
    if (split >= args.n_splits || kvh >= args.n_head_kv || tok >= args.n_tokens) return;
    const uint n = args.use_sel ? n_sel[tok] : args.pos0 + tok + 1;
    qwen4_attn_decode_tile<NPT>(args, split, kvh, tok, n, args.n_splits, args.keys_per_split, args.n_splits,
                                args.use_sel, q, gate, k_cache, v_cache,
                                sel_tokens + (uint64_t)tok * args.sel_stride,
                                k_cache_fp8, v_cache_fp8, k_scale, v_scale, args.fp8,
                                out, part, sgitg, tiisg);
}

struct ds4_metal_args_qwen4_attn_decode_tree {
    ds4_metal_args_qwen4_attn_decode one;
    ds4_metal_qwen4_tree tree;
};

/* kernel_qwen4_attn_decode, dense, for the rows of a tree. */
template <uint NPT>
kernel void kernel_qwen4_attn_decode_tree(
        constant ds4_metal_args_qwen4_attn_decode_tree & args,
        device const float   *q,
        device const float   *gate,
        device const half    *k_cache,
        device const half    *v_cache,
        device float         *out,
        device float         *part,
        device const uchar   *k_cache_fp8,
        device const uchar   *v_cache_fp8,
        device const half    *k_scale,
        device const half    *v_scale,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constant ds4_metal_args_qwen4_attn_decode &one = args.one;
    const uint split = tgpig.x, kvh = tgpig.y, tok = tgpig.z;
    if (split >= one.n_splits || kvh >= one.n_head_kv || tok >= one.n_tokens) return;
    qwen4_attn_decode_tile<NPT, true>(one, split, kvh, tok, one.pos0 + args.tree.depth[tok] + 1, one.n_splits, one.keys_per_split,
                                      one.n_splits, 0u, q, gate, k_cache, v_cache, (device const int32_t *)q,
                                      k_cache_fp8, v_cache_fp8, k_scale, v_scale, one.fp8, out, part, sgitg, tiisg,
                                      args.tree.path[tok]);
}
#define QWEN4_ATTN_DECODE_TREE_INST(NPT_) \
template [[host_name("kernel_qwen4_attn_decode_tree_npt" #NPT_)]] \
kernel void kernel_qwen4_attn_decode_tree<NPT_>(constant ds4_metal_args_qwen4_attn_decode_tree &, device const float *, \
        device const float *, device const half *, device const half *, device float *, device float *, device const uchar *, \
        device const uchar *, device const half *, device const half *, uint3, ushort, ushort);
QWEN4_ATTN_DECODE_TREE_INST(1)
QWEN4_ATTN_DECODE_TREE_INST(4)
QWEN4_ATTN_DECODE_TREE_INST(8)

/* The split count and width the host picks for one row from its key count
 * (keys_per_split is the keys per split before the cap on splits). */
static inline uint2 qwen4_attn_row_splits(uint n_keys, uint split_keys, uint max_splits) {
    uint n_splits = (n_keys + split_keys - 1u) / split_keys;
    n_splits = min(max(n_splits, 1u), max_splits);
    return uint2(n_splits, (n_keys + n_splits - 1u) / n_splits);
}

/* Decode batch: one (key split, kv head, row).  A row attends its own caches
 * with the splits the single-row dispatch would give its key count, so its
 * partials and merge are the same arithmetic; args.n_splits is the partials'
 * split stride and the cap, keys_per_split the keys per split before it.
 * n_tokens counts the rows. */
template <uint NPT>
kernel void kernel_qwen4_attn_decode_rows(
        constant ds4_metal_args_qwen4_attn_decode & args,
        device const float   *q,          /* [R][H*D] */
        device const float   *gate,       /* [R][H*D] */
        device const int32_t *sel_tokens, /* [R][sel_stride] */
        device const uint32_t *n_sel,     /* [R] */
        device float         *out,        /* [R][H*D] */
        device float         *part,       /* [R][Hkv][n_splits][group][2+D] */
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint split = tgpig.x;
    const uint kvh = tgpig.y;
    const uint r = tgpig.z;
    if (kvh >= args.n_head_kv || r >= args.n_tokens) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    const uint n_keys = e.use_sel ? args.sel_stride : e.pos + 1u;
    const uint2 sp = qwen4_attn_row_splits(n_keys, args.keys_per_split, args.n_splits);
    if (split >= sp.x) return;
    const uint n = e.use_sel ? n_sel[r] : e.pos + 1u;
    qwen4_attn_decode_tile<NPT>(args, split, kvh, r, n, sp.x, sp.y, args.n_splits, (e.use_sel ? 1u : 0u), q, gate,
                                reinterpret_cast<device const half *>(e.k_cache),
                                reinterpret_cast<device const half *>(e.v_cache),
                                sel_tokens + (uint64_t)r * args.sel_stride,
                                reinterpret_cast<device const uchar *>(e.k_cache_fp8),
                                reinterpret_cast<device const uchar *>(e.v_cache_fp8),
                                reinterpret_cast<device const half *>(e.k_scale),
                                reinterpret_cast<device const half *>(e.v_scale), e.fp8,
                                out, part, sgitg, tiisg);
}

/* Merge the split partials of one (token, head) and apply the gate. */
template <uint NPT>
kernel void kernel_qwen4_attn_merge(
        constant ds4_metal_args_qwen4_attn_decode & args,
        device const float *part,
        device const float *gate,
        device float       *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint tok = tgpig.y;
    if (h >= args.n_head || tok >= args.n_tokens) return;
    const uint H = args.n_head, Hkv = args.n_head_kv;
    constexpr uint D = NPT * 32;
    const uint group = H / Hkv;
    const uint kvh = h / group, g = h % group;
    const uint64_t stride = (uint64_t)group * (2u + D);
    device const float *base = part + (((uint64_t)tok * Hkv + kvh) * args.n_splits * group + g) * (2u + D);
    float mm = -3.0e38f;
    for (uint s = 0; s < args.n_splits; s++) mm = max(mm, base[s * stride]);
    float ll = 0.0f;
    float o[NPT];
#pragma clang loop unroll(full)
    for (uint i = 0; i < NPT; i++) o[i] = 0.0f;
    for (uint s = 0; s < args.n_splits; s++) {
        device const float *p = base + s * stride;
        const float c = p[1] > 0.0f ? exp(p[0] - mm) : 0.0f;
        ll += p[1] * c;
#pragma clang loop unroll(full)
        for (uint i = 0; i < NPT; i++) o[i] += p[2u + tiisg * NPT + i] * c;
    }
    const float inv = ll > 0.0f ? 1.0f / ll : 0.0f;
    device float *dst = out + ((uint64_t)tok * H + h) * D + tiisg * NPT;
    device const float *gt = gate + ((uint64_t)tok * H + h) * D + tiisg * NPT;
#pragma clang loop unroll(full)
    for (uint i = 0; i < NPT; i++) dst[i] = o[i] * inv * qwen4_sigmoid(gt[i]);
}

/* Same merge with one thread per dim: lane d runs the split chain the
 * 32-lane kernel ran for dim d (m and l are recomputed identically per
 * lane), so the outputs match bit for bit with eight times the threads. */
template <uint NPT>
static inline void qwen4_attn_merge_wide_head(
        constant ds4_metal_args_qwen4_attn_decode &args, uint h, uint tok, uint n_splits, uint part_splits,
        device const float *part, device const float *gate, device float *out, ushort tid) {
    constexpr uint D = NPT * 32;
    const uint H = args.n_head, Hkv = args.n_head_kv;
    const uint group = H / Hkv;
    const uint kvh = h / group, g = h % group;
    const uint64_t stride = (uint64_t)group * (2u + D);
    device const float *base = part + (((uint64_t)tok * Hkv + kvh) * part_splits * group + g) * (2u + D);
    float mm = -3.0e38f;
    for (uint s = 0; s < n_splits; s++) mm = max(mm, base[s * stride]);
    float ll = 0.0f;
    float o = 0.0f;
    /* sixteen splits' values in flight per round; the chain below still
     * visits the splits in order */
    for (uint s0 = 0; s0 < n_splits; s0 += 16u) {
        float pm[16], pl[16], po[16];
        const uint n_round = min(16u, n_splits - s0);
        for (uint i = 0; i < 16u; i++) {
            device const float *p = base + (s0 + min(i, n_round - 1u)) * stride;
            pm[i] = p[0];
            pl[i] = p[1];
            po[i] = p[2u + tid];
        }
        for (uint i = 0; i < n_round; i++) {
            const float c = pl[i] > 0.0f ? exp(pm[i] - mm) : 0.0f;
            ll += pl[i] * c;
            o += po[i] * c;
        }
    }
    const float inv = ll > 0.0f ? 1.0f / ll : 0.0f;
    const uint64_t at = ((uint64_t)tok * H + h) * D + tid;
    out[at] = o * inv * qwen4_sigmoid(gate[at]);
}

template <uint NPT>
kernel void kernel_qwen4_attn_merge_wide(
        constant ds4_metal_args_qwen4_attn_decode & args,
        device const float *part,
        device const float *gate,
        device float       *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint h = tgpig.x;
    const uint tok = tgpig.y;
    if (h >= args.n_head || tok >= args.n_tokens || tid >= NPT * 32) return;
    qwen4_attn_merge_wide_head<NPT>(args, h, tok, args.n_splits, args.n_splits, part, gate, out, tid);
}

/* Decode batch: the merge of each row's own split count (rows with one
 * split were written directly).  n_tokens counts the rows. */
template <uint NPT>
kernel void kernel_qwen4_attn_merge_rows(
        constant ds4_metal_args_qwen4_attn_decode & args,
        device const float *part,
        device const float *gate,
        device float       *out,
        device const ds4_metal_qwen4_attn_row *rows,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint h = tgpig.x;
    const uint r = tgpig.y;
    if (h >= args.n_head || r >= args.n_tokens || tid >= NPT * 32) return;
    const ds4_metal_qwen4_attn_row e = rows[r];
    const uint n_keys = e.use_sel ? args.sel_stride : e.pos + 1u;
    const uint2 sp = qwen4_attn_row_splits(n_keys, args.keys_per_split, args.n_splits);
    if (sp.x == 1u) return;
    qwen4_attn_merge_wide_head<NPT>(args, h, r, sp.x, args.n_splits, part, gate, out, tid);
}

#define QWEN4_ATTN_MERGE_WIDE_INSTANCE(NPT_) \
template [[host_name("kernel_qwen4_attn_merge_wide_npt" #NPT_)]] \
kernel void kernel_qwen4_attn_merge_wide<NPT_>(constant ds4_metal_args_qwen4_attn_decode &, device const float *, \
        device const float *, device float *, uint3, ushort);
QWEN4_ATTN_MERGE_WIDE_INSTANCE(8)
QWEN4_ATTN_MERGE_WIDE_INSTANCE(4)

#define QWEN4_ATTN_ROWS_INSTANCE(NPT_) \
template [[host_name("kernel_qwen4_attn_decode_rows_npt" #NPT_)]] \
kernel void kernel_qwen4_attn_decode_rows<NPT_>(constant ds4_metal_args_qwen4_attn_decode &, device const float *, \
        device const float *, device const int32_t *, device const uint32_t *, device float *, device float *, \
        device const ds4_metal_qwen4_attn_row *, uint3, ushort, ushort); \
template [[host_name("kernel_qwen4_attn_merge_rows_npt" #NPT_)]] \
kernel void kernel_qwen4_attn_merge_rows<NPT_>(constant ds4_metal_args_qwen4_attn_decode &, device const float *, \
        device const float *, device float *, device const ds4_metal_qwen4_attn_row *, uint3, ushort);
QWEN4_ATTN_ROWS_INSTANCE(8)
QWEN4_ATTN_ROWS_INSTANCE(4)

#define QWEN4_ATTN_INSTANCE(NPT_) \
template [[host_name("kernel_qwen4_attn_decode_npt" #NPT_)]] \
kernel void kernel_qwen4_attn_decode<NPT_>(constant ds4_metal_args_qwen4_attn_decode &, device const float *, \
        device const float *, device const half *, device const half *, device const int32_t *, device const uint32_t *, \
        device float *, device float *, device const uchar *, device const uchar *, device const half *, \
        device const half *, uint3, ushort, ushort); \
template [[host_name("kernel_qwen4_attn_merge_npt" #NPT_)]] \
kernel void kernel_qwen4_attn_merge<NPT_>(constant ds4_metal_args_qwen4_attn_decode &, device const float *, \
        device const float *, device float *, uint3, ushort);
QWEN4_ATTN_INSTANCE(8)
QWEN4_ATTN_INSTANCE(4)
QWEN4_ATTN_INSTANCE(1)

#define QWEN4_AMM_KT 16

/* Prefill attention on simdgroup matrices: one (kv head, token) per
 * threadgroup, the query heads of the group as two 8-row tiles, keys in
 * tiles of 16 staged from the selected positions (dense mode: every causal
 * position).  Simdgroup s owns row tile s & 1 and dim half s >> 1 (16
 * accumulators); the two simdgroups of a row tile each score one key half,
 * exchange the scores and run the same online softmax.  Same output as
 * kernel_qwen4_attn_decode without key splits, with the queries rounded to
 * half. */
kernel void kernel_qwen4_attn_mm(
        constant ds4_metal_args_qwen4_attn_decode & args,
        device const float   *q,          /* [T][H*D] */
        device const float   *gate,       /* [T][H*D] */
        device const half    *k_cache,    /* [cap][Hkv*D] */
        device const half    *v_cache,    /* [cap][Hkv*D] */
        device const int32_t *sel_tokens, /* [T][sel_stride] */
        device const uint32_t *n_sel,     /* [T] */
        device float         *out,        /* [T][H*D] */
        device const uchar   *k_cache_fp8,/* [cap][Hkv*D] E4M3 bytes (fp8 only) */
        device const uchar   *v_cache_fp8,/* [cap][Hkv*D] E4M3 bytes (fp8 only) */
        device const half    *k_scale,    /* [cap][Hkv][D/64] scale (fp8 only) */
        device const half    *v_scale,    /* [cap][Hkv][D/64] scale (fp8 only) */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint kvh = tgpig.x, tok = tgpig.y;
    if (kvh >= args.n_head_kv || tok >= args.n_tokens) return;
    constexpr uint D = 256;
    const uint H = args.n_head, Hkv = args.n_head_kv, group = H / Hkv;
    const uint qpos = args.pos0 + tok;
    const uint n = args.use_sel ? n_sel[tok] : qpos + 1;
    device const int32_t *sel = sel_tokens + (uint64_t)tok * args.sel_stride;
    const uint rt = sgitg & 1u, dh = sgitg >> 1;
    const uint lr = tiisg >> 2, lc = (tiisg & 3u) * 4;   /* this lane's row and first of four key columns */

    threadgroup half KV[2 * QWEN4_AMM_KT * D];           /* keys, then values; the epilogue reuses it as floats */
    threadgroup half *Ks = KV, *Vs = KV + QWEN4_AMM_KT * D;
    threadgroup half Qs[16 * D];                          /* scaled queries as half */
    threadgroup float Sx[2][2][64];                       /* [row tile][key half] scores */
    threadgroup half  Ps[4][128];                         /* per simdgroup 8 x 16 probabilities */
    threadgroup float Dg[4][64];                          /* per simdgroup diagonal factors */
    threadgroup float Id[64];
    threadgroup int   kpos[QWEN4_AMM_KT];

    for (uint i = tid; i < 16 * D; i += 128) {
        const uint r = i / D, d = i % D;
        Qs[i] = r < group ? (half)(q[((uint64_t)tok * H + kvh * group + r) * D + d] * args.scale) : (half)0.0h;
    }
    if (tid < 64) Id[tid] = (tid >> 3) == (tid & 7u) ? 1.0f : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 I;
    simdgroup_load(I, Id, 8, 0, false);
    simdgroup_float8x8 O[16];
#pragma clang loop unroll(full)
    for (uint j = 0; j < 16; j++) O[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_row = -3.0e38f, l_row = 0.0f;

    for (uint t0 = 0; t0 < n; t0 += QWEN4_AMM_KT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < QWEN4_AMM_KT) {
            const uint idx = t0 + tid;
            const int p = idx < n ? (args.use_sel ? sel[idx] : (int)idx) : -1;
            kpos[tid] = p > (int)qpos ? -1 : p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {   /* 16 rows of K and V, 64 bytes per thread each */
            const uint key = tid >> 3, seg = tid & 7u;
            const int p = kpos[key];
            const uint64_t row = ((uint64_t)max(p, 0) * Hkv + kvh) * D;
            if (args.fp8 == 2u) {
                /* 4-bit KV: this thread's 32 elems are 4 words of 8 nibbles */
                const uint64_t sidx = ((uint64_t)max(p, 0) * Hkv + kvh) * (D / 64u) + (seg >> 1);
                const float ksc = p >= 0 ? (float)k_scale[sidx] : 0.0f;
                const float vsc = p >= 0 ? (float)v_scale[sidx] : 0.0f;
                device const uint *kw = reinterpret_cast<device const uint *>(k_cache_fp8) + (row >> 3) + seg * 4u;
                device const uint *vw = reinterpret_cast<device const uint *>(v_cache_fp8) + (row >> 3) + seg * 4u;
                threadgroup half *kd = Ks + key * D + seg * 32u;
                threadgroup half *vd = Vs + key * D + seg * 32u;
#pragma clang loop unroll(full)
                for (uint w = 0; w < 4u; w++) {
                    const uint ka = p >= 0 ? kw[w] : 0x88888888u, va = p >= 0 ? vw[w] : 0x88888888u;
#pragma clang loop unroll(full)
                    for (uint b = 0; b < 8u; b++) {
                        kd[w * 8u + b] = (half)((float)((int)((ka >> (4u * b)) & 15u) - 8) * ksc);
                        vd[w * 8u + b] = (half)((float)((int)((va >> (4u * b)) & 15u) - 8) * vsc);
                    }
                }
            } else if (args.fp8) {
                /* this thread's 32 elems [seg*32..+31] share one 64-block seg>>1 */
                const uint64_t sidx = ((uint64_t)max(p, 0) * Hkv + kvh) * (D / 64u) + (seg >> 1);
                const float ksc = p >= 0 ? (float)k_scale[sidx] : 0.0f;
                const float vsc = p >= 0 ? (float)v_scale[sidx] : 0.0f;
                device const uchar *kb = k_cache_fp8 + row + seg * 32u;
                device const uchar *vb = v_cache_fp8 + row + seg * 32u;
                threadgroup half *kd = Ks + key * D + seg * 32u;
                threadgroup half *vd = Vs + key * D + seg * 32u;
#pragma clang loop unroll(full)
                for (uint u = 0; u < 32u; u++) {
                    kd[u] = p >= 0 ? (half)(dsv4_e4m3fn_decode(kb[u]) * ksc) : (half)0.0h;
                    vd[u] = p >= 0 ? (half)(dsv4_e4m3fn_decode(vb[u]) * vsc) : (half)0.0h;
                }
            } else {
            device const uint4 *kr = (device const uint4 *)(k_cache + row) + seg * 4;
            device const uint4 *vr = (device const uint4 *)(v_cache + row) + seg * 4;
            threadgroup uint4 *kd = (threadgroup uint4 *)(Ks + key * D) + seg * 4;
            threadgroup uint4 *vd = (threadgroup uint4 *)(Vs + key * D) + seg * 4;
#pragma clang loop unroll(full)
            for (uint u = 0; u < 4; u++) { kd[u] = p >= 0 ? kr[u] : uint4(0u); vd[u] = p >= 0 ? vr[u] : uint4(0u); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* scores of this row tile against key half dh, four independent chains */
        simdgroup_float8x8 S[4];
#pragma clang loop unroll(full)
        for (uint i = 0; i < 4; i++) S[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
        for (uint kk = 0; kk < 8; kk++) {
#pragma clang loop unroll(full)
            for (uint i = 0; i < 4; i++) {
                simdgroup_half8x8 Qt, Kt;
                simdgroup_load(Qt, Qs + (rt * 8) * D + (kk * 4 + i) * 8, D, 0, false);
                simdgroup_load(Kt, Ks + (dh * 8) * D + (kk * 4 + i) * 8, D, 0, true);
                simdgroup_multiply_accumulate(S[i], Qt, Kt, S[i]);
            }
        }
#pragma clang loop unroll(full)
        for (uint i = 1; i < 4; i++) simdgroup_multiply_accumulate(S[0], I, S[i], S[0]);
        simdgroup_store(S[0], Sx[rt][dh], 8, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sv[4], pv[4];
        bool valid[4];
        float mx = -3.0e38f;
#pragma clang loop unroll(full)
        for (uint c = 0; c < 4; c++) {
            const uint key = lc + c;
            valid[c] = kpos[key] >= 0;
            sv[c] = valid[c] ? Sx[rt][key >> 3][lr * 8 + (key & 7u)] : -3.0e38f;
            mx = max(mx, sv[c]);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        const float m_new = max(m_row, mx);
        const float corr = exp(m_row - m_new);
        float rs = 0.0f;
#pragma clang loop unroll(full)
        for (uint c = 0; c < 4; c++) {
            pv[c] = valid[c] ? exp(sv[c] - m_new) : 0.0f;
            rs += pv[c];
            Ps[sgitg][lr * 16 + lc + c] = (half)pv[c];
        }
        rs += simd_shuffle_xor(rs, 1);
        rs += simd_shuffle_xor(rs, 2);
        l_row = l_row * corr + rs;
        m_row = m_new;
        const bool rescale = simd_any(corr != 1.0f);
        if (rescale) {
            for (uint i = tiisg; i < 64; i += 32) Dg[sgitg][i] = (i >> 3) == (i & 7u) ? simd_shuffle(corr, (ushort)((i >> 3) * 4)) : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (rescale) {
            simdgroup_float8x8 Dm;
            simdgroup_load(Dm, Dg[sgitg], 8, 0, false);
#pragma clang loop unroll(full)
            for (uint j = 0; j < 16; j++) { simdgroup_float8x8 t; simdgroup_multiply(t, Dm, O[j]); O[j] = t; }
        }
        simdgroup_half8x8 P0, P1;
        simdgroup_load(P0, Ps[sgitg], 16, 0, false);
        simdgroup_load(P1, Ps[sgitg] + 8, 16, 0, false);
#pragma clang loop unroll(full)
        for (uint j = 0; j < 16; j++) {
            simdgroup_half8x8 V0, V1;
            simdgroup_load(V0, Vs + dh * 128 + j * 8, D, 0, false);
            simdgroup_load(V1, Vs + 8 * D + dh * 128 + j * 8, D, 0, false);
            simdgroup_multiply_accumulate(O[j], P0, V0, O[j]);
            simdgroup_multiply_accumulate(O[j], P1, V1, O[j]);
        }
    }

    /* normalize, then hand the tile to the epilogue through the K/V area */
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const float inv = l_row > 0.0f ? 1.0f / l_row : 0.0f;
        for (uint i = tiisg; i < 64; i += 32) Dg[sgitg][i] = (i >> 3) == (i & 7u) ? simd_shuffle(inv, (ushort)((i >> 3) * 4)) : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 Dm;
        simdgroup_load(Dm, Dg[sgitg], 8, 0, false);
        threadgroup float *Osc = (threadgroup float *)KV + (rt * 8) * D + dh * 128;
#pragma clang loop unroll(full)
        for (uint j = 0; j < 16; j++) {
            simdgroup_float8x8 t;
            simdgroup_multiply(t, Dm, O[j]);
            simdgroup_store(t, Osc + j * 8, D, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 16 * D; i += 128) {
        const uint r = i / D, d = i % D;
        if (r >= group) continue;
        const uint64_t o = ((uint64_t)tok * H + kvh * group + r) * D + d;
        out[o] = ((threadgroup float *)KV)[r * D + d] * qwen4_sigmoid(gate[o]);
    }
}

/* --- routed experts ----------------------------------------------------- */

#define QWEN4_MOE_NSG 4
#define QWEN4_MOE_NR0 2

struct ds4_metal_args_qwen4_moe {
    uint32_t n_tokens;
    uint32_t n_slots;      /* routed slots; slot n_slots is the shared expert when has_shared */
    uint32_t in_dim;       /* row length of the expert matrix */
    uint32_t out_rows;     /* rows per expert */
    uint32_t weight_type;  /* 0 f32, 1 f16, 6 q5_0, 8 q8_0, 10 q2_K, 11 q3_K, 12 q4_K, 13 q5_K, 14 q6_K, 16 iq2_xxs,
                            * 17 iq2_xs, 18 iq3_xxs, 20 iq4_nl, 21 iq3_s, 22 iq2_s, 23 iq4_xs, 39 mxfp4, 42 q2_0 */
    uint32_t row_bytes;
    uint64_t expert_bytes;
    uint32_t has_shared;
    uint32_t shared_type;
    uint32_t shared_row_bytes;
    uint32_t n_total_expert;
    uint32_t list_cap;     /* grouped kernels: row stride of the per-expert pair lists */
    uint32_t phase;        /* *_addr kernels: 0 every pair, 1 all but pending, 2 pending only */
};

/* GSQ-RCO quant types (ggml-quants.c dequantizers @931351ea, MIT; the CPU
 * rows in ds4_quants.h). One simdgroup per row: for 256-weight super-blocks
 * lane t takes sub-block t % 8 of blocks t / 8, t / 8 + 4, ...; the 32/64
 * weight blocks go round-robin. Each returns the lane's partial sum. */
/* Q3_K scale s (0..15) minus 32 (ggml's aux[] unpacking per scale; ds4_quants.h dq_q3_k_scale) */
static inline int qwen4_q3_k_scale(device const uchar *sc, uint s) {
    const uint lo = s < 8u ? (uint)(sc[s] & 0xFu) : (uint)(sc[s - 8u] >> 4);
    const uint hi = ((uint)sc[8u + s % 4u] >> (2u * (s / 4u))) & 3u;
    return (int)(lo | (hi << 4)) - 32;
}

/* Q3_K, 110-byte super-blocks: lane t takes 32-value group g = t % 8 (half h = g / 4, bit pair j = g % 4) */
static inline float qwen4_lane_q3_k(device const uchar *row, device const float *x, uint in_dim, ushort tiisg) {
    const uint nb = in_dim / 256u, g = tiisg % 8u, h = g / 4u, j = g % 4u;
    float acc = 0.0f;
    for (uint ib = tiisg / 8u; ib < nb; ib += 4u) {
        device const uchar *blk = row + (uint64_t)ib * 110u;
        device const float *y = x + ib * 256u + g * 32u;
        float part0 = 0.0f, part1 = 0.0f;
        for (uint l = 0; l < 16u; l++) {
            part0 += (float)((int)((blk[32u + 32u * h + l] >> (2u * j)) & 3u) - (((blk[l] >> (4u * h + j)) & 1u) ? 0 : 4)) * y[l];
            part1 += (float)((int)((blk[48u + 32u * h + l] >> (2u * j)) & 3u) - (((blk[16u + l] >> (4u * h + j)) & 1u) ? 0 : 4)) * y[16u + l];
        }
        const uint s0 = 8u * h + 2u * j;
        acc += (float)(*(device const half *)(blk + 108u)) *
               ((float)qwen4_q3_k_scale(blk + 96u, s0) * part0 + (float)qwen4_q3_k_scale(blk + 96u, s0 + 1u) * part1);
    }
    return acc;
}

/* Q5_0, 22-byte blocks of 32 round-robin over the lanes; byte reads (blocks are only 2-aligned) */
static inline float qwen4_lane_q5_0(device const uchar *row, device const float *x, uint in_dim, ushort tiisg) {
    float acc = 0.0f;
    for (uint ib = tiisg; ib < in_dim / 32u; ib += 32u) {
        device const uchar *blk = row + (uint64_t)ib * 22u;
        const uint qh = (uint)blk[2] | ((uint)blk[3] << 8) | ((uint)blk[4] << 16) | ((uint)blk[5] << 24);
        device const float *y = x + ib * 32u;
        float part = 0.0f;
        for (uint j = 0; j < 16u; j++) {
            part += (float)((int)((blk[6u + j] & 0xFu) | (((qh >> j) & 1u) << 4)) - 16) * y[j] +
                    (float)((int)((blk[6u + j] >> 4) | (((qh >> (j + 16u)) & 1u) << 4)) - 16) * y[j + 16u];
        }
        acc += (float)(*(device const half *)blk) * part;
    }
    return acc;
}

static inline float qwen4_lane_iq2_xs(device const uchar *row, device const float *x, uint in_dim, ushort tiisg) {
    const uint nb = in_dim / 256u, ib32 = tiisg % 8u;
    float acc = 0.0f;
    for (uint ib = tiisg / 8u; ib < nb; ib += 4u) {
        device const uchar *blk = row + (uint64_t)ib * 74u;
        const float d = (float)(*(device const half *)blk);
        const uint sc = blk[66u + ib32];
        const float db0 = d * (0.5f + (float)(sc & 0xfu)) * 0.25f, db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        device const ushort *qs = (device const ushort *)(blk + 2u) + 4u * ib32;
        device const float *y = x + ib * 256u + ib32 * 32u;
        for (uint l = 0; l < 4u; l++) {
            const uint q = qs[l];
            constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2xs_grid + (q & 511u));
            const uint signs = ds4_metal_ksigns_iq2xs[q >> 9];
            float part = 0.0f;
            for (uint j = 0; j < 8u; j++) part += (float)grid[j] * (((signs >> j) & 1u) ? -y[l * 8u + j] : y[l * 8u + j]);
            acc += (l < 2u ? db0 : db1) * part;
        }
    }
    return acc;
}

static inline float qwen4_lane_iq2_s(device const uchar *row, device const float *x, uint in_dim, ushort tiisg) {
    const uint nb = in_dim / 256u, ib32 = tiisg % 8u;
    float acc = 0.0f;
    for (uint ib = tiisg / 8u; ib < nb; ib += 4u) {
        device const uchar *blk = row + (uint64_t)ib * 82u;
        const float d = (float)(*(device const half *)blk);
        device const uchar *qs = blk + 2u + 4u * ib32, *signs = blk + 34u + 4u * ib32;
        const uint qh = blk[66u + ib32], sc = blk[74u + ib32];
        const float db0 = d * (0.5f + (float)(sc & 0xfu)) * 0.25f, db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        device const float *y = x + ib * 256u + ib32 * 32u;
        for (uint l = 0; l < 4u; l++) {
            constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2s_grid + ((uint)qs[l] | ((qh << (8u - 2u * l)) & 0x300u)));
            const uint s = signs[l];
            float part = 0.0f;
            for (uint j = 0; j < 8u; j++) part += (float)grid[j] * (((s >> j) & 1u) ? -y[l * 8u + j] : y[l * 8u + j]);
            acc += (l < 2u ? db0 : db1) * part;
        }
    }
    return acc;
}

static inline float qwen4_lane_iq3_xxs(device const uchar *row, device const float *x, uint in_dim, ushort tiisg) {
    const uint nb = in_dim / 256u, ib32 = tiisg % 8u;
    float acc = 0.0f;
    for (uint ib = tiisg / 8u; ib < nb; ib += 4u) {
        device const uchar *blk = row + (uint64_t)ib * 98u;
        const float d = (float)(*(device const half *)blk);
        device const uchar *qs = blk + 2u + 8u * ib32;
        device const ushort *ss = (device const ushort *)(blk + 66u) + 2u * ib32;
        const uint aux = (uint)ss[0] | ((uint)ss[1] << 16);
        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        device const float *y = x + ib * 256u + ib32 * 32u;
        for (uint l = 0; l < 4u; l++) {
            const uint signs = ds4_metal_ksigns_iq2xs[(aux >> (7u * l)) & 127u];
            constant const uchar *g1 = (constant const uchar *)(ds4_metal_iq3xxs_grid + qs[2u * l]);
            constant const uchar *g2 = (constant const uchar *)(ds4_metal_iq3xxs_grid + qs[2u * l + 1u]);
            float part = 0.0f;
            for (uint j = 0; j < 4u; j++) {
                part += (float)g1[j] * (((signs >> j) & 1u) ? -y[l * 8u + j] : y[l * 8u + j]);
                part += (float)g2[j] * (((signs >> (j + 4u)) & 1u) ? -y[l * 8u + 4u + j] : y[l * 8u + 4u + j]);
            }
            acc += db * part;
        }
    }
    return acc;
}

static inline float qwen4_lane_iq3_s(device const uchar *row, device const float *x, uint in_dim, ushort tiisg) {
    const uint nb = in_dim / 256u, ib32 = tiisg % 8u;
    float acc = 0.0f;
    for (uint ib = tiisg / 8u; ib < nb; ib += 4u) {
        device const uchar *blk = row + (uint64_t)ib * 110u;
        const float d = (float)(*(device const half *)blk);
        device const uchar *qs = blk + 2u + 8u * ib32, *signs = blk + 74u + 4u * ib32;
        const uint qh = blk[66u + ib32];
        const float db = d * (float)(1u + 2u * ((blk[106u + ib32 / 2u] >> (4u * (ib32 & 1u))) & 0xfu));
        device const float *y = x + ib * 256u + ib32 * 32u;
        for (uint l = 0; l < 4u; l++) {
            constant const uchar *g1 = (constant const uchar *)(ds4_metal_iq3s_grid + ((uint)qs[2u * l] | ((qh << (8u - 2u * l)) & 256u)));
            constant const uchar *g2 = (constant const uchar *)(ds4_metal_iq3s_grid + ((uint)qs[2u * l + 1u] | ((qh << (7u - 2u * l)) & 256u)));
            const uint s = signs[l];
            float part = 0.0f;
            for (uint j = 0; j < 4u; j++) {
                part += (float)g1[j] * (((s >> j) & 1u) ? -y[l * 8u + j] : y[l * 8u + j]);
                part += (float)g2[j] * (((s >> (j + 4u)) & 1u) ? -y[l * 8u + 4u + j] : y[l * 8u + 4u + j]);
            }
            acc += db * part;
        }
    }
    return acc;
}

static inline float qwen4_lane_iq4_nl(device const uchar *row, device const float *x, uint in_dim, ushort tiisg) {
    float acc = 0.0f;
    for (uint ib = tiisg; ib < in_dim / 32u; ib += 32u) {
        device const uchar *blk = row + (uint64_t)ib * 18u;
        device const float *y = x + ib * 32u;
        float part = 0.0f;
        for (uint j = 0; j < 16u; j++) {
            part += (float)ds4_metal_kvalues_iq4nl[blk[2u + j] & 0xfu] * y[j] +
                    (float)ds4_metal_kvalues_iq4nl[blk[2u + j] >> 4] * y[j + 16u];
        }
        acc += (float)(*(device const half *)blk) * part;
    }
    return acc;
}

static inline float qwen4_lane_iq4_xs(device const uchar *row, device const float *x, uint in_dim, ushort tiisg) {
    const uint nb = in_dim / 256u, ib32 = tiisg % 8u;
    float acc = 0.0f;
    for (uint ib = tiisg / 8u; ib < nb; ib += 4u) {
        device const uchar *blk = row + (uint64_t)ib * 136u;
        const uint scales_h = (uint)*(device const ushort *)(blk + 2u);
        const int ls = (int)(((blk[4u + ib32 / 2u] >> (4u * (ib32 % 2u))) & 0xfu) | (((scales_h >> (2u * ib32)) & 3u) << 4));
        device const uchar *qs = blk + 8u + 16u * ib32;
        device const float *y = x + ib * 256u + ib32 * 32u;
        float part = 0.0f;
        for (uint j = 0; j < 16u; j++) {
            part += (float)ds4_metal_kvalues_iq4nl[qs[j] & 0xfu] * y[j] +
                    (float)ds4_metal_kvalues_iq4nl[qs[j] >> 4] * y[j + 16u];
        }
        acc += (float)(*(device const half *)blk) * (float)(ls - 32) * part;
    }
    return acc;
}

static inline float qwen4_lane_q2_0(device const uchar *row, device const float *x, uint in_dim, ushort tiisg) {
    float acc = 0.0f;
    for (uint ib = tiisg; ib < in_dim / 64u; ib += 32u) {
        device const uchar *blk = row + (uint64_t)ib * 18u;
        device const float *y = x + ib * 64u;
        float part = 0.0f;
        for (uint j = 0; j < 64u; j++) part += (float)((int)((blk[2u + j / 4u] >> ((j % 4u) * 2u)) & 3u) - 1) * y[j];
        acc += (float)(*(device const half *)blk) * part;
    }
    return acc;
}

static inline float qwen4_lane_q5_k(device const uchar *row, device const float *x, uint in_dim, ushort tiisg) {
    const uint nb = in_dim / 256u, g = tiisg % 8u;
    float acc = 0.0f;
    for (uint ib = tiisg / 8u; ib < nb; ib += 4u) {
        device const uchar *blk = row + (uint64_t)ib * 176u;
        const float d = (float)(*(device const half *)blk), dmin = (float)(*(device const half *)(blk + 2u));
        device const uchar *sc = blk + 4u;
        uint s, m;
        if (g < 4u) { s = sc[g] & 63u; m = sc[g + 4u] & 63u; }
        else { s = (sc[g + 4u] & 0xfu) | ((sc[g - 4u] >> 6) << 4); m = (sc[g + 4u] >> 4) | ((sc[g] >> 6) << 4); }
        device const uchar *qh = blk + 16u, *ql = blk + 48u + 32u * (g / 2u);
        device const float *y = x + ib * 256u + g * 32u;
        float part = 0.0f, ysum = 0.0f;
        for (uint l = 0; l < 32u; l++) {
            const uint lo = (g & 1u) ? (uint)(ql[l] >> 4) : (uint)(ql[l] & 0xfu);
            part += (float)(lo + (((qh[l] >> g) & 1u) << 4)) * y[l];
            ysum += y[l];
        }
        acc += d * (float)s * part - dmin * (float)m * ysum;
    }
    return acc;
}

static inline float qwen4_lane_q6_k(device const uchar *row, device const float *x, uint in_dim, ushort tiisg) {
    const uint nb = in_dim / 256u, g = tiisg % 8u, h = g / 4u, k = g % 4u;
    float acc = 0.0f;
    for (uint ib = tiisg / 8u; ib < nb; ib += 4u) {
        device const uchar *blk = row + (uint64_t)ib * 210u;
        device const uchar *ql = blk + 64u * h + ((k & 1u) ? 32u : 0u), *qh = blk + 128u + 32u * h;
        device const char *sc = (device const char *)(blk + 192u + 8u * h);
        device const float *y = x + ib * 256u + 128u * h + 32u * k;
        float part0 = 0.0f, part1 = 0.0f;
        for (uint l = 0; l < 32u; l++) {
            const uint lo = (k < 2u) ? (uint)(ql[l] & 0xfu) : (uint)(ql[l] >> 4);
            const float q = (float)((int)(lo | (((qh[l] >> (2u * k)) & 3u) << 4)) - 32);
            if (l < 16u) part0 += q * y[l]; else part1 += q * y[l];
        }
        acc += (float)(*(device const half *)(blk + 208u)) * ((float)sc[2u * k] * part0 + (float)sc[2u * k + 1u] * part1);
    }
    return acc;
}

/* dot of one quantized expert row with x, lanes split as in the K3 kernels:
 * ix = block stride, it = element pair inside the block */
static inline float qwen4_row_dot(device const char *row, device const float *x,
                                  uint weight_type, uint in_dim, ushort tiisg, bool trimmed) {
    float acc = 0.0f;
    if (weight_type == 8) {
        const short ix = tiisg / 8, it = tiisg % 8;
        const uint nb = in_dim / 32;
        for (uint ib = (uint)ix; ib < nb; ib += 4) {
            device const char *b = row + (uint64_t)ib * 34;
            device const float *y = x + ib * 32 + (uint)it * 2;
            const float d = (float)(*(device const half *)b);
            device const char *q = b + 2 + it * 2;
            acc += d * (y[0] * (float)q[0] + y[1] * (float)q[1] +
                        y[16] * (float)q[16] + y[17] * (float)q[17]);
        }
    } else if (weight_type == 39) {
        const short ix = tiisg / 8, it = tiisg % 8;
        const uint nb = in_dim / 32;
        for (uint ib = (uint)ix; ib < nb; ib += 4) {
            device const uchar *b = (device const uchar *)(row + (uint64_t)ib * 17);
            device const float *y = x + ib * 32 + (uint)it * 2;
            const float d = ds4_metal_e8m0_to_f32(b[0]);
            const uint q0 = b[1 + it * 2], q1 = b[2 + it * 2];
            acc += d * (y[0] * ds4_metal_mxfp4_values[q0 & 0xfu] +
                        y[1] * ds4_metal_mxfp4_values[q1 & 0xfu] +
                        y[16] * ds4_metal_mxfp4_values[q0 >> 4] +
                        y[17] * ds4_metal_mxfp4_values[q1 >> 4]);
        }
    } else if (weight_type == 2) {
        const short ix = tiisg / 8, it = tiisg % 8;
        const uint nb = in_dim / 32;
        for (uint ib = (uint)ix; ib < nb; ib += 4) {
            device const uchar *b = (device const uchar *)(row + (uint64_t)ib * 18);
            device const float *y = x + ib * 32 + (uint)it * 2;
            const float d = (float)(*(device const half *)b);
            const uint q0 = b[2 + it * 2], q1 = b[3 + it * 2];
            acc += d * (y[0] * ((float)(q0 & 0xfu) - 8.0f) + y[1] * ((float)(q1 & 0xfu) - 8.0f) +
                        y[16] * ((float)(q0 >> 4) - 8.0f) + y[17] * ((float)(q1 >> 4) - 8.0f));
        }
    } else if (weight_type == 12) {
        /* q4_K: 256-element super-blocks (d, dmin, 12 packed 6-bit scale/min pairs, 128 nibble bytes);
         * lane owns 8 consecutive elements of every block: group = lane/4, l = (lane%4)*8.
         * Padded Q4_K down rows (768 physical / 640 logical) round up to full
         * blocks like Q2_K and skip the activation tail. */
        const uint nb = (in_dim + 255u) / 256u;
        const uint group = tiisg / 4, l = (tiisg % 4) * 8;
        for (uint ib = 0; ib < nb; ib++) {
            device const uchar *blk = (device const uchar *)(row + (uint64_t)ib * 144);
            const float d = (float)(*(device const half *)blk);
            const float dmin = (float)(*(device const half *)(blk + 2));
            device const uchar *sc = blk + 4;
            uint s, mn;
            if (group < 4) { s = sc[group] & 63u; mn = sc[group + 4] & 63u; }
            else { s = (sc[group + 4] & 0xFu) | ((sc[group - 4] & 0xC0u) >> 2); mn = (sc[group + 4] >> 4) | ((sc[group] & 0xC0u) >> 2); }
            const float ds = d * (float)s, dm = dmin * (float)mn;
            device const uchar *qs = blk + 16 + (group >> 1) * 32 + l;
            const uint shift = (group & 1u) * 4u;
            device const float *y = x + ib * 256 + group * 32 + l;
            for (uint i = 0; i < 8; i++) {
                /* Padded Q4_K down weights have no corresponding activation tail. */
                if (ib * 256u + group * 32u + l + i >= in_dim) continue;
                acc += (ds * (float)((qs[i] >> shift) & 0xFu) - dm) * y[i];
            }
        }
    } else if (weight_type == 10) {
        /* q2_K: 84-byte super-blocks of 256 (16 scale/min nibble pairs, 64 packed 2-bit bytes, d, dmin);
         * lane owns 8 consecutive elements: group = lane/2 (16 per block), l = (lane%2)*8 */
        const uint nb = (in_dim + 255u) / 256u;
        const uint group = tiisg / 2, l = (tiisg % 2) * 8;
        const uint q_base = 32u * (group / 8u) + 16u * (group & 1u), shift = ((group / 2u) & 3u) * 2u;
        for (uint ib = 0; ib < nb; ib++) {
            /* Padded Q2_K down weights have no corresponding activation tail. */
            if (ib * 256u + group * 16u + l >= in_dim) continue;
            const bool last = trimmed && (in_dim % 256u) != 0u && ib + 1u == nb;
            device const uchar *blk = (device const uchar *)(row + (uint64_t)ib * 84);
            const uint d_off = last ? qwen4_q2k_d_off(in_dim) : 80u;
            const float d = (float)(*(device const half *)(blk + d_off));
            const float dmin = (float)(*(device const half *)(blk + d_off + 2u));
            const uint sc = blk[group];
            const float ds = d * (float)(sc & 0xFu), dm = dmin * (float)(sc >> 4);
            device const uchar *qs = blk + 16 + q_base + l;
            device const float *y = x + ib * 256 + group * 16 + l;
            for (uint i = 0; i < 8; i++) acc += (ds * (float)((qs[i] >> shift) & 3u) - dm) * y[i];
        }
    } else if (weight_type == 16) {
        /* iq2_xxs: 66-byte super-blocks of 256 (d, 8 x 4 u16: 4 grid bytes + 28 sign bits + 4-bit
         * scale per 32); lane owns one 8-value grid entry: sub-block = lane/4, entry = lane%4 */
        const uint nb = in_dim / 256;
        const uint ib32 = tiisg / 4, j = tiisg % 4;
        for (uint ib = 0; ib < nb; ib++) {
            device const uchar *blk = (device const uchar *)(row + (uint64_t)ib * 66);
            const float d = (float)(*(device const half *)blk);
            device const ushort *q2 = (device const ushort *)(blk + 2) + 4 * ib32;
            const uint aux_g = (uint)q2[0] | ((uint)q2[1] << 16);
            const uint aux_s = (uint)q2[2] | ((uint)q2[3] << 16);
            const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
            constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2xxs_grid + ((aux_g >> (8 * j)) & 0xFFu));
            const uint signs = ds4_metal_ksigns_iq2xs[(aux_s >> (7 * j)) & 127u];
            device const float *y = x + ib * 256 + ib32 * 32 + j * 8;
            float part = 0.0f;
            for (uint i = 0; i < 8; i++) part += (float)grid[i] * ((signs >> i) & 1u ? -y[i] : y[i]);
            acc += dl * part;
        }
    } else if (weight_type == 17) {
        acc = qwen4_lane_iq2_xs((device const uchar *)row, x, in_dim, tiisg);
    } else if (weight_type == 22) {
        acc = qwen4_lane_iq2_s((device const uchar *)row, x, in_dim, tiisg);
    } else if (weight_type == 18) {
        acc = qwen4_lane_iq3_xxs((device const uchar *)row, x, in_dim, tiisg);
    } else if (weight_type == 21) {
        acc = qwen4_lane_iq3_s((device const uchar *)row, x, in_dim, tiisg);
    } else if (weight_type == 20) {
        acc = qwen4_lane_iq4_nl((device const uchar *)row, x, in_dim, tiisg);
    } else if (weight_type == 23) {
        acc = qwen4_lane_iq4_xs((device const uchar *)row, x, in_dim, tiisg);
    } else if (weight_type == 42) {
        acc = qwen4_lane_q2_0((device const uchar *)row, x, in_dim, tiisg);
    } else if (weight_type == 11) {
        acc = qwen4_lane_q3_k((device const uchar *)row, x, in_dim, tiisg);
    } else if (weight_type == 6) {
        acc = qwen4_lane_q5_0((device const uchar *)row, x, in_dim, tiisg);
    } else if (weight_type == 13) {
        acc = qwen4_lane_q5_k((device const uchar *)row, x, in_dim, tiisg);
    } else if (weight_type == 14) {
        acc = qwen4_lane_q6_k((device const uchar *)row, x, in_dim, tiisg);
    } else if (weight_type == 30) {
        device const ushort *w = (device const ushort *)row;
        for (uint i = tiisg * 4; i < in_dim; i += 128) {
            acc += as_type<float>((uint)w[i] << 16) * x[i] + as_type<float>((uint)w[i + 1] << 16) * x[i + 1] +
                   as_type<float>((uint)w[i + 2] << 16) * x[i + 2] + as_type<float>((uint)w[i + 3] << 16) * x[i + 3];
        }
    } else if (weight_type == 1) {
        device const half *w = (device const half *)row;
        for (uint i = tiisg * 4; i < in_dim; i += 128) {
            acc += (float)w[i] * x[i] + (float)w[i + 1] * x[i + 1] + (float)w[i + 2] * x[i + 2] + (float)w[i + 3] * x[i + 3];
        }
    } else {
        device const float *w = (device const float *)row;
        for (uint i = tiisg * 4; i < in_dim; i += 128) {
            acc += w[i] * x[i] + w[i + 1] * x[i + 1] + w[i + 2] * x[i + 2] + w[i + 3] * x[i + 3];
        }
    }
    return simd_sum(acc);
}

/* Paired Q8_0 row dot for T=2 (shared expert weight read once for both tokens). */
static inline float2 qwen4_row_dot_q8_pair(device const char *row, device const float *x0,
                                           device const float *x1, uint in_dim, ushort tiisg) {
    float a0 = 0.0f, a1 = 0.0f;
    const short ix = tiisg / 8, it = tiisg % 8;
    const uint nb = in_dim / 32u;
    for (uint ib = (uint)ix; ib < nb; ib += 4u) {
        device const char *b = row + (uint64_t)ib * 34u;
        const float d = (float)(*(device const half *)b);
        device const char *q = b + 2u + it * 2;
        const float q0 = (float)q[0], q1 = (float)q[1], q16 = (float)q[16], q17 = (float)q[17];
        device const float *y0 = x0 + ib * 32u + (uint)it * 2u;
        device const float *y1 = x1 + ib * 32u + (uint)it * 2u;
        a0 += d * (y0[0] * q0 + y0[1] * q1 + y0[16] * q16 + y0[17] * q17);
        a1 += d * (y1[0] * q0 + y1[1] * q1 + y1[16] * q16 + y1[17] * q17);
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

/* --- small multi-output GEMV (rows via the generic row dot) ------------- */

struct ds4_metal_args_qwen4_gemv {
    uint32_t n_tokens;
    uint32_t in_dim;
    uint32_t n_out;
    uint32_t zero;      /* must stay 0: kernel_qwen4_gsq_mv XORs every weight with it */
    uint32_t out_rows[4];
    uint32_t types[4];
    uint32_t row_bytes[4];
};

/* Up to four projections of the same input in one dispatch (e.g. the
 * attention k/v/indexer-q/indexer-k rows); also the fallback for weight types
 * the tuned dense GEMV lacks (bf16).  One simdgroup per two rows. */
kernel void kernel_qwen4_multi_gemv(
        constant ds4_metal_args_qwen4_gemv & args,
        device const float *x,          /* [T][in_dim] */
        device const char  *w0,
        device const char  *w1,
        device const char  *w2,
        device const char  *w3,
        device float       *o0,         /* [T][out_rows[i]] */
        device float       *o1,
        device float       *o2,
        device float       *o3,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    const uint total = args.out_rows[0] + args.out_rows[1] + args.out_rows[2] + args.out_rows[3];
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const uint r0 = (tgpig.x * 4 + (uint)sgitg) * 2;
    for (uint r = r0; r < r0 + 2 && r < total; r++) {
        uint i = 0, local = r;
        while (i + 1 < args.n_out && local >= args.out_rows[i]) { local -= args.out_rows[i]; i++; }
        device const char *w = i == 0 ? w0 : i == 1 ? w1 : i == 2 ? w2 : w3;
        device float *o = i == 0 ? o0 : i == 1 ? o1 : i == 2 ? o2 : o3;
        const float v = qwen4_row_dot(w + (uint64_t)local * args.row_bytes[i], xt, args.types[i], args.in_dim, tiisg,
                                     qwen4_q2k_trimmed(args.in_dim, args.row_bytes[i]));
        if (tiisg == 0) o[(uint64_t)tok * args.out_rows[i] + local] = v;
    }
}

static inline void qwen4_gsq_deq8(device const char *row, uint b, uint q, uint type, thread float *v);

/* one row of kernel_qwen4_gsq_mv for a constant type: lane = 16-value chunk */
/* `opaque` is a runtime zero: the weights pass through it as opaque values, so
 * the compiler cannot fuse the dequantization into the dot product differently
 * for one token than for several, and a column's sum is the same in every R1. */
template <uint TYPE, uint R1>
static inline void qwen4_gsq_mv_loop(device const char *row, device const float *x, uint in_dim, uint t0, uint nt,
                                     uint opaque, ushort tiisg, thread float *acc) {
    for (uint t = 0; t < R1; t++) acc[t] = 0.0f;
    for (uint c = tiisg; c < in_dim / 16u; c += 32u) {
        float wv[16];
        qwen4_gsq_deq8(row, c / 2u, (c % 2u) * 2u, TYPE, wv);
        qwen4_gsq_deq8(row, c / 2u, (c % 2u) * 2u + 1u, TYPE, wv + 8);
        for (uint i = 0; i < 16u; i++) wv[i] = as_type<float>(as_type<uint>(wv[i]) ^ opaque);
        for (uint t = 0; t < R1; t++) {
            if (t < nt) {
                device const float4 *xv = (device const float4 *)(x + (uint64_t)(t0 + t) * in_dim + c * 16u);
                float s = 0.0f;
                for (uint j = 0; j < 4u; j++) {
                    const float4 y = xv[j];
                    s += wv[4u * j] * y.x + wv[4u * j + 1u] * y.y + wv[4u * j + 2u] * y.z + wv[4u * j + 3u] * y.w;
                }
                acc[t] += s;
            }
        }
    }
}

/* Dense GSQ-RCO and BF16 rows over R1 tokens (decode, MTP verify, batches up
 * to 8): each lane dequantizes a 16-value chunk once into registers and dots
 * it with the R1 activation columns; one simdgroup per row.  A column's sum
 * does not depend on R1, so a verify row matches the one-token row. */
template <uint R1>
kernel void kernel_qwen4_gsq_mv(
        constant ds4_metal_args_qwen4_gemv & args,
        device const float *x,          /* [T][in_dim] */
        device const char  *w0,
        device const char  *w1,
        device const char  *w2,
        device const char  *w3,
        device float       *o0,         /* [T][out_rows[i]] */
        device float       *o1,
        device float       *o2,
        device float       *o3,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint total = args.out_rows[0] + args.out_rows[1] + args.out_rows[2] + args.out_rows[3];
    const uint r = tgpig.x * 4 + (uint)sgitg;
    if (r >= total) return;
    uint i = 0, local = r;
    while (i + 1 < args.n_out && local >= args.out_rows[i]) { local -= args.out_rows[i]; i++; }
    device const char *row = (i == 0 ? w0 : i == 1 ? w1 : i == 2 ? w2 : w3) + (uint64_t)local * args.row_bytes[i];
    device float *o = i == 0 ? o0 : i == 1 ? o1 : i == 2 ? o2 : o3;
    const uint t0 = tgpig.y * R1;
    const uint nt = min(R1, args.n_tokens - t0);
    float acc[R1];
    /* the type is constant inside each loop, so the dequantizer folds to one
     * type and its two halves of a chunk share their block header reads */
    switch (args.types[i]) {
    case 6: qwen4_gsq_mv_loop<6, R1>(row, x, args.in_dim, t0, nt, args.zero, tiisg, acc); break;
    case 11: qwen4_gsq_mv_loop<11, R1>(row, x, args.in_dim, t0, nt, args.zero, tiisg, acc); break;
    case 12: qwen4_gsq_mv_loop<12, R1>(row, x, args.in_dim, t0, nt, args.zero, tiisg, acc); break;
    case 13: qwen4_gsq_mv_loop<13, R1>(row, x, args.in_dim, t0, nt, args.zero, tiisg, acc); break;
    case 14: qwen4_gsq_mv_loop<14, R1>(row, x, args.in_dim, t0, nt, args.zero, tiisg, acc); break;
    case 17: qwen4_gsq_mv_loop<17, R1>(row, x, args.in_dim, t0, nt, args.zero, tiisg, acc); break;
    case 18: qwen4_gsq_mv_loop<18, R1>(row, x, args.in_dim, t0, nt, args.zero, tiisg, acc); break;
    case 20: qwen4_gsq_mv_loop<20, R1>(row, x, args.in_dim, t0, nt, args.zero, tiisg, acc); break;
    case 21: qwen4_gsq_mv_loop<21, R1>(row, x, args.in_dim, t0, nt, args.zero, tiisg, acc); break;
    case 22: qwen4_gsq_mv_loop<22, R1>(row, x, args.in_dim, t0, nt, args.zero, tiisg, acc); break;
    case 23: qwen4_gsq_mv_loop<23, R1>(row, x, args.in_dim, t0, nt, args.zero, tiisg, acc); break;
    case 42: qwen4_gsq_mv_loop<42, R1>(row, x, args.in_dim, t0, nt, args.zero, tiisg, acc); break;
    default: qwen4_gsq_mv_loop<30, R1>(row, x, args.in_dim, t0, nt, args.zero, tiisg, acc); break;
    }
    for (uint t = 0; t < R1; t++) {
        const float v = simd_sum(acc[t]);
        if (tiisg == 0 && t < nt) o[(uint64_t)(t0 + t) * args.out_rows[i] + local] = v;
    }
}

struct ds4_metal_args_inkling2_moe_gsq {
    int32_t out_rows;
    int32_t in_dim;
    int32_t n_used;
    int32_t per_pair;
    int32_t type;
    int32_t nsg;
    int32_t n_pairs;
    uint64_t row_bytes;
    uint64_t expert_stride;
};

/* Inkling routed-expert GEMV over the GSQ-RCO mixed types: one simdgroup per
 * (pair, output row), with the token/expert pair from `ids` on the device.
 * The dequantizer is shared with the dense qwen4 path, so a type only needs
 * its qwen4_gsq_deq8 case (16 and 19 included). */
kernel void kernel_inkling2_moe_gsq(
        constant ds4_metal_args_inkling2_moe_gsq & args,
        device const float * x   [[buffer(1)]],
        device const char  * w   [[buffer(2)]],
        device const int   * ids [[buffer(3)]],
        device       float * dst [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int pair = (int) tgpig.z;
    const int e = ids[pair];
    const int t = pair / args.n_used;
    const int row = (int) tgpig.x * args.nsg + (int) sgitg;
    if (row >= args.out_rows) return;
    const uint64_t xrow = args.per_pair ? (uint64_t) pair : (uint64_t) t;
    device const float *xt = x + xrow * args.in_dim;
    device const char *wr = w + (uint64_t) e * args.expert_stride +
                            (uint64_t) row * args.row_bytes;
    float acc[1];
    switch (args.type) {
    case 16: qwen4_gsq_mv_loop<16, 1>(wr, xt, args.in_dim, 0, 1, 0, tiisg, acc); break;
    case 17: qwen4_gsq_mv_loop<17, 1>(wr, xt, args.in_dim, 0, 1, 0, tiisg, acc); break;
    case 18: qwen4_gsq_mv_loop<18, 1>(wr, xt, args.in_dim, 0, 1, 0, tiisg, acc); break;
    case 19: qwen4_gsq_mv_loop<19, 1>(wr, xt, args.in_dim, 0, 1, 0, tiisg, acc); break;
    case 20: qwen4_gsq_mv_loop<20, 1>(wr, xt, args.in_dim, 0, 1, 0, tiisg, acc); break;
    case 21: qwen4_gsq_mv_loop<21, 1>(wr, xt, args.in_dim, 0, 1, 0, tiisg, acc); break;
    case 22: qwen4_gsq_mv_loop<22, 1>(wr, xt, args.in_dim, 0, 1, 0, tiisg, acc); break;
    case 42: qwen4_gsq_mv_loop<42, 1>(wr, xt, args.in_dim, 0, 1, 0, tiisg, acc); break;
    default: qwen4_gsq_mv_loop<30, 1>(wr, xt, args.in_dim, 0, 1, 0, tiisg, acc); break;
    }
    const float v = simd_sum(acc[0]);
    if (tiisg == 0) dst[(uint64_t) pair * args.out_rows + row] = v;
}

/* Unscaled 8-value code run of one expert row plus its block scale, so the
 * caller can accumulate `scale * dot(codes, y)` once per 32-value group
 * instead of multiplying every dequantized value by the scale.  Types whose
 * dequant is affine with a min fall back to the plain dequantizer with scale 1;
 * the routed experts only use the factorable GSQ types. */
template <uint TYPE>
static inline float qwen4_gsq_codes8(device const char *row, uint b, uint q, thread float *v) {
    if (TYPE == 21) {   /* IQ3_S */
        const uint ib32 = b % 8u;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8u) * 110u);
        const uint qh = blk[66 + ib32], s = blk[74 + 4 * ib32 + q];
        device const uchar *qs = blk + 2 + 8 * ib32 + 2 * q;
        constant const uchar *g1 = (constant const uchar *)(ds4_metal_iq3s_grid + ((uint)qs[0] | ((qh << (8u - 2u * q)) & 256u)));
        constant const uchar *g2 = (constant const uchar *)(ds4_metal_iq3s_grid + ((uint)qs[1] | ((qh << (7u - 2u * q)) & 256u)));
        for (uint i = 0; i < 4u; i++) {
            v[i] = (float)g1[i] * ((s >> i) & 1u ? -1.0f : 1.0f);
            v[4u + i] = (float)g2[i] * ((s >> (i + 4u)) & 1u ? -1.0f : 1.0f);
        }
        return (float)(*(device const half *)blk) *
               (float)(1u + 2u * ((blk[106 + ib32 / 2] >> (4u * (ib32 & 1u))) & 0xFu));
    }
    if (TYPE == 16 || TYPE == 17 || TYPE == 18 || TYPE == 22) {  /* IQ2/IQ3 grid types */
        const uint ib32 = b % 8u;
        float db;
        uint signs;
        constant const uchar *g;
        if (TYPE == 16) {          /* IQ2_XXS: 66-byte super-blocks */
            device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8u) * 66u);
            device const uchar *q8 = blk + 2 + 8 * ib32;
            const uint aux = (uint)q8[4] | ((uint)q8[5] << 8) | ((uint)q8[6] << 16) | ((uint)q8[7] << 24);
            db = (float)(*(device const half *)blk) * (0.5f + (float)(aux >> 28)) * 0.25f;
            g = (constant const uchar *)(ds4_metal_iq2xxs_grid + q8[q]);
            signs = ds4_metal_ksigns_iq2xs[(aux >> (7u * q)) & 127u];
        } else if (TYPE == 17) {   /* IQ2_XS: 74-byte super-blocks */
            device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8u) * 74u);
            const uint sc = blk[66 + ib32];
            db = (float)(*(device const half *)blk) * (0.5f + (float)(q < 2 ? (sc & 0xFu) : (sc >> 4))) * 0.25f;
            const uint gi = ((device const ushort *)(blk + 2))[4 * ib32 + q];
            g = (constant const uchar *)(ds4_metal_iq2xs_grid + (gi & 511u));
            signs = ds4_metal_ksigns_iq2xs[gi >> 9];
        } else if (TYPE == 18) {   /* IQ3_XXS: 98-byte super-blocks */
            device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8u) * 98u);
            device const ushort *ss = (device const ushort *)(blk + 66) + 2 * ib32;
            const uint aux = (uint)ss[0] | ((uint)ss[1] << 16);
            db = (float)(*(device const half *)blk) * (0.5f + (float)(aux >> 28)) * 0.5f;
            signs = ds4_metal_ksigns_iq2xs[(aux >> (7u * q)) & 127u];
            device const uchar *qs = blk + 2 + 8 * ib32 + 2 * q;
            g = (constant const uchar *)(ds4_metal_iq3xxs_grid + qs[0]);
            for (uint i = 0; i < 4u; i++) v[i] = (float)g[i] * ((signs >> i) & 1u ? -1.0f : 1.0f);
            g = (constant const uchar *)(ds4_metal_iq3xxs_grid + qs[1]);
            for (uint i = 0; i < 4u; i++) v[4u + i] = (float)g[i] * ((signs >> (i + 4u)) & 1u ? -1.0f : 1.0f);
            return db;
        } else {                   /* IQ2_S: 82-byte super-blocks */
            device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8u) * 82u);
            const uint qh = blk[66 + ib32], sc = blk[74 + ib32];
            db = (float)(*(device const half *)blk) * (0.5f + (float)(q < 2 ? (sc & 0xFu) : (sc >> 4))) * 0.25f;
            g = (constant const uchar *)(ds4_metal_iq2s_grid +
                ((uint)blk[2 + 4 * ib32 + q] | ((qh << (8u - 2u * q)) & 0x300u)));
            signs = blk[34 + 4 * ib32 + q];
        }
        for (uint i = 0; i < 8u; i++) v[i] = (float)g[i] * ((signs >> i) & 1u ? -1.0f : 1.0f);
        return db;
    }
    if (TYPE == 20 || TYPE == 23) {   /* IQ4_NL / IQ4_XS */
        device const uchar *qs;
        float dl;
        if (TYPE == 20) {
            device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 18u);
            dl = (float)(*(device const half *)blk);
            qs = blk + 2;
        } else {
            const uint ib32 = b % 8u;
            device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8u) * 136u);
            const uint scales_h = (uint)*(device const ushort *)(blk + 2);
            const int ls = (int)(((blk[4 + ib32 / 2] >> (4u * (ib32 % 2u))) & 0xFu) | (((scales_h >> (2u * ib32)) & 3u) << 4));
            dl = (float)(*(device const half *)blk) * (float)(ls - 32);
            qs = blk + 8 + 16 * ib32;
        }
        qs += (q & 1u) * 8;
        const bool hi = q >= 2;
        for (uint i = 0; i < 8u; i++) v[i] = ds4_metal_kvalues_iq4nl[hi ? (qs[i] >> 4) : (qs[i] & 0xFu)];
        return dl;
    }
    if (TYPE == 19) {   /* IQ1_S: value = dl * (grid + delta) */
        const uint ib32 = b % 8u;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8u) * 50u);
        const uint qh = (uint)blk[34 + 2 * ib32] | ((uint)blk[35 + 2 * ib32] << 8);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const uint idx = (uint)blk[2 + 4 * ib32 + q] | (((qh >> (3u * q)) & 7u) << 8);
        const ulong g = ds4_metal_iq1s_grid[idx];
        for (uint i = 0; i < 8u; i++)
            v[i] = (float)(int)(signed char)((g >> (8u * i)) & 0xFFu) + delta;
        return (float)(*(device const half *)blk) * (float)(2u * ((qh >> 12) & 7u) + 1u);
    }
    if (TYPE == 42) {   /* Q2_0 */
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 2u) * 18u);
        device const uchar *qs = blk + 2 + ((b % 2u) * 32u + q * 8u) / 4u;
        for (uint i = 0; i < 8u; i++) {
            const uint c = (qs[i >> 2] >> ((i & 3u) * 2u)) & 3u;
            v[i] = as_type<float>(0x4B000000u | c) - 8388609.0f;
        }
        return (float)(*(device const half *)blk);
    }
    qwen4_gsq_deq8(row, b, q, TYPE, v);
    return 1.0f;
}

/* NR consecutive rows of one expert share the lane's 16 activation values and
 * accumulate `scale * dot(codes, y)`, so the block scale costs one multiply per
 * 16 weights instead of 16.  The routed-expert GEMV is ALU bound well above the
 * streaming floor, so sharing the loads and the scale matters. */
template <uint TYPE, uint NR>
static inline void inkling2_moe_gsq_nr_loop(device const char *er, uint row_bytes, uint row0,
                                            uint out_rows, device const float *xt, uint in_dim,
                                            ushort tiisg, thread float *acc) {
    for (uint r = 0; r < NR; r++) acc[r] = 0.0f;
    for (uint c = tiisg; c < in_dim / 16u; c += 32u) {
        const float4 a = ((device const float4 *)(xt + c * 16u))[0];
        const float4 b = ((device const float4 *)(xt + c * 16u))[1];
        const float4 e = ((device const float4 *)(xt + c * 16u))[2];
        const float4 f = ((device const float4 *)(xt + c * 16u))[3];
        const float y[16] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w,
                              e.x, e.y, e.z, e.w, f.x, f.y, f.z, f.w };
        for (uint r = 0; r < NR; r++) {
            if (row0 + r >= out_rows) break;
            device const char *rowp = er + (uint64_t)(row0 + r) * row_bytes;
            float v[16];
            const float sc = qwen4_gsq_codes8<TYPE>(rowp, c / 2u, (c % 2u) * 2u, v);
            qwen4_gsq_codes8<TYPE>(rowp, c / 2u, (c % 2u) * 2u + 1u, v + 8);
            float p = 0.0f;
            for (uint i = 0; i < 16u; i++) p += v[i] * y[i];
            acc[r] += sc * p;
        }
    }
}

template <uint NR>
kernel void kernel_inkling2_moe_gsq_nr(
        constant ds4_metal_args_inkling2_moe_gsq & args,
        device const float * x   [[buffer(1)]],
        device const char  * w   [[buffer(2)]],
        device const int   * ids [[buffer(3)]],
        device       float * dst [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int pair = (int) tgpig.z;
    const int e = ids[pair];
    const int t = pair / args.n_used;
    const uint nsg = ntg.x / 32u;
    const uint row0 = (tgpig.x * nsg + (uint)sgitg) * NR;
    if (row0 >= (uint)args.out_rows) return;
    const uint64_t xrow = args.per_pair ? (uint64_t) pair : (uint64_t) t;
    device const float *xt = x + xrow * args.in_dim;
    device const char *er = w + (uint64_t) e * args.expert_stride;
    float acc[NR];
    switch (args.type) {
    case 16: inkling2_moe_gsq_nr_loop<16, NR>(er, args.row_bytes, row0, (uint)args.out_rows, xt, (uint)args.in_dim, tiisg, acc); break;
    case 17: inkling2_moe_gsq_nr_loop<17, NR>(er, args.row_bytes, row0, (uint)args.out_rows, xt, (uint)args.in_dim, tiisg, acc); break;
    case 18: inkling2_moe_gsq_nr_loop<18, NR>(er, args.row_bytes, row0, (uint)args.out_rows, xt, (uint)args.in_dim, tiisg, acc); break;
    case 19: inkling2_moe_gsq_nr_loop<19, NR>(er, args.row_bytes, row0, (uint)args.out_rows, xt, (uint)args.in_dim, tiisg, acc); break;
    case 20: inkling2_moe_gsq_nr_loop<20, NR>(er, args.row_bytes, row0, (uint)args.out_rows, xt, (uint)args.in_dim, tiisg, acc); break;
    case 21: inkling2_moe_gsq_nr_loop<21, NR>(er, args.row_bytes, row0, (uint)args.out_rows, xt, (uint)args.in_dim, tiisg, acc); break;
    case 22: inkling2_moe_gsq_nr_loop<22, NR>(er, args.row_bytes, row0, (uint)args.out_rows, xt, (uint)args.in_dim, tiisg, acc); break;
    case 42: inkling2_moe_gsq_nr_loop<42, NR>(er, args.row_bytes, row0, (uint)args.out_rows, xt, (uint)args.in_dim, tiisg, acc); break;
    default: inkling2_moe_gsq_nr_loop<30, NR>(er, args.row_bytes, row0, (uint)args.out_rows, xt, (uint)args.in_dim, tiisg, acc); break;
    }
    for (uint r = 0; r < NR; r++) {
        if (row0 + r >= (uint)args.out_rows) break;
        const float v = simd_sum(acc[r]);
        if (tiisg == 0) dst[(uint64_t)pair * args.out_rows + row0 + r] = v;
    }
}

#define INKLING2_MOE_GSQ_NR_SIG constant ds4_metal_args_inkling2_moe_gsq &, device const float *, \
    device const char *, device const int *, device float *, uint3, ushort, ushort, ushort3
template [[host_name("kernel_inkling2_moe_gsq_nr2")]] kernel void kernel_inkling2_moe_gsq_nr<2>(INKLING2_MOE_GSQ_NR_SIG);
template [[host_name("kernel_inkling2_moe_gsq_nr4")]] kernel void kernel_inkling2_moe_gsq_nr<4>(INKLING2_MOE_GSQ_NR_SIG);
#undef INKLING2_MOE_GSQ_NR_SIG

/* plan layout (int32): counts[128] | offsets[128] | cursor[128] | pad[127] |
 * total_tiles | pad[127] | tilemap[4 * max_tiles].  The tilemap entry is
 * { expert, first_sorted_index, token_count, 0 }. */
#define INK_MOE_PLAN_TILES 512

kernel void kernel_inkling2_moe_group_zero(device int *plan [[buffer(0)]],
                                           uint gid [[thread_position_in_grid]]) {
    if (gid == 0u) {
        for (int i = 0; i < 128; ++i) plan[i] = 0;
        for (int i = 0; i < 128; ++i) plan[256 + i] = 0;
        plan[384] = 0;
    }
}

kernel void kernel_inkling2_moe_group_count(device const int *ids [[buffer(0)]],
                                            device int *plan [[buffer(1)]],
                                            constant uint &n_pairs [[buffer(2)]],
                                            uint gid [[thread_position_in_grid]]) {
    if (gid >= n_pairs) return;
    const int e = ids[gid];
    if (e >= 0 && e < 128) {
        atomic_fetch_add_explicit((device atomic_uint *)(plan + e), 1u,
                                  memory_order_relaxed);
    }
}

kernel void kernel_inkling2_moe_group_plan(device int *plan [[buffer(0)]],
                                           constant int &toks [[buffer(1)]],
                                           uint gid [[thread_position_in_grid]]) {
    if (gid != 0u) return;
    int off = 0, tile = 0;
    const int ntoks = toks > 0 ? toks : 1;
    for (int e = 0; e < 128; ++e) {
        const int n = plan[e];
        plan[128 + e] = off;
        off += n;
        const int nt = (n + ntoks - 1) / ntoks;
        for (int k = 0; k < nt; ++k) {
            device int *slot = plan + INK_MOE_PLAN_TILES + 4 * tile;
            slot[0] = e;
            slot[1] = plan[128 + e] + k * ntoks;
            slot[2] = min(ntoks, n - k * ntoks);
            slot[3] = 0;
            tile++;
        }
    }
    plan[384] = tile;
}

kernel void kernel_inkling2_moe_group_scatter(device const int *ids [[buffer(0)]],
                                              device int *plan [[buffer(1)]],
                                              device int *sorted [[buffer(2)]],
                                              device int *sorted_x [[buffer(3)]],
                                              constant uint &n_used [[buffer(4)]],
                                              constant uint &n_pairs [[buffer(5)]],
                                              uint gid [[thread_position_in_grid]]) {
    if (gid >= n_pairs) return;
    const int e = ids[gid];
    if (e < 0 || e >= 128) return;
    const uint pos = atomic_fetch_add_explicit((device atomic_uint *)(plan + 256 + e), 1u,
                                               memory_order_relaxed);
    const int at = plan[128 + e] + (int) pos;
    sorted[at] = (int) gid;
    sorted_x[at] = n_used ? (int) ((uint) gid / n_used) : (int) gid;
}

#define QWEN4_GSQ_MV_SIG constant ds4_metal_args_qwen4_gemv &, device const float *, device const char *, \
    device const char *, device const char *, device const char *, device float *, device float *, \
    device float *, device float *, uint3, ushort, ushort
template [[host_name("kernel_qwen4_gsq_mv_r1")]] kernel void kernel_qwen4_gsq_mv<1>(QWEN4_GSQ_MV_SIG);
template [[host_name("kernel_qwen4_gsq_mv_r2")]] kernel void kernel_qwen4_gsq_mv<2>(QWEN4_GSQ_MV_SIG);
template [[host_name("kernel_qwen4_gsq_mv_r3")]] kernel void kernel_qwen4_gsq_mv<3>(QWEN4_GSQ_MV_SIG);
template [[host_name("kernel_qwen4_gsq_mv_r4")]] kernel void kernel_qwen4_gsq_mv<4>(QWEN4_GSQ_MV_SIG);
template [[host_name("kernel_qwen4_gsq_mv_r5")]] kernel void kernel_qwen4_gsq_mv<5>(QWEN4_GSQ_MV_SIG);
template [[host_name("kernel_qwen4_gsq_mv_r6")]] kernel void kernel_qwen4_gsq_mv<6>(QWEN4_GSQ_MV_SIG);
template [[host_name("kernel_qwen4_gsq_mv_r7")]] kernel void kernel_qwen4_gsq_mv<7>(QWEN4_GSQ_MV_SIG);
template [[host_name("kernel_qwen4_gsq_mv_r8")]] kernel void kernel_qwen4_gsq_mv<8>(QWEN4_GSQ_MV_SIG);




/* The 16 codes of chunk c (half h of 32-value block b) as floats, and the chunk's scale: the chunk's
 * dot product is scale * sum(code * x), minus mn * sum(x) for Q5_K.  IQ4_XS reads its values and
 * IQ3_S its grid from threadgroup memory. */
template <uint TYPE>
static inline float qwen4_mv2_codes(device const char *row, uint c, threadgroup const float *kv,
                                    threadgroup const uint *grid, thread float *cv, thread float &mn) {
    const uint b = c / 2u, h = c % 2u, ib32 = b % 8u;
    mn = 0.0f;
    if (TYPE == 23) {   /* IQ4_XS: half 0 is the low nibbles of the block's 16 bytes, half 1 the high */
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8u) * 136u);
        const uint scales_h = (uint)*(device const ushort *)(blk + 2);
        const int ls = (int)(((blk[4 + ib32 / 2] >> (4u * (ib32 % 2u))) & 0xFu) | (((scales_h >> (2u * ib32)) & 3u) << 4));
        device const uchar *qs = blk + 8 + 16 * ib32;
        for (uint i = 0; i < 16u; i++) cv[i] = kv[h ? (qs[i] >> 4) : (qs[i] & 0xFu)];
        return (float)(*(device const half *)blk) * (float)(ls - 32);
    }
    if (TYPE == 21) {   /* IQ3_S: two runs of eight, each two grid entries and a sign byte */
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8u) * 110u);
        const uint qh = blk[66 + ib32];
        for (uint k = 0; k < 2u; k++) {
            const uint q = 2u * h + k, s = blk[74 + 4 * ib32 + q];
            device const uchar *qs = blk + 2 + 8 * ib32 + 2 * q;
            const uchar4 g1 = as_type<uchar4>(grid[(uint)qs[0] | ((qh << (8u - 2u * q)) & 256u)]);
            const uchar4 g2 = as_type<uchar4>(grid[(uint)qs[1] | ((qh << (7u - 2u * q)) & 256u)]);
            for (uint i = 0; i < 4u; i++) {
                cv[8u * k + i] = (float)g1[i] * ((s >> i) & 1u ? -1.0f : 1.0f);
                cv[8u * k + 4u + i] = (float)g2[i] * ((s >> (i + 4u)) & 1u ? -1.0f : 1.0f);
            }
        }
        return (float)(*(device const half *)blk) *
               (float)(1u + 2u * ((blk[106 + ib32 / 2] >> (4u * (ib32 & 1u))) & 0xFu));
    }
    /* Q5_K: 5-bit codes, block scale and min */
    device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8u) * 176u);
    const float d = (float)(*(device const half *)blk), dmin = (float)(*(device const half *)(blk + 2));
    device const uchar *sc = blk + 4;
    const uint g = ib32;
    uint s, m;
    if (g < 4) { s = sc[g] & 63u; m = sc[g + 4] & 63u; }
    else { s = (sc[g + 4] & 0xFu) | ((sc[g - 4] >> 6) << 4); m = (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4); }
    for (uint k = 0; k < 2u; k++) {
        const uint l = 16u * h + 8u * k;   /* 176-byte blocks in 32-aligned tensors: 8-byte aligned */
        const uint2 hq = *(device const uint2 *)(blk + 16 + l), lq = *(device const uint2 *)(blk + 48 + 32 * (g / 2) + l);
        for (uint i = 0; i < 8u; i++) {
            const uint hb = (hq[i >> 2] >> (8u * (i & 3u))) & 0xFFu, lb = (lq[i >> 2] >> (8u * (i & 3u))) & 0xFFu;
            const uint lo = (g & 1u) ? (lb >> 4) : (lb & 0xFu);
            cv[8u * k + i] = (float)(lo + (((hb >> g) & 1u) << 4));
        }
    }
    mn = dmin * (float)m;
    return d * (float)s;
}

/* a value through the runtime zero: rounded on its own, opaque to reassociation */
static inline float qwen4_mv2_pin(float v, uint opaque) {
    return as_type<float>(as_type<uint>(v) ^ opaque);
}

/* two rows of kernel_qwen4_gsq_mv2 for a constant type; row1 is computed only when `two` */
template <uint TYPE, uint R1>
static inline void qwen4_gsq_mv2_loop(device const char *row0, device const char *row1, bool two,
                                      device const float *x, uint in_dim, uint t0, uint nt, uint opaque,
                                      ushort tiisg, threadgroup const float *kv, threadgroup const uint *grid,
                                      thread float *acc0, thread float *acc1) {
    for (uint t = 0; t < R1; t++) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (uint c = tiisg; c < in_dim / 16u; c += 32u) {
        float c0[16], c1[16], m0, m1 = 0.0f, s1 = 0.0f;
        float s0 = qwen4_mv2_codes<TYPE>(row0, c, kv, grid, c0, m0);
        if (two) s1 = qwen4_mv2_codes<TYPE>(row1, c, kv, grid, c1, m1);
        else for (uint i = 0; i < 16u; i++) c1[i] = 0.0f;
        for (uint i = 0; i < 16u; i++) {
            c0[i] = as_type<float>(as_type<uint>(c0[i]) ^ opaque);
            c1[i] = as_type<float>(as_type<uint>(c1[i]) ^ opaque);
        }
        s0 = as_type<float>(as_type<uint>(s0) ^ opaque);
        s1 = as_type<float>(as_type<uint>(s1) ^ opaque);
        for (uint t = 0; t < R1; t++) {
            if (t < nt) {
                device const float4 *xv = (device const float4 *)(x + (uint64_t)(t0 + t) * in_dim + c * 16u);
                float d0 = 0.0f, d1 = 0.0f, sx = 0.0f;
                for (uint j = 0; j < 4u; j++) {
                    const float4 y = xv[j];
                    d0 += c0[4u * j] * y.x + c0[4u * j + 1u] * y.y + c0[4u * j + 2u] * y.z + c0[4u * j + 3u] * y.w;
                    d1 += c1[4u * j] * y.x + c1[4u * j + 1u] * y.y + c1[4u * j + 2u] * y.z + c1[4u * j + 3u] * y.w;
                    if (TYPE == 13) sx += y.x + y.y + y.z + y.w;
                }
                if (TYPE == 13) {
                    /* acc + s*d - m*sx has several fast-math orders and each R1 may pick another:
                     * pin both products and their difference, so only acc + term remains */
                    acc0[t] += qwen4_mv2_pin(qwen4_mv2_pin(s0 * d0, opaque) - qwen4_mv2_pin(m0 * sx, opaque), opaque);
                    acc1[t] += qwen4_mv2_pin(qwen4_mv2_pin(s1 * d1, opaque) - qwen4_mv2_pin(m1 * sx, opaque), opaque);
                } else {
                    acc0[t] += s0 * d0;
                    acc1[t] += s1 * d1;
                }
            }
        }
    }
}

/* IQ4_XS, IQ3_S and Q5_K rows of one output over R1 tokens, two rows per simdgroup: a lane loads an
 * activation chunk once for both rows, sums the chunk's codes against it and applies the chunk's
 * scale once (Q5_K also its min times the chunk's activation sum).  The codes and scales pass through
 * `opaque` as in kernel_qwen4_gsq_mv, so a column's sum does not depend on R1. */
template <uint R1>
kernel void kernel_qwen4_gsq_mv2(
        constant ds4_metal_args_qwen4_gemv & args,
        device const float *x,          /* [T][in_dim] */
        device const char  *w0,
        device const char  *w1,
        device const char  *w2,
        device const char  *w3,
        device float       *o0,         /* [T][out_rows[0]] */
        device float       *o1,
        device float       *o2,
        device float       *o3,
        threadgroup char   *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup uint *grid = (threadgroup uint *)shmem;     /* IQ3_S: the 512-entry grid */
    threadgroup float *kv = (threadgroup float *)shmem;     /* IQ4_XS: the 16 values */
    const uint type = args.types[0];
    if (type == 21) {
        for (uint i = tiitg; i < 512u; i += 128u) grid[i] = ds4_metal_iq3s_grid[i];
    } else if (type == 23 && tiitg < 16u) {
        kv[tiitg] = (float)ds4_metal_kvalues_iq4nl[tiitg];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rows = args.out_rows[0], r = (tgpig.x * 4u + (uint)sgitg) * 2u;
    if (r >= rows) return;
    const bool two = r + 1u < rows;
    device const char *row0 = w0 + (uint64_t)r * args.row_bytes[0];
    device const char *row1 = two ? row0 + args.row_bytes[0] : row0;
    const uint t0 = tgpig.y * R1;
    const uint nt = min(R1, args.n_tokens - t0);
    float acc0[R1], acc1[R1];
    switch (type) {
    case 13: qwen4_gsq_mv2_loop<13, R1>(row0, row1, two, x, args.in_dim, t0, nt, args.zero, tiisg, kv, grid, acc0, acc1); break;
    case 21: qwen4_gsq_mv2_loop<21, R1>(row0, row1, two, x, args.in_dim, t0, nt, args.zero, tiisg, kv, grid, acc0, acc1); break;
    case 23: qwen4_gsq_mv2_loop<23, R1>(row0, row1, two, x, args.in_dim, t0, nt, args.zero, tiisg, kv, grid, acc0, acc1); break;
    default:   /* the host routes only the three types here: anything else fails parity loudly */
        for (uint t = 0; t < R1; t++) { acc0[t] = NAN; acc1[t] = NAN; }
        break;
    }
    for (uint t = 0; t < R1; t++) {
        const float v0 = simd_sum(acc0[t]), v1 = simd_sum(acc1[t]);
        if (tiisg == 0 && t < nt) {
            o0[(uint64_t)(t0 + t) * rows + r] = v0;
            if (two) o0[(uint64_t)(t0 + t) * rows + r + 1u] = v1;
        }
    }
}

#define QWEN4_GSQ_MV2_SIG constant ds4_metal_args_qwen4_gemv &, device const float *, device const char *, \
    device const char *, device const char *, device const char *, device float *, device float *, \
    device float *, device float *, threadgroup char *, uint3, ushort, ushort, ushort
template [[host_name("kernel_qwen4_gsq_mv2_r1")]] kernel void kernel_qwen4_gsq_mv2<1>(QWEN4_GSQ_MV2_SIG);
template [[host_name("kernel_qwen4_gsq_mv2_r2")]] kernel void kernel_qwen4_gsq_mv2<2>(QWEN4_GSQ_MV2_SIG);
template [[host_name("kernel_qwen4_gsq_mv2_r3")]] kernel void kernel_qwen4_gsq_mv2<3>(QWEN4_GSQ_MV2_SIG);
template [[host_name("kernel_qwen4_gsq_mv2_r4")]] kernel void kernel_qwen4_gsq_mv2<4>(QWEN4_GSQ_MV2_SIG);
template [[host_name("kernel_qwen4_gsq_mv2_r5")]] kernel void kernel_qwen4_gsq_mv2<5>(QWEN4_GSQ_MV2_SIG);
template [[host_name("kernel_qwen4_gsq_mv2_r6")]] kernel void kernel_qwen4_gsq_mv2<6>(QWEN4_GSQ_MV2_SIG);
template [[host_name("kernel_qwen4_gsq_mv2_r7")]] kernel void kernel_qwen4_gsq_mv2<7>(QWEN4_GSQ_MV2_SIG);
template [[host_name("kernel_qwen4_gsq_mv2_r8")]] kernel void kernel_qwen4_gsq_mv2<8>(QWEN4_GSQ_MV2_SIG);
#undef QWEN4_GSQ_MV2_SIG
#undef QWEN4_GSQ_MV_SIG

/* Decode specialization keeps the original per-lane accumulation order. */
constant uint qwen4_mv_type [[function_constant(901)]];
constant uint qwen4_mv_shared_type [[function_constant(902)]];
constant uint qwen4_mv_dim [[function_constant(903)]];
constant uint qwen4_mv_rows [[function_constant(904)]];

/* mid[t][s][r] = silu(gate_row . x) * (up_row . x) for the selected expert;
 * slot n_slots (when has_shared) is the shared expert from its own bases. */
kernel void kernel_qwen4_moe_mid(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *selected,   /* [T][n_slots] */
        device const float   *x,          /* [T][in_dim] */
        device float         *mid,        /* [T][n_slots+has_shared][out_rows] */
        device const char    *sh_gate,    /* shared expert gate rows */
        device const char    *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nr = is_function_constant_defined(qwen4_mv_rows) ? qwen4_mv_rows : 2u;
    const uint dim = is_function_constant_defined(qwen4_mv_dim) ? qwen4_mv_dim : args.in_dim;
    const uint wt = is_function_constant_defined(qwen4_mv_type) ? qwen4_mv_type : args.weight_type;
    const uint st = is_function_constant_defined(qwen4_mv_shared_type) ? qwen4_mv_shared_type : args.shared_type;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * nr;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const bool shared = slot == args.n_slots;
    const uint type = shared ? st : wt;
    const uint row_bytes = shared ? args.shared_row_bytes : args.row_bytes;
    device const char *gb = shared ? sh_gate : gate_base;
    device const char *ub = shared ? sh_up : up_base;
    const uint64_t ebase = shared ? 0 : (uint64_t)(uint)selected[(uint64_t)tok * args.n_slots + slot] * args.expert_bytes;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
        const uint64_t off = ebase + (uint64_t)r * row_bytes;
        const float g = qwen4_row_dot(gb + off, xt, type, dim, tiisg, false);
        const float u = qwen4_row_dot(ub + off, xt, type, dim, tiisg, false);
        if (tiisg == 0) {
            mid[((uint64_t)tok * n_out + slot) * args.out_rows + r] = qwen4_silu(g) * u;
        }
    }
}

/* Q4_K gate/up input reuse with the original qwen4_row_dot lane mapping
 * and accumulation order.  Each lane still visits every block in order and
 * adds its eight elements individually; only independent rows/projections
 * are interleaved.  NR output rows per SIMD group. */
template <uint NR>
kernel void kernel_qwen4_moe_mid_q4k(
        constant ds4_metal_args_qwen4_moe & args,
        device const char *gate_base,
        device const char *up_base,
        device const int32_t *selected,
        device const float *x,
        device float *mid,
        device const char *sh_gate,
        device const char *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint row0 = (tgpig.x * (ntg.x / 32) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const uint64_t mid_base = ((uint64_t)tok * n_out + slot) * args.out_rows;
    if (slot == args.n_slots) {
        if (args.n_tokens == 2u) {
            if (tok == 1u) return;
            device const float *xt1 = x + args.in_dim;
            const uint64_t mid_base1 = ((uint64_t)n_out + slot) * args.out_rows;
            for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) {
                const uint64_t off = (uint64_t)r * args.shared_row_bytes;
                float2 g, u;
                if (args.shared_type == 8u) {
                    g = qwen4_row_dot_q8_pair(sh_gate + off, xt, xt1, args.in_dim, tiisg);
                    u = qwen4_row_dot_q8_pair(sh_up + off, xt, xt1, args.in_dim, tiisg);
                } else {
                    g = float2(qwen4_row_dot(sh_gate + off, xt, args.shared_type, args.in_dim, tiisg, false),
                               qwen4_row_dot(sh_gate + off, xt1, args.shared_type, args.in_dim, tiisg, false));
                    u = float2(qwen4_row_dot(sh_up + off, xt, args.shared_type, args.in_dim, tiisg, false),
                               qwen4_row_dot(sh_up + off, xt1, args.shared_type, args.in_dim, tiisg, false));
                }
                if (tiisg == 0) {
                    mid[mid_base + r] = qwen4_silu(g.x) * u.x;
                    mid[mid_base1 + r] = qwen4_silu(g.y) * u.y;
                }
            }
            return;
        }
        for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) {
            const uint64_t off = (uint64_t)r * args.shared_row_bytes;
            const float g = qwen4_row_dot(sh_gate + off, xt, args.shared_type, args.in_dim, tiisg, false);
            const float u = qwen4_row_dot(sh_up + off, xt, args.shared_type, args.in_dim, tiisg, false);
            if (tiisg == 0) mid[mid_base + r] = qwen4_silu(g) * u;
        }
        return;
    }

    const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0) {
            for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) mid[mid_base + r] = 0.0f;
        }
        return;
    }
    int peer_slot = -1;
    if (args.n_tokens == 2u) {
        if (tok == 1u) {
            for (uint s0 = 0; s0 < args.n_slots; s0++) if (selected[s0] == expert) return;
        } else {
            for (uint s1 = 0; s1 < args.n_slots; s1++) if (selected[args.n_slots + s1] == expert) { peer_slot = (int)s1; break; }
        }
    }
    const uint64_t ebase = (uint64_t)(uint)expert * args.expert_bytes;
    const uint nb = args.in_dim / 256;
    const uint group = tiisg / 4, l = (tiisg % 4) * 8;
    const uint shift = (group & 1u) * 4u;
    if (peer_slot >= 0) {
        device const float *xt1 = x + args.in_dim;
        const uint64_t mid_base1 = ((uint64_t)n_out + (uint)peer_slot) * args.out_rows;
        float sumg0[NR] = {0.0f}, sumu0[NR] = {0.0f}, sumg1[NR] = {0.0f}, sumu1[NR] = {0.0f};
        for (uint ib = 0; ib < nb; ib++) {
            const uint xoff = ib * 256u + group * 32u + l;
            const float4 ya0 = ((device const float4 *)(xt + xoff))[0], yb0 = ((device const float4 *)(xt + xoff))[1];
            const float4 ya1 = ((device const float4 *)(xt1 + xoff))[0], yb1 = ((device const float4 *)(xt1 + xoff))[1];
            const float y0[8] = { ya0.x, ya0.y, ya0.z, ya0.w, yb0.x, yb0.y, yb0.z, yb0.w };
            const float y1[8] = { ya1.x, ya1.y, ya1.z, ya1.w, yb1.x, yb1.y, yb1.z, yb1.w };
            for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
                const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 144u;
                device const uchar *bg = (device const uchar *)(gate_base + off);
                device const uchar *bu = (device const uchar *)(up_base + off);
                const half2 ddg = *(device const half2 *)bg, ddu = *(device const half2 *)bu;
                device const uchar *scg = bg + 4, *scu = bu + 4;
                uint sg, mg, su, mu;
                if (group < 4) {
                    sg = scg[group] & 63u; mg = scg[group + 4] & 63u;
                    su = scu[group] & 63u; mu = scu[group + 4] & 63u;
                } else {
                    sg = (scg[group + 4] & 0xFu) | ((scg[group - 4] & 0xC0u) >> 2);
                    mg = (scg[group + 4] >> 4) | ((scg[group] & 0xC0u) >> 2);
                    su = (scu[group + 4] & 0xFu) | ((scu[group - 4] & 0xC0u) >> 2);
                    mu = (scu[group + 4] >> 4) | ((scu[group] & 0xC0u) >> 2);
                }
                const float dsg = (float)ddg.x * (float)sg, dmin_g = (float)ddg.y * (float)mg;
                const float dsu = (float)ddu.x * (float)su, dmin_u = (float)ddu.y * (float)mu;
                const uint2 qgv = *(device const uint2 *)(bg + 16 + (group >> 1) * 32 + l);
                const uint2 quv = *(device const uint2 *)(bu + 16 + (group >> 1) * 32 + l);
                for (uint i = 0; i < 8; i++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
                    const uint qgb = ((i < 4 ? qgv.x : qgv.y) >> (8u * (i & 3u))) & 0xFFu;
                    const uint qub = ((i < 4 ? quv.x : quv.y) >> (8u * (i & 3u))) & 0xFFu;
                    const float wg = fma(dsg, (float)((qgb >> shift) & 0xFu), -dmin_g);
                    const float wu = fma(dsu, (float)((qub >> shift) & 0xFu), -dmin_u);
                    sumg0[r] = fma(wg, y0[i], sumg0[r]);
                    sumu0[r] = fma(wu, y0[i], sumu0[r]);
                    sumg1[r] = fma(wg, y1[i], sumg1[r]);
                    sumu1[r] = fma(wu, y1[i], sumu1[r]);
                }
            }
        }
        for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
            const float g0 = simd_sum(sumg0[r]), u0 = simd_sum(sumu0[r]);
            const float g1 = simd_sum(sumg1[r]), u1 = simd_sum(sumu1[r]);
            if (tiisg == 0) {
                mid[mid_base + row0 + r] = qwen4_silu(g0) * u0;
                mid[mid_base1 + row0 + r] = qwen4_silu(g1) * u1;
            }
        }
        return;
    }
    float sumg[NR] = {0.0f}, sumu[NR] = {0.0f};
    for (uint ib = 0; ib < nb; ib++) {
        device const float4 *yp = (device const float4 *)(xt + ib * 256 + group * 32 + l);
        const float4 ya = yp[0], yb = yp[1];
        const float y[8] = { ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w };
        for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
            const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 144;
            device const uchar *bg = (device const uchar *)(gate_base + off);
            device const uchar *bu = (device const uchar *)(up_base + off);
            const half2 ddg = *(device const half2 *)bg;
            const half2 ddu = *(device const half2 *)bu;
            const float dg = (float)ddg.x, dmg = (float)ddg.y;
            const float du = (float)ddu.x, dmu = (float)ddu.y;
            device const uchar *scg = bg + 4;
            device const uchar *scu = bu + 4;
            uint sg, mg, su, mu;
            if (group < 4) {
                sg = scg[group] & 63u; mg = scg[group + 4] & 63u;
                su = scu[group] & 63u; mu = scu[group + 4] & 63u;
            } else {
                sg = (scg[group + 4] & 0xFu) | ((scg[group - 4] & 0xC0u) >> 2);
                mg = (scg[group + 4] >> 4) | ((scg[group] & 0xC0u) >> 2);
                su = (scu[group + 4] & 0xFu) | ((scu[group - 4] & 0xC0u) >> 2);
                mu = (scu[group + 4] >> 4) | ((scu[group] & 0xC0u) >> 2);
            }
            const float dsg = dg * (float)sg, dmin_g = dmg * (float)mg;
            const float dsu = du * (float)su, dmin_u = dmu * (float)mu;
            const uint2 qgv = *(device const uint2 *)(bg + 16 + (group >> 1) * 32 + l);
            const uint2 quv = *(device const uint2 *)(bu + 16 + (group >> 1) * 32 + l);
            for (uint i = 0; i < 8; i++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
                const uint qgb = ((i < 4 ? qgv.x : qgv.y) >> (8u * (i & 3u))) & 0xFFu;
                const uint qub = ((i < 4 ? quv.x : quv.y) >> (8u * (i & 3u))) & 0xFFu;
                sumg[r] = fma(fma(dsg, (float)((qgb >> shift) & 0xFu), -dmin_g), y[i], sumg[r]);
                sumu[r] = fma(fma(dsu, (float)((qub >> shift) & 0xFu), -dmin_u), y[i], sumu[r]);
            }
        }
    }
    for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
        const float g = simd_sum(sumg[r]);
        const float u = simd_sum(sumu[r]);
        if (tiisg == 0) mid[mid_base + row0 + r] = qwen4_silu(g) * u;
    }
}

#define QWEN4_MOE_MID_Q4K_INSTANCE(NR_, NAME_) \
template [[host_name(NAME_)]] \
kernel void kernel_qwen4_moe_mid_q4k<NR_>(constant ds4_metal_args_qwen4_moe &, \
        device const char *, device const char *, device const int32_t *, device const float *, \
        device float *, device const char *, device const char *, uint3, ushort3, ushort, ushort);
QWEN4_MOE_MID_Q4K_INSTANCE(2, "kernel_qwen4_moe_mid_q4k")
QWEN4_MOE_MID_Q4K_INSTANCE(1, "kernel_qwen4_moe_mid_q4k_nr1")

/* Q5_K fused gate/up input reuse across all 32 SIMD lanes (group=lane/4,
 * l=(lane%4)*8, float4 input + uint2 weight loads). */
template <uint NR>
kernel void kernel_qwen4_moe_mid_q5k(
        constant ds4_metal_args_qwen4_moe & args,
        device const char *gate_base,
        device const char *up_base,
        device const int32_t *selected,
        device const float *x,
        device float *mid,
        device const char *sh_gate,
        device const char *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint row0 = (tgpig.x * (ntg.x / 32) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const uint64_t mid_base = ((uint64_t)tok * n_out + slot) * args.out_rows;
    if (slot == args.n_slots) {
        if (args.n_tokens == 2u) {
            if (tok == 1u) return;
            device const float *xt1 = x + args.in_dim;
            const uint64_t mid_base1 = ((uint64_t)n_out + slot) * args.out_rows;
            for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) {
                const uint64_t off = (uint64_t)r * args.shared_row_bytes;
                float2 g, u;
                if (args.shared_type == 8u) {
                    g = qwen4_row_dot_q8_pair(sh_gate + off, xt, xt1, args.in_dim, tiisg);
                    u = qwen4_row_dot_q8_pair(sh_up + off, xt, xt1, args.in_dim, tiisg);
                } else {
                    g = float2(qwen4_row_dot(sh_gate + off, xt, args.shared_type, args.in_dim, tiisg, false),
                               qwen4_row_dot(sh_gate + off, xt1, args.shared_type, args.in_dim, tiisg, false));
                    u = float2(qwen4_row_dot(sh_up + off, xt, args.shared_type, args.in_dim, tiisg, false),
                               qwen4_row_dot(sh_up + off, xt1, args.shared_type, args.in_dim, tiisg, false));
                }
                if (tiisg == 0) {
                    mid[mid_base + r] = qwen4_silu(g.x) * u.x;
                    mid[mid_base1 + r] = qwen4_silu(g.y) * u.y;
                }
            }
            return;
        }
        for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) {
            const uint64_t off = (uint64_t)r * args.shared_row_bytes;
            const float g = qwen4_row_dot(sh_gate + off, xt, args.shared_type, args.in_dim, tiisg, false);
            const float u = qwen4_row_dot(sh_up + off, xt, args.shared_type, args.in_dim, tiisg, false);
            if (tiisg == 0) mid[mid_base + r] = qwen4_silu(g) * u;
        }
        return;
    }
    const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0) for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) mid[mid_base + r] = 0.0f;
        return;
    }
    int peer_slot = -1;
    if (args.n_tokens == 2u) {
        if (tok == 1u) {
            for (uint s0 = 0; s0 < args.n_slots; s0++) if (selected[s0] == expert) return;
        } else {
            for (uint s1 = 0; s1 < args.n_slots; s1++) if (selected[args.n_slots + s1] == expert) { peer_slot = (int)s1; break; }
        }
    }
    const uint64_t ebase = (uint64_t)(uint)expert * args.expert_bytes;
    const uint nb = args.in_dim / 256u;
    const uint group = tiisg / 4u, l = (tiisg % 4u) * 8u;
    const uint shift = (group & 1u) * 4u;
    const uint ql_off = 48u + (group >> 1) * 32u + l;
    const uint qh_off = 16u + l;
    if (peer_slot >= 0) {
        device const float *xt1 = x + args.in_dim;
        const uint64_t mid_base1 = ((uint64_t)n_out + (uint)peer_slot) * args.out_rows;
        float sumg0[NR] = {0.0f}, sumu0[NR] = {0.0f}, sumg1[NR] = {0.0f}, sumu1[NR] = {0.0f};
        for (uint ib = 0; ib < nb; ib++) {
            const uint xoff = ib * 256u + group * 32u + l;
            const float4 ya0 = ((device const float4 *)(xt + xoff))[0], yb0 = ((device const float4 *)(xt + xoff))[1];
            const float4 ya1 = ((device const float4 *)(xt1 + xoff))[0], yb1 = ((device const float4 *)(xt1 + xoff))[1];
            const float y0[8] = { ya0.x, ya0.y, ya0.z, ya0.w, yb0.x, yb0.y, yb0.z, yb0.w };
            const float y1[8] = { ya1.x, ya1.y, ya1.z, ya1.w, yb1.x, yb1.y, yb1.z, yb1.w };
            const float ysum0 = (ya0.x + ya0.y + ya0.z + ya0.w) + (yb0.x + yb0.y + yb0.z + yb0.w);
            const float ysum1 = (ya1.x + ya1.y + ya1.z + ya1.w) + (yb1.x + yb1.y + yb1.z + yb1.w);
            for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
                const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 176u;
                device const uchar *bg = (device const uchar *)(gate_base + off);
                device const uchar *bu = (device const uchar *)(up_base + off);
                const half2 ddg = *(device const half2 *)bg, ddu = *(device const half2 *)bu;
                device const uchar *scg = bg + 4u, *scu = bu + 4u;
                uint sg, mg, su, mu;
                if (group < 4u) {
                    sg = scg[group] & 63u; mg = scg[group + 4u] & 63u;
                    su = scu[group] & 63u; mu = scu[group + 4u] & 63u;
                } else {
                    sg = (scg[group + 4u] & 0xFu) | ((scg[group - 4u] >> 6) << 4);
                    mg = (scg[group + 4u] >> 4) | ((scg[group] >> 6) << 4);
                    su = (scu[group + 4u] & 0xFu) | ((scu[group - 4u] >> 6) << 4);
                    mu = (scu[group + 4u] >> 4) | ((scu[group] >> 6) << 4);
                }
                const uint2 qhg = *(device const uint2 *)(bg + qh_off);
                const uint2 qlg = *(device const uint2 *)(bg + ql_off);
                const uint2 qhu = *(device const uint2 *)(bu + qh_off);
                const uint2 qlu = *(device const uint2 *)(bu + ql_off);
                float pg0 = 0.0f, pu0 = 0.0f, pg1 = 0.0f, pu1 = 0.0f;
                for (uint i = 0; i < 8u; i++) {
                    const uint sh8 = 8u * (i & 3u);
                    const uint qhgb = ((i < 4u ? qhg.x : qhg.y) >> sh8) & 0xFFu;
                    const uint qlgb = ((i < 4u ? qlg.x : qlg.y) >> sh8) & 0xFFu;
                    const uint qhub = ((i < 4u ? qhu.x : qhu.y) >> sh8) & 0xFFu;
                    const uint qlub = ((i < 4u ? qlu.x : qlu.y) >> sh8) & 0xFFu;
                    const float qg = (float)(((qlgb >> shift) & 0xFu) | (((qhgb >> group) & 1u) << 4u));
                    const float qu = (float)(((qlub >> shift) & 0xFu) | (((qhub >> group) & 1u) << 4u));
                    pg0 += qg * y0[i]; pu0 += qu * y0[i];
                    pg1 += qg * y1[i]; pu1 += qu * y1[i];
                }
                const float dsg = (float)ddg.x * (float)sg, dmg = (float)ddg.y * (float)mg;
                const float dsu = (float)ddu.x * (float)su, dmu = (float)ddu.y * (float)mu;
                sumg0[r] += dsg * pg0 - dmg * ysum0; sumu0[r] += dsu * pu0 - dmu * ysum0;
                sumg1[r] += dsg * pg1 - dmg * ysum1; sumu1[r] += dsu * pu1 - dmu * ysum1;
            }
        }
        for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
            const float g0 = simd_sum(sumg0[r]), u0 = simd_sum(sumu0[r]);
            const float g1 = simd_sum(sumg1[r]), u1 = simd_sum(sumu1[r]);
            if (tiisg == 0) {
                mid[mid_base + row0 + r] = qwen4_silu(g0) * u0;
                mid[mid_base1 + row0 + r] = qwen4_silu(g1) * u1;
            }
        }
        return;
    }
    float sumg[NR] = {0.0f}, sumu[NR] = {0.0f};
    for (uint ib = 0; ib < nb; ib++) {
        device const float4 *yp = (device const float4 *)(xt + ib * 256u + group * 32u + l);
        const float4 ya = yp[0], yb = yp[1];
        const float y[8] = { ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w };
        const float ysum = (ya.x + ya.y + ya.z + ya.w) + (yb.x + yb.y + yb.z + yb.w);
        for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
            const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 176u;
            device const uchar *bg = (device const uchar *)(gate_base + off);
            device const uchar *bu = (device const uchar *)(up_base + off);
            const half2 ddg = *(device const half2 *)bg;
            const half2 ddu = *(device const half2 *)bu;
            device const uchar *scg = bg + 4u, *scu = bu + 4u;
            uint sg, mg, su, mu;
            if (group < 4u) {
                sg = scg[group] & 63u; mg = scg[group + 4u] & 63u;
                su = scu[group] & 63u; mu = scu[group + 4u] & 63u;
            } else {
                sg = (scg[group + 4u] & 0xFu) | ((scg[group - 4u] >> 6) << 4);
                mg = (scg[group + 4u] >> 4) | ((scg[group] >> 6) << 4);
                su = (scu[group + 4u] & 0xFu) | ((scu[group - 4u] >> 6) << 4);
                mu = (scu[group + 4u] >> 4) | ((scu[group] >> 6) << 4);
            }
            const uint2 qhg = *(device const uint2 *)(bg + qh_off);
            const uint2 qlg = *(device const uint2 *)(bg + ql_off);
            const uint2 qhu = *(device const uint2 *)(bu + qh_off);
            const uint2 qlu = *(device const uint2 *)(bu + ql_off);
            float pg = 0.0f, pu = 0.0f;
            for (uint i = 0; i < 8u; i++) {
                const uint sh8 = 8u * (i & 3u);
                const uint qhgb = ((i < 4u ? qhg.x : qhg.y) >> sh8) & 0xFFu;
                const uint qlgb = ((i < 4u ? qlg.x : qlg.y) >> sh8) & 0xFFu;
                const uint qhub = ((i < 4u ? qhu.x : qhu.y) >> sh8) & 0xFFu;
                const uint qlub = ((i < 4u ? qlu.x : qlu.y) >> sh8) & 0xFFu;
                pg += (float)(((qlgb >> shift) & 0xFu) | (((qhgb >> group) & 1u) << 4u)) * y[i];
                pu += (float)(((qlub >> shift) & 0xFu) | (((qhub >> group) & 1u) << 4u)) * y[i];
            }
            sumg[r] += (float)ddg.x * (float)sg * pg - (float)ddg.y * (float)mg * ysum;
            sumu[r] += (float)ddu.x * (float)su * pu - (float)ddu.y * (float)mu * ysum;
        }
    }
    for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
        const float g = simd_sum(sumg[r]);
        const float u = simd_sum(sumu[r]);
        if (tiisg == 0) mid[mid_base + row0 + r] = qwen4_silu(g) * u;
    }
}

/* IQ4_XS fused gate/up input reuse across all 32 SIMD lanes (ib32=lane/4,
 * j0=(lane%4)*4: one uint weight load + two float4 input loads per lane). */
template <uint NR>
kernel void kernel_qwen4_moe_mid_iq4xs(
        constant ds4_metal_args_qwen4_moe & args,
        device const char *gate_base,
        device const char *up_base,
        device const int32_t *selected,
        device const float *x,
        device float *mid,
        device const char *sh_gate,
        device const char *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint row0 = (tgpig.x * (ntg.x / 32) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const uint64_t mid_base = ((uint64_t)tok * n_out + slot) * args.out_rows;
    if (slot == args.n_slots) {
        if (args.n_tokens == 2u) {
            if (tok == 1u) return;
            device const float *xt1 = x + args.in_dim;
            const uint64_t mid_base1 = ((uint64_t)n_out + slot) * args.out_rows;
            for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) {
                const uint64_t off = (uint64_t)r * args.shared_row_bytes;
                float2 g, u;
                if (args.shared_type == 8u) {
                    g = qwen4_row_dot_q8_pair(sh_gate + off, xt, xt1, args.in_dim, tiisg);
                    u = qwen4_row_dot_q8_pair(sh_up + off, xt, xt1, args.in_dim, tiisg);
                } else {
                    g = float2(qwen4_row_dot(sh_gate + off, xt, args.shared_type, args.in_dim, tiisg, false),
                               qwen4_row_dot(sh_gate + off, xt1, args.shared_type, args.in_dim, tiisg, false));
                    u = float2(qwen4_row_dot(sh_up + off, xt, args.shared_type, args.in_dim, tiisg, false),
                               qwen4_row_dot(sh_up + off, xt1, args.shared_type, args.in_dim, tiisg, false));
                }
                if (tiisg == 0) {
                    mid[mid_base + r] = qwen4_silu(g.x) * u.x;
                    mid[mid_base1 + r] = qwen4_silu(g.y) * u.y;
                }
            }
            return;
        }
        for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) {
            const uint64_t off = (uint64_t)r * args.shared_row_bytes;
            const float g = qwen4_row_dot(sh_gate + off, xt, args.shared_type, args.in_dim, tiisg, false);
            const float u = qwen4_row_dot(sh_up + off, xt, args.shared_type, args.in_dim, tiisg, false);
            if (tiisg == 0) mid[mid_base + r] = qwen4_silu(g) * u;
        }
        return;
    }
    const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0) for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) mid[mid_base + r] = 0.0f;
        return;
    }
    int peer_slot = -1;
    if (args.n_tokens == 2u) {
        if (tok == 1u) {
            for (uint s0 = 0; s0 < args.n_slots; s0++) if (selected[s0] == expert) return;
        } else {
            for (uint s1 = 0; s1 < args.n_slots; s1++) if (selected[args.n_slots + s1] == expert) { peer_slot = (int)s1; break; }
        }
    }
    const uint64_t ebase = (uint64_t)(uint)expert * args.expert_bytes;
    const uint nb = args.in_dim / 256u;
    const uint ib32 = tiisg / 4u, j0 = (tiisg % 4u) * 4u;
    const uint q_off = 8u + 16u * ib32 + j0;
    const uint sl_idx = 4u + (ib32 >> 1), sl_sh = 4u * (ib32 & 1u), sh_sh = 2u * ib32;
    if (peer_slot >= 0) {
        device const float *xt1 = x + args.in_dim;
        const uint64_t mid_base1 = ((uint64_t)n_out + (uint)peer_slot) * args.out_rows;
        float sumg0[NR] = {0.0f}, sumu0[NR] = {0.0f}, sumg1[NR] = {0.0f}, sumu1[NR] = {0.0f};
        for (uint ib = 0; ib < nb; ib++) {
            const uint xoff = ib * 256u + ib32 * 32u + j0;
            const float4 ylo0 = *(device const float4 *)(xt + xoff), yhi0 = *(device const float4 *)(xt + xoff + 16u);
            const float4 ylo1 = *(device const float4 *)(xt1 + xoff), yhi1 = *(device const float4 *)(xt1 + xoff + 16u);
            const float yl0[4] = { ylo0.x, ylo0.y, ylo0.z, ylo0.w }, yh0[4] = { yhi0.x, yhi0.y, yhi0.z, yhi0.w };
            const float yl1[4] = { ylo1.x, ylo1.y, ylo1.z, ylo1.w }, yh1[4] = { yhi1.x, yhi1.y, yhi1.z, yhi1.w };
            for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
                const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 136u;
                device const uchar *bg = (device const uchar *)(gate_base + off);
                device const uchar *bu = (device const uchar *)(up_base + off);
                const uint shg = (uint)(*(device const ushort *)(bg + 2u));
                const uint shu = (uint)(*(device const ushort *)(bu + 2u));
                const int lsg = (int)(((bg[sl_idx] >> sl_sh) & 0xFu) | (((shg >> sh_sh) & 3u) << 4));
                const int lsu = (int)(((bu[sl_idx] >> sl_sh) & 0xFu) | (((shu >> sh_sh) & 3u) << 4));
                const float dlg = (float)(*(device const half *)bg) * (float)(lsg - 32);
                const float dlu = (float)(*(device const half *)bu) * (float)(lsu - 32);
                const uint qgw = *(device const uint *)(bg + q_off);
                const uint quw = *(device const uint *)(bu + q_off);
                float pg0 = 0.0f, pu0 = 0.0f, pg1 = 0.0f, pu1 = 0.0f;
                for (uint j = 0; j < 4u; j++) {
                    const uint gb = (qgw >> (8u * j)) & 0xFFu;
                    const uint ub = (quw >> (8u * j)) & 0xFFu;
                    const float gl = (float)ds4_metal_kvalues_iq4nl[gb & 0xFu];
                    const float gh = (float)ds4_metal_kvalues_iq4nl[gb >> 4];
                    const float ul = (float)ds4_metal_kvalues_iq4nl[ub & 0xFu];
                    const float uh = (float)ds4_metal_kvalues_iq4nl[ub >> 4];
                    pg0 += gl * yl0[j] + gh * yh0[j];
                    pu0 += ul * yl0[j] + uh * yh0[j];
                    pg1 += gl * yl1[j] + gh * yh1[j];
                    pu1 += ul * yl1[j] + uh * yh1[j];
                }
                sumg0[r] += dlg * pg0; sumu0[r] += dlu * pu0;
                sumg1[r] += dlg * pg1; sumu1[r] += dlu * pu1;
            }
        }
        for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
            const float g0 = simd_sum(sumg0[r]), u0 = simd_sum(sumu0[r]);
            const float g1 = simd_sum(sumg1[r]), u1 = simd_sum(sumu1[r]);
            if (tiisg == 0) {
                mid[mid_base + row0 + r] = qwen4_silu(g0) * u0;
                mid[mid_base1 + row0 + r] = qwen4_silu(g1) * u1;
            }
        }
        return;
    }
    float sumg[NR] = {0.0f}, sumu[NR] = {0.0f};
    for (uint ib = 0; ib < nb; ib++) {
        device const float *yp = xt + ib * 256u + ib32 * 32u + j0;
        const float4 ylo = *(device const float4 *)yp;
        const float4 yhi = *(device const float4 *)(yp + 16u);
        const float yl[4] = { ylo.x, ylo.y, ylo.z, ylo.w };
        const float yh[4] = { yhi.x, yhi.y, yhi.z, yhi.w };
        for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
            const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 136u;
            device const uchar *bg = (device const uchar *)(gate_base + off);
            device const uchar *bu = (device const uchar *)(up_base + off);
            const uint shg = (uint)(*(device const ushort *)(bg + 2u));
            const uint shu = (uint)(*(device const ushort *)(bu + 2u));
            const int lsg = (int)(((bg[sl_idx] >> sl_sh) & 0xFu) | (((shg >> sh_sh) & 3u) << 4));
            const int lsu = (int)(((bu[sl_idx] >> sl_sh) & 0xFu) | (((shu >> sh_sh) & 3u) << 4));
            const float dlg = (float)(*(device const half *)bg) * (float)(lsg - 32);
            const float dlu = (float)(*(device const half *)bu) * (float)(lsu - 32);
            const uint qgw = *(device const uint *)(bg + q_off);
            const uint quw = *(device const uint *)(bu + q_off);
            float pg = 0.0f, pu = 0.0f;
            for (uint j = 0; j < 4u; j++) {
                const uint gb = (qgw >> (8u * j)) & 0xFFu;
                const uint ub = (quw >> (8u * j)) & 0xFFu;
                pg += (float)ds4_metal_kvalues_iq4nl[gb & 0xFu] * yl[j] +
                      (float)ds4_metal_kvalues_iq4nl[gb >> 4] * yh[j];
                pu += (float)ds4_metal_kvalues_iq4nl[ub & 0xFu] * yl[j] +
                      (float)ds4_metal_kvalues_iq4nl[ub >> 4] * yh[j];
            }
            sumg[r] += dlg * pg;
            sumu[r] += dlu * pu;
        }
    }
    for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
        const float g = simd_sum(sumg[r]);
        const float u = simd_sum(sumu[r]);
        if (tiisg == 0) mid[mid_base + row0 + r] = qwen4_silu(g) * u;
    }
}

#define QWEN4_MOE_MID_TYPED_INSTANCE(FN_, NR_, NAME_) \
template [[host_name(NAME_)]] \
kernel void FN_<NR_>(constant ds4_metal_args_qwen4_moe &, \
        device const char *, device const char *, device const int32_t *, device const float *, \
        device float *, device const char *, device const char *, uint3, ushort3, ushort, ushort);
QWEN4_MOE_MID_TYPED_INSTANCE(kernel_qwen4_moe_mid_q5k, 1, "kernel_qwen4_moe_mid_q5k_nr1")
QWEN4_MOE_MID_TYPED_INSTANCE(kernel_qwen4_moe_mid_q5k, 2, "kernel_qwen4_moe_mid_q5k_nr2")
QWEN4_MOE_MID_TYPED_INSTANCE(kernel_qwen4_moe_mid_iq4xs, 1, "kernel_qwen4_moe_mid_iq4xs_nr1")
QWEN4_MOE_MID_TYPED_INSTANCE(kernel_qwen4_moe_mid_iq4xs, 2, "kernel_qwen4_moe_mid_iq4xs_nr2")

/* A decode batch over its distinct experts: the threadgroup of the first
 * (token, slot) pair in an expert's list computes its rows for every pair in
 * the list, four pairs per pass, so an expert's rows are read once per four
 * tokens that chose it instead of once per token.  Every token keeps its own
 * accumulators and block walk, so its outputs are kernel_qwen4_moe_mid_q4k's
 * bit for bit; the other pairs of the list return at once.  No shared slot:
 * the batch runs the shared expert as dense projections. */
/* One pass of the grouped mid kernel over NJ pairs of one expert: the
 * block's scales and the lane's eight nibbles come in as words (the byte
 * values are the same), the sub-scale decode and the dequantized weights
 * are computed once per block and row, and every pair accumulates in its
 * own named registers in the per-token kernel's order. */
template <uint NR, uint NJ>
static inline void qwen4_moe_mid_q4k_pass(
        constant ds4_metal_args_qwen4_moe & args,
        device const char *gate_base, device const char *up_base,
        device const float *x, device float *mid, device const int32_t *list,
        uint64_t ebase, uint row0, uint nb, uint group, uint l, uint shift, ushort tiisg) {
    device const float *xs[NJ];
    uint pairs[NJ];
#pragma clang loop unroll(full)
    for (uint j = 0; j < NJ; j++) {
        pairs[j] = (uint)list[j];
        xs[j] = x + (uint64_t)(pairs[j] / args.n_slots) * args.in_dim;
    }
    float sg_[NJ][NR], su_[NJ][NR];
#pragma clang loop unroll(full)
    for (uint j = 0; j < NJ; j++) {
#pragma clang loop unroll(full)
        for (uint r = 0; r < NR; r++) { sg_[j][r] = 0.0f; su_[j][r] = 0.0f; }
    }
    for (uint ib = 0; ib < nb; ib++) {
        const uint yo = ib * 256 + group * 32 + l;
        float y[NJ][8];
#pragma clang loop unroll(full)
        for (uint j = 0; j < NJ; j++) {
            const float4 ya = *(device const float4 *)(xs[j] + yo);
            const float4 yb = *(device const float4 *)(xs[j] + yo + 4);
            y[j][0] = ya.x; y[j][1] = ya.y; y[j][2] = ya.z; y[j][3] = ya.w;
            y[j][4] = yb.x; y[j][5] = yb.y; y[j][6] = yb.z; y[j][7] = yb.w;
        }
#pragma clang loop unroll(full)
        for (uint r = 0; r < NR; r++) {
            if (row0 + r >= args.out_rows) break;
            const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 144;
            device const uchar *bg = (device const uchar *)(gate_base + off);
            device const uchar *bu = (device const uchar *)(up_base + off);
            const uint dg2 = *(device const uint *)bg, du2 = *(device const uint *)bu;
            const uint3 scg = *(device const uint3 *)(bg + 4), scu = *(device const uint3 *)(bu + 4);
            const uint2 qg2 = *(device const uint2 *)(bg + 16 + (group >> 1) * 32 + l);
            const uint2 qu2 = *(device const uint2 *)(bu + 16 + (group >> 1) * 32 + l);
            const float dg = (float)as_type<half>((ushort)(dg2 & 0xFFFFu));
            const float dmg = (float)as_type<half>((ushort)(dg2 >> 16));
            const float du = (float)as_type<half>((ushort)(du2 & 0xFFFFu));
            const float dmu = (float)as_type<half>((ushort)(du2 >> 16));
#define QWEN4_Q4K_SCB(W_, I_) ((((I_) < 4u ? (W_).x : (I_) < 8u ? (W_).y : (W_).z) >> (8u * ((I_) & 3u))) & 0xFFu)
            uint sg, mg, su, mu;
            if (group < 4) {
                sg = QWEN4_Q4K_SCB(scg, group) & 63u; mg = QWEN4_Q4K_SCB(scg, group + 4) & 63u;
                su = QWEN4_Q4K_SCB(scu, group) & 63u; mu = QWEN4_Q4K_SCB(scu, group + 4) & 63u;
            } else {
                sg = (QWEN4_Q4K_SCB(scg, group + 4) & 0xFu) | ((QWEN4_Q4K_SCB(scg, group - 4) & 0xC0u) >> 2);
                mg = (QWEN4_Q4K_SCB(scg, group + 4) >> 4) | ((QWEN4_Q4K_SCB(scg, group) & 0xC0u) >> 2);
                su = (QWEN4_Q4K_SCB(scu, group + 4) & 0xFu) | ((QWEN4_Q4K_SCB(scu, group - 4) & 0xC0u) >> 2);
                mu = (QWEN4_Q4K_SCB(scu, group + 4) >> 4) | ((QWEN4_Q4K_SCB(scu, group) & 0xC0u) >> 2);
            }
#undef QWEN4_Q4K_SCB
            const float dsg = dg * (float)sg, dmin_g = dmg * (float)mg;
            const float dsu = du * (float)su, dmin_u = dmu * (float)mu;
#pragma clang loop unroll(full)
            for (uint i = 0; i < 8; i++) {
                const uint qgi = ((i < 4u ? qg2.x : qg2.y) >> (8u * (i & 3u))) & 0xFFu;
                const uint qui = ((i < 4u ? qu2.x : qu2.y) >> (8u * (i & 3u))) & 0xFFu;
                const float wg = dsg * (float)((qgi >> shift) & 0xFu) - dmin_g;
                const float wu = dsu * (float)((qui >> shift) & 0xFu) - dmin_u;
#pragma clang loop unroll(full)
                for (uint j = 0; j < NJ; j++) {
                    sg_[j][r] += wg * y[j][i];
                    su_[j][r] += wu * y[j][i];
                }
            }
        }
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < NR; r++) {
        if (row0 + r >= args.out_rows) break;
#pragma clang loop unroll(full)
        for (uint j = 0; j < NJ; j++) {
            const float g = simd_sum(sg_[j][r]);
            const float u = simd_sum(su_[j][r]);
            if (tiisg == 0) mid[(uint64_t)pairs[j] * args.out_rows + row0 + r] = qwen4_silu(g) * u;
        }
    }
}

template <uint NR>
kernel void kernel_qwen4_moe_mid_q4k_grouped(
        constant ds4_metal_args_qwen4_moe & args,
        device const char *gate_base,
        device const char *up_base,
        device const int32_t *selected,
        device const float *x,
        device float *mid,
        device const int32_t *lists,     /* [n_total_expert][list_cap]: t*n_slots + slot */
        device const int32_t *counts,    /* [n_total_expert] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint row0 = (tgpig.x * (ntg.x / 32) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows || slot >= args.n_slots || tok >= args.n_tokens) return;
    const uint pair = tok * args.n_slots + slot;
    const int32_t expert = selected[pair];
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0) {
            for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) mid[(uint64_t)pair * args.out_rows + r] = 0.0f;
        }
        return;
    }
    device const int32_t *list = lists + (uint64_t)(uint)expert * args.list_cap;
    const uint count = min((uint)counts[expert], args.list_cap);
    if (count == 0 || (uint)list[0] != pair) return;
    const uint64_t ebase = (uint64_t)(uint)expert * args.expert_bytes;
    const uint nb = args.in_dim / 256;
    const uint group = tiisg / 4, l = (tiisg % 4) * 8;
    const uint shift = (group & 1u) * 4u;
    /* Up to four pairs per pass, the count a template constant so the inner
     * loops carry no per-pair branch; each pair keeps named accumulators (an
     * array indexed by the pair would leave the registers). */
    for (uint j0 = 0; j0 < count; j0 += 4u) {
        const uint nj = min(4u, count - j0);
        switch (nj) {
        case 1u: qwen4_moe_mid_q4k_pass<NR, 1>(args, gate_base, up_base, x, mid, list + j0, ebase, row0, nb, group, l, shift, tiisg); break;
        case 2u: qwen4_moe_mid_q4k_pass<NR, 2>(args, gate_base, up_base, x, mid, list + j0, ebase, row0, nb, group, l, shift, tiisg); break;
        case 3u: qwen4_moe_mid_q4k_pass<NR, 3>(args, gate_base, up_base, x, mid, list + j0, ebase, row0, nb, group, l, shift, tiisg); break;
        default: qwen4_moe_mid_q4k_pass<NR, 4>(args, gate_base, up_base, x, mid, list + j0, ebase, row0, nb, group, l, shift, tiisg); break;
        }
    }
}

template [[host_name("kernel_qwen4_moe_mid_q4k_grouped")]]
kernel void kernel_qwen4_moe_mid_q4k_grouped<2>(constant ds4_metal_args_qwen4_moe &,
        device const char *, device const char *, device const int32_t *, device const float *,
        device float *, device const int32_t *, device const int32_t *, uint3, ushort3, ushort, ushort);

/* part[t][s][r] = down_row . mid[t][s]; slot n_slots is the shared expert */
kernel void kernel_qwen4_moe_down(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *down_base,
        device const int32_t *selected,   /* [T][n_slots] */
        device const float   *mid,        /* [T][n_slots+has_shared][in_dim] */
        device float         *part,       /* [T][n_slots+has_shared][out_rows] */
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nr = is_function_constant_defined(qwen4_mv_rows) ? qwen4_mv_rows : 2u;
    const uint dim = is_function_constant_defined(qwen4_mv_dim) ? qwen4_mv_dim : args.in_dim;
    const uint wt = is_function_constant_defined(qwen4_mv_type) ? qwen4_mv_type : args.weight_type;
    const uint st = is_function_constant_defined(qwen4_mv_shared_type) ? qwen4_mv_shared_type : args.shared_type;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * nr;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const bool shared = slot == args.n_slots;
    const uint type = shared ? st : wt;
    const uint row_bytes = shared ? args.shared_row_bytes : args.row_bytes;
    device const char *db = shared ? sh_down : down_base;
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    const uint64_t ebase = shared ? 0 : (uint64_t)(uint)selected[(uint64_t)tok * args.n_slots + slot] * args.expert_bytes;
    device const float *m = mid + pair * args.in_dim;
    for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
        const float v = qwen4_row_dot(db + ebase + (uint64_t)r * row_bytes, m, type, dim, tiisg,
                                     qwen4_q2k_trimmed(dim, row_bytes));
        if (tiisg == 0) part[pair * args.out_rows + r] = v;
    }
}

// SCALE-3A decode gate: copies a streamed layer's selected expert ids to the
// gate mailbox, each word tagged with the gate's sequence number in its high
// half. The host service thread reads the mailbox as soon as the command
// buffer's lines reach memory and can tell a fresh word from a stale one by the
// tag, without waiting for the buffer's completion status.
/* Copies a streamed layer's router input to the gate's hidden slot so the
 * service thread can run the next streamed layer's router on it and read the
 * experts it predicts while the GPU is still on this layer. */
kernel void kernel_qwen4_stream_gate_hidden(
        device const float *x,
        device float       *dst,
        constant uint      &n,
        uint tid [[thread_position_in_grid]]) {
    if (tid < n) dst[tid] = x[tid];
}

kernel void kernel_qwen4_stream_gate_publish(
        device const int32_t *selected,
        device uint          *mailbox,
        constant uint        &n,
        constant uint        &tag,
        uint tid [[thread_position_in_grid]]) {
    if (tid < n) mailbox[tid] = ((uint)selected[tid] & 0xffffu) | (tag << 16);
}

/* Split gates run a streamed layer's experts in two passes: the cached ones
 * (phase 1, with the shared slot) while the service thread reads the misses,
 * then the misses (phase 2) from a per-gate address table. `pending` is the
 * gate's bitmask of missed expert ids. Each pair is computed by exactly one
 * pass with unchanged arithmetic, and the reduce adds the slots in order. */
static inline bool qwen4_moe_addr_skip(uint phase, bool shared, int32_t expert,
                                       device const uint *pending) {
    if (phase == 0u) return false;
    const bool pend = !shared && ((pending[(uint)expert >> 5] >> ((uint)expert & 31u)) & 1u) != 0u;
    return phase == 1u ? pend : !pend;
}

/* SCALE-2 streaming variants: identical math to kernel_qwen4_moe_mid/down, but
 * routed expert weights are addressed through a per-expert GPU-address table
 * (gate_addrs/up_addrs/down_addrs, indexed by global expert id; 0 = not
 * resident) supplied by the streaming expert cache, instead of one wired region
 * indexed by expert*expert_bytes. Bit-exact vs the resident path by
 * construction (same file bytes via pread, same dequant + accumulation). The
 * shared-expert slot stays resident and keeps its own base pointer. */
kernel void kernel_qwen4_moe_mid_addr(
        constant ds4_metal_args_qwen4_moe & args,
        device const uint64_t *gate_addrs,  /* [n_total_expert] */
        device const uint64_t *up_addrs,    /* [n_total_expert] */
        device const int32_t *selected,     /* [T][n_slots] */
        device const float   *x,            /* [T][in_dim] */
        device float         *mid,          /* [T][n_slots+has_shared][out_rows] */
        device const char    *sh_gate,
        device const char    *sh_up,
        device const uint    *pending,      /* phase != 0: missed expert bitmask */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    /* Same function constants as kernel_qwen4_moe_mid (type, width, rows):
     * each row is still one SIMD group with the same lane map and order. */
    const uint nr = is_function_constant_defined(qwen4_mv_rows) ? qwen4_mv_rows : 2u;
    const uint dim = is_function_constant_defined(qwen4_mv_dim) ? qwen4_mv_dim : args.in_dim;
    const uint wt = is_function_constant_defined(qwen4_mv_type) ? qwen4_mv_type : args.weight_type;
    const uint st = is_function_constant_defined(qwen4_mv_shared_type) ? qwen4_mv_shared_type : args.shared_type;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * nr;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const bool shared = slot == args.n_slots;
    const uint type = shared ? st : wt;
    const uint row_bytes = shared ? args.shared_row_bytes : args.row_bytes;
    const int32_t expert = shared ? -1 : selected[(uint64_t)tok * args.n_slots + slot];
    if (qwen4_moe_addr_skip(args.phase, shared, expert, pending)) return;
    const uint64_t gaddr = shared ? 0 : gate_addrs[(uint)expert];
    const uint64_t uaddr = shared ? 0 : up_addrs[(uint)expert];
    const bool absent = !shared && (gaddr == 0 || uaddr == 0);
    device const char *gb = shared ? sh_gate : reinterpret_cast<device const char *>(gaddr);
    device const char *ub = shared ? sh_up   : reinterpret_cast<device const char *>(uaddr);
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
        if (absent) { if (tiisg == 0) mid[((uint64_t)tok * n_out + slot) * args.out_rows + r] = 0.0f; continue; }
        const uint64_t off = (uint64_t)r * row_bytes;
        const float g = qwen4_row_dot(gb + off, xt, type, dim, tiisg, false);
        const float u = qwen4_row_dot(ub + off, xt, type, dim, tiisg, false);
        if (tiisg == 0) mid[((uint64_t)tok * n_out + slot) * args.out_rows + r] = qwen4_silu(g) * u;
    }
}

kernel void kernel_qwen4_moe_down_addr(
        constant ds4_metal_args_qwen4_moe & args,
        device const uint64_t *down_addrs,  /* [n_total_expert] */
        device const int32_t *selected,     /* [T][n_slots] */
        device const float   *mid,          /* [T][n_slots+has_shared][in_dim] */
        device float         *part,         /* [T][n_slots+has_shared][out_rows] */
        device const char    *sh_down,
        device const uint    *pending,      /* phase != 0: missed expert bitmask */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    /* Same function constants as kernel_qwen4_moe_down (type, width, rows):
     * each row is still one SIMD group with the same lane map and order. */
    const uint nr = is_function_constant_defined(qwen4_mv_rows) ? qwen4_mv_rows : 2u;
    const uint dim = is_function_constant_defined(qwen4_mv_dim) ? qwen4_mv_dim : args.in_dim;
    const uint wt = is_function_constant_defined(qwen4_mv_type) ? qwen4_mv_type : args.weight_type;
    const uint st = is_function_constant_defined(qwen4_mv_shared_type) ? qwen4_mv_shared_type : args.shared_type;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * nr;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const bool shared = slot == args.n_slots;
    const uint type = shared ? st : wt;
    const uint row_bytes = shared ? args.shared_row_bytes : args.row_bytes;
    const int32_t expert = shared ? -1 : selected[(uint64_t)tok * args.n_slots + slot];
    if (qwen4_moe_addr_skip(args.phase, shared, expert, pending)) return;
    const uint64_t daddr = shared ? 0 : down_addrs[(uint)expert];
    const bool absent = !shared && daddr == 0;
    device const char *db = shared ? sh_down : reinterpret_cast<device const char *>(daddr);
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    device const float *m = mid + pair * args.in_dim;
    for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
        if (absent) { if (tiisg == 0) part[pair * args.out_rows + r] = 0.0f; continue; }
        const float v = qwen4_row_dot(db + (uint64_t)r * row_bytes, m, type, dim, tiisg,
                                     qwen4_q2k_trimmed(dim, row_bytes));
        if (tiisg == 0) part[pair * args.out_rows + r] = v;
    }
}

/* ---- multi-row decode MoE rows ---------------------------------------------
 * One SIMD group computes NR rows of one (token, slot) pair.  Every row keeps
 * qwen4_row_dot's lane map and accumulation order for its type (IQ2_XXS
 * gate/up, Q4_K/Q2_K down), so the outputs are the one-row kernels' bit for
 * bit; the rows (and gate with up) only share the lane's activation loads.
 * The one-row kernels reload the whole activation vector for every row, 10 KB
 * against 660 bytes of IQ2_XXS weights per row, which bounds them on M5. */

/* acc += dl * part over one lane's eight IQ2_XXS weights (qwen4_row_dot type 16) */
#define QWEN4_IQ2_ACC(ACC_, BLK_, IB32_, J_, Y_) do { \
    device const uchar *blk_ = (device const uchar *)(BLK_); \
    const float d_ = (float)(*(device const half *)blk_); \
    device const ushort *q2_ = (device const ushort *)(blk_ + 2) + 4 * (IB32_); \
    const uint aux_g_ = (uint)q2_[0] | ((uint)q2_[1] << 16); \
    const uint aux_s_ = (uint)q2_[2] | ((uint)q2_[3] << 16); \
    const float dl_ = d_ * (0.5f + (float)(aux_s_ >> 28)) * 0.25f; \
    constant const uchar *grid_ = (constant const uchar *)(ds4_metal_iq2xxs_grid + ((aux_g_ >> (8 * (J_))) & 0xFFu)); \
    const uint signs_ = ds4_metal_ksigns_iq2xs[(aux_s_ >> (7 * (J_))) & 127u]; \
    float part_ = 0.0f; \
    for (uint i_ = 0; i_ < 8; i_++) part_ += (float)grid_[i_] * ((signs_ >> i_) & 1u ? -(Y_)[i_] : (Y_)[i_]); \
    (ACC_) += dl_ * part_; \
} while (0)

/* Vectorized IQ2_XXS accumulate using TG tables, packed_ushort4, uchar4->float4,
 * branchless select sign-flip, and hardware dot4. */
#define QWEN4_IQ2_ACC_TG_V4(ACC_, BLK_, IB32_, J_, YA_, YB_) do { \
    device const uchar *blk_ = (device const uchar *)(BLK_); \
    const float d_ = (float)(*(device const half *)blk_); \
    const ushort4 q4_ = ushort4(*(device const packed_ushort4 *)(blk_ + 2u + 8u * (IB32_))); \
    const uint aux_g_ = (uint)q4_.x | ((uint)q4_.y << 16); \
    const uint aux_s_ = (uint)q4_.z | ((uint)q4_.w << 16); \
    const float dl_ = d_ * (0.5f + (float)(aux_s_ >> 28)) * 0.25f; \
    const uint2 g2_ = as_type<uint2>(tg_grid[(aux_g_ >> (8u * (J_))) & 0xFFu]); \
    const uint signs_ = tg_signs[(aux_s_ >> (7u * (J_))) & 127u]; \
    const float4 g0_ = float4(as_type<uchar4>(g2_.x)); \
    const float4 g1_ = float4(as_type<uchar4>(g2_.y)); \
    const bool4 sb0_ = bool4((signs_ & 1u) != 0u, (signs_ & 2u) != 0u, (signs_ & 4u) != 0u, (signs_ & 8u) != 0u); \
    const bool4 sb1_ = bool4((signs_ & 16u) != 0u, (signs_ & 32u) != 0u, (signs_ & 64u) != 0u, (signs_ & 128u) != 0u); \
    const float part_ = dot(g0_, select((YA_), -(YA_), sb0_)) + dot(g1_, select((YB_), -(YB_), sb1_)); \
    (ACC_) = fma(dl_, part_, (ACC_)); \
} while (0)

#define QWEN4_IQ2_ACC_TG_PAIR_V4(ACC0_, ACC1_, BLK_, IB32_, J_, Y0A_, Y0B_, Y1A_, Y1B_) do { \
    device const uchar *blk_ = (device const uchar *)(BLK_); \
    const float d_ = (float)(*(device const half *)blk_); \
    const ushort4 q4_ = ushort4(*(device const packed_ushort4 *)(blk_ + 2u + 8u * (IB32_))); \
    const uint aux_g_ = (uint)q4_.x | ((uint)q4_.y << 16); \
    const uint aux_s_ = (uint)q4_.z | ((uint)q4_.w << 16); \
    const float dl_ = d_ * (0.5f + (float)(aux_s_ >> 28)) * 0.25f; \
    const uint2 g2_ = as_type<uint2>(tg_grid[(aux_g_ >> (8u * (J_))) & 0xFFu]); \
    const uint signs_ = tg_signs[(aux_s_ >> (7u * (J_))) & 127u]; \
    const float4 g0_ = float4(as_type<uchar4>(g2_.x)); \
    const float4 g1_ = float4(as_type<uchar4>(g2_.y)); \
    const bool4 sb0_ = bool4((signs_ & 1u) != 0u, (signs_ & 2u) != 0u, (signs_ & 4u) != 0u, (signs_ & 8u) != 0u); \
    const bool4 sb1_ = bool4((signs_ & 16u) != 0u, (signs_ & 32u) != 0u, (signs_ & 64u) != 0u, (signs_ & 128u) != 0u); \
    const float p0_ = dot(g0_, select((Y0A_), -(Y0A_), sb0_)) + dot(g1_, select((Y0B_), -(Y0B_), sb1_)); \
    const float p1_ = dot(g0_, select((Y1A_), -(Y1A_), sb0_)) + dot(g1_, select((Y1B_), -(Y1B_), sb1_)); \
    (ACC0_) = fma(dl_, p0_, (ACC0_)); \
    (ACC1_) = fma(dl_, p1_, (ACC1_)); \
} while (0)

/* Copies the IQ2_XXS grid and sign tables to threadgroup memory; every
 * thread of the group must call it before any early return. */
#define QWEN4_IQ2_TG_TABLES() \
    threadgroup ulong tg_grid[256]; \
    threadgroup uchar tg_signs[128]; \
    { \
        const uint tid_ = (uint)sgitg * 32u + (uint)tiisg, nt_ = ntg.x; \
        for (uint k_ = tid_; k_ < 256u; k_ += nt_) tg_grid[k_] = ds4_metal_iq2xxs_grid[k_]; \
        for (uint k_ = tid_; k_ < 128u; k_ += nt_) tg_signs[k_] = ds4_metal_ksigns_iq2xs[k_]; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    }

template <uint NR>
static inline void qwen4_iq2_mid_rows_tg(device const char *gb, device const char *ub, uint row_bytes,
                                         uint row0, uint out_rows, device const float *xt, uint in_dim,
                                         ushort tiisg, thread float *accg, thread float *accu,
                                         threadgroup const ulong *tg_grid, threadgroup const uchar *tg_signs) {
    const uint nb = in_dim / 256;
    const uint ib32 = tiisg / 4, j = tiisg % 4;
    for (uint r = 0; r < NR; r++) { accg[r] = 0.0f; accu[r] = 0.0f; }
    for (uint ib = 0; ib < nb; ib++) {
        device const float4 *yp = (device const float4 *)(xt + ib * 256 + ib32 * 32 + j * 8);
        const float4 ya = yp[0], yb = yp[1];
        for (uint r = 0; r < NR; r++) {
            if (row0 + r >= out_rows) break;
            const uint64_t off = (uint64_t)(row0 + r) * row_bytes + (uint64_t)ib * 66;
            QWEN4_IQ2_ACC_TG_V4(accg[r], gb + off, ib32, j, ya, yb);
            QWEN4_IQ2_ACC_TG_V4(accu[r], ub + off, ib32, j, ya, yb);
        }
    }
}

template <uint NR>
static inline void qwen4_iq2_mid_rows_tg_pair(device const char *gb, device const char *ub, uint row_bytes,
                                              uint row0, uint out_rows, device const float *x0, device const float *x1,
                                              uint in_dim, ushort tiisg,
                                              thread float *accg0, thread float *accu0,
                                              thread float *accg1, thread float *accu1,
                                              threadgroup const ulong *tg_grid, threadgroup const uchar *tg_signs) {
    const uint nb = in_dim / 256;
    const uint ib32 = tiisg / 4, j = tiisg % 4;
    for (uint r = 0; r < NR; r++) { accg0[r] = 0.0f; accu0[r] = 0.0f; accg1[r] = 0.0f; accu1[r] = 0.0f; }
    for (uint ib = 0; ib < nb; ib++) {
        const uint eo = ib * 256 + ib32 * 32 + j * 8;
        const float4 y0a = ((device const float4 *)(x0 + eo))[0], y0b = ((device const float4 *)(x0 + eo))[1];
        const float4 y1a = ((device const float4 *)(x1 + eo))[0], y1b = ((device const float4 *)(x1 + eo))[1];
        for (uint r = 0; r < NR; r++) {
            if (row0 + r >= out_rows) break;
            const uint64_t off = (uint64_t)(row0 + r) * row_bytes + (uint64_t)ib * 66;
            QWEN4_IQ2_ACC_TG_PAIR_V4(accg0[r], accg1[r], gb + off, ib32, j, y0a, y0b, y1a, y1b);
            QWEN4_IQ2_ACC_TG_PAIR_V4(accu0[r], accu1[r], ub + off, ib32, j, y0a, y0b, y1a, y1b);
        }
    }
}

template <uint NR>
static inline void qwen4_iq2_mid_rows(device const char *gb, device const char *ub, uint row_bytes,
                                      uint row0, uint out_rows, device const float *xt, uint in_dim,
                                      ushort tiisg, thread float *accg, thread float *accu) {
    const uint nb = in_dim / 256;
    const uint ib32 = tiisg / 4, j = tiisg % 4;
    for (uint r = 0; r < NR; r++) { accg[r] = 0.0f; accu[r] = 0.0f; }
    for (uint ib = 0; ib < nb; ib++) {
        device const float *yp = xt + ib * 256 + ib32 * 32 + j * 8;
        float y[8];
        for (uint i = 0; i < 8; i++) y[i] = yp[i];
        for (uint r = 0; r < NR; r++) {
            if (row0 + r >= out_rows) break;
            const uint64_t off = (uint64_t)(row0 + r) * row_bytes + (uint64_t)ib * 66;
            QWEN4_IQ2_ACC(accg[r], gb + off, ib32, j, y);
            QWEN4_IQ2_ACC(accu[r], ub + off, ib32, j, y);
        }
    }
}

/* Q4_K (TYPE 12) / Q2_K (TYPE 10) down rows, padded to whole super-blocks with
 * no activation tail (qwen4_row_dot types 12 and 10). */
template <uint TYPE, uint NR>
static inline void qwen4_kdown_rows(device const char *db, uint row_bytes, uint row0, uint out_rows,
                                    device const float *m, uint in_dim, ushort tiisg, thread float *acc,
                                    bool trimmed) {
    for (uint r = 0; r < NR; r++) acc[r] = 0.0f;
    const uint nb = (in_dim + 255u) / 256u;
    if (TYPE == 12u) {
        const uint group = tiisg / 4, l = (tiisg % 4) * 8;
        const uint shift = (group & 1u) * 4u;
        for (uint ib = 0; ib < nb; ib++) {
            const uint e0 = ib * 256u + group * 32u + l;
            if (e0 >= in_dim) continue;   /* every element of the lane is in the tail */
            /* in_dim % 8 == 0 (host), so the lane's eight elements are all in */
            const float4 ya = ((device const float4 *)(m + e0))[0], yb = ((device const float4 *)(m + e0))[1];
            const float y[8] = { ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w };
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= out_rows) break;
                device const uchar *blk = (device const uchar *)(db + (uint64_t)(row0 + r) * row_bytes + (uint64_t)ib * 144);
                const half2 dd = *(device const half2 *)blk;
                const float d = (float)dd.x;
                const float dmin = (float)dd.y;
                device const uchar *sc = blk + 4;
                uint s, mn;
                if (group < 4) { s = sc[group] & 63u; mn = sc[group + 4] & 63u; }
                else { s = (sc[group + 4] & 0xFu) | ((sc[group - 4] & 0xC0u) >> 2); mn = (sc[group + 4] >> 4) | ((sc[group] & 0xC0u) >> 2); }
                const float ds = d * (float)s, dm = dmin * (float)mn;
                /* 144-byte blocks in 16-byte aligned rows: the lane's eight bytes load
                 * as one uint2.  The word extraction changes how the backend fuses the
                 * chain, so it is spelled out as the byte loop compiles:
                 * acc = fma(fma(ds, q, -dm), y, acc). */
                const uint2 qv = *(device const uint2 *)(blk + 16 + (group >> 1) * 32 + l);
                for (uint i = 0; i < 8; i++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
                    const uint qb = ((i < 4 ? qv.x : qv.y) >> (8u * (i & 3u))) & 0xFFu;
                    const float qf = (float)((qb >> shift) & 0xFu);
                    acc[r] = fma(fma(ds, qf, -dm), y[i], acc[r]);
                }
            }
        }
    } else if (TYPE == 13u) {
        /* Q5_K: 176-byte super-blocks of 256 (16-byte aligned); all 32 lanes
         * active (group = lane/4, l = (lane%4)*8), float4 input reused across NR rows. */
        const uint group = tiisg / 4u, l = (tiisg % 4u) * 8u;
        const uint shift = (group & 1u) * 4u;
        const uint qh_off = 16u + l;
        const uint ql_off = 48u + (group >> 1) * 32u + l;
        for (uint ib = 0; ib < nb; ib++) {
            const uint e0 = ib * 256u + group * 32u + l;
            if (e0 >= in_dim) continue;
            const float4 ya = ((device const float4 *)(m + e0))[0], yb = ((device const float4 *)(m + e0))[1];
            const float y[8] = { ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w };
            const float ysum = (ya.x + ya.y + ya.z + ya.w) + (yb.x + yb.y + yb.z + yb.w);
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= out_rows) break;
                device const uchar *blk = (device const uchar *)(db + (uint64_t)(row0 + r) * row_bytes + (uint64_t)ib * 176u);
                const half2 dd = *(device const half2 *)blk;
                device const uchar *sc = blk + 4u;
                uint s, mn;
                if (group < 4u) { s = sc[group] & 63u; mn = sc[group + 4u] & 63u; }
                else { s = (sc[group + 4u] & 0xFu) | ((sc[group - 4u] >> 6) << 4); mn = (sc[group + 4u] >> 4) | ((sc[group] >> 6) << 4); }
                const uint2 qhv = *(device const uint2 *)(blk + qh_off);
                const uint2 qlv = *(device const uint2 *)(blk + ql_off);
                float part = 0.0f;
                for (uint i = 0; i < 8u; i++) {
                    const uint sh8 = 8u * (i & 3u);
                    const uint qhb = ((i < 4u ? qhv.x : qhv.y) >> sh8) & 0xFFu;
                    const uint qlb = ((i < 4u ? qlv.x : qlv.y) >> sh8) & 0xFFu;
                    part += (float)(((qlb >> shift) & 0xFu) | (((qhb >> group) & 1u) << 4u)) * y[i];
                }
                acc[r] += (float)dd.x * (float)s * part - (float)dd.y * (float)mn * ysum;
            }
        }
    } else if (TYPE == 14u) {
        /* Q6_K: 210-byte super-blocks of 256 (2-byte aligned); all 32 lanes
         * active (g = lane/4, l = (lane%4)*8, 1 scale per lane), packed_uchar4 loads. */
        const uint g = tiisg / 4u, l = (tiisg % 4u) * 8u;
        const uint h = g >> 2, k = g & 3u;
        const uint ql_off = 64u * h + ((k & 1u) ? 32u : 0u) + l;
        const uint qh_off = 128u + 32u * h + l;
        const uint ql_shift = (k >= 2u) ? 4u : 0u;
        const uint qh_shift = 2u * k;
        const uint sc_off = 192u + 8u * h + 2u * k + (l >> 4);
        for (uint ib = 0; ib < nb; ib++) {
            const uint e0 = ib * 256u + 128u * h + 32u * k + l;
            if (e0 >= in_dim) continue;
            const float4 ya = ((device const float4 *)(m + e0))[0], yb = ((device const float4 *)(m + e0))[1];
            const float y[8] = { ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w };
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= out_rows) break;
                device const uchar *blk = (device const uchar *)(db + (uint64_t)(row0 + r) * row_bytes + (uint64_t)ib * 210u);
                const float ds = (float)(*(device const half *)(blk + 208u)) *
                                 (float)(*(device const char *)(blk + sc_off));
                device const packed_uchar4 *qlp = (device const packed_uchar4 *)(blk + ql_off);
                device const packed_uchar4 *qhp = (device const packed_uchar4 *)(blk + qh_off);
                const uint ql0 = as_type<uint>(uchar4(qlp[0])), ql1 = as_type<uint>(uchar4(qlp[1]));
                const uint qh0 = as_type<uint>(uchar4(qhp[0])), qh1 = as_type<uint>(uchar4(qhp[1]));
                float part = 0.0f;
                for (uint i = 0; i < 8u; i++) {
                    const uint sh8 = 8u * (i & 3u);
                    const uint qlb = ((i < 4u ? ql0 : ql1) >> sh8) & 0xFFu;
                    const uint qhb = ((i < 4u ? qh0 : qh1) >> sh8) & 0xFFu;
                    const int q = (int)(((qlb >> ql_shift) & 0xFu) | (((qhb >> qh_shift) & 3u) << 4u)) - 32;
                    part += (float)q * y[i];
                }
                acc[r] += ds * part;
            }
        }
    } else {
        const uint group = tiisg / 2, l = (tiisg % 2) * 8;
        const uint q_base = 32u * (group / 8u) + 16u * (group & 1u), shift = ((group / 2u) & 3u) * 2u;
        for (uint ib = 0; ib < nb; ib++) {
            if (ib * 256u + group * 16u + l >= in_dim) continue;
            device const float4 *yp = (device const float4 *)(m + ib * 256 + group * 16 + l);
            const float4 ya = yp[0], yb = yp[1];
            const float ysum = (ya.x + ya.y + ya.z + ya.w) + (yb.x + yb.y + yb.z + yb.w);
            const bool last = trimmed && (in_dim % 256u) != 0u && ib + 1u == nb;
            const uint d_off = last ? qwen4_q2k_d_off(in_dim) : 80u;
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= out_rows) break;
                device const uchar *blk = (device const uchar *)(db + (uint64_t)(row0 + r) * row_bytes + (uint64_t)ib * 84u);
                const half2 dd = *(device const half2 *)(blk + d_off);
                const uint sc = blk[group];
                const float ds = (float)dd.x * (float)(sc & 0xFu), dm = (float)dd.y * (float)(sc >> 4);
                device const packed_uchar4 *qw = (device const packed_uchar4 *)(blk + 16u + q_base + l);
                const float4 q0 = float4((uchar4(qw[0]) >> shift) & uchar4(3u));
                const float4 q1 = float4((uchar4(qw[1]) >> shift) & uchar4(3u));
                const float part = dot(q0, ya) + dot(q1, yb);
                acc[r] = fma(ds, part, fma(-dm, ysum, acc[r]));
            }
        }
    }
}

#define QWEN4_MR_PRELUDE(NR_) \
    const uint slot = tgpig.y, tok = tgpig.z; \
    const uint n_out = args.n_slots + args.has_shared; \
    const uint dim = is_function_constant_defined(qwen4_mv_dim) ? qwen4_mv_dim : args.in_dim; \
    const uint st = is_function_constant_defined(qwen4_mv_shared_type) ? qwen4_mv_shared_type : args.shared_type; \
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * (NR_); \
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;

/* shared slot of the mid kernels: generic row dots, as kernel_qwen4_moe_mid */
#define QWEN4_MR_MID_SHARED(NR_) do { \
    for (uint r = row0; r < row0 + (NR_) && r < args.out_rows; r++) { \
        const uint64_t off = (uint64_t)r * args.shared_row_bytes; \
        const float g = qwen4_row_dot(sh_gate + off, xt, st, dim, tiisg, false); \
        const float u = qwen4_row_dot(sh_up + off, xt, st, dim, tiisg, false); \
        if (tiisg == 0) mo[r] = qwen4_silu(g) * u; \
    } \
} while (0)

#define QWEN4_MR_MID_ROUTED(NR_, GB_, UB_) do { \
    float accg[NR_], accu[NR_]; \
    qwen4_iq2_mid_rows_tg<NR_>((GB_), (UB_), args.row_bytes, row0, args.out_rows, xt, dim, tiisg, accg, accu, \
                               tg_grid, tg_signs); \
    for (uint r = 0; r < (NR_) && row0 + r < args.out_rows; r++) { \
        const float g = simd_sum(accg[r]); \
        const float u = simd_sum(accu[r]); \
        if (tiisg == 0) mo[row0 + r] = qwen4_silu(g) * u; \
    } \
} while (0)

template <uint NR>
kernel void kernel_qwen4_moe_mid_iq2(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *selected,
        device const float   *x,
        device float         *mid,
        device const char    *sh_gate,
        device const char    *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    QWEN4_IQ2_TG_TABLES()
    QWEN4_MR_PRELUDE(NR)
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    device float *mo = mid + ((uint64_t)tok * n_out + slot) * args.out_rows;
    if (slot == args.n_slots) { QWEN4_MR_MID_SHARED(NR); return; }
    const uint64_t ebase = (uint64_t)(uint)selected[(uint64_t)tok * args.n_slots + slot] * args.expert_bytes;
    QWEN4_MR_MID_ROUTED(NR, gate_base + ebase, up_base + ebase);
}

/* Dedicated T=2 MTP verify IQ2_XXS mid kernel (NR=1): deduplicates the
 * shared expert and overlapping routed experts across the two verify tokens
 * without adding register pressure to the T=1 kernel. Bit-identical. */
kernel void kernel_qwen4_moe_mid_iq2_pair(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *selected,
        device const float   *x,
        device float         *mid,
        device const char    *sh_gate,
        device const char    *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    QWEN4_IQ2_TG_TABLES()
    QWEN4_MR_PRELUDE(1)
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    device float *mo = mid + ((uint64_t)tok * n_out + slot) * args.out_rows;
    if (slot == args.n_slots) {
        if (tok > 0u) return;
        device const float *xt1 = x + args.in_dim;
        device float *mo1 = mid + ((uint64_t)n_out + slot) * args.out_rows;
        const uint64_t off = (uint64_t)row0 * args.shared_row_bytes;
        float2 g, u;
        if (st == 8u) {
            g = qwen4_row_dot_q8_pair(sh_gate + off, xt, xt1, dim, tiisg);
            u = qwen4_row_dot_q8_pair(sh_up + off, xt, xt1, dim, tiisg);
        } else {
            g = float2(qwen4_row_dot(sh_gate + off, xt, st, dim, tiisg, false),
                       qwen4_row_dot(sh_gate + off, xt1, st, dim, tiisg, false));
            u = float2(qwen4_row_dot(sh_up + off, xt, st, dim, tiisg, false),
                       qwen4_row_dot(sh_up + off, xt1, st, dim, tiisg, false));
        }
        if (tiisg == 0) {
            mo[row0] = qwen4_silu(g.x) * u.x;
            mo1[row0] = qwen4_silu(g.y) * u.y;
        }
        return;
    }
    const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
    if (tok == 1u) {
        for (uint s0 = 0u; s0 < args.n_slots; s0++) if (selected[s0] == expert) return;
    } else {
        int peer_slot = -1;
        for (uint s1 = 0u; s1 < args.n_slots; s1++) {
            if (selected[args.n_slots + s1] == expert) { peer_slot = (int)s1; break; }
        }
        if (peer_slot >= 0) {
            device const float *xt1 = x + args.in_dim;
            device float *mo1 = mid + ((uint64_t)n_out + (uint)peer_slot) * args.out_rows;
            const uint64_t ebase = (uint64_t)(uint)expert * args.expert_bytes;
            float accg0[1], accu0[1], accg1[1], accu1[1];
            qwen4_iq2_mid_rows_tg_pair<1>(gate_base + ebase, up_base + ebase, args.row_bytes,
                                          row0, args.out_rows, xt, xt1, dim, tiisg,
                                          accg0, accu0, accg1, accu1, tg_grid, tg_signs);
            const float g0 = simd_sum(accg0[0]), u0 = simd_sum(accu0[0]);
            const float g1 = simd_sum(accg1[0]), u1 = simd_sum(accu1[0]);
            if (tiisg == 0) {
                mo[row0] = qwen4_silu(g0) * u0;
                mo1[row0] = qwen4_silu(g1) * u1;
            }
            return;
        }
    }
    const uint64_t ebase = (uint64_t)(uint)expert * args.expert_bytes;
    QWEN4_MR_MID_ROUTED(1, gate_base + ebase, up_base + ebase);
}

template <uint NR>
kernel void kernel_qwen4_moe_mid_iq2_addr(
        constant ds4_metal_args_qwen4_moe & args,
        device const uint64_t *gate_addrs,
        device const uint64_t *up_addrs,
        device const int32_t *selected,
        device const float   *x,
        device float         *mid,
        device const char    *sh_gate,
        device const char    *sh_up,
        device const uint    *pending,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    QWEN4_IQ2_TG_TABLES()
    QWEN4_MR_PRELUDE(NR)
    const bool shared = slot == args.n_slots;
    const int32_t expert = shared ? -1 : selected[(uint64_t)tok * args.n_slots + slot];
    if (qwen4_moe_addr_skip(args.phase, shared, expert, pending)) return;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    device float *mo = mid + ((uint64_t)tok * n_out + slot) * args.out_rows;
    if (shared) { QWEN4_MR_MID_SHARED(NR); return; }
    const uint64_t gaddr = gate_addrs[(uint)expert], uaddr = up_addrs[(uint)expert];
    if (gaddr == 0 || uaddr == 0) {
        if (tiisg == 0) for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) mo[r] = 0.0f;
        return;
    }
    QWEN4_MR_MID_ROUTED(NR, reinterpret_cast<device const char *>(gaddr), reinterpret_cast<device const char *>(uaddr));
}

#define QWEN4_MR_DOWN_SHARED(NR_) do { \
    for (uint r = row0; r < row0 + (NR_) && r < args.out_rows; r++) { \
        const float v = qwen4_row_dot(sh_down + (uint64_t)r * args.shared_row_bytes, m, st, dim, tiisg, false); \
        if (tiisg == 0) po[r] = v; \
    } \
} while (0)

#define QWEN4_MR_DOWN_ROUTED(TYPE_, NR_, DB_) do { \
    float acc[NR_]; \
    qwen4_kdown_rows<TYPE_, NR_>((DB_), args.row_bytes, row0, args.out_rows, m, dim, tiisg, acc, \
                                 qwen4_q2k_trimmed(dim, args.row_bytes)); \
    for (uint r = 0; r < (NR_) && row0 + r < args.out_rows; r++) { \
        const float v = simd_sum(acc[r]); \
        if (tiisg == 0) po[row0 + r] = v; \
    } \
} while (0)

template <uint TYPE, uint NR>
static inline void qwen4_kdown_rows_pair(device const char *db, uint row_bytes, uint row0, uint out_rows,
                                         device const float *m0, device const float *m1, uint in_dim,
                                         ushort tiisg, thread float *acc0, thread float *acc1, bool trimmed) {
    for (uint r = 0; r < NR; r++) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    const uint nb = (in_dim + 255u) / 256u;
    if (TYPE == 12u) {
        const uint group = tiisg / 4, l = (tiisg % 4) * 8;
        const uint shift = (group & 1u) * 4u;
        for (uint ib = 0; ib < nb; ib++) {
            const uint e0 = ib * 256u + group * 32u + l;
            if (e0 >= in_dim) continue;
            const float4 ya0 = ((device const float4 *)(m0 + e0))[0], yb0 = ((device const float4 *)(m0 + e0))[1];
            const float4 ya1 = ((device const float4 *)(m1 + e0))[0], yb1 = ((device const float4 *)(m1 + e0))[1];
            const float y0[8] = { ya0.x, ya0.y, ya0.z, ya0.w, yb0.x, yb0.y, yb0.z, yb0.w };
            const float y1[8] = { ya1.x, ya1.y, ya1.z, ya1.w, yb1.x, yb1.y, yb1.z, yb1.w };
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= out_rows) break;
                device const uchar *blk = (device const uchar *)(db + (uint64_t)(row0 + r) * row_bytes + (uint64_t)ib * 144u);
                const half2 dd = *(device const half2 *)blk;
                const float d = (float)dd.x, dmin = (float)dd.y;
                device const uchar *sc = blk + 4;
                uint s, mn;
                if (group < 4) { s = sc[group] & 63u; mn = sc[group + 4] & 63u; }
                else { s = (sc[group + 4] & 0xFu) | ((sc[group - 4] & 0xC0u) >> 2); mn = (sc[group + 4] >> 4) | ((sc[group] & 0xC0u) >> 2); }
                const float ds = d * (float)s, dm = dmin * (float)mn;
                const uint2 qv = *(device const uint2 *)(blk + 16 + (group >> 1) * 32 + l);
                for (uint i = 0; i < 8; i++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
                    const uint qb = ((i < 4 ? qv.x : qv.y) >> (8u * (i & 3u))) & 0xFFu;
                    const float wv = fma(ds, (float)((qb >> shift) & 0xFu), -dm);
                    acc0[r] = fma(wv, y0[i], acc0[r]);
                    acc1[r] = fma(wv, y1[i], acc1[r]);
                }
            }
        }
    } else if (TYPE == 13u) {
        const uint group = tiisg / 4u, l = (tiisg % 4u) * 8u;
        const uint shift = (group & 1u) * 4u;
        const uint qh_off = 16u + l, ql_off = 48u + (group >> 1) * 32u + l;
        for (uint ib = 0; ib < nb; ib++) {
            const uint e0 = ib * 256u + group * 32u + l;
            if (e0 >= in_dim) continue;
            const float4 ya0 = ((device const float4 *)(m0 + e0))[0], yb0 = ((device const float4 *)(m0 + e0))[1];
            const float4 ya1 = ((device const float4 *)(m1 + e0))[0], yb1 = ((device const float4 *)(m1 + e0))[1];
            const float y0[8] = { ya0.x, ya0.y, ya0.z, ya0.w, yb0.x, yb0.y, yb0.z, yb0.w };
            const float y1[8] = { ya1.x, ya1.y, ya1.z, ya1.w, yb1.x, yb1.y, yb1.z, yb1.w };
            const float ys0 = (ya0.x + ya0.y + ya0.z + ya0.w) + (yb0.x + yb0.y + yb0.z + yb0.w);
            const float ys1 = (ya1.x + ya1.y + ya1.z + ya1.w) + (yb1.x + yb1.y + yb1.z + yb1.w);
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= out_rows) break;
                device const uchar *blk = (device const uchar *)(db + (uint64_t)(row0 + r) * row_bytes + (uint64_t)ib * 176u);
                const half2 dd = *(device const half2 *)blk;
                device const uchar *sc = blk + 4u;
                uint s, mn;
                if (group < 4u) { s = sc[group] & 63u; mn = sc[group + 4u] & 63u; }
                else { s = (sc[group + 4u] & 0xFu) | ((sc[group - 4u] >> 6) << 4); mn = (sc[group + 4u] >> 4) | ((sc[group] >> 6) << 4); }
                const uint2 qhv = *(device const uint2 *)(blk + qh_off);
                const uint2 qlv = *(device const uint2 *)(blk + ql_off);
                float p0 = 0.0f, p1 = 0.0f;
                for (uint i = 0; i < 8u; i++) {
                    const uint sh8 = 8u * (i & 3u);
                    const uint qhb = ((i < 4u ? qhv.x : qhv.y) >> sh8) & 0xFFu;
                    const uint qlb = ((i < 4u ? qlv.x : qlv.y) >> sh8) & 0xFFu;
                    const float q = (float)(((qlb >> shift) & 0xFu) | (((qhb >> group) & 1u) << 4u));
                    p0 += q * y0[i]; p1 += q * y1[i];
                }
                const float ds = (float)dd.x * (float)s, dm = (float)dd.y * (float)mn;
                acc0[r] += ds * p0 - dm * ys0;
                acc1[r] += ds * p1 - dm * ys1;
            }
        }
    } else if (TYPE == 14u) {
        const uint g = tiisg / 4u, l = (tiisg % 4u) * 8u;
        const uint h = g >> 2, k = g & 3u;
        const uint ql_off = 64u * h + ((k & 1u) ? 32u : 0u) + l;
        const uint qh_off = 128u + 32u * h + l;
        const uint ql_shift = (k >= 2u) ? 4u : 0u, qh_shift = 2u * k;
        const uint sc_off = 192u + 8u * h + 2u * k + (l >> 4);
        for (uint ib = 0; ib < nb; ib++) {
            const uint e0 = ib * 256u + 128u * h + 32u * k + l;
            if (e0 >= in_dim) continue;
            const float4 ya0 = ((device const float4 *)(m0 + e0))[0], yb0 = ((device const float4 *)(m0 + e0))[1];
            const float4 ya1 = ((device const float4 *)(m1 + e0))[0], yb1 = ((device const float4 *)(m1 + e0))[1];
            const float y0[8] = { ya0.x, ya0.y, ya0.z, ya0.w, yb0.x, yb0.y, yb0.z, yb0.w };
            const float y1[8] = { ya1.x, ya1.y, ya1.z, ya1.w, yb1.x, yb1.y, yb1.z, yb1.w };
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= out_rows) break;
                device const uchar *blk = (device const uchar *)(db + (uint64_t)(row0 + r) * row_bytes + (uint64_t)ib * 210u);
                const float ds = (float)(*(device const half *)(blk + 208u)) *
                                 (float)(*(device const char *)(blk + sc_off));
                device const packed_uchar4 *qlp = (device const packed_uchar4 *)(blk + ql_off);
                device const packed_uchar4 *qhp = (device const packed_uchar4 *)(blk + qh_off);
                const uint ql0 = as_type<uint>(uchar4(qlp[0])), ql1 = as_type<uint>(uchar4(qlp[1]));
                const uint qh0 = as_type<uint>(uchar4(qhp[0])), qh1 = as_type<uint>(uchar4(qhp[1]));
                float p0 = 0.0f, p1 = 0.0f;
                for (uint i = 0; i < 8u; i++) {
                    const uint sh8 = 8u * (i & 3u);
                    const uint qlb = ((i < 4u ? ql0 : ql1) >> sh8) & 0xFFu;
                    const uint qhb = ((i < 4u ? qh0 : qh1) >> sh8) & 0xFFu;
                    const float q = (float)((int)(((qlb >> ql_shift) & 0xFu) | (((qhb >> qh_shift) & 3u) << 4u)) - 32);
                    p0 += q * y0[i]; p1 += q * y1[i];
                }
                acc0[r] += ds * p0; acc1[r] += ds * p1;
            }
        }
    } else {
        const uint group = tiisg / 2, l = (tiisg % 2) * 8;
        const uint q_base = 32u * (group / 8u) + 16u * (group & 1u), shift = ((group / 2u) & 3u) * 2u;
        for (uint ib = 0; ib < nb; ib++) {
            const uint e0 = ib * 256u + group * 16u + l;
            if (e0 >= in_dim) continue;
            const float4 ya0 = ((device const float4 *)(m0 + e0))[0], yb0 = ((device const float4 *)(m0 + e0))[1];
            const float4 ya1 = ((device const float4 *)(m1 + e0))[0], yb1 = ((device const float4 *)(m1 + e0))[1];
            const float ys0 = (ya0.x + ya0.y + ya0.z + ya0.w) + (yb0.x + yb0.y + yb0.z + yb0.w);
            const float ys1 = (ya1.x + ya1.y + ya1.z + ya1.w) + (yb1.x + yb1.y + yb1.z + yb1.w);
            const bool last = trimmed && (in_dim % 256u) != 0u && ib + 1u == nb;
            const uint d_off = last ? qwen4_q2k_d_off(in_dim) : 80u;
            for (uint r = 0; r < NR; r++) {
                if (row0 + r >= out_rows) break;
                device const uchar *blk = (device const uchar *)(db + (uint64_t)(row0 + r) * row_bytes + (uint64_t)ib * 84u);
                const half2 dd = *(device const half2 *)(blk + d_off);
                const uint sc = blk[group];
                const float ds = (float)dd.x * (float)(sc & 0xFu), dm = (float)dd.y * (float)(sc >> 4);
                device const packed_uchar4 *qw = (device const packed_uchar4 *)(blk + 16u + q_base + l);
                const float4 q0 = float4((uchar4(qw[0]) >> shift) & uchar4(3u));
                const float4 q1 = float4((uchar4(qw[1]) >> shift) & uchar4(3u));
                acc0[r] = fma(ds, dot(q0, ya0) + dot(q1, yb0), fma(-dm, ys0, acc0[r]));
                acc1[r] = fma(ds, dot(q0, ya1) + dot(q1, yb1), fma(-dm, ys1, acc1[r]));
            }
        }
    }
}

template <uint TYPE, uint NR>
kernel void kernel_qwen4_moe_down_k(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    QWEN4_MR_PRELUDE(NR)
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    device const float *m = mid + pair * args.in_dim;
    device float *po = part + pair * args.out_rows;
    if (slot == args.n_slots) {
        if ((TYPE == 13u || TYPE == 14u) && args.n_tokens == 2u) {
            if (tok == 1u) return;
            const uint64_t pair1 = (uint64_t)n_out + slot;
            device const float *m1 = mid + pair1 * args.in_dim;
            device float *po1 = part + pair1 * args.out_rows;
            for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) {
                const uint64_t off = (uint64_t)r * args.shared_row_bytes;
                float2 v = (st == 8u)
                    ? qwen4_row_dot_q8_pair(sh_down + off, m, m1, dim, tiisg)
                    : float2(qwen4_row_dot(sh_down + off, m, st, dim, tiisg, false),
                             qwen4_row_dot(sh_down + off, m1, st, dim, tiisg, false));
                if (tiisg == 0) { po[r] = v.x; po1[r] = v.y; }
            }
            return;
        }
        QWEN4_MR_DOWN_SHARED(NR);
        return;
    }
    const int32_t expert = selected[(uint64_t)tok * args.n_slots + slot];
    if ((TYPE == 13u || TYPE == 14u) && args.n_tokens == 2u) {
        if (tok == 1u) {
            for (uint s0 = 0; s0 < args.n_slots; s0++) if (selected[s0] == expert) return;
        } else {
            int peer_slot = -1;
            for (uint s1 = 0; s1 < args.n_slots; s1++) if (selected[args.n_slots + s1] == expert) { peer_slot = (int)s1; break; }
            if (peer_slot >= 0) {
                const uint64_t pair1 = (uint64_t)n_out + (uint)peer_slot;
                device const float *m1 = mid + pair1 * args.in_dim;
                device float *po1 = part + pair1 * args.out_rows;
                const uint64_t ebase = (uint64_t)(uint)expert * args.expert_bytes;
                float acc0[NR], acc1[NR];
                qwen4_kdown_rows_pair<TYPE, NR>(down_base + ebase, args.row_bytes, row0, args.out_rows,
                                                m, m1, dim, tiisg, acc0, acc1, false);
                for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
                    const float v0 = simd_sum(acc0[r]), v1 = simd_sum(acc1[r]);
                    if (tiisg == 0) { po[row0 + r] = v0; po1[row0 + r] = v1; }
                }
                return;
            }
        }
    }
    const uint64_t ebase = (uint64_t)(uint)expert * args.expert_bytes;
    QWEN4_MR_DOWN_ROUTED(TYPE, NR, down_base + ebase);
}

/* Dedicated T=2 MTP verify Q2_K down kernel (NR=4): deduplicates the shared
 * Q8_0 expert across both tokens with ZERO register overhead on the routed
 * NR=4 Q2_K path (routed pair-dedup added register pressure on M5). */
kernel void kernel_qwen4_moe_down_q2k_pair(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    QWEN4_MR_PRELUDE(4)
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    device const float *m = mid + pair * args.in_dim;
    device float *po = part + pair * args.out_rows;
    if (slot == args.n_slots) {
        if (tok > 0u) return;
        const uint64_t pair1 = (uint64_t)n_out + slot;
        device const float *m1 = mid + pair1 * args.in_dim;
        device float *po1 = part + pair1 * args.out_rows;
        for (uint r = row0; r < row0 + 4u && r < args.out_rows; r++) {
            const uint64_t off = (uint64_t)r * args.shared_row_bytes;
            float2 v = (st == 8u)
                ? qwen4_row_dot_q8_pair(sh_down + off, m, m1, dim, tiisg)
                : float2(qwen4_row_dot(sh_down + off, m, st, dim, tiisg, false),
                         qwen4_row_dot(sh_down + off, m1, st, dim, tiisg, false));
            if (tiisg == 0) { po[r] = v.x; po1[r] = v.y; }
        }
        return;
    }
    const uint64_t ebase = (uint64_t)(uint)selected[(uint64_t)tok * args.n_slots + slot] * args.expert_bytes;
    QWEN4_MR_DOWN_ROUTED(10u, 4u, down_base + ebase);
}

template <uint TYPE, uint NR>
kernel void kernel_qwen4_moe_down_k_addr(
        constant ds4_metal_args_qwen4_moe & args,
        device const uint64_t *down_addrs,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        device const uint    *pending,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    QWEN4_MR_PRELUDE(NR)
    const bool shared = slot == args.n_slots;
    const int32_t expert = shared ? -1 : selected[(uint64_t)tok * args.n_slots + slot];
    if (qwen4_moe_addr_skip(args.phase, shared, expert, pending)) return;
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    device const float *m = mid + pair * args.in_dim;
    device float *po = part + pair * args.out_rows;
    if (shared) { QWEN4_MR_DOWN_SHARED(NR); return; }
    const uint64_t daddr = down_addrs[(uint)expert];
    if (daddr == 0) {
        if (tiisg == 0) for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) po[r] = 0.0f;
        return;
    }
    QWEN4_MR_DOWN_ROUTED(TYPE, NR, reinterpret_cast<device const char *>(daddr));
}

#define QWEN4_MR_MID_SIG device const char *, device const char *, device const int32_t *, device const float *, \
    device float *, device const char *, device const char *, uint3, ushort, ushort, ushort3
#define QWEN4_MR_MID_ADDR_SIG device const uint64_t *, device const uint64_t *, device const int32_t *, \
    device const float *, device float *, device const char *, device const char *, device const uint *, \
    uint3, ushort, ushort, ushort3
#define QWEN4_MR_DOWN_SIG device const char *, device const int32_t *, device const float *, device float *, \
    device const char *, uint3, ushort, ushort, ushort3
#define QWEN4_MR_DOWN_ADDR_SIG device const uint64_t *, device const int32_t *, device const float *, \
    device float *, device const char *, device const uint *, uint3, ushort, ushort, ushort3
template [[host_name("kernel_qwen4_moe_mid_iq2_nr1")]] kernel void kernel_qwen4_moe_mid_iq2<1>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_MID_SIG);
template [[host_name("kernel_qwen4_moe_mid_iq2_addr_nr1")]] kernel void kernel_qwen4_moe_mid_iq2_addr<1>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_MID_ADDR_SIG);
template [[host_name("kernel_qwen4_moe_mid_iq2_nr2")]] kernel void kernel_qwen4_moe_mid_iq2<2>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_MID_SIG);
template [[host_name("kernel_qwen4_moe_mid_iq2_nr4")]] kernel void kernel_qwen4_moe_mid_iq2<4>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_MID_SIG);
template [[host_name("kernel_qwen4_moe_mid_iq2_addr_nr2")]] kernel void kernel_qwen4_moe_mid_iq2_addr<2>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_MID_ADDR_SIG);
template [[host_name("kernel_qwen4_moe_mid_iq2_addr_nr4")]] kernel void kernel_qwen4_moe_mid_iq2_addr<4>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_MID_ADDR_SIG);
template [[host_name("kernel_qwen4_moe_down_q4k_nr2")]] kernel void kernel_qwen4_moe_down_k<12, 2>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_DOWN_SIG);
template [[host_name("kernel_qwen4_moe_down_q4k_nr4")]] kernel void kernel_qwen4_moe_down_k<12, 4>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_DOWN_SIG);
template [[host_name("kernel_qwen4_moe_down_q2k_nr2")]] kernel void kernel_qwen4_moe_down_k<10, 2>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_DOWN_SIG);
template [[host_name("kernel_qwen4_moe_down_q2k_nr4")]] kernel void kernel_qwen4_moe_down_k<10, 4>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_DOWN_SIG);
template [[host_name("kernel_qwen4_moe_down_q4k_addr_nr2")]] kernel void kernel_qwen4_moe_down_k_addr<12, 2>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_DOWN_ADDR_SIG);
template [[host_name("kernel_qwen4_moe_down_q4k_addr_nr4")]] kernel void kernel_qwen4_moe_down_k_addr<12, 4>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_DOWN_ADDR_SIG);
template [[host_name("kernel_qwen4_moe_down_q2k_addr_nr2")]] kernel void kernel_qwen4_moe_down_k_addr<10, 2>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_DOWN_ADDR_SIG);
template [[host_name("kernel_qwen4_moe_down_q2k_addr_nr4")]] kernel void kernel_qwen4_moe_down_k_addr<10, 4>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_DOWN_ADDR_SIG);
template [[host_name("kernel_qwen4_moe_down_q5k_nr2")]] kernel void kernel_qwen4_moe_down_k<13, 2>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_DOWN_SIG);
template [[host_name("kernel_qwen4_moe_down_q5k_nr4")]] kernel void kernel_qwen4_moe_down_k<13, 4>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_DOWN_SIG);
template [[host_name("kernel_qwen4_moe_down_q6k_nr2")]] kernel void kernel_qwen4_moe_down_k<14, 2>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_DOWN_SIG);
template [[host_name("kernel_qwen4_moe_down_q6k_nr4")]] kernel void kernel_qwen4_moe_down_k<14, 4>(constant ds4_metal_args_qwen4_moe &, QWEN4_MR_DOWN_SIG);

/* Verify rows over their distinct experts, for every expert type of the
 * Qwen4-35B files: the first (token, slot) pair of an expert's list computes
 * the rows of all its pairs, up to four per pass, so a weight is read and
 * decoded once per pass instead of once per token.  A lane owns a whole
 * 32-element group of a block, so the group's scale is decoded once, not once
 * per eight elements; the codes stay integers and the scale and offset apply
 * to the group's sums (two halves of 16: Q6_K scales those apart).
 * Devices with tensor ops take kernel_qwen4_moe_mid_tiles instead, which runs
 * these passes for the experts of one or two rows. */
template <uint TYPE> constexpr constant uint qwen4_grp_block = TYPE == 12u ? 144u : TYPE == 13u ? 176u : TYPE == 14u ? 210u : 136u;

/* x: the two halves' scales, m: what the group's activation sum subtracts */
template <uint TYPE>
static inline void qwen4_grp_scales(device const uchar *b, uint g, thread float2 &sc, thread float2 &m) {
    if (TYPE == 14u) {
        const float d = (float)(*(device const half *)(b + 208u));
        const packed_char2 v = *(device const packed_char2 *)(b + 192u + 2u * g);
        sc = d * float2(char2(v));
        m = sc * 32.0f;
    } else if (TYPE == 23u) {
        const uint sh = (uint)(*(device const ushort *)(b + 2u)), lo = *(device const uint *)(b + 4u);
        const uint ls = ((lo >> (4u * g)) & 0xFu) | (((sh >> (2u * g)) & 3u) << 4);
        sc = float2((float)(*(device const half *)b) * ((float)ls - 32.0f));
        m = float2(0.0f);
    } else {
        /* scales[12]: six bits each; the first four groups' in whole bytes,
         * whose top bits complete the nibbles of the last four */
        const uint4 h = *(device const uint4 *)b;
        const float2 dd = float2(as_type<half2>(h.x));
        const uint e = 8u * (g & 3u);
        const uint a = h.y >> e, c = h.z >> e, n = h.w >> e;
        const uint sv = g < 4u ? a & 63u : (n & 0xFu) | ((a >> 2) & 0x30u);
        const uint mv = g < 4u ? c & 63u : ((n >> 4) & 0xFu) | ((c >> 2) & 0x30u);
        sc = float2(dd.x * (float)sv);
        m = float2(dd.y * (float)mv);
    }
}

/* Codes of elements h * 16 + c * 8 .. + 7 of group g, the even ones in ev and
 * the odd ones in od.  A K-quant code stays where the masks leave it, in the
 * low bits of a half: a subnormal worth exactly 2^-24 times the code, which
 * needs no conversion (the callers' scales carry the 2^24; the trick is
 * Splash's, github.com/incoai/splash, Apache-2.0).  IQ4_XS gives its values. */
#define QWEN4_CODE_ONE 0x1p24f
template <uint TYPE>
static inline void qwen4_grp_codes(device const uchar *b, uint g, uint h, uint c, thread half4 &ev, thread half4 &od) {
    if (TYPE == 23u) {
        const uint2 q = (*(device const uint2 *)(b + 8u + 16u * g + 8u * c) >> (4u * h)) & 0x0F0F0F0Fu;
        const uchar4 u = as_type<uchar4>(q.x), v = as_type<uchar4>(q.y);
        ev = half4(ds4_metal_kvalues_iq4nl[u.x], ds4_metal_kvalues_iq4nl[u.z], ds4_metal_kvalues_iq4nl[v.x], ds4_metal_kvalues_iq4nl[v.z]);
        od = half4(ds4_metal_kvalues_iq4nl[u.y], ds4_metal_kvalues_iq4nl[u.w], ds4_metal_kvalues_iq4nl[v.y], ds4_metal_kvalues_iq4nl[v.w]);
        return;
    }
    const uint l = 16u * h + 8u * c;
    uint2 q;
    if (TYPE == 14u) {
        const uint hb = g >> 2, k = g & 3u;
        const uint2 lo = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(b + 64u * hb + 32u * (k & 1u) + l)));
        const uint2 hi = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(b + 128u + 32u * hb + l)));
        q = ((lo >> (4u * (k >> 1))) & 0x0F0F0F0Fu) | (((hi >> (2u * k)) & 0x03030303u) << 4);
    } else {
        q = (*(device const uint2 *)(b + (TYPE == 13u ? 48u : 16u) + 32u * (g >> 1) + l) >> (4u * (g & 1u))) & 0x0F0F0F0Fu;
        if (TYPE == 13u) q |= ((*(device const uint2 *)(b + 16u + l) >> g) & 0x01010101u) << 4;
    }
    ev = as_type<half4>(q & 0x00FF00FFu);
    od = as_type<half4>((q >> 8) & 0x00FF00FFu);
}

/* NW weight rows (at wr[]) times NJ activation rows (at xs[]) over the lane's
 * groups, one per step blocks. */
template <uint TYPE, uint NW, uint NJ>
static inline void qwen4_grp_dot(thread device const uchar * const *wr, thread device const float * const *xs,
                                 uint g, uint nb, uint step, thread float (&acc)[NJ][NW]) {
    for (uint ib = 0; ib < nb; ib += step) {
        float2 sc[NW], m[NW];
#pragma clang loop unroll(full)
        for (uint r = 0; r < NW; r++) {
            qwen4_grp_scales<TYPE>(wr[r] + ib * qwen4_grp_block<TYPE>, g, sc[r], m[r]);
            if (TYPE != 23u) sc[r] *= QWEN4_CODE_ONE;
        }
#pragma clang loop unroll(full)
        for (uint h = 0; h < 2u; h++) {
            float sq[NJ][NW], sx[NJ];
#pragma clang loop unroll(full)
            for (uint j = 0; j < NJ; j++) {
                sx[j] = 0.0f;
#pragma clang loop unroll(full)
                for (uint r = 0; r < NW; r++) sq[j][r] = 0.0f;
            }
#pragma clang loop unroll(full)
            for (uint c = 0; c < 2u; c++) {
                float4 xe[NJ], xo[NJ];
#pragma clang loop unroll(full)
                for (uint j = 0; j < NJ; j++) {
                    device const float4 *y = (device const float4 *)(xs[j] + ib * 256u + 16u * h + 8u * c);
                    const float4 y0 = y[0], y1 = y[1];
                    xe[j] = float4(y0.xz, y1.xz); xo[j] = float4(y0.yw, y1.yw);
                    if (TYPE != 23u) sx[j] += dot(xe[j] + xo[j], float4(1.0f));
                }
#pragma clang loop unroll(full)
                for (uint r = 0; r < NW; r++) {
                    half4 ev, od;
                    qwen4_grp_codes<TYPE>(wr[r] + ib * qwen4_grp_block<TYPE>, g, h, c, ev, od);
#pragma clang loop unroll(full)
                    for (uint j = 0; j < NJ; j++) sq[j][r] += dot(float4(ev), xe[j]) + dot(float4(od), xo[j]);
                }
            }
#pragma clang loop unroll(full)
            for (uint j = 0; j < NJ; j++)
#pragma clang loop unroll(full)
                for (uint r = 0; r < NW; r++) {
                    acc[j][r] += sc[r][h] * sq[j][r];
                    if (TYPE != 23u) acc[j][r] -= m[r][h] * sx[j];
                }
        }
    }
}

template <uint TYPE, uint NR, uint NJ, typename ARGS>
static inline void qwen4_moe_mid_grp_pass(
        constant ARGS & args, device const char *gate_base, device const char *up_base,
        device const float *x, device float *mid, device const int32_t *list, uint64_t ebase, uint row0, ushort lane) {
    device const float *xs[NJ];
    device const uchar *wr[2 * NR];
    uint pairs[NJ];
    float acc[NJ][2 * NR];
    const uint g = lane % 8u, b0 = lane / 8u, nb = args.in_dim / 256u;   /* a multiple of four blocks */
#pragma clang loop unroll(full)
    for (uint j = 0; j < NJ; j++) {
        pairs[j] = (uint)list[j];
        xs[j] = x + (uint64_t)(pairs[j] / args.n_slots) * args.in_dim + b0 * 256u + g * 32u;
#pragma clang loop unroll(full)
        for (uint r = 0; r < 2 * NR; r++) acc[j][r] = 0.0f;
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < NR; r++) {
        const uint64_t off = ebase + (uint64_t)(row0 + r) * args.row_bytes + b0 * qwen4_grp_block<TYPE>;
        wr[2 * r] = (device const uchar *)(gate_base + off);
        wr[2 * r + 1] = (device const uchar *)(up_base + off);
    }
    qwen4_grp_dot<TYPE, 2 * NR, NJ>(wr, xs, g, nb, 4u, acc);
#pragma clang loop unroll(full)
    for (uint j = 0; j < NJ; j++) {
#pragma clang loop unroll(full)
        for (uint r = 0; r < NR; r++) {
            const float ga = simd_sum(acc[j][2 * r]), u = simd_sum(acc[j][2 * r + 1]);
            if (lane == 0) mid[(uint64_t)pairs[j] * args.out_rows + row0 + r] = qwen4_silu(ga) * u;
        }
    }
}

/* K is two blocks here: sixteen lanes hold a row's groups, so the two halves
 * of the simdgroup take NR / 2 rows each and one reduction serves both. */
template <uint TYPE, uint NR, uint NJ, typename ARGS>
static inline void qwen4_moe_down_grp_pass(
        constant ARGS & args, device const char *down_base,
        device const float *mid, device float *part, device const int32_t *list, uint64_t ebase, uint row0, ushort lane) {
    constexpr uint NH = NR / 2;
    device const float *ms[NJ];
    device const uchar *wr[NH];
    uint pairs[NJ];
    float acc[NJ][NH];
    const uint g = lane % 8u, b0 = (lane / 8u) & 1u, half_row = (lane / 16u) * NH;
#pragma clang loop unroll(full)
    for (uint j = 0; j < NJ; j++) {
        pairs[j] = (uint)list[j];
        ms[j] = mid + (uint64_t)pairs[j] * args.in_dim + b0 * 256u + g * 32u;
#pragma clang loop unroll(full)
        for (uint r = 0; r < NH; r++) acc[j][r] = 0.0f;
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < NH; r++)
        wr[r] = (device const uchar *)(down_base + ebase + (uint64_t)(row0 + half_row + r) * args.row_bytes + b0 * qwen4_grp_block<TYPE>);
    qwen4_grp_dot<TYPE, NH, NJ>(wr, ms, g, args.in_dim / 256u, 2u, acc);
#pragma clang loop unroll(full)
    for (uint j = 0; j < NJ; j++) {
#pragma clang loop unroll(full)
        for (uint r = 0; r < NH; r++) {
            float v = quad_sum(acc[j][r]);
            v += simd_shuffle_xor(v, 4);
            v += simd_shuffle_xor(v, 8);
            if ((lane & 15u) == 0) part[(uint64_t)pairs[j] * args.out_rows + row0 + half_row + r] = v;
        }
    }
}

/* out_rows is a multiple of NR (checked by the host) */
#define QWEN4_GRP_PRELUDE(NR_, OUT_) \
    const uint slot = tgpig.y, tok = tgpig.z; \
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * (NR_); \
    if (row0 >= args.out_rows || slot >= args.n_slots || tok >= args.n_tokens) return; \
    const uint pair = tok * args.n_slots + slot; \
    const int32_t expert = selected[pair]; \
    if (expert < 0 || (uint)expert >= args.n_total_expert) { \
        if (tiisg == 0) for (uint r = 0; r < (NR_); r++) (OUT_)[(uint64_t)pair * args.out_rows + row0 + r] = 0.0f; \
        return; \
    } \
    device const int32_t *list = lists + (uint64_t)(uint)expert * args.list_cap; \
    const uint count = min((uint)counts[expert], args.list_cap); \
    if (count == 0 || (uint)list[0] != pair) return; \
    const uint64_t ebase = (uint64_t)(uint)expert * args.expert_bytes;

template <uint TYPE, uint NR>
kernel void kernel_qwen4_moe_mid_grp(
        constant ds4_metal_args_qwen4_moe & args,
        device const char *gate_base, device const char *up_base,
        device const int32_t *selected, device const float *x, device float *mid,
        device const int32_t *lists, device const int32_t *counts,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    QWEN4_GRP_PRELUDE(NR, mid)
    for (uint j0 = 0; j0 < count; j0 += 4u) {
        switch (min(4u, count - j0)) {
        case 1u: qwen4_moe_mid_grp_pass<TYPE, NR, 1>(args, gate_base, up_base, x, mid, list + j0, ebase, row0, tiisg); break;
        case 2u: qwen4_moe_mid_grp_pass<TYPE, NR, 2>(args, gate_base, up_base, x, mid, list + j0, ebase, row0, tiisg); break;
        case 3u: qwen4_moe_mid_grp_pass<TYPE, NR, 3>(args, gate_base, up_base, x, mid, list + j0, ebase, row0, tiisg); break;
        default: qwen4_moe_mid_grp_pass<TYPE, NR, 4>(args, gate_base, up_base, x, mid, list + j0, ebase, row0, tiisg); break;
        }
    }
}

template <uint TYPE, uint NR>
kernel void kernel_qwen4_moe_down_grp(
        constant ds4_metal_args_qwen4_moe & args,
        device const char *down_base,
        device const int32_t *selected, device const float *mid, device float *part,
        device const int32_t *lists, device const int32_t *counts,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    QWEN4_GRP_PRELUDE(NR, part)
    for (uint j0 = 0; j0 < count; j0 += 4u) {
        switch (min(4u, count - j0)) {
        case 1u: qwen4_moe_down_grp_pass<TYPE, NR, 1>(args, down_base, mid, part, list + j0, ebase, row0, tiisg); break;
        case 2u: qwen4_moe_down_grp_pass<TYPE, NR, 2>(args, down_base, mid, part, list + j0, ebase, row0, tiisg); break;
        case 3u: qwen4_moe_down_grp_pass<TYPE, NR, 3>(args, down_base, mid, part, list + j0, ebase, row0, tiisg); break;
        default: qwen4_moe_down_grp_pass<TYPE, NR, 4>(args, down_base, mid, part, list + j0, ebase, row0, tiisg); break;
        }
    }
}

#define QWEN4_GRP_MID_INST(TYPE_, NR_, NAME_) \
template [[host_name(NAME_)]] kernel void kernel_qwen4_moe_mid_grp<TYPE_, NR_>(constant ds4_metal_args_qwen4_moe &, \
        device const char *, device const char *, device const int32_t *, device const float *, device float *, \
        device const int32_t *, device const int32_t *, uint3, ushort3, ushort, ushort);
#define QWEN4_GRP_DOWN_INST(TYPE_, NR_, NAME_) \
template [[host_name(NAME_)]] kernel void kernel_qwen4_moe_down_grp<TYPE_, NR_>(constant ds4_metal_args_qwen4_moe &, \
        device const char *, device const int32_t *, device const float *, device float *, \
        device const int32_t *, device const int32_t *, uint3, ushort3, ushort, ushort);
QWEN4_GRP_MID_INST(12, 1, "kernel_qwen4_moe_mid_grp_q4k")
QWEN4_GRP_MID_INST(13, 1, "kernel_qwen4_moe_mid_grp_q5k")
QWEN4_GRP_MID_INST(14, 1, "kernel_qwen4_moe_mid_grp_q6k")
QWEN4_GRP_MID_INST(23, 1, "kernel_qwen4_moe_mid_grp_iq4xs")
QWEN4_GRP_DOWN_INST(13, 4, "kernel_qwen4_moe_down_grp_q5k")
QWEN4_GRP_DOWN_INST(14, 4, "kernel_qwen4_moe_down_grp_q6k")

/* MXFP4 routed down rows with four blocks per lane requested before the
 * accumulation chain.  The shipped qwen4_row_dot loop for type 39 compiles
 * to s = t0*y0 + t1*y1 + t2*y16 + t3*y17 (left to right), acc += s*d; that
 * order is spelled out with reassociation pinned off (tests/test_qwen4_kernels.c
 * pins the rows against kernel_qwen4_moe_down).  The shared Q8 slot keeps the
 * generic row dot. */
#define QWEN4_MXFP4_PF_ACC_TO(ACC_, E_, Q0_, Q1_, Y0_, Y1_, Y16_, Y17_) do { \
    const float d_ = ds4_metal_e8m0_to_f32(E_); \
    const float t0_ = ds4_metal_mxfp4_values[(Q0_) & 0xfu], t1_ = ds4_metal_mxfp4_values[(Q1_) & 0xfu]; \
    const float t2_ = ds4_metal_mxfp4_values[(Q0_) >> 4], t3_ = ds4_metal_mxfp4_values[(Q1_) >> 4]; \
    float s_ = t0_ * (Y0_); \
    /*ACC1*/ s_ = fma(t1_, (Y1_), s_);\
    /*ACC2*/ s_ = fma(t2_, (Y16_), s_);\
    /*ACC3*/ s_ = fma(t3_, (Y17_), s_);\
    /*ACC4*/ (ACC_) = (ACC_) + s_ * d_;\
} while (0)
#define QWEN4_MXFP4_PF_ACC(E_, Q0_, Q1_, Y0_, Y1_, Y16_, Y17_) \
    QWEN4_MXFP4_PF_ACC_TO(acc, E_, Q0_, Q1_, Y0_, Y1_, Y16_, Y17_)

kernel void kernel_qwen4_moe_down_mxfp4_pf(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nr = is_function_constant_defined(qwen4_mv_rows) ? qwen4_mv_rows : 2u;
    const uint dim = is_function_constant_defined(qwen4_mv_dim) ? qwen4_mv_dim : args.in_dim;
    const uint st = is_function_constant_defined(qwen4_mv_shared_type) ? qwen4_mv_shared_type : args.shared_type;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * nr;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    device const float *m = mid + pair * args.in_dim;
    if (slot == args.n_slots) {
        for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
            const float v = qwen4_row_dot(sh_down + (uint64_t)r * args.shared_row_bytes, m, st, dim, tiisg, false);
            if (tiisg == 0) part[pair * args.out_rows + r] = v;
        }
        return;
    }
    const uint64_t ebase = (uint64_t)(uint)selected[(uint64_t)tok * args.n_slots + slot] * args.expert_bytes;
    const uint ix = tiisg / 8, it = tiisg % 8;
    const uint nb = dim / 32;
    for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
        device const uchar *row = (device const uchar *)(down_base + ebase + (uint64_t)r * args.row_bytes);
        float acc = 0.0f;
        uint ib = ix;
        for (; ib + 12u < nb; ib += 16u) {
            device const uchar *b0 = row + (uint64_t)ib * 17u;
            device const uchar *b1 = b0 + 4u * 17u, *b2 = b0 + 8u * 17u, *b3 = b0 + 12u * 17u;
            device const float *y0 = m + ib * 32u + it * 2u;
            device const float *y1 = y0 + 128u, *y2 = y0 + 256u, *y3 = y0 + 384u;
            const uchar e0 = b0[0], e1 = b1[0], e2 = b2[0], e3 = b3[0];
            const uint p0 = b0[1 + it * 2u], q0 = b0[2 + it * 2u];
            const uint p1 = b1[1 + it * 2u], q1 = b1[2 + it * 2u];
            const uint p2 = b2[1 + it * 2u], q2 = b2[2 + it * 2u];
            const uint p3 = b3[1 + it * 2u], q3 = b3[2 + it * 2u];
            const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17];
            const float y1a = y1[0], y1b = y1[1], y1c = y1[16], y1d = y1[17];
            const float y2a = y2[0], y2b = y2[1], y2c = y2[16], y2d = y2[17];
            const float y3a = y3[0], y3b = y3[1], y3c = y3[16], y3d = y3[17];
            QWEN4_MXFP4_PF_ACC(e0, p0, q0, y0a, y0b, y0c, y0d);
            QWEN4_MXFP4_PF_ACC(e1, p1, q1, y1a, y1b, y1c, y1d);
            QWEN4_MXFP4_PF_ACC(e2, p2, q2, y2a, y2b, y2c, y2d);
            QWEN4_MXFP4_PF_ACC(e3, p3, q3, y3a, y3b, y3c, y3d);
        }
        for (; ib < nb; ib += 4u) {
            device const uchar *b0 = row + (uint64_t)ib * 17u;
            device const float *y0 = m + ib * 32u + it * 2u;
            const uchar e0 = b0[0];
            const uint p0 = b0[1 + it * 2u], q0 = b0[2 + it * 2u];
            const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17];
            QWEN4_MXFP4_PF_ACC(e0, p0, q0, y0a, y0b, y0c, y0d);
        }
        const float v = simd_sum(acc);
        if (tiisg == 0) part[pair * args.out_rows + r] = v;
    }
}

#define QWEN4_MXFP4_GROUPED_ROWS(ACC_, M_, IB_) do { \
    device const float *y0 = (M_) + (IB_) * 32u + it * 2u; \
    device const float *y1 = y0 + 128u, *y2 = y0 + 256u, *y3 = y0 + 384u; \
    const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17]; \
    const float y1a = y1[0], y1b = y1[1], y1c = y1[16], y1d = y1[17]; \
    const float y2a = y2[0], y2b = y2[1], y2c = y2[16], y2d = y2[17]; \
    const float y3a = y3[0], y3b = y3[1], y3c = y3[16], y3d = y3[17]; \
    QWEN4_MXFP4_PF_ACC_TO(ACC_, e0, p0, q0, y0a, y0b, y0c, y0d); \
    QWEN4_MXFP4_PF_ACC_TO(ACC_, e1, p1, q1, y1a, y1b, y1c, y1d); \
    QWEN4_MXFP4_PF_ACC_TO(ACC_, e2, p2, q2, y2a, y2b, y2c, y2d); \
    QWEN4_MXFP4_PF_ACC_TO(ACC_, e3, p3, q3, y3a, y3b, y3c, y3d); \
} while (0)
#define QWEN4_MXFP4_GROUPED_TAIL(ACC_, M_, IB_) do { \
    device const float *y0 = (M_) + (IB_) * 32u + it * 2u; \
    const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17]; \
    QWEN4_MXFP4_PF_ACC_TO(ACC_, e0, p0, q0, y0a, y0b, y0c, y0d); \
} while (0)

/* One pass of the grouped down kernel over NJ pairs of one expert: the
 * per-token kernel's prefetched chain per row, one named accumulator per
 * pair, no per-pair branch inside the block loop. */
template <uint NJ>
static inline void qwen4_moe_down_mxfp4_pass(
        constant ds4_metal_args_qwen4_moe & args,
        device const char *down_base, device const float *mid, device float *part,
        device const int32_t *list, uint64_t ebase, uint row0, uint nb, uint ix, uint it, ushort tiisg) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    uint pairs[NJ];
    device const float *ms[NJ];
#pragma clang loop unroll(full)
    for (uint j = 0; j < NJ; j++) {
        pairs[j] = (uint)list[j];
        ms[j] = mid + (uint64_t)pairs[j] * args.in_dim;
    }
    /* both rows of the simdgroup walk their blocks together: two
     * independent chains per pair in flight instead of one after the other;
     * each chain's own order is the per-token kernel's */
    const bool two = row0 + 1u < args.out_rows;
    device const uchar *rowa = (device const uchar *)(down_base + ebase + (uint64_t)row0 * args.row_bytes);
    device const uchar *rowb = rowa + (two ? args.row_bytes : 0u);
    float acca[NJ], accb[NJ];
#pragma clang loop unroll(full)
    for (uint j = 0; j < NJ; j++) { acca[j] = 0.0f; accb[j] = 0.0f; }
    uint ib = ix;
    for (; ib + 12u < nb; ib += 16u) {
        device const uchar *a0 = rowa + (uint64_t)ib * 17u;
        device const uchar *a1 = a0 + 4u * 17u, *a2 = a0 + 8u * 17u, *a3 = a0 + 12u * 17u;
        device const uchar *c0 = rowb + (uint64_t)ib * 17u;
        device const uchar *c1 = c0 + 4u * 17u, *c2 = c0 + 8u * 17u, *c3 = c0 + 12u * 17u;
        const uchar ea0 = a0[0], ea1 = a1[0], ea2 = a2[0], ea3 = a3[0];
        const uint pa0 = a0[1 + it * 2u], qa0 = a0[2 + it * 2u];
        const uint pa1 = a1[1 + it * 2u], qa1 = a1[2 + it * 2u];
        const uint pa2 = a2[1 + it * 2u], qa2 = a2[2 + it * 2u];
        const uint pa3 = a3[1 + it * 2u], qa3 = a3[2 + it * 2u];
        const uchar eb0 = c0[0], eb1 = c1[0], eb2 = c2[0], eb3 = c3[0];
        const uint pb0 = c0[1 + it * 2u], qb0 = c0[2 + it * 2u];
        const uint pb1 = c1[1 + it * 2u], qb1 = c1[2 + it * 2u];
        const uint pb2 = c2[1 + it * 2u], qb2 = c2[2 + it * 2u];
        const uint pb3 = c3[1 + it * 2u], qb3 = c3[2 + it * 2u];
#pragma clang loop unroll(full)
        for (uint j = 0; j < NJ; j++) {
            device const float *y0 = ms[j] + ib * 32u + it * 2u;
            device const float *y1 = y0 + 128u, *y2 = y0 + 256u, *y3 = y0 + 384u;
            const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17];
            const float y1a = y1[0], y1b = y1[1], y1c = y1[16], y1d = y1[17];
            const float y2a = y2[0], y2b = y2[1], y2c = y2[16], y2d = y2[17];
            const float y3a = y3[0], y3b = y3[1], y3c = y3[16], y3d = y3[17];
            QWEN4_MXFP4_PF_ACC_TO(acca[j], ea0, pa0, qa0, y0a, y0b, y0c, y0d);
            QWEN4_MXFP4_PF_ACC_TO(acca[j], ea1, pa1, qa1, y1a, y1b, y1c, y1d);
            QWEN4_MXFP4_PF_ACC_TO(acca[j], ea2, pa2, qa2, y2a, y2b, y2c, y2d);
            QWEN4_MXFP4_PF_ACC_TO(acca[j], ea3, pa3, qa3, y3a, y3b, y3c, y3d);
            QWEN4_MXFP4_PF_ACC_TO(accb[j], eb0, pb0, qb0, y0a, y0b, y0c, y0d);
            QWEN4_MXFP4_PF_ACC_TO(accb[j], eb1, pb1, qb1, y1a, y1b, y1c, y1d);
            QWEN4_MXFP4_PF_ACC_TO(accb[j], eb2, pb2, qb2, y2a, y2b, y2c, y2d);
            QWEN4_MXFP4_PF_ACC_TO(accb[j], eb3, pb3, qb3, y3a, y3b, y3c, y3d);
        }
    }
    for (; ib < nb; ib += 4u) {
        device const uchar *a0 = rowa + (uint64_t)ib * 17u;
        device const uchar *c0 = rowb + (uint64_t)ib * 17u;
        const uchar ea0 = a0[0], eb0 = c0[0];
        const uint pa0 = a0[1 + it * 2u], qa0 = a0[2 + it * 2u];
        const uint pb0 = c0[1 + it * 2u], qb0 = c0[2 + it * 2u];
#pragma clang loop unroll(full)
        for (uint j = 0; j < NJ; j++) {
            device const float *y0 = ms[j] + ib * 32u + it * 2u;
            const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17];
            QWEN4_MXFP4_PF_ACC_TO(acca[j], ea0, pa0, qa0, y0a, y0b, y0c, y0d);
            QWEN4_MXFP4_PF_ACC_TO(accb[j], eb0, pb0, qb0, y0a, y0b, y0c, y0d);
        }
    }
#pragma clang loop unroll(full)
    for (uint j = 0; j < NJ; j++) {
        const float va = simd_sum(acca[j]);
        const float vb = simd_sum(accb[j]);
        if (tiisg == 0) {
            part[(uint64_t)pairs[j] * args.out_rows + row0] = va;
            if (two) part[(uint64_t)pairs[j] * args.out_rows + row0 + 1u] = vb;
        }
    }
}
#undef QWEN4_MXFP4_GROUPED_ROWS
#undef QWEN4_MXFP4_GROUPED_TAIL

/* kernel_qwen4_moe_down_mxfp4_pf over the batch's distinct experts, on the
 * same list ownership as kernel_qwen4_moe_mid_q4k_grouped: the owning
 * threadgroup walks each of its rows once per four pairs of the list, every
 * pair with its own accumulator and the pinned chain order, so each pair's
 * rows are the per-token kernel's bit for bit. */
kernel void kernel_qwen4_moe_down_mxfp4_grouped(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const int32_t *lists,
        device const int32_t *counts,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 2u;
    if (row0 >= args.out_rows || slot >= args.n_slots || tok >= args.n_tokens) return;
    const uint pair = tok * args.n_slots + slot;
    const int32_t expert = selected[pair];
    if (expert < 0 || (uint)expert >= args.n_total_expert) {
        if (tiisg == 0) {
            for (uint r = row0; r < row0 + 2u && r < args.out_rows; r++) part[(uint64_t)pair * args.out_rows + r] = 0.0f;
        }
        return;
    }
    device const int32_t *list = lists + (uint64_t)(uint)expert * args.list_cap;
    const uint count = min((uint)counts[expert], args.list_cap);
    if (count == 0 || (uint)list[0] != pair) return;
    const uint64_t ebase = (uint64_t)(uint)expert * args.expert_bytes;
    const uint ix = tiisg / 8, it = tiisg % 8;
    const uint nb = args.in_dim / 32;
    /* Up to four pairs per pass, the count a template constant (see the mid
     * kernel). */
    for (uint j0 = 0; j0 < count; j0 += 4u) {
        const uint nj = min(4u, count - j0);
        switch (nj) {
        case 1u: qwen4_moe_down_mxfp4_pass<1>(args, down_base, mid, part, list + j0, ebase, row0, nb, ix, it, tiisg); break;
        case 2u: qwen4_moe_down_mxfp4_pass<2>(args, down_base, mid, part, list + j0, ebase, row0, nb, ix, it, tiisg); break;
        case 3u: qwen4_moe_down_mxfp4_pass<3>(args, down_base, mid, part, list + j0, ebase, row0, nb, ix, it, tiisg); break;
        default: qwen4_moe_down_mxfp4_pass<4>(args, down_base, mid, part, list + j0, ebase, row0, nb, ix, it, tiisg); break;
        }
    }
}

struct ds4_metal_args_qwen4_moe_reduce {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t dim;
    uint32_t shared_src;    /* 0 none, 1 part slot n_slots, 2 shared buffer */
    uint32_t n_hc;          /* > 0: also R[s][d] += 2*sigmoid(inj[s]/hc) * out[d] */
    uint32_t part_stride;   /* slots per token in part */
    uint32_t pad1;
    uint32_t pad2;
};

/* out = sum_s weights[s] * part[s] (+ sigmoid(shared_gate) * shared), with
 * the hyper-connection combine folded in when n_hc is set. */
kernel void kernel_qwen4_moe_reduce(
        constant ds4_metal_args_qwen4_moe_reduce & args,
        device const float *part,        /* [T][part_stride][dim] */
        device const float *weights,     /* [T][n_slots] */
        device const float *shared_gate, /* [T] raw logit */
        device float       *out,         /* [T][dim] */
        device float       *R,           /* [T][n_hc*dim] */
        device const float *inj,         /* [T][n_hc*chunks][n_hc] norm partials */
        device const float *shared,      /* [T][dim] when shared_src == 2 */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint d = tgpig.x * ntg.x + tid;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    threadgroup float wgt[8];
    if (args.n_hc && tid < args.n_hc) {
        wgt[tid] = qwen4_hc_inject_weight(inj + (uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS * args.n_hc, args.n_hc, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= args.dim) return;
    float acc = 0.0f;
    /* Guard each partial against NaN/Inf from a corrupted expert GEMV so one bad
     * slot cannot poison the reduced output and the hyper-connection residual R
     * (cf antirez/ds4 #1025). Finite partials add in the same order, so the
     * healthy path is bit-identical. */
    for (uint s = 0; s < args.n_slots; s++) {
        const float p = weights[(uint64_t)tok * args.n_slots + s] *
               part[((uint64_t)tok * args.part_stride + s) * args.dim + d];
        if (isfinite(p)) acc += p;
    }
    if (args.shared_src == 1) {
        const float p = qwen4_sigmoid(shared_gate[tok]) * part[((uint64_t)tok * args.part_stride + args.n_slots) * args.dim + d];
        if (isfinite(p)) acc += p;
    } else if (args.shared_src == 2) {
        const float p = qwen4_sigmoid(shared_gate[tok]) * shared[(uint64_t)tok * args.dim + d];
        if (isfinite(p)) acc += p;
    }
    out[(uint64_t)tok * args.dim + d] = acc;
    if (args.n_hc) {
        device float *r = R + (uint64_t)tok * args.dim * args.n_hc;
        for (uint s = 0; s < args.n_hc; s++) r[s * args.dim + d] += wgt[s] * acc;
    }
}

/* float4 variant of kernel_qwen4_moe_reduce for dim % 4 == 0: each thread
 * owns four consecutive dims so every part/weights/out/R access is one
 * 16-byte vector instead of four scalar streams.  Per-element accumulation
 * order is unchanged, so results are bit-identical to the scalar kernel. */
kernel void kernel_qwen4_moe_reduce_v4(
        constant ds4_metal_args_qwen4_moe_reduce & args,
        device const float *part,        /* [T][part_stride][dim] */
        device const float *weights,     /* [T][n_slots] */
        device const float *shared_gate, /* [T] raw logit */
        device float       *out,         /* [T][dim] */
        device float       *R,           /* [T][n_hc*dim] */
        device const float *inj,         /* [T][n_hc*chunks][n_hc] norm partials */
        device const float *shared,      /* [T][dim] when shared_src == 2 */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint d4 = (tgpig.x * ntg.x + tid) * 4u;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    threadgroup float wgt[8];
    if (args.n_hc && tid < args.n_hc) {
        wgt[tid] = qwen4_hc_inject_weight(inj + (uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS * args.n_hc, args.n_hc, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d4 >= args.dim) return;
    const uint64_t pbase = ((uint64_t)tok * args.part_stride) * args.dim + d4;
    const uint64_t wbase = (uint64_t)tok * args.n_slots;
    float4 acc = 0.0f;
    for (uint s = 0; s < args.n_slots; s++) {
        const float w = weights[wbase + s];
        const float4 p = w * *(device const float4 *)(part + pbase + (uint64_t)s * args.dim);
        acc.x += isfinite(p.x) ? p.x : 0.0f;
        acc.y += isfinite(p.y) ? p.y : 0.0f;
        acc.z += isfinite(p.z) ? p.z : 0.0f;
        acc.w += isfinite(p.w) ? p.w : 0.0f;
    }
    if (args.shared_src == 1) {
        const float g = qwen4_sigmoid(shared_gate[tok]);
        const float4 p = g * *(device const float4 *)(part + pbase + (uint64_t)args.n_slots * args.dim);
        acc.x += isfinite(p.x) ? p.x : 0.0f;
        acc.y += isfinite(p.y) ? p.y : 0.0f;
        acc.z += isfinite(p.z) ? p.z : 0.0f;
        acc.w += isfinite(p.w) ? p.w : 0.0f;
    } else if (args.shared_src == 2) {
        const float g = qwen4_sigmoid(shared_gate[tok]);
        const float4 p = g * *(device const float4 *)(shared + (uint64_t)tok * args.dim + d4);
        acc.x += isfinite(p.x) ? p.x : 0.0f;
        acc.y += isfinite(p.y) ? p.y : 0.0f;
        acc.z += isfinite(p.z) ? p.z : 0.0f;
        acc.w += isfinite(p.w) ? p.w : 0.0f;
    }
    *(device float4 *)(out + (uint64_t)tok * args.dim + d4) = acc;
    if (args.n_hc) {
        device float *r = R + (uint64_t)tok * args.dim * args.n_hc + d4;
        for (uint s = 0; s < args.n_hc; s++) {
            *(device float4 *)(r + (uint64_t)s * args.dim) += wgt[s] * acc;
        }
    }
}

/* --- prefill: expert-grouped GEMMs -------------------------------------- */

struct ds4_metal_args_qwen4_moe_mm {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t n_out;        /* slots per token in the mid/part layout */
    uint32_t in_dim;
    uint32_t out_rows;
    uint32_t weight_type;  /* 8 q8_0, 10 q2_K, 12 q4_K, 16 iq2_xxs, 39 mxfp4 */
    uint32_t row_bytes;
    uint32_t list_cap;
    uint64_t expert_bytes;
    uint32_t n_expert;
    uint32_t tiles_per_launch;
    uint32_t tail_base; /* host binds the same value to function constant 905 */
    uint32_t expert_major; /* grid x = tile * row_blocks + row_block, z = 1 */
    uint32_t skip_mma;  /* diagnostic: stage weights/B but skip tensor MMA */
};

/* Threadgroup -> (row block, first tile).  Expert-major order keeps one
 * expert's tiles adjacent so its rows are reused from cache; the K loop and
 * accumulation order of every tile are unchanged. */
static inline uint2 qwen4_moe_mm_block(constant ds4_metal_args_qwen4_moe_mm & args, uint3 tgpig) {
    if (!args.expert_major) return uint2(tgpig.x, tgpig.z);
    const uint n_rb = (args.out_rows + 31u) / 32u;   /* QWEN4_MM_ROWS-sized blocks */
    return uint2(tgpig.x % n_rb, tgpig.x / n_rb);
}

/* Zero retains runtime dispatch; a bound quantization removes the other
 * dequantizers without changing the tile arithmetic. */
constant uint qwen4_moe_weight_type [[function_constant(900)]];
constant uint qwen4_moe_tail_base [[function_constant(905)]];

#define QWEN4_MM_ROWS 32
#define QWEN4_MM_TOKS 8

/* Per-expert (token, slot) lists from the router selection.  One threadgroup
 * per dispatch; counts live in threadgroup memory until the end. */
kernel void kernel_qwen4_moe_build_lists(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const int32_t *selected,   /* [T][n_slots] */
        device int32_t       *lists,      /* [n_expert][list_cap]: t*n_slots + slot */
        device int32_t       *counts,     /* [n_expert] */
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    threadgroup atomic_int cnt[QWEN4_ROUTER_MAX_EXPERT];
    const uint nth = ntg.x;
    for (uint e = tid; e < args.n_expert; e += nth) atomic_store_explicit(&cnt[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_pairs = args.n_tokens * args.n_slots;
    for (uint p = tid; p < n_pairs; p += nth) {
        const uint e = (uint)selected[p];
        if (e >= args.n_expert) continue;
        const int slot = atomic_fetch_add_explicit(&cnt[e], 1, memory_order_relaxed);
        if ((uint)slot < args.list_cap) lists[(uint64_t)e * args.list_cap + (uint)slot] = (int32_t)p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < args.n_expert; e += nth) {
        int c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
        counts[e] = c < (int)args.list_cap ? c : (int)args.list_cap;
    }
}

/* 8 consecutive values (quarter q of 32-wide block b) of a GSQ-RCO or BF16
 * row into registers: ggml-quants.c dequantizers @931351ea (MIT), the same
 * coordinates as the qwen4_lane_* helpers (super-block b / 8, 32-wide
 * sub-block b % 8).  The tiled GEMMs stage through it and
 * kernel_qwen4_gsq_mv dots it in registers. */
static inline void qwen4_gsq_deq8(device const char *row, uint b, uint q, uint type, thread float *v) {
    if (type == 30) {   /* BF16 */
        device const ushort *w = (device const ushort *)row + b * 32 + q * 8;
        for (uint i = 0; i < 8; i++) v[i] = as_type<float>((uint)w[i] << 16);
        return;
    }
    if (type == 17) {   /* IQ2_XS */
        const uint ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8) * 74);
        const uint sc = blk[66 + ib32];
        const float db = (float)(*(device const half *)blk) * (0.5f + (float)(q < 2 ? (sc & 0xFu) : (sc >> 4))) * 0.25f;
        const uint gi = ((device const ushort *)(blk + 2))[4 * ib32 + q];
        constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2xs_grid + (gi & 511u));
        const uint signs = ds4_metal_ksigns_iq2xs[gi >> 9];
        for (uint i = 0; i < 8; i++) v[i] = db * (float)grid[i] * ((signs >> i) & 1u ? -1.0f : 1.0f);
        return;
    }
    if (type == 22) {   /* IQ2_S */
        const uint ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8) * 82);
        const uint qh = blk[66 + ib32], sc = blk[74 + ib32];
        const float db = (float)(*(device const half *)blk) * (0.5f + (float)(q < 2 ? (sc & 0xFu) : (sc >> 4))) * 0.25f;
        constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2s_grid +
            ((uint)blk[2 + 4 * ib32 + q] | ((qh << (8u - 2u * q)) & 0x300u)));
        const uint s = blk[34 + 4 * ib32 + q];
        for (uint i = 0; i < 8; i++) v[i] = db * (float)grid[i] * ((s >> i) & 1u ? -1.0f : 1.0f);
        return;
    }
    if (type == 18) {   /* IQ3_XXS */
        const uint ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8) * 98);
        device const ushort *ss = (device const ushort *)(blk + 66) + 2 * ib32;
        const uint aux = (uint)ss[0] | ((uint)ss[1] << 16);
        const float db = (float)(*(device const half *)blk) * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint signs = ds4_metal_ksigns_iq2xs[(aux >> (7u * q)) & 127u];
        device const uchar *qs = blk + 2 + 8 * ib32 + 2 * q;
        constant const uchar *g1 = (constant const uchar *)(ds4_metal_iq3xxs_grid + qs[0]);
        constant const uchar *g2 = (constant const uchar *)(ds4_metal_iq3xxs_grid + qs[1]);
        for (uint i = 0; i < 4; i++) {
            v[i] = db * (float)g1[i] * ((signs >> i) & 1u ? -1.0f : 1.0f);
            v[4 + i] = db * (float)g2[i] * ((signs >> (i + 4u)) & 1u ? -1.0f : 1.0f);
        }
        return;
    }
    if (type == 21) {   /* IQ3_S */
        const uint ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8) * 110);
        const uint qh = blk[66 + ib32], s = blk[74 + 4 * ib32 + q];
        const float db = (float)(*(device const half *)blk) *
                         (float)(1u + 2u * ((blk[106 + ib32 / 2] >> (4u * (ib32 & 1u))) & 0xFu));
        device const uchar *qs = blk + 2 + 8 * ib32 + 2 * q;
        constant const uchar *g1 = (constant const uchar *)(ds4_metal_iq3s_grid + ((uint)qs[0] | ((qh << (8u - 2u * q)) & 256u)));
        constant const uchar *g2 = (constant const uchar *)(ds4_metal_iq3s_grid + ((uint)qs[1] | ((qh << (7u - 2u * q)) & 256u)));
        for (uint i = 0; i < 4; i++) {
            v[i] = db * (float)g1[i] * ((s >> i) & 1u ? -1.0f : 1.0f);
            v[4 + i] = db * (float)g2[i] * ((s >> (i + 4u)) & 1u ? -1.0f : 1.0f);
        }
        return;
    }
    if (type == 20 || type == 23) {   /* IQ4_NL (18-byte blocks of 32), IQ4_XS (136-byte super-blocks) */
        device const uchar *qs;
        float dl;
        if (type == 20) {
            device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 18);
            dl = (float)(*(device const half *)blk);
            qs = blk + 2;
        } else {
            const uint ib32 = b % 8;
            device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8) * 136);
            const uint scales_h = (uint)*(device const ushort *)(blk + 2);
            const int ls = (int)(((blk[4 + ib32 / 2] >> (4u * (ib32 % 2u))) & 0xFu) | (((scales_h >> (2u * ib32)) & 3u) << 4));
            dl = (float)(*(device const half *)blk) * (float)(ls - 32);
            qs = blk + 8 + 16 * ib32;
        }
        qs += (q & 1u) * 8;
        const bool hi = q >= 2;
        for (uint i = 0; i < 8; i++) v[i] = dl * (float)ds4_metal_kvalues_iq4nl[hi ? (qs[i] >> 4) : (qs[i] & 0xFu)];
        return;
    }
    if (type == 42) {   /* Q2_0: 18-byte blocks of 64, 2-bit codes minus one, four per byte */
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 2) * 18);
        const float d = (float)(*(device const half *)blk);
        device const uchar *qs = blk + 2 + ((b % 2) * 32 + q * 8) / 4;
        for (uint i = 0; i < 8; i++) v[i] = d * (float)((int)((qs[i / 4] >> ((i % 4) * 2)) & 3u) - 1);
        return;
    }
    if (type == 11) {   /* Q3_K: 110-byte super-blocks (hmask 32, qs 64, 12 scale bytes, f16 d) */
        const uint g = b % 8, h = g / 4, j = g % 4, l = q * 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8) * 110);
        const float dl = (float)(*(device const half *)(blk + 108)) *
                         (float)qwen4_q3_k_scale(blk + 96, 8 * h + 2 * j + (l >= 16 ? 1 : 0));
        device const uchar *qs = blk + 32 + 32 * h + l, *hm = blk + l;
        for (uint i = 0; i < 8; i++)
            v[i] = dl * (float)((int)((qs[i] >> (2 * j)) & 3u) - (((hm[i] >> (4 * h + j)) & 1u) ? 0 : 4));
        return;
    }
    if (type == 6) {    /* Q5_0: 22-byte blocks of 32 (f16 d, 32 high bits, 16 nibble bytes) */
        device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 22);
        const float d = (float)(*(device const half *)blk);
        const uint qh = (uint)blk[2] | ((uint)blk[3] << 8) | ((uint)blk[4] << 16) | ((uint)blk[5] << 24);
        for (uint i = 0; i < 8; i++) {
            const uint k = q * 8 + i;
            const uint nib = k < 16 ? (uint)(blk[6 + k] & 0xFu) : (uint)(blk[6 + k - 16] >> 4);
            v[i] = d * (float)((int)(nib | (((qh >> k) & 1u) << 4)) - 16);
        }
        return;
    }
    if (type == 13) {   /* Q5_K */
        const uint g = b % 8, l = q * 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8) * 176);
        const float d = (float)(*(device const half *)blk), dmin = (float)(*(device const half *)(blk + 2));
        device const uchar *sc = blk + 4;
        uint s, mn;
        if (g < 4) { s = sc[g] & 63u; mn = sc[g + 4] & 63u; }
        else { s = (sc[g + 4] & 0xFu) | ((sc[g - 4] >> 6) << 4); mn = (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4); }
        const float ds = d * (float)s, dm = dmin * (float)mn;
        /* 176-byte blocks in 32-aligned tensors: qh and ql are 8-byte aligned */
        const uint2 hq = *(device const uint2 *)(blk + 16 + l), lq = *(device const uint2 *)(blk + 48 + 32 * (g / 2) + l);
        for (uint i = 0; i < 8; i++) {
            const uint hb = (hq[i >> 2] >> (8u * (i & 3u))) & 0xFFu, lb = (lq[i >> 2] >> (8u * (i & 3u))) & 0xFFu;
            const uint lo = (g & 1u) ? (lb >> 4) : (lb & 0xFu);
            v[i] = ds * (float)(lo + (((hb >> g) & 1u) << 4)) - dm;
        }
        return;
    }
    if (type == 16) {   /* IQ2_XXS: 66-byte super-blocks, four 32-value groups */
        const uint ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8) * 66);
        device const uchar *q8 = blk + 2 + 8 * ib32;
        const uint aux1 = (uint) q8[4] | ((uint) q8[5] << 8) |
                          ((uint) q8[6] << 16) | ((uint) q8[7] << 24);
        const float db = (float)(*(device const half *)blk) *
                         (0.5f + (float)(aux1 >> 28)) * 0.25f;
        constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2xxs_grid + q8[q]);
        const uint signs = ds4_metal_ksigns_iq2xs[(aux1 >> (7u * q)) & 127u];
        for (uint i = 0; i < 8; i++) {
            v[i] = db * (float) grid[i] * ((signs >> i) & 1u ? -1.0f : 1.0f);
        }
        return;
    }
    if (type == 12) {   /* Q4_K: 144-byte super-blocks, 6-bit scale/min pairs */
        const uint g = b % 8, l = q * 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8) * 144);
        const float d = (float)(*(device const half *)blk), dmin = (float)(*(device const half *)(blk + 2));
        device const uchar *sc = blk + 4;
        uint s, mn;
        if (g < 4) { s = sc[g] & 63u; mn = sc[g + 4] & 63u; }
        else { s = (sc[g + 4] & 0xFu) | ((sc[g - 4] & 0xC0u) >> 2); mn = (sc[g + 4] >> 4) | ((sc[g] & 0xC0u) >> 2); }
        const float ds = d * (float)s, dm = dmin * (float)mn;
        device const uchar *qs = blk + 16 + (g >> 1) * 32 + l;
        const uint shift = (g & 1u) * 4u;
        for (uint i = 0; i < 8; i++) v[i] = ds * (float)((qs[i] >> shift) & 0xFu) - dm;
        return;
    }
    if (type == 19) {   /* IQ1_S: 50-byte super-blocks, grid + signed delta */
        const uint ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8) * 50);
        const uint qh = (uint) blk[34 + 2 * ib32] |
                        ((uint) blk[35 + 2 * ib32] << 8);
        const float dl = (float)(*(device const half *)blk) *
                         (float)(2u * ((qh >> 12) & 7u) + 1u);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        const uint idx = (uint) blk[2 + 4 * ib32 + q] |
                         (((qh >> (3u * q)) & 7u) << 8);
        const ulong g = ds4_metal_iq1s_grid[idx];
        for (uint i = 0; i < 8; i++) {
            const int gv = (int)(signed char)((g >> (8u * i)) & 0xFFu);
            v[i] = dl * (float) gv + dl * delta;
        }
        return;
    }
    if (type == 14) {   /* Q6_K */
        const uint g = b % 8, h = g / 4, k = g % 4, l = q * 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8) * 210);
        device const uchar *ql = blk + 64 * h + ((k & 1u) ? 32 : 0) + l, *qh = blk + 128 + 32 * h + l;
        const float ds = (float)(*(device const half *)(blk + 208)) *
                         (float)((device const char *)(blk + 192 + 8 * h))[2 * k + (l >= 16 ? 1 : 0)];
        for (uint i = 0; i < 8; i++) {
            const uint lo = (k < 2) ? (uint)(ql[i] & 0xFu) : (uint)(ql[i] >> 4);
            v[i] = ds * (float)((int)(lo | (((qh[i] >> (2u * k)) & 3u) << 4)) - 32);
        }
        return;
    }
}

/* dequantize 8 consecutive values (quarter q of 32-wide block b of a row) */
template <typename D>
static inline void qwen4_mm_stage8(device const char *row, uint b, uint q, uint type, threadgroup D *dst,
                                  uint in_dim, bool trimmed) {
    if (type == 2) {
        /* q4_0: 18-byte blocks of 32 (f16 scale, 16 nibble bytes; low nibbles first) */
        device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 18);
        const float d = (float)(*(device const half *)blk);
        device const uchar *qs = blk + 2 + (q & 1u) * 8;
        const bool hi = q >= 2;
        for (uint i = 0; i < 8; i++) {
            const uint nib = hi ? (qs[i] >> 4) : (qs[i] & 0xFu);
            dst[i] = (D)(d * ((float)nib - 8.0f));
        }
        return;
    }
    if (type == 12) {
        const uint sb = b / 8, group = b % 8, l = q * 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 144);
        const float d = (float)(*(device const half *)blk);
        const float dmin = (float)(*(device const half *)(blk + 2));
        device const uchar *sc = blk + 4;
        uint s, mn;
        if (group < 4) { s = sc[group] & 63u; mn = sc[group + 4] & 63u; }
        else { s = (sc[group + 4] & 0xFu) | ((sc[group - 4] & 0xC0u) >> 2); mn = (sc[group + 4] >> 4) | ((sc[group] & 0xC0u) >> 2); }
        const float ds = d * (float)s, dm = dmin * (float)mn;
        device const uchar *qs = blk + 16 + (group >> 1) * 32 + l;
        const uint shift = (group & 1u) * 4u;
        for (uint i = 0; i < 8; i++) dst[i] = (D)(ds * (float)((qs[i] >> shift) & 0xFu) - dm);
        return;
    }
    if (type == 6 || type == 11 || type == 13 || type == 14 || type == 17 || type == 18 || type == 19 || (type >= 20 && type <= 23) || type == 42) {
        float v[8];
        qwen4_gsq_deq8(row, b, q, type, v);
        for (uint i = 0; i < 8; i++) dst[i] = (D)v[i];
        return;
    }
    if (type == 10) {
        const uint sb = b / 8, group = (b % 8) * 2 + q / 2, l = (q % 2) * 8;
        const bool last = trimmed && (in_dim % 256u) != 0u && sb == in_dim / 256u;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 84);
        const uint d_off = last ? qwen4_q2k_d_off(in_dim) : 80u;
        const float d = (float)(*(device const half *)(blk + d_off));
        const float dmin = (float)(*(device const half *)(blk + d_off + 2u));
        const uint sc = blk[group];
        const float ds = d * (float)(sc & 0xFu), dm = dmin * (float)(sc >> 4);
        device const uchar *qs = blk + 16 + 32u * (group / 8u) + 16u * (group & 1u) + l;
        const uint shift = ((group / 2u) & 3u) * 2u;
        for (uint i = 0; i < 8; i++) dst[i] = (D)(ds * (float)((qs[i] >> shift) & 3u) - dm);
        return;
    }
    if (type == 16) {
        const uint sb = b / 8, ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 66);
        const float d = (float)(*(device const half *)blk);
        device const ushort *q2 = (device const ushort *)(blk + 2) + 4 * ib32;
        const uint aux_g = (uint)q2[0] | ((uint)q2[1] << 16);
        const uint aux_s = (uint)q2[2] | ((uint)q2[3] << 16);
        const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
        constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2xxs_grid + ((aux_g >> (8 * q)) & 0xFFu));
        const uint signs = ds4_metal_ksigns_iq2xs[(aux_s >> (7 * q)) & 127u];
        for (uint i = 0; i < 8; i++) dst[i] = (D)(dl * (float)grid[i] * ((signs >> i) & 1u ? -1.0f : 1.0f));
        return;
    }
    if (type == 8) {
        device const char *blk = row + (uint64_t)b * 34;
        const float d = (float)(*(device const half *)blk);
        const packed_char4 q0 = *(device const packed_char4 *)(blk + 2 + q * 8);   /* 2-byte aligned */
        const packed_char4 q1 = *(device const packed_char4 *)(blk + 6 + q * 8);
        dst[0] = (D)(d * (float)q0.x); dst[1] = (D)(d * (float)q0.y); dst[2] = (D)(d * (float)q0.z); dst[3] = (D)(d * (float)q0.w);
        dst[4] = (D)(d * (float)q1.x); dst[5] = (D)(d * (float)q1.y); dst[6] = (D)(d * (float)q1.z); dst[7] = (D)(d * (float)q1.w);
    } else {
        device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 17);
        const float d = ds4_metal_e8m0_to_f32(blk[0]);
        const uint base = (q & 1u) * 8;
        const bool hi = q >= 2;
        for (uint i = 0; i < 8; i++) {
            const uint byte = blk[1 + base + i];
            dst[i] = (D)(d * ds4_metal_mxfp4_values[hi ? (byte >> 4) : (byte & 0xfu)]);
        }
    }
}

/* dequantize 16 consecutive values (quarters q0 and q0 + 1 of block b, q0
 * even): the K-quant scales are unpacked once and the nibbles read as one
 * 16-byte word; other types take two 8-value steps */
template <typename D>
static inline void qwen4_mm_stage16(device const char *row, uint b, uint q0, uint type, threadgroup D *dst,
                                   uint in_dim, bool trimmed) {
    if (type == 12) {
        const uint sb = b / 8, group = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 144);
        const float d = (float)(*(device const half *)blk);
        const float dmin = (float)(*(device const half *)(blk + 2));
        device const uchar *sc = blk + 4;
        uint s, mn;
        if (group < 4) { s = sc[group] & 63u; mn = sc[group + 4] & 63u; }
        else { s = (sc[group + 4] & 0xFu) | ((sc[group - 4] & 0xC0u) >> 2); mn = (sc[group + 4] >> 4) | ((sc[group] & 0xC0u) >> 2); }
        const float ds = d * (float)s, dm = dmin * (float)mn;
        const uint4 v = *(device const uint4 *)(blk + 16 + (group >> 1) * 32 + q0 * 8);
        const uint shift = (group & 1u) * 4u;
        for (uint i = 0; i < 16; i++) dst[i] = (D)(ds * (float)((v[i >> 2] >> (8u * (i & 3u) + shift)) & 0xFu) - dm);
        return;
    }
    if (type == 10) {
        const uint sb = b / 8, group = (b % 8) * 2 + q0 / 2;
        const bool last = trimmed && (in_dim % 256u) != 0u && sb == in_dim / 256u;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 84);
        const uint d_off = last ? qwen4_q2k_d_off(in_dim) : 80u;
        const float d = (float)(*(device const half *)(blk + d_off));
        const float dmin = (float)(*(device const half *)(blk + d_off + 2u));
        const uint sc = blk[group];
        const float ds = d * (float)(sc & 0xFu), dm = dmin * (float)(sc >> 4);
        device const uint *qs = (device const uint *)(blk + 16 + 32u * (group / 8u) + 16u * (group & 1u));
        const uint shift = ((group / 2u) & 3u) * 2u;
        for (uint i = 0; i < 16; i++) dst[i] = (D)(ds * (float)((qs[i >> 2] >> (8u * (i & 3u) + shift)) & 3u) - dm);
        return;
    }
    /* IQ super-blocks: the two 8-value quarters of a stage16 share the
     * super-block header (d, aux words, scale nibble), so load it once
     * instead of once per qwen4_gsq_deq8/stage8 call.  Element math is
     * unchanged, keeping outputs bit-identical. */
    if (type == 16) {
        const uint sb = b / 8, ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 66);
        const float d = (float)(*(device const half *)blk);
        device const ushort *q2 = (device const ushort *)(blk + 2) + 4 * ib32;
        const uint aux_g = (uint)q2[0] | ((uint)q2[1] << 16);
        const uint aux_s = (uint)q2[2] | ((uint)q2[3] << 16);
        const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
        for (uint h = 0; h < 2; h++) {
            const uint q = q0 + h;
            constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2xxs_grid + ((aux_g >> (8 * q)) & 0xFFu));
            const uint signs = ds4_metal_ksigns_iq2xs[(aux_s >> (7 * q)) & 127u];
            for (uint i = 0; i < 8; i++) dst[h * 8 + i] = (D)(dl * (float)grid[i] * ((signs >> i) & 1u ? -1.0f : 1.0f));
        }
        return;
    }
    if (type == 22) {
        const uint sb = b / 8, ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 82);
        const float d = (float)(*(device const half *)blk);
        const uint qh = blk[66 + ib32], sc = blk[74 + ib32];
        const float db = d * (0.5f + (float)(q0 < 2 ? (sc & 0xFu) : (sc >> 4))) * 0.25f;
        for (uint h = 0; h < 2; h++) {
            const uint q = q0 + h;
            constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2s_grid +
                ((uint)blk[2 + 4 * ib32 + q] | ((qh << (8u - 2u * q)) & 0x300u)));
            const uint s = blk[34 + 4 * ib32 + q];
            for (uint i = 0; i < 8; i++) dst[h * 8 + i] = (D)(db * (float)grid[i] * ((s >> i) & 1u ? -1.0f : 1.0f));
        }
        return;
    }
    qwen4_mm_stage8(row, b, q0, type, dst, in_dim, trimmed);
    qwen4_mm_stage8(row, b, q0 + 1, type, dst + 8, in_dim, trimmed);
}

/* Raw words of one 32-block (K step) of an expert row, for the tensor tiles'
 * register prefetch: Q4_K keeps the 16-byte header (d, dmin, scales) and the
 * 16 nibble bytes of the quarter pair; Q2_K keeps d|dmin, the group's scale
 * nibble and the 16 bit-plane bytes of its group pair; IQ2XXS keeps d, the
 * 32-bit grid indices and the sign/scale word of the block; MXFP4 keeps the
 * 17 block bytes. */
struct qwen4_raw16 { uint4 h; uint4 q; uint4 p; uchar m[17]; };
/* The other types (GSQ-RCO) stage straight from their rows. */
static inline bool qwen4_has_raw16(uint type) {
    return type == 10u || type == 12u || type == 13u || type == 14u || type == 16u || type == 22u || type == 39u;
}
static inline qwen4_raw16 qwen4_load_raw16(device const char *row, uint b, uint q0, uint type,
                                           uint in_dim, bool trimmed) {
    qwen4_raw16 r;
    if (type == 12) {
        const uint sb = b / 8, group = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 144);
        r.h = *(device const uint4 *)blk;
        r.q = *(device const uint4 *)(blk + 16 + (group >> 1) * 32 + q0 * 8);
    } else if (type == 13) {                       /* p: the codes' fifth bits */
        const uint group = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8) * 176);
        r.h = *(device const uint4 *)blk;
        r.p = *(device const uint4 *)(blk + 16 + q0 * 8);
        r.q = *(device const uint4 *)(blk + 48 + (group >> 1) * 32 + q0 * 8);
    } else if (type == 14) {                       /* p: two high bits a code; the blocks are 2-byte aligned */
        const uint group = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8) * 210);
        device const packed_ushort4 *lo = (device const packed_ushort4 *)(blk + 64 * (group >> 2) + 32 * (group & 1u) + q0 * 8);
        device const packed_ushort4 *hi = (device const packed_ushort4 *)(blk + 128 + 32 * (group >> 2) + q0 * 8);
        r.q = uint4(as_type<uint2>(ushort4(lo[0])), as_type<uint2>(ushort4(lo[1])));
        r.p = uint4(as_type<uint2>(ushort4(hi[0])), as_type<uint2>(ushort4(hi[1])));
        r.h.x = *(device const ushort *)(blk + 208);
        r.h.y = blk[192 + 2 * group + (q0 >> 1)];
    } else if (type == 10) {
        const uint sb = b / 8, g = (b % 8) * 2 + q0 / 2;
        const bool last = trimmed && (in_dim % 256u) != 0u && sb == in_dim / 256u;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 84);
        r.h.x = *(device const uint *)(blk + (last ? qwen4_q2k_d_off(in_dim) : 80u));   /* d | dmin << 16 */
        r.h.y = blk[g];                            /* scale | min nibbles */
        device const uint *qs = (device const uint *)(blk + 16 + 32u * (g / 8u) + 16u * (g & 1u));
        r.q.x = qs[0]; r.q.y = qs[1]; r.q.z = qs[2]; r.q.w = qs[3];
    } else if (type == 16) {
        const uint sb = b / 8, ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 66);
        const ushort4 q4 = ushort4(*(device const packed_ushort4 *)(blk + 2u + 8u * ib32));
        const uint ag = (uint)q4.x | ((uint)q4.y << 16);
        const uint auxs = (uint)q4.z | ((uint)q4.w << 16);
        r.h.x = ((uint)*(device const ushort *)blk) | (ag << 16);
        r.h.y = (ag >> 16) | (auxs << 16);
        r.h.z = auxs >> 16;
    } else if (type == 22) {
        /* IQ2_S: 82-byte super-block of 256 values; the K step's 32 values
         * are quarter group ib32 = b % 8, and q0/q0+1 pick two of its four
         * 8-value grid lookups. */
        const uint sb = b / 8, ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 82);
        r.h.x = *(device const uint *)blk;                    /* d in the low half */
        r.h.y = blk[66 + ib32];                               /* high grid-index bits */
        r.h.z = blk[74 + ib32];                               /* scale nibble byte */
        r.h.w = (uint)blk[2 + 4 * ib32 + q0] | ((uint)blk[2 + 4 * ib32 + q0 + 1] << 8);
        r.q.x = (uint)blk[34 + 4 * ib32 + q0] | ((uint)blk[34 + 4 * ib32 + q0 + 1] << 8);
    } else {
        device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 17);
#pragma clang loop unroll(full)
        for (uint i = 0; i < 17; i++) r.m[i] = blk[i];
    }
    return r;
}
static inline void qwen4_dequant_raw16(qwen4_raw16 r, uint b, uint q0, uint type, threadgroup half *dst) {
    if (type == 13) {
        const uint group = b % 8, e = 8u * (group & 3u);
        const float2 dd = float2(as_type<half2>(r.h.x));
        const uint a = r.h.y >> e, c = r.h.z >> e, n = r.h.w >> e;
        const float ds = dd.x * (float)(group < 4 ? a & 63u : (n & 0xFu) | ((a >> 2) & 0x30u));
        const float dm = dd.y * (float)(group < 4 ? c & 63u : ((n >> 4) & 0xFu) | ((c >> 2) & 0x30u));
        const uint4 v = ((r.q >> (4u * (group & 1u))) & 0x0F0F0F0Fu) | (((r.p >> group) & 0x01010101u) << 4);
#pragma clang loop unroll(full)
        for (uint i = 0; i < 4; i++) *(threadgroup half4 *)(dst + 4u * i) = half4(ds * float4(as_type<uchar4>(v[i])) - dm);
        return;
    }
    if (type == 14) {
        const uint k = b % 4;
        const float ds = (float)as_type<half>((ushort)r.h.x) * (float)as_type<char>((uchar)r.h.y);
        const uint4 v = ((r.q >> (4u * (k >> 1))) & 0x0F0F0F0Fu) | (((r.p >> (2u * k)) & 0x03030303u) << 4);
#pragma clang loop unroll(full)
        for (uint i = 0; i < 4; i++) *(threadgroup half4 *)(dst + 4u * i) = half4(ds * float4(int4(as_type<uchar4>(v[i])) - 32));
        return;
    }
    if (type == 12) {
        const uint group = b % 8;
        const float d = (float)as_type<half>((ushort)(r.h.x & 0xFFFFu));
        const float dmin = (float)as_type<half>((ushort)(r.h.x >> 16));
        const uint scw[3] = { r.h.y, r.h.z, r.h.w };
#define QWEN4_SCB(i) ((scw[(i) >> 2] >> (8u * ((i) & 3u))) & 0xFFu)
        uint sN, mn;
        if (group < 4) { sN = QWEN4_SCB(group) & 63u; mn = QWEN4_SCB(group + 4) & 63u; }
        else { sN = (QWEN4_SCB(group + 4) & 0xFu) | ((QWEN4_SCB(group - 4) & 0xC0u) >> 2); mn = (QWEN4_SCB(group + 4) >> 4) | ((QWEN4_SCB(group) & 0xC0u) >> 2); }
#undef QWEN4_SCB
        const float ds = d * (float)sN, dm = dmin * (float)mn;
        const uint shift = (group & 1u) * 4u;
        for (uint i = 0; i < 16; i++) dst[i] = (half)(ds * (float)((r.q[i >> 2] >> (8u * (i & 3u) + shift)) & 0xFu) - dm);
        return;
    }
    if (type == 10) {
        const uint g = (b % 8) * 2 + q0 / 2;
        const float d = (float)as_type<half>((ushort)(r.h.x & 0xFFFFu));
        const float dmin = (float)as_type<half>((ushort)(r.h.x >> 16));
        const float ds = d * (float)(r.h.y & 0xFu), dm = dmin * (float)(r.h.y >> 4);
        const uint shift = ((g / 2u) & 3u) * 2u;
        for (uint i = 0; i < 16; i++) {
            const uint byte = (r.q[i >> 2] >> (8u * (i & 3u))) & 0xFFu;
            dst[i] = (half)(ds * (float)((byte >> shift) & 3u) - dm);
        }
        return;
    }
    if (type == 16) {
        const uint ag = (r.h.x >> 16) | (r.h.y << 16);
        const uint auxs = (r.h.y >> 16) | (r.h.z << 16);
        const float d = (float)as_type<half>((ushort)(r.h.x & 0xFFFFu));
        const float dl = d * (0.5f + (float)(auxs >> 28)) * 0.25f;
        for (uint h = 0; h < 2; h++) {
            const uint qq = q0 + h;
            const uint2 g2 = as_type<uint2>(ds4_metal_iq2xxs_grid[(ag >> (8u * qq)) & 0xFFu]);
            const uint signs = ds4_metal_ksigns_iq2xs[(auxs >> (7u * qq)) & 127u];
            const half4 h0 = half4(
                (half)(dl * (float)( g2.x        & 0xFFu) * ((signs &  1u) ? -1.0f : 1.0f)),
                (half)(dl * (float)((g2.x >>  8) & 0xFFu) * ((signs &  2u) ? -1.0f : 1.0f)),
                (half)(dl * (float)((g2.x >> 16) & 0xFFu) * ((signs &  4u) ? -1.0f : 1.0f)),
                (half)(dl * (float)((g2.x >> 24) & 0xFFu) * ((signs &  8u) ? -1.0f : 1.0f)));
            const half4 h1 = half4(
                (half)(dl * (float)( g2.y        & 0xFFu) * ((signs & 16u) ? -1.0f : 1.0f)),
                (half)(dl * (float)((g2.y >>  8) & 0xFFu) * ((signs & 32u) ? -1.0f : 1.0f)),
                (half)(dl * (float)((g2.y >> 16) & 0xFFu) * ((signs & 64u) ? -1.0f : 1.0f)),
                (half)(dl * (float)((g2.y >> 24) & 0xFFu) * ((signs &128u) ? -1.0f : 1.0f)));
            *(threadgroup half4 *)(dst + h * 8u) = h0;
            *(threadgroup half4 *)(dst + h * 8u + 4u) = h1;
        }
        return;
    }
    if (type == 22) {
        const float d = (float)as_type<half>((ushort)(r.h.x & 0xFFFFu));
        const float db = d * (0.5f + (float)(q0 < 2 ? (r.h.z & 0xFu) : (r.h.z >> 4))) * 0.25f;
        const uint qh = r.h.y;
        for (uint h = 0; h < 2; h++) {
            const uint q = q0 + h;
            constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2s_grid +
                (((r.h.w >> (8u * h)) & 0xFFu) | ((qh << (8u - 2u * q)) & 0x300u)));
            const uint s = (r.q.x >> (8u * h)) & 0xFFu;
            for (uint i = 0; i < 8; i++) dst[h * 8 + i] = (half)(db * (float)grid[i] * ((s >> i) & 1u ? -1.0f : 1.0f));
        }
        return;
    }
    const float d = ds4_metal_e8m0_to_f32(r.m[0]);
    const bool hi = q0 >= 2;
    for (uint i = 0; i < 16; i++) {
        const uint byte = r.m[1 + i];
        dst[i] = (half)(d * ds4_metal_mxfp4_values[hi ? (byte >> 4) : (byte & 0xfu)]);
    }
}

#define QWEN4_MM_KS 64   /* K per staging step (two 32-blocks) */

/* mid[t][slot][r] = silu(gate . x) * (up . x) for every (token, slot) routed
 * to expert e, as 32-row x (8*NT)-token tiles: A (weights, half) and B
 * (activations, half) are staged in threadgroup memory per 64-wide K step
 * and multiplied with simdgroup matrices into float accumulators, so each
 * expert row is read once per token tile. */
template <uint NT>
kernel void kernel_qwen4_moe_mm_mid(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const float   *x,          /* [T][in_dim] */
        device float         *mid,        /* [T][n_out][out_rows] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint TT = QWEN4_MM_TOKS * NT;
    const uint2 block = qwen4_moe_mm_block(args, tgpig);
    const uint rb = block.x, e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    uint work_count = count, work_start = 0;
    if (qwen4_moe_tail_base) {
        const uint remainder = count % qwen4_moe_tail_base;
        const uint tail_tt = remainder <= 8u ? 8u : remainder <= 16u ? 16u : remainder <= 32u ? 32u : 64u;
        if (TT < qwen4_moe_tail_base) {
            if (!remainder || tail_tt != TT) return;
            work_start = count - remainder;
            work_count = remainder;
        } else if (remainder && tail_tt < TT) {
            work_count = count - remainder;
        }
    }
    threadgroup half Ag[QWEN4_MM_ROWS * QWEN4_MM_KS];
    threadgroup half Au[QWEN4_MM_ROWS * QWEN4_MM_KS];
    threadgroup half Bs[QWEN4_MM_KS * TT];
    threadgroup float Cs[4][2][64];
    device const char *gbase = gate_base + (uint64_t)e * args.expert_bytes;
    device const char *ubase = up_base + (uint64_t)e * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * QWEN4_MM_ROWS;
    const uint nk = args.in_dim / QWEN4_MM_KS;
    const bool down_trimmed = qwen4_q2k_trimmed(args.in_dim, args.row_bytes);
    for (uint tile = block.y; tile * TT < work_count; tile += args.tiles_per_launch) {
        const uint t0 = work_start + tile * TT;
        const uint n_tile = min((uint)TT, work_count - tile * TT);
        simdgroup_float8x8 Cg[NT], Cu[NT];
        for (uint nt = 0; nt < NT; nt++) {
            Cg[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Cu[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        const uint my_tok = tid % TT;
        const int my_pair = my_tok < n_tile ? list[t0 + my_tok] : -1;
        const uint my_t = my_pair >= 0 ? (uint)my_pair / args.n_slots : 0;
        for (uint kb = 0; kb < nk; kb++) {
            /* A: 32 rows x 64 k; thread = (row, 16-wide slice) */
            {
                const uint r = tid / 4, q = tid % 4;   /* q: 16-value half of one of the two 32-blocks */
                threadgroup half *dg = Ag + r * QWEN4_MM_KS + q * 16;
                threadgroup half *du = Au + r * QWEN4_MM_KS + q * 16;
                if (row0 + r < args.out_rows) {
                    device const char *grow = gbase + (uint64_t)(row0 + r) * args.row_bytes;
                    device const char *urow = ubase + (uint64_t)(row0 + r) * args.row_bytes;
                    const uint b = kb * 2 + (q >> 1), quarter0 = (q & 1) * 2;
                    const uint type = qwen4_moe_weight_type ? qwen4_moe_weight_type : args.weight_type;
                    qwen4_mm_stage16(grow, b, quarter0, type, dg, args.in_dim, down_trimmed);
                    qwen4_mm_stage16(urow, b, quarter0, type, du, args.in_dim, down_trimmed);
                } else {
                    for (uint i = 0; i < 16; i++) { dg[i] = 0.0h; du[i] = 0.0h; }
                }
            }
            /* B: 64 k x TT tokens; distribute all K values over 128 threads. */
            {
                const uint tok = tid % TT, kq = tid / TT;
                constexpr uint K_PER_THREAD = QWEN4_MM_KS * TT / 128;
                device const float *xr = x + (uint64_t)my_t * args.in_dim + kb * QWEN4_MM_KS + kq * K_PER_THREAD;
                for (uint j = 0; j < K_PER_THREAD; j += 4) {
                    const float4 v = my_pair >= 0 ? *(device const float4 *)(xr + j) : float4(0.0f);
                    Bs[(kq * K_PER_THREAD + j + 0) * TT + tok] = (half)v.x;
                    Bs[(kq * K_PER_THREAD + j + 1) * TT + tok] = (half)v.y;
                    Bs[(kq * K_PER_THREAD + j + 2) * TT + tok] = (half)v.z;
                    Bs[(kq * K_PER_THREAD + j + 3) * TT + tok] = (half)v.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0; sub < QWEN4_MM_KS / 8; sub++) {
                simdgroup_half8x8 ag, au, b;
                simdgroup_load(ag, Ag + (sgitg * 8) * QWEN4_MM_KS + sub * 8, QWEN4_MM_KS, 0, false);
                simdgroup_load(au, Au + (sgitg * 8) * QWEN4_MM_KS + sub * 8, QWEN4_MM_KS, 0, false);
                for (uint nt = 0; nt < NT; nt++) {
                    simdgroup_load(b, Bs + sub * 8 * TT + nt * 8, TT, 0, false);
                    simdgroup_multiply_accumulate(Cg[nt], ag, b, Cg[nt]);
                    simdgroup_multiply_accumulate(Cu[nt], au, b, Cu[nt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint nt = 0; nt < NT; nt++) {
            simdgroup_store(Cg[nt], Cs[sgitg][0], 8, 0, false);
            simdgroup_store(Cu[nt], Cs[sgitg][1], 8, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 4 * 64; idx += 128) {
                const uint sg = idx / 64, el = idx % 64, r = el / 8, tok = nt * 8 + el % 8;
                const uint row = row0 + sg * 8 + r;
                if (tok >= n_tile || row >= args.out_rows) continue;
                const int pair = list[t0 + tok];
                const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                const float g = Cs[sg][0][el], u = Cs[sg][1][el];
                mid[((uint64_t)t * args.n_out + slot) * args.out_rows + row] = qwen4_silu(g) * u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("kernel_qwen4_moe_mm_mid_nt1")]]
kernel void kernel_qwen4_moe_mm_mid<1>(constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template [[host_name("kernel_qwen4_moe_mm_mid_nt2")]]
kernel void kernel_qwen4_moe_mm_mid<2>(constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template [[host_name("kernel_qwen4_moe_mm_mid")]]
kernel void kernel_qwen4_moe_mm_mid<4>(constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

/* 64-token tiles: each decoded weight tile serves twice the tokens (8 KB of
 * activations staged per K step); remainders take the 8/16/32-token kernels. */
template [[host_name("kernel_qwen4_moe_mm_mid_nt8")]]
kernel void kernel_qwen4_moe_mm_mid<8>(constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

/* part[t][slot][r] = down . mid[t][slot], same tiling with mid as B */
template <uint NT>
kernel void kernel_qwen4_moe_mm_down(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const char    *down_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const float   *midv,       /* [T][n_out][in_dim] */
        device float         *part,       /* [T][n_out][out_rows] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint TT = QWEN4_MM_TOKS * NT;
    const uint2 block = qwen4_moe_mm_block(args, tgpig);
    const uint rb = block.x, e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    uint work_count = count, work_start = 0;
    if (qwen4_moe_tail_base) {
        const uint remainder = count % qwen4_moe_tail_base;
        const uint tail_tt = remainder <= 8u ? 8u : remainder <= 16u ? 16u : remainder <= 32u ? 32u : 64u;
        if (TT < qwen4_moe_tail_base) {
            if (!remainder || tail_tt != TT) return;
            work_start = count - remainder;
            work_count = remainder;
        } else if (remainder && tail_tt < TT) {
            work_count = count - remainder;
        }
    }
    threadgroup half As[QWEN4_MM_ROWS * QWEN4_MM_KS];
    threadgroup half Bs[QWEN4_MM_KS * TT];
    threadgroup float Cs[4][64];
    device const char *dbase = down_base + (uint64_t)e * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * QWEN4_MM_ROWS;
    const uint nk = args.in_dim / QWEN4_MM_KS;
    const bool down_trimmed = qwen4_q2k_trimmed(args.in_dim, args.row_bytes);
    for (uint tile = block.y; tile * TT < work_count; tile += args.tiles_per_launch) {
        const uint t0 = work_start + tile * TT;
        const uint n_tile = min((uint)TT, work_count - tile * TT);
        simdgroup_float8x8 C[NT];
        for (uint nt = 0; nt < NT; nt++) C[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint my_tok = tid % TT;
        const int my_pair = my_tok < n_tile ? list[t0 + my_tok] : -1;
        const uint64_t my_row = my_pair >= 0 ?
            ((uint64_t)((uint)my_pair / args.n_slots) * args.n_out + (uint)my_pair % args.n_slots) : 0;
        for (uint kb = 0; kb < nk; kb++) {
            {
                const uint r = tid / 4, q = tid % 4;
                threadgroup half *dd = As + r * QWEN4_MM_KS + q * 16;
                if (row0 + r < args.out_rows) {
                    device const char *drow = dbase + (uint64_t)(row0 + r) * args.row_bytes;
                    const uint b = kb * 2 + (q >> 1), quarter0 = (q & 1) * 2;
                    const uint type = qwen4_moe_weight_type ? qwen4_moe_weight_type : args.weight_type;
                    qwen4_mm_stage16(drow, b, quarter0, type, dd, args.in_dim, down_trimmed);
                } else {
                    for (uint i = 0; i < 16; i++) dd[i] = 0.0h;
                }
            }
            {
                const uint tok = tid % TT, kq = tid / TT;
                constexpr uint K_PER_THREAD = QWEN4_MM_KS * TT / 128;
                device const float *mr = midv + my_row * args.in_dim + kb * QWEN4_MM_KS + kq * K_PER_THREAD;
                for (uint j = 0; j < K_PER_THREAD; j += 4) {
                    const float4 v = my_pair >= 0 ? *(device const float4 *)(mr + j) : float4(0.0f);
                    Bs[(kq * K_PER_THREAD + j + 0) * TT + tok] = (half)v.x;
                    Bs[(kq * K_PER_THREAD + j + 1) * TT + tok] = (half)v.y;
                    Bs[(kq * K_PER_THREAD + j + 2) * TT + tok] = (half)v.z;
                    Bs[(kq * K_PER_THREAD + j + 3) * TT + tok] = (half)v.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0; sub < QWEN4_MM_KS / 8; sub++) {
                simdgroup_half8x8 a, b;
                simdgroup_load(a, As + (sgitg * 8) * QWEN4_MM_KS + sub * 8, QWEN4_MM_KS, 0, false);
                for (uint nt = 0; nt < NT; nt++) {
                    simdgroup_load(b, Bs + sub * 8 * TT + nt * 8, TT, 0, false);
                    simdgroup_multiply_accumulate(C[nt], a, b, C[nt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint nt = 0; nt < NT; nt++) {
            simdgroup_store(C[nt], Cs[sgitg], 8, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 4 * 64; idx += 128) {
                const uint sg = idx / 64, el = idx % 64, r = el / 8, tok = nt * 8 + el % 8;
                const uint row = row0 + sg * 8 + r;
                if (tok >= n_tile || row >= args.out_rows) continue;
                const int pair = list[t0 + tok];
                const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                part[((uint64_t)t * args.n_out + slot) * args.out_rows + row] = Cs[sg][el];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template [[host_name("kernel_qwen4_moe_mm_down_nt1")]]
kernel void kernel_qwen4_moe_mm_down<1>(constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template [[host_name("kernel_qwen4_moe_mm_down_nt2")]]
kernel void kernel_qwen4_moe_mm_down<2>(constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template [[host_name("kernel_qwen4_moe_mm_down")]]
kernel void kernel_qwen4_moe_mm_down<4>(constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

template [[host_name("kernel_qwen4_moe_mm_down_nt8")]]
kernel void kernel_qwen4_moe_mm_down<8>(constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, uint3, ushort, ushort);

/* rows of floats -> halves (round to nearest even), four values per thread;
 * the tensor-op tiles read their activation operand from this copy. */
struct ds4_metal_args_qwen4_rows_f16 { uint32_t n4; };
kernel void kernel_qwen4_rows_f32_to_f16(
        constant ds4_metal_args_qwen4_rows_f16 & args,
        device const float4 *src,
        device half4         *dst,
        uint gid [[thread_position_in_grid]]) {
    const uint i0 = gid * 4;
    if (i0 + 4 <= args.n4) {
        const float4 a = src[i0], b = src[i0 + 1], c = src[i0 + 2], d = src[i0 + 3];
        dst[i0] = half4(a); dst[i0 + 1] = half4(b); dst[i0 + 2] = half4(c); dst[i0 + 3] = half4(d);
    } else {
        for (uint i = i0; i < args.n4; i++) dst[i] = half4(src[i]);
    }
}

#ifdef DS4_METAL_HAS_TENSOR
/* Routed expert tiles on the Metal 4 tensor ops (M5 neural accelerators):
 * 64 expert rows x NR1 tokens per threadgroup, K in 32-wide steps.  The
 * staged operands are the same halves the simdgroup kernels stage (the
 * Qwen dequantizers, activations rounded to half); only the cooperative
 * matmul's accumulation order differs, so outputs are close to, not
 * identical with, kernel_qwen4_moe_mm_mid/down (test_moe_mm_tiles_exact
 * bounds the difference).  With tail_base 64 (function constant 905) the
 * 64-token kernel keeps the full tiles and the 32-token kernel takes a
 * remainder of at most 32 tokens.  The activation operand comes pre-rounded to half
 * (kernel_qwen4_rows_f32_to_f16, one pass per call), so each K step gathers
 * 16 bytes per item; the mid epilogue also writes the half copy of `mid`
 * that the down tiles read.  The mid epilogue applies SiLU(gate)*up on the
 * cooperative tensors themselves (gate and up share one element layout),
 * so one float C tile goes through threadgroup memory.  Threadgroup
 * memory, mid: gate A 4 KB + up A 4 KB + B NR1/16 KB while staging, then
 * NR1/4 KB of C; down: A 4 KB + B NR1/16 KB, then NR1/4 KB of C. */
/* Staging copy of one token's 8-wide k slice (8 halves or 8 floats). */
template <typename XT>
inline void qwen4_nax_stage8(threadgroup XT *dst, device const XT *src) {
    if (src) {
        if constexpr (is_same<XT, half>::value) {
            *(threadgroup uint4 *)dst = *(device const uint4 *)src;
        } else {
            *(threadgroup float4 *)dst = *(device const float4 *)src;
            *(threadgroup float4 *)(dst + 4) = *(device const float4 *)(src + 4);
        }
    } else {
        if constexpr (is_same<XT, half>::value) {
            *(threadgroup uint4 *)dst = uint4(0u);
        } else {
            *(threadgroup float4 *)dst = float4(0.0f);
            *(threadgroup float4 *)(dst + 4) = float4(0.0f);
        }
    }
}

/* B operand element type: compensated tiles always stage halves (the float
 * input is split into a half part and a half residual at staging time). */
template <bool COMP, typename XT> struct qwen4_nax_btype { using type = XT; };
template <typename XT> struct qwen4_nax_btype<true, XT> { using type = half; };

template <int NR1, typename XT, bool COMP>
kernel void kernel_qwen4_moe_mm_mid_nax_t(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const XT      *x,          /* [T][in_dim] */
        device float         *mid,
        device half          *midh,       /* [T][n_out][out_rows], the down tiles' operand */
        device half          *midr,       /* [T][n_out][out_rows] residual of midh (COMP) */
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64, NK = 32;
    constexpr int NB = NR1 * 4 / 128;   /* B staging items per thread (token, 8-wide k slice) */
    using BT = typename qwen4_nax_btype<COMP, XT>::type;
    uint rb, tile0;
    if (args.expert_major) { const uint n_rb = (args.out_rows + NR0 - 1u) / NR0; rb = tgpig.x % n_rb; tile0 = tgpig.x / n_rb; }
    else { rb = tgpig.x; tile0 = tgpig.z; }
    const uint e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    /* tails: with tail_base 64 the 64-token tiles keep the full tiles and the
     * 32-token kernel takes a remainder of at most 32 tokens */
    uint work_count = count, work_start = 0;
    if (qwen4_moe_tail_base) {
        const uint remainder = count % qwen4_moe_tail_base;
        const uint tail_tt = remainder <= 32u ? 32u : 64u;
        if ((uint)NR1 < qwen4_moe_tail_base) {
            if (!remainder || tail_tt != (uint)NR1) return;
            work_start = count - remainder;
            work_count = remainder;
        } else if (remainder && tail_tt < (uint)NR1) {
            work_count = count - remainder;
        }
    }
    threadgroup half *Ag = (threadgroup half *)shmem;                 /* [64][32] */
    threadgroup half *Au = (threadgroup half *)(shmem + 4096);        /* [64][32] */
    threadgroup BT *Bs = (threadgroup BT *)(shmem + 8192);            /* [NR1][32] */
    threadgroup half *Br = (threadgroup half *)(shmem + 8192 + NR1 * 64); /* [NR1][32] residual (COMP) */
    threadgroup float *Cs = (threadgroup float *)shmem;               /* [NR1 tok][64 row] after the K loop */
    device const char *gbase = gate_base + (uint64_t)e * args.expert_bytes;
    device const char *ubase = up_base + (uint64_t)e * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * NR0;
    const uint nk = args.in_dim / NK;
    const bool down_trimmed = qwen4_q2k_trimmed(args.in_dim, args.row_bytes);
    const uint type = qwen4_moe_weight_type ? qwen4_moe_weight_type : args.weight_type;
    auto tA_g = tensor(Ag, dextents<int32_t, 2>(NK, NR0));
    auto tA_u = tensor(Au, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor(Bs, dextents<int32_t, 2>(NK, NR1));   /* left operand: k contiguous, one token per column */
    auto tBr = tensor(Br, dextents<int32_t, 2>(NK, NR1));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    const uint ar = tid / 2, aq = tid % 2;       /* A staging: (row, 16-wide half of the 32-block) */
    for (uint tile = tile0; tile * NR1 < work_count; tile += args.tiles_per_launch) {
        const uint t0 = work_start + tile * NR1;
        const uint n_tile = min((uint)NR1, work_count - tile * NR1);
        auto cG = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA_g), float>();
        auto cU = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA_u), float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) { if (cG.is_valid_element(i)) cG[i] = 0.0f; }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) { if (cU.is_valid_element(i)) cU[i] = 0.0f; }
        device const XT *xr[NB];
        threadgroup BT *bdst[NB];
        threadgroup half *rdst[NB];
#pragma clang loop unroll(full)
        for (int b = 0; b < NB; b++) {
            const uint item = (uint)tid + (uint)b * 128u, tok = item / 4u, kq = item % 4u;
            const int pair = tok < n_tile ? list[t0 + tok] : -1;
            xr[b] = pair >= 0 ? x + (uint64_t)((uint)pair / args.n_slots) * args.in_dim + kq * 8u : (device const XT *)0;
            bdst[b] = Bs + tok * NK + kq * 8u;
            if constexpr (COMP) rdst[b] = Br + tok * NK + kq * 8u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   /* previous tile's C tile consumed */
        const bool a_row = row0 + ar < args.out_rows;
        device const char *grow = gbase + (uint64_t)(row0 + min(ar, args.out_rows - 1u)) * args.row_bytes;
        device const char *urow = ubase + (uint64_t)(row0 + min(ar, args.out_rows - 1u)) * args.row_bytes;
        const bool raw = qwen4_has_raw16(type);
        const bool skip_w = (args.skip_mma & 2u) != 0u;
        qwen4_raw16 rg{}, ru{};
        if (raw && !skip_w) { rg = qwen4_load_raw16(grow, 0, aq * 2, type, args.in_dim, down_trimmed); ru = qwen4_load_raw16(urow, 0, aq * 2, type, args.in_dim, down_trimmed); }
        for (uint kb = 0; kb < nk; kb++) {
            {
                threadgroup half *dg = Ag + ar * NK + aq * 16;
                threadgroup half *du = Au + ar * NK + aq * 16;
                if (a_row && !skip_w) {
                    if (raw) {
                        qwen4_dequant_raw16(rg, kb, aq * 2, type, dg);
                        qwen4_dequant_raw16(ru, kb, aq * 2, type, du);
                    } else {
                        qwen4_mm_stage16(grow, kb, aq * 2, type, dg, args.in_dim, down_trimmed);
                        qwen4_mm_stage16(urow, kb, aq * 2, type, du, args.in_dim, down_trimmed);
                    }
                } else {
                    for (uint i = 0; i < 16; i++) { dg[i] = 0.0h; du[i] = 0.0h; }
                }
                if (raw && !skip_w && kb + 1 < nk) { rg = qwen4_load_raw16(grow, kb + 1, aq * 2, type, args.in_dim, down_trimmed); ru = qwen4_load_raw16(urow, kb + 1, aq * 2, type, args.in_dim, down_trimmed); }
            }
            const bool skip_b = (args.skip_mma & 4u) != 0u;
#pragma clang loop unroll(full)
            for (int b = 0; b < (skip_b ? 0 : NB); b++) {
                if constexpr (COMP) {
                    /* stage xh and the residual xr: x = xh + xr to ~2^-22 relative */
                    if (xr[b]) {
                        const float4 v0 = *(device const float4 *)(xr[b] + kb * NK);
                        const float4 v1 = *(device const float4 *)(xr[b] + kb * NK + 4);
                        const half4 h0 = half4(v0), h1 = half4(v1);
                        *(threadgroup uint2 *)bdst[b] = as_type<uint2>(h0);
                        *(threadgroup uint2 *)(bdst[b] + 4) = as_type<uint2>(h1);
                        *(threadgroup uint2 *)rdst[b] = as_type<uint2>(half4(v0 - float4(h0)));
                        *(threadgroup uint2 *)(rdst[b] + 4) = as_type<uint2>(half4(v1 - float4(h1)));
                    } else {
                        *(threadgroup uint2 *)bdst[b] = uint2(0u);
                        *(threadgroup uint2 *)(bdst[b] + 4) = uint2(0u);
                        *(threadgroup uint2 *)rdst[b] = uint2(0u);
                        *(threadgroup uint2 *)(rdst[b] + 4) = uint2(0u);
                    }
                } else {
                    qwen4_nax_stage8(bdst[b], xr[b] ? xr[b] + kb * NK : (device const XT *)0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto mB = tB.slice(0, 0);
                auto mAg = tA_g.slice(0, 0);
                auto mAu = tA_u.slice(0, 0);
                if (!(args.skip_mma & 1u)) { mm.run(mB, mAg, cG); mm.run(mB, mAu, cU); }
                if constexpr (COMP) {
                    auto mBr = tBr.slice(0, 0);
                    if (!(args.skip_mma & 1u)) { mm.run(mBr, mAg, cG); mm.run(mBr, mAu, cU); }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) { if (cG.is_valid_element(i)) cG[i] = qwen4_silu(cG[i]) * cU[i]; }
        {
            auto tC = tensor(Cs, dextents<int32_t, 2>(NR0, NR1));
            auto mC = tC.slice(0, 0);
            cG.store(mC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = sgitg; j < n_tile; j += 4) {
            const int pair = list[t0 + j];
            const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
            device float *out = mid + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
            device half *outh = nullptr, *outr = nullptr;
            for (uint i = tiisg; i < NR0 && row0 + i < args.out_rows; i += 32) {
                const float v = Cs[j * NR0 + i];
                out[i] = v;
                if constexpr (is_same<XT, half>::value || COMP) {
                    outh = midh + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
                    if constexpr (COMP) outr = midr + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
                }
                if (outh) {
                    const half h = (half)v;
                    outh[i] = h;
                    if constexpr (COMP) outr[i] = (half)(v - (float)h);
                }
            }
        }
    }
}

template <int NR1, typename XT, bool COMP>
kernel void kernel_qwen4_moe_mm_down_nax_t(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const char    *down_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const XT      *midv,       /* [T][n_out][in_dim] */
        device float         *part,
        device const half    *midr,       /* [T][n_out][in_dim] residual of midh (COMP) */
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64, NK = 32;
    constexpr int NB = NR1 * 4 / 128;
    uint rb, tile0;
    if (args.expert_major) { const uint n_rb = (args.out_rows + NR0 - 1u) / NR0; rb = tgpig.x % n_rb; tile0 = tgpig.x / n_rb; }
    else { rb = tgpig.x; tile0 = tgpig.z; }
    const uint e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    /* tails: with tail_base 64 the 64-token tiles keep the full tiles and the
     * 32-token kernel takes a remainder of at most 32 tokens */
    uint work_count = count, work_start = 0;
    if (qwen4_moe_tail_base) {
        const uint remainder = count % qwen4_moe_tail_base;
        const uint tail_tt = remainder <= 32u ? 32u : 64u;
        if ((uint)NR1 < qwen4_moe_tail_base) {
            if (!remainder || tail_tt != (uint)NR1) return;
            work_start = count - remainder;
            work_count = remainder;
        } else if (remainder && tail_tt < (uint)NR1) {
            work_count = count - remainder;
        }
    }
    threadgroup half *As = (threadgroup half *)shmem;                 /* [64][32] */
    threadgroup XT *Bs = (threadgroup XT *)(shmem + 4096);            /* [NR1][32] */
    threadgroup half *Br = (threadgroup half *)(shmem + 4096 + NR1 * 64); /* [NR1][32] residual (COMP) */
    threadgroup float *Cs = (threadgroup float *)shmem;               /* [NR1 tok][64 row] after the K loop */
    device const char *dbase = down_base + (uint64_t)e * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * NR0;
    const uint nk = args.in_dim / NK;
    const bool down_trimmed = qwen4_q2k_trimmed(args.in_dim, args.row_bytes);
    const uint type = qwen4_moe_weight_type ? qwen4_moe_weight_type : args.weight_type;
    auto tA = tensor(As, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor(Bs, dextents<int32_t, 2>(NK, NR1));   /* left operand: k contiguous, one token per column */
    auto tBr = tensor(Br, dextents<int32_t, 2>(NK, NR1));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    const uint ar = tid / 2, aq = tid % 2;
    for (uint tile = tile0; tile * NR1 < work_count; tile += args.tiles_per_launch) {
        const uint t0 = work_start + tile * NR1;
        const uint n_tile = min((uint)NR1, work_count - tile * NR1);
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }
        device const XT *mr[NB];
        device const half *rr[NB];
        threadgroup XT *bdst[NB];
        threadgroup half *rdst[NB];
#pragma clang loop unroll(full)
        for (int b = 0; b < NB; b++) {
            const uint item = (uint)tid + (uint)b * 128u, tok = item / 4u, kq = item % 4u;
            const int pair = tok < n_tile ? list[t0 + tok] : -1;
            mr[b] = pair >= 0 ? midv + ((uint64_t)((uint)pair / args.n_slots) * args.n_out + (uint)pair % args.n_slots) * args.in_dim + kq * 8u
                              : (device const XT *)0;
            rr[b] = pair >= 0 ? midr + ((uint64_t)((uint)pair / args.n_slots) * args.n_out + (uint)pair % args.n_slots) * args.in_dim + kq * 8u
                              : (device const half *)0;
            bdst[b] = Bs + tok * NK + kq * 8u;
            if constexpr (COMP) rdst[b] = Br + tok * NK + kq * 8u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool a_row = row0 + ar < args.out_rows;
        device const char *drow = dbase + (uint64_t)(row0 + min(ar, args.out_rows - 1u)) * args.row_bytes;
        const bool raw = qwen4_has_raw16(type);
        const bool skip_w = (args.skip_mma & 2u) != 0u;
        qwen4_raw16 rd{};
        if (raw && !skip_w) rd = qwen4_load_raw16(drow, 0, aq * 2, type, args.in_dim, down_trimmed);
        for (uint kb = 0; kb < nk; kb++) {
            {
                threadgroup half *dd = As + ar * NK + aq * 16;
                if (a_row && !skip_w && raw) qwen4_dequant_raw16(rd, kb, aq * 2, type, dd);
                else if (a_row && !skip_w) qwen4_mm_stage16(drow, kb, aq * 2, type, dd, args.in_dim, down_trimmed);
                else for (uint i = 0; i < 16; i++) dd[i] = 0.0h;
                if (raw && !skip_w && kb + 1 < nk) rd = qwen4_load_raw16(drow, kb + 1, aq * 2, type, args.in_dim, down_trimmed);
            }
            const bool skip_b = (args.skip_mma & 4u) != 0u;
#pragma clang loop unroll(full)
            for (int b = 0; b < (skip_b ? 0 : NB); b++) {
                if constexpr (COMP) {
                    /* stage the half operand and its residual separately */
                    *(threadgroup uint4 *)bdst[b] = mr[b] ? *(device const uint4 *)(mr[b] + kb * NK) : uint4(0u);
                    *(threadgroup uint4 *)rdst[b] = rr[b] ? *(device const uint4 *)(rr[b] + kb * NK) : uint4(0u);
                } else {
                    qwen4_nax_stage8(bdst[b], mr[b] ? mr[b] + kb * NK : (device const XT *)0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto mB = tB.slice(0, 0);
                auto mA = tA.slice(0, 0);
                if (!(args.skip_mma & 1u)) mm.run(mB, mA, cT);
                if constexpr (COMP) {
                    auto mBr = tBr.slice(0, 0);
                    if (!(args.skip_mma & 1u)) mm.run(mBr, mA, cT);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        {
            auto tC = tensor(Cs, dextents<int32_t, 2>(NR0, NR1));
            auto mC = tC.slice(0, 0);
            cT.store(mC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = sgitg; j < n_tile; j += 4) {
            const int pair = list[t0 + j];
            const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
            device float *out = part + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
            for (uint i = tiisg; i < NR0 && row0 + i < args.out_rows; i += 32) out[i] = Cs[j * NR0 + i];
        }
    }
}

#define QWEN4_NAX_MID_SIG_HALF constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const char *, device const int32_t *, device const int32_t *, device const half *, device float *, device half *, device half *, threadgroup char *, uint3, ushort, ushort, ushort
#define QWEN4_NAX_MID_SIG_FLOAT constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, device half *, device half *, threadgroup char *, uint3, ushort, ushort, ushort
#define QWEN4_NAX_DOWN_SIG_HALF constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const half *, device float *, device const half *, threadgroup char *, uint3, ushort, ushort, ushort
#define QWEN4_NAX_DOWN_SIG_FLOAT constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, device const half *, threadgroup char *, uint3, ushort, ushort, ushort
template [[host_name("kernel_qwen4_moe_mm_mid_nax")]] kernel void kernel_qwen4_moe_mm_mid_nax_t<32, half, false>(QWEN4_NAX_MID_SIG_HALF);
template [[host_name("kernel_qwen4_moe_mm_mid_nax64")]] kernel void kernel_qwen4_moe_mm_mid_nax_t<64, half, false>(QWEN4_NAX_MID_SIG_HALF);
template [[host_name("kernel_qwen4_moe_mm_down_nax")]] kernel void kernel_qwen4_moe_mm_down_nax_t<32, half, false>(QWEN4_NAX_DOWN_SIG_HALF);
template [[host_name("kernel_qwen4_moe_mm_down_nax64")]] kernel void kernel_qwen4_moe_mm_down_nax_t<64, half, false>(QWEN4_NAX_DOWN_SIG_HALF);
template [[host_name("kernel_qwen4_moe_mm_mid_naxf")]] kernel void kernel_qwen4_moe_mm_mid_nax_t<32, float, false>(QWEN4_NAX_MID_SIG_FLOAT);
template [[host_name("kernel_qwen4_moe_mm_mid_naxf64")]] kernel void kernel_qwen4_moe_mm_mid_nax_t<64, float, false>(QWEN4_NAX_MID_SIG_FLOAT);
template [[host_name("kernel_qwen4_moe_mm_down_naxf")]] kernel void kernel_qwen4_moe_mm_down_nax_t<32, float, false>(QWEN4_NAX_DOWN_SIG_FLOAT);
template [[host_name("kernel_qwen4_moe_mm_down_naxf64")]] kernel void kernel_qwen4_moe_mm_down_nax_t<64, float, false>(QWEN4_NAX_DOWN_SIG_FLOAT);
template [[host_name("kernel_qwen4_moe_mm_mid_naxc")]] kernel void kernel_qwen4_moe_mm_mid_nax_t<32, float, true>(QWEN4_NAX_MID_SIG_FLOAT);
template [[host_name("kernel_qwen4_moe_mm_mid_naxc64")]] kernel void kernel_qwen4_moe_mm_mid_nax_t<64, float, true>(QWEN4_NAX_MID_SIG_FLOAT);
template [[host_name("kernel_qwen4_moe_mm_down_naxc")]] kernel void kernel_qwen4_moe_mm_down_nax_t<32, half, true>(QWEN4_NAX_DOWN_SIG_HALF);
template [[host_name("kernel_qwen4_moe_mm_down_naxc64")]] kernel void kernel_qwen4_moe_mm_down_nax_t<64, half, true>(QWEN4_NAX_DOWN_SIG_HALF);
#undef QWEN4_NAX_MID_SIG_HALF
#undef QWEN4_NAX_MID_SIG_FLOAT
#undef QWEN4_NAX_DOWN_SIG_HALF
#undef QWEN4_NAX_DOWN_SIG_FLOAT

/* Dense GSQ-RCO and BF16 prefill rows on the tensor-op tiles PROD's Q4_K projections use
 * (kernel_mul_mm_mpp_direct_rhs, metal/dense.metal).  The template steps a pointer over whole blocks
 * and asks for the il-th 16 weights of one; qwen4_gsq_deq8 gives them as two runs of eight.  A BF16
 * "block" is 32 weights. */
template <uint N> struct qwen4_dense_blk { uchar b[N]; };

template <uint TYPE, typename block_q>
void qwen4_dense_dequant(device const block_q *xb, short il, thread half4x4 &reg) {
    float v[8], w[8];
    const uint b = (uint)il / 2u, q = ((uint)il & 1u) * 2u;
    qwen4_gsq_deq8((device const char *)xb, b, q, TYPE, v);
    qwen4_gsq_deq8((device const char *)xb, b, q + 1u, TYPE, w);
    reg = half4x4(half4(v[0], v[1], v[2], v[3]), half4(v[4], v[5], v[6], v[7]),
                  half4(w[0], w[1], w[2], w[3]), half4(w[4], w[5], w[6], w[7]));
}

#define QWEN4_DENSE_NAX_ONE(NAME, NR1, TYPE, BYTES, NL) \
    template [[host_name(NAME)]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs< \
        NR1, half, half4x4, qwen4_dense_blk<BYTES>, NL, qwen4_dense_dequant<TYPE, qwen4_dense_blk<BYTES>>, \
        float, float4x4, float>;
#define QWEN4_DENSE_NAX(TNAME, TYPE, BYTES, NL) \
    QWEN4_DENSE_NAX_ONE("kernel_qwen4_dense_nax_" TNAME, 32, TYPE, BYTES, NL) \
    QWEN4_DENSE_NAX_ONE("kernel_qwen4_dense_nax_" TNAME "_n64", 64, TYPE, BYTES, NL) \
    QWEN4_DENSE_NAX_ONE("kernel_qwen4_dense_nax_" TNAME "_n128", 128, TYPE, BYTES, NL)
QWEN4_DENSE_NAX("q5_K", 13, 176, 16)
QWEN4_DENSE_NAX("q6_K", 14, 210, 16)
QWEN4_DENSE_NAX("iq2_xs", 17, 74, 16)
QWEN4_DENSE_NAX("iq3_xxs", 18, 98, 16)
QWEN4_DENSE_NAX("iq4_nl", 20, 18, 2)
QWEN4_DENSE_NAX("iq3_s", 21, 110, 16)
QWEN4_DENSE_NAX("iq2_s", 22, 82, 16)
QWEN4_DENSE_NAX("iq4_xs", 23, 136, 16)
QWEN4_DENSE_NAX("q2_0", 42, 18, 4)
QWEN4_DENSE_NAX("bf16", 30, 64, 2)
QWEN4_DENSE_NAX("q3_K", 11, 110, 16)
QWEN4_DENSE_NAX("q5_0", 6, 22, 2)
#undef QWEN4_DENSE_NAX
#undef QWEN4_DENSE_NAX_ONE

/* Few-row dense products (a speculative verify's up to eight rows) on the
 * tensor ops: out[t][r] = w[r] . x[t] for Q8_0 rows in their GGUF layout.  A
 * simdgroup owns 32 weight rows and every nsg-th block of K; both operands
 * live in its registers (no staging, no barrier inside K), and the
 * threadgroup adds the simdgroups' sums at the end.  The scheme is Splash's
 * few-row matrix tile (github.com/incoai/splash, Apache-2.0); the register
 * layout is that of MLX's 16x16 fragment (see qwen35_nax_coord): lane rows
 * c.y, c.y + 8 and four columns from c.x.
 *
 * Both operands are halves, yet the products are fp32-accurate.  The weight
 * operand is the bare int8 code, exact as a half, and each 32-column block's
 * sums take the row's scale in fp32 before they accumulate: folding the scale
 * into half weights rounds them, and projections with outlier activations
 * (4096 -> 2048) then moved the logits by up to 0.8.  The op takes 16 rows;
 * the upper eight carry what rounding the activations to half dropped.  The
 * activations go in divided by 64, so that magnitudes up to 4e6 stay finite
 * as halves; the scales give the factor back. */
struct ds4_metal_args_qwen4_few_mm { uint32_t n_tokens, in_dim, out_rows, row_bytes; };
#define QWEN4_FEW_UNROLL _Pragma("clang loop unroll(full)")
#define QWEN4_FEW_RES 2048.0f    /* keeps the residuals normal halves */
#define QWEN4_FEW_SHRINK 64.0f
/* four activations and their residuals as the op's left operand */
#define QWEN4_FEW_SET_LEFT(CA_, X_) { \
    const float4 f_ = (X_) * (1.0f / QWEN4_FEW_SHRINK); \
    const half4 v_ = half4(f_), d_ = half4((f_ - float4(v_)) * QWEN4_FEW_RES); \
    QWEN4_FEW_UNROLL for (ushort i_ = 0; i_ < 4; i_++) { CA_[i_] = v_[i_]; CA_[4 + i_] = d_[i_]; } }

/* The lane's place in the operands. */
#define QWEN4_FEW_COORD \
    const ushort qid = lane >> 2, cy = (qid & 4) | ((lane >> 1) & 3), cx = ((qid & 2) | (lane & 1)) * 4;

/* A simdgroup's sums over blocks b0, b0 + step, ... of K for 32 rows from w on:
 * four groups of eight, `group` rows apart (8: consecutive); rows of them exist.
 * xr is token row cy's activations from column cx on; acc[i] is row cy's sum
 * for tile row cx + i, acc[4 + i] for 16 + cx + i. */
static inline void qwen4_few_q8_walk(
        device const uchar *w, uint row_bytes, uint group, uint rows, uint n_block, uint b0, uint step,
        device const float *xr, ushort cx, ushort cy, thread float (&acc)[8]) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
    device const uchar *wr[4], *sr[8];   /* the lane's operand rows; the rows its sums belong to */
QWEN4_FEW_UNROLL
    for (ushort j = 0; j < 4; j++) wr[j] = w + (uint64_t)min(cy + group * j, rows - 1u) * row_bytes;
QWEN4_FEW_UNROLL
    for (ushort i = 0; i < 8; i++) {
        sr[i] = w + (uint64_t)min(group * (2u * (i >> 2) + (cx >> 3)) + (cx & 7u) + (i & 3u), rows - 1u) * row_bytes;
        acc[i] = 0.0f;
    }
    for (uint ib = b0; ib < n_block; ib += step) {
QWEN4_FEW_UNROLL
        for (ushort i = 0; i < 16; i++) cc[i] = 0.0f;
QWEN4_FEW_UNROLL
        for (ushort half_block = 0; half_block < 2; half_block++) {
QWEN4_FEW_UNROLL
            for (ushort j = 0; j < 4; j++) {
                const half4 q = half4(char4(*(device const packed_char4 *)(wr[j] + ib * 34u + 2u + 16u * half_block + cx)));
QWEN4_FEW_UNROLL
                for (ushort i = 0; i < 4; i++) cb[4 * j + i] = q[i];
            }
            QWEN4_FEW_SET_LEFT(ca, *(device const float4 *)(xr + ib * 32u + 16u * half_block))
            op.run(ca, cb, cc);
        }
QWEN4_FEW_UNROLL
        for (ushort i = 0; i < 8; i++) {
            const float scale = (float)(*(device const half *)(sr[i] + ib * 34u)) * QWEN4_FEW_SHRINK;
            const ushort e = i + (i & 4);    /* rows cy; their residuals four on */
            acc[i] += scale * (cc[e] + cc[e + 4] * (1.0f / QWEN4_FEW_RES));
        }
    }
}

/* One threadgroup's 32 rows of such a product. */
static inline void qwen4_few_q8_tile(
        constant ds4_metal_args_qwen4_few_mm & args, device const uchar *w, device const float *x, device float *out,
        threadgroup float *parts, uint tile, ushort nth, ushort lane, ushort sgitg) {
    const uint row0 = tile * 32u, nsg = nth / 32u, T = args.n_tokens;
    if (row0 >= args.out_rows) return;
    QWEN4_FEW_COORD
    float acc[8];
    qwen4_few_q8_walk(w + (uint64_t)row0 * args.row_bytes, args.row_bytes, 8u, args.out_rows - row0, args.in_dim / 32u, sgitg, nsg,
                      x + (uint64_t)min((uint)cy, T - 1u) * args.in_dim + cx, cx, cy, acc);
    threadgroup float *own = parts + ((uint)sgitg * 8u + cy) * 32u + cx;
QWEN4_FEW_UNROLL
    for (ushort i = 0; i < 4; i++) {
        own[i] = acc[i];
        own[16 + i] = acc[4 + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = (uint)sgitg * 32u + lane; e < T * 32u; e += nth) {
        const uint r = row0 + e % 32u;
        if (r >= args.out_rows) continue;
        float v = 0.0f;
        for (uint sg = 0; sg < nsg; sg++) v += parts[sg * 256u + e];
        out[(uint64_t)(e / 32u) * args.out_rows + r] = v;
    }
}

kernel void kernel_qwen4_few_mm_q8(
        constant ds4_metal_args_qwen4_few_mm & args,
        device const uchar *w,
        device const float *x,       /* [T][in_dim], T <= 8 */
        device float       *out,     /* [T][out_rows] */
        threadgroup float  *parts [[threadgroup(0)]],   /* [nsg][8][32] */
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg  [[threads_per_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    qwen4_few_q8_tile(args, w, x, out, parts, tgpig.x, ntg.x, lane, sgitg);
}

/* The same for the tiles in which some row t has a peak (kernel_qwen4_few_mm_i4)
 * of at least cut[t]; the others keep what out holds. */
kernel void kernel_qwen4_few_mm_q8_over(
        constant ds4_metal_args_qwen4_few_mm & args,
        device const uchar *w,
        device const float *x,       /* [T][in_dim], T <= 8 */
        device float       *out,     /* [T][out_rows] */
        device const float *peak,    /* [T][tiles] */
        device const float *cut,     /* [T] */
        threadgroup float  *parts [[threadgroup(0)]],   /* [nsg][8][32] */
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg  [[threads_per_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    bool over = false;
    for (uint t = 0; t < args.n_tokens; t++) over = over || !(peak[t * ((args.out_rows + 31u) / 32u) + tgpig.x] < cut[t]);
    if (over) qwen4_few_q8_tile(args, w, x, out, parts, tgpig.x, ntg.x, lane, sgitg);
}

/* Hold back the rest of a command buffer until the host writes `value` to the
 * region.  A running kernel sees a line of memory as it was when it first read
 * it, so every look takes a new one; about 2 us apart, they last some 4 ms.
 * status: `value`, or 0 when the lines ran out. */
kernel void kernel_ds4_gate(
        device const atomic_uint *region,   /* [n_lines][32] */
        constant uint2 & args,              /* value, n_lines */
        device uint *status,
        device const uint *after,           /* read, so that the gate comes after what writes it */
        device uint *input) {               /* written, as far as Metal can tell: what reads it comes after the gate */
    float spin = 1.0f + 0x1p-40f * (float)(after[0] & 1u);
    for (uint i = 0; i < args.y; i++) {
        if (atomic_load_explicit(region + i * 32u, memory_order_relaxed) == args.x) {
            status[0] = args.x;
            return;
        }
        for (uint k = 0; k < 450u; k++) {
            spin = fma(spin, 1.000001f, 0.000001f);
            spin = fma(spin, 1.000001f, -0.000001f);
        }
    }
    status[0] = 0u;
    if (spin == 0.0f) input[0] = 0u;   /* never: it keeps the pause and the order */
}

struct ds4_metal_args_qwen4_screen_cut { uint32_t n_tokens, in_dim, tiles; float margin, slack; };

/* cut[t]: row t's highest peak less `slack` and `margin` times the length of x[t]. */
kernel void kernel_qwen4_screen_cut(
        constant ds4_metal_args_qwen4_screen_cut & args,
        device const float4 *x, device const float *peak, device float *cut,
        threadgroup float2 *parts [[threadgroup(0)]],
        uint   t     [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort nth   [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    float2 v = float2(0.0f, -INFINITY);   /* sum of squares, peak */
    for (uint i = tid; i < args.in_dim / 4u; i += nth) { const float4 a = x[t * (args.in_dim / 4u) + i]; v.x += dot(a, a); }
    for (uint i = tid; i < args.tiles; i += nth) v.y = max(v.y, peak[t * args.tiles + i]);
    v = float2(simd_sum(v.x), simd_max(v.y));
    if (simd_is_first()) parts[sgitg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    for (ushort i = 1; i < nsg; i++) v = float2(v.x + parts[i].x, max(v.y, parts[i].y));
    cut[t] = v.y - args.slack - args.margin * sqrt(v.x);
}

#ifdef __HAVE_INT4B_FORMAT_TYPE__
/* Products of up to eight rows with a matrix in 4 bits, which the tensor ops
 * read as it lies: tiles of 32 rows with, for every 32 columns, their codes row
 * after row and then each row's scale as a half (qwen4_i4_tile in ds4.c).
 * With args.peaks, peak[t][tile] is a tile's highest sum for row t. */
struct ds4_metal_args_qwen4_few_mm_i4 { uint32_t n_tokens, in_dim, out_rows, peaks; };
kernel void kernel_qwen4_few_mm_i4(
        constant ds4_metal_args_qwen4_few_mm_i4 & args,
        device const uchar *w,
        device const float *x,       /* [T][in_dim], T <= 8 */
        device float       *out,     /* [T][out_rows] */
        device float       *peak,    /* [T][tiles] */
        threadgroup float  *parts [[threadgroup(0)]],   /* [nsg][8][32] */
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg  [[threads_per_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BLOCK = 32u * 16u + 32u * 2u;
    constexpr ushort N = 16;   /* elements a lane holds of either operand, half of them unused at eight rows */
    const uint row0 = tgpig.x * 32u, nsg = ntg.x / 32u, T = args.n_tokens, blocks = args.in_dim / 32u;
    if (row0 >= args.out_rows) return;
    constexpr auto desc = matmul2d_descriptor(8, 32, 32, false, true, false);
    matmul2d<desc, execution_simdgroup> op;
    using codes = tensor<device int4b_format, extents<int, 32, 32>, tensor_inline>;
    auto ca = op.template get_left_input_cooperative_tensor<half, int4b_format, float>();
    auto cc = op.template get_destination_cooperative_tensor<decltype(ca), codes, float>();
    float acc[N];
    uint from[N];
    ushort at[N], row[N];
    bool in[N], held[N];
QWEN4_FEW_UNROLL
    for (ushort i = 0; i < N; i++) {
        const auto a = ca.get_multidimensional_index(i), c = cc.get_multidimensional_index(i);
        in[i] = ca.is_valid_element(i) && (uint)a[1] < T;
        from[i] = in[i] ? (uint)a[1] * args.in_dim + (uint)a[0] : 0u;
        held[i] = cc.is_valid_element(i);
        row[i] = (ushort)c[0];
        at[i] = (ushort)(c[1] * 32 + c[0]);
        acc[i] = 0.0f;
    }
    device const uchar *wt = w + (uint64_t)row0 * args.in_dim / 32u * (BLOCK / 32u);
    for (uint ib = sgitg; ib < blocks; ib += nsg) {
        device const uchar *b = wt + ib * BLOCK;
        device const half *scale = (device const half *)(b + 512u);
        codes cb((device uchar *)b, extents<int, 32, 32>());
QWEN4_FEW_UNROLL
        for (ushort i = 0; i < N; i++) { ca[i] = in[i] ? half(x[from[i] + ib * 32u] * (1.0f / QWEN4_FEW_SHRINK)) : 0.0h; cc[i] = 0.0f; }
        op.run(ca, cb, cc);
QWEN4_FEW_UNROLL
        for (ushort i = 0; i < N; i++) acc[i] += cc[i] * ((float)scale[row[i]] * QWEN4_FEW_SHRINK);
    }
QWEN4_FEW_UNROLL
    for (ushort i = 0; i < N; i++) if (held[i]) parts[(uint)sgitg * 256u + at[i]] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = sgitg; t < T; t += nsg) {
        const uint r = row0 + lane;
        float v = -INFINITY;
        if (r < args.out_rows) {
            v = 0.0f;
            for (uint sg = 0; sg < nsg; sg++) v += parts[sg * 256u + t * 32u + lane];
            out[(uint64_t)t * args.out_rows + r] = v;
        }
        if (args.peaks) {
            v = simd_max(v);
            if (lane == 0) peak[t * ((args.out_rows + 31u) / 32u) + tgpig.x] = v;
        }
    }
}
#endif

/* qwen4_few_q8_walk over one tile of a copy laid out for it (DS4_QWEN4_Q8_TILE_BLOCK):
 * for every 32 columns the codes of 32 rows, row after row, then their scales.
 * The sums have the same bits; the reads run at the memory's speed. */
static inline void qwen4_few_tile_walk(
        device const uchar *w, uint n_block, uint b0, uint step,
        device const float *xr, ushort cx, ushort cy, thread float (&acc)[8]) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
QWEN4_FEW_UNROLL
    for (ushort i = 0; i < 8; i++) acc[i] = 0.0f;
    for (uint ib = b0; ib < n_block; ib += step) {
        device const uchar *b = w + ib * 1088u;
QWEN4_FEW_UNROLL
        for (ushort i = 0; i < 16; i++) cc[i] = 0.0f;
QWEN4_FEW_UNROLL
        for (ushort half_block = 0; half_block < 2; half_block++) {
QWEN4_FEW_UNROLL
            for (ushort j = 0; j < 4; j++) {
                const half4 q = half4(*(device const char4 *)(b + (cy + 8u * j) * 32u + 16u * half_block + cx));
QWEN4_FEW_UNROLL
                for (ushort i = 0; i < 4; i++) cb[4 * j + i] = q[i];
            }
            QWEN4_FEW_SET_LEFT(ca, *(device const float4 *)(xr + ib * 32u + 16u * half_block))
            op.run(ca, cb, cc);
        }
        device const half4 *scale = (device const half4 *)(b + 1024u) + cx / 4u;
QWEN4_FEW_UNROLL
        for (ushort i = 0; i < 8; i++) {
            const ushort e = i + (i & 4);
            acc[i] += (float)scale[i & 4][i & 3] * QWEN4_FEW_SHRINK * (cc[e] + cc[e + 4] * (1.0f / QWEN4_FEW_RES));
        }
    }
}

/* qwen4_few_q8_walk for BF16 rows, which the op takes as they are. */
static inline void qwen4_few_bf16_walk(
        device const bfloat *w, uint in_dim, uint rows, uint b0, uint step,
        device const float *xr, ushort cx, ushort cy, thread float (&acc)[8]) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, bfloat, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, bfloat, float>();
    auto cc = op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
    device const bfloat *wr[4];
QWEN4_FEW_UNROLL
    for (ushort j = 0; j < 4; j++) wr[j] = w + (uint64_t)min(cy + 8u * j, rows - 1u) * in_dim + cx;
QWEN4_FEW_UNROLL
    for (ushort i = 0; i < 16; i++) cc[i] = 0.0f;
    for (uint ib = b0; ib < in_dim / 32u; ib += step) {
QWEN4_FEW_UNROLL
        for (ushort half_block = 0; half_block < 2; half_block++) {
            const uint k = ib * 32u + 16u * half_block;
QWEN4_FEW_UNROLL
            for (ushort j = 0; j < 4; j++) {
                const bfloat4 q = *(device const bfloat4 *)(wr[j] + k);
QWEN4_FEW_UNROLL
                for (ushort i = 0; i < 4; i++) cb[4 * j + i] = q[i];
            }
            QWEN4_FEW_SET_LEFT(ca, *(device const float4 *)(xr + k))
            op.run(ca, cb, cc);
        }
    }
QWEN4_FEW_UNROLL
    for (ushort i = 0; i < 8; i++) {
        const ushort e = i + (i & 4);
        acc[i] = QWEN4_FEW_SHRINK * (cc[e] + cc[e + 4] * (1.0f / QWEN4_FEW_RES));
    }
}

/* Up to six products of one input in a single dispatch: the tiles of w0, then
 * those of w1, ...; rows[i] of each, 0 past the last.  kinds has four bits a
 * part: Q8_0 rows, BF16 rows or Q8_0 tiles (DS4_QWEN4_FEW_*). */
struct ds4_metal_args_qwen4_few_mm_multi { uint32_t n_tokens, in_dim, kinds, pad; uint32_t rows[6]; };
kernel void kernel_qwen4_few_mm_multi(
        constant ds4_metal_args_qwen4_few_mm_multi & args,
        device const float *x,       /* [T][in_dim], T <= 8 */
        device const uchar *w0, device const uchar *w1, device const uchar *w2,
        device const uchar *w3, device const uchar *w4, device const uchar *w5,
        device float *out0, device float *out1, device float *out2,   /* [T][rows[i]] */
        device float *out3, device float *out4, device float *out5,
        threadgroup float  *parts [[threadgroup(0)]],   /* [nsg][8][32] */
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg  [[threads_per_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    uint tile = tgpig.x, part = 0;
    while (part < 5u && tile >= (args.rows[part] + 31u) / 32u) tile -= (args.rows[part++] + 31u) / 32u;
    device const uchar *w = part == 0 ? w0 : part == 1u ? w1 : part == 2u ? w2 : part == 3u ? w3 : part == 4u ? w4 : w5;
    device float *out = part == 0 ? out0 : part == 1u ? out1 : part == 2u ? out2 : part == 3u ? out3 : part == 4u ? out4 : out5;
    const uint rows = args.rows[part], row0 = tile * 32u, nsg = ntg.x / 32u, T = args.n_tokens;
    if (row0 >= rows) return;
    QWEN4_FEW_COORD
    float acc[8];
    device const float *xr = x + (uint64_t)min((uint)cy, T - 1u) * args.in_dim + cx;
    const uint kind = (args.kinds >> (4u * part)) & 15u;
    if (kind == 2u) {
        qwen4_few_tile_walk(w + (uint64_t)row0 * (args.in_dim / 32u * 34u), args.in_dim / 32u, sgitg, nsg, xr, cx, cy, acc);
    } else if (kind == 1u) {
        qwen4_few_bf16_walk((device const bfloat *)w + (uint64_t)row0 * args.in_dim, args.in_dim, rows - row0, sgitg, nsg, xr, cx, cy, acc);
    } else {
        const uint row_bytes = args.in_dim / 32u * 34u;
        qwen4_few_q8_walk(w + (uint64_t)row0 * row_bytes, row_bytes, 8u, rows - row0, args.in_dim / 32u, sgitg, nsg, xr, cx, cy, acc);
    }
    threadgroup float *own = parts + ((uint)sgitg * 8u + cy) * 32u + cx;
QWEN4_FEW_UNROLL
    for (ushort i = 0; i < 8; i++) own[i + 3u * (i & 4u)] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = (uint)sgitg * 32u + lane; e < T * 32u; e += ntg.x) {
        const uint r = row0 + e % 32u;
        if (r >= rows) continue;
        float v = 0.0f;
        for (uint sg = 0; sg < nsg; sg++) v += parts[sg * 256u + e];
        out[(uint64_t)(e / 32u) * rows + r] = v;
    }
}

/* The hyper-connection mixer of up to eight rows, Q8_0, after the norm: the
 * low-rank down product with the inject rows that follow it in the file, its
 * activation, and the up product with the stream mix folded in. */
struct ds4_metal_args_qwen4_few_hc { uint32_t n_tokens, n_embd, n_hc, n_rank, n_inject, n_planes; };

/* F32 products of up to eight rows, the weights read once: a threadgroup has
 * eight weight rows, its simdgroups split K and each asks for four blocks at a
 * time, or the reads' latency bounds it.  x has eight rows, filled or not. */
kernel void kernel_qwen4_few_mm_f32(
        constant ds4_metal_args_qwen4_few_mm & args,
        device const float *w,       /* [out_rows][in_dim] */
        device const float *x,       /* [8][in_dim], the first T in use */
        device float       *out,     /* [T][out_rows] */
        threadgroup float  *parts [[threadgroup(0)]],   /* [nsg][8][8] */
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg  [[threads_per_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint r0 = tgpig.x * 8u, nsg = ntg.x / 32u, dim = args.in_dim;
    if (r0 >= args.out_rows) return;
    device const float *wr = w + (uint64_t)r0 * dim;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f), a[4], b[4];
    for (uint k = (uint)sgitg * 32u; k < dim; k += nsg * 32u) {
QWEN4_FEW_UNROLL
        for (ushort i = 0; i < 4; i++) {
            simdgroup_load(a[i], x + k + 8u * i, dim);
            simdgroup_load(b[i], wr + k + 8u * i, dim, ulong2(0, 0), true);
        }
QWEN4_FEW_UNROLL
        for (ushort i = 0; i < 4; i++) simdgroup_multiply_accumulate(acc, a[i], b[i], acc);
    }
    simdgroup_store(acc, parts + (uint)sgitg * 64u, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = (uint)sgitg * 32u + lane;
    if (e >= args.n_tokens * 8u) return;
    float v = 0.0f;
    for (uint sg = 0; sg < nsg; sg++) v += parts[sg * 64u + e];
    out[(uint64_t)(e / 8u) * args.out_rows + r0 + e % 8u] = v;
}

struct ds4_metal_args_qwen4_few_hc_norm { uint32_t n_embd, n_hc, combine; float eps, steer; };

/* The grouped norm of the few-row mixer, one threadgroup a stream, after what
 * the residual still lacks: the block's output by its inject weight, and the
 * steering projection of the layer before.  Both go back into R. */
kernel void kernel_qwen4_few_hc_norm(
        constant ds4_metal_args_qwen4_few_hc_norm & args,
        device float4       *R,      /* [T][hc][E] */
        device const float4 *gamma,  /* [hc][E] */
        device float4       *xn,     /* [T][hc][E] */
        device const float4 *blk,    /* [T][E] */
        device const float  *inj,    /* [T][hc*chunks = 32][hc] norm partials */
        device const float4 *dir,    /* [E], a unit vector */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x, tok = tgpig.y, E4 = args.n_embd / 4u, nth = ntg.x, nsg = nth / 32u;
    const uint n = min(4u, (E4 + nth - 1u - tid) / nth);
    threadgroup float red[2][32];
    device float4 *r = R + ((uint64_t)tok * args.n_hc + s) * E4;
    float4 v[4];
    for (uint k = 0; k < n; k++) v[k] = r[tid + k * nth];
    if (args.combine) {
        const float a = simd_sum(inj[(tok * 32u + lane) * args.n_hc + s]);
        const float weight = 2.0f * qwen4_sigmoid(a / (float)args.n_hc);
        for (uint k = 0; k < n; k++) v[k] += weight * blk[(uint64_t)tok * E4 + tid + k * nth];
    }
    if (args.steer != 0.0f) {
        float c = 0.0f;
        for (uint k = 0; k < n; k++) c += dot(v[k], dir[tid + k * nth]);
        c = simd_sum(c);
        if (lane == 0) red[0][sgitg] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c = 0.0f;
        for (uint q = 0; q < nsg; q++) c += red[0][q];
        for (uint k = 0; k < n; k++) v[k] -= args.steer * c * dir[tid + k * nth];
    }
    if (args.combine || args.steer != 0.0f) for (uint k = 0; k < n; k++) r[tid + k * nth] = v[k];
    float ss = 0.0f;
    for (uint k = 0; k < n; k++) ss += dot(v[k], v[k]);
    ss = simd_sum(ss);
    if (lane == 0) red[1][sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint q = 0; q < nsg; q++) ss += red[1][q];
    const float inv = rsqrt(ss / (float)args.n_embd + args.eps);
    for (uint k = 0; k < n; k++) xn[((uint64_t)tok * args.n_hc + s) * E4 + tid + k * nth] = v[k] * inv * gamma[s * E4 + tid + k * nth];
}

/* Few rows make few tiles, so K is split over n_planes threadgroups as well;
 * lo keeps their partial sums.  The inject sums go out as the norm kernels
 * leave them, partials of [hc * chunks] that the combine adds up. */
kernel void kernel_qwen4_few_hc_down(
        constant ds4_metal_args_qwen4_few_hc & args,
        device const uchar *w,       /* [n_rank + n_inject] rows */
        device const float *xn,      /* [T][hc*E] */
        device float       *lo,      /* [n_planes][T][n_rank] */
        device float       *inj,     /* [T][hc*chunks][n_inject] */
        threadgroup float  *parts [[threadgroup(0)]],   /* [nsg][8][32] */
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg  [[threads_per_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint plane = tgpig.x % args.n_planes, row0 = tgpig.x / args.n_planes * 32u, nsg = ntg.x / 32u, T = args.n_tokens;
    const uint rows = args.n_rank + args.n_inject, in_dim = args.n_embd * args.n_hc, row_bytes = in_dim / 32u * 34u;
    if (row0 >= rows) return;
    QWEN4_FEW_COORD
    float acc[8];
    qwen4_few_q8_walk(w + (uint64_t)row0 * row_bytes, row_bytes, 8u, rows - row0, in_dim / 32u, plane * nsg + sgitg, args.n_planes * nsg,
                      xn + (uint64_t)min((uint)cy, T - 1u) * in_dim + cx, cx, cy, acc);
    threadgroup float *own = parts + ((uint)sgitg * 8u + cy) * 32u + cx;
QWEN4_FEW_UNROLL
    for (ushort i = 0; i < 8; i++) own[i + 3u * (i & 4u)] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_part = args.n_hc * QWEN4_HC_CHUNKS;
    for (uint e = (uint)sgitg * 32u + lane; e < T * 32u; e += ntg.x) {
        const uint r = row0 + e % 32u, t = e / 32u;
        if (r >= rows) continue;
        float v = 0.0f;
        for (uint sg = 0; sg < nsg; sg++) v += parts[sg * 256u + e];
        if (r < args.n_rank) lo[(plane * T + t) * args.n_rank + r] = v;
        else for (uint p = plane; p < n_part; p += args.n_planes) inj[(t * n_part + p) * args.n_inject + r - args.n_rank] = p == plane ? v : 0.0f;
    }
}

kernel void kernel_qwen4_few_hc_act(
        constant ds4_metal_args_qwen4_few_hc & args,
        device const float *lo,      /* [n_planes][T][n_rank] */
        device float       *lo_act,  /* [T][n_rank] */
        uint gid [[thread_position_in_grid]]) {
    const uint n = args.n_tokens * args.n_rank;
    if (gid >= n) return;
    float v = 0.0f;
    for (uint p = 0; p < args.n_planes; p++) v += lo[p * n + gid];
    lo_act[gid] = qwen4_silu(v / (float)args.n_hc);
}

/* A tile is eight columns of the output: their rows in each of four streams. */
kernel void kernel_qwen4_few_hc_up_mix(
        constant ds4_metal_args_qwen4_few_hc & args,
        device const uchar *w,       /* [hc*E][n_rank] */
        device const float *lo_act,  /* [T][n_rank] */
        device const float *xn,      /* [T][hc*E] */
        device float       *mixed,   /* [T][E] */
        threadgroup float  *parts [[threadgroup(0)]],   /* [nsg][8][32] */
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg  [[threads_per_threadgroup]],
        ushort lane  [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint e0 = tgpig.x * 8u, nsg = ntg.x / 32u, T = args.n_tokens, row_bytes = args.n_rank / 32u * 34u;
    if (e0 >= args.n_embd) return;
    QWEN4_FEW_COORD
    float acc[8];
    qwen4_few_q8_walk(w + (uint64_t)e0 * row_bytes, row_bytes, args.n_embd, 0xFFFFFFFFu, args.n_rank / 32u, sgitg, nsg,
                      lo_act + (uint64_t)min((uint)cy, T - 1u) * args.n_rank + cx, cx, cy, acc);
    threadgroup float *own = parts + ((uint)sgitg * 8u + cy) * 32u + cx;
QWEN4_FEW_UNROLL
    for (ushort i = 0; i < 8; i++) own[i + 3u * (i & 4u)] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = (uint)sgitg * 32u + lane; e < T * 8u; e += ntg.x) {
        const uint t = e / 8u, d = e % 8u;
        device const float *v = xn + (uint64_t)t * args.n_embd * 4u + e0 + d;
        float sum = 0.0f;
        for (uint s = 0; s < 4u; s++) {
            float u = 0.0f;
            for (uint sg = 0; sg < nsg; sg++) u += parts[(sg * 8u + t) * 32u + s * 8u + d];
            sum += qwen4_sigmoid(u) * v[s * args.n_embd];
        }
        mixed[(uint64_t)t * args.n_embd + e0 + d] = sum * 0.25f;
    }
}

/* Verify rows over their distinct experts (kernel_qwen4_moe_mid_grp's job) with
 * each expert on the kernel that suits its row count.  An expert of more than
 * QWEN4_TILE_ROW_MAX rows runs tensor tiles of 32 weight rows by up to eight
 * token rows, whose time hardly grows with the token rows; the others keep the
 * row passes above, which one or two rows leave close to the plain weight read.
 * Both kinds, and the Q8_0 shared expert, share one dispatch: the list
 * build orders the tensor experts first and counts the threadgroups there is
 * work for; the grid is the most the rows can need, and what lies past the
 * count returns at once. */
#define QWEN4_TILE_ROW_MAX 2u
#define QWEN4_TILE_TOKS 8u
#define QWEN4_TILE_SG 8u          /* simdgroups per threadgroup */
/* Row experts: a threadgroup takes this many stretches of rows, so that fewer
 * stay empty, and the last QWEN4_TILE_SINGLES take one, so that the dispatch
 * after this one waits less for the last to end. */
#define QWEN4_TILE_CHUNKS 4u
#define QWEN4_TILE_SINGLES 64u

struct ds4_metal_args_qwen4_moe_tiles {
    uint32_t n_tokens, n_slots;
    uint32_t in_dim, out_rows;    /* of the dispatch's matrices; the build takes gate/up's */
    uint32_t down_rows;           /* build: rows of the down matrices */
    uint32_t n_total_expert;
    uint32_t has_shared;          /* the shared expert's Q8_0 tiles run ahead of the routed ones */
    uint32_t row_bytes;           /* of the routed rows */
    uint64_t expert_bytes;
};

struct qwen4_moe_tile { int32_t expert; uint32_t first, count; };   /* expert < 0: rows without a route, zeros */

struct qwen4_moe_tile_table {
    uint32_t mid_groups, down_groups;   /* threadgroups with work in the two dispatches */
    uint32_t n_tensor, n;
    int32_t pairs[QWEN4_TILE_TOKS * QWEN4_ROUTER_MAX_USED];         /* token * n_slots + slot, by expert */
    qwen4_moe_tile tiles[QWEN4_TILE_TOKS * QWEN4_ROUTER_MAX_USED];
};

/* Of n stretches, how many whole QWEN4_TILE_CHUNKS come first; the rest go one by one. */
static inline uint qwen4_tile_chunks(uint n) {
    return n > QWEN4_TILE_SINGLES ? (n - QWEN4_TILE_SINGLES) / QWEN4_TILE_CHUNKS : 0u;
}

/* What threadgroup i does, counting the a tiles and then the b whole chunks of
 * row experts: tiles compute more per byte and chunks wait for memory, so the
 * two alternate; the dispatch does not end on tiles, which take longest. */
static inline uint qwen4_tile_order(uint i, uint a, uint b) {
    if (a > b || i >= 2u * a) return i;
    return i / 2u + (i & 1u) * a;
}

/* The table, and the sums of every 16 activations (what the K types' offsets multiply). */
kernel void kernel_qwen4_moe_tiles_build(
        constant ds4_metal_args_qwen4_moe_tiles & args,
        device const int32_t *selected,          /* [T][n_slots] */
        device const float *x,                   /* [T][in_dim] */
        device qwen4_moe_tile_table &table,
        device float *x_sums,                    /* [T][in_dim / 16] */
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    constexpr uint CAP = QWEN4_TILE_TOKS * QWEN4_ROUTER_MAX_USED;
    threadgroup int4 sel[CAP / 4];                       /* -1 without a route, -2 past the last pair */
    threadgroup uchar4 lead_count[CAP / 4];              /* of the pair that comes first for its expert, else 0 */
    const uint n = min(args.n_tokens * args.n_slots, CAP);
    for (uint i = tid; i < args.n_tokens * args.in_dim / 16u; i += ntg.x) {
        device const float4 *v = (device const float4 *)(x + i * 16u);
        x_sums[i] = dot(v[0] + v[1] + v[2] + v[3], float4(1.0f));
    }
    if (tid < CAP) {
        ((threadgroup int *)sel)[tid] = tid >= n ? -2 : (uint)selected[tid] < args.n_total_expert ? selected[tid] : -1;
        ((threadgroup uchar *)lead_count)[tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint words = (n + 3u) / 4u;
    const int own = tid < n ? ((threadgroup int *)sel)[tid] : -3;
    uint count = 0, rank = 0;
    if (tid < n) {
        for (uint w = 0; w < words; w++) {
            const uint4 same = select(uint4(0u), uint4(1u), sel[w] == own);
            count += same.x + same.y + same.z + same.w;
            const uint4 before = select(uint4(0u), same, w * 4u + uint4(0u, 1u, 2u, 3u) < tid);
            rank += before.x + before.y + before.z + before.w;
        }
        if (rank == 0) ((threadgroup uchar *)lead_count)[tid] = (uchar)count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= n) return;
    /* most rows first, then by expert; unrouted pairs last, whatever their number */
    const uint key = own < 0 ? 0u : count;
    uint tile = 0, first = 0, tiles = 0, tensor = 0;
    for (uint w = 0; w < words; w++) {
        const uint4 c = uint4(lead_count[w]), k = select(c, uint4(0u), sel[w] < 0);
        const uint4 one = select(uint4(0u), uint4(1u), c > 0u);
        const bool4 ahead = c > 0u && (k > key || (k == key && sel[w] < own));
        tiles += one.x + one.y + one.z + one.w;
        const uint4 big = select(uint4(0u), uint4(1u), k > QWEN4_TILE_ROW_MAX), at = select(uint4(0u), uint4(1u), ahead), rows = select(uint4(0u), c, ahead);
        tensor += big.x + big.y + big.z + big.w;
        tile += at.x + at.y + at.z + at.w;
        first += rows.x + rows.y + rows.z + rows.w;
    }
    table.pairs[first + rank] = (int32_t)tid;
    if (rank == 0) table.tiles[tile] = qwen4_moe_tile{ own, first, count };
    if (tid == 0) {
        const uint t = tensor + args.has_shared;
        const uint2 r = (tiles - tensor) * uint2(args.out_rows, args.down_rows / 4u) / QWEN4_TILE_SG;   /* stretches */
        table.n_tensor = tensor;
        table.n = tiles;
        table.mid_groups = t * (args.out_rows / 32u) + r.x - qwen4_tile_chunks(r.x) * (QWEN4_TILE_CHUNKS - 1u);
        table.down_groups = t * (args.down_rows / (32u * QWEN4_TILE_SG)) + r.y - qwen4_tile_chunks(r.y) * (QWEN4_TILE_CHUNKS - 1u);
    }
}

/* A row's 16 scale words for one block: scale and offset of its eight groups,
 * for Q6_K the scales of the groups' halves (their offset is 32 codes).  The
 * scales take back the codes' 2^-24 and the activations' 1/64. */
#define QWEN4_TILE_ONE (QWEN4_CODE_ONE * QWEN4_FEW_SHRINK)
#define QWEN4_TILE_SCALES 8u      /* float2 per row */
template <uint TYPE>
static inline void qwen4_tile_load_scales(device const uchar *b, thread float2 (&dst)[QWEN4_TILE_SCALES]) {
    if (TYPE == 14u) {
        const float d = (float)(*(device const half *)(b + 208u)) * QWEN4_TILE_ONE;
        device const packed_char2 *v = (device const packed_char2 *)(b + 192u);
QWEN4_FEW_UNROLL
        for (ushort g = 0; g < 8; g++) dst[g] = d * float2(char2(v[g]));
    } else if (TYPE == 23u) {
        const uint sh = (uint)(*(device const ushort *)(b + 2u)), lo = *(device const uint *)(b + 4u);
        const float d = (float)(*(device const half *)b) * QWEN4_FEW_SHRINK;
QWEN4_FEW_UNROLL
        for (ushort g = 0; g < 8; g++)
            dst[g] = float2(d * ((float)(((lo >> (4 * g)) & 0xFu) | (((sh >> (2 * g)) & 3u) << 4)) - 32.0f), 0.0f);
    } else {
        const uint4 h = *(device const uint4 *)b;
        const float2 d = float2(as_type<half2>(h.x)) * float2(QWEN4_TILE_ONE, 1.0f);
QWEN4_FEW_UNROLL
        for (ushort g = 0; g < 4; g++) {
            const uint a = h.y >> (8 * g), c = h.z >> (8 * g), n = h.w >> (8 * g);
            dst[g] = d * float2((float)(a & 63u), (float)(c & 63u));
            dst[g + 4u] = d * float2((float)((n & 0xFu) | ((a >> 2) & 0x30u)), (float)(((n >> 4) & 0xFu) | ((c >> 2) & 0x30u)));
        }
    }
}

/* A simdgroup's part of a tensor tile: rows w[v] + 0 .. 31 of NW matrices over
 * blocks b0, b0 + step, ... of K.  Operands lie as in kernel_qwen4_few_mm_q8
 * (lane rows cy, cy + 8, ...; four columns from cx), xr is token row cy's
 * activations from column cx on and sr its sums; acc[v] gets the lane's eight
 * sums, columns cx + i and 16 + cx + i of row cy.  Codes go in bare, a group's
 * sums take its scale and offset in fp32. */
template <uint TYPE, uint NW>
static inline void qwen4_tile_walk(
        thread device const uchar * const *w, uint row_bytes, uint n_block, uint b0, uint step,
        device const float *xr, device const float *sr, ushort lane, ushort cx, ushort cy,
        threadgroup float2 *scales, thread float (&acc)[NW][8]) {
    constexpr uint BLOCK = qwen4_grp_block<TYPE>;
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
QWEN4_FEW_UNROLL
    for (ushort v = 0; v < NW; v++)
QWEN4_FEW_UNROLL
        for (ushort i = 0; i < 8; i++) acc[v][i] = 0.0f;
    for (uint ib = b0; ib < n_block; ib += step) {
QWEN4_FEW_UNROLL
        for (ushort v = 0; v < NW; v++) {
            device const uchar *block = w[v] + ib * BLOCK;
            float2 sm[QWEN4_TILE_SCALES];
            qwen4_tile_load_scales<TYPE>(block + lane * row_bytes, sm);
            simdgroup_barrier(mem_flags::mem_threadgroup);   /* the last block's readers are done */
QWEN4_FEW_UNROLL
            for (ushort i = 0; i < QWEN4_TILE_SCALES; i++) scales[i * 32u + lane] = sm[i];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            /* the codes' high bits: a word serves Q5_K's eight groups, four of Q6_K's */
            uint hi[2][4];
            if (TYPE == 13u)
QWEN4_FEW_UNROLL
                for (ushort h = 0; h < 2; h++)
QWEN4_FEW_UNROLL
                    for (ushort j = 0; j < 4; j++) hi[h][j] = *(device const uint *)(block + (cy + 8u * j) * row_bytes + 16u + 16u * h + cx);
            for (ushort p = 0; p < 4; p++) {
                /* 32 bytes hold two groups: the K types' in the nibbles (Q6_K's are two apart),
                 * IQ4_XS's one after the other with their halves in the nibbles */
                uint lo[2][4];
QWEN4_FEW_UNROLL
                for (ushort h = 0; h < 2; h++)
QWEN4_FEW_UNROLL
                    for (ushort j = 0; j < 4; j++) {
                        device const uchar *b = block + (cy + 8u * j) * row_bytes + 16u * h + cx;
                        if (TYPE == 14u) {   /* blocks of 210 bytes: no word is aligned */
                            lo[h][j] = as_type<uint>(ushort2(*(device const packed_ushort2 *)(b + 32u * p)));
                            if ((p & 1u) == 0) hi[h][j] = as_type<uint>(ushort2(*(device const packed_ushort2 *)(b + 128u + 16u * p)));
                        } else {
                            lo[h][j] = *(device const uint *)(b + (TYPE == 23u ? 8u : TYPE == 13u ? 48u : 16u) + 32u * p);
                        }
                    }
QWEN4_FEW_UNROLL
                for (ushort s = 0; s < 2; s++) {
                    const ushort g = TYPE == 14u ? 2 * (p & 2) + (p & 1) + 2 * s : 2 * p + s;
                    const float2 sx = *(device const float2 *)(sr + ib * 16u + 2u * g);
QWEN4_FEW_UNROLL
                    for (ushort h = 0; h < 2; h++) {
                        if (h == 0 || TYPE == 14u)
QWEN4_FEW_UNROLL
                            for (ushort i = 0; i < 16; i++) cc[i] = 0.0f;
                        QWEN4_FEW_SET_LEFT(ca, *(device const float4 *)(xr + ib * 256u + g * 32u + 16u * h))
QWEN4_FEW_UNROLL
                        for (ushort j = 0; j < 4; j++) {
                            half4 q;
                            if (TYPE == 23u) {
                                const uchar4 u = as_type<uchar4>((lo[s][j] >> (4u * h)) & 0x0F0F0F0Fu);
                                q = half4(ds4_metal_kvalues_iq4nl[u.x], ds4_metal_kvalues_iq4nl[u.y], ds4_metal_kvalues_iq4nl[u.z], ds4_metal_kvalues_iq4nl[u.w]);
                            } else {
                                uint c = (lo[h][j] >> (4u * s)) & 0x0F0F0F0Fu;
                                if (TYPE == 13u) c |= ((hi[h][j] >> g) & 0x01010101u) << 4;
                                if (TYPE == 14u) c |= ((hi[h][j] >> (2u * (g & 3u))) & 0x03030303u) << 4;
                                const half2 e = as_type<half2>(c & 0x00FF00FFu), o = as_type<half2>((c >> 8) & 0x00FF00FFu);
                                q = half4(e.x, o.x, e.y, o.y);
                            }
QWEN4_FEW_UNROLL
                            for (ushort i = 0; i < 4; i++) cb[4 * j + i] = q[i];
                        }
                        op.run(ca, cb, cc);
                        if (h == 0 && TYPE != 14u) continue;
                        const float sum = TYPE == 14u ? sx[h] * (32.0f / QWEN4_TILE_ONE) : sx.x + sx.y;
                        threadgroup const float2 *own = scales + g * 32u + cx;
QWEN4_FEW_UNROLL
                        for (ushort i = 0; i < 8; i++) {
                            const ushort e = i + (i & 4);        /* rows cy; their residuals at e + 4 */
                            const float2 q = own[(i & 3) + 4 * (i & 4)];
                            const float dot = cc[e] + cc[e + 4] * (1.0f / QWEN4_FEW_RES);
                            if (TYPE == 14u) { acc[v][i] += q[h] * (dot - sum); continue; }
                            acc[v][i] += q.x * dot;
                            if (TYPE != 23u) acc[v][i] -= q.y * sum;
                        }
                    }
                }
            }
        }
    }
}

/* Rows of a gate/up tile: the simdgroups' (gate, up) sums added, SwiGLU, and
 * the sums of every 16 outputs for the down tiles (NULL: not needed). */
static inline void qwen4_tile_swiglu(threadgroup const float2 *parts, uint row0, ushort lane, ushort sg, device float *out, device float *sums) {
    float2 v = 0.0f;
QWEN4_FEW_UNROLL
    for (ushort s = 0; s < QWEN4_TILE_SG; s++) v += parts[(s * QWEN4_TILE_TOKS + sg) * 32u + lane];
    const float o = qwen4_silu(v.x) * v.y;
    out[row0 + lane] = o;
    if (!sums) return;
    const float s0 = simd_sum(lane < 16 ? o : 0.0f), s1 = simd_sum(lane < 16 ? 0.0f : o);
    if (lane == 0) *(device float2 *)(sums + row0 / 16u) = float2(s0, s1);
}

template <uint TYPE>
kernel void kernel_qwen4_moe_mid_tiles(
        constant ds4_metal_args_qwen4_moe_tiles & args,
        device const char *gate_base, device const char *up_base,
        device const float *x, device float *mid,         /* [T][n_slots][ff_dim] */
        device const qwen4_moe_tile_table &table,
        device const float *x_sums, device float *mid_sums,   /* [T][n_slots][ff_dim / 16], tensor experts only */
        device const char *sh_gate, device const char *sh_up, device float *sh_mid,   /* shared expert, Q8_0; [T][ff_dim] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[QWEN4_TILE_SG * QWEN4_TILE_TOKS * 32];
    threadgroup float2 scales[QWEN4_TILE_SG * QWEN4_TILE_SCALES * 32];
    const uint per = args.out_rows / 32u, n_tensor = table.n_tensor + args.has_shared;
    uint i = tgpig.x;
    if (i >= table.mid_groups) return;
    i = qwen4_tile_order(i, n_tensor * per, qwen4_tile_chunks((table.n - table.n_tensor) * (args.out_rows / QWEN4_TILE_SG)));
    if (i < n_tensor * per) {
        QWEN4_FEW_COORD
        const uint row0 = (i % per) * 32u;
        float acc[2][8];
        if (i < args.has_shared * per) {
            const uint rb = args.in_dim / 32u * 34u;
            device const float *xr = x + min((uint)cy, args.n_tokens - 1u) * args.in_dim + cx;
            qwen4_few_q8_walk((device const uchar *)sh_gate + row0 * rb, rb, 8u, 32u, args.in_dim / 32u, sg, QWEN4_TILE_SG, xr, cx, cy, acc[0]);
            qwen4_few_q8_walk((device const uchar *)sh_up + row0 * rb, rb, 8u, 32u, args.in_dim / 32u, sg, QWEN4_TILE_SG, xr, cx, cy, acc[1]);
        } else {
            device const qwen4_moe_tile &t = table.tiles[i / per - args.has_shared];
            const uint64_t off = (uint64_t)(uint)t.expert * args.expert_bytes + row0 * args.row_bytes;
            const uint tok = (uint)table.pairs[t.first + min((uint)cy, t.count - 1u)] / args.n_slots;
            device const uchar *w[2] = { (device const uchar *)gate_base + off, (device const uchar *)up_base + off };
            qwen4_tile_walk<TYPE, 2>(w, args.row_bytes, args.in_dim / 256u, sg, QWEN4_TILE_SG, x + tok * args.in_dim + cx,
                                     x_sums + tok * (args.in_dim / 16u), lane, cx, cy, scales + sg * QWEN4_TILE_SCALES * 32u, acc);
        }
QWEN4_FEW_UNROLL
        for (ushort k = 0; k < 8; k++) parts[(sg * QWEN4_TILE_TOKS + cy) * 32u + cx + (k & 3) + 4 * (k & 4)] = float2(acc[0][k], acc[1][k]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        /* a simdgroup finishes one token row */
        if (i < args.has_shared * per) {
            if (sg < args.n_tokens) qwen4_tile_swiglu(parts, row0, lane, sg, sh_mid + sg * args.out_rows, nullptr);
        } else {
            device const qwen4_moe_tile &t = table.tiles[i / per - args.has_shared];
            if (sg < t.count) {
                const uint pair = (uint)table.pairs[t.first + sg];
                qwen4_tile_swiglu(parts, row0, lane, sg, mid + pair * args.out_rows, mid_sums + pair * (args.out_rows / 16u));
            }
        }
        return;
    }
    i -= n_tensor * per;
    const uint rows = args.out_rows / QWEN4_TILE_SG, whole = qwen4_tile_chunks((table.n - table.n_tensor) * rows);
    const uint n_chunk = i < whole ? QWEN4_TILE_CHUNKS : 1u, chunk = i < whole ? i * QWEN4_TILE_CHUNKS : i + whole * (QWEN4_TILE_CHUNKS - 1u);
    device const qwen4_moe_tile &t = table.tiles[table.n_tensor + chunk / rows];
    device const int32_t *list = table.pairs + t.first;
    const uint64_t ebase = (uint64_t)(uint)t.expert * args.expert_bytes;
    for (uint c = 0; c < n_chunk; c++) {
        const uint row0 = (chunk % rows + c) * QWEN4_TILE_SG + sg;
        if (t.expert < 0) {
            if (lane == 0) for (uint j = 0; j < t.count; j++) mid[(uint)list[j] * args.out_rows + row0] = 0.0f;
        } else if (t.count == 1u) {
            qwen4_moe_mid_grp_pass<TYPE, 1, 1>(args, gate_base, up_base, x, mid, list, ebase, row0, lane);
        } else {
            qwen4_moe_mid_grp_pass<TYPE, 1, 2>(args, gate_base, up_base, x, mid, list, ebase, row0, lane);
        }
    }
}

template <uint TYPE>
kernel void kernel_qwen4_moe_down_tiles(
        constant ds4_metal_args_qwen4_moe_tiles & args,
        device const char *down_base,
        device const float *mid, device float *part,      /* [T][n_slots][ff_dim], [T][n_slots][out_dim] */
        device const qwen4_moe_tile_table &table, device const float *mid_sums,
        device const char *sh_down, device const float *sh_mid, device float *sh_out,   /* [T][ff_dim], [T][out_dim] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 scales[QWEN4_TILE_SG * QWEN4_TILE_SCALES * 32];
    const uint per = args.out_rows / (32u * QWEN4_TILE_SG), n_tensor = table.n_tensor + args.has_shared;
    uint i = tgpig.x;
    if (i >= table.down_groups) return;
    i = qwen4_tile_order(i, n_tensor * per, qwen4_tile_chunks((table.n - table.n_tensor) * (args.out_rows / (4u * QWEN4_TILE_SG))));
    if (i < n_tensor * per) {
        QWEN4_FEW_COORD
        const uint row0 = ((i % per) * QWEN4_TILE_SG + sg) * 32u;
        float acc[1][8];
        device float *out;
        bool live;
        if (i < args.has_shared * per) {
            const uint rb = args.in_dim / 32u * 34u, tok = min((uint)cy, args.n_tokens - 1u);
            qwen4_few_q8_walk((device const uchar *)sh_down + row0 * rb, rb, 8u, 32u, args.in_dim / 32u, 0u, 1u, sh_mid + tok * args.in_dim + cx, cx, cy, acc[0]);
            out = sh_out + tok * args.out_rows;
            live = cy < args.n_tokens;
        } else {
            device const qwen4_moe_tile &t = table.tiles[i / per - args.has_shared];
            const uint pair = (uint)table.pairs[t.first + min((uint)cy, t.count - 1u)];
            device const uchar *w[1] = { (device const uchar *)down_base + (uint64_t)(uint)t.expert * args.expert_bytes + row0 * args.row_bytes };
            qwen4_tile_walk<TYPE, 1>(w, args.row_bytes, args.in_dim / 256u, 0u, 1u, mid + pair * args.in_dim + cx,
                                     mid_sums + pair * (args.in_dim / 16u), lane, cx, cy, scales + sg * QWEN4_TILE_SCALES * 32u, acc);
            out = part + pair * args.out_rows;
            live = cy < t.count;
        }
        if (!live) return;
QWEN4_FEW_UNROLL
        for (ushort k = 0; k < 8; k++) out[row0 + cx + (k & 3) + 4 * (k & 4)] = acc[0][k];
        return;
    }
    i -= n_tensor * per;
    const uint rows = args.out_rows / (4u * QWEN4_TILE_SG), whole = qwen4_tile_chunks((table.n - table.n_tensor) * rows);
    const uint n_chunk = i < whole ? QWEN4_TILE_CHUNKS : 1u, chunk = i < whole ? i * QWEN4_TILE_CHUNKS : i + whole * (QWEN4_TILE_CHUNKS - 1u);
    device const qwen4_moe_tile &t = table.tiles[table.n_tensor + chunk / rows];
    device const int32_t *list = table.pairs + t.first;
    const uint64_t ebase = (uint64_t)(uint)t.expert * args.expert_bytes;
    for (uint c = 0; c < n_chunk; c++) {
        const uint row0 = ((chunk % rows + c) * QWEN4_TILE_SG + sg) * 4u;
        if (t.expert < 0) {
            if (lane < 4) for (uint j = 0; j < t.count; j++) part[(uint)list[j] * args.out_rows + row0 + lane] = 0.0f;
        } else if (t.count == 1u) {
            qwen4_moe_down_grp_pass<TYPE, 4, 1>(args, down_base, mid, part, list, ebase, row0, lane);
        } else {
            qwen4_moe_down_grp_pass<TYPE, 4, 2>(args, down_base, mid, part, list, ebase, row0, lane);
        }
    }
}

#define QWEN4_TILE_MID_INST(TYPE_, NAME_) \
template [[host_name(NAME_)]] kernel void kernel_qwen4_moe_mid_tiles<TYPE_>(constant ds4_metal_args_qwen4_moe_tiles &, \
        device const char *, device const char *, device const float *, device float *, device const qwen4_moe_tile_table &, \
        device const float *, device float *, device const char *, device const char *, device float *, uint3, ushort, ushort);
#define QWEN4_TILE_DOWN_INST(TYPE_, NAME_) \
template [[host_name(NAME_)]] kernel void kernel_qwen4_moe_down_tiles<TYPE_>(constant ds4_metal_args_qwen4_moe_tiles &, \
        device const char *, device const float *, device float *, device const qwen4_moe_tile_table &, device const float *, \
        device const char *, device const float *, device float *, uint3, ushort, ushort);
QWEN4_TILE_MID_INST(12, "kernel_qwen4_moe_mid_tiles_q4k")
QWEN4_TILE_MID_INST(13, "kernel_qwen4_moe_mid_tiles_q5k")
QWEN4_TILE_MID_INST(14, "kernel_qwen4_moe_mid_tiles_q6k")
QWEN4_TILE_MID_INST(23, "kernel_qwen4_moe_mid_tiles_iq4xs")
QWEN4_TILE_DOWN_INST(13, "kernel_qwen4_moe_down_tiles_q5k")
QWEN4_TILE_DOWN_INST(14, "kernel_qwen4_moe_down_tiles_q6k")
#undef QWEN4_FEW_COORD
#undef QWEN4_FEW_UNROLL
#endif /* DS4_METAL_HAS_TENSOR */
/* --- prefill: dense tiled GEMM for f32/f16/bf16/q8_0 and GSQ-RCO weights - */

struct ds4_metal_args_qwen4_dense_mm {
    uint32_t n_tokens;
    uint32_t in_dim;
    uint32_t out_rows;
    uint32_t weight_type;   /* 0 f32, 1 f16, 8 q8_0, 30 bf16, or a GSQ-RCO type */
    uint32_t row_bytes;
    /* Number of k-splits.  One (or zero) writes straight to out; more makes
     * each grid slice cover a slice of k and write its own partial plane,
     * which kernel_qwen4_dense_mm_reduce then sums. */
    uint32_t n_split;
    uint32_t pad1;
    uint32_t pad2;
};

#define QWEN4_DM_TOKS 32
#define QWEN4_DM_K 32

/* 8 consecutive weights of row `row` starting at element k0 (k0 % 8 == 0);
 * f32/f16/bf16 rows may end mid-tile (in_dim % 32 != 0), quantized rows
 * (q8_0, the GSQ-RCO types) cannot */
static inline void qwen4_dm_stage8(device const char *row, uint k0, uint k_end, uint type, threadgroup float *dst) {
    if (type == 1) {
        device const half *w = (device const half *)row + k0;
        for (uint i = 0; i < 8; i++) dst[i] = k0 + i < k_end ? (float)w[i] : 0.0f;
    } else if (type == 0) {
        device const float *w = (device const float *)row + k0;
        for (uint i = 0; i < 8; i++) dst[i] = k0 + i < k_end ? w[i] : 0.0f;
    } else if (type == 30) {
        device const ushort *w = (device const ushort *)row + k0;
        for (uint i = 0; i < 8; i++) dst[i] = k0 + i < k_end ? as_type<float>((uint)w[i] << 16) : 0.0f;
    } else {
        qwen4_mm_stage8<float>(row, k0 / 32, (k0 % 32) / 8, type, dst, k_end, false);
    }
}

/* ---------------------------------------------------------------------------
 * Grouped routed-expert GEMM for prefill and verification batches.
 *
 * The scalar pair GEMV reads an expert's weights once per (token, expert)
 * pair.  For T>1 we instead bucket the pairs by expert (four small grouping
 * dispatches), then run 32-row x TOKS-token tiles: the weight tile is staged
 * once and multiplied with every token that routed to that expert.  TOKS is
 * 8 for a verification batch and 32 for prefill. */

struct ds4_metal_args_inkling2_moe_gemm {
    int32_t  in_dim;
    int32_t  out_rows;
    int32_t  n_used;
    int32_t  per_pair;
    int32_t  weight_type;
    int32_t  pad0;
    uint64_t row_bytes;
    uint64_t expert_stride;
};

/* plan layout (int32): counts[128] | offsets[128] | cursor[128] | pad[127] |
 * total_tiles | pad[127] | tilemap[4 * max_tiles].  The tilemap entry is
 * { expert, first_sorted_index, token_count, 0 }. */
/* Same staging, half precision: the tensor tiles run at the half rate. */
static inline void qwen4_dm_stage8_half(device const char *row, uint k0, uint k_end,
                                        uint type, threadgroup half *dst) {
    float t[8];
    if (k0 + 8u <= k_end) {
        qwen4_gsq_deq8(row, k0 / 32u, (k0 % 32u) / 8u, type, t);
    } else {
        for (uint i = 0; i < 8; i++) t[i] = 0.0f;
        if (k0 < k_end) {
            float v[8];
            qwen4_gsq_deq8(row, k0 / 32u, (k0 % 32u) / 8u, type, v);
            for (uint i = 0; i < k_end - k0; i++) t[i] = v[i];
        }
    }
    for (uint i = 0; i < 8; i++) dst[i] = (half) t[i];
}

template <uint TOKS, uint ROWS>
kernel void kernel_inkling2_moe_gemm(
        constant ds4_metal_args_inkling2_moe_gemm & args,
        device const char  *w,       /* [n_expert][out_rows] rows */
        device const float *x,       /* [pairs or tokens][in_dim] */
        device const int   *plan,
        device const int   *sorted,
        device const int   *sorted_x,
        device       float *dst,     /* [n_pairs][out_rows] */
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int total = plan[384];
    if ((int) tgpig.y >= total) return;
    const uint row0 = tgpig.x * ROWS;
    if (row0 >= (uint) args.out_rows) return;
    device const int *tile = plan + INK_MOE_PLAN_TILES + 4 * (int) tgpig.y;
    const int e = tile[0], first = tile[1], count = tile[2];
    if (count <= 0) return;
    const uint ntile = (uint) min((int) TOKS, count);

    /* Each simdgroup owns ROWS/4 rows; every 8-row block keeps its own C tile
     * so the weight tile is staged once for ROWS rows instead of 32. */
    constexpr uint NRB = ROWS / 32u;
    threadgroup half As[ROWS * QWEN4_DM_K];
    threadgroup half Bs[QWEN4_DM_K * TOKS];
    threadgroup float Cs[4][NRB][TOKS / 8][64];
    simdgroup_float8x8 C[NRB][TOKS / 8];
    for (uint rb = 0; rb < NRB; rb++)
        for (uint j = 0; j < TOKS / 8; j++)
            C[rb][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint nk = ((uint) args.in_dim + QWEN4_DM_K - 1u) / QWEN4_DM_K;
    for (uint kb = 0; kb < nk; kb++) {
        for (uint r = tid / 4u; r < ROWS; r += 32u) {
            const uint q = tid % 4u;
            if (row0 + r < (uint) args.out_rows) {
                qwen4_dm_stage8_half(w + (uint64_t) e * args.expert_stride +
                                         (uint64_t)(row0 + r) * args.row_bytes,
                                     kb * QWEN4_DM_K + q * 8u, (uint) args.in_dim,
                                     (uint) args.weight_type,
                                     As + r * QWEN4_DM_K + q * 8u);
            } else {
                for (uint i = 0; i < 8; i++) As[r * QWEN4_DM_K + q * 8 + i] = 0.0f;
            }
        }
        {
            for (uint idx = tid; idx < QWEN4_DM_K * TOKS; idx += 128u) {
                const uint tok = idx % TOKS, k = idx / TOKS;
                float v = 0.0f;
                if (tok < ntile && kb * QWEN4_DM_K + k < (uint) args.in_dim) {
                    const uint xrow = args.per_pair ? (uint) sorted[first + (int) tok]
                                                    : (uint) sorted_x[first + (int) tok];
                    v = x[(uint64_t) xrow * args.in_dim + kb * QWEN4_DM_K + k];
                }
                Bs[k * TOKS + tok] = (half) v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub = 0; sub < QWEN4_DM_K / 8; sub++) {
            simdgroup_half8x8 b;
            for (uint rb = 0; rb < NRB; rb++) {
                simdgroup_half8x8 a;
                simdgroup_load(a, As + (sgitg * (ROWS / 4u) + rb * 8u) * QWEN4_DM_K + sub * 8u,
                               QWEN4_DM_K, 0, false);
                for (uint j = 0; j < TOKS / 8; j++) {
                    simdgroup_load(b, Bs + sub * 8u * TOKS + j * 8u, TOKS, 0, false);
                    simdgroup_multiply_accumulate(C[rb][j], a, b, C[rb][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint rb = 0; rb < NRB; rb++)
        for (uint j = 0; j < TOKS / 8; j++)
            simdgroup_store(C[rb][j], Cs[sgitg][rb][j], 8, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 4u * NRB * (TOKS / 8u) * 64u; idx += 128u) {
        const uint per_sg = NRB * (TOKS / 8u) * 64u;
        const uint sg = idx / per_sg, rem = idx % per_sg;
        const uint rb = rem / ((TOKS / 8u) * 64u), rem2 = rem % ((TOKS / 8u) * 64u);
        const uint j = rem2 / 64u, el = rem2 % 64u;
        const uint r = el / 8u, tok = el % 8u;
        const uint row = row0 + sg * (ROWS / 4u) + rb * 8u + r;
        const uint tt = j * 8u + tok;
        if (row < (uint) args.out_rows && tt < ntile) {
            const uint pair = (uint) sorted[first + (int) tt];
            dst[(uint64_t) pair * args.out_rows + row] = Cs[sg][rb][j][el];
        }
    }
}

#define INK_MOE_GEMM_SIG constant ds4_metal_args_inkling2_moe_gemm &, device const char *, \
    device const float *, device const int *, device const int *, device const int *, device float *, \
    uint3, ushort, ushort
template [[host_name("kernel_inkling2_moe_gemm_t8")]] kernel void kernel_inkling2_moe_gemm<8, 32>(INK_MOE_GEMM_SIG);
template [[host_name("kernel_inkling2_moe_gemm_t32")]] kernel void kernel_inkling2_moe_gemm<32, 32>(INK_MOE_GEMM_SIG);
template [[host_name("kernel_inkling2_moe_gemm_t32r128")]] kernel void kernel_inkling2_moe_gemm<32, 128>(INK_MOE_GEMM_SIG);
#undef INK_MOE_GEMM_SIG

/* out[t][r] = w[r] . x[t] as 32-row x 32-token tiles; weights are read once
 * per 32 tokens.  Grid (rows/32, tokens/32), 128 threads. */
kernel void kernel_qwen4_dense_mm(
        constant ds4_metal_args_qwen4_dense_mm & args,
        device const char  *w,          /* [out_rows] rows */
        device const float *x,          /* [T][in_dim] */
        device float       *out,        /* [T][out_rows] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = tgpig.x * QWEN4_MM_ROWS;
    const uint t0 = tgpig.y * QWEN4_DM_TOKS;
    if (row0 >= args.out_rows || t0 >= args.n_tokens) return;
    threadgroup float As[QWEN4_MM_ROWS * QWEN4_DM_K];
    threadgroup float Bs[QWEN4_DM_K * QWEN4_DM_TOKS];
    threadgroup float Cs[4][4][64];
    simdgroup_float8x8 C[4];
    for (uint j = 0; j < 4; j++) C[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint nk = (args.in_dim + QWEN4_DM_K - 1) / QWEN4_DM_K;
    /* A narrow projection gives this kernel only a handful of threadgroups,
     * each walking every k-block in turn; splitting k spreads that walk over
     * the machine instead. */
    const uint nsplit = args.n_split ? args.n_split : 1u;
    const uint kb_lo = (uint)(((uint64_t)tgpig.z * nk) / nsplit);
    const uint kb_hi = (uint)(((uint64_t)(tgpig.z + 1u) * nk) / nsplit);
    for (uint kb = kb_lo; kb < kb_hi; kb++) {
        {
            const uint r = tid / 4, q = tid % 4;
            if (row0 + r < args.out_rows) {
                qwen4_dm_stage8(w + (uint64_t)(row0 + r) * args.row_bytes, kb * QWEN4_DM_K + q * 8, args.in_dim,
                                args.weight_type, As + r * QWEN4_DM_K + q * 8);
            } else {
                for (uint i = 0; i < 8; i++) As[r * QWEN4_DM_K + q * 8 + i] = 0.0f;
            }
        }
        {
            /* B: 32 k x 32 tokens, thread = (token, 8 k values) */
            const uint tok = tid % QWEN4_DM_TOKS, kq = tid / QWEN4_DM_TOKS;
            const uint t = t0 + tok;
            for (uint i = 0; i < 8; i++) {
                const uint k = kq * 8 + i;
                Bs[k * QWEN4_DM_TOKS + tok] = t < args.n_tokens && kb * QWEN4_DM_K + k < args.in_dim ?
                                              x[(uint64_t)t * args.in_dim + kb * QWEN4_DM_K + k] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub = 0; sub < QWEN4_DM_K / 8; sub++) {
            simdgroup_float8x8 a;
            simdgroup_load(a, As + (sgitg * 8) * QWEN4_DM_K + sub * 8, QWEN4_DM_K, 0, false);
            for (uint j = 0; j < 4; j++) {
                simdgroup_float8x8 b;
                simdgroup_load(b, Bs + sub * 8 * QWEN4_DM_TOKS + j * 8, QWEN4_DM_TOKS, 0, false);
                simdgroup_multiply_accumulate(C[j], a, b, C[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < 4; j++) simdgroup_store(C[j], Cs[sgitg][j], 8, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 4 * 4 * 64; idx += 128) {
        const uint sg = idx / 256, rem = idx % 256, j = rem / 64, el = rem % 64, r = el / 8, tok = el % 8;
        const uint row = row0 + sg * 8 + r;
        const uint t = t0 + j * 8 + tok;
        if (row < args.out_rows && t < args.n_tokens) {
            out[(uint64_t)tgpig.z * args.n_tokens * args.out_rows +
                (uint64_t)t * args.out_rows + row] = Cs[sg][j][el];
        }
    }
}

/* Sum the k-split planes written above. */
kernel void kernel_qwen4_dense_mm_reduce(
        constant ds4_metal_args_qwen4_dense_mm & args,
        device const float *partials,
        device float       *out,
        uint gid [[thread_position_in_grid]]) {
    const uint n = args.n_tokens * args.out_rows;
    if (gid >= n) return;
    const uint nsplit = args.n_split ? args.n_split : 1u;
    float acc = 0.0f;
    for (uint s = 0; s < nsplit; s++) acc += partials[(uint64_t)s * n + gid];
    out[gid] = acc;
}

/* --- decode batch: Q8 GEMM on fp32 simdgroup matrices ------------------- */

#define QWEN4_BMM_ROWS 32   /* weight rows per simdgroup */
#define QWEN4_BMM_K 32      /* k per staging step: one q8_0 block per lane */

/* out[t][r] = w[r] . x[t] for a decode batch of 8 or 16 rows.  Every
 * simdgroup owns 32 weight rows and all the tokens: each lane stages one
 * q8_0 block of its row (the matvec's d * q values, as floats) into the
 * simdgroup's own threadgroup memory, then the rows multiply on fp32
 * simdgroup matrices against token tiles read straight from x.  The weights
 * are read once for the batch and x once per 32 rows; simdgroups never wait
 * on each other.  Grid (rows/128, 1, n_split): a k-split writes its plane of
 * partials for kernel_qwen4_dense_mm_reduce.  The sums are fp32 in another
 * order than the matvec's. */
template <uint NTT>   /* token tiles of 8: 1 or 2 */
kernel void kernel_qwen4_batch_mm_q8(
        constant ds4_metal_args_qwen4_dense_mm & args,
        device const char  *w,          /* [out_rows] q8_0 rows */
        device const float *x,          /* [T][in_dim] */
        device float       *out,        /* [n_split][T][out_rows] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * 4u + sgitg) * QWEN4_BMM_ROWS;
    if (row0 >= args.out_rows) return;
    threadgroup float As[4][QWEN4_BMM_ROWS * QWEN4_BMM_K];
    threadgroup float *A = As[sgitg];
    /* every matrix index below is a compile-time constant: a dynamically
     * indexed simdgroup matrix leaves the registers */
    simdgroup_float8x8 C[4][NTT];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; i++) {
#pragma clang loop unroll(full)
        for (uint j = 0; j < NTT; j++) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    device const char *row = w + (uint64_t)(row0 + tiisg) * args.row_bytes;
    const uint nk = args.in_dim / QWEN4_BMM_K;
    const uint nsplit = args.n_split ? args.n_split : 1u;
    const uint kb_lo = (uint)(((uint64_t)tgpig.z * nk) / nsplit);
    const uint kb_hi = (uint)(((uint64_t)(tgpig.z + 1u) * nk) / nsplit);
    for (uint kb = kb_lo; kb < kb_hi; kb++) {
        {
            device const char *blk = row + (uint64_t)kb * 34u;
            const float d = (float)(*(device const half *)blk);
            device const ushort *qs16 = (device const ushort *)(blk + 2);
            threadgroup float *dst = A + tiisg * QWEN4_BMM_K;
#pragma clang loop unroll(full)
            for (uint i = 0; i < 16; i++) {
                const ushort u = qs16[i];
                dst[2 * i] = ((float)(int8_t)(u & 0xFFu)) * d;
                dst[2 * i + 1] = ((float)(int8_t)(u >> 8)) * d;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint ks = 0; ks < 4; ks++) {
            simdgroup_float8x8 b[NTT];
#pragma clang loop unroll(full)
            for (uint j = 0; j < NTT; j++) {
                simdgroup_load(b[j], x + (uint64_t)(j * 8) * args.in_dim + kb * QWEN4_BMM_K + ks * 8, args.in_dim, 0, true);
            }
#pragma clang loop unroll(full)
            for (uint i = 0; i < 4; i++) {
                simdgroup_float8x8 a;
                simdgroup_load(a, A + (i * 8) * QWEN4_BMM_K + ks * 8, QWEN4_BMM_K, 0, false);
#pragma clang loop unroll(full)
                for (uint j = 0; j < NTT; j++) simdgroup_multiply_accumulate(C[i][j], a, b[j], C[i][j]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *plane = out + (uint64_t)tgpig.z * args.n_tokens * args.out_rows;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; i++) {
#pragma clang loop unroll(full)
        for (uint j = 0; j < NTT; j++) {
            simdgroup_store(C[i][j], plane + (uint64_t)(j * 8) * args.out_rows + row0 + i * 8, args.out_rows, 0, true);
        }
    }
}

#define QWEN4_BATCH_MM_INSTANCE(NTT_) \
template [[host_name("kernel_qwen4_batch_mm_q8_t" #NTT_)]] \
kernel void kernel_qwen4_batch_mm_q8<NTT_>(constant ds4_metal_args_qwen4_dense_mm &, device const char *, \
        device const float *, device float *, uint3, ushort, ushort);
QWEN4_BATCH_MM_INSTANCE(1)
QWEN4_BATCH_MM_INSTANCE(2)

struct ds4_metal_args_qwen4_hc_mix_rows {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t n_rank;
};

/* prefill hc: lo_act = silu(lo/hc) (per token, n_rank) */
kernel void kernel_qwen4_hc_lo_act(
        constant ds4_metal_args_qwen4_hc_mix_rows & args,
        device const float *lo,
        device float       *lo_act,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n_tokens * args.n_rank) return;
    lo_act[gid] = qwen4_silu(lo[gid] / (float)args.n_hc);
}

/* prefill hc: mixed[t][d] = mean_s sigmoid(u[t][s*E+d]) * xn[t][s*E+d] */
kernel void kernel_qwen4_hc_mix_rows(
        constant ds4_metal_args_qwen4_hc_mix_rows & args,
        device const float *u,          /* [T][hc*E] */
        device const float *xn,         /* [T][hc*E] */
        device float       *mixed,      /* [T][E] */
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, t = gid.y;
    if (d >= args.n_embd || t >= args.n_tokens) return;
    const uint64_t base = (uint64_t)t * args.n_embd * args.n_hc;
    float acc = 0.0f;
    for (uint s = 0; s < args.n_hc; s++) acc += qwen4_sigmoid(u[base + s * args.n_embd + d]) * xn[base + s * args.n_embd + d];
    mixed[(uint64_t)t * args.n_embd + d] = acc / (float)args.n_hc;
}

/* Pack dense-GEMV inject dots [T][hc] into the [T][hc*QWEN4_HC_CHUNKS][hc]
 * partial layout read by qwen4_hc_inject_weight (slot 0 holds the dot,
 * remaining slots are zero). Used when hc_*_inject is quantized beyond
 * F16/F32/Q8_0 (e.g. Q5_K in Unsloth Qwen4-35B GGUFs). */
kernel void kernel_qwen4_hc_inj_pack(
        constant ds4_metal_args_qwen4_hc_mix_rows & args,
        device const float *dot,        /* [T][hc] */
        device float       *inj_part,   /* [T][hc*chunks][hc] */
        uint gid [[thread_position_in_grid]]) {
    const uint hc = args.n_hc;
    const uint slots = hc * QWEN4_HC_CHUNKS;
    const uint per_tok = slots * hc;
    const uint total = args.n_tokens * per_tok;
    if (gid >= total) return;
    const uint tok = gid / per_tok;
    const uint rem = gid % per_tok;
    const uint src = rem / hc;
    const uint j = rem % hc;
    inj_part[gid] = (src == 0u) ? dot[(uint64_t)tok * hc + j] : 0.0f;
}

/* --- multi-token prediction input --------------------------------------- */

struct ds4_metal_args_qwen4_mtp_stage {
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t pad0;
    float    eps;
};

/* Rows of the concat input for the fused [W_e | W_h] projection: row 0 is
 * [e/rms(e) * g_e | 0], row 1+s is [0 | R_s/rms(R) * g_h[s]] with one RMS
 * over all hc streams.  One threadgroup per row. */
kernel void kernel_qwen4_mtp_stage(
        constant ds4_metal_args_qwen4_mtp_stage & args,
        device const float *e,          /* [E] next-token embedding */
        device const float *R,          /* [hc*E] pre-mixer streams */
        device const float *g_e,        /* [E] */
        device const float *g_h,        /* [hc*E] */
        device float       *cat,        /* [1+hc][2E] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint row = tgpig.x;
    if (row > args.n_hc) return;
    const uint E = args.n_embd;
    const uint nth = ntg.x;
    const uint nsg = nth / 32;
    threadgroup float red[32];
    const bool emb = row == 0;
    device const float *src = emb ? e : R + (uint64_t)(row - 1u) * E;
    device const float *g = emb ? g_e : g_h + (uint64_t)(row - 1u) * E;
    device const float *rs = emb ? src : R;
    const uint n_red = emb ? E : E * args.n_hc;
    float ss = 0.0f;
    for (uint i = tid; i < n_red; i += nth) ss += rs[i] * rs[i];
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[q];
    const float inv = rsqrt(tot / (float)n_red + args.eps);
    device float *o = cat + (uint64_t)row * 2u * E;
    const uint lo = emb ? 0u : E;
    const uint hi = emb ? E : 0u;
    for (uint i = tid; i < E; i += nth) {
        o[lo + i] = src[i] * inv * g[i];
        o[hi + i] = 0.0f;
    }
}

struct ds4_metal_args_qwen4_mtp_combine {
    uint32_t n_embd;
    uint32_t n_hc;
};

/* R_out[s][d] = proj[0][d] + proj[1+s][d] */
kernel void kernel_qwen4_mtp_combine(
        constant ds4_metal_args_qwen4_mtp_combine & args,
        device const float *proj,       /* [1+hc][E] */
        device float       *R_out,      /* [hc*E] */
        uint gid [[thread_position_in_grid]]) {
    const uint E = args.n_embd;
    if (gid >= E * args.n_hc) return;
    const uint s = gid / E;
    const uint d = gid - s * E;
    R_out[gid] = proj[d] + proj[(uint64_t)(s + 1u) * E + d];
}

/* --- decode-path fusions ------------------------------------------------ */

struct ds4_metal_args_qwen4_gdn_front {
    uint32_t n_tokens;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t head_dim;
    uint32_t conv_kernel;
    uint32_t weight_type;
    uint32_t in_dim;
    uint32_t row_bytes;
    uint32_t snap_tok;     /* copy the conv history after this token into snap_state */
    uint32_t snap2_tok;    /* second snapshot point for 3-row MTP verifies */
    uint32_t pad1;
    uint32_t pad2;
};

/* conv_stream + alpha/beta projections + gdn_prep for a few tokens.  One
 * threadgroup per k-head owns q_h, k_h and the value heads tiled onto it
 * (j % Hk == h): its threads run the conv over those channels, then
 * simdgroups 0/1 normalize q/k and the others take the alpha/beta rows.
 * Tokens are walked in order; the conv history is advanced in place. */
kernel void kernel_qwen4_gdn_front(
        constant ds4_metal_args_qwen4_gdn_front & args,
        device float       *qkv,      /* [T][C] raw in; conv'd, q/k normalized out */
        device float       *state,    /* [K-1][C] */
        device const float *conv_w,   /* [C][K] */
        device const float *mixed,    /* [T][in_dim] */
        device const char  *w_alpha,  /* [Hv] rows */
        device const char  *w_beta,   /* [Hv] rows */
        device const float *ssm_a,    /* [Hv] */
        device const float *dt_bias,  /* [Hv] */
        device float       *ga,       /* [T][Hv] decay out */
        device float       *gb,       /* [T][Hv] beta out */
        device float       *snap_state,
        device float       *snap2_state,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint Hk = args.n_k_head, Hv = args.n_v_head, D = args.head_dim, K = args.conv_kernel;
    if (h >= Hk) return;
    const uint C = 2 * Hk * D + Hv * D;
    const uint per_k = Hv / Hk;
    const uint n_ch = (2 + per_k) * D;
    const uint nth = ntg.x;
    const uint nsg = nth / 32;
    const uint npt = D / 32;
    for (uint tok = 0; tok < args.n_tokens; tok++) {
        device float *row = qkv + (uint64_t)tok * C;
        for (uint cl = tid; cl < n_ch; cl += nth) {
            const uint grp = cl / D, i = cl - grp * D;
            const uint c = (grp == 0 ? h * D : grp == 1 ? Hk * D + h * D : 2 * Hk * D + (h + (grp - 2) * Hk) * D) + i;
            const float raw = row[c];
            float acc = conv_w[c * K + K - 1] * raw;
            for (uint t = 0; t + 1 < K; t++) acc += conv_w[c * K + t] * state[t * C + c];
            for (uint t = 0; t + 2 < K; t++) state[t * C + c] = state[(t + 1) * C + c];
            state[(K - 2) * C + c] = raw;
            row[c] = qwen4_silu(acc);
            if (tok == args.snap_tok) {
                for (uint t = 0; t + 1 < K; t++) snap_state[t * C + c] = state[t * C + c];
            }
            if (tok == args.snap2_tok) {
                for (uint t = 0; t + 1 < K; t++) snap2_state[t * C + c] = state[t * C + c];
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (sgitg < 2) {
            device float *v = row + (sgitg == 0 ? h * D : Hk * D + h * D);
            float ss = 0.0f;
            for (uint r = 0; r < npt; r++) ss += v[tiisg + 32 * r] * v[tiisg + 32 * r];
            ss = simd_sum(ss);
            const float sc = rsqrt(ss + 1e-6f) * (sgitg == 0 ? rsqrt((float)D) : 1.0f);
            for (uint r = 0; r < npt; r++) v[tiisg + 32 * r] *= sc;
        } else {
            device const float *x = mixed + (uint64_t)tok * args.in_dim;
            for (uint rr = (uint)sgitg - 2u; rr < 2 * per_k; rr += nsg - 2u) {
                const uint j = h + (rr / 2) * Hk;
                device const char *wrow = (rr & 1u) ? w_beta : w_alpha;
                const float v = qwen4_row_dot(wrow + (uint64_t)j * args.row_bytes, x, args.weight_type, args.in_dim, tiisg,
                                           qwen4_q2k_trimmed(args.in_dim, args.row_bytes));
                if (tiisg == 0) {
                    if (rr & 1u) gb[(uint64_t)tok * Hv + j] = qwen4_sigmoid(v);
                    else ga[(uint64_t)tok * Hv + j] = exp(ssm_a[j] * qwen4_softplus(v + dt_bias[j]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

/* The predictor needs a token ID, not a CPU copy of the entire vocabulary.
 * First reduce independent 4096-value chunks; then merge their winners.
 * The -1e30 initial score and index-zero fallback match sample_argmax. */
struct qwen4_argmax_args { uint n, finish; };
kernel void kernel_qwen4_argmax(
        constant qwen4_argmax_args &args,
        device const float *logits,
        device uint2 *partials,
        device int *out_idx,
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint begin = args.finish ? 0u : group * 4096u;
    const uint end = args.finish ? args.n : min(begin + 4096u, args.n);
    float best = -1.0e30f;
    uint index = 0;
    for (uint i = begin + tid; i < end; i += 256u) {
        const uint2 p = args.finish ? partials[i] : uint2(as_type<uint>(logits[i]), i);
        if ((p.x & 0x7fffffffu) > 0x7f800000u) continue;
        const float v = as_type<float>(p.x);
        if (v > best || (v == best && p.y < index)) { best = v; index = p.y; }
    }
    float top = simd_max(best);
    uint winner = simd_min(best == top ? index : 0xffffffffu);
    threadgroup float scores[8];
    threadgroup uint indices[8];
    if (!lane) { scores[sg] = top; indices[sg] = winner; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        best = lane < 8u ? scores[lane] : -1.0e30f;
        index = lane < 8u ? indices[lane] : 0u;
        top = simd_max(best);
        winner = simd_min(best == top ? index : 0xffffffffu);
        if (!lane) {
            if (args.finish) out_idx[0] = (int)winner;
            else partials[group] = uint2(as_type<uint>(top), winner);
        }
    }
}

/* Read the old residual and injection buffer; write separate next buffers.
 * Each normalization chunk writes only its own residual slice. */
template <typename W>
kernel void kernel_qwen4_hc_combine_norm(
        constant ds4_metal_args_qwen4_hc_norm & args,
        device const float *R,          /* [T][hc*E] */
        device const float *gamma,      /* [hc*E] */
        device const char  *w_inject,   /* [n_inject][hc*E] */
        device float       *xn,         /* [T][hc*E] */
        device float       *inj_part,   /* [T][hc*chunks][n_inject] */
        device float *next_R, device const float *blk, device const float *old_inj,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x / QWEN4_HC_CHUNKS;
    const uint chunk = tgpig.x % QWEN4_HC_CHUNKS;
    const uint tok = tgpig.y;
    if (s >= args.n_hc || tok >= args.n_tokens) return;
    const uint E = args.n_embd, dim = E * args.n_hc;
    const uint nth = ntg.x, nsg = nth / 32;
    threadgroup float red[5][32];
    device const float *r = R + ((uint64_t)tok * args.n_hc + s) * E;
    device const float *g = gamma + s * E;
    device float *o = xn + ((uint64_t)tok * args.n_hc + s) * E;
    const W w(w_inject);
    const float weight = qwen4_hc_inject_weight(old_inj, args.n_hc, s);
    float ss = 0.0f;
    if ((E & 31u) == 0u) {
        for (uint i = tid * 4u; i < E; i += nth * 4u) {
            const float4 v = (*(device const float4 *)(r + i)) + weight * (*(device const float4 *)(blk + i));
            ss += dot(v, v);
        }
    } else {
        for (uint i = tid; i < E; i += nth) { float v = r[i] + weight * blk[i]; ss += v * v; }
    }
    ss = simd_sum(ss);
    if (tiisg == 0) red[0][sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[0][q];
    const float inv = rsqrt(tot / (float)E + args.eps);
    const uint per = (E + QWEN4_HC_CHUNKS - 1) / QWEN4_HC_CHUNKS;
    const uint i0 = chunk * per, i1 = min(E, i0 + per);
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if ((E & 31u) == 0u) {
        for (uint i = i0 + tid * 4u; i < i1; i += nth * 4u) {
            const float4 combined = (*(device const float4 *)(r + i)) + weight * (*(device const float4 *)(blk + i));
            *(device float4 *)(next_R + s * E + i) = combined;
            const float4 v = combined * inv * (*(device const float4 *)(g + i));
            *(device float4 *)(o + i) = v;
            for (uint j = 0; j < 4; j++) {
                if (j < args.n_inject) acc[j] += dot(w.at4((uint64_t)j * dim + s * E + i), v);
            }
        }
    } else {
        for (uint i = i0 + tid; i < i1; i += nth) {
            const float combined = r[i] + weight * blk[i];
            next_R[s * E + i] = combined;
            const float v = combined * inv * g[i];
            o[i] = v;
            for (uint j = 0; j < 4; j++) {
                if (j < args.n_inject) acc[j] += w.at((uint64_t)j * dim + s * E + i) * v;
            }
        }
    }
    for (uint j = 0; j < 4; j++) {
        if (j >= args.n_inject) break;
        const float a = simd_sum(acc[j]);
        if (tiisg == 0) red[1 + j][sgitg] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < args.n_inject) {
        float a = 0.0f;
        for (uint q = 0; q < nsg; q++) a += red[1 + tid][q];
        inj_part[((uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS + s * QWEN4_HC_CHUNKS + chunk) * args.n_inject + tid] = a;
    }
}

#define QWEN4_HC_COMBINE_NORM_INSTANCE(SUFFIX, W) \
template [[host_name("kernel_qwen4_hc_combine_norm_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_combine_norm<W>(constant ds4_metal_args_qwen4_hc_norm &, device const float *, \
        device const float *, device const char *, device float *, device float *, device float *, device const float *, device const float *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_HC_COMBINE_NORM_INSTANCE(f16, qwen4_w_f16)

/* Disjoint output grids retain the standalone Q8 reduction trees. */
kernel void kernel_qwen4_q8_concat(
    constant ds4_metal_args_mul_mv &a, constant ds4_metal_args_mul_mv &b,
    device const char *wa, device const char *wb, device const char *x,
    device char *oa, device char *ob, threadgroup char *shared [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint first = (a.ne01 + 1) / 2;
    if (group.x < first) kernel_mul_mv_q8_0_f32_impl<2, constant ds4_metal_args_mul_mv &>(a, wa, x, oa, shared, group, lane, sg);
    else { group.x -= first; kernel_mul_mv_q8_0_f32_impl<2, constant ds4_metal_args_mul_mv &>(b, wb, x, ob, shared, group, lane, sg); }
}
