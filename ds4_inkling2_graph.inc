/* Inkling 2 Mini text graph on the ds4 Metal backend.
 *
 * This is the GPU twin of ds4_inkling2_ref.inc: one full-sequence forward
 * that walks prelude 0..5, core 6..17 x3 and postlude 18..23, sharing the 24
 * physical weight sets and keeping the attention-residual bank exactly where
 * the reference does.  It is stateless (the caller supplies the whole token
 * sequence) and therefore recomputes the prefix on every decode step; that is
 * the correctness milestone, incremental KV state comes next.
 */

#ifndef DS4_NO_GPU

/* Load the rank-2 refusal directions: [n_phys][rank][E] f32, rows already
 * scaled by sqrt(s_l).  Rank is derived from the file size. */
static float *inkling2_load_steer(uint32_t *rank_out) {
    if (rank_out) *rank_out = 0;
    const char *path = getenv("DS4_INK_STEER");
    if (!path || !path[0]) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) ds4_die("cannot open the Inkling steering vector");
    if (fseek(f, 0, SEEK_END) != 0) ds4_die("cannot size the steering vector");
    const long sz = ftell(f);
    const long row_bytes = (long)DS4_N_EMBD * sizeof(float);
    if (sz <= 0 || sz % ((long)DS4_N_PHYS_LAYER * row_bytes) != 0) {
        ds4_die("steering vector size is not n_layers * rank * width");
    }
    const uint32_t rank =
        (uint32_t)(sz / ((long)DS4_N_PHYS_LAYER * row_bytes));
    if (rank == 0 || rank > 8) ds4_die("unsupported Inkling steering rank");
    float *steer = xmalloc((size_t)sz);
    rewind(f);
    if (fread(steer, 1, (size_t)sz, f) != (size_t)sz) {
        ds4_die("short read on the Inkling steering vector");
    }
    fclose(f);
    const char *scale_env = getenv("DS4_INK_STEER_SCALE");
    if (scale_env && scale_env[0]) {
        const float scale = strtof(scale_env, NULL);
        if (scale > 0.0f && scale <= 8.0f) {
            for (long i = 0; i < sz / (long)sizeof(float); i++) {
                steer[i] *= scale;
            }
        }
    }
    if (rank_out) *rank_out = rank;
    return steer;
}

#define INK_N_VISIT 48
/* Eight visits (physical 5/11/17/23 over the three passes) keep ctx rows
 * each; the other forty visits are 1024-row sliding-window rings.  At 64K
 * the visit caches are ~4.3 GiB, so the text target is capped at 64K; 1M
 * context needs a different attention scheme and is a separate milestone. */
#define INK_MAX_CONTEXT 65536u

static ds4_gpu_tensor *ink_gpu_alloc_rows(uint64_t rows, uint64_t width);
static ds4_gpu_tensor *ink_gpu_alloc_rows_half(uint64_t rows, uint64_t width);

/* Half KV pays off once the full-attention stream dominates.  The main
 * switch turns on at 8K; the small sliding-window caches join only up to a
 * 16K context, where they still fit beside the full stream.  Explicit
 * DS4_INK_KV_F16=1/0 and DS4_INK_KV_F16_SWA=1/0 override both. */
static int inkling2_kv_f16_choice(uint32_t cap) {
    const char *e = getenv("DS4_INK_KV_F16");
    if (e && e[0]) return e[0] != '0';
    return cap >= 8192u;
}

static int inkling2_kv_f16_swa_choice(uint32_t cap, int on) {
    const char *e = getenv("DS4_INK_KV_F16_SWA");
    if (e && e[0]) return e[0] != '0';
    return on && cap <= 16384u;
}

/* Incremental decode state: one KV cache per visit and 4-row history rings
 * for the four short convolutions (raw K/V, attention output, MoE output). */
typedef struct ink_gpu_ctx ink_gpu_ctx;

typedef struct {
    uint32_t        cap;
    uint32_t        pos;
    int             kv_f16;
    int             kv_f16_swa;
    uint8_t         kv_f16_v[INK_N_VISIT];
    uint32_t        cap_v[INK_N_VISIT];
    ds4_gpu_tensor *kcache[INK_N_VISIT];
    ds4_gpu_tensor *vcache[INK_N_VISIT];
    ds4_gpu_tensor *khist[INK_N_VISIT];
    ds4_gpu_tensor *vhist[INK_N_VISIT];
    ds4_gpu_tensor *ahist[INK_N_VISIT];
    ds4_gpu_tensor *fhist[INK_N_VISIT];
    ink_gpu_ctx    *dec;
} ink_gpu_state;

static uint32_t inkling2_visit_phys(uint32_t visit) {
    return visit < DS4_N_PHYS_LAYER
               ? visit
               : DS4_N_LOOP_START +
                     (visit - DS4_N_PHYS_LAYER) %
                         (DS4_N_LOOP_END - DS4_N_LOOP_START);
}

static void ink_gpu_ctx_free(ink_gpu_ctx *c);

static void inkling2_gpu_state_free(ink_gpu_state *st) {
    if (!st) return;
    ink_gpu_ctx_free(st->dec);
    for (uint32_t v = 0; v < INK_N_VISIT; v++) {
        ds4_gpu_tensor_free(st->kcache[v]);
        ds4_gpu_tensor_free(st->vcache[v]);
        ds4_gpu_tensor_free(st->khist[v]);
        ds4_gpu_tensor_free(st->vhist[v]);
        ds4_gpu_tensor_free(st->ahist[v]);
        ds4_gpu_tensor_free(st->fhist[v]);
    }
    free(st);
}

static ink_gpu_state *inkling2_gpu_state_new(const ds4_weights *w, uint32_t cap) {
    if (!w || cap == 0 ||
        DS4_N_PHYS_LAYER + (DS4_N_LOOP_PASSES - 1) *
                               (DS4_N_LOOP_END - DS4_N_LOOP_START) != INK_N_VISIT) {
        return NULL;
    }
    ink_gpu_state *st = xcalloc(1, sizeof(*st));
    st->cap = cap;
    st->kv_f16 = inkling2_kv_f16_choice(cap);
    st->kv_f16_swa = inkling2_kv_f16_swa_choice(cap, st->kv_f16);
    const uint32_t E = DS4_N_EMBD;
    const uint32_t kv_dim = DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    for (uint32_t v = 0; v < INK_N_VISIT; v++) {
        const uint32_t phys = inkling2_visit_phys(v);
        const int full = w->layer[phys].ink.attn_q_inp_norm != NULL;
        const uint32_t capv = full ? cap
                                  : (cap < DS4_N_SWA ? cap : DS4_N_SWA);
        st->cap_v[v] = capv;
        st->kv_f16_v[v] = (uint8_t) (st->kv_f16 &&
                                     (full || st->kv_f16_swa));
        st->kcache[v] = st->kv_f16_v[v] ? ink_gpu_alloc_rows_half(capv, kv_dim)
                                        : ink_gpu_alloc_rows(capv, kv_dim);
        st->vcache[v] = st->kv_f16_v[v] ? ink_gpu_alloc_rows_half(capv, kv_dim)
                                        : ink_gpu_alloc_rows(capv, kv_dim);
        st->khist[v] = ink_gpu_alloc_rows(8, kv_dim);
        st->vhist[v] = ink_gpu_alloc_rows(8, kv_dim);
        st->ahist[v] = ink_gpu_alloc_rows(8, E);
        st->fhist[v] = ink_gpu_alloc_rows(8, E);
        if (!st->kcache[v] || !st->vcache[v] || !st->khist[v] ||
            !st->vhist[v] || !st->ahist[v] || !st->fhist[v] ||
            !st->ahist[v] || !st->fhist[v]) {
            inkling2_gpu_state_free(st);
            return NULL;
        }
    }
    return st;
}

struct ink_gpu_ctx {
    const ds4_model   *m;
    const ds4_weights *w;
    uint32_t           T;
    uint32_t           E;
    uint32_t           H;
    uint32_t           KV;
    uint32_t           hd;
    uint32_t           q_dim;
    uint32_t           kv_dim;
    uint32_t           rel;
    uint32_t           n_bank;
    uint32_t           prelude_blocks;
    uint32_t           steer_rank;
    uint64_t           bytes_e;
    ds4_gpu_tensor    *x, *prelude, *prev_end, *inp, *norm;
    ds4_gpu_tensor    *ffn_in, *ffn_res, *ffn_out, *conv;
    ds4_gpu_tensor    *qin, *kin, *vin;
    ds4_gpu_tensor    *q, *k, *v, *kc, *vc, *r;
    ds4_gpu_tensor    *attn, *gate, *attnout, *sink;
    ds4_gpu_tensor    *kdyn, *vdyn;
    ds4_gpu_tensor    *states, *mixed, *messages;
    ds4_gpu_tensor    *mixed_plane[4];
    ds4_gpu_tensor    *message_plane[4];
    ds4_gpu_tensor    *ctrl[3];
    ds4_gpu_tensor    *bank[4];
    ds4_gpu_tensor    *tau, *tokens, *dirs, *logits;
    ds4_gpu_tensor    *taps;
    ds4_gpu_tensor    *trace;
    uint32_t           trace_slot;
    uint32_t           pos0;
    int                chunked;
    ds4_gpu_tensor    *swa_k;
    ds4_gpu_tensor    *swa_v;
    ink_gpu_state     *st;
};

static ds4_gpu_tensor *ink_gpu_alloc_rows(uint64_t rows, uint64_t width) {
    if (rows == 0 || width == 0 ||
        rows > UINT64_MAX / width ||
        rows * width > UINT64_MAX / sizeof(float)) {
        return NULL;
    }
    return ds4_gpu_tensor_alloc(rows * width * sizeof(float));
}

static ds4_gpu_tensor *ink_gpu_alloc_rows_half(uint64_t rows, uint64_t width) {
    if (rows == 0 || width == 0 ||
        rows > UINT64_MAX / width ||
        rows * width > UINT64_MAX / sizeof(uint16_t)) {
        return NULL;
    }
    return ds4_gpu_tensor_alloc(rows * width * sizeof(uint16_t));
}

static void ink_gpu_ctx_free(ink_gpu_ctx *c) {
    for (uint32_t i = 0; i < 4; i++) {
        ds4_gpu_tensor_free(c->mixed_plane[i]);
        ds4_gpu_tensor_free(c->message_plane[i]);
        ds4_gpu_tensor_free(c->bank[i]);
    }
    for (uint32_t i = 0; i < 3; i++) ds4_gpu_tensor_free(c->ctrl[i]);
    ds4_gpu_tensor_free(c->logits);
    ds4_gpu_tensor_free(c->taps);
    ds4_gpu_tensor_free(c->trace);
    ds4_gpu_tensor_free(c->dirs);
    ds4_gpu_tensor_free(c->tokens);
    ds4_gpu_tensor_free(c->tau);
    ds4_gpu_tensor_free(c->messages);
    ds4_gpu_tensor_free(c->swa_v);
    ds4_gpu_tensor_free(c->swa_k);
    ds4_gpu_tensor_free(c->mixed);
    ds4_gpu_tensor_free(c->states);
    ds4_gpu_tensor_free(c->vdyn);
    ds4_gpu_tensor_free(c->kdyn);
    ds4_gpu_tensor_free(c->sink);
    ds4_gpu_tensor_free(c->attnout);
    ds4_gpu_tensor_free(c->gate);
    ds4_gpu_tensor_free(c->attn);
    ds4_gpu_tensor_free(c->r);
    ds4_gpu_tensor_free(c->vc);
    ds4_gpu_tensor_free(c->kc);
    ds4_gpu_tensor_free(c->v);
    ds4_gpu_tensor_free(c->k);
    ds4_gpu_tensor_free(c->q);
    ds4_gpu_tensor_free(c->vin);
    ds4_gpu_tensor_free(c->kin);
    ds4_gpu_tensor_free(c->qin);
    ds4_gpu_tensor_free(c->conv);
    ds4_gpu_tensor_free(c->ffn_out);
    ds4_gpu_tensor_free(c->ffn_res);
    ds4_gpu_tensor_free(c->ffn_in);
    ds4_gpu_tensor_free(c->norm);
    ds4_gpu_tensor_free(c->inp);
    ds4_gpu_tensor_free(c->prev_end);
    ds4_gpu_tensor_free(c->prelude);
    ds4_gpu_tensor_free(c->x);
    memset(c, 0, sizeof(*c));
}

/* Build [n][T][E] from n bank planes. */
static int ink_gpu_fill_states(ink_gpu_ctx *c, ds4_gpu_tensor *const *planes,
                               uint32_t n, ds4_gpu_tensor *cur) {
    if (n + 1 > 8) return 0;
    for (uint32_t i = 0; i < n; i++) {
        if (!ds4_gpu_tensor_copy(c->states, (uint64_t)i * c->bytes_e,
                                 planes[i], 0, c->bytes_e)) {
            return 0;
        }
    }
    return ds4_gpu_tensor_copy(c->states, (uint64_t)n * c->bytes_e,
                               cur, 0, c->bytes_e);
}

static void ink_gpu_debug_row(const char *tag, ds4_gpu_tensor *t,
                              uint64_t row, uint64_t width) {
    ds4_gpu_end_commands();
    float *tmp = xmalloc((size_t)width * sizeof(float));
    if (ds4_gpu_tensor_read(t, row * width * sizeof(float), tmp,
                            width * sizeof(float))) {
        double ss = 0.0;
        for (uint64_t i = 0; i < width; i++) ss += (double)tmp[i] * tmp[i];
        fprintf(stderr, "inkgraph %s: %.4f %.4f %.4f | %.4f %.4f %.4f norm %.4f\n",
                tag, tmp[0], tmp[1], tmp[2], tmp[width-3], tmp[width-2],
                tmp[width-1], sqrt(ss));
    }
    free(tmp);
    ds4_gpu_begin_commands();
}

static double g_ink_mm_cpu_ms;
static uint64_t g_ink_mm_cpu_n;

static int ink_gpu_mm(const ds4_model *m, ds4_gpu_tensor *out,
                      const ds4_tensor *w, uint64_t in_dim,
                      uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t T) {
    static int prof = -1;
    if (prof < 0) prof = getenv("DS4_INK_CPU_PROFILE") != NULL;
    /* The GSQ-RCO pack mixes Q4_K/Q5_K/Q6_K/IQ4_XS (attention) and BF16
     * (relation/sink/conv) with the Q8_0 tensors of the earlier packs.  The
     * Qwen4 dense kernels already cover that set: one GEMV for a short
     * batch, the tiled GEMM for prefill. */
    struct timespec t0, t1;
    if (!prof) clock_gettime(CLOCK_MONOTONIC, &t0);
    int rc;
    if (w->type == DS4_TENSOR_Q8_0) {
        rc = ds4_gpu_matmul_q8_0_tensor(out, m->map, m->size,
                                        w->abs_offset, in_dim, out_dim, x, T);
    } else if (w->type == DS4_TENSOR_Q4_K) {
        rc = ds4_gpu_matmul_quant_tensor(out, m->map, m->size, w->abs_offset,
                                         w->type, in_dim, out_dim, x, T);
    } else if (T <= 8u) {
        ds4_gpu_tensor *outs[1] = { out };
        const uint64_t offs[1] = { w->abs_offset };
        const uint32_t types[1] = { w->type };
        const uint32_t rows[1] = { (uint32_t)out_dim };
        rc = ds4_gpu_qwen4_multi_gemv_tensor(x, T, (uint32_t)in_dim, 1,
                                             outs, m->map, m->size,
                                             offs, types, rows);
    } else {
        rc = ds4_gpu_qwen4_dense_mm_tensor(out, x, m->map, m->size,
                                           w->abs_offset, w->type, T,
                                           (uint32_t)in_dim,
                                           (uint32_t)out_dim);
    }
    if (rc == 0) {
        fprintf(stderr, "inkgraph mm failed: %.*s type %u %" PRIu64 "x%" PRIu64 " T %u\n",
                (int)w->name.len, w->name.ptr, w->type, in_dim, out_dim, T);
    }
    if (!prof) return rc;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    g_ink_mm_cpu_ms += (t1.tv_sec - t0.tv_sec) * 1000.0 +
                       (t1.tv_nsec - t0.tv_nsec) / 1e6;
    g_ink_mm_cpu_n++;
    return rc;
}

/* Four same-input projections in one dispatch: the attention q/k/v and the
 * relative-position tensor all read the same normalized rows, and the GSQ
 * multi-GEMV writes up to four outputs per threadgroup. */
static int ink_gpu_mm2(const ds4_model *m,
                       ds4_gpu_tensor *const out[2],
                       const ds4_tensor *const w[2],
                       uint64_t in_dim,
                       const uint64_t out_dim[2],
                       const ds4_gpu_tensor *x, uint32_t T) {
    /* The multi-GEMV only covers batches up to eight rows; a prefill chunk
     * must reach the tiled GEMM or it runs the whole chunk through a
     * row-at-a-time matvec (the q projection was 2.7 s per 2K chunk). */
    if (T > 8u || w[0]->type == DS4_TENSOR_Q8_0 ||
        w[1]->type == DS4_TENSOR_Q8_0) {
        return ink_gpu_mm(m, out[0], w[0], in_dim, out_dim[0], x, T) &&
               ink_gpu_mm(m, out[1], w[1], in_dim, out_dim[1], x, T);
    }
    ds4_gpu_tensor *outs[2] = { out[0], out[1] };
    const uint64_t offs[2] = { w[0]->abs_offset, w[1]->abs_offset };
    const uint32_t types[2] = { w[0]->type, w[1]->type };
    const uint32_t rows[2] = { (uint32_t)out_dim[0], (uint32_t)out_dim[1] };
    return ds4_gpu_qwen4_multi_gemv_tensor(x, T, (uint32_t)in_dim, 2,
                                           outs, m->map, m->size,
                                           offs, types, rows);
}

/* Vocabulary projection, type-aware for the GSQ-RCO output head (Q5_K). */
static int ink_gpu_head(const ds4_model *m, const ds4_tensor *w,
                        ds4_gpu_tensor *logits, const ds4_gpu_tensor *x,
                        uint64_t in_dim, uint32_t T) {
    if (w->type == DS4_TENSOR_Q8_0) {
        return ds4_gpu_matmul_q8_0_tensor(logits, m->map, m->size,
                                          w->abs_offset, in_dim,
                                          DS4_N_VOCAB, x, T);
    }
    if (T <= 8u) {
        ds4_gpu_tensor *outs[1] = { logits };
        const uint64_t offs[1] = { w->abs_offset };
        const uint32_t types[1] = { w->type };
        const uint32_t rows[1] = { DS4_N_VOCAB };
        return ds4_gpu_qwen4_multi_gemv_tensor(x, T, (uint32_t)in_dim, 1,
                                               outs, m->map, m->size,
                                               offs, types, rows);
    }
    return ds4_gpu_qwen4_dense_mm_tensor(logits, x, m->map, m->size,
                                         w->abs_offset, w->type, T,
                                         (uint32_t)in_dim, DS4_N_VOCAB);
}

static float ink_bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Token embedding, type-aware: the Q8_0 packs keep the GPU gather, the
 * GSQ-RCO pack stores BF16 rows and dequantizes the (few) batch rows here. */
static int ink_gpu_embed(const ds4_model *m, const ds4_weights *w,
                         ds4_gpu_tensor *out, const ds4_gpu_tensor *tokens,
                         int token, uint32_t T, uint64_t E) {
    const ds4_tensor *emb = w->token_embd;
    if (!emb) return 0;
    if (emb->type == DS4_TENSOR_Q8_0) {
        return tokens
            ? ds4_gpu_embed_tokens_q8_0_tensor(out, tokens, m->map, m->size,
                                               emb->abs_offset, DS4_N_VOCAB, T, (uint32_t)E)
            : ds4_gpu_embed_token_q8_0_tensor(out, m->map, m->size,
                                              emb->abs_offset, DS4_N_VOCAB,
                                              (uint32_t)token, (uint32_t)E);
    }
    if (emb->type != DS4_TENSOR_BF16 || T == 0 || E == 0) return 0;
    int32_t *ids = xmalloc((size_t)T * sizeof(int32_t));
    if (tokens) {
        if (!ds4_gpu_tensor_read(tokens, 0, ids, (uint64_t)T * sizeof(int32_t))) {
            free(ids);
            return 0;
        }
    } else {
        ids[0] = token;
    }
    const uint16_t *base = (const uint16_t *)((const uint8_t *)m->map + emb->abs_offset);
    float *rows = xmalloc((size_t)T * (size_t)E * sizeof(float));
    int ok = 1;
    for (uint32_t t = 0; ok && t < T; t++) {
        if (ids[t] < 0 || (uint32_t)ids[t] >= DS4_N_VOCAB) {
            ok = 0;
            break;
        }
        const uint16_t *src = base + (uint64_t)(uint32_t)ids[t] * E;
        float *dst = rows + (uint64_t)t * E;
        for (uint64_t i = 0; i < E; i++) dst[i] = ink_bf16_to_f32(src[i]);
    }
    if (ok) ok = ds4_gpu_tensor_write(out, 0, rows,
                                     (uint64_t)T * E * sizeof(float)) != 0;
    free(rows);
    free(ids);
    return ok;
}

enum { INK_TRACE_STAGES = 8 };

static int ink_gpu_trace_copy(ink_gpu_ctx *c, ds4_gpu_tensor *src,
                              uint32_t stage) {
    if (!c->trace) return 1;
    const uint64_t slot = ((uint64_t)c->trace_slot * INK_TRACE_STAGES + stage) *
                          c->bytes_e;
    return ds4_gpu_tensor_copy(c->trace, slot, src, 0, c->bytes_e);
}

static int ink_gpu_layer(ink_gpu_ctx *c, uint32_t phys, uint32_t visit,
                         int full, ds4_gpu_tensor *messages) {
    const int tdbg = getenv("DS4_INK_TRACE_LAYERS") != NULL;
    const ds4_model *m = c->m;
    const ds4_layer_weights *l = &c->w->layer[phys];
    const uint32_t T = c->T, E = c->E, H = c->H, KV = c->KV;
    const uint64_t E64 = E, q_dim = c->q_dim, kv_dim = c->kv_dim;
    const uint64_t rel = c->rel;
    const float eps = DS4_RMS_EPS;
    static int pprof_env = -1;
    if (pprof_env < 0)
        pprof_env = getenv("DS4_METAL_GPU_STAGE_TIMESTAMPS") != NULL;
    const int pprof = pprof_env != 0;

    if (!ds4_gpu_tensor_copy(c->inp, 0, c->x, 0, c->bytes_e)) return 0;
    if (c->taps && (visit == 5 || visit == 23 || visit == 41)) {
        const uint32_t slot = visit == 5 ? 0u : visit == 23 ? 1u : 2u;
        if (!ds4_gpu_tensor_copy(c->taps, (uint64_t)slot * c->bytes_e,
                                 c->inp, 0, c->bytes_e)) {
            return 0;
        }
    }

    ds4_gpu_tensor *inputs[3] = { c->x, c->x, c->x };
    if (l->ink.attn_res_query && c->n_bank > 0) {
        uint32_t nq = (full && l->ink.attn_res_query->ndim == 2 &&
                       l->ink.attn_res_query->dim[1] <= 4)
                          ? (uint32_t)l->ink.attn_res_query->dim[1] : 1;
        if (!ink_gpu_fill_states(c, c->bank, c->n_bank, c->x)) return 0;
        if (!ds4_gpu_inkling2_mix_tensor(
                c->mixed, c->states, m->map, m->size,
                l->ink.attn_res_query->abs_offset, c->n_bank + 1, T, E, nq, eps)) {
            return 0;
        }
        for (uint32_t j = 0; j < 3; j++) {
            inputs[j] = c->mixed_plane[(full && j < nq) ? j : 0];
        }
    }

    if (tdbg && !ink_gpu_trace_copy(c, inputs[0], 0)) return 0;
    if (messages) {
        const uint32_t nctl = full ? 3 : 1;
        for (uint32_t j = 0; j < nctl; j++) {
            const ds4_tensor *down = j == 0 ? l->ink.loop_q_ctrl_down
                                  : j == 1 ? l->ink.loop_k_ctrl_down
                                           : l->ink.loop_v_ctrl_down;
            const ds4_tensor *gain = j == 0 ? l->ink.loop_q_ctrl_gain
                                  : j == 1 ? l->ink.loop_k_ctrl_gain
                                           : l->ink.loop_v_ctrl_gain;
            const ds4_tensor *forget = j == 0 ? l->ink.loop_q_ctrl_forget
                                    : j == 1 ? l->ink.loop_k_ctrl_forget
                                             : l->ink.loop_v_ctrl_forget;
            if (!ds4_gpu_inkling2_control_tensor(
                    c->ctrl[j], inputs[j], c->message_plane[j], m->map, m->size,
                    down->abs_offset, gain->abs_offset, forget->abs_offset,
                    T, E, DS4_N_LOOP_RANK, eps)) {
                return 0;
            }
            inputs[j] = c->ctrl[j];
        }
    }
    if (pprof) (void) ds4_gpu_stage_flush("ink", "pre_ctrl", visit, c->pos0, T);

    if (full) {
        if (!ds4_gpu_rms_norm_weight_rows_tensor(
                c->qin, inputs[0], m->map, m->size,
                l->ink.attn_q_inp_norm->abs_offset, E, T, eps) ||
            !ds4_gpu_rms_norm_weight_rows_tensor(
                c->kin, inputs[1], m->map, m->size,
                l->ink.attn_k_inp_norm->abs_offset, E, T, eps) ||
            !ds4_gpu_rms_norm_weight_rows_tensor(
                c->vin, inputs[2], m->map, m->size,
                l->ink.attn_v_inp_norm->abs_offset, E, T, eps)) {
            return 0;
        }
    } else {
        if (!ds4_gpu_rms_norm_weight_rows_tensor(
                c->qin, inputs[0], m->map, m->size,
                l->attn_norm->abs_offset, E, T, eps) ||
            !ds4_gpu_tensor_copy(c->kin, 0, c->qin, 0, c->bytes_e) ||
            !ds4_gpu_tensor_copy(c->vin, 0, c->qin, 0, c->bytes_e)) {
            return 0;
        }
    }

    const int sdbg = getenv("DS4_INK_STAGE_DEBUG") != NULL;
    if (sdbg) ink_gpu_debug_row("qin", c->qin, 0, E);
    if (tdbg && !ink_gpu_trace_copy(c, c->qin, 1)) return 0;
    {
        ds4_gpu_tensor *qkv_out[2] = { c->q, c->r };
        const ds4_tensor *qkv_w[2] = { l->attn_q, l->ink.attn_rel };
        const uint64_t qkv_dim[2] = { q_dim, rel * H };
        if (!ink_gpu_mm2(m, qkv_out, qkv_w, E64, qkv_dim, c->qin, T) ||
            !ink_gpu_mm(m, c->k, l->attn_k, E64, kv_dim, c->kin, T) ||
            !ink_gpu_mm(m, c->v, l->attn_v, E64, kv_dim, c->vin, T)) {
            return 0;
        }
    }
    if (pprof) (void) ds4_gpu_stage_flush("ink", "qkv", visit, c->pos0, T);
    if (sdbg) {
        ink_gpu_debug_row("q", c->q, 0, q_dim);
        ink_gpu_debug_row("k", c->k, 0, kv_dim);
        ink_gpu_debug_row("r", c->r, 0, rel * H);
    }

    const uint64_t dyn_dim = (uint64_t)DS4_N_SCONV * KV;
    if (full) {
        if (!ink_gpu_mm(m, c->kdyn, l->ink.attn_k_conv_proj, E64, dyn_dim, c->kin, T) ||
            !ink_gpu_mm(m, c->vdyn, l->ink.attn_v_conv_proj, E64, dyn_dim, c->vin, T)) {
            return 0;
        }
    }
    const float dyn_scale = full ? 1.0f / sqrtf((float)(2 * DS4_N_SCONV + 1))
                                 : 1.0f / sqrtf((float)(DS4_N_SCONV + 1));
    ds4_gpu_tensor *khist = (c->chunked && c->st) ? c->st->khist[visit] : NULL;
    ds4_gpu_tensor *vhist = (c->chunked && c->st) ? c->st->vhist[visit] : NULL;
    const uint32_t conv_hist = (c->chunked && c->st) ? 2u : 0u;
    if (!ds4_gpu_inkling2_conv_tensor(
            c->kc, c->k, m->map, m->size, l->ink.attn_k_conv->abs_offset,
            full ? c->kdyn : NULL, T, (uint32_t)kv_dim, DS4_N_SCONV, KV,
            full ? 1u : 0u, khist, c->pos0, conv_hist, dyn_scale, NULL) ||
        !ds4_gpu_inkling2_conv_tensor(
            c->vc, c->v, m->map, m->size, l->ink.attn_v_conv->abs_offset,
            full ? c->vdyn : NULL, T, (uint32_t)kv_dim, DS4_N_SCONV, KV,
            full ? 1u : 0u, vhist, c->pos0, conv_hist, dyn_scale, NULL)) {
        return 0;
    }

    if (tdbg && !ink_gpu_trace_copy(c, c->q, 13)) return 0;
    if (!ds4_gpu_inkling2_clip_tensor(
            c->q, c->q, m->map, m->size, l->ink.attn_q_clip->abs_offset, 1,
            T * H, (uint32_t)c->hd, H, DS4_QK_CLIP, NULL, 0) ||
        !ds4_gpu_inkling2_clip_tensor(
            c->kc, c->kc, m->map, m->size, 0, 0,
            T * KV, (uint32_t)c->hd, KV, DS4_QK_CLIP, NULL, 0) ||
        !ds4_gpu_inkling2_clip_tensor(
            c->r, c->r, m->map, m->size, l->ink.attn_rel_clip->abs_offset, 1,
            T * H, (uint32_t)rel, H, DS4_REL_CLIP, NULL, 0) ||
        !ds4_gpu_head_rms_norm_tensor(c->vc, T, KV, (uint32_t)c->hd, eps)) {
        return 0;
    }

    ds4_gpu_tensor *attn_k = c->kc;
    ds4_gpu_tensor *attn_v = c->vc;
    uint32_t a_pos0 = 0, a_nkv = T, a_cap = T, a_base = 0, a_linear = 0;
    if (c->chunked && c->st) {
        const uint32_t capv = c->st->cap_v[visit];
        if (full) {
            /* Full-attention visits keep every row: write before reading. */
            if (!ds4_gpu_inkling2_ring_store_tensor(
                    c->st->kcache[visit], c->kc, T, (uint32_t)kv_dim, capv,
                    c->pos0, 0, c->st->kv_f16_v[visit]) ||
                !ds4_gpu_inkling2_ring_store_tensor(
                    c->st->vcache[visit], c->vc, T, (uint32_t)kv_dim, capv,
                    c->pos0, 0, c->st->kv_f16_v[visit])) {
                return 0;
            }
            attn_k = c->st->kcache[visit];
            attn_v = c->st->vcache[visit];
            a_pos0 = c->pos0;
            a_nkv = c->pos0 + T;
            a_cap = capv;
        } else {
            /* Sliding-window visits read a linear [base, pos0+T) view built
             * from the ring plus the current chunk, so writing the whole
             * chunk first cannot clobber keys an earlier query still needs. */
            a_base = c->pos0 > DS4_N_SWA - 1
                         ? c->pos0 - (DS4_N_SWA - 1) : 0;
            const uint32_t rows = c->pos0 + T - a_base;
            if (!ds4_gpu_inkling2_gather_tensor(
                    c->swa_k, c->kc, c->st->kcache[visit], rows,
                    (uint32_t)kv_dim, capv, a_base, c->pos0,
                    c->st->kv_f16_v[visit]) ||
                !ds4_gpu_inkling2_gather_tensor(
                    c->swa_v, c->vc, c->st->vcache[visit], rows,
                    (uint32_t)kv_dim, capv, a_base, c->pos0,
                    c->st->kv_f16_v[visit])) {
                return 0;
            }
            attn_k = c->swa_k;
            attn_v = c->swa_v;
            a_pos0 = c->pos0;
            a_nkv = c->pos0 + T;
            a_cap = rows;
            a_linear = 1;
        }
    }

    if (pprof) (void) ds4_gpu_stage_flush("ink", "pre_attn", visit, c->pos0, T);
    if (!ink_gpu_mm(m, c->sink, l->ink.attn_sink_proj, E64, H, c->qin, T)) return 0;

    if (sdbg) {
        ink_gpu_debug_row("sink", c->sink, 0, H);
    }
    if (!ds4_gpu_inkling2_attn_tensor(
            c->attn, c->q, attn_k, attn_v, c->r, c->sink, m->map, m->size,
            l->ink.attn_rel_bias->abs_offset, T, H, KV, (uint32_t)c->hd,
            DS4_N_REL, DS4_N_REL_EXTENT, DS4_N_SWA, full ? 1u : 0u,
            full ? 1u : 0u, DS4_N_LOG_SCALE_FLOOR, a_pos0, a_nkv, a_cap,
            a_base, a_linear, DS4_LOG_SCALE_ALPHA,
            (c->chunked && c->st) ? c->st->kv_f16_v[visit] : 0)) {
        return 0;
    }
    if (pprof) (void) ds4_gpu_stage_flush("ink", "attn", visit, c->pos0, T);
    if (sdbg) ink_gpu_debug_row("attn", c->attn, 0, q_dim);

    if (c->chunked && c->st && !full) {
        if (!ds4_gpu_inkling2_ring_store_tensor(
                c->st->kcache[visit], c->kc, T, (uint32_t)kv_dim,
                c->st->cap_v[visit], c->pos0, 0, c->st->kv_f16_v[visit]) ||
            !ds4_gpu_inkling2_ring_store_tensor(
                c->st->vcache[visit], c->vc, T, (uint32_t)kv_dim,
                c->st->cap_v[visit], c->pos0, 0, c->st->kv_f16_v[visit])) {
            return 0;
        }
    }

    if (!ink_gpu_mm(m, c->gate, l->ink.attn_gate, E64, q_dim, c->qin, T) ||
        !ds4_gpu_inkling2_gate_mul_tensor(c->attn, c->gate, T * (uint32_t)q_dim) ||
        !ink_gpu_mm(m, c->attnout, l->attn_output, q_dim, E64, c->attn, T)) {
        return 0;
    }
    if (pprof) (void) ds4_gpu_stage_flush("ink", "attn_out", visit, c->pos0, T);
    if (sdbg) ink_gpu_debug_row("attnout", c->attnout, 0, E);

    if (c->dirs && c->steer_rank) {
        ds4_gpu_tensor *dirs = ds4_gpu_tensor_view(
                c->dirs, (uint64_t)phys * c->steer_rank * E64 * sizeof(float),
                (uint64_t)c->steer_rank * E64 * sizeof(float));
        if (!dirs) return 0;
        const int ok = ds4_gpu_inkling2_steer_tensor(
                c->attnout, dirs, T, E, c->steer_rank);
        ds4_gpu_tensor_free(dirs);
        if (!ok) return 0;
    }

    if (tdbg && !ink_gpu_trace_copy(c, c->attnout, 2)) return 0;
    ds4_gpu_tensor *ahist = (c->chunked && c->st) ? c->st->ahist[visit] : NULL;
    if (!ds4_gpu_inkling2_conv_tensor(
            c->conv, c->attnout, m->map, m->size,
            l->ink.attn_post_conv->abs_offset, NULL, T, E, DS4_N_SCONV, 0, 0,
            ahist, c->pos0, conv_hist,
            1.0f / sqrtf((float)(DS4_N_SCONV + 1)), NULL)) {
        return 0;
    }

    if ((phys % DS4_N_ATTN_RES_BLOCK) == 0) {
        if (c->n_bank >= 4) return 0;
        if (!ds4_gpu_tensor_copy(c->bank[c->n_bank], 0, c->inp, 0, c->bytes_e)) {
            return 0;
        }
        c->n_bank++;
        if (!ds4_gpu_tensor_copy(c->x, 0, c->conv, 0, c->bytes_e)) return 0;
    } else if (!ds4_gpu_add_tensor(c->x, c->inp, c->conv, (uint32_t)(T * E))) {
        return 0;
    }
    if (pprof) (void) ds4_gpu_stage_flush("ink", "residual", visit, c->pos0, T);

    if (tdbg && !ink_gpu_trace_copy(c, c->x, 3)) return 0;
    if (!ds4_gpu_tensor_copy(c->ffn_res, 0, c->x, 0, c->bytes_e)) return 0;

    if (!ink_gpu_fill_states(c, c->bank, c->n_bank, c->x)) return 0;
    if (!ds4_gpu_inkling2_mix_tensor(
            c->ffn_in, c->states, m->map, m->size,
            l->ink.ffn_res_query->abs_offset, c->n_bank + 1, T, E, 1, eps)) {
        return 0;
    }
    if (pprof) (void) ds4_gpu_stage_flush("ink", "ffn_mix", visit, c->pos0, T);

    ds4_gpu_tensor *ffn_src = c->ffn_in;
    if (messages) {
        if (!ds4_gpu_inkling2_control_tensor(
                c->ctrl[0], c->ffn_in, c->message_plane[3], m->map, m->size,
                l->ink.loop_ffn_ctrl_down->abs_offset,
                l->ink.loop_ffn_ctrl_gain->abs_offset,
                l->ink.loop_ffn_ctrl_forget->abs_offset,
                T, E, DS4_N_LOOP_RANK, eps)) {
            return 0;
        }
        ffn_src = c->ctrl[0];
    }
    if (pprof) (void) ds4_gpu_stage_flush("ink", "ffn_ctrl", visit, c->pos0, T);

    if (tdbg && !ink_gpu_trace_copy(c, ffn_src, 4)) return 0;
    if (!ds4_gpu_rms_norm_weight_rows_tensor(
            c->norm, ffn_src, m->map, m->size, l->ffn_norm->abs_offset,
            E, T, eps)) {
        return 0;
    }
    if (tdbg && !ink_gpu_trace_copy(c, c->norm, 5)) return 0;
    if (pprof) (void) ds4_gpu_stage_flush("ink", "ffn_pre", visit, c->pos0, T);
    if (!ds4_gpu_inkling2_moe_tensor(
            c->ffn_out, c->norm, m->map, m->size,
            l->ffn_gate_inp->abs_offset, l->ffn_exp_probs_b->abs_offset,
            l->ink.ffn_gate_up_exps->abs_offset, l->ffn_down_exps->abs_offset,
            T, E, DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_N_FF_EXP,
            l->ink.ffn_gate_up_exps->type,
            l->ffn_down_exps->type,
            DS4_SITU_BETA, DS4_SITU_LINEAR_BETA, DS4_ROUTE_SCALE)) {
        return 0;
    }
    if (pprof) (void) ds4_gpu_stage_flush("ink", "moe", visit, c->pos0, T);
    if (sdbg) ink_gpu_debug_row("ffnout", c->ffn_out, 0, E);
    if (tdbg && !ink_gpu_trace_copy(c, c->ffn_out, 6)) return 0;
    ds4_gpu_tensor *fhist = (c->chunked && c->st) ? c->st->fhist[visit] : NULL;
    if (!ds4_gpu_inkling2_conv_tensor(
            c->conv, c->ffn_out, m->map, m->size,
            l->ink.ffn_post_conv->abs_offset, NULL, T, E, DS4_N_SCONV, 0, 0,
            fhist, c->pos0, conv_hist,
            1.0f / sqrtf((float)(DS4_N_SCONV + 1)), NULL)) {
        return 0;
    }
    if (!ds4_gpu_add_tensor(c->x, c->ffn_res, c->conv, (uint32_t)(T * E))) {
        return 0;
    }
    if (c->st && c->chunked) {
        ink_gpu_state *st = c->st;
        const uint32_t hist_rows = T < 8 ? T : 8;
        const uint32_t hist0 = c->pos0 + T - hist_rows;
        const uint32_t src0 = T - hist_rows;
        if (!ds4_gpu_inkling2_ring_store_tensor(
                st->khist[visit], c->k, hist_rows, (uint32_t)kv_dim, 8,
                hist0, src0, 0) ||
            !ds4_gpu_inkling2_ring_store_tensor(
                st->vhist[visit], c->v, hist_rows, (uint32_t)kv_dim, 8,
                hist0, src0, 0) ||
            !ds4_gpu_inkling2_ring_store_tensor(
                st->ahist[visit], c->attnout, hist_rows, E, 8, hist0, src0, 0) ||
            !ds4_gpu_inkling2_ring_store_tensor(
                st->fhist[visit], c->ffn_out, hist_rows, E, 8, hist0, src0, 0)) {
            return 0;
        }
    }
    if (pprof) (void) ds4_gpu_stage_flush("ink", "ffn_done", visit, c->pos0, T);
    if (tdbg) {
        if (!ink_gpu_trace_copy(c, c->x, 7)) return 0;
        c->trace_slot++;
    }
    return 1;
}

static int inkling2_gpu_forward_chunk(const ds4_model *m, const ds4_weights *w,
                                      const int *tokens, int T, float *logits,
                                      const float *steer, uint32_t steer_rank,
                                      ink_gpu_state *st, uint32_t pos0,
                                      int write_logits, float *all_logits,
                                      float *taps_out) {
    if (!m || !w || !tokens || T <= 0 || (write_logits && !logits) || !st) {
        return 1;
    }
    if (pos0 + (uint32_t)T > st->cap) return 1;

    ink_gpu_ctx c;
    memset(&c, 0, sizeof(c));
    c.m = m;
    c.w = w;
    c.T = (uint32_t)T;
    c.pos0 = pos0;
    c.chunked = 1;
    c.E = DS4_N_EMBD;
    c.H = DS4_N_HEAD;
    c.KV = DS4_N_HEAD_KV;
    c.hd = DS4_N_HEAD_DIM;
    c.q_dim = DS4_N_HEAD * DS4_N_HEAD_DIM;
    c.kv_dim = DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    c.rel = DS4_N_REL;
    c.steer_rank = steer_rank;
    c.bytes_e = (uint64_t)T * c.E * sizeof(float);
    c.st = st;

    const uint64_t rel_dim = (uint64_t)c.rel * c.H;
    c.x = ink_gpu_alloc_rows(T, c.E);
    c.prelude = ink_gpu_alloc_rows(T, c.E);
    c.prev_end = ink_gpu_alloc_rows(T, c.E);
    c.inp = ink_gpu_alloc_rows(T, c.E);
    c.norm = ink_gpu_alloc_rows(T, c.E);
    c.ffn_in = ink_gpu_alloc_rows(T, c.E);
    c.ffn_res = ink_gpu_alloc_rows(T, c.E);
    c.ffn_out = ink_gpu_alloc_rows(T, c.E);
    c.conv = ink_gpu_alloc_rows(T, c.E);
    c.qin = ink_gpu_alloc_rows(T, c.E);
    c.kin = ink_gpu_alloc_rows(T, c.E);
    c.vin = ink_gpu_alloc_rows(T, c.E);
    c.q = ink_gpu_alloc_rows(T, c.q_dim);
    c.k = ink_gpu_alloc_rows(T, c.kv_dim);
    c.v = ink_gpu_alloc_rows(T, c.kv_dim);
    c.kc = ink_gpu_alloc_rows(T, c.kv_dim);
    c.vc = ink_gpu_alloc_rows(T, c.kv_dim);
    c.r = ink_gpu_alloc_rows(T, rel_dim);
    c.attn = ink_gpu_alloc_rows(T, c.q_dim);
    c.gate = ink_gpu_alloc_rows(T, c.q_dim);
    c.attnout = ink_gpu_alloc_rows(T, c.E);
    c.sink = ink_gpu_alloc_rows(T, c.H);
    c.kdyn = ink_gpu_alloc_rows(T, (uint64_t)DS4_N_SCONV * c.KV);
    c.vdyn = ink_gpu_alloc_rows(T, (uint64_t)DS4_N_SCONV * c.KV);
    c.swa_k = ink_gpu_alloc_rows((uint64_t)T + DS4_N_SWA - 1, c.kv_dim);
    c.swa_v = ink_gpu_alloc_rows((uint64_t)T + DS4_N_SWA - 1, c.kv_dim);
    c.states = ink_gpu_alloc_rows((uint64_t)8 * T, c.E);
    c.mixed = ink_gpu_alloc_rows((uint64_t)4 * T, c.E);
    c.messages = ink_gpu_alloc_rows((uint64_t)4 * T, c.E);
    for (uint32_t i = 0; i < 4; i++) {
        c.bank[i] = ink_gpu_alloc_rows(T, c.E);
        c.mixed_plane[i] = ds4_gpu_tensor_view(
                c.mixed, (uint64_t)i * c.bytes_e, c.bytes_e);
        c.message_plane[i] = ds4_gpu_tensor_view(
                c.messages, (uint64_t)i * c.bytes_e, c.bytes_e);
    }
    for (uint32_t i = 0; i < 3; i++) c.ctrl[i] = ink_gpu_alloc_rows(T, c.E);
    c.tau = ink_gpu_alloc_rows(T, 1);
    c.tokens = ds4_gpu_tensor_alloc((uint64_t)T * sizeof(int32_t));
    c.logits = ds4_gpu_tensor_alloc(
            (uint64_t)(all_logits ? T : 1) * DS4_N_VOCAB * sizeof(float));
    if (taps_out) {
        c.taps = ink_gpu_alloc_rows((uint64_t)4 * T, c.E);
    }
    const int trace_layers = getenv("DS4_INK_TRACE_LAYERS") != NULL;
    if (trace_layers) {
        c.trace = ds4_gpu_tensor_alloc((uint64_t)64 * INK_TRACE_STAGES *
                                       c.bytes_e);
    }
    if (steer && steer_rank) {
        c.dirs = ds4_gpu_tensor_alloc(
                (uint64_t)DS4_N_PHYS_LAYER * steer_rank * c.E * sizeof(float));
    }

    const ds4_gpu_tensor *all[] = {
        c.x, c.prelude, c.prev_end, c.inp, c.norm, c.ffn_in, c.ffn_res,
        c.ffn_out, c.conv, c.qin, c.kin, c.vin, c.q, c.k, c.v, c.kc, c.vc,
        c.r, c.attn, c.gate, c.attnout, c.sink, c.kdyn, c.vdyn, c.swa_k,
        c.swa_v, c.states, c.mixed, c.messages, c.bank[0], c.bank[1],
        c.bank[2], c.bank[3],
        c.ctrl[0], c.ctrl[1], c.ctrl[2], c.tau, c.tokens, c.logits,
    };
    for (uint32_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
        if (!all[i]) {
            ink_gpu_ctx_free(&c);
            return 1;
        }
    }
    if (taps_out && !c.taps) {
        ink_gpu_ctx_free(&c);
        return 1;
    }
    if ((steer && steer_rank) && !c.dirs) {
        ink_gpu_ctx_free(&c);
        return 1;
    }

    if (!ds4_gpu_tensor_write(c.tokens, 0, tokens, (uint64_t)T * sizeof(int32_t))) {
        ink_gpu_ctx_free(&c);
        return 1;
    }
    float *tau_host = xmalloc((size_t)T * sizeof(float));
    for (int t = 0; t < T; t++) {
        tau_host[t] = 1.0f + DS4_LOG_SCALE_ALPHA *
                      logf(fmaxf(1.0f, (float)(pos0 + (uint32_t)t + 1) /
                                       (float)DS4_N_LOG_SCALE_FLOOR));
    }
    const int tau_ok = ds4_gpu_tensor_write(c.tau, 0, tau_host,
                                            (uint64_t)T * sizeof(float));
    free(tau_host);
    if (!tau_ok) {
        ink_gpu_ctx_free(&c);
        return 1;
    }
    if (c.dirs &&
        !ds4_gpu_tensor_write(c.dirs, 0, steer,
                              (uint64_t)DS4_N_PHYS_LAYER * steer_rank *
                              c.E * sizeof(float))) {
        ink_gpu_ctx_free(&c);
        return 1;
    }

    if (!ds4_gpu_begin_commands()) {
        ink_gpu_ctx_free(&c);
        return 1;
    }
    const int dbg = getenv("DS4_INK_GRAPH_DEBUG") != NULL;
    const int prog = getenv("DS4_INK_GRAPH_PROGRESS") != NULL;
    if (prog) fprintf(stderr, "inkprog alloc ok T %d\n", T);

    int ok = ink_gpu_embed(m, w, c.x, c.tokens, 0, (uint32_t)T, c.E);
    if (ok && w->token_norm) {
        ok = ds4_gpu_rms_norm_weight_rows_tensor(
                c.x, c.x, m->map, m->size, w->token_norm->abs_offset,
                c.E, (uint32_t)T, DS4_RMS_EPS);
    }

    if (prog) fprintf(stderr, "inkprog embd ok %d\n", ok);
    if (dbg && ok) ink_gpu_debug_row("embd", c.x, (uint64_t)T - 1, c.E);
    for (uint32_t il = 0; ok && il < DS4_N_LOOP_START; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        ok = ink_gpu_layer(&c, il, il, l->ink.attn_q_inp_norm != NULL, NULL);
    }
    if (prog) fprintf(stderr, "inkprog prelude ok %d\n", ok);
    if (dbg && ok) ink_gpu_debug_row("prelude", c.x, (uint64_t)T - 1, c.E);
    if (ok && !ds4_gpu_tensor_copy(c.prelude, 0, c.x, 0, c.bytes_e)) ok = 0;
    c.prelude_blocks = c.n_bank;

    for (uint32_t pass = 0; ok && pass < DS4_N_LOOP_PASSES; pass++) {
        ds4_gpu_tensor *msg_bank[8];
        uint32_t msg_n = 0;
        if (pass > 0) {
            for (uint32_t b = c.prelude_blocks + 1; b < c.n_bank; b++) {
                if (msg_n >= 8) { ok = 0; break; }
                msg_bank[msg_n++] = c.bank[b];
            }
            if (ok && !ds4_gpu_tensor_copy(c.x, 0, c.prelude, 0, c.bytes_e)) {
                ok = 0;
            }
            c.n_bank = c.prelude_blocks;
        }
        for (uint32_t ip = DS4_N_LOOP_START; ok && ip < DS4_N_LOOP_END; ip++) {
            const ds4_layer_weights *l = &w->layer[ip];
            if (pass > 0) {
                if (!ink_gpu_fill_states(&c, msg_bank, msg_n, c.prev_end)) {
                    ok = 0;
                    break;
                }
                if (!ds4_gpu_inkling2_mix_tensor(
                        c.messages, c.states, m->map, m->size,
                        l->ink.loop_msg_query->abs_offset, msg_n + 1,
                        (uint32_t)T, c.E, 4, DS4_RMS_EPS)) {
                    ok = 0;
                    break;
                }
            }
            const uint32_t visit =
                pass == 0 ? ip
                          : DS4_N_PHYS_LAYER +
                                (pass - 1) * (DS4_N_LOOP_END - DS4_N_LOOP_START) +
                                (ip - DS4_N_LOOP_START);
            ok = ink_gpu_layer(&c, ip, visit, l->ink.attn_q_inp_norm != NULL,
                               pass > 0 ? c.messages : NULL);
        }
        if (prog) fprintf(stderr, "inkprog pass %u ok %d\n", pass, ok);
        if (dbg && ok) ink_gpu_debug_row(pass == 0 ? "pass0" : pass == 1 ? "pass1" : "pass2", c.x, (uint64_t)T - 1, c.E);
        if (ok && !ds4_gpu_tensor_copy(c.prev_end, 0, c.x, 0, c.bytes_e)) ok = 0;
    }

    for (uint32_t il = DS4_N_LOOP_END; ok && il < DS4_N_PHYS_LAYER; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        ok = ink_gpu_layer(&c, il, il, l->ink.attn_q_inp_norm != NULL, NULL);
        if (dbg && ok) {
            char tag[16];
            snprintf(tag, sizeof(tag), "post%u", il);
            ink_gpu_debug_row(tag, c.x, (uint64_t)T - 1, c.E);
        }
    }

    if (ok && !ink_gpu_fill_states(&c, c.bank, c.n_bank, c.x)) ok = 0;
    if (ok && !ds4_gpu_inkling2_mix_tensor(
            c.ffn_in, c.states, m->map, m->size,
            w->output_res_query->abs_offset, c.n_bank + 1, (uint32_t)T, c.E,
            1, DS4_RMS_EPS)) {
        ok = 0;
    }
    if (ok && !ds4_gpu_rms_norm_weight_rows_tensor(
            c.norm, c.ffn_in, m->map, m->size, w->output_norm->abs_offset,
            c.E, (uint32_t)T, DS4_RMS_EPS)) {
        ok = 0;
    }
    if (prog) fprintf(stderr, "inkprog postlude ok %d\n", ok);
    if (dbg && ok) ink_gpu_debug_row("outmix", c.ffn_in, (uint64_t)T - 1, c.E);
    if (dbg && ok) ink_gpu_debug_row("outnorm", c.norm, (uint64_t)T - 1, c.E);
    if (ok && c.taps && !ds4_gpu_tensor_copy(
            c.taps, (uint64_t) 3 * c.bytes_e, c.norm, 0, c.bytes_e)) {
        ok = 0;
    }
    ds4_gpu_tensor *last = NULL;
    if (ok && all_logits) {
        if (!ink_gpu_head(m, w->output, c.logits, c.norm, c.E, T)) {
            ok = 0;
        }
    } else if (ok && write_logits) {
        last = ds4_gpu_tensor_view(c.norm,
                (uint64_t)(T - 1) * c.E * sizeof(float),
                (uint64_t)c.E * sizeof(float));
        if (!last || !ink_gpu_head(m, w->output, c.logits, last, c.E, 1)) {
            ok = 0;
        }
    }
    ds4_gpu_tensor_free(last);

    if (prog) fprintf(stderr, "inkprog encoded ok %d\n", ok);
    if (dbg) fprintf(stderr, "inkgraph: encoded ok %d T %u n_bank %u\n", ok, c.T, c.n_bank);
    if (ds4_gpu_end_commands() == 0) ok = 0;
    if (getenv("DS4_METAL_GPU_STAGE_TIMESTAMPS")) {
        (void) ds4_gpu_synchronize();
        ds4_gpu_stage_report("ink_prefill", c.pos0, T);
    }

    if (ok && write_logits) {
        ok = ds4_gpu_tensor_read(c.logits, 0, logits,
                                 (uint64_t)DS4_N_VOCAB * sizeof(float)) != 0;
    }
    if (ok && all_logits) {
        ok = ds4_gpu_tensor_read(
                c.logits, 0, all_logits,
                (uint64_t) T * DS4_N_VOCAB * sizeof(float)) != 0;
        if (ok && DS4_LOGIT_SOFTCAP != 0.0f) {
            const float cap = DS4_LOGIT_SOFTCAP;
            for (uint64_t i = 0; i < (uint64_t) T * DS4_N_VOCAB; i++) {
                all_logits[i] = cap * tanhf(all_logits[i] / cap);
            }
        }
    }
    if (ok && taps_out) {
        ok = ds4_gpu_tensor_read(
                c.taps, 0, taps_out,
                (uint64_t) 4 * T * c.E * sizeof(float)) != 0;
    }
    if (dbg && ok && write_logits) {
        int bi = 0;
        for (uint32_t i = 1; i < DS4_N_VOCAB; i++) if (logits[i] > logits[bi]) bi = (int)i;
        fprintf(stderr, "inkgraph: logits %.4f %.4f %.4f argmax %d %.4f\n",
                logits[0], logits[1], logits[2], bi, logits[bi]);
    }
    if (getenv("DS4_INK_GRAPH_SUMMARY") && ok && write_logits) {
        int bi = 0;
        double ss = 0.0;
        for (uint32_t i = 0; i < DS4_N_VOCAB; i++) {
            if (logits[i] > logits[bi]) bi = (int)i;
            ss += (double)logits[i] * logits[i];
        }
        fprintf(stderr, "inkgraph T %u argmax %d %.4f norm %.6f\n",
                c.T, bi, logits[bi], sqrt(ss));
    }
    if (trace_layers) {
        float *row = xmalloc((size_t)c.E * sizeof(float));
        for (uint32_t s = 0; s < c.trace_slot; s++) {
            for (uint32_t st = 0; st < INK_TRACE_STAGES; st++) {
                double ss = 0.0;
                int nan = 0;
                if (!ds4_gpu_tensor_read(
                        c.trace,
                        ((uint64_t)s * INK_TRACE_STAGES + st) * c.bytes_e +
                        (uint64_t)(T - 1) * c.E * sizeof(float),
                        row, (uint64_t)c.E * sizeof(float))) {
                    continue;
                }
                for (uint32_t i = 0; i < c.E; i++) {
                    if (isnan(row[i])) nan++;
                    else ss += (double)row[i] * row[i];
                }
                if (nan || !isfinite(ss) ||
                    getenv("DS4_INK_TRACE_DUMP")) {
                    const char *label = getenv("DS4_INK_TRACE_LABEL");
                    fprintf(stderr, "inktrace %s slot %u stage %u nan %d norm %.4f f0 %.4f f1 %.4f\n",
                            label ? label : "prefill", s, st, nan,
                            nan ? 0.0 : sqrt(ss), row[0], row[1]);
                }
            }
        }
        free(row);
    }
    if (ok && write_logits && DS4_LOGIT_SOFTCAP != 0.0f) {
        const float cap = DS4_LOGIT_SOFTCAP;
        for (uint32_t i = 0; i < DS4_N_VOCAB; i++) {
            logits[i] = cap * tanhf(logits[i] / cap);
        }
    }

    ink_gpu_ctx_free(&c);
    return ok ? 0 : 1;
}

/* Chunked prefill: run the full 48-visit graph over sub-sequences of
 * DS4_INK_PREFILL_CHUNK tokens.  Every chunk reads/writes the per-visit KV
 * caches and conv history rings, so the transient scratch is chunk-sized
 * instead of T-sized while the state after the last chunk is identical. */
static int inkling2_gpu_forward_from(const ds4_model *m, const ds4_weights *w,
                                     const int *tokens, int T, float *logits,
                                     const float *steer, uint32_t steer_rank,
                                     ink_gpu_state *st, uint32_t start) {
    if (!m || !w || !tokens || T <= 0 || !logits || !st) return 1;
    if (start + (uint32_t)T > INK_MAX_CONTEXT || start + (uint32_t)T > st->cap ||
        st->pos != start) {
        return 1;
    }
    if (!ds4_gpu_tensor_api_available()) return 1;

    uint32_t chunk = 2048;
    const char *chunk_env = getenv("DS4_INK_PREFILL_CHUNK");
    if (chunk_env && chunk_env[0]) {
        const long v = strtol(chunk_env, NULL, 10);
        if (v > 0 && v <= 65536) chunk = (uint32_t)v;
    }
    if (chunk > (uint32_t)T) chunk = (uint32_t)T;
    /* Balance the chunks so the last one is never a tiny tail: the dense
     * matmul path rounds differently for very small token counts, and a
     * one-token tail would move every logit a little. */
    if ((uint32_t)T > chunk) {
        /* The dense matmul path changes shape below ~16 tokens; keep the
         * balanced tail at 32+ so chunking does not perturb the logits. */
        if (chunk < 64) chunk = 64;
        const uint32_t nchunks = ((uint32_t)T + chunk - 1) / chunk;
        chunk = ((uint32_t)T + nchunks - 1) / nchunks;
    }

    const int progress = getenv("DS4_INK_GRAPH_PROGRESS") != NULL;
    int rc = 0;
    for (uint32_t off = 0; off < (uint32_t)T && rc == 0; off += chunk) {
        const uint32_t tc = (uint32_t)T - off < chunk
                                ? (uint32_t)T - off : chunk;
        const int last = off + tc == (uint32_t)T;
        if (progress) {
            fprintf(stderr, "inkchunk start %u len %u of %d (%.1f%%)\n",
                    start + off, tc, T,
                    100.0 * (double)(off + tc) / (double)T);
        }
        rc = inkling2_gpu_forward_chunk(
                m, w, tokens + off, (int)tc, last ? logits : NULL,
                steer, steer_rank, st, start + off, last, NULL, NULL);
    }
    if (rc == 0) st->pos = start + (uint32_t)T;
    return rc;
}

static int inkling2_gpu_forward(const ds4_model *m, const ds4_weights *w,
                                const int *tokens, int T, float *logits,
                                const float *steer, uint32_t steer_rank,
                                ink_gpu_state *st) {
    if (!m || !w || !tokens || T <= 0 || !logits) return 1;
    if ((uint32_t)T > INK_MAX_CONTEXT) return 1;

    ink_gpu_state *tmp = NULL;
    if (!st) {
        tmp = inkling2_gpu_state_new(w, (uint32_t)T);
        if (!tmp) return 1;
        st = tmp;
    } else if (st->pos != 0 || (uint32_t)T > st->cap) {
        return 1;
    }
    const int rc = inkling2_gpu_forward_from(m, w, tokens, T, logits, steer,
                                             steer_rank, st, 0);
    inkling2_gpu_state_free(tmp);
    return rc;
}

/* Continue an existing prefill from st->pos (session sync suffix). */
static int inkling2_gpu_forward_suffix(const ds4_model *m, const ds4_weights *w,
                                       const int *tokens, int T, float *logits,
                                       const float *steer, uint32_t steer_rank,
                                       ink_gpu_state *st) {
    if (!st || st->pos == 0) {
        return inkling2_gpu_forward(m, w, tokens, T, logits, steer,
                                    steer_rank, st);
    }
    return inkling2_gpu_forward_from(m, w, tokens, T, logits, steer,
                                     steer_rank, st, st->pos);
}

/* Verification forward: T <= 8 tokens starting at st->pos, returning the
 * language head for every row plus the four target taps (visit 5/23/41 and
 * the final normed hidden).  The caller accepts a prefix and calls
 * inkling2_gpu_verify_trim to roll the state back. */
static int inkling2_gpu_verify_forward(const ds4_model *m, const ds4_weights *w,
                                       const int *tokens, int T,
                                       float *all_logits, float *taps,
                                       const float *steer,
                                       uint32_t steer_rank, ink_gpu_state *st) {
    if (!m || !w || !tokens || !all_logits || T <= 0 || T > 8 || !st) return 1;
    if (st->pos + (uint32_t)T > st->cap) return 1;
    if (!ds4_gpu_tensor_api_available()) return 1;
    const int rc = inkling2_gpu_forward_chunk(
            m, w, tokens, T, NULL, steer, steer_rank, st, st->pos, 0,
            all_logits, taps);
    if (rc == 0) st->pos += (uint32_t) T;
    return rc;
}

/* ------------------------------------------------------------------------- */
/* Incremental decode: one token through the same 48 visits, reading the KV
 * cache per visit and the four short-conv history rings. */

static int ink_gpu_decode_alloc(ink_gpu_ctx *c, const ds4_model *m,
                                const ds4_weights *w, uint32_t steer_rank) {
    memset(c, 0, sizeof(*c));
    c->m = m;
    c->w = w;
    c->T = 1;
    c->E = DS4_N_EMBD;
    c->H = DS4_N_HEAD;
    c->KV = DS4_N_HEAD_KV;
    c->hd = DS4_N_HEAD_DIM;
    c->q_dim = DS4_N_HEAD * DS4_N_HEAD_DIM;
    c->kv_dim = DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    c->rel = DS4_N_REL;
    c->steer_rank = steer_rank;
    c->bytes_e = (uint64_t)c->E * sizeof(float);
    const uint32_t T = 1;
    const uint64_t rel_dim = (uint64_t)c->rel * c->H;
    c->x = ink_gpu_alloc_rows(T, c->E);
    c->prelude = ink_gpu_alloc_rows(T, c->E);
    c->prev_end = ink_gpu_alloc_rows(T, c->E);
    c->inp = ink_gpu_alloc_rows(T, c->E);
    c->norm = ink_gpu_alloc_rows(T, c->E);
    c->ffn_in = ink_gpu_alloc_rows(T, c->E);
    c->ffn_res = ink_gpu_alloc_rows(T, c->E);
    c->ffn_out = ink_gpu_alloc_rows(T, c->E);
    c->conv = ink_gpu_alloc_rows(T, c->E);
    c->qin = ink_gpu_alloc_rows(T, c->E);
    c->kin = ink_gpu_alloc_rows(T, c->E);
    c->vin = ink_gpu_alloc_rows(T, c->E);
    c->q = ink_gpu_alloc_rows(T, c->q_dim);
    c->k = ink_gpu_alloc_rows(T, c->kv_dim);
    c->v = ink_gpu_alloc_rows(T, c->kv_dim);
    c->kc = ink_gpu_alloc_rows(T, c->kv_dim);
    c->vc = ink_gpu_alloc_rows(T, c->kv_dim);
    c->r = ink_gpu_alloc_rows(T, rel_dim);
    c->attn = ink_gpu_alloc_rows(T, c->q_dim);
    c->gate = ink_gpu_alloc_rows(T, c->q_dim);
    c->attnout = ink_gpu_alloc_rows(T, c->E);
    c->sink = ink_gpu_alloc_rows(T, c->H);
    c->kdyn = ink_gpu_alloc_rows(T, (uint64_t)DS4_N_SCONV * c->KV);
    c->vdyn = ink_gpu_alloc_rows(T, (uint64_t)DS4_N_SCONV * c->KV);
    c->states = ink_gpu_alloc_rows(8, c->E);
    c->mixed = ink_gpu_alloc_rows(4, c->E);
    c->messages = ink_gpu_alloc_rows(4, c->E);
    for (uint32_t i = 0; i < 4; i++) {
        c->bank[i] = ink_gpu_alloc_rows(1, c->E);
        c->mixed_plane[i] = ds4_gpu_tensor_view(
                c->mixed, (uint64_t)i * c->bytes_e, c->bytes_e);
        c->message_plane[i] = ds4_gpu_tensor_view(
                c->messages, (uint64_t)i * c->bytes_e, c->bytes_e);
    }
    for (uint32_t i = 0; i < 3; i++) c->ctrl[i] = ink_gpu_alloc_rows(1, c->E);
    c->logits = ds4_gpu_tensor_alloc((uint64_t)DS4_N_VOCAB * sizeof(float));
    const ds4_gpu_tensor *all[] = {
        c->x, c->prelude, c->prev_end, c->inp, c->norm, c->ffn_in, c->ffn_res,
        c->ffn_out, c->conv, c->qin, c->kin, c->vin, c->q, c->k, c->v, c->kc,
        c->vc, c->r, c->attn, c->gate, c->attnout, c->sink, c->kdyn, c->vdyn,
        c->states, c->mixed, c->messages, c->bank[0], c->bank[1], c->bank[2],
        c->bank[3], c->ctrl[0], c->ctrl[1], c->ctrl[2], c->logits,
    };
    for (uint32_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
        if (!all[i]) {
            ink_gpu_ctx_free(c);
            return 0;
        }
    }
    return 1;
}

/* Reuse the decode tensor set across tokens: allocating ~30 Metal buffers
 * per token showed up as several ms of CPU time in the decode loop. */
static ink_gpu_ctx *ink_gpu_decode_ctx_get(ink_gpu_state *st,
                                           const ds4_model *m,
                                           const ds4_weights *w,
                                           const float *steer,
                                           uint32_t steer_rank) {
    ink_gpu_ctx *c = st->dec;
    if (c && (c->m != m || c->w != w || c->steer_rank != steer_rank)) {
        ink_gpu_ctx_free(c);
        st->dec = NULL;
        c = NULL;
    }
    if (!c) {
        c = xcalloc(1, sizeof(*c));
        if (!ink_gpu_decode_alloc(c, m, w, steer_rank)) {
            free(c);
            return NULL;
        }
        st->dec = c;
    }
    c->m = m;
    c->w = w;
    c->steer_rank = steer_rank;
    c->st = NULL;
    c->n_bank = 0;
    c->trace_slot = 0;
    c->pos0 = 0;
    c->chunked = 0;
    if (steer && steer_rank) {
        const uint64_t bytes =
            (uint64_t)DS4_N_PHYS_LAYER * steer_rank * c->E * sizeof(float);
        if (!c->dirs) c->dirs = ds4_gpu_tensor_alloc(bytes);
        if (!c->dirs || !ds4_gpu_tensor_write(c->dirs, 0, steer, bytes)) {
            return NULL;
        }
    } else if (c->dirs) {
        ds4_gpu_tensor_free(c->dirs);
        c->dirs = NULL;
    }
    if (getenv("DS4_INK_TRACE_LAYERS")) {
        if (!c->trace) {
            c->trace = ds4_gpu_tensor_alloc(
                (uint64_t)64 * INK_TRACE_STAGES * c->bytes_e);
        }
    } else if (c->trace) {
        ds4_gpu_tensor_free(c->trace);
        c->trace = NULL;
    }
    return c;
}

/* Decode depth mix straight from the <=4 bank rows plus the current row.
 * Falls back to the contiguous staging tensor if a graph ever grows past the
 * five gather slots. */
static int ink_gpu_mix_bank(ink_gpu_ctx *c, const ds4_model *m,
                            ds4_gpu_tensor *out, const ds4_tensor *w,
                            uint32_t nq, uint32_t E, float eps) {
    if (c->n_bank + 1 <= 5) {
        ds4_gpu_tensor *src[5];
        for (uint32_t i = 0; i < 5; i++) {
            src[i] = i < c->n_bank ? c->bank[i] : c->x;
        }
        return ds4_gpu_inkling2_mix_multi_tensor(
                out, src[0], src[1], src[2], src[3], src[4],
                m->map, m->size, w->abs_offset, c->n_bank + 1, nq, E, eps);
    }
    if (!ink_gpu_fill_states(c, c->bank, c->n_bank, c->x)) return 0;
    return ds4_gpu_inkling2_mix_tensor(
            out, c->states, m->map, m->size, w->abs_offset,
            c->n_bank + 1, 1, E, nq, eps);
}

static int ink_gpu_layer_decode(ink_gpu_ctx *c, ink_gpu_state *st,
                                uint32_t visit, uint32_t phys, int full,
                                ds4_gpu_tensor *messages, uint32_t pos) {
    const ds4_model *m = c->m;
    const ds4_layer_weights *l = &c->w->layer[phys];
    const uint32_t E = c->E, H = c->H, KV = c->KV;
    const uint64_t E64 = E, q_dim = c->q_dim, kv_dim = c->kv_dim;
    const uint64_t rel = c->rel;
    const uint32_t capv = st->cap_v[visit];
    const float eps = DS4_RMS_EPS;
    static int prof_env = -1;
    if (prof_env < 0) prof_env = getenv("DS4_METAL_GPU_STAGE_TIMESTAMPS") != NULL;
    const bool prof = prof_env != 0;

    if (!ds4_gpu_tensor_copy(c->inp, 0, c->x, 0, c->bytes_e)) return 0;

    ds4_gpu_tensor *inputs[3] = { c->x, c->x, c->x };
    if (l->ink.attn_res_query && c->n_bank > 0) {
        uint32_t nq = (full && l->ink.attn_res_query->ndim == 2 &&
                       l->ink.attn_res_query->dim[1] <= 4)
                          ? (uint32_t)l->ink.attn_res_query->dim[1] : 1;
        if (!ink_gpu_mix_bank(c, m, c->mixed, l->ink.attn_res_query,
                              nq, E, eps)) {
            return 0;
        }
        for (uint32_t j = 0; j < 3; j++) {
            inputs[j] = c->mixed_plane[(full && j < nq) ? j : 0];
        }
    }
    if (c->trace && !ink_gpu_trace_copy(c, inputs[0], 0)) return 0;

    if (messages) {
        const uint32_t nctl = full ? 3 : 1;
        for (uint32_t j = 0; j < nctl; j++) {
            const ds4_tensor *down = j == 0 ? l->ink.loop_q_ctrl_down
                                  : j == 1 ? l->ink.loop_k_ctrl_down
                                           : l->ink.loop_v_ctrl_down;
            const ds4_tensor *gain = j == 0 ? l->ink.loop_q_ctrl_gain
                                  : j == 1 ? l->ink.loop_k_ctrl_gain
                                           : l->ink.loop_v_ctrl_gain;
            const ds4_tensor *forget = j == 0 ? l->ink.loop_q_ctrl_forget
                                    : j == 1 ? l->ink.loop_k_ctrl_forget
                                             : l->ink.loop_v_ctrl_forget;
            if (!ds4_gpu_inkling2_control_tensor(
                    c->ctrl[j], inputs[j], c->message_plane[j], m->map, m->size,
                    down->abs_offset, gain->abs_offset, forget->abs_offset,
                    1, E, DS4_N_LOOP_RANK, eps)) {
                return 0;
            }
            inputs[j] = c->ctrl[j];
        }
    }
    if (prof) (void) ds4_gpu_stage_flush("ink", "pre_ctrl", visit, pos, 1);

    if (full) {
        if (!ds4_gpu_rms_norm_weight_rows_tensor(
                c->qin, inputs[0], m->map, m->size,
                l->ink.attn_q_inp_norm->abs_offset, E, 1, eps) ||
            !ds4_gpu_rms_norm_weight_rows_tensor(
                c->kin, inputs[1], m->map, m->size,
                l->ink.attn_k_inp_norm->abs_offset, E, 1, eps) ||
            !ds4_gpu_rms_norm_weight_rows_tensor(
                c->vin, inputs[2], m->map, m->size,
                l->ink.attn_v_inp_norm->abs_offset, E, 1, eps)) {
            return 0;
        }
    } else {
        /* K and V share the Q norm result here; keep the single row and
         * feed the matvecs from it instead of copying into kin/vin. */
        if (!ds4_gpu_rms_norm_weight_rows_tensor(
                c->qin, inputs[0], m->map, m->size,
                l->attn_norm->abs_offset, E, 1, eps)) {
            return 0;
        }
    }

    if (c->trace && !ink_gpu_trace_copy(c, c->qin, 1)) return 0;
    ds4_gpu_tensor *kvin = full ? NULL : c->qin;
    {
        ds4_gpu_tensor *qkv_out[2] = { c->q, c->r };
        const ds4_tensor *qkv_w[2] = { l->attn_q, l->ink.attn_rel };
        const uint64_t qkv_dim[2] = { q_dim, rel * H };
        if (!ink_gpu_mm2(m, qkv_out, qkv_w, E64, qkv_dim, c->qin, 1) ||
            !ink_gpu_mm(m, c->k, l->attn_k, E64, kv_dim, full ? c->kin : kvin, 1) ||
            !ink_gpu_mm(m, c->v, l->attn_v, E64, kv_dim, full ? c->vin : kvin, 1)) {
            return 0;
        }
    }
    if (prof) (void) ds4_gpu_stage_flush("ink", "qkv", visit, pos, 1);

    const uint64_t dyn_dim = (uint64_t)DS4_N_SCONV * KV;
    if (full) {
        if (!ink_gpu_mm(m, c->kdyn, l->ink.attn_k_conv_proj, E64, dyn_dim, c->kin, 1) ||
            !ink_gpu_mm(m, c->vdyn, l->ink.attn_v_conv_proj, E64, dyn_dim, c->vin, 1)) {
            return 0;
        }
    }
    const float dyn_scale = full ? 1.0f / sqrtf((float)(2 * DS4_N_SCONV + 1))
                                 : 1.0f / sqrtf((float)(DS4_N_SCONV + 1));
    if (!ds4_gpu_inkling2_conv_pair_tensor(
            c->kc, c->k, full ? c->kdyn : NULL, st->khist[visit],
            c->vc, c->v, full ? c->vdyn : NULL, st->vhist[visit],
            m->map, m->size,
            l->ink.attn_k_conv->abs_offset, l->ink.attn_v_conv->abs_offset,
            (uint32_t) kv_dim, DS4_N_SCONV, KV,
            full ? 1u : 0u, pos, dyn_scale)) {
        return 0;
    }

    if (c->trace && !ink_gpu_trace_copy(c, c->q, 13)) return 0;
    if (!ds4_gpu_inkling2_pre_attn_tensor(
            c->q, c->kc, c->r, c->vc,
            c->k, c->v,
            st->kcache[visit], st->vcache[visit],
            st->khist[visit], st->vhist[visit],
            m->map, m->size,
            l->ink.attn_q_clip->abs_offset,
            l->ink.attn_rel_clip->abs_offset,
            1 * H, (uint32_t)c->hd, H,
            1 * KV, (uint32_t)c->hd,
            1 * H, (uint32_t)rel, H,
            1 * KV, (uint32_t)c->hd,
            (uint32_t) kv_dim, pos % capv, pos & 7u,
            DS4_QK_CLIP, DS4_REL_CLIP, eps, st->kv_f16_v[visit])) {
        return 0;
    }

    if (prof) (void) ds4_gpu_stage_flush("ink", "pre_attn", visit, pos, 1);
    if (!ink_gpu_mm(m, c->sink, l->ink.attn_sink_proj, E64, H, c->qin, 1)) return 0;

    if (!ds4_gpu_inkling2_attn_tensor(
            c->attn, c->q, st->kcache[visit], st->vcache[visit], c->r, c->sink,
            m->map, m->size, l->ink.attn_rel_bias->abs_offset, 1, H, KV,
            (uint32_t)c->hd, DS4_N_REL, DS4_N_REL_EXTENT, DS4_N_SWA,
            full ? 1u : 0u, full ? 1u : 0u, DS4_N_LOG_SCALE_FLOOR,
            pos, pos + 1, capv, 0, 0, DS4_LOG_SCALE_ALPHA,
            st->kv_f16_v[visit])) {
        return 0;
    }
    if (prof) (void) ds4_gpu_stage_flush("ink", "attn", visit, pos, 1);

    if (!ink_gpu_mm(m, c->gate, l->ink.attn_gate, E64, q_dim, c->qin, 1) ||
        !ds4_gpu_inkling2_gate_mul_tensor(c->attn, c->gate, (uint32_t)q_dim) ||
        !ink_gpu_mm(m, c->attnout, l->attn_output, q_dim, E64, c->attn, 1)) {
        return 0;
    }

    if (c->dirs && c->steer_rank) {
        ds4_gpu_tensor *dirs = ds4_gpu_tensor_view(
                c->dirs, (uint64_t)phys * c->steer_rank * E64 * sizeof(float),
                (uint64_t)c->steer_rank * E64 * sizeof(float));
        if (!dirs) return 0;
        const int ok = ds4_gpu_inkling2_steer_tensor(
                c->attnout, dirs, 1, E, c->steer_rank);
        ds4_gpu_tensor_free(dirs);
        if (!ok) return 0;
    }

    if (prof) (void) ds4_gpu_stage_flush("ink", "attn_out", visit, pos, 1);
    if (c->trace && !ink_gpu_trace_copy(c, c->attnout, 2)) return 0;
    const int attn_reset = (phys % DS4_N_ATTN_RES_BLOCK) == 0;
    if (attn_reset) {
        if (c->n_bank >= 4) return 0;
        if (!ds4_gpu_tensor_copy(c->bank[c->n_bank], 0, c->inp, 0, c->bytes_e)) {
            return 0;
        }
        c->n_bank++;
    }
    /* The post-conv writes the next hidden directly: a plain conv at block
     * boundaries, otherwise conv + the pre-attention residual. */
    if (!ds4_gpu_inkling2_conv_tensor(
            c->x, c->attnout, m->map, m->size,
            l->ink.attn_post_conv->abs_offset, NULL, 1, E, DS4_N_SCONV, 0, 0,
            st->ahist[visit], pos, 1,
            1.0f / sqrtf((float)(DS4_N_SCONV + 1)),
            attn_reset ? NULL : c->inp)) {
        return 0;
    }

    if (prof) (void) ds4_gpu_stage_flush("ink", "residual", visit, pos, 1);
    if (c->trace && !ink_gpu_trace_copy(c, c->x, 3)) return 0;

    if (!ink_gpu_mix_bank(c, m, c->ffn_in, l->ink.ffn_res_query, 1, E, eps)) {
        return 0;
    }
    if (prof) (void) ds4_gpu_stage_flush("ink", "ffn_mix", visit, pos, 1);

    ds4_gpu_tensor *ffn_src = c->ffn_in;
    if (messages) {
        if (!ds4_gpu_inkling2_control_tensor(
                c->ctrl[0], c->ffn_in, c->message_plane[3], m->map, m->size,
                l->ink.loop_ffn_ctrl_down->abs_offset,
                l->ink.loop_ffn_ctrl_gain->abs_offset,
                l->ink.loop_ffn_ctrl_forget->abs_offset,
                1, E, DS4_N_LOOP_RANK, eps)) {
            return 0;
        }
        ffn_src = c->ctrl[0];
    }
    if (prof) (void) ds4_gpu_stage_flush("ink", "ffn_ctrl", visit, pos, 1);

    if (c->trace && !ink_gpu_trace_copy(c, ffn_src, 4)) return 0;
    if (!ds4_gpu_rms_norm_weight_rows_tensor(
            c->norm, ffn_src, m->map, m->size, l->ffn_norm->abs_offset,
            E, 1, eps)) {
        return 0;
    }
    if (c->trace && !ink_gpu_trace_copy(c, c->norm, 5)) return 0;
    if (prof) (void) ds4_gpu_stage_flush("ink", "ffn_pre", visit, pos, 1);
    if (!ds4_gpu_inkling2_moe_tensor(
            c->ffn_out, c->norm, m->map, m->size,
            l->ffn_gate_inp->abs_offset, l->ffn_exp_probs_b->abs_offset,
            l->ink.ffn_gate_up_exps->abs_offset, l->ffn_down_exps->abs_offset,
            1, E, DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_N_FF_EXP,
            l->ink.ffn_gate_up_exps->type,
            l->ffn_down_exps->type,
            DS4_SITU_BETA, DS4_SITU_LINEAR_BETA, DS4_ROUTE_SCALE)) {
        return 0;
    }
    if (prof) (void) ds4_gpu_stage_flush("ink", "moe", visit, pos, 1);
    if (c->trace && !ink_gpu_trace_copy(c, c->ffn_out, 6)) return 0;
    /* In-place residual: x still holds the pre-FFN hidden here.  The same
     * dispatch writes the attention/FFN history rings. */
    if (!ds4_gpu_inkling2_conv_ffn_tensor(
            c->x, c->ffn_out, st->fhist[visit], c->attnout,
            st->ahist[visit], st->fhist[visit],
            m->map, m->size, l->ink.ffn_post_conv->abs_offset,
            E, DS4_N_SCONV, pos,
            1.0f / sqrtf((float)(DS4_N_SCONV + 1)))) {
        return 0;
    }
    if (c->trace) {
        if (!ink_gpu_trace_copy(c, c->x, 7)) return 0;
        c->trace_slot++;
    }
    if (prof) (void) ds4_gpu_stage_flush("ink", "ffn_done", visit, pos, 1);
    return 1;
}

static int inkling2_gpu_decode(const ds4_model *m, const ds4_weights *w,
                               ink_gpu_state *st, int token, float *logits,
                               const float *steer, uint32_t steer_rank) {
    if (!m || !w || !st || !logits) return 1;
    if (token < 0 || token >= (int)DS4_N_VOCAB) return 1;
    const uint32_t pos = st->pos;
    const int dbg = getenv("DS4_INK_GRAPH_DEBUG") != NULL;
    if (dbg) fprintf(stderr, "inkgraph decode enter token %d pos %u cap %u\n",
                     token, pos, st->cap);
    if (pos >= st->cap) return 1;

    ink_gpu_ctx *cp = ink_gpu_decode_ctx_get(st, m, w, steer, steer_rank);
    if (!cp) {
        if (dbg) fprintf(stderr, "inkgraph decode alloc failed\n");
        return 1;
    }
    ink_gpu_ctx c = *cp;
    c.st = NULL;   /* prefill stores; decode appends explicitly */

    if (!ds4_gpu_begin_commands()) {
        if (dbg) fprintf(stderr, "inkgraph decode begin_commands failed\n");
        return 1;
    }
    int ok = ink_gpu_embed(m, w, c.x, NULL, token, 1, c.E);
    if (ok && w->token_norm) {
        ok = ds4_gpu_rms_norm_weight_rows_tensor(
                c.x, c.x, m->map, m->size, w->token_norm->abs_offset,
                c.E, 1, DS4_RMS_EPS);
    }

    for (uint32_t il = 0; ok && il < DS4_N_LOOP_START; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        ok = ink_gpu_layer_decode(&c, st, il, il,
                                  l->ink.attn_q_inp_norm != NULL, NULL, pos);
        if (!ok && dbg) fprintf(stderr, "inkgraph decode prelude %u failed\n", il);
    }
    if (ok && !ds4_gpu_tensor_copy(c.prelude, 0, c.x, 0, c.bytes_e)) ok = 0;
    c.prelude_blocks = c.n_bank;

    for (uint32_t pass = 0; ok && pass < DS4_N_LOOP_PASSES; pass++) {
        ds4_gpu_tensor *msg_bank[8];
        uint32_t msg_n = 0;
        if (pass > 0) {
            for (uint32_t b = c.prelude_blocks + 1; b < c.n_bank; b++) {
                if (msg_n >= 8) { ok = 0; break; }
                msg_bank[msg_n++] = c.bank[b];
            }
            if (ok && !ds4_gpu_tensor_copy(c.x, 0, c.prelude, 0, c.bytes_e)) {
                ok = 0;
            }
            c.n_bank = c.prelude_blocks;
        }
        for (uint32_t ip = DS4_N_LOOP_START; ok && ip < DS4_N_LOOP_END; ip++) {
            const ds4_layer_weights *l = &w->layer[ip];
            const uint32_t visit =
                pass == 0 ? ip
                          : DS4_N_PHYS_LAYER +
                                (pass - 1) * (DS4_N_LOOP_END - DS4_N_LOOP_START) +
                                (ip - DS4_N_LOOP_START);
            if (pass > 0) {
                if (!ink_gpu_fill_states(&c, msg_bank, msg_n, c.prev_end)) {
                    ok = 0;
                    break;
                }
                if (!ds4_gpu_inkling2_mix_tensor(
                        c.messages, c.states, m->map, m->size,
                        l->ink.loop_msg_query->abs_offset, msg_n + 1,
                        1, c.E, 4, DS4_RMS_EPS)) {
                    ok = 0;
                    break;
                }
            }
            ok = ink_gpu_layer_decode(&c, st, visit, ip,
                                      l->ink.attn_q_inp_norm != NULL,
                                      pass > 0 ? c.messages : NULL, pos);
            if (!ok && dbg) fprintf(stderr, "inkgraph decode pass %u ip %u failed\n", pass, ip);
        }
        if (ok && !ds4_gpu_tensor_copy(c.prev_end, 0, c.x, 0, c.bytes_e)) ok = 0;
    }

    for (uint32_t il = DS4_N_LOOP_END; ok && il < DS4_N_PHYS_LAYER; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        ok = ink_gpu_layer_decode(&c, st, il, il,
                                  l->ink.attn_q_inp_norm != NULL, NULL, pos);
        if (!ok && dbg) fprintf(stderr, "inkgraph decode postlude %u failed\n", il);
    }

    if (ok && !ink_gpu_mix_bank(&c, m, c.ffn_in, w->output_res_query,
                                1, c.E, DS4_RMS_EPS)) {
        ok = 0;
    }
    if (ok && !ds4_gpu_rms_norm_weight_rows_tensor(
            c.norm, c.ffn_in, m->map, m->size, w->output_norm->abs_offset,
            c.E, 1, DS4_RMS_EPS)) {
        ok = 0;
    }
    if (getenv("DS4_METAL_GPU_STAGE_TIMESTAMPS")) {
        (void) ds4_gpu_stage_flush("ink", "outmix", 0, pos, 1);
    }
    if (ok && !ink_gpu_head(m, w->output, c.logits, c.norm, c.E, 1)) {
        ok = 0;
    }
    if (getenv("DS4_METAL_GPU_STAGE_TIMESTAMPS")) {
        (void) ds4_gpu_stage_flush("ink", "lmhead", 0, pos, 1);
    }
    if (dbg) fprintf(stderr, "inkgraph decode pos %u ok %d\\n", pos, ok);
    if (ds4_gpu_end_commands() == 0) ok = 0;
    if (getenv("DS4_METAL_GPU_STAGE_TIMESTAMPS")) {
        (void) ds4_gpu_synchronize();
        ds4_gpu_stage_report("ink_decode", pos, 1);
    }

    if (ok) {
        ok = ds4_gpu_tensor_read(c.logits, 0, logits,
                                 (uint64_t)DS4_N_VOCAB * sizeof(float)) != 0;
    }
    if (ok && DS4_LOGIT_SOFTCAP != 0.0f) {
        const float cap = DS4_LOGIT_SOFTCAP;
        for (uint32_t i = 0; i < DS4_N_VOCAB; i++) {
            logits[i] = cap * tanhf(logits[i] / cap);
        }
    }
    if (c.trace) {
        float *row = xmalloc((size_t)c.E * sizeof(float));
        for (uint32_t s = 0; s < c.trace_slot; s++) {
            for (uint32_t st = 0; st < INK_TRACE_STAGES; st++) {
                double ss = 0.0;
                int nan = 0;
                if (!ds4_gpu_tensor_read(
                        c.trace,
                        ((uint64_t)s * INK_TRACE_STAGES + st) * c.bytes_e,
                        row, (uint64_t)c.E * sizeof(float))) {
                    continue;
                }
                for (uint32_t i = 0; i < c.E; i++) {
                    if (isnan(row[i])) nan++;
                    else ss += (double)row[i] * row[i];
                }
                if (nan || !isfinite(ss) || getenv("DS4_INK_TRACE_DUMP")) {
                    fprintf(stderr, "inktrace decode slot %u stage %u nan %d norm %.4f f0 %.4f f1 %.4f\n",
                            s, st, nan, nan ? 0.0 : sqrt(ss), row[0], row[1]);
                }
            }
        }
        free(row);
    }
    if (ok) st->pos = pos + 1;
    if (getenv("DS4_INK_CPU_PROFILE")) {
        fprintf(stderr, "inkcpu mm calls %llu total %.3f ms\n",
                (unsigned long long) g_ink_mm_cpu_n, g_ink_mm_cpu_ms);
    }
    return ok ? 0 : 1;
}

#endif /* DS4_NO_GPU */
