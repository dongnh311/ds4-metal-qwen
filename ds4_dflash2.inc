/* The DFlash2 drafter of Qwen4-35B-A3B (gguf-tools/qwen4_dflash2_gguf.py).
 *
 * Five layers of width 2048 read a context the target makes: the rows its
 * layers 20, 24, 28, 32 and 36 are fed, projected once and kept as keys and
 * values of the last 2,048 positions. One pass over a block of the last token
 * and seven masks proposes the seven tokens after it; a selector weighs each
 * row's best 16 candidates by the token chosen before them. */
#define DFL_LAYERS 5u
#define DFL_E 2048u
#define DFL_ROWS 8u
#define DFL_PROPOSALS (DFL_ROWS - 1u)
#define DFL_WINDOW 2048u
#define DFL_TOPK 16u
#define DFL_RANK 256u
#define DFL_EPS 1e-6f
#define DFL_CTX_ROWS 256u   /* context rows projected at once */

typedef struct {
    uint64_t attn_norm, attn_dyn, attn_conv, attn_qkv, attn_q_norm, attn_k_norm, attn_output;
    uint64_t ffn_norm, ffn_dyn, ffn_conv, ffn_glu, ffn_down;
} dfl_layer;

/* The weights, one a loaded engine. */
typedef struct ds4_dflash2 {
    ds4_gpu_tensor *w;       /* every tensor but the codebooks */
    uint64_t fc, ctx_norm, ctx_kv, k_norms, output_norm, selector;
    dfl_layer layer[DFL_LAYERS];
    const uint16_t *pred, *succ;   /* BF16 [vocab][256], in the mapped file */
    const ds4_model *target;
    uint64_t output;         /* of the target's output matrix, Q8_0 */
    ds4_gpu_tensor *head;    /* its rows of a smaller vocabulary, or NULL */
    int32_t *head_ids;       /* their tokens */
    uint32_t head_rows;
    int32_t mask;
    float *mask_row;         /* the mask token's embedding */
} ds4_dflash2;

/* One session's context and scratch. */
typedef struct ds4_dflash2_state {
    ds4_gpu_tensor *ring_k, *ring_v;   /* [5][2][2048][128] */
    ds4_gpu_tensor *ctx, *ctx_n, *ctx_kv, *ctx_rope;
    ds4_gpu_tensor *x, *h, *dyn, *c, *qkv, *q, *k, *v, *a, *o, *rope, *logits, *z;
    uint32_t from, len;      /* the rings hold positions from .. len - 1 */
    int32_t token[DFL_WINDOW];   /* of the rings' rows */
} ds4_dflash2_state;

static void dfl_free(ds4_dflash2 *d) {
    if (!d) return;
    ds4_gpu_tensor_free(d->w);
    ds4_gpu_tensor_free(d->head);
    free(d->head_ids);
    free(d->mask_row);
    free(d);
}

static void dfl_state_free(ds4_dflash2_state *s) {
    if (!s) return;
    ds4_gpu_tensor *all[] = { s->ring_k, s->ring_v, s->ctx, s->ctx_n, s->ctx_kv, s->ctx_rope, s->x, s->h, s->dyn, s->c,
                              s->qkv, s->q, s->k, s->v, s->a, s->o, s->rope, s->logits, s->z };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
    free(s);
}

/* The output rows the drafter ranks: all of them, or the ones listed in
 * DS4_QWEN4_DFLASH_VOCAB (one id a line). */
static bool dfl_head_load(ds4_dflash2 *d, const ds4_model *m, const ds4_tensor *out) {
    const uint64_t row = DFL_E / 32u * 34u, V = out->dim[1];
    if (out->type != DS4_TENSOR_Q8_0 || out->dim[0] != DFL_E) {
        fprintf(stderr, "ds4: DFlash2 needs a Q8_0 output matrix\n");
        return false;
    }
    const char *path = getenv("DS4_QWEN4_DFLASH_VOCAB");
    uint32_t n = 0;
    if (path && path[0]) {
        FILE *fp = fopen(path, "r");
        if (!fp) { fprintf(stderr, "ds4: DFlash2 vocabulary %s: %s\n", path, strerror(errno)); return false; }
        uint8_t *seen = xcalloc(V, 1);
        d->head_ids = xmalloc(V * sizeof(int32_t));
        long long id;
        while (fscanf(fp, "%lld", &id) == 1)
            if (id >= 0 && id < (long long)V && !seen[id]) { seen[id] = 1; d->head_ids[n++] = (int32_t)id; }
        fclose(fp);
        free(seen);
        if (n < DFL_TOPK) { fprintf(stderr, "ds4: DFlash2 vocabulary %s holds %u tokens\n", path, n); return false; }
    }
    d->target = m;
    d->output = out->abs_offset;
    d->head_rows = n ? n : (uint32_t)V;
    if (!n) return true;
    d->head = ds4_gpu_tensor_alloc(n * row);
    if (!d->head) return false;
    uint8_t *dst = ds4_gpu_tensor_contents(d->head);
    const uint8_t *src = tensor_data(m, out);
    for (uint32_t i = 0; i < n; i++) memcpy(dst + i * row, src + (uint64_t)d->head_ids[i] * row, row);
    return true;
}

static ds4_dflash2 *dfl_load(const ds4_model *f, const ds4_model *m, const ds4_weights *w) {
    if (!ds4_model_is_qwen4_35b() || !ds4_gpu_dflash2_available()) {
        fprintf(stderr, "ds4: a DFlash2 drafter runs beside Qwen4-35B on a GPU with tensor ops\n");
        return NULL;
    }
    ds4_dflash2 *d = xcalloc(1, sizeof(*d));
    const struct { const char *name; uint64_t *at; uint32_t type, in, rows; } top[] = {
        { "fc", &d->fc, DS4_TENSOR_Q8_0, DFL_LAYERS * DFL_E, DFL_E },
        { "ctx_norm", &d->ctx_norm, DS4_TENSOR_F32, DFL_E, 1 },
        { "ctx_kv", &d->ctx_kv, DS4_TENSOR_Q8_0, DFL_E, DFL_LAYERS * 512u },
        { "output_norm", &d->output_norm, DS4_TENSOR_F32, DFL_E, 1 },
        { "selector", &d->selector, DS4_TENSOR_Q8_0, DFL_E, DFL_RANK },
    }, each[] = {
#define AT(field) (uint64_t *)offsetof(dfl_layer, field)
        { "attn_norm", AT(attn_norm), DS4_TENSOR_F32, DFL_E, 1 },
        { "attn_dyn", AT(attn_dyn), DS4_TENSOR_Q8_0, DFL_E, 512 },
        { "attn_conv", AT(attn_conv), DS4_TENSOR_F32, DFL_E, 4 },
        { "attn_qkv", AT(attn_qkv), DS4_TENSOR_Q8_0, DFL_E, 2560 },
        { "attn_q_norm", AT(attn_q_norm), DS4_TENSOR_F32, 128, 1 },
        { "attn_k_norm", AT(attn_k_norm), DS4_TENSOR_F32, 128, 1 },
        { "attn_output", AT(attn_output), DS4_TENSOR_Q8_0, DFL_E, DFL_E },
        { "ffn_norm", AT(ffn_norm), DS4_TENSOR_F32, DFL_E, 1 },
        { "ffn_dyn", AT(ffn_dyn), DS4_TENSOR_Q8_0, DFL_E, 512 },
        { "ffn_conv", AT(ffn_conv), DS4_TENSOR_F32, DFL_E, 4 },
        { "ffn_glu", AT(ffn_glu), DS4_TENSOR_Q8_0, DFL_E, 12288 },
        { "ffn_down", AT(ffn_down), DS4_TENSOR_Q8_0, 6144, DFL_E },
#undef AT
    };
    enum { TOP = sizeof(top) / sizeof(top[0]), EACH = sizeof(each) / sizeof(each[0]), ALL = TOP + DFL_LAYERS * EACH };
    const ds4_tensor *found[ALL];
    uint64_t bytes = 0;
    bool ok = true;
    for (uint32_t i = 0; ok && i < ALL; i++) {
        const uint32_t il = i < TOP ? 0 : (i - TOP) / EACH, j = i < TOP ? i : (i - TOP) % EACH;
        char name[64];
        if (i < TOP) snprintf(name, sizeof(name), "dflash2.%s.weight", top[j].name);
        else snprintf(name, sizeof(name), "dflash2.blk.%u.%s.weight", il, each[j].name);
        const uint32_t type = i < TOP ? top[j].type : each[j].type;
        const uint64_t in = i < TOP ? top[j].in : each[j].in, rows = i < TOP ? top[j].rows : each[j].rows;
        const ds4_tensor *t = found[i] = model_find_tensor(f, name);
        ok = t && t->type == type && t->dim[0] == in && (t->ndim > 1 ? t->dim[1] : 1) == rows;
        if (!ok) { fprintf(stderr, "ds4: DFlash2 tensor %s is missing or has another shape\n", name); break; }
        *(i < TOP ? top[j].at : (uint64_t *)((char *)&d->layer[il] + (uintptr_t)each[j].at)) = bytes;
        bytes += (t->bytes + 255u) & ~(uint64_t)255u;
    }
    d->k_norms = bytes;   /* the layers' key norms once more, side by side */
    if (ok) ok = (d->w = ds4_gpu_tensor_alloc(bytes + DFL_LAYERS * 512u)) != NULL;
    if (ok) {
        uint8_t *dst = ds4_gpu_tensor_contents(d->w);
        bytes = 0;
        for (uint32_t i = 0; i < ALL; i++) {
            memcpy(dst + bytes, tensor_data(f, found[i]), found[i]->bytes);
            bytes += (found[i]->bytes + 255u) & ~(uint64_t)255u;
        }
        for (uint32_t il = 0; il < DFL_LAYERS; il++) memcpy(dst + d->k_norms + il * 512u, dst + d->layer[il].attn_k_norm, 512u);
    }
    const ds4_tensor *pred = model_find_tensor(f, "dflash2.selector_pred.weight");
    const ds4_tensor *succ = model_find_tensor(f, "dflash2.selector_succ.weight");
    uint32_t mask = 0;
    if (ok) ok = pred && succ && pred->type == DS4_TENSOR_BF16 && succ->type == DS4_TENSOR_BF16 &&
                 pred->dim[0] == DFL_RANK && succ->dim[0] == DFL_RANK && pred->dim[1] == DS4_N_VOCAB &&
                 succ->dim[1] == DS4_N_VOCAB && model_get_u32(f, "qwen4-dflash2.mask_token_id", &mask) && mask < DS4_N_VOCAB;
    if (!ok || !dfl_head_load(d, m, w->output)) {
        fprintf(stderr, "ds4: the DFlash2 drafter did not load\n");
        dfl_free(d);
        return NULL;
    }
    d->pred = tensor_data(f, pred);
    d->succ = tensor_data(f, succ);
    d->mask = (int32_t)mask;
    d->mask_row = xmalloc(DFL_E * sizeof(float));
    qwen4_ref_row(m, w->token_embd, mask, d->mask_row);
    return d;
}

static ds4_dflash2_state *dfl_state_new(const ds4_dflash2 *d) {
    ds4_dflash2_state *s = xcalloc(1, sizeof(*s));
    const struct { ds4_gpu_tensor **t; uint64_t floats; } all[] = {
        { &s->ring_k, 10ull * DFL_WINDOW * 128u }, { &s->ring_v, 10ull * DFL_WINDOW * 128u },
        { &s->ctx, DFL_CTX_ROWS * DFL_E }, { &s->ctx_n, DFL_CTX_ROWS * DFL_E },
        { &s->ctx_kv, DFL_CTX_ROWS * DFL_LAYERS * 512u }, { &s->ctx_rope, DFL_WINDOW * 128u },
        { &s->x, DFL_ROWS * DFL_E }, { &s->h, DFL_ROWS * DFL_E }, { &s->dyn, DFL_ROWS * 512u }, { &s->c, DFL_ROWS * DFL_E },
        { &s->qkv, DFL_ROWS * 12288u }, { &s->q, DFL_ROWS * DFL_E }, { &s->k, DFL_ROWS * 256u }, { &s->v, DFL_ROWS * 256u },
        { &s->a, DFL_ROWS * 6144u }, { &s->o, DFL_ROWS * DFL_E }, { &s->rope, DFL_ROWS * 128u },
        { &s->logits, (uint64_t)DFL_PROPOSALS * d->head_rows }, { &s->z, DFL_PROPOSALS * DFL_RANK },
    };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
        if ((*all[i].t = ds4_gpu_tensor_alloc(all[i].floats * sizeof(float)))) continue;
        dfl_state_free(s);
        return NULL;
    }
    return s;
}

static void dfl_rope(ds4_gpu_tensor *t, uint32_t pos, uint32_t n) {
    static double inv[64];
    if (inv[0] == 0) for (int i = 63; i >= 0; i--) inv[i] = pow(1e7, -i / 64.0);
    float *r = ds4_gpu_tensor_contents(t);
    for (uint32_t p = 0; p < n; p++)
        for (uint32_t i = 0; i < 64u; i++) {
            const double a = (pos + p) * inv[i];
            r[p * 128u + i] = (float)cos(a);
            r[p * 128u + 64u + i] = (float)sin(a);
        }
}

/* Encode the context of tokens [0, n) at positions pos .. pos + n - 1 from their
 * tap rows [n][5][E]. A gap drops what the rings held; a step back keeps what
 * is before pos. The rope table must not be in flight. */
static bool dfl_encode_context(const ds4_dflash2 *d, ds4_dflash2_state *s, const ds4_gpu_tensor *taps, const int *tokens,
                               uint32_t pos, uint32_t n) {
    if (n == 0 || n > DFL_WINDOW) return false;
    if (pos > s->len || pos < s->from) s->from = pos;
    dfl_rope(s->ctx_rope, pos, n);
    bool ok = true;
    for (uint32_t t = 0; ok && t < n; t += DFL_CTX_ROWS) {
        const uint32_t k = n - t < DFL_CTX_ROWS ? n - t : DFL_CTX_ROWS;
        const uint64_t row = DFL_LAYERS * DFL_E * sizeof(float);
        ds4_gpu_tensor *in = ds4_gpu_tensor_view(taps, t * row, k * row);
        ds4_gpu_tensor *rope = ds4_gpu_tensor_view(s->ctx_rope, t * 512ull, k * 512ull);
        ok = in && rope && ds4_gpu_dflash2_mm(s->ctx, in, d->w, d->fc, k, DFL_LAYERS * DFL_E, DFL_E) &&
             ds4_gpu_dflash2_norm(s->ctx_n, s->ctx, d->w, d->ctx_norm, k, DFL_E, DFL_EPS) &&
             ds4_gpu_dflash2_mm(s->ctx_kv, s->ctx_n, d->w, d->ctx_kv, k, DFL_E, DFL_LAYERS * 512u) &&
             ds4_gpu_dflash2_store(s->ring_k, s->ring_v, s->ctx_kv, d->w, d->k_norms, rope, pos + t, k, DFL_EPS);
        ds4_gpu_tensor_free(rope);
        ds4_gpu_tensor_free(in);
    }
    for (uint32_t t = 0; t < n; t++) s->token[(pos + t) % DFL_WINDOW] = tokens[t];
    s->len = pos + n;
    if (s->len - s->from > DFL_WINDOW) s->from = s->len - DFL_WINDOW;
    if (!ok) s->from = s->len;
    return ok;
}

/* The context rows usable at position pos of the transcript tokens: rejected
 * rows are past it, and another transcript's rows differ from it. */
static uint32_t dfl_context_at(ds4_dflash2_state *s, const int *tokens, uint32_t pos) {
    if (s->len < pos || s->from > pos) s->from = pos;
    s->len = pos;
    uint32_t p = pos;
    while (p > s->from && s->token[(p - 1u) % DFL_WINDOW] == tokens[p - 1u]) p--;
    s->from = p;
    return pos - p;
}

/* Encode the block of the anchor at position s->len. */
static bool dfl_encode_block(const ds4_dflash2 *d, ds4_dflash2_state *s, const float *anchor_row) {
    if (s->len == s->from) return false;
    float *x = ds4_gpu_tensor_contents(s->x);
    memcpy(x, anchor_row, DFL_E * sizeof(float));
    for (uint32_t r = 1; r < DFL_ROWS; r++) memcpy(x + r * DFL_E, d->mask_row, DFL_E * sizeof(float));
    dfl_rope(s->rope, s->len, DFL_ROWS);
    bool ok = true;
    for (uint32_t il = 0; ok && il < DFL_LAYERS; il++) {
        const dfl_layer *l = &d->layer[il];
        ok = ds4_gpu_dflash2_norm(s->h, s->x, d->w, l->attn_norm, DFL_ROWS, DFL_E, DFL_EPS) &&
             ds4_gpu_dflash2_mm(s->dyn, s->h, d->w, l->attn_dyn, DFL_ROWS, DFL_E, 512u) &&
             ds4_gpu_dflash2_conv(s->c, s->h, s->dyn, d->w, l->attn_conv, NULL, DFL_ROWS, DFL_E) &&
             ds4_gpu_dflash2_mm(s->qkv, s->c, d->w, l->attn_qkv, DFL_ROWS, DFL_E, 2560u) &&
             ds4_gpu_dflash2_prep(s->q, s->k, s->v, s->qkv, d->w, l->attn_q_norm, l->attn_k_norm, s->rope, DFL_EPS) &&
             ds4_gpu_dflash2_attn(s->a, s->q, s->k, s->v, s->ring_k, s->ring_v, il, s->len, s->from) &&
             ds4_gpu_dflash2_mm(s->o, s->a, d->w, l->attn_output, DFL_ROWS, DFL_E, DFL_E) &&
             ds4_gpu_dflash2_conv(s->c, s->o, s->dyn, d->w, l->attn_conv, s->x, DFL_ROWS, DFL_E) &&
             ds4_gpu_dflash2_norm(s->h, s->c, d->w, l->ffn_norm, DFL_ROWS, DFL_E, DFL_EPS) &&
             ds4_gpu_dflash2_mm(s->dyn, s->h, d->w, l->ffn_dyn, DFL_ROWS, DFL_E, 512u) &&
             ds4_gpu_dflash2_conv(s->o, s->h, s->dyn, d->w, l->ffn_conv, NULL, DFL_ROWS, DFL_E) &&
             ds4_gpu_dflash2_mm(s->qkv, s->o, d->w, l->ffn_glu, DFL_ROWS, DFL_E, 12288u) &&
             ds4_gpu_dflash2_glu(s->a, s->qkv, DFL_ROWS, 6144u) &&
             ds4_gpu_dflash2_mm(s->o, s->a, d->w, l->ffn_down, DFL_ROWS, 6144u, DFL_E) &&
             ds4_gpu_dflash2_conv(s->x, s->o, s->dyn, d->w, l->ffn_conv, s->c, DFL_ROWS, DFL_E);
    }
    ds4_gpu_tensor *rows = ok ? ds4_gpu_tensor_view(s->x, DFL_E * sizeof(float), DFL_PROPOSALS * DFL_E * sizeof(float)) : NULL;
    ok = rows && ds4_gpu_dflash2_norm(s->h, rows, d->w, d->output_norm, DFL_PROPOSALS, DFL_E, DFL_EPS) &&
         (d->head ? ds4_gpu_dflash2_mm(s->logits, s->h, d->head, 0, DFL_PROPOSALS, DFL_E, d->head_rows)
                  : ds4_gpu_qwen4_few_mm_q8_tensor(s->logits, s->h, d->target->map, d->target->size, d->output,
                                                   DFL_PROPOSALS, DFL_E, d->head_rows)) &&
         ds4_gpu_dflash2_mm(s->z, s->h, d->w, d->selector, DFL_PROPOSALS, DFL_E, DFL_RANK);
    ds4_gpu_tensor_free(rows);
    return ok;
}

/* The indices of the 16 largest of x[0..n), in no order. */
static void dfl_top(const float *x, uint32_t n, uint32_t *id) {
    float v[DFL_TOPK], low = -INFINITY;
    uint32_t have = 0, at = 0;
    for (uint32_t i = 0; i < n; ) {
        /* skip blocks that hold nothing above the 16th */
        if (have == DFL_TOPK && n - i >= 64u) {
            float top = x[i];
            for (uint32_t j = 1; j < 64u; j++) top = x[i + j] > top ? x[i + j] : top;
            if (!(top > low)) { i += 64u; continue; }
        }
        const uint32_t end = n - i < 64u ? n : i + 64u;
        for (; i < end; i++) {
            if (have < DFL_TOPK) { v[have] = x[i]; id[have++] = i; }
            else if (x[i] > low) { v[at] = x[i]; id[at] = i; }
            else continue;
            if (have < DFL_TOPK) continue;
            at = 0;
            for (uint32_t j = 1; j < DFL_TOPK; j++) if (v[j] < v[at]) at = j;
            low = v[at];
        }
    }
}

static inline float dfl_bf16(uint16_t b) { union { uint32_t u; float f; } c = { (uint32_t)b << 16 }; return c.f; }

/* After the commands ran: the greedy chain of up to `want` proposals and the
 * selector's probability of each. */
static uint32_t dfl_select(const ds4_dflash2 *d, const ds4_dflash2_state *s, int anchor, uint32_t want, int *out, float *prob) {
    const float *logits = ds4_gpu_tensor_contents(s->logits), *z = ds4_gpu_tensor_contents(s->z);
    int prev = anchor;
    if (want > DFL_PROPOSALS) want = DFL_PROPOSALS;
    for (uint32_t r = 0; r < want; r++) {
        const float *row = logits + (uint64_t)r * d->head_rows;
        uint32_t id[DFL_TOPK];
        dfl_top(row, d->head_rows, id);
        float by[DFL_RANK], score[DFL_TOPK], sum = 0;
        const uint16_t *p = d->pred + (uint64_t)prev * DFL_RANK;
        for (uint32_t i = 0; i < DFL_RANK; i++) by[i] = dfl_bf16(p[i]) * z[r * DFL_RANK + i];
        uint32_t best = 0;
        for (uint32_t c = 0; c < DFL_TOPK; c++) {
            const int token = d->head_ids ? d->head_ids[id[c]] : (int)id[c];
            const uint16_t *q = d->succ + (uint64_t)token * DFL_RANK;
            float t = row[id[c]];
            for (uint32_t i = 0; i < DFL_RANK; i++) t += by[i] * dfl_bf16(q[i]);
            score[c] = t;
            if (t > score[best]) best = c;
        }
        for (uint32_t c = 0; c < DFL_TOPK; c++) sum += expf(score[c] - score[best]);
        prev = d->head_ids ? d->head_ids[id[best]] : (int)id[best];
        out[r] = prev;
        if (prob) prob[r] = 1.0f / sum;
    }
    return want;
}

/* Give a session's graph the drafter and the room a speculative verify needs. */
static bool qwen4_graph_attach_dflash(ds4_qwen4_gpu_graph *g, const ds4_dflash2 *d) {
    const uint32_t rows = g->cap_tokens < DFL_WINDOW ? g->cap_tokens : DFL_WINDOW;
    if (g->cap_tokens < DFL_ROWS || !g->snap_ple_hist) {
        fprintf(stderr, "ds4: a DFlash2 drafter needs --mtp and a prefill chunk of at least 8 tokens\n");
        return false;
    }
    if (g->n_logit_rows < DFL_ROWS) {
        ds4_gpu_tensor_free(g->logits);
        free(g->host_logits);
        g->n_logit_rows = DFL_ROWS;
        g->logits = qwen4_graph_alloc_f32((uint64_t)DFL_ROWS * DS4_N_VOCAB);
        g->host_logits = xmalloc((uint64_t)DFL_ROWS * DS4_N_VOCAB * sizeof(float));
    }
    g->dfl_w = d;
    g->dfl = dfl_state_new(d);
    g->dfl_tap = qwen4_graph_alloc_f32((uint64_t)rows * DFL_LAYERS * DFL_E);
    bool ok = g->logits && g->dfl && g->dfl_tap && qwen4_graph_ensure_snap0(g);
    for (uint32_t il = 0; ok && il < DS4_N_LAYER; il++) {
        if (!g->layer_lin_state[il]) continue;
        g->spec_raw[il] = qwen4_graph_alloc_f32((uint64_t)DFL_ROWS * DS4_N_LIN_CONV_DIM);
        g->spec_qkv[il] = qwen4_graph_alloc_f32((uint64_t)DFL_ROWS * DS4_N_LIN_CONV_DIM);
        g->spec_ga[il] = qwen4_graph_alloc_f32((uint64_t)DFL_ROWS * DS4_N_LIN_V_HEAD);
        g->spec_gb[il] = qwen4_graph_alloc_f32((uint64_t)DFL_ROWS * DS4_N_LIN_V_HEAD);
        ok = g->spec_raw[il] && g->spec_qkv[il] && g->spec_ga[il] && g->spec_gb[il];
    }
    return ok;
}

#define DFL_SWAP(a_, b_) do { ds4_gpu_tensor *t_ = (a_); (a_) = (b_); (b_) = t_; } while (0)

/* Run toks[0..T) from the live state, which moves to snap0 as it was; the
 * graph then stands after the last row. The rows' logits stay in g->logits.
 * On failure nothing changed. */
static bool qwen4_graph_spec_verify(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w, const int *toks, uint32_t T) {
    float unused;
    if (!g->dfl || T == 0 || T > DFL_ROWS) return false;
    g->snap_valid = g->snap2_valid = g->snap0_valid = g->span_snap_valid = false;
    g->snap_after_first = g->snap_after_second = false;
    memcpy(g->snap0_ple_prev, g->ple_prev, sizeof(g->ple_prev));
    g->snap0_pos = g->pos;
    g->snap0_mrope_delta = g->mrope_delta;
    g->spec_keep = g->verify_rows_exact = true;
    ds4_gpu_qwen4_set_verify_rows_exact(true);
    const bool ok = qwen4_graph_forward_tokens(g, m, w, toks, T, &unused, true);
    ds4_gpu_qwen4_set_verify_rows_exact(false);
    g->spec_keep = g->verify_rows_exact = false;
    if (!ok) {
        memcpy(g->ple_prev, g->snap0_ple_prev, sizeof(g->ple_prev));
        g->mrope_delta = g->snap0_mrope_delta;
        return false;
    }
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (!g->spec_raw[il]) continue;
        DFL_SWAP(g->layer_lin_state[il], g->snap0_lin_state[il]);
        DFL_SWAP(g->layer_lin_hist[il], g->snap0_lin_hist[il]);
    }
    DFL_SWAP(g->ple_hist, g->snap0_ple_hist);
    return true;
}

/* Encode the way back from the last verify's end to its first n rows. */
static bool qwen4_graph_spec_commit(ds4_qwen4_gpu_graph *g, const int *toks, uint32_t n) {
    bool ok = true;
    for (uint32_t il = 0; ok && il < DS4_N_LAYER; il++) {
        if (!g->spec_raw[il]) continue;
        ok = ds4_gpu_qwen4_gdn_advance_tensor(NULL, g->layer_lin_state[il], g->snap0_lin_state[il], g->spec_qkv[il],
                                              g->spec_ga[il], g->spec_gb[il], n, DS4_N_LIN_K_HEAD, DS4_N_LIN_V_HEAD,
                                              DS4_N_LIN_HEAD_DIM) &&
             ds4_gpu_qwen4_hist_advance_tensor(g->layer_lin_hist[il], g->spec_raw[il], g->snap0_lin_hist[il], n,
                                               DS4_N_LIN_CONV_DIM, DS4_N_LIN_CONV - 1u);
    }
    if (ok) ok = ds4_gpu_qwen4_hist_advance_tensor(g->ple_hist, g->ple_normed, g->snap0_ple_hist, n, DS4_N_EMBD * DS4_N_HC,
                                                   (DS4_N_PLE_CONV - 1u) * DS4_N_PLE_NGRAM) != 0;
    uint32_t ids[DS4_MAX_PLE_HEADS];
    memcpy(g->ple_prev, g->snap0_ple_prev, sizeof(g->ple_prev));
    for (uint32_t t = 0; t < n; t++) qwen4_ple_step(toks[t], g->ple_prev, ids);
    g->pos = g->snap0_pos + n;
    return ok;
}
