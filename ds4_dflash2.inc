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
    bool i4;                 /* the projections in w and head are 4-bit tiles, else Q8_0 */
    uint64_t fc, ctx_norm, ctx_kv, k_norms, output_norm, selector;
    dfl_layer layer[DFL_LAYERS];
    const uint16_t *pred, *succ;   /* BF16 [vocab][256], in the mapped file */
    const ds4_model *target;
    uint64_t output;         /* of the target's output matrix, Q8_0 */
    ds4_gpu_tensor *coarse;  /* that matrix in 4-bit tiles, or NULL */
    ds4_gpu_tensor *head;    /* its rows of a smaller vocabulary, or NULL */
    int32_t *head_ids;       /* their tokens */
    uint32_t head_rows;
    int32_t mask;
    float *mask_row;         /* the mask token's embedding */
    ds4_gpu_tensor *tiles;   /* the trunk's Q8_0 projections as DS4_QWEN4_FEW_Q8_TILES, or NULL */
    struct { const ds4_tensor *w; uint64_t at; } tiled[8u * DS4_MAX_LAYER];   /* by address */
    uint32_t n_tiled;
} ds4_dflash2;

/* One session's context and scratch. */
typedef struct ds4_dflash2_state {
    ds4_gpu_tensor *ring_k, *ring_v;   /* [5][2][2048][128] */
    ds4_gpu_tensor *ctx, *ctx_n, *ctx_kv, *ctx_rope;
    ds4_gpu_tensor *x, *h, *dyn, *c, *qkv, *q, *k, *v, *a, *o, *rope, *logits, *z;
    ds4_gpu_tensor *peaks;             /* [7][tiles]: the highest logit of every 32 (4-bit weights only) */
    ds4_gpu_tensor *screen;            /* of the target's output, ds4_gpu_qwen4_screened_mm_q8 */
    uint32_t from, len;      /* the rings hold positions from .. len - 1 */
    int32_t token[DFL_WINDOW];   /* of the rings' rows */
    int32_t ahead;           /* the anchor whose block was encoded last, for position len; -1: none */
    float run_tokens, run_ms;   /* tokens given and what they cost, the last 32 or so cycles' (dfl_select_tree) */
} ds4_dflash2_state;

static void dfl_free(ds4_dflash2 *d) {
    if (!d) return;
    ds4_gpu_tensor_free(d->w);
    ds4_gpu_tensor_free(d->coarse);
    ds4_gpu_tensor_free(d->tiles);
    ds4_gpu_tensor_free(d->head);
    free(d->head_ids);
    free(d->mask_row);
    free(d);
}

static void dfl_state_free(ds4_dflash2_state *s) {
    if (!s) return;
    ds4_gpu_tensor *all[] = { s->ring_k, s->ring_v, s->ctx, s->ctx_n, s->ctx_kv, s->ctx_rope, s->x, s->h, s->dyn, s->c,
                              s->qkv, s->q, s->k, s->v, s->a, s->o, s->rope, s->logits, s->z, s->peaks, s->screen };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
    free(s);
}

/* Q8_0 rows in the 4-bit tiles of kernel_qwen4_few_mm_i4. */
typedef struct {
    const uint8_t *src;    /* rows of `in` columns */
    const int32_t *id;     /* the source row of each, NULL: in order */
    uint8_t *dst;
    uint32_t in, rows;
} dfl_i4;

static void dfl_i4_tile(void *ctx, size_t tile) {
    const dfl_i4 *j = ctx;
    const uint32_t blocks = j->in / 32u;
    uint8_t *dst = j->dst + (uint64_t)tile * j->in * DS4_QWEN4_I4_TILE_COLUMN;
    memset(dst, 0, (size_t)j->in * DS4_QWEN4_I4_TILE_COLUMN);
    for (uint32_t r = 0; r < 32u && tile * 32u + r < j->rows; r++) {
        const uint64_t row = j->id ? (uint64_t)j->id[tile * 32u + r] : tile * 32u + r;
        const uint8_t *src = j->src + row * blocks * 34u;
        for (uint32_t b = 0; b < blocks; b++, src += 34) {
            uint8_t *out = dst + b * 32u * DS4_QWEN4_I4_TILE_COLUMN;
            float q[32], n[32], peak = 0, step = 0, fit = 0, best = 0;
            for (int i = 0; i < 32; i++) { q[i] = (int8_t)src[2 + i]; peak = fmaxf(peak, fabsf(q[i])); }
            if (peak == 0) continue;
            /* the step whose rounded codes, at their best scale, miss q the least */
            for (int k = 0; k < 24; k++) {
                const float inv = 7.0f / (peak * (0.4f + 0.03f * k));
                float nq = 0, nn = 0;
                for (int i = 0; i < 32; i++) {
                    const float c = fminf(fmaxf(rintf(q[i] * inv), -8.0f), 7.0f);
                    nq += c * q[i];
                    nn += c * c;
                }
                if (nn > 0 && nq * nq / nn > best) { best = nq * nq / nn; step = inv; fit = nq / nn; }
            }
            for (int i = 0; i < 32; i++) n[i] = fminf(fmaxf(rintf(q[i] * step), -8.0f), 7.0f);
            for (int i = 0; i < 16; i++) out[r * 16u + i] = (uint8_t)(((int)n[2 * i] & 15) | ((int)n[2 * i + 1] & 15) << 4);
            uint16_t d;
            memcpy(&d, src, 2);
            d = f32_to_f16(f16_to_f32(d) * fit);
            memcpy(out + 512u + r * 2u, &d, 2);
        }
    }
}

static void dfl_i4_write(uint8_t *dst, const uint8_t *src, const int32_t *id, uint32_t in, uint32_t rows) {
    dfl_i4 j = { .src = src, .id = id, .dst = dst, .in = in, .rows = rows };
    dispatch_apply_f((rows + 31u) / 32u, DISPATCH_APPLY_AUTO, &j, dfl_i4_tile);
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
    const uint8_t *src = tensor_data(m, out);
    if (d->i4) {
        d->coarse = ds4_gpu_tensor_alloc(ds4_gpu_qwen4_i4_bytes(DFL_E, (uint32_t)V));
        if (!d->coarse) return false;
        dfl_i4_write(ds4_gpu_tensor_contents(d->coarse), src, NULL, DFL_E, (uint32_t)V);
    }
    if (!n) return true;
    d->head = ds4_gpu_tensor_alloc(d->i4 ? ds4_gpu_qwen4_i4_bytes(DFL_E, n) : n * row);
    if (!d->head) return false;
    uint8_t *dst = ds4_gpu_tensor_contents(d->head);
    if (d->i4) {
        dfl_i4_write(dst, src, d->head_ids, DFL_E, n);
        return true;
    }
    for (uint32_t i = 0; i < n; i++) memcpy(dst + i * row, src + (uint64_t)d->head_ids[i] * row, row);
    return true;
}

typedef struct { const uint8_t *src; uint8_t *dst; uint32_t blocks, rows; } dfl_q8;

static void dfl_q8_tile(void *ctx, size_t tile) {
    const dfl_q8 *j = ctx;
    uint8_t *dst = j->dst + (uint64_t)tile * j->blocks * DS4_QWEN4_Q8_TILE_BLOCK;
    for (uint32_t r = 0; r < 32u; r++) {
        const uint8_t *src = j->src + ((uint64_t)tile * 32u + r) * j->blocks * 34u;
        const bool live = tile * 32u + r < j->rows;
        for (uint32_t b = 0; b < j->blocks; b++) {
            uint8_t *out = dst + (uint64_t)b * DS4_QWEN4_Q8_TILE_BLOCK;
            if (live) { memcpy(out + r * 32u, src + b * 34u + 2u, 32u); memcpy(out + 1024u + r * 2u, src + b * 34u, 2u); }
            else { memset(out + r * 32u, 0, 32u); memset(out + 1024u + r * 2u, 0, 2u); }
        }
    }
}

static void dfl_q8_write(uint8_t *dst, const uint8_t *src, uint32_t in, uint32_t rows) {
    dfl_q8 j = { .src = src, .dst = dst, .blocks = in / 32u, .rows = rows };
    dispatch_apply_f((rows + 31u) / 32u, DISPATCH_APPLY_AUTO, &j, dfl_q8_tile);
}

/* Copies the trunk's wide Q8_0 projections, 1.4 GB, into the order a verify
 * reads them in.  It goes on without them when that fails, when memory is short
 * enough to stream experts, or with DS4_QWEN4_SPEC_TILES=0. */
static void dfl_tiles_load(ds4_dflash2 *d, const ds4_model *m, const ds4_weights *w) {
    const char *env = getenv("DS4_QWEN4_SPEC_TILES");
    if ((env && env[0] == '0') || ds4_gpu_ssd_streaming_enabled()) return;
    uint64_t bytes = 0;
    uint32_t n = 0;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        const ds4_tensor *const of[] = { l->lin_qkv, l->lin_gate, l->lin_alpha, l->lin_beta, l->lin_out,
                                         l->attn_q, l->attn_k, l->attn_v, l->attn_output };
        for (size_t i = 0; i < sizeof(of) / sizeof(of[0]); i++) {
            if (!of[i] || of[i]->type != DS4_TENSOR_Q8_0 || of[i]->ndim != 2 || (of[i]->dim[0] % 32u) != 0 ||
                n == sizeof(d->tiled) / sizeof(d->tiled[0])) continue;
            uint32_t at = n++;
            for (; at > 0 && d->tiled[at - 1u].w > of[i]; at--) d->tiled[at] = d->tiled[at - 1u];
            d->tiled[at].w = of[i];
            d->tiled[at].at = bytes;
            bytes += (of[i]->dim[1] + 31u) / 32u * (of[i]->dim[0] / 32u) * DS4_QWEN4_Q8_TILE_BLOCK;
        }
    }
    if (!n || !(d->tiles = ds4_gpu_tensor_alloc(bytes))) return;
    for (uint32_t i = 0; i < n; i++) {
        const ds4_tensor *t = d->tiled[i].w;
        dfl_q8_write((uint8_t *)ds4_gpu_tensor_contents(d->tiles) + d->tiled[i].at, tensor_data(m, t), (uint32_t)t->dim[0], (uint32_t)t->dim[1]);
    }
    d->n_tiled = n;
}

static const ds4_gpu_tensor *dfl_tiled(const ds4_dflash2 *d, const ds4_tensor *w, uint64_t *at) {
    uint32_t lo = 0, hi = d->n_tiled;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2u;
        if (d->tiled[mid].w < w) lo = mid + 1u; else hi = mid;
    }
    if (lo == d->n_tiled || d->tiled[lo].w != w) return NULL;
    *at = d->tiled[lo].at;
    return d->tiles;
}

static ds4_dflash2 *dfl_load(const ds4_model *f, const ds4_model *m, const ds4_weights *w) {
    if (!ds4_model_is_qwen4_35b() || !ds4_gpu_dflash2_available()) {
        fprintf(stderr, "ds4: a DFlash2 drafter runs beside Qwen4-35B on a GPU with tensor ops\n");
        return NULL;
    }
    ds4_dflash2 *d = xcalloc(1, sizeof(*d));
    const char *i4 = getenv("DS4_QWEN4_DFLASH_I4");
    d->i4 = ds4_gpu_qwen4_i4_available() && !(i4 && i4[0] == '0');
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
    uint64_t size[ALL], bytes = 0;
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
        size[i] = d->i4 && type == DS4_TENSOR_Q8_0 ? ds4_gpu_qwen4_i4_bytes((uint32_t)in, (uint32_t)rows) : t->bytes;
        bytes += size[i] = (size[i] + 255u) & ~(uint64_t)255u;
    }
    d->k_norms = bytes;   /* the layers' key norms once more, side by side */
    if (ok) ok = (d->w = ds4_gpu_tensor_alloc(bytes + DFL_LAYERS * 512u)) != NULL;
    if (ok) {
        uint8_t *dst = ds4_gpu_tensor_contents(d->w);
        bytes = 0;
        for (uint32_t i = 0; i < ALL; i++) {
            const ds4_tensor *t = found[i];
            if (d->i4 && t->type == DS4_TENSOR_Q8_0) dfl_i4_write(dst + bytes, tensor_data(f, t), NULL, (uint32_t)t->dim[0], (uint32_t)t->dim[1]);
            else memcpy(dst + bytes, tensor_data(f, t), t->bytes);
            bytes += size[i];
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
    dfl_tiles_load(d, m, w);
    return d;
}

static ds4_dflash2_state *dfl_state_new(const ds4_dflash2 *d) {
    ds4_dflash2_state *s = xcalloc(1, sizeof(*s));
    s->ahead = -1;
    const struct { ds4_gpu_tensor **t; uint64_t floats; } all[] = {
        { &s->ring_k, 10ull * DFL_WINDOW * 128u }, { &s->ring_v, 10ull * DFL_WINDOW * 128u },
        { &s->ctx, DFL_CTX_ROWS * DFL_E }, { &s->ctx_n, DFL_CTX_ROWS * DFL_E },
        { &s->ctx_kv, DFL_CTX_ROWS * DFL_LAYERS * 512u }, { &s->ctx_rope, DFL_WINDOW * 128u },
        { &s->x, DFL_ROWS * DFL_E }, { &s->h, DFL_ROWS * DFL_E }, { &s->dyn, DFL_ROWS * 512u }, { &s->c, DFL_ROWS * DFL_E },
        { &s->qkv, DFL_ROWS * 12288u }, { &s->q, DFL_ROWS * DFL_E }, { &s->k, DFL_ROWS * 256u }, { &s->v, DFL_ROWS * 256u },
        { &s->a, DFL_ROWS * 6144u }, { &s->o, DFL_ROWS * DFL_E }, { &s->rope, DFL_ROWS * 128u },
        { &s->logits, (uint64_t)DFL_PROPOSALS * d->head_rows }, { &s->z, DFL_PROPOSALS * DFL_RANK },
        { &s->peaks, (uint64_t)DFL_PROPOSALS * ((d->head_rows + 31u) / 32u) },
        { &s->screen, ds4_gpu_qwen4_screen_floats(DS4_N_VOCAB) },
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

/* Encode the keys and values, s->ctx_kv, of n <= DFL_CTX_ROWS tap rows [n][5][E]. */
static bool dfl_encode_rows(const ds4_dflash2 *d, ds4_dflash2_state *s, const ds4_gpu_tensor *taps, uint32_t n) {
    return ds4_gpu_dflash2_mm(s->ctx, taps, d->w, d->fc, n, DFL_LAYERS * DFL_E, DFL_E, d->i4) &&
           ds4_gpu_dflash2_norm(s->ctx_n, s->ctx, d->w, d->ctx_norm, n, DFL_E, DFL_EPS) &&
           ds4_gpu_dflash2_mm(s->ctx_kv, s->ctx_n, d->w, d->ctx_kv, n, DFL_E, DFL_LAYERS * 512u, d->i4);
}

/* Encode the context of tokens [0, n) at positions pos .. pos + n - 1 from their
 * tap rows [n][5][E], or if rows is given from what dfl_encode_rows made of
 * those rows. A gap drops what the rings held; a step back keeps what is before
 * pos. The rope table must not be in flight. */
static bool dfl_encode_context(const ds4_dflash2 *d, ds4_dflash2_state *s, const ds4_gpu_tensor *taps, const uint8_t *rows,
                               const int *tokens, uint32_t pos, uint32_t n) {
    s->ahead = -1;
    if (n == 0 || n > DFL_WINDOW) return false;
    if (pos > s->len || pos < s->from) s->from = pos;
    dfl_rope(s->ctx_rope, pos, n);
    bool ok = true;
    for (uint32_t t = 0, k; ok && t < n; t += k) {
        const uint64_t row = DFL_LAYERS * DFL_E * sizeof(float), kv_row = DFL_LAYERS * 512u * sizeof(float);
        const uint32_t from = rows ? rows[t] : 0;
        if (rows) for (k = 1; t + k < n && rows[t + k] == from + k; k++) {}   /* a run of them */
        else k = n - t < DFL_CTX_ROWS ? n - t : DFL_CTX_ROWS;
        ds4_gpu_tensor *in = rows ? NULL : ds4_gpu_tensor_view(taps, t * row, k * row);
        ds4_gpu_tensor *kv = ds4_gpu_tensor_view(s->ctx_kv, from * kv_row, k * kv_row);
        ds4_gpu_tensor *rope = ds4_gpu_tensor_view(s->ctx_rope, t * 512ull, k * 512ull);
        ok = kv && rope && (rows || (in && dfl_encode_rows(d, s, in, k))) &&
             ds4_gpu_dflash2_store(s->ring_k, s->ring_v, kv, d->w, d->k_norms, rope, pos + t, k, DFL_EPS);
        ds4_gpu_tensor_free(rope);
        ds4_gpu_tensor_free(kv);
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
    const uint32_t len = s->len, from = s->from;
    if (s->len < pos || s->from > pos) s->from = pos;
    s->len = pos;
    uint32_t p = pos;
    while (p > s->from && s->token[(p - 1u) % DFL_WINDOW] == tokens[p - 1u]) p--;
    s->from = p;
    if (s->len != len || s->from != from) s->ahead = -1;
    return pos - p;
}

/* Encode the block of the anchor at position s->len. The block before must
 * not be in flight. */
static bool dfl_encode_block(const ds4_dflash2 *d, ds4_dflash2_state *s, int anchor, const float *anchor_row) {
    s->ahead = -1;
    if (s->len == s->from) return false;
    float *x = ds4_gpu_tensor_contents(s->x);
    memcpy(x, anchor_row, DFL_E * sizeof(float));
    for (uint32_t r = 1; r < DFL_ROWS; r++) memcpy(x + r * DFL_E, d->mask_row, DFL_E * sizeof(float));
    dfl_rope(s->rope, s->len, DFL_ROWS);
    bool ok = true;
    for (uint32_t il = 0; ok && il < DFL_LAYERS; il++) {
        const dfl_layer *l = &d->layer[il];
        ok = ds4_gpu_dflash2_norm(s->h, s->x, d->w, l->attn_norm, DFL_ROWS, DFL_E, DFL_EPS) &&
             ds4_gpu_dflash2_mm(s->dyn, s->h, d->w, l->attn_dyn, DFL_ROWS, DFL_E, 512u, d->i4) &&
             ds4_gpu_dflash2_conv(s->c, s->h, s->dyn, d->w, l->attn_conv, NULL, DFL_ROWS, DFL_E) &&
             ds4_gpu_dflash2_mm(s->qkv, s->c, d->w, l->attn_qkv, DFL_ROWS, DFL_E, 2560u, d->i4) &&
             ds4_gpu_dflash2_prep(s->q, s->k, s->v, s->qkv, d->w, l->attn_q_norm, l->attn_k_norm, s->rope, DFL_EPS) &&
             ds4_gpu_dflash2_attn(s->a, s->q, s->k, s->v, s->ring_k, s->ring_v, il, s->len, s->from) &&
             ds4_gpu_dflash2_mm(s->o, s->a, d->w, l->attn_output, DFL_ROWS, DFL_E, DFL_E, d->i4) &&
             ds4_gpu_dflash2_conv(s->c, s->o, s->dyn, d->w, l->attn_conv, s->x, DFL_ROWS, DFL_E) &&
             ds4_gpu_dflash2_norm(s->h, s->c, d->w, l->ffn_norm, DFL_ROWS, DFL_E, DFL_EPS) &&
             ds4_gpu_dflash2_mm(s->dyn, s->h, d->w, l->ffn_dyn, DFL_ROWS, DFL_E, 512u, d->i4) &&
             ds4_gpu_dflash2_conv(s->o, s->h, s->dyn, d->w, l->ffn_conv, NULL, DFL_ROWS, DFL_E) &&
             ds4_gpu_dflash2_mm(s->qkv, s->o, d->w, l->ffn_glu, DFL_ROWS, DFL_E, 12288u, d->i4) &&
             ds4_gpu_dflash2_glu(s->a, s->qkv, DFL_ROWS, 6144u) &&
             ds4_gpu_dflash2_mm(s->o, s->a, d->w, l->ffn_down, DFL_ROWS, 6144u, DFL_E, d->i4) &&
             ds4_gpu_dflash2_conv(s->x, s->o, s->dyn, d->w, l->ffn_conv, s->c, DFL_ROWS, DFL_E);
    }
    ds4_gpu_tensor *rows = ok ? ds4_gpu_tensor_view(s->x, DFL_E * sizeof(float), DFL_PROPOSALS * DFL_E * sizeof(float)) : NULL;
    ok = rows && ds4_gpu_dflash2_norm(s->h, rows, d->w, d->output_norm, DFL_PROPOSALS, DFL_E, DFL_EPS) &&
         (d->i4 ? ds4_gpu_dflash2_head(s->logits, s->peaks, s->h, d->head ? d->head : d->coarse, DFL_PROPOSALS, DFL_E, d->head_rows)
          : d->head ? ds4_gpu_dflash2_mm(s->logits, s->h, d->head, 0, DFL_PROPOSALS, DFL_E, d->head_rows, false)
                  : ds4_gpu_qwen4_few_mm_q8_tensor(s->logits, s->h, d->target->map, d->target->size, d->output,
                                                   DFL_PROPOSALS, DFL_E, d->head_rows)) &&
         ds4_gpu_dflash2_mm(s->z, s->h, d->w, d->selector, DFL_PROPOSALS, DFL_E, DFL_RANK, d->i4);
    ds4_gpu_tensor_free(rows);
    if (ok) s->ahead = anchor;
    return ok;
}

/* The indices of the 16 largest of x[0..n), in no order.  peak: the largest of
 * every 32 values, or NULL. */
static void dfl_top(const float *x, const float *peak, uint32_t n, uint32_t *id) {
    float v[DFL_TOPK], low = DS4_NEG_INF;
    uint32_t have = 0, at = 0;
    for (uint32_t i = 0; i < n; ) {
        /* skip blocks that hold nothing above the 16th */
        if (have == DFL_TOPK && peak) {
            while (i < n && !(peak[i / 32u] > low)) i += 32u;
            if (i >= n) break;
        } else if (have == DFL_TOPK && n - i >= 64u) {
            float top = x[i];
            for (uint32_t j = 1; j < 64u; j++) top = x[i + j] > top ? x[i + j] : top;
            if (!(top > low)) { i += 64u; continue; }
        }
        const uint32_t step = peak ? 32u : 64u, end = n - i < step ? n : i + step;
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

/* After the commands ran: the 16 likeliest tokens of each position, and what
 * the selector makes of them after a given token. */
typedef struct {
    const ds4_dflash2 *d;
    const float *logits, *z, *peaks;
    uint32_t id[DFL_PROPOSALS][DFL_TOPK], known;
} dfl_choice;

static dfl_choice dfl_choice_of(const ds4_dflash2 *d, const ds4_dflash2_state *s) {
    return (dfl_choice){ .d = d, .logits = ds4_gpu_tensor_contents(s->logits), .z = ds4_gpu_tensor_contents(s->z),
                         .peaks = d->i4 ? ds4_gpu_tensor_contents(s->peaks) : NULL };
}

static int dfl_token(const dfl_choice *c, uint32_t r, uint32_t k) {
    return c->d->head_ids ? c->d->head_ids[c->id[r][k]] : (int)c->id[r][k];
}

/* prob: of each of position r's 16 after token prev. */
static void dfl_probs(dfl_choice *c, uint32_t r, int prev, float *prob) {
    const float *row = c->logits + (uint64_t)r * c->d->head_rows;
    if (!(c->known >> r & 1u)) {
        dfl_top(row, c->peaks ? c->peaks + (size_t)r * ((c->d->head_rows + 31u) / 32u) : NULL, c->d->head_rows, c->id[r]);
        c->known |= 1u << r;
    }
    float by[DFL_RANK], best = 0, sum = 0;
    const uint16_t *p = c->d->pred + (uint64_t)prev * DFL_RANK;
    for (uint32_t i = 0; i < DFL_RANK; i++) by[i] = dfl_bf16(p[i]) * c->z[r * DFL_RANK + i];
    for (uint32_t k = 0; k < DFL_TOPK; k++) {
        const uint16_t *q = c->d->succ + (uint64_t)dfl_token(c, r, k) * DFL_RANK;
        float t = row[c->id[r][k]];
        for (uint32_t i = 0; i < DFL_RANK; i++) t += by[i] * dfl_bf16(q[i]);
        prob[k] = t;
        if (k == 0 || t > best) best = t;
    }
    for (uint32_t k = 0; k < DFL_TOPK; k++) sum += prob[k] = expf(prob[k] - best);
    for (uint32_t k = 0; k < DFL_TOPK; k++) prob[k] /= sum;
}

/* The likeliest one not taken yet, or DFL_TOPK. */
static uint32_t dfl_best(const float *prob, uint32_t taken) {
    uint32_t best = DFL_TOPK;
    for (uint32_t k = 0; k < DFL_TOPK; k++) if (!(taken >> k & 1u) && (best == DFL_TOPK || prob[k] > prob[best])) best = k;
    return best;
}

/* The greedy chain of `want` proposals and the selector's probability of each. */
static void dfl_select(const ds4_dflash2 *d, const ds4_dflash2_state *s, int anchor, uint32_t want, int *out, float *prob) {
    dfl_choice c = dfl_choice_of(d, s);
    for (uint32_t r = 0; r < want; r++) {
        float p[DFL_TOPK];
        dfl_probs(&c, r, r ? out[r - 1u] : anchor, p);
        const uint32_t k = dfl_best(p, 0);
        out[r] = dfl_token(&c, r, k);
        if (prob) prob[r] = p[k];
    }
}

/* How often the target takes a proposal at depth r whose elders it took: the
 * selector is too sure of itself.  Fitted on 46 texts at the temperatures the
 * model runs at, 1.0 and 0.7. */
static float dfl_calibrate(float q, uint32_t r) {
    static const float slope = 0.78f, bias[DFL_PROPOSALS] = { -0.56f, -0.62f, -0.58f, -0.57f, -0.52f, -0.43f, -0.50f };
    q = fminf(fmaxf(q, 1e-6f), 1.0f - 1e-6f);
    return 1.0f / (1.0f + expf(-(slope * logf(q / (1.0f - q)) + bias[r])));
}

/* A network of 233 numbers that turns what the selector makes of a position's
 * 16 tokens and the noise the verify will draw them by into how often each of
 * them is drawn after elders that were (dfl_weigh_noise): one part scores a
 * token from its own numbers and its best rival's, one the case that a token
 * outside the 16 is drawn.  Fitted to 163 texts at the live settings (0.7 and
 * 1.0, top_k 20, top_p 0.95, min_p 0.05); at others it only guesses worse. */
static const float dfl_noise_in[9][8] = {
    { 0.9299f, -1.143f, 0.1288f, 2.697f, 0.173f, 0.9607f, 2.508f, -1.679f },
    { -0.6733f, 1.304f, 0.2001f, 0.05536f, 0.04461f, -0.04978f, 0.4665f, -0.2757f },
    { -0.1125f, 0.5207f, -0.2227f, -0.219f, -0.07444f, 0.001155f, -0.3113f, 0.127f },
    { 0.499f, 0.03014f, 0.03205f, -0.1733f, -0.4851f, 0.202f, 0.1915f, -0.0135f },
    { 0.699f, 0.06496f, -0.2491f, 0.1169f, -0.4315f, -0.07305f, 0.06905f, -0.02047f },
    { -0.3417f, -0.1035f, 0.9494f, -0.3738f, -0.06615f, -0.1121f, -0.3135f, 0.6699f },
    { -0.02268f, -0.2886f, -0.3032f, -2.469f, -0.03432f, -0.1698f, -3.865f, -0.06513f },
    { 0.3589f, 2.129f, 0.0259f, 0.5053f, 1.904f, 1.135f, -0.3006f, 0.5169f },
    { -0.9249f, -0.01056f, -0.02358f, 0.5603f, 0.001209f, -1.513f, 0.2112f, -0.2421f },
};
static const float dfl_noise_in0[8] = { -0.2902f, -0.3042f, 0.7636f, -0.1871f, 0.2575f, -0.3989f, -0.4203f, -0.2705f };
static const float dfl_noise_mid[8][8] = {
    { -0.7818f, 0.6041f, 0.474f, -0.8407f, 0.4067f, -0.3347f, -0.6195f, 0.4855f },
    { -1.294f, -1.503f, -0.7244f, 0.0733f, 0.4882f, 1.325f, -0.004312f, -0.5434f },
    { 0.01486f, -0.43f, 0.1968f, -0.3294f, 0.262f, 0.444f, 0.8121f, 1.088f },
    { 0.2215f, -0.1827f, -0.1597f, -0.8625f, 0.9811f, 0.5383f, -0.009602f, -0.1631f },
    { 0.3393f, 0.575f, 1.173f, -1.173f, 0.6188f, -0.3646f, 0.2528f, 1.113f },
    { -0.2563f, -0.03575f, 0.5665f, -1.225f, 1.038f, -0.1274f, 0.2865f, 0.1045f },
    { 0.5389f, -0.1071f, 0.1978f, -1.04f, 0.4344f, -0.2598f, 0.3758f, -0.5454f },
    { -0.6046f, -0.16f, -0.2981f, -0.9839f, -0.6514f, 0.1736f, -0.4398f, -0.653f },
};
static const float dfl_noise_mid0[8] = { 0.0154f, 0.03438f, 0.213f, 0.3071f, 0.08081f, 0.008112f, 0.003647f, 0.4823f };
static const float dfl_noise_out[8] = { 0.1956f, 0.1399f, 0.3585f, -0.6593f, 0.429f, -0.04603f, 0.243f, 0.9002f };
static const float dfl_noise_line[2] = { 0.6325f, 0.2806f };
static const float dfl_none_in[6][8] = {
    { -0.4504f, 0.6133f, 1.151f, -0.4071f, 1.197f, 0.5046f, 1.881f, -0.4376f },
    { 0.8698f, 0.918f, 0.5177f, 0.4404f, 0.7331f, 0.1286f, 0.7257f, -0.381f },
    { -0.08138f, -0.1107f, 0.055f, -0.1593f, 0.3459f, -0.09215f, -0.1099f, -0.3956f },
    { 0.4267f, 0.3802f, 0.578f, 0.2224f, 0.6651f, 0.3017f, 1.167f, -0.109f },
    { 0.05719f, 0.1175f, -0.04063f, -0.05037f, -0.01885f, 0.08136f, -0.009109f, -0.1802f },
    { -1.662f, 0.1375f, 0.04822f, 1.266f, 0.283f, -0.001649f, 0.08774f, -0.1215f },
};
static const float dfl_none_in0[8] = { 0.68f, -0.5853f, -0.511f, 1.189f, -0.1681f, -0.6522f, -0.5655f, 0.321f };
static const float dfl_none_out[8] = { -0.9144f, 0.7635f, 0.9307f, -0.8415f, 0.6819f, 0.7029f, 1.262f, -0.5293f };
static const float dfl_none_out0[7] = { -3.498f, -2.899f, -2.721f, -2.552f, -2.428f, -2.316f, -2.219f };

/* prob: of position r's 16 by the selector alone, replaced by those with the
 * noise that the generator's number `number` gives. */
static void dfl_weigh_noise(const dfl_choice *c, uint32_t r, uint64_t number, float temperature, float *prob) {
    enum { W = 8 };
    const float low = -2.9957323f, t = fminf(fmaxf(temperature, 0.7f), 1.0f), deep = (float)r / 3.0f;   /* low: log 0.05 */
    float q[DFL_TOPK], m[DFL_TOPK], g[DFL_TOPK], v[DFL_TOPK], kept[DFL_TOPK], flat = 0;
    uint32_t top = 0, v0 = 0, k0 = 0;   /* the best by log probability, with the noise, and of those the filter likely keeps */
    float l2 = DS4_NEG_INF, v2 = DS4_NEG_INF, k2 = DS4_NEG_INF;   /* the second best of each */
    for (uint32_t k = 0; k < DFL_TOPK; k++) {
        q[k] = logf(fmaxf(prob[k], 2.0611537e-9f));   /* e^-20 */
        flat -= prob[k] * q[k];
        if (q[k] > q[top]) top = k;
    }
    for (uint32_t k = 0; k < DFL_TOPK; k++) {
        m[k] = (q[k] - q[top]) / temperature;
        g[k] = sample_gumbel(number, dfl_token(c, r, k));
        v[k] = m[k] + g[k];
        kept[k] = m[k] > low ? v[k] : -9.0f;
        if (v[k] > v[v0]) v0 = k;
        if (kept[k] > kept[k0]) k0 = k;
    }
    for (uint32_t k = 0; k < DFL_TOPK; k++) {
        if (k != top && m[k] > l2) l2 = m[k];
        if (k != v0 && v[k] > v2) v2 = v[k];
        if (k != k0 && kept[k] > k2) k2 = kept[k];
    }
    const float all[6] = { flat, t, deep, q[top] / temperature, kept[k0] / 3.0f, l2 / 3.0f };
    float score[DFL_TOPK], none = dfl_none_out0[r], best, sum;
    for (uint32_t j = 0; j < W; j++) {
        float x = dfl_none_in0[j];
        for (uint32_t i = 0; i < 6u; i++) x += all[i] * dfl_none_in[i][j];
        none += tanhf(x) * dfl_none_out[j];
    }
    best = none;
    for (uint32_t k = 0; k < DFL_TOPK; k++) {
        const float in[9] = { q[k] / 4.0f, fmaxf(k == top ? -l2 : m[k], -9.0f) / 3.0f, expf(m[k]), g[k] / 2.0f,
                              fminf(fmaxf(v[k] - (k == v0 ? v2 : v[v0]), -6.0f), 6.0f) / 3.0f,
                              fminf(fmaxf(kept[k] - (k == k0 ? k2 : kept[k0]), -6.0f), 6.0f) / 3.0f, flat, t, deep };
        float mid[W];
        for (uint32_t j = 0; j < W; j++) mid[j] = dfl_noise_in0[j];
        for (uint32_t i = 0; i < 9u; i++) for (uint32_t j = 0; j < W; j++) mid[j] += in[i] * dfl_noise_in[i][j];
        float out[W];
        for (uint32_t j = 0; j < W; j++) out[j] = dfl_noise_mid0[j];
        for (uint32_t i = 0; i < W; i++) { const float x = tanhf(mid[i]); for (uint32_t j = 0; j < W; j++) out[j] += x * dfl_noise_mid[i][j]; }
        score[k] = dfl_noise_line[0] * m[k] + dfl_noise_line[1] * g[k];
        for (uint32_t j = 0; j < W; j++) score[k] += tanhf(out[j]) * dfl_noise_out[j];
        if (score[k] > best) best = score[k];
    }
    sum = expf(none - best);
    for (uint32_t k = 0; k < DFL_TOPK; k++) sum += prob[k] = expf(score[k] - best);
    for (uint32_t k = 0; k < DFL_TOPK; k++) prob[k] /= sum;
}

/* The cost of a cycle with 1..8 rows, less what each token given adds (0.24
 * ms, which weighs the same on every choice): M5 Pro, Q5_K_XL, sizes drawn at
 * random.  A third row costs little, the kernels for few rows start there. */
static const float dfl_cycle_ms[DFL_ROWS + 1u] = { 0, 18.8f, 19.7f, 20.3f, 21.6f, 22.5f, 23.4f, 24.2f, 24.9f };

/* What a cycle gave.  The choice of rows needs the rate the text runs at. */
static void dfl_note_cycle(ds4_dflash2_state *s, uint32_t rows, uint32_t tokens) {
    if (!(s->run_ms > 0)) { s->run_ms = 32.0f * 23.0f; s->run_tokens = 0.12f * s->run_ms; }
    s->run_tokens += (float)tokens - s->run_tokens / 32.0f;
    s->run_ms += dfl_cycle_ms[rows] - s->run_ms / 32.0f;
}

/* The proposals that bring the text on fastest: a tree under toks[0], grown by
 * the likeliest row, of up to `rows` rows and `cap` on one path; without
 * `branch` a chain.  A row is worth its time when it gives more tokens than
 * the text gets in that time elsewhere, so of all sizes the one with the most
 * tokens above the running rate is taken; the most tokens a millisecond of
 * this cycle alone would spend too much on the cycles that give little.  toks[r]
 * follows toks[parent[r]], and the likeliest path comes first.  rng: the
 * generator the verify is about to draw by noise with, or NULL.  Returns the
 * number of rows. */
static uint32_t dfl_select_tree(const ds4_dflash2 *d, const ds4_dflash2_state *s, bool branch, uint32_t rows, uint32_t cap,
                                const uint64_t *rng, float temperature, int *toks, uint8_t *parent) {
    enum { CHILDREN = 4 };
    uint64_t number[DFL_PROPOSALS], ahead = rng ? *rng : 0;   /* one for every token on the way down */
    for (uint32_t r = 0; rng && r < DFL_PROPOSALS; r++) number[r] = sample_rng_next(&ahead);
    dfl_choice c = dfl_choice_of(d, s);
    struct {
        float prob[DFL_TOPK], reach;      /* of its children; that the target gets here */
        float next, used;                 /* reach of its likeliest child left, sum of those it has */
        uint32_t taken, best;
        uint32_t depth, parent, children;
        int token;
    } row[DFL_ROWS];
    uint32_t n = 0, T = 1;
    float expect = 0, most = 0;
    const float rate = s->run_ms > 0 ? s->run_tokens / s->run_ms : 0.12f;
    for (uint32_t from = 0, k = 0; ; ) {
        /* the new row: child k of row `from` */
        row[n].token = n ? dfl_token(&c, row[from].depth, k) : toks[0];
        row[n].parent = from;
        row[n].depth = n ? row[from].depth + 1u : 0;
        row[n].reach = n ? row[from].next : 1.0f;
        row[n].taken = row[n].children = 0;
        row[n].used = row[n].next = 0;
        if (n) {
            row[from].taken |= 1u << k;
            row[from].used += row[from].next / row[from].reach;
            row[from].children++;
        }
        expect += row[n].reach;
        if (row[n].depth + 1u < cap) {
            dfl_probs(&c, row[n].depth, row[n].token, row[n].prob);
            if (rng) dfl_weigh_noise(&c, row[n].depth, number[row[n].depth], temperature, row[n].prob);
        }
        const uint32_t grown[2] = { n++, from };
        const float gain = expect - rate * dfl_cycle_ms[n];
        if (n == 2u || (n > 2u && gain > most)) { most = gain; T = n; }
        if (n == rows) break;
        for (int i = 0; i < 2; i++) {
            const uint32_t r = grown[i];
            row[r].next = 0;
            if (row[r].depth + 1u >= cap || row[r].children >= (branch ? CHILDREN : 1u)) continue;
            row[r].best = dfl_best(row[r].prob, row[r].taken);
            const float q = row[r].prob[row[r].best], p = rng ? q : dfl_calibrate(q, row[r].depth), left = 1.0f - row[r].used;
            row[r].next = row[r].reach * (p < left ? p : left);
        }
        from = 0;
        for (uint32_t r = 1; r < n; r++) if (row[r].next > row[from].next) from = r;
        if (!(row[from].next > 0)) break;
        k = row[from].best;
    }
    /* parents before children, a row's likeliest child right after it */
    uint32_t stack[DFL_ROWS], at[DFL_ROWS], top = 0, out = 0;
    stack[top++] = 0;
    while (top) {
        const uint32_t r = stack[--top];
        at[r] = out;
        toks[out] = row[r].token;
        parent[out++] = r ? (uint8_t)at[row[r].parent] : 0;
        for (uint32_t k = T; k-- > r + 1u; ) if (row[k].parent == r) stack[top++] = k;
    }
    return T;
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
        for (int side = 0; ok && side < 2; side++) {
            ds4_gpu_qwen4_spec_rows *r = &g->spec[side][il];
            r->raw = qwen4_graph_alloc_f32((uint64_t)DFL_ROWS * DS4_N_LIN_CONV_DIM);
            r->qkv = qwen4_graph_alloc_f32((uint64_t)DFL_ROWS * DS4_N_LIN_CONV_DIM);
            r->g = qwen4_graph_alloc_f32((uint64_t)DFL_ROWS * DS4_N_LIN_V_HEAD);
            r->beta = qwen4_graph_alloc_f32((uint64_t)DFL_ROWS * DS4_N_LIN_V_HEAD);
            ok = r->raw && r->qkv && r->g && r->beta;
        }
    }
    return ok;
}

/* How far below a row's best 4-bit logit an exact one can still be the best,
 * per length of the row's input.  Over 745 million logits of 11 texts the two
 * never differed by more than 0.0161, so two of them by no more than 0.0322,
 * and the exact best was never more than 0.0060 below the 4-bit best. */
#define QWEN4_SCREEN_MARGIN 0.04f

/* A verify's logits, exact where the sampler looks (g->spec_slack). */
static bool qwen4_graph_screened_output(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w, uint32_t T) {
    return ds4_gpu_qwen4_screened_mm_q8_tensor(g->logits, g->mixed, g->dfl_w->coarse, g->dfl->screen, m->map, m->size,
                                               w->output->abs_offset, T, DFL_E, DS4_N_VOCAB, QWEN4_SCREEN_MARGIN, g->spec_slack) != 0;
}

/* End a verify's T rows and wait for them.  What the drafter makes of them runs
 * on meanwhile (g->spec_ctx): that takes no word on which are accepted. */
static bool qwen4_graph_spec_end(ds4_qwen4_gpu_graph *g, uint32_t T) {
    g->spec_ctx = !ds4_gpu_ssd_streaming_enabled();
    if (!g->spec_ctx) return ds4_gpu_end_commands() != 0;
    if (!ds4_gpu_flush_commands()) return false;
    const bool ok = dfl_encode_rows(g->dfl_w, g->dfl, g->dfl_tap, T);
    return ds4_gpu_submit_commands() && ds4_gpu_wait_but_last() && ok;
}

/* Commit the start of the next verify behind a gate while the GPU drafts, so
 * that it need not wait for the host to encode and launch it once the tree is
 * known.  The first layer's mixer and projections take the rows' embeddings
 * and nothing else of the tree, and cost the same for any number of rows.
 * Opt-in (DS4_QWEN4_SPEC_GATE=1): kernel_ds4_gate relies on post-commit CPU->GPU
 * shared-buffer visibility outside the Metal specification. */
static void qwen4_graph_spec_ahead(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w) {
    static int on = -1;
    if (on < 0) { const char *env = getenv("DS4_QWEN4_SPEC_GATE"), *few = getenv("DS4_QWEN4_FEW_ROWS"); on = (env && env[0] == '1') && !(few && few[0] == '0'); }
    const ds4_layer_weights *l = &w->layer[0];
    if (!on || ds4_gpu_ssd_streaming_enabled() || !ds4_qwen4_layer_is_linear(0) || ds4_qwen4_layer_is_ple(0) ||
        g->cap_tokens < DFL_ROWS || ds4_gpu_commands_active()) return;
    const uint32_t gate = ds4_gpu_gate_begin(g->dfl->logits, g->R);
    if (!gate) return;
    g->spec_keep = true;
    ds4_gpu_qwen4_set_few_rows(true);
    const bool ok = qwen4_graph_hc_mix_after(g, m, l->hc_attn_norm, l->hc_attn_down, l->hc_attn_up, l->hc_attn_inject, DFL_ROWS, false, -1) &&
                    qwen4_graph_linear_project(g, m, l, 0, DFL_ROWS);
    ds4_gpu_qwen4_set_few_rows(false);
    g->spec_keep = false;
    const bool sent = ds4_gpu_submit_commands() != 0;
    if (!ok || !sent) ds4_gpu_gate_open();
    g->spec_gate = gate;   /* opened or not, a forward has to know of it */
}

/* Run the rows of g->spec_tree, toks[0..T), from the live state. Their logits
 * stay in g->logits, and qwen4_graph_spec_commit has to follow. On failure
 * nothing changed. */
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
    bool ok = qwen4_graph_forward_tokens(g, m, w, toks, T, &unused, true);
    if (ok && g->spec_begun && !ds4_gpu_gate_passed(g->spec_gate)) {
        /* the GPU did not wait for the rows: once more, all of it */
        memcpy(g->ple_prev, g->snap0_ple_prev, sizeof(g->ple_prev));
        g->mrope_delta = g->snap0_mrope_delta;
        g->pos = g->snap0_pos;
        ok = ds4_gpu_synchronize() && qwen4_graph_forward_tokens(g, m, w, toks, T, &unused, true);
    }
    g->spec_gate = 0;
    ds4_gpu_qwen4_set_verify_rows_exact(false);
    g->spec_keep = g->verify_rows_exact = false;
    if (!ok) {
        memcpy(g->ple_prev, g->snap0_ple_prev, sizeof(g->ple_prev));
        g->mrope_delta = g->snap0_mrope_delta;
        return false;
    }
    qwen4_graph_spec_swap(g);
    g->spec_side ^= 1u;
    g->spec_rows = T;
    ds4_gpu_tensor *t = g->ple_hist;
    g->ple_hist = g->snap0_ple_hist;
    g->snap0_ple_hist = t;
    return true;
}

/* Bring the accepted rows of a verify, rows[0..n) down one path, to the slots
 * of their positions.  The GPU is idle but for g->spec_ctx. */
static void qwen4_graph_spec_compact(ds4_qwen4_gpu_graph *g, const uint8_t *rows, uint32_t n) {
    const uint32_t mode = qwen4_kv_mode(g), pos0 = g->snap0_pos, first = pos0 / 4u;
    const size_t kv = (size_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM, kv_row = mode == 0 ? kv * 2u : mode == 1u ? kv : kv / 2u;
    const size_t key = (size_t)DS4_N_INDEXER_HEAD_DIM;
#define DFL_MOVE(t_, bytes_, to_, from_) do { \
        char *at_ = ds4_gpu_tensor_contents(t_); \
        memcpy(at_ + (size_t)(to_) * (bytes_), at_ + (size_t)(from_) * (bytes_), (bytes_)); \
    } while (0)
    uint32_t blocks = first;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t to = pos0 + i, from = pos0 + rows[i];
        uint32_t block = 0;   /* the one that ends at this row */
        while (block < g->spec_tree.n_blocks && g->spec_tree.block_row[block] != rows[i]) block++;
        const bool ends = block < g->spec_tree.n_blocks;
        for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
            if (ds4_qwen4_layer_is_linear(il) || !g->layer_block_key[il]) continue;
            if (ends && first + block != blocks) DFL_MOVE(g->layer_block_key[il], key * 2u, blocks, first + block);
            if (from == to) continue;
            DFL_MOVE(qwen4_kcache(g, il), kv_row, to, from);
            DFL_MOVE(qwen4_vcache(g, il), kv_row, to, from);
            if (mode) {
                DFL_MOVE(g->layer_k_scale[il], kv / 64u * 2u, to, from);
                DFL_MOVE(g->layer_v_scale[il], kv / 64u * 2u, to, from);
            }
            DFL_MOVE(g->layer_ik_cache[il], key * sizeof(float), g->ik_ring ? to % g->ik_ring : to, g->ik_ring ? from % g->ik_ring : from);
        }
        if (ends) blocks++;
        if (from == to) continue;
        DFL_MOVE(g->pos3, (size_t)16u, to, from);
        if (!g->spec_ctx) DFL_MOVE(g->dfl_tap, (size_t)DFL_LAYERS * DFL_E * sizeof(float), i, rows[i]);
    }
#undef DFL_MOVE
}

/* Go on from the last verify's rows[0..n), the tokens toks, encoding what that
 * takes; the recurrent layers' rows are applied later (spec_rows). */
static bool qwen4_graph_spec_commit(ds4_qwen4_gpu_graph *g, const int *toks, const uint8_t *rows, uint32_t n) {
    if (rows[n - 1u] != n - 1u) qwen4_graph_spec_compact(g, rows, n);
    const bool ok = ds4_gpu_qwen4_hist_advance_tensor(g->ple_hist, g->ple_normed, g->snap0_ple_hist, rows, n, DS4_N_EMBD * DS4_N_HC,
                                                      (DS4_N_PLE_CONV - 1u) * DS4_N_PLE_NGRAM) != 0;
    memcpy(g->spec_path, rows, n);
    g->spec_rows = n;
    uint32_t ids[DS4_MAX_PLE_HEADS];
    memcpy(g->ple_prev, g->snap0_ple_prev, sizeof(g->ple_prev));
    for (uint32_t t = 0; t < n; t++) qwen4_ple_step(toks[t], g->ple_prev, ids);
    g->pos = g->snap0_pos + n;
    return ok;
}
