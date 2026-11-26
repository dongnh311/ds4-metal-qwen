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
    if (rank_out) *rank_out = rank;
    return steer;
}

typedef struct {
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
    ds4_gpu_tensor    *trace;
    uint32_t           trace_slot;
} ink_gpu_ctx;

static ds4_gpu_tensor *ink_gpu_alloc_rows(uint64_t rows, uint64_t width) {
    if (rows == 0 || width == 0 ||
        rows > UINT64_MAX / width ||
        rows * width > UINT64_MAX / sizeof(float)) {
        return NULL;
    }
    return ds4_gpu_tensor_alloc(rows * width * sizeof(float));
}

static void ink_gpu_ctx_free(ink_gpu_ctx *c) {
    for (uint32_t i = 0; i < 4; i++) {
        ds4_gpu_tensor_free(c->mixed_plane[i]);
        ds4_gpu_tensor_free(c->message_plane[i]);
        ds4_gpu_tensor_free(c->bank[i]);
    }
    for (uint32_t i = 0; i < 3; i++) ds4_gpu_tensor_free(c->ctrl[i]);
    ds4_gpu_tensor_free(c->logits);
    ds4_gpu_tensor_free(c->trace);
    ds4_gpu_tensor_free(c->dirs);
    ds4_gpu_tensor_free(c->tokens);
    ds4_gpu_tensor_free(c->tau);
    ds4_gpu_tensor_free(c->messages);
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

static int ink_gpu_mm(const ds4_model *m, ds4_gpu_tensor *out,
                      const ds4_tensor *w, uint64_t in_dim,
                      uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t T) {
    return ds4_gpu_matmul_q8_0_tensor(out, m->map, m->size,
                                      w->abs_offset, in_dim, out_dim, x, T);
}

enum { INK_TRACE_STAGES = 8 };

static int ink_gpu_trace_copy(ink_gpu_ctx *c, ds4_gpu_tensor *src,
                              uint32_t stage) {
    if (!c->trace) return 1;
    const uint64_t slot = ((uint64_t)c->trace_slot * INK_TRACE_STAGES + stage) *
                          c->bytes_e;
    return ds4_gpu_tensor_copy(c->trace, slot, src, 0, c->bytes_e);
}

static int ink_gpu_layer(ink_gpu_ctx *c, uint32_t phys, int full,
                         ds4_gpu_tensor *messages) {
    const int tdbg = getenv("DS4_INK_TRACE_LAYERS") != NULL;
    const ds4_model *m = c->m;
    const ds4_layer_weights *l = &c->w->layer[phys];
    const uint32_t T = c->T, E = c->E, H = c->H, KV = c->KV;
    const uint64_t E64 = E, q_dim = c->q_dim, kv_dim = c->kv_dim;
    const uint64_t rel = c->rel;
    const float eps = DS4_RMS_EPS;

    if (!ds4_gpu_tensor_copy(c->inp, 0, c->x, 0, c->bytes_e)) return 0;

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

    if (tdbg && !ink_gpu_trace_copy(c, c->qin, 1)) return 0;
    if (!ink_gpu_mm(m, c->q, l->attn_q, E64, q_dim, c->qin, T) ||
        !ink_gpu_mm(m, c->k, l->attn_k, E64, kv_dim, c->kin, T) ||
        !ink_gpu_mm(m, c->v, l->attn_v, E64, kv_dim, c->vin, T) ||
        !ink_gpu_mm(m, c->r, l->ink.attn_rel, E64, rel * H, c->qin, T)) {
        return 0;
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
    if (!ds4_gpu_inkling2_conv_tensor(
            c->kc, c->k, m->map, m->size, l->ink.attn_k_conv->abs_offset,
            full ? c->kdyn : NULL, T, (uint32_t)kv_dim, DS4_N_SCONV, KV,
            full ? 1u : 0u, dyn_scale) ||
        !ds4_gpu_inkling2_conv_tensor(
            c->vc, c->v, m->map, m->size, l->ink.attn_v_conv->abs_offset,
            full ? c->vdyn : NULL, T, (uint32_t)kv_dim, DS4_N_SCONV, KV,
            full ? 1u : 0u, dyn_scale)) {
        return 0;
    }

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

    if (!ink_gpu_mm(m, c->sink, l->ink.attn_sink_proj, E64, H, c->qin, T)) return 0;

    if (!ds4_gpu_inkling2_attn_tensor(
            c->attn, c->q, c->kc, c->vc, c->r, c->sink, m->map, m->size,
            l->ink.attn_rel_bias->abs_offset, T, H, KV, (uint32_t)c->hd,
            DS4_N_REL, DS4_N_REL_EXTENT, DS4_N_SWA, full ? 1u : 0u,
            full ? 1u : 0u, DS4_N_LOG_SCALE_FLOOR, DS4_LOG_SCALE_ALPHA)) {
        return 0;
    }

    if (!ink_gpu_mm(m, c->gate, l->ink.attn_gate, E64, q_dim, c->qin, T) ||
        !ds4_gpu_inkling2_gate_mul_tensor(c->attn, c->gate, T * (uint32_t)q_dim) ||
        !ink_gpu_mm(m, c->attnout, l->attn_output, q_dim, E64, c->attn, T)) {
        return 0;
    }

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
    if (!ds4_gpu_inkling2_conv_tensor(
            c->conv, c->attnout, m->map, m->size,
            l->ink.attn_post_conv->abs_offset, NULL, T, E, DS4_N_SCONV, 0, 0,
            1.0f / sqrtf((float)(DS4_N_SCONV + 1)))) {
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

    if (tdbg && !ink_gpu_trace_copy(c, c->x, 3)) return 0;
    if (!ds4_gpu_tensor_copy(c->ffn_res, 0, c->x, 0, c->bytes_e)) return 0;

    if (!ink_gpu_fill_states(c, c->bank, c->n_bank, c->x)) return 0;
    if (!ds4_gpu_inkling2_mix_tensor(
            c->ffn_in, c->states, m->map, m->size,
            l->ink.ffn_res_query->abs_offset, c->n_bank + 1, T, E, 1, eps)) {
        return 0;
    }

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

    if (tdbg && !ink_gpu_trace_copy(c, ffn_src, 4)) return 0;
    if (!ds4_gpu_rms_norm_weight_rows_tensor(
            c->norm, ffn_src, m->map, m->size, l->ffn_norm->abs_offset,
            E, T, eps)) {
        return 0;
    }
    if (tdbg && !ink_gpu_trace_copy(c, c->norm, 5)) return 0;
    if (!ds4_gpu_inkling2_moe_tensor(
            c->ffn_out, c->norm, m->map, m->size,
            l->ffn_gate_inp->abs_offset, l->ffn_exp_probs_b->abs_offset,
            l->ink.ffn_gate_up_exps->abs_offset, l->ffn_down_exps->abs_offset,
            T, E, DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_N_FF_EXP,
            l->ink.ffn_gate_up_exps->type,
            DS4_SITU_BETA, DS4_SITU_LINEAR_BETA, DS4_ROUTE_SCALE)) {
        return 0;
    }
    if (tdbg && !ink_gpu_trace_copy(c, c->ffn_out, 6)) return 0;
    if (!ds4_gpu_inkling2_conv_tensor(
            c->conv, c->ffn_out, m->map, m->size,
            l->ink.ffn_post_conv->abs_offset, NULL, T, E, DS4_N_SCONV, 0, 0,
            1.0f / sqrtf((float)(DS4_N_SCONV + 1)))) {
        return 0;
    }
    if (!ds4_gpu_add_tensor(c->x, c->ffn_res, c->conv, (uint32_t)(T * E))) {
        return 0;
    }
    if (tdbg) {
        if (!ink_gpu_trace_copy(c, c->x, 7)) return 0;
        c->trace_slot++;
    }
    return 1;
}

static int inkling2_gpu_forward(const ds4_model *m, const ds4_weights *w,
                                const int *tokens, int T, float *logits,
                                const float *steer, uint32_t steer_rank) {
    if (!m || !w || !tokens || T <= 0 || !logits) return 1;
    if (T > 8192) return 1;
    const int metal_ok = ds4_gpu_tensor_api_available();
    if (!metal_ok) return 1;

    ink_gpu_ctx c;
    memset(&c, 0, sizeof(c));
    c.m = m;
    c.w = w;
    c.T = (uint32_t)T;
    c.E = DS4_N_EMBD;
    c.H = DS4_N_HEAD;
    c.KV = DS4_N_HEAD_KV;
    c.hd = DS4_N_HEAD_DIM;
    c.q_dim = DS4_N_HEAD * DS4_N_HEAD_DIM;
    c.kv_dim = DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    c.rel = DS4_N_REL;
    c.steer_rank = steer_rank;
    c.bytes_e = (uint64_t)T * c.E * sizeof(float);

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
    c.logits = ds4_gpu_tensor_alloc((uint64_t)DS4_N_VOCAB * sizeof(float));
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
        c.r, c.attn, c.gate, c.attnout, c.sink, c.kdyn, c.vdyn, c.states,
        c.mixed, c.messages, c.bank[0], c.bank[1], c.bank[2], c.bank[3],
        c.ctrl[0], c.ctrl[1], c.ctrl[2], c.tau, c.tokens, c.logits,
    };
    for (uint32_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
        if (!all[i]) {
            ink_gpu_ctx_free(&c);
            return 1;
        }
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
                      logf(fmaxf(1.0f, (float)(t + 1) / (float)DS4_N_LOG_SCALE_FLOOR));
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

    int ok = ds4_gpu_embed_tokens_q8_0_tensor(
            c.x, c.tokens, m->map, m->size, w->token_embd->abs_offset,
            DS4_N_VOCAB, (uint32_t)T, c.E);
    if (ok && w->token_norm) {
        ok = ds4_gpu_rms_norm_weight_rows_tensor(
                c.x, c.x, m->map, m->size, w->token_norm->abs_offset,
                c.E, (uint32_t)T, DS4_RMS_EPS);
    }

    if (dbg && ok) ink_gpu_debug_row("embd", c.x, (uint64_t)T - 1, c.E);
    for (uint32_t il = 0; ok && il < DS4_N_LOOP_START; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        ok = ink_gpu_layer(&c, il, l->ink.attn_q_inp_norm != NULL, NULL);
    }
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
            ok = ink_gpu_layer(&c, ip, l->ink.attn_q_inp_norm != NULL,
                               pass > 0 ? c.messages : NULL);
        }
        if (dbg && ok) ink_gpu_debug_row(pass == 0 ? "pass0" : pass == 1 ? "pass1" : "pass2", c.x, (uint64_t)T - 1, c.E);
        if (ok && !ds4_gpu_tensor_copy(c.prev_end, 0, c.x, 0, c.bytes_e)) ok = 0;
    }

    for (uint32_t il = DS4_N_LOOP_END; ok && il < DS4_N_PHYS_LAYER; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        ok = ink_gpu_layer(&c, il, l->ink.attn_q_inp_norm != NULL, NULL);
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
    if (dbg && ok) ink_gpu_debug_row("outmix", c.ffn_in, (uint64_t)T - 1, c.E);
    if (dbg && ok) ink_gpu_debug_row("outnorm", c.norm, (uint64_t)T - 1, c.E);
    ds4_gpu_tensor *last = ds4_gpu_tensor_view(c.norm,
            (uint64_t)(T - 1) * c.E * sizeof(float),
            (uint64_t)c.E * sizeof(float));
    if (ok && last && !ds4_gpu_matmul_q8_0_tensor(
            c.logits, m->map, m->size, w->output->abs_offset, c.E,
            DS4_N_VOCAB, last, 1)) {
        ok = 0;
    }
    ds4_gpu_tensor_free(last);

    if (dbg) fprintf(stderr, "inkgraph: encoded ok %d T %u n_bank %u\n", ok, c.T, c.n_bank);
    if (ds4_gpu_end_commands() == 0) ok = 0;

    if (ok) {
        ok = ds4_gpu_tensor_read(c.logits, 0, logits,
                                 (uint64_t)DS4_N_VOCAB * sizeof(float)) != 0;
    }
    if (dbg && ok) {
        int bi = 0;
        for (uint32_t i = 1; i < DS4_N_VOCAB; i++) if (logits[i] > logits[bi]) bi = (int)i;
        fprintf(stderr, "inkgraph: logits %.4f %.4f %.4f argmax %d %.4f\n",
                logits[0], logits[1], logits[2], bi, logits[bi]);
    }
    if (getenv("DS4_INK_GRAPH_SUMMARY") && ok) {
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
                if (nan || !isfinite(ss)) {
                    fprintf(stderr, "inktrace slot %u stage %u nan %d norm %.4f\n",
                            s, st, nan, nan ? 0.0 : sqrt(ss));
                }
            }
        }
        free(row);
    }
    if (ok && DS4_LOGIT_SOFTCAP != 0.0f) {
        const float cap = DS4_LOGIT_SOFTCAP;
        for (uint32_t i = 0; i < DS4_N_VOCAB; i++) {
            logits[i] = cap * tanhf(logits[i] / cap);
        }
    }

    ink_gpu_ctx_free(&c);
    return ok ? 0 : 1;
}

#endif /* DS4_NO_GPU */
