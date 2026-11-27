/* Inkling 2 Mini text-only reference forward.
 *
 * Included once from ds4.c after the CPU matvec helpers. This is deliberately
 * scalar host code: it is the correctness oracle for the Metal graph, not the
 * production path. It walks the 48 visits, shares the 24 physical weight sets,
 * and follows llama.cpp PR #32694's graph order:
 *
 *   prelude 0..5 -> core 6..17 x3 -> postlude 18..23 -> output
 *
 * The attention-residual blocks, loop controls, relative-position bias,
 * short convolutions and SiTU MoE all live here in readable scalar form.
 */

static inline float ink_ref_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void ink_ref_matvec_bf16(float *out, const ds4_model *m, const ds4_tensor *w,
                                const float *x) {
    const uint16_t *data = tensor_data(m, w);
    const uint64_t in_dim = w->dim[0];
    const uint64_t out_dim = w->dim[1];
    for (uint64_t o = 0; o < out_dim; o++) {
        const uint16_t *row = data + o * in_dim;
        float acc = 0.0f;
        for (uint64_t i = 0; i < in_dim; i++) {
            const uint32_t bits = (uint32_t)row[i] << 16;
            float v;
            memcpy(&v, &bits, sizeof(v));
            acc += v * x[i];
        }
        out[o] = acc;
    }
}

static void ink_ref_matvec_any(float *out, const ds4_model *m, const ds4_tensor *w,
                               const float *x) {
    if (w->type == DS4_TENSOR_BF16) {
        ink_ref_matvec_bf16(out, m, w, x);
    } else {
        matvec_any(out, m, w, x);
    }
}

/* One expert slice of an IQ4_NL tensor. Row order follows GGUF:
 * expert stride = dim[1] rows, row stride = row_bytes. */
typedef struct {
    const uint8_t *base;
    const float   *x;
    uint64_t       row0;
    uint64_t       row_bytes;
    uint64_t       in_dim;
    float         *out;
} ink_ref_iq4_ctx;

static void ink_ref_iq4_worker(void *vctx, uint64_t r0, uint64_t r1) {
    ink_ref_iq4_ctx *ctx = vctx;
    float *tmp = xmalloc((size_t)ctx->in_dim * sizeof(tmp[0]));
    for (uint64_t o = r0; o < r1; o++) {
        dq_iq4_nl(ctx->base + (ctx->row0 + o) * ctx->row_bytes, ctx->in_dim, tmp);
        float acc = 0.0f;
        for (uint64_t i = 0; i < ctx->in_dim; i++) acc += tmp[i] * ctx->x[i];
        ctx->out[o] = acc;
    }
    free(tmp);
}

static void ink_ref_matvec_iq4_expert(float *out, const ds4_model *m, const ds4_tensor *w,
                                      const float *x, uint32_t expert,
                                      uint64_t row0, uint64_t rows) {
    if (w->type != DS4_TENSOR_IQ4_NL) {
        ds4_die("Inkling reference expects IQ4_NL routed experts");
    }
    const uint64_t in_dim = w->dim[0];
    const uint64_t row_bytes = routed_expert_row_bytes(w);
    ink_ref_iq4_ctx ctx = {
        .base = tensor_data(m, w) + (uint64_t)expert * w->dim[1] * row_bytes,
        .x = x,
        .row0 = row0,
        .row_bytes = row_bytes,
        .in_dim = in_dim,
        .out = out,
    };
    ds4_parallel_for(rows, ink_ref_iq4_worker, &ctx);
}

static void ink_ref_matvec_expert_all(float *out, const ds4_model *m, const ds4_tensor *w,
                                      const float *x, uint32_t expert, uint64_t rows) {
    if (w->type == DS4_TENSOR_IQ4_NL) {
        ink_ref_matvec_iq4_expert(out, m, w, x, expert, 0, rows);
    } else if (w->type == DS4_TENSOR_Q8_0) {
        if (rows != w->dim[1]) ds4_die("partial Q8_0 expert slice is unsupported");
        matvec_q8_0_3d_slice(out, m, w, x, expert);
    } else {
        ds4_die("unsupported Inkling expert type");
    }
}

/* L2 row clip with an optional per-channel scale. */
static void ink_ref_clip_vec(float *v, const float *scale, uint32_t n, float threshold) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        if (scale) v[i] *= scale[i];
        ss += (double)v[i] * v[i];
    }
    const double norm = sqrt(ss) + 1e-6;
    const float factor = norm > threshold ? (float)(threshold / norm) : 1.0f;
    if (factor != 1.0f) {
        for (uint32_t i = 0; i < n; i++) v[i] *= factor;
    }
}

static float ink_ref_log_tau(uint32_t pos) {
    const float r = (float)(pos + 1) / (float)DS4_N_LOG_SCALE_FLOOR;
    return 1.0f + DS4_LOG_SCALE_ALPHA * logf(fmaxf(1.0f, r));
}

/* Debug: print the first and last three channels of one row. */
static void ink_ref_dump6(const char *tag, const float *p, uint32_t n) {
    fprintf(stderr, "inkdump %s: %.4f %.4f %.4f | %.4f %.4f %.4f\n",
            tag, p[0], p[1], p[2], p[n - 3], p[n - 2], p[n - 1]);
}


/* Debug: run the Metal routed-expert MoE on the same inputs and compare. */
static void ink_ref_gpu_moe_test(const ds4_model *m, const float *x,
                                 const ds4_layer_weights *l,
                                 const float *expect, uint32_t T, uint32_t E,
                                 uint32_t phys) {
    const uint64_t bytes = (uint64_t)T * E * sizeof(float);
    ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc(bytes);
    ds4_gpu_tensor *go = ds4_gpu_tensor_alloc(bytes);
    if (gx && go) {
        ds4_gpu_tensor_write(gx, 0, x, bytes);
        const int ok = ds4_gpu_inkling2_moe_tensor(
                go, gx, m->map, m->size,
                l->ffn_gate_inp->abs_offset, l->ffn_exp_probs_b->abs_offset,
                l->ink.ffn_gate_up_exps->abs_offset, l->ffn_down_exps->abs_offset,
                T, E, DS4_N_EXPERT, DS4_N_EXPERT_USED, DS4_N_FF_EXP,
                l->ink.ffn_gate_up_exps->type,
                l->ffn_down_exps->type,
                DS4_SITU_BETA, DS4_SITU_LINEAR_BETA, DS4_ROUTE_SCALE);
        float *out = xmalloc((size_t)bytes);
        double maxdiff = 0.0;
        double rel = 0.0;
        if (ok && ds4_gpu_tensor_read(go, 0, out, bytes) != 0) {
            for (uint32_t i = 0; i < T * E; i++) {
                const double d = fabs((double)out[i] - expect[i]);
                if (d > maxdiff) maxdiff = d;
                const double scale = fabs((double)expect[i]) + 1e-3;
                if (d / scale > rel) rel = d / scale;
            }
        }
        fprintf(stderr, "inkgpu moe phys %u ok %d maxdiff %.6f rel %.6f\n",
                phys, ok, maxdiff, rel);
        free(out);
    }
    ds4_gpu_tensor_free(go);
    ds4_gpu_tensor_free(gx);
}

/* Debug: run the Metal loop control on the same inputs and compare. */
static void ink_ref_gpu_control_test(const ds4_model *m, const float *cur,
                                     const float *msg, const ds4_tensor *down,
                                     const ds4_tensor *gain, const ds4_tensor *forget,
                                     const float *expect, uint32_t T, uint32_t E,
                                     const char *tag, uint32_t phys) {
    const uint64_t abytes = (uint64_t)T * E * sizeof(float);
    ds4_gpu_tensor *gc = ds4_gpu_tensor_alloc(abytes);
    ds4_gpu_tensor *gm = ds4_gpu_tensor_alloc(abytes);
    ds4_gpu_tensor *go = ds4_gpu_tensor_alloc(abytes);
    if (gc && gm && go) {
        ds4_gpu_tensor_write(gc, 0, cur, abytes);
        ds4_gpu_tensor_write(gm, 0, msg, abytes);
        const int ok = ds4_gpu_inkling2_control_tensor(
                go, gc, gm, m->map, m->size, down->abs_offset, gain->abs_offset,
                forget->abs_offset, T, E, DS4_N_LOOP_RANK, DS4_RMS_EPS);
        float *out = xmalloc((size_t)abytes);
        double maxdiff = 0.0;
        if (ok && ds4_gpu_tensor_read(go, 0, out, abytes) != 0) {
            for (uint32_t i = 0; i < T * E; i++) {
                const double d = fabs((double)out[i] - expect[i]);
                if (d > maxdiff) maxdiff = d;
            }
        }
        fprintf(stderr, "inkgpu ctrl-%s phys %u ok %d maxdiff %.6f\n",
                tag, phys, ok, maxdiff);
        free(out);
    }
    ds4_gpu_tensor_free(go);
    ds4_gpu_tensor_free(gm);
    ds4_gpu_tensor_free(gc);
}

/* Debug: run the Metal depth mix on the same inputs and compare. */
static void ink_ref_gpu_mix_test(const ds4_model *m, float *const *bank,
                                 uint32_t n_bank, const float *cur,
                                 const float *expect, uint32_t nq, uint32_t T,
                                 uint32_t E, uint64_t query_off, const char *tag,
                                 uint32_t phys) {
    const uint32_t ns = n_bank + 1;
    if (ns > 8) return;
    const uint64_t st_bytes = (uint64_t)ns * T * E * sizeof(float);
    const uint64_t out_bytes = (uint64_t)nq * T * E * sizeof(float);
    float *states = xmalloc((size_t)st_bytes);
    for (uint32_t b = 0; b < n_bank; b++) {
        memcpy(states + (uint64_t)b * T * E, bank[b], (size_t)T * E * sizeof(float));
    }
    memcpy(states + (uint64_t)n_bank * T * E, cur, (size_t)T * E * sizeof(float));
    ds4_gpu_tensor *gs = ds4_gpu_tensor_alloc(st_bytes);
    ds4_gpu_tensor *go = ds4_gpu_tensor_alloc(out_bytes);
    if (gs && go) {
        ds4_gpu_tensor_write(gs, 0, states, st_bytes);
        const int ok = ds4_gpu_inkling2_mix_tensor(
                go, gs, m->map, m->size, query_off, ns, T, E, nq, DS4_RMS_EPS);
        float *out = xmalloc((size_t)out_bytes);
        double maxdiff = 0.0;
        double per_q[8] = {0};
        if (ok && ds4_gpu_tensor_read(go, 0, out, out_bytes) != 0) {
            for (uint64_t i = 0; i < (uint64_t)nq * T * E; i++) {
                const double d = fabs((double)out[i] - expect[i]);
                if (d > maxdiff) maxdiff = d;
                const uint32_t q = (uint32_t)(i / ((uint64_t)T * E));
                if (q < 8 && d > per_q[q]) per_q[q] = d;
            }
        }
        fprintf(stderr, "inkgpu mix-%s phys %u nq %u ns %u ok %d maxdiff %.6f"
                        " q0 %.6f q1 %.6f q2 %.6f\n",
                tag, phys, nq, ns, ok, maxdiff, per_q[0], per_q[1], per_q[2]);
        free(out);
    }
    ds4_gpu_tensor_free(go);
    ds4_gpu_tensor_free(gs);
    free(states);
}

/* Depth mix: RMS each bank state plus cur, score with learned queries, softmax,
 * weighted sum. out layout [nq][T][E]. */
static void ink_ref_mix(float *out, float **blocks, uint32_t n_blocks,
                        const float *cur, const float *query, uint32_t nq,
                        uint32_t T, uint32_t E) {
    const uint32_t n_states = n_blocks + 1;
    float *normed = xmalloc((size_t)n_states * E * sizeof(normed[0]));
    float *scores = xmalloc((size_t)n_states * sizeof(scores[0]));
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t b = 0; b < n_blocks; b++) {
            rms_norm_no_weight(normed + b * E, blocks[b] + (uint64_t)t * E, E, DS4_RMS_EPS);
        }
        rms_norm_no_weight(normed + n_blocks * E, cur + (uint64_t)t * E, E, DS4_RMS_EPS);
        for (uint32_t q = 0; q < nq; q++) {
            const float *qv = query + (uint64_t)q * E;
            float mx = -1e30f;
            for (uint32_t s = 0; s < n_states; s++) {
                double dot = 0.0;
                const float *sv = normed + (uint64_t)s * E;
                for (uint32_t i = 0; i < E; i++) dot += (double)sv[i] * qv[i];
                scores[s] = (float)dot / sqrtf((float)E);
                if (scores[s] > mx) mx = scores[s];
            }
            double sum = 0.0;
            for (uint32_t s = 0; s < n_states; s++) {
                scores[s] = expf(scores[s] - mx);
                sum += scores[s];
            }
            float *dst = out + ((uint64_t)q * T + t) * E;
            memset(dst, 0, (size_t)E * sizeof(dst[0]));
            for (uint32_t s = 0; s < n_states; s++) {
                const float w = (float)(scores[s] / sum);
                const float *sv = normed + (uint64_t)s * E;
                for (uint32_t i = 0; i < E; i++) dst[i] += w * sv[i];
            }
        }
    }
    free(scores);
    free(normed);
}

/* (1 - forget) * cur + gain * message, with both gates conditioned on the
 * concatenated RMS of cur and message. */
static void ink_ref_control(float *out, const float *cur, const float *msg,
                            const ds4_tensor *down, const ds4_tensor *gain,
                            const ds4_tensor *forget, const ds4_model *m,
                            uint32_t E, uint32_t rank) {
    float *cat = xmalloc((size_t)2 * E * sizeof(cat[0]));
    float *gate = xmalloc((size_t)rank * sizeof(gate[0]));
    float *g = xmalloc((size_t)E * sizeof(g[0]));
    float *f = xmalloc((size_t)E * sizeof(f[0]));
    double ss = 0.0;
    for (uint32_t i = 0; i < E; i++) {
        ss += (double)cur[i] * cur[i] + (double)msg[i] * msg[i];
    }
    const float rms_scale = 1.0f / sqrtf((float)(ss / (double)(2 * E)) + DS4_RMS_EPS);
    for (uint32_t i = 0; i < E; i++) {
        cat[i] = cur[i] * rms_scale;
        cat[E + i] = msg[i] * rms_scale;
    }
    matvec_f32(gate, m, down, cat);
    matvec_f32(g, m, gain, gate);
    matvec_f32(f, m, forget, gate);
    for (uint32_t i = 0; i < E; i++) {
        out[i] = (1.0f - tanhf(f[i])) * cur[i] + tanhf(g[i]) * msg[i];
    }
    free(f);
    free(g);
    free(gate);
    free(cat);
}

/* Causal short convolution, kernel 4, optional input-dependent taps.
 * weight layout [lag][channel] (GGUF ne0=lag). The output is
 * (cur + conv) / sqrt((dynamic ? 2 : 1) * n_conv + 1). */
static void ink_ref_conv(float *out, const float *x, const ds4_tensor *w,
                         const ds4_model *m, uint32_t T, uint32_t C,
                         const float *dynamic, uint32_t n_heads,
                         uint32_t n_conv, bool use_dynamic) {
    const float *ww = tensor_data(m, w);
    const float scale = use_dynamic ? 1.0f / sqrtf((float)(2 * n_conv + 1))
                                    : 1.0f / sqrtf((float)(n_conv + 1));
    const uint32_t head_dim = n_heads ? C / n_heads : C;
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t c = 0; c < C; c++) {
            float acc = 0.0f;
            for (uint32_t lag = 0; lag < n_conv; lag++) {
                const int src_t = (int)t - (int)(n_conv - 1 - lag);
                if (src_t < 0) continue;
                acc += ww[(uint64_t)c * n_conv + lag] * x[(uint64_t)src_t * C + c];
            }
            if (use_dynamic) {
                const uint32_t h = c / head_dim;
                for (uint32_t lag = 0; lag < n_conv; lag++) {
                    const int src_t = (int)t - (int)lag;
                    if (src_t < 0) continue;
                    acc += dynamic[(uint64_t)t * n_conv * n_heads +
                               (uint64_t)h * n_conv + lag] *
                           x[(uint64_t)src_t * C + c];
                }
            }
            out[(uint64_t)t * C + c] = (x[(uint64_t)t * C + c] + acc) * scale;
        }
    }
}

/* Relative-bias attention with a zero-value sink. q/k/v are [T, heads*dim]. */
static void ink_ref_attention(float *out, const float *q, const float *k,
                              const float *v, const float *r,
                              const float *rel_bias, const float *sink,
                              uint32_t T, bool full, uint32_t window) {
    const uint32_t H = DS4_N_HEAD;
    const uint32_t KV = DS4_N_HEAD_KV;
    const uint32_t hd = DS4_N_HEAD_DIM;
    const uint32_t q_dim = H * hd;
    const uint32_t kv_dim = KV * hd;
    const uint32_t extent = DS4_N_REL_EXTENT;
    const uint32_t group = H / KV;
    const float inv_sqrt = 1.0f / sqrtf((float)hd);

    float *table = xmalloc((size_t)T * H * extent * sizeof(table[0]));
    const uint32_t max_dist = T - 1 < extent ? T - 1 : extent - 1;
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t h = 0; h < H; h++) {
            const uint32_t fill = t < max_dist ? t : max_dist;
            for (uint32_t d = 0; d <= fill; d++) {
                double sum = 0.0;
                for (uint32_t rr = 0; rr < DS4_N_REL; rr++) {
                    sum += (double)rel_bias[rr + (uint64_t)d * DS4_N_REL] *
                           r[(uint64_t)t * DS4_N_REL * H + (uint64_t)h * DS4_N_REL + rr];
                }
                table[((uint64_t)t * H + h) * extent + d] =
                    (float)sum - sink[(uint64_t)t * H + h];
            }
        }
    }

    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t h = 0; h < H; h++) {
            const float *qv = q + (uint64_t)t * q_dim + (uint64_t)h * hd;
            const uint32_t kvh = h / group;
            const uint32_t first = (full || t + 1 <= window) ? 0 : t + 1 - window;
            /* the attention sink has score 0 and value 0, so it takes part
             * in the softmax maximum and denominator. */
            const uint32_t n_scores = t - first + 1;
            float *scores = xmalloc((size_t)n_scores * sizeof(scores[0]));
            float mx = 0.0f;
            for (uint32_t j = first; j <= t; j++) {
                const float *kv = k + (uint64_t)j * kv_dim + (uint64_t)kvh * hd;
                float dot = 0.0f;
                for (uint32_t d = 0; d < hd; d++) dot += qv[d] * kv[d];
                float score = dot * inv_sqrt;
                const uint32_t dist = t - j;
                score += dist < extent
                             ? table[((uint64_t)t * H + h) * extent + dist]
                             : -sink[(uint64_t)t * H + h];
                scores[j - first] = score;
                if (score > mx) mx = score;
            }
            double denom = exp((double)-mx); /* the zero-value attention sink */
            float *dst = out + (uint64_t)t * q_dim + (uint64_t)h * hd;
            memset(dst, 0, (size_t)hd * sizeof(dst[0]));
            for (uint32_t j = first; j <= t; j++) {
                const double e = exp((double)scores[j - first] - mx);
                denom += e;
                const float *vv = v + (uint64_t)j * kv_dim + (uint64_t)kvh * hd;
                for (uint32_t d = 0; d < hd; d++) dst[d] += (float)(e * vv[d]);
            }
            free(scores);
            const float inv = (float)(1.0 / denom);
            for (uint32_t d = 0; d < hd; d++) dst[d] *= inv;
        }
    }
    free(table);
}

typedef struct {
    const ds4_model   *m;
    const ds4_weights *w;
    uint32_t           T;
    float             *x;       /* [T,E] residual */
    float             *tmp;     /* [T,E] */
    float             *q;       /* [T,H*hd] */
    float             *k;       /* [T,KV*hd] */
    float             *v;       /* [T,KV*hd] */
    float             *r;       /* [T,rel*H] */
    float             *attn;    /* [T,H*hd] */
    float             *ffn;     /* [T,E] */
    float             *norm;    /* [T,E] */
    float             *cat;     /* [T, 4E] */
    float             *bank[32];
    uint32_t           n_bank;
    const float       *steer;      /* [n_phys][rank][E], scaled unit rows */
    uint32_t           steer_rank;
} ink_ref_ctx;

static void ink_ref_layer(ink_ref_ctx *c, uint32_t visit, uint32_t phys,
                          float *x, float *messages /* [4][T][E] or NULL */) {
    (void)visit;
    const ds4_model *m = c->m;
    const ds4_layer_weights *l = &c->w->layer[phys];
    const uint32_t T = c->T, E = DS4_N_EMBD;
    const uint32_t H = DS4_N_HEAD, KV = DS4_N_HEAD_KV, hd = DS4_N_HEAD_DIM;
    const uint32_t q_dim = H * hd, kv_dim = KV * hd;
    const bool full = l->ink.attn_q_inp_norm != NULL;
    const uint32_t nq = (full && l->ink.attn_res_query && l->ink.attn_res_query->ndim == 2)
                            ? (uint32_t)l->ink.attn_res_query->dim[1] : 1;
    const char *dump_env = getenv("DS4_INK_DUMP");
    const char *dump_layer_env = getenv("DS4_INK_DUMP_LAYER");
    const bool dump = dump_env && phys == (uint32_t)atoi(dump_layer_env ? dump_layer_env : "13");

    float *inpSA = xmalloc((size_t)T * E * sizeof(inpSA[0]));
    memcpy(inpSA, x, (size_t)T * E * sizeof(inpSA[0]));

    /* attention input(s): depth mix over prior blocks, then loop controls */
    float *mixed = NULL;
    float *inputs[3] = { x, x, x };
    if (l->ink.attn_res_query && c->n_bank > 0) {
        mixed = xmalloc((size_t)nq * T * E * sizeof(mixed[0]));
        ink_ref_mix(mixed, c->bank, c->n_bank, x,
                    tensor_data(m, l->ink.attn_res_query), nq, T, E);
        if (dump) ink_ref_dump6("mixq", mixed + (uint64_t)(T - 1) * E, E);
        if (dump && getenv("DS4_INK_GPU_TEST")) {
            ink_ref_gpu_mix_test(m, c->bank, c->n_bank, x, mixed, nq, T, E,
                                 l->ink.attn_res_query->abs_offset, "attn", phys);
        }
        for (uint32_t j = 0; j < 3; j++) {
            const uint32_t src = full ? j : 0;
            inputs[j] = mixed + (uint64_t)src * T * E;
        }
    }
    if (messages) {
        for (uint32_t j = 0; j < 3; j++) {
            const float *msg = messages + (uint64_t)j * T * E;
            const ds4_tensor *down = j == 0 ? l->ink.loop_q_ctrl_down
                                  : j == 1 ? l->ink.loop_k_ctrl_down
                                           : l->ink.loop_v_ctrl_down;
            const ds4_tensor *gain = j == 0 ? l->ink.loop_q_ctrl_gain
                                  : j == 1 ? l->ink.loop_k_ctrl_gain
                                           : l->ink.loop_v_ctrl_gain;
            const ds4_tensor *forget = j == 0 ? l->ink.loop_q_ctrl_forget
                                    : j == 1 ? l->ink.loop_k_ctrl_forget
                                             : l->ink.loop_v_ctrl_forget;
            float *dst = xmalloc((size_t)T * E * sizeof(dst[0]));
            for (uint32_t t = 0; t < T; t++) {
                ink_ref_control(dst + (uint64_t)t * E, inputs[j] + (uint64_t)t * E,
                                msg + (uint64_t)t * E, down, gain, forget, m, E,
                                DS4_N_LOOP_RANK);
            }
            if (dump && getenv("DS4_INK_GPU_TEST")) {
                ink_ref_gpu_control_test(m, inputs[j], msg, down, gain, forget,
                                         dst, T, E,
                                         j == 0 ? "q" : j == 1 ? "k" : "v", phys);
            }
            inputs[j] = dst;
        }
    }

    /* Norm inputs. SWA shares one; full attention has Q/K/V input norms. */
    float *qin = xmalloc((size_t)T * E * sizeof(qin[0]));
    float *kin = xmalloc((size_t)T * E * sizeof(kin[0]));
    float *vin = xmalloc((size_t)T * E * sizeof(vin[0]));
    for (uint32_t t = 0; t < T; t++) {
        if (full) {
            rms_norm_weight(qin + (uint64_t)t * E, inputs[0] + (uint64_t)t * E,
                            tensor_data(m, l->ink.attn_q_inp_norm), E, DS4_RMS_EPS);
            rms_norm_weight(kin + (uint64_t)t * E, inputs[1] + (uint64_t)t * E,
                            tensor_data(m, l->ink.attn_k_inp_norm), E, DS4_RMS_EPS);
            rms_norm_weight(vin + (uint64_t)t * E, inputs[2] + (uint64_t)t * E,
                            tensor_data(m, l->ink.attn_v_inp_norm), E, DS4_RMS_EPS);
        } else {
            rms_norm_weight(qin + (uint64_t)t * E, inputs[0] + (uint64_t)t * E,
                            tensor_data(m, l->attn_norm), E, DS4_RMS_EPS);
            memcpy(kin + (uint64_t)t * E, qin + (uint64_t)t * E, (size_t)E * sizeof(float));
            memcpy(vin + (uint64_t)t * E, qin + (uint64_t)t * E, (size_t)E * sizeof(float));
        }
    }

    /* Q/K/V/relative projections */
    for (uint32_t t = 0; t < T; t++) {
        matvec_q8_0(c->q + (uint64_t)t * q_dim, m, l->attn_q, qin + (uint64_t)t * E);
        matvec_q8_0(c->k + (uint64_t)t * kv_dim, m, l->attn_k, kin + (uint64_t)t * E);
        matvec_q8_0(c->v + (uint64_t)t * kv_dim, m, l->attn_v, vin + (uint64_t)t * E);
        matvec_q8_0(c->r + (uint64_t)t * DS4_N_REL * H, m, l->ink.attn_rel,
                    qin + (uint64_t)t * E);
    }
    if (dump && getenv("DS4_INK_GPU_TEST")) {
        const uint64_t qbytes = (uint64_t)T * q_dim * sizeof(float);
        ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc((uint64_t)T * E * sizeof(float));
        ds4_gpu_tensor *go = ds4_gpu_tensor_alloc(qbytes);
        ds4_gpu_tensor *g1 = ds4_gpu_tensor_alloc((uint64_t)q_dim * sizeof(float));
        ds4_gpu_tensor *gx1 = ds4_gpu_tensor_view(
                gx, (uint64_t)(T - 1) * E * sizeof(float), (uint64_t)E * sizeof(float));
        if (gx && go && g1 && gx1) {
            ds4_gpu_tensor_write(gx, 0, qin, (uint64_t)T * E * sizeof(float));
            int okT = ds4_gpu_matmul_q8_0_tensor(
                    go, m->map, m->size, l->attn_q->abs_offset, E, q_dim, gx, T);
            int ok1 = ds4_gpu_matmul_q8_0_tensor(
                    g1, m->map, m->size, l->attn_q->abs_offset, E, q_dim, gx1, 1);
            float *o = xmalloc((size_t)qbytes);
            double dT = 0.0, d1 = 0.0;
            if (okT && ds4_gpu_tensor_read(go, 0, o, qbytes)) {
                for (uint64_t i = 0; i < (uint64_t)T * q_dim; i++) {
                    const double d = fabs((double)o[i] - c->q[i]);
                    if (d > dT) dT = d;
                }
            }
            if (ok1 && ds4_gpu_tensor_read(g1, 0, o, (uint64_t)q_dim * sizeof(float))) {
                for (uint64_t i = 0; i < q_dim; i++) {
                    const double d = fabs((double)o[i] -
                                          c->q[(uint64_t)(T - 1) * q_dim + i]);
                    if (d > d1) d1 = d;
                }
            }
            double dT1 = 0.0;
            if (okT && ok1) {
                float *ot = xmalloc((size_t)qbytes);
                if (ds4_gpu_tensor_read(go, 0, ot, qbytes) &&
                    ds4_gpu_tensor_read(g1, 0, o, (uint64_t)q_dim * sizeof(float))) {
                    for (uint64_t i = 0; i < q_dim; i++) {
                        const double d = fabs((double)o[i] -
                                              ot[(uint64_t)(T - 1) * q_dim + i]);
                        if (d > dT1) dT1 = d;
                    }
                }
                free(ot);
            }
            fprintf(stderr, "inkgpu qmm phys %u okT %d dT %.6f ok1 %d d1 %.6f dT1 %.6f\n",
                    phys, okT, dT, ok1, d1, dT1);
            free(o);
        }
        ds4_gpu_tensor_free(g1);
        ds4_gpu_tensor_free(go);
        ds4_gpu_tensor_free(gx);
    }
    if (dump) {
        ink_ref_dump6("qraw", c->q + (uint64_t)(T - 1) * q_dim +
                              (uint64_t)(H - 1) * hd, hd);
        ink_ref_dump6("rraw", c->r + (uint64_t)(T - 1) * DS4_N_REL * H +
                              (uint64_t)(H - 1) * DS4_N_REL, DS4_N_REL);
    }

    /* Short convolutions on K/V (dynamic taps on full-attention layers). */
    float *kdyn = NULL, *vdyn = NULL;
    if (full) {
        kdyn = xmalloc((size_t)T * DS4_N_SCONV * KV * sizeof(kdyn[0]));
        vdyn = xmalloc((size_t)T * DS4_N_SCONV * KV * sizeof(vdyn[0]));
        for (uint32_t t = 0; t < T; t++) {
            ink_ref_matvec_any(kdyn + (uint64_t)t * DS4_N_SCONV * KV, m,
                               l->ink.attn_k_conv_proj, kin + (uint64_t)t * E);
            ink_ref_matvec_any(vdyn + (uint64_t)t * DS4_N_SCONV * KV, m,
                               l->ink.attn_v_conv_proj, vin + (uint64_t)t * E);
        }
    }
    float *kc = xmalloc((size_t)T * kv_dim * sizeof(kc[0]));
    float *vc = xmalloc((size_t)T * kv_dim * sizeof(vc[0]));
    ink_ref_conv(kc, c->k, l->ink.attn_k_conv, m, T, kv_dim, kdyn, KV,
                 DS4_N_SCONV, full);
    ink_ref_conv(vc, c->v, l->ink.attn_v_conv, m, T, kv_dim, vdyn, KV,
                 DS4_N_SCONV, full);


    if (dump && getenv("DS4_INK_GPU_TEST")) {
        const uint64_t act_bytes = (uint64_t)T * kv_dim * sizeof(float);
        ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc(act_bytes);
        ds4_gpu_tensor *go = ds4_gpu_tensor_alloc(act_bytes);
        ds4_gpu_tensor *gd = NULL;
        if (full) {
            gd = ds4_gpu_tensor_alloc((uint64_t)T * DS4_N_SCONV * KV * sizeof(float));
        }
        if (!gx || !go || (full && !gd)) {
            fprintf(stderr, "inkgpu conv: buffer allocation failed\n");
        } else {
            ds4_gpu_tensor_write(gx, 0, c->k, act_bytes);
            if (full) {
                ds4_gpu_tensor_write(gd, 0, kdyn,
                                     (uint64_t)T * DS4_N_SCONV * KV * sizeof(float));
            }
            const float gscale = full ? 1.0f / sqrtf((float)(2 * DS4_N_SCONV + 1))
                                      : 1.0f / sqrtf((float)(DS4_N_SCONV + 1));
            const int ok = ds4_gpu_inkling2_conv_tensor(
                    go, gx, m->map, m->size, l->ink.attn_k_conv->abs_offset,
                    gd, T, kv_dim, DS4_N_SCONV, KV, full ? 1u : 0u,
                    NULL, 0, 0, gscale, NULL);
            float *gpu_kc = xmalloc((size_t)act_bytes);
            double maxdiff = 0.0;
            if (ok && ds4_gpu_tensor_read(go, 0, gpu_kc, act_bytes) != 0) {
                for (uint32_t i = 0; i < T * kv_dim; i++) {
                    const double d = fabs((double)gpu_kc[i] - kc[i]);
                    if (d > maxdiff) maxdiff = d;
                }
            }
            fprintf(stderr, "inkgpu conv phys %u ok %d maxdiff %.6f\n",
                    phys, ok, maxdiff);
            free(gpu_kc);
        }
        ds4_gpu_tensor_free(gd);
        ds4_gpu_tensor_free(go);
        ds4_gpu_tensor_free(gx);
    }

    /* Q/K/V/R clips and full-attention log scaling. */
    float *gpu_q_raw = NULL, *gpu_r_raw = NULL;
    if (dump && getenv("DS4_INK_GPU_TEST")) {
        gpu_q_raw = xmalloc((size_t)T * q_dim * sizeof(float));
        gpu_r_raw = xmalloc((size_t)T * DS4_N_REL * H * sizeof(float));
        memcpy(gpu_q_raw, c->q, (size_t)T * q_dim * sizeof(float));
        memcpy(gpu_r_raw, c->r, (size_t)T * DS4_N_REL * H * sizeof(float));
    }
    for (uint32_t t = 0; t < T; t++) {
        const float tau = full ? ink_ref_log_tau(t) : 1.0f;
        for (uint32_t h = 0; h < H; h++) {
            float *qv = c->q + (uint64_t)t * q_dim + (uint64_t)h * hd;
            ink_ref_clip_vec(qv,
                             (const float *)tensor_data(m, l->ink.attn_q_clip) +
                                 (uint64_t)h * hd,
                             hd, DS4_QK_CLIP);
            if (full) for (uint32_t d = 0; d < hd; d++) qv[d] *= tau;
            if (h < KV) {
                float *kvp = kc + (uint64_t)t * kv_dim + (uint64_t)h * hd;
                ink_ref_clip_vec(kvp, NULL, hd, DS4_QK_CLIP);
                float *vvp = vc + (uint64_t)t * kv_dim + (uint64_t)h * hd;
                rms_norm_no_weight(vvp, vvp, hd, DS4_RMS_EPS);
            }
            float rt[DS4_N_REL];
            for (uint32_t rr = 0; rr < DS4_N_REL; rr++) {
                rt[rr] = c->r[(uint64_t)t * DS4_N_REL * H + (uint64_t)h * DS4_N_REL + rr];
            }
            ink_ref_clip_vec(rt, (const float *)tensor_data(m, l->ink.attn_rel_clip) +
                             (uint64_t)h * DS4_N_REL,
                             DS4_N_REL, DS4_REL_CLIP);
            for (uint32_t rr = 0; rr < DS4_N_REL; rr++) {
                c->r[(uint64_t)t * DS4_N_REL * H + (uint64_t)h * DS4_N_REL + rr] =
                    full ? rt[rr] * tau : rt[rr];
            }
        }
    }
    if (gpu_q_raw) {
        const uint64_t qbytes = (uint64_t)T * H * hd * sizeof(float);
        ds4_gpu_tensor *src = ds4_gpu_tensor_alloc(qbytes);
        ds4_gpu_tensor *dst = ds4_gpu_tensor_alloc(qbytes);
        if (src && dst) {
            ds4_gpu_tensor_write(src, 0, gpu_q_raw, qbytes);
            const int ok = ds4_gpu_inkling2_clip_tensor(
                    dst, src, m->map, m->size,
                    l->ink.attn_q_clip->abs_offset, 1,
                    T * H, hd, H, DS4_QK_CLIP, NULL, 0);
            float *out = xmalloc((size_t)qbytes);
            double maxdiff = 0.0;
            if (ok && ds4_gpu_tensor_read(dst, 0, out, qbytes) != 0) {
                for (uint32_t i = 0; i < T * q_dim; i++) {
                    const double d = fabs((double)out[i] - c->q[i]);
                    if (d > maxdiff) maxdiff = d;
                }
            }
            fprintf(stderr, "inkgpu qclip phys %u ok %d maxdiff %.6f\n",
                    phys, ok, maxdiff);
            free(out);
        }
        ds4_gpu_tensor_free(dst);
        ds4_gpu_tensor_free(src);

        const uint64_t rbytes = (uint64_t)T * H * DS4_N_REL * sizeof(float);
        src = ds4_gpu_tensor_alloc(rbytes);
        dst = ds4_gpu_tensor_alloc(rbytes);
        if (src && dst) {
            ds4_gpu_tensor_write(src, 0, gpu_r_raw, rbytes);
            const int ok = ds4_gpu_inkling2_clip_tensor(
                    dst, src, m->map, m->size,
                    l->ink.attn_rel_clip->abs_offset, 1,
                    T * H, DS4_N_REL, H, DS4_REL_CLIP, NULL, 0);
            float *out = xmalloc((size_t)rbytes);
            double maxdiff = 0.0;
            if (ok && ds4_gpu_tensor_read(dst, 0, out, rbytes) != 0) {
                for (uint32_t i = 0; i < T * H * DS4_N_REL; i++) {
                    const double d = fabs((double)out[i] - c->r[i]);
                    if (d > maxdiff) maxdiff = d;
                }
            }
            fprintf(stderr, "inkgpu rclip phys %u ok %d maxdiff %.6f\n",
                    phys, ok, maxdiff);
            free(out);
        }
        ds4_gpu_tensor_free(dst);
        ds4_gpu_tensor_free(src);
    }
    free(gpu_r_raw);
    free(gpu_q_raw);
    if (dump) {
        ink_ref_dump6("qin", qin + (uint64_t)(T - 1) * E, E);
        ink_ref_dump6("kin", kin + (uint64_t)(T - 1) * E, E);
        ink_ref_dump6("vin", vin + (uint64_t)(T - 1) * E, E);
        ink_ref_dump6("q", c->q + (uint64_t)(T - 1) * q_dim + (uint64_t)(H - 1) * hd, hd);
        ink_ref_dump6("k", kc + (uint64_t)(T - 1) * kv_dim +
                            (uint64_t)(KV - 1) * hd, hd);
        ink_ref_dump6("v", vc + (uint64_t)(T - 1) * kv_dim +
                            (uint64_t)(KV - 1) * hd, hd);
        ink_ref_dump6("r", c->r + (uint64_t)(T - 1) * DS4_N_REL * H +
                             (uint64_t)(H - 1) * DS4_N_REL, DS4_N_REL);
    }

    /* Sink logits */
    float *sink = xmalloc((size_t)T * H * sizeof(sink[0]));
    for (uint32_t t = 0; t < T; t++) {
        ink_ref_matvec_any(sink + (uint64_t)t * H, m, l->ink.attn_sink_proj,
                           qin + (uint64_t)t * E);
    }

    ink_ref_attention(c->attn, c->q, kc, vc, c->r,
                      tensor_data(m, l->ink.attn_rel_bias), sink, T, full, DS4_N_SWA);
    if (dump) {
        ink_ref_dump6("attn", c->attn + (uint64_t)(T - 1) * q_dim +
                              (uint64_t)(H - 1) * hd, hd);
    }
    if (dump && getenv("DS4_INK_GPU_TEST")) {
        const uint64_t qbytes = (uint64_t)T * q_dim * sizeof(float);
        const uint64_t kvbytes = (uint64_t)T * kv_dim * sizeof(float);
        const uint64_t rbytes = (uint64_t)T * DS4_N_REL * H * sizeof(float);
        const uint64_t sbytes = (uint64_t)T * H * sizeof(float);
        ds4_gpu_tensor *gq = ds4_gpu_tensor_alloc(qbytes);
        ds4_gpu_tensor *gk = ds4_gpu_tensor_alloc(kvbytes);
        ds4_gpu_tensor *gv = ds4_gpu_tensor_alloc(kvbytes);
        ds4_gpu_tensor *gr = ds4_gpu_tensor_alloc(rbytes);
        ds4_gpu_tensor *gs = ds4_gpu_tensor_alloc(sbytes);
        ds4_gpu_tensor *go = ds4_gpu_tensor_alloc(qbytes);
        if (gq && gk && gv && gr && gs && go) {
            ds4_gpu_tensor_write(gq, 0, c->q, qbytes);
            ds4_gpu_tensor_write(gk, 0, kc, kvbytes);
            ds4_gpu_tensor_write(gv, 0, vc, kvbytes);
            ds4_gpu_tensor_write(gr, 0, c->r, rbytes);
            ds4_gpu_tensor_write(gs, 0, sink, sbytes);
            const int ok = ds4_gpu_inkling2_attn_tensor(
                    go, gq, gk, gv, gr, gs, m->map, m->size,
                    l->ink.attn_rel_bias->abs_offset, T, H, KV, hd,
                    DS4_N_REL, DS4_N_REL_EXTENT, DS4_N_SWA, full ? 1u : 0u,
                    0, 1, 0, T, T, 0, 0, 0.0f, 0);
            float *out = xmalloc((size_t)qbytes);
            double maxdiff = 0.0;
            if (ok && ds4_gpu_tensor_read(go, 0, out, qbytes) != 0) {
                for (uint32_t i = 0; i < T * q_dim; i++) {
                    const double d = fabs((double)out[i] - c->attn[i]);
                    if (d > maxdiff) maxdiff = d;
                }
            }
            fprintf(stderr, "inkgpu attn phys %u ok %d maxdiff %.6f\n",
                    phys, ok, maxdiff);
            free(out);
        }
        ds4_gpu_tensor_free(go);
        ds4_gpu_tensor_free(gs);
        ds4_gpu_tensor_free(gr);
        ds4_gpu_tensor_free(gv);
        ds4_gpu_tensor_free(gk);
        ds4_gpu_tensor_free(gq);
    }

    /* Gated attention output, output projection, post-conv, residual. */
    float *gate = xmalloc((size_t)T * q_dim * sizeof(gate[0]));
    float *attn_out = xmalloc((size_t)T * E * sizeof(attn_out[0]));
    for (uint32_t t = 0; t < T; t++) {
        matvec_q8_0(gate + (uint64_t)t * q_dim, m, l->ink.attn_gate,
                    qin + (uint64_t)t * E);
        for (uint32_t i = 0; i < q_dim; i++) {
            c->attn[(uint64_t)t * q_dim + i] *= ink_ref_sigmoid(gate[(uint64_t)t * q_dim + i]);
        }
        matvec_q8_0(attn_out + (uint64_t)t * E, m, l->attn_output,
                    c->attn + (uint64_t)t * q_dim);
    }
    /* Refusal subspace: y -= sum_r v_r (v_r . y) on the attention output
     * before the post-convolution, matching the baked wo edit. */
    if (c->steer && c->steer_rank) {
        for (uint32_t t = 0; t < T; t++) {
            float *y = attn_out + (uint64_t)t * E;
            for (uint32_t r = 0; r < c->steer_rank; r++) {
                const float *v = c->steer +
                                 ((uint64_t)phys * c->steer_rank + r) * E;
                double dot = 0.0;
                for (uint32_t i = 0; i < E; i++) dot += (double)v[i] * y[i];
                const float d = (float)dot;
                for (uint32_t i = 0; i < E; i++) y[i] -= d * v[i];
            }
        }
    }
    float *attn_conv = xmalloc((size_t)T * E * sizeof(attn_conv[0]));
    ink_ref_conv(attn_conv, attn_out, l->ink.attn_post_conv, m, T, E, NULL, 0,
                 DS4_N_SCONV, false);
    if (dump) ink_ref_dump6("attn_post", attn_conv + (uint64_t)(T - 1) * E, E);
    if (dump && getenv("DS4_INK_GPU_TEST")) {
        const uint64_t act_bytes = (uint64_t)T * E * sizeof(float);
        ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc(act_bytes);
        ds4_gpu_tensor *go = ds4_gpu_tensor_alloc(act_bytes);
        if (gx && go) {
            ds4_gpu_tensor_write(gx, 0, attn_out, act_bytes);
            const int ok = ds4_gpu_inkling2_conv_tensor(
                    go, gx, m->map, m->size, l->ink.attn_post_conv->abs_offset,
                    NULL, T, E, DS4_N_SCONV, 0, 0,
                    NULL, 0, 0,
                    1.0f / sqrtf((float)(DS4_N_SCONV + 1)), NULL);
            float *gpu_c = xmalloc((size_t)act_bytes);
            double maxdiff = 0.0;
            if (ok && ds4_gpu_tensor_read(go, 0, gpu_c, act_bytes) != 0) {
                for (uint32_t i = 0; i < T * E; i++) {
                    const double d = fabs((double)gpu_c[i] - attn_conv[i]);
                    if (d > maxdiff) maxdiff = d;
                }
            }
            fprintf(stderr, "inkgpu attn_post phys %u ok %d maxdiff %.6f\n",
                    phys, ok, maxdiff);
            free(gpu_c);
        }
        ds4_gpu_tensor_free(go);
        ds4_gpu_tensor_free(gx);
    }

    const bool block_start = (phys % DS4_N_ATTN_RES_BLOCK) == 0;
    if (block_start) {
        /* This visit starts a new residual stream: the block bank keeps the
         * pre-attention residual, and the attention output becomes cur. */
        c->bank[c->n_bank] = xmalloc((size_t)T * E * sizeof(float));
        memcpy(c->bank[c->n_bank], inpSA, (size_t)T * E * sizeof(float));
        c->n_bank++;
        memcpy(x, attn_conv, (size_t)T * E * sizeof(float));
    } else {
        for (uint32_t i = 0; i < T * E; i++) x[i] = inpSA[i] + attn_conv[i];
    }
    if (dump) ink_ref_dump6("ffn_inp", x + (uint64_t)(T - 1) * E, E);

    /* FFN input: depth mix, loop control, norm, MoE, post-conv, residual.
     * The residual add uses ffn_inp (the post-attention cur), NOT the mixed
     * FFN input; llama.cpp's build_layer keeps those two separate. */
    float *ffn_resid = xmalloc((size_t)T * E * sizeof(ffn_resid[0]));
    memcpy(ffn_resid, x, (size_t)T * E * sizeof(ffn_resid[0]));
    float *ffn_in = xmalloc((size_t)T * E * sizeof(ffn_in[0]));
    if (l->ink.ffn_res_query) {
        ink_ref_mix(ffn_in, c->bank, c->n_bank, x,
                    tensor_data(m, l->ink.ffn_res_query), 1, T, E);
        if (dump && getenv("DS4_INK_GPU_TEST")) {
            ink_ref_gpu_mix_test(m, c->bank, c->n_bank, x, ffn_in, 1, T, E,
                                 l->ink.ffn_res_query->abs_offset, "ffn", phys);
        }
    } else {
        memcpy(ffn_in, x, (size_t)T * E * sizeof(ffn_in[0]));
    }
    if (messages) {
        const float *msg = messages + (uint64_t)3 * T * E;
        float *controlled = xmalloc((size_t)T * E * sizeof(controlled[0]));
        for (uint32_t t = 0; t < T; t++) {
            ink_ref_control(controlled + (uint64_t)t * E, ffn_in + (uint64_t)t * E,
                            msg + (uint64_t)t * E,
                            l->ink.loop_ffn_ctrl_down, l->ink.loop_ffn_ctrl_gain,
                            l->ink.loop_ffn_ctrl_forget, m, E, DS4_N_LOOP_RANK);
        }
        if (dump && getenv("DS4_INK_GPU_TEST")) {
            ink_ref_gpu_control_test(m, ffn_in, msg, l->ink.loop_ffn_ctrl_down,
                                     l->ink.loop_ffn_ctrl_gain,
                                     l->ink.loop_ffn_ctrl_forget,
                                     controlled, T, E, "ffn", phys);
        }
        memcpy(ffn_in, controlled, (size_t)T * E * sizeof(controlled[0]));
        free(controlled);
    }
    if (dump) ink_ref_dump6("ffn_mix", ffn_in + (uint64_t)(T - 1) * E, E);
    for (uint32_t t = 0; t < T; t++) {
        rms_norm_weight(c->norm + (uint64_t)t * E, ffn_in + (uint64_t)t * E,
                        tensor_data(m, l->ffn_norm), E, DS4_RMS_EPS);
    }
    if (dump) ink_ref_dump6("ffn_norm", c->norm + (uint64_t)(T - 1) * E, E);

    /* Router + top-8 + SiTU experts. IQ4_NL reference path. */
    float *ffn_out = xmalloc((size_t)T * E * sizeof(ffn_out[0]));
    memset(ffn_out, 0, (size_t)T * E * sizeof(ffn_out[0]));
    const uint32_t use = DS4_N_EXPERT_USED;
    for (uint32_t t = 0; t < T; t++) {
        float logits[DS4_N_EXPERT];
        float probs[DS4_N_EXPERT];
        ink_ref_matvec_any(logits, m, l->ffn_gate_inp, c->norm + (uint64_t)t * E);
        for (uint32_t e = 0; e < DS4_N_EXPERT; e++) {
            probs[e] = ink_ref_sigmoid(logits[e]);
            logits[e] = probs[e] + tensor_1d_value(m, l->ffn_exp_probs_b, e);
        }
        int sel[32];
        for (uint32_t k = 0; k < use; k++) {
            int best = -1;
            float bestv = -1e30f;
            for (uint32_t e = 0; e < DS4_N_EXPERT; e++) {
                bool used = false;
                for (uint32_t j = 0; j < k; j++) if (sel[j] == (int)e) used = true;
                if (!used && logits[e] > bestv) { bestv = logits[e]; best = (int)e; }
            }
            sel[k] = best;
        }
        float sum = 0.0f;
        for (uint32_t k = 0; k < use; k++) sum += probs[sel[k]];
        sum += 1e-20f;
        const float *xrow = c->norm + (uint64_t)t * E;
        float *outrow = ffn_out + (uint64_t)t * E;
        for (uint32_t k = 0; k < use; k++) {
            const uint32_t e = (uint32_t)sel[k];
            const float weight = probs[e] / sum * DS4_ROUTE_SCALE;
            float gu[2 * DS4_N_FF_EXP];
            float down_v[DS4_N_EMBD];
            ink_ref_matvec_expert_all(gu, m, l->ink.ffn_gate_up_exps, xrow, e,
                                      2u * DS4_N_FF_EXP);
            for (uint32_t i = 0; i < DS4_N_FF_EXP; i++) {
                const float g = gu[i];
                const float u = gu[DS4_N_FF_EXP + i];
                const float ga = DS4_SITU_BETA * tanhf(g / DS4_SITU_BETA) *
                                 ink_ref_sigmoid(g);
                const float ua = DS4_SITU_LINEAR_BETA > 0.0f
                                     ? DS4_SITU_LINEAR_BETA * tanhf(u / DS4_SITU_LINEAR_BETA)
                                     : u;
                gu[i] = ga * ua;
            }
            ink_ref_matvec_expert_all(down_v, m, l->ffn_down_exps, gu, e,
                                      DS4_N_EMBD);
            for (uint32_t i = 0; i < E; i++) outrow[i] += weight * down_v[i];
        }
    }

    if (dump && getenv("DS4_INK_GPU_TEST")) {
        ink_ref_gpu_moe_test(m, c->norm, l, ffn_out, T, E, phys);
    }

    float *ffn_conv = xmalloc((size_t)T * E * sizeof(ffn_conv[0]));
    ink_ref_conv(ffn_conv, ffn_out, l->ink.ffn_post_conv, m, T, E, NULL, 0,
                 DS4_N_SCONV, false);
    if (dump) ink_ref_dump6("ffn_out", ffn_conv + (uint64_t)(T - 1) * E, E);
    for (uint32_t i = 0; i < T * E; i++) x[i] = ffn_resid[i] + ffn_conv[i];
    if (dump) ink_ref_dump6("l_out", x + (uint64_t)(T - 1) * E, E);

    free(ffn_conv);
    free(ffn_out);
    free(ffn_in);
    free(ffn_resid);
    free(attn_conv);
    free(attn_out);
    free(gate);
    free(sink);
    free(kc);
    free(vc);
    free(kdyn);
    free(vdyn);
    free(qin);
    free(kin);
    free(vin);
    if (messages) {
        for (uint32_t j = 0; j < 3; j++) free(inputs[j]);
    }
    free(mixed);
    free(inpSA);
}

/* Text-only prefill; returns logits for the last token. */
static int inkling2_ref_forward(const ds4_model *m, const ds4_weights *w,
                                const int *tokens, int T, float *logits) {
    if (!m || !w || !tokens || T <= 0 || !logits) return 1;
    const uint32_t E = DS4_N_EMBD;
    uint32_t steer_rank = 0;
    float *steer = inkling2_load_steer(&steer_rank);
    const char *gpu_graph_env = getenv("DS4_INK_GPU_GRAPH");
    if (gpu_graph_env && gpu_graph_env[0] && gpu_graph_env[0] != '0') {
        const int rc = inkling2_gpu_forward(m, w, tokens, T, logits,
                                            steer, steer_rank, NULL);
        free(steer);
        return rc;
    }
    ink_ref_ctx c;
    memset(&c, 0, sizeof(c));
    c.steer = steer;
    c.steer_rank = steer_rank;
    c.m = m;
    c.w = w;
    c.T = (uint32_t)T;
    c.x = xmalloc((size_t)T * E * sizeof(float));
    c.q = xmalloc((size_t)T * DS4_N_HEAD * DS4_N_HEAD_DIM * sizeof(float));
    c.k = xmalloc((size_t)T * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * sizeof(float));
    c.v = xmalloc((size_t)T * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * sizeof(float));
    c.r = xmalloc((size_t)T * DS4_N_REL * DS4_N_HEAD * sizeof(float));
    c.attn = xmalloc((size_t)T * DS4_N_HEAD * DS4_N_HEAD_DIM * sizeof(float));
    c.norm = xmalloc((size_t)T * E * sizeof(float));

    for (int t = 0; t < T; t++) {
        embed_token_q8_0(m, w, tokens[t], c.x + (uint64_t)t * E);
        if (getenv("DS4_INK_TOKENDBG")) {
            const float *r = c.x + (uint64_t)t * E;
            fprintf(stderr, "inktok %d id %d raw %.4f %.4f %.4f | %.4f %.4f %.4f\n",
                    t, tokens[t], r[0], r[1], r[2], r[E-3], r[E-2], r[E-1]);
        }
        if (w->token_norm) {
            rms_norm_weight(c.x + (uint64_t)t * E, c.x + (uint64_t)t * E,
                            tensor_data(m, w->token_norm), E, DS4_RMS_EPS);
        }
    }
    if (getenv("DS4_INK_DUMP") && getenv("DS4_INK_DUMP_LAYER") && atoi(getenv("DS4_INK_DUMP_LAYER")) == 0) {
        ink_ref_dump6("embd", c.x + (uint64_t)(T - 1) * E, E);
    }

    int visit_limit = 0;
    const char *visits_env = getenv("DS4_INK_VISITS");
    if (visits_env) visit_limit = atoi(visits_env);
    uint32_t visit_count = 0;
    for (uint32_t il = 0; il < DS4_N_LOOP_START && (!visit_limit || visit_count < (uint32_t)visit_limit); il++) {
        ink_ref_layer(&c, il, il, c.x, NULL);
        visit_count++;
        if (getenv("DS4_INKLING2_TRACE")) {
            const float *r = c.x + (uint64_t)(T - 1) * E;
            double ss = 0; for (uint32_t i = 0; i < E; i++) ss += (double)r[i] * r[i];
            fprintf(stderr, "ink trace prelude %u norm %.4f\n", il, sqrt(ss));
        }
    }
    float *prelude = xmalloc((size_t)T * E * sizeof(float));
    memcpy(prelude, c.x, (size_t)T * E * sizeof(float));
    const uint32_t prelude_blocks = c.n_bank;

    bool stop_early = visit_limit > 0 && visit_count >= (uint32_t)visit_limit;
    for (uint32_t pass = 0; pass < DS4_N_LOOP_PASSES && !stop_early; pass++) {
        float *bank[32];
        uint32_t n_bank = 0;
        float *bank_out = NULL;
        if (pass > 0) {
            for (uint32_t b = prelude_blocks + 1; b < c.n_bank; b++) {
                bank[n_bank++] = c.bank[b];
            }
            bank_out = xmalloc((size_t)T * E * sizeof(float));
            memcpy(bank_out, c.x, (size_t)T * E * sizeof(float));
            memcpy(c.x, prelude, (size_t)T * E * sizeof(float));
            c.n_bank = prelude_blocks;
        }
        for (uint32_t ip = DS4_N_LOOP_START; ip < DS4_N_LOOP_END; ip++) {
            if (visit_limit > 0 && visit_count >= (uint32_t)visit_limit) { stop_early = true; break; }
            float *messages = NULL;
            if (pass > 0) {
                messages = xmalloc((size_t)4 * T * E * sizeof(float));
                const ds4_layer_weights *l = &w->layer[ip];
                ink_ref_mix(messages, bank, n_bank, bank_out,
                            tensor_data(m, l->ink.loop_msg_query), 4, T, E);
            }
            const uint32_t visit = pass == 0 ? ip : DS4_N_PHYS_LAYER +
                                    (pass - 1) * (DS4_N_LOOP_END - DS4_N_LOOP_START) +
                                    (ip - DS4_N_LOOP_START);
            ink_ref_layer(&c, visit, ip, c.x, messages);
            visit_count++;
            free(messages);
            if (getenv("DS4_INKLING2_TRACE")) {
                const float *r = c.x + (uint64_t)(T - 1) * E;
                double ss = 0; for (uint32_t i = 0; i < E; i++) ss += (double)r[i] * r[i];
                fprintf(stderr, "ink trace visit %u phys %u norm %.4f\n", visit, ip, sqrt(ss));
            }
        }
        free(bank_out);
    }
    for (uint32_t il = DS4_N_LOOP_END; il < DS4_N_PHYS_LAYER && !stop_early; il++) {
        ink_ref_layer(&c, il, il, c.x, NULL);
        visit_count++;
        if (getenv("DS4_INKLING2_TRACE")) {
            const float *r = c.x + (uint64_t)(T - 1) * E;
            double ss = 0; for (uint32_t i = 0; i < E; i++) ss += (double)r[i] * r[i];
            fprintf(stderr, "ink trace postlude %u norm %.4f\n", il, sqrt(ss));
        }
    }

    float *out = xmalloc((size_t)T * E * sizeof(float));
    ink_ref_mix(out, c.bank, c.n_bank, c.x,
                tensor_data(m, w->output_res_query), 1, T, E);
    for (int t = 0; t < T; t++) {
        rms_norm_weight(out + (uint64_t)t * E, out + (uint64_t)t * E,
                        tensor_data(m, w->output_norm), E, DS4_RMS_EPS);
    }
    float *last = out + (uint64_t)(T - 1) * E;
    if (getenv("DS4_INKLING2_TRACE")) {
        double ss = 0; for (uint32_t i = 0; i < E; i++) ss += (double)last[i] * last[i];
        fprintf(stderr, "ink trace output norm %.4f\n", sqrt(ss));
    }
    matvec_q8_0(logits, m, w->output, last);
    if (DS4_LOGIT_SOFTCAP != 0.0f) {
        const float cap = DS4_LOGIT_SOFTCAP;
        for (uint32_t i = 0; i < DS4_N_VOCAB; i++) {
            logits[i] = cap * tanhf(logits[i] / cap);
        }
    }
    free(out);
    free(prelude);
    for (uint32_t b = 0; b < c.n_bank; b++) free(c.bank[b]);
    free(c.norm);
    free(c.attn);
    free(c.r);
    free(c.v);
    free(c.k);
    free(c.q);
    free(c.x);
    free(steer);
    return 0;
}
