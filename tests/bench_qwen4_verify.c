/* Cost and accuracy of one Qwen4 speculative-verify forward of T rows.
 *
 *   DS4_TEST_MODEL=/path/to/Qwen4-35B.gguf ./tests/bench_qwen4_verify [exact 0|1] [reps] [T,T,...]
 *
 * Every T starts from the same state (restored between runs).  Row r is
 * compared with the T = 1 forward at the same position: max |dlogit| and
 * argmax flips.  Stage times: DS4_QWEN4_STAGE_TS_PROFILE=1 with a single T. */
#include "ds4.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

double ds4_test_qwen4_verify_ms(ds4_session *s, const int *toks, uint32_t T, bool exact, float *rows);
static int cmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static void fail(const char *w) { fprintf(stderr, "FAIL: %s\n", w); exit(1); }

int main(int argc, char **argv) {
    const char *model = getenv("DS4_TEST_MODEL");
    if (!model || !model[0]) fail("set DS4_TEST_MODEL");
    const bool exact = argc > 1 ? atoi(argv[1]) != 0 : true;
    const int reps = argc > 2 ? atoi(argv[2]) : 15;
    char list[128];
    snprintf(list, sizeof(list), "%s", argc > 3 ? argv[3] : "1,2,3,4,5,6,7,8");
    setenv("DS4_QWEN4_PLD", "1", 1);
    setenv("DS4_QWEN4_PLD_SPAN", "16", 1);
    ds4_engine_options opt = {.model_path = model, .backend = DS4_BACKEND_METAL, .n_threads = 1,
                              .context_size = 16384, .glm_mtp = true, .mtp_draft_tokens = 1};
    ds4_engine *e = NULL;
    ds4_session *s = NULL;
    char err[256] = "";
    if (ds4_engine_open(&e, &opt) || ds4_session_create(&s, e, 16384)) fail("open");
    const int V = ds4_engine_vocab_size(e);
    static char text[65536];
    size_t n = (size_t)snprintf(text, sizeof(text), "<|im_start|>user\nExplain this module and rewrite it:\n");
    for (int i = 0; i < 40; i++)
        n += (size_t)snprintf(text + n, sizeof(text) - n, "def step_%d(state, value):\n    state['k%d'] = value * %d\n    return state\n\n", i, i * 7 % 31, i * 13 % 17);
    snprintf(text + n, sizeof(text) - n, "<|im_end|>\n<|im_start|>assistant\n<think></think>");
    ds4_tokens a = {0};
    ds4_tokenize_rendered_chat(e, text, &a);
    if (ds4_session_sync(s, &a, err, sizeof(err))) fail(err);
    /* the greedy continuation and its one-token-at-a-time logits */
    int toks[17];
    float *ref = malloc((size_t)17 * V * sizeof(float)), *rows = malloc((size_t)17 * V * sizeof(float));
    /* DS4_BENCH_NOREF=1: prompt tokens, no reference steps (clean stage profiles) */
    const bool noref = getenv("DS4_BENCH_NOREF") != NULL;
    toks[0] = ds4_session_argmax(s);
    const int base = ds4_session_pos(s);
    for (int i = 0; noref && i < 17; i++) toks[i] = a.v[a.len / 2 + i];
    for (int i = 0; !noref && i < 16; i++) {
        if (ds4_session_eval(s, toks[i], err, sizeof(err))) fail(err);
        if (ds4_session_copy_logits(s, ref + (size_t)i * V, V) != V) fail("logits");
        toks[i + 1] = ds4_session_argmax(s);
    }
    if (!noref) {
        ds4_session_invalidate(s);
        if (ds4_session_sync(s, &a, err, sizeof(err)) || ds4_session_pos(s) != base) fail("resync");
    }
    printf("prompt %d tokens, exact rows %d, %d reps\n", base, exact, reps);
    for (char *t = strtok(list, ","); t; t = strtok(NULL, ",")) {
        const int T = atoi(t);
        double ms[256];
        const int R = reps > 256 ? 256 : reps;
        for (int i = -3; i < R; i++) {
            const double v = ds4_test_qwen4_verify_ms(s, toks, (uint32_t)T, exact, rows);
            if (v < 0) { fprintf(stderr, "T %d: %.0f\n", T, v); fail("verify"); }
            if (i >= 0) ms[i] = v;
        }
        qsort(ms, (size_t)R, sizeof(ms[0]), cmp);
        float worst = 0; int flips = 0; double sq = 0;
        for (int r = 0; !noref && r < T; r++) {
            int x = 0, y = 0;
            const float *p = rows + (size_t)r * V, *q = ref + (size_t)r * V;
            for (int k = 0; k < V; k++) {
                const float d = fabsf(p[k] - q[k]);
                if (d > worst) worst = d;
                sq += (double)d * d;
                if (p[k] > p[x]) x = k;
                if (q[k] > q[y]) y = k;
            }
            flips += x != y;
        }
        printf("T %2d  median %6.2f ms  min %6.2f  p90 %6.2f  | per row %5.2f | max dlogit %.4f rms %.5f flips %d\n",
               T, ms[R / 2], ms[0], ms[R * 9 / 10], ms[R / 2] / T, worst, sqrt(sq / ((double)T * V)), flips);
        fflush(stdout);
    }
    ds4_session_free(s);
    ds4_engine_close(e);
    return 0;
}
