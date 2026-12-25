/* Model-backed oracle for the live state of a Qwen4 session after rewinds.
 *
 * Run with the production ds4 slot stopped (one model process on 64 GB):
 *   DS4_TEST_MODEL=/path/to/Qwen4-35B.gguf make test-qwen4-rewind-state
 *
 * X decodes a copy-heavy reply speculatively (MTP, plus prompt lookup with
 * DS4_QWEN4_PLD=1); Y evaluates the same tokens one at a time and is never
 * rewound.  A first pass never rewinds: it shows the drift that batched
 * verification alone causes (rounding; it grows over the reply).  The second
 * pass rewinds X into every third block of 4+ tokens, as the server does when
 * a tool call ends there, and one token into each block that follows a rejected
 * draft (that draft's snapshot sits at the same position).  After a rewind X must pick the token the block had
 * verified next, and must not flip Y's argmax where Y is certain: a state that
 * was reset or taken from a rejected draft is 30+ logits off.  Then the rewind
 * point: restore, and its loss when another prompt takes the session. */
#include "ds4.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CTX 16384

static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s\n", what);
    exit(1);
}

typedef struct { float max; int rows, flips; float flip_gap; } drift;
static float *lx, *ly;
static int vocab;

/* Largest logit difference, and argmax flips with the reference's top-2 gap. */
static void compare(ds4_session *x, ds4_session *y, drift *d) {
    if (ds4_session_copy_logits(x, lx, vocab) != vocab || ds4_session_copy_logits(y, ly, vocab) != vocab) fail("copy logits");
    int ax = 0, ay = 0;
    for (int k = 0; k < vocab; k++) {
        const float v = fabsf(lx[k] - ly[k]);
        if (v > d->max) d->max = v;
        if (lx[k] > lx[ax]) ax = k;
        if (ly[k] > ly[ay]) ay = k;
    }
    d->rows++;
    if (ax != ay) {
        d->flips++;
        if (ly[ay] - ly[ax] > d->flip_gap) d->flip_gap = ly[ay] - ly[ax];
    }
}

static void report(const char *what, const drift *d) {
    printf("%-34s rows %3d  max |dlogit| %8.4f  argmax flips %d (largest top-2 gap %.4f)\n",
           what, d->rows, d->max, d->flips, d->flip_gap);
}

int main(void) {
    const char *model = getenv("DS4_TEST_MODEL");
    if (!model || !model[0]) fail("set DS4_TEST_MODEL to the Qwen4-35B GGUF");
    setenv("DS4_QWEN4_VISION_REWIND", "1", 1);
    const bool pld = getenv("DS4_QWEN4_PLD") && getenv("DS4_QWEN4_PLD")[0] == '1';
    ds4_engine_options opt = {.model_path = model, .backend = DS4_BACKEND_METAL, .n_threads = 1,
                              .context_size = CTX, .glm_mtp = true, .mtp_draft_tokens = 1,
                              .mtp_path = getenv("DS4_TEST_DRAFTER")};   /* a DFlash2 drafter, or none */
    ds4_engine *e = NULL;
    char err[256] = "";
    if (ds4_engine_open(&e, &opt) != 0) fail("engine open");
    vocab = ds4_engine_vocab_size(e);
    lx = malloc((size_t)vocab * sizeof(float));
    ly = malloc((size_t)vocab * sizeof(float));

    static char text[65536];
    size_t n = 0;
    n += (size_t)snprintf(text + n, sizeof(text) - n, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nRepeat this file exactly:\n");
    for (int i = 0; i < 60; i++)
        n += (size_t)snprintf(text + n, sizeof(text) - n, "def step_%d(state, value):\n    state['k%d'] = value * %d\n    return state\n\n", i, i * 7 % 31, i * 13 % 17);
    snprintf(text + n, sizeof(text) - n, "<|im_end|>\n<|im_start|>assistant\n<think></think>");
    ds4_tokens a = {0}, other = {0};
    ds4_tokenize_rendered_chat(e, text, &a);

    ds4_session *x = NULL, *y = NULL;
    if (ds4_session_create(&x, e, CTX) || ds4_session_create(&y, e, CTX)) fail("session create");
    if (ds4_session_sync(x, &a, err, sizeof(err)) || ds4_session_sync(y, &a, err, sizeof(err))) fail(err);
    if (!ds4_session_mark_rewind_point(x) || ds4_session_rewind_point_pos(x) != a.len) fail("mark rewind point");

    drift control = {0}, rewound = {0}, after = {0}, point = {0};
    drift greedy_start = {0};
    const bool drafter = getenv("DS4_TEST_DRAFTER") != NULL;
    int spans = 0, rewinds = 0, after_reject = 0, wrong_next = 0, starts = 0;
    for (int pass = 0; pass < 2; pass++) {
        spans = 0;
        int prev = 0;
        while (ds4_session_pos(x) < a.len + 420) {
            int acc[32];
            const int start = ds4_session_pos(x);
            const int k = ds4_session_eval_speculative_argmax(x, ds4_session_argmax(x), 32, -1, acc, 32, err, sizeof(err));
            if (k <= 0) fail(err);
            int keep = k;
            const bool span = k >= 4, rejected = prev == 1;
            spans += span;
            prev = k;
            /* back to the block's first token, which the server takes again
             * alone when the sampling changes there: a tool call's syntax is
             * greedy, its arguments are not.  A state that was reset instead
             * keeps the logits of the block's end. */
            if (pass == 1 && k >= (drafter ? 2 : 4) && ++starts % 4 == 0) {
                ds4_session_rewind(x, start);
                if (!ds4_session_checkpoint_valid(x) || ds4_session_pos(x) != start) fail("rewind to a greedy block's start");
                compare(x, y, &greedy_start);
                if (ds4_session_eval(x, acc[0], err, sizeof(err)) || ds4_session_eval(y, acc[0], err, sizeof(err))) fail(err);
                compare(x, y, &after);
                continue;
            }
            if (span && pass == 1 && (rejected || spans % 3 == 0)) {
                keep = rejected ? 1 : 1 + (spans * 5) % (k - 1);
                after_reject += rejected;
                ds4_session_rewind(x, start + keep);
                rewinds++;
                if (!ds4_session_checkpoint_valid(x) || ds4_session_pos(x) != start + keep) fail("rewind lost the checkpoint");
                if (ds4_session_argmax(x) != acc[keep]) {
                    wrong_next++;
                    fprintf(stderr, "rewind to %d (block at %d, %d of %d kept): next token %d, the block verified %d\n",
                            start + keep, start, keep, k, ds4_session_argmax(x), acc[keep]);
                }
            }
            for (int i = 0; i < keep; i++) if (ds4_session_eval(y, acc[i], err, sizeof(err))) fail(err);
            compare(x, y, pass == 0 ? &control : keep != k ? &rewound : &after);
        }
        printf("pass %d: reply %d tokens, blocks >= 4 tokens: %d, rewinds into them: %d (%d after a rejected draft)\n",
               pass, ds4_session_pos(x) - a.len, spans, rewinds, after_reject);
        if (pass == 0) {
            ds4_session_invalidate(x);
            ds4_session_invalidate(y);
            if (ds4_session_sync(x, &a, err, sizeof(err)) || ds4_session_sync(y, &a, err, sizeof(err))) fail(err);
            if (!ds4_session_mark_rewind_point(x)) fail("mark rewind point again");
        }
    }
    report("no rewinds", &control);
    report("right after a rewind into a block", &rewound);
    report("back at a greedy block's start", &greedy_start);
    report("other blocks of the rewound pass", &after);

    /* a drafter samples every row of its blocks; the server goes back to a
     * block's first token when a tool call begins inside it */
    drift start = {0}, resampled = {0}, reference = {0}, saved = {0};
    bool redrawn = false;
    if (getenv("DS4_TEST_DRAFTER")) {
        uint64_t rng = 99;
        ds4_session_invalidate(x);
        ds4_session_invalidate(y);
        if (ds4_session_sync(x, &a, err, sizeof(err)) || ds4_session_sync(y, &a, err, sizeof(err))) fail(err);
        for (int block = 0; block < 45; block++) {
            int acc[32];
            const int from = ds4_session_pos(x), t = ds4_session_sample(x, 0.7f, 0, 0.95f, 0.0f, &rng);
            int k = ds4_session_eval_speculative(x, t, 32, -1, 0.7f, 0, 0.95f, 0.0f, &rng, acc, 32, err, sizeof(err));
            if (k <= 0) fail(err);
            if (block % 3 == 1) {
                ds4_session_rewind(x, from);
                if (!ds4_session_checkpoint_valid(x) || ds4_session_pos(x) != from) fail("rewind to a block's start");
                compare(x, y, &start);
                if (ds4_session_eval(x, acc[0], err, sizeof(err))) fail(err);
                k = 1;
            }
            for (int i = 0; i < k; i++) if (ds4_session_eval(y, acc[i], err, sizeof(err))) fail(err);
            compare(x, y, block % 3 == 1 ? &resampled : &reference);
        }
        report("sampled blocks", &reference);
        report("back at a block's start", &start);
        report("its first token again", &resampled);

        /* With min-p the verifies are screened: their logits are exact only as
         * far down as the sampler looks.  A checkpoint must hold them all, and
         * a reader of all of them must leave the token drawn ahead as it is.
         * Either makes the session's next verifies whole: a new one for each. */
        for (int reader = 0; reader < 2; reader++) {
            ds4_session *w = NULL, *z = NULL, *whole = NULL;
            ds4_token_score top[4];
            uint64_t again = rng;
            if (ds4_session_create(&w, e, CTX) || ds4_session_create(&z, e, CTX) || ds4_session_create(&whole, e, CTX)) fail("session create");
            if (ds4_session_sync(w, &a, err, sizeof(err)) || ds4_session_sync(whole, &a, err, sizeof(err))) fail(err);
            for (int block = 0; block < 12; block++) {
                int acc[32];
                const int t = ds4_session_sample(w, 0.7f, 0, 0.95f, 0.05f, &rng);
                const int k = ds4_session_eval_speculative(w, t, 32, -1, 0.7f, 0, 0.95f, 0.05f, &rng, acc, 32, err, sizeof(err));
                if (k <= 0) fail(err);
                /* the same blocks on a session whose verifies are whole from the second on */
                int same[32];
                if (block == 1 && ds4_session_top_logprobs(whole, top, 4) != 4) fail("top logprobs");
                if (ds4_session_sample(whole, 0.7f, 0, 0.95f, 0.05f, &again) != t ||
                    ds4_session_eval_speculative(whole, t, 32, -1, 0.7f, 0, 0.95f, 0.05f, &again, same, 32, err, sizeof(err)) != k ||
                    memcmp(acc, same, (size_t)k * sizeof(int)) != 0 || again != rng) fail("a screened block takes other tokens than a whole one");
                /* syntax, then an argument that begins inside a block: the row
                 * a greedy block left is exact only at its top, and the
                 * sampler reads further down once the rewind brings it back */
                if (block % 3 != 1) continue;   /* never the last block: the token drawn ahead is looked at below */
                for (int greedy = 0; greedy < 2; greedy++) {
                    const int from = ds4_session_pos(w), g = ds4_session_argmax(w);
                    const int n = ds4_session_eval_speculative_argmax(w, g, 32, -1, acc, 32, err, sizeof(err));
                    if (n <= 0) fail(err);
                    if (ds4_session_argmax(whole) != g ||
                        ds4_session_eval_speculative_argmax(whole, g, 32, -1, same, 32, err, sizeof(err)) != n ||
                        memcmp(acc, same, (size_t)n * sizeof(int)) != 0) fail("a screened greedy block takes other tokens than a whole one");
                    if (!greedy) continue;
                    ds4_session_rewind(w, from);
                    ds4_session_rewind(whole, from);
                    if (ds4_session_pos(w) != from || ds4_session_pos(whole) != from) fail("rewind to a screened block's start");
                }
            }
            if (reader) {
                const uint64_t drawn = rng;
                if (ds4_session_top_logprobs(w, top, 4) != 4) fail("top logprobs");
                (void)ds4_session_sample(w, 0.7f, 0, 0.95f, 0.05f, &rng);
                redrawn = rng != drawn;
            } else {
                FILE *fp = tmpfile();
                if (!fp || ds4_session_save_payload(w, fp, err, sizeof(err))) fail(err);
                const long bytes = ftell(fp);
                rewind(fp);
                if (ds4_session_load_payload(z, fp, (uint64_t)bytes, err, sizeof(err))) fail(err);
                fclose(fp);
                compare(z, whole, &saved);
            }
            ds4_session_free(w);
            ds4_session_free(z);
            ds4_session_free(whole);
        }
        report("a checkpoint after screened blocks", &saved);
        ds4_session_invalidate(x);
        if (ds4_session_sync(x, &a, err, sizeof(err)) || !ds4_session_mark_rewind_point(x)) fail("mark rewind point after the blocks");
        for (int i = 0; i < 8; i++) if (ds4_session_eval(x, a.v[i], err, sizeof(err))) fail(err);
    }

    /* the point: restore it and evaluate another continuation on both */
    ds4_session_rewind(x, a.len);
    if (!ds4_session_checkpoint_valid(x) || ds4_session_pos(x) != a.len) fail("rewind to the point");
    ds4_session_invalidate(y);
    if (ds4_session_sync(y, &a, err, sizeof(err))) fail(err);
    for (int i = 0; i < 48; i++) {
        const int t = a.v[a.len / 2 + i];
        if (ds4_session_eval(x, t, err, sizeof(err)) || ds4_session_eval(y, t, err, sizeof(err))) fail(err);
        compare(x, y, &point);
    }
    report("after a rewind to the point", &point);

    /* a point marked where a decoded reply ended (a thinking turn leaves the
     * live state exactly there): the same tokens give the same logits before
     * and after a detour */
    enum { STEPS = 32 };
    drift decoded = {0};
    float *straight = malloc((size_t)STEPS * (size_t)vocab * sizeof(float));
    if (!straight) fail("alloc");
    for (const int from = ds4_session_pos(x); ds4_session_pos(x) < from + 60;) {
        int acc[32];
        if (ds4_session_eval_speculative_argmax(x, ds4_session_argmax(x), 32, -1, acc, 32, err, sizeof(err)) <= 0) fail(err);
    }
    for (int i = 0; i < 2; i++) if (ds4_session_eval(x, a.v[i], err, sizeof(err))) fail(err);
    const int mark = ds4_session_pos(x);
    if (!ds4_session_mark_rewind_point(x) || ds4_session_rewind_point_pos(x) != mark) fail("mark after a reply");
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < STEPS; i++) {
            float *row = straight + (size_t)i * (size_t)vocab;
            if (ds4_session_eval(x, a.v[a.len / 3 + i], err, sizeof(err))) fail(err);
            if (ds4_session_copy_logits(x, pass ? lx : row, vocab) != vocab) fail("copy logits");
            for (int k = 0; pass && k < vocab; k++) {
                const float v = fabsf(lx[k] - row[k]);
                if (v > decoded.max) decoded.max = v;
            }
            decoded.rows += pass;
        }
        if (pass) break;
        for (int i = 0; i < 40; i++) if (ds4_session_eval(x, a.v[i], err, sizeof(err))) fail(err);
        ds4_session_rewind(x, mark);
        if (!ds4_session_checkpoint_valid(x) || ds4_session_pos(x) != mark) fail("rewind to the point after a reply");
    }
    free(straight);
    report("a point marked after a reply", &decoded);

    /* a point marked right after a disk checkpoint was loaded (the server takes
     * a long checkpoint over an early point): the loaded state, and the state
     * restored to it after a detour, equal a session that never left */
    drift loaded = {0};
    ds4_tokens head = {0};
    const int cut = a.len - 200;
    for (int i = 0; i < cut; i++) ds4_tokens_push(&head, a.v[i]);
    ds4_session_invalidate(y);
    if (ds4_session_sync(y, &head, err, sizeof(err))) fail(err);
    FILE *fp = tmpfile();
    if (!fp || ds4_session_save_payload(y, fp, err, sizeof(err))) fail(err);
    const long bytes = ftell(fp);
    rewind(fp);
    if (ds4_session_load_payload(x, fp, (uint64_t)bytes, err, sizeof(err))) fail(err);
    fclose(fp);
    if (ds4_session_pos(x) != cut) fail("load position");
    if (ds4_session_rewind_point_pos(x) != -1) fail("a load kept the point of the state it replaced");
    if (!ds4_session_mark_rewind_point(x) || ds4_session_rewind_point_pos(x) != cut) fail("mark after a load");
    compare(x, y, &loaded);
    for (int i = 0; i < 40; i++) if (ds4_session_eval(x, a.v[i], err, sizeof(err))) fail(err);
    ds4_session_rewind(x, cut);
    if (!ds4_session_checkpoint_valid(x) || ds4_session_pos(x) != cut) fail("rewind to the point after a load");
    for (int i = 0; i < 48; i++) {
        if (ds4_session_eval(x, a.v[cut + i], err, sizeof(err)) || ds4_session_eval(y, a.v[cut + i], err, sizeof(err))) fail(err);
        compare(x, y, &loaded);
    }
    report("a point marked after a load", &loaded);

    /* another, longer prompt overwrites the rows below the point */
    for (int i = a.len - 1; i >= 0; i--) ds4_tokens_push(&other, a.v[i]);
    for (int i = 0; i < 64; i++) ds4_tokens_push(&other, a.v[i]);
    if (ds4_session_sync(x, &other, err, sizeof(err))) fail(err);
    const int left = ds4_session_rewind_point_pos(x);
    printf("point after a foreign prompt: %d\n", left);

    if (pld && (!after_reject || rewinds == after_reject)) fail("a rewind case never came up: the test proved nothing");
    if (drafter && !greedy_start.rows) fail("no rewind to a greedy block's start came up: the test proved nothing");
    if (greedy_start.flip_gap > 1.0f) fail("a rewind to a greedy block's start changed the state");
    if (wrong_next || rewound.flip_gap > 1.0f || after.flip_gap > 1.0f) fail("a rewind into a block changed the state");
    if (start.flip_gap > 1.0f || resampled.flip_gap > 1.0f || reference.flip_gap > 1.0f) fail("a sampled block changed the state");
    if (point.max > 0.05f || point.flips) fail("the point did not restore the state");
    if (decoded.max > 0.05f) fail("a point marked after a reply did not restore the state");
    if (loaded.max > 0.05f || loaded.flips) fail("a loaded checkpoint or the point on it is not the state that was saved");
    if (saved.max > 0.05f) fail("a checkpoint holds logits that a verify left approximate");
    if (redrawn) fail("reading the logits lost the token drawn ahead");
    if (left != -1) fail("a foreign prompt kept the rewind point");
    printf("PASS: qwen4 rewind state (pld=%d)\n", pld);
    ds4_session_free(x);
    ds4_session_free(y);
    ds4_engine_close(e);
    return 0;
}
