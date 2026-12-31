/* Model-backed oracle for the rewind point of a Qwen4 session that holds images.
 *
 * Run with the production ds4 slot stopped (one model process on 64 GB):
 *   DS4_TEST_MODEL=/path/to/Qwen4-35B.gguf DS4_TEST_MMPROJ=/path/to/mmproj.gguf \
 *     make test-qwen4-vision-rewind
 *
 * X goes the way ds4-server does when a client adds a one-turn note: prefill up
 * to the note, mark, read the note, decode a reply, come back to the point and
 * read the next turn, which has the reply and may bring an image.  Y reads the
 * same prompts in the same pieces and never sees a note.  The point must hold
 * everything the images left behind (their positions among it), so X and Y
 * have the same logits, bit for bit. */
#include "ds4.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CTX 16384

static float *lx, *ly;
static int vocab, failures;
static char err[256];

static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s\n", what);
    exit(1);
}

static void check(const char *what, const float *a, const float *b, int rows) {
    float max = 0;
    for (size_t k = 0; k < (size_t)rows * (size_t)vocab; k++) {
        const float v = fabsf(a[k] - b[k]);
        if (!(v <= max)) max = v;
    }
    const bool same = max == 0.0f;
    failures += !same;
    printf("%-52s rows %2d  max |dlogit| %8.4f  %s\n", what, rows, max, same ? "ok" : "DIFFERENT");
}

static void same_logits(const char *what, ds4_session *x, ds4_session *y) {
    if (ds4_session_copy_logits(x, lx, vocab) != vocab || ds4_session_copy_logits(y, ly, vocab) != vocab) fail("copy logits");
    check(what, lx, ly, 1);
}

/* Deterministic stand-in for an encoded image: grid gh x gw rows of n_embd. */
static void push_image(ds4_engine *e, ds4_tokens *out, ds4_vision_span *span, uint32_t gh, uint32_t gw, uint8_t seed) {
    ds4_vision_embedding v = {.token_count = gh * gw, .grid_height = gh, .grid_width = gw};
    const size_t n = (size_t)v.token_count * (size_t)ds4_engine_embd_dim(e);
    v.data = malloc(n * sizeof(float));
    if (!v.data) fail("alloc image rows");
    for (size_t i = 0; i < n; i++) v.data[i] = 0.02f * sinf(0.37f * (float)i + (float)seed);
    memset(v.fingerprint, seed, sizeof(v.fingerprint));
    if (!ds4_prompt_append_vision(e, out, span, &v, err, sizeof(err))) fail(err);
}

static void push_text(ds4_engine *e, ds4_tokens *out, const char *text) {
    ds4_tokens t = {0};
    ds4_tokenize_rendered_chat(e, text, &t);
    for (int i = 0; i < t.len; i++) ds4_tokens_push(out, t.v[i]);
    ds4_tokens_free(&t);
}

static void sync_to(ds4_session *s, const ds4_tokens *p, const ds4_vision_span *spans, size_t images) {
    if (ds4_session_sync_multimodal(s, p, spans, images, err, sizeof(err))) fail(err);
}

/* The server's order: the prompt up to the cut, the mark, then the note. */
static void mark_at(ds4_session *s, const char *what) {
    if (!ds4_session_mark_rewind_point(s) || ds4_session_rewind_point_pos(s) != ds4_session_pos(s)) fail(what);
}

static void back_to(ds4_session *s, int pos, const char *what) {
    ds4_session_rewind(s, pos);
    if (!ds4_session_checkpoint_valid(s) || ds4_session_pos(s) != pos || ds4_session_rewind_point_pos(s) != pos) fail(what);
}

/* A reply decoded in blocks; its tokens go to out. */
static void reply(ds4_session *s, ds4_tokens *out, int n) {
    for (int got = 0; got < n;) {
        int acc[32];
        const int k = ds4_session_eval_speculative_argmax(s, ds4_session_argmax(s), 32, -1, acc, 32, err, sizeof(err));
        if (k <= 0) fail(err);
        for (int i = 0; i < k; i++) ds4_tokens_push(out, acc[i]);
        got += k;
    }
}

#define NOTE "<|im_start|>user\n[note] The last change has not been verified yet.<|im_end|>\n"
#define GEN "<|im_start|>assistant\n<think></think>"

int main(void) {
    const char *model = getenv("DS4_TEST_MODEL"), *mmproj = getenv("DS4_TEST_MMPROJ");
    if (!model || !model[0] || !mmproj || !mmproj[0]) fail("set DS4_TEST_MODEL and DS4_TEST_MMPROJ");
    setenv("DS4_QWEN4_VISION_REWIND", "1", 1);
    ds4_engine_options opt = {.model_path = model, .vision_path = mmproj, .backend = DS4_BACKEND_METAL, .n_threads = 1,
                              .context_size = CTX, .glm_mtp = true, .mtp_draft_tokens = 1,
                              .mtp_path = getenv("DS4_TEST_DRAFTER")};
    ds4_engine *e = NULL;
    if (ds4_engine_open(&e, &opt) != 0) fail("engine open");
    vocab = ds4_engine_vocab_size(e);
    lx = malloc((size_t)vocab * sizeof(float));
    ly = malloc((size_t)vocab * sizeof(float));

    static char text[65536];
    size_t n = (size_t)snprintf(text, sizeof(text), "<|im_start|>system\nYou are a coding agent.\n");
    for (int i = 0; i < 40; i++)
        n += (size_t)snprintf(text + n, sizeof(text) - n, "def step_%d(state, value):\n    state['k%d'] = value * %d\n    return state\n\n", i, i * 7 % 31, i * 13 % 17);
    snprintf(text + n, sizeof(text) - n, "<|im_end|>\n<|im_start|>user\nThis is the screen: ");

    /* P holds the conversation without notes; spans are its images */
    ds4_tokens p = {0}, said = {0}, noted = {0};
    ds4_vision_span spans[3], other[3];
    push_text(e, &p, text);
    push_image(e, &p, &spans[0], 14, 24, 11);
    push_text(e, &p, " Read the file, then go on.<|im_end|>\n");

    ds4_session *x = NULL, *y = NULL;
    if (ds4_session_create(&x, e, CTX) || ds4_session_create(&y, e, CTX)) fail("session create");

    for (int turn = 0; turn < 3; turn++) {
        const size_t images = turn ? 2 : 1;
        sync_to(x, &p, spans, images);
        sync_to(y, &p, spans, images);
        same_logits(turn ? "the next turn, read from the point" : "the first prefill", x, y);
        mark_at(x, "mark before the note");
        const int cut = p.len;
        ds4_tokens_copy(&noted, &p);
        push_text(e, &noted, NOTE GEN);
        sync_to(x, &noted, spans, images);
        said.len = 0;
        reply(x, &said, 40);
        back_to(x, cut, "back to the point before the note");
        same_logits("back at the point", x, y);
        push_text(e, &p, GEN);
        for (int i = 0; i < said.len; i++) ds4_tokens_push(&p, said.v[i]);
        push_text(e, &p, "<|im_end|>\n<|im_start|>user\n<tool_response>\nkey = 7\n");
        if (turn == 0) push_image(e, &p, &spans[1], 9, 16, 23);     /* a tool returns an image */
        push_text(e, &p, "\n</tool_response><|im_end|>\n");
    }

    /* A point on the live state, where a reply ended, and an image after it:
     * the turn reads the same before and after a detour with another image. */
    reply(x, &said, 40);
    const int live = ds4_session_pos(x);
    mark_at(x, "mark on the live state");
    float *first = malloc((size_t)vocab * sizeof(float));
    if (!first) fail("alloc");
    for (int pass = 0; pass < 2; pass++) {
        ds4_tokens q = {0};
        memcpy(other, spans, sizeof(other));
        ds4_tokens_copy(&q, ds4_session_tokens(x));
        push_text(e, &q, "<|im_end|>\n<|im_start|>user\nAnd this one? ");
        push_image(e, &q, &other[2], 12, 12, 31);
        push_text(e, &q, "<|im_end|>\n" GEN);
        sync_to(x, &q, other, 3);
        if (ds4_session_copy_logits(x, pass ? lx : first, vocab) != vocab) fail("copy logits");
        if (pass) break;
        back_to(x, live, "back to the live point");
        q.len = live;
        push_text(e, &q, "<|im_end|>\n<|im_start|>user\nLook: ");
        push_image(e, &q, &other[2], 20, 10, 47);
        push_text(e, &q, "<|im_end|>\n" NOTE GEN);
        sync_to(x, &q, other, 3);
        reply(x, &said, 24);
        back_to(x, live, "back to the live point after another image");
    }
    check("an image after a point on the live state", first, lx, 1);

    printf("%s: %d of the comparisons differ, %d tokens\n", failures ? "FAIL" : "PASS", failures, p.len);
    ds4_session_free(x);
    ds4_session_free(y);
    ds4_engine_close(e);
    return failures != 0;
}
