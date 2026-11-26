// Inkling 2 Mini kernels.  Appended last to the single Metal library, so the
// qwen4/qwen35 helpers are in scope.  This file starts with the pieces the
// reference forward already pins down; the rest of the graph lands on top.
//
// Every Inkling layer uses a causal short convolution with kernel 4:
//   out[t,c] = (x[t,c] + sum_lag w[c,lag] * x[t-(3-lag),c]
//               + [dynamic] sum_lag tap[t,h,lag] * x[t-lag,c])
//              / sqrt((dynamic ? 2 : 1)*4 + 1)
// For a fresh prefill the missing history is zero, which the t-lag guard
// supplies.  K/V use the dynamic taps on full-attention layers; the attention
// and FFN post-convolutions are static.

struct ds4_metal_args_inkling2_conv {
    int32_t T;
    int32_t C;
    int32_t n_conv;
    int32_t n_heads;
    int32_t use_dynamic;
    float   scale;
};

kernel void kernel_inkling2_conv(
        constant ds4_metal_args_inkling2_conv & args,
        device const float * x   [[buffer(1)]],
        device const float * w   [[buffer(2)]],
        device const float * dyn [[buffer(3)]],
        device       float * out [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int c = (int) gid.x;
    const int t = (int) gid.y;
    if (c >= args.C || t >= args.T) return;

    float acc = 0.0f;
    for (int lag = 0; lag < args.n_conv; ++lag) {
        const int src = t - (args.n_conv - 1 - lag);
        if (src < 0) continue;
        acc += w[c * args.n_conv + lag] * x[src * args.C + c];
    }
    if (args.use_dynamic && args.n_heads > 0) {
        const int h = c / (args.C / args.n_heads);
        for (int lag = 0; lag < args.n_conv; ++lag) {
            const int src = t - lag;
            if (src < 0) continue;
            acc += dyn[(t * args.n_heads + h) * args.n_conv + lag] *
                   x[src * args.C + c];
        }
    }
    out[t * args.C + c] = (x[t * args.C + c] + acc) * args.scale;
}
