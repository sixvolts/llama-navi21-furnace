#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// ssm_conv + silu on [window | x] without the concat: the d_conv - 1 window columns are read from the recurrent
// state, x in place, and the last n_dst columns of [window | x] are stored back. strides in elements
struct ggml_cuda_ssm_conv_state {
    const float *   state;    // element (channel, column, seq) is at channel*state_sc + column*state_sj + seq*state_ss
    int64_t         state_sc;
    int64_t         state_sj;
    int64_t         state_ss;
    const int32_t * cols;     // [d_conv - 1] window columns per seq, null: the first d_conv - 1 columns
    int64_t         cols_ss;
    const float *   x;        // [channels, n_t] per seq
    int64_t         x_st;
    int64_t         x_ss;
    float *         store;    // as state
    int64_t         store_sc;
    int64_t         store_sj;
    int64_t         store_ss;
    int64_t         n_dst;
};

void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst);

// epilogue of the fused SSM_CONV -> ADD(res, .) -> SCALE
struct ggml_cuda_ssm_conv_resid {
    const float * res        = nullptr;
    int64_t       res_stride = 0; // floats per token
    float         scale      = 1.0f;
    float         bias       = 0.0f;
    // optional input-dependent taps added first (inkling2 full-attention K/V): for each lag,
    // out += x[i + d_conv - 1 - lag] * taps[lag + d_conv*(head + n_heads*token)], head = channel / head_dim
    const float * taps       = nullptr;
    int           head_dim   = 0;
    int           n_heads    = 0;
    // optional ADD(res2, .) after the SCALE (the layer residual)
    const float * res2       = nullptr;
};

// SSM_CONV(CONCAT(a, b), w) -> ADD(res, .) -> SCALE [-> ADD(res2, .)] with d_conv 4 and at most 32 tokens, the
// CONCAT read from a (the d_conv - 1 history columns of each channel, contiguous) and b, its last d_conv - 1 columns
// stored to the state (the CPY of build_conv_state_store): the results of the conv_store and ssm_conv_resid kernels
struct ggml_cuda_ssm_conv_fold_args {
    const float * a    = nullptr; // channel c, sequence s: a + c*a_s1 + s*a_s2, 3 floats
    const float * b    = nullptr; // token t: b + t*b_s0 + c*b_s1 + s*b_s2
    const float * w    = nullptr; // channel c: w + c*w_s1, 4 floats
    const float * res  = nullptr; // [C, n_t, S] contiguous
    const float * res2 = nullptr; // optional, as res
    float       * dst  = nullptr; // as res
    float       * st   = nullptr; // channel c, column j: st + c*3 + j + s*st_s
    int64_t a_s1 = 0, a_s2 = 0, b_s0 = 0, b_s1 = 0, b_s2 = 0, w_s1 = 0, st_s = 0;
    int nch = 0, n_t = 0, n_s = 0;
    float scale = 1.0f, bias = 0.0f;
};

void ggml_cuda_op_ssm_conv_fold(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_fold_args & args);

void ggml_cuda_op_ssm_conv_resid(ggml_backend_cuda_context & ctx, ggml_tensor * conv, const ggml_tensor * res, ggml_tensor * scale,
        const float * taps = nullptr, int n_heads = 0, const ggml_tensor * res2 = nullptr, ggml_tensor * dst = nullptr);
