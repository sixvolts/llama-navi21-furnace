#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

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

void ggml_cuda_op_ssm_conv_resid(ggml_backend_cuda_context & ctx, ggml_tensor * conv, const ggml_tensor * res, ggml_tensor * scale,
        const float * taps = nullptr, int n_heads = 0, const ggml_tensor * res2 = nullptr, ggml_tensor * dst = nullptr);
