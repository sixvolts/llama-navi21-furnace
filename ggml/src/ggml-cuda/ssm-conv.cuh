#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// epilogue of the fused SSM_CONV -> ADD(res, .) -> SCALE
struct ggml_cuda_ssm_conv_resid {
    const float * res        = nullptr;
    int64_t       res_stride = 0; // floats per token
    float         scale      = 1.0f;
    float         bias       = 0.0f;
};

void ggml_cuda_op_ssm_conv_resid(ggml_backend_cuda_context & ctx, ggml_tensor * conv, const ggml_tensor * res, ggml_tensor * scale);
