#include "common.cuh"

#define MMVF_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVF kernels.

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

bool ggml_cuda_should_use_mmvf(const ggml_tensor * src0, int cc, int warp_size, int64_t ne11);

// the block size launch_mul_mat_vec_f_cuda picks for rows of ncols (fused kernels that mirror it use this)
int ggml_cuda_mmvf_block_size(int64_t ncols, int cc, int warp_size);

// MUL_MATs dst[0..n-1] of F32 src0 of one shape, each with its own F32 src1 of one shape, in one launch: the
// result of ggml_cuda_mul_mat_vec_f without fusion for each (the loop controller downs)
#define GGML_CUDA_MMVF_GROUP_MAX 3
bool ggml_cuda_mul_mat_vec_f_group_supported(const ggml_tensor * dst);
void ggml_cuda_mul_mat_vec_f_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dst, int n);
