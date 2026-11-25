#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// MUL_MATs that share src1, launched as one MMVQ kernel (RDNA2, see ggml_cuda_mmvq_group_supported)
#define GGML_CUDA_MMVQ_GROUP_MAX 8
struct ggml_cuda_mmvq_group_args {
    const void * vx[GGML_CUDA_MMVQ_GROUP_MAX];
    float      * dst[GGML_CUDA_MMVQ_GROUP_MAX];
    uint32_t     nrows[GGML_CUDA_MMVQ_GROUP_MAX];
    uint32_t     block_end[GGML_CUDA_MMVQ_GROUP_MAX];
    int          n;
};

// whether dst (a MUL_MAT whose ggml_cuda_mul_mat dispatch takes MMVQ) can be a member of a group on device cc;
// without batch_checks only what does not depend on the batch size (for graph_optimize)
bool ggml_cuda_mmvq_group_supported(const ggml_tensor * dst, int cc, bool batch_checks);

// dst[0..n-1] = MUL_MAT(dst[k]->src[0], src1), all with the same src1, src0 type and src0 row shape
void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dst, int n);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
