#pragma once

#include "common.cuh"

#define GGML_CUDA_MIX_PREP_MAX_STATES 8

struct ggml_cuda_mix_prep_srcs {
    const float * ptr[GGML_CUDA_MIX_PREP_MAX_STATES];
    int64_t       stride[GGML_CUDA_MIX_PREP_MAX_STATES]; // floats per token
    float       * raw[GGML_CUDA_MIX_PREP_MAX_STATES];    // optional contiguous copy of the input (a fused CONT)
    bool          copy[GGML_CUDA_MIX_PREP_MAX_STATES];   // already normalized: copied, not normalized
};

// n_states rows of n_cols per token, each normalized like RMS_NORM, written to [n_cols, n_states, n_tok]
// (the CONCAT layout) and optionally transposed to [n_states, n_cols, n_tok]
struct ggml_cuda_mix_prep_args {
    ggml_cuda_mix_prep_srcs srcs = {};  // state j, in order
    float * norm  = nullptr;
    float * trans = nullptr;            // optional
    int64_t ncols   = 0;
    int64_t nstates = 0;
    int64_t ntok    = 0;
    float eps = 0.0f;
    bool  vec = false;                  // the RMS_NORM would take the vectorized path
};

void ggml_cuda_op_mix_prep(ggml_backend_cuda_context & ctx, const ggml_cuda_mix_prep_args & args);

// n mix preps of the same ncols, nstates, ntok and vector path in one launch (the loop controller gates)
#define GGML_CUDA_MIX_PREP_GROUP_MAX 3
struct ggml_cuda_mix_prep_group {
    ggml_cuda_mix_prep_srcs srcs[GGML_CUDA_MIX_PREP_GROUP_MAX];
    float * norm[GGML_CUDA_MIX_PREP_GROUP_MAX];
    float * trans[GGML_CUDA_MIX_PREP_GROUP_MAX];
    float   eps[GGML_CUDA_MIX_PREP_GROUP_MAX];
};
void ggml_cuda_op_mix_prep_group(ggml_backend_cuda_context & ctx, const ggml_cuda_mix_prep_args * args, int n);

// whether a's outputs overlap what b reads or writes (a and b in one grouped launch)
static inline bool ggml_cuda_mix_prep_clash(const ggml_cuda_mix_prep_args & a, const ggml_cuda_mix_prep_args & b) {
    auto hit = [](const void * x, const int64_t nx, const void * y, const int64_t ny) {
        const char * x0 = (const char *) x; const char * x1 = x0 + nx*sizeof(float);
        const char * y0 = (const char *) y; const char * y1 = y0 + ny*sizeof(float);
        return x && y && x0 < y1 && y0 < x1;
    };
    const int64_t na = a.ntok*a.nstates*a.ncols;
    const int64_t nb = b.ntok*b.nstates*b.ncols;
    if (hit(a.norm, na, b.norm, nb) || hit(a.norm, na, b.trans, nb) || hit(a.trans, na, b.norm, nb) || hit(a.trans, na, b.trans, nb)) {
        return true;
    }
    for (int r = 0; r < a.nstates; ++r) {
        for (int q = 0; q < b.nstates; ++q) {
            if (hit(a.srcs.raw[r], a.ntok*a.ncols, b.srcs.raw[q], b.ntok*b.ncols) ||
                hit(a.srcs.raw[r], a.ntok*a.ncols, b.norm, nb) ||
                hit(a.srcs.raw[r], a.ntok*a.ncols, b.trans, nb)) {
                return true;
            }
        }
    }
    for (int s = 0; s < b.nstates; ++s) {
        const int64_t nin = (b.ntok - 1)*b.srcs.stride[s] + b.ncols;
        if (hit(a.norm, a.ntok*a.nstates*a.ncols, b.srcs.ptr[s], nin) || hit(a.trans, a.ntok*a.nstates*a.ncols, b.srcs.ptr[s], nin)) {
            return true;
        }
        for (int r = 0; r < a.nstates; ++r) {
            if (hit(a.srcs.raw[r], a.ntok*a.ncols, b.srcs.ptr[s], nin)) {
                return true;
            }
        }
    }
    return false;
}

// the whole inkling2 mix(): the mix prep norms, then scores = MUL_MAT(norm, queries), SOFT_MAX, and
// out = MUL_MAT(CONT(TRANSPOSE(norm)), probs), each reduced like the kernel upstream would launch
struct ggml_cuda_mix_attn_args {
    ggml_cuda_mix_prep_srcs srcs = {};
    const float * query = nullptr;  // [ncols, nq] per token
    int64_t query_stride = 0;       // floats per token, 0 when repeated
    float * out = nullptr;          // [ncols, nq, ntok]
    int64_t ncols   = 0;
    int64_t nstates = 0;
    int64_t nq      = 0;
    int64_t ntok    = 0;
    float eps   = 0.0f;
    float scale = 1.0f;             // the SOFT_MAX scale
    int   score_block = 0;          // mul_mat_vec_f block size of the scores
    // the order of the output GEMM's sums: 0 mul_mat_vec_f with one warp (even nstates); odd nstates through hipBLAS:
    // 1 one token (cublasSgemm), sequential fma; 2 2..8 tokens (the strided batched GEMM, rocBLAS gemvt_warp_reduce),
    // a product per lane and the shuffle-down tree
    int   out_order = 0;
};

#define GGML_CUDA_MIX_ATTN_MAX_Q 8
// the staged states, beside ~8.5 KB of static buffers: AMD has 64 KB of LDS per block, CUDA 48 KB without opt-in
#ifdef GGML_USE_HIP
#define GGML_CUDA_MIX_ATTN_MAX_SMEM (48*1024)
#else
#define GGML_CUDA_MIX_ATTN_MAX_SMEM (36*1024)
#endif

void ggml_cuda_op_mix_attn(ggml_backend_cuda_context & ctx, const ggml_cuda_mix_attn_args & args);
