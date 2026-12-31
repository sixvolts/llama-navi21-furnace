#pragma once

#include "common.cuh"

// q8_1 epilogue: a kernel whose output feeds an MMVQ matmul writes it pre-quantized to q8_1, registered in the
// q8_1 cache under the matmul's src1, so the matmul skips its quantize_q8_1 launch. The bytes are those of
// quantize_q8_1: rows padded to MATRIX_ROW_PADDING with zeroed padding blocks.

// quantize one value of a row exactly as quantize_q8_1 does. i_cont is the element's index in the padded
// [rows][GGML_PAD(ncols, MATRIX_ROW_PADDING)] layout; ncols is a multiple of QK8_1 and the 32 lanes of the warp
// hold the 32 consecutive values of one q8_1 block, in lane order, as in quantize_q8_1.
static __device__ __forceinline__ void ggml_cuda_q8_1_write(block_q8_1 * yq, const int64_t i_cont, const float v) {
    float amax = fabsf(v);
    amax = warp_reduce_max<QK8_1>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);

    const int sum = warp_reduce_sum<QK8_1>((int) q);

    const int64_t ib  = i_cont / QK8_1;
    const int     iqs = i_cont % QK8_1;

    yq[ib].qs[iqs] = q;
    if (iqs == 0) {
        yq[ib].ds = make_half2(d, d * sum);
    }
}

// the q8_1 blocks of a row's padding [ncols, GGML_PAD(ncols, MATRIX_ROW_PADDING)): quantize_q8_1 quantizes zeros
// there (d = 0, all q = 0, sum = 0), i.e. all-zero bytes. Thread t of nthreads writes blocks t, t + nthreads, ...
static __device__ __forceinline__ void ggml_cuda_q8_1_zero_tail(block_q8_1 * yq, const int64_t yq_row0, const int ncols,
        const int t, const int nthreads) {
    static_assert(sizeof(block_q8_1) % sizeof(int) == 0, "block_q8_1 size");
    const int n_tail = (GGML_PAD(ncols, MATRIX_ROW_PADDING) - ncols) / QK8_1;
    for (int b = t; b < n_tail; b += nthreads) {
        int * p = (int *) (yq + (yq_row0 + ncols) / QK8_1 + b);
#pragma unroll
        for (int j = 0; j < (int) (sizeof(block_q8_1) / sizeof(int)); ++j) {
            p[j] = 0;
        }
    }
}

// the buffer for the q8_1 of out, read by mm (src1 is out or a contiguous reshape of it), or nullptr; ncols must be
// a multiple of align (a multiple of QK8_1, the producer's lane grouping)
static inline block_q8_1 * ggml_cuda_q8_1_prefill_buffer(ggml_backend_cuda_context & ctx, const ggml_tensor * out,
        const ggml_tensor * mm, const int64_t align, std::unique_ptr<ggml_cuda_pool_alloc<char>> & owned) {
    GGML_ASSERT(align % QK8_1 == 0);
    if (mm == nullptr) {
        return nullptr;
    }
    const ggml_tensor * src1 = mm->src[1];
    const int64_t ne10_padded = GGML_PAD(out->ne[0], MATRIX_ROW_PADDING);
    if (!ggml_is_contiguous(out) || out->type != GGML_TYPE_F32 || out->ne[0] % align != 0 ||
            src1->data != out->data || src1->ne[0] != out->ne[0] || !ggml_is_contiguous(src1) ||
            ggml_nelements(src1) != ggml_nelements(out)) {
        return nullptr;
    }
    const size_t nbytes = (size_t) ggml_nrows(out)*ne10_padded*sizeof(block_q8_1)/QK8_1;
    owned = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), nbytes);
    return (block_q8_1 *) owned->get();
}

// after the producer ran: hand the buffer to the q8_1 cache under the key mm will look up
static inline void ggml_cuda_q8_1_prefill_register(ggml_backend_cuda_context & ctx, const ggml_tensor * mm,
        std::unique_ptr<ggml_cuda_pool_alloc<char>> & owned) {
    if (!owned) {
        return;
    }
    const ggml_tensor * src1 = mm->src[1];
    const char * lo = (const char *) src1->data;
    ctx.q8_1_cache.insert(ggml_cuda_q8_1_cache_key(src1, src1->data, GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING), ctx.curr_stream_no),
        lo, lo + ggml_cuda_tensor_span(src1), std::move(owned));
}
