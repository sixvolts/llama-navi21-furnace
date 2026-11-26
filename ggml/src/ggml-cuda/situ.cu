#include "situ.cuh"
#include "q8-1-epilogue.cuh"

// situ(g, u) = b*tanh(g/b)*sigmoid(g) * lb*tanh(u/lb), with the expressions of scale_f32, op_tanh,
// op_sigmoid and op_mul and no contraction, so the result matches the 9 separate ops (the SCALE ops have
// bias 0, where scale*x + bias rounds the same with or without contraction). With yq the result is also
// written as q8_1 for the matmul that reads it (see q8-1-epilogue.cuh): rows of ne0 % QK8_1 == 0 values.
template <bool has_q8_1>
static __global__ void situ_f32(
        const char * __restrict__ g, const char * __restrict__ u, float * __restrict__ dst, block_q8_1 * __restrict__ yq,
        const int n_tail_blocks, const int64_t k,
        const uint3 ne0, const uint3 ne1, const uint3 ne2,
        const int64_t g_nb1, const int64_t g_nb2, const int64_t g_nb3,
        const int64_t u_nb1, const int64_t u_nb2, const int64_t u_nb3,
        const float g_in, const float g_in_b, const float g_out, const float g_out_b,
        const float u_in, const float u_in_b, const float u_out, const float u_out_b) {
#pragma clang fp contract(off)
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    [[maybe_unused]] const int     ncols   = ne0.z;
    [[maybe_unused]] const int64_t ncols_p = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    if constexpr (has_q8_1) {
        // thread i zeroes padding block i: n_tail_blocks = rows * padding blocks per row
        const int n_tail = (int) ((ncols_p - ncols) / QK8_1);
        if (i < n_tail_blocks) {
            const int64_t r = i / n_tail;
            ggml_cuda_q8_1_zero_tail(yq, r*ncols_p, ncols, (int) (i % n_tail), n_tail);
        }
    }
    if (i >= k) {
        return;
    }

    const uint2 d0 = fast_div_modulo((uint32_t) i, ne0);
    const uint2 d1 = fast_div_modulo(d0.x, ne1);
    const uint2 d2 = fast_div_modulo(d1.x, ne2);

    const float x = *(const float *) (g + d0.y*sizeof(float) + d1.y*g_nb1 + d2.y*g_nb2 + d2.x*g_nb3);
    const float y = *(const float *) (u + d0.y*sizeof(float) + d1.y*u_nb1 + d2.y*u_nb2 + d2.x*u_nb3);

    const float a   = g_out * tanhf(g_in * x + g_in_b) + g_out_b;
    const float sig = 1.0f / (1.0f + expf(-x));
    const float b   = u_out * tanhf(u_in * y + u_in_b) + u_out_b;

    const float v = (a * sig) * b;
    dst[i] = v;
    if constexpr (has_q8_1) {
        // k is a multiple of the warp (ncols is), so whole warps of one row are here
        ggml_cuda_q8_1_write(yq, (int64_t) d0.x*ncols_p + d0.y, v);
    }
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_cuda_situ_args & a, block_q8_1 * yq) {
    const ggml_tensor * g = a.gate;
    const ggml_tensor * u = a.up;

    const int64_t k = ggml_nelements(a.dst);
    GGML_ASSERT(k <= UINT32_MAX);

    const int block = 256;
    const int n_tail_blocks = yq ? (int) (ggml_nrows(a.dst)*((GGML_PAD(g->ne[0], MATRIX_ROW_PADDING) - g->ne[0]) / QK8_1)) : 0;
    const int64_t nblocks = (std::max(k, (int64_t) n_tail_blocks) + block - 1) / block;
    GGML_ASSERT(!yq || (g->ne[0] % QK8_1 == 0 && ggml_cuda_info().devices[ctx.device].warp_size == QK8_1));

#define SITU_LAUNCH(Q) situ_f32<Q><<<nblocks, block, 0, ctx.stream()>>>( \
        (const char *) g->data, (const char *) u->data, (float *) a.dst->data, yq, n_tail_blocks, k, \
        init_fastdiv_values(g->ne[0]), init_fastdiv_values(g->ne[1]), init_fastdiv_values(g->ne[2]), \
        g->nb[1], g->nb[2], g->nb[3], u->nb[1], u->nb[2], u->nb[3], \
        a.s[0], a.s[1], a.s[2], a.s[3], a.s[4], a.s[5], a.s[6], a.s[7])
    if (yq) {
        SITU_LAUNCH(true);
    } else {
        SITU_LAUNCH(false);
    }
#undef SITU_LAUNCH
    CUDA_CHECK(cudaGetLastError());
}
