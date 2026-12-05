#include "convstore.cuh"

static __global__ void conv_store_f32(
        const char * __restrict__ a, const char * __restrict__ b, float * __restrict__ cat, char * __restrict__ state,
        const int64_t k, const uint3 ne0, const uint3 ne1, const int n_a,
        const int64_t a_nb0, const int64_t a_nb1, const int64_t a_nb2,
        const int64_t b_nb0, const int64_t b_nb1, const int64_t b_nb2,
        const int col0, const int n_cols, const int nch, const uint3 s_ne0, const uint3 s_ne1,
        const int64_t s_nb0, const int64_t s_nb1, const int64_t s_nb2) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    const uint2 d0 = fast_div_modulo((uint32_t) i, ne0);
    const uint2 d1 = fast_div_modulo(d0.x, ne1);
    const int i0 = d0.y;
    const int i1 = d1.y;
    const int i2 = d1.x;

    const float v = i0 < n_a ? *(const float *) (a + i0*a_nb0 + i1*a_nb1 + i2*a_nb2)
                             : *(const float *) (b + (i0 - n_a)*b_nb0 + i1*b_nb1 + i2*b_nb2);
    cat[i] = v;

    const int j0 = i0 - col0;
    if (j0 >= 0 && j0 < n_cols) {
        // element order of the copied view, unravelled over the state view
        const uint32_t l  = (uint32_t) (j0 + (int64_t) n_cols*(i1 + (int64_t) nch*i2));
        const uint2    e0 = fast_div_modulo(l, s_ne0);
        const uint2    e1 = fast_div_modulo(e0.x, s_ne1);
        *(float *) (state + e0.y*s_nb0 + e1.y*s_nb1 + e1.x*s_nb2) = v;
    }
}

// the same copy for long inputs, in 32x32 (column, channel) tiles: read along the channels (b is a transpose,
// contiguous in the channels), write along the columns
template <bool WRITE_STATE>
static __global__ void conv_store_tiled_f32(
        const char * __restrict__ a, const char * __restrict__ b, float * __restrict__ cat, char * __restrict__ state,
        const int ne0, const int nch, const int n_a,
        const int64_t a_nb0, const int64_t a_nb1, const int64_t a_nb2,
        const int64_t b_nb0, const int64_t b_nb1, const int64_t b_nb2,
        const int col0, const int n_cols, const uint3 s_ne0, const uint3 s_ne1,
        const int64_t s_nb0, const int64_t s_nb1, const int64_t s_nb2) {
    __shared__ float tile[32][33];
    const int i0b = blockIdx.x*32;
    const int c0b = blockIdx.y*32;
    const int i2  = blockIdx.z;
    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
#pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int i0 = i0b + ty + k;
        const int c  = c0b + tx;
        if (i0 < ne0 && c < nch) {
            tile[ty + k][tx] = i0 < n_a ? *(const float *) (a + i0*a_nb0 + c*a_nb1 + i2*a_nb2)
                                        : *(const float *) (b + (i0 - n_a)*b_nb0 + c*b_nb1 + i2*b_nb2);
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int i0 = i0b + tx;
        const int c  = c0b + ty + k;
        if (i0 < ne0 && c < nch) {
            const float v = tile[tx][ty + k];
            cat[((int64_t) i2*nch + c)*ne0 + i0] = v;
            if constexpr (WRITE_STATE) {
                const int j0 = i0 - col0;
                if (j0 >= 0 && j0 < n_cols) {
                    const uint32_t l  = (uint32_t) (j0 + (int64_t) n_cols*(c + (int64_t) nch*i2));
                    const uint2    e0 = fast_div_modulo(l, s_ne0);
                    const uint2    e1 = fast_div_modulo(e0.x, s_ne1);
                    *(float *) (state + e0.y*s_nb0 + e1.y*s_nb1 + e1.x*s_nb2) = v;
                }
            }
        }
    }
}

// second pass for long in-place conv_store (ne0 >= 32, a->data == state->data): copy tail columns
// [col0, col0 + n_cols) of cat into the contiguous [n_cols, nch, n_s] state slice after the tiled
// pass has finished reading a
static __global__ void conv_store_tail_f32(
        const float * __restrict__ cat, char * __restrict__ state,
        const int ne0, const int nch, const int n_s,
        const int col0, const int n_cols, const int64_t s_nb1) {
    const int64_t idx = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (idx >= (int64_t) nch*n_s) {
        return;
    }
    const int c  = (int) (idx % nch);
    const int i2 = (int) (idx / nch);
    const float * src = cat + idx*ne0 + col0;
    float *       dst = (float *) (state + (int64_t) i2*s_nb1) + (int64_t) c*n_cols;
    for (int j = 0; j < n_cols; ++j) {
        dst[j] = src[j];
    }
}

// exact in-place conv_store (a and state are the same [n_a, nch, n_s] slice, n_a == n_cols <= 8):
// one thread per (channel, seq) reads a into registers before overwriting state
static __global__ void conv_store_inplace_f32(
        const char * a, const char * __restrict__ b, float * __restrict__ cat, char * state,
        const int ne0, const int nch, const int n_s, const int n_a,
        const int64_t a_nb1, const int64_t a_nb2,
        const int64_t b_nb0, const int64_t b_nb1, const int64_t b_nb2,
        const int col0, const int n_cols, const int64_t s_nb1) {
    const int64_t idx = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (idx >= (int64_t) nch*n_s) {
        return;
    }
    const int c  = (int) (idx % nch);
    const int i2 = (int) (idx / nch);
    const float * ac = (const float *) (a + (int64_t) c*a_nb1 + (int64_t) i2*a_nb2);
    float h[8];
    for (int j = 0; j < n_a; ++j) {
        h[j] = ac[j];
    }
    float * cat_row = cat + idx*ne0;
    float * st_row  = (float *) (state + (int64_t) i2*s_nb1) + (int64_t) c*n_cols;
    for (int i0 = 0; i0 < ne0; ++i0) {
        const float v = i0 < n_a ? h[i0] : *(const float *) (b + (int64_t) (i0 - n_a)*b_nb0 + (int64_t) c*b_nb1 + (int64_t) i2*b_nb2);
        cat_row[i0] = v;
        const int j0 = i0 - col0;
        if (j0 >= 0 && j0 < n_cols) {
            st_row[j0] = v;
        }
    }
}

void ggml_cuda_op_conv_store(ggml_backend_cuda_context & ctx, const ggml_cuda_conv_store_args & p) {
    const ggml_tensor * cat = p.cat;
    const ggml_tensor * st  = p.state;
    GGML_ASSERT(ggml_nelements(st) <= INT32_MAX);
    if (p.a->data == st->data) {
        GGML_ASSERT(p.a->ne[0] == p.n_cols && p.n_cols <= 8);
        if (cat->ne[0] >= 32) {
            const int64_t gy = (cat->ne[1] + 31)/32;
            const int64_t gz = cat->ne[2];
            GGML_ASSERT(gy <= 65535 && gz <= 65535);
            const dim3 grid((cat->ne[0] + 31)/32, gy, gz);
            conv_store_tiled_f32<false><<<grid, dim3(32, 8, 1), 0, ctx.stream()>>>(
                (const char *) p.a->data, (const char *) p.b->data, (float *) cat->data, nullptr,
                (int) cat->ne[0], (int) cat->ne[1], (int) p.a->ne[0],
                p.a->nb[0], p.a->nb[1], p.a->nb[2], p.b->nb[0], p.b->nb[1], p.b->nb[2],
                (int) p.col0, (int) p.n_cols, uint3{0, 0, 0}, uint3{0, 0, 0}, 0, 0, 0);
            const int64_t n = cat->ne[1]*cat->ne[2];
            const int block = 256;
            conv_store_tail_f32<<<(n + block - 1)/block, block, 0, ctx.stream()>>>(
                (const float *) cat->data, (char *) st->data,
                (int) cat->ne[0], (int) cat->ne[1], (int) cat->ne[2],
                (int) p.col0, (int) p.n_cols, st->nb[1]);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        const int64_t n = cat->ne[1]*cat->ne[2];
        const int block = 256;
        conv_store_inplace_f32<<<(n + block - 1)/block, block, 0, ctx.stream()>>>(
            (const char *) p.a->data, (const char *) p.b->data, (float *) cat->data, (char *) st->data,
            (int) cat->ne[0], (int) cat->ne[1], (int) cat->ne[2], (int) p.a->ne[0],
            p.a->nb[1], p.a->nb[2], p.b->nb[0], p.b->nb[1], p.b->nb[2],
            (int) p.col0, (int) p.n_cols, st->nb[1]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (cat->ne[0] >= 32) {
        const int64_t gy = (cat->ne[1] + 31)/32;
        const int64_t gz = cat->ne[2];
        GGML_ASSERT(gy <= 65535 && gz <= 65535);
        const dim3 grid((cat->ne[0] + 31)/32, gy, gz);
        conv_store_tiled_f32<true><<<grid, dim3(32, 8, 1), 0, ctx.stream()>>>(
            (const char *) p.a->data, (const char *) p.b->data, (float *) cat->data, (char *) st->data,
            (int) cat->ne[0], (int) cat->ne[1], (int) p.a->ne[0],
            p.a->nb[0], p.a->nb[1], p.a->nb[2], p.b->nb[0], p.b->nb[1], p.b->nb[2],
            (int) p.col0, (int) p.n_cols, init_fastdiv_values(st->ne[0]), init_fastdiv_values(st->ne[1]),
            st->nb[0], st->nb[1], st->nb[2]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int64_t k = ggml_nelements(cat);
    GGML_ASSERT(k <= INT32_MAX);
    const int block = 256;
    conv_store_f32<<<(k + block - 1)/block, block, 0, ctx.stream()>>>(
        (const char *) p.a->data, (const char *) p.b->data, (float *) cat->data, (char *) st->data, k,
        init_fastdiv_values(cat->ne[0]), init_fastdiv_values(cat->ne[1]), (int) p.a->ne[0],
        p.a->nb[0], p.a->nb[1], p.a->nb[2], p.b->nb[0], p.b->nb[1], p.b->nb[2],
        (int) p.col0, (int) p.n_cols, (int) cat->ne[1], init_fastdiv_values(st->ne[0]), init_fastdiv_values(st->ne[1]),
        st->nb[0], st->nb[1], st->nb[2]);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void rs_gather_f32(const ggml_cuda_rs_gather_args a) {
    const int64_t col = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (col >= a.state_size) {
        return;
    }
    for (int64_t r = 0; r < a.n_out; ++r) {
        const int64_t src = a.ids[r];
        a.dst[r*a.state_size + col] = src == a.fill_row ? a.fill_val : a.states[src*a.state_size + col];
    }
    a.states[a.fill_row*a.state_size + col] = a.fill_val;
}

void ggml_cuda_op_rs_gather(ggml_backend_cuda_context & ctx, const ggml_cuda_rs_gather_args & a) {
    const int block = 256;
    rs_gather_f32<<<(a.state_size + block - 1)/block, block, 0, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}
