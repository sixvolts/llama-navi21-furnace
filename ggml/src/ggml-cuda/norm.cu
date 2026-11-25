#include "norm.cuh"
#include "binbcast.cuh"
#include <memory>
#include "convert.cuh"
#include <cstdint>

template <int block_size, bool do_multiply = false, bool do_add = false>
static __global__ void norm_f32(const float * x,
                                float *       dst,
                                const int     ncols,
                                const int     nchannels,
                                const int     nsamples,
                                const int64_t stride_row,
                                const int64_t stride_channel,
                                const int64_t stride_sample,
                                const float   eps,
                                const float * mul,
                                const float * add) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            // sum up partial sums
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += block_size) {
                float v = (xc[col] - mean) * inv_std;
                if constexpr (do_multiply) {
                    v *= mul[col];
                }
                if constexpr (do_add) {
                    v += add[col];
                }
                dstc[col] = v;
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum2 across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

// q8_1 epilogue of the fused norms: quantize one value of a row exactly as quantize_q8_1 does.
// i_cont is the element's index in the contiguous [rows][ncols] output; ncols is a multiple of
// QK8_1 and the block size a multiple of the warp, so the 32 lanes of a warp hold the 32
// consecutive values of one q8_1 block, in lane order, as in quantize_q8_1.
static __device__ __forceinline__ void ggml_cuda_norm_write_q8_1(block_q8_1 * yq, const int64_t i_cont, const float v) {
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

// The same for the vectorized norm path, where each lane holds 4 consecutive values of the row:
// a q8_1 block is then 8 consecutive lanes (lane groups are aligned since the block size is a
// multiple of the warp and i_cont0 = 4*i with i = tid + k*block_size). The max and the integer
// sum do not depend on the reduction order, so the block is identical to quantize_q8_1's.
static __device__ __forceinline__ void ggml_cuda_norm_write_q8_1_x4(block_q8_1 * yq, const int64_t i_cont0, const float4 v) {
    constexpr int lanes = QK8_1/4;

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = warp_reduce_max<lanes>(amax);

    const float  d  = amax / 127.0f;
    const int8_t q0 = amax == 0.0f ? 0 : roundf(v.x / d);
    const int8_t q1 = amax == 0.0f ? 0 : roundf(v.y / d);
    const int8_t q2 = amax == 0.0f ? 0 : roundf(v.z / d);
    const int8_t q3 = amax == 0.0f ? 0 : roundf(v.w / d);

    const int sum = warp_reduce_sum<lanes>((int) q0 + (int) q1 + (int) q2 + (int) q3);

    const int64_t ib  = i_cont0 / QK8_1;
    const int     iqs = i_cont0 % QK8_1;

    char4 q;
    q.x = q0; q.y = q1; q.z = q2; q.w = q3;
    *((char4 *) (yq[ib].qs + iqs)) = q;
    if (iqs == 0) {
        yq[ib].ds = make_half2(d, d * sum);
    }
}

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

template <typename T>
static __device__ __forceinline__ void rms_norm_store4(T * dst, const int i, const float4 r) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const __align__(8) nv_bfloat16 v[4] = {
            ggml_cuda_cast<nv_bfloat16>(r.x), ggml_cuda_cast<nv_bfloat16>(r.y), ggml_cuda_cast<nv_bfloat16>(r.z), ggml_cuda_cast<nv_bfloat16>(r.w) };
        ggml_cuda_memcpy_1<sizeof(v)>(dst + 4*i, v);
    } else {
        ((float4 *) dst)[i] = r;
    }
}

// x and dst are float or nv_bfloat16, mul is float, add is float or the type of x
// do_pre_add: x is the first operand of a residual ADD whose second operand is pre_b; the kernel
// forms x + pre_b itself, writes it to pre_sum (the ADD's output) and normalizes that, with the
// same arithmetic as the separate ADD followed by this kernel on its output (ggml_cuda_op_add_rms_norm_mul).
// pre_b and pre_sum have the layout of x; pre_sum may alias x or pre_b exactly.
template <typename T, int block_size, int vpt, bool do_vec, bool do_multiply = false, bool do_add = false, bool do_scale = false, typename T_add = float, bool do_pre_add = false>
static __global__ void rms_norm_f32(const T *     x,
                                    T *           dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int     nsamples,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const T_add * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f,
                                    block_q8_1  * yq                   = nullptr,
                                    const float * pre_b                = nullptr,
                                    float       * pre_sum              = nullptr) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");
    static_assert(!do_pre_add || std::is_same_v<T, float>, "the fused residual add is F32 only");

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const int64_t xoff = sample*stride_sample + channel*stride_channel + row*stride_row;
            const T * xc   = x   + xoff;
            T       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;
            const int64_t dst_row0 = ((int64_t) (sample*nchannels + channel)*nrows + row)*ncols;

            [[maybe_unused]] const float * bc   = nullptr;
            [[maybe_unused]] float       * sumc = nullptr;
            if constexpr (do_pre_add) {
                bc   = pre_b   + xoff;
                sumc = pre_sum + xoff;
            }

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const T_add * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            if constexpr (do_vec) {
                const int      ncols4 = ncols / 4;
                const float4 * mul4   = (const float4 *) mulc;

                float4 xs[vpt];
                float  tmp = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        xs[k] = rms_norm_load4(xc, i);
                        if constexpr (do_pre_add) {
                            const float4 b4 = ((const float4 *) bc)[i];
                            xs[k].x += b4.x;
                            xs[k].y += b4.y;
                            xs[k].z += b4.z;
                            xs[k].w += b4.w;
                            ((float4 *) sumc)[i] = xs[k];
                        }
                        tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
                    }
                }
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
                const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
                        if constexpr (do_multiply) {
                            const float4 m = mul4[i];
                            r.x *= m.x;
                            r.y *= m.y;
                            r.z *= m.z;
                            r.w *= m.w;
                        }
                        if constexpr (do_add) {
                            const float4 a = rms_norm_load4(addc, i);
                            r.x += a.x;
                            r.y += a.y;
                            r.z += a.z;
                            r.w += a.w;
                        }
                        if constexpr (do_scale) {
                            r.x *= scale_out;
                            r.y *= scale_out;
                            r.z *= scale_out;
                            r.w *= scale_out;
                        }
                        rms_norm_store4(dstc, i, r);
                        if (yq != nullptr) {
                            ggml_cuda_norm_write_q8_1_x4(yq, dst_row0 + 4*i, r);
                        }
                    }
                }
            } else {
                float tmp = 0.0f; // partial sum for thread in warp

                for (int col = tid; col < ncols; col += block_size) {
                    float xi = ggml_cuda_cast<float>(xc[col]);
                    if constexpr (do_pre_add) {
                        xi += bc[col];
                        sumc[col] = xi;
                    }
                    tmp += xi * xi;
                }

                // sum up partial sums
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

                const float mean = tmp / ncols;
                const float scale = rsqrtf(mean + eps);

                for (int col = tid; col < ncols; col += block_size) {
                    // with the fused add, read back the sum this thread wrote (x may alias it)
                    float xi;
                    if constexpr (do_pre_add) {
                        xi = sumc[col];
                    } else {
                        xi = ggml_cuda_cast<float>(xc[col]);
                    }
                    if constexpr (do_multiply && do_add) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const int add_col = fastmodulo(col, add_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col] + ggml_cuda_cast<float>(addc[add_col]));
                    } else if constexpr (do_multiply) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const float v     = scale * xi * mulc[mul_col];
                        dstc[col]         = ggml_cuda_cast<T>(v);
                        if (yq != nullptr) {
                            // the matmul that consumes this row wants it as q8_1: same block layout, lane
                            // mapping and reductions as quantize_q8_1 (32 consecutive columns per warp).
                            ggml_cuda_norm_write_q8_1(yq, dst_row0 + col, v);
                        }
                    } else if constexpr (do_scale) {
                        dstc[col] = ggml_cuda_cast<T>(scale_out * (scale * xi));
                    } else {
                        dstc[col] = ggml_cuda_cast<T>(scale * xi);
                    }
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum(sum_xx);
    sum_xg = warp_reduce_sum(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
            const float scale = rsqrtf(fmaxf(tmp, eps * eps));

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = scale * xc[col];
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <bool do_multiply = false, bool do_add = false>
static void norm_f32_cuda(const float * x,
                          float *       dst,
                          const int     ncols,
                          const int     nrows,
                          const int     nchannels,
                          const int     nsamples,
                          const int64_t stride_row,
                          const int64_t stride_channel,
                          const int64_t stride_sample,
                          const float   eps,
                          cudaStream_t  stream,
                          const float * mul = nullptr,
                          const float * add = nullptr) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (do_multiply && ncols <= 2048) {
        const dim3 block_dims(256, 1, 1);
        norm_f32<256, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else if (!do_multiply && ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE, do_multiply, do_add><<<blocks_num, block_dims, 0, stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

#define RMS_NORM_LAUNCH_PRE(BLOCK_SIZE, VPT, VEC, PRE) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(rms_norm_f32<T, BLOCK_SIZE, VPT, VEC, do_multiply, do_add, do_scale, T_add, PRE>, launch_params, \
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, \
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, \
            add, add_stride_row, add_stride_channel, add_stride_sample, \
            add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out, yq, pre_b, pre_sum); \
    } while (0)

// the fused residual add (pre_b set) is only instantiated for the F32 RMS_NORM -> MUL case it is used for
#define RMS_NORM_LAUNCH(BLOCK_SIZE, VPT, VEC) \
    do { \
        if constexpr (do_multiply && !do_add && !do_scale && std::is_same_v<T, float>) { \
            if (pre_b != nullptr) { \
                RMS_NORM_LAUNCH_PRE(BLOCK_SIZE, VPT, VEC, true); \
                break; \
            } \
        } \
        GGML_ASSERT(pre_b == nullptr); \
        RMS_NORM_LAUNCH_PRE(BLOCK_SIZE, VPT, VEC, false); \
    } while (0)

template <bool do_multiply, bool do_add, bool do_scale, typename T_add = float, typename T>
static void rms_norm_f32_dispatch(
        const dim3     blocks_num,
        const ggml_tensor * x_t,   T * dst,       const int ncols, const int nchannels, const int nsamples,
        const int64_t  stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const ggml_tensor * mul_t, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint3    mul_ncols_packed, const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const ggml_tensor * add_t, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const uint3    add_ncols_packed, const uint3 add_nrows_packed, const uint3 add_nchannels_packed, const uint3 add_nsamples_packed,
        cudaStream_t   stream, const float scale_out = 1.0f, block_q8_1 * yq = nullptr,
        const float * pre_a = nullptr, const float * pre_b = nullptr, float * pre_sum = nullptr) {
    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    // with the fused residual add x_t is the ADD's output: the path is chosen from it, exactly as for
    // the separate kernel on that output, and the values are read from the ADD's first operand pre_a
    const T     * x   = pre_a ? (const T *) pre_a : (const T *) x_t->data;
    const float * mul = mul_t ? (const float *) mul_t->data : nullptr;
    const T_add * add = add_t ? (const T_add *) add_t->data : nullptr;

    // dst is written at row * ncols, i.e. always at a multiple of ncols, so only its base needs checking here
    bool vec = ncols % 4 == 0 && ncols > 0 && ((uintptr_t) dst % (4*sizeof(T))) == 0;
    vec = vec && ggml_cuda_is_aligned(x_t, 4*sizeof(T));
    if constexpr (do_multiply) {
        vec = vec && mul_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(mul_t, 16);
    }
    if constexpr (do_add) {
        vec = vec && add_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(add_t, 4*sizeof(T_add));
    }

    // the q8_1 epilogue wants whole q8_1 blocks per warp-aligned lane group; its buffer is only
    // handed out for rows that are a multiple of MATRIX_ROW_PADDING
    GGML_ASSERT(yq == nullptr || ncols % (4*QK8_1) == 0);

    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            RMS_NORM_LAUNCH(1024, 1, true);
        } else if (n4 <= 4096) {
            RMS_NORM_LAUNCH(1024, 4, true);
        } else {
            RMS_NORM_LAUNCH(1024, 1, false);
        }
    } else if (ncols < 1024) {
        RMS_NORM_LAUNCH(256,  1, false);
    } else {
        RMS_NORM_LAUNCH(1024, 1, false);
    }
}
#undef RMS_NORM_LAUNCH
#undef RMS_NORM_LAUNCH_PRE

template <bool do_scale = false, typename T>
static void rms_norm_f32_cuda(
        const ggml_tensor * x_t, T * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    rms_norm_f32_dispatch</*do_multiply*/false, /*do_add*/false, do_scale>(
        blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        stream, scale_out);
}

template <typename T>
static void rms_norm_mul_f32_cuda(const ggml_tensor * x_t,
                                  const ggml_tensor * mul_t,
                                  const ggml_tensor * add_t,
                                  T                 * dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream,
                                  block_q8_1 *   yq      = nullptr,
                                  const float *  pre_a   = nullptr,
                                  const float *  pre_b   = nullptr,
                                  float *        pre_sum = nullptr) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul_t == nullptr) {
        rms_norm_f32_cuda(x_t, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
    const uint3 zero_packed          = make_uint3(0, 0, 0);

    if (add_t == nullptr) {
        rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream, 1.0f, yq, pre_a, pre_b, pre_sum);
    } else {
        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        // the add operand is F32 or has the type of x (e.g. a BF16 residual)
        if (add_t->type == GGML_TYPE_F32) {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, float>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        } else {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, T>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        }
    }
}

// calls launch with the data of dst as float * or nv_bfloat16 *, the output types of the RMS_NORM kernels
template <typename F>
static void rms_norm_launch_typed(ggml_tensor * dst, const F & launch) {
    if (dst->type == GGML_TYPE_BF16) {
        launch((nv_bfloat16 *) dst->data);
    } else {
        launch((float *) dst->data);
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul, ggml_tensor * add) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) (add ? add : mul ? mul : dst)->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    if (mul) {
        const ggml_tensor * weight   = mul->src[0] == dst ? mul->src[1] : mul->src[0];
        const float *       weight_d = (const float *) weight->data;
        if (add) {
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            norm_f32_cuda<true, true>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d,
                                      (const float *) bias->data);
        } else {
            norm_f32_cuda<true, false>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d);
        }
    } else {
        norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    }
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == src0->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_launch_typed(dst, [&](auto * dst_d) {
        rms_norm_f32_cuda(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    });
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    float *             dst_d  = (float *) scale_tensor->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda<true>(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
}

// The fused norms can hand their output to the following matmul already quantized to q8_1: the
// buffer is allocated here, filled by the norm kernel and registered in the q8_1 cache under the
// key the matmul will look up, so the separate quantize launch is skipped. Only when the output
// row is already a multiple of the padding (no zero-filled tail blocks to write).
static block_q8_1 * ggml_cuda_norm_q8_1_buffer(ggml_backend_cuda_context & ctx, const ggml_tensor * out, const ggml_tensor * mm,
        std::unique_ptr<ggml_cuda_pool_alloc<char>> & owned) {
    if (mm == nullptr) {
        return nullptr;
    }
    const int64_t ne10_padded = GGML_PAD(out->ne[0], MATRIX_ROW_PADDING);
    if (ne10_padded != out->ne[0] || !ggml_is_contiguous(out) || out->type != GGML_TYPE_F32) {
        return nullptr;
    }
    const size_t nbytes = (size_t) out->ne[3]*out->ne[2]*out->ne[1]*ne10_padded*sizeof(block_q8_1)/QK8_1;
    owned = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), nbytes);
    return (block_q8_1 *) owned->get();
}

static void ggml_cuda_norm_q8_1_register(ggml_backend_cuda_context & ctx, const ggml_tensor * out,
        std::unique_ptr<ggml_cuda_pool_alloc<char>> & owned) {
    if (!owned) {
        return;
    }
    ctx.q8_1_cache.insert(ggml_cuda_q8_1_cache_key(out, out->data, GGML_PAD(out->ne[0], MATRIX_ROW_PADDING), ctx.curr_stream_no), std::move(owned));
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor, const ggml_tensor * mm,
        const ggml_tensor * x) {
    const ggml_tensor * rms_norm_src = x ? x : dst->src[0];
    GGML_ASSERT(!x || ggml_are_same_shape(x, dst->src[0]));
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    std::unique_ptr<ggml_cuda_pool_alloc<char>> q8_1_owned;
    block_q8_1 * yq = ggml_cuda_norm_q8_1_buffer(ctx, mul_tensor, mm, q8_1_owned);

    rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ 0, 0, 0,
                              0, 0, 0, 0,
                              eps, stream, yq);
    });

    ggml_cuda_norm_q8_1_register(ctx, mul_tensor, q8_1_owned);
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(add_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(add_src->type == GGML_TYPE_F32 || add_src->type == rms_norm_src->type);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_launch_typed(add_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, add_src, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ add_s01, add_s02, add_s03,
                              add_ncols, add_nrows, add_nchannels, add_nsamples,
                              eps, stream);
    });
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

// ADD -> RMS_NORM -> MUL(weight) in one pass: the residual add of a transformer block followed by
// the next pre-norm. Writes the sum (it is also the next residual) and the normalized, weighted
// result, through the RMS_NORM -> MUL kernel with the add folded into its loads, so both outputs
// are bit-identical to the separate ADD followed by the fused RMS_NORM -> MUL.
void ggml_cuda_op_add_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm, ggml_tensor * mul, const ggml_tensor * mm) {
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];

    // the kernel reads a and b with the vector width it picks for the sum; if they cannot be read
    // that way, run the two steps separately (same result)
    if (!ggml_cuda_is_aligned(a, 16) || !ggml_cuda_is_aligned(b, 16)) {
        ggml_cuda_op_add(ctx, add);
        ggml_cuda_op_rms_norm_fused(ctx, rms_norm, mul, mm);
        return;
    }

    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    // the fusion gate guarantees contiguous F32 tensors of one shape and a single weight row
    const int64_t ne00 = add->ne[0];
    const int64_t ne01 = add->ne[1];
    const int64_t ne02 = add->ne[2];
    const int64_t ne03 = add->ne[3];

    std::unique_ptr<ggml_cuda_pool_alloc<char>> q8_1_owned;
    block_q8_1 * yq = ggml_cuda_norm_q8_1_buffer(ctx, mul, mm, q8_1_owned);

    rms_norm_mul_f32_cuda(add, w, nullptr, (float *) mul->data,
                          ne00, ne01, ne02, ne03,
                          /*s00*/ ne00, ne00*ne01, ne00*ne01*ne02,
                          /*mul_s00*/ w->nb[1]/sizeof(float), w->nb[2]/sizeof(float), w->nb[3]/sizeof(float),
                          w->ne[0], w->ne[1], w->ne[2], w->ne[3],
                          /*add_s00*/ 0, 0, 0,
                          0, 0, 0, 0,
                          eps, ctx.stream(), yq,
                          (const float *) a->data, (const float *) b->data, (float *) add->data);

    ggml_cuda_norm_q8_1_register(ctx, mul, q8_1_owned);
}
