#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

// the MUL by a tap and the ADD to the running sum round separately, as the separate kernels do
// (nvcc ignores the pragma, so CUDA uses the _rn intrinsics; on HIP those are header functions that can still be
// contracted once inlined, so HIP uses plain operators under the pragma)
static __device__ __forceinline__ float ssm_conv_add_tap(const float y, const float x, const float tap) {
#pragma clang fp contract(off)
#ifdef GGML_USE_HIP
    const float term = x * tap;
    return y + term;
#else
    return __fadd_rn(y, __fmul_rn(x, tap));
#endif
}

static __device__ __forceinline__ float ssm_conv_add_exact(const float a, const float b) {
#pragma clang fp contract(off)
#ifdef GGML_USE_HIP
    return a + b;
#else
    return __fadd_rn(a, b);
#endif
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, bool resid = false>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int64_t src0_nb0, const int64_t src0_nb1, const int64_t src0_nb2, const int64_t src1_nb1,
                                    float * dst_ptr, const int64_t dst_nb0, const int64_t dst_nb1, const int64_t dst_nb2,
                                    const int64_t n_t, const ggml_cuda_ssm_conv_resid r = {}) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       *                    dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + (int64_t) bidx * src0_nb2 + (int64_t) bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + (int64_t) bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + (int64_t) bidx * dst_nb2 + (int64_t) bidy * split_d_inner * dst_nb0);

    const int64_t stride_x = src0_nb1 / sizeof(float);
    const int64_t stride_w = src1_nb1 / sizeof(float);
    const int64_t stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        float y = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        if constexpr (resid) {
            if (r.taps) {
                const int     c     = bidy*split_d_inner + tid;
                const int64_t token = (int64_t) bidx*n_t + i;
                const float * tp    = r.taps + d_conv*(c/r.head_dim + r.n_heads*token);
#pragma unroll
                for (size_t lag = 0; lag < d_conv; lag++) {
                    y = ssm_conv_add_tap(y, x_block[tid * stride_x + i + d_conv - 1 - lag], tp[lag]);
                }
            }
            // the ADD(res, conv) and SCALE that follow, as their kernels compute them
            const float s = r.res[((int64_t) bidx*n_t + i)*r.res_stride + (int64_t) bidy*split_d_inner + tid] + y;
            y = r.scale * s + r.bias;
            if (r.res2) {
                y = ssm_conv_add_exact(r.res2[((int64_t) bidx*n_t + i)*r.res_stride + (int64_t) bidy*split_d_inner + tid], y);
            }
        }
        y_block[i * stride_y + tid] = y;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t, bool resid = false>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int64_t src0_nb0, const int64_t src0_nb1, const int64_t src0_nb2,
                                               const int64_t src1_nb1, float * dst, const int64_t dst_nb0,
                                               const int64_t dst_nb1, const int64_t dst_nb2, const int64_t n_t,
                                               const ggml_cuda_ssm_conv_resid r = {}) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + (int64_t) bidx * src0_nb2 + (int64_t) bidy * split_d_inner * src0_nb1 +
                                             (int64_t) bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + (int64_t) bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + (int64_t) bidx * dst_nb2 + (int64_t) bidz * split_n_t * dst_nb1 + (int64_t) bidy * split_d_inner * dst_nb0);

    const int64_t stride_x = src0_nb1 / sizeof(float);
    const int64_t stride_w = src1_nb1 / sizeof(float);
    const int64_t stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        float y = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        if constexpr (resid) {
            // the epilogue of ssm_conv_f32<..., true>, on the same values
            const int64_t token = (int64_t) bidx*n_t + bidz*split_n_t + i;
            const int     c     = bidy*split_d_inner + tid;
            if (r.taps) {
                const float * tp = r.taps + d_conv*(c/r.head_dim + r.n_heads*token);
#pragma unroll
                for (size_t lag = 0; lag < d_conv; lag++) {
                    y = ssm_conv_add_tap(y, smem[tid * n_cols + i + d_conv - 1 - lag], tp[lag]);
                }
            }
            const float s = r.res[token*r.res_stride + c] + y;
            y = r.scale * s + r.bias;
            if (r.res2) {
                y = ssm_conv_add_exact(r.res2[token*r.res_stride + c], y);
            }
        }
        y_block[i * stride_y + tid] = y;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int64_t src0_nb0, const int64_t src0_nb1,
                              const int64_t src0_nb2, const int64_t src1_nb1, float * dst, const int64_t dst_nb0, const int64_t dst_nb1,
                              const int64_t dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream, const ggml_cuda_ssm_conv_resid * resid = nullptr) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (resid && n_t > 32) {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t, true><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t, *resid);
        } else if (resid) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            ssm_conv_f32<apply_silu, threads, kNC, true><<<blocks, threads, 0, stream>>>(src0, src1, bias, src0_nb0, src0_nb1,
                src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t, *resid);
        } else if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t, ggml_cuda_ssm_conv_resid{});
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}

// the arithmetic of ssm_conv_f32<true, ...>, column k of [window | x] is read from where it is stored
template <size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state_f32(const ggml_cuda_ssm_conv_state args, const float * w_ptr, const int src1_nb1,
                                          float * dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const float * x_seq   = args.x + bidx * args.x_ss + c;

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    // the store can write the columns of the window, read them first
    float win[d_conv - 1];
#pragma unroll
    for (size_t j = 0; j < d_conv - 1; j++) {
        const int64_t jc = args.cols ? args.cols[bidx * args.cols_ss + j] : j;
        win[j] = s_seq[jc * args.state_sj];
    }

    const auto col = [&](const int64_t k) -> float {
        return k < (int64_t) d_conv - 1 ? win[k] : x_seq[(k - ((int64_t) d_conv - 1)) * args.x_st];
    };

    const float b = 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = col(j);
            }
        } else {
            x[(i - 1) % d_conv] = col(i + d_conv - 1);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_op_silu_single(sumf);
    }

    float *       store = args.store + bidx * args.store_ss + c * args.store_sc;
    const int64_t first = (int64_t) d_conv - 1 + n_t - args.n_dst;
    for (int64_t k = 0; k < args.n_dst; k++) {
        store[k * args.store_sj] = col(first + k);
    }
}

void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = silu_dst->ne[0];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];

    const int threads = 128;

    GGML_ASSERT(nc == 4 && n_t <= 32 && nr % threads == 0);
    GGML_ASSERT(args.n_dst >= 1 && args.n_dst <= nc - 1 + n_t);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(silu_dst->type == GGML_TYPE_F32 && silu_dst->nb[0] == sizeof(float));

    const dim3 blocks(n_s, nr / threads, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_state_f32<threads, 4>, launch_params, args, (const float *) conv_w->data, (int) conv_w->nb[1],
                            (float *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
}

void ggml_cuda_op_ssm_conv_resid(ggml_backend_cuda_context & ctx, ggml_tensor * conv, const ggml_tensor * res, ggml_tensor * scale,
        const float * taps, int n_heads, const ggml_tensor * res2, ggml_tensor * dst) {
    const ggml_tensor * src0 = conv->src[0];
    const ggml_tensor * src1 = conv->src[1];

    const int64_t nc  = src1->ne[0];
    const int64_t nr  = src0->ne[1];
    const int64_t n_t = conv->ne[1];
    const int64_t n_s = conv->ne[2];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && src0->nb[1] == src0->ne[0] * sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(res) && ggml_is_contiguous(scale) && ggml_nelements(res) == nr*n_t*n_s);

    ggml_cuda_ssm_conv_resid r;
    r.res        = (const float *) res->data;
    r.res_stride = nr;
    r.scale      = ggml_get_op_params_f32(scale, 0);
    r.bias       = ggml_get_op_params_f32(scale, 1);
    r.taps       = taps;
    r.n_heads    = n_heads;
    r.head_dim   = taps ? (int) (nr / n_heads) : 0;
    r.res2       = res2 ? (const float *) res2->data : nullptr;
    if (!dst) {
        dst = scale;
    }
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_nelements(dst) == nr*n_t*n_s);

    // the output is the SCALE node, contiguous [nr, n_t, n_s]
    ssm_conv_f32_cuda<false>((const float *) src0->data, (const float *) src1->data, nullptr, src0->nb[0], src0->nb[1], src0->nb[2],
        src1->nb[1], (float *) dst->data, sizeof(float), nr*sizeof(float), nr*n_t*sizeof(float), nc, nr, n_t, n_s, ctx.stream(), &r);
}

// ssm_conv_f32<false, 128, 4, true> with the window read from a and b and the state store of conv_store_f32: the same
// expressions in the same order for the output, the same values for the state
static __global__ void __launch_bounds__(128) ssm_conv_fold_f32(const ggml_cuda_ssm_conv_fold_args p) {
    constexpr int d_conv = 4;
    const int c = blockIdx.y*blockDim.x + threadIdx.x;
    const int s = blockIdx.x;

    const float3 h  = *(const float3 *) (p.a + (int64_t) c*p.a_s1 + (int64_t) s*p.a_s2);
    const float4 w4 = *(const float4 *) (p.w + (int64_t) c*p.w_s1);
    const float  w[d_conv] = { w4.x, w4.y, w4.z, w4.w };
    const float * bc = p.b + (int64_t) c*p.b_s1 + (int64_t) s*p.b_s2;
    float * stc = p.st + (int64_t) c*(d_conv - 1) + (int64_t) s*p.st_s;

    // the input columns: 0..2 the history, 3.. the tokens; the last 3 go to the state
    float x[d_conv] = { h.x, h.y, h.z, bc[0] };
    const int n_t = p.n_t;
#pragma unroll
    for (int j = 0; j < d_conv; j++) {
        if (j >= n_t) {
            stc[j - n_t] = x[j];
        }
    }

    for (int i = 0; i < n_t; i++) {
        if (i > 0) {
            const int col = i + d_conv - 1;
            x[(i - 1) % d_conv] = bc[(int64_t) i*p.b_s0];
            if (col >= n_t) {
                stc[col - n_t] = x[(i - 1) % d_conv];
            }
        }
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += 0.0f; // the absent bias
        const int64_t k = ((int64_t) s*n_t + i)*p.nch + c;
        const float sr = p.res[k] + sumf;
        float y = p.scale * sr + p.bias;
        if (p.res2) {
            y = ssm_conv_add_exact(p.res2[k], y);
        }
        p.dst[k] = y;
    }
}

void ggml_cuda_op_ssm_conv_fold(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_fold_args & p) {
    GGML_ASSERT(p.nch % 128 == 0 && p.n_t >= 1 && p.n_t <= 32);
    const dim3 blocks(p.n_s, p.nch/128, 1);
    ssm_conv_fold_f32<<<blocks, 128, 0, ctx.stream()>>>(p);
    CUDA_CHECK(cudaGetLastError());
}
