#pragma once

#include "common.cuh"

struct ggml_cuda_situ_args {
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * up   = nullptr;
    ggml_tensor       * dst  = nullptr; // contiguous
    float s[8] = {}; // scale, bias of the 4 SCALE ops: gate in, gate out, up in, up out
};

// yq: optional q8_1 copy of the result (see q8-1-epilogue.cuh)
void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_cuda_situ_args & args, block_q8_1 * yq = nullptr);
