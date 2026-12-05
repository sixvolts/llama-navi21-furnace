# llama-navi21-furnace

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) tuned for **AMD Navi 21 / RDNA2
(gfx1030)**, in particular the **Radeon PRO V620**: a 32 GB datacenter card that sells cheaply
second-hand and that upstream's HIP path treats as an afterthought. The goal is the best
single-card experience for a 27B-class model at long context, with everything measured on
real hardware and every kernel change bit-exact against upstream's arithmetic.

The reference setup is **Swift 1.5 Qwen3.8-27B** (UkisAI's fine-tune of Qwen3.8-27B) at Q4_K_XL
with a speculative drafter, 128k context, on one V620. A from-scratch deployment guide (BIOS,
kernel, ROCm, build, models, server, web tools) is in [deploy/README.md](deploy/README.md);
the quantized model and drafters are on Hugging Face at
[SixVolts/Swift-1.5-Qwen3.8-27B-GGUF](https://huggingface.co/SixVolts/Swift-1.5-Qwen3.8-27B-GGUF).

The second supported model is **Inkling-2-Mini**, Thinking Machines' 26B looped mixture-of-experts,
at Unsloth's UD-Q4_K_XL with its DSpark drafter: 61 t/s plain decode on one V620 (twice stock
upstream), 67-75 t/s with the drafter, up to 128k context. Setup and numbers are in [deploy/INKLING.md](deploy/INKLING.md) and
[below](#inkling-2-mini-on-one-v620).

The third is **Qwen4-35B-A3B**, a 35B-A3B mixture-of-experts with sparse attention and an n-gram
embedding table that stays in system RAM: 63 t/s plain decode, 94-98 t/s with its built-in MTP
head, 2000 t/s prefill, up to 256k context on one V620. Setup and numbers are in
[deploy/QWEN4.md](deploy/QWEN4.md) and [below](#qwen4-35b-a3b-on-one-v620).

## Performance on one V620

Swift-Qwen3.8-27B Q4_K_XL (Swift 1.0, 16.6 GiB), flash attention, 128k context, card at 300 W.
Swift 1.5 has the same architecture and quantization and measures the same: with each drafter
its decode speed is within 1% of 1.0's (no drafter 23.5 against 23.9 t/s, MTP 48.5 against
47.9, DFlash2 48.0 against 48.4; 5 prompts at temperature 1.0).

Prefill and plain decode (`llama-bench`; depth = tokens already in the context):

| depth | pp512 t/s | tg32 t/s |
|---|---|---|
| 0 | 492 | 24.6 |
| 4k | 470 | 24.2 |
| 16k | 416 | 23.2 |
| 32k | 358 | 22.0 |
| 64k | 278 | 20.0 |
| 128k | 172 | 16.9 |

Decode with a drafter (`llama-server`, temperature 1.0 with speculative sampling, so the output
distribution is the model's own; prompt is real long text plus a summary request):

| depth | no drafter | MTP (3 tokens) | DFlash2 (adaptive, up to 7) |
|---|---|---|---|
| ~0 | 24.5 | 48.0 | 46.2 |
| 4k | 24.1 | 55.3 | 50.0 |
| 16k | 23.0 | 53.0 | 55.3 |
| 40k | 21.4 | 48.0 | 41.6 |
| 80k | 19.3 | 47.2 | 39.2 |
| 120k | 17.4 | 44.1 | 32.0 |

DFlash2 is the better drafter for short mixed work (math, code, lists: up to 76 t/s); MTP holds
its speed at depth because its cost does not grow with context. Details, methodology and the
history of every number are in [PROGRESS-phoebe.md](PROGRESS-phoebe.md).

## Inkling-2-Mini on one V620

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) UD-Q4_K_XL
([unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), 16.4 GiB:
NVFP4 experts, Q8_0 elsewhere), flash attention:

| | this fork | stock upstream |
|---|---|---|
| pp512 | 1708 t/s | 918 t/s (fa off; fa on aborts) |
| tg128 | 61.4 t/s | 30.0 t/s |
| pp512 / tg128 at 32k depth | 1016 / 50.9 t/s | |
| DSpark (3 tokens), server, 6-prompt mean, temperature 0 | 74.9 t/s (59.5 without) | |
| DSpark (3 tokens), server, 6-prompt mean, temperature 1.0 | 66.6 t/s (57.5 without) | |

Logits are byte-identical to upstream's with flash attention off. The setup (download, server
flags, sampling, draft length) is in [deploy/INKLING.md](deploy/INKLING.md).

## Qwen4-35B-A3B on one V620

[Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) UD-Q4_K_XL (24.7 GB on the
card, the 11.5 GB n-gram table in system RAM with `-ot per_layer_token_embd=CPU`), flash
attention:

| | this fork | stock upstream |
|---|---|---|
| pp512 | 2015 t/s | 1977 t/s (fa off; fa on aborts) |
| tg128 | 63.5 t/s | 62.8 t/s (fa off) |
| pp512 / tg128 at 32k depth | 1228 / 54.3 t/s | |
| MTP (2 tokens), server, 6-prompt mean, temperature 0 | 99.5 t/s (62.0 without) | |
| MTP (2 tokens), server, 6-prompt mean, temperature 1.0 | 99.6 t/s (62.2 without) | |

The model code is upstream's (`qwen4exp`, with the final Qwen4 commit
[#33626](https://github.com/ggml-org/llama.cpp/pull/33626)), plus two upstream commits picked for
RDNA2 decode (+4.5%), and a loader change that keeps the n-gram table in the page cache (below).
The setup (download, server flags, VRAM by context, thinking control) is in
[deploy/QWEN4.md](deploy/QWEN4.md).

## What is changed relative to upstream

The fork tracks upstream `master` (last merged at af5c58347, 2026-11-24, together with DSpark from
[#32218](https://github.com/ggml-org/llama.cpp/pull/32218)).
Everything below is scoped to HIP / RDNA2, to the speculative-decoding code, or to loading models
with lazily read tensors, and leaves other backends and GPUs byte-for-byte unchanged.

**Flash attention (tile kernel, `ggml/src/ggml-cuda/fattn-*.cuh`)**
- Occupancy is computed from the kernel's registers and LDS against the WGP instead of HIP's
  occupancy query, which assumes a quarter of RDNA2's register file and made upstream abort
  (`GGML_ASSERT(max_blocks_per_sm > 0)`) for head sizes 256 and 512.
- RDNA2 tile configurations for D=128/256/512/576 (Qwen, Gemma, DeepSeek MLA shapes) and a
  retune of the D=256 tiles for 3 to 8 token verify batches.
- The wide (prefill and verify) kernels read Q from a pre-converted global buffer instead of
  shared memory, which the K reads already saturate: +26 to +30% attention throughput at 16k to 64k
  context.

**Quantized matmul (MMQ, MMVQ)**
- The K-quant sub-block scale is applied as a float multiply on AMD (the integer multiply runs at
  quarter rate there): +8.5% prefill, bit-identical results.
- RDNA2 entries in the MMVQ tables and a 2-wave, wider block for the 2 to 8 column verify shape.
- The q8_1 quantization of the activation is reused across matmuls in one graph, with the cache
  bounded so it cannot overflow the pool under CUDA graphs.

**Graph fusions (CUDA/HIP)**
- Residual add fused into the following RMS norm and weight multiply; RMS norm fused with scale;
  `ADD -> SOFTPLUS -> MUL` fused; a run of same-shaped state-snapshot copies issued as one
  launch; CUDA graphs keyed by shape so batch-size changes do not evict each other.
- Qwen3.5 / gated delta-net: single-token graph fixes that remove a kernel per layer, the
  linear-attention state read from the cache instead of a gathered copy, q and k normalized in
  one op.

**Speculative decoding (`common/speculative.*`, `common/sampling.*`, server)**
- Speculative sampling (accept with probability min(1, p/q), resample the residual) for DFlash2
  and MTP drafts when the request samples at temperature > 0: about +15% at temperature 1.0 with
  no change to the output distribution. Upstream's implementation since the 2026-11 merge, used
  whenever a request samples (it replaced the fork's `--spec-draft-temp`).
- Drafts are reproducible for a seeded request (per-request drafter RNG).
- Adaptive draft length (from a cap of 4): each request starts at 2 and moves to the length that
  maximizes accepted tokens per millisecond, using step times measured on the card and the
  request's own acceptance. It switches only when the switch pays for itself, since a new length
  rebuilds the GPU graphs (~15 ms on the V620). `LLAMA_SPEC_ADAPTIVE_EMA=1` keeps the older
  acceptance-only rule.
- Reduced draft vocabulary (`d2t`) for the MTP head and DFlash drafters:
  `scripts/draft-vocab/build-draft-vocab.py` replaces a drafter's output head with the most
  likely rows of the target's own head, several times cheaper per draft step.

**Inkling-2-Mini (`inkling2_loop`)**
- RDNA2 NVFP4 kernels: matrix-vector with one wave per row and one load for the block scales;
  batched matmul with prefetched weight tiles and MoE tiles that skip padding columns.
- Fused kernels for the looped layers' small ops (loop controller, `mix()` attention, dynamic and
  static short convolutions, relative-position bias, K/V cache writes with their norm): about
  1750 launches per token instead of 2800. Decode is launch-bound on this model, so this is
  most of the 2x over upstream.
- DSpark: greedy drafts skip the drafter's top-k sampling chain.

**Model loading (`src/llama-model-loader.cpp`, `src/llama-mmap.cpp`)**
- Models with a lazily read tensor (Qwen4's 11.5 GB n-gram table): with `--load-mode auto` and at
  most 2 GiB of other weights on the CPU, the other weights are read from the file instead of
  mapped and dropped from the page cache after upload, and the table is read into the page cache
  on a background thread. Mapping them filled the page cache and evicted the table, so prefill
  read rows from disk (1100 instead of 2000 t/s on a new prompt). Same weights, same results;
  `LLAMA_LAZY_PREFETCH=0` restores the mapped load.

**Chat formats**
- Cohere Command A (`cohere2`) tool-call and thinking parsing (`common/parsers/cohere2.cpp`).

## Build (gfx1030)

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1030 -DGGML_HIP_ROCWMMA_FATTN=OFF
cmake --build build -j
```

Ubuntu's ROCm packages install under `/usr` and hide the HIP cmake package; 
`deploy/scripts/build-llama.sh` carries the extra compiler and library paths that layout
needs, and is the exact build behind the numbers above.

## Running the reference setup

```sh
llama-server -m Swift-1.5-Qwen3.8-27B-Q4_K_XL-noIQ.gguf -ngl 99 -fa on -c 131072 \
  -md dflash-Qwen3.8-27B-Q4_0-d2t64k-swift15xl.gguf -ngld 99 \
  --spec-type draft-dflash --spec-draft-n-max 7 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

For long-context sessions use the MTP drafter instead:
`-md mtp-Qwen3.8-27B-d2t64k-swift15xl.gguf --spec-type draft-mtp --spec-draft-n-max 3`.

## Documents

- [PROGRESS-phoebe.md](PROGRESS-phoebe.md): the working log of the single-V620 tuning, with
  every measurement, the negative results, and the reasoning behind each change.
- [deploy/INKLING.md](deploy/INKLING.md): running Inkling-2-Mini with its DSpark drafter on one
  V620 (download, server flags, sampling, draft length, troubleshooting).
- [deploy/QWEN4.md](deploy/QWEN4.md): running Qwen4-35B-A3B with its MTP head on one V620, the
  n-gram table in system RAM (download, server flags, VRAM by context, thinking, troubleshooting).
- [NAVI21.md](NAVI21.md): the original gfx1030 flash-attention write-up (the abort, its root cause,
  the first fix and its validation across Qwen, Gemma and MoE models).
- [DEPLOY-NOTES.md](DEPLOY-NOTES.md): serving Qwen3.5-122B-A10B on a 4x V620 box.
- [COMMAND-A-PLUS-TUNING.md](COMMAND-A-PLUS-TUNING.md): tuning findings for Command A Plus on
  4x V620.

Upstream's README, build guide and tool documentation apply unchanged:
[docs/build.md](docs/build.md), [tools/server](tools/server/README.md),
[tools/cli](tools/cli/README.md).

## License

MIT, as upstream llama.cpp.
