# Qwen4-35B-A3B on one Radeon PRO V620

[Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) on a single V620, with
Unsloth's UD-Q4_K_XL GGUF and the model's built-in MTP head as the speculative drafter: about
63 t/s plain decode, 94-98 t/s on average with MTP, 2000 t/s prefill, and up to 256k context on the
card. The n-gram embedding table ("engram", 11.5 GB) stays in system RAM.

The same model on an Instinct MI50 (gfx906) with the sibling fork is described in
[llamacpp-gfx906-furnace/QWEN4.md](https://github.com/sixvolts/llamacpp-gfx906-furnace/blob/gfx906-perf/QWEN4.md).

This page covers only what differs from the main guide. Do sections 1 to 7 of
[README.md](README.md) first (hardware, BIOS, OS, kernel parameters, ROCm, GPU check, build), then
come back here for the model and the server.

| | |
|---|---|
| 1. [The model](#1-the-model) | 4. [Speed](#4-speed) |
| 2. [Download](#2-download) | 5. [Settings](#5-settings) |
| 3. [Run the server](#3-run-the-server) | 6. [Troubleshooting](#6-troubleshooting) |

## 1. The model

Qwen4-35B-A3B is a 35B mixture-of-experts model with 3B parameters active per token (256 experts,
8 routed plus 1 shared). Its 40 layers repeat a block of three Gated DeltaNet (linear attention)
layers and one Qwen Sparse Attention layer, which attends to at most 2048 selected tokens chosen
by a small indexer. The residual stream is split into 4 branches (hyper-connections). On top of
that it has a 20B-parameter n-gram embedding table ("engram") read at layer 2, a 1-layer MTP head
for speculative decoding, a vision encoder, and a native 1M-token context. Apache 2.0.

Because the n-gram table is only looked up (a few rows per token), it does not need to be on the
GPU. Unsloth's quants come as two files: the model with its MTP head, and the table. With
`-ot per_layer_token_embd=CPU` the table stays in system RAM and the rest fits on the card with
room for 256k of context.

Unsloth's **UD-Q4_K_XL** is the file to use (24.7 GB plus the 11.5 GB table, stored as IQ4_NL).

The fork runs Qwen4 with upstream's model code (the `qwen4exp` architecture from the November
merge, plus the final upstream Qwen4 commit,
[#33626](https://github.com/ggml-org/llama.cpp/pull/33626)) and two later upstream commits that
help it on RDNA2: the DPP sum reduction for HIP
([#32215](https://github.com/ggml-org/llama.cpp/pull/32215)) and reading the DeltaNet states in
place instead of copying them ([#30139](https://github.com/ggml-org/llama.cpp/pull/30139)),
together +4.5% decode. One other upstream change was tested and left out: one thread per row for
softmax and row sums ([#33187](https://github.com/ggml-org/llama.cpp/pull/33187)) cut prefill from
2010 to 1150 t/s on this card.

Against stock upstream on the same card: upstream aborts with flash attention on
(`GGML_ASSERT(max_blocks_per_sm > 0)` in the tile kernel, head size 256); with it off, upstream
measured pp512 1977 / tg128 62.8 t/s, against 2015 / 63.5 for the fork with it on.

Correctness: on wikitext-2 (2 chunks of 4096 tokens), the fork's perplexity is 7.27 against 7.27
for upstream (flash attention off), with a mean KL divergence of 0.017. That is the noise floor of
this model, not a fork difference: upstream against itself with only the micro-batch size changed
(512 to 256) gives the same 0.016. The sparse attention's top-2048 selection is a hard cut, so
tiny rounding differences move which tokens are attended.

## 2. Download

Two files, about 36 GB, from
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), folder
`UD-Q4_K_XL/`:

| file | size | sha256 |
|---|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24.7 GB | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11.5 GB | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

```
mkdir -p ~/models/qwen4-35b-a3b && cd ~/models/qwen4-35b-a3b
for f in Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf; do
  curl -fL -C - -o "$f" "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_XL/$f"
done
sha256sum Qwen4-35B-A3B-UD-*.gguf
```

The first file holds the model and the MTP head; the second holds only the n-gram table. Pass
the first file to `-m`; llama.cpp finds the second next to it. The separate
`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` in the repository is not needed: the head is in every quant.

The repository's `engram/` folder has the same table at other precisions (Q5_1 15.4 GB, Q8_0
21.8 GB, BF16 41.0 GB). A larger table costs RAM, not VRAM, and is loaded with `--ple <file>`;
Unsloth's `engram/README.md` explains the swap. This page uses the bundled IQ4_NL table.

The machine needs about 12 GB of free RAM beyond what else it runs, for the table (see
[Troubleshooting](#6-troubleshooting)).

## 3. Run the server

```
~/llama-navi21-furnace/build/bin/llama-server \
  -m ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -ngl 99 -fa on -c 131072 -np 1 --jinja -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --host 127.0.0.1 --port 8080
```

and open `http://127.0.0.1:8080`. The first request after start is slow while GPU kernels are
prepared and the n-gram table is read from disk; later ones run at full speed.

- **Context.** VRAM with the MTP head loaded (`rocm-smi`):

  | `-c` | VRAM |
  |---|---|
  | 32768 | 24.3 GiB |
  | 65536 | 25.2 GiB |
  | 131072 | 27.2 GiB |
  | 262144 | 31.1 GiB |

  Only the 10 sparse-attention layers keep a KV cache (about 3.5 GiB at 128k), so most of the card
  is the weights. 512k does not fit.
- **MTP.** `--spec-draft-n-max 2` drafts 2 tokens per step, the best on the V620 at both
  temperatures (see [Speed](#4-speed)). Without it, drop the `--spec-type` line.

## 4. Speed

Prefill and plain decode (`llama-bench -fa 1 -ot per_layer_token_embd=CPU`, depth = tokens
already in the context):

| depth | pp512 t/s | tg128 t/s |
|---|---|---|
| 0 | 2015 | 63.5 |
| 8k | 1150-1750 | 57.5-59.3 |
| 32k | 901 | 52.7 |
| 250k | 295 | 29.4 |

Prefill at depth varies between runs of the same build (at 8k, some runs measure about 1150 t/s
and some about 1750, with nothing else changed); depth 0 is steady.

With MTP (`llama-server`, 256-token replies, thinking off, 6 prompts, 2 runs each; `rag` quotes
from a document in the prompt, `code_edit` rewrites code it was given):

| MTP draft | temp | math | code | list | prose | code_edit | rag | mean | accepted |
|---|---|---|---|---|---|---|---|---|---|
| none | 0 | 60.9 | 57.0 | 52.2 | 59.5 | 61.6 | 60.9 | 58.7 | |
| 1 | 0 | 91.7 | 92.0 | 95.6 | 81.7 | 93.8 | 93.0 | 91.3 | 93% |
| 2 | 0 | 96.6 | 96.3 | 99.3 | 75.4 | 109.8 | 110.5 | 98.0 | 68% |
| 3 | 0 | 86.1 | 87.6 | 88.3 | 70.4 | 110.7 | 112.3 | 92.6 | 50% |
| adaptive up to 4 | 0 | 84.0 | 84.5 | 87.0 | 67.2 | 93.6 | 99.5 | 86.0 | 58% |
| none | 1.0 | 60.0 | 61.3 | 62.3 | 58.1 | 61.9 | 61.2 | 60.8 | |
| 1 | 1.0 | 89.5 | 91.2 | 96.3 | 73.4 | 94.5 | 93.4 | 89.7 | 88% |
| 2 | 1.0 | 97.8 | 91.2 | 100.5 | 59.9 | 107.2 | 108.7 | 94.2 | 67% |
| 3 | 1.0 | 93.7 | 89.0 | 90.4 | 65.4 | 108.2 | 108.1 | 92.5 | 49% |
| adaptive up to 4 | 1.0 | 88.1 | 80.3 | 86.0 | 65.1 | 96.4 | 98.7 | 85.8 | 57% |

Temperature 1.0 used the model card's sampling (top-p 0.95, top-k 20). The MTP head accepts about
90% of its first token, so even a 1-token draft gains about 50%. Free-form prose gains least.

Compared with an MI50 on the sibling fork, the V620 prefills about twice as fast (2015 against
860-1120 t/s) and decodes slower (63 against 75 t/s): decode of a 3B-active model is mostly
memory bandwidth, and the V620 has 512 GB/s against the MI50's 1 TB/s.

## 5. Settings

**Sampling.** The model card recommends, with thinking on: temperature 1.0, top-p 0.95, top-k 20,
min-p 0. The GGUF carries these as metadata (`general.sampling.*`), so a request that sets none
gets them. With thinking off: temperature 0.7, top-p 0.80, top-k 20, presence penalty 1.5.

**Thinking.** The model thinks by default (`reasoning_effort` high). Set the effort per request in
`chat_template_kwargs`: `{"reasoning_effort": "low"}`, `"high"` or `"xhigh"`. To turn thinking
off, use `{"enable_thinking": false}`: `reasoning_effort: "off"` makes the chat template raise an
error, because llama-server also sends `enable_thinking: true` and the template rejects the
conflict. A server default: `--chat-template-kwargs '{"reasoning_effort": "low"}'`.

**MTP and exactness.** MTP changes speed, not which tokens the model would pick: drafts are
checked by the model and, at temperature above 0, accepted with the p/q rule, so the output
distribution is the model's own. But the model checks several tokens in one batch, and batched
arithmetic rounds a little differently from one token at a time, so a greedy reply can differ
between draft lengths or from a run without MTP where two tokens are nearly tied. This model is
more sensitive to that than most (see the KL note in [section 1](#1-the-model)). With
`--spec-draft-n-max` 4 or more, the draft length adapts per request; on this model a fixed 2 was
faster.

## 6. Troubleshooting

| symptom | cause |
|---|---|
| prefill much slower than above (for example 1300 instead of 2000 t/s) | the n-gram table is not in the page cache and rows come from disk: the machine is short of free RAM, or the server runs under a memory limit (for example `systemd-run -p MemoryMax=...`) of less than about 16 GB. The table's page cache counts against such a limit |
| request fails with `Conflicting thinking settings` | `reasoning_effort: "off"`: use `enable_thinking: false` instead (section 5) |
| abort in `fattn-common.cuh`: `GGML_ASSERT(max_blocks_per_sm > 0)` | an upstream build with `-fa on`; this fork fixes it |
| two servers on one machine get killed by the OOM killer | each llama-server keeps a prompt cache of up to 8 GiB in RAM by default: add `--cache-ram 0` (or a smaller value) |
| out of memory at start with plenty free | an environment variable named `TEMP` is set: ROCm reads it as its temporary directory. Unset it |
