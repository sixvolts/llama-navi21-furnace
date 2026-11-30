# Inkling-2-Mini on one Radeon PRO V620

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on a single V620, with
Unsloth's UD-Q4_K_XL GGUF and the DSpark speculative drafter: about 60 t/s plain decode, 65-75 t/s
on average with the drafter (up to 108 t/s when the reply quotes its input), 1700 t/s prefill, and
up to 128k context, fully on the GPU.

The same model on an Instinct MI50 (gfx906) with the sibling fork is described in
[llamacpp-gfx906-furnace/INKLING.md](https://github.com/sixvolts/llamacpp-gfx906-furnace/blob/gfx906-perf/INKLING.md).

This page covers only what differs from the main guide. Do sections 1 to 7 of
[README.md](README.md) first (hardware, BIOS, OS, kernel parameters, ROCm, GPU check, build), then
come back here for the model, the drafter and the server.

| | |
|---|---|
| 1. [The model](#1-the-model) | 4. [Speed](#4-speed) |
| 2. [Download](#2-download) | 5. [Settings](#5-settings) |
| 3. [Run the server](#3-run-the-server) | 6. [Troubleshooting](#6-troubleshooting) |

## 1. The model

Inkling-2-Mini is a 26B mixture-of-experts model (128 experts, 8 per token) with a looped
middle: of its 24 layers, layers 6 to 17 run three times, so every token goes through 48 layer
passes. It mixes sliding-window attention (1024 tokens) with full attention and a recurrent
state, and has a vision encoder (`mmproj`). Apache 2.0.

Unsloth's **UD-Q4_K_XL** is the file to use on this card (17.6 GB, 16.4 GiB). Despite the name it
holds no K-quants: the experts of 20 layers are NVFP4 with per-expert scales, everything else is
Q8_0. The fork has RDNA2 kernels for both. Its KL divergence against Unsloth's UD-Q8_K_XL is
0.0107 (98.0% same top token, from Unsloth's model card), and it leaves about 14 GB of the
card's 32 GB for context, compute buffers and the drafter.

**DSpark** is the model's speculative drafter: a small block model (0.5 GB at Q8_0) that reads
the target's hidden states and proposes the next few tokens, which the target then checks in
one batch. It changes speed, not output. See [Settings](#5-settings) for what that means at
temperature 0.

What the fork adds for Inkling, on top of upstream's `inkling2_loop` support and DSpark
([#32218](https://github.com/ggml-org/llama.cpp/pull/32218)):

- **Flash attention works.** Upstream aborts on gfx1030 with `-fa on`
  (`GGML_ASSERT(max_blocks_per_sm > 0)` in the tile kernel).
- **RDNA2 kernels for NVFP4:** matrix-vector (one wave per row, block scales in one load) and
  the batched matmul (prefetched weight tiles, MoE without padding columns).
- **Fused kernels for the model's many small ops:** the loop controller, the `mix()` attention,
  the short convolutions, the relative-position bias, norms and cache writes. A token takes about
  1750 kernel launches instead of 2800, which matters because decode here is limited by launches,
  not memory bandwidth.
- **Faster DSpark:** greedy drafts skip the sampling chain, and the draft length adapts to the
  measured cost of each step (see [Settings](#5-settings)).

Everything is checked against upstream's arithmetic: with flash attention off, the logits are
byte-identical to stock upstream (KL divergence 0 on 16 chunks of 512 tokens). The one
deliberate exception is the flash-attention tile layout for batches (KLD 0.0029 against
upstream's fa-off logits, against 0.0034 before it).

## 2. Download

Two files, about 18 GB:

| file | size | sha256 |
|---|---|---|
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17.6 GB | `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3` |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | 0.50 GB | `3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0` |

```
mkdir -p ~/models/inkling-2-mini && cd ~/models/inkling-2-mini
for f in Inkling-2-Mini-UD-Q4_K_XL.gguf dspark-Inkling-2-Mini-Q8_0.gguf; do
  curl -fL -C - -o "$f" "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/$f"
done
sha256sum Inkling-2-Mini-UD-Q4_K_XL.gguf dspark-Inkling-2-Mini-Q8_0.gguf
```

Both come from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).
The repository holds several layouts. The two files above, at its root, are the ones mainline
llama.cpp and this fork read, and they are byte-identical to the copies in its
`Mainline_Support/` folder (where they carry a `.gguf_file` extension). **Do not use**:

- `Old_Support/` and `dspark-Inkling-2-Mini-Q8_0_Old.gguf`: Unsloth's own looped layout and the
  older drafter format, for Unsloth Studio and Unsloth's prebuilt llama.cpp. This fork rejects the
  old drafter (`tensor 'markov_w1.weight' has wrong shape`).

`dspark/dspark-Inkling-2-Mini-BF16-mainline.gguf_file` is the same drafter with its projections in
BF16 (0.75 GB, rename it to `.gguf`). It is the right format but has not been measured on this fork.

For images, also download `mmproj-F16.gguf` and add `--mmproj` to the server. The vision path
is upstream's and has not been tuned or tested on this fork.

## 3. Run the server

```
~/llama-navi21-furnace/build/bin/llama-server \
  -m ~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf -ngl 99 -fa on -c 65536 -np 1 --jinja \
  -md ~/models/inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf -ngld 99 \
  --spec-type draft-dspark --spec-draft-n-max 3 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0 \
  --host 127.0.0.1 --port 8080
```

and open `http://127.0.0.1:8080`. As with the main guide, the first request after start is slow
while GPU kernels are prepared.

- `-fa on` is required for speed and works on this fork (not on upstream, see above).
- **Context.** Memory with the drafter loaded (`rocm-smi`):

  | `-c` | `-ub` | VRAM |
  |---|---|---|
  | 32768 | 512 (default) | 22.2 GiB |
  | 65536 | 512 (default) | 26.5 GiB |
  | 98304 | 512 (default) | 30.7 GiB |
  | 131072 | 256 | 28.2 GiB |
  | 131072 | 128 | 24.9 GiB |

  The compute buffers grow with context times the micro-batch, so 128k only fits with
  `-ub 256` or less, which slows prefill (512-token micro-batches are the fastest). 256k does
  not fit. Use `-c 65536` unless you need more.
- `--spec-draft-n-max 3` drafts 3 tokens per step, the best fixed length on this card. Use 7 to
  let the length adapt per request, which helps greedy, copy-heavy work (see
  [Settings](#5-settings)).
- Without a drafter, drop the `-md ... --spec-draft-n-max` lines.

The web tools of the main guide (section 9) work the same way: add the `--mcp-servers-config`,
`--ui-config-file` and `--cors-origins` arguments from `serve-v620.sh`.

## 4. Speed

Prefill and plain decode (`llama-bench -fa 1`, depth = tokens already in the context):

| depth | pp512 t/s | tg128 t/s |
|---|---|---|
| 0 | 1708 | 61.4 |
| 8k | 1443 | 57.0 |
| 32k | 1016 | 50.9 |

Stock upstream on the same card (flash attention off, since `-fa on` aborts there): pp512 918,
tg128 30.0.

With the drafter (`llama-server`, 256-token replies, 6 prompts, 2 runs each; `rag` quotes from a
document in the prompt, the others write new text):

| drafter | temp | math | code | list | prose | code_edit | rag | mean |
|---|---|---|---|---|---|---|---|---|
| none | 0 | 60.2 | 60.3 | 60.2 | 60.3 | 58.6 | 57.2 | 59.5 |
| DSpark, 3 | 0 | 84.0 | 65.4 | 67.6 | 56.7 | 75.6 | 100.3 | 74.9 |
| DSpark, adaptive up to 7 | 0 | 75.5 | 67.7 | 69.1 | 59.0 | 70.7 | 107.5 | 74.9 |
| none | 1.0 | 58.2 | 58.2 | 58.0 | 58.2 | 56.7 | 55.4 | 57.5 |
| DSpark, 3 | 1.0 | 68.2 | 63.9 | 60.9 | 52.6 | 71.5 | 82.2 | 66.6 |
| DSpark, adaptive up to 7 | 1.0 | 69.4 | 57.9 | 61.5 | 51.5 | 65.8 | 83.4 | 64.9 |

DSpark helps most where the reply repeats text the model has already seen (quoting, editing
code it was given), and least on free-form prose, where at temperature 1.0 it is slightly slower
than no drafter. At temperature 1.0 the drafts are sampled and accepted with the p/q rule, so
the gain is smaller but the output distribution is exactly the model's own.

## 5. Settings

**Sampling.** Use temperature 1.0 with no truncation: top-p 1.0, top-k off (0), min-p 0. This is
the model card's recommendation, and the GGUF carries the same values as metadata
(`general.sampling.*`), so a request that sets none gets them.

**Reasoning effort.** The chat template reads `reasoning_effort` from the request's
`chat_template_kwargs`: `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max` (or a number
from 0 to 0.99). Without one it uses 0.9, the same as `high`. The model still thinks at `none`,
just less. Set a server default with `--chat-template-kwargs '{"reasoning_effort": "medium"}'`.

**Draft length.** On this card a 3-token draft is the best fixed length (4% faster than 2 on
average at temperature 0). With `--spec-draft-n-max` 4 or more, the fork chooses the length per
request from what each length actually costs on the card and how often drafts are accepted: it
starts at 2, measures, and moves only when the change pays for itself. A length change rebuilds
the GPU graphs, about 15 ms on this card, so it moves rarely. In practice it goes to 6 or 7 on
copy-heavy replies and stays at 2 or 3 elsewhere. At temperature 0 it ties a fixed length of 3 on
average (and wins on quoting); at temperature 1.0 it is 2.5% slower, so 3 is the default here.
`LLAMA_SPEC_ADAPTIVE_EMA=1` uses the older rule (from accepted tokens only, slower here) and
`LLAMA_SPEC_NO_ADAPTIVE=1` fixes the length at the cap.

**Exactness at temperature 0.** The drafter never changes which tokens the model would pick,
but the target checks several tokens in one batch, and batched arithmetic rounds a little
differently from one token at a time. Where two tokens are nearly tied, a greedy reply can
therefore differ between draft lengths, or from a run without a drafter. This is true of any
llama.cpp speculative decoding. With the adaptive length, the length schedule follows the
measured step times, so two greedy runs of the same prompt can differ slightly. If you need
repeatable greedy output, use a fixed `--spec-draft-n-max` of 3 or less, or give the adaptive
length a fixed cost table, in milliseconds per step for lengths 1, 2, 3, ...:
`LLAMA_SPEC_COST_MS=29.3,31.2,33.1,36.3,40.9,44.6,48.4`. The test card measured lengths 2 to 5
and 7; the values for 1 and 6 are estimated from those. The server log at `-lv 4` prints the measured
table (`cost ms/n:`) at the start of each request, to fill in your own.

## 6. Troubleshooting

| symptom | cause |
|---|---|
| `tensor 'markov_w1.weight' has wrong shape; expected 256, 200058, got 256, 201024` | the old-format drafter: use the root `dspark-Inkling-2-Mini-Q8_0.gguf` (section 2) |
| model fails to load, or loads and produces nonsense | a file from `Old_Support/` (Unsloth's layout, for Unsloth's builds only); use the root files |
| `GGML_ASSERT(max_blocks_per_sm > 0)` with `-fa on` | an upstream build, not this fork |
| out of memory at start | an environment variable named `TEMP` is set (see the main guide), or the context is too large: lower `-c` |
| drafter slower than none | expected on free-form prose at temperature 1.0 (about 10%); it pays off on code, lists and quoting |
| out of memory at `-c 131072` | the default 512-token micro-batch does not fit at 128k: add `-ub 256` (section 3) |
