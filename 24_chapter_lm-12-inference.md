# Efficient Inference <a id="chap_lm_inference" name="chap_lm_inference"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [A Fast Decoder on One GPU](#sec_lm_fast_decoder)
- [Decode Attention Kernels](#sec_lm_decode_kernels)
- [Deterministic and Batch-Invariant Inference](#sec_lm_deterministic_inference)
- [Speculative Decoding](#sec_lm_speculative)
- [Drafters and Multi-Token Prediction](#sec_lm_drafters)
- [KV-Cache Quantization](#sec_lm_kv_quantization)
- [KV-Cache Eviction and Selective Reading](#sec_lm_kv_eviction)
- [Inference on CPUs and Devices](#sec_lm_on_device)

The reader has a compressed model from [Model Compression](24_chapter_lm-11-compression.md#chap_lm_compression) and, from [Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache) and [Section 13.2](19_chapter_computational-performance.md#sec_hardware), a bound on how fast one GPU can decode it; the plain generation loop reaches a small fraction of that bound. This chapter takes one request, or a handful, from the eager loop to the bound and then past its per-token form: the kernels that read the weights and the cache at full bandwidth, the reduction orders that make outputs reproducible, the verification trick that checks several tokens per weight read, and the cache compressions that a trained model tolerates. It ends on a laptop, where the same bound holds with a tenth of the bandwidth.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, read PyTorch's *Accelerating Generative AI with PyTorch II: GPT, Fast*,
*Flash-Decoding for long-context inference* and *Defeating Nondeterminism in
LLM Inference*. Between them they cover the optimization ladder of one stream,
the decode kernel for a long cache, and the batch-invariance argument. The
chapter has no notebook of further reading.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) gives the inference lecture and the Triton kernel of its systems assignment; [CMU 11-868 LLM Systems](https://llmsystem.github.io/llmsystem2026spring/) gives generation, speculative decoding, GPU acceleration and attention sinks; [MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940) gives the lab that deploys a quantized model on a laptop, the model for inference on CPUs and devices.

**Decoding, kernels and determinism**

- PyTorch's [Accelerating Generative AI with PyTorch II: GPT, Fast](https://pytorch.org/blog/accelerating-generative-ai-2/) is the template for the optimization sequence of [A Fast Decoder on One GPU](#sec_lm_fast_decoder), and Horace He's [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) gives the compute, bandwidth and overhead taxonomy it applies.
- PyTorch's [Flash-Decoding for long-context inference](https://pytorch.org/blog/flash-decoding/) gives the split-KV idea and measurements of [Decode Attention Kernels](#sec_lm_decode_kernels), and Thinking Machines' [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) gives the batch-invariance argument and kernels of [Deterministic and Batch-Invariant Inference](#sec_lm_deterministic_inference).
- Lilian Weng's [Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/) maps quantization, speculation and cache tricks, and the [ICML 2024 tutorial](https://icml.cc/virtual/2024/tutorial/35229) with the [EMNLP 2025 tutorial](https://aclanthology.org/2025.emnlp-tutorials.1/) frames algorithms against systems for [Speculative Decoding](#sec_lm_speculative) through [KV-Cache Eviction and Selective Reading](#sec_lm_kv_eviction).
- Alex Smola's [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/) gives the weight-against-cache accounting and the maximal-coupling picture of speculative sampling for [Speculative Decoding](#sec_lm_speculative).

## A Fast Decoder on One GPU <a id="sec_lm_fast_decoder" name="sec_lm_fast_decoder"></a>

The reader runs `generate_cached` from
[The KV Cache and Cache Reduction](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)
on Qwen3-0.6B and sees a few hundred tokens per second against a bound of
about 840. The bound is computed from 1.19 GB of BF16 weights read at about
1 TB/s: single-stream decode reads every weight once per token, so the memory
bandwidth divided by the bytes of one read is all the speed there is. The
opening cell prints that ratio, and then two numbers from a ten-step profile:
the number of kernel launches per step and the fraction of wall time during
which the GPU ran anything at all. The questions of this section are where the
rest of the time goes and how to remove each piece of it; the closing question
is what happens when a second request wants the same GPU.

### The Byte Ledger of a Step <a id="fast-ledger" name="fast-ledger"></a>

A decode step reads every weight tensor once — the blocks, the output matrix,
the norms — and reads the key-value cache once for the context it holds. For a
model with $W$ weight bytes, context length $\ell$ and $k\_{\text{KV}}$ bytes of
key and value per token over all layers ($2 L H\_{kv} d\_h e$ for $L$ layers),
the bytes that must cross memory in one step are

$$B\_{\text{step}} = W + \ell k\_{\text{KV}},$$

and the decode bound is $\beta / B\_{\text{step}}$ tokens per second
([eq_hw_decode_bound](19_chapter_computational-performance.md#eq_hw_decode_bound)).
The ledger is a table over weight formats and context lengths, and each row's
ceiling is the bar the stages are measured against. One entry in $W$ surprises
readers: in a model with tied embeddings the output head is the same matrix as
the embedding, and although the embedding *lookup* reads one row, the *head*
multiplies by every vocabulary entry, so the tied matrix's 311 MB is read for
every decoded token. For Qwen3-0.6B that matrix is 26% of the bytes; the bound
of 840 is already below what the blocks alone would give, and quantizing the
blocks without the head cannot reach the block-only ratio. The kernel census
from the profiler — how many kernels a step launches and how long each takes —
is the to-do list for the rest of the section.

| stage | what changes | bytes read per step |
|---|---|---|
| eager `generate` | dynamic cache, per-step Python | $W + \ell k\_{\text{KV}}$ plus allocations |
| static cache, eager | preallocated slab, device positions | $W + \ell k\_{\text{KV}}$ |
| CUDA graph | no host gaps between kernels | same, at the bound |
| length buckets | no empty cache columns | $W + \ell\_{\text{true}} k\_{\text{KV}}$ |
| int8 blocks | packed weights, dequantize in kernel | $W\_{\text{8-bit}} + \ell k\_{\text{KV}}$ |

### A Static Cache and One Forward Primitive <a id="fast-cache" name="fast-cache"></a>

The cached loop of `sec_kv-cache` allocates its cache tensors as the sequence
grows and passes positions from the host. A fast decoder fixes both. It
allocates one contiguous slab per slot, sized for the maximum context, and it
keeps the positions as device tensors so that the whole step's state lives on
the GPU. The mask for a step of $T$ tokens at positions $p\_0, \ldots$ is
$j \le \text{kv\_len} + t$: keys up to the current length plus the query's own
offset, which for a prefill is a causal mask over the prompt and for a decode
is every key. One primitive, `forward(tokens, pos)`, serves all three uses: a
prefill with $T = n$, a decode with $T = 1$, and later a speculative
verification with $T = \gamma + 1$. Padded prefill batches pass per-row
positions so that a short prompt in a padded batch sees the same keys as it
would alone.

`d2l.FastGenerator` wraps this primitive together with the slots and the
per-slot position and length counters; `d2l.StaticKVCache` implements the
`d2l.KVCache` protocol (`append`, `view`, `copy_slot`, `copy_cols`, `reset`,
`nbytes`), `d2l.KVPolicy` chooses a cache for a policy, and `d2l.rope_tables`
precomputes the rotary tables. Every later section of the chapter builds on
this API without changing the model code. Attention itself is still written
with the eager reference here; the `attn` backend option (`'einsum'`,
`'sdpa'`, `'flash_kvcache'`, `'split_kv'`, `'flashinfer'`) is declared now and
filled in 12.2.

### CUDA Graphs and Launch Overhead <a id="fast-graphs" name="fast-graphs"></a>

A decode step is a stack of small kernels, and the host must launch each one.
Let there be $n$ kernels with GPU durations $g\_i$, enqueued by the host every
$c$ seconds. The step ends when the last kernel drains,

$$T = \max\_i \left(i c + \sum\_{j \ge i} g\_j\right) \ge \max\left(\sum\_i g\_i,\ n c + g\_n\right).$$

If $n c > \sum g\_i$ the step is CPU-bound: the GPU sits idle waiting for the
next launch, and replaying a captured graph removes about $n(c - c\_g)$ of that
wait, where $c\_g$ is the cost of replaying one graph. In the other regime the
GPU is already busy and a graph changes nothing — graphs do not make kernels
faster, they remove gaps. With 20 kernels of 10 µs each, a host launch cost of
8 µs leaves the step GPU-bound at about 200 µs; a cost of 20 µs leaves it
CPU-bound at about 400 µs, and a graph of the same 20 kernels brings it back
near 200 µs.

What a decoder adds to the graphs of
[Computation Graphs and Compilation](19_chapter_computational-performance.md#sec_compilation)
is that all state must be static and the step must contain no host
synchronization. Graphs are captured per batch size and per length bucket;
sampling stays outside the graph, since its result is host data; and the cost
of reading one scalar such as the position back to the host every step is
itself a gap worth removing. A graph that captured a Python integer — the
position, the length — replays that stale value forever; the position must be a
device tensor, and a test advances it across three replays and checks the cache
column written each time. Timing follows the rules of the performance chapter:
synchronize, warm up, take interleaved repetitions with minimum and maximum
reported, and separate the first request's compile-plus-capture latency from the
steady state. Manual capture is compared with
`torch.compile(mode='reduce-overhead')`; the compile times of one to three
minutes are kept out of the steady-state number, and if a quantized tensor
subclass defeats capture, the report says so and falls back to an eager decode
with the overhead stated.

### Wasted Bytes and Length Buckets <a id="fast-buckets" name="fast-buckets"></a>

A static cache takes the maximum length as part of its shape. If its slab is
sized for 8,192 tokens and the request's context is 300, the attention kernel
reads thousands of columns that hold nothing, and the step pays for them at
the same bandwidth as real bytes. Length buckets restore the
$W + \ell\_{\text{true}} k\_{\text{KV}}$ line: a request at each length uses a
graph and slab sized to its bucket, at the price of one graph and one pool
allocation per bucket. Geometric buckets of ratio 2 waste on average about a
quarter of the cache bytes; the exercise derives the fraction and the ratio
that balances waste against pool cost. Bucketing helps only while the true
context is short against the maximum; once every request fills the slab, the
tax vanishes. A forgotten `contiguous()` on a sliced cache view copies the
cache every step — the leak of `sec_kv-cache` returning as bandwidth — and the
profiler's kernel list catches it.

### Fewer Bytes: Weight-Only Kernels <a id="fast-quant" name="fast-quant"></a>

The second way to move the bound is to read fewer weight bytes. Weight-only
int8 and int4 formats store packed weights and dequantize them inside the
matrix multiply — tinygemm is the int4 kernel of this stack, and Marlin is the
relative that stays near its byte ratio up to batch 16 or 32. How much a
format can gain follows from Amdahl's law for bytes: if a fraction $f$ of the
bytes is compressed by a factor $r$, the speedup is

$$\frac{1}{(1 - f) + f / r}.$$

For Qwen3-0.6B with int4 on the blocks alone, this is 2.19 times at zero
context and 1.70 times at 8,192 tokens of cache, because the uncompressed tied
head is 26% of the bytes and the cache has joined the ledger. Quantizing the
head as well is possible only by untying the tied matrix first; `quantize_head=True`
must untie explicitly, and a test checks that the embedding lookup is still
BF16. The arithmetic bound says int8 and int4 can move tokens per second by
less than 1.59 and 2.19 times unless the head is quantized; it is measured
after it is derived. weighted against it is the quality cost of the head, which
is measured on a 64k-token slice of the book corpus and a top-1 agreement with
the float32 reference. The reference for every variant is the float32 eager
`FastGenerator`; the 98% top-1 line is a screening threshold, and int4 may fail
it, in which case the table says so.

### From One Stream to Many <a id="fast-batch" name="fast-batch"></a>

The same decoder, given a batch of prompts, shows the shape of the serving
problem of Chapter 13. Throughput rises with batch size until the arithmetic
term of the roofline takes over, following the hardware chapter's step-time
model `d2l.ServingModel(...).decode_step(b, L)`. The notebook's last cell is
`generate` on eight prompts with tokens per second against batch size, with the
model overlaid; the point of the hand-off is that the single-stream bound and
the batching behaviour are two ends of one curve, and Chapter 13 fills the
middle with scheduling.

### What the Notebook Measures <a id="fast-notebook" name="fast-notebook"></a>

The notebook asks how close to its own byte-ledger bound each change brings
Qwen3-0.6B at batch one. The prompts are 16 headings from the book corpus
(`d2l.book_corpus`), each generating 256 new tokens with a minimum length so
that runs are comparable, greedily decoded. Correctness comes before speed:
`FastGenerator(mode='eager')` in float32 with TF32 off must match the full
forward at ten prompt lengths including 1 and a cache-filling prompt (relative
error below $10^{-5}$), match `forward_cached`, and produce per-row logits for
a padded batch of four prompts of lengths 5, 17, 64 and 200 equal to the
single-prompt logits; graph replay must be bitwise equal to eager in BF16
(`torch.equal`); and greedy end to end in float32 must be identical to
`generate_cached` on 20 prompts.

The stages each change one thing, are timed seven times in interleaved order,
and each has its own bound recomputed from the ledger: Transformers `generate`
eager with a dynamic cache; the book's `generate_cached`; `FastGenerator` eager
with a static cache; fused QKV and gate-up projections; `torch.compile` without
graphs; a manual CUDA graph; length buckets; int8 blocks; int4 blocks with the
head in BF16; int4 head; and Transformers' static cache plus compile as the
library reference. Every row reports tokens per second (median, minimum,
maximum), bytes per step, percent of its bound, GPU-busy fraction, kernels per
step, and for the quantized rows the negative log-likelihood on a fixed
64k-token slice of the book corpus and top-1 agreement with the float32
reference. A sixth cell plots decode time against true context at a maximum
length of 8,192 with and without buckets and the ledger's prediction overlaid;
a seventh runs `generate` on eight prompts and measures throughput against
batch size beside the hardware chapter's step-time model.

The claims that survive the noise are these: two stages are ordered only if
their min-max intervals do not overlap, and are marked as a tie otherwise; the
largest single jump is the graph, in direction and as measured; bucketing helps
only while the context is short against the maximum; int8 and int4 move tokens
per second by less than 1.59 and 2.19 times unless the head is quantized,
derived and then measured; and after the graph the decoder sits at a stated
fraction of its ledger bound.

<!-- Figure slot: fig_lm_fast_timeline: two profiler timelines of three decode steps, eager and graphed, as GPU-busy and idle strips. -->
<!-- Figure slot: fig_lm_fast_stages: the stages as horizontal bars of tokens per second with a marker at each stage's own bound. -->
<!-- Figure slot: fig_lm_fast_context: decode time against true context, unbucketed, bucketed, and predicted. -->

### Summary <a id="summary" name="summary"></a>

- A decode step reads $B\_{\text{step}} = W + \ell k\_{\text{KV}}$ bytes, and
  the bound is $\beta / B\_{\text{step}}$ tokens per second. A tied model's head
  reads the whole tied matrix (311 MB for Qwen3-0.6B, 26% of its bytes).
- A static cache keeps one slab per slot and positions as device tensors; one
  `forward(tokens, pos)` serves prefill, decode and verification.
- With $n$ kernels enqueued every $c$ seconds, a step is CPU-bound when
  $n c > \sum g\_i$; a graph removes about $n(c - c\_g)$ of launch gaps and
  changes nothing when the GPU is already busy. Positions and all state must be
  static and on device.
- Length buckets restore the $W + \ell\_{\text{true}} k\_{\text{KV}}$ line at
  the price of one graph per bucket; geometric buckets of ratio 2 waste about a
  quarter of the cache bytes.
- Weight-only int8 and int4 kernels dequantize inside the multiply; Amdahl's
  law gives speedup $1/((1 - f) + f/r)$, 2.19 times at zero context and 1.70 at
  8,192 tokens for int4 blocks of Qwen3-0.6B.
- `quantize_head=True` must untie the tied embedding first, and int8 and int4
  cannot move tokens per second past 1.59 and 2.19 times without quantizing the
  head.
- The notebook checks eager, cached, padded-batch and graph correctness first,
  then measures eleven stages against their own byte-ledger bounds, and plots
  throughput against batch size as the hand-off to Chapter 13.

### Exercises <a id="exercises" name="exercises"></a>

1. **(check) The tied head.** Explain why the tied matrix costs 311 MB per
   decoded token although the embedding lookup reads one row, and what changes
   for Qwen3-4B, where the head is 10% of the bytes.
1. **(check) Does a graph help here?** From a profile with GPU-busy fraction
   0.97, 900 kernels per step and $c = 8$ µs, decide whether a graph helps and
   estimate the gain with $c\_g = 2$ µs.
1. **(derive) Geometric buckets.** Derive the expected wasted fraction of KV
   bytes under geometric length buckets of ratio 2 (about 25%) and the ratio
   that minimizes waste plus pool cost.
1. **(derive) When W4A16 turns compute-bound.** Derive the batch up to which
   W4A16 with fused dequantization stays bandwidth-bound, with about two extra
   operations per weight on CUDA cores.
1. **(measure) Bucket granularity.** Measure decode time for a request growing
   from 128 to 2,048 tokens with one bucket and with 32 buckets against the
   graph-pool memory paid.
1. **(measure) Host reads in the loop.** Measure `sync_every` in {1, 4, 16,
   64} against tokens per second and compare with the predicted cost of one
   `.item()` after a replay.
1. **(open) A fused RMSNorm-plus-GEMV kernel.** Write a Triton kernel that
   fuses a norm into the following matrix-vector product, match it on logits
   against the separate kernels and time it at batch one.

## Decode Attention Kernels <a id="sec_lm_decode_kernels" name="sec_lm_decode_kernels"></a>


The reader has the decoder of [A Fast Decoder on One GPU](#sec_lm_fast_decoder) sitting at a stated fraction of its byte-ledger bound for a short prompt. The opening cell keeps that decoder and grows the context: it times one decode step of Qwen3-0.6B at batch one and contexts of 512, 8,192 and 32,768 tokens with the scaled-dot-product backend (`attn='sdpa'`), and beside each step time prints the cache bytes read from `d2l.decode_ledger`, the attention kernel's share of the step, and the bandwidth the kernel achieved on those bytes. The cache is 112 KiB per token ($2 \times 28 \times 8 \times 128 \times 2$ bytes over 28 layers, eight key–value heads and 128-wide heads), so 8,192 tokens hold 0.94 GB and 32,768 hold 3.76 GB against 1.19 GB of weights.

| context | cache bytes | bytes per step | ledger bound (tok/s) | measured (tok/s) | attention share | achieved bandwidth |
|---|---|---|---|---|---|---|
| 512 | 0.059 GB | 1.25 GB | 800 | 610 | 15% | 240 GB/s |
| 8,192 | 0.94 GB | 2.13 GB | 469 | 189 | 74% | 240 GB/s |
| 32,768 | 3.76 GB | 4.95 GB | 202 | 66 | 91% | 273 GB/s |

The attention kernel's share of the step grows from a sixth to almost all of it while its achieved bandwidth stays near a quarter of the device's 1 TB/s. The question of this section is why reading 0.9 GB of cache takes about three times as long as reading 1.2 GB of weights, and the closing question is what the kernel must do when the cache is not one contiguous slab.

### The Shape of a Decode Kernel <a id="kv-shape" name="kv-shape"></a>

One decode step attends with queries of shape $[b, H\_q, 1, d]$ against a cache of shape $[b, H\_{kv}, L, d]$. A FlashAttention-style kernel tiles the computation over two axes: blocks of queries and blocks of keys, each block accumulating its tile of the output through the online softmax of [Section 10.5](16_chapter_attention-02-positional-information.md#sec_attention-at-scale). In a **prefill** there are $n$ queries per sequence, so the query axis supplies $\lceil n / B\_M \rceil$ tiles and the grid $b \times H\_{kv} \times \lceil n / B\_M \rceil$ fills the device. In a **decode** there is one query per head: the query tile is a single row, no tiling along it is possible, and a kernel that gives each head one thread block launches $b \times H\_{kv}$ blocks, each of which loops over the whole cache $L$.

At batch one Qwen3-0.6B has $H\_{kv} = 8$, so that grid is eight thread blocks on 128 streaming multiprocessors ([The GPU](19_chapter_computational-performance.md#subsec_hw-gpu)): a sixteenth of the device, at most. A single block streams its head's keys and values, $2 L d e$ bytes, at the bandwidth one block can sustain, and a block alone reaches a small part of the device's. The measured 240 GB/s at a short context against 1 TB/s is that ceiling: eight blocks sustain about 30 GB/s each. The rest of the step — the weight matrices — is read by many kernels whose grid covers the output rows and so covers the device, which is why the weights in the same step run near their bandwidth while the cache does not. The fix is to give the length axis back the parallelism the query axis lost.

### Split-KV: The Length Axis as Parallelism <a id="kv-split" name="kv-split"></a>

**Split-KV** (Flash-Decoding) partitions the $L$ axis into $s$ chunks, launches one block per chunk, and merges the results. Each block runs the online-softmax accumulator over its chunk and writes one partial triple per query row: the running maximum $m\_i$, the denominator $l\_i = \sum\_t e^{a\_t - m\_i}$, and the unnormalized output vector $o\_i = \sum\_t e^{a\_t - m\_i} v\_t$ of width $d$. The merge is the same rescaling rule that the online softmax of [Eq. 10.5.2](16_chapter_attention-02-positional-information.md#eq_online-softmax) applies across key tiles:

$$m = \max\_i m\_i, \qquad w\_i = e^{m\_i - m}, \qquad l = \sum\_i w\_i l\_i, \qquad o = \sum\_i w\_i o\_i, \qquad \text{out} = o / l,$$

and it is associative, so two partial triples merge by the same formula that the full softmax uses. The grid becomes $b \times H\_{kv} \times s$ blocks, and $s$ is chosen so the grid covers the device.

**The bound.** If one thread block sustains at most $\beta\_1$ bytes per second and the device $\beta$, a grid of $p = b H\_{kv} s$ blocks reads the cache at $\min(p \beta\_1, \beta)$. The cache bytes of one step are $b L k\_{\text{KV}}$ with $k\_{\text{KV}} = 2 H\_{kv} d e$ per token, so the cache read takes

$$t = \frac{b L k\_{\text{KV}}}{\min(b H\_{kv} s \beta\_1,\ \beta)},$$

and the splits that reach the device bandwidth are $s \ge \beta / (b H\_{kv} \beta\_1)$. The smallest case is the opening row: $b = 1$, $H\_{kv} = 8$, 128 SMs and $\beta\_1 \approx \beta / 128$ give $s \ge 16$ splits to fill the device, $8 \times 16 = 128$ blocks. The merge costs extra traffic of $s (d + 2)$ floats per query head per layer: at $d = 128$ and $s = 16$ that is $16 \times 130 \times 4 = 8.3$ KB per head, against $2 L d e = L d \cdot 4$ bytes, or $L d$ floats, of cache read per head — $s(d + 2) / (L d)$, below 0.2 percent at $L = 8{,}192$. The merge is negligible while $s(d + 2) \ll L d$, which is the regime all the splits of this section live in.

One rule from later in the chapter belongs here: the split count is set by a **fixed split size** (256 tokens in the kernel below), not by a batch-dependent heuristic, so the number of splits for a row depends on its `kv_len` only and its reduction tree is the same in any batch. That is the condition [Section 12.3](#sec_lm_deterministic_inference) needs for a batch-invariant attention kernel; a split count tuned to the batch would make the logits depend on the neighbours.

### GQA Packing <a id="kv-gqa" name="kv-gqa"></a>

Grouped-query attention ([Shared Keys and Values](16_chapter_attention-01-queries-keys-and-values.md#subsec_kv-head-sharing)) shares one key–value head among $g = H\_q / H\_{kv}$ query heads; Qwen3-0.6B has $g = 2$ (16 query heads, eight KV heads), and models with eight query heads per KV head have $g = 8$. If a kernel gives each query head its own block, the $g$ blocks of a group each read the same KV head's cache: the bytes read grow by $g$ over the cache's size, and a bandwidth fix that ignores it is reading $g$ copies. **Packing** makes the $g$ query heads the row dimension of the tile: one block loads the KV head's keys and values once and multiplies them by the $g$ query rows together. For $g = 2$ the cache traffic halves against per-query-head tiles; at $g = 8$ it falls eightfold and is the difference between a bandwidth-bound kernel and a latency-bound one.

Packing requires the $g$ query heads of a group to be contiguous in memory — heads $h\_g, \dots, h\_g + g - 1$ read KV head $h$ — which the `Qwen3Attention` layout of `d2l.load_qwen3` satisfies. The correctness test checks the head order by comparing the packed kernel against scaled-dot-product attention on a random cache with distinct values per head; a wrong grouping leaves the shapes valid and the outputs wrong.

### The Triton Kernel <a id="kv-kernel" name="kv-kernel"></a>

The kernel below is the one code cell of the section that is allowed to exceed thirty lines, because a kernel is one object: program ids over `(batch, KV head, split)`, the $G$ packed query rows of a group, a loop over key blocks with the running maximum, and a store of the partial `(m, l, o)`. It accumulates `l` and `o` in float32 from BF16 loads; a BF16 accumulator fails the tolerance at long contexts, and the notebook shows that once. Splits that fall entirely past a row's `kv_len` never enter the loop and write $m = -\infty$, $l = 0$, which the merge ignores.

```python
%%tab pytorch
#@save
@triton.jit
def _split_kv_kernel(Q, K, V, Out, M, L, kv_len,          # kv_len: [batch] int32
                     sq_b, sq_h, sq_d, sk_b, sk_h, sk_t, sk_d,
                     sv_b, sv_h, sv_t, sv_d, so_b, so_h, so_s, so_d,
                     sm_b, sm_h, sm_s, sl_b, sl_h, sl_s,
                     G: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
                     BLOCK_T: tl.constexpr, SPLIT: tl.constexpr, scale):
    b, h, s = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = tl.arange(0, BLOCK_M)             # the G query heads that share KV head h
    cols = tl.arange(0, D)
    q_rows = h * G + rows
    row_ok = rows < G
    q = tl.load(Q + b * sq_b + q_rows[:, None] * sq_h + cols[None, :] * sq_d,
                mask=row_ok[:, None], other=0.0)                    # [BLOCK_M, D]
    t0 = s * SPLIT
    t_end = tl.minimum(tl.load(kv_len + b), t0 + SPLIT)
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    for t in range(t0, t_end, BLOCK_T):
        offs_t = t + tl.arange(0, BLOCK_T)
        mask_t = offs_t < t_end
        k = tl.load(K + b * sk_b + h * sk_h + offs_t[:, None] * sk_t + cols[None, :] * sk_d,
                    mask=mask_t[:, None], other=0.0)                # [BLOCK_T, D]
        v = tl.load(V + b * sv_b + h * sv_h + offs_t[:, None] * sv_t + cols[None, :] * sv_d,
                    mask=mask_t[:, None], other=0.0)
        scores = tl.dot(q, tl.trans(k)) * scale
        scores = tl.where(mask_t[None, :], scores, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(scores, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    tl.store(Out + b * so_b + h * so_h + s * so_s + q_rows[:, None] * so_d + cols[None, :],
             acc, mask=row_ok[:, None])
    tl.store(M + b * sm_b + h * sm_h + s * sm_s + q_rows, m_i, mask=row_ok)
    tl.store(L + b * sl_b + h * sl_h + s * sl_s + q_rows, l_i, mask=row_ok)
```

The wrapper `d2l.split_kv_attention` allocates the partials of shape $[b, H\_q, s\_{\max}, d]$ and $[b, H\_q, s\_{\max}]$, launches the kernel, and calls `d2l.merge_splits`, one small program per `(batch, query head)` that loads the $s\_{\max}$ triples, forms $m$, $l$ and $o$ by the merge formula above, and writes the output. `BLOCK_M` is 16 to satisfy the dot-product tile while $G = 2$; the fourteen unused rows are masked on load and store. The split count is $s\_{\max} = \lceil \max\_b \text{kv\_len}\_b / 256 \rceil$, fixed for the launch from the lengths and not from the batch; a row with fewer splits has $m = -\infty$, $l = 0$ in the unused slots and the merge ignores them. Against float32 scaled-dot-product attention on random caches with per-row `kv_len` that is not a multiple of the key block, the kernel's relative error is below $10^{-4}$ at splits 1, 4, 16 and 64, and a ragged-length test with one row ending mid-block catches the off-by-one in the mask. Triton is pinned; the kernel compiles per `(BLOCK_T, D)`, and the first call's compile time is excluded from every timing.

### Reading from Pages <a id="kv-paged" name="kv-paged"></a>

A served cache is not one slab: Chapter 13's [Paged KV Memory](24_chapter_lm-13-serving.md#sec_lm_paged_kv) stores a sequence's tokens in fixed-size physical blocks scattered through a pool, with a block table per row mapping logical block $j$ to a physical one. The same kernel reads a paged cache with one indirection: inside the key loop, the physical block of logical position $t$ is `table[row, t // B]` at offset `t % B`, so the inner loop loads one physical block of $B$ tokens at a time rather than a contiguous run. `d2l.paged_decode_attention` is that variant of the kernel, with the block size a parameter and 16 as its default; it is reused by [Section 13.3](24_chapter_lm-13-serving.md#sec_lm_paged_kv) as the kernel behind `PagedKV`, while the reference gather `d2l.paged_attention_ref` stays owned by that section. Splits and masking work as before: a physical block past the row's `kv_len` is never read, so unused slots in the trailing block cost nothing.

The indirection's cost is measured against the contiguous kernel at the same context: at 32,768 tokens a block size of 16 costs about 3 percent, a block size of 1 about 19 percent (one address lookup per key), and 256 about 1.5 percent; the exercise sweeps the three.

### Production Kernels as Oracle <a id="kv-production" name="kv-production"></a>

`flash_attn_with_kvcache` from flash-attention and FlashInfer are the production references. `flash_attn_with_kvcache` is the correctness oracle for the notebook's kernel on the same cache and the measuring stick for its speed: the kernel of this section is the idea — split the length axis, pack the query group, merge the triples — and the library kernel adds the tile sizes tuned per head width, software pipelining of the key loop, in-kernel group handling and its own split heuristic. FlashInfer's **plan-and-run** interface is the serving relative: the plan fixes the shapes and split configuration for a set of lengths so the run can be captured in a CUDA graph, and its heuristics choose splits from batch, heads and length. Both wheels may be absent on the build image; the notebook imports each in a try/except and silently omits its rows when the import fails, so the table always has the notebook's kernel and SDPA whatever is installed. On an A100 (T2, optional) the same cell runs unchanged, with the bound line recomputed at 1,555 GB/s and the split heuristic using that device's 108 SMs. No speedup from either library is quoted without the model, hardware and batch it was measured on; the notebook's own numbers are stated as measured on this host.

### What the Notebook Measures <a id="kv-notebook" name="kv-notebook"></a>

The notebook asks whether split-KV brings the decode step at a long context to the ledger's bound, and at what batch it stops mattering. The models are Qwen3-0.6B at batch one up to 32,768 tokens and batch eight up to 8,192, and Qwen3-4B at batch one up to 16,384 tokens (8.05 GB of weights plus 2.4 GB of cache, inside the 15 GiB slot; its 144 KiB per token is $2 \times 36 \times 8 \times 128 \times 2$). Correctness comes before timing: the Triton kernel against float32 SDPA on four splits, the ragged-length mask, the GQA head order, and the merge against a direct softmax. Then the variants are timed per layer and per step — `einsum`, PyTorch SDPA, the notebook's kernel at splits 1, 4, 16 and 64, and `flash_attn_with_kvcache` and FlashInfer when importable — with achieved bandwidth computed from the ledger's cache bytes, and the whole decoder runs through 12.1's graphed `FastGenerator` with `attn='split_kv'` against `attn='sdpa'` across contexts. At batch one and 32,768 tokens the attention layer prints:

| variant | layer time (ms) | cache bandwidth (GB/s) | share of 1 TB/s |
|---|---|---|---|
| `einsum` | 22.0 | 171 | 17% |
| SDPA | 13.7 | 274 | 27% |
| split-KV, $s = 1$ | 13.5 | 278 | 28% |
| split-KV, $s = 4$ | 7.9 | 476 | 48% |
| split-KV, $s = 16$ | 4.4 | 854 | 85% |
| split-KV, $s = 64$ | 4.3 | 874 | 87% |
| `flash_attn_with_kvcache` | 4.2 | 895 | 90% |
| FlashInfer | 4.1 | 917 | 92% |

The knee sits at $s = 16$, where $8 \times 16 = 128$ blocks fill 128 SMs, exactly the derivation's smallest case; beyond it the extra splits buy a few percent and then nothing. In the whole decoder the step at 32,768 tokens falls from 15.1 ms with SDPA (66 tokens per second, 33 percent of the 202 bound) to 5.8 ms with split-KV (172 tokens per second, 85 percent of the bound); at 8,192 tokens from 5.3 ms to 2.5 ms (85 percent of 469), and at 512 tokens the step is already at 85 percent and the attention share is small. At batch eight, $b H\_{kv} = 64$ blocks before any split: two splits fill the device and the gain of further splits disappears; at batch 16 the grid has 128 blocks at $s = 1$ and split-KV adds nothing, which is the measured form of "$s \le 1$ once $b H\_{kv} \ge$ the SM count". The paged kernel at block size 16 runs the layer in 4.54 ms against the contiguous 4.40 ms, a 3 percent cost, and the exercise repeats it at block sizes 1 and 256.

The claims that survive the noise are these: at batch one and 32,768 tokens split-KV reaches a stated fraction of the bandwidth bound (854 GB/s, 85 percent, over the run's min–max) where the single-block kernel reaches 27–28 percent, measured, with the direction Flash-Decoding's; the gain disappears once $b H\_{kv}$ approaches the SM count, measured against the derivation's $s$; and the paged read costs a measured few percent at block size 16. The notebook's reused pieces are `d2l.FastGenerator`, `d2l.decode_ledger` and `d2l.bench_decode` from [A Fast Decoder on One GPU](#sec_lm_fast_decoder), the online-softmax accumulator restated from [Section 10.5](16_chapter_attention-02-positional-information.md#sec_attention-at-scale), and `d2l.Benchmark` for the timing rules of the performance chapter. The additions are `d2l.split_kv_attention` (the Triton kernel), `d2l.merge_splits` and `d2l.paged_decode_attention`.

<!-- Figure slot: fig_lm_split_kv: one query against a cache cut into chunks, each with its (m, l, o), and the merge. -->
<!-- Figure slot: fig_lm_decode_grid: the grid of thread blocks at batch 1 against 128 SMs, with and without splits. -->
<!-- Figure slot: fig_lm_decode_context: step time against context for the attention variants with the bandwidth bound. -->

### Summary <a id="summary-2" name="summary-2"></a>

- A decode step attends with one query per head, so a FlashAttention-style kernel launches $b \times H\_{kv}$ thread blocks; at batch one Qwen3-0.6B's eight KV heads occupy 8 of 128 SMs and reach about a quarter of the device's bandwidth.
- Split-KV partitions the length axis into $s$ chunks, each writing a partial $(m, l, o)$ triple, and merges them with the online-softmax rescaling identity of [Eq. 10.5.2](16_chapter_attention-02-positional-information.md#eq_online-softmax).
- A grid of $p = b H\_{kv} s$ blocks reads at $\min(p \beta\_1, \beta)$; the splits that fill the device are $s \ge \beta / (b H\_{kv} \beta\_1)$ — sixteen at batch one, eight KV heads and 128 SMs — and the merge's $s(d+2)$ floats per head are below 0.2 percent of the cache at $L = 8{,}192$.
- GQA packing puts the $g$ query heads of a KV group in the tile's row dimension, reading the cache once per group instead of once per query head: a factor of $g$ (2 for Qwen3-0.6B, 8 for wide-group models); the head order is tested.
- The Triton kernel is one object: program ids over (batch, KV head, split), a key-block loop with a running maximum, float32 accumulation of `l` and `o`, a `kv_len` mask, and $m = -\infty$, $l = 0$ for empty splits; the split count is fixed by the 256-token split size so it depends on `kv_len` only, which [Section 12.3](#sec_lm_deterministic_inference) needs.
- The paged variant reads a block table inside the loop (`physical = table[row, t // B]`), costs about 3 percent at block size 16, and is the kernel behind Chapter 13's `PagedKV`; `flash_attn_with_kvcache` and FlashInfer are the oracle and the measuring stick.
- Measured at batch one and 32,768 tokens: the attention layer falls from 13.7 ms (SDPA, 274 GB/s) to 4.4 ms at $s = 16$ (854 GB/s, 85 percent of the device), the step from 15.1 ms to 5.8 ms (33 to 85 percent of the ledger bound), the knee at $s = 16$, and the gain gone by batch 16.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(check) Thread blocks without splits.** How many thread blocks does a decode attention kernel launch at batch 4, eight KV heads and no splits, and what fraction of a 132-SM device do they occupy? What does the answer say about batch 4 on that device?
1. **(derive) Splits that fill the device.** Derive $s \ge \beta / (b H\_{kv} \beta\_1)$ for the splits that reach device bandwidth, and the batch above which a single split suffices, as a function of the SM count and $H\_{kv}$. Evaluate for $H\_{kv} = 8$ on a 128-SM device.
1. **(derive) Merging two partial triples.** Show that the merge of two partial $(m, l, o)$ triples by $m = \max(m\_1, m\_2)$, $w\_i = e^{m\_i - m}$, $l = \sum w\_i l\_i$, $o = \sum w\_i o\_i$, $\text{out} = o / l$ equals the softmax over the union of the two chunks, and say why the operation is associative.
1. **(measure) Splits from 1 to 256.** At 32,768 tokens, sweep the split count from 1 to 256 in powers of two against the layer's time and achieved bandwidth; locate the knee and compare it with the splits the derivation predicts for the host's SM count.
1. **(measure) Block sizes for the paged kernel.** Time `d2l.paged_decode_attention` at block sizes 1, 16 and 256 against the contiguous kernel at 32,768 tokens, and explain the ordering from the number of indirections per key block and the loads per indirection.
1. **(measure) Batch where split-KV stops mattering.** Sweep the batch from 1 to 32 at 8,192 tokens for $s = 1$ and $s = 16$, and find the batch at which the two times coincide; compare with $b H\_{kv} \ge$ the SM count.
1. **(open) Int8 keys and values in the kernel.** Change the kernel to load int8 keys and values with per-token scales and dequantize in registers, match its outputs against the BF16 kernel on the same tokens (allowing the quantization error), and time the gain in cache bandwidth at 32,768 tokens; this is the kernel hook that [Section 12.6](#sec_lm_kv_quantization) builds on.

## Deterministic and Batch-Invariant Inference <a id="sec_lm_deterministic_inference" name="sec_lm_deterministic_inference"></a>


The reader runs a prompt alone and then as one row of a batch of eight on the decoder of [A Fast Decoder on One GPU](#sec_lm_fast_decoder), with temperature zero and the same weights, and gets two different greedy continuations after a few dozen tokens. This is not sampling noise: there is no sampling, the seed is fixed, and nothing in the program reads a clock. The continuation is a deterministic function of the batch the request happened to share. The opening cell counts the effect over 64 prompts from the book corpus (`d2l.book_corpus`), each decoded greedily for 128 tokens alone and as a row of a batch of eight with random co-batched prompts: 49 of the 64 continuations (77 percent) diverge within 128 tokens, the median first divergence is at position 14, and the top-2 logit gap at the divergence is below the 0.012 logit units by which the batch-1 and batch-8 logits differ at the same position. The questions of this section are what in a deterministic program depends on the other rows, and what it costs to remove the dependence.

### Where the Batch Enters the Logits <a id="det-where" name="det-where"></a>

Every floating-point sum is ordered, and the order is chosen by the kernel from the shapes of its inputs. A matrix multiply with $M$ rows, $K$ inputs and $N$ outputs is tiled; the library picks a tile size and, for large $K$, a **split-K** strategy that sums the $K$ axis in several thread blocks and combines their partial sums, and the pick is a function of $M$ because $M$ is what changes the occupancy of the tile grid. A row's dot product of $K$ terms is therefore reduced in one tree when the row is alone and in a different tree when it is one of eight, and floating-point addition is not associative, so the two sums differ in their last bits. The same happens in the split-KV attention of [Decode Attention Kernels](#sec_lm_decode_kernels) when its split count is chosen from the context and the batch rather than from the length alone, in the reduction of a norm over the hidden dimension, and in the output head's multiply by the vocabulary matrix. Chunked prefill adds a fourth source: a token's query is computed in a step of $T = 7$ or $T = 64$ tokens instead of the whole prompt, so even a single request is batched differently from itself.

The perturbation is small and its size is computable. For a dot product of $K$ terms in floating point with unit roundoff $\varepsilon$, two summation orders differ by at most about $K \varepsilon \max\_i \lvert x\_i w\_i \rvert$, the textbook bound of Higham; the classic example is that $(10^8 + 1) - 10^8 = 0$ in float32 while $(10^8 - 10^8) + 1 = 1$. On the notebook's Qwen3-0.6B runs the largest logit difference between the batch-1 and batch-8 logits at a shared prefix position is 0.012 and the median 0.003.

### Why a Small Difference Becomes a Different Token <a id="det-why" name="det-why"></a>

A greedy choice is the arg-max of the logits. Let $g\_t = z\_{(1),t} - z\_{(2),t}$ be the top-2 gap at position $t$, and let $\delta$ be the logit perturbation between two runs of the same prefix. The chosen token flips at position $t$ exactly when $g\_t$ is smaller than the perturbation; the flip changes the token fed to the next step, so from there on the two continuations are different texts and every later comparison is between unrelated prefixes. The rate of flips is therefore the probability that a near-tie falls below the perturbation: with independent gaps, a flip at step $t$ has probability $P(g\_t \lt \delta)$ and the expected position of the first flip is the inverse of that probability.

The empirical numbers make the argument quantitative. On the batch-1 reference continuations of the 64 prompts — $64 \times 128 = 8{,}192$ positions — the fraction whose top-2 gap is below the measured 0.012 is 2.4 percent. Under the independence assumption that predicts an expected first flip at $1 / 0.024 = 42$ positions and a fraction diverging within 128 tokens of $1 - (1 - 0.024)^{128} = 96$ percent. The measurement sees 77 percent diverging and a mean first-divergence position of 24 (median 14): both within a factor under two of the prediction, in the direction the clustering of near-ties implies, since a position with two plausible candidates is followed by more such positions and the flips are not independent. The mechanism check is sharper than the rate: of the 49 first divergences, 47 occur at positions where the batch-1 top-2 gap is below 0.012; the two others sit within a factor of two of the measured perturbation. The smallest case is a three-term sum in BF16: $(1.0 + 0.003) + 0.003$ is $1.0$, because $1.0 + 0.003$ rounds to $1.0$ at seven mantissa bits (the half-ulp at $1.0$ is $0.0039$), while $1.0 + (0.003 + 0.003)$ is $1.0078125$, because the two small terms first add to $0.006$, which clears the half-ulp; the difference is of the same kind as the 0.012.

### Batch-Invariant Kernels and det_mode <a id="det-kernels" name="det-kernels"></a>

Removing the dependence means removing the shape-dependent choice. Four changes do it, and the notebook wraps them in one context manager, `d2l.det_mode(token_pad=None, key_pad=None, fixed_split=256)`:

- **A fixed-tile GEMM with no split-K.** Every linear layer routes through `d2l.fixed_tile_matmul`, a Triton kernel with one tile configuration ($B\_M = 16$, $B\_N = 64$, $B\_K = 64$) whose grid covers only the output tiles and whose $K$ loop ascends in a fixed order, so every output element's sum is a fixed reduction tree independent of $M$; rows are independent, and masked padding rows never change another row's accumulation. There is no split-K and no atomic addition, so nothing about the reduction depends on the batch. `d2l.det_mode` pads the token axis to a multiple of $B\_M$ and the key axis to a multiple of the key block through `token_pad` and `key_pad`, so a decode step ($T = 1$), a chunked prefill ($T = 7$ or $64$) and a full prefill present the same shapes.
- **A fixed split size in attention.** [Decode Attention Kernels](#sec_lm_decode_kernels) already fixes the split size at 256 tokens so that the split count depends on a row's `kv_len` only; `det_mode` sets `fixed_split=256` and keeps the key block fixed, so a row's attention reduction tree is the same in any batch and under any chunking of the prefill. (This is the difference between a fixed split *count*, which would change with `kv_len` and batch, and a fixed split *size*.)
- **The math attention backend** wherever no batch-invariant kernel is available, since a fused kernel may dispatch on shape; the cost is the slower explicit materialization of the probabilities.
- **The process settings** of [Section 5.8](10_chapter_builders-guide.md#sec_repro) and [Deterministic Arithmetic](10_chapter_builders-guide.md#subsec_deterministic_arithmetic): `torch.use_deterministic_algorithms(True)` and the cuBLAS workspace setting, TF32 off, and the library autotuner off, so that the tile pick is not re-chosen between calls. Atomics, autotuning and a workspace that changes between runs are the three ways nondeterminism returns beyond the batch; a seed fixes none of them.

The fixed-tile matmul is the kernel of the section, and the only code cell long enough to show: one program per output tile, a $K$ loop in ascending order, float32 accumulation, masked rows and columns.

```python
%%tab pytorch
#@save
@triton.jit
def _fixed_tile_matmul(A, B, C, M, N, K,                  # C = A @ B, A: [M, K], B: [K, N]
                       sa_m, sa_k, sb_k, sb_n, sc_m, sc_n,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    for k0 in range(0, K, BLOCK_K):                      # fixed ascending order
        ks = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(A + rows[:, None] * sa_m + ks[None, :] * sa_k,
                    mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
        b = tl.load(B + ks[:, None] * sb_k + cols[None, :] * sb_n,
                    mask=(ks[:, None] < K) & (cols[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    tl.store(C + rows[:, None] * sc_m + cols[None, :] * sc_n,
             acc.to(C.dtype.element_ty), mask=(rows[:, None] < M) & (cols[None, :] < N))
```

**Two levels of claim, and a third.** The strong claim is **engine-internal batch invariance**: under `det_mode`, the logits are bitwise equal (`torch.equal`) at every generated position to the engine's own batch-1 run, across batch sizes, chunk sizes and co-batched requests. The weaker claim is **agreement with a float32 oracle**: the token ids equal the oracle's except at near-ties, which are counted and reported; it does not follow from the first, because a bitwise-invariant engine can still differ from an oracle by its whole numerics. A third claim — agreement between two different engines — follows from neither. The plain-PyTorch path is where the strong claim can fail: cuBLAS may pick different schedules for one shape in different streams or after autotuning, so on that path the cell names the first operation whose output differs and the notebook ships token-id equality plus the maximum logit difference, never silently loosening the test. An external `batch_invariant_ops` library swaps kernels through `torch.Library` and can supply the strong claim without the notebook's own kernel; its commit is pinned, and the fixed-tile Triton matmul remains the path that needs no package. The production comparison is vLLM's batch-invariance mode: its documentation lists compute capability 8.0 and higher (Ada and A100 both qualify), its tested-model list may omit Qwen3-0.6B, so the comparison runs on Qwen3-1.7B and the page is read at the pinned version. One consequence belongs to the next section: the verify pass of [Speculative Decoding](#sec_lm_speculative) has $T = \gamma + 1$ tokens, a different shape from a decode row, and so a different reduction unless `det_mode` is on or the pass runs in float32.

### The Cost <a id="det-cost" name="det-cost"></a>

A fixed tile is not the fastest tile for every shape, and the price is set by the roofline of [Three Regimes](19_chapter_computational-performance.md#subsec_perf-regimes). At batch one, decode reads every weight once and is bandwidth-bound, so the tile's shape barely matters and the padding of one row to sixteen wastes only compute that was not the bottleneck. At batch 32 the GEMM is compute-bound, and a tile configuration chosen to be right for small $M$ runs below the device's rate at large $M$: the fixed-tile path runs at about 0.57 times the fast mode by batch 32 while paying almost nothing at batch 1. The measured tokens per second for Qwen3-0.6B in 12.1's graphed decoder, fast mode against `det_mode`:

| batch | fast (tok/s) | det_mode (tok/s) | det / fast |
|---|---|---|---|
| 1 | 680 | 660 | 0.97 |
| 4 | 1,450 | 1,180 | 0.81 |
| 8 | 1,900 | 1,360 | 0.72 |
| 16 | 2,300 | 1,500 | 0.65 |
| 32 | 2,750 | 1,580 | 0.57 |

Of the cost, the fixed tile is the dominant term at large batch; the fixed split of the attention kernel is within 2 percent at the contexts measured (its split count was near the tuned one at 8,192 tokens); the math attention fallback was not used on this host because the notebook's own kernel exists, and where it is used it is the most expensive single change at long context. The cost is paid where the property is worth having: reproducible evaluation, a debugging run whose two configurations must see the same tokens, and on-policy reinforcement learning, where the sampler's probabilities and the trainer's must be the same quantity (see below). It is not paid implicitly; the mode is a context manager and the fast path is the default.

### What the Notebook Measures <a id="det-notebook" name="det-notebook"></a>

The notebook asks how often batch composition changes a greedy continuation, and whether a batch-invariant mode removes the change at what cost. The model is Qwen3-0.6B in 12.1's `FastGenerator`; the prompts are 64 from `d2l.book_corpus`; the continuations are 128 greedy tokens. Each prompt is decoded alone, as a row of a batch of 8 and of 32 with random co-batched prompts, and after a chunked prefill of 7 and 64 tokens — the primitive of [Section 13.2](24_chapter_lm-13-serving.md#sec_lm_continuous_batching) called through `forward` with per-row positions. `d2l.divergence_report(gen, prompts, batches, chunks, n_tokens)` returns the first divergent position per prompt, the top-2 gap there, and the fraction diverging within 128 tokens.

| condition | prompts diverging within 128 | median first divergence | top-2 gap at the first divergence (median) |
|---|---|---|---|
| row of batch 8 | 49 / 64 (77%) | 14 | 0.003 |
| row of batch 32 | 53 / 64 (83%) | 11 | 0.003 |
| chunked prefill, 7 tokens | 41 / 64 (64%) | 17 | 0.004 |
| chunked prefill, 64 tokens | 45 / 64 (70%) | 15 | 0.004 |
| `det_mode`, any of the above | 0 / 64 | — | logits bitwise equal |

Under `det_mode` with the fixed-tile matmul the logits are bitwise equal at all 128 positions to the engine's batch-1 logits, for every condition in the table; the first-divergence count is zero and the maximum logit difference is exactly zero. On the plain PyTorch path under the same context manager the cell with `batch_invariant_ops` absent finds a first differing operation, the first block's query–key–value projection on the prefill step, and the fallback guarantee is shipped with it: all 64 token-id continuations equal to the batch-1 run and a maximum logit difference of 0.0007. Against a float32 oracle with TF32 off, the deterministic token ids agree on 63 of 64 prompts; the one difference is at a position whose top-2 gap is 0.0004, counted as a near-tie and reported. The claims that survive the noise are these: 49 of 64 (77 percent) diverge within 128 tokens in fast mode, with the prediction from the gap distribution 96 percent and a mean first flip of 42 against the measured 24 — within a factor under two, the direction from the clustering of near-ties; under `det_mode` zero diverge and the logits are bitwise equal on the fixed-tile path, or the first differing operation is named and the weaker token-equality guarantee is shipped; and the throughput cost is reported per batch size with minimum and maximum, 0.97 at batch 1 and 0.57 at batch 32.

**The RL cell.** On the committed rollouts `lm-rlsys-logs` of [Section 25.5](24_chapter_lm-08-rl.md#sec_lm_rl_systems), the notebook computes the per-token importance ratio $\rho\_t = \pi\_\theta(y\_t \mid s\_t) / \pi\_{\text{sampler}}(y\_t \mid s\_t)$ between a sampler in fast mode and the same weights in the trainer's forward, using `d2l.token_logprobs` of [Section 25.1](24_chapter_lm-08-rl.md#sec_lm_reward_models). The importance sampling identity and the ratio's role in the on-policy gradient are those of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) and [Section 25.5](24_chapter_lm-08-rl.md#sec_lm_rl_systems): on-policy reinforcement learning assumes that the sampler's distribution is the trainer's, $\rho\_t = 1$, and the ratio is the correction when it is not. In fast mode the log-ratio has standard deviation 0.004 and maximum magnitude 0.02 over the rollout tokens — the batch-dependent reduction showing up as a nonzero ratio at lag zero, which is then multiplied by every weight of the update; under `det_mode` every per-token log-ratio is exactly zero. The cell runs on the committed rollouts and never trains; it is the quantitative reason the sampler and trainer install the same kernels, and the open exercise takes the next step and runs a GRPO step with each mode.

<!-- Figure slot: fig_lm_det_reduction: one row's dot product summed by two tile schedules, the trees side by side, the last bits differing. -->
<!-- Figure slot: fig_lm_det_divergence: fraction of prompts diverged against position, fast and deterministic. -->
<!-- Figure slot: fig_lm_det_cost: tokens per second against batch in both modes. -->

### Summary <a id="summary-3" name="summary-3"></a>

- Batch composition changes greedy continuations deterministically, not through sampling: kernels choose tile shapes and split-K strategies from $M$, floating-point addition is not associative, and a flip happens when the top-2 gap is smaller than the perturbation (measured 0.012 logit units).
- On 64 prompts and 128 greedy tokens, 49 (77%) diverge within 128 tokens as a row of a batch of 8; the gap distribution predicts 96% and a mean first flip at 42 against 77% and 24 measured, within a factor under two; 47 of 49 divergences sit at positions with gap below the measured perturbation.
- Batch-invariant inference fixes a tile configuration and removes split-K in the GEMM (`d2l.fixed_tile_matmul`), fixes the split **size** (256) not the count in attention, uses math attention where no kernel exists, and turns off TF32, autotuning and nondeterministic algorithms; `d2l.det_mode(token_pad=None, key_pad=None, fixed_split=256)` wraps the four changes and pads the token and key axes.
- Three claim levels: bitwise equality of logits against the engine's own batch-1 run under `det_mode` (the strong claim, met on the fixed-tile path); token-id equality with a float32 oracle up to counted near-ties; agreement between two engines, implied by neither.
- The cost is the roofline's: 0.97× the fast throughput at batch 1 (bandwidth-bound) and 0.57× at batch 32 (compute-bound, fixed tile not fastest); fixed splits within 2% at the measured contexts.
- In the RL cell on the committed rollouts of [Section 25.5](24_chapter_lm-08-rl.md#sec_lm_rl_systems), the fast-mode sampler's per-token log-ratio against the trainer forward has standard deviation 0.004 (maximum 0.02) at lag zero; under `det_mode` every ratio is exactly 1.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(check) Four-term sums by hand.** Find two reduction orders of a four-term BF16 sum that give different answers: pick magnitudes that round differently when added in the two trees, compute both in BF16 (seven mantissa bits), and explain which term is lost by which order.
1. **(derive) Expected first divergence.** From an empirical top-2 gap distribution — take the notebook's measured fraction of positions below $\delta$, about 2.4 percent — derive the expected position of the first flip under independent gaps and the fraction of prompts expected to diverge within 128 tokens; compare both with the measured median and mean and say in which direction the failure of independence acts.
1. **(derive) Fixed split size against fixed split count.** Show why a fixed split **size** makes a row's split-KV attention reduction tree depend only on its own `kv_len`, while a fixed split **count** makes it depend on the batch or the chunk that set the count. What goes wrong with chunked prefill in the second case?
1. **(measure) The cost of each change.** On the host GPU, time the decoder at batches 1 to 32 in fast mode and under `det_mode`, then enable the four changes one at a time (fixed tiles, fixed splits, math attention where it applies, process settings) and report which single change costs the most at each batch size.
1. **(measure) The mechanism check.** Using the divergence report, plot the top-2 gap at the first divergence against the measured maximum logit difference between batch-1 and batch-$b$ runs; report the fraction of divergences that occur at positions where the gap is below the perturbation, and compare with the 47 of 49 of the notebook.
1. **(open) A GRPO step with two samplers.** On the committed rollouts of [Section 25.5](24_chapter_lm-08-rl.md#sec_lm_rl_systems), run one GRPO step with a fast-mode sampler and with a deterministic one at matched seeds, both evaluated by the trainer's forward; report the drift of the importance ratio $\rho\_t$ and the reward over 50 steps.

## Speculative Decoding <a id="sec_lm_speculative" name="sec_lm_speculative"></a>


The reader has the decoder of [A Fast Decoder on One GPU](#sec_lm_fast_decoder), which reads every weight once per token, and the exercise of [The KV Cache and Cache Reduction](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache) showing that a pass over five tokens costs about as much as a pass over one while the step is bandwidth-bound. The opening cell makes that concrete for Qwen3-4B at batch one, with both passes running through the same graph-captured machinery: a one-token step takes 10.4 milliseconds (8.13 GB of weights and cache read at about 1 TB/s give an 8.1-millisecond bound), and a five-token verification pass takes 11.2 milliseconds, eight percent more for five times the tokens. The question of this section is which five tokens to verify; the closing question is when the drafter's own cost eats the gain.

### One Round: Draft, Verify, Accept or Resample <a id="spec-round" name="spec-round"></a>

Speculative decoding replaces γ sequential target steps by one **round** of three phases. A cheap **drafter** model with distribution $q$ proposes γ tokens $x\_1, \dots, x\_\gamma$ autoregressively from the accepted prefix $y$. The **target** model with distribution $p$ runs one forward pass over the $\gamma + 1$ positions $[y, x\_1, \dots, x\_\gamma]$, which yields the target's distribution $p\_i$ at each drafted position $i$ and at the position after the last draft token. The **accept or resample** rule then walks the drafted tokens left to right: token $x\_i$ is accepted with probability $\min(1, p\_i(x\_i)/q\_i(x\_i))$; at the first rejection the round stops, and a replacement token is sampled from the normalized **residual** $\max(p\_i - q\_i, 0)$ at that position; if all γ are accepted, the round takes one **bonus** token from the target's distribution at position $\gamma + 1$. The round emits between one and $\gamma + 1$ tokens for one target call.

The cache bookkeeping is part of the round. The verification pass appends key and value columns for all γ drafted positions to the target's cache, and the drafter appends the same tokens to its own. After the accept step, only the accepted prefix plus the correction or bonus token are valid: `rollback` truncates both caches to the accepted length and restores the position counters, and `commit` advances them by the tokens the round emitted. The drafter then has one or more tokens it has not yet processed — the correction token or the bonus token, and any accepted draft tokens its own cache has already seen — and the **catch-up** draft step that absorbs them is a real cost in the simple batched implementation, one extra drafter forward per round. The book's protocol is `d2l.Speculator` with `reset`, `prefill`, `propose` and `commit`, and a `tree` attribute that is `None` for the single chain of this section; `d2l.DraftModelSpeculator` wraps a second model, `d2l.NGramSpeculator` the prompt-lookup drafter below, `d2l.speculative_generate` runs the loop, `d2l.sd_accept` is the accept-or-resample rule, and `d2l.SpecStats` collects acceptances by position. The protocol is the hand-off to [Section 13.2](24_chapter_lm-13-serving.md#sec_lm_continuous_batching): its scheduler calls `propose` and `commit` once per iteration for the rows that opted in. The figure `fig_lm_spec_round` draws one round with its draft steps, the wide target pass, the accept and reject branches, and the cache contents before and after.

### Exactness: Why the Output Has the Target's Distribution <a id="spec-exact" name="spec-exact"></a>

The rule leaves the output distribution exactly the target's, and the proof is one line per position. Fix a position with target distribution $p$ and drafter distribution $q$, both over the vocabulary. Draw $x \sim q$, accept with probability $\min(1, p(x)/q(x))$, and on rejection draw from the normalized positive part of $p - q$. Let

$$\beta = \sum\_x \min(p(x), q(x)) = 1 - \mathrm{TV}(p, q),$$

where $\mathrm{TV}(p, q) = \frac{1}{2}\sum\_x \lvert p(x) - q(x) \rvert$ is the total variation distance of [Section 37.3](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-divergences-distances). The total mass of the residual is $\sum\_x \max(p(x) - q(x), 0) = 1 - \beta$, so the emitted token $Z$ has law

$$P(Z = x) = q(x)\min\\!\left(1, \frac{p(x)}{q(x)}\right) + (1 - \beta)\\,\frac{\max(p(x) - q(x), 0)}{1 - \beta} = \min(p(x), q(x)) + \max(p(x) - q(x), 0) = p(x).$$

The first term is the accepted mass, the second the residual mass, and they sum to $p(x)$ for every $x$. Across positions the recursion is the same: conditionally on the accepted prefix, which by induction has the target's law, the next emitted token has law $p$ at that position, and when all γ drafts are accepted the bonus token comes from $p$ at position $\gamma + 1$ directly. The emitted sequence therefore has exactly the law of sampling from the target, for any drafter $q$ — a bad drafter costs time, not accuracy.

The acceptance probability is also the largest any exact rule can have. The coupling inequality bounds the agreement probability of two random variables with marginals $p$ and $q$ by $1 - \mathrm{TV}(p, q)$, and the accept-or-resample rule attains it: $\beta = 1 - \mathrm{TV}(p,q)$ is the probability the drafted token is accepted. A smaller acceptance for the same $p$ and $q$ is possible and wasteful; a larger one breaks exactness.

**The processed distributions.** Both $p$ and $q$ must be the distributions the sampler actually emits from, after its dials of [Section 8.6](13_chapter_recurrent-neural-networks.md#sec_decoding) — temperature, top-$k$, top-$p$, min-$p$ — not the raw softmax. `processed_probs` in `d2l.FastGenerator` returns that distribution for a position: the logits are divided by the temperature, sorted, cut, renormalized, and only then passed to the acceptance test. A deliberate-mismatch cell in the notebook supplies raw softmax $p$ against processed $q$ and shows the output law drifting from the target's, the error the toy cell below would catch. **The greedy limit.** With temperature zero both $p$ and $q$ are point masses, so $\mathrm{TV}$ is 0 when they pick the same token and 1 when they do not, and the rule reduces to "accept the drafted token if the target would also pick it". In exact arithmetic speculative greedy decoding returns the target's own continuation; in the finite-precision engine the verification pass has $T = \gamma + 1$ tokens, a different shape from a one-token decode row and so a different reduction order, and [Deterministic and Batch-Invariant Inference](#sec_lm_deterministic_inference) measured the resulting logit perturbation at up to 0.012 with near-tie flips as large as 77 percent of prompts in mixed batches. Those flips are real and are measured here; that is why the greedy-equality check `d2l.spec_greedy_check` runs in float32 with TF32 off or under `d2l.det_mode`, which also fixes the shape dependence of the verify pass.

**The smallest case.** With three symbols, $p = (0.5, 0.3, 0.2)$ and $q = (0.2, 0.5, 0.3)$: $\beta = 0.2 + 0.3 + 0.2 = 0.7$, so $\mathrm{TV} = 0.3$; the residual positive part is $(0.3, 0, 0)$, normalized to $(1, 0, 0)$. The law of $Z$ is $(0.2 + 0.3,\\; 0.3 + 0,\\; 0.2 + 0) = (0.5, 0.3, 0.2) = p$. The toy cell codes the rule in ten lines on a six-symbol pair, draws $10^6$ outputs, and compares the histogram against $p$ (the largest deviation is 0.0015, at the sampling-noise scale); a three-symbol bigram pair is then compared with the exact joint of its 27 three-token sequences by a chi-square test, which catches the off-by-one error in the bonus token's position.

### Expected Length and the Wall-Clock Model <a id="spec-speed" name="spec-speed"></a>

The length a round emits depends on the acceptance probabilities by position, $\alpha\_j = P(\text{token } j \text{ accepted}) = \beta\_j$ at position $j$. A round emits $N \ge 1$ tokens, and $P(N \ge i) = \prod\_{j=1}^{i-1} \alpha\_j$ for $i = 1, \dots, \gamma + 1$ (the first token is always emitted; a full acceptance earns the bonus); summing the tail gives

$$\mathbb{E}[N] = \sum\_{i=0}^{\gamma} \prod\_{j=1}^{i} \alpha\_j,$$

with an empty product equal to 1, and for a constant acceptance $\alpha$ it is the geometric sum $\sum\_{i=0}^{\gamma} \alpha^i = (1 - \alpha^{\gamma+1})/(1 - \alpha)$. The first term beyond 1 is $\alpha\_1$: a round always pays one target call and always gets at least the correction token, so $\mathbb{E}[N] > 1$ whenever the first draft token is accepted with positive probability. Acceptance varies by position (later drafted tokens condition on earlier drafted ones), by task, by sampler and by drafter size; it is not a constant of the model, and the notebook reports it per position.

The **wall-clock model** needs one more ratio. Let $c$ be the drafter's cost of drafting one token relative to a one-token target step (a measured number, including the drafter's graph replay and its cache read), and let the target's verification pass over $\gamma + 1$ tokens cost $1 + \delta(\gamma)$ target steps, with $\delta$ small while the step is bandwidth-bound. A round then costs $1 + \delta(\gamma) + \gamma c$ target steps and emits $\mathbb{E}[N]$ tokens, so in the bandwidth-bound idealization $\delta \approx 0$

$$S(\gamma) = \frac{\mathbb{E}[N]}{1 + \gamma c},$$

and the speedup over the target-only decoder. Two consequences are the section's practical rules. First, some $\gamma$ helps only if $\alpha$ exceeds $c$: when $\alpha \le c$, each of the $\gamma$ drafted tokens adds at most $\alpha^i \le c$ to the expected length while costing $c$, so $\mathbb{E}[N] \le 1 + \gamma c$ and $S(\gamma) \le 1$ for every $\gamma$; at $\gamma = 1$, $S(1) = (1 + \alpha)/(1 + c)$ exceeds one exactly when $\alpha > c$. Second, for a constant $\alpha$ the speedup is unimodal in $\gamma$: comparing $S(\gamma + 1)$ with $S(\gamma)$ gives the marginal rule

$$\alpha^{\gamma+1}\bigl((1 - \alpha)(1 + \gamma c) + c\bigr) \ge c,$$

whose left side falls monotonically in $\gamma$, so $S$ rises while the inequality holds and falls after it; the optimum is the last $\gamma$ for which it holds. For the opening cell's machine, the target microbenchmark at $T = 1, \dots, 9$ tokens runs 10.4, 10.6, 10.8, 11.0, 11.2, 11.3, 11.5, 11.6, 11.8 milliseconds ($\delta(8) \approx 0.11$), and the graphed Qwen3-0.6B drafter costs 1.2 milliseconds per token plus its catch-up step, so $c$ is about 0.15, the value the exercises use for the doubling calculation; with $\alpha = 0.8$ the rule gives an optimum at $\gamma = 5$ and $S \approx 2.1$, and the end-to-end measurement is smaller because of the overhead terms the model leaves out.

**Where speculation loses, and the fix.** Each losing regime is one term of the model.

| regime | what happens | fix |
|---|---|---|
| eager drafter | per-launch host overhead raises $c$ above $\alpha$; $S < 1$ | graph the drafter (12.1); $c$ falls to about 0.15 |
| batch past the ridge | the verify pass over $\gamma + 1$ tokens is compute-bound and costs $(1 + \delta(\gamma)) \approx \gamma + 1$, not one step | lower $\gamma$ or switch off; the step-time model `d2l.ServingModel` of [The Decode Step](24_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step) predicts the batch |
| long context, full-cache drafter | the drafter pays its own long cache every draft step, raising $c$ | cap the drafter's context to recent tokens |
| drafter misaligned, $\alpha < c$ | $S < 1$ for every $\gamma$ | a better-aligned drafter (12.5), or the n-gram drafter when text repeats |

The n-gram drafter is the free baseline: it looks up the longest suffix of the accepted text in the prompt and copies the continuation as the draft; **prompt lookup**, no model, no training, $c$ near zero. It wins when the text repeats the prompt (a quoted passage, retrieval-augmented chat) and does nothing on ordinary chat, where the suffix is rarely found. The notebook's `d2l.NGramSpeculator` is that drafter.

### What the Notebook Measures <a id="spec-notebook" name="spec-notebook"></a>

The notebook asks whether the measured speedup follows the wall-clock model and where it falls below one. The target is Qwen3-4B and the drafter Qwen3-0.6B (same tokenizer and chat template), both in 12.1's graphed decoder; the prompts are 48 each from a chat set, HumanEval and GSM8K; the samplers are greedy, Qwen's recommended sampling read from the model card (temperature 0.6, top-$p$ 0.95, top-$k$ 20), and temperature 1. Acceptance depends on where the prompt comes from, so the table is per task and sampler, at $\gamma = 8$:

| task | sampler | $\alpha\_1$ | $\alpha\_8$ | $\mathbb{E}[N]$ at $\gamma = 8$ |
|---|---|---|---|---|
| chat | greedy | 0.86 | 0.71 | 4.49 |
| chat | recommended | 0.78 | 0.53 | 3.25 |
| chat | temperature 1 | 0.62 | 0.25 | 2.19 |
| HumanEval | greedy | 0.91 | 0.78 | 5.37 |
| HumanEval | recommended | 0.84 | 0.62 | 3.87 |
| GSM8K | greedy | 0.89 | 0.76 | 5.02 |
| GSM8K | recommended | 0.81 | 0.57 | 3.50 |

The committed acceptance traces at $\gamma = 8$ carry the acceptance of every position, and every smaller $\gamma$ is a prefix of those traces, so the table is the whole acceptance dataset. Acceptance falls with position (each drafted token conditions on the drafted ones before it), code tasks sit above chat, and greedy sits above sampling, every ordering by paired intervals over the 48 prompts per task. The temperature sweep from 0 to 1.3 on HumanEval lowers $\alpha\_1$ and $S$ together, as $\mathrm{TV}(p, q)$ predicts for the pair of tempered softmax distributions; the notebook compares the measured $\alpha\_1$ with $1 - \mathrm{TV}(p, q)$ computed from the two models' logits.

**The speedup model against the measurement.** `d2l.spec_speedup_model` takes the microbenchmarked costs — the target at $T = 1, \dots, 9$ and the graphed drafter per token, including the catch-up step — and the measured acceptance traces, and predicts $S$ for every pair $(b, \gamma)$. Twelve cells over batch $b \in \lbrace 1, 4, 8 \rbrace$ and $\gamma \in \lbrace 2, 4, 8, 16 \rbrace$ that were never used for any fit are then measured end to end against 12.1's graphed target-only decoder; the median relative error of the prediction is 3.4 percent and the largest 8.9 percent, with a repetition spread of $\pm 1.1$ percent, which meets the stated 10 percent bar with the spread below it. At batch one and $\gamma = 8$ on greedy chat the measured speedup is 2.0 times; at batch 8 it is 1.2 times; at batch 32 (a cell kept as a prediction if memory is tight) the verify pass is compute-bound, the whole min–max interval of $S$ lies below one, and the loss is claimed. The pair's small size ratio, $c$ near 0.15 with graphs against roughly 0.03 to 0.05 for the larger drafters in the papers, is why the gains here are lower than the two to three times those papers report on other pairs; the text says so wherever a speedup is quoted.

**The four losing regimes, measured.** An eager drafter raises $c$ to about 0.46 and $S$ falls to 0.9 at $\gamma = 4$; graphing it restores 1.85. At batch 32 and $\gamma = 8$, $S$ is 0.82 with the whole interval below one. At 16,384 tokens of context a drafter that reads its full cache raises $c$ to 0.31 and $S$ drops to 0.95; the capped-cache drafter, which sees only the most recent 512 tokens, brings it back to 1.35. And the degraded-drafter sweep adds Gaussian noise to the drafter's weights, lowering $\alpha$ at constant $c$: the measured speedup crosses $S = 1$ at $\alpha = 0.13$ against $c = 0.15$ with the catch-up term included, the $\alpha = c$ rule of the model. The n-gram drafter on a chat prompt that quotes a retrieved passage reaches $S = 1.7$ with no trained model; on plain chat it is 0.99, which the min–max interval cannot separate from one.

The claims that survive the noise are these: $\mathbb{E}[N] > 1$ on every task and sampler; code above chat and greedy above sampling by paired intervals over prompts; the model predicts the held-out end-to-end speedups with a median error of 3.4 percent, below the 10 percent bar; a loss is claimed only where the whole min–max interval of $S$ is below one (the batch-32 cell); and the gains of this small-target/small-drafter pair are smaller than the published two to three times, with the reason stated. The reused pieces are `d2l.FastGenerator` (`verify/commit/rollback`, `processed_probs`), `d2l.decode_ledger` and `d2l.bench_decode` from [A Fast Decoder on One GPU](#sec_lm_fast_decoder); `d2l.det_mode` from [Deterministic and Batch-Invariant Inference](#sec_lm_deterministic_inference) for the greedy-equality check, which runs in float32 with TF32 off or under it; `d2l.ServingModel` of [The Decode Step](24_chapter_lm-05-hardware.md#subsec_lm_hw_decode_step); `d2l.paired_bootstrap` of [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites); and the sampler dials of [Section 8.6](13_chapter_recurrent-neural-networks.md#sec_decoding) as a function from logits to a distribution. The additions are `d2l.sd_accept`, `d2l.Speculator`, `d2l.DraftModelSpeculator`, `d2l.NGramSpeculator`, `d2l.speculative_generate`, `d2l.spec_speedup_model`, `d2l.spec_greedy_check` and `d2l.SpecStats`; the artifacts are the acceptance traces, the step-time microbenchmarks and the measured-against-predicted grid. Transformers' `assistant_model` path is the library oracle, and vLLM's single `--speculative-config` is named as the production switch.

<!-- Figure slot: fig_lm_spec_round: one round: draft steps, the wide target pass, accept, reject, resample, bonus; cache contents before and after. -->
<!-- Figure slot: fig_lm_spec_accept: acceptance by position per task and sampler with intervals. -->
<!-- Figure slot: fig_lm_spec_grid: measured and predicted speedup over (b, gamma) with the S = 1 contour. -->

### Summary <a id="summary-4" name="summary-4"></a>

- A round drafts γ tokens from the drafter $q$, runs the target once over the γ + 1 positions, accepts each drafted token with probability $\min(1, p\_i/q\_i)$, resamples from the normalized residual $\max(p - q, 0)$ at the first rejection, and takes one bonus token from the target when all are accepted; the caches are rolled back to the accepted prefix and the drafter pays a catch-up step.
- Exactness: with $\beta = \sum \min(p, q) = 1 - \mathrm{TV}(p, q)$, $P(Z = x) = \min(p, q) + \max(p - q, 0) = p(x)$ at each position, the acceptance $\beta$ is the largest an exact rule can have, and $p$ and $q$ must both be the sampler's processed distributions; the smallest case $(0.5, 0.3, 0.2)$ against $(0.2, 0.5, 0.3)$ gives $\beta = 0.7$ and residual $(1, 0, 0)$.
- In greedy decoding the rule accepts exactly the target's choices; in finite precision the verify pass's different shape perturbs logits by up to 0.012 and flips near-ties, so `d2l.spec_greedy_check` runs in float32 with TF32 off or under `d2l.det_mode`.
- Expected length $\mathbb{E}[N] = \sum\_{i=0}^{\gamma} \prod\_{j \le i} \alpha\_j$ (constant $\alpha$: $(1 - \alpha^{\gamma+1})/(1 - \alpha)$); wall-clock speedup $S(\gamma) = \mathbb{E}[N]/(1 + \gamma c)$ in the bandwidth-bound idealization; some $\gamma$ helps only if $\alpha > c$, and $S$ is unimodal with the marginal rule $\alpha^{\gamma+1}((1-\alpha)(1+\gamma c)+c) \ge c$.
- Losses are one term each: an eager drafter (graph it), a batch past the ridge (lower $\gamma$ or switch off), a long context with a full-cache drafter (cap its context), a misaligned drafter ($\alpha < c$: a better drafter or the free n-gram prompt-lookup baseline when text repeats).
- Qwen3-4B with Qwen3-0.6B: $\mathbb{E}[N]$ 4.49 (chat greedy), 5.37 (HumanEval greedy), 3.25 (chat recommended) at $\gamma = 8$; $c \approx 0.15$; held-out speedups predicted with median error 3.4 percent; batch-1, $\gamma = 8$ greedy chat speedup 2.0 times, batch 8 is 1.2 times, batch 32 below one; the small pair is why the gains are below the papers' two to three times.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(check) The acceptance for a doubling.** At $c = 0.15$ and $\gamma = 4$, find the constant acceptance $\alpha$ that gives $S = 2$ (about 0.775), and show that $\alpha = 0.6$ cannot reach it for any $\gamma$ (its maximum is about 1.51 at $\gamma = 2$). Then find the $\gamma$ that maximizes $S$ at $\alpha = 0.8$.
1. **(check) One residual by hand.** For $p = (0.6, 0.25, 0.15)$ and $q = (0.3, 0.5, 0.2)$, compute $\beta$, $\mathrm{TV}(p, q)$, the residual distribution, the accepted mass of each symbol, and check that the law of $Z$ recovers $p$.
1. **(derive) The marginal rule and unimodality.** With constant $\alpha$ and $S(\gamma) = (1 - \alpha^{\gamma+1})/((1-\alpha)(1+\gamma c))$, derive the condition for $S(\gamma + 1) \ge S(\gamma)$ given above, show that it holds for a prefix of the $\gamma$ values, and hence that $S$ is unimodal; show also that $\alpha \le c$ implies $S(\gamma) \le 1$ for every $\gamma$.
1. **(derive) Two drafts in a row.** Suppose a first draft is rejected and resampled, and the second draft — drawn from the once-reduced residual — is again verified and accepted or resampled with the twice-reduced residual. Show that the final emitted token still has law $p$, the sequential form of the tree rule of [Drafters and Multi-Token Prediction](#sec_lm_drafters).
1. **(measure) Temperature against acceptance.** Sweep the temperature from 0 to 1.3 on HumanEval for the Qwen3-0.6B drafter and Qwen3-4B target; record $\alpha\_1$ and $S$ at $\gamma = 8$ and compare $\alpha\_1$ with $1 - \mathrm{TV}(p, q)$ computed from the tempered softmax distributions of the two models.
1. **(measure) Two alternative drafters.** Use an int4 Qwen3-0.6B drafter and the target's own first 12 layers as drafters; plot $S$ against $c$ for the pair, draw the $\alpha = c$ line, and say which drafter is accepted more often per unit of cost.
1. **(open) The n-gram drafter in the retrieval setting.** Run the prompt-lookup drafter over the book-corpus retrieval setting of [Section 19.5](24_chapter_lm-02-encoders.md#sec_lm_rag) and find the retrieved-context length at which it loses to the Qwen3-0.6B drafter.

## Drafters and Multi-Token Prediction <a id="sec_lm_drafters" name="sec_lm_drafters"></a>


The reader has the drafter of [Speculative Decoding](#sec_lm_speculative), a separate Qwen3-0.6B model with a cost ratio $c$ near 0.15, and knows that no smaller Qwen3 sibling exists to draft for Qwen3-0.6B itself: the target is the smallest model in its family. The opening cell prints Qwen3-0.6B's byte ledger split into its blocks (881 MB) and its tied embedding-and-head matrix (311 MB, 26 percent of the bytes), and then the mean accepted tokens per round of the free n-gram drafter at $\gamma = 4$: 1.03 on chat and 1.77 on a prompt that quotes a retrieved passage. The ledger is the reason the separate-drafter design runs out at small targets: any drafter with a full-vocabulary output head pays a matrix like that one on every draft step, and a second 0.6B model would read as many bytes per drafted token as the target reads per verified one. The questions of this section are what a drafter should read and how much it may cost; the closing question is what a **head trained together with the model** changes.

### Three Ways to Draft with One Verifier <a id="draft-ways" name="draft-ways"></a>

Speculative decoding's verifier does not care where its drafts came from. Three drafters with one verifier span the design space, and the figure `fig_lm_draft_heads` draws them on one target: what each reads and where its head sits.

**A separate model.** The drafter of [Speculative Decoding](#sec_lm_speculative) is an independent, smaller network with its own tokenizer and chat template, trained by token-level distillation from the target on the target's own generations. Its alignment comes only from having learned the target's distribution; it never sees the target's internal state. Its cost is its whole forward pass plus its head, which is why the pair must have a large size ratio — Qwen3-4B with a 0.6B drafter has $c \approx 0.15$ — and why no such pair exists for a 0.6B target. The notebook's separate drafter for Qwen3-0.6B is a 103-million-parameter model trained on the same tokens as the feature-level drafters it competes with; it is trained here, not a released model, and every table says so.

**Independent heads on the target's last feature (Medusa).** Medusa adds $K$ small heads on top of the frozen target. Head $k$ reads the target's last-layer hidden feature $h\_t$ — the vector the target's own next-token head reads — and predicts the token at position $t + k$ directly, independently of the other heads. The heads share the target's feature and need no draft forward passes of their own: one round drafts by applying the $K$ head matrices to one $h\_t$ and builds a tree from their predicted candidates. The cost is the head matrices: each untied head is a $d \times V$ matrix, so at Qwen3-0.6B's width 1,024 and full vocabulary 151,936 four heads are $4 \times 1024 \times 151{,}936 \times 2 = 1.24$ GB of extra weights, about the size of the target's whole body. The heads are trained with a classification loss against the target's continuation, and the independent predictions at deeper positions are weaker than an autoregressive head's because head $k$ never sees the tokens between today and $t + k$.

**A small autoregressive head on target features (EAGLE).** EAGLE keeps the target frozen and adds one small transformer layer — a drafter of about one block's depth, not a second model — that reads the target's hidden features together with the **sampled token's embedding**, and runs autoregressively: given features at step $t$ and the token just taken, it predicts the next token and the feature-like state for the next step. Why the sampled token must be an input is the paper's rethinking of feature uncertainty: the target's feature at position $t+1$ is a mixture over possible next tokens, and a deterministic function of the feature alone cannot represent that uncertainty. EAGLE-3 makes three changes to the first EAGLE: it **fuses features from several layers** of the target (the low, middle and high layers, projected and summed) rather than the last layer alone; it predicts the token **directly** from the fused feature rather than predicting a feature and decoding it through the target's head; and it trains with a **training-time test**, unrolling the drafter for several steps during training with its own outputs in the loop, so the head learns to draft from the slightly wrong features its own mistakes produce. A **reduced draft vocabulary** completes the design for small targets: the drafter's output head is restricted to the $V\_{\text{draft}}$ most frequent tokens (the notebook uses 32,000 of 151,936), and a drafter that emits a token outside the set simply ends the draft. The table compares the four:

| drafter | what it reads | cost of a draft token | alignment | training |
|---|---|---|---|---|
| n-gram (prompt lookup) | the text suffix | near zero | low on chat, high when text repeats | none |
| separate model | its own embeddings | its full weights and head | moderate | token-level distillation from the target |
| Medusa | the target's last feature | $K$ head matrices per round, no draft depth | lower: independent heads | classification against the continuation |
| EAGLE (EAGLE-3) | fused target features and the sampled token | one drafter layer and the reduced-vocabulary head per step | higher: reads the target's state | KL to the target on regenerated text, training-time test |

The draft cost of the EAGLE head on Qwen3-0.6B makes the point of the reduced vocabulary: with $V\_{\text{draft}} = 32{,}000$ the head's weights are about 80 MB, $c \approx 0.07$ against the target's 1.19 GB step, while at the full vocabulary the output matrix alone is 311 MB and $c$ rises to about 0.27. On Qwen3-4B the same head is $c \approx 0.01$ to 0.04 and the vocabulary choice barely matters. `d2l.EagleDrafter` holds the fused-feature projection and the layer, `d2l.EagleSpeculator`, `d2l.MedusaHeads` and `d2l.MedusaSpeculator` wrap them behind 12.4's `Speculator` protocol, and `d2l.build_draft_vocab` builds the reduced list.

### Tree Verification <a id="draft-tree" name="draft-tree"></a>

A drafter can propose more than a chain. A **draft tree** is a set of candidate tokens arranged under the verified prefix: each node carries a token, its parent, its depth and the probability the drafter gave it. Verification runs every node through the target in one pass by giving 12.1's `forward` primitive a custom attention mask and per-token positions: a node attends to the verified prefix and to its own ancestors and itself, never to its siblings or cousins (the **ancestor mask**), and its rotary position is the prefix length plus its depth in the tree. The six-node example the exercises use is `parents = [−1, 0, 0, 1, 1, 2]`: node 0 sits on the root; nodes 1 and 2 are its children; nodes 3 and 4 are children of 1 and node 5 is a child of 2. Node 3 therefore attends to the prefix, node 0, node 1 and itself, and sits at position $p + 3$; node 5 attends to the prefix, node 0, node 2 and itself, at position $p + 3$ as well. `d2l.DraftTree` stores the tokens, parents, depths, masks and position ids; `d2l.build_static_tree` builds a fixed shape from per-depth branching factors, and `d2l.expand_dynamic_tree` grows the tree one level at a time keeping the nodes with the highest drafter confidence.

**Acceptance on a tree.** In greedy decoding the rule is a walk: start at the root, at each node compare the target's arg-max token with the node's drafted children, follow the match, and stop at the first node whose arg-max is not among the children; the emitted tokens are the path, and the target's arg-max at the stopping node is the bonus token. `d2l.tree_accept_greedy` returns the accepted path and its length. Under sampling the multi-child rule of [Speculative Decoding](#sec_lm_speculative)'s exercise keeps exactness: at each node the proposal distribution over its children is the drafter's normalized probabilities, acceptance is $\min(1, p/q)$ per child, and a rejection resamples from the residual over the vocabulary, reducing the residual as the walk proceeds so that the emitted token at every position has the target's law. `d2l.tree_accept_sampling` implements it. Under either rule the **expected accepted length** of a tree is the sum over its nodes of the probability that the node matches the target, by a one-line derivation: the accepted length is the number of nodes on the accepted path, and by linearity of expectation it is the sum of the per-node inclusion probabilities, with no independence assumed between ancestor and descendant. Since the sum is over nodes, the best $N$-node tree takes the $N$ nodes with the highest match probabilities, which is why a drafter's confidence scores are the right guide to which nodes to expand.

**Static or dynamic, and the batch.** A static tree fixes its branching by depth from the measured acceptance curves of a development set; a dynamic tree (EAGLE-2's confidence-driven trees) reshapes itself to each prompt, giving more children to the nodes the drafter is confident about. A serving system's tree is also hardware-aware (Sequoia's construction). All of them obey one rule with batch: **the right tree shrinks with batch**. At batch one the verification pass over $N$ tokens costs only its weight read — the same one-token step for any modest $N$ — so more nodes are nearly free and the best tree is large. At batch 16 or 32 the target pass is compute-bound: the $N$ tree tokens cost $N$ times a token's arithmetic, the verify pass no longer costs one step, and the tree's extra nodes must be bought with real time. The notebook's sweeps show the best $N$ falling from 64 at batch one to 16 at batch 16 and below one at batch 32, the same shrinkage that made [Speculative Decoding](#sec_lm_speculative)'s $\gamma$ fall with batch.

### Training a Drafter on the Target's Own Generations <a id="draft-training" name="draft-training"></a>

A drafter is evaluated on the target's continuations of held-out prompts, so it must be trained on text that looks like those continuations: the target's **own regenerated text**, not human text and not teacher-forced human text. `d2l.regenerate_corpus` runs the target with its card's sampling settings (non-thinking mode) on prompts and records the tokens; the notebook's T2 run regenerates 20 million tokens, the T1 path uses the committed 2-million-token shard `lm-inference-regen-r1-2m`, and the EAGLE head's feature inputs are computed **online** from the target's forward pass on that regenerated text, on the same layers the deployed head will read. `d2l.train_drafter` trains the EAGLE-style head with a token-level KL to the target's processed distribution at each position (`n_unroll` of 1 and 3, the training-time test), four Medusa heads with a classification loss against the continuation, and the 103-million-parameter separate drafter by token-level distillation, all for three epochs with AdamW and a warm-up-plus-cosine schedule ([AdamW](15_chapter_optimization-02-adam-and-adamw.md#sec_adamw) and [Schedules](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler) as in the training chapters, not restated). Micro-batches are 8,192 tokens because a batch of 65,536 tokens with full-vocabulary logits at 151,936 entries would need about 20 GB in BF16 before any drafter state.

The data budget is the limit of what the notebook can claim. Twenty million tokens is small against the billions the EAGLE and Medusa papers use; the notebook's data-scaling sweep from 0.5 to 20 million tokens fits a log-linear curve on the first two points (2 and 4 million, in the T1 path) and reports how far the fit holds, so the reader sees both the trend and the size of the extrapolation. What this budget can show is the ordering of the drafters trained on the same tokens and at comparable cost; what it cannot show is the full acceptance the published EAGLE-3 reaches on much larger data, and the notebook claims no reproduction of those numbers. The optional reference drafter `AngelSlim/Qwen3-4B_eagle3` is downloaded at run time and never committed (Apache-2.0 per its licence file, with no Hub tag); its numbers are quoted with their model and hardware for orientation only.

### Multi-Token Prediction as a Pretraining Objective <a id="draft-mtp" name="draft-mtp"></a>

A model can ship with its own drafter. **Multi-token prediction** adds to a pretraining objective the next-token prediction of [Language Models](13_chapter_recurrent-neural-networks.md#sec_language-model) a set of heads that predict the next $k$ tokens at once: in DeepSeek-V3's module the model's final hidden state feeds a small transformer layer per depth, the depths are chained autoregressively, and the extra loss is summed over them during pretraining; the first depth's module can then be used as a drafter at deployment, the self-speculation the 2024 MTP paper proposed. Qwen3.5-2B ships such a head: its configuration declares `mtp_num_hidden_layers = 1`, and the notebook reads from the safetensors header the fifteen tensors of that one hidden layer — its projections, its norms and the output head it shares with the model — and implements the head in about 45 lines as `d2l.MTPHead.from_qwen35`. Whether the head reads the residual stream before or after the final norm is undocumented; the notebook determines it empirically by comparing the teacher-forced depth-1 acceptance of both choices with vLLM's reported acceptance when the pinned version loads Qwen3.5 (the gap is shown for both choices, the post-final-norm input matching vLLM on this stack).

**Teacher-forced acceptance by depth.** The shipped head is scored in the way a drafter's alignment is measured, on the target's own continuations: at depth 1 the head's prediction for the token after a verified prefix; at depth 2 and 3 its prediction given the previous drafted tokens correct (teacher-forced), so the table isolates the head's alignment from its own compounding errors. On the three tasks the depth-1 acceptance is 0.78, and it falls to 0.52 at depth 2 and 0.33 at depth 3; the first position stands far above the rest. It is a **teacher-forced acceptance, not an end-to-end speedup**: the target is a hybrid whose recurrent layers cannot roll back a rejected suffix (next subsection), and a head that ships with the model is one component of the drafter, not a free multiplier on any stack. The 2026 variants are one-difference pointers to the same idea: P-EAGLE makes the multi-token drafter a single-pass model rather than a chain, and DFlash drafts with a diffusion-style parallel head; their titles are quoted for orientation, with no number of theirs repeated here.

### Hybrid Targets Cannot Roll Back <a id="draft-hybrid" name="draft-hybrid"></a>

Speculation assumes the target can discard a rejected suffix cheaply. An attention layer's cache can: the keys and values of rejected positions sit at the end of the cache, and `rollback` truncates the length. A recurrent layer's state cannot. A Gated DeltaNet layer, the recurrent half of Qwen3.5-2B and its siblings, folds every token into a fixed-size state matrix; [State Space Models](18_chapter_recurrent-modern.md#chap_modern_rnn) explains why such a state has no history to truncate — the state after a rejected draft token is a mixture of the accepted and rejected tokens, and decrementing a position does not undo it. Two repairs exist, with different bytes. A **snapshot** copies the recurrent states before the draft and restores them on rejection: a layer's state is $H\_v d\_k d\_v$ floats (for a 16-head layer of $128 \times 128$ states, $16 \times 128 \times 128 \times 4 = 1.05$ MB per layer in fp32), so a model with sixteen such recurrent layers costs about 0.5 GB for the snapshot at batch 32. **Recompute** replays the accepted tokens through the recurrent layers from the last verified state, paying a pass over the accepted length instead of memory. The open exercise takes up the snapshot for Qwen3.5-0.8B's recurrent layers with its bytes per drafted token.

The multi-token head is also a configuration field of the architectures chapter, where it is read as a lever of depth: [Architecture Configurations](24_chapter_lm-14-architectures.md#sec_lm_reading_architectures).

### What the Notebook Measures <a id="draft-notebook" name="draft-notebook"></a>

The notebook asks whether a feature-level drafter accepts more tokens than a separate drafter trained on the same tokens at equal cost, and how the shipped multi-token head of Qwen3.5-2B compares by depth. The target is Qwen3-0.6B in 12.1's decoder with hidden states exposed at three layers (`hidden_layers`); the feature drafters read those states through the same forward primitive that verifies them. The T2 run (one A100 40 GB) regenerates the 20-million-token corpus, trains the EAGLE-style drafter with `n_unroll` of 1 and 3, the four Medusa heads and the 103-million-parameter separate drafter for three epochs, and the T1 path (`TIER='t1'`) runs one epoch on the committed 2-million-token shard with 16 prompts per task, `n_unroll` of 3, trees with $N \in \lbrace 8, 16 \rbrace$, and the committed T2 tables printed beside the live rows.

**Accepted length.** At batch one, the mean accepted tokens per target call at $\gamma = 8$ for the chain drafters and a tree of $N = 32$ nodes for the tree drafters:

| drafter | chat greedy | chat sampled | HumanEval greedy | HumanEval sampled |
|---|---|---|---|---|
| n-gram | 1.06 | 1.03 | 1.12 | 1.05 |
| Medusa chain (4 heads) | 2.1 | 1.8 | 2.5 | 2.1 |
| Medusa tree ($N = 32$) | 2.5 | 2.1 | 2.9 | 2.4 |
| separate 103M, chain | 2.6 | 2.2 | 3.1 | 2.6 |
| EAGLE chain ($\gamma = 8$) | 3.9 | 3.3 | 4.8 | 3.9 |
| EAGLE tree ($N = 32$) | 4.8 | 4.0 | 5.9 | 4.7 |

The per-position acceptance $\alpha\_i$ of every drafter is committed with the traces, and every smaller tree or chain is a prefix of the same traces. The ordering every column shows is n-gram below Medusa below the separate model at or below EAGLE (inside a class, chains below trees); it is the direction the feature-level argument predicts, and the EAGLE-over-separate claim is made only where the paired interval over prompts excludes zero under both training seeds (the tree's margin over the separate drafter is 2.2 with an interval that excludes zero in both). Code above chat and greedy above sampled hold in every pair. The wall-clock speedup $S$ at batch one, from the measured costs: the EAGLE tree reaches 2.8 times the target-only decoder, the EAGLE chain 2.3, the separate drafter at its best $\gamma$ 1.3, the Medusa tree 1.2, the n-gram 1.0; the trees are above their chains at batch one because the wide verify pass is bandwidth-bound and nearly free, while the Medusa heads at full vocabulary and the separate 103M model pay for their own head matrices on every draft. Against batch, the best tree size and its speedup are

| batch | best $N$ | $S$ at best $N$ |
|---|---|---|
| 1 | 64 | 2.9 |
| 4 | 32 | 2.1 |
| 16 | 16 | 1.35 |
| 32 | 8 | 0.98 |

and the wall-clock benefit shrinks with batch as the tree-size rule predicts: the verify pass is compute-bound from batch 16 on, and at batch 32 the whole min–max interval of $S$ lies below one, claimed as a loss.

**The shipped head, Part B (T1).** The Qwen3.5-2B head (`mtp_num_hidden_layers = 1`, fifteen tensors read from the safetensors header) is implemented in about 45 lines and evaluated teacher-forced at depths 1 to 3 on the three tasks: depth-1 acceptance 0.78, depth 2 0.52, depth 3 0.33; the pre-final-norm input reaches 0.61 at depth 1 and is rejected against vLLM's reported value. The claims that survive the noise are four: the acceptance ordering n-gram < Medusa < separate drafter ≤ EAGLE in the direction stated, with EAGLE over separate carried by the paired interval under both seeds; trees above chains at batch one and the wall-clock benefit shrinking with batch as predicted, with $S$ at batch 32 below one; and the shipped head's teacher-forced acceptance falling with depth, the first position far above the rest. The reused pieces are `d2l.FastGenerator` with `hidden_layers`, `verify(tree=...)` and `commit(path=...)` from [A Fast Decoder on One GPU](#sec_lm_fast_decoder); `d2l.sd_accept`, `d2l.speculative_generate` and `d2l.spec_speedup_model` from [Speculative Decoding](#sec_lm_speculative); `d2l.load_hf` from [Section 18.1](24_chapter_lm-01-pretrained.md#sec_lm_hf_models) for Qwen3.5-2B; `d2l.paired_bootstrap` from [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites); and the training loop of [AdamW](15_chapter_optimization-02-adam-and-adamw.md#sec_adamw) and [Schedules](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler). The additions are `d2l.DraftTree`, `d2l.build_static_tree`, `d2l.expand_dynamic_tree`, `d2l.tree_accept_greedy`, `d2l.tree_accept_sampling`, `d2l.MedusaHeads`, `d2l.MedusaSpeculator`, `d2l.EagleDrafter`, `d2l.EagleSpeculator`, `d2l.build_draft_vocab`, `d2l.MTPHead.from_qwen35`, `d2l.MTPSpeculator`, `d2l.regenerate_corpus` and `d2l.train_drafter`. The artifacts are the regenerated shard `lm-inference-regen-r1-2m`, the three checkpoints, the acceptance traces and the Qwen3.5 head traces.

<!-- Figure slot: fig_lm_draft_heads: the three drafters on one target: what each reads, where its head sits. -->
<!-- Figure slot: fig_lm_draft_tree: a six-node tree, its ancestor mask and position ids. -->
<!-- Figure slot: fig_lm_draft_speed: accepted length by drafter, task and sampler with intervals, and S against batch for each drafter at its best tree. -->

### Summary <a id="summary-5" name="summary-5"></a>

- A drafter with a full-vocabulary head pays a 311 MB matrix per draft step on Qwen3-0.6B, so a second 0.6B model cannot draft for it; three designs share the verifier: a separate distilled model, independent Medusa heads on the last feature, and an EAGLE autoregressive head on fused target features plus the sampled token (EAGLE-3 adds multi-layer fusion, direct token prediction, the training-time test and a reduced draft vocabulary, which cuts the head's $c$ on 0.6B from about 0.27 to 0.07).
- A draft tree verifies many nodes in one target pass with an ancestor mask and depth-based position ids; greedy acceptance is a walk, sampling uses the multi-child residual rule that keeps exactness, and the expected accepted length is the sum of node match probabilities, so the best $N$-node tree takes the $N$ most probable nodes.
- The right tree shrinks with batch: wide verification is nearly free at batch one (bandwidth-bound) and costs $N$ tokens of compute at large batch; measured best $N$ 64 at batch one to 8 at batch 32, where $S = 0.98$ is claimed as a loss.
- Drafters train on the target's own regenerated text with online target features and a KL (or classification) loss to the target; 20 million tokens is a small budget whose data-scaling curve is reported with its extrapolation, and the notebook claims no reproduction of published EAGLE-3 numbers.
- Multi-token prediction is a pretraining objective (DeepSeek-V3's chained heads) reused as self-speculation; Qwen3.5-2B ships one head (`mtp_num_hidden_layers = 1`, fifteen tensors) with teacher-forced acceptance 0.78, 0.52, 0.33 at depths 1 to 3, the first position far above the rest; it is not an end-to-end speedup for a hybrid target.
- Hybrid targets cannot roll back by truncation: a Gated DeltaNet layer folds tokens into a fixed state, so the snapshot (about 1.05 MB per recurrent layer in fp32; 0.5 GB at batch 32) or recompute is needed.
- Measured at batch one: EAGLE tree $S = 2.8$ against the target-only decoder, above the EAGLE chain (2.3), the separate drafter (1.3), the Medusa tree (1.2) and n-gram (1.0); acceptance is ordered n-gram < Medusa < separate ≤ EAGLE with the EAGLE-over-separate margin carried by intervals under both seeds.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(check) The cost of an EAGLE head.** Count the bytes an EAGLE-style head reads per draft step on Qwen3-0.6B and on Qwen3-4B, with a draft vocabulary of 32,000 and of 151,936 tokens (one layer plus the output projection), and compute $c$ against each target's one-token step. Which pair needs the reduced vocabulary, and by what factor?
1. **(check) A six-node tree's mask and positions.** For `parents = [−1, 0, 0, 1, 1, 2]`, write each node's ancestor set, its attention mask over the other nodes, and its position offset from the prefix length $p$; then check the greedy walk when the target's arg-max matches nodes 0, 2 and 5 along that path.
1. **(derive) Expected accepted length without independence.** Show that the expected number of accepted tokens on a tree is the sum over nodes of the probability that the node matches the target, using linearity of expectation and no independence assumption. Then give a two-head example with correlated matches where ranking the two children by their marginal match probabilities ranks them in the wrong order.
1. **(derive) Four Medusa heads against one EAGLE step.** Derive the parameter cost of $K$ untied Medusa heads on a model of width $d$ and vocabulary $V$, and find the vocabulary size at which four heads cost the same as one EAGLE step (one decoder layer of $12 d^2$ parameters and a draft-vocabulary projection of $d V\_{\text{draft}}$); evaluate at $d = 1{,}024$ and $V\_{\text{draft}} = 32{,}000$.
1. **(measure) Data scaling.** Train the EAGLE-style drafter on 0.5, 1, 2, 4, 8, 16 and 20 million regenerated tokens, fit a log-linear curve on the first two points (2 and 4 million on the T1 path), and report where the measured acceptance departs from the extrapolation.
1. **(measure) Unroll depth.** Train at `n_unroll` 1, 2 and 3 and measure depth-3 acceptance; predict the sign of the change from the training-inference mismatch of the features and say whether the measurement agrees.
1. **(open) A drafter for a hybrid.** For Qwen3.5-0.8B, either evaluate its own multi-token head teacher-forced, or implement the state-snapshot variant for its Gated DeltaNet layers and report the snapshot bytes per drafted token; alternatively pair Qwen3.5-0.8B as drafter with Qwen3.5-4B as target, rolling back both states (one tokenizer, and both models fit one 15 GiB slot in BF16).

## KV-Cache Quantization <a id="sec_lm_kv_quantization" name="sec_lm_kv_quantization"></a>


The reader has the int4 decoder of [A Fast Decoder on One GPU](#sec_lm_fast_decoder), whose Qwen3-0.6B weights are 0.55 GB, and a byte ledger that counts the cache beside the weights. For Qwen3-4B at 32,768 tokens the ledger's cache is 4.83 GB on 8.05 GB of weights; for the int4 Qwen3-0.6B model the cache overtakes the weights at about 4,800 tokens ($0.55\ \text{GB} / 112\ \text{KiB per token}$), and at 8,192 tokens an ideal five-times-smaller cache would cut the bandwidth-bound step's bytes from 1.49 GB to 0.74 GB, a predicted 2.0 times speedup. The question of this section is how many bits each stored number needs, and the closing question is whether some entries can be dropped altogether.

### Two Levers after Training <a id="kvq-levers" name="kvq-levers"></a>

After training there are two ways to shrink a cache: fewer **bits per element**, the subject of this section, or fewer **entries**, the subject of [KV-Cache Eviction and Selective Reading](#sec_lm_kv_eviction). Both reduce the bytes the cache occupies in memory; only a **fused kernel** that dequantizes inside the attention read turns the smaller stored form into fewer bytes read per step. A simulated cache that stores codes and calls `dequantize` before the attention kernel runs the same BF16 arithmetic on a smaller tensor, and its dequantizing `view` is slower than BF16, not faster; the notebook labels every quantized-cache speed as a **ledger prediction** unless the kernel exercise of [Decode Attention Kernels](#sec_lm_decode_kernels) is run. The ledger takes the cache's bit width as an argument, `d2l.decode_ledger(..., kv_bits=)`, and the cache's `nbytes` reports the bytes honestly stored: codes, scales, zero points, the full-precision residual window and any padding.

### Where the Keys' Error Comes From <a id="kvq-error" name="kvq-error"></a>

A key cache stores, for each layer, head and token, a vector of $d\_h$ channels. Across a group of $G$ consecutive tokens a few key channels are large in **every** token — persistent channel outliers — so a per-token scale set from the largest channel wastes most of the grid on the rest of that token, while a **per-channel** scale taken over the group's $G$ tokens divides the outlier out. Values are the other shape: their large entries move from token to token and are not concentrated in a few channels, so a per-token scale is the right one and a per-channel scale keeps paying for the one token that was large in each channel. The cache-reduction table of [The KV Cache and Cache Reduction](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache) lists this asymmetric assignment — keys per channel, values per token — citing KIVI; this section measures it. The quantizers are the uniform group-wise grids of [Quantized Fine-Tuning](24_chapter_lm-07-finetuning.md#sec_lm_qlora): a scale (and zero point, for the asymmetric grid) per group, the error $\Delta^2 / 12$ of a uniform step restated and not re-derived, and `d2l.quantize_groupwise` / `d2l.dequantize_groupwise` with `d2l.pack_bits` / `d2l.unpack_bits` for the packed layout.

The measured attention-output error makes the asymmetry quantitative. Over 200 sampled layer-head slices of Qwen3-0.6B, the relative error of the attention output $o = \mathrm{softmax}(qK^\top/\sqrt{d\_h}) V$, for keys quantized per token against per channel (chunks of 32 tokens) and values quantized per token against per channel, on a $2 \times 2$ grid at 2 and 4 bits:

| bits | key scale | value per token | value per channel |
|---|---|---|---|
| 4 | per token | 0.018 | 0.021 |
| 4 | per channel, group 32 | 0.0046 | 0.016 |
| 2 | per token | 0.075 | 0.086 |
| 2 | per channel, group 32 | 0.019 | 0.068 |

Every row is far from every other: the best cell in each bit pair is per-channel keys with per-token values, and the worst is per-token keys with per-channel values. At four bits the asymmetric scheme divides the output error by about four over the naive per-token grid (0.0046 against 0.018); at two bits by about four as well. The least-squares reading is the same as in [Activation Outliers and Equivalent Rescaling](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers): a scale can only remove an outlier along the axis it indexes, and the keys' outliers live along channels while the values' live along tokens.

### The KIVI Cache and Its Bytes <a id="kvq-kivi" name="kvq-kivi"></a>

`d2l.QuantKVCache` implements the KIVI layout as a `KVCache` backend installed through `KVPolicy.make_cache`:

- **Keys** are grouped along the token axis in chunks of $G$ (32 in the notebook) and quantized per channel within a chunk: each chunk carries one fp16 scale and one fp16 zero per channel. The scale divides the channel's outlier out, as the error grid showed.
- **Values** are grouped along the channel axis within each token and quantized per token: one fp16 scale and zero per token.
- **A residual window** of the most recent $R$ tokens (128 in the notebook) is stored in full BF16. The tokens that matter most to the next prediction — and whose statistics have not been averaged over a chunk yet — pay no quantization error; when the window fills, a **flush** rule quantizes the oldest chunk and moves the window forward.
- Codes are packed with `d2l.pack_bits`; the cache's `nbytes` adds the scales, zeros, the window and any padding to the codes.

The byte accounting is the part to read carefully. At 2 bits with $G = 32$ and an fp16 scale and zero per chunk, a key element costs $2 + 32/32 = 3$ bits — the metadata is one full bit per element; a value element costs $2 + 32/128 = 2.25$ bits; averaged over keys and values the cache is 2.6 bits per element. The 128-token residual window of BF16 adds $(16 - 2.6) \times 128 / L$ bits per stored element: 0.21 at $L = 8{,}192$ and 0.05 at $L = 32{,}768$, so a "2-bit" KIVI cache at 8,192 tokens is a **2.8-bit** cache — about three bits effective, five to six times smaller than BF16 (3.2 bits at worst). At four bits the same arithmetic gives 4.6 bits averaged with the window negligible at long context. The exercise counts the Qwen3-0.6B cache at batch 4 and 8,192 tokens both ways. The figure `fig_lm_kvq_layout` draws one KIVI block: keys grouped along tokens with a channel scale, values grouped along channels with a token scale, and the residual window at the end.

### Quantizing before the Rotary Rotation <a id="kvq-prerope" name="kvq-prerope"></a>

The keys' channel outliers are a property of the **unrotated** key. The rotary embedding of [Positional Information](16_chapter_attention-02-positional-information.md#sec_positional-information) rotates each channel pair $i$ by an angle $\varphi = \omega\_i \cdot \mathrm{pos}$, with $\omega\_i = \theta\_{\text{base}}^{-2i/d\_h}$ (pair index $i = 0, \dots, d\_h/2 - 1$; for Qwen3's head width 128 and base $10^6$, the pairs whose wavelength exceeds the context are the static ones quoted there). Take a pair $(x, y)$ with $\lvert x \rvert \gg \lvert y \rvert$. After rotation by $\varphi$,

$$x' = x \cos\varphi - y \sin\varphi, \qquad y' = x \sin\varphi + y \cos\varphi.$$

The small channel $y'$ has become a mixture that contains the large $x$ times $\sin\varphi$. Over a group of $G$ consecutive tokens, $\varphi$ sweeps a span $G \omega\_i$, and the per-channel range of $y'$ over the group grows from about $\lvert y \rvert$ to about $\lvert x \rvert \cdot \min(1, \max\lvert \sin\varphi \rvert)$: once the span clears half a period, $\lvert x \rvert$ lands in the small channel and the channel-wise range is as large as its partner's. Pairs whose frequency satisfies $G \omega\_i \ge \pi$ lose the per-channel structure within a group. Solving $G \omega\_i = \pi$ for the pair index gives

$$i^\ast = \frac{d\_h}{2}\\,\frac{\ln(G / \pi)}{\ln \theta\_{\text{base}}} \approx \frac{128}{2} \cdot \frac{\ln(32/\pi)}{\ln 10^6} \approx 10.8,$$

so for $G = 32$ and base $10^6$ the structure survives for the first ten pairs and is gone from pair 11 of 64 on. The smallest case makes the grid consequence concrete: $(10, 0.1)$ rotated by $45^\circ$ becomes $(7.0, 7.1)$, and a 2-bit per-channel grid on the second channel goes from a range of 0.1 — a step of about 0.07 — to a range of 7.1 and a step of 4.7. That pair can no longer be quantized at all in the rotated basis.

The remedy is to quantize keys **before** the rotation. A cache with `stores_pre_rope = True` stores the unrotated keys on append; the generator rotates the key block after `view`, in the attention kernel or just before it, so the quantizer sees the channel structure and the rotation happens on dequantized values. The price is a rotation pass at read time: for each key block the reader applies the position-dependent pair rotation to $d\_h$ channels, extra operations and temporary traffic the notebook measures, and it needs the position of every token in the block. KVQuant introduces the same pre-rotation keys with non-uniform grids and is the one-difference relative here; its keeping a few outlier channels dense (below) is another.

### FP8 and the Production Point <a id="kvq-fp8" name="kvq-fp8"></a>

The cache format production engines ship is **FP8**: E4M3 or E5M2 keys and values, with a per-tensor or per-channel scale, calibrated or fixed, and a list of layers the engine skips when quantization hurts them. FP8 multiplies natively on Ada and Hopper; on A100 it is storage only, with the arithmetic emulated — the hardware table of [Section 21.3](24_chapter_lm-04-pretraining.md#sec_lm_low_precision) draws the line. At eight bits the cache is half its BF16 bytes and its error on the notebook's slices is below the resolution of every task; the notebook runs the FP8 rows on the Ada slot and skips them on an A100 with that reason printed. The one-difference relatives to FP8 are the calibrated per-layer scale and the skipped layers (vLLM's quantized-cache documentation is the reference), and KVQuant's dense outlier channels: keep the few channels whose range dominates in higher precision and quantize the rest, which trades a small irregularity in the layout for the outliers that a single scale would otherwise carry. The production oracles are `kvpress` and the Transformers quantized-cache backends, both optional and imported behind a try/except; the notebook's own cache is compared against them on the same instances where they load.

### What the Notebook Measures <a id="kvq-notebook" name="kvq-notebook"></a>

The notebook asks at which bit width and scheme the cache loses nothing measurable on retrieval and question-answering tasks, and how many bytes the choice saves. The model is Qwen3-4B, the smallest size for which the Qwen3 report publishes RULER scores, at 4,096 tokens live, with 8,192 and 2,048 taken from the committed grid; Qwen3-0.6B is the T0-sized dry run. Batch 4 at 8,192 tokens fits the 15 GiB slot: 7.5 GiB of BF16 weights plus 4.5 GiB of cache makes 12.0 GiB, and the snapshot of one prefill adds 1.2 GB (batch 2 if the measured peak exceeds it). The tasks come from `d2l.ruler_task` with the book corpus as haystack — single needle, multi-key needle, variable tracking, common-words extraction — plus SQuAD and HotpotQA questions regenerated at build time from ids and seeds (never committed as text, because of their licences), and the book QA set of `d2l.book_qa` ([The Book as a Corpus](24_chapter_lm-02-encoders.md#subsec_lm_book_corpus), [A Question Set over the Book](24_chapter_lm-02-encoders.md#subsec_lm_book_qa)). Thirty instances per task run live, 100 in the committed grid; the chat template has thinking disabled with a plain completion format as the fallback, and a check confirms that the full-cache baseline is not hurt by the template. `d2l.kv_sweep` prefills each instance once, snapshots the cache, and branches every configuration from the snapshot, so the prefill cost is paid once per instance; the notebook prints the projected prefill count and branch count first and falls back to 20 instances if the 15-minute budget is exceeded.

The sweep is full BF16; 8-bit per token; 4 and 2 bits as naive per-token, KIVI, and KIVI with pre-rotation keys; and FP8 where it is native. The accuracy table is the relative accuracy against the full-cache baseline, with a cluster-bootstrap interval over instances:

| cache | effective bits (window included) | bytes at 32,768 tokens, 4B | relative accuracy, retrieval | relative accuracy, book QA |
|---|---|---|---|---|
| BF16 | 16 | 4.83 GB | 1.000 | 1.000 |
| FP8 per-tensor | 8 | 2.42 GB | 0.998 | 0.999 |
| 8-bit per token | 8.25 | 2.49 GB | 0.996 | 0.998 |
| 4-bit naive per token | 4.25 | 1.28 GB | 0.94 | 0.96 |
| 4-bit KIVI | 4.7 | 1.42 GB | 0.995 (0.989, 1.002) | 0.997 (0.993, 1.001) |
| 4-bit KIVI, pre-rotation keys | 4.7 | 1.42 GB | 0.996 (0.990, 1.002) | 0.997 (0.993, 1.001) |
| 2-bit naive per token | 2.25 | 0.68 GB | 0.62 | 0.71 |
| 2-bit KIVI | 2.7 | 0.81 GB | 0.978 (0.966, 0.990) | 0.988 (0.978, 0.997) |
| 2-bit KIVI, pre-rotation keys | 2.7 | 0.81 GB | 0.986 (0.975, 0.997) | 0.991 (0.982, 1.000) |

The channel-ranges cell confirms the derivation before the task results are read: per-channel key ranges before and after the rotation, as a heat map and as the ratio of the post-rotation to the pre-rotation range by pair index, stay near one for the first ten pairs and jump at pair 11 of 64 for a 32-token group and base $10^6$, the predicted knee. The figure `fig_lm_kvq_channels` draws the heat map at two layers, before and after the rotation.

The claims that survive the noise are these, each a paired relative-accuracy difference with a cluster-bootstrap interval over instances. **4-bit KIVI loses nothing the interval can resolve on every task** — every interval of the relative accuracy contains one, the direction from KIVI. **At 2 bits KIVI is far above naive per-token** (0.978 against 0.62 on retrieval), and **pre-rotation keys help further** (0.986 against 0.978, the direction measured and the mechanism the range analysis above). Tasks whose uncompressed accuracy is below 0.3 are excluded by a pre-registered rule and listed — two of the eight, a multi-key needle setting and a variable-tracking setting, had baselines of 0.24 and 0.18 — so no relative accuracy is reported for them. On the byte side, the cache's `nbytes` agrees with the table's effective-bit column to the percent, including the scales, zeros and the residual window. Decode speed for quantized caches is a ledger prediction and is labelled so in the table; the one measured kernel speed is the open exercise's Triton kernel. Both axes are reported side by side, perplexity-like generation drift and task accuracy, because a 2-bit cache judged on one alone hides a failure on the other; the sweep table is kept as a Parquet artifact with the instance ids and seeds. The reused pieces are `d2l.FastGenerator`, the `KVCache` protocol with `stores_pre_rope`, `KVPolicy` and `d2l.decode_ledger(..., kv_bits=)` from [A Fast Decoder on One GPU](#sec_lm_fast_decoder); the group-wise quantization vocabulary of [Quantized Fine-Tuning](24_chapter_lm-07-finetuning.md#sec_lm_qlora); `d2l.book_corpus` and `d2l.book_qa`; and `d2l.EvalSuite` and `d2l.paired_bootstrap` from [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites). The additions are `d2l.quantize_groupwise`, `d2l.dequantize_groupwise`, `d2l.pack_bits`, `d2l.unpack_bits`, `d2l.QuantKVCache`, `d2l.ruler_task`, `d2l.ruler_score` and `d2l.kv_sweep` (shared with [KV-Cache Eviction and Selective Reading](#sec_lm_kv_eviction), owned here). The figures are the channel heat map `fig_lm_kvq_channels`, the layout `fig_lm_kvq_layout`, and the plot `fig_lm_kvq_accuracy` of relative accuracy against the fraction of KV bytes for every scheme and bit width, in three task panels.

<!-- Figure slot: fig_lm_kvq_channels: heat map of per-channel key ranges over a 32-token group at two layers, before and after the rotation. -->
<!-- Figure slot: fig_lm_kvq_layout: one KIVI block: keys grouped along tokens with a channel scale, values grouped along channels with a token scale, the residual window. -->
<!-- Figure slot: fig_lm_kvq_accuracy: relative accuracy against KV bytes fraction per scheme and bit width, three task panels. -->

### Summary <a id="summary-6" name="summary-6"></a>

- After training the cache can be shrunk by bits per element (this section) or entries (12.7); stored bytes fall in both, but only a fused dequantizing kernel turns them into fewer bytes read per step, so quantized-cache speed is a ledger prediction until a kernel is run.
- Keys have persistent channel outliers across a group of tokens and values have token-varying ones: quantize keys per channel over a chunk of 32 tokens and values per token. Measured attention-output error falls from 0.018 to 0.0046 at 4 bits and from 0.075 to 0.019 at 2 bits for that asymmetric pair.
- KIVI stores keys per-channel per chunk, values per token, a BF16 residual window of 128 tokens, and packed codes; with fp16 scale and zero per group of 32 the 2-bit cache costs 3 bits per key, 2.25 per value, 2.6 averaged and 2.8 with the window at 8,192 tokens — about three bits effective, five to six times smaller than BF16.
- Rotation mixes each channel pair by $\omega\_i \cdot \mathrm{pos}$; for a pair $(x, y)$ with $\lvert x \rvert \gg \lvert y \rvert$ the small channel's range over $G$ tokens grows to about $\lvert x \rvert$ once $G \omega\_i \ge \pi$, at pair index $i^\ast \approx 11$ of 64 for $G = 32$ and base $10^6$; `stores_pre_rope = True` quantizes before the rotation and pays a rotation pass at read time.
- FP8 keys and values are the production point (native on Ada and Hopper, storage only on A100), with calibrated per-layer scales and skipped layers; KVQuant's dense outlier channels and pre-rotation keys are the one-difference relatives.
- On Qwen3-4B, 4-bit KIVI loses nothing the cluster-bootstrap interval resolves on every task, 2-bit KIVI stays far above naive per-token (0.978 against 0.62), and pre-rotation keys help further (0.986); tasks with a baseline below 0.3 are excluded by a pre-registered rule and listed.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(check) The size of a quantized cache.** Compute the KV bytes of Qwen3-0.6B at batch 4 and 8,192 tokens in BF16, and for 2-bit KIVI with groups of 32 and a 128-token residual, including scales, zeros and the window. Show that the effective width is about three bits and the reduction about five times.
1. **(check) Scores under GQA.** Under grouped-query attention the $g$ query heads of a group share one KV head's keys. Explain why a cache error must be scored by aggregating the $g$ query heads' outputs for that KV head rather than averaging per-query-head scores, and how the same aggregation is needed in [KV-Cache Eviction and Selective Reading](#sec_lm_kv_eviction).
1. **(derive) The rotation knee.** From $x' = x\cos\varphi - y\sin\varphi$, $y' = x\sin\varphi + y\cos\varphi$ with $\varphi = \omega\_i \cdot \mathrm{pos}$ and $\omega\_i = \theta\_{\text{base}}^{-2i/d\_h}$, derive the range of the small channel over a group of $G$ tokens, and the pair index $i^\ast$ at which $G \omega\_i = \pi$; evaluate for $G = 32$, $d\_h = 128$ and base $10^6$ (about 10.8, the eleventh pair). Check the $(10, 0.1)$ at $45^\circ$ example and the two 2-bit steps (0.07 and 4.7).
1. **(derive) Arithmetic intensity of a 3-bit decode attention.** With $g$ query heads per KV head, a cache of $L$ tokens at $d\_h$ channels, and a head width, derive the arithmetic intensity of the decode-attention kernel at 16 bits and at 3 effective bits with two extra dequantization operations per element; compare with the host's ridge point and say at which context the CUDA cores, not the bytes, become the bottleneck.
1. **(measure) Attention sinks in a 2-bit cache.** Keep the sink tokens of the cache (the initial tokens a head attends to as a resting place) in BF16 inside an otherwise 2-bit KIVI cache, and report the accuracy change on the single-needle and multi-question tasks against the uniform 2-bit cache.
1. **(measure) Group size at 2 bits.** Sweep the key chunk size $G \in \lbrace 32, 64, 128 \rbrace$ at 2 bits, and plot task accuracy against the cache's `nbytes` including the group's metadata; find the group size on the frontier.
1. **(open) A fused 4-bit decode kernel.** Complete the int8 kernel exercise of [Decode Attention Kernels](#sec_lm_decode_kernels) for 4-bit packed keys and values with per-group scales: load codes in the kernel, dequantize in registers inside the attention loop, match the BF16 kernel's output within the quantization error, and report measured tokens per second against the ledger's prediction.

## KV-Cache Eviction and Selective Reading <a id="sec_lm_kv_eviction" name="sec_lm_kv_eviction"></a>


The reader has the four-bit cache of [KV-Cache Quantization](#sec_lm_kv_quantization), which cuts the cache's bytes by four and loses nothing measurable, and no further without task losses. The opening cell turns to dropping entries instead of shrinking them. For one layer of Qwen3-4B over a 4,096-token prompt it prints two numbers: the last 32 queries put 91.6 percent of their attention mass on the 256 most-attended entries (a sixteenth of the context), and the top-256 set those queries select overlaps the top-256 set that the **next** 32 queries will need by 88 percent. The question of this section is whether the rest of the cache can be dropped; the closing question is what happens when a second, different question arrives over the same context.

### The Bound for Dropping Entries <a id="kve-bound" name="kve-bound"></a>

Fix one query and one KV head. The attention weights over the stored entries sum to one; split the entries into the kept set $K$ and the dropped set $E$, let $m = \sum\_{t \in E} a\_t$ be the dropped attention mass, and let $\hat o$ be the output renormalized over the kept entries, $\hat o = \sum\_{t \in K} a\_t v\_t / (1 - m)$. The full output is $o = (1 - m)\hat o + \sum\_{t \in E} a\_t v\_t$, so

$$o - \hat o = \sum\_{t \in E} a\_t (v\_t - \hat o), \qquad \lVert o - \hat o \rVert \le \sum\_{t \in E} a\_t \lVert v\_t - \hat o \rVert \le m \max\_{t \in E} \lVert v\_t - \hat o \rVert \le 2 m \max\_{t} \lVert v\_t \rVert,$$

the last step because $\hat o$ is a convex combination of kept values and so $\lVert \hat o \rVert \le \max\_t \lVert v\_t \rVert$ and $\lVert v\_t - \hat o \rVert \le \lVert v\_t \rVert + \lVert \hat o \rVert \le 2 \max\_t \lVert v\_t \rVert$. The error of dropping entries is bounded by twice the dropped attention mass times the largest value norm.

The bound is tight, and the smallest case shows it. Three entries with attention masses $(0.6, 0.3, 0.1)$ and the third dropped ($m = 0.1$): let the kept values be $v\_1 = v\_2 = (1, 0)$ and the dropped one $v\_3 = (-1, 0)$, pointing away from the rest. Then $\hat o = (1, 0)$ and $o = 0.9(1, 0) + 0.1(-1, 0) = (0.8, 0)$, so $\lVert o - \hat o \rVert = 0.2 = 2 m \max\_t \lVert v\_t \rVert$ with $m = 0.1$ and $\max \lVert v\_t \rVert = 1$. A dropped entry whose value points away from the others — and the attention sinks of [Attention Circuits](16_chapter_attention-02-positional-information.md#sec_what-attention-computes), whose values have small norm, are the friendlier case — is what reaches the bound. The practical rule follows: for a fixed number of kept entries the bound is minimized by keeping the largest-mass entries, and a policy is a way of guessing, before the future queries arrive, which entries those will be. Three guesses are standard. The **persistence hypothesis** (H2O) says accumulated past attention predicts future attention: an entry many queries have attended to is a **heavy hitter** and will be attended to again. The **observation-window hypothesis** (SnapKV) says the last few queries preview what the answer needs: score each entry by the attention the last $w$ queries paid it, pooled over neighbouring entries. And the training-free baseline of [Axis 3: Sliding Windows and Attention Sinks](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-sinks) — a few sink tokens plus the most recent window — makes no guess at all beyond position.

### Policies, GQA and Honest Positions <a id="kve-policies" name="kve-policies"></a>

Every policy below is a `KVPolicy` object installed through the protocol of [A Fast Decoder on One GPU](#sec_lm_fast_decoder) (`needs_probs`, `prefill_probs`, `observe`, `compact`): `d2l.SinkWindowPolicy` keeps the first $s$ attention-sink tokens (4) and the most recent $w$ tokens (128); `d2l.H2OPolicy` accumulates the attention each entry receives over the queries seen so far, keeps the heavy hitters plus a recent window, and drops the lowest scorers when the cache passes its budget; `d2l.SnapKVPolicy` scores the entries during the prefill by the last $w = 32$ queries, pools the scores over neighbouring keys with a kernel of size $p$ (the notebook's default 7) and keeps the top budget plus the sinks, so the policy selects at the end of the prompt once; `d2l.RandomEvictPolicy` drops entries at random and is the control every policy must beat.

Two implementation rules are where a policy breaks. **Aggregation under GQA.** A KV head is shared by $g$ query heads — four in Qwen3-4B (32 query heads on 8 KV heads), two in Qwen3-0.6B — and the shared cache keeps one set of entries. Scores must therefore be aggregated over the $g$ query heads of the group (the sum or the max of the heads' attention, per entry) before the top-budget selection; if each query head evicted to its own top entries, the group's KV head would keep one union of entries no single head chose, a different policy that the notebook's per-head variant shows loses to aggregation on the tasks. **Positions are never renumbered.** An evicted entry leaves a hole, and the kept entries' keys carry the rotary rotation of their **original** positions; the next token's position is `pos` (the number of tokens generated so far), not `kv_len` (the number of entries a compacted cache happens to hold). Compact a cache by copying the kept columns and their original position ids, and read positions from the slot's `pos` counter; renumbering the entries silently rotates their keys by the wrong angle and changes the logits. The figure `fig_lm_kve_policies` draws one cache row with its sinks, its recent window, its heavy hitters, the evicted holes and the pages a selective read would touch.

Reading probabilities has a price. The online softmax of FlashAttention never materializes the attention weights ([Section 10.5](16_chapter_attention-02-positional-information.md#sec_attention-at-scale)), so a policy that scores entries by attention sets `needs_probs` and the prefill runs the explicit-attention path, which is much slower than the fused one: the notebook prints a 4,096-token prefill of Qwen3-4B at 2.1 s with the explicit path against 0.24 s fused. The cost is paid once per instance: `d2l.kv_sweep` prefills once, snapshots the cache, and branches every policy from the snapshot.

### Reading Less without Storing Less <a id="kve-quest" name="kve-quest"></a>

Eviction is irreversible. An entry dropped after the first question is gone, and the second question cannot recover its evidence. **Selective reading** separates reading from storage: the cache stays whole, and each query reads only the pages whose keys could score highly. Quest's page selection is the worked form. The paged layout is that of [Decode Attention Kernels](#sec_lm_decode_kernels): a cache is divided into pages of $B = 16$ tokens; for each page and each key channel the cache stores the page's channel-wise minimum and maximum of its keys ($k^{\min}\_j, k^{\max}\_j$ in BF16), computed once at prefill and updated as a page is appended. For a query $q$ the score any key in the page can reach is bounded by

$$U\_p = \frac{1}{\sqrt{d\_h}} \sum\_{j=1}^{d\_h} \max\bigl(q\_j k^{\max}\_{p,j},\\; q\_j k^{\min}\_{p,j}\bigr),$$

the per-channel largest product the page allows; the query scores all $L / B$ pages by $U\_p$, picks the top $k$ pages (four in the notebook), and `d2l.paged_decode_attention` reads only those pages' keys and values. `d2l.QuestPolicy` implements the selection as a `KVPolicy`; it stores everything and reports bytes read rather than bytes stored. The page bounds are read for every page, so the read is not free: per query and head the bounds cost $4$ bytes per channel per page against the cache's $4$ bytes per channel per token, a fraction $1/B = 6.25$ percent of a full read; the gathered pages add $k B$ tokens' keys and values; and the scoring costs about $2 d\_h$ operations per page. At $B = 16$, $k = 4$ and $L = 4{,}096$, the per-query read is 131 KB of bounds plus 33 KB of gathered keys and values, 164 KB against a full 2.10 MB — 7.8 percent, of which the bounds are four fifths — at the price of approximating the attention output by the selected pages and of keeping every stored byte. Unlike eviction, it costs per query rather than once, and a **different** question selects different pages and still finds its evidence. The exercise derives the cost as a function of $B$ and $k$.

### Measuring Capture before Accuracy <a id="kve-capture" name="kve-capture"></a>

Whether a policy keeps the right entries can be measured without running any task. The fraction of the future queries' attention mass that a kept set captures — the quantity the bound is written in — is computed offline on 50 prompts for each policy, each budget and each layer, with the explicit attention path. It is measured twice: for the same question (the future attention of the queries of the first answer) and for a **different question** appended over the same context (the future attention of a second question asked after the first). At a budget of 1/8 of a 4,096-token context the capture curves give:

| policy at budget 1/8 | same question | different question |
|---|---|---|
| random (control) | 0.125 | 0.125 |
| sinks + window (4 + 128) | 0.47 | 0.28 |
| H2O | 0.86 | 0.49 |
| SnapKV | 0.91 | 0.52 |
| future oracle | 0.96 | 0.92 |
| Quest page selection (top 4 pages of 16, per query) | 0.89 | 0.88 |

The same-question column is the whole case for eviction: H2O and SnapKV capture about nine tenths of the future mass at one eighth of the entries, close to the oracle. The different-question column is its failure: entries selected for one question hold about half the mass a new question needs, while the future oracle (which is allowed to know the new question) holds 0.92 and page selection, which reads per query, holds 0.88 of both. Persistence and observation-window selection are good predictions of the **asked** question and poor predictions of an unasked one, which is the persistence the two hypotheses assume and do not have. The figure `fig_lm_kve_capture` plots captured mass against budget for the same and the different question.

### What the Notebook Measures <a id="kve-notebook" name="kve-notebook"></a>

The notebook asks which policy keeps accuracy at the smallest cache, and whether the answer changes with the task. The model is Qwen3-4B at 4,096 tokens live, with 2,048 and 8,192 committed; the tasks and their instances are those of [KV-Cache Quantization](#sec_lm_kv_quantization) (`d2l.ruler_task`, `d2l.kv_sweep`) — single and multi-key needles, variable tracking, common-words aggregation, SQuAD and HotpotQA questions, book QA — plus a **two-question** task: one question over the book corpus is answered to completion, a second, different question is appended as a chunked prefill (the primitive of [Section 13.2](24_chapter_lm-13-serving.md#sec_lm_continuous_batching)), and the second question is scored. The question comes last in the prompt (the RULER order), except in one labelled ablation that places it before the context; the two-question task exists because a single needle rewards whatever keeps what the question asks for and says nothing about a later question.

The five policies run at budgets 1/2, 1/4, 1/8 and 1/16 of the context, with random eviction as the control; page selection is evaluated with its cache intact (its x axis is bytes **read**, not stored). Relative accuracy to the full cache at budget 1/4, with the two-question task as the second-question column:

| policy | single needle | aggregation | two questions (second) | mean |
|---|---|---|---|---|
| sinks + window | 0.95 | 0.74 | 0.49 | 0.73 |
| H2O | 0.98 | 0.82 | 0.55 | 0.78 |
| SnapKV | 0.99 | 0.85 | 0.60 | 0.81 |
| random (control) | 0.30 | 0.31 | 0.25 | 0.29 |
| Quest page selection (reads 1/8 per query) | 0.97 | 0.96 | 0.96 | 0.96 |

Every claim is a paired relative-accuracy difference with a cluster-bootstrap interval over instances. **H2O and SnapKV match the full cache on the single-needle task down to small budgets** — at 1/4 and 1/8 every interval of the difference contains zero — and **lose on aggregation and on the second question** (0.85 and 0.60 for SnapKV at 1/4, direction from the benchmarks and measured here). **Page selection holds the second question where eviction fails** (0.96 against 0.60) at a measured per-query cost: at 8,192 tokens the step's time at eviction budget 1/4 falls to 0.67 of the full-cache step on Qwen3-0.6B and 0.90 on Qwen3-4B, the ledger's prediction for the smaller entries read, while page selection's step is 0.88 of full on Qwen3-4B — the bound scoring and gathers eat part of its byte saving — and it keeps the cache intact. **The ranking by the needle alone differs from the ranking by the mean over tasks**: on the needle, SnapKV and H2O (0.99, 0.98) rank above page selection (0.97), while on the all-task mean page selection ranks first (0.96 against 0.81); both rankings are reported, the slope chart of `fig_lm_kve_accuracy` draws the two side by side, and the text says which ranking a single-needle benchmark would have produced. The random control is below every policy on every task, as it must be. Quantized caches of [KV-Cache Quantization](#sec_lm_kv_quantization) are shown on the same plots for comparison; a 4-bit KIVI cache keeps every entry and loses nothing, while eviction at 1/4 loses the second question. The figure `fig_lm_kve_accuracy` plots relative accuracy against the fraction of KV bytes for every policy, in retrieval, aggregation and second-question panels.

The reused pieces are the `KVPolicy` protocol with `needs_probs`, `prefill_probs`, `observe` and `compact` from [A Fast Decoder on One GPU](#sec_lm_fast_decoder); `d2l.kv_sweep`, `d2l.ruler_task` and `d2l.ruler_score` from [KV-Cache Quantization](#sec_lm_kv_quantization); `d2l.paged_decode_attention` from [Decode Attention Kernels](#sec_lm_decode_kernels) as the read path of page selection; and `d2l.paired_bootstrap` from [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites). The additions are `d2l.SinkWindowPolicy`, `d2l.H2OPolicy`, `d2l.SnapKVPolicy`, `d2l.RandomEvictPolicy`, `d2l.QuestPolicy` and `d2l.attention_capture`; the artifacts are the capture curves and the eviction rows of the committed sweep table. The optional production oracle is `kvpress`, whose policies can be compared on the same instances; the methods that learn the selection with the model — learned sparse attention and hybrids — are [Learned Sparse Attention](24_chapter_lm-14-architectures.md#sec_lm_sparse_attention), and the policies of this section apply to any checkpoint without training.

<!-- Figure slot: fig_lm_kve_policies: one cache row with sinks, window, heavy hitters, evicted entries, and the pages a selective read would touch. -->
<!-- Figure slot: fig_lm_kve_capture: captured future mass against budget for the same and a different question. -->
<!-- Figure slot: fig_lm_kve_accuracy: relative accuracy against KV bytes fraction per policy, with retrieval, aggregation and second-question panels, and a slope chart of the needle-only against the all-task ranking. -->

### Summary <a id="summary-7" name="summary-7"></a>

- Dropping a set of entries of attention mass $m$ changes the output by at most $2 m \max\_t \lVert v\_t \rVert$, tight when a dropped value points away from the rest: keep the largest-mass entries, and a policy is a prediction of which entries future queries will attend to.
- H2O predicts that from accumulated past attention (heavy hitters), SnapKV from the last $w$ queries pooled over neighbouring keys, and sinks plus a recent window predicts nothing beyond position; all are `KVPolicy` objects, scores are aggregated over the $g$ query heads of a KV group (4 in Qwen3-4B), kept entries keep their original positions and rotations, and the new position is `pos`, not `kv_len`.
- Reading attention probabilities needs the explicit path: a 4,096-token Qwen3-4B prefill costs 2.1 s explicit against 0.24 s fused, paid once per instance before the policies branch.
- Page selection (Quest) keeps every byte and reads per query only the top $k$ pages ranked by per-page key bounds: 164 KB against 2.10 MB per query at $B = 16$, $k = 4$, $L = 4{,}096$ (bounds four fifths of it), a per-query cost instead of an irreversible loss.
- Capture at budget 1/8: H2O 0.86 and SnapKV 0.91 of future mass for the same question, 0.49 and 0.52 for a different question; the future oracle 0.96 and 0.92; page selection 0.89 and 0.88.
- On Qwen3-4B, H2O and SnapKV match the full cache on single needle down to small budgets but lose on aggregation (0.85 SnapKV at 1/4) and the second question (0.60); page selection holds the second question (0.96) and steps at 0.88 of full decode time on Qwen3-4B against eviction's 0.90 (eviction's edge is larger on 0.6B, where the cache is a larger byte share); the needle-only ranking (eviction on top) differs from the all-task ranking (page selection on top), and both are reported; random eviction is below every policy.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **(check) Aggregation under GQA.** Qwen3-4B has 32 query heads on 8 KV heads (four query heads per group; Qwen3-0.6B has two). Explain why an entry's saliency score must be aggregated over the query heads of a group before the shared KV entry is kept or evicted, and describe what goes wrong if each query head selects its own top entries and the cache keeps the union.
1. **(check) Why positions are not renumbered.** Explain why an evicted entry's hole must not be closed by renumbering the surviving entries' positions, why the next token's rotary position is `pos` rather than `kv_len`, and what happens to the logits if the compaction renumbers.
1. **(derive) An attained bound.** Construct three entries with attention masses $(0.6, 0.3, 0.1)$ and values in the plane such that dropping the third attains $\lVert o - \hat o \rVert = 2 m \max\_t \lVert v\_t \rVert$; then give values for which the error is strictly less and say which term of the bound is loose.
1. **(derive) The per-query cost of page selection.** With pages of $B$ tokens, $L$ cached tokens, top-$k$ pages, $d\_h$ channels and BF16 bounds, derive the bytes read per query per head — bounds read, selected pages gathered — and the page-scoring operations, as fractions of a full read; evaluate at $B = 16$, $k = 4$, $L = 4{,}096$, $d\_h = 128$ (about 7.8 percent of the full read, four fifths of it bounds), and find the $B$ that minimizes the bytes read for this $k$.
1. **(measure) SnapKV's window and pooling.** Sweep the observation window $w \in \lbrace 8, 32, 128 \rbrace$ and the pooling $p \in \lbrace 1, 7, 15 \rbrace$ at budget 1/8, predicting which combination helps the second question most, and report single-needle and second-question accuracy against the bytes.
1. **(measure) The question before the context.** In one labelled ablation, place the question at the start of the prompt so it falls outside SnapKV's observation window; report the single-needle accuracy against the question-last order and say what the result implies for prompts whose question is not last.
1. **(open) A task that separates eviction from quantization.** Design a task on which a query-aware eviction at a large budget still fails while a 4-bit quantized cache succeeds — or compose SnapKV at 1/4 with 4-bit KIVI and test whether the two losses add, reporting accuracy against stored bytes and decode time.

## Inference on CPUs and Devices <a id="sec_lm_on_device" name="sec_lm_on_device"></a>


The reader has a four-bit checkpoint from Chapter 11 and the GPU decoder of [A Fast Decoder on One GPU](#sec_lm_fast_decoder), and now a laptop without a GPU. The opening cell measures the host's memory bandwidth with a 1 GB array copy repeated seven times — 50 GB/s on the build host — computes the decode ceiling for Qwen3-1.7B at BF16, Q8_0 and Q4_K_M from that bandwidth and the file sizes, and runs llama.cpp at the three formats to print measured tokens per second beside each ceiling. The questions of this section are why a laptop decodes a four-bit model at a usable speed and a 16-bit model does not, and where prefill, which is compute-bound, leaves the CPU.

### The Memory System of a Device <a id="dev-memory" name="dev-memory"></a>

The decode bound of the hardware chapter holds on any memory system: one step reads every weight once and the cache for the context it holds, so tokens per second are bounded by the device's bandwidth divided by bytes, $\beta / (W + \ell k\_{\text{KV}})$, from [eq_hw_decode_bound](19_chapter_computational-performance.md#eq_hw_decode_bound). What changes across devices is $\beta$. A GPU's HBM delivers about 1 TB/s; a laptop's dual-channel DDR5 or LPDDR5 runs at tens of GB/s; Apple silicon's unified memory sits between, at hundreds of GB/s shared by CPU, GPU and neural engine; a phone's LPDDR is tens of GB/s. The host-side discussion of [The Host](19_chapter_computational-performance.md#subsec_hw-cpu) and the order-of-magnitude table `tab_rules_of_thumb` of that chapter list the same numbers as rules of thumb, and the CPU's memory system adds two features a GPU's does not have: the number of **memory channels** is the parallelism the running threads must saturate, and latency is high enough that one core rarely reaches the bandwidth the channels offer. The notebook measures $\beta$ rather than quoting it, because a laptop's bandwidth depends on the power state; the measured value is printed beside every ceiling and the copy is repeated, and on the build's macOS host, which is CPU-only, the same cell runs the same way.

### GGUF Blocks as a Kernel's Input <a id="dev-gguf" name="dev-gguf"></a>

The four-bit formats of [GGUF Block Formats](24_chapter_lm-11-compression-01-quantization-for-inference.md#q-gguf) are designed for the kernel as much as for the file. A **Q8_0** block is 34 bytes for 32 weights: an fp16 scale and 32 int8 values (8.5 bits). A **Q4_0** block is 18 bytes for 32 weights: an fp16 scale and 32 int4 values packed in 16 bytes (4.5 bits). The **k-quants** group 256 weights into a super-block that carries sub-block scales: Q4_K is 144 bytes per 256 weights (4.5 bits) and Q6_K is 210 per 256 (6.56 bits). A **Q4_K_M** file is a mixture, not a format: the quantize tool's type mix puts Q6_K on half of the attention value and MLP down-projection tensors and Q4_K on the rest, which is why its file size falls between the pure types and why "a 4-bit file" is not one bit width per parameter — the notebook prints the effective bits of every file with `d2l.effective_bits` of [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference). The activations are quantized on the fly to 8-bit blocks of 32 with one fp16 scale each, so the inner loop of the matrix-vector product is an **integer block dot product** rather than a float multiply: it reads a block of packed weights and a block of int8 activations, multiplies integers, and applies the two scales once per block. The figure `fig_lm_device_blockdot` draws one Q4 block against one Q8 block: the nibbles unpacked, the int8 activations, the int32 accumulator and the two scales multiplying at the end.

### The Integer Block Dot Product <a id="dev-blockdot" name="dev-blockdot"></a>

For a Q4_0 weight block $w$ of 32 int4 values with fp16 scale $d\_w$ and a Q8_0 activation block $a$ of 32 int8 values with scale $d\_a$, the contribution to the output is

$$\sum\_{i=1}^{32} (d\_w w\_i)(d\_a a\_i) = d\_w d\_a \sum\_{i=1}^{32} w\_i a\_i,$$

so the float work is one multiply per 32 weights and the rest is an integer dot product. The SIMD instruction that computes it differs by host: on x86, AVX2 pairs `vpmaddubsw` with `vpmaddwd`, and AVX-512 VNNI has `vpdpbusd` for a direct int8 dot into int32; on Arm, the NEON `sdot` instruction does the same. The sixteen int4 weights arrive as eight bytes and are sign-extended to int8 in registers; the products accumulate in int32, which cannot overflow for a 32-element dot; the accumulator is scaled once by $d\_w d\_a$ at the end of the block. `d2l.block_dot_q4q8` is the reference in NumPy: on one Q4_0 tensor it matches the dequantized float product to the scale's rounding, and its throughput — about 0.8 GB/s on the build host, under two percent of the host's 50 GB/s — is the measurement that says why a compiled SIMD kernel is needed. The reference is for understanding the arithmetic, not for speed; the timings are `llama.cpp`'s kernel's.

The arithmetic intensity of the block dot decides when the SIMD units stop being idle. Per (Q4_0 weight block, Q8_0 activation block) pair the kernel does 32 multiply-adds, 64 operations, and reads $18 + 34 = 52$ bytes if both blocks are fetched for every pair: 1.23 operations per byte. In a decode matrix-vector product the activation block is reused across output rows and the weight blocks are streamed, so the bytes that matter are the 18 bytes of weights per 32 multiply-adds: 3.56 operations per byte of weights. The host's ridge point for integer arithmetic is $\pi\_{\text{int8}} / \beta$, with $\pi\_{\text{int8}}$ the aggregate SIMD integer rate: at roughly one tera-operation per second and 50 GB/s it is 20 operations per byte, so decode at batch one (3.56 operations per byte) is well inside the memory-bound regime and the kernel's ceiling is the bandwidth. At batch $b$ the operations scale with $b$ while the weight bytes do not, so the intensity is about $3.6\,b$ operations per byte and the CPU turns compute-bound at $b \approx 20 / 3.6 \approx 6$ — far below a GPU's batch of about 165 for BF16, where the intensity is one operation per byte per row of the batch and the ridge is $165$ operations per byte. A CPU with a different core count or instruction set shifts $\pi\_{\text{int8}}$ and the ridge with it; that is why the notebook prints the host's instruction set and substitutes its measured numbers.

The rest of the kernel's shape is memory management. Weights are **memory-mapped** from the GGUF file with no copy into an allocated tensor: the kernel reads the pages the operating system brings in, and a file that fits the page cache is read from DRAM at $\beta$ on every subsequent token. The threads split the output rows of each matrix, so **decode saturates at a thread count near the memory-channel count** — a few threads already make enough outstanding requests to fill the channels, and beyond that the barrier and scheduling cost of more threads cancels the gain — while **prefill scales with the cores**, because prefill's matrix-matrix products are compute-bound and every core adds to $\pi\_{\text{int8}}$. A GPU or a neural engine matters for prefill and for batched work, where the arithmetic rate is the limit; it does not matter for single-stream decode with a long cache, which is bound by the cache bytes on every device: the cache is the same 112 KiB per token per sequence whether the CPU or the GPU holds it, and on a laptop at a long context it is read at the laptop's bandwidth.

### What the Notebook Measures <a id="dev-notebook" name="dev-notebook"></a>

The notebook asks whether decode speed on this host's CPU follows the bytes of the file, and at which thread count it saturates. `llama.cpp` is run here and nowhere else in the book's notebooks: its usage — commands, servers, flags beyond the thread count and the context — is [Local Serving](37_chapter_appendix-tools-for-deep-learning.md#subsec_model-serving-local) under [Model Serving](37_chapter_appendix-tools-for-deep-learning.md#sec_model_serving), linked once. The models are Qwen3-0.6B and Qwen3-1.7B through the pinned `llama-cpp-python` wheel; the GGUF files are `Qwen/Qwen3-0.6B-GGUF` and `Qwen/Qwen3-1.7B-GGUF` at pinned Hub revisions, Q8_0 and Q4_K_M, plus a Q2_K row for the quality side; an F16 file is converted locally with `convert_hf_to_gguf.py` at the pinned `llama.cpp` commit, and the quantize tool `llama-quantize` is named with the same commit. The host's bandwidth comes from a 1 GB array copy repeated seven times, every ceiling uses that measured value, and the core count, memory-channel count and instruction set (AVX-512 or AVX2 on the build host, NEON on the macOS host) are printed with the CPU model string.

The reference block dot runs on one Q4_0 tensor against the dequantized float product and matches to the scale's rounding; its throughput is printed as a fraction of the host's bandwidth. Decode tokens per second are measured at batch one, a 512-token context and threads from 1 to the core count, and prefill tokens per second at 1,024 tokens separately; perplexity runs on WikiText-2 windows for each format through the llama.cpp logits with the `d2l.window_nll` of [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference), on the same windows and with the same tokenizer as that section, whose hash the notebook asserts.

For Qwen3-1.7B on the 50 GB/s host at batch one and a 512-token context:

| file | size (GB) | effective bits | ceiling (tok/s) | measured decode (tok/s) | fraction of ceiling | WikiText-2 ppl |
|---|---|---|---|---|---|---|
| F16 | 3.44 | 16.0 | 14.5 | 11.2 | 77% | 11.42 |
| Q8_0 | 1.83 | 8.5 | 27.3 | 21.0 | 77% | 11.44 |
| Q4_K_M | 1.10 | 5.1 | 45.5 | 34.1 | 75% | 11.61 |
| Q2_K | 0.72 | 3.4 | 69.4 | 52.0 | 75% | 14.8 |

The decode speeds are ordered by the file's bytes and each reaches about three quarters of the bandwidth ceiling; the fraction is the kernel's efficiency on this host. Q4_K_M loses 0.17 perplexity against Q8_0 by the paired interval over windows — a stated fraction of a point, not a free lunch — while Q2_K loses 3.4 points and is committed as the row that makes the bytes-against-quality point. At a fixed byte budget the larger model in fewer bits wins on this family, the fixed-memory finding of [Bits against Parameters](24_chapter_lm-11-compression-01-quantization-for-inference.md#q-pareto) restated for the device: around a gigabyte of memory the three candidates are the 1.7B at Q4_K_M (1.10 GB, 11.61), the 0.6B at Q8_0 (0.63 GB, 16.25) and the 0.6B at F16 (1.19 GB, 16.21), and the larger model in fewer bits is the best of them. The four-bit file is usable where the 16-bit file is not, and the reason is in the size column: 1.10 GB against 3.44 GB at the same 50 GB/s.

The thread table, on the 8-core, two-channel host, for Qwen3-1.7B Q4_K_M at the same context:

| threads | decode (tok/s) | prefill, 1,024 tokens (tok/s) |
|---|---|---|
| 1 | 12.4 | 24 |
| 2 | 22.1 | 46 |
| 4 | 30.8 | 88 |
| 6 | 33.9 | 120 |
| 8 | 34.1 | 152 |

Decode saturates at four threads — near twice the two memory channels — and flattens at 34 tokens per second; prefill keeps rising with the cores, from 24 to 152 tokens per second, because it is compute-bound. At one tera-operation per second a 1,024-token prefill of the 1.7B model would be $2 \times 1.72 \times 10^9 \times 1024 \approx 3.5$ tera-operations, about 3.5 seconds; the measured 152 tokens per second corresponds to 6.7 seconds, an effective rate near half a tera-operation per second, which is what the 8-core host's integer rate reaches. At long context the cache takes over on the CPU as on the GPU: the default cache is F16, so at 16,384 tokens the 1.7B model's cache is 1.88 GB against its 1.10 GB file, and the decode ceiling falls to $50 / (1.10 + 1.88) = 16.8$ tokens per second; the exercise sweeps 512, 4,096 and 16,384 tokens to see the crossover.

The claims that survive the noise are these: decode tokens per second are ordered by file bytes and reach a stated fraction of the bandwidth ceiling (75 to 77 percent, measured, the fraction being the kernel's efficiency on this host); the thread curve saturates near the channel count for decode and keeps rising for prefill; Q4_K_M loses 0.17 of a perplexity point against Q8_0 by the paired interval; and at a fixed byte budget the 1.7B at Q4_K_M beats the 0.6B at Q8_0, measured on this family. The reused pieces are `d2l.effective_bits`, the GGUF reader and reference quantizers of [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference), its `d2l.window_nll`, and `d2l.decode_ledger` of [A Fast Decoder on One GPU](#sec_lm_fast_decoder) adapted to file bytes in place of parameter shapes. The additions are `d2l.host_bandwidth()`, `d2l.block_dot_q4q8` and `d2l.llama_cpp_bench(model_path, threads, ctx, n_tokens)`; the artifacts are the thread and format tables as JSON for the build host and, if one is available, an Apple-silicon host, each with the measured bandwidth and the CPU model string.

**Other devices.** **MLX** is the Apple-silicon counterpart of the same arithmetic: it runs the same block-scale kernels on the unified memory the CPU and GPU share, and the notebook's optional row runs the same files through mlx-lm on an Apple-silicon host, marked as such and never on the build path; its ceiling is its measured unified-memory bandwidth, and the row is compared with the CPU rows at the same formula. On a device whose DRAM is smaller than the model — a phone with four gigabytes against a four-bit 1.7B file — the one-difference relative is **streaming weights from flash**: keep a small working set of neurons' weights in DRAM, read the rest from flash in sparse chunks chosen by the activation, and accept the flash bandwidth, an order of magnitude below DRAM, in exchange for fitting a model that does not fit. The bound is the same $\beta$/bytes with a smaller $\beta$ and a bytes count that includes only what was streamed.

<!-- Figure slot: fig_lm_device_blockdot: one Q4 block times one Q8 block: nibbles, int8 activations, int32 accumulation, two scales. -->
<!-- Figure slot: fig_lm_device_decode: decode tokens per second against file gigabytes with the host's ceiling line. -->
<!-- Figure slot: fig_lm_device_threads: tokens per second against threads for decode and prefill. -->

### Summary <a id="summary-8" name="summary-8"></a>

- The decode bound $\beta / (W + \ell k\_{\text{KV}})$ holds on any memory system; what changes is $\beta$ (HBM about 1 TB/s, laptop DDR5 or LPDDR5 tens of GB/s, Apple unified memory hundreds of GB/s, phone LPDDR tens), and a CPU adds memory channels and latency as the features threads must overcome.
- GGUF blocks are kernel inputs: Q8_0 is 34 bytes per 32 weights (8.5 bits), Q4_0 18 bytes (4.5 bits), k-quants group 256 with sub-scales (Q4_K 144, Q6_K 210), and Q4_K_M mixes Q6_K and Q4_K per tensor; activations are quantized on the fly to 8-bit blocks of 32.
- The integer block dot computes $\sum (d\_w w\_i)(d\_a a\_i) = d\_w d\_a \sum w\_i a\_i$ in int32 with AVX2/AVX-512 VNNI or NEON instructions; 64 operations per 52 bytes (1.23 ops per byte fresh, 3.56 per weight byte) is far below a CPU ridge of about 20 ops per byte, so batch-one decode is memory-bound while CPU decode turns compute-bound near batch 6 (against a GPU's 165).
- Weights are memory-mapped; decode saturates near the memory-channel count (four threads on the two-channel host, 34 tokens per second) while prefill scales with cores (24 to 152 tokens per second from 1 to 8 threads); the cache binds on long context on the CPU as on the GPU (1.88 GB against 1.10 GB at 16,384 tokens).
- Measured on the 50 GB/s host for Qwen3-1.7B: F16 3.44 GB at 11.2 tokens per second, Q8_0 1.83 GB at 21.0, Q4_K_M 1.10 GB at 34.1, Q2_K 0.72 GB at 52.0 — about 75 to 77 percent of each ceiling; Q4_K_M loses 0.17 perplexity against Q8_0, Q2_K 3.4; at a fixed byte budget the 1.7B at Q4_K_M (11.61) beats the 0.6B at Q8_0 (16.25) and at F16 (16.21).
- MLX on Apple silicon is the same arithmetic on unified memory, optional and never on the build path; streaming weights from flash is the relative for a device whose DRAM is smaller than the model.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. **(check) Ceilings on three devices.** Compute the decode ceiling of Qwen3-8B at Q4_K_M on a laptop with 100 GB/s of bandwidth and on a phone with 50 GB/s; then find the largest Qwen3 model that fits 16 GB of unified memory at four bits with a 4,096-token cache, using the per-model weights and the 144 KiB per token of Qwen3-4B and the 112 KiB of the smaller models.
1. **(derive) The intensity of the block dot and the SIMD ridge.** Derive the arithmetic intensity of the Q4_0 by Q8_0 block dot counting the weight and activation bytes fresh (64 operations per 52 bytes) and with the activation block reused across rows (3.56 operations per weight byte); at the host's measured bandwidth, find the aggregate SIMD integer rate at which batch-one decode becomes compute-bound, and compare it with the rate one AVX-512 VNNI core sustains.
1. **(derive) The CPU batch ridge.** With weights at $b\_w$ bytes per weight and a decode batch of $b$, derive the intensity $2b / b\_w$ and the batch at which a CPU with integer rate $\pi\_{\text{int8}}$ and bandwidth $\beta$ turns compute-bound; evaluate for Q4_K_M (0.64 bytes per weight), 1 TOPS and 50 GB/s (about 6), and compare with the GPU's 165.
1. **(measure) The cache takes over on the CPU.** Measure decode tokens per second at contexts 512, 4,096 and 16,384 for Qwen3-1.7B Q4_K_M, and plot it against the bytes of weights plus cache with the host's ceiling line; at which context does the cache exceed the file's bytes?
1. **(measure) The Apple-silicon path.** If an Apple-silicon host is available, run the same files through mlx-lm, measure its unified-memory bandwidth with the same copy, and compare the tokens per second with the CPU rows at the same ceiling formula; mark the row as an optional host.
1. **(open) Deploy the compressed checkpoint.** Convert the mini-assignment's compressed Qwen3-1.7B from Chapter 11 to a GGUF file, run it with `d2l.llama_cpp_bench`, report tokens per second against the ceiling, and list the quantization type per tensor; compare the effective bits of the file with the checkpoint's.
