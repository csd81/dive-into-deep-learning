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
