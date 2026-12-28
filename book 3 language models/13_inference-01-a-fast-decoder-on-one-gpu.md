# Efficient Inference — Part 1 of 3

Part 1 of 3 of [Efficient Inference](13_inference.md).

## A Fast Decoder on One GPU <a id="sec_lm_fast_decoder" name="sec_lm_fast_decoder"></a>

The reader runs `generate_cached` from
[The KV Cache and Cache Reduction](03_transformers-01-the-transformer-block.md#sec_kv-cache)
on Qwen3-0.6B and sees a few hundred tokens per second against a bound of
about 840: 1.19 GB of BF16 weights read at about 1 TB/s give the ceiling,
because single-stream decode reads every weight once per token. The opening
cell prints that ratio and two numbers from a ten-step profile: kernel launches
per step and the fraction of wall time the GPU ran anything at all. This
section asks where the rest of the time goes and how to remove each piece; it
closes with a second request arriving on the same GPU.

### The Byte Ledger of a Step <a id="fast-ledger" name="fast-ledger"></a>

A decode step reads every weight tensor once — blocks, output matrix, norms —
and reads the key–value cache once for its context. For $W$ weight bytes,
context length $\ell$ and $k\_{\text{KV}}$ cache bytes per token over all layers
($2 L H\_{kv} d\_h e$), the bytes crossing memory in one step are

$$B\_{\text{step}} = W + \ell k\_{\text{KV}},$$

and the bound is $\beta / B\_{\text{step}}$ tokens per second
([eq_hw_decode_bound](05_computational-performance.md#eq_hw_decode_bound)).
In a tied model the output head is the embedding matrix: the embedding
*lookup* reads one row, but the *head* multiplies by every vocabulary entry, so
the tied matrix's 311 MB is read for every decoded token — 26% of Qwen3-0.6B's
bytes, which caps the gain from quantizing the blocks alone. The profiler's
kernel census is the to-do list for the rest of the section.

| stage | what changes | bytes read per step |
|---|---|---|
| eager `generate` | dynamic cache, per-step Python | $W + \ell k\_{\text{KV}}$ plus allocations |
| static cache, eager | preallocated slab, device positions | $W + \ell k\_{\text{KV}}$ |
| CUDA graph | no host gaps between kernels | same, at the bound |
| length buckets | no empty cache columns | $W + \ell\_{\text{true}} k\_{\text{KV}}$ |
| int8 blocks | packed weights, dequantize in kernel | $W\_{\text{8-bit}} + \ell k\_{\text{KV}}$ |

### A Static Cache and One Forward Primitive <a id="fast-cache" name="fast-cache"></a>

The cached loop of `sec_kv-cache` allocates cache tensors as the sequence grows
and passes positions from the host. A fast decoder fixes both: one contiguous
slab per slot sized for the maximum context, and positions kept as device
tensors so the whole step's state lives on the GPU. The mask for a step of $T$
tokens at positions $p\_0, \ldots$ is $j \le \text{kv\\_len} + t$ — a causal mask
for prefill, every key for decode. One primitive, `forward(tokens, pos)`, serves
all uses: prefill with $T = n$, decode with $T = 1$, and later verification with
$T = \gamma + 1$. Padded prefill batches pass per-row positions so a short
prompt sees the same keys as it would alone.

`d2l.FastGenerator` wraps this primitive with the slots and the per-slot
position and length counters; `d2l.StaticKVCache` implements the `d2l.KVCache`
protocol (`append`, `view`, `copy_slot`, `copy_cols`, `reset`, `nbytes`),
`d2l.KVPolicy` chooses a cache, and `d2l.rope_tables` precomputes rotary tables.
Attention is still the eager reference here; the `attn` option (`'einsum'`,
`'sdpa'`, `'flash_kvcache'`, `'split_kv'`, `'flashinfer'`) is declared now and
filled in 29.2.

### CUDA Graphs and Launch Overhead <a id="fast-graphs" name="fast-graphs"></a>

A decode step is a stack of small kernels the host launches one by one. With $n$ kernels of GPU duration $g\_i$ enqueued every $c$ seconds, the step ends when the last drains,

$$T = \max\_i \left(i c + \sum\_{j \ge i} g\_j\right) \ge \max\left(\sum\_i g\_i,\ n c + g\_n\right).$$

If $n c > \sum g\_i$ the step is CPU-bound and replaying a captured graph removes about $n(c - c\_g)$ of the wait; otherwise a graph changes nothing — graphs remove gaps, not kernel time. With 20 kernels of 10 µs and $c = 8$ µs the step is GPU-bound at 200 µs; at $c = 20$ µs it is CPU-bound near 400 µs, and a graph brings it back near 200 µs.

Graphs require static state and no host synchronization; they are captured per batch size and length bucket, with sampling outside (its result is host data). A captured Python integer replays stale forever, so position must be a device tensor; a test advances it across three replays and checks the cache column. Timing follows the performance chapter: synchronize, warm up, interleave repetitions with min and max, and report compile-plus-capture latency separately. `torch.compile(mode='reduce-overhead')` is compared with manual capture; if a quantized tensor subclass defeats capture, the report says so and falls back to eager with overhead stated.

### Wasted Bytes and Length Buckets <a id="fast-buckets" name="fast-buckets"></a>

A static cache takes the maximum length as part of its shape. A slab sized for
8,192 tokens with a request at 300 makes the attention kernel read thousands of
empty columns at full bandwidth. Length buckets restore the
$W + \ell\_{\text{true}} k\_{\text{KV}}$ line: a request uses a graph and slab
sized to its bucket, at the price of one graph and one pool allocation per
bucket. Geometric buckets of ratio 2 waste on average about a quarter of cache
bytes; the exercise derives the fraction and the ratio balancing waste against
pool cost. Bucketing helps only while the true context is short against the
maximum. A forgotten `contiguous()` on a sliced cache view copies the cache
every step, a leak the profiler's kernel list catches.

### Fewer Bytes: Weight-Only Kernels <a id="fast-quant" name="fast-quant"></a>

The second way to move the bound is to read fewer weight bytes. Weight-only
int8 and int4 formats pack weights and dequantize inside the matrix multiply —
tinygemm is the int4 kernel here, and Marlin stays near its byte ratio up to
batch 16 or 32. If a fraction $f$ of bytes is compressed by a factor $r$, the
speedup is

$$\frac{1}{(1 - f) + f / r}.$$

For Qwen3-0.6B with int4 on the blocks alone this is 2.19 times at zero context
and 1.44 at 8,192 tokens of cache, because the uncompressed tied head is 26% of
the bytes and the cache joins the ledger. Quantizing the head is possible only
by untying the tied matrix first; `quantize_head=True` must untie explicitly and
a test checks the embedding lookup is still BF16. The arithmetic bound caps
int8 and int4 at less than 1.59 and 2.19 times without a quantized head; the
quality cost of the head is measured on a 64k-token slice of the book corpus
with top-1 agreement against the float32 reference (98% is the screening line;
int4 may fail and the table says so).

### From One Stream to Many <a id="fast-batch" name="fast-batch"></a>

The same decoder, given a batch of prompts, shows the serving problem of
Chapter 30. Throughput rises with batch size until the arithmetic term of the
roofline takes over, following the hardware chapter's step-time model
`d2l.ServingModel(...).decode_step(b, L)`. The notebook's last cell measures
`generate` on eight prompts against batch size with the model overlaid: the
single-stream bound and the batching behaviour are two ends of one curve, and
Chapter 30 fills the middle with scheduling.

### What the Notebook Measures <a id="fast-notebook" name="fast-notebook"></a>

The notebook asks how close to its byte-ledger bound each change brings
Qwen3-0.6B at batch one. The prompts are 16 headings from the book corpus
(`d2l.book_corpus`), each generating 256 greedy tokens. Correctness comes before
speed: `FastGenerator(mode='eager')` in float32 with TF32 off matches the full
forward at ten prompt lengths including 1 and a cache-filling prompt (relative
error below $10^{-5}$), matches `forward_cached`, produces padded-batch per-row
logits equal to single-prompt logits, replays a graph bitwise equal to eager in
BF16 (`torch.equal`), and matches `generate_cached` greedily on 20 prompts.

The eleven stages each change one thing, are timed seven times interleaved, and
recompute their own bound: Transformers eager dynamic cache; book
`generate_cached`; `FastGenerator` eager static cache; fused QKV and gate-up
projections; `torch.compile` without graphs; manual CUDA graph; length buckets;
int8 blocks; int4 blocks with BF16 head; int4 head; and Transformers static
cache plus compile. Rows report tokens per second (median, min, max), bytes per
step, percent of bound, GPU-busy fraction, kernels per step, and for quantized
rows the NLL on a 64k-token slice and top-1 agreement. A sixth cell plots decode
time against true context at max length 8,192 with and without buckets; a
seventh measures throughput against batch. Claims survive only when min–max
intervals do not overlap.

### The Roofline of a Decode Step <a id="fast-roofline" name="fast-roofline"></a>

A decode step is one matrix-vector product per weight matrix. Write $N$ for the
active parameters in the arithmetic, $\pi$ for peak arithmetic rate of the
weight format and $\beta$ for bandwidth; the step time is

$$t \ge \max\left(\frac{W + b\\,L\\,k\_{\text{KV}}}{\beta},\\; \frac{2 N b}{\pi}\right),$$

with batch $b$ and context $L$. The binding term is decided by the **arithmetic
intensity**. At batch one the intensity is roughly $2N / W$ — one operation per
byte for a sixteen-bit weight regardless of model size — against the device's
ridge point $\pi / \beta$, about 165 operations per byte for BF16 on this card.
Single-stream decode is therefore memory-bound, and only fewer bytes read or a
faster memory move it.

At larger batch the arithmetic term grows with $b$ while the weight term does
not. With the cache included, attention's arithmetic also grows with context,
and on Qwen3-0.6B at the notebook's prompt lengths the memory term stays above
the arithmetic term at every batch measured: the weight read is amortized over
the batch, but each sequence's cache read is not. At zero context the terms cross
at $b = W \beta / (2 N \pi) \approx 164$; with a 512-token cache the operations
per byte fall and throughput approaches the memory asymptote
$\beta / (L k\_{\text{KV}})$. Compressing weights lowers the first term's $W$ and
never touches the arithmetic term, so a weight-only format's gain shrinks at
large batch — the Amdahl accounting of [Fewer Bytes: Weight-Only Kernels](#fast-quant).

### Reading the Opening Profile <a id="fast-profile" name="fast-profile"></a>

The opening cell's ten-step profile reads with three numbers: step time against
the ledger bound, kernels launched per step, and the fraction of wall time the
GPU ran anything. Eager `generate_cached` launches about 300 kernels per step —
embedding, norms, projections, QK-norm and RoPE, attention, output projection,
MLP, head, sampling and every allocation the dynamic cache makes. With an 8 µs
launch cost the step spends about 2.4 ms in host work, and with small kernels
the GPU drains between launches: the busy fraction is below one half.

Each gap in the profiler's timeline has an owner. Gaps between small
elementwise kernels (norms, adds, RoPE) are **launch overhead**, removed by
graphs; long repeating bars are matrix-vector products from **reading weights**,
bounded by the ledger and attacked only by fewer bytes; attention at short
context is small but grows with context ([Decode Attention Kernels](#sec_lm_decode_kernels));
gaps around attention and sampling are **host synchronization**, a `.item()`
that stalls the pipeline every step. The profile is read before any change and
after each change, so the saving is attributed to the owner it removed.

### The Ledger in Numbers <a id="fast-ledger-detail" name="fast-ledger-detail"></a>

Every byte in `d2l.decode_ledger` is a tensor the forward actually reads. For Qwen3-0.6B the BF16 weight term is 1.19 GB: 28 blocks hold 881 MB (seven linears, $28 \times 15.7$ million parameters at two bytes) and the tied embedding-and-head matrix holds 311 MB. The cache term is $k\_{\text{KV}} = 2 L H\_{kv} d\_h e = 2 \times 28 \times 8 \times 128 \times 2 = 114{,}688$ bytes (112 KiB) per token. The bound at 1 TB/s:

| context ℓ | cache bytes | bytes per step at batch 1 | bound at 1 TB/s |
|---|---|---|---|
| 0 | 0 | 1.19 GB | 840 tok/s |
| 512 | 0.059 GB | 1.25 GB | 800 tok/s |
| 8,192 | 0.94 GB | 2.13 GB | 469 tok/s |
| 32,768 | 3.76 GB | 4.95 GB | 202 tok/s |

The cache overtakes the weights at about 10,400 tokens; at int4 weights (0.55 GB) the crossing moves to about 4,800. At batch $b$ the bytes are $W + b \ell k\_{\text{KV}}$: the weight read is shared, the cache read is not. At batch eight and 512 tokens the step reads 1.66 GB for eight tokens, 208 MB per token against 1.25 GB at batch one — a sixfold fall until the cache or arithmetic term sets the floor.

The tied head is the surprise: 151,936 rows of 1,024 channels, 311 MB; the lookup reads 2 KB per token, but the head multiplies by every entry. That 26% caps blocks-only quantization: $1192 / (881/3.76 + 311) = 1192/545 \approx 2.19$ at zero context, less with a cache. Hence the two int4 arms, body alone and untied head quantized. Qwen3-4B, with an untied head of 10% of bytes, is not so capped.

### The Stage Table and Its Bounds <a id="fast-stages" name="fast-stages"></a>

Eleven stages at batch one, each timed seven times in interleaved order; prompts
are 16 book headings, 256 tokens. Each stage's bound is recomputed for the bytes
it reads:

| stage | tokens per second | bytes per step | own bound (tok/s) | percent of bound |
|---|---|---|---|---|
| Transformers `generate`, eager, dynamic cache | 190 | 1.25 GB | 800 | 24% |
| book `generate_cached` | 260 | 1.25 GB | 800 | 33% |
| `FastGenerator` eager, static cache | 330 | 1.25 GB | 800 | 41% |
| fused QKV and gate–up projections | 360 | 1.25 GB | 800 | 45% |
| `torch.compile` without graphs | 440 | 1.25 GB | 800 | 55% |
| manual CUDA graph | 650 | 1.25 GB | 800 | 81% |
| length buckets | 660 | 1.25 GB (at the bucket) | 800 | 83% |
| int8 blocks | 940 | 811 MB | 1,233 | 76% |
| int4 blocks, head in BF16 | 1,240 | 604 MB | 1,657 | 75% |
| int4 blocks and head (untied) | 1,900 | 376 MB | 2,660 | 71% |
| Transformers static cache plus compile | 420 | 1.25 GB | 800 | 53% |

The largest single jump is the graph, 440 to 650: compilation removed some
launch overhead but left the Python loop between kernels, while the captured
graph removes the gaps of a whole step. Quantized rows fall further below their
bounds because dequantization runs on the fly against fixed per-step overheads;
the last two rows are labelled **simulated** in quality and judged by top-1
agreement. Orderings require non-overlapping min–max intervals; overlapping rows
are ties. The bound is recomputed on the host's measured bandwidth before the
table is printed.

### Worked Cases: Graph, Buckets and Amdahl <a id="fast-worked" name="fast-worked"></a>

**The graph's gap in microseconds.** With $n = 20$, $g\_i = 10$ µs ($\sum g\_i = 200$ µs): at $c = 8$ µs, $n c + g\_n = 170 < 200$, so the step is GPU-bound at 200 µs; at $c = 20$ µs, $410 > 200$, so it is CPU-bound near 400 µs and the GPU is idle half the time. A graph with $c\_g = 2$ µs gives $50 < 200$, back to 200 µs, removing $n(c - c\_g) = 360$ µs. A graph helps only when $n c > \sum g\_i$; the saving is set by host cost per launch.

**Buckets and the wasted quarter.** Ratio-2 buckets size the slab and graph to the next power of two. If $\ell$ is log-uniform within a bucket, $\mathbb{E}[\ell]/\text{slab} = (1 - 1/r)/\ln r = 0.5/\ln 2 = 0.721$, wasting 27.9 percent. Smaller $r$ cuts waste but multiplies graphs and pool allocations. Bucketing restores the true-context line only while contexts are short against the slab.

**The Amdahl arithmetic for the int4 body.** For int4 blocks, $f = 881/1{,}192 = 0.739$ and $r = 16/4.25 = 3.765$, so the zero-context speedup is $1/(0.261 + 0.739/3.765) = 2.19$. With an 8,192-token cache, $2{,}132/(1{,}192 - 881 + 881/3.765 + 940) = 2{,}132/1{,}485 = 1.44$: the cache joins the bytes and the head is still a quarter. With the head quantized too (after untie), bytes are $1{,}192 - 881 - 311 + 234 + 83 = 317$ MB and the bound rises to 2,660 tok/s, subject to the 98 percent top-1 screen.

### The Static Cache and Its Invariants <a id="fast-invariants" name="fast-invariants"></a>

The cache is a fixed contract, tested before timing. A **static cache** allocates once per slot one slab of shape $[L\_{\max}, H\_{kv}, d\_h]$ for keys and one for values; a **slot** is one request's place, with `pos` and `kv_len` as device tensors. Four invariants define the `d2l.KVCache` protocol (`append`, `view`, `copy_slot`, `copy_cols`, `reset`, `nbytes`):

- **Append writes at `pos` and advances it.** Mask $j \le \text{kv\\_len} + t$: prefill is causal, decode sees every key, verification of $T = \gamma + 1$ sees the prefix plus its own causal step — one `forward(tokens, pos)` for all, no model-code change later.
- **Padded prefills pass per-row positions** so a short prompt sees the same keys as alone; the test compares padded-batch logits for lengths 5, 17, 64, 200 with single-prompt logits.
- **State lives on the device.** `pos` and `kv_len` are device tensors; a captured Python integer replays stale, caught by a three-replay test.
- **Rollback and copy are column operations.** `copy_slot`, `copy_cols`, `reset` and truncation of `kv_len` serve rejected suffixes, tree paths and branches; surviving columns keep their original rotary positions.

The correctness checks are written against these invariants: float32 eager within $10^{-5}$ at ten prompt lengths, `forward_cached`, padded-batch equality, bitwise graph replay in BF16, greedy equality on 20 prompts, and `nbytes` agreeing with the ledger.

### What a Graph Captures and What It Does Not <a id="fast-graph-scope"></a>

A CUDA graph records kernel launches, arguments and tensor addresses, and
replays the sequence with one host call. It requires all state **static**: fixed
addresses for every input, output and scratch buffer, fixed shapes, no host
synchronization inside. It does not make kernels faster or shrink bytes — it
removes gaps only; the ledger bound is unchanged. Capture fixes batch size and
slot layout, allocates token and position buffers once, captures the whole
`decode_step` (embedding, blocks, head, arg-max), and leaves **sampling**
outside because sampling turns the arg-max into host data.

The two host costs attacked are per-launch enqueue ($c$) and synchronization: a
scalar read like `.item()` waits for the GPU to finish the work producing it — a
stall as long as the step if placed after every kernel. `sync_every` controls
how often the loop reads anything back; sweeping $\lbrace 1, 4, 16, 64 \rbrace$
raises tokens per second as reads are spaced out. Position and length counters
stay on device. Capture costs a warm-up and capture pass; compile-plus-capture
latency (one to three minutes with `reduce-overhead`) is reported separately.
Graphs are captured per batch size and bucket, multiplying capture count. When
capture fails, a quantized tensor subclass from a weight-only format may defeat
it; the fallback runs eager with overhead stated and compares only against its
own bound. `torch.compile` without a captured graph keeps a Python loop around
launches — the 440 against 650 gap. After the graph the GPU-busy fraction should
approach one, and the remaining gap is kernel efficiency rather than host work.

### Inside the Weight-Only Kernels <a id="fast-kernel-detail"></a>

A weight-only kernel stores weights packed and **dequantizes inside the matrix
multiply**; BF16 weights are never materialized. For int4 the packing is two
4-bit codes per byte along the input dimension with one BF16 scale and zero per
group of 128 input channels — the format of [Quantized Fine-Tuning](08_finetuning.md#sec_lm_qlora)
and [Section 28.1](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference).
**tinygemm** dequantizes a group into a register tile, multiplies by the BF16
activation tile and accumulates in BF16 or FP32. **Marlin** stages dequantized
weights in shared memory with a tile shaped for small batches, staying near its
byte ratio up to batch 16 or 32.

The gain is capped twice: by the Amdahl fraction of the ledger (the tied head is
read in full unless quantized too), and by the roofline's **arithmetic term** —
about two extra operations per weight on CUDA cores; the exercise finds the
batch up to which W4A16 with fused dequantization stays bandwidth-bound. At
batch one the kernel is well inside the bandwidth-bound regime; at large batch
the decompression arithmetic takes over. `quantize_head=True` removes the first
cap only by **untying first**: the embedding lookup stays BF16 while the head
gets a packed copy, at the cost of one extra matrix; a test checks the lookup.
Quality is measured before speed: NLL and top-1 agreement on the 64k slice, with
the 98% screen. Every quantized row is **simulated (fake quantization)** in
quality and labels its kernel timing separately.

### Production Settings and Kernels <a id="fast-production" name="fast-production"></a>

Weight-only kernels carry names tinygemm and Marlin on CUDA; the byte accounting
does not care which reads the packed tensor as long as dequantization stays
inside the multiply. **Serving engines** — vLLM, SGLang — are Chapter 30's
subject; their scheduling, paged memory and prefix caching follow once this
single-stream decoder is near its bound. Library reference rows are Transformers'
static cache with `torch.compile`; the compilers' capture modes
(`reduce-overhead`, `max-autotune`) differ in first-call cost and whether a
quantized tensor subclass can be captured, so the notebook pins the release and
reports the mode. **Quantized formats** are [Section 28.1](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference)'s;
int8 and int4 rows run through torchao kernels that dequantize in registers.
Nothing here adds a custom CUDA kernel: the graph, static cache and buckets are
host- and shape-side changes, and the first kernel is the decode attention kernel
of [Decode Attention Kernels](#sec_lm_decode_kernels).

Three settings move the measured fraction. **Capture mode** changes only capture
mechanics, but a capture including an allocation or host read fails; the notebook
captures on a fresh stream and asserts replay correctness. **Cache allocation**
(one slab per slot at bucket max) sets reserved memory, and the pool is the sum
of bucket slabs. **`torch.compile` mode** decides whether elementwise kernels
fuse and lower kernel count in the CPU-bound regime; 440 tokens per second is
`reduce-overhead` without manual capture here. Port the static cache and graph
first; buckets and quantized kernels follow workload and memory budget.

### Related Methods and Contrasts <a id="fast-relations" name="fast-relations"></a>

Speculation ([Speculative Decoding](13_inference-02-speculative-decoding.md#sec_lm_speculative)) lowers weight reads per emitted token; decode kernels ([Decode Attention Kernels](#sec_lm_decode_kernels)) lower the cache read at long context; cache quantization and eviction ([KV-Cache Quantization](13_inference-03-kv-cache-quantization.md#sec_lm_kv_quantization)) shrink or drop the cache term; serving (Chapter 30) fills the batch; sliding windows and sinks cap the cache structurally; weight quantization is [Section 28.1](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference)'s subject.

### Limits of the Evidence <a id="fast-limits" name="fast-limits"></a>

One model (Qwen3-0.6B BF16, tied head), one host (its measured bandwidth enters every bound), one workload (16 book headings, 256 greedy tokens, short contexts) and one stream. The bound is an upper bound from the ledger, not kernel efficiency; timings are interleaved with min/max; quantized quality is a 64k slice and top-1 screen; later sections' changes are not combined.

### Open Questions <a id="fast-open" name="fast-open"></a>

**Fused RMSNorm-plus-GEMV** removes a launch and hidden read per block. **A graph strategy for many buckets** must trade granularity against capture cost and pool memory. **The tied head's 311 MB** invites sharing, quantizing after untie, or a smaller vocabulary. **Capturing quantized subclasses** would bring those rows near the BF16 graph's efficiency. **Where the compute roof binds** (short contexts, large batches) is unmeasured.

### A Checklist for a Fast Decode Step <a id="fast-checklist" name="fast-checklist"></a>

1. **Compute the ledger first** (block and head bytes, $k\_{\text{KV}}$, $W + \ell k\_{\text{KV}}$, bound at measured bandwidth), measure bandwidth on the host, and run correctness cells before timing.
2. **Fix cache and positions** (one slab per slot at bucket max, device `pos` and `kv_len`, mask $j \le \text{kv\\_len} + t$, stale-position test) and capture the whole step per batch size and bucket with sampling outside; remove host synchronization.
3. **Bucket lengths** when contexts are short against max (state ratio and waste); try weight-only formats (compute $f$, $r$, head cap; untie before `quantize_head=True`; screen quality).
4. **Report** with warm-up, synchronization, interleaved min/max, recomputed bound and GPU-busy fraction; label simulated quality and capture fallbacks.

### What the Section Establishes <a id="fast-closing" name="fast-closing"></a>

A single-stream step is bounded by $B\_{\text{step}} = W + \ell k\_{\text{KV}}$ over bandwidth, with the tied head counted in $W$; at batch one arithmetic is far below memory, so speed comes from fewer bytes and fewer host gaps. The static cache serves prefill, decode and verification through one `forward(tokens, pos)`; graphs remove about $n(c - c\_g)$ when CPU-bound; buckets restore the true-context byte line; weight-only kernels dequantize in the multiply and are capped by their Amdahl fraction. On Qwen3-0.6B the stage table runs from 190 to 650 tokens per second (81 percent of the 800 bound), quantized rows reach 71–76 percent of their own bounds, and throughput against batch hands the decoder to Chapter 30.

### Notation for This Section <a id="fast-notation" name="fast-notation"></a>

| symbol | meaning |
|---|---|
| $W$ | weight bytes read in a step (blocks plus the tied head) |
| $N$ | active parameters in the arithmetic term |
| $k\_{\text{KV}}$ | key–value cache bytes per token: $2 L H\_{kv} d\_h e$ (112 KiB for Qwen3-0.6B) |
| $\ell$, $L$ | context length; number of blocks of the model |
| $B\_{\text{step}}$ | bytes per step, $W + \ell k\_{\text{KV}}$ (times $b$ for the cache at batch $b$) |
| $\beta$, $\pi$ | memory bandwidth and arithmetic rate of the host |
| $b$ | batch size (number of sequences in a step) |
| $n$, $g\_i$ | kernels per step and the GPU duration of kernel $i$ |
| $c$, $c\_g$ | host enqueue cost per launch and per graph replay |
| $T$ | step wall time, $\max\_i(i c + \sum\_{j \ge i} g\_j)$ |
| $f$, $r$ | fraction of bytes compressed by a format and its compression ratio |

### Reading the Section's Claims <a id="fast-reading" name="fast-reading"></a>

**Identities** — byte ledger, launch model and graph saving $n(c - c\_g)$, bucket waste $(1 - 1/r)/\ln r$, Amdahl bound, roofline — are derivations checked in worked cases. **Implementation checks** (float32 eager below $10^{-5}$, padded-batch equality, bitwise replay, stale-position test, `nbytes`) fail loudly; **model claims** (the eleven-stage table with recomputed bounds and simulated quantized quality) are measured on this host; **directions from the literature** (graphs remove gaps, buckets help short contexts, weight-only formats cannot pass the head cap) agree with measurement.

### The Evaluation Protocol and Artifacts <a id="fast-protocol" name="fast-protocol"></a>

Timing follows the performance chapter: warm-up, synchronization, seven interleaved repetitions with min and max, discarding runs with another GPU process, orderings only with non-overlapping intervals. Prompts are 16 book headings, 256 greedy tokens; correctness runs first; quantized quality is NLL and top-1 on a 64k slice with a 98% screen; each stage recomputes its bytes. Artifacts: stage tables as JSON with host and bandwidth, the opening profile, one `d2l.bench_decode` per stage, and the correctness log.

### Summary <a id="summary" name="summary"></a>

- A step reads $B\_{\text{step}} = W + \ell k\_{\text{KV}}$ bytes, bound $\beta / B\_{\text{step}}$; a tied head reads its whole 311 MB matrix (26% of Qwen3-0.6B).
- A static cache keeps one slab per slot and device positions; one `forward(tokens, pos)` serves prefill, decode and verification.
- A step is CPU-bound when $n c > \sum g\_i$; a graph removes about $n(c - c\_g)$ and changes nothing when GPU-bound; ratio-2 buckets waste 27.9% on log-uniform lengths.
- Weight-only kernels dequantize inside the multiply; Amdahl gives 2.19 times at zero context and 1.44 at 8,192 tokens for int4 blocks; the head caps gains unless quantized after untie; 98% top-1 screen.
- Roofline $t \ge \max((W + b\ell k\_{\text{KV}})/\beta,\\; 2Nb/\pi)$: one operation per byte at batch one against ridge 165; zero-context crossover batch 164; the 112 KiB-per-token cache overtakes weights near 10,400 tokens (4,800 at int4); stage table 190 to 650 tok/s.

### Exercises <a id="exercises" name="exercises"></a>

1. **(check) The tied head.** Explain why the tied matrix costs 311 MB per decoded token although the lookup reads one row, and what changes for Qwen3-4B (head 10% of bytes).
1. **(check) Does a graph help here?** From GPU-busy fraction 0.97, 900 kernels per step, $c = 8$ µs, decide and estimate the gain with $c\_g = 2$ µs.
1. **(derive) Geometric buckets.** Derive the wasted fraction under ratio-2 buckets (about 25%) and the ratio minimizing waste plus pool cost.
1. **(derive) When W4A16 turns compute-bound.** Derive the batch up to which W4A16 with fused dequantization stays bandwidth-bound, with about two extra operations per weight.
1. **(measure) Bucket granularity.** Measure decode time from 128 to 2,048 tokens with one bucket and 32 buckets against pool memory.
1. **(measure) Host reads in the loop.** Measure `sync_every` in {1, 4, 16, 64} against tokens per second and compare with the predicted `.item()` cost after a replay.
1. **(open) A fused RMSNorm-plus-GEMV kernel.** Fuse a norm into the following matrix-vector product in Triton, match logits, and time it at batch one.
1. **(check) The tied head of Qwen3-4B.** Its head is 0.78 GB of 8.05 GB. Compute the share, the int4-blocks-only speedup at zero context and 8,192 tokens, and the bytes after untie plus head quantization.
1. **(derive) The batch at which the cache lets compute bind.** From $b^\ast = W / (2N\beta/\pi - L k\_{\text{KV}})$, show that for Qwen3-0.6B on 1 TB/s and 165 TFLOP/s the denominator is negative at 512 tokens and positive only below about 63 tokens.
1. **(measure) A graph with a stale position.** Capture a Python-integer position, replay three times showing the same cache column, then use a device tensor and report columns and tokens per second.

## Decode Attention Kernels <a id="sec_lm_decode_kernels" name="sec_lm_decode_kernels"></a>

The reader has the decoder of [A Fast Decoder on One GPU](#sec_lm_fast_decoder)
sitting at a stated fraction of its byte-ledger bound for a short prompt. The
opening cell grows the context: it times one decode step of Qwen3-0.6B at batch
one and contexts 512, 8,192 and 32,768 with `attn='sdpa'`, printing cache bytes
from `d2l.decode_ledger`, attention's share of the step, and achieved bandwidth.
The cache is 112 KiB per token, so 8,192 tokens hold 0.94 GB and 32,768 hold
3.76 GB against 1.19 GB of weights.

| context | cache bytes | bytes per step | ledger bound (tok/s) | measured (tok/s) | attention share | achieved bandwidth |
|---|---|---|---|---|---|---|
| 512 | 0.059 GB | 1.25 GB | 800 | 610 | 15% | 240 GB/s |
| 8,192 | 0.94 GB | 2.13 GB | 469 | 189 | 74% | 240 GB/s |
| 32,768 | 3.76 GB | 4.95 GB | 202 | 66 | 91% | 273 GB/s |

Attention's share grows from a sixth to almost all of the step while bandwidth
stays near a quarter of the device's 1 TB/s. The section asks why reading 0.9 GB
takes about three times as long as reading 1.2 GB of weights, and what changes
when the cache is not one contiguous slab.

### The Shape of a Decode Kernel <a id="kv-shape" name="kv-shape"></a>

One decode step attends with queries of shape $[b, H\_q, 1, d]$ against a cache
$[b, H\_{kv}, L, d]$. A FlashAttention-style kernel tiles over query and key
blocks, accumulating through the online softmax of
[Section 10.5](02_attention-02-positional-information.md#sec_attention-at-scale).
In a **prefill** the query axis supplies $\lceil n / B\_M \rceil$ tiles and the
grid $b \times H\_{kv} \times \lceil n / B\_M \rceil$ fills the device. In a
**decode** there is one query per head: no query tiling is possible, and giving
each head one thread block launches $b \times H\_{kv}$ blocks, each looping over
all $L$ keys.

At batch one Qwen3-0.6B has $H\_{kv} = 8$: eight blocks on 128 streaming
multiprocessors ([The GPU](05_computational-performance.md#subsec_hw-gpu)), a
sixteenth of the device. A single block streams its head's keys and values,
$2 L d e$ bytes, at the bandwidth one block can sustain — about 30 GB/s each, the
measured 240 GB/s against 1 TB/s. The weight matrices in the same step have
grids covering the output rows and run near bandwidth. The fix is to give the
length axis back the parallelism the query axis lost.

### Split-KV: The Length Axis as Parallelism <a id="kv-split" name="kv-split"></a>

**Split-KV** (Flash-Decoding) partitions the $L$ axis into $s$ chunks, launches
one block per chunk and merges. Each block runs the online-softmax accumulator
over its chunk and writes one partial triple per query row: running maximum
$m\_i$, denominator $l\_i = \sum\_t e^{a\_t - m\_i}$, and unnormalized output
$o\_i = \sum\_t e^{a\_t - m\_i} v\_t$ of width $d$. The merge is the rescaling
rule of [Eq. 10.5.2](02_attention-02-positional-information.md#eq_online-softmax):

$$m = \max\_i m\_i, \qquad w\_i = e^{m\_i - m}, \qquad l = \sum\_i w\_i l\_i, \qquad o = \sum\_i w\_i o\_i, \qquad \text{out} = o / l,$$

which is associative. The grid becomes $b \times H\_{kv} \times s$ blocks, with
$s$ chosen to cover the device.

**The bound.** If one block sustains at most $\beta\_1$ bytes per second and the
device $\beta$, a grid of $p = b H\_{kv} s$ blocks reads the cache at
$\min(p \beta\_1, \beta)$. With cache bytes $b L k\_{\text{KV}}$ and
$k\_{\text{KV}} = 2 H\_{kv} d e$ per token, the read takes

$$t = \frac{b L k\_{\text{KV}}}{\min(b H\_{kv} s \beta\_1,\ \beta)},$$

and the splits that reach device bandwidth are $s \ge \beta / (b H\_{kv} \beta\_1)$.
At $b = 1$, $H\_{kv} = 8$, 128 SMs and $\beta\_1 \approx \beta / 128$, this gives
$s \ge 16$ splits, $8 \times 16 = 128$ blocks. The merge costs $s(d + 2)$ floats
per query head per layer: at $d = 128$, $s = 16$ that is 8.3 KB against
$2 L d e = L d \cdot 4$ bytes of cache per head — ratio $s(d+2)/(L d)$, below 0.2
percent at $L = 8{,}192$, negligible while $s(d + 2) \ll L d$.

The split count is set by a **fixed split size** (256 tokens below), not a
batch-dependent heuristic, so a row's split count depends on `kv_len` only and
its reduction tree is the same in any batch — the condition
[Section 29.3](#sec_lm_deterministic_inference) needs.

### GQA Packing <a id="kv-gqa" name="kv-gqa"></a>

Grouped-query attention ([Shared Keys and Values](02_attention-01-queries-keys-and-values.md#subsec_kv-head-sharing))
shares one key–value head among $g = H\_q / H\_{kv}$ query heads (Qwen3-0.6B:
$g = 2$; wide-group models have $g = 8$). A kernel giving each query head its own
block reads the same KV cache $g$ times. **Packing** makes the $g$ query heads
the row dimension of the tile: one block loads the KV head's keys and values once
and multiplies by all $g$ query rows. Cache traffic falls by $g$ — the difference
between bandwidth-bound and latency-bound at $g = 8$.

Packing requires the $g$ query heads of a group to be contiguous in memory,
which the `Qwen3Attention` layout of `d2l.load_qwen3` satisfies. The correctness
test compares the packed kernel against scaled-dot-product attention on a cache
with distinct per-head values; a wrong grouping passes shapes and fails outputs.

### The Triton Kernel <a id="kv-kernel" name="kv-kernel"></a>

The one code cell allowed to exceed thirty lines because a kernel is one object:
program ids over `(batch, KV head, split)`, the $G$ packed query rows, a key-block
loop with a running maximum, and a store of partial `(m, l, o)`. It accumulates
`l` and `o` in float32 from BF16 loads; a BF16 accumulator fails the tolerance
at long context. Splits entirely past a row's `kv_len` write $m = -\infty$,
$l = 0$, ignored by the merge.

```python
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

The wrapper `d2l.split_kv_attention` allocates partials $[b, H\_q, s\_{\max}, d]$
and $[b, H\_q, s\_{\max}]$, launches the kernel, and calls `d2l.merge_splits`
(one program per `(batch, query head)`) to form $m$, $l$, $o$ and the output.
`BLOCK_M` is 16 for the dot tile while $G = 2$; unused rows are masked. The split
count is $s\_{\max} = \lceil \max\_b \text{kv\\_len}\_b / 256 \rceil$, fixed from
the lengths, not the batch. Relative error against float32 attention is below
$10^{-4}$ at splits 1, 4, 16 and 64; a ragged-length test catches the off-by-one
in the mask. Triton is pinned; compile time is excluded from timings.

### Reading from Pages <a id="kv-paged" name="kv-paged"></a>

A served cache is not one slab: Chapter 30's [Paged KV Memory](14_serving-01-workloads-and-service-objectives.md#sec_lm_paged_kv)
stores tokens in fixed-size physical blocks with a block table mapping logical
block $j$ to a physical one. The same kernel reads a paged cache with one
indirection: inside the key loop, logical position $t$ lives in
`table[row, t // B]` at offset `t % B`. `d2l.paged_decode_attention` is that
variant, block size 16 by default, reused by [Section 30.3](14_serving-01-workloads-and-service-objectives.md#sec_lm_paged_kv)
as the kernel behind `PagedKV`; the reference gather `d2l.paged_attention_ref`
stays owned by that section. Splits and masking work as before: a physical block
past a row's `kv_len` is never read.

The indirection costs about 3 percent at 32,768 tokens and block size 16, 19
percent at block size 1 (one lookup per key) and 1.5 percent at 256.

### Production Kernels as Oracle <a id="kv-production" name="kv-production"></a>

`flash_attn_with_kvcache` from flash-attention and FlashInfer are the production
references. `flash_attn_with_kvcache` is the correctness oracle and measuring
stick: this section's kernel is the idea (split the length axis, pack the query
group, merge triples), while the library adds tuned tile sizes, software
pipelining, in-kernel group handling and its own split heuristic. FlashInfer's
**plan-and-run** interface fixes shapes and splits for a set of lengths so the
run can be captured in a CUDA graph. Both wheels may be absent; the notebook
imports each in a try/except and omits its rows on failure. On an A100 (T2,
optional) the same cell runs with the bound recomputed at 1,555 GB/s and the
split heuristic using 108 SMs. Speeds are quoted only with model, hardware and
batch.

### What the Notebook Measures <a id="kv-notebook" name="kv-notebook"></a>

The notebook asks whether split-KV brings the decode step at long context to the
ledger's bound, and at what batch it stops mattering. Models: Qwen3-0.6B at batch
one to 32,768 tokens and batch eight to 8,192; Qwen3-4B at batch one to 16,384
(8.05 GB weights plus 2.4 GB cache; 144 KiB per token). Correctness first: the
kernel against float32 SDPA on four splits, ragged masks, GQA head order, merge
against direct softmax. Variants timed per layer and per step: `einsum`, SDPA,
the kernel at splits 1, 4, 16, 64, and the library kernels when importable, with
bandwidth from ledger cache bytes; the whole decoder runs through 29.1's graphed
`FastGenerator` with `attn='split_kv'` against `attn='sdpa'`. At batch one and
32,768 tokens:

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

The knee sits at $s = 16$, where $8 \times 16 = 128$ blocks fill 128 SMs — the
derivation's smallest case. In the whole decoder the step at 32,768 tokens falls
from 15.1 ms with SDPA (66 tok/s, 33 percent of the 202 bound) to 5.8 ms with
split-KV (172 tok/s, 85 percent); at 8,192 from 5.3 ms to 2.5 ms (85 percent of
469). At batch eight, $b H\_{kv} = 64$ before any split, two splits fill the
device and further splits vanish; at batch 16 the grid has 128 blocks at $s = 1$
and split-KV adds nothing. The paged kernel at block size 16 runs the layer in
4.54 ms against 4.40 ms, a 3 percent cost. The reused pieces are
`d2l.FastGenerator`, `d2l.decode_ledger` and `d2l.bench_decode`; additions are
`d2l.split_kv_attention`, `d2l.merge_splits` and `d2l.paged_decode_attention`.

### The Arithmetic of a Split <a id="kv-split-arith" name="kv-split-arith"></a>

With $L$ cached tokens, split size $S = 256$ and
$s = \lceil \max\_b \text{kv\\_len}\_b / S \rceil$, the grid is
$b \times H\_{kv} \times s$. Each program handles $G$ query rows against at most
$S$ keys and values: its loop runs $\lceil S / B\_T \rceil$ iterations of a
$B\_T = 64$ tile, loading two $[B\_T, d]$ tiles and computing a $[B\_M, B\_T]$
score block and a $[B\_M, d]$ output update in float32. A program reads $2 S d e$
bytes — 131 KiB at $S = 256$, $d = 128$, two-byte entries — and does $4 G S d$
flops. It ends with three stores: partial output $[B\_M, d]$ and scalars $m$, $l$.

Parallelism is $b H\_{kv} s$. Taking the conservative per-SM share
$\beta\_1 \approx \beta / N\_{\text{SM}}$ gives $s \ge N\_{\text{SM}} / (b H\_{kv})$,
sixteen splits at $b = 1$, $H\_{kv} = 8$, $N\_{\text{SM}} = 128$. The measured
single-block rate is higher (about 35 GB/s with eight blocks) and falls as blocks
contend, so $\min(p \beta\_1, \beta)$ is a planning rule, but bandwidth saturates
where the grid reaches one block per SM. Two numbers set $s$: the grid target
$b H\_{kv} s \approx N\_{\text{SM}}$ and the length cap $s \le \lceil L / S \rceil$;
the wrapper computes $s$ from the maximum `kv_len`, never from batch composition.

The merge adds $s(d + 2)$ floats per query row — 8.3 KB at $s = 16$, $d = 128$,
against $2 L d e$ bytes of cache per head, 0.2 percent at $L = 8{,}192$ and 0.05
percent at 32,768. One small program per `(batch, query head)` forms $m$,
$w\_i = e^{m\_i - m}$, sums and divides. $B\_M = 16$ rows for $G = 2$, unused rows
masked; stores write only the $G$ valid rows.

### The Online Softmax and the Merge Identity <a id="kv-online" name="kv-online"></a>

Each split's accumulation is the blockwise online softmax of [Section 10.5](02_attention-02-positional-information.md#sec_attention-at-scale),
[Eq. 10.5.2](02_attention-02-positional-information.md#eq_online-softmax). For a
score block $a\_t = q^\top k\_t / \sqrt{d\_h}$, the accumulator keeps running
maximum $m$, denominator $l = \sum\_t e^{a\_t - m}$ and numerator
$o = \sum\_t e^{a\_t - m} v\_t$; a new block with maximum $m\_{\text{new}}$ gives

$$m' = \max(m, m\_{\text{new}}), \qquad \alpha = e^{m - m'}, \qquad l' = \alpha l + \sum\_{t \in \text{block}} e^{a\_t - m'}, \qquad o' = \alpha o + \sum\_{t \in \text{block}} e^{a\_t - m'} v\_t.$$

Rescaling by $\alpha = e^{m - m'}$ is exact and safe: old terms were normalized
to $e^{-m}$ and become normalized to $e^{-m'}$; $m' \ge m$ makes the factor at
most one while every exponent is at most zero. At the split's end, $(m, l, o)$
is a sufficient statistic; keeping $o$ unnormalized with $m$ and $l$ lets code
merge splits without either's normalized result.

The **merge** applies the same rule to whole splits. For disjoint triples
$(m\_1, l\_1, o\_1)$, $(m\_2, l\_2, o\_2)$, set $m = \max(m\_1, m\_2)$,
$w\_1 = e^{m\_1 - m}$, $w\_2 = e^{m\_2 - m}$; then

$$l = w\_1 l\_1 + w\_2 l\_2, \qquad o = w\_1 o\_1 + w\_2 o\_2, \qquad \text{out} = \frac{o}{l},$$

which equals the softmax over the union because every summand
$e^{a\_t - m\_i} w\_i = e^{a\_t - m}$. The algebra shows the merge associative
and commutative, so splits reduce in any order and an empty split is the
identity. An empty split (whose $t\_0$ is at or past `kv_len`) writes
$m = -\infty$, $l = 0$, $o = 0$; since $m$ is computed first, $w\_i = 0$ and no
$e^{\infty - \infty}$ appears. At least one non-empty split exists when
`kv_len > 0`.

Float32 accumulation is part of the identity. Keys and values load as BF16 but
$m$, $l$, $o$ are float32: a BF16 accumulator loses mantissa per addition and
fails the $10^{-4}$ tolerance at long context (shown once). Dot products
accumulate in float32 on tensor cores and the exponential is float32. Partial
outputs are float32 $[b, H\_q, s, d]$; the merge writes the final BF16 output.

### Writing the Kernel: Layout, Masks and Loads <a id="kv-kernel-detail" name="kv-kernel-detail"></a>

The kernel groups into four blocks. **Program ids** are `(batch, KV head, split)` on grid `(b, H_kv, s_max)`. The **row tile** covers the $G$ query heads sharing KV head $h$: `rows = tl.arange(0, BLOCK_M)` with `BLOCK_M = 16`, `q_rows = h * G + rows`, `row_ok = rows < G`; the query tile loads once with a mask zeroing invalid rows, and stride arguments let the same kernel read any layout with a contiguous last axis. The **key–value loop** runs $t$ from `t0 = s * SPLIT` to `t_end = min(kv_len[b], t0 + SPLIT)` in steps of `BLOCK_T = 64`; each iteration loads $[B\_T, D]$ key and value tiles, masks columns with `offs_t < t_end`, computes scores by `tl.dot` scaled by $1/\sqrt{d}$, masks padded score columns to $-\infty$, and updates `m_i`, `l_i`, `acc`. The **store** writes partial `acc` to `Out[b, q_rows, s, :]` masked by `row_ok`, and `m_i`, `l_i` at `(b, q_rows, s)`.

Three layout conventions matter because an off-by-one passes shapes and fails tolerance. First, partial-array rows use the **global query head index** $h\_q = h G + r$, not the group-local row. Second, **strides** include the split axis for `Out`, `M`, `L` but not for `K`, `V`. Third, $s\_{\max}$ comes from the batch's largest `kv_len`; shorter rows' later splits have `t0 >= t_end`, run zero iterations and store the identity triple. A row ending mid-block is handled by the score mask; `other=0` loads and the $-\infty$ mask keep NaN out.

The wrapper allocates partials $[b, H\_q, s\_{\max}, d]$ and $[b, H\_q, s\_{\max}]$; at batch one, $s = 16$, $H\_q = 16$, $d = 128$, output partials are 131 KB. Triton specializes on `constexpr` arguments and compiles a new `(BLOCK_T, D)` in a second or two; timings warm the kernel and exclude the first call, and Triton is pinned.

### Ragged Lengths and Masking <a id="kv-mask" name="kv-mask"></a>

A served batch is ragged. Each row's `kv_len` loads per batch row; the key-block
mask is `offs_t < min(kv_len[b], t0 + SPLIT)`. A split starting below the row's
length processes up to the row's end or the split's end; a split starting at or
past it stores the identity triple. A row with `kv_len = 270` and `SPLIT = 256`
has one full split, a second with 14 valid keys, and if the launch's $s\_{\max}$
comes from a 4,096-token row (16 splits), 14 empty splits that must write
$-\infty$ and 0 and never read beyond `kv_len`.

Tests cover these boundaries: random per-row `kv_len`, a row ending mid-block, an
exact multiple of `SPLIT` (last split full, next empty), and identical rows
against float32 SDPA. Tolerance is relative error below $10^{-4}$ at splits 1, 4,
16, 64; the BF16-accumulator variant fails once at long context. Split-1 tests
the online loop independently of the merge.

### The Paged Variant in Detail <a id="kv-paged-detail" name="kv-paged-detail"></a>

The paged kernel keeps the split schedule and merge and changes only addressing.
The cache is a pool of physical blocks of $B$ tokens (16 by default); a row's
block table is an integer tensor $[b, L\_{\max}/B]$ mapping logical block $j$ to
its physical block; `kv_len` is the logical length. Inside the key loop, for
logical positions $t \in [jB, (j+1)B)$ the address is
`table[row, j] * B + (t mod B)`: one table load and one multiply-add per block
rather than per key, with coalesced loads inside a block. A 256-token split
covers sixteen logical blocks of 16, possibly scattered. Splits remain logical;
the `kv_len` mask still applies, a block past `kv_len` is never loaded, and
trailing unused slots are masked.

The indirection's cost: 3.2 percent slower at block size 16 (4.54 ms against
4.40 ms at 32,768 tokens), 19 percent at block size 1 (one lookup per key), and
about 1.5 percent at 256. Cost falls with block size as metadata shrinks, while
allocator fragmentation grows; 16 is the default compromise from
[Paged KV Memory](14_serving-01-workloads-and-service-objectives.md#sec_lm_paged_kv),
and the kernel takes block size as a parameter. The interface matches the
contiguous kernel (query, pool, block table, `kv_len`, block size, split size,
same output shape and dtype). Correctness compares the paged kernel on a random
block-table permutation against the reference gather; malformed tables are
rejected by the wrapper.

### Worked Cases: One Layer at 32,768 Tokens <a id="kv-worked" name="kv-worked"></a>

**Bytes and flops.** One KV head's cache at $L = 32{,}768$, $d = 128$, two-byte
entries is $2 L d \times 2 = 16.78$ MB; eight KV heads of one layer hold 134.2
MB; 28 layers hold 3.76 GB. One query row does $4 L d = 16.78$ MFLOP against
16.78 MB — **one flop per byte** (or $G$ flops per byte with GQA packing). The
ridge is near 165, so decode attention is memory-bound by two orders of
magnitude.

**The split's numbers.** A 256-token split carries
$2 \times 256 \times 128 \times 2 = 131$ KiB of keys and values. At the per-SM
share $\beta/128 = 7.8$ GB/s that is 16.8 µs per block; 128 blocks at $s = 16$
measured 4.4 ms for all 28 layers, about 29 GB/s per block in steady state. Merge
traffic is 8.3 KB per query head against 16.78 MB per KV head:
$s(d+2)/(L d) = 16 \times 130 / (32{,}768 \times 128) = 0.05$ percent (0.2 percent
at 8,192). The `einsum` row at 22.0 ms materializes $[H\_q, L]$ probabilities.

**The knee.** At batch one the grid has $8s$ blocks; $s = 16$ fills 128 SMs,
bandwidth jumps 278 → 476 → 854 GB/s at $s = 1, 4, 16$, and $s = 64$ adds 20
GB/s. At batch eight the unsplit grid has 64 blocks and $s = 2$ fills the device;
beyond that is noise. At batch sixteen the grid has 128 blocks and split-KV adds
nothing. On the optional A100 (108 SMs, 1,555 GB/s) the knee is
$s = \lceil 108/8 \rceil = 14$.

**The paged cost.** 3.2 percent at block size 16 is 0.14 ms of the 4.40 ms
layer pass; at $B = 1$ the per-key lookup costs 19 percent and at $B = 256$
about 1.5 percent. The notebook prints the ratio beside achieved bandwidth.

### The Evaluation Protocol and Artifacts <a id="kv-protocol" name="kv-protocol"></a>

Every variant is warmed up, synchronized, timed in seven interleaved repetitions with min and max, first-call compile excluded. Layer and step times use the same tensors and cache; bandwidth is ledger cache bytes over measured time. Correctness cells kept: split kernel against float32 SDPA on random per-row `kv_len`, ragged and exact-multiple tests, tolerance below $10^{-4}$ at splits 1, 4, 16, 64, GQA head order, merge against direct softmax, paged kernel against the reference gather. Artifacts: kernel source with `#@save`, logs as JSON, one `d2l.bench_decode` per variant.

### Related Methods and Contrasts <a id="kv-relations" name="kv-relations"></a>

**Prefill attention** is the same computation with $T$ queries filling the SMs; decode is its $T = 1$ limit plus the key split. **Speculative verification** and tree passes are prefill-like with widened query tiles, and determinism needs the fixed split **size**. **GQA and MQA** change the head factor. **Paged memory**, **KV-cache quantization**, **sliding windows and sinks**, and **latent attention** are the related levers; quantization pairs with the int8 exercise.

### Limits of the Evidence <a id="kv-limits" name="kv-limits"></a>

One kernel, one host, one model family: Triton split-KV with fixed `BLOCK_M = 16`, `BLOCK_T = 64`; production kernels add tuning, pipelining and split heuristics. Host is the Ada build box (1 TB/s); A100 figures are optional constants. Models are Qwen3-0.6B and Qwen3-4B; other head widths or latent attention change tile shapes and bytes per query. Paged cost uses a random block table; accuracy is a tolerance against float32 attention, not a model evaluation.

### Open Questions <a id="kv-open" name="kv-open"></a>

**An int8 kernel for keys and values** dequantizing in registers would halve cache bytes. **A batch-invariant, fast split heuristic**: FlashInfer-style counts gain at intermediate batches but make the tree batch-dependent. **Wider heads and latent attention** need different tiles and kernels. **Splits over the query group** spill rows to blocks that re-read the KV head when $G$ exceeds the tile.

### A Checklist for a Decode Attention Kernel <a id="kv-checklist" name="kv-checklist"></a>

1. **Compute grid and bytes first**: $b H\_{kv}$ blocks unsplit, cache bytes $2 b L H\_{kv} d e$, per-block share $\beta / N\_{\text{SM}}$, splits $s \ge N\_{\text{SM}} / (b H\_{kv})$ with cap $\lceil L / S \rceil$.
2. **Fix the split size** at 256 for determinism, count from max `kv_len`, empty split $m = -\infty$, $l = 0$, $o = 0$, $m$ before merge weights, $l$ and $o$ in float32; pack the GQA group in rows and mask ragged lengths.
3. **Test correctness before timing** (splits 1, 4, 16, 64 below $10^{-4}$, merge against softmax, float32 against BF16 accumulation, paged kernel against the reference gather), then warm up, synchronize, interleave, report min/max, exclude compile, gate optional libraries.
4. **Measure paged cost** at block sizes 1, 16, 256; state the 16 default; report other hardware constants conditionally; record kernel source, logs, claims with intervals and the knee.

### What the Section Establishes <a id="kv-closing" name="kv-closing"></a>

Decode attention has one query per head, so a query-tiled grid launches only $b \times H\_{kv}$ blocks — eight at batch one, a sixteenth of the SMs, about a quarter of device bandwidth. Split-KV partitions the length axis into 256-token chunks accumulating $(m, l, o)$ through the online softmax and merging by the same identity; a grid of $p = b H\_{kv} s$ reads at $\min(p \beta\_1, \beta)$, with $s \ge \beta/(b H\_{kv} \beta\_1)$ — sixteen at batch one — and merge traffic below 0.2 percent of the cache. GQA packing reads the cache once per group. The Triton kernel is one object; the paged variant adds `physical = table[row, t // B]` at about 3 percent at block size 16. At 32,768 tokens the layer falls from 13.7 ms (SDPA, 274 GB/s) to 4.4 ms at $s = 16$ (854 GB/s, 85 percent), the step from 15.1 to 5.8 ms (33 to 85 percent), the knee at sixteen splits, the gain gone by batch sixteen.

### Notation for This Section <a id="kv-notation" name="kv-notation"></a>

| symbol | meaning |
|---|---|
| $b$, $H\_q$, $H\_{kv}$, $G$ | batch, query heads, key–value heads, query heads per KV head ($G = H\_q/H\_{kv}$) |
| $L$, $d$, $e$ | context length, head width (128), bytes per entry (2 for BF16) |
| $k\_{\\text{KV}}$ | cache bytes per token, $2 H\_{kv} d e$ per layer; $2 L d e$ per head at context $L$ |
| $S$, $s$ | split size (256 tokens) and split count per (batch, KV head) |
| $B\_M$, $B\_T$ | query-tile rows (16) and key-block columns (64) of the kernel |
| $p$ | grid size $b H\_{kv} s$ in blocks |
| $\\beta$, $\\beta\_1$ | device bandwidth and per-block sustained bandwidth |
| $m$, $l$, $o$ | partial maximum, denominator and unnormalized output of a split |
| $w\_i$ | merge weight $e^{m\_i - m}$ of split $i$ |
| $U\_{p}$, $B$ | paged layout: block size (16) and the per-page key bound of [KV-Cache Eviction and Selective Reading](13_inference-03-kv-cache-quantization.md#sec_lm_kv_eviction) |

### Reading the Section's Claims <a id="kv-reading" name="kv-reading"></a>

**Identities** — grid $b H\_{kv}$ and $b H\_{kv} s$, bandwidth model $\min(p \beta\_1, \beta)$, online-softmax update and associative merge with the empty triple as identity, merge traffic $s(d+2)$ floats per head, one-flop-per-byte intensity — are derivations checked in worked cases. **Implementation checks** (kernel below $10^{-4}$ at splits 1, 4, 16, 64, ragged and exact-multiple masks, GQA head order, merge against direct softmax, float32 against BF16 accumulation, paged kernel against the reference gather) fail loudly. **Model claims** (variant table, knee at $s = 16$, batch-8/16 crossovers, whole-decoder steps, paged costs) are measured on the Ada host against ledger cache bytes. **Directions from the literature** (Flash-Decoding, production kernel tuning, paged reads) agree with measurement.

### Summary <a id="summary-2" name="summary-2"></a>

- A decode step has one query per head: a query-tiled kernel launches $b \times H\_{kv}$ blocks; at batch one Qwen3-0.6B's eight KV heads occupy 8 of 128 SMs and reach about a quarter of device bandwidth.
- Split-KV partitions the length axis into $s$ chunks writing partial $(m, l, o)$ triples, merged by the online-softmax rescaling identity of [Eq. 10.5.2](02_attention-02-positional-information.md#eq_online-softmax); splits $s \ge \beta / (b H\_{kv} \beta\_1)$ — sixteen at batch one — and merge traffic is below 0.2 percent of cache at $L = 8{,}192$.
- GQA packing puts the $g$ query heads in the row dimension (factor 2 for Qwen3-0.6B, 8 for wide groups); the Triton kernel has program ids over (batch, KV head, split), a key-block loop with running maximum, float32 accumulation, a `kv_len` mask, and $m = -\infty$, $l = 0$ for empty splits; the fixed 256-token split size makes the count depend on `kv_len` only.
- The paged variant reads `physical = table[row, t // B]`, costs about 3 percent at block size 16 (19 percent at 1, 1.5 percent at 256), and is Chapter 30's `PagedKV` kernel.
- Measured at batch one and 32,768 tokens: the layer falls from 13.7 ms (SDPA, 274 GB/s) to 4.4 ms at $s = 16$ (854 GB/s, 85 percent), the step from 15.1 to 5.8 ms (33 to 85 percent), knee at $s = 16$, gain gone by batch 16; intensity is one flop per byte ($\times G$ with packing), memory-bound against ridge 165.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(check) Thread blocks without splits.** How many blocks at batch 4, eight KV heads and no splits, and what fraction of a 132-SM device?
1. **(derive) Splits that fill the device.** Derive $s \ge \beta / (b H\_{kv} \beta\_1)$ and the batch above which one split suffices; evaluate for $H\_{kv} = 8$ on 128 SMs.
1. **(derive) Merging two partial triples.** Show the merge equals the softmax over the union of two chunks and why it is associative.
1. **(measure) Splits from 1 to 256.** At 32,768 tokens sweep splits in powers of two against time and bandwidth; locate the knee against the host's SM count.
1. **(measure) Block sizes for the paged kernel.** Time `d2l.paged_decode_attention` at block sizes 1, 16, 256 against the contiguous kernel at 32,768 tokens and explain the ordering.
1. **(measure) Batch where split-KV stops mattering.** Sweep batch 1 to 32 at 8,192 tokens for $s = 1$ and $s = 16$; find where times coincide and compare with $b H\_{kv} \ge$ the SM count.
1. **(open) Int8 keys and values in the kernel.** Dequantize int8 keys/values with per-token scales in registers, match BF16 within quantization error, and time the gain at 32,768 tokens.
1. **(derive) The intensity of decode attention.** Show one query head against length $L$ reads $4Lde$ bytes and does $4Ld$ flops, intensity $2/e$ flops per byte (one for BF16), multiplied by $G$ with sharing; evaluate for BF16 and a 4-bit KIVI cache.
1. **(measure) The merge's share.** Time split and merge kernels separately at 8,192 and 32,768 tokens for $s \in \lbrace 4, 16, 64 \rbrace$; find where the merge first exceeds one percent.

## Deterministic and Batch-Invariant Inference <a id="sec_lm_deterministic_inference" name="sec_lm_deterministic_inference"></a>

The reader runs a prompt alone and then as one row of a batch of eight on the
decoder of [A Fast Decoder on One GPU](#sec_lm_fast_decoder), with temperature
zero and the same weights, and gets two different greedy continuations after a
few dozen tokens. Nothing in the program reads a clock; the continuation is a
deterministic function of the batch the request happened to share. Over 64 book
prompts decoded greedily for 128 tokens alone and as a row of a batch of eight,
49 of 64 (77 percent) diverge within 128 tokens, the median first divergence is
at position 14, and the top-2 logit gap at divergence is below the 0.012 logit
units by which batch-1 and batch-8 logits differ. This section asks what depends
on the other rows and what it costs to remove the dependence.

### Where the Batch Enters the Logits <a id="det-where" name="det-where"></a>

Every floating-point sum is ordered, and kernels choose the order from input
shapes. A matrix multiply with $M$ rows, $K$ inputs and $N$ outputs is tiled; the
library picks a tile size and, for large $K$, a **split-K** strategy summing $K$
across thread blocks and combining partial sums, and the pick depends on $M$
because $M$ changes tile-grid occupancy. A row's dot product of $K$ terms is
therefore reduced in one tree alone and another tree in a batch of eight;
floating-point addition is not associative, so the sums differ in their last
bits. The same happens in split-KV attention when its split count depends on
batch or context, in the norm reduction over the hidden dimension, and in the
output head's vocabulary multiply. Chunked prefill adds a fourth source: a
query is computed in a step of $T = 7$ or $T = 64$ tokens instead of the whole
prompt.

The perturbation is small and computable. For a dot product of $K$ terms with
unit roundoff $\varepsilon$, two orders differ by at most about
$K \varepsilon \max\_i \lvert x\_i w\_i \rvert$ (Higham's bound); the classic
example is $(10^8 + 1) - 10^8 = 0$ in float32 while $(10^8 - 10^8) + 1 = 1$. On
Qwen3-0.6B the largest batch-1/batch-8 logit difference at shared prefixes is
0.012 and the median 0.003.

### Why a Small Difference Becomes a Different Token <a id="det-why" name="det-why"></a>

A greedy choice is the arg-max. Let $g\_t = z\_{(1),t} - z\_{(2),t}$ be the top-2
gap at position $t$ and $\delta$ the logit perturbation. The chosen token flips
exactly when $g\_t < \delta$; the flip changes the next step's token, so later
comparisons are between unrelated prefixes. Under independent gaps, a flip at
step $t$ has probability $P(g\_t < \delta)$ and the expected first flip is the
inverse of that probability.

On the 64 reference continuations ($8{,}192$ positions), 2.4 percent have
top-2 gap below the measured 0.012. Independence predicts an expected first flip
at $1/0.024 = 42$ positions and 96 percent diverging within 128 tokens
($1 - (1 - 0.024)^{128}$). The measurement is 77 percent diverging and a mean
first-divergence position of 24 (median 14) — both within a factor under two,
in the direction clustering of near-ties implies. Of the 49 first divergences,
47 occur at positions with batch-1 gap below 0.012; the other two sit within a
factor of two of the perturbation. The smallest case is a three-term BF16 sum:
$(1.0 + 0.003) + 0.003$ is $1.0$ (half-ulp at 1.0 is 0.0039), while
$1.0 + (0.003 + 0.003)$ is $1.0078125$ because the small terms clear the half-ulp.

### Batch-Invariant Kernels and det_mode <a id="det-kernels" name="det-kernels"></a>

Removing the dependence means removing shape-dependent choices. Four changes do
it, wrapped in one context manager,
`d2l.det_mode(token_pad=None, key_pad=None, fixed_split=256)`:

- **A fixed-tile GEMM with no split-K.** Every linear routes through
  `d2l.fixed_tile_matmul`, a Triton kernel with one tile configuration
  ($B\_M = 16$, $B\_N = 64$, $B\_K = 64$), a grid over output tiles only, and a
  `K` loop in fixed ascending order, so each output element's reduction tree is
  independent of $M$; rows are independent and masked padding rows never change
  another row's accumulation. `det_mode` pads the token axis to a multiple of
  $B\_M$ and the key axis through `token_pad` and `key_pad`, so decode ($T = 1$),
  chunked prefill ($T = 7$ or 64) and full prefill present the same shapes.
- **A fixed split size in attention.** [Decode Attention Kernels](#sec_lm_decode_kernels)
  fixes the split size at 256 tokens; `fixed_split=256` keeps the count a
  function of `kv_len` only, with a fixed key block. (A fixed split *count* would
  vary with length and batch.)
- **The math attention backend** wherever no batch-invariant kernel exists, at
  the cost of explicit probability materialization.
- **Process settings** of [Section 5.8](10_builders-guide.md#sec_repro) and
  [Deterministic Arithmetic](10_builders-guide.md#subsec_deterministic_arithmetic):
  `torch.use_deterministic_algorithms(True)`, the cuBLAS workspace setting, TF32
  off and autotuning off. Atomics, autotuning and a changing workspace are the
  three ways nondeterminism returns beyond the batch; a seed fixes none.

```python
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

**Two levels of claim, and a third.** The strong claim is **engine-internal
batch invariance**: under `det_mode`, logits are bitwise equal (`torch.equal`)
at every position to the engine's own batch-1 run across batch sizes, chunk
sizes and co-batched requests. The weaker claim is **agreement with a float32
oracle**: token ids equal except at counted near-ties, which does not follow from
the first. A third — agreement between two engines — follows from neither. The
plain-PyTorch path can fail the strong claim (cuBLAS may choose different
schedules), so the cell names the first differing operation and ships token-id
equality plus maximum logit difference; nothing is silently loosened. The
external `batch_invariant_ops` library supplies the strong claim without the
notebook's kernel, with its commit pinned. vLLM's batch-invariance mode is the
production comparison (compute capability 8.0+; the tested-model list may omit
Qwen3-0.6B, so the comparison uses Qwen3-1.7B). One consequence: the speculative
verify pass ($T = \gamma + 1$) has a different reduction shape unless `det_mode`
is on or the pass runs in float32.

### The Cost <a id="det-cost" name="det-cost"></a>

A fixed tile is not fastest for every shape. At batch one decode is
bandwidth-bound, so padding one row to sixteen wastes only unused compute; at
batch 32 the GEMM is compute-bound and the small-<span></span>$M$ tile runs at about 0.57
times fast mode. Measured tokens per second for Qwen3-0.6B in 29.1's graphed
decoder:

| batch | fast (tok/s) | det_mode (tok/s) | det / fast |
|---|---|---|---|
| 1 | 680 | 660 | 0.97 |
| 4 | 1,450 | 1,180 | 0.81 |
| 8 | 1,900 | 1,360 | 0.72 |
| 16 | 2,300 | 1,500 | 0.65 |
| 32 | 2,750 | 1,580 | 0.57 |

The fixed tile dominates at large batch; the fixed attention split is within 2
percent at measured contexts; the math fallback was unused on this host and is
the most expensive single change at long context. The cost is paid where the
property matters: reproducible evaluation, debugging, and on-policy RL where
sampler and trainer must compute the same quantity. The mode is a context
manager; the fast path is the default.

### What the Notebook Measures <a id="det-notebook" name="det-notebook"></a>

The notebook asks how often batch composition changes a greedy continuation and
what a batch-invariant mode costs. Model Qwen3-0.6B in 29.1's `FastGenerator`;
64 book prompts; 128 greedy tokens; each prompt decoded alone, as a row of a
batch of 8 and of 32 with random co-batched prompts, and after chunked prefill
of 7 and 64 tokens through `forward` with per-row positions.
`d2l.divergence_report(gen, prompts, batches, chunks, n_tokens)` returns first
divergent positions, top-2 gaps there, and the fraction diverging within 128.

| condition | prompts diverging within 128 | median first divergence | top-2 gap at the first divergence (median) |
|---|---|---|---|
| row of batch 8 | 49 / 64 (77%) | 14 | 0.003 |
| row of batch 32 | 53 / 64 (83%) | 11 | 0.003 |
| chunked prefill, 7 tokens | 41 / 64 (64%) | 17 | 0.004 |
| chunked prefill, 64 tokens | 45 / 64 (70%) | 15 | 0.004 |
| `det_mode`, any of the above | 0 / 64 | — | logits bitwise equal |

Under `det_mode` with the fixed-tile matmul the logits are bitwise equal at all
128 positions for every condition; the maximum logit difference is exactly zero.
On the plain PyTorch path without `batch_invariant_ops`, the cell names the first
differing operation (the first block's query–key–value projection on the prefill
step) and ships token-id equality on all 64 prompts with a maximum logit
difference of 0.0007. Against a float32 oracle with TF32 off, deterministic token
ids agree on 63 of 64 prompts; the one difference is at a top-2 gap of 0.0004, a
counted near-tie.

**The RL cell.** On the committed rollouts of [Section 25.5](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rl_systems),
the per-token importance ratio
$\rho\_t = \pi\_\theta(y\_t \mid s\_t) / \pi\_{\text{sampler}}(y\_t \mid s\_t)$
between a fast-mode sampler and the trainer's forward, using
`d2l.token_logprobs` of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models),
has log-ratio standard deviation 0.004 and maximum magnitude 0.02 at lag zero —
the batch-dependent reduction showing up as a nonzero ratio multiplied by every
update weight. Under `det_mode` every per-token log-ratio is exactly zero. The
cell reads committed rollouts and never trains.

### Ordering of Floating-Point Sums <a id="det-sums" name="det-sums"></a>

Floating-point addition is not associative, and that single fact is the whole mechanism. A weighted sum $\sum\_{i=1}^{K} a\_i b\_i$ is evaluated by a reduction tree whose shape the kernel chooses. The standard bound for any summation order with unit roundoff $\varepsilon$ is $|\hat s - s| \le \gamma\_K \sum\_{i=1}^{K} \lvert a\_i b\_i \rvert$ with $\gamma\_K = K\varepsilon / (1 - K\varepsilon)$; two trees of the same $K$ differ by at most about $2\gamma\_K \sum |a\_i b\_i|$, and far less when terms are similar in magnitude. In float32, $(10^8 + 1) - 10^8 = 0$ while $(10^8 - 10^8) + 1 = 1$; in BF16, $(1.0 + 0.003) + 0.003$ stays $1.0$ while $1.0 + (0.003 + 0.003) = 1.0078125$.

The effect's size is set by magnitudes and term count: a product over $K = 2{,}048$ hidden or $6{,}144$ MLP inputs sums thousands of similar products, with a few units in the last place — about $10^{-6}$ relative in float32 accumulation, exposed as $10^{-3}$ to $10^{-2}$ in BF16 logits. That is the measured median 0.003 and maximum 0.012. No kernel is buggy; each sum is within its arithmetic's tolerance, and the schedules differ.

Two remedies follow: make the **schedule** identical for every shape (the fixed-tile matmul and fixed-split attention), giving bitwise equality across batch compositions; or compute sensitive sums at **higher precision** (float32 accumulation or explicit float32 attention), lowering $\varepsilon$ but never making different trees agree bitwise.

### Where the Batch Changes the Shape <a id="det-shapes" name="det-shapes"></a>

The batch enters through every kernel choosing a schedule from the row count
$M$. A GEMM is tiled from a heuristic over $(M, N, K)$; for small $M$ the
library may pick a **split-K** kernel dividing $K$ across blocks and combining
partial sums, whose order is fixed for a split count but whose count depends on
$M$. Autotuning can re-choose the tile between calls, a second source independent
of batch. Attention's split count can depend on batch and context, and chunked
prefill changes $T$ from $n$ to 7 or 64, changing the GEMM's $M$ and the
attention grid. Reductions in RMSNorm, softmax and the vocabulary multiply are
vectorized over rows whose count can change the vector length a library picks.

For Qwen3-0.6B the affected products in one decode step are the QKV projections,
output projection, gate and up projections ($3072 \times 1024$), down projection
($1024 \times 3072$), final norm, the tied $151{,}936 \times 1024$ head, and
attention over the cache. The fixes map one-to-one: fixed-tile no-split-K
linears; fixed split size and key block in attention; padded token axis for the
norms and head; process flags for library nondeterminism. Missing any one leaves
a measured difference, and the bisection cell names the first differing operation.

### The Gap Distribution and the Flip Rate <a id="det-gap" name="det-gap"></a>

Let $g\_t$ be the top-2 gap on the reference continuation and $\delta$ the
perturbation bound (0.012 for batch 8). A flip can occur only where
$g\_t < 2\delta$; the measured distribution refines this: 47 of 49 first
divergences sit where the batch-1 gap is below 0.012, the other two within a
factor of two. The per-position flip probability is $P(g\_t < \delta)$, and 2.4
percent of reference positions have $g\_t < 0.012$.

If gaps were independent and identically distributed, the first-flip position
would be geometric with mean 42 and 96 percent of prompts would diverge within
128 tokens. Measured: 77 percent and a mean of 24 (median 14), within a factor
under two, with the disagreement from clustering — a prefix with plausible
continuations keeps producing them, so conditional hazard is higher near a tie
and lower elsewhere. The gap sequence is not stationary (headings start with a
clearer arg-max, code completions end with more near-ties), so both mean and
median are reported with a bootstrap over prompts. The distribution is also a
diagnostic: a precision change lowering $\delta$ by ten lowers the divergence
rate by roughly the gap density at zero times $\delta$. The BF16-accumulator
failure in [Decode Attention Kernels](#sec_lm_decode_kernels) and `det_mode`'s
zero count are the two ends of this curve.

### Making Matmul and Attention Shape-Invariant <a id="det-kernels-detail" name="det-kernels-detail"></a>

`d2l.fixed_tile_matmul` has one fixed configuration — $B\_M = 16$ rows,
$B\_N = 64$ columns, $B\_K = 64$ along the reduction — with a grid over output
tiles only (`pid_m`, `pid_n`, no third id, no atomics). Its $K$ loop runs in the
same ascending order for every element, so the reduction tree depends on $(N, K)$
and the element's row, not on batch. Rows and columns beyond $M$, $N$ are masked
and contribute zeros; padding one row to sixteen adds fifteen masked rows that
never touch the first row's accumulation. The QKV, output, gate, up, down and
head products route through it under `det_mode`; norms and softmax use
fixed-order row reductions; attention uses the split kernel with
`fixed_split = 256`, giving a split count $\lceil \text{kv\\_len} / 256 \rceil$.

`token_pad` and `key_pad` close the remaining shape leaks: the token axis rounds
up to a multiple of $B\_M$ (the mask handles the remainder), and keys pad to a
multiple of the key block so a 7-token chunked prefill and a full prefill present
the same block structure (padded score columns are $-\infty$). With padding,
decode, chunked prefill and full prefill share the schedule and logits are
bitwise equal to the batch-1 run.

Process-level sources are turned off in the same context manager: TF32
(`allow_tf32 = False`), library autotuning, `torch.use_deterministic_algorithms(True)`,
the cuBLAS workspace setting, and TorchInductor/cuDNN benchmark flags. Even then
cuBLAS may pick different schedules on the plain path, so the fallback names the
first differing operation (the first block's QKV projection on prefill) and ships
token-id equality plus maximum logit difference. `batch_invariant_ops` swaps
kernels through `torch.Library`, pinned; the fixed-tile Triton matmul needs no
package. A speculative verify pass ($T = \gamma + 1$) or draft tree needs
`det_mode` or float32 for greedy equality, and those sections' checks state the
condition.

### Worked Cases: Bitwise Invariance and Its Cost <a id="det-worked" name="det-worked"></a>

**A four-term BF16 sum in two orders.** Terms $1.0$, $0.003$, $0.003$, $-1.0$.
Left to right: $((1.0 + 0.003) + 0.003) + (-1.0)$ rounds both $0.003$ away
(half-ulp 0.0039) and gives $0.0$. With the small terms first: $0.003 + 0.003 = 0.006$ in BF16, $1.0 + 0.006 = 1.0078125$, subtraction gives $0.0078125$, one
ulp at 1.0. The orders differ by more than the whole small sum.

**The measured perturbation.** For one prompt alone versus in a batch of eight,
shared-prefix logit difference has median 0.003 and maximum 0.012. At the first
divergence of the 49 diverging prompts, the batch-1 top-2 gap is below 0.012 for
47 (median 0.003) and between 0.012 and 0.024 for two. Independent gaps predict
96 percent and mean 42 against measured 77 percent and 24.

**The cost of the fixed tile.** `d2l.fixed_tile_matmul` computes a 16-row tile
even for one row; at batch one the waste is invisible because the step is
memory-bound, while at batch 32 the tile runs well below the fastest large-<span></span>$M$
tile: 0.97 of fast throughput at batch 1 to 0.57 at batch 32. Of the four
changes, the fixed tile accounts for most of the difference at large batch; the
fixed split is within 2 percent at measured contexts, and process settings cost
nothing measurable inside a step.

**Two levels of equality.** Under `det_mode`, zero divergences and bitwise equal
logits against batch-1 (`torch.equal` at 128 positions, batches 1/8/32, chunks 7
and 64). On the plain path, the first differing operation is named and the
fallback gives token-id equality on all 64 with maximum logit difference 0.0007.
Against the float32 oracle, 63 of 64 agree, the one difference a gap-0.0004
near-tie. The three claims compare different pairs and none implies another.

**The RL ratio.** On committed rollouts, fast-mode sampler versus trainer
forward has log-ratio standard deviation 0.004 and maximum magnitude 0.02; under
`det_mode` every per-token log-ratio is exactly zero, so $\rho\_t = 1$ bitwise.
On-policy RL assumes sampler and trainer are the same distribution; the fast-mode
gap is the measured violation at lag zero.

### The Evaluation Protocol and Artifacts <a id="det-protocol" name="det-protocol"></a>

Prompts are 64 book prompts, 128 greedy tokens; a batch of $b$ places the prompt among $b - 1$ random others and compares position by position against the alone-run; a chunked prefill of $c$ feeds chunks through `forward` with per-row positions. Greedy is the only sampler. Correctness cells: fixed-tile matmul unchanged by masked padding rows, padded axes equal across chunk sizes, `det_mode` flags restored on exit, the first-differing-operation cell on the plain path. Cost table follows the chapter's timing rules with CUDA graphs and min/max. Artifacts: divergence reports, gap histogram, predicted-versus-measured table, throughput table, RL log-ratio summary.

### Related Methods and Contrasts <a id="det-relations" name="det-relations"></a>

The **fixed split size** of [Decode Attention Kernels](#sec_lm_decode_kernels) is the attention half. **Speculative decoding** and **draft trees** run wider passes whose reduction differs from a decode row; their greedy checks need `det_mode` or float32. **Serving deterministic mode** of [Section 30.2](14_serving-01-workloads-and-service-objectives.md#sec_lm_continuous_batching) imports `d2l.det_mode`. **Reproducibility** of [Deterministic Arithmetic](10_builders-guide.md#subsec_deterministic_arithmetic) is the training-side relative. **On-policy RL** is where the lag-zero ratio becomes an algorithmic error; **engine determinism modes** (vLLM, `batch_invariant_ops`) apply the same principle.

### Limits of the Evidence <a id="det-limits" name="det-limits"></a>

One model, one host, one definition of equality: Qwen3-0.6B, 64 book prompts, greedy decoding; sampled decoding would use processed-distribution gaps. On another stack the outcome — bitwise equality or a named first differing operation — is part of the report. The equality is engine-internal, not agreement with a float32 oracle (one near-tie prompt apart) nor between engines. The cost table is five batch points with one tile configuration; the RL cell reads committed rollouts and never trains.

### Open Questions <a id="det-open" name="det-open"></a>

**A GRPO step with two samplers**: run one update with fast and deterministic samplers at matched seeds and report drift of the ratio and reward over 50 steps. **Faster shape-invariant tiles**: the fixed tile costs 43 percent at batch 32; a pre-registered tile table per $(M, N, K)$ might be fast and provably invariant. **The padding's cost** at short prompts is unmeasured. **Other precisions and shapes** (FP8, MXFP4, other widths, latent caches) have their own reduction structures. **Cross-engine agreement** with vLLM's mode is only begun.

### A Checklist for Deterministic Inference <a id="det-checklist" name="det-checklist"></a>

1. **State the claim level first**: bitwise equality against the engine's batch-1 run, token-id equality against a float32 oracle with counted near-ties, or cross-engine agreement.
2. **Measure batch dependence before fixing it**: divergence reports for alone, batch rows and chunked prefill; first-divergence positions, top-2 gaps, perturbation median and maximum against the gap distribution.
3. **Fix linears with a fixed tile and no split-K** (`d2l.fixed_tile_matmul`, ascending $K$, masked rows/columns, no atomics), fixed-order row reductions for norms and head, and **pad token and key axes** so decode, chunked prefill and full prefill share shapes.
4. **Fix the attention split size** at 256, use the math backend where needed, turn process settings off and read flags back on exit; run correctness cells on both paths, time both modes, and record artifacts with the pair of runs behind every equality.

### What the Section Establishes <a id="det-closing" name="det-closing"></a>

The same request returns different greedy continuations in different batches because addition is not associative and kernels choose reduction trees from step shapes: a GEMM's tile and split-K depend on $M$, attention's split count on batch and context, chunked prefill changes the query count. The perturbation — median 0.003, maximum 0.012 logit units between batch-1 and batch-8 Qwen3-0.6B — becomes a different token when it exceeds the top-2 gap: 2.4 percent of reference positions have gap below 0.012, predicting 96 percent diverging and mean first flip 42 under independence, against measured 77 percent and 24, with 47 of 49 divergences below the perturbation. `d2l.det_mode(token_pad=None, key_pad=None, fixed_split=256)` removes the dependence with the fixed-tile no-split-K matmul, fixed split size, math backend and deterministic process settings: logits are bitwise equal to the batch-1 run on the fixed-tile path, the plain path names the first differing operation and ships token-id equality plus a 0.0007 maximum logit difference, and the float32 oracle agrees on 63 of 64 with one near-tie counted. Cost: 0.97 of fast throughput at batch 1 and 0.57 at batch 32; the RL fast-mode log-ratio has standard deviation 0.004 at lag zero, and exactly one under `det_mode`.

### Notation for This Section <a id="det-notation" name="det-notation"></a>

| symbol | meaning |
|---|---|
| $M$, $N$, $K$ | rows (tokens in the step), outputs, inputs of a GEMM |
| $T$ | tokens in a forward pass (1 for decode, $n$ for prefill, $\gamma+1$ for verify) |
| $\varepsilon$, $\gamma\_K$ | unit roundoff and the summation error factor $K\varepsilon/(1-K\varepsilon)$ |
| $z\_{(1)}$, $z\_{(2)}$, $g\_t$ | top-1 and top-2 logits and their gap at position $t$ |
| $\delta$ | logit perturbation between two runs (measured 0.012 at batch 8) |
| $B\_M$, $B\_N$, $B\_K$ | fixed-tile matmul sizes (16, 64, 64) |
| `token_pad`, `key_pad`, `fixed_split` | the padding and split-size arguments of `d2l.det_mode` |
| $\rho\_t$ | per-token importance ratio between sampler and trainer |

### Reading the Section's Claims <a id="det-reading" name="det-reading"></a>

**Identities** — summation bound $\gamma\_K\sum|a\_i b\_i|$, float32 and BF16 sums in two orders, flip condition $g\_t < \delta$, independent-gap prediction, fixed-<span></span>$K$-loop no-split-K dependence only on $(N, K)$ — are derivations checked in worked cases. **Implementation checks** (fixed-tile matmul unchanged by masked rows, padded axes equal across chunk sizes, `torch.equal` across batches and chunks, the plain path naming its first differing operation, flags restored, the 47-of-49 check) fail loudly. **Model claims** (divergence table, 2.4 percent gap distribution, cost table, float32-oracle near-tie, RL log-ratio spread) are measured on Qwen3-0.6B on this host. **Directions from the literature** (batch composition changes logits deterministically; fixed schedules remove it) agree with measurement.

### The Fixed-Tile Kernel Line by Line <a id="det-kernel-line" name="det-kernel-line"></a>

The launch grid is `(cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))`: two program ids, no
third id over a split-K reduction, which is what makes the tree a function of the
output tile alone. `rows` and `cols` give output coordinates; `acc` is float32
whatever the input format, and every term is a float32 accumulation of BF16
products. The reduction loop `for k0 in range(0, K, BLOCK_K)` groups terms in the
same consecutive blocks of $B\_K = 64$ inputs in ascending order, accumulating
into the same `acc` whether rows are real or padding. Masks supply zeros outside
the matrices: a padded row's products are zero, and no program combines rows
within the reduction, so padded rows never touch another row's accumulator. The
row's tree depends only on $K$ and $N$; a row in a batch of one and a batch of
thirty-two gets the same sum if it lands in the same column tile.

The tile's cost is waste: at $M = 1$, a 16-row tile computes fifteen masked rows,
a 16-fold arithmetic waste that costs nothing while memory-bound (the weight
tile loads once and the masked dot runs on idle tensor cores); at $M = 32$ the
waste is zero but the tile is not the fastest large-<span></span>$M$ tile — the 0.97 to 0.57
cost curve. A second, smaller cost is casting: a float32 path for the oracle uses
a float32 `tl.dot` or disables tensor cores, so the oracle check is not timed.
The kernel is also the oracle for padding: comparing a row's output with and
without fifteen masked rows asserts bitwise equality (`torch.equal`), the pattern
used for every shape-invariance check.

<!-- Figure slot: fig_lm_det_reduction: one row's dot product summed by two tile schedules, the trees side by side, the last bits differing. -->
<!-- Figure slot: fig_lm_det_divergence: fraction of prompts diverged against position, fast and deterministic. -->
<!-- Figure slot: fig_lm_det_cost: tokens per second against batch in both modes. -->

### Summary <a id="summary-3" name="summary-3"></a>

- Batch composition changes greedy continuations deterministically: kernels choose tiles and split-K from $M$, addition is not associative, and a flip happens when the top-2 gap is below the perturbation (measured 0.012 logit units).
- On 64 prompts and 128 tokens, 49 (77%) diverge as a batch-8 row; the gap distribution predicts 96% and mean first flip 42 against 77% and 24 measured; 47 of 49 divergences have gap below the perturbation.
- Batch-invariant inference fixes the tile and removes split-K (`d2l.fixed_tile_matmul`), fixes the split **size** (256) not count, uses math attention where needed, and turns off TF32, autotuning and nondeterministic algorithms; `d2l.det_mode(token_pad=None, key_pad=None, fixed_split=256)` wraps the four changes and pads token and key axes.
- Three claim levels: bitwise equality against the engine's batch-1 run (met on the fixed-tile path); token-id equality with a float32 oracle up to counted near-ties; cross-engine agreement, implied by neither.
- Cost: 0.97× fast throughput at batch 1, 0.57× at batch 32; fixed splits within 2%; in the RL cell the fast sampler's log-ratio has standard deviation 0.004 (max 0.02) at lag zero and exactly 1 under `det_mode`; the float32 oracle agrees on 63 of 64 prompts, the one difference a gap-0.0004 near-tie.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(check) Four-term sums by hand.** Find two reduction orders of a four-term BF16 sum with different answers, compute both in BF16, and explain which term is lost by which order.
1. **(derive) Expected first divergence.** From a top-2 gap distribution (about 2.4 percent below $\delta$), derive the expected first flip and the fraction diverging within 128 tokens under independence; compare with measured mean and median.
1. **(derive) Fixed split size against fixed split count.** Show why a fixed split **size** makes a row's attention tree depend only on its `kv_len`, while a fixed **count** depends on batch or chunk; what goes wrong with chunked prefill?
1. **(measure) The cost of each change.** Time the decoder at batches 1 to 32 in fast mode and under `det_mode`, enabling the four changes one at a time, and report which costs most at each batch.
1. **(measure) The mechanism check.** Plot top-2 gap at first divergence against maximum logit difference between batch-1 and batch-<span></span>$b$ runs; report the fraction below the perturbation and compare with 47 of 49.
1. **(open) A GRPO step with two samplers.** On committed rollouts, run one GRPO step with fast and deterministic samplers at matched seeds, both evaluated by the trainer's forward; report drift of $\rho\_t$ and reward over 50 steps.
1. **(derive) The constant-hazard fallacy.** What constant flip probability produces 77 percent diverging within 128 tokens (about 1.14 percent)? Compare with the observed 2.4 percent; explain with two prompt populations and why mean first-divergence position is better under a time-varying hazard.
1. **(measure) The verification pass under det_mode.** Implement the speculative greedy-equality check ($T = \gamma + 1$ pass against the one-token greedy continuation) with and without `det_mode` and in float32; report how many of 64 prompts differ.
