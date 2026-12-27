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
context and 1.44 times at 8,192 tokens of cache, because the uncompressed tied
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


### The Roofline of a Decode Step <a id="fast-roofline" name="fast-roofline"></a>

A decode step is one matrix-vector product per weight matrix, with the same weights read once for every token the step produces. Its time is therefore bounded by the slower of two terms: the bytes that must cross memory divided by the memory bandwidth, and the arithmetic operations divided by the rate of the arithmetic units. Write $N$ for the active parameters of the model in the arithmetic, $\pi$ for the peak arithmetic rate of the format the weights are stored in, and $\beta$ for the memory bandwidth; the step time is

$$t \ge \max\left(\frac{W + b\\,L\\,k\_{\text{KV}}}{\beta},\\; \frac{2 N b}{\pi}\right),$$

where $W$ is the weight bytes, $b$ the batch (the number of sequences the step serves), $L$ the context each sequence holds, and $k\_{\text{KV}}$ the key–value bytes per token that the ledger below defines. The two terms are the memory roof and the compute roof of [Three Regimes](19_chapter_computational-performance.md#subsec_perf-regimes), and which one binds is decided by the **arithmetic intensity** — the operations divided by the bytes. At batch one the intensity is roughly $2N / W$, which for a sixteen-bit weight is one operation per byte regardless of model size; the device's ridge point is $\pi / \beta$, about 165 operations per byte for BF16 on the card of this chapter. One operation per byte is a hundred and sixty times below the ridge, so single-stream decode is as memory-bound as a kernel can be, and the only things that move it are fewer bytes read or a faster memory.

At larger batch the arithmetic term grows with $b$ while the weight term does not, so the intensity rises and the regime can change. With the cache included, the arithmetic of attention also grows with the context, and on Qwen3-0.6B at the prompt lengths of the notebook (a few hundred tokens) the memory term stays above the arithmetic term at every batch measured: the weight read is amortized over the batch, but each sequence's cache read is not, and the cache alone costs more bytes per row than the arithmetic of a row costs operations. At zero context the two terms cross at $b = W \beta / (2 N \pi) \approx 164$ for Qwen3-0.6B on the 1 TB/s card; with a 512-token cache the cache term in the denominator exceeds the operations per byte, and the measured throughput instead approaches the memory term's asymptote, $\beta / (L k\_{\text{KV}})$ tokens per second. The hardware chapter's step-time model `d2l.ServingModel(...).decode_step(b, L)` carries both terms, and the notebook's last cell overlays it on the measured throughput against batch. The roofline also says what a weight format can and cannot buy: compressing the weights lowers the first term's $W$ and never touches the second, so at large batch a weight-only format's gain shrinks toward the arithmetic term's share — the Amdahl accounting of [Fewer Bytes: Weight-Only Kernels](#fast-quant).

### Reading the Opening Profile <a id="fast-profile" name="fast-profile"></a>

The opening cell's ten-step profile is the section's to-do list, and reading it takes three numbers: the step time against the ledger bound, the number of kernels launched per step, and the fraction of wall time during which the GPU was running anything. The eager `generate_cached` loop launches about 300 kernels per step — an embedding lookup, two RMSNorms, the three projections, QK-norm and RoPE, the attention, the output projection, the gate and up projections, the elementwise product, the down projection, the final norm and the output head, each as one or several kernels, together with the sampling operations and every tensor allocation the dynamic cache makes. The host enqueues them one at a time; with a launch cost of eight microseconds a kernel the step spends about 2.4 milliseconds in host work alone, and if each kernel is small the GPU drains between launches and sits idle for most of the step: the opening cell's busy fraction is below one half.

The census of kernels is what a profiler's timeline shows as a ladder of short bars and gaps, and each gap has an owner. The gaps between the small elementwise kernels (the norms, the residual adds, the RoPE rotation) are **launch overhead**, removed by graphs; the long bars that repeat under different names are matrix-vector products that come from **reading weights**, bounded by the ledger and attacked only by fewer bytes; the attention kernel at a short context is a small bar whose time grows with the context, the subject of [Decode Attention Kernels](24_chapter_lm-12-inference-02-decode-attention-kernels.md#sec_lm_decode_kernels); the gaps around attention and the sampling are **host synchronization** — a `.item()` that reads a scalar back from the device stalls the pipeline until the work before it completes, and the sampling loop that reads the sampled token does it every step. Two of the three owners are removed in this section, the graph and the single static pass; the third and the fourth are the subjects of later sections. The profile is read before any change is made, and after each change the same ten steps are re-profiled so that the step-time saving of a change is attributed to the owner it removed.

### The Ledger in Numbers <a id="fast-ledger-detail" name="fast-ledger-detail"></a>

The ledger is not an estimate: every byte in `d2l.decode_ledger` is a tensor that the forward pass actually reads, and every row of the notebook's stage table is measured against its own row of the ledger. For Qwen3-0.6B the weight term is 1.19 GB in BF16: the 28 blocks hold 881 MB (the seven linears of each block, 28 × 15.7 million parameters at two bytes) and the tied embedding-and-head matrix holds 311 MB. The cache term is $k\_{\text{KV}} = 2 L H\_{kv} d\_h e = 2 \times 28 \times 8 \times 128 \times 2 = 114{,}688$ bytes, 112 KiB, per token, for the 28 layers, eight key–value heads, 128-wide heads and two-byte BF16 entries. The bound at 1 TB/s is then a one-line table over context lengths:

| context ℓ | cache bytes | bytes per step at batch 1 | bound at 1 TB/s |
|---|---|---|---|
| 0 | 0 | 1.19 GB | 840 tok/s |
| 512 | 0.059 GB | 1.25 GB | 800 tok/s |
| 8,192 | 0.94 GB | 2.13 GB | 469 tok/s |
| 32,768 | 3.76 GB | 4.95 GB | 202 tok/s |

The cache overtakes the weights at about 10,400 tokens for the BF16 model; quantized to int4 the weights fall to 0.55 GB and the crossing moves to about 4,800 tokens, the number the opening cell of [KV-Cache Quantization](24_chapter_lm-12-inference-06-kv-cache-quantization.md#sec_lm_kv_quantization) prints. At batch $b$ the bytes per step are $W + b \ell k\_{\text{KV}}$: the weight read is shared by the batch, the cache read is not. That asymmetry is the whole reason batching raises throughput: at batch eight and 512 tokens the bytes per step are 1.19 + 8 × 0.059 = 1.66 GB for eight tokens, 208 MB a token against 1.25 GB a token at batch one, and the bound per token falls by a factor of six — until the cache's own bytes, which the batch does not share, or the arithmetic term, set the floor.

The ledger's surprise is the tied head. The embedding matrix is 151,936 rows of 1,024 channels, 311 MB; an embedding *lookup* reads one row of it per token, 2 KB, which is nothing, but the output *head* multiplies the hidden vector by all 151,936 rows, so the tied matrix's 311 MB is read in full on every decoded token. For Qwen3-0.6B that is 26 percent of the weight bytes, and the speedup available from quantizing the blocks alone is capped by it: the body could shrink by four in int4 while the head stays BF16, and the byte bound would improve only by $1192 / (881/3.76 + 311) = 1192 / 545 \approx 2.19$ at zero context, less with a cache. The ledger makes the cap explicit before a kernel is written, which is why the int4 arm of the notebook is run in two variants, the body alone and the untied head quantized too. Qwen3-4B, whose head is untied and 10 percent of its bytes, is not so capped; the exercise computes both shares.

### The Stage Table and Its Bounds <a id="fast-stages" name="fast-stages"></a>

The notebook has eleven stages at batch one, each change making one addition and each timed seven times in interleaved order, with the minimum and maximum reported. The prompts are 16 headings from the book corpus, each generating 256 tokens; the stages share the prompts and the greedy decoding. Each stage's bound is recomputed from the ledger for the bytes that stage reads, so that no stage is credited with a speedup it did not earn. The table summarises the stage results (measured, this host); the bound column is recomputed per row, and a percent-of-bound column is the stage's tokens per second divided by its own bound:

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

The largest single jump is the graph, from 440 to 650 tokens per second, in direction and as measured: the compiled stage removed some launch overhead but left the Python-level loop between kernels, and the captured graph removes the gaps between the launches of a whole step. The quantized rows fall below their bounds by more than the BF16 rows because their kernels do the dequantization on the fly and their bytes are smaller against the same fixed per-step overheads; the last two rows are labeled **simulated** in quality and judged by their top-1 agreement, and the bytes column uses the packed format's effective bits. A stage is ordered above another only when their min–max intervals do not overlap; the two quantization rows and the library reference are close enough to each other at the tails that the text marks them as ties where the intervals overlap. The numbers are of this host, and the ledger bound is recomputed on the host's measured bandwidth before the table is printed.

### Worked Cases: Graph, Buckets and Amdahl <a id="fast-worked" name="fast-worked"></a>

**The graph's gap in microseconds.** Take the section's worked numbers. A step has $n = 20$ kernels, each taking $g\_i = 10$ µs on the GPU (so $\sum g\_i = 200$ µs), and the host enqueues one every $c$ seconds. The step ends when the last kernel drains, at $T = \max\_i (i c + \sum\_{j \ge i} g\_j) \ge \max(\sum g\_i,\\, n c + g\_n)$. With $c = 8$ µs: $n c + g\_n = 160 + 10 = 170$ µs, below the 200 µs of GPU work, so the GPU stays busy and the step is GPU-bound at 200 µs; with $c = 20$ µs: $n c + g\_n = 400 + 10 = 410$ µs, so the step is CPU-bound at about 400 µs and the GPU is idle for half of it. A captured graph replays the same 20 kernels with a per-kernel host cost $c\_g = 2$ µs: $n c\_g + g\_n = 40 + 10 = 50$ µs, below 200 µs, so the step returns to the GPU-bound 200 µs — the graph removed about $n(c - c\_g) = 20 \times 18 = 360$ µs of wait. Two readings follow: a graph helps only when $n c > \sum g\_i$ (when the step is already GPU-bound it changes nothing), and the fraction it removes is set by the host cost per launch, not by the GPU's speed. The 440-to-650 tokens per second jump of the stage table is this formula on a real step.

**Buckets and the wasted quarter.** A geometric bucket scheme of ratio $r = 2$ gives a request of length $\ell$ a slab and graph sized to the smallest power of two at least $\ell$. The bytes the attention kernel reads for the cache are proportional to the slab's length, not to $\ell$, so the waste is $(\text{slab} - \ell)/\text{slab}$. If $\ell$ is distributed uniformly on the log scale within a bucket — the natural model for request lengths across orders of magnitude — then $\mathbb{E}[\ell]/\text{slab} = (1 - 1/r)/\ln r$, which for $r = 2$ is $0.5 / \ln 2 = 0.721$, a wasted fraction of 27.9 percent, the "about a quarter" of the text; smaller $r$ cuts the waste but multiplies the number of captured graphs and pool allocations, and the exercise finds the ratio balancing the two. Bucketing restores the $W + \ell\_{\text{true}} k\_{\text{KV}}$ line only while the true context is short against the maximum slab; once every request fills its slab the tax vanishes, and the plot of decode time against true context at a maximum length of 8,192 with and without buckets bends down toward the predicted line exactly where the requests leave the bucket's top.

**The Amdahl arithmetic for the int4 body.** Compressing a fraction $f$ of the bytes by a factor $r$ gives a byte bound multiplied by $1/((1-f) + f/r)$. For Qwen3-0.6B with int4 on the blocks alone, $f = 881/1{,}192 = 0.739$ and $r = 16/4.25 = 3.765$ (the 4.25 effective bits of the int4 format), so the speedup at zero context is $1/(0.261 + 0.739/3.765) = 2.19$, the number the text quotes. With an 8,192-token cache in the ledger the same arithmetic is $2{,}132/(1{,}192 - 881 + 881/3.765 + 940) = 2{,}132/1{,}485 = 1.44$, not 2.19: the cache joins the bytes, and the uncompressed head is still a quarter of them. The two numbers are the reason the text separates the zero-context ratio from the long-context one, and the reason the table's int4 row is quoted at 75 percent of its own bound rather than against the BF16 bound. With the head quantized too (after untie), the bytes are $1{,}192 - 881 - 311 + 234 + 83 = 317$ MB and the bound rises to 2,660 tokens per second, but the quality screen on the 64k-token slice and the top-1 agreement decides whether that row is deployable: the int4 head is where the screen is likeliest to fail its 98 percent line, and if it does the table says so.

### The Static Cache and Its Invariants <a id="fast-invariants" name="fast-invariants"></a>

The fast decoder's cache is a fixed contract, and the contract is tested before any timing. A **static cache** allocates, once per slot, one contiguous slab of shape $[L\_{\max}, H\_{kv}, d\_h]$ for keys and one for values; a **slot** is one request's place in the batch, with its own position `pos` and its valid length `kv_len` kept as device tensors. Four invariants define the protocol of `d2l.KVCache` (`append`, `view`, `copy_slot`, `copy_cols`, `reset`, `nbytes`):

- **Append writes at the slot's `pos` and advances it.** The mask of a step of $T$ tokens at positions $p\_0, \dots, p\_{T-1}$ is $j \le \text{kv\_len} + t$: a key at column $j$ is visible to query $t$ if it lies in the already-valid prefix or at or before the query's own offset. A prefill of $T = n$ tokens sees a causal mask over the prompt; a decode of $T = 1$ sees every key; a verification pass of $T = \gamma + 1$ sees the prefix plus its own causal step — one formula, three uses, which is why one `forward(tokens, pos)` primitive serves all three, and why the later sections of the chapter that need a wider pass (12.4's verification, 12.5's draft trees) do not touch the model code.
- **Padded prefill batches pass per-row positions.** A short prompt padded to the batch's shape sees the same keys it would see alone: row $r$'s queries attend to its own columns up to its own `pos`, and the pad tokens contribute nothing. The correctness cell compares the per-row logits of a padded batch of four prompts of lengths 5, 17, 64 and 200 with the single-prompt logits and finds them equal; a mask that used a shared length fails this test at the shortest prompt.
- **The slot's state lives on the device.** `pos` and `kv_len` are device tensors advanced by the step itself; nothing copies them to Python between steps. A graph that captured a Python integer for the position replays the stale value forever, which is the failure the stale-position test exists to catch: the test advances the position across three replays and checks the cache column written each time.
- **Rollback and copy are valid column operations.** Later sections (a rejected speculative suffix in 12.4, a tree path in 12.5, a branch in 12.6's sweep) need `copy_slot` and `copy_cols` to copy a prefix of columns between slots and `reset` to drop a suffix without renumbering; the rotary positions of the surviving columns are their original positions, so a rollback is a truncation of `kv_len`, not a rewrite of the keys.

The seven correctness checks of the notebook are written against these invariants: `FastGenerator(mode='eager')` in float32 with TF32 off matches the full forward at ten prompt lengths including 1 and a cache-filling prompt (relative error below $10^{-5}$), matches `forward_cached`, gives per-row logits for the padded batch equal to the single-prompt logits, replays a graph bitwise equal (`torch.equal`) to eager in BF16, and reproduces `generate_cached` greedily on 20 prompts end to end. The cache's `nbytes` agrees with the ledger's formula to the percent, and each slot's slab is allocated for the maximum length of its bucket, which is where the length-bucket accounting of [Wasted Bytes and Length Buckets](#fast-buckets) enters.

### What a Graph Captures and What It Does Not <a id="fast-graph-scope"></a>

A CUDA graph records the kernel launches, their arguments and the addresses of the tensors they read and write, and replays the whole sequence with one host call. What it requires is that all state be **static**: fixed tensor addresses for every input, output and scratch buffer, fixed shapes, and no host synchronization inside the captured region. What it does not do is make kernels faster or shrink the bytes they read — a graph removes gaps, and only gaps; the ledger bound is unchanged. The notebook's capture therefore fixes the batch size and the slot layout, allocates the input token buffer and the position tensors on the device once, captures the whole `decode_step` (embedding lookup, blocks, head, arg-max) leaving the **sampling** outside, because sampling turns the arg-max into host data.

The two host costs a graph attacks are the per-launch enqueue and the synchronization. The enqueue is the $c$ of the worked case; the synchronization is a scalar read like `.item()` after a replay, which waits for the GPU to finish the work that produces the scalar before the host can continue — a stall as long as the step itself if it is placed after every kernel. `sync_every` in the generate loop controls how often the loop reads anything back from the device: the notebook's sweep of `sync_every` in $\lbrace 1, 4, 16, 64 \rbrace$ shows tokens per second rising as the reads are spaced out, up to the point where the host needs the sampled token for other work. The position and length counters stay on the device for the same reason; a `.item()` on them between steps reintroduces the gap the graph removed. Capture itself costs: each graph takes a warm-up and a capture pass, and the first request's compile-plus-capture latency (one to three minutes with `torch.compile(mode='reduce-overhead')` in the notebook) is kept out of the steady-state number and reported separately. Graphs are captured per batch size and per length bucket, so the bucket count multiplies the capture count; the notebook prints it.

When the graph fails, the failure is reported rather than hidden. A quantized tensor subclass from a weight-only format may defeat capture; the notebook's fallback runs an eager decode with the overhead stated and labels the row, so a quantized stage's speed is comparable only against its own bound and not against the graphed BF16 row. `torch.compile(mode='reduce-overhead')` is compared with the manual capture: the compiled stage removes some launch overhead and fuses some elementwise work, but without a captured graph it keeps a Python loop around the launches, and the stage table's 440 tokens per second against the manual graph's 650 is the gap between the two. Reading the graph's effect therefore needs the same profiling discipline as before: the GPU-busy fraction after the graph should approach one, and the gap between measured and bound should now be the kernels' own efficiency rather than the host's.

### Inside the Weight-Only Kernels <a id="fast-kernel-detail"></a>

A weight-only kernel stores the weights packed and **dequantizes them inside the matrix multiply**: the forward pass never materializes a BF16 weight tensor. For int4 the packed format is the one of [Quantized Fine-Tuning](24_chapter_lm-07-finetuning.md#sec_lm_qlora) and [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference) — two 4-bit codes per byte along the input dimension, one BF16 scale and zero per group of 128 input channels — and the kernel that reads it, **tinygemm** on this stack, dequantizes a group's codes into a register tile, multiplies by the BF16 activation tile, and accumulates in BF16 or FP32. **Marlin** is the relative that stays near its byte ratio up to batch 16 or 32: it stages the dequantized weights in shared memory with a tile shaped for small batches, so the dequantization cost is amortized over more rows before the kernel turns compute-bound. Both formats' byte ratio is what the ledger's compressed row counts; neither changes the quality screen.

The byte gain is capped twice. The first cap is the Amdahl fraction of the ledger: only the compressed tensors save bytes, and the tied head is read in full on every token unless it is quantized too. The second is the **arithmetic term** of the roofline: the kernel does the matrix multiply at the BF16 rate after dequantizing each weight, adding about two extra operations per weight on CUDA cores — the exercise of [The Roofline of a Decode Step](#fast-roofline) finds the batch up to which W4A16 with fused dequantization stays bandwidth-bound, and past which the dequantization arithmetic starts to matter. At batch one the kernel is well inside the bandwidth-bound regime and the byte bound is the target; at large batch the arithmetic term and the decompression cost take over and the tokens per second approach a lower ceiling than the byte ratio predicts. The `quantize_head=True` switch removes the first cap only by **untying the tied matrix first**: the embedding lookup must stay in BF16 (the lookup reads rows, and its 311 MB is the same matrix), while the output head gets its own packed copy; the untie costs one extra matrix in memory (the 311 MB of the head, unless shared) and a test checks that the embedding lookup is still BF16. The quality screen is measured before the speed is quoted: the 64k-token slice of the book corpus reports the negative log-likelihood of each quantized row and its top-1 agreement with the float32 reference; the 98 percent top-1 line is a screening threshold, and an int4 head that fails it is recorded as failing. Every quantized row of the stage table is **simulated (fake quantization)** in quality and labels its kernel timing separately, and no simulated quality result is given a speed it did not measure.

### Production Settings and Kernels <a id="fast-production" name="fast-production"></a>

The notebook's stack stands beside the production stacks that solve the same step. **Weight-only kernels** in the wider ecosystem carry the names tinygemm and Marlin on CUDA; the byte accounting does not care which kernel reads the packed tensor as long as its dequantization stays inside the multiply. **Serving engines** — vLLM, SGLang and the rest — are the subject of Chapter 13 and are not run here; their scheduling, paged memory and prefix caching are exactly what comes after this single-stream decoder is near its bound. The library reference rows are Transformers' static cache with `torch.compile`, compared against the notebook's manual graph; the compilers' capture modes (`reduce-overhead`, `max-autotune`) differ in first-call cost and in whether a quantized tensor subclass can be captured, so the notebook pins the release and reports which mode it ran. **Quantized formats** come from [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference) and the formats of the same chapter; on this stack the int8 and int4 rows run through the torchao kernels, which read the packed weights and dequantize in registers, and the stage table labels each row's kernel. Nothing in the section adds a custom CUDA kernel: the graph, the static cache and the length buckets are host-side and shape-side changes around existing kernels, and the first kernel written by the chapter is the decode attention kernel of [Decode Attention Kernels](24_chapter_lm-12-inference-02-decode-attention-kernels.md#sec_lm_decode_kernels).

Three settings deserve naming because they move the measured fraction of the bound. The **CUDA graph capture mode** (thread-local versus global, and whether the capture is done on a side stream) changes only the capture mechanics, but a capture that includes an allocation or a host read fails; the notebook captures on a fresh stream and asserts replay correctness. The **allocation of the static cache** (one slab per slot, max length of the bucket) sets the memory the host must reserve: a bucket for 8,192 tokens and a batch of 32 needs $32 \times 8192 \times 114{,}688 \times 2 \dots$ — the ledger's cache term times the batch — and the pool size is the sum of the bucket slabs. The **`torch.compile` mode** decides whether the compiled stage fuses elementwise kernels (which lowers the kernel count and helps the CPU-bound regime) or only removes some host overhead; the table's 440 tokens per second is what the `reduce-overhead` mode gives on this host without manual capture. A reader who wants one change to port to another stack should port the static cache and the graph first; the buckets and the quantized kernels follow the workload and the memory budget.

### Related Methods and Contrasts <a id="fast-relations" name="fast-relations"></a>

The section's levers are the host-side and byte-side halves of one problem, and each relative removes a different term of the step time. **Speculative decoding** of [Speculative Decoding](24_chapter_lm-12-inference-04-speculative-decoding.md#sec_lm_speculative) does not remove bytes per token; it verifies several tokens per weight read and so lowers the number of weight reads per emitted token — a direct attack on the ledger's $W$ term, complementary to quantizing it. **Decode attention kernels** of [Decode Attention Kernels](24_chapter_lm-12-inference-02-decode-attention-kernels.md#sec_lm_decode_kernels) lower the second term of the ledger, the cache read, at long context; at the short contexts of this section's notebook the attention kernel is a small share of the step and its absence from the stage table is deliberate. **KV-cache quantization** and **eviction** of [KV-Cache Quantization](24_chapter_lm-12-inference-06-kv-cache-quantization.md#sec_lm_kv_quantization) and [KV-Cache Eviction and Selective Reading](24_chapter_lm-12-inference-07-kv-cache-eviction-and-selective-reading.md#sec_lm_kv_eviction) shrink or drop the cache term $\ell k\_{\text{KV}}$; they leave the weight term untouched. **Serving** of Chapter 13 is the multi-request relative: batching raises throughput by sharing each weight read across rows, and the serving engine's scheduler, paged memory and prefix cache are what fill the batch between decode steps. **Batching** of [From One Stream to Many](#fast-batch) is where this section's single-stream bound meets the engine: the measured curve of tokens per second against batch is the step-time model `d2l.ServingModel` overlaid, and the hand-off is that single-stream latency and batched throughput are two ends of one roofline. **Long-context alternatives** in [The KV Cache and Cache Reduction](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache) — sliding windows and attention sinks — cap the cache term structurally rather than compressing it; they are architectural choices rather than after-training ones and belong with [KV-Cache Eviction and Selective Reading](24_chapter_lm-12-inference-07-kv-cache-eviction-and-selective-reading.md#sec_lm_kv_eviction). And **weight quantization** itself is [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference)'s subject: this section uses its formats and kernels and restates only the Amdahl accounting that turns their byte ratios into a decode bound.

### Limits of the Evidence <a id="fast-limits" name="fast-limits"></a>

The evidence is one model, one host, one workload and one stream. The model is Qwen3-0.6B in BF16 with its tied head; Qwen3-1.7B and the larger checkpoints have different head shares (the exercise computes them) and a different arithmetic-to-byte ratio, so the batch at which the regimes cross moves. The host is one GPU of the build box whose measured copy bandwidth is substituted into every bound; another card or another power state changes the fraction and the absolute numbers, and the shared build box's rule of discarding a repetition during which another process ran is part of the measurement. The workload is 16 prompts from the book corpus, 256 greedy tokens each, at short contexts; the stage table is not a claim about chat traffic, long contexts or sampled decoding, and the bucket experiment is the one place where context varies. The bound is an upper bound computed from the ledger, not a measurement of the kernel's efficiency; the fraction of bound column says how much of the ideal the kernel reaches on this host, and the quantized rows' bounds use the formats' effective bits. Timings come from interleaved repetitions with min and max reported, and an ordering is claimed only when the min–max intervals do not overlap; the notes on ties are printed beside the rows. The quantized rows' quality is a 64k-token slice and a top-1 screen, not a full evaluation; the full quality of the dense four-bit checkpoints is [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq)'s. Finally, the chapter's later sections change the same decoder in ways this section's numbers do not include: split-KV attention at long context, deterministic mode, speculation, cache quantization and eviction, and device inference each have their own limits and are not combined here.

### Open Questions <a id="fast-open" name="fast-open"></a>

**A fused RMSNorm-plus-GEMV kernel.** The norm and the following matrix-vector product are two kernels and two passes over the hidden vector; fusing the norm into the GEMV's prologue removes one launch and one read per block. The notebook's exercise writes the Triton kernel and times it at batch one; whether the fusion beats two well-tuned kernels at larger batch, where the norm is a small share of the step, is the measurement.

**A graph strategy for many buckets.** Each bucket needs its own captured graph and its own cache slab; a serving engine with hundreds of lengths has to choose the bucket granularity against capture cost and pool memory. The exercise's page-and-bucket cost is one point; a learned or adaptive bucket set driven by the request length histogram is open.

**The head on the critical path.** The tied head's 311 MB per token is a quarter of the bytes on the smallest model. Sharing the head's read with the blocks' reads, quantizing it after untying, or using a smaller output vocabulary are different answers that cost quality or architecture; the section measures only the first two's bytes and screens their quality on a slice.

**Compile and capture on quantized subclasses.** The fallback to eager decoding when a quantized tensor subclass defeats graph capture is stated, not solved; a capture that supports the packing, or a kernel that reads the packed tensor inside a captured step, would bring the quantized rows to the same 80 percent-of-bound neighborhood as the BF16 graph.

**Where the compute roof actually binds on this model.** The roofline's arithmetic term crosses the memory term at batch 164 for Qwen3-0.6B with zero context, and the cache keeps the step memory-bound at the measured contexts; a workload with very short contexts and large batches — a chat server serving one-token continuations — is where the arithmetic roof and the dequantization arithmetic would show, and the section does not run it.

### A Checklist for a Fast Decode Step <a id="fast-checklist" name="fast-checklist"></a>

1. **Compute the ledger first**: weight bytes (blocks plus the tied head separately), cache bytes per token $k\_{\text{KV}}$, the step bytes $W + \ell k\_{\text{KV}}$, and the bound at the host's measured bandwidth. Print the bound beside every stage.
2. **Measure the bandwidth and the rate** on the host before quoting the ceiling: copy bandwidth repeated, arithmetic rate if the roofline is used, the GPU-busy fraction from the profile. The datasheet is not the measurement.
3. **Run the correctness cells before any timing**: float32 eager against the full forward at ten prompt lengths, `forward_cached`, the padded batch with per-row positions, graph replay bitwise equal to eager in BF16, and greedy end to end against the reference loop.
4. **Fix the cache and the positions**: one slab per slot sized to the bucket's maximum, `pos` and `kv_len` as device tensors, mask $j \le \text{kv\_len} + t$, and a test that advances the position across three replays.
5. **Capture the whole step in a graph** with shapes and addresses fixed, sampling and host reads outside, one graph per batch size and bucket; report capture time separately and check the first request's latency.
6. **Remove host synchronization from the loop**: no `.item()` or Python position between replays; sweep `sync_every` if the loop needs a scalar; the graph only removes gaps, it does not shrink the bound.
7. **Bucket the lengths** when requests are shorter than the maximum; state the bucket ratio, the wasted fraction it implies (about 28 percent for ratio 2 on a log-uniform length), and the number of graphs and slabs it costs.
8. **Try weight-only formats next**, computing the Amdahl fraction $f$ of the bytes they compress, the ratio $r$ of the format, and the cap of the uncompressed head; untie explicitly before `quantize_head=True`, and screen the quality on a held-out slice with the top-1 threshold stated.
9. **Report time the way the performance chapter does**: warm-up, synchronization, interleaved repetitions with minimum and maximum, no overlap for an ordering, the bound recomputed per row, and the GPU-busy fraction beside the stage.
10. **Label every result**: simulated quality is not a deployed speed; a quantized tensor subclass that defeats capture falls back to eager with the overhead stated; a stage's speed is compared with its own bound and its own kernel, and the artifact lists the host, the bandwidth and the configuration.

### What the Section Establishes <a id="fast-closing" name="fast-closing"></a>

A single-stream decode step is bounded by the bytes it reads, $B\_{\text{step}} = W + \ell k\_{\text{KV}}$, divided by the memory bandwidth — the ledger of the section, with the tied head counted in $W$ because the output head reads the whole tied matrix even though the embedding lookup reads one row. At batch one the arithmetic term of the roofline is far below the memory term for any sixteen-bit model, so a faster decoder is made of fewer bytes read and fewer host gaps, nothing else. The static cache keeps one slab per slot with device positions and serves prefill, decode and later verification with one `forward(tokens, pos)` primitive; CUDA graphs remove about $n(c - c\_g)$ of launch wait when the step is CPU-bound and nothing when it is not; length buckets restore the true-context byte line at the price of one graph and one slab per bucket; and weight-only kernels dequantize inside the multiply and are capped by the Amdahl fraction they do not compress. On Qwen3-0.6B at batch one the stage table moves from 190 tokens per second for the eager library loop to 650 with the manual graph (81 percent of the 800 bound), and the quantized rows take over from there within their own ceilings, with the int4 head's quality screened before its 71 percent is credited. The measured curve of throughput against batch hands the decoder to Chapter 13, where scheduling, paged memory and prefix caching fill the batch that the roofline's memory term rewards.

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
| $k\_{\text{KV}}$ | (cache) bytes per token per sequence |

### Reading the Section's Claims <a id="fast-reading" name="fast-reading"></a>

The section makes four kinds of statements. The **identities** — the byte ledger $B\_{\text{step}} = W + \ell k\_{\text{KV}}$, the launch model $T = \max\_i(i c + \sum\_{j \ge i} g\_j)$ and the graph saving $n(c - c\_g)$, the geometric-bucket waste $(1 - 1/r)/\ln r$ (27.9 percent for ratio 2), the Amdahl byte bound $1/((1-f) + f/r)$, and the roofline's two terms — are derivations, and the worked cases check them on numbers small enough to recompute. The **implementation checks** — float32 eager against the full forward below $10^{-5}$, padded-batch logits equal to single-prompt logits, graph replay `torch.equal` to eager in BF16, the stale-position replay test, `nbytes` against the ledger — are exact to float tolerance and fail loudly. The **model claims** — the eleven-stage table with tokens per second, minimum and maximum, bytes per step, the recomputed bound, the percent of bound, the GPU-busy fraction and the kernels per step — are measured on this host against each stage's own ledger bound, with quantized quality a 64k-token slice and top-1 screen labeled simulated. The **directions from the literature** — that a graph removes launch gaps and passes on the largest single jump, that length buckets help only while the context is short against the maximum, that weight-only formats dequantize inside the multiply and cannot pass the Amdahl cap of the head, and that the paired sequence of eager, compiled, quantized and speculative decoders is the template of the PyTorch blog — are stated where the section's measurement agrees; the magnitudes are the notebook's and the host's.

### The Evaluation Protocol and Artifacts <a id="fast-protocol" name="fast-protocol"></a>

Every number in the stage table is produced under one protocol, and the protocol is part of the result. Timing follows the rules of the performance chapter: the host is warmed up until a repetition's time stops falling, every timed region is bracketed by `cuda.synchronize()` (or its end is inside a captured graph whose replay time is measured around the replay call), and the repetitions are interleaved across stages rather than run stage by stage, so that a change in the shared build box's state affects the stages alike. Each stage is run seven times and reports the minimum and the maximum beside the median, and a repetition during which `nvidia-smi` shows another process on the GPU is discarded and repeated. A stage is ordered above another only when their min–max intervals do not overlap; the notebook marks the overlapping pairs as ties in the table rather than choosing a winner from point estimates. The first call's compile and capture cost is measured and printed separately and never enters the steady-state tokens per second.

The prompts are fixed: 16 headings from `d2l.book_corpus`, each generating 256 new tokens greedily with a minimum length so that runs are comparable, and the same 16 prompts in the same order for every stage and every row. The correctness cells run before the timing cells and on the same model, so a stage that shares a kernel with a failed check is not timed. Quality for the quantized stages is the negative log-likelihood on a fixed 64k-token slice of the book corpus and the top-1 agreement with the float32 reference; the 98 percent top-1 line is a screen, and a row that misses it is marked as failing rather than dropped. For each stage the ledger recomputes the bytes per step from the stage's own tensors — the quantized rows use the effective bits of their packing, with the head counted at its own precision — and the percent-of-bound column is that stage's measured tokens per second divided by its own bound. The host's measured copy bandwidth, its GPU model, the driver and CUDA versions and the pinned library releases are printed once at the top of the notebook and repeated in the artifact.

The artifacts are the stage tables as a JSON file with the host and the bandwidth recorded, the per-kernel profile of the opening cell, and one `d2l.bench_decode` result per stage. They are what a reader compares against when porting the section to another GPU: a measured bandwidth that differs changes every bound in proportion, and the fractions of bound should be the quantity that travels. The notebook's own checks — the correctness cells, the cache `nbytes`, the graph replay, the stale-position test — are recorded in the same artifact so that a failure is attached to the stage that produced it. The artifacts are committed only for the host rows; the quantized rows' quality slice is not duplicated in the artifact, and the reader regenerates it with the same seed and the same 64k tokens.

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
  law gives speedup $1/((1 - f) + f/r)$, 2.19 times at zero context and 1.44 at
  8,192 tokens for int4 blocks of Qwen3-0.6B.
- `quantize_head=True` must untie the tied embedding first, and int8 and int4
  cannot move tokens per second past 1.59 and 2.19 times without quantizing the
  head.
- The notebook checks eager, cached, padded-batch and graph correctness first,
  then measures eleven stages against their own byte-ledger bounds, and plots
  throughput against batch size as the hand-off to Chapter 13.
- The roofline of a step is $t \ge \max((W + b\ell k\_{\text{KV}})/\beta,\\; 2Nb/\pi)$: at batch one the intensity is about one operation per byte against a ridge near 165, so decode is memory-bound; the zero-context crossover is batch 164, and with the cache included at the measured contexts the memory term binds at every batch, the throughput approaching the cache asymptote; batching shares the weight read but not the cache read.
- For Qwen3-0.6B the cache is 112 KiB per token and overtakes the 1.19 GB of weights near 10,400 tokens (about 4,800 at int4 weights); the stage table runs from 190 tokens per second for the eager library loop to 650 for the manual graph (81 percent of the 800 bound), the graph the largest single jump (440 to 650), and the quantized rows reach 71 to 76 percent of their own bounds.
- Geometric buckets of ratio 2 waste $(1 - 1/2)/\ln 2 = 27.9$ percent of the cache bytes on a log-uniform length; a graph of $n$ kernels saves about $n(c - c_g)$ when the step is CPU-bound and nothing when it is GPU-bound; the int4 body alone gives 2.19 times at zero context and 1.44 times with an 8,192-token cache, capped by the untied head.
- The static cache's invariants — device-side `pos` and `kv_len`, mask $j \le \text{kv\_len} + t$, per-row positions for padded batches, rollback as a truncation of `kv_len` — are tested before timing; a graph captures static shapes and addresses with sampling outside, and a stale Python position is caught by a three-replay test; weight-only kernels (tinygemm, Marlin) dequantize in the multiply, and the head is quantized only after untie and a 98 percent top-1 screen.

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

1. **(check) The tied head of Qwen3-4B.** Qwen3-4B is untied: its head is about 0.78 GB of 8.05 GB. Compute the share, the int4-blocks-only speedup at zero context and with an 8,192-token cache from the Amdahl formula, and the bytes still read after the head is untied and quantized too.
1. **(derive) The batch at which the cache lets compute bind.** With the step-time model $t = \max((W + b L k\_{\text{KV}})/\beta,\\; 2Nb/\pi)$, derive the batch $b^\ast = W / (2N\beta/\pi - L k\_{\text{KV}})$ at which the arithmetic term overtakes the memory term; show that for Qwen3-0.6B on the 1 TB/s, 165 TFLOP/s card the denominator is negative at a 512-token context and positive only for contexts below about 63 tokens, and explain why batching alone does not reach the compute roof at these contexts.
1. **(measure) A graph with a stale position.** Build a decode step whose position is a Python integer captured in the graph, replay it three times, and show the cache column written each time is the same; then replace it with a device tensor and report the column positions written on the three replays and the tokens per second before and after.
