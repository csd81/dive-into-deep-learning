## Decode Attention Kernels <a id="sec_lm_decode_kernels" name="sec_lm_decode_kernels"></a>


The reader has the decoder of [A Fast Decoder on One GPU](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder) sitting at a stated fraction of its byte-ledger bound for a short prompt. The opening cell keeps that decoder and grows the context: it times one decode step of Qwen3-0.6B at batch one and contexts of 512, 8,192 and 32,768 tokens with the scaled-dot-product backend (`attn='sdpa'`), and beside each step time prints the cache bytes read from `d2l.decode_ledger`, the attention kernel's share of the step, and the bandwidth the kernel achieved on those bytes. The cache is 112 KiB per token ($2 \times 28 \times 8 \times 128 \times 2$ bytes over 28 layers, eight key–value heads and 128-wide heads), so 8,192 tokens hold 0.94 GB and 32,768 hold 3.76 GB against 1.19 GB of weights.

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

One rule from later in the chapter belongs here: the split count is set by a **fixed split size** (256 tokens in the kernel below), not by a batch-dependent heuristic, so the number of splits for a row depends on its `kv_len` only and its reduction tree is the same in any batch. That is the condition [Section 12.3](24_chapter_lm-12-inference-03-deterministic-and-batch-invariant-inference.md#sec_lm_deterministic_inference) needs for a batch-invariant attention kernel; a split count tuned to the batch would make the logits depend on the neighbours.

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

The claims that survive the noise are these: at batch one and 32,768 tokens split-KV reaches a stated fraction of the bandwidth bound (854 GB/s, 85 percent, over the run's min–max) where the single-block kernel reaches 27–28 percent, measured, with the direction Flash-Decoding's; the gain disappears once $b H\_{kv}$ approaches the SM count, measured against the derivation's $s$; and the paged read costs a measured few percent at block size 16. The notebook's reused pieces are `d2l.FastGenerator`, `d2l.decode_ledger` and `d2l.bench_decode` from [A Fast Decoder on One GPU](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder), the online-softmax accumulator restated from [Section 10.5](16_chapter_attention-02-positional-information.md#sec_attention-at-scale), and `d2l.Benchmark` for the timing rules of the performance chapter. The additions are `d2l.split_kv_attention` (the Triton kernel), `d2l.merge_splits` and `d2l.paged_decode_attention`.

<!-- Figure slot: fig_lm_split_kv: one query against a cache cut into chunks, each with its (m, l, o), and the merge. -->
<!-- Figure slot: fig_lm_decode_grid: the grid of thread blocks at batch 1 against 128 SMs, with and without splits. -->
<!-- Figure slot: fig_lm_decode_context: step time against context for the attention variants with the bandwidth bound. -->

### Summary <a id="summary-2" name="summary-2"></a>

- A decode step attends with one query per head, so a FlashAttention-style kernel launches $b \times H\_{kv}$ thread blocks; at batch one Qwen3-0.6B's eight KV heads occupy 8 of 128 SMs and reach about a quarter of the device's bandwidth.
- Split-KV partitions the length axis into $s$ chunks, each writing a partial $(m, l, o)$ triple, and merges them with the online-softmax rescaling identity of [Eq. 10.5.2](16_chapter_attention-02-positional-information.md#eq_online-softmax).
- A grid of $p = b H\_{kv} s$ blocks reads at $\min(p \beta\_1, \beta)$; the splits that fill the device are $s \ge \beta / (b H\_{kv} \beta\_1)$ — sixteen at batch one, eight KV heads and 128 SMs — and the merge's $s(d+2)$ floats per head are below 0.2 percent of the cache at $L = 8{,}192$.
- GQA packing puts the $g$ query heads of a KV group in the tile's row dimension, reading the cache once per group instead of once per query head: a factor of $g$ (2 for Qwen3-0.6B, 8 for wide-group models); the head order is tested.
- The Triton kernel is one object: program ids over (batch, KV head, split), a key-block loop with a running maximum, float32 accumulation of `l` and `o`, a `kv_len` mask, and $m = -\infty$, $l = 0$ for empty splits; the split count is fixed by the 256-token split size so it depends on `kv_len` only, which [Section 12.3](24_chapter_lm-12-inference-03-deterministic-and-batch-invariant-inference.md#sec_lm_deterministic_inference) needs.
- The paged variant reads a block table inside the loop (`physical = table[row, t // B]`), costs about 3 percent at block size 16, and is the kernel behind Chapter 13's `PagedKV`; `flash_attn_with_kvcache` and FlashInfer are the oracle and the measuring stick.
- Measured at batch one and 32,768 tokens: the attention layer falls from 13.7 ms (SDPA, 274 GB/s) to 4.4 ms at $s = 16$ (854 GB/s, 85 percent of the device), the step from 15.1 ms to 5.8 ms (33 to 85 percent of the ledger bound), the knee at $s = 16$, and the gain gone by batch 16.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(check) Thread blocks without splits.** How many thread blocks does a decode attention kernel launch at batch 4, eight KV heads and no splits, and what fraction of a 132-SM device do they occupy? What does the answer say about batch 4 on that device?
1. **(derive) Splits that fill the device.** Derive $s \ge \beta / (b H\_{kv} \beta\_1)$ for the splits that reach device bandwidth, and the batch above which a single split suffices, as a function of the SM count and $H\_{kv}$. Evaluate for $H\_{kv} = 8$ on a 128-SM device.
1. **(derive) Merging two partial triples.** Show that the merge of two partial $(m, l, o)$ triples by $m = \max(m\_1, m\_2)$, $w\_i = e^{m\_i - m}$, $l = \sum w\_i l\_i$, $o = \sum w\_i o\_i$, $\text{out} = o / l$ equals the softmax over the union of the two chunks, and say why the operation is associative.
1. **(measure) Splits from 1 to 256.** At 32,768 tokens, sweep the split count from 1 to 256 in powers of two against the layer's time and achieved bandwidth; locate the knee and compare it with the splits the derivation predicts for the host's SM count.
1. **(measure) Block sizes for the paged kernel.** Time `d2l.paged_decode_attention` at block sizes 1, 16 and 256 against the contiguous kernel at 32,768 tokens, and explain the ordering from the number of indirections per key block and the loads per indirection.
1. **(measure) Batch where split-KV stops mattering.** Sweep the batch from 1 to 32 at 8,192 tokens for $s = 1$ and $s = 16$, and find the batch at which the two times coincide; compare with $b H\_{kv} \ge$ the SM count.
1. **(open) Int8 keys and values in the kernel.** Change the kernel to load int8 keys and values with per-token scales and dequantize in registers, match its outputs against the BF16 kernel on the same tokens (allowing the quantization error), and time the gain in cache bandwidth at 32,768 tokens; this is the kernel hook that [Section 12.6](24_chapter_lm-12-inference-06-kv-cache-quantization.md#sec_lm_kv_quantization) builds on.
