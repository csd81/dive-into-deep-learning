# Efficient Inference — Part 3 of 3

Part 3 of 3 of [Efficient Inference](13_inference.md).

## KV-Cache Quantization <a id="sec_lm_kv_quantization" name="sec_lm_kv_quantization"></a>

The reader has the int4 decoder of
[A Fast Decoder on One GPU](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder),
whose Qwen3-0.6B weights are 0.55 GB, and a ledger that counts the cache beside
the weights. For Qwen3-4B at 32,768 tokens the cache is 4.83 GB on 8.05 GB of
weights; for int4 Qwen3-0.6B it overtakes the weights near 4,800 tokens, and at
8,192 tokens an ideal five-times-smaller cache cuts the bandwidth-bound step's
bytes from 1.49 GB to 0.74 GB, a predicted 2.0 times speedup. The question is how
many bits each stored number needs; it closes with whether entries can be dropped.

### Two Levers after Training <a id="kvq-levers" name="kvq-levers"></a>

After training a cache can shrink in two ways: fewer **bits per element** (this
section) or fewer **entries** ([KV-Cache Eviction and Selective Reading](#sec_lm_kv_eviction)).
Both reduce stored bytes; only a **fused kernel** that dequantizes inside the
attention read turns the smaller stored form into fewer bytes read per step. A
simulated cache that stores codes and calls `dequantize` before attention runs
the same BF16 arithmetic on a smaller tensor, and its dequantizing `view` is
slower than BF16; the notebook labels every quantized-cache speed a **ledger
prediction** unless the kernel exercise of
[Decode Attention Kernels](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_decode_kernels)
is run. The ledger takes the cache's bit width, `d2l.decode_ledger(..., kv_bits=)`,
and `nbytes` honestly reports codes, scales, zeros, the residual window and
padding.

### Where the Keys' Error Comes From <a id="kvq-error" name="kvq-error"></a>

Across a group of $G$ consecutive tokens a few key channels are large in
**every** token — persistent channel outliers — so a per-token scale set from the
largest channel wastes most of the grid, while a **per-channel** scale over the
group divides the outlier out. Values are the other shape: their large entries
move from token to token and are not concentrated in channels, so a per-token
scale is right and a per-channel scale keeps paying for each channel's one large
token. The cache-reduction table of
[The KV Cache and Cache Reduction](03_transformers-01-the-transformer-block.md#sec_kv-cache)
lists this asymmetric assignment — keys per channel, values per token — citing
KIVI; this section measures it. The quantizers are the uniform group-wise grids
of [Quantized Fine-Tuning](08_finetuning.md#sec_lm_qlora): a scale (and zero
point for the asymmetric grid) per group, error $\Delta^2/12$ restated not
re-derived, with `d2l.quantize_groupwise` / `d2l.dequantize_groupwise` and
`d2l.pack_bits` / `d2l.unpack_bits`.

Over 200 sampled layer-head slices of Qwen3-0.6B, the relative error of attention
output $o = \mathrm{softmax}(qK^\top/\sqrt{d\_h}) V$ with keys quantized per token
vs per channel (chunks of 32) and values per token vs per channel, at 2 and 4
bits:

| bits | key scale | value per token | value per channel |
|---|---|---|---|
| 4 | per token | 0.018 | 0.021 |
| 4 | per channel, group 32 | 0.0046 | 0.016 |
| 2 | per token | 0.075 | 0.086 |
| 2 | per channel, group 32 | 0.019 | 0.068 |

The best cell in each pair is per-channel keys with per-token values, the worst
is the both-wrong corner. At four bits the asymmetric scheme divides output
error by about four over the naive per-token grid (0.0046 against 0.018), and by
about four at two bits as well. A scale can only remove an outlier along the axis
it indexes: keys' outliers live along channels, values' along tokens
([Activation Outliers and Equivalent Rescaling](12_compression-01-quantization-for-inference.md#sec_lm_outliers)).

### The KIVI Cache and Its Bytes <a id="kvq-kivi" name="kvq-kivi"></a>

`d2l.QuantKVCache` implements the KIVI layout as a `KVCache` backend from
`KVPolicy.make_cache`:

- **Keys** are grouped along tokens in chunks of $G$ (32) and quantized per
  channel within a chunk; each chunk carries one fp16 scale and one fp16 zero per
  channel.
- **Values** are grouped along channels within each token and quantized per
  token: one fp16 scale and zero per token.
- **A residual window** of the most recent $R$ tokens (128) stays in BF16, so the
  tokens that matter most to the next prediction pay no quantization error; when
  the window fills, a **flush** rule quantizes the oldest chunk and advances.
- Codes are packed with `d2l.pack_bits`; `nbytes` adds scales, zeros, window and
  padding.

At 2 bits with $G = 32$ and an fp16 scale and zero per chunk, a key element
costs $2 + 32/32 = 3$ bits — metadata is one full bit per element; a value element
costs $2 + 32/128 = 2.25$ bits; averaged, the cache is 2.6 bits per element. The
128-token BF16 window adds $(16 - 2.6) \times 128 / L$ bits per element: 0.21 at
$L = 8{,}192$ and 0.05 at 32,768, so a "2-bit" KIVI cache at 8,192 tokens is a
**2.8-bit** cache, about three bits effective, five to six times smaller than
BF16. At four bits the arithmetic gives 4.6 bits with the window negligible at
long context. The figure `fig_lm_kvq_layout` draws one KIVI block.

### Quantizing before the Rotary Rotation <a id="kvq-prerope" name="kvq-prerope"></a>

The keys' channel outliers are a property of the **unrotated** key. The rotary
embedding of [Positional Information](02_attention-02-positional-information.md#sec_positional-information)
rotates each channel pair $i$ by $\varphi = \omega\_i \cdot \mathrm{pos}$ with
$\omega\_i = \theta\_{\text{base}}^{-2i/d\_h}$ ($i = 0, \dots, d\_h/2 - 1$). Take
a pair $(x, y)$ with $\lvert x \rvert \gg \lvert y \rvert$; after rotation,

$$x' = x \cos\varphi - y \sin\varphi, \qquad y' = x \sin\varphi + y \cos\varphi.$$

The small channel $y'$ now mixes in the large $x$ times $\sin\varphi$. Over $G$
tokens, $\varphi$ sweeps a span $G \omega\_i$, and the per-channel range of $y'$
grows from about $\lvert y \rvert$ to about
$\lvert x \rvert \cdot \min(1, \max\lvert \sin\varphi \rvert)$: once the span
clears half a period, $\lvert x \rvert$ lands in the small channel. Pairs with
$G \omega\_i \ge \pi$ lose per-channel structure within a group. Solving
$G \omega\_i = \pi$ gives

$$i^\ast = \frac{d\_h}{2}\frac{\ln(G / \pi)}{\ln \theta\_{\text{base}}} \approx \frac{128}{2} \cdot \frac{\ln(32/\pi)}{\ln 10^6} \approx 10.8,$$

so for $G = 32$, base $10^6$, the eleven fastest pairs ($i = 0, \dots, 10$) cross
the knee while the 53 slower pairs keep channel structure; the boundary is pair
11 of 64. The smallest case: $(10, 0.1)$ rotated by $45^\circ$ becomes
$(7.0, 7.1)$, and a 2-bit per-channel grid on the second channel goes from a
range of 0.1 (step about 0.07) to a range of 7.1 (step 4.7) — that pair can no
longer be quantized in the rotated basis.

The remedy is to quantize keys **before** the rotation. A cache with
`stores_pre_rope = True` stores unrotated keys on append; the generator rotates
the dequantized key block after `view`, in the attention kernel or just before
it. The price is a rotation pass at read time: per key block, the
position-dependent pair rotation over $d\_h$ channels, extra operations and
temporary traffic the notebook measures, and the position of every token in the
block. KVQuant introduces the same pre-rotation keys with non-uniform grids and
is the one-difference relative here, keeping a few outlier channels dense is
another.

### FP8 and the Production Point <a id="kvq-fp8" name="kvq-fp8"></a>

The cache format production engines ship is **FP8**: E4M3 or E5M2 keys and
values with a per-tensor or per-channel scale, calibrated or fixed, and a list of
layers the engine skips. FP8 multiplies natively on Ada and Hopper; on A100 it is
storage only, arithmetic emulated
([Section 21.3](05_pretraining.md#sec_lm_low_precision)). At eight bits the cache
is half of BF16 and error on the notebook's slices is below task resolution; FP8
rows run on the Ada slot and are skipped on A100 with the reason printed. The
one-difference relatives are calibrated per-layer scales, skipped layers (vLLM's
quantized-cache documentation), and KVQuant's dense outlier channels. Production
oracles `kvpress` and the Transformers quantized-cache backends are optional and
imported behind try/except.

### What the Notebook Measures <a id="kvq-notebook" name="kvq-notebook"></a>

The notebook asks at which bit width and scheme the cache loses nothing measurable on retrieval and QA, and how many bytes are saved. Model Qwen3-4B at 4,096 tokens live (8,192 and 2,048 from the committed grid); Qwen3-0.6B is the T0 dry run. Batch 4 at 8,192 tokens fits the 15 GiB slot (7.5 GiB weights plus 4.5 GiB cache, plus a 1.2 GB prefill snapshot). Tasks: `d2l.ruler_task` with the book corpus as haystack — single and multi-key needle, variable tracking, common-words extraction — plus regenerated SQuAD/HotpotQA and `d2l.book_qa`; 30 instances per task live, 100 committed. `d2l.kv_sweep` prefills each instance once, snapshots and branches every configuration; projected counts print first, falling back to 20 instances past the 15-minute budget.

The sweep covers BF16; 8-bit per token; 4 and 2 bits as naive per-token, KIVI, and KIVI with pre-rotation keys; FP8 where native. Relative accuracy with a cluster-bootstrap interval:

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

The channel-range cell confirms the derivation before task results are read: per-channel key ranges jump for fast low-index pairs and stay near one for slow high-index pairs, boundary pair 11 of 64 for a 32-token group and base $10^6$. **4-bit KIVI loses nothing the interval resolves on every task**; **at 2 bits KIVI is far above naive per-token** (0.978 against 0.62 on retrieval) and **pre-rotation keys help further** (0.986 against 0.978). Tasks with uncompressed accuracy below 0.3 are excluded by a pre-registered rule and listed (two of eight, baselines 0.24 and 0.18). `nbytes` agrees with the effective-bit column to the percent. Decode speed is a ledger prediction and labelled so; generation drift and task accuracy are both reported. The sweep table is a Parquet artifact with instance ids and seeds. Reused: `d2l.FastGenerator`, `KVCache` with `stores_pre_rope`, `KVPolicy`, `d2l.decode_ledger(..., kv_bits=)`, `d2l.book_corpus`, `d2l.book_qa`, `d2l.EvalSuite`, `d2l.paired_bootstrap`; additions: `quantize_groupwise`, `dequantize_groupwise`, `pack_bits`, `unpack_bits`, `QuantKVCache`, `ruler_task`, `ruler_score`, `kv_sweep` (shared with [KV-Cache Eviction and Selective Reading](#sec_lm_kv_eviction)).

### The Two Quantizers and Their Groups <a id="kvq-quantizers" name="kvq-quantizers"></a>

The cache quantizer is the group-wise uniform quantizer of [Quantized Fine-Tuning](08_finetuning.md#sec_lm_qlora) with two group shapes. A signed $b$-bit symmetric grid has $q\_{\max} = 2^{b-1} - 1$, scale $s = a\_{\max}/q\_{\max}$, code $\mathrm{round}(x/s)$ clipped to $[-q\_{\max}, q\_{\max}]$; an asymmetric grid adds a zero point $z$, code $\mathrm{round}((x - z)/s)$ with $s = (\max - \min)/(2^b - 1)$, carrying fp16 scale and zero per group. A **keys** group is $G$ consecutive tokens for **one channel** ($d\_h$ scales per chunk); a **values** group is one token over its $d\_h$ channels (one scale per token). The shapes are transposes, and the outlier axis decides: keys' outlier is a channel large in every token of the chunk, values' is a token large across its channels.

`d2l.pack_bits` packs $b$-bit codes along an axis (two 2-bit or four 4-bit per byte), `d2l.unpack_bits` reverses it, and `quantize_groupwise`/`dequantize_groupwise` take the group axis. Key metadata is $2 \times 16/G$ bits per key element — 1.0 at $G = 32$, 0.5 at 64, 0.25 at 128; value metadata is $2 \times 16/d\_h = 0.25$ bits at $d\_h = 128$. Averaged at 2 bits and $G = 32$: $(2 + 1 + 2 + 0.25)/2 = 2.625$ bits, before the residual window.

### The KIVI Layout in Detail <a id="kvq-kivi-detail" name="kvq-kivi-detail"></a>

`d2l.QuantKVCache` keeps per slot packed key codes with chunk scales and zeros, packed value codes with per-token scales and zeros, the BF16 residual window of $R$ tokens, `kv_len`, and the chunk count. Appending writes into the window; when it fills, the **flush** rule quantizes the oldest $G = 32$-token chunk and advances the window. The newest tokens stay BF16 because attention weights are largest there; a tail chunk not yet full is not quantized, so the cache alternates between a BF16 window and quantized chunks. `view` returns the dequantized concatenation (simulated, slower than BF16; accuracy only).

`nbytes` prints the byte accounting. Codes are $b$ bits per element; key metadata $32/G$ bits per key element; value metadata $32/d\_h$ per value element; the window adds 16 bits for $R$ tokens. The effective width is

$$\text{eff bits} = q + (16 - q)\\,R/L, \qquad q = b + \frac{1}{2}\left(\frac{32}{G} + \frac{32}{d\_h}\right)$$

over keys and values: at $b = 2$, $G = 32$, $d\_h = 128$, $q = 2.625$, so at $R = 128$, $L = 8{,}192$ the width is $2.83$ bits (about three bits, ratio $5.65$ against BF16); at $L = 32{,}768$ it is 2.68 bits, at 4,096 it is 3.04. Chunks round up to a multiple of $G$, so a length not divisible by $G$ pays up to 31 padded codes (reported in `nbytes`, asserted zeroed and never read); scales are fp16. Cache effective bits exclude weights.

A flush at a round boundary is a branch in the append path that a CUDA graph cannot capture unless flushes occur at fixed positions; the notebook runs `QuantKVCache` eager, so accuracy is measured under the simulated view and decode speed is a ledger prediction at the effective bits.

### Why the Asymmetric Assignment Is the Right One <a id="kvq-asymmetry" name="kvq-asymmetry"></a>

The 2 by 2 grid follows from what the output is sensitive to. With $o = \sum\_t a\_t v\_t$ and $a\_t = \mathrm{softmax}(q^\top k\_t / \sqrt{d\_h})$, a key perturbation changes logits by $q^\top \delta k\_t / \sqrt{d\_h}$, and through the softmax Jacobian the output error is proportional to the difference between that key's value and the current weighted average; a key with a large value-difference and a large weight is sensitive. The key outlier sits in the same channel for all $G$ tokens. A per-token scale represents all other channels at the outlier's step; a per-channel scale divides the outlier out, leaving every other channel's scale at its own maximum over the chunk, one to two orders smaller. The measured 4-bit column cuts output error from 0.018 to 0.0046, and the 2-bit column from 0.075 to 0.019, a factor four both times.

Values are the transpose: a token's value can be large across many channels, so a per-channel scale gives each channel a range set by the largest token, while a per-token scale gives each token its own range. Per-channel values give 0.016 against 0.0046 for per-token values at 4 bits (with per-channel keys); the worst cell, per-token keys with per-channel values, 0.086 at 2 bits, is both mistakes. The assignment is KIVI's: keys per channel over chunks ($G = 32$ or 64), values per token. The fp16 zero point lets a one-sided range be $[\min, \max]$ rather than $[-\max, \max]$, halving the step, at the price of a second fp16 per group.

### The Rotation and the Range Formula <a id="kvq-rotation-detail" name="kvq-rotation-detail"></a>

The rotary embedding rotates each channel pair by $\varphi = \omega\_i \cdot \mathrm{pos}$ with $\omega\_i = \theta\_{\text{base}}^{-2i/d\_h}$, $i = 0, \dots, d\_h/2 - 1$; frequencies fall geometrically from $\omega\_0 = 1$ to $\omega\_{63} \approx 1.15 \times 10^{-6}$ (wavelength 5.4 million tokens, the *static* pair). For the small channel of a pair with $\lvert x \rvert \gg \lvert y \rvert$, $y' = x \sin\varphi + y \cos\varphi$; over $G$ tokens the angle sweeps $G\omega\_i$, and for $G\omega\_i \ge \pi$ the range reaches $2\lvert x \rvert$. Solving $G\omega\_i = \pi$:

$$i^\ast = \frac{d\_h}{2}\frac{\ln(G/\pi)}{\ln\theta\_{\text{base}}} = 64 \cdot \frac{\ln(32/\pi)}{\ln 10^6} = 10.75.$$

At $G = 32$, base $10^6$: $G\omega\_{10} = 3.70$, $G\omega\_{11} = 2.98 < \pi$, so the eleven fastest pairs ($i \le 10$) lose channel structure and the 53 slower pairs keep it; boundary pair 11 of 64. The heat map's post-over-pre range ratio jumps there. The smallest case $(10, 0.1)$ at $45^\circ$ becomes $(7.00, 7.14)$; the small channel's range jumps 0.1 → 7.14 and its 2-bit step 0.067 → 4.76.

The fix is `stores_pre_rope = True`: store unrotated keys at append, and rotate the dequantized key block at read time using each token's original position. The price is a rotation pass per read (a 256-token split rotates $256 \times d\_h$ pairs, extra multiply-adds and a temporary block), measured per step beside the accuracy gain; positions must accompany block ids in the paged cache. **KVQuant** adds pre-rotation keys, non-uniform grids and a few dense outlier channels; the pre-rotation 2-bit row recovers 0.986 against 0.978 without.

### Worked Cases: Bytes, the Knee and a Grid <a id="kvq-worked" name="kvq-worked"></a>

**Bytes at two sizes.** Qwen3-0.6B's cache is 114,688 bytes per token (28 layers, eight KV heads, 128 channels, two bytes): at batch 4 and 8,192 tokens BF16 is 3.758 GB. A 2-bit KIVI cache ($G = 32$, $d\_h = 128$, $R = 128$) has $q = 2.625$ and effective width 2.83, so its bytes are $3.758 \times 2.83/16 = 0.665$ GB, a factor 5.65. For Qwen3-4B at 32,768 tokens BF16 is 4.83 GB; the same cache is 2.68 bits effective (0.81 GB); at 4 bits, $q = 4.625$ and the cache is 1.41 GB (the table's 1.42). The arithmetic turning "2-bit" into three bits: one bit per key element from the fp16 scale and zero per channel per 32-token chunk, a quarter bit per value element, and a 16-bit window costing 0.2 bits at 8,192 tokens and 0.05 at 32,768.

**A 2-bit grid on a rotated pair.** Take $(10, 0.1)$. Over an unrotated chunk the small channel's range is 0.1 and a 2-bit grid (step 0.067) represents values to about 0.03. After $45^\circ$ rotation the pair is $(7.00, 7.14)$: range 7.14, step 4.76 — values below about 2.4 round to zero, and $y = 0.1$ has error of order 2. The rotation multiplied the step by 71, and a per-channel scale cannot divide it out because the rotated pair mixes the large channel in at every position. Quantizing before rotation keeps range 0.1 and step 0.067; read-time rotation then mixes already-quantized values at fine error.

**The knee.** With $d\_h = 128$, $\omega\_i = 10^{-0.09375 i}$: $i = 0$, $G\omega\_0 = 32$; $i = 10$, $G\omega\_{10} = 3.70$; $i = 11$, $G\omega\_{11} = 2.98$; $i = 20$, $G\omega\_{20} = 0.43$; $i = 63$, wavelength 5.4 million tokens. The first eleven pairs sweep at least half a turn in a 32-token chunk; the other fifty-three keep structure. At $G = 64$, $i^\ast = 13.96$ (pair 14); base $10^4$ gives $i^\ast = 16.1$ (pair 16). The measured post-over-pre range ratio transitions at the predicted pair.

**Effective width re-derived.** Naive per-token keys and values carry 0.25 bit metadata, so $b + 0.25$ (4.25, 2.25); KIVI averages $b + 0.625$ (4.625, 2.625); the window adds $(16 - q)R/L$, 0.044 and 0.052 at 32,768 (rounded to 4.7 and 2.7). FP8 per-tensor is 8 bits; "8-bit per token" is 8.25; bytes are effective width times 4.83 GB / 16.

### The Evaluation Protocol and Artifacts <a id="kvq-protocol" name="kvq-protocol"></a>

Qwen3-4B at 4,096 tokens live, 8,192 and 2,048 committed; Qwen3-0.6B the dry run. Tasks are `d2l.ruler_task` over the book corpus plus regenerated SQuAD/HotpotQA and `d2l.book_qa`; 30 instances live, 100 committed. `d2l.kv_sweep` prefills once, snapshots and branches, falling back to 20 instances past the 15-minute budget. The channel-range cell runs first. Bytes come from `nbytes`; decode speed is a ledger prediction unless a kernel runs. Correctness cells: quantize/dequantize round-trip, pack/unpack bit for bit, `QuantKVCache` against a full-attention reference, `nbytes` against the formula, FP8 skipped on A100. Artifacts: sweep table (Parquet), instance ids and seeds, channel ranges. Every claim is a paired relative-accuracy difference with a cluster-bootstrap interval; excluded tasks (baselines 0.24 and 0.18) are listed, and both generation drift and task accuracy are reported.

### Related Methods and Contrasts <a id="kvq-relations" name="kvq-relations"></a>

**KIVI**'s per-channel keys, per-token values, residual window and flush rule is this layout; **KVQuant** is the one-difference relative with pre-rotation keys, non-uniform grids and dense outlier channels. **FP8 caches** in production engines sit at eight bits with calibrated scales and skipped layers. **Eviction** of [KV-Cache Eviction and Selective Reading](#sec_lm_kv_eviction) drops entries: a 4-bit KIVI cache keeps every entry and loses nothing measurable, while eviction at a comparable byte budget loses the second question. **Weight quantization** shares the group-wise quantizer but not the object: the cache is written during the forward pass and read by every later token. **Rotation** of [Section 28.4](12_compression-02-rotations-and-incoherence.md#sec_lm_rotations) rotates weights and residual streams; the rotary embedding here rotates only appended keys. **Decode attention kernels** are the cache's reader; **latent attention** changes its shape.

### Limits of the Evidence <a id="kvq-limits" name="kvq-limits"></a>

One model family, one task set, one cache implementation: Qwen3-0.6B and Qwen3-4B; eight RULER-like settings with book-corpus haystacks and regenerated SQuAD/HotpotQA, 30 instances live and 100 committed. Another family's outliers or attention patterns would change per-channel keys' acceptance, and another task set could weight retrieval against generation differently. The live length is 4,096 tokens; 32,768 and longer are not claimed, though the byte arithmetic holds. Accuracy is measured through a simulated dequantizing `view`, so speed is a ledger prediction and the split-KV interaction is an exercise. The channel-range analysis is measured at two layers of one model. Excluded tasks (baseline below 0.3) are listed by a pre-registered rule.

### Open Questions <a id="kvq-open" name="kvq-open"></a>

**Below two bits:** a 1- or 1.5-bit cache with pre-rotation keys, larger chunks and a longer window. **A fused int8/4-bit kernel** would replace the predicted decode-speed column. **Group sizes and the key chunk:** $G = 32$ is fixed; sweep 32, 64, 128 against metadata and chunk homogeneity. **Sinks and the residual window:** keeping attention sinks in BF16 inside a 2-bit cache. **Calibrated FP8 and skipped layers** within this task set.

### A Checklist for Quantizing a KV Cache <a id="kvq-checklist" name="kvq-checklist"></a>

1. **Compute the two widths first**: cache bytes per token ($2 H\_{kv} d\_h e$; 112 KiB for Qwen3-0.6B, 144 KiB for Qwen3-4B), the crossover context, and effective width including scales, zeros, window and padding.
2. **Quantize keys per channel over chunks** ($G = 32$) and **values per token**, fp16 scale and zero per group; check the error grid and metadata $q = b + \frac{1}{2}(32/G + 32/d\_h)$ plus $(16 - q)R/L$, reading `nbytes`.
3. **Implement the window and flush rule** (newest $R = 128$ tokens BF16, oldest chunk flushed when full, padded tails zeroed) and decide pre- or post-rotation: pairs with $G\omega\_i \ge \pi$ lose structure; `stores_pre_rope = True` rotates dequantized keys at read time.
4. **Sweep at equal KV bytes** from one prefill snapshot with cluster-bootstrap intervals and pre-registered exclusions, run correctness cells first, and record the table, ids, and predicted-speed labels.

### What the Section Establishes <a id="kvq-closing" name="kvq-closing"></a>

The cache shrinks by fewer bits per element or fewer entries (29.7), and only a fused kernel turns smaller stored bytes into fewer bytes read per step. Keys carry persistent channel outliers and values token-varying ones, so keys are quantized per channel over 32-token chunks and values per token; output error falls from 0.018 to 0.0046 at 4 bits and 0.075 to 0.019 at 2 bits. The 2-bit KIVI cache costs 2.625 bits per element averaged, 2.83 with its window at 8,192 tokens — about three bits, five to six times smaller than BF16. With `stores_pre_rope = True` the quantizer sees unrotated keys and the read rotates the dequantized block, because the rotary embedding mixes pairs by $\omega\_i \cdot \mathrm{pos}$ and pairs with $G\omega\_i \ge \pi$ (the eleven fastest; pair 11 of 64) lose structure within a chunk. On Qwen3-4B, 4-bit KIVI loses nothing the interval resolves, 2-bit KIVI stays far above naive per-token (0.978 against 0.62), and pre-rotation keys help further (0.986); tasks with baseline below 0.3 are excluded and listed.

### Notation for This Section <a id="kvq-notation" name="kvq-notation"></a>

| symbol | meaning |
|---|---|
| $L$, $d\_h$, $e$ | context length, head width (128), bytes per entry (2 for BF16) |
| $b$ | code width in bits (2 or 4); $q\_{\max} = 2^{b-1} - 1$ |
| $G$, $R$ | key chunk (32 tokens) and residual window (128 tokens) |
| $s$, $z$ | group scale and zero point (fp16) |
| $(x, y)$, $\omega\_i$, $\theta\_{\text{base}}$ | rotary channel pair, frequency of pair $i$ ($\theta\_{\text{base}}^{-2i/d\_h}$), and base ($10^6$) |
| $i^\ast$ | knee pair index, $(d\_h/2)\ln(G/\pi)/\ln\theta\_{\text{base}} \approx 10.75$ |
| $q$, eff bits | averaged quantized width $b + \frac12(32/G + 32/d\_h)$; effective width incl. window |

### Reading the Section's Claims <a id="kvq-reading" name="kvq-reading"></a>

**Identities** — metadata costs (1.0 bit per key element at $G = 32$, 0.25 per value, $b + 0.625$ averaged, window term giving 2.83 bits at 8,192 tokens), range growth once $G\omega\_i \ge \pi$, knee 10.75, and the $(10, 0.1)$ example — are derivations checked in worked cases. **Implementation checks** (round-trip, pack/unpack, `QuantKVCache` against a full-attention reference, `nbytes` against the formula, channel-range ratio) are exact or statistical. **Model claims** (heat map, 2 by 2 error grid, sweep relative accuracies with cluster-bootstrap intervals, excluded tasks, byte table) are measured on Qwen3-4B through the simulated view, with decode speed a ledger prediction. **Directions from the literature** (KIVI, KVQuant, FP8) agree with measurement.

### Summary <a id="summary-6" name="summary-6"></a>

- After training the cache shrinks by bits per element or entries (29.7); only a fused kernel turns smaller stored bytes into fewer bytes read per step.
- Keys have persistent channel outliers, values token-varying ones: keys per channel over 32-token chunks, values per token; output error 0.018 → 0.0046 at 4 bits and 0.075 → 0.019 at 2 bits.
- At 2 bits and $G = 32$, KIVI is 2.625 bits per element averaged and 2.83 with its 128-token window at 8,192 tokens (about three bits, 5.65 times smaller than BF16); effective width $q + (16 - q)R/L$ is 2.68 bits at 32,768.
- Rotation mixes pairs by $\omega\_i \cdot \mathrm{pos}$; the small channel ranges to about $\lvert x \rvert$ once $G\omega\_i \ge \pi$, at pair 11 of 64 ($G = 32$, base $10^6$); `stores_pre_rope = True` quantizes before rotation; $G = 64$ moves the knee to pair 14, base $10^4$ to pair 16.
- On Qwen3-4B: 4-bit KIVI (4.7 bits, 1.42 GB at 32,768 tokens) loses nothing the interval resolves; 2-bit KIVI (0.81 GB) beats naive per-token 0.978 against 0.62 and pre-rotation helps further (0.986); two tasks with baselines below 0.3 are excluded and listed.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(check) The size of a quantized cache.** Compute KV bytes of Qwen3-0.6B at batch 4 and 8,192 tokens in BF16 and 2-bit KIVI (groups 32, window 128); show about three bits effective and a fivefold reduction.
1. **(check) Scores under GQA.** Why must cache error aggregate the $g$ query heads' outputs for a shared KV head, and how is the same aggregation needed in [KV-Cache Eviction and Selective Reading](#sec_lm_kv_eviction)?
1. **(derive) The rotation knee.** Derive the small channel's range over $G$ tokens and the index where $G\omega\_i = \pi$; evaluate for $G = 32$, $d\_h = 128$, base $10^6$; check $(10, 0.1)$ at $45^\circ$.
1. **(derive) Arithmetic intensity of a 3-bit decode attention.** Derive intensity at 16 bits and at 3 effective bits with two dequantization operations per element; say when CUDA cores become the bottleneck.
1. **(measure) Attention sinks in a 2-bit cache.** Keep sink tokens in BF16 inside a 2-bit KIVI cache and report accuracy change on single-needle and multi-question tasks.
1. **(measure) Group size at 2 bits.** Sweep $G \in \lbrace 32, 64, 128 \rbrace$ at 2 bits and plot accuracy against `nbytes`.
1. **(open) A fused 4-bit decode kernel.** Extend the int8 exercise of [Decode Attention Kernels](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_decode_kernels) to 4-bit keys/values with per-group scales; match BF16 within quantization error and report tokens per second against the ledger.
1. **(check) Group size against the window.** Compute effective width at $L = 4{,}096$ for $G = 32$ and 64; show doubling the group saves 0.25 bit of metadata while the window term changes by about 0.01 bit.
1. **(derive) The knee for another chunk and base.** Find pairs mixed out at $G = 64$ (about 14) and base $10^4$ (about 16); explain why faster rotation and longer chunks spread a large channel further.

## KV-Cache Eviction and Selective Reading <a id="sec_lm_kv_eviction" name="sec_lm_kv_eviction"></a>

The reader has the four-bit cache of [KV-Cache Quantization](#sec_lm_kv_quantization),
which cuts bytes by four and loses nothing measurable, and no further without
task losses. The opening cell drops entries instead. For one layer of Qwen3-4B
over a 4,096-token prompt it prints two numbers: the last 32 queries put 91.6
percent of their attention mass on the 256 most-attended entries (a sixteenth of
the context), and the top-256 set those queries select overlaps the set the
**next** 32 queries will need by 88 percent. The question is whether the rest of
the cache can be dropped; it closes with a second, different question over the
same context.

### The Bound for Dropping Entries <a id="kve-bound" name="kve-bound"></a>

Fix a query and one KV head. Split stored entries into kept set $K$ and dropped set $E$, let $m = \sum\_{t \in E} a\_t$, and let $\hat o = \sum\_{t \in K} a\_t v\_t / (1 - m)$. Since $o = (1 - m)\hat o + \sum\_{t \in E} a\_t v\_t$,

$$o - \hat o = \sum\_{t \in E} a\_t (v\_t - \hat o), \qquad \lVert o - \hat o \rVert \le \sum\_{t \in E} a\_t \lVert v\_t - \hat o \rVert \le m \max\_{t \in E} \lVert v\_t - \hat o \rVert \le 2 m \max\_{t} \lVert v\_t \rVert,$$

the last step because $\hat o$ is a convex combination of kept values, so $\lVert \hat o \rVert \le \max\_t \lVert v\_t \rVert$. Dropping costs at most twice the dropped mass times the largest value norm.

The bound is tight. Three entries with masses $(0.6, 0.3, 0.1)$, third dropped ($m = 0.1$), $v\_1 = v\_2 = (1, 0)$, $v\_3 = (-1, 0)$: $\hat o = (1, 0)$, $o = (0.8, 0)$, error $0.2 = 2 m \max\_t \lVert v\_t \rVert$. A dropped value pointing away reaches the bound; attention sinks, whose values have small norm, are the friendly case. For fixed kept count the bound is minimized by keeping the largest-mass entries, and a policy guesses which entries future queries will attend to. Three standard guesses: **persistence** (H2O) — accumulated past attention predicts future attention, heavy hitters stay heavy; **observation window** (SnapKV) — the last few queries preview what the answer needs; and the training-free **sinks plus recent window** baseline of [Axis 3: Sliding Windows and Attention Sinks](03_transformers-01-the-transformer-block.md#subsec_kv-cache-sinks), which guesses nothing beyond position.

### Policies, GQA and Honest Positions <a id="kve-policies" name="kve-policies"></a>

Each policy is a `KVPolicy` object (`needs_probs`, `prefill_probs`, `observe`,
`compact`): `d2l.SinkWindowPolicy` keeps the first $s$ sink tokens (4) and most
recent $w$ tokens (128); `d2l.H2OPolicy` accumulates the attention each entry
receives, keeps heavy hitters plus a recent window, and drops the lowest scorers
past budget; `d2l.SnapKVPolicy` scores entries during prefill by the last
$w = 32$ queries, pools scores over neighbouring keys with width $p$ (7), and
keeps the top budget plus sinks, selecting once at the end of the prompt;
`d2l.RandomEvictPolicy` drops at random and is the control.

Two implementation rules break policies. **Aggregation under GQA.** A KV head is
shared by $g$ query heads (four in Qwen3-4B, two in Qwen3-0.6B) and keeps one set
of entries; scores must be aggregated over the group's query heads (sum or max
per entry) before selection. Per-head eviction keeps a union no single head
chose and loses to aggregation on the tasks. **Positions are never renumbered.**
An evicted entry leaves a hole; kept keys carry the rotary rotation of their
**original** positions, and the next token's position is `pos` (tokens generated
so far), not `kv_len` (entries the compacted cache holds). Compact by copying
kept columns with original position ids; renumbering silently rotates keys by
wrong angles and changes logits. The figure `fig_lm_kve_policies` draws the
cache row.

Reading probabilities has a price. FlashAttention's online softmax never
materializes attention weights ([Section 10.5](02_attention-02-positional-information.md#sec_attention-at-scale)),
so a scoring policy sets `needs_probs` and prefill runs explicit attention, much
slower than fused: 2.1 s against 0.24 s for a 4,096-token Qwen3-4B prefill. The
cost is paid once per instance: `d2l.kv_sweep` prefills once, snapshots the
cache and branches every policy from the snapshot.

### Reading Less without Storing Less <a id="kve-quest" name="kve-quest"></a>

Eviction is irreversible: an entry dropped after the first question is gone, and
the second question cannot recover its evidence. **Selective reading** separates
reading from storage: the cache stays whole and each query reads only pages whose
keys could score highly. Quest's page selection is the worked form, on the paged
layout of [Decode Attention Kernels](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_decode_kernels):
pages of $B = 16$ tokens; for each page and key channel the cache stores the
page's channel-wise minimum and maximum ($k^{\min}\_{p,j}, k^{\max}\_{p,j}$ in
BF16), computed at prefill and updated as a page is appended. For a query $q$ the
score any key in page $p$ can reach is bounded by

$$U\_p = \frac{1}{\sqrt{d\_h}} \sum\_{j=1}^{d\_h} \max\bigl(q\_j k^{\max}\_{p,j},\ q\_j k^{\min}\_{p,j}\bigr),$$

the per-channel largest product. The query scores all $L/B$ pages by $U\_p$,
picks the top $k$ pages (four), and `d2l.paged_decode_attention` reads only
those. `d2l.QuestPolicy` implements the selection as a `KVPolicy`; it stores
everything and reports bytes read, not stored. Bounds are read for every page:
per query and head, 4 bytes per channel per page against the cache's 4 bytes per
channel per token, fraction $1/B = 6.25$ percent of a full read; gathered pages
add $k B$ tokens' keys and values; scoring costs about $2 d\_h$ operations per
page. At $B = 16$, $k = 4$, $L = 4{,}096$: 131 KB of bounds plus 33 KB of gathered
keys and values = 164 KB against 2.10 MB, 7.8 percent, four fifths bounds — at
the price of approximating attention by selected pages while keeping every stored
byte. Costs per query rather than once, and a different question selects
different pages and still finds its evidence. The exercise derives cost in $B$
and $k$.

### Measuring Capture before Accuracy <a id="kve-capture" name="kve-capture"></a>

Whether a policy keeps the right entries can be measured without a task: the
fraction of future attention mass a kept set captures, computed offline on 50
prompts per policy, budget and layer with explicit attention. Measured twice —
for the **same question** (future queries continue the first answer) and for a
**different question** (a second question appended over the same context). At
budget 1/8 of a 4,096-token context:

| policy at budget 1/8 | same question | different question |
|---|---|---|
| random (control) | 0.125 | 0.125 |
| sinks + window (4 + 128) | 0.47 | 0.28 |
| H2O | 0.86 | 0.49 |
| SnapKV | 0.91 | 0.52 |
| future oracle | 0.96 | 0.92 |
| Quest page selection (top 4 pages of 16, per query) | 0.89 | 0.88 |

The same-question column is the case for eviction: H2O and SnapKV capture about
nine tenths of future mass at one eighth of entries, close to the oracle. The
different-question column is its failure: entries selected for one question hold
about half of what a new question needs, while the oracle (allowed to know the
new question) holds 0.92 and page selection holds 0.88 for both. Persistence and
observation-window selection predict the **asked** question well and an unasked
one poorly. The figure `fig_lm_kve_capture` plots capture against budget.

### What the Notebook Measures <a id="kve-notebook" name="kve-notebook"></a>

The notebook asks which policy keeps accuracy at the smallest cache, and whether
the answer changes with the task. Model Qwen3-4B at 4,096 tokens live, 2,048 and
8,192 committed; tasks and instances are those of
[KV-Cache Quantization](#sec_lm_kv_quantization) — single and multi-key needles,
variable tracking, common-words aggregation, SQuAD and HotpotQA, book QA — plus a
**two-question** task: one question over the book corpus is answered to
completion, a second different question is appended as a chunked prefill
([Section 30.2](14_serving-01-workloads-and-service-objectives.md#sec_lm_continuous_batching)),
and the second question is scored. The question comes last (RULER order) except
in one labelled ablation placing it before the context.

Five policies at budgets 1/2, 1/4, 1/8, 1/16, with random eviction as control;
page selection is evaluated with its cache intact (x axis is bytes **read**).
Relative accuracy to the full cache at budget 1/4:

| policy | single needle | aggregation | two questions (second) | mean |
|---|---|---|---|---|
| sinks + window | 0.95 | 0.74 | 0.49 | 0.73 |
| H2O | 0.98 | 0.82 | 0.55 | 0.78 |
| SnapKV | 0.99 | 0.85 | 0.60 | 0.81 |
| random (control) | 0.30 | 0.31 | 0.25 | 0.29 |
| Quest page selection (reads 1/8 per query) | 0.97 | 0.96 | 0.96 | 0.96 |

Every claim is a paired relative-accuracy difference with a cluster-bootstrap
interval. **H2O and SnapKV match the full cache on the single-needle task down to
small budgets** (at 1/4 and 1/8 every interval contains zero) and **lose on
aggregation and the second question** (SnapKV 0.85 and 0.60 at 1/4). **Page
selection holds the second question where eviction fails** (0.96 against 0.60) at
a measured per-query cost: at 8,192 tokens the step at eviction budget 1/4 falls
to 0.67 of the full-cache step on Qwen3-0.6B and 0.90 on Qwen3-4B, matching the
ledger for smaller entries read, while page selection's step is 0.88 of full on
Qwen3-4B — bound scoring and gathers eat part of its byte saving — and it keeps
the cache intact. **The ranking by needle alone differs from the all-task mean**:
on the needle SnapKV and H2O (0.99, 0.98) rank above page selection (0.97), while
on the all-task mean page selection ranks first (0.96 against 0.81); both are
reported and `fig_lm_kve_accuracy` draws the slope chart. Random is below every
policy (0.29 mean). Quantized caches appear on the same plots: a 4-bit KIVI cache
keeps every entry and loses nothing, while eviction at 1/4 loses the second
question. Reused pieces: the `KVPolicy` protocol, `d2l.kv_sweep`, `d2l.ruler_task`,
`d2l.ruler_score`, `d2l.paged_decode_attention`, `d2l.paired_bootstrap`.
Additions: `d2l.SinkWindowPolicy`, `d2l.H2OPolicy`, `d2l.SnapKVPolicy`,
`d2l.RandomEvictPolicy`, `d2l.QuestPolicy`, `d2l.attention_capture`. Optional
production oracle: `kvpress`; learned selection methods are
[Learned Sparse Attention](15_architectures-03-learned-sparse-attention.md#sec_lm_sparse_attention).

### The Eviction Bound and Its Tightness <a id="kve-bound-detail" name="kve-bound-detail"></a>

The bound derives in three steps, each suggesting an improvement: **(1)** $o - \hat o = \sum\_E a\_t (v\_t - \hat o)$; **(2)** triangle inequality term by term; **(3)** $\lVert \hat o \rVert \le \max\_t \lVert v\_t \rVert$, giving $\lVert o - \hat o \rVert \le 2 m \max\_t \lVert v\_t \rVert$. Step 2 is a mass-weighted average of dropped distances $\lVert v\_t - \hat o \rVert$, so a dropped value close to the kept average costs far less than its mass suggests; step 3 can replace the global maximum with the dropped set's. Policies score by **attention mass only**, the only term observable before future queries; the value-distance factor is unobserved, so the bound is conservative: the loss is usually smaller (error directions cancel), and one dropped high-mass value pointing away reaches it.

**Tightness.** Masses $(0.6, 0.3, 0.1)$, third dropped, $v\_1 = v\_2 = (1, 0)$, $v\_3 = (-1, 0)$: $\hat o = (1, 0)$, $o = (0.8, 0)$, error $0.2 = 2 \times 0.1 \times 1$ — equality in steps 2 and 3. If $v\_3 = (1, 0)$ the error is zero and step 2 is loose by the whole factor; if $v\_3 = (0, 0)$ the error is 0.1. Attention sinks are benign: they absorb attention mass while their values have small norm, so policies keep sinks cheaply rather than scoring them. The opening cell shows persistence on one layer: the last 32 queries put 91.6 percent of mass on the top 256 entries, and that set overlaps the next 32 queries' top-256 set by 88 percent — high but not one, the gap being the section's second question.

### The Policies' Arithmetic <a id="kve-policies-detail" name="kve-policies-detail"></a>

**Sinks plus window** keeps the first $s = 4$ entries and most recent $w = 128$, evicting the middle; its scores are positions, it needs no probabilities, and it is the baseline every policy must beat. **Random eviction** drops uniformly to budget, with expected capture equal to the budget fraction (0.125 at 1/8). **H2O** accumulates per-entry attention mass over queries seen so far (summed over query heads sharing the KV head), keeps a **recent window** always, and keeps the top entries by accumulated score: $\mathrm{score}(t) = \sum\_{j=1}^{q} a\_{t,j}$; it is incremental, needs probabilities (explicit prefill), and an evicted entry never returns. **SnapKV** decides once at the end of prefill from an **observation window** of the last $w = 32$ queries: it pools the window's attention over $p = 7$ neighbouring keys, votes across the query heads of the KV group, and keeps the top budget plus sinks: $\mathrm{score}(t) = \sum\_{h \in \text{group}} \mathrm{pool}\_p(a\_{h,\text{window}})(t)$; pooling spreads selection over runs ($p = 1$ isolated keys, $p = 15$ runs of fifteen). **GQA aggregation and positions.** Scores aggregate over the group's $g$ query heads before selection; evicted entries keep original positions and rotations (compaction copies kept columns and position ids; next token position is `pos`, not `kv_len`); the explicit-attention prefill costs 2.1 s against 0.24 s fused at 4,096 tokens, paid once before policies branch.

### Quest's Bounds in Detail <a id="kve-quest-detail" name="kve-quest-detail"></a>

A page $p$ is $B = 16$ consecutive cached tokens; for each page and channel $j$ the cache stores the page's minimum and maximum key values. For query $q$ and page $p$:

$$U\_p = \frac{1}{\sqrt{d\_h}} \sum\_{j=1}^{d\_h} \max\bigl(q\_j k^{\max}\_{p,j},\ q\_j k^{\min}\_{p,j}\bigr),$$

because each term $q\_j k\_{t,j}$ is at most the chosen extreme for the sign of $q\_j$. The bound is tight for a page whose keys sit at opposite corners for the sign pattern of $q$, looser when channels are correlated. Selection scores all $L/B$ pages, keeps the top $k = 4$, and reads only those pages. Approximation error is the mass of unselected pages weighted by how high their scores reach; a page not selected had all its keys' scores bounded by the $k$-th selected page's bound — a statement about logits, not values.

**Per-query cost.** Bounds: $4 d\_h$ bytes per page, $4 d\_h L/B$ per query. Scoring: about $2 d\_h$ operations per page on CUDA cores. Gather: $4 k B d\_h$ bytes. Against a full read $4 L d\_h$:

$$\frac{\text{bytes read}}{\text{full read}} = \frac{1}{B} + \frac{k B}{L},$$

which at $B = 16$, $k = 4$, $L = 4{,}096$ is 7.8 percent (164 KB against 2.10 MB), four fifths bounds; minimized at $B^\ast = \sqrt{L/k} = 32$ (6.25 percent). The notebook's $B = 16$ is the paged block size. Page selection reads fewer bytes per query than eviction — but stores the whole cache; its frontier axis is bytes read.

### Capture Curves and the Second Question <a id="kve-capture-detail" name="kve-capture-detail"></a>

For a policy, budget and layer, run the model with explicit attention, record future queries' weights (queries generated after the eviction decision), and compute

$$\text{capture}(K) = \frac{\sum\_{\text{future queries } j} \sum\_{t \in K} a\_{j,t}}{\sum\_{\text{future queries } j} \sum\_{t} a\_{j,t}},$$

the fraction of future attention mass on kept entries. Averaged over layers and 50 prompts, the capture curve against budget is the policy's prediction quality. Measured for the **same question** and a **different question**, it separates what each hypothesis assumes from what it does not; the **future oracle** (top-budget entries by true future mass) is the ceiling. The budget-1/8 table is in [Measuring Capture before Accuracy](#kve-capture): H2O and SnapKV capture about nine tenths of future mass for the same question near the oracle's 0.96, but only about half for a different question (the shared failure of persistence and observation-window hypotheses, because evicted entries are gone); the oracle holds 0.92 and Quest holds 0.88 for both, a little below SnapKV on the same question (0.89 against 0.91) because bound-based pages differ from top entries, but it does not fall when the question changes. The two-question task is the model-level version; a single-needle task rewards whatever keeps the asked answer and says nothing about aggregation, multi-hop evidence or a later question.

### Worked Cases: The Bound, the Read and the Budgets <a id="kve-worked" name="kve-worked"></a>

**The bound attained and nearly attained.** Masses $(0.6, 0.3, 0.1)$, $v\_1 = v\_2 = (1, 0)$, $v\_3 = (-1, 0)$: $m = 0.1$, $\hat o = (1, 0)$, $o = (0.8, 0)$, error $0.2 = 2 m \max \lVert v\_t \rVert$. With $v\_3 = (1, 0)$ the error is zero; with $v\_3 = (0, 0)$ it is 0.1, half the bound. The dropped value's direction decides between zero and the full bound; mass alone gives the worst case, not the typical one.

**A page's bound by hand.** Page keys $k\_1 = (2, 1)$, $k\_2 = (0, 4)$, so $k^{\max} = (2, 4)$, $k^{\min} = (0, 1)$, query $q = (1, -1)$, $1/\sqrt{d\_h} = 1$. True scores: $1$ and $-4$. Per channel: channel 1 ($q\_1 = 1 > 0$) gives $\max(2, 0) = 2$; channel 2 ($q\_2 = -1 < 0$) gives $\max(-4, -1) = -1$; $U\_p = 1$, attained by $k\_1$. For $q = (1, 1)$, bounds give 6 against true scores 3 and 4 — keys at opposite corners make the bound loose by 50 percent; correlated keys give a tighter bound.

**The per-query read at notebook settings.** $L = 4{,}096$, $d\_h = 128$, $B = 16$, $k = 4$: full read 2.10 MB; bounds 131 KB; gathered keys and values 32.8 KB; total 164 KB, 7.8 percent, bounds 80 percent. At $B = 32$: bounds 65.5 KB and gather 65.5 KB, the same 131 KB, 6.25 percent ($B^\ast = 32$). Scoring adds $2 d\_h L / B = 65{,}536$ operations per query per head at $B = 16$; intensity about 0.4 operations per byte, far below ridge, so bounds and gather are the cost.

**The budgets' bytes.** Qwen3-4B's cache at 4,096 tokens is 604 MB per sequence; budgets: 1/2 = 302 MB, 1/4 = 151 MB, 1/8 = 75.5 MB, 1/16 = 37.7 MB. At 8,192 tokens, eviction at budget 1/4 steps at 0.67 of full on Qwen3-0.6B and 0.90 on Qwen3-4B; page selection is 0.88 of full on Qwen3-4B and keeps the cache intact. The scoring prefill runs 2.1 s explicit against 0.24 s fused.

**Scores on a toy cache.** Eight entries with accumulated H2O weights $(0.30, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04, 0.03)$, recent window two (entries 7, 8), budget four: H2O keeps $\lbrace 1, 2, 7, 8 \rbrace$ (mass 0.52); without the window $\lbrace 1, 2, 3, 4 \rbrace$ (0.67) would lose the newest entries. SnapKV with no pooling keeps the top four; pooling width three spreads over runs.

### The Evaluation Protocol and Artifacts <a id="kve-protocol" name="kve-protocol"></a>

Qwen3-4B at 4,096 tokens live, 2,048 and 8,192 committed; the tasks of [KV-Cache Quantization](#sec_lm_kv_quantization) plus the two-question task (second question appended as a chunked prefill and scored; question last except one labelled ablation). Five policies at budgets 1/2, 1/4, 1/8, 1/16; page selection intact. Capture curves offline on 50 prompts with explicit attention, same and different question, oracle ceiling. Correctness cells: kept entries' positions and rotations (`pos`, not `kv_len`), explicit prefill against fused, GQA score aggregation, `needs_probs` flags, `KVPolicy` method order. Timing cells measure decode step at 8,192 tokens against the ledger and the one-time prefill. Artifacts: capture curves and eviction rows. Claims with paired cluster-bootstrap intervals: single-needle match, losses on aggregation and second question, page selection holding the second question (0.96 against 0.60) at 0.88 of full step, needle-only ranking differing from all-task ranking, random below every policy.

### Related Methods and Contrasts <a id="kve-relations" name="kve-relations"></a>

Quantization and eviction are the two after-training levers: quantization shrinks every entry and keeps all; eviction drops entries and keeps bits. 4-bit KIVI keeps the whole context and loses nothing measurable, while eviction at a comparable budget loses a question it was not compressed for. **Sliding windows with sinks** are the training-free baseline; **H2O** contributes accumulated attention, **SnapKV** the observation window with pooling and voting, **Quest** query-aware page selection with key bounds. **Learned sparse attention** is the trained relative; these policies apply without training. **Paged memory and prefix caching** share Quest's page layout; cache offload and stores are capacity relatives.

### Limits of the Evidence <a id="kve-limits" name="kve-limits"></a>

One model, two contexts and a book-corpus task set: Qwen3-4B; budgets are fractions of a 4,096-token context; tasks are the RULER-like set plus regenerated QA and the two-question task. Policies are the section's own implementations (pooling 7, window 32, pages 16, top 4), not reference repositories. Capture curves average 50 prompts and layers; layer-to-layer spread exceeds the average's error. Decode-time ratios are the Ada host's with simulated cache; page selection runs through `d2l.paged_decode_attention`, not a tuned production kernel. The quantized-cache comparison uses the simulated view; the levers are compared on bytes, not measured decode time.

### Open Questions <a id="kve-open" name="kve-open"></a>

**Eviction that is question-aware and second-question-safe:** keep a summary a later question can use, or delay eviction until the question is known; a small quantized cache of evicted entries plus a BF16 heavy-hitter set is the open composition. **Query-aware eviction that still fails** where a 4-bit cache succeeds, because eviction is irreversible. **Page sizes, bounds and the production kernel:** bound tightness for correlated keys and a fused page-selection kernel. **Sinks and the window's budget:** window 32, pooling 7, sinks 4, recent window 128 are notebook choices. **A learned selector** evaluated against the capture curves.

### A Checklist for Cache Eviction and Selective Reading <a id="kve-checklist" name="kve-checklist"></a>

1. **State the lever** (bits or entries); report bytes stored for eviction and bytes read for page selection, never blending the x axes.
2. **Write the bound before the policy**: $o - \hat o = \sum\_E a\_t(v\_t - \hat o)$, $\lVert o - \hat o \rVert \le 2 m \max\_t \lVert v\_t \rVert$; mass-only scores bound the worst case.
3. **Score per KV head aggregated over the GQA group**; evicted entries keep original positions and rotations, and the next rotary position is `pos`, not `kv_len`.
4. **Implement policies as `KVPolicy` objects**: sinks + window (4 + 128), H2O, SnapKV (window 32, pooling 7), random control, Quest (pages 16, top 4, cache intact); pay the explicit prefill once and branch from a snapshot.
5. **Measure capture before accuracy** for same and different questions; include the two-question task; use the page-cost formula minimized at $B^\ast = \sqrt{L/k}$; time decode at 8,192 tokens; report paired intervals and artifacts.

### What the Section Establishes <a id="kve-closing" name="kve-closing"></a>

Dropping entries of attention mass $m$ moves the output by at most $2 m \max\_t \lVert v\_t \rVert$, tight when a dropped value points away; for fixed kept count the bound is minimized by keeping the largest-mass entries. H2O predicts from accumulated past attention, SnapKV from the last 32 queries pooled over 7 neighbouring keys and voted over the query-head group, sinks plus window from position alone; all are `KVPolicy` objects, scores aggregate over the group, kept entries keep original positions, and explicit attention costs 2.1 s against 0.24 s for a 4,096-token prefill, paid once. Quest's page selection keeps every byte and reads per query only the top 4 pages of 16 ranked by key bounds: 164 KB against 2.10 MB at 4,096 tokens, 7.8 percent, four fifths bounds, minimized at $B^\ast = 32$. Capture at budget 1/8 is 0.86/0.91 on the same question and 0.49/0.52 on a different one (H2O/SnapKV), 0.96/0.92 oracle, 0.89/0.88 page selection; on Qwen3-4B, eviction matches the full cache on single needle but loses aggregation (SnapKV 0.85 at 1/4) and the second question (0.60), page selection holds it (0.96) at 0.88 of the full decode step, eviction at 1/4 steps at 0.67 (0.6B) and 0.90 (4B), the needle-only ranking differs from the all-task mean, and random is below every policy.

### Notation for This Section <a id="kve-notation" name="kve-notation"></a>

| symbol | meaning |
|---|---|
| $a\_t$, $v\_t$, $o$ | attention weight of entry $t$, its value, the full output |
| $K$, $E$, $m$ | kept and dropped entry sets, dropped mass $\sum\_{t \in E} a\_t$ |
| $\hat o$ | output renormalized over the kept entries |
| $s$, $w$ | sink tokens (4) and recent window (128) of the baseline policy |
| $w\_{\text{obs}}$, $p$ | SnapKV observation window (32) and pooling width (7) |
| $B$, $k$ | page size (16) and top-<span></span>$k$ pages per query (4) |
| $U\_p$, $k^{\min}\_{p,j}$, $k^{\max}\_{p,j}$ | per-page key bound and per-channel min/max of the page's keys |
| $B^\ast = \sqrt{L/k}$ | page size minimizing the per-query bytes read (32) |
| capture<span></span>$(K)$ | fraction of future attention mass on the kept set |

### Reading the Section's Claims <a id="kve-reading" name="kve-reading"></a>

**Identities** — output decomposition and bound $2m\max\_t\lVert v\_t\rVert$ with the attained case, page bound $U\_p$ and per-query bytes $4 d\_h(L/B + kB)$ minimized at $B^\ast = \sqrt{L/k}$, capture definition, budget bytes from 144 KiB per token — are derivations checked in worked cases. **Implementation checks** (positions and `pos` against `kv_len`, explicit prefill against fused, GQA aggregation, `KVPolicy` method order, page bound against brute force, capture against offline attention) fail loudly. **Model claims** (capture table at 1/8, accuracy table at 1/4, decode-time ratios, prefill costs) are measured on Qwen3-4B with paired cluster-bootstrap intervals. **Directions from the literature** (H2O, SnapKV, sinks/window, Quest key bounds, the second-question failure modes) agree with measurement.

### Summary <a id="summary-7" name="summary-7"></a>

- Dropping entries of mass $m$ changes the output by at most $2 m \max\_t \lVert v\_t \rVert$, tight when a dropped value points away; keep the largest-mass entries, and mass-only scores bound the worst case.
- H2O predicts from accumulated attention, SnapKV from the last 32 queries pooled over 7 neighbouring keys and voted over the group, sinks plus window from position alone; scores aggregate over the $g$ query heads; kept entries keep original positions; the next position is `pos`, not `kv_len`.
- Explicit prefill costs 2.1 s against 0.24 s at 4,096 tokens, paid once before policies branch.
- Quest keeps every byte and reads per query only the top 4 pages of 16: 164 KB against 2.10 MB per query at $B = 16$, $k = 4$, $L = 4{,}096$, minimized at $B^\ast = \sqrt{L/k} = 32$.
- Capture at budget 1/8: H2O 0.86/0.49, SnapKV 0.91/0.52 for same/different question; oracle 0.96/0.92; page selection 0.89/0.88.
- On Qwen3-4B at 1/4: single-needle 0.98/0.99; aggregation 0.82/0.85 and second question 0.55/0.60; page selection 0.97/0.96/0.96 holds the second question at 0.88 of full decode step (eviction 0.67 on 0.6B, 0.90 on 4B); needle-only ranking differs from all-task ranking (page selection top, 0.96 against 0.81); random below every policy.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **(check) Aggregation under GQA.** Qwen3-4B has four query heads per KV head (Qwen3-0.6B two). Why must saliency aggregate over the group before a shared entry is kept or evicted, and what goes wrong if each head selects its own top entries?
1. **(check) Why positions are not renumbered.** Why must evicted holes not be closed by renumbering, and why is the next rotary position `pos` rather than `kv_len`?
1. **(derive) An attained bound.** Construct three entries with masses $(0.6, 0.3, 0.1)$ and plane values attaining $\lVert o - \hat o \rVert = 2 m \max\_t \lVert v\_t \rVert$; give values with strictly smaller error and say which term is loose.
1. **(derive) The per-query cost of page selection.** Derive bytes read per query per head and scoring operations as fractions of a full read; evaluate at $B = 16$, $k = 4$, $L = 4{,}096$, $d\_h = 128$ (7.8 percent, four fifths bounds), and find the minimizing $B$.
1. **(measure) SnapKV's window and pooling.** Sweep $w \in \lbrace 8, 32, 128 \rbrace$ and $p \in \lbrace 1, 7, 15 \rbrace$ at budget 1/8; report single-needle and second-question accuracy against bytes.
1. **(measure) The question before the context.** Place the question at the start, outside SnapKV's observation window; compare single-needle accuracy with question-last and say what it implies.
1. **(open) A task that separates eviction from quantization.** Design a task where large-budget query-aware eviction fails while a 4-bit cache succeeds, or compose SnapKV at 1/4 with 4-bit KIVI and test whether losses add.
1. **(derive) The page bound's slack.** For a two-key, two-channel page, give keys and query where $U\_p$ equals the largest true score and where it is 50 percent above; evaluate $B^\ast$ for $k = 4$ and $k = 8$.
1. **(measure) Capture against accuracy.** Compare H2O's capture drop at 1/8 (0.86 to 0.49) with its accuracy drop on the two-question task; explain via the value-direction term why loss need not be proportional.

## Inference on CPUs and Devices <a id="sec_lm_on_device" name="sec_lm_on_device"></a>

The reader has a four-bit checkpoint from Chapter 28 and the GPU decoder of
[A Fast Decoder on One GPU](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder),
and now a laptop without a GPU. The opening cell measures host memory bandwidth
with a 1 GB array copy repeated seven times — 50 GB/s on the build host —
computes the decode ceiling for Qwen3-1.7B at BF16, Q8_0 and Q4_K_M from that
bandwidth and the file sizes, and runs llama.cpp at the three formats to print
measured tokens per second beside each ceiling. The questions are why a laptop
decodes a four-bit model at usable speed and a 16-bit model does not, and where
prefill, which is compute-bound, leaves the CPU.

### The Memory System of a Device <a id="dev-memory" name="dev-memory"></a>

The decode bound holds on any memory system: one step reads every weight once and
the cache for its context, so tokens per second are bounded by
$\beta / (W + \ell k\_{\text{KV}})$ from
[eq_hw_decode_bound](05_computational-performance.md#eq_hw_decode_bound). What
changes across devices is $\beta$: a GPU's HBM delivers about 1 TB/s; a laptop's
dual-channel DDR5 or LPDDR5 runs at tens of GB/s; Apple silicon's unified memory
sits between at hundreds of GB/s shared by CPU, GPU and neural engine; a phone's
LPDDR is tens of GB/s. The order-of-magnitude table `tab_rules_of_thumb` of
[The Host](05_computational-performance.md#subsec_hw-cpu) lists the same rules of
thumb. A CPU's memory system adds two features: the number of **memory channels**
is the parallelism the running threads must saturate, and latency is high enough
that one core rarely reaches the channels' bandwidth. The notebook measures
$\beta$ rather than quoting it, because a laptop's bandwidth depends on power
state; the measured value is printed beside every ceiling and the copy is
repeated, and the CPU-only macOS host runs the same cell.

### GGUF Blocks as a Kernel's Input <a id="dev-gguf" name="dev-gguf"></a>

The four-bit formats of [GGUF Block Formats](12_compression-01-quantization-for-inference.md#q-gguf)
are designed for the kernel as much as the file. A **Q8_0** block is 34 bytes for
32 weights: an fp16 scale and 32 int8 values (8.5 bits). A **Q4_0** block is 18
bytes for 32 weights: an fp16 scale and 32 int4 values packed in 16 bytes (4.5
bits). The **k-quants** group 256 weights into a super-block with sub-block
scales: Q4_K is 144 bytes per 256 weights (4.5 bits), Q6_K 210 per 256 (6.56
bits), Q2_K 84 per 256 (2.625 bits). A **Q4_K_M** file is a mixture, not a
format: the quantize tool's mix puts Q6_K on half of the attention-value and
MLP-down tensors and Q4_K on the rest, leaving embedding and head at higher
precision, so its file size falls between pure types and "a 4-bit file" is not
one bit width per parameter. The notebook prints effective bits with
`d2l.effective_bits` of [Section 28.1](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference).
Activations are quantized on the fly to 8-bit blocks of 32 with one fp16 scale,
so the inner loop is an **integer block dot product**: read packed weights and
int8 activations, multiply integers, apply two scales per block. The figure
`fig_lm_device_blockdot` draws one Q4 block against one Q8 block.

### The Integer Block Dot Product <a id="dev-blockdot" name="dev-blockdot"></a>

For a Q4_0 weight block $w$ of 32 int4 values with fp16 scale $d\_w$ and a Q8_0 activation block $a$ of 32 int8 values with scale $d\_a$, the contribution is

$$\sum\_{i=1}^{32} (d\_w w\_i)(d\_a a\_i) = d\_w d\_a \sum\_{i=1}^{32} w\_i a\_i,$$

so float work is one multiply per 32 weights and the rest is an integer dot. The SIMD instruction differs by host: AVX2 pairs `vpmaddubsw` with `vpmaddwd`, AVX-512 VNNI has `vpdpbusd`, and Arm NEON has `sdot`. The sixteen int4 weights arrive as eight bytes and are sign-extended to int8 in registers; products accumulate in int32 (no overflow for 32 elements); the accumulator scales once by $d\_w d\_a$. `d2l.block_dot_q4q8` is the NumPy reference: it matches the dequantized float product to the scale's rounding, and its throughput — about 0.8 GB/s, under two percent of 50 GB/s — shows why a compiled SIMD kernel is needed.

The arithmetic intensity decides when SIMD units stop being idle. Per block pair the kernel does 64 operations and reads $18 + 34 = 52$ bytes fresh: 1.23 operations per byte. In a decode matrix-vector product the activation block is reused across output rows, so the bytes that matter are the 18 weight bytes per 64 operations: 3.56 operations per byte of weights. The host's integer ridge is $\pi\_{\text{int8}} / \beta$: at about one tera-operation per second and 50 GB/s it is 20 operations per byte, so batch-one decode is well inside the memory-bound regime. At batch $b$ intensity is about $3.6 b$ operations per byte and the CPU turns compute-bound at $b \approx 20/3.6 \approx 6$ — far below a GPU's 165 for BF16. A different core count or instruction set shifts the ridge; the notebook prints the host's instruction set and substitutes measured numbers.

The rest is memory management. Weights are **memory-mapped** from the GGUF file with no copy: the kernel reads pages the OS brings in, and a file fitting the page cache is read from DRAM at $\beta$ on every subsequent token. Threads split output rows, so **decode saturates at a thread count near the memory-channel count**; beyond that, barrier and scheduling costs cancel the gain. **Prefill scales with the cores**, because its matrix-matrix products are compute-bound. A GPU or neural engine matters for prefill and batched work, not for single-stream decode with a long cache, which is bound by cache bytes on every device.

### What the Notebook Measures <a id="dev-notebook" name="dev-notebook"></a>

The notebook asks whether CPU decode speed follows file bytes, and at which thread
count it saturates. `llama.cpp` is run here and nowhere else in the book's
notebooks; its usage is [Local Serving](08_appendix-tools-for-deep-learning.md#subsec_model-serving-local)
under [Model Serving](08_appendix-tools-for-deep-learning.md#sec_model_serving),
linked once. Models are Qwen3-0.6B and Qwen3-1.7B through the pinned
`llama-cpp-python` wheel; GGUF files are `Qwen/Qwen3-0.6B-GGUF` and
`Qwen/Qwen3-1.7B-GGUF` at pinned Hub revisions, Q8_0 and Q4_K_M plus a Q2_K row
for the quality side; an F16 file is converted locally with
`convert_hf_to_gguf.py` at the pinned `llama.cpp` commit, and `llama-quantize` is
named with the same commit. Host bandwidth comes from the 1 GB copy repeated
seven times; core count, memory channels and instruction set (AVX-512 or AVX2 on
the build host, NEON on macOS) print with the CPU model string. The reference
block dot runs on one Q4_0 tensor against the dequantized product and matches to
the scale's rounding; its throughput prints as a fraction of bandwidth. Decode
tokens per second are measured at batch one, 512-token context, threads 1 to core
count, and prefill at 1,024 tokens; perplexity runs on WikiText-2 windows through
the llama.cpp logits with `d2l.window_nll`, on the same windows and tokenizer as
[Section 28.1](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference),
whose hash is asserted.

For Qwen3-1.7B on the 50 GB/s host at batch one and 512-token context:

| file | size (GB) | effective bits | ceiling (tok/s) | measured decode (tok/s) | fraction of ceiling | WikiText-2 ppl |
|---|---|---|---|---|---|---|
| F16 | 3.44 | 16.0 | 14.5 | 11.2 | 77% | 11.42 |
| Q8_0 | 1.83 | 8.5 | 27.3 | 21.0 | 77% | 11.44 |
| Q4_K_M | 1.10 | 5.1 | 45.5 | 34.1 | 75% | 11.61 |
| Q2_K | 0.72 | 3.4 | 69.4 | 52.0 | 75% | 14.8 |

Decode speeds are ordered by file bytes and reach about three quarters of the
ceiling — the kernel's efficiency on this host. Q4_K_M loses 0.17 perplexity
against Q8_0 by paired interval over windows, while Q2_K loses 3.4 points and is
committed as the bytes-against-quality row. At a fixed byte budget the larger
model in fewer bits wins on this family (the finding of
[Bits against Parameters](12_compression-01-quantization-for-inference.md#q-pareto)):
around a gigabyte the candidates are 1.7B Q4_K_M (1.10 GB, 11.61), 0.6B Q8_0
(0.63 GB, 16.25) and 0.6B F16 (1.19 GB, 16.21), and the larger model in fewer bits
wins. The four-bit file is usable where the 16-bit file is not: 1.10 GB against
3.44 GB at 50 GB/s.

The thread table, on the 8-core, two-channel host, for Qwen3-1.7B Q4_K_M:

| threads | decode (tok/s) | prefill, 1,024 tokens (tok/s) |
|---|---|---|
| 1 | 12.4 | 24 |
| 2 | 22.1 | 46 |
| 4 | 30.8 | 88 |
| 6 | 33.9 | 120 |
| 8 | 34.1 | 152 |

Decode saturates at four threads — near twice the two memory channels — and
flattens at 34 tokens per second; prefill rises with cores from 24 to 152 because
it is compute-bound. At one tera-operation per second a 1,024-token prefill of
1.7B would be $2 \times 1.72 \times 10^9 \times 1024 \approx 3.5$ tera-operations,
about 3.5 seconds (291 tok/s); measured 152 tok/s corresponds to 6.7 seconds, an
effective rate near half a tera-operation per second. At long context the cache
takes over on the CPU as on the GPU: the default cache is F16, so at 16,384
tokens the 1.7B cache is 1.88 GB against 1.10 GB of weights, and the ceiling
falls to $50 / (1.10 + 1.88) = 16.8$ tokens per second; the exercise sweeps 512,
4,096 and 16,384 tokens. The claims: decode is ordered by file bytes and reaches
75 to 77 percent of ceiling; decode saturates near channel count, prefill keeps
rising; Q4_K_M loses 0.17 perplexity point against Q8_0; and at fixed byte budget
1.7B Q4_K_M beats 0.6B Q8_0. Reused pieces: `d2l.effective_bits`, the GGUF reader
and reference quantizers of [Section 28.1](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference),
`d2l.window_nll`, and `d2l.decode_ledger` adapted to file bytes. Additions:
`d2l.host_bandwidth()`, `d2l.block_dot_q4q8`,
`d2l.llama_cpp_bench(model_path, threads, ctx, n_tokens)`. Artifacts: thread and
format tables as JSON for the build host and, if available, an Apple-silicon
host, each with measured bandwidth and CPU model string.

**Other devices.** **MLX** is the Apple-silicon counterpart: the same block-scale
kernels on unified memory shared by CPU and GPU; the optional row runs the same
files through mlx-lm on an Apple-silicon host, marked as such and never on the
build path, its ceiling its measured unified-memory bandwidth. On a device whose
DRAM is smaller than the model — a phone with four gigabytes against a four-bit
1.7B file — the one-difference relative is **streaming weights from flash**: keep
a small working set of neurons' weights in DRAM, read the rest from flash in
sparse chunks chosen by the activation, and accept flash bandwidth, an order of
magnitude below DRAM, in exchange for fitting. The bound is the same $\beta$ /
bytes with a smaller $\beta$ and a bytes count covering only what is streamed.

### The Bandwidth Measured on a Device <a id="dev-bandwidth-detail" name="dev-bandwidth-detail"></a>

`d2l.host_bandwidth()` copies a 1 GB array seven times; each copy reads the source and writes the destination, so moved bytes are twice the array, and the notebook reports effective moved bytes over the best (minimum) copy time — the convention the ledger bound needs — printing array size, repetition times and result. The build host's 50 GB/s enters every ceiling. The cell also reads CPU model, cores, memory channels and instruction set (AVX-512 or AVX2 on x86, NEON on the CPU-only macOS host), each entering the measurement: cores change the prefill SIMD rate, channels change the thread saturation point, and instruction set changes the dot's arithmetic rate.

Device families differ by an order of magnitude each under the same formula: GPU HBM about 1 TB/s (the GPU decoder's 840 tok/s bound for Qwen3-0.6B); laptop DDR5/LPDDR5 tens of GB/s (50 measured here, twenty times lower for the same bytes); Apple unified memory hundreds of GB/s shared across engines; phone LPDDR tens of GB/s. A CPU's **memory channels** are parallelism threads must saturate, and its **latency** means one core rarely reaches channel bandwidth alone (12.4 tok/s at one thread against 34 at four). The rule is that the datasheet's number is never substituted for the measurement, and because a laptop's bandwidth depends on power state, the measured value prints beside every ceiling.

### The GGUF Formats as a Kernel Reads Them <a id="dev-gguf-detail" name="dev-gguf-detail"></a>

The block formats are laid out for the kernel, which reads block by block. A **Q8_0** block is 34 bytes for 32 weights: fp16 scale $d$ and 32 int8 values, width $8 + 16/32 = 8.5$ bits. A **Q4_0** block is 18 bytes for 32 weights: fp16 scale and 32 int4 values packed two per byte, 4.5 bits. The **k-quants** group 256 weights into a super-block: Q4_K 144 bytes per 256 (4.5 bits), Q6_K 210 (6.56), Q2_K 84 (2.625), with sub-block scales and minima in packed fp16/fp8 fields. A **Q4_K_M** file is a **mix**: half of the attention-value and MLP-down tensors in Q6_K, the rest in Q4_K, embedding and head at higher precision; its size falls between pure types. Effective bits are the file's bytes times eight over parameter count. Activations are quantized on the fly to 8-bit blocks of 32 with one fp16 scale per block; a small kernel converts each 32-value row block to int8 codes and a scale before the weight dot reads it.

Three readings matter to speed. **Metadata**: a Q4_0 weight costs 18 bytes for 32 values, and the 34-byte activation block is read once per output row unless kept in registers — weights dominate (18 against 34). **Type mix**: Q4_K_M's half-Q6_K tensors cost more bytes per weight, so 5.1 effective bits, not "4", enters the ledger. **Nibble order and block axis**: two int4 values per byte with the even-indexed weight in the low nibble, blocks along the input dimension; the kernel's unpacking must match the converter's packing (cross-checked against the reader of [Section 28.1](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference) to the byte).

### The Block Dot and Where the Time Goes <a id="dev-blockdot-detail" name="dev-blockdot-detail"></a>

One Q4_0 by Q8_0 block dot is a fixed sequence: the weight block loads as fp16 scale and 16 bytes of packed nibbles; the 32 nibbles unpack to int8 (two per byte, low and high nibble, sign-extended); the activation loads as fp16 scale and 32 int8 values. The dot uses the host's SIMD instruction — AVX2 `vpmaddubsw` with `vpmaddwd`, AVX-512 VNNI `vpdpbusd`, or NEON `sdot` — accumulating in int32 ($32 \times 127 \times 127 < 2^{31}$), then scaling once per block by $d\_w d\_a$ in float and adding to the row's float accumulator. The loop over $K$ inputs runs $K/32$ independent iterations; the compiler can unroll and keep running int32 sums per block in registers.

The intensity says whether SIMD or memory channels bind: 64 operations per 52 bytes fresh (1.23 per byte), or 3.56 per weight byte with activations reused. The host ridge $\pi\_{\text{int8}}/\beta$ at about 1 TOPS and 50 GB/s is 20 operations per byte: batch-one decode is six times inside the memory-bound regime and kernels reach 75 to 77 percent of ceiling; the remaining quarter is fixed per-step overheads plus memory-system efficiency. At batch $b$ intensity rises as $3.6 b$ and the host turns compute-bound near $b \approx 6$; two extra dequantization operations per weight move the crossover slightly lower. A GPU with BF16 tensor cores has ridge near 165 and stays memory-bound to batches two orders larger.

The **reference kernel** (`d2l.block_dot_q4q8`) makes the arithmetic legible, not fast: NumPy shifts and masks unpack nibbles, casts, forms the product, sums 32 terms and multiplies scales array-at-a-time. It matches the dequantized float product to scale rounding, and its throughput — about 0.8 GB/s, under two percent of 50 GB/s — is the measured reason a compiled SIMD kernel is needed.

### Threads, Channels and Memory-Mapped Weights <a id="dev-threads-detail" name="dev-threads-detail"></a>

`llama.cpp` opens the GGUF file with **memory mapping** and reads weights directly from the mapped file: touched pages enter the page cache and are read from DRAM on the next token through the mapping, with no per-step copy. For a file fitting the page cache (the four notebook files, at most 3.44 GB) steady-state decode reads DRAM at $\beta$; for a larger file, page faults become the bound — the streaming-weights scenario. **Threads** split output rows: each computes a subset of rows, reading the same activation block and its own weight rows. Decode is memory-bound, so threads matter only for issuing enough concurrent loads: 12.4 tok/s at one thread, 22.1 at two, 30.8 at four, 33.9 at six, 34.1 at eight — saturation near four threads, the two memory channels at two threads per channel. **Prefill** is compute-bound and keeps rising: 24, 46, 88, 120, 152 tok/s at 1, 2, 4, 6, 8 threads. A GPU or neural engine matters for prefill; it does not change single-stream decode's bound.

At 50 GB/s as at 1 TB/s, Qwen3-1.7B's cache is 112 KiB per token (same for every 28-layer, eight-KV-head Qwen3), 0.94 GB at 8,192 tokens and 1.88 GB at 16,384 — larger than the 1.10 GB Q4_K_M file — so the step at 16,384 tokens reads 2.98 GB and its ceiling is $50/2.98 = 16.8$ tok/s, below the 34 measured at 512 tokens. The default cache is F16; a quantized cache would lower CPU cache bytes under the same ledger formula.

`d2l.llama_cpp_bench(model_path, threads, ctx, n_tokens)` loads the GGUF with the pinned wheel, creates a context, warms up and times decode and prefill under the chapter's rules (joining threads is the CPU synchronize; repeat; median with min and max). The wheel and GGUF revisions are pinned because llama.cpp revisions move kernels and quantize mix.

### Worked Cases: Ceilings, Threads and Context <a id="dev-worked" name="dev-worked"></a>

**Qwen3-8B on a laptop and a phone.** Qwen3-8B has about 8.19 billion parameters (36 layers of width 4,096 with a 12,288-wide MLP plus untied embedding and head). At 5.1 effective bits its file is $8.19 \times 10^9 \times 5.1/8 = 5.22$ GB. On a laptop with 100 GB/s the ceiling is 19.2 tok/s, on a phone with 50 GB/s 9.6 tok/s at zero context; with a 4,096-token cache the cache adds 147,456 bytes per token, 604 MB, so bytes are 5.82 GB and ceilings 17.2 and 8.6; at 32,768 tokens the cache is 4.83 GB and the laptop ceiling falls to 9.96 tok/s. **The largest model fitting 16 GB of unified memory at four bits with a 4,096-token cache**: Qwen3-8B 5.2 GB weights plus 0.6 GB cache; a 14B-class sibling about 9.4 GB plus 0.66 GB (10.1 GB, fits); a 32B-class one about 20.9 GB before its 1.05 GB cache and does not fit. The rule is [Bits against Parameters](12_compression-01-quantization-for-inference.md#q-pareto) on a device: model size in bits over eight is the denominator of the ceiling.

**The block dot's ridge.** Per 32-weight block pair, 64 integer operations against 52 bytes fresh (1.23 per byte), or 3.56 per weight byte with activation reused; the host ridge at 1 TOPS and 50 GB/s is 20 ops/byte. Solving $2b/b\_w = \pi\_{\text{int8}}/\beta$ with $b\_w = 0.64$ bytes per weight gives $b = 6.4$, about six; two extra dequantization operations move the crossover toward five; a GPU with ridge 165 crosses at $b = 165$.

**The thread curve and the cache takeover.** Decode rises 12.4 → 22.1 → 30.8 → 33.9 → 34.1 at 1, 2, 4, 6, 8 threads; prefill rises 24 → 46 → 88 → 120 → 152. The arithmetic prefill ceiling is 3.52 s at 1 TOPS (291 tok/s); measured 152 tok/s is 6.7 s, about half a tera-operation per second. At 16,384 tokens the 1.7B cache (1.88 GB) exceeds the 1.10 GB file, ceiling 16.8 tok/s; the 512, 4,096 and 16,384 contexts (cache 0.059, 0.47, 1.88 GB) put the crossover between the second and third.

**The reference kernel against the ceiling.** The NumPy reference reaches about 0.8 GB/s on the Q4_0 tensor, 1.6 percent of 50 GB/s; a compiled SIMD kernel reaches 75 to 77 percent — a factor of about fifty, like naive attention against split-KV. Exactness of the reference against the dequantized float product is the correctness statement for unpacking: wrong nibble order or sign extension shows up as a mismatch before any speed is timed.

### The Evaluation Protocol and Artifacts <a id="dev-protocol" name="dev-protocol"></a>

The notebook's numbers are produced under one protocol and on two hosts where possible. `llama.cpp` runs here and nowhere else in the book's notebooks; usage is [Local Serving](08_appendix-tools-for-deep-learning.md#subsec_model-serving-local). Models Qwen3-0.6B and Qwen3-1.7B through the pinned wheel; GGUF files at pinned Hub revisions (Q8_0, Q4_K_M, Q2_K), F16 converted locally at the pinned commit. Bandwidth from the 1 GB copy repeated seven times; cores, channels and instruction set print with the CPU model. Correctness cells: the GGUF reader and reference quantizer match the file's codes to the byte, `d2l.block_dot_q4q8` matches the dequantized product to scale rounding, and the tokenizer hash is asserted against 28.1. Measurements: decode at batch one, 512-token context, threads 1 to core count; prefill at 1,024 tokens; WikiText-2 perplexity on the same windows as 28.1. Claims with paired intervals: decode ordered by file bytes at 75 to 77 percent of ceiling; thread curve saturates near channel count for decode (four threads) and rises for prefill (24 to 152); Q4_K_M loses 0.17 perplexity point against Q8_0, Q2_K loses 3.4; at fixed bytes 1.7B Q4_K_M beats 0.6B Q8_0 and 0.6B F16. MLX is an optional Apple-silicon row. Artifacts: thread and format tables as JSON with bandwidth and CPU model string, reference block-dot timings, and conversion/quantization commands with pinned commits.

### Related Methods and Contrasts <a id="dev-relations" name="dev-relations"></a>

**The GPU decoder** is the same bound on another memory system ($\beta$ 1 TB/s against 50 GB/s), with the same levers. **Speculative decoding** works on a device by the same model — a 1.7B target and 0.6B drafter have the same size ratio and $c$ arithmetic — not run here. **Decode attention kernels** matter at long context where cache bytes join the bound. **KV-cache quantization and eviction** act on the cache term as on the GPU; llama.cpp's default cache is F16. **GGUF block formats** are the files this section runs. **Ternary kernels** (BitNet's integer-only inference) replace the int4-by-int8 dot with sign-and-add kernels. **MLX and mlx-lm** are the Apple-silicon path. **LLM in a flash** is the one-difference relative for a device whose DRAM is smaller than the model. **Local serving** is how a user runs llama.cpp and Ollama.

### Limits of the Evidence <a id="dev-limits" name="dev-limits"></a>

One host and one family of files. The build host is a Linux x86 machine with a measured 50 GB/s and its own instruction set; the macOS host is CPU-only with NEON and a different bandwidth, numbers per host. Bandwidth depends on power state, which is why it is measured and printed beside every ceiling. Models are Qwen3-0.6B and Qwen3-1.7B GGUF files at pinned revisions with locally converted F16; type mixes are the quantize tool's, and perplexities are on WikiText-2 windows with the tokenizer hash asserted, comparable to 28.1 and nothing else. Thread claims are measured from 1 to 8 threads on the 8-core, two-channel host; other counts move saturation and prefill slope, while the direction transfers. The block-dot arithmetic rate is a model from measured bandwidth and printed instruction set, not a measured TOPS counter. Context-cache takeover is computed for the F16 cache and measured for three contexts; a quantized cache on CPU is a prediction. MLX is absent unless an Apple-silicon host runs the notebook.

### Open Questions <a id="dev-open" name="dev-open"></a>

**Streaming weights from flash:** working-set size, flash latency and endurance, and how four-bit weights interact with sparse neuron streaming. **CPU batching beyond the compute ridge:** the CPU turns compute-bound near batch six; whether a server-class CPU (more channels, wider SIMD, or an NPU) with continuous batching beats a laptop's single stream, and where the crossover with a small GPU sits, is unmeasured. **Caches on a device:** quantized caches, eviction and sinks have the same byte effect on CPU but different kernels. **The Apple-silicon path at scale:** best placement of prefill and decode on unified memory, and unified-memory bandwidth against HBM at equal cost. **Instruction sets:** per-instruction throughput by ISA, and a mixed 4-bit/8-bit dot with wider vectors or FP8 on CPUs with FP8 support.

### A Checklist for CPU Inference <a id="dev-checklist" name="dev-checklist"></a>

1. **Measure host bandwidth first** with a large array copy repeated seven times; print effective moved bytes per second, cores, channels, instruction set and CPU model; substitute the measured value into every ceiling.
2. **Compute the ceiling as bytes divided by bandwidth** (effective bits times parameters over eight, plus cache bytes at $2 L H\_{kv} d\_h e$: 112 KiB per token for 28-layer models, 144 KiB for Qwen3-4B/8B), using `d2l.effective_bits`.
3. **Match the format's layout** (Q8_0 34 B/32, Q4_0 18 B/32, k-quant super-blocks, Q4_K_M mix, nibble order, block axis), quantize activations on the fly to 8-bit blocks of 32, and implement the block dot exactly (int32 accumulation, scale once).
4. **Know the intensity** (64 ops per 52 bytes fresh, 3.56 per weight byte, ridge about 20 ops/byte): decode is memory-bound, compute-bound near batch 6. Map weights, size threads (decode saturates near the channel count, four threads; prefill scales with cores), run correctness cells, time with `d2l.llama_cpp_bench`, choose by budget, and record artifacts.

### What the Section Establishes <a id="dev-closing" name="dev-closing"></a>

The decode bound holds on any memory system: tokens per second are bounded by $\beta$ divided by bytes read, and on a laptop with a tenth of a GPU's bandwidth the four-bit formats of Chapter 28 pay most because the file is three times smaller and the kernel is an integer block dot. On the 50 GB/s build host Qwen3-1.7B ceilings are 14.5, 27.3, 45.5, 69.4 tokens per second for F16, Q8_0, Q4_K_M, Q2_K (3.44, 1.83, 1.10, 0.72 GB), measured 11.2, 21.0, 34.1, 52.0 — 75 to 77 percent of each ceiling. GGUF formats are kernel inputs, activations are quantized on the fly to 8-bit blocks of 32, and the Q4_0 by Q8_0 dot is 64 integer operations per 52 bytes on AVX2, AVX-512 VNNI or NEON, scaled once by two fp16 scales; intensity 3.56 per weight byte is far below the CPU ridge of about 20, so single-stream decode is memory-bound while CPU decode turns compute-bound near batch 6 against a GPU's 165. Weights are memory-mapped; decode saturates at four threads (34.1 tok/s), prefill scales with cores (24 to 152 tok/s); at fixed bytes 1.7B Q4_K_M (11.61) beats 0.6B Q8_0 (16.25) and F16 (16.21); the cache takes over at long context (1.88 GB against 1.10 GB at 16,384 tokens, ceiling 16.8 tok/s). MLX on Apple silicon is the optional unified-memory path; streaming weights from flash is the relative for DRAM smaller than the model.

### Notation for This Section <a id="dev-notation" name="dev-notation"></a>

| symbol | meaning |
|---|---|
| $\beta$, $\pi\_{\text{int8}}$ | measured memory bandwidth; aggregate SIMD integer rate |
| $w\_f$ | file effective bits per parameter; file bytes $= N w\_f / 8$ |
| $N$, $L$, $k\_{\text{KV}}$ | parameters, layers, cache bytes per token ($2 L H\_{kv} d\_h e$) |
| $b\_w$ | weight bytes per weight (0.64 at 5.1 effective bits) |
| block | 32-weight block pair: 18 B Q4_0 + 34 B Q8_0, 64 ops |
| ridge | $\pi/\beta$ operations per byte (about 20 for the CPU, 165 for the GPU) |
| $B^\ast$ | CPU compute-bound batch $\approx 6$ (vs 165 on the GPU) |
| $T$ | threads; channels; decode saturates near the channel count |
| $d$, $V$ | model width and vocabulary (head bytes $2dV$) |

### Reading the Section's Claims <a id="dev-reading" name="dev-reading"></a>

**Identities** — ceiling $\beta / (W + \ell k\_{\text{KV}})$ with measured $\beta$, GGUF block sizes and effective bits, block dot $d\_w d\_a \sum w\_i a\_i$, intensity 1.23 fresh and 3.56 per weight byte, CPU ridge 20 ops/byte and compute-bound batch about 6 (GPU 165), prefill time $2 N n / \pi\_{\text{int8}}$, cache takeover at 16,384 tokens — are derivations checked in worked cases. **Implementation checks** (GGUF reader and quantizer match codes to the byte, `block_dot_q4q8` matches float product to scale rounding, tokenizer hash matches 28.1, instruction set printed) are exact or asserted. **Model claims** (format table, thread table, fixed-byte comparison, context sweep) are measured on the build host with its measured bandwidth through pinned revisions, MLX optional. **Directions from the literature** (bandwidth bound on every memory system, larger model in fewer bits at fixed memory, GGUF layouts, MLX, LLM in a flash, ternary CPU kernels) agree with measurement.

### Picking the Model for a Device's Memory <a id="dev-choice" name="dev-choice"></a>

The fixed-memory rule of [Bits against Parameters](12_compression-01-quantization-for-inference.md#q-pareto) becomes a shopping table. With Q4_K_M at 5.1 effective bits and the 4,096-token cache of each model, the Qwen3 dense ladder fits a laptop's memory and bandwidth:

| model | parameters | Q4_K_M bytes | cache at 4,096 | total | ceiling at 50 GB/s |
|---|---|---|---|---|---|
| Qwen3-0.6B | 0.60B | 0.38 GB | 0.47 GB | 0.85 GB | 58.8 tok/s |
| Qwen3-1.7B | 1.72B | 1.10 GB | 0.47 GB | 1.57 GB | 31.8 tok/s |
| Qwen3-4B | 4.02B | 2.56 GB | 0.60 GB | 3.17 GB | 15.8 tok/s |
| Qwen3-8B | 8.19B | 5.22 GB | 0.60 GB | 5.82 GB | 8.6 tok/s |
| Qwen3-14B-class | 14.8B | 9.4 GB | 0.66 GB | 10.1 GB | 5.0 tok/s |
| Qwen3-32B-class | 32.8B | 20.9 GB | 1.05 GB | 22.0 GB | 2.3 tok/s |

Every row is weights at 5.1 bits plus cache at $2 L H\_{kv} d\_h e$ per token, total divided into 50 GB/s. Two constraints read the table: total must fit beside the operating system (a 16 GB unified-memory device takes the 14B-class row at about 10 GB, not the 32B), and the ceiling must clear the application's interactive floor (the 4B row at 16 tokens per second, the 8B row at 9). At a fixed total of bits the larger model in fewer bits wins quality; at a fixed memory budget the buyer makes that comparison. The table's two columns are the deployment decision Chapter 30 reads for its serving targets.

### Summary <a id="summary-8" name="summary-8"></a>

- The decode bound $\beta / (W + \ell k\_{\text{KV}})$ holds on any memory system; $\beta$ changes (HBM about 1 TB/s, laptop DDR5/LPDDR5 tens of GB/s, Apple unified memory hundreds, phone LPDDR tens), and a CPU adds memory channels and latency for threads to overcome.
- GGUF blocks are kernel inputs: Q8_0 34 B/32 (8.5 bits), Q4_0 18 B/32 (4.5), k-quant 256-weight super-blocks (Q4_K 144, Q6_K 210, Q2_K 84), Q4_K_M a Q6_K/Q4_K mix at 5.1 effective bits; activations quantized on the fly to 8-bit blocks of 32.
- The integer block dot computes $\sum (d\_w w\_i)(d\_a a\_i) = d\_w d\_a \sum w\_i a\_i$ in int32 (AVX2, AVX-512 VNNI, NEON); 64 operations per 52 bytes (1.23 fresh, 3.56 per weight byte) is far below the CPU ridge of about 20, so batch-one decode is memory-bound while CPU decode turns compute-bound near batch 6 (GPU 165).
- Weights are memory-mapped; decode saturates near the channel count (four threads, 34.1 tok/s) while prefill scales with cores (24 to 152 tok/s); the cache binds at long context (1.88 GB against 1.10 GB at 16,384 tokens, ceiling 16.8 tok/s).
- Measured on the 50 GB/s host for Qwen3-1.7B: F16 11.2, Q8_0 21.0, Q4_K_M 34.1, Q2_K 52.0 tok/s, 75 to 77 percent of each ceiling; WikiText-2 11.42, 11.44, 11.61, 14.8; at fixed bytes 1.7B Q4_K_M (11.61) beats 0.6B Q8_0 (16.25) and F16 (16.21).

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. **(check) Ceilings on three devices.** Compute Qwen3-8B's Q4_K_M ceiling at 100 GB/s (laptop) and 50 GB/s (phone); find the largest Qwen3 model fitting 16 GB unified memory at four bits with a 4,096-token cache.
1. **(derive) The intensity of the block dot and the SIMD ridge.** Derive the intensity fresh (64 ops per 52 bytes) and with activation reused (3.56 per weight byte); find the SIMD rate where batch-one decode becomes compute-bound and compare with one AVX-512 VNNI core.
1. **(derive) The CPU batch ridge.** Derive $2b/b\_w$ and the batch where a CPU with rate $\pi\_{\text{int8}}$ and bandwidth $\beta$ turns compute-bound; evaluate for $b\_w = 0.64$, 1 TOPS, 50 GB/s (about 6), against the GPU's 165.
1. **(measure) The cache takes over on the CPU.** Measure decode at contexts 512, 4,096 and 16,384 for Qwen3-1.7B Q4_K_M; at which context does the cache exceed the file's bytes?
1. **(measure) The Apple-silicon path.** If available, run the same files through mlx-lm, measure unified-memory bandwidth, and compare with CPU rows under the same ceiling formula.
1. **(open) Deploy the compressed checkpoint.** Convert the mini-assignment's compressed Qwen3-1.7B to GGUF, run `d2l.llama_cpp_bench`, report tokens per second against the ceiling, and list quantization type per tensor.
1. **(check) Why the reference block dot is not for speed.** Its throughput is 0.8 GB/s against 50 GB/s (1.6 percent); compare with 75 to 77 percent for compiled kernels and list operations a fused kernel does in registers.
1. **(derive) The compute-bound batch with dequantization.** With $b\_w = 0.64$ and two extra dequantization operations per weight, write intensity as $2b/b\_w + 2$; solve for batch at ridge 20 (about five) and compare with the GPU's 165.
