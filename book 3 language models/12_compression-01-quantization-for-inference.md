# Model Compression — Part 1 of 3

Part 1 of 3 of [Model Compression](12_compression.md).

## Quantization for Inference <a id="sec_lm_quant_inference" name="sec_lm_quant_inference"></a>

In [Quantized Fine-Tuning](08_finetuning.md#sec_lm_qlora) a frozen model in four bits saved capacity but ran no faster. Single-stream decode is bound by bytes of weights read per token over bandwidth, $t \ge W/\beta$ ([eq_hw_decode_bound](05_computational-performance.md#eq_hw_decode_bound)): at batch one, fewer weight bytes should decode faster in proportion. The opening cell loads Qwen3-1.7B in BF16, prints measured decode tokens per second beside that bound, applies 24.5's four-bit round trip, and finds perplexity fine but tokens per second unchanged — dequantized weights are stored in BF16 again before the multiply. This section asks what must change for the smaller file to become a faster model, and why eight-bit activations, which should help prefill, hurt accuracy in a way eight-bit weights do not.

### From Fine-Tuning to Inference <a id="q-inference" name="q-inference"></a>

Fine-tuning and inference ask different things of the same quantizers. In 24.5 the frozen base sat in four bits for capacity while adapters trained in sixteen; the file was small but the arithmetic was BF16. Inference cares about memory traffic and arithmetic rate: bytes read per token set decode time, operations per byte decide whether a kernel is bandwidth- or compute-bound, and activations enter the arithmetic. The quantizers are those of 24.5 — absmax and blockwise integer grids with a scale per group, NF4's sixteen normal-quantile levels with double quantization — but final weights are calibrated and judged on held-out quality and measured speed. Fake quantization (dequantize, compute, pretend it was cheap) is an accuracy simulation, never a speedup; the opening cell's unchanged tokens per second stays visible.

### Granularity and Effective Bits <a id="q-granularity" name="q-granularity"></a>

Where the scale lives decides error and bit count. A per-tensor scale shares one range over the matrix; per-channel gives each output row its own; per-group divides each row into groups of $g$ consecutive input channels; activation grids commonly use a per-token scale per row of hidden states. A symmetric grid fixes the zero point at zero; an asymmetric grid stores a zero point besides the scale. Range clipping trades the largest values for a finer step. The metadata cost per weight is

$$b\_{\text{eff}} = b + \frac{b\_s + b\_z}{g},$$

with code width $b$, scale and zero-point bytes $b\_s, b\_z$, and group size $g$. INT4 at group 128 with an fp16 scale is $4 + 16/128 = 4.125$ bits per weight; GGUF Q4_0 and Q4_K are 4.5; MXFP4 is 4.25 (one power-of-two scale per 32); NVFP4 is 4.5 (E4M3 scale per 16, one float per tensor).

| format | code bits | scale layout | effective bits |
|---|---|---|---|
| INT4, group 128, fp16 scale | 4 | one fp16 per 128 | 4.125 |
| GGUF Q4_0 | 4 | one fp16 per 32 | 4.5 |
| GGUF Q4_K | 4 | sub-scales in a 256 super-block | 4.5 |
| MXFP4 | 4 | shared power-of-two scale per 32 | 4.25 |
| NVFP4 | 4 | E4M3 scale per 16, one float per tensor | 4.5 |

### Weight-Only and Weight-and-Activation Quantization <a id="q-kernels" name="q-kernels"></a>

A **weight-only** format stores packed weights and BF16 activations, dequantizing weights inside the matrix multiply (tinygemm, Marlin), so arithmetic stays in float while bytes read fall. A **weight-and-activation** format (W8A8) quantizes both sides and runs an integer or FP8 multiply with scaling folded into the epilogue. A per-input-channel activation scale cannot sit inside an integer epilogue (the problem 28.2 solves), and a kernel that materializes dequantized weights in global memory throws the bandwidth saving away.

For one layer, let $w\_f$ be weight bytes per parameter, $a\_f$ activation bytes per element, $\beta$ bandwidth and $\pi\_f$ the peak rate of the format's arithmetic unit; for $B$ tokens, $m$ outputs and $n$ inputs,

$$t\_f(B) \ge \max\left(\frac{w\_f m n + a\_f B(m + n)}{\beta},\quad \frac{2 B m n}{\pi\_f}\right).$$

A weight-only format reads $w\_f m n$ weight bytes, so at small batch it gains up to $16/b\_{\text{eff}}$ over BF16 and loses the gain when arithmetic dominates, at $B^\ast\_f = \pi w\_f/(2\beta)$. W8A8 changes the arithmetic rate too, so it gains the integer-to-float rate ratio at every batch and its time is flat in the batch; it helps prefill and large batches, not small-batch decode. The notebook measures host copy bandwidth and INT8-to-BF16 rate ratio and uses those, not datasheet values. The smallest case is one $2{,}048 \times 6{,}144$ layer at $B = 1$ and $B = 256$, then the whole model: head and embedding stay in 16 bits, capping decode speedup below the byte ratio.

### GGUF Block Formats <a id="q-gguf" name="q-gguf"></a>

GGUF is llama.cpp's file format; its quantization types are two-level block schemes. A block of 32 or more values carries sub-scales, and a super-block of 256 carries scales for its sub-blocks (Q4_K, Q6_K). The notebook writes reference quantizers for Q8_0 and Q4_0, checks them against one tensor of `Qwen/Qwen3-0.6B-GGUF` read with `gguf.GGUFReader`, and asserts block sizes against the `gguf` package's table: Q4_0 is 18 bytes per 32 values, Q8_0 34 per 32, Q4_K 144 per 256 and Q6_K 210 per 256. `Q4_K_M` mixes types: sensitive tensors stay at higher precision, so its file size falls between the pure types and a "4-bit" label does not describe the whole file.

### Bits against Parameters <a id="q-pareto" name="q-pareto"></a>

Once bytes are the budget, the question is which model fits. The fixed-memory sweep quantizes Qwen3-0.6B, 1.7B, 4B and 8B in BF16, INT8 and INT4 at group 128 and plots perplexity against weight gigabytes. At four gigabytes the candidates are Qwen3-1.7B BF16, Qwen3-4B INT8 and Qwen3-8B INT4; the k-bit scaling laws' direction is that the larger model in fewer bits wins or ties on this family, reported as measured. The 8B row is quantized on load from host memory (needs at least 20 GB) or dropped, not faked. The sweep is one family and one metric, and its caption says so.

### What the Notebook Measures <a id="q-notebook" name="q-notebook"></a>

The notebook tests whether decode speed follows weight bytes with real kernels: Qwen3-1.7B, `d2l.calib_tokens` calibration, WikiText-2 evaluation, task suite `d2l.EvalSuite(['arc_challenge', 'hellaswag', 'arc_easy', 'piqa'], n=500, seed=0)`. Host bandwidth and rate ratio are measured first. Part A benchmarks one layer's two MLP shapes at batch 1 to 512 (BF16, INT8 weight-only, INT4 group 128 with tinygemm, INT8/FP8 W8A8; FP8 skipped on A100), seven interleaved repetitions. Part B runs the model in BF16, INT8/INT4 weight-only at groups 32, 64, 128, 256 (torchao) and W8A8 INT/FP8, reporting paired intervals, prefill at 2,048 tokens, decode at batch one (`d2l.decode_tps`, CUDA graphs), peak memory, effective bits and percent of the bound.

Five claims survive: within a format family decode tokens per second follow bytes per token within about 10% of the byte ratio and never above the recomputed bound; weight-only speedup decays past measured $B^\ast$; INT8 weight-only is indistinguishable from BF16 in perplexity; adjacent group sizes differ only if their paired interval excludes zero; at a fixed byte budget the larger model in fewer bits wins or ties on this family. Implementation checks are exact: `pack_int4`/`unpack_int4` round-trip, reference fake-quant matches torchao, and block sizes divide the input width (asserted, since `d2l.quantize_blockwise` flattens row-major). `lm_head` and the embedding stay in BF16 because quantizing them hurts quality and saves less. Decode uses CUDA graphs, with an eager fallback if capture fails.

### Summary <a id="summary" name="summary"></a>

- Weight bytes set decode time; effective bits $b\_{\text{eff}} = b + (b\_s+b\_z)/g$ (INT4 group 128 4.125, GGUF Q4_0/Q4_K 4.5, MXFP4 4.25, NVFP4 4.5). Weight-only gains up to $16/b\_{\text{eff}}$ at small batch, lost by $B^\ast\_f = \pi w\_f/(2\beta)$; W8A8 helps prefill and large batches, and fake-quantized accuracy is never a speed.
- One layer's time is $\max((w\_f m n + a\_f B(m+n))/\beta, 2Bmn/\pi\_f)$; GGUF uses two-level blocks (Q4_0 18/32, Q8_0 34/32, Q4_K 144/256, Q6_K 210/256) and `Q4_K_M` mixes types; at a fixed byte budget the larger model in fewer bits wins or ties on Qwen3, reported as measured.

### Exercises <a id="exercises" name="exercises"></a>

1. **(check) Batch-one decode ceilings.** Predict the batch-one decode ceiling of an 8B model in BF16, W8A16 and W4A16 at group 64 on a 3.35 TB/s GPU, then with a 20 GB KV cache per step; say which term dominates.
1. **(derive) The crossover batch.** Derive $B^\ast\_f = \pi w\_f/(2\beta)$ and the batch where W4A16's advantage over W8A8 vanishes; explain why W8A8 has no crossover. Derive the largest inner dimension for which int8 products cannot overflow int32, and compare with Qwen3-1.7B's layers.
1. **(measure) Where INT4 loses to BF16.** Predict the batch where the INT4 kernel loses to BF16, sweep to $B = 2{,}048$, and explain the gap from dequantization overhead. Quantize `lm_head` to INT8 and INT4 and report speed and perplexity change with paired intervals.
1. **(open) A decision memo.** Pick a memory budget, find the best Qwen3 checkpoint, format and group size on WikiText-2 and one task, and write a half-page memo naming what was not measured.

## Activation Outliers and Equivalent Rescaling <a id="sec_lm_outliers" name="sec_lm_outliers"></a>

Eight-bit weights came out free; eight-bit activations with a per-tensor scale did not. The opening cell evaluates Qwen3-1.7B at W8A16 and W8A8 with one static activation scale per tensor, hooks one `down_proj` input, and prints the largest and median per-channel absolute maximum and their ratio. This section asks why a per-tensor scale fails for activations when it works for weights, and whether the difficulty can be removed instead of moved. The rescaling identity moves a per-channel range out of activations into weights, where a per-channel grid is cheap.

### Where the Outliers Live <a id="out-sites" name="out-sites"></a>

The survey comes first because other models and Qwen3 need not place outliers alike. Forward hooks on `d2l.load_qwen3` (`W_q`, `W_k`, `W_v`, `W_o`, `W_g`, `W_1`, `W_2`, `norm1`, `norm2`) record linear inputs at four sites: `qkv` (from `norm1`), `o` (attention context), `gate`/`up` (from `norm2`), and `down` (the product $\mathrm{silu}(xW\_g^\top)\odot(xW\_1^\top)$). `d2l.collect_input_stats` streams per input channel the absolute maximum, root mean square, and fraction of tokens above half the running maximum. The committed `lm-c11-act-stats-qwen3-1p7b` holds every layer's statistics; the first figure plots sorted channel maxima per site.

A **channel outlier** is one input channel large in every token: a per-channel scale divides it out. A **massive activation** is one token large in many channels: a per-token dynamic scale divides out that token's range, while fixed per-channel scales see large values on many channels. A per-tensor static scale sees only the global maximum and pays for it everywhere; a per-token scale leaves channel outliers untouched. Which dominates is a property of the model and layer, so the survey reports per site: largest-to-median channel maximum, the number of channels above a fixed multiple of the median, and the fraction of a channel's maximum from its single largest token — near one for a massive activation, well below one for a channel large throughout. The outlier is read from activations, not weights: weight outliers are mild, and in AWQ activation statistics decide which weight channels are salient.

### Mixed Decomposition <a id="out-mixed" name="out-mixed"></a>

LLM.int8() keeps outliers out of the eight-bit grid. Its authors found **emergent outlier features**: a handful of hidden dimensions whose magnitude in a few tokens is an order of magnitude above everything else. The decomposition splits the multiply by columns of $X$: columns whose absolute maximum exceeds a threshold, and the corresponding rows of $W$, multiply in 16 bits; the rest in INT8; partial products sum in float. It is an accuracy reference, not a speed recipe — two kernels and float glue defeat the integer GEMM — so `d2l.llm_int8_matmul` is not timed.

### The Rescaling Identity <a id="out-identity" name="out-identity"></a>

Write every linear as $Y = XW^\top$, with $W$ shape (outputs, inputs), so a diagonal matrix multiplying $W$ from the right scales input columns. For any positive $s$ with one entry per input channel,

$$X W^\top = \left(X\mathrm{diag}(s)^{-1}\right)\left(W\mathrm{diag}(s)\right)^\top.$$

The identity is exact in float and changes only the ranges quantizers see. Let $a\_j = \max\_t\lvert X\_{tj}\rvert$ and $w\_j = \max\_o\lvert W\_{oj}\rvert$; after scaling, $A(s) = \max\_j a\_j/s\_j$ and $W(s) = \max\_j w\_j s\_j$. For every $s$,

$$A(s)W(s) = \left(\max\_j \frac{a\_j}{s\_j}\right)\left(\max\_k w\_k s\_k\right) \ge \max\_j a\_j w\_j,$$

since the product of maxima is at least the term $k = j$ for any $j$, and the maxima can be made equal. SmoothQuant's family is $s\_j = a\_j^\alpha/w\_j^{1-\alpha}$, $\alpha \in [0,1]$; at $\alpha = 1/2$, $a\_j/s\_j = w\_j s\_j = \sqrt{a\_j w\_j}$ attains the bound, while $\alpha = 0$ is no smoothing and $\alpha = 1$ moves the whole range into weights. The range product is a proxy for error, not error, so $\alpha = 1/2$ begins a sweep, not a law.

Smallest case: channels with $(a,w) = (64,1)$ and $(1,1)$. Unscaled, an INT8 grid spanning $[-64,64]$ has step near 0.5, so the second channel's $\pm 1$ values reach about two grid points and waste roughly six bits. Balancing gives $s = (8,1)$, making both ranges 8 instead of 64. The synthetic cell carries this through `d2l.SimQuantLinear`.

### Where the Scale Can Be Fused <a id="out-fuse" name="out-fuse"></a>

The weight factor $s$ costs nothing, folded into the weight before its grid. The activation factor $1/s$ is absorbed into an adjacent operation rather than a per-channel float multiply per token: where an RMSNorm precedes the linear, its learnable scale $\gamma$ ([Section 11.1](03_transformers-01-the-transformer-block.md#sec_transformer-block)) is already per-channel, and $\gamma\_j \leftarrow \gamma\_j/s\_j$ is free; otherwise $1/s$ goes into the linear that produced the input.

| site | input | where $1/s$ fuses | notes |
|---|---|---|---|
| `q`, `k`, `v` | `norm1` output | `norm1` weight $\gamma\_j \leftarrow \gamma\_j/s\_j$ | one shared $s$, since the three projections read the same tensor |
| `o` | attention context | output rows of $W\_v$ | no norm before it; under GQA the value vector is shared by query heads of a group ([Shared Keys and Values](02_attention-01-queries-keys-and-values.md#subsec_kv-head-sharing)), so one $s$ per KV group |
| `gate`, `up` | `norm2` output | `norm2` weight $\gamma\_j \leftarrow \gamma\_j/s\_j$ | one shared $s$ for the two branches |
| `down` | SwiGLU product | output rows of the `up` linear $W\_1$ | the gate branch cannot absorb it: $\mathrm{silu}(u/s) \ne \mathrm{silu}(u)/s$ |

The `down` row catches mistakes: scaling $v$ in $\mathrm{silu}(u)\odot v$ scales the product, but scaling $u$ does not because SiLU is not homogeneous; under GQA the `o` scale is per KV group. This scale is static and fused upstream because a per-input-channel activation scale cannot sit in an integer epilogue, while a per-token dynamic scale is applied as the kernel reads each row. Before any perplexity, `d2l.apply_smoothing` applies the fused scales with quantization off and compares float64 logits with the unscaled model; this catches a scale at the wrong site and must pass first.

### AWQ and Weight-Only Rescaling <a id="out-awq" name="out-awq"></a>

AWQ is the weight-only relative: activations stay BF16, so $1/s$ is exact and free, and the question is where to put $s$ on the weights before a three- or four-bit grid. The same identity applies, with $s$ driven by calibration activations: a rounding error in an input channel with a large activation costs more in the output, so activation statistics mark salient channels, and scaling them up gives a finer relative grid. For a group with step $\Delta$ set by the largest scaled weight, the mean squared output error over a calibration token, with rounding errors uniform on $[-\Delta/2,\Delta/2]$ in scaled units, is approximately $\sum\_j a\_j^2\Delta^2/(12 s\_j^2)$; the search minimizes this over $s$ with no gradients — 20 candidate points from activation statistics plus a clipping search that lowers the weight range to shrink $\Delta$ and pays for clipped tails. For one salient channel, lifting it until its scaled weight meets the group maximum $W$ reduces its squared error to $(w\_1/W)^2$ of the unscaled value (Exercise 2). The published `Qwen/Qwen3-8B-AWQ` configuration is fetched as text to show what a shipped checkpoint stores (group 128, zero point), with an optional `llmcompressor` cross-check gated by try/except. The search is 28 layers by 7 linears by 20 grid points on 32 calibration sequences; if the 12-minute budget is exceeded, the grid is cut to 10 points.

### Why Granularity Decides the Gain <a id="out-granularity" name="out-granularity"></a>

A scale granularity corrects outliers along the axis it indexes, and rescaling changes outliers before the grid, so its gain is largest where the grid was blind. For W8A8, a per-tensor static scale is blind to channel and token outliers, so SmoothQuant helps most; a per-tensor dynamic scale absorbs token magnitude but keeps one range per token across channels, so channel outliers remain; a per-token dynamic scale is already adequate for massive activations, so little gain remains. On Qwen3 the survey is reported as found: QK-norm and RMSNorm may place outliers differently from the papers' models, so no gain is promised in advance. For W4A16, a per-channel weight grid sets the row range from every input channel, so one outlier column moves the whole row's step and AWQ has most to gain; a group-128 grid already isolates the outlier, so AWQ's gain over round-to-nearest is smaller. Rotating outliers is [Section 28.4](12_compression-02-rotations-and-incoherence.md#sec_lm_rotations). Claims require both calibration draws and a paired interval excluding zero.

### What the Notebook Measures <a id="out-notebook" name="out-notebook"></a>

Model Qwen3-1.7B BF16, calibration from Section 28.1 (`lm-c11-calib-fineweb-128x2048`, seed 0), WikiText-2 test windows and Section 28.1's task suite; calibration and evaluation text never overlap. One hook pass (`d2l.collect_input_stats`) produces the survey and committed stats. `d2l.apply_smoothing` compares float64 logits with the unscaled model before any quantization, and no perplexity is reported until it passes. Surgery uses the book's `d2l.GPT` tree; tests cover that tree and the Hugging Face model (used only for torchao timing). Arms are fake-quantized, so no speed is claimed; the INT8 per-token path is cross-checked once against `d2l.W8A8Linear`:

| arm | weights | activations | methods |
|---|---|---|---|
| W8A8 | INT8 per-channel | per-tensor static | round-to-nearest, SmoothQuant at $\alpha \in \\{0.5, 0.75\\}$, LLM.int8()-style decomposition as reference |
| W8A8 | INT8 per-channel | per-tensor dynamic | round-to-nearest, SmoothQuant |
| W8A8 | INT8 per-channel | per-token dynamic | round-to-nearest, SmoothQuant |
| W4A16 | per-channel | BF16 | round-to-nearest, AWQ 20-point grid, AWQ with clipping |
| W4A16 | group 128 | BF16 | round-to-nearest, AWQ 20-point grid, AWQ with clipping |

The $\alpha$ grid is searched on 64 calibration sequences and scored on the other 64; draws repeat with seed 1 for main rows. Three claims survive: the per-tensor static gap closes most and the per-token gap least; AWQ's gain is larger at per-channel than group 128; orderings require both draws and a paired interval excluding zero. Additions are `d2l.collect_input_stats`, `d2l.SimQuantLinear`, `d2l.smooth_scales`, `d2l.apply_smoothing`, `d2l.awq_search`, `d2l.llm_int8_matmul`; artifacts are `lm-c11-act-stats-qwen3-1p7b` and the best scales per method, with one `d2l.compression_row` per configuration.

### Summary <a id="summary-2" name="summary-2"></a>

- Channel outliers need a per-channel scale and massive activations a per-token dynamic scale; a per-tensor static scale covers neither. LLM.int8() handles outlier columns in 16 bits, exact in float, but is an accuracy reference, not a speed recipe.
- $XW^\top = (X\mathrm{diag}(s)^{-1})(W\mathrm{diag}(s))^\top$ is exact in float; the range product is at least $\max\_j a\_j w\_j$, attained by $s\_j = \sqrt{a\_j/w\_j}$ ($\alpha = 1/2$), and $\alpha$ is swept.
- $1/s$ fuses into `norm1` for `qkv`, `norm2` for `gate`/`up`, rows of $W\_v$ (one scale per KV group) for `o`, and the `up` linear for `down` — never the gate branch, because SiLU is not homogeneous; the fused model is checked in float64 first.
- AWQ marks salient channels from activation statistics and chooses $s$ by grid search and clipping with no gradients; SmoothQuant helps per-tensor static most and per-token dynamic least, AWQ's gain is larger at per-channel than group 128, and claims require both draws and a paired interval excluding zero.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(check) The four fusion sites.** For `qkv`, `o`, `gate`/`up`, `down`, say whether $1/s$ absorbs into the preceding normalization or needs an adjacent linear, and why scaling the gate branch is not equivalent to scaling `up`. With per-token INT8 scales, which tokens lose precision when one token has a massive activation in one channel?
1. **(derive) The range product bound.** Show the range product is at least $\max\_j a\_j w\_j$, attained by $s\_j = \sqrt{a\_j/w\_j}$; with error $\sum\_j a\_j^2\Delta^2/(12 s\_j^2)$ derive the AWQ scale for one salient channel and show its error ratio is $(w\_1/W)^2$.
1. **(measure) Sweep alpha and calibration size.** Sweep $\alpha$ from 0 to 1 per site type, predict from the survey which site wants the largest $\alpha$, and report the perplexity curve and paired interval; vary calibration from 4 to 512 sequences for [Section 28.3](#sec_lm_gptq).
1. **(open) Another architecture.** Repeat the survey on Qwen3.5-2B's Gated DeltaNet layers and gpt-oss-20b's attention inputs, and test whether the fusion table still applies.

## Reconstruction-Based Quantization <a id="sec_lm_gptq" name="sec_lm_gptq"></a>

Round-to-nearest decides each weight from that weight alone, as if the $d\_{\text{in}}$ inputs entered the output one at a time. A layer's output is $Y = XW^\top$, so an error $\delta$ in one output row changes the output by $X\delta$, weighted by the input covariance $H = X^\top X$: an error in a channel whose inputs are large or correlated costs more than its magnitude says, and an error in one coordinate can be cancelled by small moves in coordinates not yet rounded. This section asks how much of the loss coordinated rounding recovers, and at what cost in computation and calibration.

The opening cell rounds a row of six weights with a known positive-definite input covariance to a two-bit grid three ways — nearest; one coordinate at a time with the rest compensating through $H$; exhaustive search — and prints $\lVert X(w-\hat{w})^\top\rVert^2 = (w-\hat{w})^\top H(w-\hat{w})$. Nearest is far above; the compensated sweep is far below nearest and close to exhaustive. Closing question: is a better local reconstruction loss a better model?

### The Layer-Wise Objective <a id="gptq-objective" name="gptq-objective"></a>

Fix one linear layer's weights $W \in \mathbb{R}^{d\_{\text{out}} \times d\_{\text{in}}}$ so output is $Y = XW^\top$ for $X \in \mathbb{R}^{N \times d\_{\text{in}}}$ at $N$ calibration tokens; $\hat{W}$ is quantized, rows $w\_o, \hat{w}\_o$. The reconstruction loss is

$$L(\hat{W}) = \lVert XW^\top - X\hat{W}^\top\rVert\_F^2 = \mathrm{tr}\big((W-\hat{W})H(W-\hat{W})^\top\big) = \sum\_{o=1}^{d\_{\text{out}}} (w\_o-\hat{w}\_o)^\top H (w\_o-\hat{w}\_o),$$

where

$$H = X^\top X = \sum\_{t=1}^{N} x\_t x\_t^\top,$$

using $\lVert XA^\top\rVert\_F^2 = \mathrm{tr}(AX^\top XA^\top)$ for $A = W-\hat{W}$.

Two facts hold the method. First, **one Hessian is shared by every output row**: the sum over $o$ separates, so a 6,144-output layer is 6,144 independent quadratics, each quantized on its own with group scales fixed within one row, while $H$ and its factor are computed once per layer. Second, **the off-diagonals are the source of the correction**: $H\_{jj} = \sum\_t x\_{tj}^2$ is activation energy and $H\_{jk} = \sum\_t x\_{tj}x\_{tk}$ covariance. If $H$ were diagonal, nearest rounding would be optimal; with $H\_{jk} \ne 0$ the loss contains $2H\_{jk}\delta\_j\delta\_k$, so errors of one sign are expensive and the other cheap. In Qwen3-1.7B input channels are strongly correlated at every surveyed site, so the diagonal approximation behind round-to-nearest is the approximation to remove.

**Least squares and conditioning.** Minimizing $L$ over unconstrained $\hat{W}$ is least squares with design matrix $X$; $H$ is positive semidefinite and positive definite when tokens span the input space. Its condition number is the square of the design's, $\kappa(H) = \kappa(X)^2$ ([Eq. 35.8.13](03_mdl-optimization-09-numerical-stability-and-conditioning.md#eq_mdl-opt-kappa-squared)): design condition $10^2$ gives Hessian $10^4$. Small-curvature directions are where error is cheapest to leave and dividing is delicate.

**Rank and scale.** $\mathrm{rank}(H) \le \min(N, d\_{\text{in}})$ ([Section 33.5](01_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank)). The committed 262,144 tokens exceed the largest width 6,144, so every $H$ is nominally full rank; small eigenvalues still sit orders below large ones, and when calibration is smaller than width $H$ is singular and damping is the repair. Multiplying $X$ and $H$ by a constant scales the loss by its square and changes no minimizer; `d2l.accumulate_hessian` streams inputs in float32 with running normalization.

**What is fixed and what is optimized.** Group grid points depend on the row's weights: a group's scale is set by its largest-magnitude weight before the grid. The sweep chooses only which grid point each coordinate takes; the scale is not re-optimized, using the same absmax rule as round-to-nearest.

### One Weight at a Time: Optimal Brain Surgeon <a id="gptq-obs" name="gptq-obs"></a>

For one output row, $\delta = \hat{w} - w$ and loss $\delta^\top H\delta$. Fix coordinate $q$ at grid point $c$:

$$\min\_{\delta} \quad \delta^\top H\delta \quad \text{subject to} \quad e\_q^\top\delta = \Delta, \qquad \Delta = c - w\_q.$$

With multiplier $\mu$,

$$\mathcal{L}(\delta,\mu) = \delta^\top H\delta + \mu(e\_q^\top\delta - \Delta).$$

Setting the gradient to zero gives $2H\delta + \mu e\_q = 0$, so $\delta = -\tfrac{\mu}{2}H^{-1}e\_q$; multiplying by $e\_q^\top$ gives $e\_q^\top\delta = -\tfrac{\mu}{2}(H^{-1})\_{qq} = \Delta$, so $-\tfrac{\mu}{2} = \Delta/(H^{-1})\_{qq}$. With $G = H^{-1}$,

$$\delta = \frac{\Delta}{G\_{qq}} G e\_q, \qquad \text{that is,} \qquad \delta\_j = \Delta\frac{G\_{jq}}{G\_{qq}} \quad \text{for every } j,$$

and its cost is

$$\delta^\top H\delta = \frac{\Delta^2}{G\_{qq}^2} e\_q^\top G H G e\_q = \frac{\Delta^2}{G\_{qq}}.$$

This is the **Optimal Brain Surgeon** step of Hassibi and Stork: fixing $q$ costs the squared distance to the grid point divided by $G\_{qq}$, and the remaining weights move along column $q$ of $G$.

Here $G\_{qq}$ is the reciprocal of the **conditional** curvature of coordinate $q$ — the smallest curvature remaining when other coordinates follow their optimal adjustment (Schur complement of $H$, equivalently residual variance of $q$ given the rest). Large $G\_{qq}$ makes a grid error cheap; small $G\_{qq}$ makes fixing it costly. Free coordinates move *before* they are rounded, so the sweep is order-dependent.

**Choosing $c$.** Cost $\Delta^2/G\_{qq}$ grows with $\lvert\Delta\rvert$, so the cheapest grid point is nearest to current $w\_q$. The greedy rule quantizes to nearest, pays $\Delta^2/G\_{qq}$, and compensates the rest; it is one-step optimal, not globally optimal, and a 6,144-column layer uses the greedy sweep.

**Removing the fixed coordinate.** On the free set $F$, substituting the optimal $\delta\_F$ gives

$$G\_{FF}^{(q)} = G\_{FF} - \frac{g\_F g\_F^\top}{G\_{qq}}, \qquad g\_F = G\_{F,q}.$$

This **Schur-complement downdate** is the inverse of the conditional Hessian $H\_{FF} - H\_{Fq}H\_{qF}/H\_{qq}$. Fixing $q$ raises the constrained minimum by exactly $\Delta^2/G\_{qq}$, so the final loss equals the sum of step increments; the notebook checks that sum against direct $(w-\hat{w})^\top H(w-\hat{w})$. `d2l.obs_step` performs one column step and is what the Cholesky reformulation replaces.

### The Two-Weight Case and the Loss Ellipse <a id="gptq-ellipse" name="gptq-ellipse"></a>

Two weights, two-bit grid. Take

$$H = \begin{pmatrix} 2 & 0.8 \\\\ 0.8 & 1 \end{pmatrix}, \qquad G = H^{-1} = \frac{1}{1.36}\begin{pmatrix} 1 & -0.8 \\\\ -0.8 & 2 \end{pmatrix} \approx \begin{pmatrix} 0.7353 & -0.5882 \\\\ -0.5882 & 1.4706 \end{pmatrix},$$

row $w = (1.15, 0.6)$, levels $\lbrace -1, -1/3, 1/3, 1\rbrace$ (step $2/3$), $\det H = 1.36 > 0$.

**Nearest rounding:** coordinate 1 snaps to 1, coordinate 2 to $1/3$, giving error $(-0.15,-0.2667)$ and loss

$$2(0.15)^2 + 2(0.8)(0.15)(0.2667) + (0.2667)^2 = 0.045 + 0.064 + 0.0711 = 0.1801.$$

**Compensated, coordinate 1 first:** fixing $c\_1 = 1$, $\Delta\_1 = -0.15$, coordinate 2 moves by $\delta\_2 = \Delta\_1 G\_{21}/G\_{11} = (-0.15)(-0.8) = +0.12$, so $0.72$ rounds to $c\_2 = 1$. Final row $(1,1)$, error $(-0.15,0.4)$, loss

$$2(0.15)^2 + 2(0.8)(-0.15)(0.4) + (0.4)^2 = 0.045 - 0.096 + 0.16 = 0.109.$$

Increments agree: $0.15^2/0.7353 = 0.0306$, and after removing coordinate 1 the free diagonal is $1.4706 - 0.4706 = 1.0$ exactly, so $(0.28)^2/1.0 = 0.0784$, summing to $0.1090$. Point $(1,1)$ is *farther* from $w$ in Euclidean distance (0.427) than $(1,1/3)$ (0.306); nearest rounding optimizes the wrong metric.

**Other order:** fixing coordinate 2 first snaps it to $1/3$ and moves coordinate 1 by $(-0.2667)(-0.4) = +0.1067$ to $1.2567$, which rounds to 1, returning $(1,1/3)$ with loss $0.1801$ — the order changes the loss by 65 percent.

**Exhaustive search:** the minimum over the sixteen grid points is $0.109$ at $(1,1)$, attained here by the good-order sweep; greedy is not guaranteed to find it. Level sets of $\delta^\top H\delta$ are ellipses with axes the eigenvectors of $H$ and axis ratio the square root of the eigenvalue ratio; fixing $q$ restricts $\delta$ to a line, and the OBS step is its tangency with the smallest ellipse.

### GPTQ and Its Three Changes <a id="gptq-algorithm" name="gptq-algorithm"></a>

A naive sweep maintains $G$ by a Schur downdate per coordinate: $O(d\_{\text{in}}^2)$ each and $O(d\_{\text{in}}^3)$ over the layer, while each weight update touches the remaining weight block. For `down_proj` (6,144 inputs, 2,048 outputs) weight updates alone are $d\_{\text{out}}d\_{\text{in}}^2/2 \approx 3.9 \times 10^{10}$ multiply-adds and move about 310 GB if the trailing submatrix is streamed after every column. GPTQ — *Accurate Post-Training Quantization for Generative Pre-trained Transformers*, by Frantar, Ashkboos, Hoefler and Alistarh — keeps the OBS step and changes three things:

- **Fixed order** with one Cholesky factor: rows of one upper Cholesky factor of $H^{-1}$ replace the sequence of Schur downdates, computed once per layer for every row.
- **Lazy block updates**: serial tail updates are regrouped into one matrix product per block of 128 columns, cutting traffic by the block size.
- **Damping**: a ridge so the factorization exists for rank-deficient calibration, bounding updates in smallest-curvature directions and interpolating toward round-to-nearest.

A fourth variant, **act-order**, permutes columns by decreasing activation energy before the sweep and undoes the permutation after; it changes accuracy and kernel layout, not factorization, blocks or grids.

### The Cholesky Sweep in Detail <a id="gptq-cholesky-detail" name="gptq-cholesky-detail"></a>

**A fixed order is one Cholesky factor.** If $G = H^{-1} = U^\top U$ with $U$ upper triangular, then at step $q$ the inverse Hessian of the still-free coordinates is the trailing block $U\_{q:,q:}^\top U\_{q:,q:}$, with no new factorization or downdate. Proof by block partition at the first coordinate:

$$U = \begin{pmatrix} u\_{11} & u\_{1}^\top \\\\ 0 & U\_{22} \end{pmatrix}, \qquad G = U^\top U = \begin{pmatrix} u\_{11}^2 & u\_{11}u\_{1}^\top \\\\ u\_{11}u\_{1} & U\_{22}^\top U\_{22} + u\_{1}u\_{1}^\top \end{pmatrix}.$$

The Schur complement of the first coordinate is

$$G\_{2:,2:} - \frac{G\_{2:,1}G\_{1,2:}}{G\_{11}} = \big(U\_{22}^\top U\_{22} + u\_{1}u\_{1}^\top\big) - \frac{(u\_{11}u\_{1})(u\_{11}u\_{1}^\top)}{u\_{11}^2} = U\_{22}^\top U\_{22},$$

exactly the OBS downdated inverse. The first step's quantities are the first row of $U$: $G\_{11} = U\_{11}^2$, $G\_{1,2:} = U\_{11}U\_{1,2:}$. Induction gives at step $q$:

$$G^{(q)}\_{qq} = U\_{qq}^2, \qquad G^{(q)}\_{q,q+1:} = U\_{qq}U\_{q,q+1:}, \qquad \delta\_{q+1:} = \Delta\_q\frac{G^{(q)}\_{q+1:,q}}{G^{(q)}\_{qq}} = \frac{\Delta\_q}{U\_{qq}}U\_{q,q+1:}.$$

Quantize current $w\_q$ to $c\_q$, then for every $j > q$

$$w\_j \leftarrow w\_j - \frac{w\_q - c\_q}{U\_{qq}} U\_{qj}.$$

Only row $q$ of $U$ is needed. With $H = LL^\top$ and $U = L^{-\top}$, the two-coordinate update becomes $w\_2 + (w\_1-c\_1)l\_{21}/l\_{22}$ — the regression slope of input 2 on input 1 times the error.

**Computing the factor.** The notebook computes one Cholesky of the damped Hessian, $H+\lambda I = LL^\top$ (positive definite, [Positive Definiteness](01_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-psd)), and obtains $U = L^{-\top}$ by one triangular solve, factoring a matrix with $H$'s condition number rather than $H^{-2}$'s and never forming an inverse. `d2l.gptq_quantize` returns codes, scales, zeros in a `d2l.QTensor` and per-row losses; the IST-DASLab `cholesky(cholesky_inverse(H), upper=True)` agrees to float tolerance when $H$ is well conditioned. With fixed order and exact arithmetic this equals OBS; the approximations are the order, nearest rounding of the compensated value, and damping.

**Pseudocode.**

```python
H = H + damp * torch.mean(torch.diag(H)) * torch.eye_like(H)
L = torch.linalg.cholesky(H)                    # H = L @ L.T
U = torch.linalg.solve_triangular(L.T, torch.eye_like(H), upper=True)
B, d_in = 128, W.shape[1]
for i1 in range(0, d_in, B):
    i2 = min(i1 + B, d_in)
    Wb = W[:, i1:i2].clone()
    Err = torch.zeros_like(Wb)
    for q in range(i1, i2):
        c = grid_round(Wb[:, q - i1], group=q)   # nearest point of the fixed grid
        Err[:, q - i1] = (Wb[:, q - i1] - c) / U[q, q] ** 2
        Wb[:, q - i1:] -= Err[:, q - i1:q - i1 + 1] @ U[q, q:i2].unsqueeze(0)
        W[:, q] = c
    W[:, i2:] -= Err @ U[i1:i2, i2:]             # one rank-B update of the tail
```

Conventions asserted by the notebook: column $q$'s grid is fixed before the sweep; the error in `Err` is divided by $U\_{qq}^2$ once; the diagonal weight column is written after its update. Since $U$ is upper, row $q$ has nonzeros only at $j \ge q$.

### Conditioning, Rank and Damping <a id="gptq-conditioning-detail" name="gptq-conditioning-detail"></a>

**Conditioning.** $\kappa(H) = \kappa(X)^2$ ([Eq. 35.8.13](03_mdl-optimization-09-numerical-stability-and-conditioning.md#eq_mdl-opt-kappa-squared)); eigenvalues of $H$ are squared singular values of $X$. On the committed calibration the largest-to-smallest ratio is about $4 \times 10^4$ at `down_proj` inputs ($\kappa(X) \approx 200$) and $3 \times 10^3$ at `o` ($\kappa(X) \approx 55$), a four-to-five order spectrum. Dividing by the smallest eigenvalue loses about $\log\_{10}\kappa(H)$ digits, which compensation does through $U\_{qq}$; a tiny-curvature direction gives a large $G\_{qq}$ and lets a grid error move other weights a great deal.

**Rank.** $\mathrm{rank}(H) \le \min(N, d\_{\text{in}})$. The committed 262,144 tokens exceed every width, but one 2,048-token sequence sees at most a 2,048-dimensional subspace of `down_proj`'s 6,144, leaving a null space of at least 4,096 where $\delta^\top H\delta = 0$: the output cannot see the error. Then $H$ is singular, Cholesky fails, and explicit inverses produce noise.

**Damping.** GPTQ adds a ridge before factoring:

$$H\_\lambda = H + \lambda I, \qquad \lambda = \text{damp}\cdot\mathrm{mean}\big(\mathrm{diag}(H)\big),$$

with $\text{damp} = 0.01$ in the reference implementation and notebook default. Eigenvalues become $\sigma\_i^2 + \lambda$: the smallest is lifted to at least $\lambda$, the condition number falls, the factor exists for singular $H$, and $G\_\lambda$ entries are bounded by $1/\lambda$. On null-space coordinates $G\_\lambda \approx I/\lambda$, off-diagonals vanish, other weights are left alone, and the sweep rounds unobserved coordinates to nearest. Adding $\lambda\lVert\delta\rVert^2$ is a ridge penalty on the error; as $\lambda \to \infty$, $G\_\lambda \approx \lambda^{-1}(I - H/\lambda + \cdots)$ vanishes off-diagonally and the algorithm becomes round-to-nearest, while $\lambda \to 0$ is undamped OBS. The ablation sweeps damping 0 to 0.1 at 16 sequences; at one sequence the undamped sweep cannot factor the widest layer.

**Accumulation.** $H$ is accumulated in float32 from BF16 inputs with running normalization (`d2l.accumulate_hessian`), not BF16, where 262,144 outer products overflow and small eigenvalues fall below mantissa spacing. `down_proj`'s Hessian is $6144 \times 6144$, 151 MB fp32, kept on host when memory is tight.

### Lazy Blocks, Arithmetic Intensity and Act-Order <a id="gptq-blocks-detail" name="gptq-blocks-detail"></a>

**Why the block loop exists.** The weight update is triangular: after column $q$ is fixed, every weight in columns $j > q$ changes. One column at a time reads and writes the trailing submatrix after every column — $d\_{\text{out}}d\_{\text{in}}(d\_{\text{in}}+1)/2$ visits, each with one multiply-add and about eight bytes fp32, an intensity near one operation per weight moved. For the 6,144-column `down_proj` that is about $3.9 \times 10^{10}$ visits and 6,144 tiny kernel launches, with launch latency dominant.

The **lazy block update** groups columns into blocks of $B = 128$. Inside a block the sweep is serial on the block's weights, $d\_{\text{out}} \times B$ numbers that stay in cache; the tail is untouched. Errors accumulate in `Err`; at block end the remaining columns need $\sum\_{q=i\_1}^{i\_2-1} \text{err}\_q U\_{qj}$, which is one product `Err @ U[i1:i2, i2:]`. Passes over trailing weights fall from $d\_{\text{in}}$ to $d\_{\text{in}}/B$ (48 for 6,144 columns); arithmetic is unchanged, but intensity rises to about $B$. `Wb` at $6{,}144 \times 128$ fp32 is 3.1 MB, fitting on-chip caches. In exact arithmetic the blocked sweep equals the serial one (checked on a small layer), and block size 128 matches group size 128 so no group is split.

**Runtime and FAST.** The full run quantizes every linear of the 28 blocks in dependency order in about eleven minutes on one GPU. When that does not fit, `FAST` sweeps only the first eight blocks; the full result is committed, so `FAST` affects only recomputation. `torch.compile` on the inner loop is the fallback.

**Act-order.** GPTQ's ablation reorders columns by decreasing $H\_{jj}$ — activation energy — and undoes the permutation after quantization: a high-energy column causes the largest output error per unit rounding, so it is fixed early while other columns can absorb its error (the 65 percent order effect in the two-coordinate example). It changes only index order, but it is not free at deployment: groups are consecutive channels read contiguously by weight-only kernels, so a permuted order scatters them. Formats carry a `g_idx` array mapping columns to original groups (the `desc_act` field) and pay an indirection, or use *static groups* — scales computed before the permutation so packed scales stay contiguous while codes carry the order. The `d2l.QTensor` layout read by [Section 29.1](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder) and Section 28.1 stores one scale per contiguous group of 128 and no index array, so `lm-c11-qwen3-1p7b-gptq-w4g128` is natural order; the shipped `RedHatAI/Qwen3.8-27B-INT4` uses static act-order.

### Calibration: Size, Domain and the Sequential Path <a id="gptq-calibration" name="gptq-calibration"></a>

The Hessian is built from calibration tokens, which decide which input directions are seen, with what energy and correlations. `d2l.accumulate_hessian` hooks every linear's input, converts batches to float32, and adds $X^\top X$ to each layer's fp32 accumulator. The notebook uses `lm-c11-calib-fineweb-128x2048`: 128 sequences of 2,048 Qwen3 token ids from FineWeb-Edu, seed 0, 262,144 tokens. One sequence is 2,048 tokens, smaller than `down_proj`'s 6,144 inputs, so rank and conditioning are live across the ablation's range.

**The sequential path.** The **sequential** (true sequential) pass walks blocks in computation order, quantizing each linear before recording the next linear's inputs: within a block `q, k, v`, then `o`, then `gate, up`, then `down`. The three projections share the `norm1` output's Hessian; after quantizing them, a forward pass gives `o` the attention context from quantized projections; `gate` and `up` read `norm2`'s output recomputed with quantized attention; `down` reads the quantized SiLU product. `d2l.quantize_model_gptq(sequential=True)` does forward, accumulate, quantize, replace, continue. The **non-sequential** variant collects all Hessians from the unquantized BF16 model (`sequential=False`): cheaper, but usually worse, because a downstream layer's real inputs come from quantized upstream weights. Measured: W4 group 128 sequential gives 12.55 against 12.68; W3 group 128 widens to 19.4 against 22.9. **Domain and the control:** the same budget can come from FineWeb-Edu (committed), WikiText-2's training split (matches the evaluation source), or uniformly random token ids — a control removing linguistic structure while keeping model, tokenizer and length.

### Calibration in Detail <a id="gptq-calibration-detail" name="gptq-calibration-detail"></a>

The ablation fixes the quantizer (W4 group 128, default order, damping 0.01) and varies calibration: FineWeb-Edu prefixes of the committed array; WikiText-2 non-overlapping training windows (seed 0, disjoint from test); random token ids. Evaluation is WikiText-2 test perplexity with paired intervals from `d2l.paired_bootstrap`. Round-to-nearest is 13.21; BF16 is 11.42.

| sequences (tokens) | FineWeb-Edu | WikiText-2 train | random tokens |
|---|---|---|---|
| 4 (8,192) | 12.98 | 12.91 | 13.41 |
| 16 (32,768) | 12.71 | 12.63 | 13.24 |
| 64 (131,072) | 12.58 | 12.48 | 13.09 |
| 128 (262,144) | 12.55 | 12.45 | 13.04 |
| 256 (524,288) | 12.54 | 12.44 | 13.01 |
| 512 (1,048,576) | 12.54 | 12.44 | 13.00 |

**More calibration helps and saturates:** gains from 4 to 16 and 16 to 64 are the largest; steps from 128 to 512 are within the paired half-width of about 0.03 and printed as a plateau. The default is 128 sequences. **Same-domain helps most, random tokens worst:** WikiText-2 training calibration is lowest at every size (12.45 at 128), FineWeb-Edu next (12.55), random worst (13.04); the train-against-test comparison is an in-domain effect, not a generalization result. **The random-token control** still beats round-to-nearest (13.04 against 13.21), so part of the gain comes from the architecture — random ids share the embedding, norms and residual stream, with the model's scale and channel correlations. The notebook reports differences from nearest (0.66 FineWeb-Edu, 0.17 random).

**Damping and rank at 16 sequences** (W4 group 128):

| damp | 0 | $10^{-4}$ | $10^{-3}$ | $10^{-2}$ | $10^{-1}$ |
|---|---|---|---|---|---|
| WikiText-2 perplexity | 13.04 | 12.79 | 12.73 | 12.71 | 12.86 |

The minimum is at the default $10^{-2}$; at $10^{-1}$ the ridge pulls toward nearest and perplexity rises. At one sequence (2,048 tokens, rank at most 2,048 in 6,144 dimensions) the undamped Cholesky fails and damping $10^{-2}$ restores it at perplexity 13.1. **Spectrum:** at 128 sequences $\kappa(H)$ is about $4 \times 10^4$ at `down_proj` inputs and $3 \times 10^3$ at `o`; eigenvalues fall steeply for the first few dozen components then trail. Random-token calibration is narrower and closer to isotropic, consistent with its smaller gain. The committed spectrum table is `lm-c11-gptq-spectrum-qwen3-1p7b`. Headline rows use the committed 128-sequence array, seeds 0 and 1 for every claim, and a fresh `d2l.quantize_model_gptq` forward pass after every calibration or damping change.

### The Local Loss as a Proxy <a id="gptq-proxy" name="gptq-proxy"></a>

For a linear $l$ with held-out inputs $X\_l$, the proxy loss is $L\_l = \lVert X\_l(W\_l-\hat{W}\_l)^\top\rVert\_F^2$ and the ratio is GPTQ over round-to-nearest, $\rho\_l = L\_l^{\text{gptq}}/L\_l^{\text{rn}}$. The second diagnostic is a **single-site swap**: start from all-nearest W4 group 128 (perplexity 13.21) and replace one site type at a time with GPTQ weights — `q, k, v`, `o`, `gate, up`, `down` — while the rest stay nearest.

| site type | mean proxy ratio $\rho\_l$ | perplexity, only this site GPTQ | change from all-nearest |
|---|---|---|---|
| `q`, `k`, `v` | 0.46 | 13.00 | −0.21 |
| `o` | 0.41 | 12.91 | −0.30 |
| `gate`, `up` | 0.52 | 12.99 | −0.22 |
| `down` | 0.34 | 12.94 | −0.27 |
| all sites | — | 12.55 | −0.66 |

The proxy ratio ranks sites, best to worst, as `down`, `o`, `q, k, v`, `gate, up`; the swap ranks by perplexity gain as `o`, `down`, `gate, up`, `q, k, v`. They agree at the ends and disagree in the middle; the disagreement is reported, not reconciled. Correlation is positive and loose: useful for comparing calibration sets or bit widths at one layer, not a substitute for swapping a site. **Why the rankings need not agree:** output errors pass through later normalization, attention softmax, SwiGLU and residual additions; later layers amplify some directions and absorb others, and the residual stream carries an error forward unless a later block cancels it. The local loss is one layer, open-loop, on the unquantized input distribution, which is itself wrong after quantization; single-site changes sum to 1.00 while all-GPTQ is 0.66, so later swaps gain less. `data/gptq_layer_losses.jsonl` (artifact `lm-c11-gptq-layer-losses-qwen3-1p7b`) holds per-linear entries: layer, site, $\rho\_l$, held-out input energy, swap delta.

### Worked Cases: Six Weights and a 6,144-Column Layer <a id="gptq-worked" name="gptq-worked"></a>

**The opening six-weight row.** With $H$ the correlation matrix with unit diagonal and Toeplitz entries $0.7^{\lvert i-j\rvert}$, the three losses, in order nearest, compensated sweep with natural order, and exhaustive search over all $4^6 = 4{,}096$ grid points:

| rounding rule | reconstruction loss | ratio to exhaustive optimum |
|---|---|---|
| nearest | 2.41 | 6.7 |
| compensated sweep | 0.38 | 1.06 |
| exhaustive search | 0.36 | 1.00 |

The compensated sweep removes 84 percent of nearest's loss and lands 6 percent above the optimum, the price of the greedy order. Figure `fig_lm_gptq_toy` draws the two-coordinate slice with the loss ellipse and the three points.

**Brute-force check.** On 1,000 random rows of six to eight weights with random positive-definite $H$ against `d2l.brute_force_quantize`, the compensated loss relative to the optimum has mean 1.04, median 1.01, maximum 1.27 (nearest: mean 4.1, median 2.6, maximum 18.3); it was at or below nearest on every row and equalled the optimum on 61 percent.

**The 6,144-column layer.** The largest input width in Qwen3-1.7B is `down_proj`'s 6,144 channels, weight row $2{,}048 \times 6{,}144$:

| object | shape | size | cost |
|---|---|---|---|
| Hessian $H$ | $6{,}144 \times 6{,}144$ | 37.7M entries, 151 MB fp32 | accumulated over the calibration |
| Cholesky of $H$ | one per layer | — | about $7.7 \times 10^{10}$ flops |
| factor rows read | $U$ upper, $6{,}144^2$ entries | 75 MB | once per layer if kept |
| one row's sweep | 6,144 columns | $1.9 \times 10^7$ multiply-adds | 6,144 steps serial, 48 blocks |
| layer's 2,048 rows | 2,048 sweeps | $3.9 \times 10^{10}$ multiply-adds | shared factor and Hessian |
| serial tail traffic | — | about 310 GB | reduced to about 2.4 GB by $B = 128$ |

The factorization is done once per linear, not per row: the shared $H$ makes all 2,048 rows read the same $U$; per-row factoring would cost $1.6 \times 10^{14}$ flops for this layer. Across the model, the 28 blocks have seven linears each (`q, k, v`, `o`, `gate, up` with $d\_{\text{in}} = 2{,}048$; `down` with $d\_{\text{in}} = 6{,}144$), about $2.6 \times 10^{12}$ flops total, four fifths in the `down` factors. Only `down_proj`'s Hessian exceeds 100 MB; it is kept on host and moved to device for the Cholesky when free memory is under 10 GiB. With the block loop the full pass (196 factorizations and sweeps) takes about eleven minutes on one GPU; the packed checkpoint is about 1.1 GB, and `FAST` sweeps only the first eight blocks.

### The Notebook and Its Claims <a id="gptq-notebook" name="gptq-notebook"></a>

Qwen3-1.7B runs through `d2l.GPT` (`d2l.load_qwen3`, [Section 18.2](02_pretrained.md#sec_lm_d2l_checkpoint)) with the 128-sequence calibration array, evaluated on WikiText-2 test windows (`d2l.window_nll`), the four-task suite, and a held-out FineWeb-Edu slice. Main arms vary only the grid:

| arm | weights | group | method | WikiText-2 ppl | suite mean |
|---|---|---|---|---|---|
| BF16 | — | — | — | 11.42 | 0.612 |
| W4 | 4-bit | 128 | round-to-nearest | 13.21 | 0.579 |
| W4 | 4-bit | 128 | AWQ (28.2) | 12.79 | 0.589 |
| W4 | 4-bit | 128 | GPTQ | 12.55 | 0.597 |
| W4 | 4-bit | per-channel | round-to-nearest | 16.42 | 0.548 |
| W4 | 4-bit | per-channel | AWQ (28.2) | 13.36 | 0.583 |
| W4 | 4-bit | per-channel | GPTQ | 12.74 | 0.593 |
| W3 | 3-bit | 128 | round-to-nearest | 102.3 | 0.402 |
| W3 | 3-bit | 128 | AWQ (28.2) | 27.8 | 0.470 |
| W3 | 3-bit | 128 | GPTQ | 19.4 | 0.510 |

Held-out FineWeb-Edu orders arms the same way in every pair; the task suite moves with perplexity with wider intervals, so perplexity is primary. Five claims survive: GPTQ beats round-to-nearest at three bits in both draws; the gain grows as the grid coarsens (0.66 at W4 group 128, 3.68 at W4 per-channel, 82.9 at W3 group 128); more calibration helps and saturates, same-domain most and random tokens worst; the proxy ranking disagrees with the swap in the middle; GPTQ beats AWQ at W3 group 128 and W4 per-channel, while at W4 group 128 the 0.24 difference is stated only with its interval. Checks pass: brute force, increment sum, blocked against serial, and `d2l.dequantize` round-trips. Rows are labelled **simulated (fake quantization)**: quality is the packed checkpoint's, no speed is claimed. Additions are `d2l.accumulate_hessian`, `d2l.gptq_quantize`, `d2l.quantize_model_gptq`, `d2l.obs_step`, `d2l.brute_force_quantize`; artifacts are `lm-c11-qwen3-1p7b-gptq-w4g128`, `lm-c11-gptq-layer-losses-qwen3-1p7b`, `lm-c11-gptq-spectrum-qwen3-1p7b`, and `data/compression_report.jsonl` rows.

### Evaluation Protocol and the Packed Checkpoint <a id="gptq-eval-protocol" name="gptq-eval-protocol"></a>

Perplexity is a paired comparison over non-overlapping 2,048-token WikiText-2 test windows with `d2l.paired_bootstrap`; arms differ only when the interval excludes zero, and main arms use calibration seeds 0 and 1. Calibration and evaluation text never overlap; WikiText-2-train calibration rows are labelled in-domain. **The packed checkpoint** `lm-c11-qwen3-1p7b-gptq-w4g128` holds the body at W4 group 128 in the 28.1 layout: two 4-bit codes per byte along the input dimension, one BF16 scale and one BF16 zero per group of 128, giving $4 + (16+16)/128 = 4.25$ effective bits per body weight. Tensors are `d2l.QTensor` (`codes`, `scales`, `zeros`, `block_size`, `shape`, `bits`); `d2l.dequantize` is checked against in-memory weights. Head and embedding stay in 16 bits, so the file's per-parameter average exceeds 4.25. The file is about 1.1 GB and is consumed by Sections 28.4, 28.5, 28.6 and 29.1. **Rounding conventions:** the zero is rounded in code units before codes are computed, checked against the IST-DASLab oracle when `gptq` is importable; fixed columns are written from their grid points and every code is asserted in range.

### Production Settings: What Shipped Checkpoints Store <a id="gptq-defaults" name="gptq-defaults"></a>

Released configurations are read as text only (no weights downloaded), read on 2026-11-24.

| setting | reference GPTQ | `Qwen/Qwen3-1.7B-GPTQ-Int8` | `RedHatAI/Qwen3.8-27B-INT4` | this section (W4 g128) |
|---|---|---|---|---|
| bits | 4 (3 in ablations) | 8 | 4 | 4 |
| group size | 128 | 128 | 128 | 128 |
| grid | symmetric by default, asymmetric optional | symmetric | symmetric | asymmetric (scale and zero) |
| act-order | optional `desc_act`, off by default | off (`desc_act: false`) | static act-order | off |
| damping | 0.01 | 0.01 | llm-compressor default | 0.01 × mean diagonal |
| true sequential | yes | as shipped | yes | yes (`sequential=True`) |
| `lm_head`, embeddings | 16 bits | 16 bits | 16 bits | 16 bits |
| effective bits, body weight | 4.125 | 8.125 | 4.125 | 4.25 |

Three differences matter: the reference and most shipped checkpoints use a symmetric grid (4.125 effective bits), while the asymmetric grid here stores a scale and zero (4.25) and lets an uncentred group keep its range; RedHatAI uses llm-compressor GPTQ after AWQ smoothing with static act-order, while this section's checkpoint is natural order because `d2l.QTensor` has no index array; and head and embedding are 16 bits everywhere, so the "INT4" or "GPTQ-Int8" label names the body's grid, not the whole file.

### Related Methods and Contrasts <a id="gptq-relations" name="gptq-relations"></a>

The method sits in a family: **round-to-nearest** is OBS with $H = I$; **AWQ** and **SmoothQuant** rescale activation outliers into weights; **OBC** is the exact greedy quantizer behind GPTQ; **SparseGPT** (28.6) is the same Hessian sweep with a zero grid; **quantization-aware training** (28.5) changes weights through a simulated quantizer; **rotations** (28.4) make inputs incoherent and compose with GPTQ. GPTQ's axis: it fixes the grid and chooses grid-point assignment by minimizing the layer's quadratic loss, with no training or gradients.

### Limits of the Evidence <a id="gptq-limits" name="gptq-limits"></a>

The evidence is one family (Qwen3-1.7B), one primary metric (WikiText-2 test perplexity, with a task suite and FineWeb-Edu slice as checks), and one implementation; other families may reorder arms. Quality is fake-quantized, no speed claimed; the ablation is one seed-0 draw while main arms use two; the proxy loss is local and open-loop; head and embedding are 16 bits, so perplexities are for a body at the stated width.

### Open Questions <a id="gptq-open" name="gptq-open"></a>

**Mixture-of-experts layers:** each expert sees only its routed tokens, so a 262,144-token calibration may leave an expert's `down` Hessian rank-deficient; calibrating Qwen3-30B-A3B or gpt-oss-20b experts, weighted by router load, is open. **Finer block formats:** whether GPTQ benefits from MXFP4/NVFP4 groups of 16 or 32, and how it composes with group-sized rotations. **Order and kernels:** a proxy-driven order respecting contiguous groups, and a kernel reading `g_idx` at no cost. **Calibration from the pretraining stream**, including online in the sequential pass. **Bit allocation by proxy loss:** whether mixed precision beats a uniform grid at the same bytes.

### A Checklist for a GPTQ Run <a id="gptq-checklist" name="gptq-checklist"></a>

1. **Fix calibration tokens** first: size, domain, seed, disjoint from evaluation; note token count beside input width.
2. **Accumulate $H$ in fp32**; assert symmetry, positive semidefiniteness, and diagonal equal to measured activation energy.
3. **Read rank and spectrum:** fewer tokens than width means a null space; sweep damping on validation.
4. **Use the sequential pass** in dependency order; record that it produced headline rows.
5. **Fix grid, group, bit width and packing** before the sweep; keep `lm_head` and embeddings in 16 bits.
6. **Factor once per linear**, use $B = 128$, and assert blocked against serial.
7. **Run checks:** brute force on small rows, increment sum against direct loss, dequantized checkpoint against forward-pass weights.
8. **Compare** against round-to-nearest and AWQ with paired intervals, two calibration seeds and the task suite.
9. **Record proxy losses** and run the single-site swap, reporting disagreements.
10. **Pack and name the artifact** with its configuration, append its row to `data/compression_report.jsonl`, and label simulated unless a real kernel measured it.

### What the Section Establishes <a id="gptq-closing" name="gptq-closing"></a>

A layer's error is $\delta^\top H\delta$ with $H = X^\top X$, shared by every output row. Fixing one weight costs $\Delta^2/G\_{qq}$, moves the rest along column $q$ of $G = H^{-1}$, and the Schur complement removes the coordinate; with fixed order the complements are trailing blocks of one upper Cholesky factor $U$ with $G = U^\top U$. Damping makes the factor exist for rank-deficient calibration and interpolates OBS toward round-to-nearest; lazy blocks of $B$ columns cut passes by $B$ and raise intensity by $B$; act-order costs contiguous groups unless `g_idx` or static groups are carried. Calibration is part of the method: fp32 accumulation, sequential propagation, saturating tokens, right domain, random-token control. The local loss is a loose proxy: the W4 group-128 model recovers 0.66 of the 1.79 perplexity points nearest loses to BF16, and 82.9 of 90.9 at W3.

### Notation for This Section <a id="gptq-notation" name="gptq-notation"></a>

| symbol | meaning |
|---|---|
| $d\_{\text{in}}$, $d\_{\text{out}}$ | input channels and output rows of one linear layer |
| $X \in \mathbb{R}^{N \times d\_{\text{in}}}$ | calibration inputs, one row per token, $N$ tokens |
| $W, \hat{W} \in \mathbb{R}^{d\_{\text{out}} \times d\_{\text{in}}}$ | original and quantized weights, rows $w\_o, \hat{w}\_o$ |
| $\delta = \hat{w} - w$ | quantization error of one output row |
| $H = X^\top X$ | the layer's Hessian, shared by every row |
| $G = H^{-1}$ | inverse Hessian, or its damped version $(H + \lambda I)^{-1}$ |
| $G\_{FF}$, $g\_F$ | submatrix on the free coordinates and the column toward the fixed one |
| $e\_q$, $e\_q^\top\delta = \Delta$ | unit vector and the constraint fixing coordinate $q$ |
| $c$, $\Delta = c - w\_q$ | the chosen grid point and the error it commits |
| $U$ | upper Cholesky factor of $G$, with $G = U^\top U$ |
| $L$ | lower Cholesky factor of $H + \lambda I$, with $U = L^{-\top}$ |
| $\lambda$ | damping added to the diagonal, $0.01 \times \mathrm{mean}(\mathrm{diag}(H))$ by default |
| $B$ | lazy block size, 128 in the notebook |
| $\rho\_l$ | proxy-loss ratio of layer $l$, GPTQ over round-to-nearest |

### Reading the Section's Claims <a id="gptq-reading" name="gptq-reading"></a>

**Identities** (the trace loss, OBS cost, Schur downdate, Cholesky sweep, blocked-equals-serial) are derivations checked on small numbers; **implementation checks** are exact to float tolerance; **model claims** are fake-quantization measurements with paired intervals and two draws, labelled simulated; **literature directions** are given where the section's magnitude agrees, with magnitudes the notebook's. Disagreements and comparisons not reaching the interval are reported as measured; model perplexity arbitrates the local-loss question.

### Summary <a id="summary-3" name="summary-3"></a>

- A layer's reconstruction loss is $L(\hat{W}) = \lVert XW^\top - X\hat{W}^\top\rVert\_F^2 = \sum\_o (w\_o-\hat{w}\_o)^\top H(w\_o-\hat{w}\_o)$ with $H = X^\top X$ shared by every row; round-to-nearest is optimal only when $H$ is diagonal.
- $\kappa(H) = \kappa(X)^2$, $\mathrm{rank}(H) \le \min(N,d\_{\text{in}})$, with a null space when tokens are fewer than input channels; damping $H+\lambda I$ ($\lambda = 0.01\times$ mean diagonal) makes the factor exist, bounds updates, and pulls OBS toward round-to-nearest.
- Fixing coordinate $q$ costs $\Delta^2/[H^{-1}]\_{qq}$, moves free $j$ by $\Delta G\_{jq}/G\_{qq}$, and Schur-downdates the inverse; with fixed order the successive complements are trailing blocks of one upper Cholesky factor $G = U^\top U$, updating $w\_j \leftarrow w\_j - (w\_q-c\_q)U\_{qj}/U\_{qq}$.
- Lazy blocks of $B=128$ cut passes over trailing weights from $d\_{\text{in}}$ to $d\_{\text{in}}/B$ and raise arithmetic intensity to about $B$ (310 GB to 2.4 GB on `down_proj`); act-order permutes columns by activation energy and breaks contiguous groups unless the format carries `g_idx` or static groups.
- Calibration uses fp32 accumulation, sequential order `q, k, v`, `o`, `gate, up`, `down`, about 128 sequences, the right domain and a random-token control: W4 group 128 reaches 12.55 against nearest's 13.21 and BF16's 11.42, with gains growing as the grid coarsens (3.68 at W4 per-channel, 82.9 at W3 group 128). The local loss is a loose proxy (`down` first by ratio, `o` first by swap).

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(check) One Hessian, one factor.** Show every row shares $H$; why factor once per layer; what per-row group scales change.
1. **(derive) Rank, damping and the null space.** For 6,144 channels on 4,096 tokens find max rank and explain null-space errors; sweep calibration 1, 2, 4, 16 against damping to locate where undamped Cholesky fails.
1. **(derive) Schur downdate.** Derive $G\_{FF}^{(q)} = G\_{FF} - G\_{Fq}G\_{qF}/G\_{qq}$, show it inverts the conditional Hessian, and check the two-weight free diagonal is 1.
1. **(measure) Lazy blocks and proxy loss.** Derive the $d\_{\text{in}} \to d\_{\text{in}}/B$ pass reduction and traffic for `down_proj` at $B=128$; correlate $\rho\_l$ with $\sum\_j H\_{jj}$ with and without act-order.
1. **(derive) Two-weight case.** Verify 0.1801 nearest, 0.109 compensated (coordinate 1 first), 0.1801 in reverse order, and the increment sum.
1. **(open) Mixture-of-experts calibration.** For Qwen3-30B-A3B or gpt-oss-20b, measure effective tokens per expert, Hessian rank and damping need; does routing-weighted calibration recover the dense gain?

