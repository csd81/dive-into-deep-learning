# Model Compression <a id="chap_lm_compression" name="chap_lm_compression"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Quantization for Inference](#sec_lm_quant_inference)
- [Activation Outliers and Equivalent Rescaling](#sec_lm_outliers)
- [Reconstruction-Based Quantization](#sec_lm_gptq)
- [Rotations and Incoherence](#sec_lm_rotations)
- [Quantization-Aware Training and Native Low-Bit Formats](#sec_lm_qat)
- [Pruning and Sparsity](#sec_lm_pruning)
- [Further Reading](#sec_lm_compression_fr)


In [Quantized Fine-Tuning](24_chapter_lm-07-finetuning.md#sec_lm_qlora) the reader stored a frozen model in four bits so that a fine-tuning run would fit, and the model ran no faster. A served model has to be fast, its activations enter the arithmetic, and it is judged on held-out quality at a stated speed. This chapter builds, one mechanism at a time, the methods that compress a trained model for that purpose, and checks each against brute force, an exact identity, or a paired interval.

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "Chapter 11 Model Compression").
Blueprint: docs/llm/blueprints/ch11_compression.md.
The plan is a specification, not book text; this comment is replaced
when the chapter is written.

**Label:** `chap_lm_compression` (6 sections plus a Further Reading notebook; every section is T1, the Further Reading notebook is T0).
**Hook:** In 7.5 the reader stored a frozen model in four bits so that a fine-tuning run would fit, and the model ran no faster. A served model has to be fast, its activations enter the arithmetic, and it is judged on held-out quality at a stated speed. This chapter builds, one mechanism at a time, the methods that compress a trained model for that purpose, and checks each against brute force, an exact identity, or a paired interval.
**Route:** What does quantization speed up, and what does it only shrink (11.1)? Why do a few activation channels break an eight-bit grid, and how does a rescaling move the difficulty into the weights (11.2)? Why is rounding a layer's weights a least-squares problem, and what does solving it column by column recover (11.3)? Why does a random rotation turn outliers into ordinary coordinates, and what does that make possible at four bits (11.4)? What does training through the quantizer recover that calibration cannot, and in which formats do models now ship (11.5)? When does removing weights remove work (11.6)?
**Out of scope:** Number formats are owned by `sec_numerics` and `sec_hardware` (block formats and their layouts; `tab_gpu_specs`). The quantizers themselves (absmax, blockwise, NF4) are owned by 7.5 and restated in 11.1. The KV cache is compressed in 12.6 and 12.7, not here. Kernels that read packed weights are measured here through torchao and Marlin; writing such a kernel is 12.1 and 12.2. Running a quantized model on a CPU or a laptop is 12.8. Which quantized checkpoint to download and how to pin it is `sec_software_ecosystem`.
**Writer notes:** The chapter runs on Qwen3-1.7B through Transformers for kernels and benchmarks, on the Qwen3-0.6B checkpoint loaded into the book's own code (`d2l.load_qwen3`, 1.2) wherever a method rewrites weights in place (rotations in 11.4, quantization-aware training in 11.5), and on Qwen3-0.6B, 4B and 8B only for the fixed-memory sweep of 11.1. Calibration data is the committed `lm-c11-calib-fineweb-128x2048` array (128 sequences of 2,048 Qwen3 token ids from FineWeb-Edu, seed 0); evaluation text is WikiText-2 (test split) in non-overlapping 2,048-token windows, so that perplexity differences are paired over windows and bootstrapped with `d2l.paired_bootstrap` (1.5). The chapter's shared artifact is `data/compression_report.jsonl`: one row per compressed checkpoint written by `d2l.compression_row` (11.1) and appended by every later section, with the fields listed in blueprint ch11 "Running examples"; 11.6 builds the chapter's closing table `tab_lm_comp_all` from it. 11.1 exports the helpers every later section imports (`d2l.fake_quant`, `d2l.pack_int4`, `d2l.effective_bits`, `d2l.replace_linears`, `d2l.W8A8Linear`, `d2l.window_nll`, `d2l.calib_tokens`, `d2l.decode_tps`, `d2l.compression_row`); 11.3's `d2l.gptq_quantize` is reused by 11.4 (rotate, then quantize), 11.5 (the post-training comparator) and 11.6 (SparseGPT is the same sweep with a zero grid). Every result is labelled "native", "real kernel, emulated format" or "simulated (fake quantization)", and no speed is ever claimed from a simulated result; the hardware table in blueprint ch11 "Compute plan" (what runs natively on A100, Ada and Blackwell) is reproduced once in 11.1 as `tab_lm_q_hw`. The chapter hosts the optional mini-assignment `sec_lm_a11_mini` (compress Qwen3-1.7B to a byte budget, report packed bytes with `d2l.effective_bits`, perplexity within a stated band of BF16 with its paired interval, a layer-output match within `1e-3` relative error against the student's own fake-quantized reference, and a one-page decision for batch 1 on Ada versus batch 64 on A100); with 12.8 in place the assignment gains an optional part that deploys the compressed checkpoint on a CPU through llama.cpp and reports decode tokens per second against the host's measured memory bandwidth. Cross-chapter consistency: 7.5 owns the quantizers and the `d2l.QTensor` type (`codes, scales, zeros, block_size, shape, bits`; `q.scales`, never `absmax`); 4.3 owns the block-scaling error of MXFP4 and NVFP4 and 11.5 restates it; `sec_custom_layer` owns the straight-through estimator; 12.1 consumes the int4 packing convention of 11.1 (`pack_int4`, group 128, bf16 scale and zero, 4.25 bits per weight) and 12.8 consumes the GGUF block layouts of 11.1. Cross-references to the hardware chapter use its second-pass numbering (5.3 for the decode step-time model `d2l.ServingModel`). Pitfalls common to the chapter: fake quantization is never faster; "4-bit" files are rarely 4 bits per parameter (scales, zero points, the head and the embedding stay in 16 bits); perplexities are comparable only at the same tokenizer, window size and context; calibrating on the evaluation text inflates every gain; torchao's configuration API changes between releases, so the notebook pins the version and gates every library row with a try/except that marks the row `n/a`.
**Teaching sources:**
- [MIT 6.5940 TinyML and Efficient AI Computing](https://hanlab.mit.edu/courses/2026-fall-65940): the lecture sequence quantization, pruning, distillation, and the labs that implement linear and k-means quantization from scratch before inspecting them; the chapter follows this ordering (11.1 to 11.6).
- Maarten Grootendorst, [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization): the visual vocabulary (absmax versus zero point, outliers, calibration) behind the figures of 11.1 and 11.2; redraw, do not copy.
- [EMNLP 2025 tutorial on efficient inference for LLMs](https://aclanthology.org/2025.emnlp-tutorials.1/): the taxonomy used to check that 11.1 to 11.6 cover the post-training, training-aware and pruning branches.
- Alex Smola, [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/): the memory-traffic framing and the progression from lossless coding to weight compression (11.1, 11.6, Further Reading).
- [torchao](https://github.com/pytorch/ao) and its [documentation](https://docs.pytorch.org/ao/stable/index.html): the production API for weight-only and weight-and-activation quantization, quantization-aware training and sparsity (11.1, 11.5, 11.6).
- [llm-compressor](https://github.com/vllm-project/llm-compressor) and [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer): calibration and deployment workflows for serving stacks (SmoothQuant and AWQ recipes in 11.2, GPTQ settings in 11.3, NVFP4 and pruning in 11.5 and 11.6); read for their defaults, not run on the T1 path.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md): the block formats of 11.1 and the deployment target of 12.8.
**Further Reading:** `sec_lm_compression_fr`, the entry at the end of this chapter: codebooks and lattices (QuIP#, AQLM), lossless exponent coding (DFloat11, ZipNN), structured pruning with distillation at scale (Minitron), the k-bit inference scaling laws, quantization-aware training recipes at scale (LLM-QAT, ParetoQ), ternary models trained with the quantizer in the loop (BitNet b1.58).
-->

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, take MIT 6.5940, Grootendorst's *A Visual Guide to Quantization* and the
torchao documentation. Between them they give the lecture sequence and labs,
the visual vocabulary of scales and outliers, and the production kernels of
every format. The Further Reading section is a reading notebook with two short
cells and no training run.

**Courses and tutorials**

- [MIT 6.5940 TinyML and Efficient AI Computing](https://hanlab.mit.edu/courses/2026-fall-65940) follows the order of quantization, pruning and distillation, and its labs implement linear and k-means quantization by hand; the chapter follows that ordering from [Quantization for Inference](#sec_lm_quant_inference) to [Pruning and Sparsity](#sec_lm_pruning).
- The [EMNLP 2025 tutorial on efficient inference for LLMs](https://aclanthology.org/2025.emnlp-tutorials.1/) gives the taxonomy that checks the chapter's coverage, and Alex Smola's [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/) gives the memory-traffic framing from lossless coding to weight compression.
- Maarten Grootendorst's [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization) supplies the vocabulary of absmax, zero points, outliers and calibration behind the figures of [Quantization for Inference](#sec_lm_quant_inference) and [Activation Outliers and Equivalent Rescaling](#sec_lm_outliers).

**Libraries and specifications**

- [torchao](https://github.com/pytorch/ao) and its [documentation](https://docs.pytorch.org/ao/stable/index.html) are the production API for weight-only and weight-and-activation quantization, quantization-aware training and sparsity, used through [Quantization for Inference](#sec_lm_quant_inference), [Quantization-Aware Training and Native Low-Bit Formats](#sec_lm_qat) and [Pruning and Sparsity](#sec_lm_pruning).
- [llm-compressor](https://github.com/vllm-project/llm-compressor) and [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) provide calibration and deployment workflows for serving stacks (SmoothQuant and AWQ in [Activation Outliers and Equivalent Rescaling](#sec_lm_outliers), GPTQ settings in [Reconstruction-Based Quantization](#sec_lm_gptq), NVFP4 and pruning later); read them for their defaults, not run on the T1 path.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) document the block formats of [Quantization for Inference](#sec_lm_quant_inference) and are the deployment target of inference on a CPU in Chapter 12.

## Quantization for Inference <a id="sec_lm_quant_inference" name="sec_lm_quant_inference"></a>

In [Quantized Fine-Tuning](24_chapter_lm-07-finetuning.md#sec_lm_qlora)
the reader stored a frozen model in four bits so that a fine-tuning run would
fit, and the model ran no faster. The fact from the hardware chapter is that
single-stream decode is bound by the bytes of weights read per token divided by
the memory bandwidth, $t \ge W/\beta$
([eq_hw_decode_bound](19_chapter_computational-performance.md#eq_hw_decode_bound)):
at batch one a model with fewer weight bytes should decode faster in proportion
to the bytes it reads. The opening cell loads Qwen3-1.7B in BF16 and prints its
measured decode tokens per second next to that bound. It then applies 7.5's
four-bit round trip to every linear layer and prints perplexity, which is fine,
and tokens per second, which is unchanged within noise — because the
dequantized weights are stored in BF16 again before the matrix multiply. The
question of this section is what has to change for the smaller file to become a
faster model. The closing question is why eight-bit activations, which should
help prefill, hurt accuracy in a way that eight-bit weights do not.

### From Fine-Tuning to Inference <a id="q-inference" name="q-inference"></a>

Fine-tuning and inference ask different things of the same quantizers. In 7.5
the frozen base sat in four bits to save capacity while adapters trained in
sixteen; the trainer dequantized the weights to compute and the file was small,
but the arithmetic was BF16. Inference cares about memory traffic and
arithmetic rate, not capacity alone: the bytes read per token set decode time,
the operations per byte decide whether a kernel is bandwidth- or compute-bound,
and activations enter the arithmetic as well as the weights. The quantizers
themselves are the ones of 7.5 and are not taught again: absmax and blockwise
integer grids with a scale per group, and NF4's sixteen normal-quantile levels
with double quantization of its scales. What changes is that the final weights
are calibrated and judged on held-out quality and on measured speed, and that a
result obtained by fake quantization — dequantize, compute, pretend it was
cheap — is an accuracy simulation, never a speedup. The notebook's first lesson
is the opening cell's unchanged tokens per second; it stays visible and is not
tuned away.

### Granularity and Effective Bits <a id="q-granularity" name="q-granularity"></a>

A quantization grid needs a scale, and where the scale lives decides both the
error and the bit count. A per-tensor scale shares one range over the whole
matrix; a per-channel scale gives each output row its own; a per-group scale
divides each row into groups of $g$ consecutive input channels; activation
grids commonly use a per-token scale for each row of hidden states. A symmetric
grid has a zero point fixed at zero; an asymmetric grid stores a zero point
besides the scale to shift the range, which matters when the data are not
centred. Range clipping trades the largest values for a finer step among the
rest. The cost of the metadata per weight is

$$b\_{\text{eff}} = b + \frac{b\_s + b\_z}{g},$$

where $b$ is the code width, $b\_s$ and $b\_z$ are the bytes of the scale and
zero point and $g$ is the group size. INT4 with a group of 128 and an fp16
scale is $4 + 16/128 = 4.125$ bits per weight; GGUF's Q4_0 and Q4_K are each
4.5 bits; MXFP4 is 4.25 bits, one power-of-two scale per 32 elements; NVFP4 is
4.5 bits with an E4M3 block scale and one float per tensor. The table of
formats records these numbers; the notebook prints the effective bits of every
configuration beside its bytes.

| format | code bits | scale layout | effective bits |
|---|---|---|---|
| INT4, group 128, fp16 scale | 4 | one fp16 per 128 | 4.125 |
| GGUF Q4_0 | 4 | one fp16 per 32 | 4.5 |
| GGUF Q4_K | 4 | sub-scales in a 256 super-block | 4.5 |
| MXFP4 | 4 | shared power-of-two scale per 32 | 4.25 |
| NVFP4 | 4 | E4M3 scale per 16, one float per tensor | 4.5 |

### Weight-Only and Weight-and-Activation Quantization <a id="q-kernels" name="q-kernels"></a>

There are two places for the dequantization to happen. A **weight-only** format
stores packed weights and BF16 activations and dequantizes the weights inside
the matrix multiply — in registers in a kernel such as tinygemm or Marlin — so
the arithmetic stays in float while the bytes read fall. A **weight-and-activation**
format (W8A8) quantizes both sides and runs an integer or FP8 matrix multiply
with the scaling folded into the epilogue. The kernels decide whether a format
that saves bytes also saves time: a per-input-channel activation scale cannot be
applied inside an integer epilogue, which is the problem 11.2's rescaling
solves, and a kernel that materializes the dequantized weight in global memory
throws the bandwidth saving away.

One layer's time makes the difference quantitative. Let $w\_f$ be the weight
bytes per parameter, $a\_f$ the activation bytes per element, $\beta$ the memory
bandwidth and $\pi\_f$ the peak rate of the arithmetic unit the format uses;
for $B$ tokens, a matrix of $m$ outputs and $n$ inputs the time is bounded by

$$t\_f(B) \ge \max\left(\frac{w\_f m n + a\_f B(m + n)}{\beta},\quad \frac{2 B m n}{\pi\_f}\right).$$

A weight-only format reads $w\_f m n$ bytes of weights in both cases, so at
small batch it gains up to $16 / b\_{\text{eff}}$ over BF16 and loses the gain
when the arithmetic term takes over, at the batch
$B^\ast\_f = \pi w\_f / (2\beta)$. W8A8 changes the arithmetic rate as well as
the bytes, so it gains the integer-to-float rate ratio at every batch and its
time is flat in the batch; that is why it helps prefill and large batches and
not small-batch decode, where the weight bytes dominate either way. The notebook
measures the host's copy bandwidth and INT8-to-BF16 rate ratio first and uses
those numbers, not datasheet values, in every overlay; the datasheet ridge is
not exact. The smallest case is one $2{,}048 \times 6{,}144$ layer of
Qwen3-1.7B at $B = 1$ and $B = 256$, followed by the whole model: the tied head
and embedding stay in 16 bits, so quantizing the blocks alone caps the decode
speedup below the byte ratio, as the byte accounting of 12.1 will show.

### GGUF Block Formats <a id="q-gguf" name="q-gguf"></a>

GGUF is the file format of llama.cpp, and its quantization types are
two-level block schemes. A block of 32 or more values carries one or more
sub-scales, and a super-block of 256 carries the scales for its sub-blocks; Q4_K
and Q6_K use this super-block layout. The notebook writes ten-line reference
quantizers for Q8_0 and Q4_0 and checks them against one tensor of
`Qwen/Qwen3-0.6B-GGUF` read with `gguf.GGUFReader`, asserting the block sizes
against the `gguf` package's own size table: Q4_0 is 18 bytes per 32 values,
Q8_0 is 34 bytes per 32, Q4_K is 144 bytes per 256 and Q6_K is 210 per 256.
A `Q4_K_M` file is a mixture: the quantize tool keeps more sensitive tensors at
higher precision and quantizes the rest more aggressively, which is why its file
size falls between the pure types and why a single "4-bit" label does not
describe the whole file.

### Bits against Parameters <a id="q-pareto" name="q-pareto"></a>

Once bytes rather than parameters are the budget, the question becomes which
model fits. The fixed-memory sweep quantizes Qwen3-0.6B, 1.7B, 4B and 8B in
BF16, INT8 and INT4 at group 128 and plots perplexity against weight gigabytes
on one plane. At four gigabytes of weights the candidates are Qwen3-1.7B in
BF16, Qwen3-4B in INT8 and Qwen3-8B in INT4; the k-bit scaling laws' direction
is that the larger model in fewer bits wins or ties on this family, and the
notebook states what it measures rather than projecting the law onto its one
family. The 8B row is quantized on load from host memory, since its BF16
weights do not fit a 15 GiB slot, and the run needs at least 20 GB of host
memory; if the build host cannot supply it, the row is dropped rather than
faked. The sweep is one model family and one metric, and its caption says so.

### What the Notebook Measures <a id="q-notebook" name="q-notebook"></a>

The notebook asks whether decode speed follows weight bytes once a real kernel
reads the packed format. The model is Qwen3-1.7B, with calibration tokens from
`d2l.calib_tokens`, evaluation on WikiText-2 windows, and the task suite
`d2l.EvalSuite(['arc_challenge', 'hellaswag', 'arc_easy', 'piqa'], n=500,
seed=0)`. Its host bandwidth and rate ratio are measured before any model cell.
Part A benchmarks one layer: the two MLP shapes of Qwen3-1.7B at batch sizes
1 to 512 for BF16, INT8 weight-only, INT4 group 128 with tinygemm, INT8 W8A8
with dynamic per-token scales and FP8 W8A8 (native on Ada and skipped on A100
with the reason printed), seven interleaved repetitions each. Part B runs the
model in BF16, INT8 weight-only, INT4 weight-only at groups 32, 64, 128 and 256
(round-to-nearest, torchao kernels) and W8A8 INT and FP8, reporting perplexity
with paired intervals over windows, task scores with paired intervals, prefill
tokens per second at 2,048 tokens, decode tokens per second at batch one with
`d2l.decode_tps` and CUDA graphs on, peak memory, effective bits and the
percent of the decode bound, with one `d2l.compression_row` per configuration.
The GGUF and fixed-memory cells are as described above; the pre-quantized Hub
checkpoints are existence checks only, each marked `n/a` when the pinned
package set cannot run it.

The claims that survive the noise are five: within a format family, decode
tokens per second are ordered by bytes per token, within about 10% of the byte
ratio and never above the recomputed bound; the weight-only speedup decays past
the measured $B^\ast$; INT8 weight-only is indistinguishable from BF16 in
perplexity by the paired interval; adjacent group sizes are called different
only if their paired interval excludes zero; and at a fixed byte budget the
larger model in fewer bits wins or ties on this family, stated as measured.
The implementation checks are exact where they can be: `pack_int4` and
`unpack_int4` round-trip, the reference fake-quant round trip matches torchao's
dequantized weights (exact codes, scales within float tolerance), and block
sizes are asserted against the formats. `d2l.quantize_blockwise` flattens a
tensor in row-major order, so a block size that divides the input width is a
group along the input dimension; the notebook asserts that divisibility.
Quantizing `lm_head` and the embedding hurts quality disproportionately and
saves less than the body, so the standard choice skips them and says so once;
the tied model's head is therefore left in BF16. Decode is timed with CUDA
graphs, since eager timing hides the byte ratio at batch one; if graph capture
fails for a quantized tensor subclass, the layer microbenchmark and an eager
decode with its overhead stated are reported instead.

<!-- Figure slot: fig_lm_q_granularity: one weight row quantized per tensor, per channel, group 128 and group 32, as error histograms, plus one activation row per token against per tensor. -->
<!-- Figure slot: fig_lm_q_layer_speed: speedup against batch for each format with the derivation's dashed curves and the B* ticks. -->
<!-- Figure slot: fig_lm_q_pareto: perplexity against weight gigabytes for four sizes and three formats, with the four-gigabyte line. -->

### Summary <a id="summary" name="summary"></a>

- For inference, weight bytes set decode time, activation quantization matters
  for prefill and large batches, and a fake-quantized accuracy result is never a
  speed: the dequantized weight must not be stored again in BF16.
- Effective bits are $b\_{\text{eff}} = b + (b\_s + b\_z)/g$: INT4 at group 128
  is 4.125 bits, GGUF Q4_0 and Q4_K are 4.5, MXFP4 is 4.25, NVFP4 is 4.5 plus a
  per-tensor float.
- A weight-only format dequantizes inside the matrix multiply, gains up to
  $16/b\_{\text{eff}}$ at small batch, and loses the gain by
  $B^\ast\_f = \pi w\_f/(2\beta)$; W8A8 gives the integer-to-float rate ratio at
  every batch and helps prefill and large batches, not small-batch decode.
- One layer's time is bounded by
  $\max((w\_f m n + a\_f B(m+n))/\beta, 2 B m n/\pi\_f)$; a per-input-channel
  activation scale cannot sit in an integer epilogue, which is the problem
  11.2 solves.
- GGUF uses two-level block formats (Q4_0 18 bytes per 32, Q8_0 34 per 32,
  Q4_K 144 per 256, Q6_K 210 per 256), and `Q4_K_M` mixes types.
- At a fixed byte budget the larger model in fewer bits wins or ties on the
  Qwen3 family, and the notebook reports that as measured.
- The notebook measures bandwidth and rate ratio first, benchmarks one layer and
  the whole model with real packed kernels, keeps `lm_head` and the embedding
  in BF16, times decode with CUDA graphs and checks decode speed against the
  byte bound.

### Exercises <a id="exercises" name="exercises"></a>

1. **(check) Batch-one decode ceilings.** Predict the batch-one decode ceiling
   of an 8B model in BF16, W8A16 and W4A16 at group 64 on a 3.35 TB/s GPU, then
   again when a 20 GB KV cache is read per step, and say which term dominates.
1. **(derive) The crossover batch.** Derive $B^\ast\_f = \pi w\_f / (2\beta)$
   for a weight-only format and the batch at which W4A16's advantage over W8A8
   vanishes; explain why W8A8 has no such crossover.
1. **(derive) The int32 overflow bound.** Derive the largest inner dimension
   for which a sum of int8 products cannot overflow int32, and compare it with
   the dimensions of Qwen3-1.7B's layers.
1. **(measure) Where INT4 loses to BF16.** Predict, before running, the batch at
   which the INT4 kernel loses to BF16 on the host GPU, sweep to $B = 2{,}048$,
   and explain the gap from the dequantization overhead.
1. **(measure) Quantizing the head.** Quantize `lm_head` to INT8 and INT4 and
   report the decode speed and perplexity change with paired intervals; explain
   why the standard recipe skips it.
1. **(open) A decision memo.** Pick a memory budget, find the best Qwen3
   checkpoint, format and group size on WikiText-2 and one task, and write a
   half-page decision memo that names what was not measured.

## Activation Outliers and Equivalent Rescaling <a id="sec_lm_outliers" name="sec_lm_outliers"></a>

In [Section 28.1](#sec_lm_quant_inference) eight-bit weights came out free and eight-bit activations with a
per-tensor scale did not. The opening cell loads Qwen3-1.7B in BF16, evaluates
it at W8A16, evaluates it again at W8A8 with one static activation scale per
tensor, and prints the perplexity gap. It then hooks the input of one `down_proj` and
prints the largest and the median per-channel absolute maximum and their
ratio. The question of this section is why a per-tensor scale fails for
activations when it works for weights; the closing question is whether the
difficulty can be removed instead of moved. The rescaling identity below moves
a per-channel range out of the activations and into the weights, and the
weights are where a per-channel grid is cheap.

### Where the Outliers Live <a id="out-sites" name="out-sites"></a>

The survey comes first because the papers' models and Qwen3 need not have the
outliers in the same places. Forward hooks on the module tree of `d2l.load_qwen3` (`W_q`,
`W_k`, `W_v`, `W_o`, `W_g`, `W_1`, `W_2`, `norm1`, `norm2`) record the input of every linear layer
at four sites: `qkv`, where the three projections read the output of `norm1`;
`o`, where the output projection reads the attention context; `gate` and `up`,
where the two SwiGLU branches read the output of `norm2`; and `down`, which reads
the product $\mathrm{silu}(x W\_g^\top) \odot (x W\_1^\top)$. `d2l.collect_input_stats` streams, per input channel over the calibration tokens,
the absolute maximum, the root mean square, and the fraction of tokens whose
entry is above half the channel's running maximum. The committed `lm-c11-act-stats-qwen3-1p7b` holds
the statistics for every layer, and the sorted channel maxima per site are the
first figure.

Two shapes of outlier appear and they call for different scales. A **channel
outlier** is one input channel that is large in every token: a per-channel
scale, constant over tokens, divides it out. A **massive activation** is one
token whose entries are large in many channels at once: a per-token dynamic
scale divides out that token's range, while every fixed per-channel scale sees
it as a large value on many channels. A per-tensor static scale sees only the
single global maximum and pays for it in every other token and channel; a
per-token scale leaves a channel outlier untouched, and a per-channel scale
leaves the massive token with a large range across all its channels. Which
shape dominates is a property of the model and of the layer, so the survey
reports three numbers per site: the ratio of the largest to the median channel
maximum, the number of channels above a fixed multiple of the median, and the
fraction of a channel's maximum that comes from its single largest token. The
last is close to one for a massive activation and well below one for a channel
that is large throughout. The outlier is read from the activations, not from
the weights: weight outliers are mild, and in AWQ the activation statistics
are what decide which weight channels are salient.

### Mixed Decomposition <a id="out-mixed" name="out-mixed"></a>

LLM.int8() keeps the outliers out of the eight-bit grid. Its authors found
**emergent outlier features**: a handful of hidden dimensions whose magnitude
in a few tokens is an order of magnitude above everything else, which no
per-tensor scale can cover in eight bits. Their decomposition splits the
matrix multiply by columns of $X$: columns whose absolute maximum exceeds a
threshold, and the corresponding rows of $W$, are multiplied in 16 bits; the
rest are multiplied in INT8; the two partial products are summed in float. The
sum is exact in float, and with the outlier columns handled the INT8 part is
accurate. It is an accuracy reference for the notebook, not a speed recipe:
the two kernels and the float glue around them defeat the integer GEMM, which
is why `d2l.llm_int8_matmul` is an arm of the accuracy table only and is not timed.

### The Rescaling Identity <a id="out-identity" name="out-identity"></a>

The chapter writes every linear layer as $Y = X W^\top$, with $W$ stored as `nn.Linear` stores
it, shape (outputs, inputs), so a diagonal matrix multiplying $W$ from the
right scales its input columns. For any positive vector $s$ with one entry per
input channel,

$$X W^\top = \left(X\mathrm{diag}(s)^{-1}\right)\left(W\mathrm{diag}(s)\right)^\top.$$

The identity is exact in float and changes no output. What it changes is the
pair of ranges the quantizers see. Let $a\_j = \max\_t \lvert X\_{tj} \rvert$ and $w\_j = \max\_o \lvert W\_{oj} \rvert$ be the per-channel ranges
over tokens and outputs. After scaling, the activation range over channels is
$A(s) = \max\_j a\_j / s\_j$ and the weight range is $W(s) = \max\_j w\_j s\_j$. For every $s$,

$$A(s) W(s) = \left(\max\_j \frac{a\_j}{s\_j}\right)\left(\max\_k w\_k s\_k\right) \ge \max\_j a\_j w\_j,$$

because the product of the maxima is at least the term $k = j$ for any $j$, and
the two maxima can be made equal.

SmoothQuant's choice is the one-parameter family $s\_j = a\_j^\alpha / w\_j^{1-\alpha}$ with $\alpha \in [0, 1]$. At $\alpha = 1/2$ every
channel has $a\_j / s\_j = w\_j s\_j = \sqrt{a\_j w\_j}$, so $A = W = \max\_j \sqrt{a\_j w\_j}$ and the product attains the bound. $\alpha = 0$ is no smoothing
and $\alpha = 1$ moves the whole range into the weights. The product of two ranges is a
proxy for the error, not the error: a per-tensor grid's error depends on how
the entries are distributed inside the range and on the token outliers the
product never saw, so $\alpha = 1/2$ is the start of a sweep and not a law.

The smallest case is two channels with $(a, w) = (64, 1)$ and $(1, 1)$. Unscaled, the activation
range is 64 and an INT8 grid spanning $[-64, 64]$ has a step near 0.5, so the second
channel, whose values stay inside $\pm 1$, reaches about two of the 256 grid
points and wastes roughly six bits. The weight ranges are not the problem.
Balancing gives $s = (\sqrt{64}, 1) = (8, 1)$: the activation ranges become $8$ and $1$, the weight
ranges $8$ and $1$, and both per-tensor grids see range 8 instead of 64. The
synthetic cell of the notebook is this example carried through `d2l.SimQuantLinear`.

### Where the Scale Can Be Fused <a id="out-fuse" name="out-fuse"></a>

The weight factor $s$ costs nothing, because it is folded into the weight
before its quantization grid is chosen. The activation factor $1/s$ has to be
applied somewhere, and a separate per-channel float multiply per token would
give back part of what the integer kernel saves. So $1/s$ is absorbed into an
operation adjacent to the site. Where an RMSNorm precedes the linear, the
learnable scale $\gamma$ of [Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block) is already a per-channel weight, and changing $\gamma\_j$
to $\gamma\_j / s\_j$ multiplies the normalized output by $1/s$ at no cost. Where no
normalization precedes the linear, the factor goes into the linear that
produced the input. The fusion table (`tab_lm_out_fuse`) lists the four sites:

| site | input | where $1/s$ fuses | notes |
|---|---|---|---|
| `q`, `k`, `v` | `norm1` output | `norm1` weight $\gamma\_j \leftarrow \gamma\_j / s\_j$ | one shared $s$, since the three projections read the same tensor |
| `o` | attention context | output rows of $W\_v$ | no norm before it; under GQA the value vector is shared by the query heads of a group ([Shared Keys and Values](16_chapter_attention-01-queries-keys-and-values.md#subsec_kv-head-sharing)), so one $s$ per KV group |
| `gate`, `up` | `norm2` output | `norm2` weight $\gamma\_j \leftarrow \gamma\_j / s\_j$ | one shared $s$ for the two branches |
| `down` | SwiGLU product | output rows of the linear `up` branch $W\_1$ | the gate branch cannot absorb it: $\mathrm{silu}(u / s) \ne \mathrm{silu}(u) / s$ |

The `down` row is the one that catches mistakes. The product is $\mathrm{silu}(u) \odot v$; scaling $v$
by $1/s$ scales the product by $1/s$, but scaling $u$ does not, because SiLU is
not homogeneous. Scaling the `o` row is also not free: with grouped queries
the value projection feeds every query head of its group, so the scale has to
be chosen per KV group and applied to the rows of $W\_v$, not to one head's
slice. The observation of [Section 28.1](#sec_lm_quant_inference) that a per-input-channel activation scale cannot
sit in an integer epilogue is why the activation scale here is static and
fused upstream, while a per-token dynamic scale is applied by the kernel as it
reads each row.

Before any perplexity is reported, `d2l.apply_smoothing` applies the fused scales with
quantization off and compares logits in float64 against the unscaled model.
The identity is exact in float and only redistributes rounding error; this
check is what catches a scale put at the wrong site, and it must pass before a
quantized number is trusted.

### AWQ and Weight-Only Rescaling <a id="out-awq" name="out-awq"></a>

AWQ is the weight-only relative. The activations stay in BF16, so $1/s$ is exact
and free, and the whole question is where to put $s$ on the weights before a
three- or four-bit grid is chosen. It uses the same identity, and the choice
of $s$ is driven by the calibration activations: a rounding error of a given
size in an input channel with a large activation costs more in the output, so
the salient channels are the ones the activations mark, and scaling them up
gives them a finer relative grid. For a group of channels with quantization
step $\Delta$ set by the largest scaled weight, the mean squared output error over
a calibration token, with rounding errors uniform on $[-\Delta/2, \Delta/2]$ in the scaled units,
is approximately $\sum\_j a\_j^2 \Delta^2 / (12 s\_j^2)$; the search minimizes this group-output error, or the
equivalent layer error of the paper, over $s$. There are no gradients: a small
grid of $s$ candidates derived from the activation statistics is tried (20
points in the notebook), together with a clipping search that lowers the
weight range to shrink $\Delta$ and pays for the clipped tails. The analytic case
of one salient channel is Exercise 4: lifting it until its scaled weight meets
the group maximum $W$ reduces its squared error to $(w\_1 / W)^2$ of its unscaled value, where $w\_1$ is its
weight, and lifting it further only enlarges the step for the other channels.

The published `Qwen/Qwen3-8B-AWQ` configuration is fetched as text to show what a shipped
checkpoint stores (group 128, zero point) without downloading weights, and the
optional `llmcompressor` cross-check is gated by a try/except. The search cost is 28
layers by 7 linears by 20 grid points on a calibration set, which the notebook
bounds by sub-sampling 32 sequences; if the 12-minute budget is exceeded, the
grid is cut to 10 points and the reduction is stated.

### Why Granularity Decides the Gain <a id="out-granularity" name="out-granularity"></a>

A scale granularity corrects outliers along the axis it indexes, and rescaling
changes the outliers before the grid is chosen, so its gain is largest where
the grid was blind. For W8A8, a per-tensor static scale is blind to both
channel and token outliers, so SmoothQuant helps most there; a per-tensor
dynamic scale absorbs the token-level magnitude but keeps one range per token
across channels, so the channel outliers remain and part of the gain remains;
a per-token dynamic scale is already adequate for massive activations, so the
remaining gain is small. On Qwen3 this may be the measured outcome, since its
QK-norm and RMSNorm layout may put the outliers at different sites from the
papers' models, which is why the survey is reported as found and the text does
not promise a SmoothQuant gain in advance. For W4A16, a per-channel weight
grid sets the range per output row from every input channel in that row, so
one outlier column moves the whole row's step and AWQ has the most to gain; a
group-128 grid sets the range from 128 input channels at a time, so the
outlier is already isolated and AWQ's gain over round-to-nearest is smaller. A
different answer to the same problem is to spread the outliers across channels
with a rotation before quantizing, which is [Section 28.4](#sec_lm_rotations). The paired interval over
held-out windows is what turns these directions into claims; an ordering
between two methods is stated only if it holds in both calibration draws and
the interval excludes zero.

### What the Notebook Measures <a id="out-notebook" name="out-notebook"></a>

The notebook asks how much of the W8A8 and W4 loss rescaling and calibration
recover, and whether the answer depends on the scale granularity.

The model is Qwen3-1.7B in BF16, the calibration array is the one of [Section 28.1](#sec_lm_quant_inference) (`lm-c11-calib-fineweb-128x2048`,
FineWeb-Edu, seed 0), and evaluation uses WikiText-2 test windows with `d2l.window_nll` and
the task suite of Section 28.1 (`d2l.EvalSuite(['arc_challenge', 'hellaswag', 'arc_easy', 'piqa'], n=500, seed=0)`); calibration and evaluation text are
never the same. One statistics pass with forward hooks (`d2l.collect_input_stats`) produces the site
survey and the committed `lm-c11-act-stats-qwen3-1p7b`. The exactness check comes before any
quantization: `d2l.apply_smoothing` fuses the scales and compares float64 logits against the
unscaled model, and no perplexity is reported until it passes. Surgery is
written on the book's `d2l.GPT` module tree (`d2l.load_qwen3`; the names `W_q, W_k, W_v, W_o, W_g, W_1, W_2, norm1, norm2` of its interfaces),
and the tests are written against both that tree and the Hugging Face model;
the Hugging Face model is used only for the torchao timing.

The arms are fake-quantized throughout, so no speed is claimed, and the INT8
per-token path is cross-checked once against the real `d2l.W8A8Linear`:

| arm | weights | activations | methods |
|---|---|---|---|
| W8A8 | INT8 per-channel | per-tensor static | round-to-nearest, SmoothQuant at $\alpha \in \\{0.5, 0.75\\}$, LLM.int8()-style decomposition as reference |
| W8A8 | INT8 per-channel | per-tensor dynamic | round-to-nearest, SmoothQuant |
| W8A8 | INT8 per-channel | per-token dynamic | round-to-nearest, SmoothQuant |
| W4A16 | per-channel | BF16 | round-to-nearest, AWQ 20-point grid, AWQ with clipping |
| W4A16 | group 128 | BF16 | round-to-nearest, AWQ 20-point grid, AWQ with clipping |

The $\alpha$ grid is searched on 64 calibration sequences and scored on the other
64, and the calibration draw is repeated with seed 1 for the main rows.

The claims that survive the noise are three. The per-tensor static gap closes
most and the per-token gap least; the direction comes from the derivation and
the magnitude is measured, not assumed. AWQ's gain over round-to-nearest is
larger at per-channel than at group 128, again stated as a measured direction.
And an ordering between two methods is stated only if it holds in both
calibration draws and the paired interval over windows excludes zero. Qwen3's
QK-norm and RMSNorm layout may put the outliers at different sites from the
papers' models, so the survey is reported first, as found.

The reused pieces are `d2l.fake_quant`, `d2l.W8A8Linear`, `d2l.replace_linears`, `d2l.window_nll`, `d2l.calib_tokens` and `d2l.compression_row` from [Section 28.1](#sec_lm_quant_inference), and `d2l.paired_bootstrap` from
[Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites). The additions are `d2l.collect_input_stats`, `d2l.SimQuantLinear` (reused by [Section 28.4](#sec_lm_rotations)), `d2l.smooth_scales`, `d2l.apply_smoothing`, `d2l.awq_search` and `d2l.llm_int8_matmul`;
the artifacts are `lm-c11-act-stats-qwen3-1p7b` and the best scales per method. Every configuration
appends one `d2l.compression_row` to `data/compression_report.jsonl`.

<!-- Figure slot: fig_lm_out_channels: sorted channel absolute maxima per site, three layers each, before and after smoothing. -->
<!-- Figure slot: fig_lm_out_balance: one layer's per-channel a_j and w_j before scaling and the balanced pair after, with the two curves meeting at sqrt(a_j w_j). -->
<!-- Figure slot: fig_lm_out_alpha: perplexity against alpha for SmoothQuant and AWQ. -->

### Summary <a id="summary-2" name="summary-2"></a>

- Channel outliers ask for a per-channel scale and token-specific massive
  activations for a per-token dynamic scale; a per-tensor static scale covers
  neither. The survey (`d2l.collect_input_stats`) comes first and reports per site, as found.
- LLM.int8() keeps outlier columns in 16 bits and the rest in INT8, exact in
  float; it is an accuracy reference, not a speed recipe.
- The rescaling identity $X W^\top = (X\mathrm{diag}(s)^{-1})(W\mathrm{diag}(s))^\top$ is exact in float; the product of the per-tensor
  ranges is at least $\max\_j a\_j w\_j$, attained by $s\_j = \sqrt{a\_j / w\_j}$, the $\alpha = 1/2$ member of $s\_j = a\_j^\alpha / w\_j^{1-\alpha}$; the product
  is a proxy and $\alpha$ is swept.
- The $1/s$ factor fuses into `norm1` for `qkv`, `norm2` for `gate`/`up`, the output rows of
  $W\_v$ (one scale per KV group) for `o`, and the linear `up` branch for `down`,
  never the gate branch because SiLU is not homogeneous; the fused model is
  checked in float64 before any perplexity.
- AWQ is the weight-only relative: activation statistics mark the salient
  channels, a grid search and clipping choose $s$ with no gradients, at three
  and four bits.
- The gain depends on granularity: SmoothQuant helps per-tensor static most
  and per-token dynamic least; AWQ's gain over round-to-nearest is larger at
  per-channel than at group 128; claims require both calibration draws and a
  paired interval excluding zero.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(check) The four fusion sites.** For each site (`qkv`, `o`, `gate`/`up`, `down`)
   say whether $1/s$ can be absorbed into the preceding normalization or needs
   an adjacent linear layer, and why scaling the gate branch is not equivalent
   to scaling the `up` branch.
1. **(check) Massive activation under per-token scales.** With per-token INT8
   activation scales, one token has a massive activation in one channel. Which
   tokens lose precision, and which channels of the affected token? Explain
   from the range of each token's scale.
1. **(derive) The range product bound.** Show that for every positive $s$ the
   product of the per-tensor activation and weight ranges is at least $\max\_j a\_j w\_j$, and
   that $s\_j = \sqrt{a\_j / w\_j}$ attains it.
1. **(derive) The optimal AWQ scale for one salient channel.** In a group
   whose quantization step is set by the largest scaled weight, with one
   salient channel ($a\_1$ large, $w\_1$ below the group maximum $W$) and mean
   squared output error $\sum\_j a\_j^2 \Delta^2 / (12 s\_j^2)$, derive the scale that minimizes the error and the
   ratio of the squared error to that of no scaling; show that it is $(w\_1 / W)^2$ when
   the salient channel dominates.
1. **(measure) Sweep alpha by site.** Sweep $\alpha$ from 0 to 1 for each site
   type, predict from the site survey which site wants the largest $\alpha$, and
   report the perplexity curve and the paired interval.
1. **(measure) Calibration-set size.** Vary the calibration set from 4 to 512
   sequences and plot held-out layer error and perplexity; this sets up the
   calibration discussion of [Section 28.3](#sec_lm_gptq).
1. **(open) Another architecture.** Repeat the survey on Qwen3.5-2B's Gated
   DeltaNet layers and on gpt-oss-20b's attention inputs, and test whether the
   fusion table still applies.

## Reconstruction-Based Quantization <a id="sec_lm_gptq" name="sec_lm_gptq"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "11.3 Reconstruction-Based Quantization · T1").
Blueprint: docs/llm/blueprints/ch11_compression.md section 11.3.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** Rounding a layer's weights is a least-squares problem whose Hessian is the input covariance, and rounding one column at a time while compensating the rest with that Hessian loses far less than rounding all at once.
**Opening:** The reader has 11.2's calibrated grids and knows that round-to-nearest at three bits is much worse than at four. The opening cell takes a row of six weights with a known input covariance, rounds it to a 2-bit grid three ways (nearest, one column at a time with compensation, and exhaustive search over all grid points) and prints the three reconstruction losses: the compensated rounding is far below nearest and close to the exhaustive optimum. The question is where the compensation comes from and whether it scales to a 6,144-column layer, and the closing question is whether a better local loss is a better model.
**Teaches:**
- The layer-wise objective `‖X Wᵀ − X Ŵᵀ‖²` with `H = XᵀX` shared by every output row, its conditioning (`κ(XᵀX) = κ(X)²`), rank deficiency when calibration tokens are fewer than input channels, and damping as a ridge that pulls the solution toward nearest rounding.
- The Optimal Brain Surgeon step: fixing one weight to a grid point costs `Δ²/[H_F⁻¹]_qq` and the remaining free weights move along a column of `H_F⁻¹`; the Schur-complement update that removes the fixed index.
- GPTQ's three changes: a fixed column order so one Cholesky factor of `H⁻¹` supplies every update, lazy block updates that turn rank-one updates into matrix products, and the dampening constant; act-order as the one-difference variant and what it does to kernel layouts.
- Calibration as part of the method: size, domain and the "true sequential" propagation of quantization through the block; the random-token control.
- The local loss as a proxy: per-layer loss ratios predict perplexity only loosely; the single-site swap that tests which layers matter.
**Derivation:** The Optimal Brain Surgeon update from a quadratic with one equality constraint (Lagrangian, closed form), then the GPTQ column sweep: with the columns processed in a fixed order the needed entries of the successive inverses are the rows of one upper Cholesky factor of `H⁻¹`, so a single factorization replaces a sequence of inverses. Smallest case: the 2 by 2 weight row against every grid point, drawn with the loss ellipse of `H`.
**Notebook:**
1. The question: how much of the round-to-nearest gap does Hessian compensation recover at four and three bits, and how does the answer depend on calibration? Qwen3-1.7B; the 11.1 calibration array; WikiText-2 and a held-out FineWeb-Edu slice; the 11.1 task suite.
2. Check against brute force: `d2l.gptq_quantize` against `d2l.brute_force_quantize` on rows of six to eight weights with random positive-definite `H` (the greedy sweep is not optimal; the gap on tiny rows is shown, not hidden).
3. Quantize the model block by block with Hessians collected from the already-quantized prefix (`d2l.quantize_model_gptq`, order `q,k,v`, `o`, `gate,up`, `down`), at W4 group 128, W3 group 128 and W4 per-channel, with round-to-nearest and AWQ (11.2) as baselines; log per-linear proxy losses for both.
4. The calibration ablation at W4 group 128: sizes 4 to 512 sequences by three domains (FineWeb-Edu, WikiText-2 train, random tokens); damping 0 to 0.1 at 16 sequences to expose rank deficiency; the eigenvalue spectrum of `H` at two sites.
5. The sensitivity study: swap one site type at a time from nearest to GPTQ and record the perplexity change.
6. Claims that survive noise: GPTQ below round-to-nearest at three bits by the paired interval in both calibration draws (seeds 0 and 1); the gain grows as the grid coarsens; more calibration helps and saturates; same-domain calibration helps most and random tokens are worst (directions from the papers; magnitudes measured); the proxy-loss ranking of sites is compared with the single-site swap and reported even if they disagree.
7. Artifacts: the packed checkpoint `lm-c11-qwen3-1p7b-gptq-w4g128` (reused by 12.1 as a quantized target), the per-layer loss table, rows in the report.
8. Reused pieces: 11.1's helpers; `d2l.awq_search` (11.2) for the baseline; `d2l.QTensor` (7.5) to wrap codes, scales and zeros so `d2l.dequantize` reproduces the dequantized weight.
**Figures:** `fig_lm_gptq_toy` (the six-weight row: nearest, compensated and exhaustive points on the loss ellipse of `H` for two coordinates); (plot) proxy-loss ratio GPTQ over nearest by layer and linear type; (plot) perplexity against calibration size by domain with the paired interval against nearest.
**Restate / forward:** `sec_mdl-numerical-stability-conditioning` (`eq_mdl-opt-kappa-squared`: squaring a matrix squares its condition number, which is why `H` is ill-conditioned and damping is needed); `subsec_mdl-psd` (a positive definite matrix has a Cholesky factorization); `sec_mdl-svd-low-rank` (the rank of `H` is at most the number of calibration tokens). Forward: 11.6.
**Exercises:** 6 to 8. Check: why every row of a layer shares one Hessian and one Cholesky factor. Check: the maximum rank of `H` for a 6,144-channel input calibrated on 4,096 tokens and what GPTQ does on the null space. Derive: the Schur-complement downdate from the block-inverse formula. Derive: that lazy blocks of size `B` cut the weight-matrix reads from `d_in` to `d_in/B` at unchanged arithmetic and raise the update's arithmetic intensity from about 1 to about `B`. Measure: the proxy-loss ratio against the activation energy `Σ_j H_jj` per layer, with and without act-order. Measure: calibration size in {1, 2, 4, 16} sequences against damping, predicting from the rank argument where damping takes over. Open: calibration for mixture-of-experts layers, where each expert sees a fraction of the tokens (Qwen3-30B-A3B or gpt-oss-20b).
**Writer notes:** Accumulate `H` in float32 from BF16 inputs with a running normalization (`d2l.accumulate_hessian`); BF16 accumulation overflows or loses the small eigenvalues. Collecting `H` from the unquantized model's activations (`sequential=False`) is a legal variant with a different, usually worse, result; the notebook runs the sequential variant and names the other. Act-order with groups breaks the contiguous-group layout fast kernels expect unless static groups or a `g_idx` are supported; say so where the packed checkpoint is written. Zero "pruned" entries explicitly after a sweep (rounding leaves `1e-18`). The per-column loop is slow in eager PyTorch (6,144 iterations for `down_proj`): lazy blocks of 128 keep it within budget; fall back to `torch.compile` on the inner loop or to the `FAST` flag (first 8 blocks) with the full result committed. The largest Hessian (`down_proj`, 6144 squared, 151 MB in float32) fits; keep it on the host and move it for the Cholesky if 10 GiB is exceeded. Reference implementation and tolerance: brute force on rows of at most eight weights (exact comparison of losses; GPTQ's loss must be at most that of nearest rounding and is allowed to exceed the exhaustive optimum); optionally the IST-DASLab `gptq` reference line by line as the convention oracle (symmetric against asymmetric grids, zero-point rounding, group-scale rule); the published `Qwen/Qwen3-1.7B-GPTQ-Int8` configuration and the `quantization_config` of `RedHatAI/Qwen3.8-27B-INT4` (the part's judge, a shipped W4A16 checkpoint made by llm-compressor's GPTQ after AWQ smoothing: groups of 128, symmetric, static act-order, `lm_head` and embeddings left in 16 bits; read 2026-11-24) are read as text only for the settings table `tab_lm_gptq_defaults`. The WikiText-2 train against test ablation is an in-domain effect, not generalization; say so. Do not re-teach: conditioning, Cholesky, 11.2's rescaling. Library additions: `d2l.accumulate_hessian`, `d2l.gptq_quantize`, `d2l.quantize_model_gptq`, `d2l.obs_step`, `d2l.brute_force_quantize`; artifact `lm-c11-qwen3-1p7b-gptq-w4g128`. Blueprint ch11 11.3 has derivations D1 (OBS) and D2 (the Cholesky sweep) with numbered steps and the check cells, the export signatures, the calibration-ablation design and the exercise sketches. The packed checkpoint (about 1.1 GB) is committed only if the storage budget allows, since 12.1 can regenerate it in under 15 minutes; otherwise the notebook regenerates it.
**Sources:**
- Papers: [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323) (the algorithm: arbitrary order, lazy batch updates, the Cholesky reformulation, and its ablations); [Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning](https://arxiv.org/abs/2208.11580) (the exact OBS-based quantizer and pruner that GPTQ approximates); [Second order derivatives for network pruning: Optimal Brain Surgeon](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html) (the original update, cited for the derivation); [SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot](https://arxiv.org/abs/2301.00774) (the same machinery with a zero grid; 11.6 builds on it).
- Code and documentation: the [GPTQ reference repository](https://github.com/IST-DASLab/gptq) (Hessian accumulation and the block loop, the line-by-line oracle); [GPTQModel](https://github.com/ModelCloud/GPTQModel) and [llm-compressor](https://github.com/vllm-project/llm-compressor) (production defaults for damping, act-order, static groups and true-sequential quantization).
- Courses, tutorials and blogs: [MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940) (post-training quantization lectures); [CMU 11-868 LLM Systems](https://llmsystem.github.io/llmsystem2026spring/) (its quantization and GPTQ lecture); Smola, [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/) (weight compression as a reconstruction problem).
-->

## Rotations and Incoherence <a id="sec_lm_rotations" name="sec_lm_rotations"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "11.4 Rotations and Incoherence · T1").
Blueprint: docs/llm/blueprints/ch11_compression.md section 11.4.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** An outlier is a property of the coordinate system, and a random orthogonal rotation folded into the weights spreads every vector so evenly that four-bit activations become workable.
**Opening:** The reader has 11.2's rescalings, which make eight-bit activations work and still leave four-bit activations far from the model. The opening cell takes one residual-stream vector of Qwen3-1.7B, prints its maximum over its root mean square (near the worst case `√d` when one channel dominates), applies a random sign flip followed by a Hadamard transform, and prints the ratio again (a small constant). The question is why rotating helps when scaling did not, and why the network does not notice the rotation; the closing question is how random the rotation should be.
**Teaches:**
- Hadamard matrices (Sylvester for `2^k`, the order-12 construction for `12·2^k`) and the fast transform in `O(d log d)`; incoherence as a small maximum-over-norm ratio; which Qwen3 widths admit which orders.
- Computational invariance: the residual stream can be rotated by any orthogonal `R` if every writer (embedding, every block's output projections) is multiplied by `R` and every reader by `Rᵀ`, provided the RMSNorm scale `γ` is first folded into the following linear layers; the four rotation sites of QuaRot (residual, inside attention, inside the MLP before the down projection, and the KV cache) and which are free (fused offline) and which run online.
- Why randomness is needed: a fixed Hadamard has adversarial inputs (the all-ones vector); random signs give a sub-Gaussian spread.
- The effect on grids: rotated activations quantize well per token at four bits; weights were already roughly Gaussian and gain less; interaction with group sizes of 16 to 32 (block formats of 11.5).
- Learned rotations as the one-difference relative (SpinQuant: optimize `R` on the Stiefel manifold against the fake-quantized loss) and the variance across random rotations that motivates them; codebooks and lattices named in one sentence with a pointer to the Further Reading notebook.
**Derivation:** The concentration bound. For a unit vector `x` and `R = H D/√d` with random signs `D`, each coordinate of `Rx` is a signed sum with sub-Gaussian proxy `1/d`, so `max_j |(Rx)_j| ≤ √(2 log(2d/δ)/d)` with probability at least `1 − δ`, while the root mean square is `1/√d`; the ratio is `O(√log d)` against the worst case `√d` before rotation. Smallest case: `(8, 0, 0, 0)` under a 4-point Hadamard with and without signs. Second derivation, short: that folding `γ` and rotating readers and writers leaves the function unchanged (the RMSNorm without mean subtraction commutes with an orthogonal map after its scale is removed).
**Notebook:**
1. The question: how much of the four-bit activation loss does a rotation recover, and how much depends on which rotation? Qwen3-1.7B as a `d2l.GPT` (hidden 2048 and MLP 6144 admit Hadamard orders); Qwen3-0.6B for the exactness checks.
2. Exactness first: `d2l.rotate_gpt` with quantization off must reproduce the logits of the unrotated model to float tolerance for every seed, including the untied head; a forgotten matrix gives plausible but wrong logits.
3. The spread statistics: the maximum-over-RMS ratio per site and layer before and after rotation on 16 calibration sequences, against the derivation's bound.
4. Arms with simulated quantization through `d2l.SimQuantLinear` (11.2): weights 16 or 4 bits, activations 8, 6 and 4 bits per token; rotations none, SmoothQuant at `α = 0.5` (11.2's baseline), the residual rotation only, residual plus attention plus MLP rotations at three seeds, a dense Haar-random residual rotation, and rotation followed by GPTQ W4 (11.3) for one seed if time allows.
5. A small learned-rotation toy (`d2l.learn_rotation`, Cayley parametrization, 200 steps) on one layer, as the bridge to SpinQuant.
6. Claims that survive noise: at W4A4 the rotated model's perplexity is below the unrotated one by more than both the paired interval and the across-seed range; most of the gain is in the residual and down-projection rotations (direction; measured); A8 is unchanged by rotation within the interval. A small model may stay well above BF16 at W4A4 even after rotation, and that is reported as the result, with W4A8 and W6A6 as the practical points.
7. Reused pieces: `d2l.fake_quant`, `d2l.window_nll`, `d2l.calib_tokens`, `d2l.compression_row` (11.1); `d2l.SimQuantLinear`, `d2l.apply_smoothing` (11.2); `d2l.gptq_quantize` (11.3); `d2l.load_qwen3` (1.2).
**Figures:** `fig_lm_rot_spread` (one vector before and after a random Hadamard: coordinates sorted by magnitude, with the `√d` and `√log d` levels); `fig_lm_rot_sites` (the residual stream with the four rotation sites, writers and readers marked, `γ` folded); (plot) perplexity against activation bits for unrotated, rescaled and rotated at W16 and W4.
**Restate / forward:** `sec_mdl-geometry-linear-algebraic-ops` (orthogonal maps preserve norms and inner products); `sec_mdl-concentration-generalization` (`eq_mdl-subgaussian`: a signed sum of bounded terms is sub-Gaussian; the maximum of `d` such sums is `O(√log d)`); `sec_transformer-block` (RMSNorm without mean subtraction and its scale `γ`); 11.2's rescaling as the comparison. Forward: 11.5 (block formats and their group sizes).
**Exercises:** 6 to 8. Check: why `γ` must be folded before the residual rotation and which parameters become untied. Check: which rotations fuse offline and why the one before the down projection cannot (the SiLU product is not linear in any weight). Derive: that the all-ones vector attains the worst ratio under a fixed Hadamard and that random signs remove the adversary. Derive: the rate-distortion gap of a scalar grid against a Gaussian source (about 0.25 bits) and what a lattice can recover of it (the one codebook exercise that remains). Measure: twenty random rotations on one layer, the layer-output error of A4 against the seed, predicted coefficient of variation against the measured one, then the best and worst seed on full-model perplexity. Measure: weights only at W3 per channel with and without the residual rotation, predicting from the derivation that weights gain less. Open: SpinQuant-style learning of the residual rotation on Qwen3-0.6B against the best of twenty random Hadamards at W4A4, with the compute spent.
**Writer notes:** The rotation is exact only if every reader and writer of the residual stream is transformed: the embedding, the head (untied first), every `W_q, W_k, W_v` and `W_g, W_1` as readers, every `W_o` and `W_2` as writers, and the folded `γ` of both norms; the exactness cell runs before anything else and bisects by layer with 1.2's matcher on failure. Online rotations need a kernel (`d2l.OnlineHadamard` before `W_2`); say that "free" applies to the fused ones only. Hadamard orders: Qwen3-0.6B and 1.7B widths are `2^k` or `12·2^k`; Qwen3-4B's 2560 and 9728 would need orders 20 and 76, which is why 4B is not used here (an exercise handles general widths); Qwen3-8B's widths work and are a T2-sized extension. With group sizes of 16 to 32 (11.5's block formats) a full-width rotation mixes across groups; use group-sized rotations there and say why. The KV-cache rotation site is named and left to 12.6 (keys are rotated after RoPE there). Reference implementations: the invariance test is the oracle; QuaRot and SpinQuant code are optional comparisons behind try/except (their licences are checked before any vendoring). Do not re-teach: orthogonality, sub-Gaussian tails, 11.2's identity. Library additions: `d2l.hadamard`, `d2l.fast_hadamard`, `d2l.random_hadamard`, `d2l.max_rms`, `d2l.OnlineHadamard`, `d2l.rotate_gpt`, `d2l.learn_rotation`; the committed rotation seeds (sign vectors) and the per-site spread table. Blueprint ch11 11.4 has the concentration derivation D1 with numbered steps, the invariance derivation D2 with the folding order, the export signatures, the Hadamard-order table and the exercise sketches; its `d2l.kmeans_vq` export and the codebook subsection move to the Further Reading notebook. Time: about seventeen evaluations of a simulated model; cut the A8 and A6 rows to 80 windows if over budget.
**Sources:**
- Papers: [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](https://arxiv.org/abs/2404.00456) (computational invariance and the four rotation sites); [SpinQuant: LLM quantization with learned rotations](https://arxiv.org/abs/2405.16406) (learned rotations and the variance across random ones); [QuIP: 2-Bit Quantization of Large Language Models With Guarantees](https://arxiv.org/abs/2307.13304) (incoherence processing, the bound the derivation follows); [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](https://arxiv.org/abs/2402.04396) (the Hadamard construction and, for the Further Reading notebook, lattice codebooks).
- Code and documentation: [QuaRot](https://github.com/spcl/QuaRot) and [SpinQuant](https://github.com/facebookresearch/SpinQuant) (the reference implementations, optional oracles); [torchao](https://github.com/pytorch/ao) (where rotated checkpoints meet real kernels, read only).
- Courses, tutorials and blogs: [MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940) (advanced quantization lectures); Grootendorst, [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization) (the outlier pictures that the spread figure extends); [EMNLP 2025 efficient inference tutorial](https://aclanthology.org/2025.emnlp-tutorials.1/) (rotations in the taxonomy).
-->

## Quantization-Aware Training and Native Low-Bit Formats <a id="sec_lm_qat" name="sec_lm_qat"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "11.5 Quantization-Aware Training and Native Low-Bit Formats · T1").
Blueprint: docs/llm/blueprints/ch11_compression.md section 11.5.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** Training a model through a simulated quantizer, with a straight-through gradient, recovers what calibration cannot, and the formats that models now ship in are block-scaled four-bit formats that the model was trained to fit.
**Opening:** The reader has 11.3's GPTQ model at int4, which lost a point of perplexity that no calibration set recovers, and 7.5's experience that adapters on frozen quantized weights learn. The opening cell prints three perplexities for Qwen3-0.6B at int4: round-to-nearest, GPTQ, and GPTQ followed by a few hundred steps of training with the quantizer in the forward pass. The question is how a gradient passes through a rounding step whose derivative is zero, and the closing question is in which format the trained model should be shipped.
**Teaches:**
- Fake quantization in the forward pass with a latent full-precision weight, the clipped straight-through estimator in the backward pass (gradient passes inside the clipping range, zero outside), and learnable per-group scales as the one-difference refinement; what the estimator is the gradient of.
- A fair comparison: matched tokens and optimizer steps, a BF16 control trained on the same tokens (so that domain adaptation is not credited to quantization awareness), and adapters on frozen quantized weights (7.5) as the third arm; conversion after training must reproduce the fake-quantized forward exactly before any speed is measured.
- Quantization-aware distillation: the same training with a KL loss against the frozen BF16 model as teacher; the route by which Nemotron 3 Nano reached NVFP4 (the fact to confirm in the Nemotron 3 report).
- Block-scaled formats as deployment targets: MXFP4 (E2M1 elements, blocks of 32, a power-of-two shared scale) and NVFP4 (blocks of 16, an E4M3 block scale and one float32 per tensor); the scale rule and the clipping it implies; which tensors a released model keeps in 16 bits; gpt-oss ships its expert matrices in MXFP4 and nothing else; native arithmetic on Blackwell, emulated on Ada and A100.
- Ternary weights (BitNet b1.58) in one paragraph with the absmean quantizer and the statement that such models are trained with the quantizer in the loop from the start; the exercise derives the optimal ternary scale.
**Derivation:** The straight-through estimator as the gradient of a surrogate: the identity inside the clip range, so that with absmax scaling and `clip = 1` the weight gradient is the identity, and with a learned scale the entries outside `[−n, p]·s` get zero weight gradient and a nonzero scale gradient (the LSQ rule). Smallest case: a three-bit staircase over `u ∈ [−6, 6]` with the true derivative, the estimator and the scale derivative drawn. Second, short: the clipping fraction of the MX scale rule as a function of the block maximum (`κ = 6/r`), with the numeric case of a log-uniform maximum.
**Notebook:**
1. The question: at a matched budget, does training through the quantizer beat post-training quantization at int4, and by how much? Qwen3-0.6B through `d2l.load_qwen3` with float32 master weights, BF16 autocast and activation checkpointing (peak within 14 GiB); FineWeb-Edu training slices disjoint from the calibration draw and the evaluation slice; WikiText-2 and a held-out FineWeb-Edu slice; the 11.1 task suite.
2. Arms at INT4 group 128: (A) BF16 base; (B) BF16 control trained with the same loop; (C) round-to-nearest; (D) GPTQ from 11.3; (E) GPTQ plus LoRA rank 32 on all linears; (F) quantization-aware training on full weights with the clipped estimator; (G) quantization-aware distillation with `d2l.kd_loss` against the frozen BF16 model. Learning rates chosen on a held-out FineWeb-Edu validation slice (not WikiText-2), the same two-point grid for E, F and G; `STEPS` set so one run takes about two minutes; seed 1 repeated for the best of E, F and G.
3. For F and G, log the per-layer displacement `‖W − W₀‖/‖W₀‖` and the fraction of codes that changed from the initial nearest-rounding codes; export with `d2l.qat_export`, verify that the packed model's forward equals the fake-quantized forward exactly, and time one row with 11.1's int4 kernel.
4. Block formats: `d2l.quant_mx` simulated for MXFP4, MXFP8 and NVFP4 as post-training quantization of Qwen3-0.6B and 1.7B (weights only), against INT4 at groups 64 and 32 at matched effective bits; then read the layer-0 expert tensors of gpt-oss-20b by HTTP range requests (`d2l.read_safetensors`, about 0.45 GB), decode them with `d2l.decode_mxfp4`, and print the code and exponent histograms and the checkpoint's effective bits per parameter (the experts are 4.25 bits; attention, router, embeddings and head are BF16).
5. With `FULL=True`, repeat C to G at INT3 group 128 with the learning rates picked at INT4.
6. Claims that survive noise: paired bootstrap over windows for every difference; the ordering of E, F and G is stated only if both seeds and the paired interval agree; "quantization-aware training does not beat GPTQ at int4 within a two-minute budget" is an acceptable result if the intervals say so, and the gain at three bits is expected to be larger (direction from LLM-QAT and ParetoQ; measured).
7. Reused pieces: 11.1's helpers and `d2l.effective_bits`; `d2l.quantize_model_gptq` (11.3); `d2l.kd_loss` (9.1); `d2l.add_lora` (7.4); `d2l.load_qwen3` (1.2); `d2l.paired_bootstrap`, `d2l.EvalSuite` (1.5).
**Figures:** `fig_lm_qat_ste` (a three-bit staircase with the true derivative, the straight-through derivative and the scale derivative); `fig_lm_mx_formats` (one block of 32 values under MXFP4 and one of 16 under NVFP4: elements, shared scale, the clipping region); (plot) WikiText-2 perplexity bars with paired-interval error bars for arms A to G at INT4 (and INT3 under `FULL`).
**Restate / forward:** `sec_custom_layer` (the straight-through estimator and the `RoundSTE` cell; this section defines only its three-line clipped variant); 4.3's block-scaling error and its simulator (this section restates the error and extends the simulator to MXFP4, MXFP8 and NVFP4 weights); `subsec_mdl-distillation` (soft-target distillation); 7.5's adapters on frozen quantized weights. Forward: none.
**Exercises:** 6 to 8. Check: why the weight gradient is the identity with absmax scaling and `clip = 1`, and what changes with a learned scale. Check: which tensors a model "released in MXFP4" stores in four bits and the effective bits of the whole file. Derive: that the MX rule's loss is a function of `κ = 6/r` and the clip fraction for a log-uniform block maximum. Derive: the MSE-optimal threshold and scale of a ternary quantizer for a Gaussian weight against the absmean rule. Measure: the flipped-code fraction against training step at two learning rates and whether it saturates. Measure: 100 steps of recovery from the MXFP4 post-training model with the MX quantizer in the loop, against INT4 group 64 at the same effective bits. Open: data-free quantization-aware distillation on text generated by the BF16 model itself (the LLM-QAT recipe) against distillation on FineWeb-Edu at INT3.
**Writer notes:** Comparing quantization-aware training to post-training quantization without the BF16 control credits domain adaptation to quantization awareness; the control is not optional. Choose learning rates on validation, never on WikiText-2; use the same data order for every arm. Adapters on frozen quantized weights cannot change the grid assignment of the base; say so when E loses to F. A fake-quantized perplexity is not a deployed result: convert, check the packed model exactly, then time it with 11.1's kernel. "MXFP4" is not one number: block size and scale format decide the error, and MXFP4 and NVFP4 differ in both. Do not call the Ada or A100 run "native FP4"; arithmetic is emulated, at best storage is native (blueprint ch11 "Compute plan" table, reproduced as `tab_lm_q_hw` in 11.1). gpt-oss's MXFP4 experts have no BF16 twin, so re-quantizing a copy measures the simulator, not the training recipe. Ternary post-training quantization of a 16-bit model is not BitNet; those models train with the quantizer from the start. LSQ and the detached absmax scale are different estimators; label which produced a number. Memory: float32 master weights, gradients and AdamW state for 0.6B parameters are about 9.6 GB; if 14 GiB is exceeded use an 8-bit optimizer (7.5) or a smaller batch with accumulation, keeping the matched-budget rule. The gpt-oss end-to-end run (about 13 to 14 GiB plus KV cache, Triton 3.4 or later) is optional and guarded by `torch.cuda.mem_get_info`; the tensor-level inspection is the deliverable. `read_safetensors` may be refused by Xet-backed storage; fall back to downloading shard 0 (about 5 GB) with a printed confirmation. The OCP MX conversion rule (rounding, treatment of block maxima) must be checked against the specification PDF by the author; only `quant_mx('mxfp4')`'s scale rule changes if it differs. The Nemotron 3 report is the source for quantization-aware distillation to NVFP4; the writer confirms the recipe there before quoting it (the secondary coverage in `sota.md` B4 is not quotable). Do not re-teach: the estimator, the formats, 4.3's block-scaling error. Library additions: `d2l.FakeQuantSTE`, `d2l.FakeQuantLinear`, `d2l.quant_mx`, `d2l.decode_mxfp4`, `d2l.read_safetensors`, `d2l.qat_export`, `d2l.ternary_absmean`; artifacts: training logs, the gpt-oss layer-0 statistics JSON, optional QAT codes and scales if under 100 MB. Blueprint ch11 11.5 has derivations D1 (clipped estimator, LSQ) and D2 (MX scale rule), the gpt-oss tensor shapes verified from the safetensors header, and the exercise sketches.
**Sources:**
- Papers: [Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation](https://arxiv.org/abs/1308.3432) (the straight-through estimator); [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537) (the MX formats); [gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925) (a released model whose experts ship in MXFP4); [Nemotron 3 technical report](https://arxiv.org/abs/2512.20856) (NVFP4 training in production and the quantization-aware distillation route; confirm the recipe in the report); [LLM-QAT: Data-Free Quantization Aware Training for Large Language Models](https://arxiv.org/abs/2305.17888) (the data-free distillation recipe behind the open exercise); [ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization](https://arxiv.org/abs/2502.02631) (training-aware comparisons across one to four bits; the three-bit direction); [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits](https://arxiv.org/abs/2402.17764) (ternary weights, for the exercise).
- Code and documentation: [torchao](https://github.com/pytorch/ao) (the QAT prepare-and-convert flow, the conversion cross-check); [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) (FP8 and NVFP4 quantization and quantization-aware distillation in the vendor library, read only); [gpt-oss-20b on the Hub](https://huggingface.co/openai/gpt-oss-20b) (the MXFP4 tensors of step 4); [BitNet inference code](https://github.com/microsoft/BitNet) (for the ternary exercise).
- Courses, tutorials and blogs: [MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940) (the quantization-aware training lecture and lab); PyTorch, [Quantization-Aware Training for Large Language Models with PyTorch](https://pytorch.org/blog/quantization-aware-training/) (the end-to-end flow and what QAT recovered over PTQ on Llama 3); NVIDIA, [NVFP4 Trains with Precision of 16-Bit and Speed and Efficiency of 4-Bit](https://developer.nvidia.com/blog/nvfp4-trains-with-precision-of-16-bit-and-speed-and-efficiency-of-4-bit/) (the NVFP4 format and which tensors stay in higher precision).
-->

## Pruning and Sparsity <a id="sec_lm_pruning" name="sec_lm_pruning"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "11.6 Pruning and Sparsity · T1").
Blueprint: docs/llm/blueprints/ch11_compression.md section 11.6.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** Removing weights removes work only when the pattern of removal is one the hardware or the dense kernel can skip, so the same reconstruction machinery that chose codes in 11.3 chooses zeros here, and the patterns are judged by measured speed.
**Opening:** The reader has 11.3's column sweep and the fact that half of a layer's weights are small. The opening cell sets half of Qwen3-1.7B's weights to zero by magnitude, prints the perplexity (ruined), then the decode tokens per second (unchanged, because a zero in a dense BF16 matrix costs the same bytes). The question is which weights can go and which patterns of zeros a kernel can skip, and the closing question is what recovers a model that has lost whole layers.
**Teaches:**
- Four granularities of removal (unstructured, 2:4 semi-structured, channel or neuron, whole block) and what each changes in bytes and arithmetic; why a sparse mask alone changes nothing on a dense kernel.
- Saliency: magnitude; Wanda's `|w|·‖x_j‖` with a diagonal Hessian and no update, compared per output row; SparseGPT as 11.3's sweep with a zero grid and mask selection per block (restated, not re-derived); why per-row comparison matters.
- The 2:4 pattern: two nonzeros per four consecutive inputs, 9 bits per BF16 weight once metadata is counted (a byte ratio of 0.5625), doubled throughput on sparse tensor cores for prefill and large batches, and little at batch-1 decode; conversion with `torch.sparse` and what the backend reports.
- Structured width and depth pruning (neuron importance from the SwiGLU product, block influence from the residual stream's cosine change) and recovery by distillation from the original model (`d2l.kd_loss`, 9.1); the only variants that speed everything up without special kernels; Minitron as the scale reference.
- The chapter's closing table of every compressed checkpoint (quality with intervals, bytes, measured speed) and the decision table for a deployment target.
**Derivation:** The cost of removal with and without compensation: for positive definite `H`, `[H⁻¹]_jj ≥ 1/H_jj` with equality only when `e_j` is an eigenvector, so zeroing weight `j` with no update costs `w_j² H_jj` (Wanda's score up to the row's activation norms) and with optimal compensation `w_j²/[H⁻¹]_jj`, which is never more; the factor `H_jj [H⁻¹]_jj` is large when the input channel is correlated with others, which compensation exploits and Wanda cannot. Smallest case: a 2 by 2 `H` with correlation 0.9. Second, short: the 2:4 byte ratio and the bounds it puts on decode (1.78 times) and prefill (2 times) speedups.
**Notebook:**
1. The question: at half sparsity, which pattern keeps quality and which buys measured speed? Qwen3-1.7B BF16; activation norms from `d2l.collect_input_stats` (11.2) and Hessians from `d2l.accumulate_hessian` (11.3); the 11.1 evaluation.
2. Part A, quality: magnitude and Wanda at 30 to 70% unstructured; magnitude, Wanda and SparseGPT at 50% unstructured and at 2:4 (true-sequential for SparseGPT, 28 blocks); calibration draw repeated with seed 1.
3. Part B, speed: the MLP linears converted to 2:4 (`d2l.to_semi_structured`); layer time at batches 1, 16, 256 and 2,048 for dense, dense with zeros and 2:4; whole-model prefill at 2,048 tokens and decode at batch 1 with `d2l.decode_tps`; the backend used is printed.
4. Part C, structure: width pruning (keep 4,608 of 6,144 MLP neurons) and depth pruning (drop the five lowest-influence blocks), evaluated without recovery and after `STEPS` steps of LoRA rank 64 distillation against the original model on FineWeb-Edu (loss `d2l.kd_loss(..., kind='fkl')` plus 0.1 times next-token loss, a stated choice); both configurations under `FULL`, width only otherwise.
5. The chapter table `tab_lm_comp_all` built from `data/compression_report.jsonl`, and the frontier of quality against bytes and against measured decode speed.
6. Claims that survive noise: Wanda far below magnitude pruning at 50% by the paired interval in both draws; SparseGPT at least as good as Wanda on average (ordering stated only if it holds in both draws); 2:4 costs more perplexity than unstructured 50% at equal sparsity; unstructured 50% gives no speedup on dense kernels; 2:4 speeds up prefill and large batches and little or nothing at batch 1 on this stack (measured; the A100 datasheet claim is cited, not reproduced at T1); structured pruning without recovery is worse than unstructured at the same parameter count and distillation closes a large part of the gap (one run; supported by the paired interval over windows only, and labelled so); the pruned dense models are faster in proportion to the parameters removed.
7. Reused pieces: 11.1's helpers; `d2l.collect_input_stats` (11.2); `d2l.accumulate_hessian` and the 11.3 sweep; `d2l.kd_loss` (9.1); `d2l.add_lora` (7.4); `d2l.paired_bootstrap`, `d2l.EvalSuite` (1.5).
**Figures:** `fig_lm_prune_patterns` (the four granularities on one weight matrix with the bytes and the kernel each needs); (plot) perplexity against sparsity for magnitude and Wanda with SparseGPT and 2:4 markers; (plot) speedup against batch for dense-with-zeros and 2:4 with the derived bounds.
**Restate / forward:** 11.3's Optimal Brain Surgeon update (one sentence: zeroing is rounding to a grid with one point); `sec_mdl-svd-low-rank` (`eq_mdl-eckart-young`, the low-rank factorization baseline in one cell); `sec_hardware` (dense tensor-core rates; the sparse doubling is a datasheet fact); `subsec_mdl-distillation`. Forward: none.
**Exercises:** 6 to 8. Check: bytes, decode and prefill speed of a 2:4-pruned model stored dense with zeros, and after conversion to the sparse format. Check: why Wanda compares weights within an output row rather than across the layer. Derive: `[H⁻¹]_jj ≥ 1/H_jj` with the equality condition, and when Wanda's ranking differs from the compensated one. Derive: the batch at which a 2:4 kernel first beats dense from the byte ratio and the arithmetic doubling, then compare with the measurement. Measure: Wanda per layer type at 50%, predicting the most sensitive type from 11.2's activation norms. Measure: the 2:4 crossover batch on the host GPU, and again with INT8 weights if the backend supports them. Open: combine 2:4 pruning with 4-bit GPTQ, or width pruning with AWQ, under a stated byte budget, with measured speed and paired perplexity intervals, and explain why multiplying published speedups is wrong.
**Writer notes:** Sparsity is not speed; the opening cell's unchanged tokens per second must stay. Prune per output row, not per layer (rows have different scales; 11.3's rows are independent). 2:4 needs conformant weights per group of four along the input dimension of each row; masks from unstructured methods do not convert. Count metadata: the realized 2:4 byte ratio is 0.5625, not 0.5. Zero masked entries explicitly after a SparseGPT sweep. Compare structured pruning with recovery only against unstructured pruning with the same recovery budget, or say that it was not given one. Perplexity hides lost long-tail knowledge; the task rows are part of every report. Semi-structured kernels on Ada: PyTorch documents compute capability 8.0 or higher, which includes Ada, but whether the CUTLASS or cuSPARSELt backend beats dense for these shapes there is to be measured; report "no benefit" if that is found, with the A100 datasheet as the claim and the layer timing as the measurement; if an A100 runner exists (T2), the timing cell runs there unchanged. Recovery with LoRA is capacity-limited against Minitron's full distillation; name the T2 extension (full-weight distillation with an 8-bit optimizer). If width against depth is within noise, report a tie. Reference implementation and tolerance: SparseGPT's masked weights must be exactly zero and its loss at most Wanda's on the same `H` per row (a property test); `to_semi_structured` must reproduce the dense output within BF16 rounding before any timing. Do not re-teach: OBS (11.3), the formats, distillation (9.1). Library additions: `d2l.prune_masks`, `d2l.wanda_prune`, `d2l.sparsegpt_prune`, `d2l.to_semi_structured`, `d2l.block_influence`, `d2l.prune_mlp_width`, `d2l.prune_depth`; artifacts: the Wanda masks if kept (about 0.2 GB, else regenerated), speed CSVs, `tab_lm_comp_all`, the frontier figure. The exponent-coding exports of blueprint ch11 11.6 (`d2l.bf16_fields`, `d2l.entropy_bits`, `d2l.df11_encode`, `d2l.df11_decode`) and the DFloat11 production comparison move to the Further Reading notebook as a reading with one short cell. Blueprint ch11 11.6 has derivations D1 (Wanda as diagonal OBS) and D2 (2:4 bounds), the taxonomy table, the recovery recipe and the exercise sketches.
**Sources:**
- Papers: [A Simple and Effective Pruning Approach for Large Language Models (Wanda)](https://arxiv.org/abs/2306.11695) (magnitude times activation norm, no update, per-row comparison); [SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot](https://arxiv.org/abs/2301.00774) (the reconstruction sweep with a zero grid, 2:4 and 4:8 variants); [Accelerating Sparse Deep Neural Networks](https://arxiv.org/abs/2104.08378) (the 2:4 pattern, its metadata and the retraining workflow); [Compact Language Models via Pruning and Knowledge Distillation (Minitron)](https://arxiv.org/abs/2407.14679) (structured width and depth pruning with distillation at scale); [The Unreasonable Ineffectiveness of the Deeper Layers](https://arxiv.org/abs/2403.17887) (depth pruning by block similarity).
- Code and documentation: [wanda](https://github.com/locuslab/wanda) (the reference scoring); PyTorch, [Accelerating BERT with semi-structured (2:4) sparsity](https://docs.pytorch.org/tutorials/advanced/semi_structured_sparse.html) (the conversion API and its hardware requirements); [Minitron](https://github.com/NVlabs/Minitron) (the pruned-and-distilled family, read for its recipe); [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) (pruning and distillation in the vendor library); [llm-compressor](https://github.com/vllm-project/llm-compressor) (sparsity-plus-quantization recipes for the open exercise).
- Courses, tutorials and blogs: [MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940) (the pruning and sparsity lectures and lab, the one course that teaches pruning in depth); Smola, [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/) (removal against coding as two ways to shrink a model).
-->

## Further Reading <a id="sec_lm_compression_fr" name="sec_lm_compression_fr"></a>

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "FR Further Reading: Compression · T0").
Blueprint: none (the plan adds this section).
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** The compression methods outside the teachable core, each named with the one thing it adds to what the chapter taught.
**Opening:** A reader who has rescaled, reconstructed, rotated, retrained and pruned a model wants to know what lies below three bits, what can be compressed without any loss, how pruning is done at the scale of a model family, and how the bits-against-parameters question is settled across sizes. The closing question is which of these a new hardware format will make obsolete.
**Teaches:** Codebooks and lattices (QuIP#, AQLM): what a vector codebook buys below three bits against the scalar grids of 11.1, with the rate-distortion gap of 11.4's exercise as the bound, and what it costs in codebook memory, lookups and kernels; one short cell runs `d2l.kmeans_vq` on one rotated `down_proj` of Qwen3-1.7B against the scalar grid at equal bits. Lossless exponent coding (DFloat11, ZipNN): BF16 exponents carry about three bits of entropy, so a Huffman code over exponents saves about 30% exactly; one short cell encodes and decodes a 4-million-weight slice bit for bit with `d2l.df11_encode` and `d2l.df11_decode` and prints the whole-model ratio from exponent histograms; the decompression cost at batch 1 is named, not measured. Structured pruning plus distillation at scale (Minitron): the recipe that produces a model family from one parent with a small fraction of the training tokens, as the scale version of 11.6's Part C. The k-bit inference scaling laws: across sizes and families, four bits is close to optimal at a fixed total number of bits, the reading behind 11.1's fixed-memory sweep. Quantization-aware training recipes at scale (LLM-QAT, ParetoQ) and the two-to-three-bit transition, as what 11.5's two-minute budget could not test. Ternary models trained with the quantizer in the loop (BitNet b1.58) and their integer-only inference kernels.
**Derivation:** none.
**Notebook:** none (reading, with the two short cells named above; no training run).
**Figures:** none.
**Restate / forward:** 11.4's rotation and rate-distortion exercise; 11.6's pruning granularities. Forward: none.
**Exercises:** none.
**Writer notes:** Every citation carries a clause saying what it adds; no survey of method names. The two cells reuse 11.4's `d2l.kmeans_vq` and the exponent-coding helpers listed in 11.6's notes, both defined here with `#@save` since no section owns them any more. The DFloat11 production comparison (`DFloat11/Qwen3-4B-DF11` against `Qwen/Qwen3-4B`, greedy outputs equal on eight prompts) is optional and gated by the `dfloat11` wheel; lossless is about the weights, and bit-identical outputs additionally need the same kernels. Keep to 1,000 to 2,000 words.
**Sources:**
- Papers: [QuIP#](https://arxiv.org/abs/2402.04396) (Hadamard incoherence and lattice codebooks); [Extreme Compression of Large Language Models via Additive Quantization (AQLM)](https://arxiv.org/abs/2401.06118) (additive multi-codebook quantization); [70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11)](https://arxiv.org/abs/2504.11651) (exponent entropy and exact reconstruction); [ZipNN: Lossless Compression for AI Models](https://arxiv.org/abs/2411.05239) (lossless coding of model files); [Minitron](https://arxiv.org/abs/2407.14679) (pruning and distillation at scale); [k-bit Inference Scaling Laws](https://arxiv.org/abs/2212.09720); [LLM-QAT](https://arxiv.org/abs/2305.17888); [ParetoQ](https://arxiv.org/abs/2502.02631); [BitNet b1.58](https://arxiv.org/abs/2402.17764).
- Code and documentation: [quip-sharp](https://github.com/Cornell-RelaxML/quip-sharp); [AQLM](https://github.com/Vahe1994/AQLM); [DFloat11](https://github.com/LeanModels/DFloat11); [Minitron](https://github.com/NVlabs/Minitron); [BitNet](https://github.com/microsoft/BitNet).
- Courses, tutorials and blogs: Smola, [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/) (lossless coding against lossy quantization); [MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940) (the advanced-quantization and distillation lectures).
-->
