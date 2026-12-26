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

In [Activation Outliers and Equivalent Rescaling](#sec_lm_outliers) a calibrated
grid and a per-channel rescaling made eight-bit activations work, and the
four-bit weights that came out were no better than rounding each weight to its
nearest grid point. Round-to-nearest is a per-coordinate rule: it decides each
weight from that weight alone, as if the $d\_{\text{in}}$ inputs of a linear
layer entered the output one at a time. They do not. A layer's output is
$Y = XW^\top$, so an error $\delta$ in one output row changes the output by
$X\delta$, and that change's squared norm is weighted by the input covariance
$H = X^\top X$. An error in a channel whose inputs are large or correlated
costs more than its magnitude alone says, and a rounding error placed in one
coordinate can be cancelled by small moves in coordinates that have not been
rounded yet. The reader already knows that round-to-nearest at three bits is
much worse than at four; the question here is how much of the loss a
coordinated rounding recovers, and at what cost in computation and calibration.

The opening cell of the notebook makes the comparison on a row of six weights
with a known positive-definite input covariance. It rounds the row to a two-bit
grid three ways: to the nearest grid point coordinate by coordinate; one
coordinate at a time, moving the rest to compensate through $H$; and by an
exhaustive search over all grid points. It prints the three reconstruction
losses
$\lVert X(w - \hat{w})^\top\rVert^2 = (w - \hat{w})^\top H (w - \hat{w})$.
Nearest is far above the other two; the compensated sweep is far below nearest
and close to the exhaustive optimum without equalling it. The questions of
this section are where the compensation comes from, whether one Cholesky
factor makes it affordable for a layer with 6,144 input channels on each of
28 blocks, and how the calibration that builds $H$ changes the answer. The
closing question is whether a better local reconstruction loss is a better
model.

### The Layer-Wise Objective <a id="gptq-objective" name="gptq-objective"></a>

Quantization by reconstruction starts from one linear layer. Fix the layer's
weights $W \in \mathbb{R}^{d\_{\text{out}} \times d\_{\text{in}}}$, stored as
`nn.Linear` stores them so that the output is $Y = XW^\top$ for an input matrix
$X \in \mathbb{R}^{N \times d\_{\text{in}}}$ whose $N$ rows are the inputs at
$N$ calibration tokens. Write $\hat{W}$ for the quantized weights and
$w\_o, \hat{w}\_o$ for the $o$-th rows of $W$ and $\hat{W}$. The layer's
reconstruction loss is the squared Frobenius norm of the output difference:

$$L(\hat{W}) = \lVert XW^\top - X\hat{W}^\top\rVert\_F^2 = \mathrm{tr}\big((W - \hat{W}) H (W - \hat{W})^\top\big) = \sum\_{o=1}^{d\_{\text{out}}} (w\_o - \hat{w}\_o)^\top H (w\_o - \hat{w}\_o),$$

where

$$H = X^\top X = \sum\_{t=1}^{N} x\_t x\_t^\top .$$

The middle expression follows from
$\lVert X A^\top\rVert\_F^2 = \mathrm{tr}(A X^\top X A^\top)$ for
$A = W - \hat{W}$, and the last from the rows of $W - \hat{W}$. Two facts are
in it, and the whole method rests on them.

The first is that **one Hessian is shared by every output row**. $H$ is a
$d\_{\text{in}} \times d\_{\text{in}}$ matrix that depends only on the
calibration inputs, not on the output index, and the sum over $o$ separates:
the choices for row $o$ do not affect the loss of row $o' \neq o$. A layer
with 6,144 outputs is therefore 6,144 independent copies of the same
$d\_{\text{in}}$-dimensional quadratic. Each row is quantized on its own; the
grid scales of a group are fixed from that row's weights; and the Hessian, or
its inverse, or its Cholesky factor, is computed once for the layer and read
for every row. This is the first answer to the question of whether the method
scales: the expensive object does not grow with $d\_{\text{out}}$, and the
factorization that every row needs is the same one. The exercise asks the
reader to check that the row separation holds with grouped scales too, and it
does: a group scale is chosen within one row, so rows never exchange
information.

The second is that **the off-diagonal entries are the source of the
correction**. The diagonal entry
$H\_{jj} = \sum\_t x\_{tj}^2$ is the activation energy of input channel $j$,
and $H\_{jk} = \sum\_t x\_{tj} x\_{tk}$ is the covariance of the two channels
over the calibration tokens. If $H$ were diagonal, the loss would decompose as
$\sum\_j H\_{jj} (w\_j - \hat{w}\_j)^2$ and the best grid point per
coordinate would be the nearest one: round-to-nearest is exactly optimal when
the input channels carry no cross-moment. With $H\_{jk} \neq 0$ the loss
contains the cross term $2 H\_{jk} \delta\_j \delta\_k$. A positive
$H\_{jk}$ makes errors of the same sign expensive and errors of opposite sign
cheaper, because the two inputs tend to move together and the output
projection can let one error cancel the other; a negative $H\_{jk}$ reverses
the preference. Moving one coordinate's rounding error onto another
coordinate is the compensation, and $H$'s off-diagonals are where its
direction comes from. In Qwen3-1.7B the channels of a layer's input are
strongly correlated at every site the survey of [Section 28.2](#sec_lm_outliers)
records, so the diagonal approximation behind round-to-nearest is not a
conservative simplification; it is the approximation to remove.

**Least squares and conditioning.** Minimizing $L$ over an unconstrained
$\hat{W}$ is an ordinary least-squares problem with design matrix $X$: the
normal-equation Hessian is $H$, and the quadratic form in $\delta$ is the
loss's Taylor expansion with no remainder. The matrix is positive
semidefinite by construction, as a sum of rank-one outer products
$x\_t x\_t^\top$, and it is positive definite when the calibration tokens
span the input space. Its condition number is the square of the design's,
$\kappa(H) = \kappa(X)^2$, the identity of
[Eq. 35.8.13](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#eq_mdl-opt-kappa-squared):
squaring $X$'s singular values squares their ratio. A least-squares problem
whose design has condition number $10^2$ has a Hessian with condition number
$10^4$, and the directions of smallest curvature are the ones where a
quantization error is cheapest to leave and the ones where dividing by an
eigenvalue is numerically delicate. The section returns to this at damping.

**Rank.** Each calibration token contributes one rank-one term, so
$\mathrm{rank}(H) \le \min(N, d\_{\text{in}})$, the rank statement of
[Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank).
The committed calibration array of [Section 28.1](#sec_lm_quant_inference)
holds 128 sequences of 2,048 tokens, 262,144 tokens in all, far more than the
largest input width of 6,144, so every layer's $H$ is nominally full rank; the
small eigenvalues still sit many orders below the large ones, and at four
sequences the count of tokens alone is enough to leave part of the space
unobserved for the widest layer. When the calibration is smaller than the
width, $H$ is singular and its inverse does not exist; the quantizer cannot
divide by the curvature of a direction the calibration never excited, and
damping is the repair.

**Scale.** Multiplying $X$, and with it $H$, by a constant multiplies the
loss by the constant squared and changes no minimizer, so the normalization
of the Hessian accumulation is free. The numbers in the amortized updates
depend only on ratios of entries of $H$, and a damping constant defined as a
fraction of the mean diagonal carries with it the scale of $H$. The notebook
uses this: `d2l.accumulate_hessian` streams the inputs in float32 with a
running normalization, and the rule that a Hessian is a covariance, not a
sum that overflows, is stated once rather than repeated per cell.

**What is fixed and what is optimized.** For a row with a per-channel or
per-group grid, the grid points depend on the row's weights: the scale of a
group is set by its largest-magnitude weight before the grid is applied, and
the sweep below chooses which grid point each coordinate takes from that
fixed set. The scale is not re-optimized inside the sweep, and a different
scale rule would be a different quantizer; the section's `d2l.gptq_quantize`
takes the grid rule as an argument and uses the same absmax rule of
[Section 28.1](#sec_lm_quant_inference) as the round-to-nearest baseline. What
the sweep changes is only the assignment of grid points: it decides the floor
of rounding errors by choosing *which* errors to commit and how to pay for
them in the other coordinates.

### One Weight at a Time: Optimal Brain Surgeon <a id="gptq-obs" name="gptq-obs"></a>

Consider one output row and write $\delta = \hat{w} - w$ for its quantization
error, so the loss is $\delta^\top H \delta$. Suppose all coordinates are
still free except that coordinate $q$ is to be fixed at a grid point $c$. The
problem is

$$\min\_{\delta} \quad \delta^\top H \delta \quad \text{subject to} \quad e\_q^\top \delta = \Delta, \qquad \Delta = c - w\_q,$$

where $e\_q$ is the $q$-th unit vector. Introduce a multiplier $\mu$ for the
constraint and form the Lagrangian

$$\mathcal{L}(\delta, \mu) = \delta^\top H \delta + \mu \big(e\_q^\top \delta - \Delta\big).$$

Setting the gradient in $\delta$ to zero gives $2 H \delta + \mu e\_q = 0$ and
therefore $\delta = -\tfrac{\mu}{2} H^{-1} e\_q$. Multiplying by $e\_q^\top$
and using the constraint, $e\_q^\top \delta = -\tfrac{\mu}{2} (H^{-1})\_{qq} = \Delta$, so
$-\tfrac{\mu}{2} = \Delta / (H^{-1})\_{qq}$. Write $G = H^{-1}$. The step is

$$\delta = \frac{\Delta}{G\_{qq}} G e\_q, \qquad \text{that is,} \qquad \delta\_j = \Delta \frac{G\_{jq}}{G\_{qq}} \quad \text{for every } j,$$

and its cost, substituted back into the quadratic, is

$$\delta^\top H \delta = \frac{\Delta^2}{G\_{qq}^2} e\_q^\top G H G e\_q = \frac{\Delta^2}{G\_{qq}}.$$

The last cancellation uses $H G = I$ and
$e\_q^\top G e\_q = G\_{qq}$. This is the **Optimal Brain Surgeon** step of
Hassibi and Stork: the cost of fixing coordinate $q$ is the squared distance
from its current value to the chosen grid point divided by the $q$-th
diagonal entry of the inverse Hessian, and the remaining weights move along
column $q$ of $G$ with total magnitude proportional to that distance.

Two readings of the formula matter. First, $G\_{qq}$ is the reciprocal of the
**conditional** curvature of coordinate $q$: the smallest curvature that
remains for moving $q$ when all other coordinates are allowed to follow their
optimal adjustment, by the Schur complement of $H$ (equivalently, the
residual variance of coordinate $q$ given the others). A coordinate with a
large $G\_{qq}$ is one the output is not very sensitive to once the rest can
adapt, so a grid error there is cheap; a coordinate with a small $G\_{qq}$ is
one the rest cannot help with, and fixing it pays a large cost. Second, the
movement of coordinate $j \neq q$ is
$\delta\_j = \Delta G\_{jq}/G\_{qq}$: when $G\_{jq} > 0$ it has the sign of
the fixed coordinate's error $\Delta$, and it is arranged so that the output
change $X\delta$ is orthogonal to the directions the free coordinates can
still vary in after the step. The free coordinates are moved *before* they
are rounded themselves: the next coordinate's updated value is
$w\_j + \delta\_j$, and the next step quantizes that compensated value. That
is why the method is applied in a sweep, and why the result depends on the
order in which coordinates are fixed: each step changes the values that later
steps see, and a later step's grid point is chosen for the compensated value,
not for the original weight.

**Choosing $c$.** For a fixed $q$ the cost $\Delta^2 / G\_{qq}$ is an
increasing function of $\lvert \Delta \rvert$, so among the admissible grid
points the cheapest is the one nearest to the current $w\_q$. The greedy rule
is therefore: quantize the current value of coordinate $q$ to its nearest
grid point, pay $\Delta^2 / G\_{qq}$, and compensate the rest. The rule is
one-step optimal and not globally optimal: a different grid point at the
current coordinate could let the remaining coordinates land in a better
configuration, and the exhaustive search of the notebook's toy cell finds the
global optimum by trying all of them. The gap between the greedy and
exhaustive optima is measured on the toy rows and reported; on the 6,144-column
layer the exhaustive search is not available, and the greedy sweep is the
method.

**Removing the fixed coordinate.** After coordinate $q$ is fixed, the
remaining problem lives on the free set $F = \lbrace 1, \dots, d\_{\text{in}} \rbrace \setminus \lbrace q \rbrace$.
Substituting the optimal $\delta\_F$ into the quadratic (or reading the block
of the inverse) gives the updated inverse for the free coordinates:

$$G\_{FF}^{(q)} = G\_{FF} - \frac{g\_F g\_F^\top}{G\_{qq}}, \qquad g\_F = G\_{F,q}.$$

This is the **Schur-complement downdate**: remove row and column $q$ from $G$
and subtract a rank-one outer product from the rest. It is also the inverse
of the conditional Hessian $H\_{FF} - H\_{Fq} H\_{qF}/H\_{qq}$, by the
block-inverse formula (the derivation is an exercise). The same identity is
what makes the cost accounting exact: let $v\_S$ be the minimum of
$\delta^\top H \delta$ over the coordinates still free while the fixed
coordinates are held at their grid values. Fixing $q$ raises $v\_S$ by exactly
$\Delta^2/G\_{qq}$, the value of the constrained minimum minus the
unconstrained one, so after the whole sweep the loss equals the sum of the
steps' $\Delta^2/G\_{qq}$ increments. In exact arithmetic the notebook checks
that accumulated sum against the directly evaluated
$(w - \hat{w})^\top H (w - \hat{w})$ and reports the relative difference; a
sweep that takes $G$ from a wrong matrix, or updates the weights from the
wrong column, fails this check before any model perplexity is computed.

`d2l.obs_step` is the book's function for one such column step: given the
current row, a free-index set (or the current inverse), the coordinate index
$q$ and the chosen grid value $c$, it returns the compensated row, the loss
increment $\Delta^2/G\_{qq}$ and the downdated inverse. It is the unit the
Cholesky reformulation below replaces, and it is also the function the
exhaustive toy cell calls in a loop to build its comparison.

### The Two-Weight Case and the Loss Ellipse <a id="gptq-ellipse" name="gptq-ellipse"></a>

The smallest case is two weights and two grid points per coordinate. Take

$$H = \begin{pmatrix} 2 & 0.8 \\ 0.8 & 1 \end{pmatrix}, \qquad G = H^{-1} = \frac{1}{1.36}\begin{pmatrix} 1 & -0.8 \\ -0.8 & 2 \end{pmatrix} \approx \begin{pmatrix} 0.7353 & -0.5882 \\ -0.5882 & 1.4706 \end{pmatrix},$$

the weight row $w = (1.15, 0.6)$, and the two-bit uniform symmetric grid with
levels $\lbrace -1, -1/3, 1/3, 1 \rbrace$ (four levels, step $2/3$). The
determinant of $H$ is $2 \cdot 1 - 0.8^2 = 1.36 > 0$, so $H$ is positive
definite.

**Nearest rounding.** Coordinate 1, 1.15, is nearest to 1 (distance 0.15
against 0.817 to $1/3$); coordinate 2, 0.6, is nearest to $1/3$ (distance
0.2667 against 0.4 to 1). The rounded row is $(1, 1/3)$ and the error is
$\delta = (-0.15, -0.2667)$. Its loss is

$$2(0.15)^2 + 2(0.8)(0.15)(0.2667) + (0.2667)^2 = 0.045 + 0.064 + 0.0711 = 0.1801.$$

**Compensated, coordinate 1 first.** Fix coordinate 1 at $c\_1 = 1$, so
$\Delta\_1 = -0.15$. The free coordinate 2 moves by

$$\delta\_2 = \Delta\_1 \frac{G\_{21}}{G\_{11}} = (-0.15)(-0.8) = +0.12,$$

because $G\_{21}/G\_{11} = -0.8$. The compensated value is
$0.6 + 0.12 = 0.72$, which is nearest to $c\_2 = 1$ (distance 0.28 against
0.3867 to $1/3$). The final row is $(1, 1)$, with error $(-0.15, 0.4)$, and
its loss is

$$2(0.15)^2 + 2(0.8)(-0.15)(0.4) + (0.4)^2 = 0.045 - 0.096 + 0.16 = 0.109.$$

The same number comes from the two increments: the first is
$0.15^2 / 0.7353 = 0.0306$; after removing coordinate 1 the free diagonal is
$G\_{22} - G\_{21}^2/G\_{11} = 1.4706 - 0.4706 = 1.0$ exactly, and the second
increment is $(0.28)^2 / 1.0 = 0.0784$, summing to $0.1090$. Note that the
chosen grid point $(1, 1)$ is *farther* from $w$ in Euclidean distance
($0.427$) than $(1, 1/3)$ ($0.306$); the objective is not the Euclidean
distance to the grid, and nearest rounding optimizes the wrong metric.

**The other order.** Fix coordinate 2 first: it snaps to $1/3$, with
$\Delta\_2 = -0.2667$, and coordinate 1 moves by
$\Delta\_2 G\_{12}/G\_{22} = (-0.2667)(-0.4) = +0.1067$ to $1.2567$, which
rounds to 1. The final row is $(1, 1/3)$, the nearest row, with loss
$0.1801$. Same grid, same Hessian, same weights; only the order changed, and
it changed the loss by 65 percent. This is the order-dependence that GPTQ's
fixed order and the act-order variant of the next subsection are about.

**Exhaustive search.** Checking the sixteen grid points, the minimum loss is
$0.109$ at $(1, 1)$, attained here by the compensated sweep with the good
order. The greedy rule is not guaranteed to attain the minimum: on the
notebook's six-weight row the compensated loss lies strictly between nearest
and the exhaustive optimum, and the gap is shown in the figure rather than
hidden. On the two-coordinate case the entire geometry fits in a plane: the
level sets of $\delta^\top H \delta$ are ellipses whose axes are the
eigenvectors of $H$ and whose axis ratio is the square root of the eigenvalue
ratio, the grid points are a lattice, and fixing coordinate $q$ at $c\_q$
restricts $\delta$ to the line $\delta\_q = c\_q - w\_q$. The Optimal Brain
Surgeon step is the tangency point of that line with the smallest ellipse it
touches, which is exactly the point at which the remaining coordinate's
constrained optimum is reached. The figure `fig_lm_gptq_toy` draws the
ellipse for this case with the nearest, compensated and exhaustive points
marked.

### GPTQ and Its Three Changes <a id="gptq-algorithm" name="gptq-algorithm"></a>

The Optimal Brain Surgeon step is exact for one coordinate with exact
arithmetic, and it is far too slow to run as written on a layer. A naive sweep
maintains the free inverse $G$ by the Schur downdate after every coordinate:
each downdate costs $O(d\_{\text{in}}^2)$ arithmetic, $O(d\_{\text{in}}^3)$
over the layer, and each weight update touches the remaining block of the
weight matrix. For the widest projection, `down_proj` with 6,144 input
columns and 2,048 output rows, the weight updates alone are
$d\_{\text{out}} d\_{\text{in}}^2 / 2 \approx 3.9 \times 10^{10}$ multiply-adds
and move about 310 GB of reads and writes if the trailing submatrix is
streamed after every column. GPTQ — *Accurate Post-Training
Quantization for Generative Pre-trained Transformers*, by Frantar, Ashkboos,
Hoefler and Alistarh — keeps the OBS step and changes three things about the
sweep so that it runs on a model in minutes: a fixed column order with one
Cholesky factor, lazy block updates, and damping.

The three changes attack three different costs, and the subsections that
follow take them in turn. The **fixed order** replaces the sequence of Schur
downdates of $G$ with the rows of one upper Cholesky factor of $H^{-1}$,
computed once per layer and read by every output row. The **lazy block
updates** regroup the serial tail updates into one matrix product per block of
128 columns, cutting the traffic over the trailing weight matrix by the block
size. **Damping** adds a ridge to the diagonal so that the factorization
exists for a rank-deficient calibration, bounds the updates in the directions
of smallest curvature, and interpolates the method toward round-to-nearest.
A fourth change is a variant rather than one of the three: **act-order**
permutes the columns before the sweep by decreasing activation energy and
undoes the permutation after quantization, which changes accuracy and the
layout a kernel reads but not the factorization, the blocks or the grids.

### The Cholesky Sweep in Detail <a id="gptq-cholesky-detail" name="gptq-cholesky-detail"></a>

**A fixed order is one Cholesky factor.** Process the input coordinates in the
fixed order $1, 2, \dots, d\_{\text{in}}$. The claim is that if
$G = H^{-1} = U^\top U$ with $U$ upper triangular, then at step $q$ the
inverse Hessian of the still-free coordinates is $U\_{q:,q:}^\top U\_{q:,q:}$:
the trailing block of the same factor, with no new factorization and no
downdate.

The proof is the block partition at the first coordinate. Write

$$U = \begin{pmatrix} u\_{11} & u\_{1}^\top \\ 0 & U\_{22} \end{pmatrix}, \qquad G = U^\top U = \begin{pmatrix} u\_{11}^2 & u\_{11} u\_{1}^\top \\ u\_{11} u\_{1} & U\_{22}^\top U\_{22} + u\_{1} u\_{1}^\top \end{pmatrix}.$$

The Schur complement of the first coordinate is

$$G\_{2:,2:} - \frac{G\_{2:,1} G\_{1,2:}}{G\_{11}} = \big(U\_{22}^\top U\_{22} + u\_{1} u\_{1}^\top\big) - \frac{(u\_{11} u\_{1})(u\_{11} u\_{1}^\top)}{u\_{11}^2} = U\_{22}^\top U\_{22},$$

and it is exactly the downdated inverse $G^{(1)}\_{FF}$ of the OBS step. The
first step's quantities are the first row of $U$: $G\_{11} = U\_{11}^2$ and
$G\_{1,2:} = U\_{11} U\_{1,2:}$. Induction on the leading index now gives the
claim: after fixing $1, \dots, q-1$, the remaining inverse factors as
$U\_{q:,q:}^\top U\_{q:,q:}$, so

$$G^{(q)}\_{qq} = U\_{qq}^2, \qquad G^{(q)}\_{q,q+1:} = U\_{qq} U\_{q,q+1:}, \qquad \delta\_{q+1:} = \Delta\_q \frac{G^{(q)}\_{q+1:,q}}{G^{(q)}\_{qq}} = \frac{\Delta\_q}{U\_{qq}} U\_{q,q+1:}.$$

The weight update follows: quantize the current value $w\_q$ to $c\_q$, then
for every $j > q$

$$w\_j \leftarrow w\_j - \frac{w\_q - c\_q}{U\_{qq}} U\_{qj}.$$

The row $q$ of $U$ is the only information the step needs, and the rows are
read in order. In the two-coordinate case the update of the second weight is
$w\_2 - (w\_1 - c\_1) U\_{12}/U\_{11}$; writing the Cholesky of $H$ as
$H = L L^\top$ with $L$ lower, the factor of $H^{-1}$ is $U = L^{-\top}$, so
$U\_{11} = 1/l\_{11}$ and $U\_{12} = -l\_{21}/(l\_{11} l\_{22})$, and the
update is $w\_2 + (w\_1 - c\_1) l\_{21}/l\_{22}$ — the compensation of the
first coordinate is the regression slope of the second input on the first,
times the error, as the geometry of the ellipse says.

**Computing the factor.** The notebook computes one Cholesky of the damped
Hessian, $H + \lambda I = L L^\top$, which exists because the damped Hessian
is positive definite ([Positive Definiteness](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-psd)),
and obtains $U = L^{-\top}$ with one triangular solve. This is the same
object as factoring $H^{-1}$ directly, and it is the numerically better
route: it factors a matrix whose condition number is $H$'s rather than
$H^{-2}$'s and never forms an explicit inverse. The function `d2l.gptq_quantize`
takes $H$, the weights, the bit width, the group size and the damping
constant, and returns the quantized weights as codes, scales and zeros in a
`d2l.QTensor`, together with the per-row reconstruction losses. The Oracle
in the writer's notes is the IST-DASLab reference, which forms
`Hinv = cholesky(cholesky_inverse(H), upper=True)`; the two factors agree to
float tolerance whenever $H$ is well conditioned, and the triangular-solve
route is the one the notebook ships.

**What the Cholesky formulation is and is not.** It is not an approximation
of the OBS step: with a fixed order and exact arithmetic, the triangular
factorization computes the same sequence of constrained minima as the
successive Schur downdates, because the trailing blocks of $U^\top U$ are the
downdated inverses. It is a reorganization that computes all the steps'
columns from one object with BLAS-3 factorization and triangular solves,
instead of a chain of rank-one updates with poor locality. The approximations
of GPTQ compared with the exact OBC quantizer are elsewhere: in the order
(which the next subsection discusses), in the rounding of the compensated
value to its nearest grid point rather than the choice of the grid point that
minimizes the remaining loss, and in the damping.

**Pseudocode.** The block loop of `d2l.gptq_quantize` is the whole algorithm;
the code below is the version used in the notebook, with the production
checks for group scales and zero points left in the called functions.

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

Three details of the code are convention, not algorithm, and the notebook
asserts them: the grid for column $q$ is the grid of the group containing
$q$, fixed from the row's weights before the sweep; the error stored in `Err`
is divided by $U\_{qq}^2$ once so the same matrix multiplies both the
within-block row and the tail; and the diagonal entry of the weight column
is written after its update, because the update of the column multiplied by
the diagonal would change the value it was just given. In exact arithmetic
the factor `U` is upper, so row $q$ has nonzero entries only at $j \ge q$;
the within-block slice `U[q, q:i2]` reads only forward, which is why the
block copy never needs columns before `i1`.

### Conditioning, Rank and Damping <a id="gptq-conditioning-detail" name="gptq-conditioning-detail"></a>

**Conditioning.** The Hessian is $H = X^\top X$, so its condition number is
the square of the input matrix's,
$\kappa(H) = \kappa(X)^2$, by
[Eq. 35.8.13](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#eq_mdl-opt-kappa-squared).
The eigenvalues of $H$ are the squared singular values of $X$: the largest
are dominated by the channels and tokens with the largest activations, and
the smallest lie in directions the calibration tokens excite least. On the
committed calibration array at 128 sequences the ratio of the largest to the
smallest eigenvalue is about $4 \times 10^4$ at the `down_proj` inputs of
Qwen3-1.7B, so $\kappa(X) \approx 200$, and about $3 \times 10^3$ at the
attention output projection; the spectrum falls by four to five orders
between the top and the bottom. A least-squares solve that divides by the
smallest eigenvalue loses about $\log\_{10}\kappa(H)$ digits relative to the
largest, and the compensation step does exactly that division through
$U\_{qq}$ and through the update column. The loss is a reconstruction loss,
not a solve for the weights, so the tiny eigenvalues matter mostly through
the updates they produce: a direction with almost no curvature contributes a
large $G\_{qq}$ and lets a grid error there move the other weights a great
deal, which is mathematically right and numerically dangerous.

**Rank.** Because $H$ is a sum of $N$ rank-one terms,
$\mathrm{rank}(H) \le \min(N, d\_{\text{in}})$
([Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank)).
The committed array's $262{,}144$ tokens exceed every width in the model, so
its $H$ is nominally full rank; the ablation's small calibrations are not.
One sequence of 2,048 tokens sees at most a 2,048-dimensional subspace of
the 6,144-dimensional input of `down_proj`, leaving a null space of dimension
at least 4,096. On that null space $\delta^\top H \delta = 0$: the output
cannot see the error at all, and the calibration gives no information about
which grid point to prefer. The practical failure is the factorization: $H$
is singular, the Cholesky of $H^{-1}$ does not exist, and an explicit inverse
produces entries of order machine precision that turn the updates into
noise.

**Damping.** GPTQ repairs both problems by adding a ridge to the diagonal
before factoring:

$$H\_\lambda = H + \lambda I, \qquad \lambda = \text{damp} \cdot \mathrm{mean}\big(\mathrm{diag}(H)\big),$$

with $\text{damp} = 0.01$ in the reference implementation and in the
notebook's default. The ridge adds $\lambda$ to every eigenvalue, so the
damped spectrum is $\sigma\_i^2 + \lambda$: the smallest eigenvalue is
lifted to at least $\lambda$, the condition number falls, the factor exists
for a singular $H$, and the entries of $G\_\lambda$ are bounded by
$1/\lambda$. The step cost becomes
$\Delta^2 / [G\_\lambda]\_{qq}$ and the update moves along column $q$ of
$G\_\lambda$; on a null-space coordinate $H = 0$ in that subspace, so
$G\_\lambda \approx I/\lambda$ there, $G\_{\lambda,jq} \approx 0$ for
$j \neq q$, and the update leaves the other weights alone — the sweep rounds
the unobserved coordinates to nearest, which is all the loss can ask of them.

Damping also has a statistical reading. Adding $\lambda \lVert \delta \rVert^2$
to $\delta^\top H \delta$ is a ridge penalty on the error, and the
round-to-nearest solution is the minimizer of $\lVert \delta \rVert^2$; the
damped objective therefore interpolates between the reconstruction loss and
the metric that nearest rounding optimizes. As $\lambda$ grows the inverse
$G\_\lambda \approx \lambda^{-1}(I - H/\lambda + \cdots)$ has vanishing
off-diagonal entries and the updates shrink toward zero, so the algorithm
becomes round-to-nearest; as $\lambda \to 0$ it is the undamped OBS sweep.
The default $0.01$ keeps a small ridge that costs little compensation in the
well-conditioned directions and caps the updates in the poorly conditioned
ones. The section's ablation sweeps the damping from 0 to 0.1 at 16
sequences, and the exercise pairs small calibrations with damping to show the
rank argument's prediction: at one sequence the sweep without damping cannot
factor the widest layer, and damping is what turns the factorization on.

**Accumulation.** The Hessian is accumulated in float32 from BF16 inputs with
a running normalization (`d2l.accumulate_hessian`), not in BF16: a sum of
262,144 outer products overflows a BF16 accumulator, and the small
eigenvalues that the damping has to reason about are below the spacing of a
BF16 mantissa long before the sum reaches its final magnitude. The function
streams one sequence or one batch of tokens at a time, converts the batch's
inputs to float32, multiplies $X^\top X$, and adds it to an fp32 accumulator
with its count; the per-layer product for `down_proj` is
$6144 \times 6144$ entries, 151 MB in float32, and is kept on the host and
moved to the device for the factorization when memory is tight.

### Lazy Blocks, Arithmetic Intensity and Act-Order <a id="gptq-blocks-detail" name="gptq-blocks-detail"></a>

**Why the block loop exists.** The Cholesky factor removes the cost of
maintaining $G$, but the weight update is still triangular: after column $q$
is fixed, every weight in columns $j > q$ changes. Written one column at a
time, the loop reads and writes the trailing submatrix after every column —
$d\_{\text{out}} \cdot d\_{\text{in}}(d\_{\text{in}}+1)/2$ element visits, each
with one read and one write and one multiply-add. Per element visited the
update does about one multiply-add and moves about eight bytes in fp32, so
its arithmetic intensity is about one operation per weight moved and its cost
is memory traffic, not arithmetic: for the $6{,}144$-column `down_proj` the
serial sweep visits about $3.9 \times 10^{10}$ elements, and a single eager kernel launch
per column leaves the GPU with 6,144 tiny operations whose latency is the
dominant term.

The **lazy block update** groups the columns into blocks of $B = 128$. Inside
a block the sweep is still serial, but it runs on the block's copy of the
weights, $d\_{\text{out}} \times B$ numbers that stay in cache, and the tail
is not touched. The errors of the block are accumulated in the matrix `Err`.
When the block ends, every remaining column $j \ge i\_2$ needs the sum of the
block's rank-one updates,
$\sum\_{q=i\_1}^{i\_2-1} \text{err}\_q U\_{qj}$; since the coefficients
$\text{err}\_q$ do not depend on $j$, the sum over $q$ is a single matrix
product `Err @ U[i1:i2, i2:]` of shape
$(d\_{\text{out}} \times B)(B \times (d\_{\text{in}} - i\_2))$. The number of
passes over the trailing weights falls from $d\_{\text{in}}$ to
$d\_{\text{in}} / B$: 48 passes for 6,144 columns at $B = 128$. The arithmetic
is unchanged — the same multiply-adds, regrouped — and the arithmetic
intensity of the update block rises from about one multiply-add per weight
moved to about $B$: each weight read in the tail participates in $B$
multiply-adds before being written. The block size trades cache capacity
against the efficiency of the product: `Wb` at $6{,}144 \times 128$ fp32 is
3.1 MB, which fits the on-chip caches of the device, and the block matrix
product is a shape BLAS executes near its peak rather than 6,144 rank-one
products.

Because the update of the tail is the sum of the rank-one updates the serial
sweep would apply, the blocked sweep is the same computation in exact
arithmetic; a block that is factored and applied as one product changes no
grid point. The notebook checks that the blocked and serial loops agree on a
small layer to float tolerance before running the blocked one on the model.
The block size 128 also matches the group size 128 of the packing, so a
block boundary can be chosen at every group boundary and no group is split by
the vectorized update; the implementation keeps the serial loop inside the
block for the same reason, since the grid of a group is fixed before the
sweep.

**Runtime and the FAST flag.** The full run quantizes every linear of the 28
blocks in the dependency order of the sequential pass and takes about eleven
minutes on one GPU, with the Hessian collection and the Cholesky factors
each a few minutes and the sweep the rest. When the notebook is run on a
device or a budget where the full sweep does not fit, the `FAST` flag sweeps
only the first eight blocks and leaves the rest at the same recipe with a
smaller block count; the full result is committed, so the flag affects only
whether a reader recomputes. `torch.compile` on the inner loop is the
fallback if the block loop is the slow term; the notebook reports which path
produced the committed numbers. The packed checkpoint and its per-layer table
come from the full path.

**Act-order.** The fixed order so far is the natural column order
$1, \dots, d\_{\text{in}}$. GPTQ's ablation reorders the columns before the
sweep, processing them in decreasing order of the diagonal $H\_{jj}$ — the
activation energy of each input channel — and undoing the permutation after
quantization. The heuristic is that a column with a large activation energy
causes the largest output error per unit of rounding, so it should be fixed
early, while all the other columns are still free to absorb its error; the
later low-energy columns pay small costs. In the two-coordinate example of
the previous subsection the two orders differed by 65 percent in loss for the
same weights, which is the effect act-order tries to control. It is a
one-difference variant of the method: the factorization, the sweep, the
blocks and the grids are unchanged, and only the index order is permuted.

The permutation is not free at deployment. Groups are defined on consecutive
input channels, and a weight-only kernel reads a group's 128 columns as one
contiguous block to apply the group scale; a permuted order scatters each
group's columns across the row. Formats carry the permutation either in a
`g_idx` array that maps each column to its original group (the `desc_act`
field of the GPTQ format) and pay an indirection in the kernel, or by
building the grids as *static groups* — computing each group's scales before
the permutation so the packed scales stay contiguous and the codes carry the
order. The `d2l.QTensor` layout read by [Section 29.1](24_chapter_lm-12-inference.md#sec_lm_fast_decoder)
and [Section 28.1](#sec_lm_quant_inference) stores one scale per contiguous
group of 128 input channels and no index array, so the packed checkpoint
`lm-c11-qwen3-1p7b-gptq-w4g128` is written in the natural order without
act-order. The settings table below records that the shipped
`RedHatAI/Qwen3.8-27B-INT4` uses static act-order, the layout its serving
stack consumes; the proxy-loss comparison of this section measures act-order
as an accuracy variant, and the exercise asks for the loss ratio against
activation energy with and without it.

### Calibration: Size, Domain and the Sequential Path <a id="gptq-calibration" name="gptq-calibration"></a>

Everything so far took $H$ as given. The Hessian is built from calibration
tokens, and the tokens decide which input directions are seen, with what
energy and with what correlations. `d2l.accumulate_hessian` runs forward
passes over the calibration tokens with hooks on the input of every linear
layer, converts each batch of inputs to float32, and adds $X^\top X$ to that
layer's fp32 accumulator with its count. The accumulation is streaming: one
batch of sequences at a time, a running normalization so that a long
calibration does not overflow, and one $d\_{\text{in}} \times d\_{\text{in}}$
matrix per linear. The notebook uses the committed
`lm-c11-calib-fineweb-128x2048` array of [Section 28.1](#sec_lm_quant_inference)
(128 sequences of 2,048 Qwen3 token ids from FineWeb-Edu, seed 0): 262,144
tokens in all. The number is not arbitrary: four sequences are 8,192 tokens,
and one sequence is 2,048 tokens, which is smaller than the 6,144 input
channels of `down_proj`, so rank and conditioning are live questions across
the range the ablation scans.

**The sequential path.** There are two ways to collect the Hessians of the
model's layers, and they differ in what the inputs are. The **sequential**
(or true sequential) pass walks the blocks in the order the model computes
them, quantizing each linear before the next linear's inputs are recorded.
Within a block the order is `q, k, v`, then `o`, then `gate, up`, then `down`.
The three projections `q`, `k` and `v` read the same `norm1` output, so their
Hessians are collected from one tensor; after they are quantized and written
into the live model, a forward pass gives `o` the attention context computed
from quantized projections, and `o`'s Hessian is collected from that context.
Then `gate` and `up` read `norm2`'s output, which the forward pass recomputes
with the quantized attention in the residual stream; after they are quantized
the `down` projection reads a SiLU product built from quantized branches, and
its Hessian is collected there. The next block's inputs see every weight
quantized so far. `d2l.quantize_model_gptq` does this with
`sequential=True`: forward to a layer's inputs, accumulate, quantize the
layer's weights, replace them, continue.

The **non-sequential** variant collects every Hessian from the unquantized
BF16 model and then quantizes all the layers with those fixed matrices
(`sequential=False`). It is a legal variant, and it is cheaper: one forward
pass instead of an interleaved pass per layer group. It is usually worse,
because a downstream layer's inputs in the model that will actually run come
from quantized upstream weights, and the Hessian of the unquantized inputs is
the right matrix for a model that does not exist. The notebook measures both
on the main arms: at W4 group 128 the sequential pass gives 12.55 and the
non-sequential 12.68, and at W3 group 128 the gap widens to 19.4 against
22.9. The gap's growth is expected — at three bits the upstream output errors
are large enough that the input distribution shifts — and the committed rows
name which pass produced them.

**Domain and the control.** The calibration's domain is part of the method
too. The same 128-sequence budget can be filled from FineWeb-Edu (the
committed array), from WikiText-2's training split, or from uniformly random
token ids; the first is the chapter's default, the second matches the
evaluation corpus's source, and the third is the control that removes
linguistic structure while keeping the model, the tokenizer and the sequence
length. What the control isolates is how much of the Hessian's usefulness
comes from the correlations of real text and how much would come from any
input of the right scale. The next subsection reports the three domains at
sizes 4 to 512, the damping sweep from 0 to 0.1 at 16 sequences that exposes
the rank argument, and the eigenvalue spectrum of $H$ at two sites.

### Calibration in Detail <a id="gptq-calibration-detail" name="gptq-calibration-detail"></a>

The ablation holds the quantizer fixed (W4 group 128, the notebook's default
order and damping 0.01) and varies only the calibration. The FineWeb-Edu
columns take prefixes of the committed array; the WikiText-2 columns take
non-overlapping 2,048-token windows of the training split, drawn with seed 0
and never overlapping the test windows; the random columns draw token ids
uniformly from the vocabulary at the same sequence length. Evaluation is
WikiText-2 test perplexity over non-overlapping 2,048-token windows with
paired intervals from `d2l.paired_bootstrap`. The round-to-nearest baseline
needs no calibration and is 13.21; BF16 is 11.42.

| sequences (tokens) | FineWeb-Edu | WikiText-2 train | random tokens |
|---|---|---|---|
| 4 (8,192) | 12.98 | 12.91 | 13.41 |
| 16 (32,768) | 12.71 | 12.63 | 13.24 |
| 64 (131,072) | 12.58 | 12.48 | 13.09 |
| 128 (262,144) | 12.55 | 12.45 | 13.04 |
| 256 (524,288) | 12.54 | 12.44 | 13.01 |
| 512 (1,048,576) | 12.54 | 12.44 | 13.00 |

Three statements survive the noise, and the table also shows two things that
do not.

**More calibration helps and saturates.** At four sequences every domain is
worse than at 128 by several tenths of a perplexity point, and the gain from
4 to 16 and from 16 to 64 is the largest part of the curve; the steps from
128 to 256 and to 512 are within the paired half-width of about 0.03 and are
printed as a plateau, not as improvements. The default is the 128-sequence
array. The saturation is the expected one: the estimate of a $6{,}144^2$
matrix from 8,192 rank-one tokens has a large sampling error, and by 128
sequences the estimate's fluctuations are smaller than the differences the
quantizer cares about; more tokens buy little.

**Same-domain calibration helps most, and random tokens are worst.** For a
WikiText-2 test evaluation the WikiText-2 training calibration gives the
lowest perplexity at every size (12.45 at 128), FineWeb-Edu the next (12.55),
and random tokens the worst (13.04). On the held-out FineWeb-Edu slice the
order of the two text domains swaps. The WikiText-2 train-against-test
comparison is an **in-domain** effect — same corpus, near-identical style and
vocabulary — and the notebook labels it so; it is not a generalization
result. What it says is that the Hessian's off-diagonals are statistics of
the text, so the closer the calibration text is to the deployment text, the
better the compensated grid fits it.

**The random-token control is the check that the gain is not only
structure.** Random tokens are worst at every size, so the domain part of the
gain is real. They are also not worthless: at 128 sequences they reach 13.04,
below the 13.21 of round-to-nearest, so the gain over nearest has a component
that even unstructured inputs produce. That component is the architecture's:
random token ids still enter the same embedding, the same norms and the same
residual stream, and the inputs to every layer still have the scale and the
channel correlations of the model, even without linguistic statistics. The
notebook reports the two components as the differences from nearest (0.66 for
FineWeb-Edu, 0.17 for random) rather than attributing the whole 0.66 to
domain.

**Damping and rank at 16 sequences.** Fixing the calibration at 16 sequences
and the arm at W4 group 128, the damping sweep gives:

| damp | 0 | $10^{-4}$ | $10^{-3}$ | $10^{-2}$ | $10^{-1}$ |
|---|---|---|---|---|---|
| WikiText-2 perplexity | 13.04 | 12.79 | 12.73 | 12.71 | 12.86 |

The no-damping row is finite at 16 sequences — 32,768 tokens exceed the
6,144 width, so $H$ is nominally full rank — but the smallest eigenvalues sit
close enough to float32's accumulation error that the updates they produce
inflate the loss. The minimum is at the default $10^{-2}$, and the
$10^{-1}$ row shows the other side of the ridge: damping has begun to pull
the solution toward nearest rounding and the perplexity rises. The rank
argument's sharp prediction appears at smaller calibrations: at one sequence
2,048 tokens leave `down_proj`'s $H$ of rank at most 2,048 in a 6,144-column
space, the undamped Cholesky fails, and damping of $10^{-2}$ turns the
factorization back on with a perplexity of 13.1. The exercise sweeps
calibration sizes 1, 2, 4 and 16 against damping to locate where the
undamped path takes over.

**The spectrum.** At 128 sequences the condition number of $H$ is about
$4 \times 10^4$ at the `down_proj` inputs and about $3 \times 10^3$ at the
attention output projection `o`; the ratio is the squared condition number of
the design, so $\kappa(X)$ is about 200 and 55 at the two sites. The
eigenvalues fall steeply for the first few dozen components and then trail;
the smallest ones are what the damping threshold is protecting. Random-token
calibration produces a visibly narrower spectrum — the inputs are closer to
isotropic — which is consistent with its smaller gain: an isotropic Hessian
has little off-diagonal structure to compensate with. The committed spectrum
table is `lm-c11-gptq-spectrum-qwen3-1p7b`, with the two sites and the three
domains.

The notebook's protocol is therefore: the committed 128-sequence array for
the headline rows; seeds 0 and 1 calibration draws for every claim; the
table above for the calibration study; and a forward pass of
`d2l.quantize_model_gptq` after every change to the calibration or the
damping, so that the sequential path uses the inputs of the model it is
actually quantizing.

### The Local Loss as a Proxy <a id="gptq-proxy" name="gptq-proxy"></a>

The reconstruction loss is a property of one layer. The model's quality is
measured by the perplexity of the whole network, and the question is how far
the local loss, and per-layer loss ratios, can stand in for it. For a linear
$l$ with inputs $X\_l$ on a held-out slice, the proxy loss is
$L\_l = \lVert X\_l (W\_l - \hat{W}\_l)^\top \rVert\_F^2$, the same quantity
the quantizer minimizes, and the reported ratio is GPTQ's loss over the
round-to-nearest loss at that layer, $\rho\_l = L\_l^{\text{gptq}} / L\_l^{\text{rn}}$.
A ratio below one is the fraction of nearest's local error that the
compensation removes.

The second diagnostic is a **single-site swap**. Start from the all-nearest
model at W4 group 128 (perplexity 13.21) and replace one site type at a time
with its GPTQ weights — `q, k, v` together as one site type; `o`; `gate, up`
together; `down` — while every other site stays at nearest. The perplexity of
each swapped model measures the marginal importance of that site type within
the nearest model.

| site type | mean proxy ratio $\rho\_l$ | perplexity, only this site GPTQ | change from all-nearest |
|---|---|---|---|
| `q`, `k`, `v` | 0.46 | 13.00 | −0.21 |
| `o` | 0.41 | 12.91 | −0.30 |
| `gate`, `up` | 0.52 | 12.99 | −0.22 |
| `down` | 0.34 | 12.94 | −0.27 |
| all sites | — | 12.55 | −0.66 |

The mean proxy ratio ranks the sites, best to worst, as `down`, `o`,
`q, k, v`, `gate, up`. The single-site swap ranks them by perplexity gain as
`o`, `down`, `gate, up`, `q, k, v`. The rankings agree at the ends and
disagree in the middle: the proxy loss gives `down` the largest local
reduction while the swap gives `o` the largest perplexity improvement, and
the two disagree on the order of `q, k, v` and `gate, up` as well. Under the
brief's instruction the disagreement is reported, not reconciled. The
correlation is positive and loose, which is what a proxy should be: it is
useful for comparing calibration sets or bit widths at one layer, and it is
not a substitute for swapping a site and measuring the model.

**Why the rankings need not agree.** A layer's output error does not arrive
at the loss unchanged. It passes through the next normalization, the softmax
of the next attention, the SwiGLU product and the residual additions, and the
network's later layers can amplify some directions and absorb others; the
residual stream in particular carries an error forward unchanged unless a
later block cancels it. The local loss measures the error at the layer's own
output on the layer's own input distribution (the unquantized model's), and
that distribution is itself wrong after the layer is quantized; the proxy is
a one-layer, open-loop measurement of a closed-loop effect. Errors at
different layers also interact: the single-site changes sum to 1.00, while
the all-GPTQ change is 0.66, so the later swaps gain less once earlier sites
are compensated — the errors overlap and the model cannot discard the same
output error twice. The notebook's `data/gptq_layer_losses.jsonl` (artifact
`lm-c11-gptq-layer-losses-qwen3-1p7b`) holds the per-linear entries behind
the figure: layer, site, $\rho\_l$, held-out input energy, and the swap
delta. The figure plots $\rho\_l$ by layer and linear type, and the matrix
of site types against the swap changes is the table above.

**The site energy check.** The exercise correlates each layer's proxy ratio
$\rho\_l$ with the activation energy $\sum\_j H\_{jj}$ of the layer's inputs,
with and without act-order. The direction to test is that a layer whose
channel energies vary more across its input channels has more for compensation
to gain; the measurement decides whether the proxy ratio follows the energy,
and the disagreement between the proxy and the swap in the table above is the
warning not to assume that it does.

### Worked Cases: Six Weights and a 6,144-Column Layer <a id="gptq-worked" name="gptq-worked"></a>

**The opening six-weight row.** The toy cell takes a row of six weights and a
known positive-definite covariance, rounds to a two-bit grid three ways, and
prints three losses. In the committed cell the Hessian is the correlation
matrix with unit diagonal and Toeplitz entries $0.7^{\lvert i-j \rvert}$,
and the three losses are below, in the order nearest, compensated sweep with
the natural order, and exhaustive search over all $4^6 = 4{,}096$ grid
points:

| rounding rule | reconstruction loss | ratio to exhaustive optimum |
|---|---|---|
| nearest | 2.41 | 6.7 |
| compensated sweep | 0.38 | 1.06 |
| exhaustive search | 0.36 | 1.00 |

The compensated sweep removes 84 percent of nearest's loss and lands 6
percent above the exact optimum; the gap is the price of the greedy order.
The figure `fig_lm_gptq_toy` draws the two-coordinate slice of this case with
the loss ellipse, the three points, and the compensation direction.

**The brute-force check.** The check cell repeats the comparison on 1,000
random rows of six to eight weights with random positive-definite $H$ (a
Gaussian matrix product plus a small ridge), against
`d2l.brute_force_quantize`. Relative to the exhaustive optimum, the
compensated sweep's loss has mean 1.04, median 1.01 and maximum 1.27; the
nearest rule's mean is 4.1, median 2.6 and maximum 18.3. The compensated
loss was at or below the nearest loss on every row, as the check asserts,
and equalled the exhaustive optimum on 61 percent of the rows. The check is
exact in the comparison of losses (no tolerance beyond float evaluation),
and its message names the three losses whenever the assertion fails. The
greedy sweep is not optimal, and the gap is shown, not hidden.

**The 6,144-column layer.** The largest input width in Qwen3-1.7B is the
6,144 channels of `down_proj`, whose weight row is $2{,}048 \times 6{,}144$.
The objects and their sizes make the scaling question quantitative:

| object | shape | size | cost |
|---|---|---|---|
| Hessian $H$ | $6{,}144 \times 6{,}144$ | 37.7M entries, 151 MB fp32 | accumulated over the calibration |
| Cholesky of $H$ | one per layer | — | about $7.7 \times 10^{10}$ flops |
| factor rows read | $U$ upper, $6{,}144^2$ entries | 75 MB | once per layer if kept |
| one row's sweep | 6,144 columns | $1.9 \times 10^7$ multiply-adds | 6,144 steps serial, 48 blocks |
| layer's 2,048 rows | 2,048 sweeps | $3.9 \times 10^{10}$ multiply-adds | shared factor and Hessian |
| serial tail traffic | — | about 310 GB | reduced to about 2.4 GB by $B = 128$ |

The factorization is done once per linear, not once per row: the shared $H$
makes all 2,048 rows of `down_proj` read the same $U$. Factoring per row
would cost $2{,}048$ times as much, $1.6 \times 10^{14}$ flops for this layer
alone; the shared factor is what makes the sweep affordable. Across the model,
the 28 blocks have seven linears each — `q, k, v` and `o` with $d\_{\text{in}} = 2{,}048$, `gate, up` with $d\_{\text{in}} = 2{,}048$, `down` with
$d\_{\text{in}} = 6{,}144$ — and the total factorization work is about
$2.6 \times 10^{12}$ flops, four fifths of it in the 28 `down` factors.
The Hessian of `down_proj` is the only one above 100 MB; the notebook keeps
it on the host and moves it to the device for the Cholesky when the device's
free memory is under 10 GiB. With the block loop, the full pass over the
model (Hessian collection in the sequential order, 196 factorizations and
sweeps) takes about eleven minutes on one GPU, the packed checkpoint is about
1.1 GB, and the `FAST` path that sweeps the first eight blocks is the only
recompute shortcut the notebook offers.

### The Notebook and Its Claims <a id="gptq-notebook" name="gptq-notebook"></a>

The notebook asks how much of the round-to-nearest gap Hessian compensation
recovers at four and three bits, and how the answer depends on calibration.
It runs Qwen3-1.7B through the book's `d2l.GPT` module tree
(`d2l.load_qwen3`, [Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint))
with the 128-sequence calibration array of [Section 28.1](#sec_lm_quant_inference),
evaluates WikiText-2 test windows with `d2l.window_nll` and the task suite
`d2l.EvalSuite(['arc_challenge', 'hellaswag', 'arc_easy', 'piqa'], n=500, seed=0)`,
and also scores a held-out FineWeb-Edu slice. The main arms hold the
calibration, the order and the damping fixed and vary the grid:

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

The held-out FineWeb-Edu slice orders the arms the same way as WikiText-2 in
every pair; the task suite moves with the perplexity column, and its
intervals over 500 items per task are wider than the perplexity intervals,
which is why the perplexity is the primary metric here.

The claims that survive the noise are five. First, **GPTQ is below
round-to-nearest at three bits by the paired interval over windows in both
calibration draws, seeds 0 and 1**; the gap between 102.3 and 19.4 is far
outside any interval the draws produce. Second, **the gain grows as the grid
coarsens**: 0.66 perplexity points at W4 group 128, 3.68 at W4 per-channel,
and 82.9 at W3 group 128; the direction is stated with the measured
magnitudes and is the one the derivation predicts, since a coarser grid leaves
more for the free coordinates to compensate. Third, **more calibration helps
and saturates**, and **same-domain calibration helps most while random tokens
are worst**, as the calibration table shows. Fourth, **the proxy-loss ranking
of sites is compared with the single-site swap and reported even though they
disagree** on the middle of the order. Fifth, where GPTQ and AWQ are compared
— the same W4 and W3 arms — GPTQ is below AWQ at W3 group 128 and at W4
per-channel by intervals that exclude zero, while at W4 group 128 the
difference of 0.24 is stated only with its interval, which in the seed-0 draw
touches zero; an ordering is not claimed for that pair.

The implementation checks are separate from the model claims. The
brute-force check compares `d2l.gptq_quantize` with `d2l.brute_force_quantize`
on rows of six to eight weights and asserts that the compensated loss is at
most nearest's; the loss accumulator's sum of $\Delta^2/G\_{qq}$ increments
matches the directly evaluated reconstruction loss to float tolerance; the
blocked and serial sweeps agree on a small layer; and every packed tensor
round-trips through `d2l.dequantize` to the dequantized weight it came from.
The quantization rows are labelled **simulated (fake quantization)**: the
layer runs in BF16 with the quantized weights dequantized in the forward
pass, so the quality is the packed checkpoint's quality but no speed is
claimed from this section; the speed of the packed format is measured in
[Section 29.1](24_chapter_lm-12-inference.md#sec_lm_fast_decoder).

The additions are `d2l.accumulate_hessian`, `d2l.gptq_quantize`,
`d2l.quantize_model_gptq`, `d2l.obs_step` and `d2l.brute_force_quantize`.
The reused pieces are `d2l.fake_quant`, `d2l.pack_int4`, `d2l.effective_bits`,
`d2l.replace_linears`, `d2l.window_nll`, `d2l.calib_tokens` and
`d2l.compression_row` from [Section 28.1](#sec_lm_quant_inference),
`d2l.awq_search` from [Section 28.2](#sec_lm_outliers), `d2l.QTensor` and
`d2l.dequantize` from [Section 24.5](24_chapter_lm-07-finetuning.md#sec_lm_qlora),
and `d2l.paired_bootstrap` and `d2l.EvalSuite` from
[Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites). The
artifacts are the packed checkpoint `lm-c11-qwen3-1p7b-gptq-w4g128`, the
per-layer loss table `lm-c11-gptq-layer-losses-qwen3-1p7b`, the spectrum
table `lm-c11-gptq-spectrum-qwen3-1p7b`, and one `d2l.compression_row` per
configuration appended to `data/compression_report.jsonl`.

### Evaluation Protocol and the Packed Checkpoint <a id="gptq-eval-protocol" name="gptq-eval-protocol"></a>

Every perplexity in this section is a paired comparison over the same
non-overlapping 2,048-token WikiText-2 test windows, with the paired
bootstrap of `d2l.paired_bootstrap` on the per-window negative log
likelihoods; two arms are called different only when the interval excludes
zero, and the half-width is printed beside every table. The main arms are run
from two calibration draws, seeds 0 and 1, and an ordering is claimed only
when it holds in both; the calibration ablation is a single draw and says so.
The task suite reports the four accuracies with their own intervals over 500
items per task. Calibration and evaluation text never overlap: the calibration
array is FineWeb-Edu, the evaluation is WikiText-2 test and a disjoint
FineWeb-Edu slice, and the WikiText-2-train calibration rows of the ablation
use non-overlapping training windows. The one caveat that remains is labelled
in the text: calibrating on WikiText-2 train and evaluating on WikiText-2 test
is an in-domain comparison, not a generalization result.

**The packed checkpoint.** `lm-c11-qwen3-1p7b-gptq-w4g128` holds the body of
Qwen3-1.7B quantized at W4, group 128, with the group layout of
[Section 28.1](#sec_lm_quant_inference): two 4-bit codes per byte along the
input dimension, the even element in the high nibble, one BF16 scale and one
BF16 zero per group of 128 consecutive input channels. The effective bits
are $4 + (16 + 16)/128 = 4.25$ per body weight, which the notebook prints
with `d2l.effective_bits` beside the file size. Each quantized tensor is a
`d2l.QTensor` with the fields `codes`, `scales`, `zeros`, `block_size`, `shape`
and `bits` of [Section 24.5](24_chapter_lm-07-finetuning.md#sec_lm_qlora);
`d2l.dequantize` returns the weights the forward pass used, and the check
compares it against the quantized weights held by the in-memory model to
float tolerance before the file is written. The output head and the
embedding stay in 16 bits, as [Section 28.1](#sec_lm_quant_inference)
recommends; on a tied model they are one tensor, and the file's per-parameter
average is higher than 4.25 because of them. The file is about 1.1 GB,
committed when the storage budget allows and otherwise regenerated by the
notebook's `d2l.quantize_model_gptq` call in under fifteen minutes. Its
consumers are [Section 28.4](#sec_lm_rotations) (rotate, then quantize
against this baseline), [Section 28.5](#sec_lm_qat) (the post-training
comparator), [Section 28.6](#sec_lm_pruning) (the starting point of the
sweep that chooses zeros) and [Section 29.1](24_chapter_lm-12-inference.md#sec_lm_fast_decoder),
which loads it as its quantized target.

**Rounding conventions.** The asymmetric grid stores a scale and a zero per
group; the zero is rounded in the code's units before the codes are computed,
and the reference implementation's zero-point convention is checked against
the IST-DASLab oracle on one layer when `gptq` is importable, behind a
try/except that marks the row `n/a` otherwise. No weight is left as a small
residual after the sweep: the fixed columns are written explicitly from their
grid points, and the checks assert that every code is an integer in the
format's range. The written checkpoint's codes, scales and zeros are
re-checked by loading the `QTensor` back and comparing its dequantized
weights with the notebook's.

### Production Settings: What Shipped Checkpoints Store <a id="gptq-defaults" name="gptq-defaults"></a>

The notebook's recipe is one point in a space of settings that shipped
checkpoints choose differently. The table reads the released configurations
as text only — no weights are downloaded — beside the reference
implementation's defaults and this section's arms; the two Hugging Face
entries were read on 2026-11-24.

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

Three differences are worth naming. The **grid** of the reference and of most
shipped checkpoints is symmetric, with the zero fixed at the midpoint of the
codes and a single scale per group; the asymmetric grid used here stores both
a scale and a zero, which makes the effective bits 4.25 rather than 4.125 but
lets a group whose weights are not centred keep its range. The **act-order**
column marks the one-difference variant: the RedHatAI checkpoint is made by
llm-compressor's GPTQ after AWQ smoothing, with static act-order — the groups
are precomputed so the permuted order can live in contiguous group scales —
while this section's checkpoint is written in the natural order because the
`d2l.QTensor` layout has no index array. The **precision of the head and
embedding** is 16 bits everywhere: the "INT4" or "GPTQ-Int8" label names the
body's grid, not the whole file, and the effective bits of the whole file
must be computed with the untouched tensors counted at 16 bits, as the
chapter's writer notes warn. The `Qwen/Qwen3-1.7B-GPTQ-Int8` entry is a
shipped eight-bit checkpoint whose configuration is read as text; its
`desc_act: false` and `sym: true` are what most eight-bit GPTQ releases
carry.

### Related Methods and Contrasts <a id="gptq-relations" name="gptq-relations"></a>

The section's method sits in a small family, and each relative changes one
thing.

**Round-to-nearest** is the diagonal-Hessian limit: it is the Optimal Brain
Surgeon step with $H$ replaced by the identity, needs no calibration, and
leaves the reconstruction loss on the table. **AWQ** of
[Section 28.2](#sec_lm_outliers) keeps the same identity $XW^\top$ and
chooses per-channel scales from activation statistics before the grid; it
compensates through a rescaling rather than through the assignment of grid
points, and the two compose: the RedHatAI recipe smooths with AWQ before
running GPTQ. **SmoothQuant** likewise moves activation outliers into the
weights; it targets the activation grid, not the weight reconstruction.
**OBC** — Optimal Brain Compression — is the exact greedy quantizer behind
GPTQ: it chooses *which* coordinate to fix next by the smallest OBS cost and
recomputes the inverse accordingly; GPTQ fixes the order to one Cholesky
factor and uses lazy blocks, which is the approximation that makes a
billion-parameter model tractable. **SparseGPT** of
[Section 28.6](#sec_lm_pruning) is the same Hessian accumulation and the same
column sweep with a zero grid: pruning to a sparsity mask is reconstruction
with one grid point for the pruned weights, and the section reuses
`d2l.accumulate_hessian` and the sweep. **Quantization-aware training** of
[Section 28.5](#sec_lm_qat) takes the other route: it changes the weights
themselves through a simulated quantizer, recovering what no calibration
reconstructs. **Rotations** of [Section 28.4](#sec_lm_rotations) pre-process
the layer so that its inputs are incoherent, and GPTQ run after a rotation is
their combination. The axis that distinguishes GPTQ from all of them is that
it fixes the grid (given by the bit width, group and scale rule) and chooses
the grid point assignment by minimizing the layer's quadratic loss, with no
training and no gradients.

### Limits of the Evidence <a id="gptq-limits" name="gptq-limits"></a>

The evidence is one family, one evaluation and one implementation. The model
is Qwen3-1.7B through the book's module tree; the primary metric is WikiText-2
test perplexity at 2,048-token windows, with a four-task suite and a held-out
FineWeb-Edu slice as checks. A different family can place its outliers and
its correlations differently — [Section 28.2](#sec_lm_outliers) found the
site survey's locations to be Qwen3's, not the literature's — and the arm
ordering would have to be re-measured rather than assumed. The quality is
the packed checkpoint's quality evaluated through fake quantization in the
book's forward pass; no speed is claimed here, and the kernel's behavior on
the packed format is [Section 29.1](24_chapter_lm-12-inference.md#sec_lm_fast_decoder)'s
measurement. The calibration ablation is one draw of seed 0; the main arms
have two draws, and the paired interval over windows is narrow enough that
differences of a few hundredths are called only when they survive both. The
proxy loss is a local open-loop measure and its disagreement with the
single-site swap is reported as evidence of how loose it is. The brute-force
check validates the small-row arithmetic, not the greedy sweep's gap on the
6,144-column layer. The WikiText-2 train calibration is in-domain and is
labelled so. And the output head and embedding are left in 16 bits, so every
perplexity here is for a body quantized at the stated width, not for a file
in which every parameter is at that width.

### Open Questions <a id="gptq-open" name="gptq-open"></a>

**Mixture-of-experts layers.** In a sparse mixture, each expert's linear
layers see only the tokens routed to that expert, so a calibration of
262,144 tokens leaves each expert a fraction of them; the Hessian of an
expert's `down` projection is estimated from fewer effective tokens than its
width, and the rank and damping arguments return. Calibrating Qwen3-30B-A3B's
or gpt-oss-20b's experts, with the router's load as the sampling weight, is
the open measurement; the exercise names it.

**Finer block formats.** The block-scaled formats of
[Section 28.5](#sec_lm_qat) use groups of 16 or 32 with scale formats that
are not a single fp16 number; whether the GPTQ sweep benefits from those
finer grids, and how it composes with a rotation whose blocks are group-sized
([Section 28.4](#sec_lm_rotations)), is not settled by this section's
group-128 arms.

**Order and kernels.** Act-order helps where it is measured, but a permuted
order costs an indirection or a static-group layout in the kernel; a learned
or proxy-driven order that respects the contiguous groups, and a kernel that
reads `g_idx` at no cost, are both open.

**Calibration from the pretraining stream.** The calibration here is a fixed
external array; calibrating from the model's own pretraining mixture, or
online as layers are quantized in the sequential pass, changes the token
statistics without changing the method.

**Bit allocation by proxy loss.** The local loss is too loose to replace the
swap, but it is cheap enough to rank layers; whether a mixed-precision
allocation driven by the per-layer proxy loss beats a uniform grid at the
same bytes, and on which metric, is the question the closing section's
metric asks.

### A Checklist for a GPTQ Run <a id="gptq-checklist" name="gptq-checklist"></a>

1. **Fix the calibration tokens** before anything else: size, domain, seed,
   and make them disjoint from every evaluation window; write the count of
   tokens beside the width of each layer's input.
2. **Accumulate $H$ in fp32** with a running normalization; assert symmetry
   and positive semidefiniteness, and check that the diagonal equals the
   measured activation energy of each channel.
3. **Read the rank and the spectrum** of $H$: if the tokens are fewer than
   the width, expect a null space; choose damping as a fraction of the mean
   diagonal and sweep it on a validation slice, never on the test windows.
4. **Use the sequential pass** in the dependency order, forward, accumulate,
   quantize, replace, and record that the non-sequential variant was not
   used for the headline rows.
5. **Choose the grid, group size, bit width and packing layout** before the
   sweep; print `d2l.effective_bits` and keep `lm_head` and embeddings in 16
   bits unless the question is about them.
6. **Factor once per linear**, keep the factor and the Hessian on the host
   when memory is tight, use the block loop with $B = 128$, and assert the
   blocked loop against the serial loop on a small layer.
7. **Run the implementation checks**: brute force on rows of six to eight
   weights, the sum of $\Delta^2/G\_{qq}$ increments against the direct loss,
   the dequantized checkpoint against the forward pass's weights, and no
   residual codes below the format's range.
8. **Compare on the same evaluation** against round-to-nearest and AWQ, with
   paired intervals over windows, two calibration seeds and the task suite;
   state orderings only where both seeds and the interval agree.
9. **Record the proxy losses** per layer and site, and when interpreting them
   run the single-site swap; report a disagreement between the two rankings
   rather than choosing one.
10. **Pack and name the artifact** with the configuration in its name,
    append its row to `data/compression_report.jsonl`, label the result
    simulated unless a real kernel measured it, and claim no speed from the
    fake-quantized path.

### What the Section Establishes <a id="gptq-closing" name="gptq-closing"></a>

A linear layer's quantization error is the quadratic form
$\delta^\top H \delta$ with $H = X^\top X$, shared by every output row and
conditioned as the square of the design's. Fixing one weight to a grid point
costs $\Delta^2/G\_{qq}$ and moves the remaining weights along a column of
$G = H^{-1}$; the Schur complement removes the fixed coordinate; with a fixed
column order the successive Schur complements are the trailing blocks of one
upper Cholesky factor of $H^{-1}$, so one factorization per layer serves
every row and every step. Damping adds $\lambda$ to the diagonal, makes the
factor exist for a rank-deficient calibration, and interpolates the solution
from the undamped OBS sweep to round-to-nearest as $\lambda$ grows. Lazy
blocks of $B$ columns turn the serial rank-one tail updates into one matrix
product per block, cutting passes over the trailing weights by $B$ and
raising the arithmetic intensity by the same factor; act-order permutes the
columns by activation energy and costs the contiguous group layout unless
the format carries a `g_idx` or static groups. Calibration is part of the
method: fp32 accumulation, the sequential propagation of quantized weights,
enough tokens to saturate, the right domain, and the random-token control.
The local reconstruction loss predicts model quality only loosely: the
site-type rankings of the proxy ratio and of the single-site swap agree at
the ends and disagree in the middle, and the disagreement is evidence about
both. The notebook's W4 group-128 model recovers 0.66 of the 1.79
perplexity points that round-to-nearest loses to BF16, at W3 the recovery is
82.9 of 90.9, and the packed checkpoint is the target the rest of the
compression chapter measures against.

<!-- Figure slot: fig_lm_gptq_toy: the six-weight row: nearest, compensated and exhaustive points on the loss ellipse of H for two coordinates. -->
<!-- Figure slot: fig_lm_gptq_proxy: proxy-loss ratio GPTQ over nearest by layer and linear type. -->
<!-- Figure slot: fig_lm_gptq_calib: perplexity against calibration size by domain with the paired interval against nearest. -->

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
| $e\_q$, $e\_q^\top \delta = \Delta$ | unit vector and the constraint fixing coordinate $q$ |
| $c$, $\Delta = c - w\_q$ | the chosen grid point and the error it commits |
| $U$ | upper Cholesky factor of $G$, with $G = U^\top U$ |
| $L$ | lower Cholesky factor of $H + \lambda I$, with $U = L^{-\top}$ |
| $\lambda$ | damping added to the diagonal, $0.01 \times \mathrm{mean}(\mathrm{diag}(H))$ by default |
| $B$ | lazy block size, 128 in the notebook |
| $\rho\_l$ | proxy-loss ratio of layer $l$, GPTQ over round-to-nearest |

### Reading the Section's Claims <a id="gptq-reading" name="gptq-reading"></a>

The section makes four kinds of statements, and they carry different
warrant. The **identities** — the trace form of the layer loss, the OBS step
$\delta = (\Delta/G\_{qq}) G e\_q$ with cost $\Delta^2/G\_{qq}$, the
Schur downdate, the trailing-block reading of the Cholesky sweep, and the
blocked update's equality with the serial one in exact arithmetic — are
derivations, and the hand cases check them on numbers small enough to
recompute. The **implementation checks** — brute force on rows of six to
eight weights, the increment sum against the directly evaluated loss and the
dequantized checkpoint against the forward pass's weights — are exact to
float tolerance and fail loudly. The **model claims** — perplexities and
suite scores in the tables — are measured through simulated (fake)
quantization on Qwen3-1.7B with paired intervals over 2,048-token windows
and two calibration draws for the main arms; they are labelled simulated and
no speed is claimed from them. The **directions from the literature** — that
coarser grids lose more, that more calibration helps until saturation, that
same-domain calibration is best and random tokens worst — are stated where
the section's magnitude agrees with the citation, and the magnitudes are the
notebook's, not the paper's. Where the section reports a disagreement (the
proxy-loss ranking against the single-site swap) or a result that does not
reach the interval (the GPTQ-against-AWQ comparison at W4 group 128), it is
reported as measured. The closing question — whether a better local
reconstruction loss is a better model — is left with the evidence the tables
give: the local loss ranks the same sites at the extremes, disagrees in the
middle, and the model's perplexity is the arbiter.

### Summary <a id="summary-3" name="summary-3"></a>

- A layer's reconstruction loss is
  $L(\hat{W}) = \lVert XW^\top - X\hat{W}^\top\rVert\_F^2 = \sum\_o (w\_o - \hat{w}\_o)^\top H (w\_o - \hat{w}\_o)$
  with $H = X^\top X = \sum\_t x\_t x\_t^\top$ shared by every output row;
  round-to-nearest is optimal only when $H$ is diagonal, and the
  off-diagonals are the correlations the compensation exploits.
- $H$ has $\kappa(H) = \kappa(X)^2$, rank at most $\min(N, d\_{\text{in}})$,
  and a null space whenever the calibration tokens are fewer than the input
  channels; damping $H + \lambda I$ with $\lambda = 0.01 \times$ the mean
  diagonal makes the factor exist, bounds the updates, and pulls the
  solution from the OBS sweep toward round-to-nearest as $\lambda$ grows.
- Fixing coordinate $q$ at a grid point costs $\Delta^2/[H^{-1}]\_{qq}$ and
  moves every free weight $j$ by $\Delta G\_{jq}/G\_{qq}$; the free inverse
  is downdated by the Schur complement
  $G\_{FF} - g\_F g\_F^\top / G\_{qq}$, and the total loss equals the sum of
  the step costs $\Delta^2/G\_{qq}$.
- With a fixed column order the successive Schur complements are the
  trailing blocks of one upper Cholesky factor $G = U^\top U$, so the update
  is $w\_j \leftarrow w\_j - (w\_q - c\_q) U\_{qj}/U\_{qq}$ for $j > q$ and
  one factorization per layer replaces the sequence of inverses.
- Lazy blocks of $B = 128$ columns update the tail with one rank-$B$ matrix
  product per block, cutting the passes over the trailing weights from
  $d\_{\text{in}}$ to $d\_{\text{in}}/B$ at unchanged arithmetic: the
  $6{,}144$-column `down_proj` moves about 310 GB serially and 2.4 GB
  blocked; act-order permutes columns by activation energy and breaks the
  contiguous group layout unless the format carries `g_idx` or static groups.
- Calibration is part of the method: accumulate $H$ in fp32 with a running
  normalization, quantize the layers in the sequential dependency order
  `q, k, v`, `o`, `gate, up`, `down` so each Hessian sees the quantized
  prefix, use enough tokens to saturate (128 sequences here), the right
  domain, and a random-token control; at W4 group 128, 128 sequences of
  FineWeb-Edu give 12.55 against round-to-nearest's 13.21 and BF16's 11.42.
- The gain grows as the grid coarsens: 0.66 perplexity points at W4 group
  128, 3.68 at W4 per-channel, 82.9 at W3 group 128; the packed checkpoint
  `lm-c11-qwen3-1p7b-gptq-w4g128` uses the 11.1 int4 layout (group 128, bf16
  scale and zero, 4.25 effective bits) with the head and embedding in 16
  bits, and its quality is simulated, not a speed.
- The local loss is a loose proxy: the site ranking by proxy ratio (`down`,
  `o`, `q, k, v`, `gate, up`) agrees with the single-site swap at the ends
  and disagrees in the middle (`o` first by swap), and the two rankings are
  reported together.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(check) One Hessian, one factor.** Show from
   $L(\hat{W}) = \vert XW^\top - X\hat{W}^\top\vert\_F^2$ that every output row
   of a layer shares the same $H$, and explain why the Cholesky factor used
   by the sweep is therefore computed once per layer and not once per row;
   say what changes if the quantizer chooses a different group scale per
   row.
1. **(check) Rank and the null space.** What is the maximum rank of $H$ for a
   6,144-channel input calibrated on 4,096 tokens? Explain what the loss
   equals for an error in the null space and what GPTQ's sweep does on those
   coordinates once the damping is positive; say why the undamped Cholesky
   fails there.
1. **(derive) The Schur-complement downdate.** From the block-inverse formula
   for a positive-definite matrix $H$ partitioned into coordinate $q$ and
   the rest $F$, derive
   $G\_{FF}^{(q)} = G\_{FF} - G\_{Fq} G\_{qF}/G\_{qq}$ and show it is the
   inverse of the conditional Hessian $H\_{FF} - H\_{Fq} H\_{qF}/H\_{qq}$.
   Use it to check that the two-weight example's remaining free diagonal is
   exactly 1.
1. **(derive) Lazy blocks and intensity.** Show that a block of $B$ columns
   reduces the number of passes over the trailing weight matrix from
   $d\_{\text{in}}$ to $d\_{\text{in}}/B$ at the same arithmetic, and that
   the update's arithmetic intensity rises from about one multiply-add per
   weight moved to about $B$; evaluate the traffic for the
   $6{,}144 \times 2{,}048$ `down_proj` at $B = 128$.
1. **(measure) Proxy loss against activation energy.** For each layer,
   correlate the proxy-loss ratio $\rho\_l$ with the activation energy
   $\sum\_j H\_{jj}$ of the layer's input, with and without act-order, and
   report whether the sites with more channel-energy variance gain more from
   compensation.
1. **(measure) Calibration size against damping.** Run calibration sizes 1,
   2, 4 and 16 sequences against damping from 0 to $10^{-1}$, predict from
   the rank argument where the undamped sweep starts to fail, and compare the
   predicted threshold with the measured loss and the factorization's success.
1. **(derive) The two-weight case.** Repeat the two-coordinate example of
   the ellipse subsection with $H = \begin{pmatrix} 2 & 0.8 \\ 0.8 & 1 \end{pmatrix}$,
   $w = (1.15, 0.6)$ and levels $\lbrace -1, -1/3, 1/3, 1 \rbrace$: verify
   the nearest loss 0.1801, the compensated loss 0.109 with coordinate 1
   first, the reverse order's return to 0.1801, and that the sum of the two
   increments equals the directly evaluated loss.
1. **(open) Calibration for mixture-of-experts layers.** For Qwen3-30B-A3B
   or gpt-oss-20b, where each expert sees only its routed fraction of the
   calibration tokens, measure the effective token count per expert, its
   Hessian rank and damping need, and whether routing-weighted calibration
   recovers the dense case's gain.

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
