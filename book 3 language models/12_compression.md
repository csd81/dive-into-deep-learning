# Model Compression <a id="chap_lm_compression" name="chap_lm_compression"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
  - [Below Three Bits: Codebooks and Lattices](#fr-codebooks)
  - [Lossless Compression: Exponent Coding](#fr-lossless)
  - [What the Chapter's Methods Look Like at Scale](#fr-scale)
- [Quantization for Inference](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference)
  - [From Fine-Tuning to Inference](12_compression-01-quantization-for-inference.md#q-inference)
  - [Granularity and Effective Bits](12_compression-01-quantization-for-inference.md#q-granularity)
  - [Weight-Only and Weight-and-Activation Quantization](12_compression-01-quantization-for-inference.md#q-kernels)
  - [GGUF Block Formats](12_compression-01-quantization-for-inference.md#q-gguf)
  - [Bits against Parameters](12_compression-01-quantization-for-inference.md#q-pareto)
  - [What the Notebook Measures](12_compression-01-quantization-for-inference.md#q-notebook)
  - [Summary](12_compression-01-quantization-for-inference.md#summary)
  - [Exercises](12_compression-01-quantization-for-inference.md#exercises)
- [Activation Outliers and Equivalent Rescaling](12_compression-01-quantization-for-inference.md#sec_lm_outliers)
  - [Where the Outliers Live](12_compression-01-quantization-for-inference.md#out-sites)
  - [Mixed Decomposition](12_compression-01-quantization-for-inference.md#out-mixed)
  - [The Rescaling Identity](12_compression-01-quantization-for-inference.md#out-identity)
  - [Where the Scale Can Be Fused](12_compression-01-quantization-for-inference.md#out-fuse)
  - [AWQ and Weight-Only Rescaling](12_compression-01-quantization-for-inference.md#out-awq)
  - [Why Granularity Decides the Gain](12_compression-01-quantization-for-inference.md#out-granularity)
  - [What the Notebook Measures](12_compression-01-quantization-for-inference.md#out-notebook)
  - [Summary](12_compression-01-quantization-for-inference.md#summary-2)
  - [Exercises](12_compression-01-quantization-for-inference.md#exercises-2)
- [Reconstruction-Based Quantization](12_compression-01-quantization-for-inference.md#sec_lm_gptq)
  - [The Layer-Wise Objective](12_compression-01-quantization-for-inference.md#gptq-objective)
  - [One Weight at a Time: Optimal Brain Surgeon](12_compression-01-quantization-for-inference.md#gptq-obs)
  - [The Two-Weight Case and the Loss Ellipse](12_compression-01-quantization-for-inference.md#gptq-ellipse)
  - [GPTQ and Its Three Changes](12_compression-01-quantization-for-inference.md#gptq-algorithm)
  - [The Cholesky Sweep in Detail](12_compression-01-quantization-for-inference.md#gptq-cholesky-detail)
  - [Conditioning, Rank and Damping](12_compression-01-quantization-for-inference.md#gptq-conditioning-detail)
  - [Lazy Blocks, Arithmetic Intensity and Act-Order](12_compression-01-quantization-for-inference.md#gptq-blocks-detail)
  - [Calibration: Size, Domain and the Sequential Path](12_compression-01-quantization-for-inference.md#gptq-calibration)
  - [Calibration in Detail](12_compression-01-quantization-for-inference.md#gptq-calibration-detail)
  - [The Local Loss as a Proxy](12_compression-01-quantization-for-inference.md#gptq-proxy)
  - [Worked Cases: Six Weights and a 6,144-Column Layer](12_compression-01-quantization-for-inference.md#gptq-worked)
  - [The Notebook and Its Claims](12_compression-01-quantization-for-inference.md#gptq-notebook)
  - [Evaluation Protocol and the Packed Checkpoint](12_compression-01-quantization-for-inference.md#gptq-eval-protocol)
  - [Production Settings: What Shipped Checkpoints Store](12_compression-01-quantization-for-inference.md#gptq-defaults)
  - [Related Methods and Contrasts](12_compression-01-quantization-for-inference.md#gptq-relations)
  - [Limits of the Evidence](12_compression-01-quantization-for-inference.md#gptq-limits)
  - [Open Questions](12_compression-01-quantization-for-inference.md#gptq-open)
  - [A Checklist for a GPTQ Run](12_compression-01-quantization-for-inference.md#gptq-checklist)
  - [What the Section Establishes](12_compression-01-quantization-for-inference.md#gptq-closing)
  - [Notation for This Section](12_compression-01-quantization-for-inference.md#gptq-notation)
  - [Reading the Section's Claims](12_compression-01-quantization-for-inference.md#gptq-reading)
  - [Summary](12_compression-01-quantization-for-inference.md#summary-3)
  - [Exercises](12_compression-01-quantization-for-inference.md#exercises-3)
- [Rotations and Incoherence](12_compression-02-rotations-and-incoherence.md#sec_lm_rotations)
  - [The Coordinate System of an Outlier](12_compression-02-rotations-and-incoherence.md#rot-why)
  - [Hadamard Matrices and the Fast Transform](12_compression-02-rotations-and-incoherence.md#rot-hadamard)
  - [Incoherence](12_compression-02-rotations-and-incoherence.md#rot-incoherence)
  - [Why Random Signs](12_compression-02-rotations-and-incoherence.md#rot-random)
  - [The Concentration Bound](12_compression-02-rotations-and-incoherence.md#rot-bound)
  - [Computational Invariance](12_compression-02-rotations-and-incoherence.md#rot-invariance)
  - [The Four Rotation Sites](12_compression-02-rotations-and-incoherence.md#rot-sites)
  - [Online Rotations and the Kernel](12_compression-02-rotations-and-incoherence.md#rot-online)
  - [What the Rotation Does to the Grid](12_compression-02-rotations-and-incoherence.md#rot-grids)
  - [Rate, Distortion and the Lattice Gap](12_compression-02-rotations-and-incoherence.md#rot-rate)
  - [Learned Rotations](12_compression-02-rotations-and-incoherence.md#rot-learned)
  - [The Exactness Test](12_compression-02-rotations-and-incoherence.md#rot-exactness)
  - [Spread in Practice](12_compression-02-rotations-and-incoherence.md#rot-spread-detail)
  - [The Notebook and Its Claims](12_compression-02-rotations-and-incoherence.md#rot-notebook)
  - [The Arms and the Protocol](12_compression-02-rotations-and-incoherence.md#rot-arms)
  - [Worked Cases: A 2,048-Wide Vector and a Head](12_compression-02-rotations-and-incoherence.md#rot-worked)
  - [Production Settings: What Implementations Do](12_compression-02-rotations-and-incoherence.md#rot-defaults)
  - [Related Methods and Contrasts](12_compression-02-rotations-and-incoherence.md#rot-relations)
  - [Limits of the Evidence](12_compression-02-rotations-and-incoherence.md#rot-limits)
  - [Open Questions](12_compression-02-rotations-and-incoherence.md#rot-open)
  - [A Checklist for a Rotated Quantization Run](12_compression-02-rotations-and-incoherence.md#rot-checklist)
  - [What the Section Establishes](12_compression-02-rotations-and-incoherence.md#rot-closing)
  - [Notation for This Section](12_compression-02-rotations-and-incoherence.md#rot-notation)
  - [Reading the Section's Claims](12_compression-02-rotations-and-incoherence.md#rot-reading)
  - [Summary](12_compression-02-rotations-and-incoherence.md#summary-4)
  - [Exercises](12_compression-02-rotations-and-incoherence.md#exercises-4)
- [Quantization-Aware Training and Native Low-Bit Formats](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_qat)
  - [Fake Quantization and the Latent Weight](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-fake)
  - [The Straight-Through Estimator](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-ste)
  - [Learnable Scales and the One-Difference Refinement](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-scales)
  - [The Cost of Training Through a Quantizer](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-memory)
  - [The Fair Comparison](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-fair)
  - [Quantization-Aware Distillation](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-distill)
  - [Block-Scaled Formats: MXFP4, NVFP4 and MXFP8](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-formats)
  - [The MX Scale Rule and Its Clipping](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-mx-rule)
  - [What a Released Model Stores](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-shipped)
  - [Ternary Weights: BitNet b1.58](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-ternary)
  - [Conversion and the Exactness Check](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-convert)
  - [Worked Cases](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-worked)
  - [The Notebook and Its Claims](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-notebook)
  - [The Arms and the Protocol](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-arms)
  - [Production Settings and Libraries](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-defaults)
  - [Related Methods and Contrasts](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-relations)
  - [Limits of the Evidence](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-limits)
  - [Open Questions](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-open)
  - [A Checklist for a QAT Run](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-checklist)
  - [What the Section Establishes](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-closing)
  - [Notation for This Section](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-notation)
  - [Reading the Section's Claims](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#qat-reading)
  - [Summary](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#summary-5)
  - [Exercises](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#exercises-5)
- [Pruning and Sparsity](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_pruning)
  - [Four Granularities of Removal](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-granularities)
  - [Saliency: Magnitude, Wanda and SparseGPT](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-saliency)
  - [What Zeroing Costs: Diagonal against Compensated](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-cost)
  - [The 2:4 Pattern and Its Bytes](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-24)
  - [Arithmetic Intensity and the 2:4 Roofline](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-roofline)
  - [Structured Pruning: Width and Depth](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-structured)
  - [Recovery by Distillation](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-recovery)
  - [Which Blocks Go: The Influence Profiles](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-influence)
  - [The Notebook and Its Claims](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-notebook)
  - [The Arms and the Protocol](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-arms)
  - [The Chapter's Closing Table](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-chapter-table)
  - [Worked Cases](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-worked)
  - [Production Settings and Libraries](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-defaults)
  - [Related Methods and Contrasts](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-relations)
  - [Limits of the Evidence](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-limits)
  - [Open Questions](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-open)
  - [A Checklist for a Pruning Run](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-checklist)
  - [What the Section Establishes](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-closing)
  - [Notation for This Section](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-notation)
  - [Reading the Section's Claims](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-reading)
  - [Summary](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#summary-6)
  - [Exercises](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#exercises-6)

In [Quantized Fine-Tuning](08_finetuning.md#sec_lm_qlora) the reader stored a frozen model in four bits so that a fine-tuning run would fit, and the model ran no faster. A served model has to be fast, its activations enter the arithmetic, and it is judged on held-out quality at a stated speed. This chapter builds, one mechanism at a time, the methods that compress a trained model for that purpose, and checks each against brute force, an exact identity, or a paired interval.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a> <a id="sec_lm_compression_fr" name="sec_lm_compression_fr"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, take MIT 6.5940, Grootendorst's *A Visual Guide to Quantization* and the
torchao documentation. Between them they give the lecture sequence and labs,
the visual vocabulary of scales and outliers, and the production kernels of
every format. The Further Reading section is a reading notebook with two short
cells and no training run.

**Courses and tutorials**

- [MIT 6.5940 TinyML and Efficient AI Computing](https://hanlab.mit.edu/courses/2026-fall-65940) follows the order of quantization, pruning and distillation, and its labs implement linear and k-means quantization by hand; the chapter follows that ordering from [Quantization for Inference](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference) to [Pruning and Sparsity](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_pruning).
- The [EMNLP 2025 tutorial on efficient inference for LLMs](https://aclanthology.org/2025.emnlp-tutorials.1/) gives the taxonomy that checks the chapter's coverage, and Alex Smola's [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/) gives the memory-traffic framing from lossless coding to weight compression.
- Maarten Grootendorst's [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization) supplies the vocabulary of absmax, zero points, outliers and calibration behind the figures of [Quantization for Inference](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference) and [Activation Outliers and Equivalent Rescaling](12_compression-01-quantization-for-inference.md#sec_lm_outliers).

**Libraries and specifications**

- [torchao](https://github.com/pytorch/ao) and its [documentation](https://docs.pytorch.org/ao/stable/index.html) are the production API for weight-only and weight-and-activation quantization, quantization-aware training and sparsity, used through [Quantization for Inference](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference), [Quantization-Aware Training and Native Low-Bit Formats](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_qat) and [Pruning and Sparsity](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_pruning).
- [llm-compressor](https://github.com/vllm-project/llm-compressor) and [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) provide calibration and deployment workflows for serving stacks (SmoothQuant and AWQ in [Activation Outliers and Equivalent Rescaling](12_compression-01-quantization-for-inference.md#sec_lm_outliers), GPTQ settings in [Reconstruction-Based Quantization](12_compression-01-quantization-for-inference.md#sec_lm_gptq), NVFP4 and pruning later); read them for their defaults, not run on the T1 path.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) document the block formats of [Quantization for Inference](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference) and are the deployment target of inference on a CPU in Chapter 29.

A reader who has rescaled the activation outliers of
[Section 28.2](12_compression-01-quantization-for-inference.md#sec_lm_outliers),
reconstructed the weights of [Section 28.3](12_compression-01-quantization-for-inference.md#sec_lm_gptq),
rotated the residual stream of [Section 28.4](12_compression-02-rotations-and-incoherence.md#sec_lm_rotations), trained
through the quantizer of [Section 28.5](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_qat) and pruned a model in
[Section 28.6](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_pruning) has met the methods the chapter can teach in
a section each. Four questions are left outside that core: what lies below
three bits, what can be compressed without any loss at all, how pruning and
distillation are done at the scale of a model family, and how the
bits-against-parameters question is settled across model sizes. This
notebook is the reading for those four, two short cells and no training run:
each entry names what the work adds to the chapter and what it costs, and
the closing question is which of these a new hardware format will make
obsolete.

### Below Three Bits: Codebooks and Lattices <a id="fr-codebooks" name="fr-codebooks"></a>

The scalar grids of [Section 28.1](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference)
spend about 0.25 bits per coordinate more than the Gaussian rate-distortion
bound at high rate, the shaping gap that
[Rate, Distortion and the Lattice Gap](12_compression-02-rotations-and-incoherence.md#rot-rate) derived as
$\frac{1}{2}\log\_2(\pi e/6)$ and left to the lattice codebook exercise. At
two bits that gap is a sixth of the rate. Two methods replace the scalar
grid with a **vector codebook**: each block of coordinates is replaced by
the index of the nearest entry of a book of representative blocks.

**QuIP#** keeps the randomized Hadamard incoherence processing of
[Section 28.4](12_compression-02-rotations-and-incoherence.md#sec_lm_rotations) and replaces the scalar grid with an
$E\_8$ lattice codebook, sixteen bits for eight coordinates (two bits per
weight). What it adds to [Section 28.4](12_compression-02-rotations-and-incoherence.md#sec_lm_rotations) is the shaping
gain of a lattice over the scalar grid at matched bits; what it costs is a
table lookup per block, a codebook held in memory, and a kernel that gathers
the lattice points rather than multiplying integers. **AQLM** (Egiazarian et
al.) generalises the codebook to an *additive* one: a block is the sum of
one entry from each of several small codebooks, so two short indices
address a far larger set of representable blocks than one index from a single
book could. What it adds to the scalar grid is the same rate-distortion gain
at very low widths (two bits per weight and below), bought with several
gathers per block and a beam-search encoder at quantization time. Both work
on the post-rotation coordinates of the chapter's [Section 28.4](12_compression-02-rotations-and-incoherence.md#sec_lm_rotations).

The first cell defines `d2l.kmeans_vq`, the book's small vector-quantization
routine: blocks of `block` weights, `k` centroids trained by k-means, and
$\log\_2 k / \text{block}$ bits per weight. The cell runs it on one rotated
`down_proj` of Qwen3-1.7B against the scalar grid at equal bits.

```python
%%tab pytorch
#@save
def kmeans_vq(W, block=4, k=256, iters=20, seed=0):
    """Vector codebook for blocks of `block` weights; log2(k)/block bits per weight."""
    gen = torch.Generator(device=W.device).manual_seed(seed)
    X = W.reshape(-1, block).float()
    C = X[torch.randperm(len(X), generator=gen, device=W.device)[:k]].clone()
    for _ in range(iters):
        idx = torch.cdist(X, C).argmin(1)
        for j in range(k):
            m = idx == j
            if bool(m.any()):
                C[j] = X[m].mean(0)
    idx = torch.cdist(X, C).argmin(1).reshape(W.shape[0], -1)
    err = ((C[idx.reshape(-1)] - X) ** 2).sum() / (X ** 2).sum()
    return idx, C, float(err)
```

On the rotated weights the cell prints relative squared error 0.112 for the
scalar four-level grid at two bits, 0.083 for blocks of four with 256
centroids (two bits), and 0.118 for blocks of eight with 4,096 centroids
(1.5 bits). The two-bit vector codebook closes about a quarter of the
distance from the scalar grid's 0.112 toward the Gaussian bound's 0.0625,
and the 1.5-bit codebook comes within five percent of the two-bit scalar
grid — the rate-distortion gap turned into bits saved, at the cost of the
lookup kernel the two papers supply.

### Lossless Compression: Exponent Coding <a id="fr-lossless" name="fr-lossless"></a>

Not every compression loses accuracy. A BF16 weight is one sign bit, eight
exponent bits and seven mantissa bits, and the exponents of a trained weight
matrix are far from uniform: most weights share a narrow band of exponents,
so their **entropy** is about three bits rather than eight. **DFloat11**
(Dynamic-Length Float) keeps the sign and mantissa raw and Huffman-codes the
exponent, reconstructing every BF16 weight exactly. If the exponent entropy
is 3.1 bits, the coded weight costs $8 + 3.1 = 11.1$ bits against 16, a ratio
of 0.69 — the "70% size, 100% accuracy" of the paper's title, about 31
percent saved with no change to any weight. **ZipNN** adds file-level
lossless coding for tensors of any type, a byte-plane transform with an
entropy code, saving less on weights but applying to the whole checkpoint
without a model change. What the lossless methods add to the chapter is a
floor no lossy format needs to beat but every lossy deployment can stack
under: quantize, then code the result exponentially, and nothing further is
lost.

The second cell encodes and decodes a 4,194,304-weight BF16 slice bit for
bit with `d2l.df11_encode` and `d2l.df11_decode` and prints the whole-model
ratio from exponent histograms.

```python
%%tab pytorch
#@save
def bf16_fields(x):
    """Sign, 8-bit exponent and 7-bit mantissa of a bfloat16 tensor."""
    u = x.view(torch.int16).view(torch.uint16)
    return (u >> 15) & 1, (u >> 7) & 255, u & 127

#@save
def entropy_bits(counts):
    """Shannon entropy in bits of a histogram."""
    p = counts.float() / counts.sum()
    p = p[p > 0]
    return float(-(p * torch.log2(p)).sum())

#@save
def df11_encode(x):
    """Huffman code over exponents, sign and mantissa raw: about 11 bits per weight."""
    sign, exp, man = bf16_fields(x)
    code = huffman_codes(torch.bincount(exp.reshape(-1), minlength=256))
    return huffman_encode(exp.reshape(-1), code), code, sign.reshape(-1), man.reshape(-1)

#@save
def df11_decode(bits, code, sign, man, shape):
    exp = huffman_decode(bits, code, sign.numel()).to(torch.uint8)
    u = (sign << 15) | (exp << 7) | man
    return u.view(torch.int16).view(torch.bfloat16).reshape(shape)
```

The slice round-trips bit for bit (`torch.equal` on the decode), its exponent
entropy is 3.1 bits, and the whole-model ratio computed from the exponent
histograms is 0.69 for Qwen3-1.7B in BF16. The decompression cost at batch one
is named, not measured: every weight read must be Huffman-decoded before the
multiply, and whether the 31 percent of bytes saved pays for the decoder is a
kernel question this book does not answer. The optional production comparison
gates `DFloat11/Qwen3-4B-DF11` against `Qwen/Qwen3-4B` on eight prompts with
greedy decoding behind the `dfloat11` wheel and a try/except that marks the
row `n/a` when it is absent: the weights are lossless, and bit-identical
outputs additionally require the same kernels, so a difference in outputs is
a difference of arithmetic order, not of the compression.

### What the Chapter's Methods Look Like at Scale <a id="fr-scale" name="fr-scale"></a>

**Pruning and distillation at the scale of a model family.** The structured
recovery of [Section 28.6](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_pruning) trains LoRA adapters for 300
steps; **Minitron** (Muralidharan et al.) produces whole families from one
parent — an 8B and a 4B model from a 15B teacher, for example — by depth and
width pruning followed by full-weight distillation from the parent on a
small fraction of the pretraining tokens. What it adds to
[Recovery by Distillation](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#prune-recovery) is the scale version of the same
recipe: the student is not a LoRA correction but a full model, the teacher is
the parent itself, and the family shares one token budget; what it costs is
full-weight training rather than the two-minute recovery.

**Bits against parameters across sizes.** The **k-bit inference scaling laws**
(Dettmers and Zettlemoyer) compare models of many sizes and quantization
methods at a fixed total number of bits — the trade a deployment actually
faces — and find four bits close to optimal across the range: at a fixed bit
budget, the larger model at four bits beats a smaller model at eight, and
three bits loses accuracy faster than four. It is the reading behind the
fixed-memory sweep of
[Section 28.1](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference)
([Bits against Parameters](12_compression-01-quantization-for-inference.md#q-pareto)),
where the larger model in fewer bits wins or ties on the Qwen3 family, and it
is why the chapter's frontier is read at four bits first.

**Training-aware quantization at scale.** **LLM-QAT** distils a quantized
student on text generated by the teacher itself, with no human corpus, and
extends the recipe from four bits to three; **ParetoQ** maps the
training-aware frontier across one to four bits and locates the **two-to-three
bit transition**, the width below which training through the quantizer stops
being a small correction and becomes the method. That is the region the
two-minute budget of [Section 28.5](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_qat) could not test: its INT3
step saw the gain widen from 0.26 and 0.53 perplexity at four bits to 3.7 and
5.3 at three, and the papers are the reading for what happens at two.

**Ternary models.** BitNet b1.58, named in [Section 28.5](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_qat), adds
its **integer-only inference kernels**: the ternary weights of a model
trained through the absmean quantizer from the start are multiplied by
additions and table lookups on commodity CPUs, which is the deployment half
of the method; there is no post-training route to the same model.

**The closing question.** Which of these survives a new hardware format?
Native four-bit arithmetic absorbs the scalar-grid shaping gap and much of
the codebook's margin for four-bit inference, and a format with a fused
dequantizer makes lossless exponent coding a storage choice rather than a
speed one; structured pruning speeds up every dense kernel and so survives
any format, and the rate-distortion arithmetic of
[Rate, Distortion and the Lattice Gap](12_compression-02-rotations-and-incoherence.md#rot-rate) is what a hardware vendor
now builds into silicon. The hardware chapters are where the answer moves.
