# Model Compression <a id="chap_lm_compression" name="chap_lm_compression"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Quantization for Inference](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference)
- [Activation Outliers and Equivalent Rescaling](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers)
- [Reconstruction-Based Quantization](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq)
- [Rotations and Incoherence](24_chapter_lm-11-compression-02-rotations-and-incoherence.md#sec_lm_rotations)
- [Quantization-Aware Training and Native Low-Bit Formats](24_chapter_lm-11-compression-02-rotations-and-incoherence.md#sec_lm_qat)
- [Pruning and Sparsity](24_chapter_lm-11-compression-02-rotations-and-incoherence.md#sec_lm_pruning)
- [Further Reading](24_chapter_lm-11-compression-02-rotations-and-incoherence.md#sec_lm_compression_fr)

In [Quantized Fine-Tuning](24_chapter_lm-07-finetuning.md#sec_lm_qlora) the reader stored a frozen model in four bits so that a fine-tuning run would fit, and the model ran no faster. A served model has to be fast, its activations enter the arithmetic, and it is judged on held-out quality at a stated speed. This chapter builds, one mechanism at a time, the methods that compress a trained model for that purpose, and checks each against brute force, an exact identity, or a paired interval.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, take MIT 6.5940, Grootendorst's *A Visual Guide to Quantization* and the
torchao documentation. Between them they give the lecture sequence and labs,
the visual vocabulary of scales and outliers, and the production kernels of
every format. The Further Reading section is a reading notebook with two short
cells and no training run.

**Courses and tutorials**

- [MIT 6.5940 TinyML and Efficient AI Computing](https://hanlab.mit.edu/courses/2026-fall-65940) follows the order of quantization, pruning and distillation, and its labs implement linear and k-means quantization by hand; the chapter follows that ordering from [Quantization for Inference](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference) to [Pruning and Sparsity](24_chapter_lm-11-compression-02-rotations-and-incoherence.md#sec_lm_pruning).
- The [EMNLP 2025 tutorial on efficient inference for LLMs](https://aclanthology.org/2025.emnlp-tutorials.1/) gives the taxonomy that checks the chapter's coverage, and Alex Smola's [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/) gives the memory-traffic framing from lossless coding to weight compression.
- Maarten Grootendorst's [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization) supplies the vocabulary of absmax, zero points, outliers and calibration behind the figures of [Quantization for Inference](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference) and [Activation Outliers and Equivalent Rescaling](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers).

**Libraries and specifications**

- [torchao](https://github.com/pytorch/ao) and its [documentation](https://docs.pytorch.org/ao/stable/index.html) are the production API for weight-only and weight-and-activation quantization, quantization-aware training and sparsity, used through [Quantization for Inference](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference), [Quantization-Aware Training and Native Low-Bit Formats](24_chapter_lm-11-compression-02-rotations-and-incoherence.md#sec_lm_qat) and [Pruning and Sparsity](24_chapter_lm-11-compression-02-rotations-and-incoherence.md#sec_lm_pruning).
- [llm-compressor](https://github.com/vllm-project/llm-compressor) and [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) provide calibration and deployment workflows for serving stacks (SmoothQuant and AWQ in [Activation Outliers and Equivalent Rescaling](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers), GPTQ settings in [Reconstruction-Based Quantization](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq), NVFP4 and pruning later); read them for their defaults, not run on the T1 path.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) document the block formats of [Quantization for Inference](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference) and are the deployment target of inference on a CPU in Chapter 12.
