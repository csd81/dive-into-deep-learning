# Efficient Inference <a id="chap_lm_inference" name="chap_lm_inference"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [A Fast Decoder on One GPU](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)
- [Decode Attention Kernels](24_chapter_lm-12-inference-02-decode-attention-kernels.md#sec_lm_decode_kernels)
- [Deterministic and Batch-Invariant Inference](24_chapter_lm-12-inference-03-deterministic-and-batch-invariant-inference.md#sec_lm_deterministic_inference)
- [Speculative Decoding](24_chapter_lm-12-inference-04-speculative-decoding.md#sec_lm_speculative)
- [Drafters and Multi-Token Prediction](24_chapter_lm-12-inference-05-drafters-and-multi-token-prediction.md#sec_lm_drafters)
- [KV-Cache Quantization](24_chapter_lm-12-inference-06-kv-cache-quantization.md#sec_lm_kv_quantization)
- [KV-Cache Eviction and Selective Reading](24_chapter_lm-12-inference-07-kv-cache-eviction-and-selective-reading.md#sec_lm_kv_eviction)
- [Inference on CPUs and Devices](24_chapter_lm-12-inference-08-inference-on-cpus-and-devices.md#sec_lm_on_device)

The reader has a compressed model from [Model Compression](24_chapter_lm-11-compression.md#chap_lm_compression) and, from [Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache) and [Section 13.2](19_chapter_computational-performance.md#sec_hardware), a bound on how fast one GPU can decode it; the plain generation loop reaches a small fraction of that bound. This chapter takes one request, or a handful, from the eager loop to the bound and then past its per-token form: the kernels that read the weights and the cache at full bandwidth, the reduction orders that make outputs reproducible, the verification trick that checks several tokens per weight read, and the cache compressions that a trained model tolerates. It ends on a laptop, where the same bound holds with a tenth of the bandwidth.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, read PyTorch's *Accelerating Generative AI with PyTorch II: GPT, Fast*,
*Flash-Decoding for long-context inference* and *Defeating Nondeterminism in
LLM Inference*. Between them they cover the optimization ladder of one stream,
the decode kernel for a long cache, and the batch-invariance argument. The
chapter has no notebook of further reading.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) gives the inference lecture and the Triton kernel of its systems assignment; [CMU 11-868 LLM Systems](https://llmsystem.github.io/llmsystem2026spring/) gives generation, speculative decoding, GPU acceleration and attention sinks; [MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940) gives the lab that deploys a quantized model on a laptop, the model for inference on CPUs and devices.

**Decoding, kernels and determinism**

- PyTorch's [Accelerating Generative AI with PyTorch II: GPT, Fast](https://pytorch.org/blog/accelerating-generative-ai-2/) is the template for the optimization sequence of [A Fast Decoder on One GPU](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder), and Horace He's [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) gives the compute, bandwidth and overhead taxonomy it applies.
- PyTorch's [Flash-Decoding for long-context inference](https://pytorch.org/blog/flash-decoding/) gives the split-KV idea and measurements of [Decode Attention Kernels](24_chapter_lm-12-inference-02-decode-attention-kernels.md#sec_lm_decode_kernels), and Thinking Machines' [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) gives the batch-invariance argument and kernels of [Deterministic and Batch-Invariant Inference](24_chapter_lm-12-inference-03-deterministic-and-batch-invariant-inference.md#sec_lm_deterministic_inference).
- Lilian Weng's [Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/) maps quantization, speculation and cache tricks, and the [ICML 2024 tutorial](https://icml.cc/virtual/2024/tutorial/35229) with the [EMNLP 2025 tutorial](https://aclanthology.org/2025.emnlp-tutorials.1/) frames algorithms against systems for [Speculative Decoding](24_chapter_lm-12-inference-04-speculative-decoding.md#sec_lm_speculative) through [KV-Cache Eviction and Selective Reading](24_chapter_lm-12-inference-07-kv-cache-eviction-and-selective-reading.md#sec_lm_kv_eviction).
- Alex Smola's [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/) gives the weight-against-cache accounting and the maximal-coupling picture of speculative sampling for [Speculative Decoding](24_chapter_lm-12-inference-04-speculative-decoding.md#sec_lm_speculative).
