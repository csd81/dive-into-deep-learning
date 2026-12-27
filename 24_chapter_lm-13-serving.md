# Serving Systems <a id="chap_lm_serving" name="chap_lm_serving"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Workloads and Service Objectives](24_chapter_lm-13-serving-01-workloads-and-service-objectives.md#sec_lm_serving_workloads)
- [Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching)
- [Paged KV Memory](24_chapter_lm-13-serving-03-paged-kv-memory.md#sec_lm_paged_kv)
- [Prefix Caching and Shared-Prefix Workloads](24_chapter_lm-13-serving-04-prefix-caching-and-shared-prefix-workloads.md#sec_lm_prefix_caching)
- [Scheduling under Overload](24_chapter_lm-13-serving-05-scheduling-under-overload.md#sec_lm_overload_scheduling)
- [KV-Cache Offload, Stores and Prefix-Aware Routing](24_chapter_lm-13-serving-06-kv-cache-offload-stores-and-prefix-aware-routing.md#sec_lm_kv_stores)
- [Tensor and Expert Parallelism for Serving](24_chapter_lm-13-serving-07-tensor-and-expert-parallelism-for-serving.md#sec_lm_distributed_serving)
- [Prefill and Decode Disaggregation](24_chapter_lm-13-serving-08-prefill-and-decode-disaggregation.md#sec_lm_disaggregation)
- [Serving Many Adapters](24_chapter_lm-13-serving-09-serving-many-adapters.md#sec_lm_multi_model_serving)

The reader has [A Fast Decoder on One GPU](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)'s decoder, which answers one request near the bandwidth bound. A service never sees one request: it sees an arrival process, a mix of prompt and output lengths, a latency contract, and a hundred users who are each waiting. This chapter builds the mechanisms inside a serving engine, each with an invariant a test can check and a measurement against a reference server, from the contract a service makes to the layouts that spread one model over a node.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, read *Inside vLLM: Anatomy of a High-Throughput LLM Inference System*,
Harchol-Balter's *Performance Modeling and Design of Computer Systems* and the
vLLM documentation. Between them they cover the engine loop, the queueing
models behind service objectives, and the design pages of a production engine.
The chapter has no notebook of further reading.

**Courses**

- [CMU 11-868 LLM Systems](https://llmsystem.github.io/llmsystem2026spring/) covers Orca and SGLang, PagedAttention and vLLM, disaggregated prefill and decode, and KV-cache stores; the [CMU 11-968 LLM Systems syllabus](https://www.cmu.edu/online/welcome/pdfs/11968-llm-systems-syllabus-f25.pdf) gives the serving checklist, and [UC Berkeley, Scalable AI](https://scalable-ai.eecs.berkeley.edu/) covers engines, KV-cache management and scheduling at lecture depth.
- The [ICML 2024 tutorial](https://icml.cc/virtual/2024/tutorial/35229) and the [EMNLP 2025 efficient inference tutorial](https://aclanthology.org/2025.emnlp-tutorials.1/) give the algorithm-to-system map and a second taxonomy that checks the chapter's coverage.

**Engines and production systems**

- [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html) describes the engine loop, scheduler, KV-cache manager and block pool of the V1 architecture, the design that [Continuous Batching and Chunked Prefill](24_chapter_lm-13-serving-02-continuous-batching-and-chunked-prefill.md#sec_lm_continuous_batching) mirrors, and [vLLM V1](https://vllm.ai/blog/2025-01-27-v1-alpha-release) describes the asynchronous scheduling.
- The [vLLM documentation](https://docs.vllm.ai/) and [SGLang documentation](https://docs.sglang.io/) hold the design pages cited per section: paged attention, automatic prefix caching, hybrid KV cache manager, batch invariance, expert-parallel deployment, disaggregated prefilling, HiCache and PD disaggregation.
- LMSYS, [Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism](https://lmsys.org/blog/2025-05-05-large-scale-ep/), and DeepSeek's [DeepSeek-V3/R1 Inference System Overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) are the production argument for wide expert parallelism and disaggregation in [Tensor and Expert Parallelism for Serving](24_chapter_lm-13-serving-07-tensor-and-expert-parallelism-for-serving.md#sec_lm_distributed_serving) and [Prefill and Decode Disaggregation](24_chapter_lm-13-serving-08-prefill-and-decode-disaggregation.md#sec_lm_disaggregation).

**Performance modelling and arithmetic**

- Harchol-Balter's [Performance Modeling and Design of Computer Systems](https://www.cs.cmu.edu/~harchol/PerformanceModeling/book.html) gives Little's law, the Pollaczek-Khinchine formula and open against closed systems for [Workloads and Service Objectives](24_chapter_lm-13-serving-01-workloads-and-service-objectives.md#sec_lm_serving_workloads) and [Scheduling under Overload](24_chapter_lm-13-serving-05-scheduling-under-overload.md#sec_lm_overload_scheduling).
- Alex Smola's [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/) gives the compute, bandwidth and capacity bounds and the copy-against-recompute argument of [Scheduling under Overload](24_chapter_lm-13-serving-05-scheduling-under-overload.md#sec_lm_overload_scheduling) and [KV-Cache Offload, Stores and Prefix-Aware Routing](24_chapter_lm-13-serving-06-kv-cache-offload-stores-and-prefix-aware-routing.md#sec_lm_kv_stores).
- [How To Scale Your Model, All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/) gives the step-time algebra of [Tensor and Expert Parallelism for Serving](24_chapter_lm-13-serving-07-tensor-and-expert-parallelism-for-serving.md#sec_lm_distributed_serving); borrow its derivations, not its JAX code.
