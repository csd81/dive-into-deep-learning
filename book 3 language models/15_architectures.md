# Advanced Architectures <a id="chap_lm_architectures" name="chap_lm_architectures"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Architecture Configurations](15_architectures-01-architecture-configurations.md#sec_lm_reading_architectures)
  - [The Configuration File and Its Canonical Form](15_architectures-01-architecture-configurations.md#arch-config-file)
  - [The Design Axes of a Configuration](15_architectures-01-architecture-configurations.md#arch-axes)
  - [What Each Axis Means and Where It Shows](15_architectures-01-architecture-configurations.md#arch-axes-detail)
  - [From Fields to Parameters, FLOPs and Cache](15_architectures-01-architecture-configurations.md#arch-derived)
  - [Worked Parameter Counts](15_architectures-01-architecture-configurations.md#arch-worked)
  - [Cache and State Bytes for Every Mixer](15_architectures-01-architecture-configurations.md#arch-cache)
  - [FLOPs, Active Parameters and the Two Phases](15_architectures-01-architecture-configurations.md#arch-flops)
  - [The Design Table and Reading a Report](15_architectures-01-architecture-configurations.md#arch-table)
  - [The Report Schema and Its Evidence Tags](15_architectures-01-architecture-configurations.md#arch-report-schema)
  - [Case Studies in Reconciliation](15_architectures-01-architecture-configurations.md#arch-reconcile)
  - [The Traps of Configuration Reading](15_architectures-01-architecture-configurations.md#arch-traps)
  - [What the Notebook Measures](15_architectures-01-architecture-configurations.md#arch-notebook)
  - [Summary](15_architectures-01-architecture-configurations.md#summary)
  - [Exercises](15_architectures-01-architecture-configurations.md#exercises)
- [Mixture-of-Experts Design at Scale](15_architectures-01-architecture-configurations.md#sec_lm_moe_design)
  - [The Sparsity Axes and What They Buy](15_architectures-01-architecture-configurations.md#moe-axes)
  - [Router Design in Released Models](15_architectures-01-architecture-configurations.md#moe-routers)
  - [Dispatch Bytes and Latents](15_architectures-01-architecture-configurations.md#moe-bytes)
  - [Hashed Lookup Memory: Engram](15_architectures-01-architecture-configurations.md#subsec_lm_moe_lookup)
  - [The Sparsity Scaling Law and the Optimum at Fixed FLOPs](15_architectures-01-architecture-configurations.md#moe-law)
  - [Expert Specialization on a Released Model](15_architectures-01-architecture-configurations.md#moe-specialization)
  - [Balancing the Router: Auxiliary Loss, Bias and Normalization](15_architectures-01-architecture-configurations.md#moe-balancing)
  - [Shared Experts, Latents and the Arithmetic of a Layer](15_architectures-01-architecture-configurations.md#moe-shared)
  - [Prefill, Decode and the Roofline of a Sparse Step](15_architectures-01-architecture-configurations.md#moe-roofline)
  - [Capacity, Dropless Dispatch and the Grouped Kernel](15_architectures-01-architecture-configurations.md#moe-kernels)
  - [Capacity, Balance and the Load Statistics](15_architectures-01-architecture-configurations.md#moe-capacity)
  - [What the Notebook Measures](15_architectures-01-architecture-configurations.md#moe-notebook)
  - [Summary](15_architectures-01-architecture-configurations.md#summary-2)
  - [Exercises](15_architectures-01-architecture-configurations.md#exercises-2)
- [Latent Attention and Cross-Layer KV Sharing](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#sec_lm_mla)
  - [The Low-Rank Cache and Its Two Projections](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#mla-latent)
  - [Why Rotary Position Blocks Absorption](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#mla-rope)
  - [The Three Decode Strategies and Their Costs](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#mla-decode-cost)
  - [Cross-Layer Sharing and the Conversion of a Trained GQA](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#mla-sharing-conversion)
  - [The Absorption Algebra in Full](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#mla-algebra)
  - [The Absorbed Path in a Serving Engine](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#mla-serving)
  - [Released MLA and Cross-Layer Configurations](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#mla-released)
  - [Converting GQA to MLA: Algorithm and Checks](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#mla-conversion-algo)
  - [What the Notebook's Measurements Establish](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#mla-limits)
  - [Worked Cache Accounting and the Rank Budget](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#mla-worked)
  - [Worked Absorbed-Decode FLOPs and the Fixed Per-Query Cost](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#mla-fixed-cost)
  - [What the Notebook Measures](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#mla-notebook)
  - [Summary](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#summary-3)
  - [Exercises](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#exercises-3)
- [Softmax Attention Refinements](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#sec_lm_attention_refinements)
  - [Attention Sinks: Where the Unused Mass Goes](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#attn-sinks)
  - [Output Gates: Letting a Head Emit Zero](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#attn-gates)
  - [Positions: Partial Rotary and Interleaved NoPE](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#attn-positions)
  - [Local-Global Layouts: The Cache as a Dial](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#attn-layouts)
  - [The Algebra of Sinks, the Margin and the Convex Hull](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#attn-sink-algebra)
  - [The Gate's Arithmetic, Its Parameter Cost and Its Gradient](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#attn-gate-arith)
  - [Rotary Frequencies, Static Pairs and Interleaving](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#attn-rotary)
  - [Window Masks, Bounded Caches and the Cost of Attention with Windows](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#attn-window-cost)
  - [What the Released Configurations Show](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#attn-released)
  - [The Diagnostic Battery and the Noise Floor](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#attn-diagnostics)
  - [What the Notebook's Claims Establish](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#attn-limits)
  - [Worked Window and Cache Numbers for Released Layouts](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#attn-window-numbers)
  - [What the Notebook Measures](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#attn-notebook)
  - [Summary](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#summary-4)
  - [Exercises](15_architectures-02-latent-attention-and-cross-layer-kv-sharing.md#exercises-4)
- [Learned Sparse Attention](15_architectures-03-learned-sparse-attention.md#sec_lm_sparse_attention)
  - [Four Selection Rules](15_architectures-03-learned-sparse-attention.md#sparse-rules)
  - [Train-Inference Consistency and the Two-Stage Schedule](15_architectures-03-learned-sparse-attention.md#sparse-training)
  - [The Cost Model: Scoring Every Key and the Speedup Cap](15_architectures-03-learned-sparse-attention.md#sparse-cost)
  - [Selection Quality and the Omitted-Mass Bound](15_architectures-03-learned-sparse-attention.md#sparse-error)
  - [Retrofit, Post-Hoc Selection and the Boundary with Eviction](15_architectures-03-learned-sparse-attention.md#sparse-retrofit)
  - [The Lightning Indexer in Detail](15_architectures-03-learned-sparse-attention.md#sparse-indexer)
  - [Block Rules Compared: MoBA, NSA and Quest](15_architectures-03-learned-sparse-attention.md#sparse-blocks)
  - [Worked Speedup Numbers and the Kernel Profile](15_architectures-03-learned-sparse-attention.md#sparse-worked)
  - [The Target, Recall and the Precision of the Selection](15_architectures-03-learned-sparse-attention.md#sparse-recall)
  - [What the Notebook's Claims Establish](15_architectures-03-learned-sparse-attention.md#sparse-limits)
  - [Worked Union Sizes and the Kernel-Time Ledger](15_architectures-03-learned-sparse-attention.md#sparse-worked-ledger)
  - [What the Notebook Measures](15_architectures-03-learned-sparse-attention.md#sparse-notebook)
  - [Summary](15_architectures-03-learned-sparse-attention.md#summary-5)
  - [Exercises](15_architectures-03-learned-sparse-attention.md#exercises-5)
- [Hybrid Models at Scale](15_architectures-03-learned-sparse-attention.md#sec_lm_hybrids_at_scale)
  - [The Released Hybrid Recipe](15_architectures-03-learned-sparse-attention.md#hy-recipe)
  - [The Gated Delta Rule and Its Chunked Form](15_architectures-03-learned-sparse-attention.md#eq_lm_hy_chunked)
  - [Loading Qwen3.5-2B into the Book's Code](15_architectures-03-learned-sparse-attention.md#hy-mapping)
  - [Cache, State and Prefix Caching](15_architectures-03-learned-sparse-attention.md#hy-cache)
  - [Relatives and Where the Choice Stops Paying](15_architectures-03-learned-sparse-attention.md#hy-relatives)
  - [The Linear Layer's Equations, Gates and Parameter Ledger](15_architectures-03-learned-sparse-attention.md#hy-linear)
  - [The Chunked Delta Rule in Matrix Form](15_architectures-03-learned-sparse-attention.md#hy-chunk)
  - [Prefix Caching, State Snapshots and the Serving Engine](15_architectures-03-learned-sparse-attention.md#hy-prefix)
  - [Released Hybrids and the Configuration Fields](15_architectures-03-learned-sparse-attention.md#hy-configs)
  - [What the Measurements Establish, and What They Do Not](15_architectures-03-learned-sparse-attention.md#hy-limits)
  - [Worked Serving Numbers for the Qwen3.5-2B Line](15_architectures-03-learned-sparse-attention.md#hy-worked-numbers)
  - [What the Notebook Measures](15_architectures-03-learned-sparse-attention.md#hy-notebook)
  - [Summary](15_architectures-03-learned-sparse-attention.md#summary-6)
  - [Exercises](15_architectures-03-learned-sparse-attention.md#exercises-6)
- [The Residual Stream across Depth](15_architectures-03-learned-sparse-attention.md#sec_lm_residual_stream)
  - [Norm Growth and the Dilution of Late Layers](15_architectures-03-learned-sparse-attention.md#res-growth)
  - [Hyper-Connections and the Sinkhorn Constraint](15_architectures-03-learned-sparse-attention.md#res-hc)
  - [Attention Residuals and Depth-Weighted Mixing](15_architectures-03-learned-sparse-attention.md#res-attnres)
  - [The Dynamics of the Stream under the Three Forms](15_architectures-03-learned-sparse-attention.md#res-dynamics)
  - [Sinkhorn Iterations and the Finite-Residual Bound](15_architectures-03-learned-sparse-attention.md#res-sinkhorn)
  - [The Parameter and Traffic Ledger of the Streaming Variants](15_architectures-03-learned-sparse-attention.md#res-ledger)
  - [Depth, Width and Whether Depth Is Wasted](15_architectures-03-learned-sparse-attention.md#res-depth-width)
  - [The Online-Softmax Merge for Blocked Attention Residuals](15_architectures-03-learned-sparse-attention.md#res-merge)
  - [What the Notebook's Claims Establish](15_architectures-03-learned-sparse-attention.md#res-limits)
  - [Worked Sinkhorn Iterations, Product Norms and Traffic](15_architectures-03-learned-sparse-attention.md#res-worked-numbers)
  - [What the Notebook Measures](15_architectures-03-learned-sparse-attention.md#res-notebook)
  - [Summary](15_architectures-03-learned-sparse-attention.md#summary-7)
  - [Exercises](15_architectures-03-learned-sparse-attention.md#exercises-7)


The reader has the transformer of Advanced (RoPE, GQA, RMSNorm, SwiGLU, a mixture of experts, sliding windows and sinks, DeltaNet and hybrid stacks) and a configuration file from [Section 18.1](02_pretrained.md#sec_lm_hf_models) with fields that match none of it: a latent rank, an indexer that keeps 512 of a million keys, a layer type called `linear_attention`, an `hc_mult` of 4, an embedding table with 384 million rows. This chapter teaches those fields, one design axis per section, and for each change asks what it saves, what it costs, and which training and serving setup makes the trade worthwhile.

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "Chapter 14 Advanced Architectures").
Blueprint: docs/llm/blueprints/ch14_architectures.md.
The plan is a specification, not book text; this comment is replaced
when the chapter is written.

**Label:** `chap_lm_architectures` (7 sections plus a Further Reading notebook, T0 to T3).
**Hook:** The reader has the transformer of Advanced (RoPE, GQA, RMSNorm, SwiGLU, a mixture of experts, sliding windows and sinks, DeltaNet and hybrid stacks) and a configuration file from 1.1 with fields that match none of it: a latent rank, an indexer that keeps 512 of a million keys, a layer type called `linear_attention`, an `hc_mult` of 4, an embedding table with 384 million rows. This chapter teaches those fields, one design axis per section, and for each change asks what it saves, what it costs, and which training and serving setup makes the trade worthwhile.
**Route:** What does a configuration file determine, and how is a technical report read against it (14.1)? How sparse should a model be, and how is the router co-designed with the network (14.2)? How is the cache shrunk in training rather than after it (14.3)? Where does a softmax head put the mass it does not need, and what do sinks, gates, windows and partial positions each trade (14.4)? Can a model learn which blocks of its context to read (14.5)? What does a released hybrid cost to serve (14.6)? Why does depth dilute a layer's contribution, and what restores it (14.7)?
**Out of scope:** The transformer block, MoE basics (routing, balancing with and without a loss, fine-grained and shared experts), the KV cache with its windows and sinks, RoPE and its extensions, and the SSM, DeltaNet and hybrid layers are Advanced (`sec_transformer-block`, `sec_moe`, `sec_kv-cache`, `sec_positional-information`, `chap_modern_rnn`); this chapter restates each in one sentence with its label and never re-derives it. Multimodal encoders and vision towers are the Image Models part (the loaders here skip them by name prefix). The release calendar, byte-level patching, diffusion language models, depth-aggregation variants, zero-computation experts, test-time training and the capstone checklist live in the Further Reading notebook, which is refreshed each edition. Inference-time KV compression is 12.6 and 12.7; drafting heads are 12.5; expert parallelism is 6.6; the decode-step model is 5.3.
**Writer notes:**
- *The one chapter that reads technical reports in depth.* Every model fact in the chapter is read from a `config.json`, a safetensors header, the Hub API or a report, with the field or section named; numbers that sources dispute (Kimi K3's active parameters) are never printed in prose and appear only as configuration-derived table entries. Freshness lives in two places: the data file behind 14.1's table (`lm-arch-registry`, `lm-arch-configs`, `lm-arch-expected`) and the Further Reading notebook. The maintenance manual (row procedure, the four-condition rule for a new section, the per-edition refresh checklist) is blueprint ch14 "How to extend this chapter" and is summarized in one paragraph at the end of 14.1.
- *Running models and artifacts.* The Qwen3-0.6B checkpoint in the book's code (1.2, `d2l.load_qwen3`; the dense row and the oracle for 14.6's attention layers); the reference model (4.2, `d2l.load_reference_model`; the base of every training experiment in 14.2, 14.4 and 14.7, retrained as variants with `d2l.train_lm_steps`); the book corpus (2.4; retrieval documents in 14.5); Qwen3.5-2B (the hybrid loaded into the book's code in 14.6, the 14.4 probe, the 14.1 annotation example); Gemma 4 E2B (the second family: the 14.1 row and the 14.4 local-global and per-layer-embedding exemplar; `google/gemma-4-E2B-it`, the variant 1.1 pins and the part's one Gemma 4 model, Apache-2.0, ungated); Qwen3-30B-A3B (routing analysis in 14.2, the attention-only MoE peer in 14.6); Qwen3.6-35B-A3B (the released hybrid served at T3 in 14.6; Apache-2.0); SmolLM3-3B (the NoPE row); gpt-oss-20b (learned sinks, a 14.4 pointer; too large in bf16 for one A100, so optional). Table rows only, never loaded: DeepSeek V3, V3.2, V4-Flash, V4-Pro, V4.1-Flash, Kimi K2, K3, Kimi Linear, GLM-5 and 5.3, MiniMax M1 to M3, Qwen3-Next, Qwen3.8-2.4T-A95B and Qwen3.8-Flash-Next, Nemotron 3. `d2l.chip_specs()` (5.1) and `d2l.ServingModel` (5.3) supply the hardware side; `d2l.paired_bootstrap` (1.5) every interval.
- *Library exports introduced here* (all `#@save`): 14.1 `d2l.config_stats` (the reserved name of the interfaces file), `d2l.ConfigStats`, `d2l.LayerSpec`, `d2l.register_arch`, `d2l.load_config`, `d2l.safetensors_census`, `d2l.design_table`, `d2l.ReportSchema`, `d2l.check_report`; 14.2 `d2l.MoEFFN`, `d2l.moe_dispatch_bytes`, `d2l.expert_stats`, `d2l.fit_sparsity_law`, `d2l.optimal_sparsity`, `d2l.train_lm_steps` (a thin wrapper over 4.2's `d2l.pretrain`, reused by 14.4 and 14.7); 14.3 `d2l.MLAAttention`, `d2l.MLACache`, `d2l.mla_decode_cost`, `d2l.CrossLayerKV`, `d2l.cla_gpt`, `d2l.joint_svd_kv`, `d2l.mha_to_mla`; 14.4 `d2l.RefinedAttention`, `d2l.attention_with_sink`, `d2l.refined_gpt`, `d2l.sink_metrics`, `d2l.repeat_copy_task`, `d2l.eval_copy`, `d2l.diff_attention`; 14.5 `d2l.block_gate_scores`, `d2l.page_bound_scores`, `d2l.block_topk_attention`, `d2l.LightningIndexer`, `d2l.token_topk_attention`, `d2l.indexer_kl_loss`, `d2l.mass_recall`, `d2l.recall_task`; 14.6 `d2l.Qwen35Hybrid` (see 14.6), `d2l.gated_delta_recurrent`, `d2l.gated_delta_chunked`, `d2l.HybridCache`, `d2l.load_qwen35`, `d2l.measure_serving`; 14.7 `d2l.sinkhorn`, `d2l.HyperConnection`, `d2l.AttnRes`, `d2l.ResidualGPT`, `d2l.depth_diagnostics`, `d2l.stable_lr_range`. Consumed: `d2l.config_params`, `d2l.config_memory`, `d2l.load_hf` (1.1), `d2l.Qwen3Attention`, `d2l.SwiGLU`, `d2l.Qwen3GPT`, `d2l.load_qwen3` (1.2), `d2l.load_reference_model`, `d2l.pretrain`, `d2l.PretrainConfig`, `d2l.wsd_lr` (4.2), `d2l.PackedStream` (4.1), `d2l.r2_tokenizer`, `d2l.TokenShards` (3.6), `d2l.chip_specs` (5.1), `d2l.ServingModel` (5.3), `d2l.a2a_bytes` (6.6), the book's `d2l.GPT`, `d2l.GQAAttention`, `d2l.TransformerBlock` (with its `attn_factory` and `ffn_factory` seams), `d2l.FeedForward`, `d2l.GatedDeltaNet` and `chunked_delta_rule` (`sec_deltanet`), `d2l.rope`. The book's classes are never modified; new behaviour is a subclass or a factory.
- *Committed artifacts* (`DATA_HUB` keys, data under `data/arch/`): `lm-arch-configs` (about 40 pinned `config.json` snapshots with `revisions.json`), `lm-arch-registry` (`models.yaml`: id, commit SHA, Hub `createdAt` as the release date, report, licence, `core` flag, `axis_notes`), `lm-arch-expected` (values reports and cards state, with the page cited), `lm-arch-design-table` (CSV, generated, never hand-edited), `lm-arch-headers` (safetensors headers only, about 1 MB); `lm-arch-moe-sweep`, `lm-arch-routing-qwen3-30b`; `lm-arch-mla-conversion`; `lm-arch-refine-logs`; `lm-arch-sparse-profiles`; `lm-arch-hybrid-serving`; `lm-arch-residual-logs`. Only configurations and headers are read for the table, so no licence acceptance is needed; gated or removed repositories keep their pinned snapshot with `status: archived`.
- *Assignment.* The chapter hosts the capstone (`sec_lm_capstone`, "design under a budget"), hosted by the Further Reading notebook; it stands alone on 14.1's `d2l.config_stats` and 5.3's decode model: a design that satisfies a scenario's parameter, memory, latency and training-FLOP constraints with hand-derived claims checked to 0.5% (exact for cache bytes of GQA, MLA and GDN layers), one measured baseline on a released small model (peak memory within 15% and decode tokens per second within 25% of prediction, or a profile that localizes the gap), one rejected design with a pre-registered rule and at least three seeds or a paired interval, and a dossier. Scenario B (a small private assistant on one 16 GB GPU, the floor; this plan's 16 GB overrides the blueprint's 24 GB) is the T1 path; scenarios A and C use the 8x A100 80 GB analytic row.
- *Compute notes.* T0 for 14.1 (about 5 minutes on CPU after a one-time download; offline thereafter); T1 for 14.3, 14.5 and the loading half of 14.6 (at most 12 GiB); T2 for 14.2 (a sweep of 17 runs capped at about 8 minutes each by a token budget, about 3 hours, plus 20 minutes of routing on a T2 pair holding Qwen3-30B-A3B at about 30.5 GB per GPU), 14.4 (6 runs at about 30 minutes, about 3.5 hours) and 14.7 (up to 16 runs at about 8 minutes, 2.5 to 3.5 hours), each at most 34 GiB with a T1 reduction at width 256 and 6 or 12 blocks; T3 once per release for 14.6 (about 16 GPU-hours, at most 36 GiB per GPU). Training variants share the reference model's recipe and WSD schedule (`subsec_scheduler-branching`) so comparisons are within-notebook only.
- *Noise discipline.* A difference below two standard deviations of the baseline's seed spread is a tie, and ties are the expected outcome of most small-scale architecture comparisons (the 14.4 and 14.7 notebooks say so); paired bootstrap over evaluation sequences or documents; stability claims need a pre-registered divergence criterion (14.7). No conclusion is drawn from a 0.02-nat difference.
- *Cross-chapter consistency.* The RoPE layout: the book's `d2l.rope` rotates adjacent pairs, Transformers rotates half-split; 1.2's loader permutes rows at load, and 14.4's `RefinedAttention` carries a flag plus a permutation test; coordinate with the 1.2 author. Two different things are called "gated": the attention output gate of 14.4 (Qwen3.5's doubled `q_proj`) and the decay and write gates of the DeltaNet layer in 14.6; name both every time. `tab_modern-recipe` in `sec_scaling-laws` links here as the canonical data source after this chapter lands (book-side edit). The label `tab_hy-recipe` that the blueprint cites does not exist (`sec_hybrids` has the attention-fraction cache arithmetic and `fig_hy-cache` only; the released-hybrid survey is in `chap_modern_rnn`'s Further Reading); cite `sec_hybrids` and `fig_hy-cache`. Systems sections are cited by their second-pass numbers (5.3 decode model, 6.6 expert parallelism, 12.5 drafters, 12.6 and 12.7 KV compression, 13.4 prefix caching).
**Teaching sources:**
- Sebastian Raschka, [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) and [From GPT-2 to gpt-oss](https://magazine.sebastianraschka.com/p/from-gpt-2-to-gpt-oss-analyzing-the): the "what changed relative to the previous model" framing behind 14.1's `axis_notes`, and the walk through sliding windows, learned sinks, MoE and MXFP4 in one model (14.4); the pages predate 2026 releases, so they are templates for rows, not sources of facts.
- [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook): small-scale architecture ablations and how to decide which to run; the noise-check discipline of 14.4 and 14.7 and the capstone's experiment matrix.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the derive-then-measure style of analytic cost models; its attention and MoE arithmetic is translated into `config_stats` and the 14.3 and 14.5 decode-intensity derivations, without its JAX code.
- Hugging Face, [Mixture of Experts Explained](https://huggingface.co/blog/moe): the vocabulary and the router and capacity picture of 14.2.
- Songlin Yang, [DeltaNet Explained](https://sustcsonglin.github.io/blog/2024/deltanet-1/) and [flash-linear-attention](https://github.com/fla-org/flash-linear-attention): the WY and UT derivation and the Triton kernels behind 14.6's chunked form; `fla` is also the optional fast path there.
- [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) and Andrej Karpathy's [nanochat](https://github.com/karpathy/nanochat): budget reasoning and a complete small-model recipe; the capstone's companions.
- The Transformers modeling files as executable ground truth for every row: [`modeling_qwen3_5.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py), [`modeling_deepseek_v3.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py), [`modeling_gpt_oss.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt_oss/modeling_gpt_oss.py), [`modeling_qwen3_moe.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py); the oracles of 14.2 to 14.6.
- Courses: [Stanford CS336, Spring 2026](https://cs336.stanford.edu/) (architectures and hyperparameters, attention alternatives and MoE lectures; the scaling assignment as the style model for 14.2's fit and the capstone's pre-registration), [CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026) (MoE and scaling-sequence-length lectures), [CMU 11-868, Spring 2026](https://llmsystem.github.io/llmsystem2026spring/) (MoE and attention-sink lectures from the systems side), [Berkeley CS288, Spring 2026](https://cal-cs288.github.io/sp26) (advanced architectures lecture).
**Further Reading:** `sec_lm_architectures_fr`: the open-weight release calendar, byte-level patching, diffusion language models, depth aggregation, zero-computation experts, test-time training and memory layers, and the design-under-a-budget checklist that hosts the capstone (entry below).
-->

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a> <a id="sec_lm_architectures_fr" name="sec_lm_architectures_fr"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, read Sebastian Raschka's *The Big LLM Architecture Comparison*, *How to
Scale Your Model* and the Transformers modeling files as executable ground
truth. Between them they give the "what changed relative to the previous
model" frame, the analytic cost models, and the code that defines every row of
the design table. The second part of this section is a reading notebook that hosts
the design-under-a-budget capstone, with no training run.

**Courses**

- [Stanford CS336, Spring 2026](https://cs336.stanford.edu/) gives the architectures and hyperparameters, attention alternatives and MoE lectures, and its scaling assignment is the style model for the mixture-of-experts fit and the capstone's pre-registration; [CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026), [CMU 11-868, Spring 2026](https://llmsystem.github.io/llmsystem2026spring/) and [Berkeley CS288, Spring 2026](https://cal-cs288.github.io/sp26) supply the MoE, attention-sink, scaling-sequence-length and advanced-architecture lectures.

**Architecture surveys and training**

- Sebastian Raschka's [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) and [From GPT-2 to gpt-oss](https://magazine.sebastianraschka.com/p/from-gpt-2-to-gpt-oss-analyzing-the) give the per-release framing behind [Architecture Configurations](15_architectures-01-architecture-configurations.md#sec_lm_reading_architectures); their pages predate the 2026 releases and are templates for rows, not sources of facts.
- The [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) gives small-scale architecture ablations and the noise-check discipline; the [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) and Andrej Karpathy's [nanochat](https://github.com/karpathy/nanochat) are the capstone's companions for budget reasoning and a complete small-model recipe.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) gives the derive-then-measure style of the cost models transcribed into `config_stats`, and [Mixture of Experts Explained](https://huggingface.co/blog/moe) gives the router and capacity vocabulary of [Mixture-of-Experts Design at Scale](15_architectures-01-architecture-configurations.md#sec_lm_moe_design).

**Layer implementations and kernels**

- Songlin Yang's [DeltaNet Explained](https://sustcsonglin.github.io/blog/2024/deltanet-1/) and [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) give the derivation and Triton kernels behind the chunked form of [Hybrid Models at Scale](15_architectures-03-learned-sparse-attention.md#sec_lm_hybrids_at_scale).
- The Transformers modeling files are the executable ground truth for the rows of [Architecture Configurations](15_architectures-01-architecture-configurations.md#sec_lm_reading_architectures): [`modeling_qwen3_5.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py), [`modeling_deepseek_v3.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py), [`modeling_gpt_oss.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt_oss/modeling_gpt_oss.py) and [`modeling_qwen3_moe.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py).

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "FR Further Reading: Architectures · T0").
Blueprint: docs/llm/blueprints/ch14_architectures.md section 14.8; docs/llm/blueprints/ch14_architectures.md section 14.9.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** The reading notebook holds what dates fastest, the open-weight release calendar and the designs not yet in the core, and the design-under-a-budget checklist that hosts the capstone.
**Opening:** A reader who has worked through seven axes wants to know what else released models tried in the last year, and what to try first with a budget of their own. The concrete example is the calendar's most recent row with its configuration-derived numbers. The closing names the next axis the four-condition rule would admit.
**Teaches:** The open-weight release calendar (names, Hub `createdAt` dates and configuration-derived numbers from the 14.1 registry; no prose claims about ranking, and a refresh procedure per edition). Byte-level patching: entropy-based patches (BLT) and dynamic chunking (H-Net), with the compute-per-byte comparison against a BPE model at equal FLOPs (no production adoption found by November 2026). Diffusion language models: masked diffusion scaled to a 16B and a 100B-total model (LLaDA2.0), parallel unmasking and its speed-quality trade, with the text-scale example requested from `sec_diffusion-discrete` once that chapter settles. Depth aggregation (DenseFormer, value residuals) as 14.7's pointers. Zero-computation experts (LongCat-Flash) as 14.2's exercise. Test-time training and memory layers in one paragraph (Titans; Memory Layers at Scale) as the one course topic with no core home. The design-under-a-budget checklist (task distribution, data, compute, hardware, context, serving objective, quality gate), the experiment-ranking rule (prior uncertainty times decision sensitivity over cost) and the dossier format of the capstone (`sec_lm_capstone`): one measured baseline, one rejected design with a pre-registered rule and evidence, no verdict from a difference inside two sigma.
**Derivation:** none (the capstone's binding-resource formula is 5.3's decode model with 14.1's per-token bytes and state; the compute-per-byte identity of patch models is one line).
**Notebook:** none (reading); the capstone's starter (`load_scenario`, `check_design`, `predict_decode`, `comparators`) ships with the chapter data and runs at T0, with its measured baseline at T1.
**Figures:** none.
**Restate / forward:** 14.1's table as the data source; `sec_diffusion-discrete` (`eq_diffusion-masked-loss`, the unmasking sampler) and `sec_text-sequence` (byte-level BPE) in one sentence each. Forward: none.
**Exercises:** the capstone only.
**Writer notes:**
- Placement: this notebook covers byte patching and diffusion language models (multi-token prediction is in 12.5) and hosts the budget checklist and the capstone, the blueprint's optional sections. Keep it at 1,000 to 2,000 words, no training run, every citation with a clause saying what it adds, and refresh it with the 14.1 registry each edition.
- The capstone is self-contained: scenario B (one 16 GB GPU, at most 1B total parameters, Qwen3-0.6B against Qwen3.5-0.8B as the measured pair) is the T1 path; the autograder checks hand-derived claims to 0.5% (exact cache bytes for GQA, MLA and GDN layers), measured peak memory within 15% and decode throughput within 25% of `predict_decode` (or a profile localizing the gap), a pre-registered `rules.yaml` whose hash the run log carries, and a verdict consistent with the interval; the human rubric penalizes any conclusion from a difference within noise and any number without a source. The capstone uses 16 GB, not the blueprint's 24 GB scenario text.
- Diffusion exemplar: LLaDA2.0-mini (16B) does not fit a 16 GB card; LLaDA-8B-Instruct does, and either is a pointer only; Mercury is closed. The text-scale masked-diffusion example is requested from `sec_diffusion-discrete` and this notebook does not duplicate it.
- Library: `d2l.Scenario`, `d2l.load_scenario`, `d2l.check_design`, `d2l.predict_decode` (a `ServingModel` plus `config_stats` composition), `d2l.design_matrix`, `d2l.rank_experiments` (about 100 lines, exact unit tests). Detail: blueprint ch14 "Assignment: Design under a budget", §14.8 and §14.9.
**Sources:**
- Papers: [Byte Latent Transformer](https://arxiv.org/abs/2412.09871) (entropy-based patches) and [H-Net](https://arxiv.org/abs/2507.07955) (dynamic chunking); [LLaDA2.0](https://arxiv.org/abs/2512.15745) (masked diffusion at 16B and 100B total) and [LLaDA](https://arxiv.org/abs/2502.09992) (the 8B formulation); [Mercury](https://arxiv.org/abs/2506.17298) (a commercial diffusion LM, closed); [D3PM](https://arxiv.org/abs/2107.03006) (discrete diffusion foundations, taught in `sec_diffusion-discrete`); [DenseFormer](https://arxiv.org/abs/2402.02622) and [Value Residual Learning](https://arxiv.org/abs/2410.17897) (depth aggregation); [LongCat-Flash](https://arxiv.org/abs/2509.01322) (zero-computation experts); [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663) (a neural memory updated at test time) and [Memory Layers at Scale](https://arxiv.org/abs/2412.09764) (trainable key-value memory in place of FFN compute); [Better and Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737) (the pretraining objective, now 12.5's; cited for the calendar's heads column).
- Code and documentation: [BLT repository](https://github.com/facebookresearch/blt); [LLaDA repository](https://github.com/ML-GSAI/LLaDA) and [GSAI-ML/LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct); [Hub API endpoints](https://huggingface.co/docs/hub/api) (the calendar's `createdAt` source); [nanochat](https://github.com/karpathy/nanochat) (a complete small-model recipe for the capstone's baseline).
- Courses, tutorials and blogs: [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) and [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) (budget reasoning and experiment selection); [Stanford CS336, Spring 2026](https://cs336.stanford.edu/) (the end-to-end assignment discipline the capstone copies); Alex Smola, [MLSS efficiency lecture](https://alex.smola.org/posts/45-mlss-efficiency/) (inference-budget reasoning); [CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026) (diffusion and flows lecture).
-->
