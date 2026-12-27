# Fine-Tuning <a id="chap_lm_finetuning" name="chap_lm_finetuning"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Full Fine-Tuning](#sec_lm_full_finetuning)
  - [Unfreezing Depth and Layer-Wise Learning Rates](#ft-unfreezing)
  - [A Task Head or a Generative Answer](#ft-head-vs-gen)
  - [The Memory Ledger](#ft-ledger)
  - [bf16 Absorption](#ft-absorption)
  - [Forgetting and Retention](#ft-forgetting)
  - [What Fine-Tuning Changes](#ft-why-finetune)
  - [Unfreezing Depth in Detail](#ft-depth-detail)
  - [The Task Head in Detail](#ft-head-detail)
  - [Generative Answering in Detail](#ft-gen-detail)
  - [The Memory Ledger in Detail](#ft-ledger-detail)
  - [Logits, Chunking and the Loss Computation](#ft-logits-chunking)
  - [bf16 Arithmetic, the Master Copy and Stochastic Rounding](#ft-bf16-math)
  - [Forgetting, Replay and Retention in Detail](#ft-forgetting-detail)
  - [Worked Cases: Ledger, Absorption and Depth by Numbers](#ft-worked)
  - [Evaluation Protocol and Statistics for Fine-Tuning](#ft-eval-protocol)
  - [Related Methods and Contrasts](#ft-relations)
  - [Limits of the Evidence](#ft-limits)
  - [Open Questions: Full Fine-Tuning](#ft-open)
  - [A Checklist for a Fine-Tuning Run](#ft-checklist)
  - [What the Section Establishes](#ft-closing)
  - [An Annotated Example: A Top-4 Fine-Tuning Step by the Numbers](#ft-example)
  - [Notation for This Section](#ft-notation)
  - [What the Notebook Measures](#ft-notebook)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Supervised Instruction Tuning](#sec_lm_sft)
  - [The Template as Part of the Model](#sft-template)
  - [Completion-Only Masks](#sft-mask)
  - [Loss Normalization over the Effective Batch](#sft-loss)
  - [Packing and the Block-Diagonal Mask](#sft-packing)
  - [Chat Templates and Tokenization in Detail](#sft-chat-template-detail)
  - [Rendering, Fixtures and the Prefix Invariant in Detail](#sft-render-detail)
  - [Building the Mask from Offsets in Detail](#sft-mask-detail)
  - [Loss Normalization Math in Detail](#sft-loss-math)
  - [Packing, Masks and Kernels in Detail](#sft-packing-detail)
  - [Special Tokens, Embedding Initialization and Stop Behaviour](#sft-special-tokens)
  - [Behaviour Cloning and Compounding Error](#sft-behavior-cloning)
  - [Worked Cases: Masks, Loss and Packing by Numbers](#sft-worked)
  - [Evaluation Protocol and Statistics for SFT](#sft-eval-protocol)
  - [Related Methods and Contrasts](#sft-relations)
  - [Limits of the Evidence](#sft-limits)
  - [Open Questions: Supervised Instruction Tuning](#sft-open)
  - [A Checklist for an SFT Run](#sft-checklist)
  - [What the Section Establishes](#sft-closing)
  - [An Annotated Example: One Conversation through the Mask](#sft-example)
  - [Notation for This Section](#sft-notation)
  - [Multi-Turn Conversations, Turn Boundaries and the Loss Shape](#sft-multiturn)
  - [The Training Loop, the Data Loader and the Effective Batch](#sft-dataloader)
  - [Template Variations: Think Blocks, System Prompts and Role Strings](#sft-template-variations)
  - [What the Notebook Measures](#sft-notebook)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Instruction Data](#sec_lm_instruction_data)
  - [Sources, Licences and Generators](#instr-sources)
  - [Rating, Selection and the Length Control](#instr-select)
  - [Decontamination by Hashed n-grams](#instr-decontam)
  - [Magpie and Model-Written Data](#instr-magpie)
  - [The Kinds of Instruction Data in Detail](#instr-data-kinds)
  - [Licences, Provenance and the Terms of Generated Data](#instr-licences)
  - [Rating Models, Expected Ratings and the Scorer](#instr-rating)
  - [Selection, Complexity and Length Control in Detail](#instr-selection-math)
  - [Farthest-First, k-Center and Diversity in Detail](#instr-farthest)
  - [Decontamination, n-Grams and Paraphrase Detection in Detail](#instr-decontam-math)
  - [Magpie, Self-Instruct and Model-Written Data in Detail](#instr-magpie-detail)
  - [Synthetic Data, Collapse and the Model's Own Output](#instr-collapse)
  - [Worked Cases: Ratings, Detection and Length by Numbers](#instr-worked)
  - [Evaluation Protocol and Statistics for Instruction Data](#instr-eval-protocol)
  - [Related Methods and Contrasts](#instr-relations)
  - [Limits of the Evidence](#instr-limits)
  - [Open Questions: Instruction Data](#instr-open)
  - [A Checklist for Building an Instruction Mixture](#instr-checklist)
  - [What the Section Establishes](#instr-closing)
  - [The Selection Funnel, Stage by Stage](#instr-funnel)
  - [An Annotated Example: Scoring and Selecting a Small Pool](#instr-example)
  - [The Data Card in Practice](#instr-datacard)
  - [Notation for This Section](#instr-notation)
  - [Source-by-Source: What Each Mixture Contributes](#instr-sources-detail)
  - [Costs, Budgets and the Precompute Ledger](#instr-costs)
  - [Reading the Section's Claims](#instr-reading)
  - [What the Section Establishes, Continued](#instr-closing2)
  - [The Decomposition in Practice](#instr-decomp)
  - [What the Notebook Measures](#instr-notebook)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Low-Rank Adaptation](#sec_lm_lora)
  - [The Low-Rank Layer](#lora-layer)
  - [Scale, Rank and Learning Rate](#lora-scale)
  - [Merging and Precision](#lora-merge)
  - [The PEFT Relatives](#lora-relatives)
  - [Why Low-Rank Updates Work](#lora-why)
  - [The Low-Rank Layer in Detail](#lora-layer-detail)
  - [Initialization: Zero B, Uniform A and PiSSA](#lora-init)
  - [Scaling and Optimizer Interaction in Detail](#lora-scale-math)
  - [LoRA+, Factor Learning Rates and the Ratio](#lora-plus)
  - [Target Modules and Parameter Accounting in Detail](#lora-targets)
  - [Merging, Precision and Serving in Detail](#lora-merge-detail)
  - [DoRA, VeRA, IA³ and the Adapter Family in Detail](#lora-variants-detail)
  - [Worked Cases: Rank, Scaling and Merge by Numbers](#lora-worked)
  - [Evaluation Protocol and Statistics for LoRA](#lora-eval-protocol)
  - [Related Methods and Contrasts](#lora-relations)
  - [Limits of the Evidence](#lora-limits)
  - [Open Questions: Low-Rank Adaptation](#lora-open)
  - [A Checklist for a LoRA Run](#lora-checklist)
  - [What the Section Establishes](#lora-closing)
  - [An Annotated Example: One LoRA Layer by Numbers](#lora-example)
  - [Notation for This Section](#lora-notation)
  - [The Sweep Grid and Its Reading](#lora-sweeps-detail)
  - [Memory and Throughput of Adapters in Detail](#lora-memory-detail)
  - [Deploying Adapters: Merged, Unmerged and Multiple](#lora-deploy)
  - [Reading the Section's Claims](#lora-reading)
  - [What the Section Establishes, Continued](#lora-closing2)
  - [Rank, Data and the Intrinsic Dimension](#lora-rank-data)
  - [What the Notebook Measures](#lora-notebook)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Quantized Fine-Tuning](#sec_lm_qlora)
  - [Integer Grids and the QTensor Layout](#qlora-grids)
  - [NF4 and Double Quantization](#qlora-nf4)
  - [Dequantize inside the Matmul](#qlora-kernel)
  - [LoftQ and the Three Deployments](#qlora-loftq)
  - [Quantization Basics: Grids, Blockwise and Error](#qlora-quant-basics)
  - [NF4, Lloyd-Max and Entropy in Detail](#qlora-nf4-detail)
  - [Scales, Double Quantization and the Bit Accounting in Detail](#qlora-scales)
  - [Fused Dequantization and Autograd in Detail](#qlora-kernel-detail)
  - [LoftQ, Residual Initialization and Optimizer States in Detail](#qlora-loftq-detail)
  - [Three Deployments, Merge and Precision in Detail](#qlora-deploy)
  - [Worked Cases: Error, Bits and Memory by Numbers](#qlora-worked)
  - [Evaluation Protocol and Statistics for QLoRA](#qlora-eval-protocol)
  - [Related Methods and Contrasts](#qlora-relations)
  - [Limits of the Evidence](#qlora-limits)
  - [Open Questions: Quantized Fine-Tuning](#qlora-open)
  - [A Checklist for a QLoRA Run](#qlora-checklist)
  - [What the Section Establishes](#qlora-closing)
  - [An Annotated Example: One Block through the Quantizer](#qlora-example)
  - [The Memory Ledger for QLoRA in Detail](#qlora-memory-detail)
  - [The Error Table and the Block-Size Trade](#qlora-blocktrade)
  - [Reading the Section's Claims](#qlora-reading)
  - [The Libraries, Oracles and the Layout Contract](#qlora-libraries)
  - [Notation for This Section](#qlora-notation)
  - [What the Section Establishes, Continued](#qlora-closing2)
  - [The 8B Run's Recipe by Numbers](#qlora-recipe)
  - [What the Section Establishes, Continued (II)](#qlora-closing3)
  - [Choosing a Quantizer: A Short Decision Table](#qlora-choose)
  - [What the Notebook Measures](#qlora-notebook)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Fine-Tuning at Scale and Toolchains](#sec_lm_ft_multi_gpu)
  - [Sharding Frozen Weights and Adapters](#ft-scale-ledger)
  - [Quantized Codes under Sharding](#ft-scale-quant)
  - [Full Fine-Tuning and Offload Arithmetic](#ft-scale-full)
  - [Toolchains as Configuration](#ft-scale-tools)
  - [Past One Node: A Mixture of Experts](#ft-scale-moe)
  - [FSDP2, ZeRO-3 and the Sharded Frozen State](#fts-sharding-basics)
  - [The Per-GPU Ledger in Detail](#fts-ledger-detail)
  - [Communication, Topology and the All-Gather](#fts-comm-detail)
  - [Sharding Quantized Codes and the Shard-Safe View](#fts-quant-shard-detail)
  - [Full Fine-Tuning, Offload and the Node Counts](#fts-full-offload)
  - [Toolchains, Defaults and the Bisection](#fts-tools-detail)
  - [FLOPs, MFU and the 4:6:6:8 Pattern](#fts-flops-detail)
  - [Mixture-of-Experts at Scale and the Header Ledger](#fts-moe-detail)
  - [Worked Cases: Ledger, Node Counts and Communication by Numbers](#fts-worked)
  - [Evaluation Protocol and Statistics for the Scale Runs](#fts-eval-protocol)
  - [Related Methods and Contrasts](#fts-relations)
  - [Open Questions: Fine-Tuning at Scale](#fts-open)
  - [A Checklist for a Multi-GPU Fine-Tuning Run](#fts-checklist)
  - [What the Section Establishes](#fts-closing)
  - [An Annotated Example: A 27B LoRA Step through the Ledger](#fts-example)
  - [Notation for This Section](#fts-notation)
  - [Reading the Section's Claims](#fts-reading)
  - [Topology, Bandwidth and the Exposed Time by Numbers](#fts-topo)
  - [What the Section Establishes, Continued](#fts-closing2)
  - [The Shard Sizes at N = 1, 2, 4 and 8](#fts-shards)
  - [What the Notebook Measures](#ft-scale-notebook)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Merging and Retaining Capabilities](#sec_lm_merging)
  - [Task Vectors and the Linearization Residual](#merge-vectors)
  - [TIES, DARE and SLERP](#merge-methods)
  - [Soups, Composition and Forgetting](#merge-soups)
  - [Task Vectors and Task Arithmetic in Detail](#merge-task-vectors-detail)
  - [The Linearization Residual and Cross-Curvature in Detail](#merge-residual-detail)
  - [Ancestry, Tokenizers and the Loss Barrier in Detail](#merge-ancestry-detail)
  - [TIES: Trimming, Election and Agreement in Detail](#merge-ties-detail)
  - [DARE: Drop, Rescale and the Variance in Detail](#merge-dare-detail)
  - [SLERP and the Geometry of Averaging in Detail](#merge-slerp-detail)
  - [Soups, Interpolation and Replay in Detail](#merge-soups-detail)
  - [Composing LoRA Adapters and Exact Concatenation](#merge-lora-compose)
  - [Worked Cases: Vectors, Variance and Conflicts by Numbers](#merge-worked)
  - [Evaluation Protocol and Statistics for Merging](#merge-eval-protocol)
  - [Related Methods and Contrasts](#merge-relations)
  - [Limits of the Evidence](#merge-limits)
  - [Open Questions: Merging and Retaining Capabilities](#merge-open)
  - [A Checklist for a Merge Experiment](#merge-checklist)
  - [What the Section Establishes](#merge-closing)
  - [An Annotated Example: Two Task Vectors by Numbers](#merge-example)
  - [Notation for This Section](#merge-notation)
  - [Reading the Section's Claims](#merge-reading)
  - [Weights or Passages: Retrieval against Fine-Tuning in Detail](#merge-rag)
  - [Additivity, Sparsity and the Energy Observation](#merge-additivity)
  - [What the Section Establishes, Continued](#merge-closing2)
  - [Notation for This Section, Continued](#merge-notation2)
  - [The Merge Arms Read Across One Table](#merge-arms-demo)
  - [What the Section Establishes, Continued (II)](#merge-closing3)
  - [The Chapter in One Page](#merge-chapter-summary)
  - [What the Notebook Measures](#merge-notebook)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)

The reader has a pretrained model that continues text and a task it should do instead: follow an instruction, keep to a format, stop when the answer is complete, classify a message. Changing some weights on a few thousand examples is the oldest route, and the questions that remain are which weights may move, in what precision, on which examples, and what the base model forgets while they move.

The sections follow the choices a reader makes in order. [Section 24.1](#sec_lm_full_finetuning) asks how much of the model should move and what each unfrozen block costs in memory and forgetting; [Section 24.2](#sec_lm_sft) makes a training prefix equal to the inference prompt token for token; [Section 24.3](#sec_lm_instruction_data) asks what makes an example worth training on at a fixed token budget; [Section 24.4](#sec_lm_lora) writes the update as two thin factors, and [Section 24.5](#sec_lm_qlora) stores the frozen weights in four bits while the adapters train in sixteen; [Section 24.6](#sec_lm_ft_multi_gpu) carries the recipe to one node of eight GPUs; and [Section 24.7](#sec_lm_merging) adds adapters together and measures what the sum forgets. Reward-based training is [Chapter 25](09_rl.md#chap_lm_rl) and quantization for inference begins in [Chapter 28](12_compression.md#chap_lm_compression); [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) derives the sharded training state that [Section 24.6](#sec_lm_ft_multi_gpu) runs without re-deriving.

Running examples use the Qwen3 dense ladder through `d2l.load_hf`: Qwen3-0.6B-Base for every T1 notebook, Qwen3-1.7B-Base for the comparison at T2 in [Section 24.1](#sec_lm_full_finetuning) and in [Section 24.5](#sec_lm_qlora), Qwen3-8B-Base for the QLoRA headline within 15 GiB, and Qwen3.8-27B on a node of eight 40 GB GPUs for [Section 24.6](#sec_lm_ft_multi_gpu), with Qwen3-32B as the dense fallback. The book's own checkpoint `d2l.load_qwen3` and the reference model `d2l.load_reference_model` are the non-Qwen oracles, and every notebook commits its logs, adapters and queries to `DATA_HUB` so the analysis cells run without a GPU.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, read the Hugging Face smol course, the PEFT documentation and its LoRA
guide, and *LoRA Without Regret*. Between them they cover a library-first path
through instruction tuning and adapters, the configuration reference, and the
experimental protocol for comparing adapters with full fine-tuning. The chapter
has no notebook of further reading.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) with its [assignment 5](https://github.com/stanford-cs336/assignment5-alignment), [Stanford CS224N, Winter 2026](https://web.stanford.edu/class/cs224n/) and [CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026): the SFT assignment pattern and the fine-tuning and PEFT lectures that the sections of this chapter serve.

**Templates, data and recipes**

- The [Hugging Face smol course](https://huggingface.co/learn/smol-course/en/unit0/1) is the gentlest SFT and LoRA path in TRL for a library-first reader; read it beside [Section 24.1](#sec_lm_full_finetuning) and [Section 24.2](#sec_lm_sft).
- [Hugging Face chat templating](https://huggingface.co/docs/transformers/chat_templating) documents the serialization contract of [Section 24.2](#sec_lm_sft), and the [alignment handbook](https://github.com/huggingface/alignment-handbook) shows recipes as configuration files for [Section 24.6](#sec_lm_ft_multi_gpu).

**Adapters and quantized fine-tuning**

- The [PEFT documentation](https://huggingface.co/docs/peft/index), its [LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora) and its [quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization) are the configuration reference and oracle for [Section 24.4](#sec_lm_lora) through [Section 24.6](#sec_lm_ft_multi_gpu).
- [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) gives the experimental protocol for comparing adapters with full fine-tuning, and [Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms) gives rank, alpha and seed-variance experiments; both accompany [Section 24.4](#sec_lm_lora).
- [Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA](https://huggingface.co/blog/4bit-transformers-bitsandbytes) is the practitioner's account of NF4 and double quantization, and [FSDP-QLoRA](https://www.answer.ai/posts/2024-03-06-fsdp-qlora.html) the engineering account of sharding quantized frozen weights; read them with [Section 24.5](#sec_lm_qlora) and [Section 24.6](#sec_lm_ft_multi_gpu).
- [torchtune](https://github.com/pytorch/torchtune) offers readable single-device and distributed recipes as a frozen, pinned reference; [Tinker](https://thinkingmachines.ai/tinker/) is a hosted trainer for models larger than a node, cited and not run.

## Full Fine-Tuning <a id="sec_lm_full_finetuning" name="sec_lm_full_finetuning"></a>

The reader has already frozen a backbone and trained a new head on top of it
([Frozen Parameters](10_chapter_builders-guide.md#subsec_freezing)):
`requires_grad=False` removes a parameter from the optimizer and its gradient
from memory, and only the head learns. Fine-tuning asks how much more of the
model should move. Qwen3-1.7B has 28 blocks and $1{,}720{,}574{,}976$
parameters; unfreezing all of it for a 77-way intent classifier costs about
27.5 GB of static memory at 16 bytes per parameter, while unfreezing only the
top four blocks costs a fraction of that and, on a few thousand labelled
messages, comes close to the same accuracy. Memory and task accuracy are not
the only costs. A model that moves every weight also forgets some of what it
knew, and the forgetting can be measured on the same suite that measured the
base model. This section builds the ledger that predicts memory before a run,
measures both costs against unfreezing depth, and leaves the question of
whether every weight must move at all to the low-rank adapters of [Section 24.4](#sec_lm_lora).

### Unfreezing Depth and Layer-Wise Learning Rates <a id="ft-unfreezing" name="ft-unfreezing"></a>

Start from the frozen backbone of the Basics chapter. A model has $L$ blocks;
`d2l.freeze_until(model, trainable_blocks=k)` sets `requires_grad` to false on
every parameter except those of the last $k$ blocks and the new task head.
Two implementation details are part of the definition. First, the tied
embedding and output head are one tensor: freezing the embedding also freezes
the head, and an untied model is needed if the head is to move while the
embedding stays put. Second, the optimizer holds no state for a frozen
parameter; the ledger below charges optimizer moments only to the trainable
parameters, and a check confirms that no state is allocated for a frozen one.

The layers that do move need not share one learning rate. A common choice
decays the rate with depth: block $i$ of $L$, counting from the input, trains at

$$\eta\_i = \eta \cdot \gamma^{L - 1 - i},$$

so the last block and the head see $\eta$ while earlier blocks see a fraction
$\gamma$ of the rate of the block after them. Norm scales and biases are
usually excluded from the decay, $\gamma = 1$ for them, because a small
multiplicative factor on a scale parameter is not a displacement of a feature.
The geometric schedule is a smooth version of gradual unfreezing: early layers
hold general features that survive the task, late layers hold the features
closest to the labels, and a lower rate on the early layers moves them less.
The notebook keeps the schedule as a list of parameter groups from
`d2l.layerwise_lr_groups`, so the optimizer sees one group per decay level.

```python
d2l.freeze_until(model, trainable_blocks=4)      # last four blocks + head move
groups = d2l.layerwise_lr_groups(model, lr=2e-5, gamma=0.5)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(trainable, "trainable parameters")
```

### A Task Head or a Generative Answer <a id="ft-head-vs-gen" name="ft-head-vs-gen"></a>

There are two ways to turn a pretrained language model into a classifier. The
first adds a head over the last non-pad token: `d2l.LastTokenClassifier`
applies a linear map to the hidden state of the last position that is not
padding and returns $C$ logits for the $C$ classes. The index of the last
non-pad token must come from the attention mask, never from position $-1$: with
left padding the last position is padding, and a model that indexes $-1$
reads a pad vector as the sentence. The loss is the usual cross-entropy over
the labelled messages, and the head's learning rate is set ten times the
backbone's in the experiments.

The second is to ask the model to write the answer. The message is rendered
into a prompt with the candidate label words, the model's next-token
distribution is restricted to those words, and the class with the largest
probability is the prediction. That is the constrained choice of
`d2l.score_choices` from the evaluation chapter: the label is read from the
next token's probability mass over the label words, and the label mass says
whether the choice is a real preference or only the least unlikely word.
Generative answering needs no new head and uses the model's knowledge of the
label words, but it has an extra cost: the answer can fail to be a valid label
at all. The output-validity rate — the fraction of generated answers that parse
to one of the classes — is reported beside the accuracy of the generative arm,
and the arm is disadvantaged when the labels are not words the model would
naturally write.

Which wins depends on how much labelled data there is. With very few examples
the generative arm uses the pretrained model's prior over label words and
often leads; as the labelled set grows the discriminative head learns from
every example and the two meet. The notebook tests the two arms at
$n \in \\{64, 256, 1{,}024, 9{,}000\\}$ labels on the same backbone and reports
the paired difference, with "within noise" printed when its interval contains
zero.

### The Memory Ledger <a id="ft-ledger" name="ft-ledger"></a>

The static memory of a training step is the sum of what must be held per
parameter, plus activations and logits. Write $P$ for the number of parameters
with tied tensors counted once, $b\_w$ and $b\_g$ for the bytes per parameter of
the weight and its gradient, $b\_m$ for the fp32 master copy when the weight
itself is kept in a low precision, and $s b\_s$ for the optimizer state, two
moments of $b\_s$ bytes each for AdamW. The static term is

$$M\_{\text{static}} = P\left(b\_w + b\_g + b\_m + s b\_s\right),$$

and the memory of a step adds the saved activations and the logits term of the
largest micro-batch the loss is computed on. The precision conventions of the
chapter are the rows of the table below.

| scheme | $b\_w$ | $b\_g$ | $b\_m$ | $s b\_s$ | bytes per parameter |
|---|---|---|---|---|---|
| fp32 | 4 | 4 | 0 | 8 | 16 |
| bf16 weights, fp32 master | 2 | 2 | 4 | 8 | 16 |
| bf16 weights, fp32 master and fp32 gradient accumulator | 2 | 6 | 4 | 8 | 20 |
| pure bf16 | 2 | 2 | 0 | 4 | 8 |
| bf16 weights, fp32 master, 8-bit optimizer | 2 | 2 | 4 | 2 | 10 |

The gradient-accumulator row keeps the bf16 gradient (2 bytes) and an fp32 accumulator (4 bytes), so $b\_g = 6$ for that row and the columns sum to its 20 bytes.

The fp32 row is the classic ledger of [Section 13.4](19_chapter_computational-performance.md#sec_memory_precision);
the bf16 rows are the ones that fit a smaller card. Qwen3-1.7B's
$1{,}720{,}574{,}976$ parameters at 16 bytes are 27.5 GB before any activation,
which leaves about 13 GB of a 40 GB card for activations and for the logits
term; Qwen3-0.6B's $596{,}049{,}920$ parameters at the same rate are 9.5 GB;
Qwen3-8B's $8{,}190{,}735{,}360$ parameters are 131 GB and fit no single card.
The 8-bit AdamW arm of `bitsandbytes.optim.AdamW8bit` lowers the two moments to
two bytes in total, about 10 bytes per parameter, and brings 1.7B to 17.2 GB.
The `d2l.ft_memory` function returns the ledger for any shape and scheme, with
arguments for sharding and quantization reserved for [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) and [Section 24.5](#sec_lm_qlora) and with its
defaults unchanged.

The logits term is often the term that surprises a reader. For a micro-batch of
$b s$ tokens and a vocabulary of $V = 151{,}936$ entries, the logits are
$b s V$ numbers; at 4,096 tokens the logits and their gradient need about
6.2 GB, and Qwen3-1.7B's static state leaves no room for them beside the 1.7B
weights on a 40 GB card. Computing the loss in chunks with
`d2l.chunked_lm_loss` reduces the live logits to one chunk at a time and is
therefore a condition for the headline run to fit, not an optimization. The
notebook checks `d2l.chunked_lm_loss` against
`F.cross_entropy(reduction='sum')` to $10^{-6}$ relative on three chunk sizes,
and compares the ledger's static count with `max_memory_allocated` within 3%.

### bf16 Absorption <a id="ft-absorption" name="ft-absorption"></a>

Storing the weights themselves in bf16 saves the master copy's bytes but loses
some updates. A bf16 number has seven explicit mantissa bits, so the spacing
between neighbouring weights near a magnitude $|w|$ is

$$\mathrm{ulp}(w) = 2^{\lfloor \log\_2 |w| \rfloor - 7}.$$

An addition changes a bf16 weight only if its magnitude is at least half that
spacing; a smaller update is rounded back to the same value and the weight is
frozen by the format rather than by `requires_grad=False`. With an Adam-sized
update $|\Delta| \approx \eta$, the weight must satisfy
$|\Delta| \ge \frac{1}{2}\mathrm{ulp}(w)$ for a change to be possible, which
gives $|w| < 256 \eta$ as a sufficient condition and $|w| < 512 \eta$ as a
necessary one. At $\eta = 10^{-5}$ the two thresholds are
$2.6 \times 10^{-3}$ and $5.1 \times 10^{-3}$: a pure-bf16 run at that rate
cannot move the larger weights at all, which is why its loss stalls after the
first steps. The fp32 master copy costs its four bytes per parameter and buys
the removal of the threshold; the alternative is stochastic rounding, which
rounds an update to the nearer representable value in expectation by stochastically
choosing the upper value with probability equal to the fractional part, at the
price of noise. The notebook measures the changed fraction of a real
projection's weights against the prediction within one percentage point, and
shows stochastic rounding's mean matching $\Delta$.

### Forgetting and Retention <a id="ft-forgetting" name="ft-forgetting"></a>

Fine-tuning is not free even when it fits. The model came with capabilities
measured in [Section 18.5](02_pretrained.md#sec_lm_eval_suites);
replacing part of its weights on one task can lower its score on the evaluation
suite. The notebook measures a retention delta: the base model's suite score
minus the fine-tuned model's, paired over the same evaluation items with a
confidence interval from `d2l.paired_bootstrap`. A delta whose interval contains
zero is reported as no change, not as a small loss. The expectation is that
unfreezing more blocks moves the model further from the base, so forgetting
grows with the trainable fraction while task accuracy grows with it too; the
experiment measures where the two curves cross. Replaying the base model's own
text beside the task data is the standard remedy, and [Section 24.7](#sec_lm_merging) measures how much
replay restores the suite at what cost in task accuracy.

### What Fine-Tuning Changes <a id="ft-why-finetune" name="ft-why-finetune"></a>

Fine-tuning continues the pretrained model's training on task data with a
supervised loss. Three things can change, and the recipes of this chapter
differ in which of them they target. The **format** changes: the model learns
to follow an instruction, to emit a template, to stop at an end-of-turn
marker, or to answer in one word instead of continuing the text. The **task
mapping** changes: the representation the model already has is mapped to the
labels, either by a new head on the frozen features or by moving the features
themselves toward the labels. The **knowledge** may change: training on
in-domain text can add facts or vocabulary the base model lacks, though with a
few thousand labelled examples the change is usually smaller than the
practitioner hopes. The chapter's sections take the three in turn: the
supervised instruction tuning of [Section 24.2](#sec_lm_sft) targets format and mapping, the
instruction data of [Section 24.3](#sec_lm_instruction_data) asks which examples teach which, and the
parameter-efficient methods of [Section 24.4](#sec_lm_lora) and [Section 24.5](#sec_lm_qlora) restrict where the mapping can
move.

The **frozen-feature baseline** is the reference point. A linear probe —
features from the frozen backbone, a linear head trained on them — measures
how much of the task is already linearly readable from the pretrained
representation; the gap between the linear probe and the fully fine-tuned
model is the part of the task that needs the features to move. The gap is
small when the task is close to the pretraining distribution (topic,
sentiment, well-formed intent classification) and large when the task needs a
computation the pretrained features do not represent (a new output format, a
domain with unfamiliar terms, a structured prediction the model never saw).
The notebook's arms — {all, top 14, top 4, head only} blocks — trace the gap
in between: the head-only arm is the linear probe's cousin and the fully
unfrozen arm is the lower bound on the gap.

The **objective** is empirical risk on labelled pairs: the model is given the
input (the message, the prompt) and a loss is computed on the target (the
label, the response). The section's classification setting uses cross entropy
on the C class logits; the instruction-tuning setting of [Section 24.2](#sec_lm_sft) uses the
token-level cross entropy on the completion tokens with a mask over the
prompt. Both are the same object: a per-example loss that the optimizer
descends on the training set, with the generalization error estimated on a
held-out split. The difference between them is what the target is: a class
index for the classifier, a token sequence for the generative model. The
**data size** matters differently in the two: a classifier maps every example
to one of C classes and needs enough examples per class; a generative model
spreads the supervision over every completion token and needs fewer examples
to learn the format but more to learn specific content.

**When fine-tuning is the right tool** is a design question with three
answers. Fine-tune when prompting, few-shot examples and retrieval already
recover the answer and the remaining error is a task-mapping error the
features can fix; fine-tune when the output format must be exact because a
downstream parser consumes it; and fine-tune when the latency budget cannot
afford a long prompt (a smaller fine-tuned model can replace a larger prompted
one). The opposite cases are equally worth naming: a one-off classification
with ten labelled examples is better served by a prompt with examples and a
linear probe than by a full fine-tuning run; a task whose knowledge changes
every week is better served by retrieval than by fine-tuning, because the
weights are stale as soon as the next document arrives; and a task whose
labels are noisy is a task where fine-tuning will fit the noise — the
train-time gain can be real and the test-time gain zero.

Fine-tuning has two costs the chapter measures on the same axes. The
**memory** cost is the static training state of Section 24.1's ledger: the
weights, gradients, master copies and optimizer moments of every parameter
that moves. The **forgetting** cost is the loss of the base model's abilities
on the evaluation suite: a model that moves all its weights toward the task
also moves away from what it knew. The two costs point in opposite directions
from the unfreezing depth: deeper (more blocks moving) raises the task
accuracy and the forgetting, and lowers the memory saved by freezing. The
section's claim is that the trade-off is monotone on both sides over the arms
the notebook runs; [Section 24.7](#sec_lm_merging) measures how much replay or merging restores.

The **data distribution** is the remaining lever. Fine-tuning on the same
distribution as the test set is an i.i.d. supervised problem; fine-tuning on a
narrow distribution (one intent's phrasings, one template) and testing on a
broad one is a covariate shift the model may not bridge. The notebook splits
by message, not by class; a class that appears only in training is counted in
the training loss and not in the test accuracy; and the per-class accuracy
table is reported for the arms so that a pooled accuracy cannot hide a class
the model lost.

### Unfreezing Depth in Detail <a id="ft-depth-detail" name="ft-depth-detail"></a>

Qwen3-1.7B has 28 blocks, a hidden size of 2,048, 16 attention heads with 8
key-value heads, an intermediate size of 6,144 and a vocabulary of 151,936. A
block has about 50 million parameters — the attention projections about 12.6
million and the gated MLP about 37.7 million — so the 28 blocks carry about
1.4 billion of the 1.72 billion; the embedding and the tied output head carry
the rest. The arms the notebook runs are therefore not arbitrary fractions:
the top four blocks are about 201 million parameters, 11.7 percent of the
model; the top 14 are about 705 million, 41 percent; the head-only arm moves
the task head's 157,773 parameters and the frozen backbone's weights do not
move at all.

The **static memory** of each arm follows the ledger. The fully unfrozen arm
is 1.7206 billion parameters at 16 bytes = 27.5 GB. The top-4 arm keeps the
frozen 1.519 billion parameters in bf16 (3.04 GB) and carries the trainable
201 million at 16 bytes (3.22 GB), about 6.3 GB in all. The top-14 arm keeps
1.015 billion frozen (2.03 GB) and carries 705 million trainable (11.3 GB),
about 13.3 GB. The head-only arm is the frozen backbone at bf16 (3.44 GB) plus
a few megabytes. The same 40 GB card holds all four arms, and the fully
unfrozen arm's 27.5 GB leaves room for activations only because the logits are
chunked; the top-4 arm's 6.3 GB leaves room for larger micro-batches. The
memory saving from freezing is therefore not the trainable fraction times 16
bytes minus nothing: the frozen weights still occupy their bf16 bytes, and the
saving is the trainable parameters' gradient, master and optimizer state,
which is 14 of the 16 bytes per parameter.

The **layer-wise learning rate** is a smooth alternative to choosing a depth.
The schedule $\eta\_i = \eta \gamma^{L - 1 - i}$ gives the last block and the head the full rate and discounts
each earlier block by a factor $\gamma$. At $\gamma = 0.5$ and L = 28 the discount on the
first block is $2^{-27}$, about $7.5 \times 10^{-9}$, so its rate at $\eta = 10^{-3}$ is about $7.5 \times 10^{-12}$ — small enough
that the early blocks are effectively frozen by the schedule, which is the
point: the discount is a soft version of freezing, and the two are chosen by
the same experiment. At $\gamma = 0.8$ the discount is $0.8^{27} \approx 0.0024$ (about one four-hundredth of
the top rate); at $\gamma = 0.9$ it is $0.9^{27} \approx 0.058$ (about one seventeenth). The schedule applies
to matrices; norms and biases keep $\gamma = 1$ because a multiplicative factor on a
scale parameter is not a displacement of a feature and shrinking it would
change the model's normalization rather than its direction.

The **gradual unfreezing** procedure is the discrete version: train the last
block for a few hundred steps, unfreeze the one before it, and continue until
the desired depth is open. Its argument is that the randomly initialized head
produces large gradients at the start, and letting those gradients reach the
early blocks would disrupt them; opening the depth in stages lets the head
settle first. The notebook's layer-wise schedule is the smooth version, and
the two are compared on the same four arms: the claim is that the schedule
matches the frozen-depth arms' accuracy at the same memory, not that it beats
full fine-tuning. The parameter groups of `d2l.layerwise_lr_groups` are the mechanism: one group per
decay level, so the optimizer's per-group state is allocated per level and a
group can be inspected (its rate, its parameter count) as the run's
configuration.

The **depth's empirical shape** is what the notebook measures: task accuracy
rises with the trainable fraction and flattens, while the retention delta
falls with the trainable fraction and steepens. The top-4 arm is the
interesting point — most of the accuracy of the full arm at a third of the
memory and a fraction of the forgetting — and the notebook's claim is the
paired difference between the fully unfrozen and the top-4 arm on the test
items, with the retention difference beside it. Whether the same depth would
suffice for a different task is not claimed: the depth is chosen per task on
validation, and the test split is used once, for the reported comparison.

The **time** cost per arm is the other half of the ledger: the frozen blocks'
forward pass is still computed (their gradients are not), so a run with four
trainable blocks costs the forward pass of all 28 blocks plus the backward
pass of four. The backward pass for a frozen block's inputs is still needed if
the block before it is trainable — the chain rule runs through it — so
freezing a block saves the parameter gradients and the optimizer state, not
the activation flow through it. The notebook reports step time per arm and
confirms that the frozen arms are faster by the backward's share of the
trainable blocks, not by the trainable fraction of the parameters.

### The Task Head in Detail <a id="ft-head-detail" name="ft-head-detail"></a>

The task head of `d2l.LastTokenClassifier` is a linear map from the hidden state of the last non-pad
token to C logits. Three details are definitions rather than choices. The
**index** of the last non-pad token comes from the attention mask: with left
padding the last position is a pad, so indexing position −1 reads a pad vector
and the classifier sees zeros. The **pooling position** is the last non-pad
token of a causal model because that position has seen the whole message; mean
pooling over the real tokens is the alternative and is not used here because
the causal model's last position is the one the pretraining objective trained
to summarize the prefix. The **head's parameters** are $2{,}048 \times 77 + 77 = 157{,}773$ for the 77 intents:
the head is a rounding error against the 1.7206 billion backbone parameters
and a fine-tuned head is the cheapest arm in the notebook.

The **loss** is cross entropy over the message's class logits, averaged over
the examples in the micro-batch. The label smoothing option moves a fraction
of the target mass to the other classes, which limits the head's confidence;
the notebook's default is no smoothing and its validation sweep includes a
smoothed arm. The **learning rate** of the head is ten times the backbone's —
the head starts from scratch and must move fast, the backbone is already
trained — and the head's optimizer state is tiny beside the backbone's. With
the head-only arm the frozen features never change, and the task is a linear
probe of the last hidden state; the head's learning rate sweep on that arm is
the linear probe's regularization sweep.

The **initialization** matters for the head: a zero-initialized linear layer
outputs a uniform distribution over the classes, which is the right start for
a balanced classifier but hides the prior; a small random initialization
breaks the symmetry. The class prior of the 77-intent set is not uniform, and
a head trained to convergence reproduces the prior in the margins of its
logits; calibration on validation measures how well. The **calibration**
question — whether a predicted probability of 0.8 means 80 percent correct —
is measured by `d2l.ece` on the validation split, with temperature scaling fitted on
validation and reported beside the untempered numbers. The notebook reports
the calibration table for the head arms so that an arm with a better accuracy
and a worse calibration is not quietly preferred for downstream uses that need
probabilities.

The **metric** is not accuracy alone. The 77-intent set is unevenly populated,
and a head that predicts the majority intent for every message can have a
non-trivial accuracy; the notebook reports per-class recall, macro-F1 and the
confusion matrix's largest off-diagonal cells beside the pooled accuracy. A
class that appears only in training is reported as zero recall on the test and
not hidden in the average. The generative arm's validity rate is the analogous
diagnostic: an arm that cannot produce a valid label has a zero accuracy and a
validity number that explains it.

The **head against the generative answer** is the section's data-size
question. At $n = 64$ labels the head has 64 examples per 77 classes — most classes
have one or none — and the head cannot learn from that; the generative arm
reads the label words' prior from the pretrained model and often leads. At $n = 1{,}024$
the head has about 13 examples per class and the two meet; at $n = 9{,}000$ the head has
about 117 per class and the discriminative arm's supervision per example is
dense. The notebook's four-label sizes are chosen to cross the meeting point,
and its claim is the paired difference per size with the "within noise" answer
when the interval contains zero.

### Generative Answering in Detail <a id="ft-gen-detail" name="ft-gen-detail"></a>

The generative arm asks the model to write the label. The prompt is the
message followed by an instruction naming the candidate label words; `d2l.score_choices` of
[Section 18.4](02_pretrained.md#sec_lm_scoring) reads the next-token distribution restricted to those words, and the class
with the largest probability is the prediction. Three quantities are reported.
The **prediction** is the argmax over the label words; the **label mass** is
the sum of their probabilities — the probability the model puts on the answer
being one of the classes rather than on some other token; and the **validity
rate** is the fraction of generated answers that parse to one of the classes
when the model generates freely rather than being scored over the candidate
list. The arm's accuracy is reported beside its validity rate because an arm
that cannot produce a valid label has no accuracy to report.

The **label words** are part of the model. A label like "refund" may be one
token or several; a multi-token label is scored as the product of its tokens'
probabilities given the prompt, with the length normalization variants of `d2l.score_choices`.
The leading space matters: the tokenizer's " refund" and "refund" are
different tokens with different probabilities, and the scoring function uses
the label as the template renders it. The **order** of the candidate list in
the prompt is a prompt-engineering choice; the classifier arm has no such
choice, and the notebook fixes the order and reports the prompt in the
appendix. A label word that is rare in pretraining has a low probability
whatever the message; that is the arm's prior, and its label mass says how
confident the prior is.

The **data-size comparison** is the arm's point. The head arm learns a map
from the hidden state to 77 classes and needs examples per class; the
generative arm reads the pretrained model's probability of the label words,
which is a prior available at zero labels. At $n = 64$ the head has almost nothing
per class and the generative arm has the prior; the generative arm leads. As
$n$ grows the head's supervised signal grows linearly in $n$ while the
generative arm's prior saturates; the two meet around $n = 1{,}024$ in the notebook's
arms, and the head leads beyond. The comparison is not "generative is better"
or "discriminative is better"; it is the crossing point of two learning
curves, and the notebook's claim is the paired difference per data size.

The **label mass** is the calibration diagnostic. A message whose label mass
is low is one where the model thinks the answer is probably not one of the
classes; the arm's prediction there is the least unlikely label word. The
notebook reports accuracy by label-mass decile, and the exercise asks for the
label-mass threshold that would route low-mass messages to a human. The mass
and the accuracy are correlated but not identical: a high mass with a wrong
answer is a confident wrong label, the case calibration is about, and `d2l.ece` on
the validation split measures it for both arms.

The **validity** of free generation is a second failure mode. Scoring over the
candidate list never produces an invalid label — the probability is computed
for each candidate and one is chosen — so the validity rate applies to the
free-generation variant that the notebook reports as a diagnostic. A model
that writes "I think this is about a refund" instead of "refund" is invalid to
a parser, and the validity rate is the fraction it happens. The scored variant
is the arm the accuracy comparison uses because it cannot fail in that way;
the free variant is the deployment's question, and the notebook reports its
validity beside the scored accuracy.

### The Memory Ledger in Detail <a id="ft-ledger-detail" name="ft-ledger-detail"></a>

The ledger's static term is a sum over parameters, and each column is a
decision the run makes. The **weight** column $b\_w$ is the storage of the
weights themselves: 4 bytes in fp32, 2 in bf16, 2 in fp16. The **gradient**
column $b\_g$ is the storage of the accumulated gradient: 4 bytes in fp32, 2 in
bf16, 6 when the bf16 gradient is paired with an fp32 accumulator. The
**master copy** column $b\_m$ is the fp32 copy of the weight kept when the weight
is stored in low precision: 4 bytes in the bf16 rows, 0 in the fp32 row. The
**optimizer** column $s b\_s$ is two moments of $b\_s$ bytes each for AdamW: 8 bytes
in fp32, 4 in pure bf16, 2 for the 8-bit AdamW. Adding the columns gives the
bytes per trainable parameter: 16 for fp32 or bf16 with an fp32 master, 20
with the fp32 gradient accumulator, 8 for pure bf16, 10 with the 8-bit
optimizer.

The **tied tensors** are the accounting subtlety. A model with tied input
embedding and output head stores one tensor used in two places; counting it
twice would overstate the ledger by the embedding's size — 311 million
parameters, 4.98 GB at 16 bytes for Qwen3-1.7B — and the ledger counts it
once. `d2l.ft_memory` takes the tied flag and the check compares its parameter count with
`sum(p.numel())` deduplicated by storage. When `d2l.freeze_until` freezes the embedding and the head is
tied, freezing the embedding freezes the head's weights too; a model that must
move the output head while keeping the embedding fixed needs untied weights,
and the notebook's tie check says which case a checkpoint is in.

The **frozen parameters** are charged the weight bytes only. The ledger of a
frozen arm is the frozen weights at $b\_w$ (bf16, 2 bytes) plus the trainable
parameters at the full 16 bytes; the savings come from the gradient,
master-copy and optimizer columns, which a frozen parameter does not have. The
**activations** are the second term: the saved tensors of the forward pass
kept for the backward, roughly the batch times the sequence length times the
hidden size times the number of saved tensors per layer. The notebook's
estimate is measured by `max_memory_allocated` and compared with the ledger within 3 percent; the
activation term is the difference between the static prediction and the
measured peak, and its size is the reason the micro-batch is chosen to fit
rather than to be large.

The **logits term** is the third term and the one that surprises. For a
micro-batch of $b s$ tokens — tokens, not sequences — and a vocabulary of
151,936, the logits are $b s V$ numbers. A bf16 logit's 2 bytes make the logits
alone $2 b s V$ bytes, and the cross entropy's backward keeps a second copy; at
4,096 tokens the term is about 6.2 GB, more than the static state of the top-4
arm and a fifth of the fully unfrozen arm. The section's response is `d2l.chunked_lm_loss`:
compute the logits for a chunk of positions at a time and accumulate the loss
and the gradient, so the live logits are one chunk rather than all $b s V$
entries. The chunking is a condition for the headline run to fit on 40 GB, not
an optimization, and its correctness is checked against the full cross entropy
to $10^{-6}$ relative on three chunk sizes.

The **ledger's uses** are three. Before a run, it predicts whether the
configuration fits and which column to shrink: a model that fits in bf16
weights but not with an fp32 master uses the fp32 master only if the
absorption argument allows pure bf16 (Section 24.1's absorption subsection); a
model that fits in memory but not in logits uses the chunked loss; a model
that fits on one card only with the 8-bit optimizer uses `bitsandbytes`. During a run,
the ledger's static prediction is compared with the measured peak; a gap
larger than 3 percent is a leak (a parameter still allocated for a frozen
block, an activation not freed). After a run, the ledger is the table's column
that says which arm is comparable with which: a 16-byte arm and a 10-byte arm
differ in memory and not in accuracy, and the table reports both numbers.

### Logits, Chunking and the Loss Computation <a id="ft-logits-chunking" name="ft-logits-chunking"></a>

The language-modeling loss is a softmax over the vocabulary for every
position, and the logits tensor is the largest live tensor of the step. The
full loss over $b s$ positions computes $b s V$ logits, normalizes them, and takes
the cross entropy against the next-token labels; the gradient of the loss
flows through the softmax into the hidden states and back through the model.
The unchunked computation is the reference: `F.cross_entropy` with `reduction='sum'` over the shifted
labels. Its memory is the logits plus the softmax's saved intermediate, which
is the reason for the 6.2 GB number at 4,096 tokens.

**Chunking** splits the $b s$ positions into chunks, computes the logits and the
loss for one chunk at a time, accumulates the sum of the losses and the
gradient into the hidden states, and frees the chunk's logits before the next
chunk. The result is the same loss and the same gradient — a sum over
positions does not care about the order the positions are summed in — with the
live logits reduced from $b s V$ entries to `chunk` times $V$. The notebook's check is
the relative difference against the unchunked loss, below $10^{-6}$, and a
chunk-size sweep showing that the memory falls with the chunk size while the
step time rises slightly. The chunked loss is the function the fully unfrozen
arm runs with; the top-4 arm fits without it on 40 GB but uses it anyway for
comparability of the step time.

The **shift** is the other detail of the loss: the logits at position t
predict the token at t + 1, so the labels are the input tokens shifted by one
and the last position's logits have no label. A label mask restricts the loss
to the supervised positions — for the classification task the loss is the
class logits over the whole example; for instruction tuning of [Section 24.2](#sec_lm_sft) the loss is
over the completion tokens only. The mask is a zero-one tensor aligned with
the shifted labels; a mask that is off by one position trains the model to
predict the last prompt token, a bug that the notebook's check (a one-example
loss compared against a hand computation) catches.

The **numerics of the chunked softmax** are the same as the unchunked one:
subtract the row maximum before the exponential, sum the exponentials, take
the log — the log-sum-exp trick — and the chunk boundary does not change the
result because each position's softmax is independent of the others. The
notebook's check computes the loss in float64 for a small batch and compares
the float32 chunked result to it, and it reports the maximum absolute
difference per chunk size; a chunk size that changes the loss beyond the
float32 rounding is a bug, not a numerical choice.

The **throughput** of the chunking is the trade the reader should know: the
chunked loop runs the logits projection once per chunk, and the small chunks
under-use the GPU's matrix units; the memory saving is bought with a modest
slowdown. The notebook's table reports step time and peak memory for two or
three chunk sizes, and the configuration's chunk size is the point where the
memory fits with the least slowdown. On the small models the logits term is
not binding and the chunking shows no gain; the fully unfrozen arm on the 1.7B
model is the configuration the chunking was introduced for.

### bf16 Arithmetic, the Master Copy and Stochastic Rounding <a id="ft-bf16-math" name="ft-bf16-math"></a>

The low-precision formats differ in where they put the bits. fp32 has one sign
bit, eight exponent bits and 23 mantissa bits; bf16 has one sign, eight
exponent and seven mantissa bits; fp16 has one sign, five exponent and ten
mantissa bits. bf16 keeps fp32's range and loses precision; fp16 keeps more
precision and loses range. Training in bf16 is the chapter's default because
the range of the gradients and the weights is the part that breaks in fp16,
and because the exponent's eight bits make the conversion a truncation of the
mantissa rather than a rescaling.

The **spacing** of bf16 numbers near a magnitude is $\mathrm{ulp}(w) = 2^{\lfloor \log\_2 |w| \rfloor - 7}$: seven mantissa bits
give 128 steps per power of two. Near $|w| = 1$ the spacing is $2^{-7}$, about 0.0078;
near $|w| = 0.001$ it is $2^{-17}$, about 7.6 × 10⁻⁶; near $|w| = 0.01$ it is $2^{-14}$, about 6.1 × 10⁻⁵. An
update rounded to bf16 changes the weight only if its magnitude is at least
half the spacing: the **absorption** condition $|\Delta| \ge \frac{1}{2}\mathrm{ulp}(w)$. With an Adam-sized update
$|\Delta| \approx \eta$, the update can change the weight when $|w| < 256\eta$ (sufficient) and cannot when
$|w| \ge 512\eta$ (necessary). At $\eta = 10^{-5}$ the ones are $2.56 \times 10^{-3}$ and $5.12 \times 10^{-3}$: a pure-bf16 run at that
rate cannot move weights above about 0.005, and the loss stalls after the
first steps when the large weights stop moving.

The **fp32 master copy** is the fix that costs four bytes per parameter. The
weight is stored in bf16 for the forward and backward passes, but the update
is applied to an fp32 master: the optimizer state and the update live in fp32,
and the master is rounded back to bf16 once per step. The rounding error of
the master copy is a relative error of $2^{-8}$ per step, small enough that the
accumulated update is not absorbed; the weights that the underlying optimizer
moves are the fp32 master's. The price is the four bytes in the ledger: 16
bytes per parameter instead of 12 for a bf16 arm without the master.

**Stochastic rounding** is the alternative that keeps the 12-byte ledger. A
deterministic round maps an update to the nearer representable value, and the
absorbed updates round back to the same value; stochastic rounding chooses the
upper representable value with probability equal to the fractional part of the
update's position in the grid. Its expectation is the exact update — $\mathbb{E}[\mathrm{SR}(x)] = x$ for
an x between the neighbouring representables — so over many steps the weight's
average trajectory is the fp32 one; the price is the noise, which adds to the
gradient noise the optimizer already has. The notebook shows the changed
fraction of a real projection's weights against the absorption prediction
within one percentage point and shows stochastic rounding's mean matching the
update to the fp32 precision.

The **check's construction** matters: the changed fraction is measured on a
real projection after a step, comparing the before and after bf16 weights, and
the prediction is the fraction of weights below the absorption threshold $256\eta$
(for the sufficient bound) or between the two thresholds (for the ambiguous
band). A run whose measured changed fraction is far from the prediction is a
run where the optimizer's update is not the assumed $\eta$-sized Adam update —
for example a weight decay term that adds to the update — and the check's role
is to catch that.

### Forgetting, Replay and Retention in Detail <a id="ft-forgetting-detail" name="ft-forgetting-detail"></a>

Fine-tuning moves the weights toward one task and, unless something prevents
it, away from the base model's abilities. The section's **retention delta** is
the measurement: the base model's score on the evaluation suite of [Section 18.5](02_pretrained.md#sec_lm_eval_suites) minus
the fine-tuned model's score, paired over the same evaluation items with an
interval from `d2l.paired_bootstrap`. The pairing is by item: the same questions are asked of the
base and of the fine-tuned model, so the difference's variance is the
item-level variance rather than the sum of two independent variances. A delta
whose interval contains zero is reported as no change, not as a small loss.

The **test is not the task test**. The task accuracy is measured on the task's
test split; the retention delta is measured on the evaluation suite of the
base model — the general abilities that the base was selected for. The two
axes are the section's plot: unfreezing more blocks raises the task accuracy
and lowers the suite score, and the arms trace the curve between the two. The
**expectation** is monotonicity: deeper arms forget more. The notebook tests
it, and the claim in the summary is the paired difference between the fully
unfrozen and the top-4 arms on both axes; a non-monotone point is reported
rather than smoothed.

The **mechanism** is the same as the task gain: the gradient on the task moves
every unfrozen parameter toward the task's features, and the base model's
features for the other tasks are displaced. The early blocks hold the more
general features and the late blocks hold the task-specific ones; that is why
the top-4 arms forget less — they move the layers closest to the labels. The
**learning rate** and the **epochs** are the second and third knobs: a smaller
rate moves less, and fewer epochs move less; the notebook holds them fixed at
the validation-chosen values for the depth comparison, and the reader should
read the depth effect as the effect at those settings.

**Replay** is the standard remedy: mix base-model-generated text into the task
data, so the gradient on the replayed text pulls the model back toward its
base behavior. The **replay fraction** is the share of the training tokens
that are replay; zero is the base arm, a small fraction is the usual setting,
and the notebook's exercise asks for the fraction that restores the suite to
within its interval of the base at the top-4 depth, and the task accuracy that
fraction costs. Replay is the phrase "replaying the base model's own text
beside the task data" of the summary; [Section 24.7](#sec_lm_merging) measures how much merging recovers
instead of replay.

The **regularizers** are the parameter-space versions: an L2 penalty toward
the base weights (weight-space decay) and a KL penalty between the fine-tuned
and base next-token distributions (distillation to the base). Both are the
same idea as replay — keep the model near its base — and both have the same
trade: the constraint reduces task accuracy while it reduces forgetting. The
notebook uses the depth arms plus replay and leaves the KL regularizer to the
exercise.

The **measurement's pitfalls** are worth listing: a suite item that leaked
into the fine-tuning data shows a smaller delta than the model truly has; a
suite whose score is noisy at the item level has wide intervals (the paired
bootstrap is the reason the interval is not wider); and a base model whose own
score was measured at a different precision or with a different prompt
template is not comparable. The notebook's suite is run with the same template
on both models, the same decoding settings, and the same item list; the only
difference is the weights.

### Worked Cases: Ledger, Absorption and Depth by Numbers <a id="ft-worked" name="ft-worked"></a>

The section's numbers are small enough to check. **The ledger's base cases.**
Qwen3-0.6B's 596,049,920 parameters at 16 bytes are 9.54 GB; Qwen3-1.7B's
1,720,574,976 parameters at 16 bytes are 27.53 GB; Qwen3-8B's 8,190,735,360
parameters at 16 bytes are 131.05 GB. In the 8-bit AdamW row, 1.7B at 10 bytes
is 17.21 GB and 0.6B at 10 bytes is 5.96 GB. In pure bf16 (8 bytes), 1.7B is
13.76 GB.

**The depth arms.** Each block is about 50.3 million parameters: the attention
projections 4.19 + 2.10 + 2.10 + 4.19 = 12.58 million and the gated MLP 12.58
× 3 = 37.75 million. The top-4 arm is 201.3 million trainable, 11.7 percent of
1.7206 billion; its static memory is 3.04 GB of frozen bf16 plus 3.22 GB of
trainable at 16 bytes = 6.26 GB. The top-14 arm is 704.6 million trainable, 41
percent, and 2.03 + 11.27 = 13.30 GB. The head-only arm is the 3.44 GB frozen
model plus the task head's 157,773 parameters and 2.5 MB of state.

**The absorption thresholds.** The sufficient threshold is $256 \times 10^{-5} = 2.56 \times 10^{-3}$ and the
necessary threshold $512 \times 10^{-5} = 5.12 \times 10^{-3}$. At $\eta = 2 \times 10^{-5}$ they are 5.12 and 10.24 times $10^{-3}$; at $\eta = 5 \times 10^{-5}$ they
are 1.28 × 10⁻² and 2.56 × 10⁻². The ulp at 1 is 0.0078; at 0.1 it is 2⁻¹¹ ≈
4.9 × 10⁻⁴; at 0.001 it is 7.6 × 10⁻⁶. A weight of 0.01 has ulp 6.1 × 10⁻⁵ and
half-ulp 3.0 × 10⁻⁵, so an update of 10⁻⁵ is absorbed at η = 10⁻⁵ and an
update of 5 × 10⁻⁵ is not.

**The layer-wise rates.** With L = 28 and γ = 0.5 the discount factor on block
0 is $2^{-27} = 7.45 \times 10^{-9}$; at η = 10⁻³ block 0's rate is $7.45 \times 10^{-12}$. With γ = 0.9 the factor is $0.9^{27} = 0.058$,
so the first block gets 5.8 percent of the top rate; with γ = 0.8 the factor
is $0.8^{27} = 0.0024$. The rate is the factor times η, and the table's numbers are the
factors, not the rates.

**The logits term.** 4,096 positions × 151,936 vocabulary = 622,329,856
entries; at 4 bytes each the logits are 2.49 GB, and the backward's saved copy
plus the cross-entropy's intermediate take the total to about 6.2 GB. The
chunked loss holds one chunk of positions at a time. The absorption check's
tolerance is one percentage point of the changed fraction, and the
chunked-loss check's tolerance is $10^{-6}$ relative on three chunk sizes.

### Evaluation Protocol and Statistics for Fine-Tuning <a id="ft-eval-protocol" name="ft-eval-protocol"></a>

The section's notebook has a protocol behind its four claims, and the protocol
is the part a reader can copy.

The **data split** is fixed before the arms: 10,003 training messages with
1,003 carved out for validation and 3,080 for test, from the 77-intent banking
classification set (CC-BY-4.0, citation printed). The split is by message and
by problem, not by pair or by class: a class that appears only in training is
counted in the training loss and reported as zero recall on the test. The
**selection** is on validation: the learning rate is chosen by the sweep over
{5, 10, 20, 50} × 10⁻⁶ on the validation split, and the test split is used
once for the reported comparison. A config chosen on test would make the
intervals too narrow and the differences too large.

The **arms** are the unfreezing depths {all, top 14, top 4, head only} crossed
with {head, generative} at $n \in \\{64, 256, 1{,}024, 9{,}000\\}$ labels, three seeds, with the head's learning
rate ten times the backbone's. The reduced T1 configuration uses
Qwen3-0.6B-Base, two seeds, one epoch at $n = 1{,}024$ and the arms {all, top 4}. The
**training settings** are sequence length 128, micro-batch 32, three epochs,
cosine decay with 3 percent warm-up, fp32 master weights; the batch size and
sequence length are fixed across arms so that the step count per epoch is the
same.

The **statistics** are paired. The accuracy difference between two arms is
computed per test item — the same 3,080 items for both arms, so the difference
is within item — and the interval is `d2l.paired_bootstrap` over the items; the retention delta
is paired the same way over the suite's items. Three seeds give the seed
spread, used as the yardstick for the T2 comparison; an interval that excludes
zero in one seed and straddles zero in another is reported as inconclusive.
The **claim rule** is the four fields: a comparison (which two arms), a metric
(accuracy, retention or memory), an interval (paired bootstrap) and the
three-seed sign.

The **memory claim** is not a sampling claim: the ledger predicts a static
number and the measured `max_memory_allocated` checks it within 3 percent. The **implementation
references** are the audit: the reference implementation is Transformers' `Trainer`
with `bf16=True`, `optim='adamw_torch_fused'` and gradient checkpointing for 20 steps; it must reproduce the
from-scratch loop's step-0 loss within $10^{-3}$ relative and its step-20 weights
within bf16 tolerance once accumulation normalization, the master copy and the
default weight decay are aligned. The defaults are a trap: `Trainer` applies weight
decay 0.01 to norms and biases, which the from-scratch recipe does not, and
the drift table lists the three sources.

The **checks** bind the implementation: the parameter count of `d2l.ft_memory` equals `sum(numel)`
with tied weights counted once; the chunked loss agrees with the full cross
entropy to $10^{-6}$ relative; last-token pooling equals manual indexing on both
left- and right-padded batches; `d2l.freeze_until` leaves exactly the expected parameter
names trainable and the optimizer holds no state for frozen parameters. A
reader reproducing the section runs the checks first — they are pure functions
and fail fast — then the reduced T1 arm, then the full arms from the committed
logs.

### Related Methods and Contrasts <a id="ft-relations" name="ft-relations"></a>

Full fine-tuning is the chapter's reference method; the other sections differ
in which part of the model moves, in which precision, and on which data.

**Against parameter-efficient fine-tuning.** The adapters of [Section 24.4](#sec_lm_lora) move only a
low-rank delta of each projection; the trade is the same depth question in a
different form: the low-rank delta has fewer trainable parameters, so its
memory is small and its forgetting is small, and its accuracy is bounded by
the rank's capacity. The QLoRA of [Section 24.5](#sec_lm_qlora) adds a quantized frozen base: the frozen
weights are stored in four bits and dequantized inside the matmul, and the
adapters train in sixteen. Full fine-tuning is the upper bound these methods
are compared against.

**Against linear probing and feature extraction.** The head-only arm is a
linear probe; the literature's "fine-tune just the head" is the same arm at a
different data size. The gap between the linear probe and the fully unfrozen
arm is the task's feature-adaptation gap; the chapter's claim is that the gap
is small on the intent task and that the top-4 arm sits near the full arm.

**Against instruction tuning.** [Section 24.2](#sec_lm_sft) changes the objective from the class label
to the completion tokens with a mask over the prompt, and changes the data
from labelled pairs to instruction–response pairs. The memory ledger and the
absorption argument are the same; the mask and the packing are new. The
classification head is a special case of the generative objective in which the
target is one token.

**Against RL.** Reward-based training is [Chapter 25](09_rl.md#chap_lm_rl): the objective is a reward rather
than a label, and the data are the policy's own samples. Supervised
fine-tuning is the behaviour-cloning special case of that chapter — the SFT
stage of the reasoning pipelines — and the forgetting measured here is the
same phenomenon the KL term of the RL chapters regularizes.

**Against prompting and retrieval.** A prompt with examples changes no weights
and cannot forget; it also cannot recover a task-mapping error the features do
not contain, and its latency is the prompt's length. The chapter treats
fine-tuning as the middle of the three: it can change the mapping, it costs
weights and forgetting, and it is chosen when prompting's error is a mapping
error.

**Against memory-efficient training.** [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp) derives the sharded training state
that [Section 24.6](#sec_lm_ft_multi_gpu) runs without re-deriving: ZeRO-3 shards the parameters, gradients and
optimizer states across ranks, and the ledger's columns are divided by the
shard count for the sharded case. The offload arithmetic of [Section 24.6](#sec_lm_ft_multi_gpu) is the same
ledger with the state on the CPU.

### Limits of the Evidence <a id="ft-limits" name="ft-limits"></a>

The section's evidence is one model, one task and one suite, and the claims
are stated at that scope.

The **model**: Qwen3-1.7B-Base is the headline model, with Qwen3-0.6B-Base for
the T1 reduction and the 1.7B comparison at T2. The depth arms' numbers (the
top-4 block count, the 6.3 GB, the 2.56 × 10⁻³ threshold) are Qwen3 numbers; a
model with a different share of parameters in its blocks would have different
fractions. The **task**: the 77-intent banking classification set is a
well-formed intent task close to the pretraining distribution; a task further
from it would show a larger feature-adaptation gap and a different depth
curve. The **suite**: the retention delta is measured on the evaluation suite
of [Section 18.5](02_pretrained.md#sec_lm_eval_suites); a different suite would give a different delta, and an item that
leaked into the task data would give a smaller one.

The **statistics**: 3,080 test items and three seeds give intervals on the
paired differences; the claim is the interval excluding zero and the sign
agreeing across seeds. The 64-label arm is one seed's worth of noise per class
— most classes have one example or none — and the "generative leads at 64"
claim is directional only, with "within noise" printed when the interval
contains zero. The learning rate sweep is on validation; the test split is
used once; a reader who re-runs the sweep on test will get sharper differences
that are not the section's.

The **check tolerances** are stated: the ledger within 3 percent, the chunked
loss to $10^{-6}$ relative, the pooling exact, the `Trainer` alignment within $10^{-3}$ relative
at step 0 and bf16 tolerance at step 20. A measured mismatch beyond tolerance
is either a bug or a different configuration; the notebook's drift table names
the three sources.

The **absorption** result is a statement about an Adam-sized update at the
given learning rate: the thresholds 256η and 512η are the sufficient and
necessary bounds for an update of size η; an optimizer with a different update
distribution (a large weight decay, a different β) shifts them. The
**stochastic rounding** result is about the expectation, not the trajectory:
the mean matches the update, the noise is real, and the section does not claim
stochastic rounding is better than the master copy — it is the alternative at
the smaller ledger.

The **forgetting** measurement is a paired delta on the suite; it is not a
decomposition of which capability was lost. A suite score that drops because
the model answers in the fine-tuned format is a format effect, not a knowledge
effect; the notebook's suite template is fixed across the two models, and the
exercise's per-suite breakdown is the first step of the decomposition.

### Open Questions: Full Fine-Tuning <a id="ft-open" name="ft-open"></a>

The section's evidence leaves the questions the literature is still working
on.

The first is the **depth's transfer**. The notebook's depth choice is per task
on validation; whether a depth that works on intent classification also works
on a structured-prediction task, a code-generation task or a long-context task
is not tested. The depth's effect is the feature-adaptation gap, and the gap
is task-dependent by construction; a table of depths-per-task would be the
evidence the section lacks.

The second is the **learning-rate schedule and the optimizer states**. The
layer-wise schedule is compared with the frozen-depth arms at the same memory;
whether a schedule tuned jointly with the depth beats both, and whether the
discount should follow depth or parameter type (attention versus MLP), is
open. The section's schedule applies one discount per block; the
attention-versus-MLP split is a natural extension.

The third is the **forgetting decomposition**. The retention delta is one
number over a suite; which capability is lost — the format, the language, a
specific ability, the refusal behaviour — is not resolved by a single score.
Per-suite and per-capability breakdowns, and probes that locate the lost
feature, are the measurements that would turn the delta into a diagnosis.

The fourth is the **replay fraction's optimality**. The exercise finds the
replay fraction that restores the suite to within its interval; the fraction's
dependence on the depth, on the task data's size and on the base model is not
characterized. A replay schedule that adapts the fraction during training is
the active version.

The fifth is **the bf16 regime for large learning rates**. The absorption
threshold rises with the learning rate, so a run at a larger rate is less
absorbed; whether a pure-bf16 run at a carefully chosen rate matches the
master-copy run on the task without the four bytes, and what the noise does to
the retention, is an empirical question the notebook only touches.

### A Checklist for a Fine-Tuning Run <a id="ft-checklist" name="ft-checklist"></a>

A reader planning a fine-tuning run can use the section's protocol as a
checklist, from the configuration to the report.

1. **Fix the split before the arms.** Split by message, carve validation and
   test before any training, and never choose a configuration on test: the
   learning rate sweep lives on validation.
2. **State the unfreezing arm.** Which blocks move, which are frozen, and
   whether the tied embedding brings the head; the trainable parameter count
   printed, not assumed.
3. **Predict the memory before the run.** The ledger in bytes per parameter
   (16 for fp32 or bf16 with an fp32 master, 20 with the accumulator, 8 for
   pure bf16, 10 with 8-bit AdamW); the logits term at $b s V$; the chunked loss
   when the logits do not fit.
4. **Check the bf16 absorption.** Pure bf16 at a given learning rate cannot
   move weights above 256η to 512η; either pay the fp32 master copy or choose
   the rate by the absorption threshold.
5. **Chunk the loss if the logits bind.** The check is against the full cross
   entropy to $10^{-6}$ relative; the chunk size is the largest that fits.
6. **Pick the head with the mask.** Last non-pad token from the attention
   mask, never position −1; left and right padding tested; the head's learning
   rate ten times the backbone's.
7. **Compare the head and the generative answer at each data size.** Report
   the validity rate and the label mass; the crossing point is the claim, not
   the winner at one size.
8. **Measure forgetting, not only accuracy.** The paired retention delta on
   the suite, the same template on both models; a delta whose interval
   contains zero is no change.
9. **Align the reference implementation.** `Trainer` defaults differ in weight decay
   and accumulation normalization; the drift table lists the three sources.
10. **Report the four fields.** Comparison, metric, interval, seed sign; the
    audit checks (ledger within 3 percent, chunked loss, pooling, freezing
    names) before the claims.

The checklist's order is the order of failure: a wrong split or a mischosen
arm makes every later number meaningless, and the audit checks are cheap
enough to run before the training starts. A reader who keeps the four fields
of the claims — comparison, metric, interval and seed sign — beside the checks
has the section's protocol in a page: the ledger and the absorption argument
predict the memory and the precision; the split and the sweep pick the
configuration; the paired intervals and the three seeds decide what is
reported; and the drift table against the reference implementation says
whether the run is the run the section describes.

### What the Section Establishes <a id="ft-closing" name="ft-closing"></a>

The section's exact content is the memory ledger, the bf16 absorption
condition and the depth comparison. The static memory is $P(b\_w + b\_g + b\_m + s b\_s)$ plus activations
and logits: 16 bytes per parameter for fp32 or bf16-with-master, 20 with the
fp32 gradient accumulator, 8 for pure bf16, 10 with the 8-bit optimizer; 0.6B
is 9.5 GB, 1.7B is 27.5 GB, 8B is 131 GB, and the top-4 arm of 1.7B is 6.3 GB
of frozen bf16 plus trainable state. The logits term at 4,096 tokens and
vocabulary 151,936 is about 6.2 GB and is the term the chunked loss removes.
The absorption condition $|\Delta| \ge \frac{1}{2}\mathrm{ulp}(w)$ gives the thresholds 256η and 512η: at η = 10⁻⁵,
a pure-bf16 run cannot move weights above about 0.005, and the fp32 master
copy or stochastic rounding removes the threshold. The depth arms trade
accuracy against forgetting: task accuracy rises with the trainable fraction
and the retention delta falls with it, and the top-4 arm is the point the
notebook favours — most of the accuracy, a third of the memory, a fraction of
the forgetting.

The section's claims are four: the fully unfrozen arm gains on the task and
loses on the suite relative to the top-4 arm, with paired intervals over the
3,080 test items and three seeds; memory and forgetting both fall
monotonically with frozen depth; the head-only arm underperforms; and at $n = 64$
the generative arm is ahead while at $n \ge 1{,}024$ the two meet. The notebook verifies
the ledger within 3 percent, the chunked loss, the pooling masks, the freezing
names and the `Trainer` alignment before it makes them. The reader who wants the
larger claim — that full fine-tuning is worth its memory — should read the
depth arm's numbers as the quantification: the last four blocks buy most of
the task gain, and the rest of the model is what the ledger and the forgetting
pay for.

The section's practical rule is the one the ledger and the depth curve suggest
together: freeze what does not need to move, keep the frozen weights in the
smallest format they tolerate, pay the four bytes of the master copy for the
parameters that do move, and measure the forgetting before deciding that the
last blocks were not enough. The next section replaces the class label with
the completion tokens and asks the same ledger questions with a mask in the
loss; the answers about memory and absorption carry over unchanged.

A reader replaying the section on a different model should recompute the
ledger's shares before reusing its numbers: the block count, the hidden size
and the vocabulary set the parameter arithmetic, and the 11.7 percent of the
top four blocks is Qwen3-1.7B's share, not a constant. The method — count the
tied tensors once, charge frozen weights two bytes and trainable parameters
sixteen, add the logits term and the activations, check the total within three
percent — is the portable part; the numbers in the table are the instance.

### An Annotated Example: A Top-4 Fine-Tuning Step by the Numbers <a id="ft-example" name="ft-example"></a>

A single step of the top-4 arm makes the ledger and the schedule concrete. The
model is Qwen3-1.7B-Base with its last four blocks and a 77-class head
trainable: 201.3 million block parameters plus 157,773 head parameters. The
data are 1,024 labelled messages of at most 128 tokens, micro-batch 32, three
epochs: 32 micro-batches per epoch and 96 steps in all, per seed. The learning
rates are the backbone's η = 2 × 10⁻⁵ and the head's 2 × 10⁻⁴; the optimizer
is AdamW with the fp32 master copy (16 bytes per trainable parameter).

**The ledger for this step.** The frozen 1.519 billion parameters are bf16:
3.04 GB. The trainable 201.3 million are at 16 bytes: 3.22 GB. The head's
157,773 parameters at 16 bytes are 2.5 MB. The static total is 6.26 GB. The
activations are the forward's saved tensors for 32 messages of 128 tokens
through 28 blocks — the section's measured figure is the difference between
the ledger and `max_memory_allocated` — and the output is 32 × 77 logits, a few kilobytes.
Because the task is classification, the logits term that dominated the
language-modeling ledger is absent: the vocabulary-sized logits belong to the
instruction tuning of [Section 24.2](#sec_lm_sft), and this step's logits are the 77 classes.

**The absorption check.** The trainable weights are spread over magnitudes
between 0.001 and 0.1; their ulp runs from 7.6 × 10⁻⁶ (at 0.001) to 4.9 × 10⁻⁴
(at 0.1). The backbone's update at η = 2 × 10⁻⁵ is above half the ulp at 0.001
(3.8 × 10⁻⁶) and below half the ulp at 0.01 (3.0 × 10⁻⁵): the sufficient bound
$256\eta = 5.1 \times 10^{-3}$ says weights below that move, and weights at 0.01 are in the band where
the update is partly absorbed. The fp32 master copy is what makes the update
stick; a pure-bf16 arm at the same rate would leave the weights above 5.1 ×
10⁻³ unmoved, and its loss curve is the section's demonstration.

**The layer count.** The forward pass runs all 28 blocks for every arm; the
backward runs only the four trainable blocks' parameter gradients, though the
gradient still flows to the frozen blocks' inputs as far as the head's loss
requires it. The step time of the top-4 arm is therefore the forward's 28
blocks plus a backward over the last four — the reason the notebook's step
time table shows the top-4 arm faster than the full arm by the backward's
share, not by the parameter fraction.

**The head's calibration.** After the 96 steps the head's logits on the
validation split feed `d2l.ece`: a validation temperature is fitted and the ECE is
reported before and after, with the accuracy unchanged by the temperature
(temperature scaling is monotone in the logits and cannot change an argmax).
The calibration table is reported per arm: the head-only arm has the fewest
parameters and the flattest confidence, the fully unfrozen arm the most
confident; the temperature corrects the scale in both.

**The generative arm at 64 labels.** The other arm of the same step count
scores the label words with `d2l.score_choices`: the prompt is the message plus the candidate
list, the next-token distribution is restricted to the 77 label words, and the
argmax is the prediction. With 64 labels the head has 64 examples for 77
classes — a majority of classes has one example or none — and the generative
arm's prior is the pretrained model's; its label mass and validity are the
diagnostics. The same 96-step budget for the head arm and a zero-training
generative arm are not a step-matched comparison; the notebook compares them
at the same labelled data size, not the same step count, and the crossing
point is the claim.

### Notation for This Section <a id="ft-notation" name="ft-notation"></a>

The section's symbols are few. $P$ is the number of parameters with tied
tensors counted once; $b\_w$, $b\_g$, $b\_m$ are the bytes per parameter of the weight,
the gradient and the master copy; $s b\_s$ is the optimizer's state (two moments of
$b\_s$ bytes); the columns' sum is the bytes per trainable parameter. $V$ is the
vocabulary size (151,936), $b s$ the micro-batch times the sequence length — the
number of positions whose logits are computed — and $L$ the number of blocks
(28 for Qwen3-1.7B). $k$ is the number of trainable blocks in an arm, $\eta$ the
backbone learning rate, $\eta\_i$ the rate of block i, and $\gamma$ the layer-wise
discount. $\mathrm{ulp}(w)$ is the bf16 spacing at magnitude $|w|$; $\Delta$ the update; $\mu$
does not appear in this section (it is the length price of [Section 26.6](10_reasoning.md#sec_lm_sequential_tts)). $n$ is the
number of labelled examples in the data-size arms, and 64, 256, 1,024 and
9,000 are its four values.

A symbol that appears in a table's caption but not in the text is defined in
the notebook's data dictionary. The chapter keeps one symbol per object: the
section's $V$ is the vocabulary size, and the test volume is never called V;
the bias $b$ of a linear layer is not written, since the ledger's $b\_w$ and $b\_g$
own the letter.

Reading the tables with these symbols: the ledger's rows are the four columns
summed, the depth arms are fractions of $P$, the absorption rows are
thresholds in units of $\eta$, and the data-size arms are $n$. A table that
reports a memory without saying which row of the ledger it is, or an accuracy
without the arm, is ambiguous in the way the notation note exists to prevent.

The committed tables carry the row and the arm in their headers for that
reason, and the checker refuses a table missing its column labels.

### What the Notebook Measures <a id="ft-notebook" name="ft-notebook"></a>

The notebook asks how task accuracy, retention and peak memory move with
unfreezing depth, and whether a head or a generative answer wins at each data
size. Its model is Qwen3-1.7B-Base on the 77-intent banking classification set:
10,003 training messages with 1,003 carved out for validation and 3,080 for
test (CC-BY-4.0, citation printed). Training uses sequence length 128,
micro-batch 32, three epochs, cosine decay with 3% warm-up, fp32 master
weights, and a learning rate chosen by a sweep over
$\\{5, 10, 20, 50\\}\times 10^{-6}$ on validation; the arms are the unfreezing
depths {all, top 14, top 4, head only} crossed with {head, generative} at
$n \in \\{64, 256, 1{,}024, 9{,}000\\}$ labels, the head's learning rate ten
times the backbone's, with three seeds. The reduced T1 configuration uses
Qwen3-0.6B-Base, two seeds, one epoch at $n = 1{,}024$ and the arms {all,
top 4}.

The checks begin with the ledger: the parameter count of `d2l.ft_memory`
equals `sum(numel)` with tied weights counted once, the chunked loss agrees
with the full cross-entropy to $10^{-6}$ relative, and last-token pooling
equals manual indexing on both left- and right-padded batches. `d2l.freeze_until`
is checked to leave exactly the expected parameter names trainable and the
optimizer to hold no state for frozen parameters. The reference implementation
is Transformers' `Trainer` with `bf16=True`, `optim='adamw_torch_fused'` and
gradient checkpointing for 20 steps; it must reproduce the from-scratch loop's
step-0 loss within $10^{-3}$ relative and its step-20 weights within bf16
tolerance once accumulation normalization, the master copy and the default
weight decay are aligned, and the three sources of drift are listed in a table.
The defaults are a trap: `Trainer` applies weight decay 0.01 to norms and
biases, which the from-scratch recipe does not.

The claims that survive the noise are four: the fully unfrozen arm gains on the
task and loses on the suite relative to the top-4 arm, with paired intervals
over the 3,080 test items and three seeds; memory and forgetting both fall
monotonically with frozen depth; the head-only arm underperforms; and at
$n = 64$ the generative arm is ahead while at $n \ge 1{,}024$ the two meet.
The last comparison is directional only — the notebook prints "within noise"
when the paired interval contains zero — and the learning rate is never
chosen on the test split.

<!-- Figure slot: fig_lm_ft_depth: task accuracy, retention drop and peak memory against the trainable fraction. -->
<!-- Figure slot: fig_lm_ft_ledger: stacked-bar ledger per precision scheme with the measured overlay. -->
<!-- Figure slot: fig_lm_bf16_absorb: changed fraction of weights against learning rate, with a stochastic-rounding curve. -->

### Summary <a id="summary" name="summary"></a>

- `d2l.freeze_until` leaves only the chosen top blocks and the task head
  trainable; `d2l.layerwise_lr_groups` gives block $i$ of $L$ the rate
  $\eta \gamma^{L-1-i}$; norms and biases take no decay, and a tied embedding
  brings its head with it when frozen.
- A task head on the last non-pad token uses the attention mask for the index;
  a generative answer scores the label words with `d2l.score_choices` and
  reports its output-validity rate; the head wins with more labels, the
  generative arm can lead with very few.
- Static memory is
  $M = P(b\_w + b\_g + b\_m + s b\_s)$ plus activations and logits: 16 bytes per
  parameter for fp32 or bf16 with an fp32 master, 20 with an fp32 gradient
  accumulator, 8 for pure bf16, about 10 with an 8-bit optimizer. 1.7B needs
  27.5 GB, 0.6B 9.5 GB, and 8B 131 GB at 16 bytes.
- The logits term is chunked by `d2l.chunked_lm_loss`; at 4,096 tokens and
  vocabulary 151,936 the unchunked logits and their gradient need about 6.2 GB.
- A bf16 weight changes only if $|\Delta| \ge \frac12\mathrm{ulp}(w)$ with
  $\mathrm{ulp}(w) = 2^{\lfloor \log\_2 |w| \rfloor - 7}$. With an Adam-sized
  update $|\Delta| \approx \eta = 10^{-5}$, weights below about $2.6 \times 10^{-3}$
  are guaranteed to be changeable, while weights above about $5.1 \times 10^{-3}$
  cannot change; between those bounds absorption depends on the weight's bf16
  spacing and the update direction. An fp32 master copy or stochastic rounding
  avoids this fixed representable-update threshold.
- Forgetting is the paired retention delta on the evaluation suite; it grows
  with the trainable fraction, and replay is the remedy measured in [Section 24.7](#sec_lm_merging).
- The notebook verifies the ledger within 3%, the chunked loss, pooling masks,
  freezing names and the `Trainer` alignment, and tests accuracy, memory and
  retention over unfreezing depth and data size.

- Fine-tuning changes format, task mapping and sometimes knowledge; the frozen
  feature baseline is the linear probe, and the gap to fully unfrozen is the
  feature-adaptation gap the depth arms trace: top four blocks are 201M
  parameters (11.7 percent), top 14 are 41 percent, the head only 157,773
  parameters.
- The static memory ledger is $P(b\_w + b\_g + b\_m + s b\_s)$ plus activations and logits: 16 bytes per
  parameter for fp32 or bf16 with an fp32 master, 20 with the accumulator, 8
  for pure bf16, 10 with the 8-bit optimizer; 0.6B 9.5 GB, 1.7B 27.5 GB, 8B
  131 GB, and 1.7B's top-4 arm 6.3 GB (frozen bf16 plus trainable state).
- The logits term is $b s V$ entries — about 6.2 GB at 4,096 tokens and vocabulary
  151,936 — and `d2l.chunked_lm_loss` is the condition for the full arm to fit, checked against
  the full cross entropy to $10^{-6}$ relative.
- A bf16 weight with spacing $2^{\lfloor \log\_2 |w| \rfloor - 7}$ changes only if $|\Delta| \ge \frac{1}{2}\mathrm{ulp}(w)$; at an Adam-sized update
  of η the bounds are 256η and 512η (2.56 × 10⁻³ and 5.12 × 10⁻³ at η = 10⁻⁵),
  so an fp32 master copy or stochastic rounding (unbiased, noisier) is needed
  for the large weights to move.
- The layer-wise schedule $\eta\_i = \eta \gamma^{L-1-i}$ discounts the early blocks: the first block's
  factor is $2^{-27} \approx 7.5 \times 10^{-9}$ at γ = 0.5, 0.0024 at γ = 0.8 and 0.058 at γ = 0.9; norms and
  biases keep γ = 1.
- The task head reads the last non-pad token's hidden state from the attention
  mask with cross entropy; the generative arm scores the label words with `d2l.score_choices`
  and reports its validity rate and label mass; the generative arm leads at 64
  labels and the two meet at $n \ge 1{,}024$.
- Forgetting is the paired retention delta on the evaluation suite, falling
  with frozen depth; replay of base text and weight-space or KL regularizers
  trade task accuracy for retention, and [Section 24.7](#sec_lm_merging) measures merging against replay.
- The protocol fixes the split by message, selects on validation, pairs the
  intervals over the 3,080 test items with three seeds, aligns the
  from-scratch loop with Transformers' `Trainer` (weight decay, accumulation
  normalization and the master copy being the drift sources), and checks the
  ledger within 3 percent before the four claims.

### Exercises <a id="exercises" name="exercises"></a>

1. **(derive) The ledger at 8B under ZeRO-3.** Derive the memory per GPU for
   full fine-tuning of Qwen3-8B at 16 bytes per parameter under ZeRO-3 on eight
   GPUs, and state which term would make it fail on a 40 GB card.
1. **(derive) Absorption and stochastic rounding.** Derive the absorption
   threshold for a given learning rate, and show that stochastic rounding's
   expectation equals the update $\Delta$ on a uniform grid.
1. **(measure) Learning rate and epochs on validation.** Measure task accuracy
   on the validation split against the number of epochs for each learning rate
   of the sweep, and state which pair reaches the same accuracy first.
1. **(measure) Chunked against unchunked loss.** Measure the peak memory of the
   unchunked and the chunked loss at vocabulary 151,936 and 4,096 tokens
   (about 6.2 GB of logits) and compare both with the ledger.
1. **(check) What freezing leaves trainable.** Use `d2l.freeze_until` on both
   Qwen3-0.6B-Base and a tied small model and print the trainable names; show
   that freezing the embedding also freezes a tied head.
1. **(check) Last-token pooling.** Compare `d2l.LastTokenClassifier` with
   manual indexing on left- and right-padded batches, and show the error of
   indexing position $-1$ under left padding.
1. **(open) The replay fraction.** Find the fraction of replay text that
   restores the evaluation suite to within its interval of the base model at
   the top-4 depth, and the task accuracy that fraction costs; this is the
   bridge to [Section 24.7](#sec_lm_merging).
1. **(derive) The bf16 absorption bounds.** From $\mathrm{ulp}(w) = 2^{\lfloor \log\_2 |w| \rfloor - 7}$ and the condition $|\Delta| \ge \frac{1}{2}\mathrm{ulp}(w)$
   with $|\Delta| \approx \eta$, derive the sufficient bound $|w| < 256\eta$ and the necessary bound $|w| < 512\eta$;
   evaluate both at η = 10⁻⁵ and 5 × 10⁻⁵ and compute the ulp at 1, 0.1 and
   0.001.
1. **(derive) The layer-wise discount.** For L = 28 and $\eta\_i = \eta \gamma^{L-1-i}$, compute the first
   block's factor at γ = 0.5, 0.8 and 0.9, and the rate at η = 10⁻³; explain
   why the discount is a soft version of freezing the early blocks.
1. **(derive) The static ledger per arm.** Using 50.3 million parameters per
   block, compute the trainable fraction and the static memory of the top-4,
   top-14 and head-only arms of Qwen3-1.7B at 16 bytes for the trainable
   parameters plus 2 bytes for the frozen weights; compare 6.3, 13.3 and 3.44
   GB.
1. **(derive) The logits term.** Compute the entries $b s V$ for 4,096 tokens and
   vocabulary 151,936 (622,329,856) and the bytes at 2 and 4 bytes per entry;
   state what the chunked loss holds live and what the chunk size trades.
1. **(measure) The replay fraction.** For each replay fraction of the training
   tokens, measure the retention delta and the task accuracy at the top-4
   depth; find the fraction that restores the suite to within its interval of
   the base model and state the task accuracy it costs.
1. **(measure) Calibration of the two arms.** Fit temperature scaling on the
   validation split and report `d2l.ece` before and after for the head and the
   generative arms at $n = 1{,}024$; say which arm is better calibrated and whether the
   ordering changes with temperature.
1. **(check) Chunked against full loss.** Compare `d2l.chunked_lm_loss` with `F.cross_entropy(reduction='sum')` at three chunk
   sizes; report the relative difference (target below $10^{-6}$) and the peak
   memory of each.
1. **(open) Schedule against frozen depth.** Compare the layer-wise schedule
   at γ = 0.5 with the frozen top-4 arm at the same memory: is the schedule's
   accuracy within the paired interval of the frozen arm's, and what does its
   retention delta do?

## Supervised Instruction Tuning <a id="sec_lm_sft" name="sec_lm_sft"></a>

Base Qwen3-0.6B continues a question with more questions: asked to classify a
message or answer a question, it writes the next thing that looks like text in
the corpus. Instruction tuning changes that by training the model on
conversations where the assistant's part is written for it. A conversation is
one string with role markers, and the opening cell renders a two-turn exchange,
prints every token with its label and its loss mask, and shows that the
training prefix of turn two is exactly the inference prompt of turn two. The
question this section answers is how a conversation becomes a training example
whose training prefix equals its inference prompt token for token; the question
of where good conversations come from is left to
[Section 24.3](#sec_lm_instruction_data).

### The Template as Part of the Model <a id="sft-template" name="sft-template"></a>

The part's serializer is `d2l.CHATML_V1` and the function `d2l.render_chat`,
which is the only place a conversation becomes token ids; the library's
`apply_chat_template` is used only as a cross-check and never inside the
training path. Each message is rendered as
`<|im_start|>{role}\n{content}<|im_end|>\n`, the generation prompt is exactly
`<|im_start|>assistant\n`, there is no `<think>` block and no default system
prompt. The three special tokens already exist in the 151,936-row vocabulary,
so no embedding resize is needed: `<|im_end|>` (id 151645) is end-of-turn and
the stop token, `<|endoftext|>` (id 151643) is padding and the packing
separator, and `<|im_start|>` is id 151644. `generation_config.json` carries
`eos_token_id=[151645, 151643]` and `pad_token_id=151643`, so the stop ids
belong to the checkpoint and not to a constant in the training script.

The template was chosen for four reasons. Qwen's own template renders think
blocks only after the last user turn, so its training render is not an
extension of its inference prefix; the three special tokens exist in the
vocabulary; the Jinja compares strings, so the same template works for the
reference model, whose role tokens are ids 2 and 3; and the stop ids live in
`generation_config.json`. A run pins the revision and prints the template hash.
TRL patches templates for known families and needs `{% generation %}` markers
for `assistant_only_loss=True`, so the training template can differ from the
checkpoint's: the notebook diffs token ids on the fixtures rather than trusting
the library.

Instruction tuning is behaviour cloning on these strings, restated in one
sentence from
[Supervised Fine-Tuning as Behavior Cloning](20_chapter_reinforcement-learning-02-exploration.md#subsec_il_sft):
the context is the state, the next token is the action, the curated responses
are the expert's demonstrations, and the cross-entropy is the behaviour-cloning
loss. Compounding error over turns means a mistake early in a response is
followed by tokens the expert would not have written; the loss on the
assistant's own tokens is the objective this section makes exact.

### Completion-Only Masks <a id="sft-mask" name="sft-mask"></a>

The loss supervises the assistant's content and the closing `<|im_end|>` and
nothing else: not the role header, not the newline after `<|im_end|>`, and no
user or system token. The mask is built from the template offsets, not from a
string search:

```python
mask = torch.zeros_like(ids, dtype=torch.bool)
for start, end in assistant_spans:        # assistant content plus <|im_end|>
    mask[start:end] = True
labels = torch.where(mask, ids, -100)
```

What goes wrong when the mask is wrong is visible at inference. If the newline
after `<|im_end|>` is supervised, it changes the teacher-forced objective after
the end marker, but generation configured to stop at `<|im_end|>` halts before
that newline can be emitted. If `<|im_end|>` is not supervised, the model gets
no direct training target for ending a turn. Supervising the role header teaches
the model to write `<|im_start|>user`, which is not its turn. A
full-sequence loss that includes the user's tokens is a different objective,
not a worse one: it trains the model to predict questions and system prompts
too, and variant B of the notebook measures what that costs on assistant
tokens.

Two silent breakages complete the list. Tokenizing the prompt and the
completion separately lets the byte-pair tokenizer merge across their
boundary — a newline at the end of the prompt and the first word of the answer
become one token — so the prefix is no longer the prompt's ids. Padding with
`<|endoftext|>` while treating every `<|endoftext|>` as end-of-sequence makes
the model learn to stop at padding, or the loss average include pad positions.
And packing without a mask, or leaving the first label of each segment
unmasked, lets one conversation's tokens become the next one's target; the
first label of each packed segment must be `-100`.

The **prefix invariant** is the test that ties all of this together: for every
assistant turn, the rendering of the conversation with
`add_generation_prompt=True` is an exact prefix of the rendering that includes
the next turn. If it is not, training and inference disagree about the tokens
the model sees. The notebook checks it on 200 validation conversations, and
the fixture tests pin it for edge cases.

### Loss Normalization over the Effective Batch <a id="sft-loss" name="sft-loss"></a>

With $K$ micro-batches carrying $n\_k$ supervised tokens each and
$N = \sum\_k n\_k$, the intended loss is the sum of all token losses divided by
the total supervised-token count,

$$L = \frac{1}{N} \sum\_{k=1}^{K} \sum\_{i=1}^{n\_k} \ell\_{ki},$$

whereas the usual mean of per-micro-batch means is

$$L' = \frac{1}{K} \sum\_{k=1}^{K} \frac{1}{n\_k} \sum\_{i=1}^{n\_k} \ell\_{ki}.$$

The two agree only when all $n\_k$ are equal, and the gradient of $L'$
over-weights tokens of short micro-batches by $N / (K n\_k)$. With two
micro-batches of 10 and 90 tokens, $L'$ weights the short one's tokens 5 times
and the long one's 0.56 times. `d2l.sft_loss(model, batch, num_items)` takes
`num_items` equal to the supervised-token count of the whole effective batch,
computed before the first backward pass and all-reduced under DDP. Because
standard DDP averages gradients across ranks, each rank scales its local summed
token loss by `world_size / num_items`, producing the gradient of the global
token-average objective. The per-sequence alternative — averaging each
sequence's mean loss — is a different objective with its own weighting of long
and short answers; the notebook checks `sft_loss(num_items=N)` against the
gradient of $L$ to $10^{-6}$ in fp32 and prints the naive version's ratio.

### Packing and the Block-Diagonal Mask <a id="sft-packing" name="sft-packing"></a>

Conversations are short and a training row is long, so several conversations
are packed into one row. `d2l.pack_examples` places conversations, longest
first when using best-fit-decreasing, into a row of fixed length;
`d2l.block_causal_mask` builds the attention mask that allows attention within
a conversation only and blocks it across conversation boundaries. The
conventions are those of [Section 21.1](05_pretraining.md#sec_lm_data_path): document ids and position ids, with the mask
computed from the document id rather than by resetting the cache by hand. With
rotary positions, resetting positions per document is not needed for exactness:
the attention scores depend on position differences within a document, so a
continuous position sequence gives the same logits under a block-diagonal mask.
Varlen kernels and padding-free paths require the position reset because their
batching semantics use it, not because exactness needs it.

Packing buys tokens per second. Without packing a row holds one conversation
and the rest is padding; bucketing by length reduces the padding; best-fit
decreasing reduces it further, and the notebook plots the fill ratio for the
three strategies at three row lengths. An explicit-mask SDPA path still
computes attention over the full row width, so masking prevents cross-document
attention but does not skip the work over other documents; a block-sparse or
FlexAttention kernel that skips masked blocks saves that work, and only that
kernel does. The notebook checks packed against unpacked logits within
$10^{-4}$; without the mask the leak shows above $10^{-2}$.

### Chat Templates and Tokenization in Detail <a id="sft-chat-template-detail" name="sft-chat-template-detail"></a>

The chat template is the serialization contract between the conversation and
the token ids, and the section's template, `d2l.CHATML_V1`, is deliberately small. Each
message renders as `<|im_start|>{role}\n{content}<|im_end|>\n`: the role header opens with `<|im_start|>`, the role name and a
newline, the content follows verbatim, `<|im_end|>` closes the message, and a newline
separates this message from the next. The generation prompt is exactly `<|im_start|>assistant\n` —
no trailing newline, no think block, no default system prompt. The renderer
`d2l.render_chat` is the only place a conversation becomes token ids; the library's `apply_chat_template` is a
cross-check, never the training path.

The template works because its markers are **special tokens that already
exist** in the 151,936-row vocabulary: `<|im_start|>` is id 151644, `<|im_end|>` is id 151645 and
`<|endoftext|>` is id 151643. No embedding resize is needed, no new rows are added, and
the tokenizer recognizes the markers as single ids rather than as the
characters `<`, `|`, `i`, `m` and so on. The checkpoint's `generation_config.json` carries `eos_token_id=[151645, 151643]` and
`pad_token_id=151643`, so the stop ids belong to the checkpoint rather than to a constant in the
training script. A template that used a marker the tokenizer did not know
would be tokenized as several ordinary tokens, and the prefix invariant would
fail at every boundary.

The **reasons for choosing this template** over Qwen's shipped one are the
section's four. Qwen's own template renders think blocks only after the last
user turn, so its training render is not an extension of its inference prefix
— the tokens before the assistant's answer differ between training and
inference. The three special tokens exist in the vocabulary. The Jinja
compares strings, so the same template works for the reference model, whose
role tokens are ids 2 and 3. And the stop ids live in `generation_config.json`. A run pins the
revision and prints the template hash so that the exact serialization is part
of the record.

The **tokenizer's behaviour around special tokens** is the source of the
subtle fixtures. A literal string like `<|im_end|>` appearing inside a message's
content is text to the renderer; the tokenizer may encode it as ordinary
tokens (or as the special token, depending on the tokenizer's `split_special_tokens` setting),
and the fixture pins what the notebook's path actually does. When a
conversation must contain the marker as content, the renderer escapes it or
the fixture records the tokens; the alternative — a model that cannot be told
the marker as text — is a limitation of the serialization, not of the
checkpoint. The fixture "`<|im_end|>` as text" is the test that the path is not
accidentally treating the content as a marker.

The **special-token handling settings** are part of the recipe: the tokenizer
is called with special-token splitting disabled and with the template's
markers added as special tokens; the BOS-like fixture checks that the renderer
does not prepend a bos token the inference path would not; and the unicode
fixture checks that multi-byte characters are split the same way in the
training and inference paths. The tokenizer's `apply_chat_template` with `tokenize=True` is the library's
rendering; the notebook's check is that it equals `d2l.render_chat` on all 14 fixtures, and
any difference is a template difference to be resolved before training. TRL
patches templates for known families and needs `{% generation %}` markers for `assistant_only_loss=True`, so the
training template can differ from the checkpoint's; the notebook diffs token
ids on the fixtures rather than trusting the library.

The **truncation** rule completes the template's contract. Training rows have
a fixed length, and a conversation longer than the row must be truncated. The
notebook truncates at turn boundaries — dropping the last complete turn(s)
rather than cutting inside a turn — because a cut inside an assistant turn
would leave a partial answer whose final token is not `<|im_end|>` and whose mask would
supervise a prefix of an answer. The truncation fixture pins the behaviour on
one over-long conversation. The **length distribution** of the rendered
conversations is reported beside the fill ratios of Section 24.2's packing
subsection, because the truncation rule's cost is the fraction of turns
dropped, which the length table makes visible.

### Rendering, Fixtures and the Prefix Invariant in Detail <a id="sft-render-detail" name="sft-render-detail"></a>

`d2l.render_chat` renders a list of messages — each a role and a content — into the string
above, and returns the character spans of the supervised tokens. Its options
are the generation prompt and the offsets. With `add_generation_prompt=False` it renders the
conversation through the last message's closing `<|im_end|>` and newline; with `add_generation_prompt=True` it
renders the same prefix and appends `<|im_start|>assistant\n`. The renderer does no truncation, no
tokenization and no special-token parsing of the content — those are the
tokenizer's and the training script's jobs — and it returns the string so that
the tokenizer is called exactly once on the whole conversation.

The **prefix invariant** is the property that ties training and inference
together: for every assistant turn, the rendering of the conversation up to
that turn with `add_generation_prompt=True` is an exact token prefix of the rendering that includes the
next turn. In symbols, if `P_t` is the token ids of the prompt at turn t and `F_t`
the ids of the full render through turn t, then `P_t` is the first `len(P_t)` ids of
`F_t`. The inference path feeds `P_t` and the model generates the continuation;
the training path feeds `F_t` and the loss is on the continuation tokens. If the
invariant fails — the prompt render and the training render disagree about a
whitespace or a marker — the model is trained to continue from a prefix it
never sees at inference. The notebook checks the invariant on 200 validation
conversations, and the 14 fixtures pin it for the edge cases.

The **fixtures** are the test's fixed points. They are: a single turn; a
multi-turn conversation; a conversation with a system prompt; an empty
assistant answer; the literal `<|im_end|>` appearing as text in a message; a
conversation long enough to require truncation; two consecutive user turns; a
message containing unicode; a message whose content starts and ends with a
newline; a message whose content is a BOS-like string; the generation-prompt
case; and three from the notebook — a zero-length user message, a multi-turn
conversation whose last turn is a user turn, and a role name with mixed case.
Each fixture is a triple: the messages, the expected rendered string and the
expected token ids; `d2l.render_chat` must match the string and, tokenized, match `fixtures.json`; and
the token ids must equal `tokenizer.apply_chat_template(..., chat_template=CHATML_V1, tokenize=True)`. A fixture that fails is a template change to be
made deliberately, not a test to be relaxed.

The **token boundary** is the second place the invariant can fail. Tokenizing
the prompt and the completion separately lets the byte-pair tokenizer merge
across their boundary — a newline at the end of the prompt and the first word
of the answer become one token — so the prefix is no longer the prompt's ids.
The renderer therefore renders the whole conversation and the tokenizer is
called once; where a prompt and a completion must be scored separately (the
generative arm of [Section 24.1](#sec_lm_full_finetuning)), the split is by token index from the renderer's spans,
never by tokenizing two strings. The offset mapping from characters to tokens
is the mechanism: the renderer's spans are characters, the fast tokenizer's
`offset_mapping` gives each token's character range, and the mask's token spans are the
tokens whose ranges fall inside the assistant spans.

The **offsets' alignment** is the last check. A character span that ends in
the middle of a token's range — for example if a multi-byte character's byte
boundary is not a token boundary — is rounded to the token that contains it;
the fixture for unicode and the fixture for a content ending in a newline pin
the rounding's direction. The mask's counts by role are asserted against the
fixture's expected counts: the number of supervised tokens equals the
assistant-content tokens plus one `<|im_end|>` per assistant turn, the number of user
tokens equals the user content plus headers, and the sum is the conversation's
tokens. These counts are the check that the mask is built from the template's
offsets and not from a string search for "assistant".

### Building the Mask from Offsets in Detail <a id="sft-mask-detail" name="sft-mask-detail"></a>

The completion-only mask is a boolean tensor over the conversation's tokens,
true where the loss is computed. It is built from the template offsets, not
from a string search:

```python
mask = torch.zeros_like(ids, dtype=torch.bool)
for start, end in assistant_spans:  # assistant content plus <|im_end|>
    mask[start:end] = True
labels = torch.where(mask, ids, -100)
```

The spans cover the assistant's content tokens and the single `<|im_end|>` token that
closes the turn, and nothing else: not the `<|im_start|>assistant` header, not the newline after
the header (the header's newline is not part of the content), not the newline
after `<|im_end|>`, and no user or system token. The **reasoning for the two
boundaries** is the inference behaviour: supervising the newline after
`<|im_end|>` adds a teacher-forced target after the end marker, but generation
stops at the configured `<|im_end|>` and does not emit that newline. If
`<|im_end|>` is not supervised, the model gets no direct target for ending a
turn; and supervising the role header teaches the model to
write `<|im_start|>user`, which is not its turn.

The **wrong masks and their symptoms** are the section's diagnostic list. A
mask that includes the user's tokens is a full-sequence loss: a different
objective, not a worse one — it trains the model to predict questions and
system prompts too — and variant B of the notebook measures what that costs on
assistant tokens. A mask that is off by one token (the shift between the
logits at position t and the label at t + 1) supervises the last prompt token
or misses the first answer token; the one-example check against a hand
computation catches it. A mask that spans only the content and not the closing
`<|im_end|>` is variant D: the model does not learn to stop. And a mask that is
computed on a different tokenization than the ids it is applied to — the
separate-tokenization bug of the previous subsection — is misaligned at the
boundary.

The **padding and packing** rules are where the mask meets the batching. Pad
tokens are `<|endoftext|>` (151643) and their labels are `-100`; the attention mask excludes
them from attention. A packed row holds several conversations; the
block-diagonal causal mask prevents attention across the boundaries, and the
first label of each packed segment must be `-100` because the shifted target of
the last token of the previous segment would otherwise be the first token of
the next segment. The shift, the segment boundary and the pad are the three
places the `-100` convention is applied, and the notebook's mask-count check
counts them separately.

The **labels' shift** is a convention worth stating: with logits at position t
predicting the token at t + 1, the labels are the input ids shifted by one and
the last position has no label. The mask is constructed on the token sequence
and then shifted with it, so a mask span [start, end) produces supervised
labels at positions start − 1 through end − 2. The implementation applies the
shift after building the mask and the fixture's expected count is the shifted
count; the notebook's hand-computed one-example loss, compared with the
code's, confirms the shift's direction.

The **emptiness** case — the empty assistant answer fixture — is a
conversation whose assistant turn has no content tokens; the span covers just
the `<|im_end|>` token, and the supervised count is one. The mask code must not assume
a non-empty span; the fixture pins it. The **multi-turn** case has one span
per assistant turn; the spans are in the order the turns appear and the mask
is the union of the spans. The **system prompt** case has no span for the
system message: its tokens are context, not loss. The fixture list and the
mask counts together are the contract that the mask is what the section says
it is.

### Loss Normalization Math in Detail <a id="sft-loss-math" name="sft-loss-math"></a>

The loss-normalization subsection is a one-line derivation with a large
consequence. With $K$ micro-batches carrying $n\_k$ supervised tokens each and
$N = \sum\_k n\_k$ the total, the intended objective is the sum of all token losses divided
by the total supervised-token count:

$$L = \frac{1}{N}\sum\_{k=1}^{K}\sum\_{i=1}^{n\_k} \ell\_{k i}.$$

The usual implementation — the mean of the per-micro-batch means — is

$$L' = \frac{1}{K}\sum\_{k=1}^{K}\frac{1}{n\_k}\sum\_{i=1}^{n\_k}\ell\_{k i}.$$

The two agree only when all $n\_k$ are equal. Differentiating, a token in
micro-batch k receives the weight $1/N$ under L and $1/(K n\_k)$ under L', so the ratio
is $N/(K n\_k)$: under L' the tokens of a short micro-batch are over-weighted and those
of a long one are under-weighted. With two micro-batches of 10 and 90
supervised tokens, N = 100, the short batch's tokens are weighted 100/(2 × 10)
= 5 times their intended weight and the long batch's 100/(2 × 90) = 0.56
times. The factor is not a small correction: with variable answer lengths the
micro-batches vary by an order of magnitude and the naive average distorts the
gradient by the same factor.

The **fix** is to sum the token losses over the micro-batches and divide once
by N. `d2l.sft_loss(model, batch, num_items)` takes `num_items` equal to the supervised-token count of the whole effective
batch and computes the summed token loss for the micro-batch. Under standard
DDP gradient averaging, each rank scales that local sum by
`world_size / num_items`; without DDP it divides by `num_items` directly.
With accumulation, the caller either divides each micro-batch's sum by N and
adds the gradients, or sums the losses and divides the accumulated gradient
once; the two are algebraically the same and the notebook's check uses the
first. `num_items` is computed before the first backward pass and all-reduced under
DDP, because the supervised-token counts differ across ranks — a rank with a
longer answer carries more tokens. Multiplying each rank's local summed loss
by `world_size / num_items` compensates for DDP's gradient averaging; dividing
by the global count without that factor would shrink the global gradient by
the world size.

The **per-sequence alternative** is a different objective: average each
sequence's mean loss over its tokens, then average the sequences. Its gradient
weights a token in a sequence of length S by 1/(K S), so short sequences'
tokens are weighted more than long ones' — the opposite bias of the naive
micro-batch mean. Neither is "the right" weighting in the abstract: the
token-level L treats every supervised token equally, the sequence-level L
treats every answer equally, and the choice depends on whether a long answer
should count more. The notebook uses L (token-level) and reports the ratio of
the naive version's token weights; the exercise derives the per-sequence
weight and compares it with L at the same effective batch.

The **numerical check** is the gradient test: `d2l.sft_loss(num_items=N)` is compared with the
gradient of the summed-loss-over-N objective computed in fp32 to $10^{-6}$ relative,
and the naive mean-of-means gradient is printed with its per-token ratio. A
check that fails is usually a missing division or a double division at the
accumulation boundary; the test's small size (two micro-batches, a handful of
tokens) makes the weights hand-checkable.

The **effective batch** in the notebook is the micro-batch of 8,000 packed
tokens; the supervised-token count N is the number of tokens whose mask is
true in the effective batch, which is less than 8,000 because the prompt and
system tokens are masked. With packing, the count spans several conversations
in one row, and the mask's true entries across the row are summed for `num_items`. The
count is reported per step beside the loss, because a loss series without its
token count cannot be compared across arms whose masks differ — variant B's
mask is larger than variant A's and its per-token loss is not the same
quantity.

### Packing, Masks and Kernels in Detail <a id="sft-packing-detail" name="sft-packing-detail"></a>

Conversations are short and a training row is long — the mixture's median
conversation is a few hundred tokens and the row is thousands — so several
conversations are packed into one row. `d2l.pack_examples` places conversations, longest first
under best-fit-decreasing, into a row of fixed length; `d2l.block_causal_mask` builds the
attention mask that allows attention within a conversation only and blocks it
across conversation boundaries. The conventions are those of [Section 21.1](05_pretraining.md#sec_lm_data_path): document ids
and position ids, with the mask computed from the document id rather than by
resetting the cache by hand.

The **mask's definition** is a block-diagonal causal mask: for tokens i and j,
attention is allowed if they belong to the same document and j ≤ i, and
blocked otherwise. Padding tokens are excluded from attention and their labels
are `-100`. The mask is built once per packed row from the row's document-id
array, which the packer returns; the notebook's check is that the packed row's
logits equal the unpacked logits of each conversation within $10^{-4}$, and that
without the block-diagonal mask the leak between documents rises above $10^{-2}$ on
the fixture. The leak is the quantity the mask exists to prevent: without it,
a conversation's hidden state attends to the previous conversation's text, and
the model learns a conditional dependence that does not exist at inference.

The **rotary positions** mean the mask needs no position reset for exactness.
The attention score depends on the position difference within a document, and
rotary embeddings apply the rotation as a function of the absolute position; a
continuous position sequence across the packed row gives the same score
differences within each document as a reset-per-document sequence would. The
mask prevents cross-document attention; the position reset is not needed. The
varlen kernels and padding-free paths require the position reset because their
batching semantics use it — their attention kernels are organized by sequence
— not because exactness needs it. The notebook's convention is the continuous
positions with the block-diagonal mask; a varlen path would pass the reset
positions, which is why the two are not mixed.

The **packing strategies** are the fill-ratio experiment. **No packing** puts
one conversation per row and pads the rest: the fill ratio is the
conversation's length over the row's length, and for the mixture's short
conversations it is low. **Length bucketing** sorts conversations by length
and batches similar lengths together: the padding inside a batch shrinks.
**Best-fit decreasing** sorts descending and places each conversation into the
fullest row it fits: the fill ratio is the highest of the three and the
bookkeeping is a binary search per conversation. The notebook plots the fill
ratio for the three strategies at three row lengths; the best-fit's gain over
bucketing is the token-per-second gain, and the bookkeeping's cost is small
compared with the forward pass. The **fill ratio** itself is the sum of the
conversation tokens in a row over the row's length, averaged over rows.

The **arithmetic that the mask does not skip** is the other half of the kernel
story. An explicit-mask SDPA path still computes attention over the full row
width: the mask zeroes the cross-document scores after the quadratic attention
computation, so masking prevents the leak but does not skip the work over the
other documents. A block-sparse or FlexAttention kernel that skips masked
blocks saves that work, and only that kernel does. The notebook's timing table
compares the full-width masked path with the block-sparse path and reports the
speed difference; the packing's token-per-second gain is largely from the
shorter rows, and the sparse kernel's is the extra. The section's claim is the
fill ratio's gain and the leak-free equivalence; the sparse kernel is an
optimization the reader can add.

The **interaction with truncation** is that packed conversations are truncated
to fit the row as they are packed, at turn boundaries. A conversation that
does not fit an empty row is truncated; one that does not fit the remaining
space of a partial row is placed in the next row rather than cut. The
truncation fixture pins the rule, and the packer reports the truncated
fraction.

### Special Tokens, Embedding Initialization and Stop Behaviour <a id="sft-special-tokens" name="sft-special-tokens"></a>

The base model's embeddings of the three special tokens are the under-trained
part of the recipe, and the section treats them as a measured risk. `<|im_start|>`
(151644) and `<|im_end|>` (151645) appear rarely in pretraining relative to ordinary
tokens — the chat markers are mostly a post-training addition — so their
embedding rows and the output rows that predict them have small norms and few
gradient updates behind them. The notebook measures the norms of the three
rows against the distribution of the other rows' norms and reports the
percentile; the **fallback** is to initialize the special-token rows from the
mean embedding of the other rows plus noise, which gives them the average norm
and breaks the tie, and it is reported as part of the recipe rather than
hidden.

The **stop behaviour** is the special tokens' operational consequence. The
checkpoint's `generation_config.json` carries `eos_token_id=[151645, 151643]` and `pad_token_id=151643`: `<|im_end|>` is the end-of-turn stop and `<|endoftext|>` is
the packing separator and the pad. The **end-of-turn rate** is the fraction of
completions that emit `<|im_end|>` within the new-token budget — 512 new tokens in the
notebook's measurement — and the assignment's requirement is at least 98
percent on 500 greedy completions. A rate below the bar in variant D (no `<|im_end|>`
supervision) is the demonstration that the stop token must be in the mask; a
rate below the bar in an otherwise correct run is the sign that the
special-token embeddings are under-trained, and the mean-plus-noise fallback
is the remedy.

The **pad-equals-eos** fact is a trap in the mask: the pad token 151643 is
also an end-of-sequence stop, so the model learns to stop at padding if pad
positions are supervised, and the loss average includes pad positions if they
are not masked to `-100`. The notebook's padding mask sets both the attention
mask and the labels; the check that no pad position has a label is one of the
mask-count assertions. The **two stop ids** are also worth stating: a
completion that ends with `<|endoftext|>` is a stop too, and the stop-rate measurement
accepts either id; a run that only accepted `<|im_end|>` would undercount the stops.

The **format following** is the other half of the stop measurement. Variant C
uses Qwen's shipped template for training and Qwen's default generation prompt
at inference; its template expects a think block that the training render
never showed, and its first-token loss and format-following are worse than
variant A's. The first-token loss is the loss at the first supervised token —
the position where the think block or its absence shows — and the difference
between C and A's first-token losses is the template mismatch's measurement.
The claim is that C is worse than A on both first-token loss and
format-following; the notebook reports the paired difference over 2,000
validation conversations and 300 completions.

The **under-trained-embedding measurement** is done once at the start: the
norms, the percentile, and the fraction of the model's tokens that are the
three special tokens in the training mixture. A base model whose special
tokens are well-trained shows no gain from the reinitialization; the notebook
reports both arms (with and without the fallback) on the small T1
configuration, and the recipe keeps the fallback as the default when the
percentile is low. The measurement is also a diagnostic of the checkpoint's
provenance: a checkpoint whose special tokens are weak was pretrained without
them, which is the base-model case the section starts from.

### Behaviour Cloning and Compounding Error <a id="sft-behavior-cloning" name="sft-behavior-cloning"></a>

Instruction tuning is behaviour cloning on strings, and the restatement ties
the section's mask to the imitation chapter's theory. The **context** is the
state, the **next token** is the action, the curated responses are the
expert's demonstrations, and the cross-entropy on the assistant tokens is the
behaviour-cloning loss. The expert in this data set is the mixture of the
curated conversations — human and model-written — and the clone is the
fine-tuned model. The objective of [Section 24.2](#sec_lm_sft)'s loss subsection is the clone's loss
under the distribution of states the expert's demonstrations visit, which is
the definition of behaviour cloning and the reason the mask matters: the
tokens outside the assistant's turns are the state, not the action, and a loss
that supervises them is a different objective.

**Compounding error** is the difference between the training and inference
state distributions. At training the model conditions on the expert's prefix;
at inference it conditions on its own. A mistake early in a response is
followed by tokens the expert would not have written, and the model is off the
demonstration distribution for the rest of the response; a mistake in an early
turn of a multi-turn conversation is compounded by every later turn. The
imitation chapter derives the two growth rates — the error of the clone grows
ultimately linearly in the horizon with the right training distribution and
quadratically with the naive one, [Section 20.2](20_chapter_reinforcement-learning-02-exploration.md#subsec_il_error_bounds) — and the lesson is the same with tokens
for actions: the error at the last position is the sum of the errors at every
earlier position's decision.

The **token-level statement** is the section's addition. A response of length
T is a sequence of T decisions; at each position the model's distribution
differs from the expert's, and the next position's context includes the
model's own token. With a per-position mismatch ε and the quadratic
compounding, the expected error at the end of the response is on the order of
ε T² in the worst case and ε T in the benign one. The horizon is not the
number of tokens in the conversation but the number of tokens in the
assistant's turns, the supervised ones, because those are the decisions the
loss trains. A 300-token answer is a 300-step horizon; the section's mask
makes the horizon exactly the supervised spans.

The **reason SFT still works** is that the worst case is not the typical one:
the demonstrations are concentrated — natural responses share most of their
tokens at most positions — and the model's own mistakes are rare enough that
the states it visits at inference stay close to the expert's distribution. The
**mitigations** are the imitation chapter's: dataset aggregation ([Section 20.2](20_chapter_reinforcement-learning-02-exploration.md#subsec_il_dagger)), which
mixes the model's own samples into the training set; rejection-sampling SFT of
[Section 26.3](10_reasoning.md#sec_lm_reasoning_training), which trains on the model's own correct samples; and the on-policy
distillation of [Section 26.2](10_reasoning.md#sec_lm_onpolicy_distillation), which evaluates the loss on the model's own states. The
section's four variants are not on-policy methods; they are the off-policy
clone's variants, and the compounding-error analysis is what says the
on-policy methods are the next step.

The **expert's errors** are the other half of the bound: the demonstrations
are not always correct, and the clone fits them. A mixture with a
model-written half inherits the writer's mistakes; a human half inherits the
annotator's. The section's claim does not speak to the data's quality — that
is [Section 24.3](#sec_lm_instruction_data)'s question — but the loss bound's ε is the mismatch between the clone
and the expert, not between the clone and the truth. A clone of a noisy expert
can be a perfect clone and a bad model; the evaluation against truth is the
benchmark suite's job.

The **relation to the RL objective** closes the discussion. The policy
gradient of the RL chapters optimizes the expected reward over the policy's
own state distribution; behaviour cloning optimizes the likelihood of the
expert's actions over the expert's state distribution. The two coincide only
when the expert's distribution equals the policy's; the on-policy methods of
Chapters 25 and 26 are the interpolation. SFT is the starting point of every
RLHF and RLVR pipeline of the part, and the mask's exactness — the state
distribution's boundary between prompt and action — is what makes the clone
the baseline those chapters compare against.

### Worked Cases: Masks, Loss and Packing by Numbers <a id="sft-worked" name="sft-worked"></a>

**The loss-normalization weights.** With two micro-batches of 10 and 90
supervised tokens the intended loss divides by N = 100; the naive mean of
means gives the short batch's tokens the weight 100/(2 × 10) = 5 (5 times too
much) and the long batch's 100/(2 × 90) = 0.56 (under-weighted). With three
micro-batches of 20, 40 and 60 tokens, N = 120, the weights are 120/(3 × 20) =
2, 120/(3 × 40) = 1 and 120/(3 × 60) = 0.67. A uniform 30-token split would
give every token the weight 1; the naive mean's deviation is proportional to
how uneven the token counts are, which is why packing and answer lengths
interact with the loss.

**The mask counts.** A rendered two-turn conversation has a system message of,
say, 10 tokens (including its header and `<|im_end|>`), a user turn of 12 tokens, an
assistant turn whose content is 30 tokens plus the closing `<|im_end|>`, a second user
turn of 8 tokens and a second assistant turn of 25 content tokens plus `<|im_end|>`.
The supervised tokens are the two assistant contents plus their closing
markers: 31 + 26 = 57. The header tokens, the system tokens and both user
turns are context. The total supervised count is checked against the fixture's
expected 57; a string search for "assistant" would count the header tokens too
and give 60, the difference the offset-built mask exists to avoid.

**The loss-bearing fraction.** In a packed row of 8,000 tokens the supervised
tokens are the assistant spans. The prompt is the larger share — system prompt
plus user message — so the supervised fraction is the smaller one: in the
notebook's mixture the assistant spans are about half the tokens and the
mask's true entries about 4,000 per 8,000. The reported fraction per batch is
the count the loss is normalized by; comparing losses across batches or arms
without the count is comparing different averages.

**The packing fill.** A row of 4,096 tokens and a mixture of conversations
averaging 300 tokens: no packing fills 300/4,096 = 7.3 percent of the row;
length bucketing packs conversations of similar length and leaves the residual
padding; best-fit-decreasing places the shorter conversations into the
remaining spaces and comes closest to full. The fill ratio is the sum of the
conversations' tokens over the rows' capacity, averaged over rows; the
token-per-second gain is the inverse of the fill, so a strategy that raises
the fill from 7 to 30 percent runs about four times the conversation tokens
per row.

**The equivalence check.** Packed against unpacked logits agree within $10^{-4}$
with the block-diagonal mask; without the mask the leak between documents is
above $10^{-2}$ on the fixture. The numbers are the two tolerances the check uses:
the mask is exact to bf16 rounding and the unmasked leak is two orders of
magnitude above it.

**The stop rate.** Variant A's end-of-turn rate within 512 new tokens is at
least 98 percent on 500 greedy completions; variant D — without `<|im_end|>`
supervision — is below the bar, because the model has not learned to emit the
stop token. The gap between A and D is the section's stop claim; the
measurement is the count of completions that contain `<|im_end|>` (151645) or `<|endoftext|>`
(151643) within the 512 tokens.

### Evaluation Protocol and Statistics for SFT <a id="sft-eval-protocol" name="sft-eval-protocol"></a>

The notebook's protocol is the same four-field discipline as the rest of the
chapter, at the SFT setting. **Data and model.** Qwen3-0.6B-Base is fine-tuned
on `lm-sft-mix-v0`, 40,000 conversations sampled from `HuggingFaceTB/smol-smoltalk` (Apache-2.0, seed recorded),
with full fine-tuning at learning rate $10^{-5}$ and a micro-batch of 8,000 packed
tokens, about two million supervised tokens per variant — sized to three
minutes each. The mixture is the training distribution; the validation split
is a held-out slice of the same mixture used for the loss curve, and the
retention suite measures what the base model knew before.

**The four variants** are the arms: A is the part's template with
completion-only loss; B is the same with full-sequence loss; C is Qwen's
shipped template for training with Qwen's default generation prompt at
inference; D is variant A without `<|im_end|>` supervision. A is the reference; B tests
the mask's boundary, C the template's, D the stop token's. Each variant is a
three-minute run on the same data and the same steps, so the differences are
the variants and not the budget.

**The checks run first.** `render_chat` must match `fixtures.json` on the 14 fixtures and must equal
`tokenizer.apply_chat_template(..., chat_template=CHATML_V1, tokenize=True)` on every one. The prefix property is checked on 200 validation
conversations; the supervised-token counts by role are asserted; the packed
and unpacked logits agree within $10^{-4}$ with the unmasked leak above $10^{-2}$. TRL's
`SFTTrainer` with shuffling off reproduces the step-0 loss within $10^{-3}$ relative at 20
steps, batch 1 and accumulation 4; with `packing=True` the notebook reports whether TRL's
per-row normalization matches `sft_loss(num_items)`.

**The claims** are three: variant C's first-token loss and format-following
are worse than A's; variant D's end-of-turn rate within 512 new tokens is low;
and B against A is reported with its paired interval over 2,000 validation
conversations and 300 completions with no direction asserted. The third is the
section's honesty: the full-sequence loss is not obviously better or worse on
assistant tokens, and the notebook refuses to assert a direction without the
interval. The **reused pieces** are `d2l.PackedStream`'s conventions, `d2l.chunked_lm_loss` and `d2l.EvalSuite` on 200
GSM8K items for retention.

**The under-trained special-token embeddings** are a measured risk: the norms
of the three rows are scored against the distribution, and the fallback —
initializing them from the mean embedding plus noise — is reported as part of
the recipe. The check is the end-of-turn rate and the format-following
measurement; a run whose special tokens are weak and whose stop rate is low is
the diagnosis.

**Assignment A7 part 1** lives at the end of the section, with its own
concrete list: `render_chat` against the 14 golden fixtures, the prefix invariant on 200
validation conversations, mask coverage by count, loss normalization under
accumulation within $10^{-6}$, packing equivalence within $10^{-4}$ with the unmasked leak
detected above $10^{-2}$, a validation-loss band around the median of three staff
runs (never narrower than 0.05 nats), an end-of-turn rate of at least 98
percent on 500 greedy completions, retention within the paired-bootstrap
half-width, and a checkpoint that loads with `d2l.load_hf`. The token budget, 8M
supervised tokens by default and calibrated to 15 minutes, is the lever; a
2M-token fast path is allowed with a wider band. The retention check is `d2l.EvalSuite` on
200 GSM8K items, paired with `d2l.paired_bootstrap`; a retention delta whose interval contains
zero is reported as no change.

### Related Methods and Contrasts <a id="sft-relations" name="sft-relations"></a>

Supervised instruction tuning is the chapter's second method, and its
neighbours differ in the objective, the data or the serialization.

**Against full fine-tuning ([Section 24.1](#sec_lm_full_finetuning)).** The memory ledger and the bf16 absorption
argument are the same — the SFT run is a full fine-tuning run with the LM loss
instead of the classification loss — and the differences are two: the
objective is the token-level cross entropy over the assistant spans with a
mask, and the output head is the model's language-modeling head rather than a
77-class classifier. The loss normalization's token count is the
supervised-token count, which the mask makes smaller than the row length; the
classification's ledger has no such count.

**Against pretraining ([Section 21.1](05_pretraining.md#sec_lm_data_path)).** Pretraining's next-token loss is computed over
every token; SFT's over the assistant's tokens only. Pretraining's packing
uses the same document ids and block-diagonal masks; SFT reuses the
conventions. Pretraining's data are documents from the web; SFT's are
conversations from the mixture. The shift, the mask and the loss are the same
machinery; the mask is the new object.

**Against the RL chapters.** [Chapter 25](09_rl.md#chap_lm_rl) trains on a reward; SFT trains on
demonstrations. SFT is the behaviour cloning that starts every RLHF and RLVR
pipeline, and the on-policy methods of [Section 26.2](10_reasoning.md#sec_lm_onpolicy_distillation) and [Section 26.3](10_reasoning.md#sec_lm_reasoning_training) are the approximations to
the policy gradient that the clone is not. The section's claim about masks is
what makes SFT the baseline the later chapters compare against.

**Against parameter-efficient tuning.** The adapters of [Section 24.4](#sec_lm_lora) apply to the same
masked objective; the mask, the template and the loss normalization do not
change, only the set of trainable parameters does. A LoRA arm of variant A is
the natural sibling the later section's notebook runs.

**Against chat-template libraries.** The library's `apply_chat_template` is the cross-check, not
the path: TRL patches known families' templates and needs `{% generation %}` markers for `assistant_only_loss=True`,
so the training template can differ from the checkpoint's. The section's own
`d2l.render_chat` and `d2l.CHATML_V1` exist so that the training and inference paths share one
serializer, and the notebook diffs token ids on the fixtures rather than
trusting the library.

**Against the instruction-data section.** [Section 24.3](#sec_lm_instruction_data) asks where the conversations
come from and what makes one worth training on; the template and the mask are
the same for any mixture. The section's four variants are the template and
mask's comparisons on a fixed mixture; the mixture's quality is the next
section's subject.

**Against the generative-answer arm of Section 24.1.** The classification
task's generative arm scores the label words of a prompt; the SFT objective
scores every token of the answer. The two are the same scoring machinery at
different granularities — one token or all tokens — and the SFT objective is
the case where the answer is many tokens and the mask says which.

### Limits of the Evidence <a id="sft-limits" name="sft-limits"></a>

The section's evidence is one model, one mixture and a three-minute budget per
variant.

**The budget.** About two million supervised tokens per variant — sized to
three minutes each — is a deliberately small training run: the variants'
differences are measured at this scale, and a longer run could show different
gaps, especially for variant B, whose full-sequence loss may help or hurt more
with training. The section's claims are at the stated budget.

**The model and template.** Qwen3-0.6B-Base and the part's `d2l.CHATML_V1` template are
the instance. The template was chosen for Qwen3's special tokens and its
think-block behaviour; another model family would need its own template, and
the four fixtures that depend on the tokenizer's special-token behaviour would
differ. The claims about variant C (Qwen's template) are claims about Qwen3's
template and its inference prompt.

**The fixtures and conversations.** The 14 fixtures and the 200 validation
conversations are a small sample of the edge cases; a template change that
passed all 14 could still differ on an untested case, which is why the fixture
list is part of the assignment and is meant to grow.

**The reference implementation.** TRL's `SFTTrainer` agrees with the from-scratch loop
within $10^{-3}$ relative at step 0 and 20 steps with batch 1 and accumulation 4;
the agreement is a statement about that configuration, and the notebook
reports rather than assumes whether TRL's packing per-row normalization
matches `sft_loss(num_items)`.

**The statistical claims.** B against A is reported with a paired interval
over 2,000 validation conversations and 300 completions and no direction
asserted; C against A and D against A are the two claims with a direction
stated. The end-of-turn rate is measured on 500 greedy completions; a sampling
temperature would change the rate, and the greedy setting is the reported one.

**The assignment's bands.** The validation-loss band is around the median of
three staff runs and never narrower than 0.05 nats; a band narrower than that
would be a seed-noise claim the three runs cannot support. The retention check
is on 200 GSM8K items with a paired-bootstrap half-width; a delta whose
interval contains zero is no change.

### Open Questions: Supervised Instruction Tuning <a id="sft-open" name="sft-open"></a>

The section's questions are those of the mask, the template and the data, and
the open ones go beyond the four variants.

The first is the **mask's boundary beyond the assistant**. The section
supervises the assistant's content and its closing marker. A partial-loss
scheme that also supervises a small fraction of the user's tokens — or the
system prompt — might make the model a better predictor of the conversation
while helping or hurting its own turns; variant B's full-sequence loss is the
extreme of the family. The question is where between the two extremes the
optimum sits, and the answer likely depends on the mixture.

The second is the **weighting of turns**. A long conversation's later turns
are conditioned on more context and are more informative about the assistant's
behaviour; a uniform token weight gives them no extra weight. The exercise
asks for a weighting of later turns against uniform assistant-token weighting
and where the two disagree most; whether a turn-weighted loss improves
multi-turn behaviour is open.

The third is the **template and the reasoning model**. The section's template
has no think block; a reasoning model's template has one, and the prefix
invariant then must hold with the reasoning tokens included. How to render,
mask and train a reasoning trace's tokens — whether the reasoning is
supervised, masked or treated as context — is the open question the
think-block templates raise.

The fourth is the **on-policy continuation**. SFT is off-policy behaviour
cloning; the on-policy methods of Chapters 25 and 26 continue from it. Whether
the mask's exactness matters as much after RL — the policy's own tokens are
all supervised in the RL objective — and whether the SFT stage's template
bounds what the RL stage can learn are open.

The fifth is the **length and truncation policy**. The section truncates at
turn boundaries and reports the truncated fraction; a length curriculum, or a
truncation-aware loss that does not count truncated turns as complete, is the
natural extension. The question is how a truncated conversation should be
scored and whether the truncation's effect on the loss is worth a separate
term.

The sixth is the **data's quality**, which the next section takes up: the
template and the mask make an example well-formed, not useful. The mixture `lm-sft-mix-v0`
is fixed in this section and its composition's effect is [Section 24.3](#sec_lm_instruction_data)'s question.

### A Checklist for an SFT Run <a id="sft-checklist" name="sft-checklist"></a>

A reader planning a supervised instruction-tuning run can use the section's
protocol as a checklist.

1. **Pin the template and the tokenizer.** One serializer (`d2l.render_chat`), one template
   hash, the tokenizer's special-token settings recorded; the library's `apply_chat_template` as
   a cross-check, never the training path.
2. **Check the 14 fixtures.** Render each fixture, compare the string and the
   token ids with `fixtures.json` and with `apply_chat_template(tokenize=True)`; a mismatch is a deliberate template
   change, not a relaxed test.
3. **Check the prefix invariant.** On 200 validation conversations, the
   generation-prompt render must be an exact token prefix of the full render;
   a failure is a whitespace or marker difference between training and
   inference.
4. **Tokenize once.** Render the whole conversation and call the tokenizer
   once; never tokenize prompt and completion separately, and split by the
   renderer's offsets, not by a string search.
5. **Build the mask from the offsets.** True on the assistant content and the
   closing `<|im_end|>`, false on headers, the trailing newline, user and system
   tokens; shift the mask with the labels; count the true entries by role
   against the fixture's expected counts.
6. **Normalize by the effective batch's supervised-token count.** Sum the
   token losses and divide once by N = sum n_k; compute `num_items` before the first
   backward and all-reduce it under DDP; scale each rank's local summed loss by
   `world_size / num_items` to compensate for DDP gradient averaging. With two
   micro-batches of 10 and 90 tokens the naive mean weighs the short batch 5 times and the long 0.56
   times.
7. **Pack with a block-diagonal causal mask.** Best-fit-decreasing into fixed
   rows, document ids and continuous positions, block-diagonal causal mask,
   `-100` at the first label of each segment; packed against unpacked logits
   within $10^{-4}$, the unmasked leak above $10^{-2}$.
8. **Mind the pad-equals-eos token.** Pad positions are `<|endoftext|>` with `-100` labels
   and excluded from attention; the stop ids come from `generation_config.json`; the end-of-turn
   rate within 512 new tokens is at least 98 percent on 500 greedy
   completions.
9. **Measure the special-token embeddings.** Compare the norms of the three
   special-token rows with the other rows' distribution; use the mean-plus-
   noise fallback if they are weak, and report both arms.
10. **Report the four fields and the ledger.** Comparison, metric, paired
    interval, three-seed sign; the loss and its token count per step; the
    retention delta on the suite with its interval; the checkpoint loads with
    `d2l.load_hf`.

The checklist's order is the order of failure again: the template and the
fixtures come before the mask, the mask before the loss, the loss before the
packing, and the packing before the training. A reader who keeps the four
fields of the claims — comparison, metric, paired interval and seed sign —
beside the checks has the section's protocol in a page, and a run that passes
the checks with a claim the intervals do not support is a run to report, not
to hide. The checklist is the assignment A7 part 1's items in the order the
notebook runs them, and the reader who ticks them has the section's evidence.
The one thing the checklist cannot check is the mixture's quality; that is the
next section's subject and its own checklist, and the reader should take the
two together: the template makes an example well-formed, and the mixture makes
it useful.

### What the Section Establishes <a id="sft-closing" name="sft-closing"></a>

The section's exact content is a serialization contract and a loss. The
template renders each message as `<|im_start|>{role}\n{content}<|im_end|>\n` with generation prompt `<|im_start|>assistant\n`; the three
special tokens exist in the vocabulary (151644, 151645, 151643); the stop ids
live in `generation_config.json`. The prefix invariant — the generation-prompt render is an exact
token prefix of the full render — is the property that makes the training
prefix equal the inference prompt, and the 14 fixtures pin it. The
completion-only mask supervises the assistant's content and its closing `<|im_end|>`
and nothing else; supervising the trailing newline adds a target after the end
marker, but generation stops at `<|im_end|>` when configured as EOS; omitting
the end token removes its direct target, and a full-sequence loss is a different
objective. The loss over K micro-batches divides all token losses by N = sum
n_k rather than averaging the per-micro-batch means, whose weights distort
short micro-batches by N/(K n_k) — 5 and 0.56 for 10 and 90 tokens. Packing
with best-fit-decreasing and a block-diagonal causal mask is exact with rotary
positions without a position reset, and the reset belongs to varlen kernels
and padding-free paths.

The notebook runs four variants on Qwen3-0.6B-Base and `lm-sft-mix-v0`: variant C (Qwen's
template) is worse than A on first-token loss and format-following; variant D
(no `<|im_end|>` supervision) lowers the end-of-turn rate; and variant B (full-sequence
loss) against A is reported with an interval and no direction. The assignment
A7 part 1 lives at the end of the section with its checks, bands and token
budget, and the under-trained special-token embeddings are a measured risk
with a stated fallback. The section's practical rule is the mask's exactness:
the training prefix is the inference prompt token for token, the loss is on
the assistant's tokens and its closing marker, and the token count is the
denominator.

### An Annotated Example: One Conversation through the Mask <a id="sft-example" name="sft-example"></a>

Take a single-turn conversation: a system message "Be brief." (say 3 content
tokens), a user message "What is the capital of France?" (7 content tokens),
and an assistant answer "Paris." whose content is "Paris" (2 tokens) and a
period — say the answer is "The capital is Paris." (5 content tokens). The
rendered string is

`<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\nThe capital is Paris.<|im_end|>\n`

and the tokenizer turns it into ids with the three special tokens as single
ids. Counting: the system header `<|im_start|>system\n` is 3 tokens plus the content 3 plus `<|im_end|>\n`
2; the user header 3 plus 7 plus 2; the assistant header 3 plus 5 content plus
2 (`<|im_end|>` and the newline). The supervised mask is true on the 5 content tokens
and on the `<|im_end|>` token — 6 tokens — and false on everything else. The loss is
the cross entropy on those 6 positions, shifted so that each token's logits at
the previous position are the prediction. The trailing newline after `<|im_end|>` is
not supervised: the model stops at `<|im_end|>`, and the newline is the next turn's
separator.

**The mask's count check**: the supervised count is 6, not 9 (the header's 3
would make it 9) and not 2 (the content alone). The fixture's expected count
is the same number; a string-search mask would include the header tokens and
give 9.

**The loss normalization**: two such conversations in a micro-batch with
supervised counts 6 and, say, 20 give N = 26; the per-token weights under L
are 1/26 for every token; the naive mean-of-means gives the short
conversation's tokens 26/(2 × 6) = 2.17 and the long one's 26/(2 × 20) = 0.65.
The `num_items` argument is 26.

**The generation-prompt check**: the prompt render is the conversation up to
the user's `<|im_end|>\n` plus `<|im_start|>assistant\n`; it is the first tokens of the full render — the
prefix invariant on this example.

**The packed row**: the same conversation (total say 34 tokens) packed with
three others into a 256-token row; the block-diagonal mask allows attention
within the 34 tokens and blocks across; the first label after each boundary is
`-100`; the position ids are continuous; the loss is the sum over the 6 + the
others' supervised tokens divided by the row's total.

### Notation for This Section <a id="sft-notation" name="sft-notation"></a>

The section's symbols are the loss normalization's and the template's. $K$ is
the number of micro-batches in the effective batch, $n\_k$ the supervised-token
count of micro-batch k, $N = \sum\_k n\_k$ the total, $\ell\_{k i}$ the loss of the i-th supervised
token of micro-batch k, L the token-level objective and L' the naive mean of
per-micro-batch means. T is the horizon of the behaviour-cloning analysis (the
number of supervised tokens in a response) and ε the per-position mismatch;
the two growth rates are from [Section 20.2](20_chapter_reinforcement-learning-02-exploration.md#subsec_il_error_bounds).

The special ids are 151644 (`<|im_start|>`), 151645 (`<|im_end|>`) and 151643 (`<|endoftext|>`); the
vocabulary is 151,936 rows. The template's markers are written in backticks as
strings; the role names are `system`, `user` and `assistant`. The fixture count is 14; the
validation conversations for the prefix check are 200; the greedy completions
for the end-of-turn rate are 500; the paired interval is over 2,000 validation
conversations and 300 completions. A table that reports a loss without its
token count N, or an end-of-turn rate without the new-token budget (512), is
ambiguous in the way the notation note exists to prevent.

The committed tables carry these symbols in their headers: the loss column
names N, the end-of-turn column names the 512-token budget and the greedy
decoding, the mask column names the supervised count, and the packing column
names the fill ratio and the row length. A reader copying a number from the
chapter should copy its column header with it: the same loss at a different N
is a different average, and the same stop rate at a different new-token budget
is a different measurement.

### Multi-Turn Conversations, Turn Boundaries and the Loss Shape <a id="sft-multiturn" name="sft-multiturn"></a>

A multi-turn conversation is a sequence of user and assistant turns, and the
template renders each turn with its role header and closing marker. The mask
has one span per assistant turn — the turn's content and its closing `<|im_end|>` — and
the model's loss is the sum over all the spans, divided by the total
supervised count. The user turns and the system message are context: the model
conditions on them, and their tokens carry no loss. Everything the section
established for a single turn holds per turn: the headers are unsupervised,
the trailing newlines are unsupervised, and the `<|im_end|>` of each assistant turn is
supervised.

The **turn structure at inference** is the template's promise. The model is
given the conversation through the latest user turn and the generation prompt,
and generates an assistant turn that ends with `<|im_end|>`; the next user turn is
appended by the system, and the conversation is re-rendered. The model's own
previous turns are part of the context of its next turn, which is the
compounding-error path: a wrong earlier turn conditions the later ones. The
mask does not distinguish turns; the loss counts every supervised token
equally, so a conversation with a long final assistant turn weights that turn
more than a short earlier one in the total.

**The turn weighting** is the section's open exercise. Uniform assistant-token
weighting gives each supervised token the same weight; a turn-weighted scheme
gives later turns — or the turn the evaluation scores — more. The two disagree
most in conversations whose early assistant turns are short and whose last
turn is long, or the reverse; the exercise reports where. The section uses the
uniform weighting and says so; the turn-weighted variant is a different
objective with its own bias, as the per-sequence discussion of Section 24.2's
loss subsection made the case.

The **system prompt** is the third piece. It is rendered as a message with the
`system` role, its tokens are context, and it is the same at training and inference
(the renderer includes it in the prefix). A system prompt that is present in
training but absent at inference (or the reverse) shifts the prefix outside
the invariant's protection; the notebook's fixtures include a conversation
with a system prompt, and the validation conversations are rendered the same
way in both paths.

The **consecutive user turns** fixture is the edge case the template must
tolerate. Two user messages in a row — the user clarifying without an
assistant reply — render as two user turns; the template does not enforce
alternation, the mask's spans are the assistant turns that exist (possibly
none), and the conversation with no assistant turn has no supervised tokens
and is dropped from the training set. The **truncation** rule is at turn
boundaries: a conversation longer than the row drops its last complete turns
until it fits, and a dropped assistant turn's tokens leave the mask. The
truncated fraction is reported; a conversation all of whose assistant turns
are dropped is dropped entirely, not trained as a prompt with no loss.

**The assistant's turn boundary** is also where the stop measurement lives.
The end-of-turn rate is per completion: a greedy completion that emits `<|im_end|>`
within 512 new tokens stops the turn. In a multi-turn conversation the model
must stop at the end of each turn, and a model that stops only at the end of
the conversation has the wrong turn boundary. The notebook's stop measurement
is on single-turn prompts; the multi-turn behaviour is the exercise that
extends it.

### The Training Loop, the Data Loader and the Effective Batch <a id="sft-dataloader" name="sft-dataloader"></a>

The training loop is the chapter's full fine-tuning loop with a different loss
and a packed data loader. The **data pipeline** is: sample 40,000
conversations from `HuggingFaceTB/smol-smoltalk` (Apache-2.0) with a recorded seed; render each
conversation with `d2l.render_chat`, keeping the string and the assistant spans; tokenize
once, keeping the ids, the mask and the document id; cache the tokenized
records; pack them at load time with `d2l.pack_examples` (best-fit-decreasing) into rows of
the fixed length; and build the block-diagonal causal mask from the document
ids. The packer returns the row's ids, its labels (`-100` outside the mask), its
document ids and its position ids. The loader yields the packed micro-batch of
8,000 tokens.

The **effective batch** is the micro-batch times the accumulation steps; its
supervised-token count N is summed over the accumulation and all-reduced under
DDP before the first backward (`num_items`). Under standard DDP gradient
averaging, each rank scales its local summed token loss by
`world_size / num_items` to obtain the global token-average gradient. The **optimizer** is AdamW with the base
learning rate $10^{-5}$, the schedule the chapter's, and the weight decay on
matrices only; the step count is the supervised-token budget divided by the
tokens per step. With about two million supervised tokens per variant and
8,000 tokens per micro-batch, a variant is a few hundred steps, which is the
"sized to three minutes each" of the notebook.

**The validation loss** is computed on the held-out slice with the same mask
and the same normalization; it is the assistant-token loss, not the row's
loss, and the band around the median of three staff runs is never narrower
than 0.05 nats. The **token budget** of the assignment is 8M supervised tokens
by default and calibrated to 15 minutes; a 2M-token fast path is allowed with
a wider band.

The **checks in the loop** are the step-0 loss against TRL's `SFTTrainer` (within $10^{-3}$
relative at 20 steps, batch 1, accumulation 4, shuffling off) and the packing
normalization check. `SFTTrainer` with `packing=True` normalizes per row rather than per effective
batch; the notebook reports whether that matches `sft_loss(num_items)` and, if not, treats the
library's number as the reference for the library's objective, not for the
section's.

The **memory** of the run is the ledger of Section 24.1: Qwen3-0.6B-Base's
596,049,920 parameters at 16 bytes are 9.5 GB of static state, and the packed
8,000-token micro-batch's activations fit the same card; the fast path's
smaller budget is the same run for fewer steps. The **reproducibility** fields
are the mixture's seed, the tokenizer's settings, the template hash, the
packing strategy, the row length, the learning rate, the accumulation, the
effective batch's token count and the checkpoint revision.

The **loss curve's reading** is the section's diagnostic: a validation loss
that falls and then rises is overfitting on the mixture's small sample; a loss
that is flat from step 0 is a learning rate or a mask bug (no supervised
tokens means a zero loss); a step-0 loss far from the reference is a template
or tokenization difference. The notebook prints the step-0 loss, the
supervised-token count and the first-step gradient norm beside the curve, so
the curve is read with the numbers that explain it.

### Template Variations: Think Blocks, System Prompts and Role Strings <a id="sft-template-variations" name="sft-template-variations"></a>

The section's template is one point in a space of templates, and the
variations are worth naming because each changes what the prefix invariant
protects.

The **think block** is the reasoning model's addition: a template may render a
thinking segment after the last user turn, and a reasoning model's answer may
be a thinking trace followed by the final answer. Qwen's shipped template
renders think blocks only after the last user turn, so its training render is
not an extension of its inference prefix — the tokens before the assistant's
answer differ between training and inference — which is why the section's
template has no think block and why variant C is the comparison. A
reasoning-trace training run has its own choices: whether the thinking tokens
are supervised (they usually are), whether the final answer is separated by
the template's markers, and whether the mask's span is the whole trace or only
the answer. The prefix invariant is the same test; the spans are the
difference.

The **system prompt** is the template's optional third role. A template with a
default system prompt changes the rendered prefix: the training render and the
inference render must both include it, or the invariant fails at the first
token. The section's template has no default system prompt, and a conversation
with a system message renders it explicitly as a `system` turn. The risk is the
asymmetry: a model trained with a default system prompt and served without one
sees a prefix it never saw, and the section's fixture for the system prompt is
the test that the explicit path is covered.

The **role strings** are the template's tokens. The section's markers are
Qwen3's special tokens at ids 151644 and 151645; another family uses other
markers — angle-bracket instructions, different role keywords, different
newline conventions — and a template written for one family is not a template
for another. The reference model's role tokens are ids 2 and 3; the Jinja
compares strings because the same template serves both, and the tokenizer
mapping from the strings to the ids is the only family-specific piece. The
template's **hash** is printed with the run and the revision is pinned, so the
serialization is reproducible even when the library's default template
changes.

The **post-training prompt** is the inference-side part of the template. The
generation prompt `<|im_start|>assistant\n` is what the model was trained to continue; an inference
call that appends a space, a newline or a system-level instruction differs in
tokens and breaks the invariant. The section's notebook generates through the
same `d2l.render_chat` path and records the prompt's token ids for a sample of items; the
comparison of the first generated token's distribution with the training-time
first-token loss is the check that the paths agree.

The **no-template baseline** is the simplest variation: plain text with no
markers, instructions as prose. It avoids the special-token problem and loses
the turn structure and the stop token; the model cannot learn a turn boundary
it has no token for, and the mask's spans are just the answers after some
delimiter. The section's template choice was made against this baseline, and
the four reasons are the summary of the trade.

### What the Notebook Measures <a id="sft-notebook" name="sft-notebook"></a>

The notebook asks whether the inference prompt equals the training prefix
token by token, and what the loss mask changes in behaviour. It fine-tunes
Qwen3-0.6B-Base on `lm-sft-mix-v0`, 40,000 conversations sampled from
`HuggingFaceTB/smol-smoltalk` (Apache-2.0, seed recorded), with full
fine-tuning at learning rate $10^{-5}$ and a micro-batch of 8,000 packed
tokens, about two million supervised tokens per variant (sized to three minutes
each). The four variants are A, the part's template with completion-only loss;
B, the same with full-sequence loss; C, Qwen's shipped template for training
with Qwen's default generation prompt at inference; and D, variant A without
`<|im_end|>` supervision.

The checks come first. `render_chat` must match `fixtures.json` on 14
fixtures — single turn, multi-turn, system prompt, empty assistant answer,
`<|im_end|>` as text, truncation, two consecutive user turns, unicode, content
starting and ending with a newline, a BOS-like string, the generation-prompt
case and three from the notebook — and must equal
`tokenizer.apply_chat_template(..., chat_template=CHATML_V1, tokenize=True)`
on every one. The prefix property is checked on 200 validation conversations,
the supervised-token counts by role are asserted, and the packed and unpacked
logits must agree within $10^{-4}$ with the unmasked leak above $10^{-2}$.
TRL's `SFTTrainer` with shuffling off reproduces the step-0 loss within
$10^{-3}$ relative at 20 steps, batch 1, accumulation 4; with `packing=True`
the notebook reports whether TRL's per-row normalization matches
`sft_loss(num_items)`.

The claims that survive the noise are three: variant C's first-token loss and
format-following are worse than A's, because its template expects a think
block that the render never showed; variant D's end-of-turn rate within 512
new tokens is low; and B against A is reported with its paired interval over
2,000 validation conversations and 300 completions with no direction asserted.
The reused pieces are `d2l.PackedStream`'s conventions, `d2l.chunked_lm_loss`
and `d2l.EvalSuite` on 200 GSM8K items for retention. Under-trained
`<|im_start|>` and `<|im_end|>` embeddings in the base model are a measured
risk, and the fallback — initializing them from the mean embedding plus noise
— is reported as part of the recipe.

The section hosts assignment A7 part 1 at its end: `render_chat` against the
14 golden fixtures, the prefix invariant on 200 validation conversations, mask
coverage by count, loss normalization under accumulation within $10^{-6}$,
packing equivalence within $10^{-4}$ with the unmasked leak detected above
$10^{-2}$, a validation-loss band around the median of three staff runs (never
narrower than 0.05 nats), an end-of-turn rate of at least 98% on 500 greedy
completions, retention within the paired-bootstrap half-width, and a checkpoint
that loads with `d2l.load_hf`. The token budget, 8M supervised tokens by
default and calibrated to 15 minutes, is the lever; a 2M-token fast path is
allowed with a wider band.

<!-- Figure slot: fig_lm_sft_mask: a two-turn conversation as tokens, labels and mask. -->
<!-- Figure slot: fig_lm_sft_arms: validation loss on assistant tokens, end-of-turn rate and mean length for the four variants. -->
<!-- Figure slot: fig_lm_sft_fill: fill ratio for no packing, bucketing and best-fit at three row lengths. -->

### Summary <a id="summary-2" name="summary-2"></a>

- `d2l.CHATML_V1` and `d2l.render_chat` are the only serializer: roles as `<|im_start|>{role}\n{content}<|im_end|>\n`, generation prompt `<|im_start|>assistant\n`, no
  think block; `<|im_end|>` (151645) is end-of-turn, `<|endoftext|>` (151643) padding and packing,
  and the stop ids live in `generation_config.json`.
- Completion-only masks supervise the assistant's content and the closing `<|im_end|>`
  and nothing else; supervising the trailing newline adds a target after the end
  marker, but generation stops at `<|im_end|>` when configured as EOS; omitting
  the end token removes its direct target, and a full-sequence loss is a different
  objective.
- The prefix invariant — the generation-prompt render is an exact prefix of
  the full render — is checked on 200 validation conversations and pinned by
  the 14 fixtures.
- With $K$ micro-batches of $n\_k$ supervised tokens, the intended loss divides
  all token losses by $N = \sum n\_k$, while the mean of means over-weights short
  micro-batches by $N/(K n\_k)$: 5 times and 0.56 times for 10 and 90 tokens. `d2l.sft_loss` takes
  `num_items` before the first backward.
- Packing with best-fit-decreasing and a block-diagonal causal mask is exact
  with rotary positions without a position reset; the reset belongs to varlen
  kernels and padding-free paths. An explicit mask blocks cross-document
  attention but does not skip its arithmetic.
- The notebook runs four variants on Qwen3-0.6B-Base and `lm-sft-mix-v0`: template C is
  worse than A, missing end-of-turn supervision D lowers the stop rate, and
  full-sequence loss B against A is reported with an interval and no
  direction.
- Assignment A7 part 1 lives at the end of the section, and the under-trained
  special-token embeddings are a measured risk with a stated fallback.
- `d2l.CHATML_V1` and `d2l.render_chat` are the only serializer: messages render as `<|im_start|>{role}\n{content}<|im_end|>\n`, the generation
  prompt is `<|im_start|>assistant\n`, the three special tokens are ids 151644, 151645 and 151643,
  and the stop ids live in `generation_config.json`.
- The prefix invariant — the generation-prompt render is an exact token prefix
  of the full render — is checked on 200 validation conversations and pinned
  by 14 fixtures (single and multi-turn, system prompt, empty answer, marker
  as text, truncation, consecutive user turns, unicode, leading and trailing
  newlines, a BOS-like string, the generation-prompt case and three notebook
  cases); render the whole conversation and tokenize once.
- The completion-only mask supervises the assistant's content and its closing
  `<|im_end|>` and nothing else; supervising the trailing newline adds a target after the end marker, but
  generation stops at `<|im_end|>` when configured as EOS; omitting the end token
  removes its direct target, supervising the header teaches
  `<|im_start|>user`, and a full-sequence loss is a different objective (variant B).
- With $K$ micro-batches of $n\_k$ supervised tokens, $N = \sum\_k n\_k$, the intended loss
  divides all token losses by N, while the mean of means weights tokens by $N/(K n\_k)$
  — 5 and 0.56 for 10 and 90 tokens, 2, 1 and 0.67 for 20, 40 and 60; `d2l.sft_loss`
  takes `num_items` before the first backward and all-reduces it under DDP;
  under standard DDP, each rank scales its local summed loss by
  `world_size / num_items` to account for gradient averaging.
- Packing with best-fit-decreasing and a block-diagonal causal mask is exact
  with continuous rotary positions; varlen kernels need the position reset; an
  explicit mask blocks cross-document attention but does not skip its
  arithmetic; packed against unpacked logits agree within $10^{-4}$ and the unmasked
  leak is above $10^{-2}$.
- The notebook runs four variants on Qwen3-0.6B-Base and `lm-sft-mix-v0` (40,000
  conversations, about two million supervised tokens each): C is worse than A
  on first-token loss and format-following, D lowers the end-of-turn rate, and
  B against A is reported with a paired interval and no direction.
- The under-trained `<|im_start|>` and `<|im_end|>` embeddings are a measured risk with a
  mean-plus-noise fallback; the end-of-turn rate within 512 new tokens is at
  least 98 percent on 500 greedy completions; TRL's `SFTTrainer` aligns at step 0
  within $10^{-3}$ relative.
- SFT is behaviour cloning on the masked tokens: the context is the state, the
  next token the action, the curated responses the expert; compounding error
  makes the horizon the supervised spans, and the on-policy methods of
  Sections 26.2 and 26.3 are the mitigations.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(derive) The loss-bearing fraction.** From prompt and completion length
   distributions, derive the fraction of tokens that carry loss under
   completion-only masking, and evaluate it for a sample of the mixture.
1. **(derive) Per-sequence normalization.** Derive the gradient weight of a
   token under per-sequence normalization and compare it with `sft_loss` at
   the same effective batch.
1. **(measure) A missing end-of-turn token.** Train variant D and measure its
   end-of-turn rate within 512 new tokens against variant A, separating the
   rate of stopping from the rate of a well-formed turn.
1. **(measure) The cross-tokenizer edge case.** Run the rendering checks with
   the reference model's tokenizer (role ids 2 and 3) and report any fixture
   where the byte-pair boundaries differ from Qwen3's.
1. **(check) Packed against unpacked and the leak.** Check packed against
   unpacked logits within $10^{-4}$, then remove the block-diagonal mask and
   show the leak rises above $10^{-2}$.
1. **(measure) Fill ratios.** Measure the fill ratio of no packing, length
   bucketing and best-fit-decreasing at three row lengths, and say when the
   best-fit bookkeeping pays for itself.
1. **(open) Weighting later turns.** Design and test a weighting of later
   turns in a long conversation against uniform assistant-token weighting,
   reporting where the two disagree most.
1. **(derive) The weights of the naive mean.** For three micro-batches of 20,
   40 and 60 supervised tokens, derive the per-token weights under $L$ and $L'$
   (2, 1 and 0.67), and state the condition on the $n\_k$ under which the two
   coincide.
1. **(derive) The per-sequence objective.** Derive the token weight $1/(K S)$ under
   per-sequence normalization with sequences of length S, compare it with the
   token-level $1/N$ at the same effective batch, and explain which bias each
   objective has.
1. **(derive) The shift of the mask.** With a mask span [start, end) on the
   token sequence and logits at position t predicting token t + 1, show that
   the supervised labels sit at positions start − 1 through end − 2, and check
   the count against the one-conversation example (6 supervised tokens).
1. **(check) Mask counts by role.** On the 14 fixtures, assert that the
   supervised count equals the assistant-content tokens plus one `<|im_end|>` per
   assistant turn, that the headers and the trailing newlines are excluded,
   and report the counts of the empty-answer and multi-turn fixtures; a
   string-search mask would count the headers and fail.
1. **(check) The prefix invariant on 200 conversations.** Render each
   validation conversation with `add_generation_prompt=True` and as a full render and check the prefix
   token by token; report the first failing conversation and the first
   differing token if one exists.
1. **(measure) Fill ratio and the token-per-second gain.** Measure the fill
   ratio of no packing, length bucketing and best-fit-decreasing at three row
   lengths, and report the token-per-second gain of the best-fit over
   bucketing and the bookkeeping cost.
1. **(measure) Template C against A.** On 2,000 validation conversations and
   300 completions, report the first-token loss and the format-following rate
   of variant C against A with a paired interval; state which side of the
   interval the claim sits on and what the think-block mismatch contributes.
1. **(open) Turn weighting.** Weight later assistant turns more than earlier
   ones (for example by turn index) against the uniform assistant-token
   weighting, report where the two losses disagree most, and say whether the
   multi-turn behaviour improves on the 300-completion check.

## Instruction Data <a id="sec_lm_instruction_data" name="sec_lm_instruction_data"></a>

A public mixture holds a million conversations, and a thousand chosen well can
match it: that is the claim behind the LIMA-style curation this section tests,
and the reader has seen it quoted. The opening cell samples 80,000
conversations from the pool, scores each for quality and complexity with a
small model, and shows the score correlating with length. The questions are
whether a curated subset beats a random one at the same supervised-token
budget, how much of the gap length alone explains, and whether the model can
write its own training data — the last answered by the Magpie cell.

### Sources, Licences and Generators <a id="instr-sources" name="instr-sources"></a>

Instruction data comes from four kinds of source, and the kind decides what
claims about it are allowed. Human-written mixtures, such as the Tulu 3
mixture, Dolly, OASST1 and No Robots, carry the terms of their authors.
Templated data is generated from fixed patterns. Model-generated data comes from
a generator: Self-Instruct bootstraps instructions from a small seed set of
tasks, while Magpie takes the user-turn opener `<|im_start|>user\n` and lets
the generator continue, writing both the instruction and the answer.

The licence audit is a live table read from
`huggingface.co/api/datasets/<id>`, not copied from a paper: smol-smoltalk is
Apache-2.0; the Tulu 3 mixture is ODC-By with some non-commercial subsets;
UltraChat is MIT; Dolly is CC-BY-SA; OASST1 is Apache-2.0; No Robots is
CC-BY-NC. Dataset-level licences are checked against row-level terms, and for
generated data the generator's own terms are stored with the rows, including
the generator revision and sampling parameters. The table says this is not
legal advice. If a stricter commercial stance is wanted, the pool switches to
UltraChat. The model-generated arm uses Qwen3-1.7B (Apache-2.0) as its
generator, Qwen3.5-2B as its scorer and Qwen3.8-27B as its judge, three
different models, so no model grades its own writing; Magpie also transfers the
teacher's style and errors rather than its knowledge.

### Rating, Selection and the Length Control <a id="instr-select" name="instr-select"></a>

Quality is scored by a small model that rates an example on a 1-to-5 scale;
`d2l.llm_rating` turns the scorer's next-token distribution into a conditional
expected rating: it sums digit-token probabilities weighted by their values,
then divides by the total probability mass on digits 1 through 5. When that mass
is positive, the rating lies in $[1, 5]$ and is checked to be invariant to
batch size to $10^{-3}$. Complexity is scored the same way, and the selection
score is quality times complexity. Selection keeps the top 30% quality tier and
then chooses among it by farthest-first traversal: start from an arbitrary or
medoid point, then repeatedly add the point whose distance to the selected set
is largest. Farthest-first is a 2-approximation to the k-center problem, and it
has the known tendency to pick outliers, which the embedding-space check makes
visible. `d2l.select_diverse` implements the traversal, `d2l.budget_subset`
truncates a selection to a supervised-token budget within one item, and the unit
of "the same amount of data" is supervised tokens, never example counts.

Quality scores proxy length, so a curated set that has been filtered for
quality is also a set of longer examples. Comparing a curated arm with a random
one would then measure length as much as curation. The length-matched control
is a random subset drawn to match the curated set's supervised-token length
histogram, checked to L1 distance 0.05 by
`d2l.length_matched_sample`. It isolates curation; answering "how much of the
gap does length explain" is the difference between the random and the
length-matched arm.

| arm | selection |
|---|---|
| R | random subset of the pool |
| R\_len | random, matched to C's length histogram |
| C | quality times complexity, farthest-first among the top 30% |
| M (optional) | C plus 3,000 decontaminated Magpie pairs from Qwen3-1.7B |

### Decontamination by Hashed n-grams <a id="instr-decontam" name="instr-decontam"></a>

Contamination is a test item that appears in the training data, and the check
covers prompts, responses, the validation split and the prompt pool against
every evaluation set. `d2l.ngram_contamination` compares hashed 8-grams of
candidate texts with those of the evaluation sets; its oracle is
`lm-evaluation-harness`'s decontamination, which must flag an identical set at
the same $n$. The detection probability under paraphrase is the number that
says how much comfort the check gives. With $L$ tokens, $n$-grams and a
token-preserving paraphrase that keeps each $n$-gram with probability $\rho$,
the expected number of surviving $n$-grams is $(L - n + 1)\rho^n$, and

$$P(\text{detect}) \approx 1 - \exp\left(-(L - n + 1)\rho^n\right).$$

With $L = 60$ and $n = 8$, the expectation is $22.8$ survivors at $\rho = 0.9$
(certain detection), $3.05$ at $\rho = 0.7$ and $0.21$ at $\rho = 0.5$ (about
19% detection). The notebook checks the curve by token-dropout paraphrases of
1,000 GSM8K training questions, within a few percentage points at
$\rho \le 0.7$, and measures false positives on the development split of [Section 18.5](02_pretrained.md#sec_lm_eval_suites). An $n$-gram filter is a useful door, not a guarantee against
paraphrase; the funnel figure shows what each stage removes.

<!-- Figure slot: fig_lm_ngram_detect: detection probability against preservation rate. -->

### Magpie and Model-Written Data <a id="instr-magpie" name="instr-magpie"></a>

Magpie's construction is one prompt: start a conversation with the assistant
template and the user header, and let the generator continue. The generator
writes a plausible user instruction and then its answer; `d2l.magpie_sample`
collects pairs this way from Qwen3-1.7B, and every pair is decontaminated like
the human data. Training on a model's own outputs narrows the distribution —
the collapse of [Section 20.5](04_data.md#sec_lm_synthetic_data) — so generated data is an optional arm M here, not the
pool, and the generator's revision and sampling parameters are stored with the
rows. The style and errors of Qwen3-1.7B are what Magpie transfers; the
evaluation must show whether they help on instruction following, and the judge
that helps decide is not the generator.

### The Kinds of Instruction Data in Detail <a id="instr-data-kinds" name="instr-data-kinds"></a>

Instruction data comes from four kinds of source, and the kind decides what
claims about it are allowed. The section's ledger of sources is the starting
point for every later choice — which sources to mix, how to weight them, what
the licence permits and what the provenance record must carry.

**Human-written mixtures** are conversations collected from people — written
for the dataset or contributed in the wild — and curated by a lab or a
community. The Tulu 3 mixture is the chapter's large example (ODC-By with some
non-commercial subsets); Dolly is CC-BY-SA; OASST1 is Apache-2.0; No Robots is
CC-BY-NC. The human sources differ in style, in length and in quality; their
licences differ in what a commercial use may do with them; and their row-level
terms are checked against the dataset-level licence. A human mixture is the
closest to the "expert demonstration" of the behaviour-cloning analysis, and
it is the most expensive per example.

**Templated data** is generated from fixed patterns: a seed of tasks, a
template for the prompt, the answer derived mechanically. Its quality is
uniform and its style is narrow; it is cheap and cannot cover the variety a
human mixture can. The section includes templated patterns in the mixtures of
the earlier section; here the kind matters as the zero-cost floor of the
provenance ledger — the generator is a program, and the licence is the
template's.

**Model-generated data** comes from a generator that writes the instruction
and the answer. Self-Instruct bootstraps from a small seed set of tasks: the
generator writes new instructions, answers them, filters by heuristics and
deduplicates, and repeats. Magpie takes a different route — the user-turn
opener `<|im_start|>user\n` is the prompt, and the generator continues, writing a plausible
user instruction and then its own answer — so it needs no seed tasks and
inherits the generator's style directly. Both are optional sources, and both
carry the generator's errors, not its knowledge.

**Hybrid data** is model-written and human-curated: a generator drafts
candidates, a filter or a person selects. The section's Mixture C (scored and
selected by a model, with a decontamination pass) is the automatic version; a
human selection of model drafts is the expensive version. The hybrid's
provenance has two entries — the generator and the selector — and the record
tracks the applicable terms for each component without assuming that one
licence automatically governs all generated or selected material.

The **provenance record** the section stores with every row is the kind's
consequence: the dataset identifier, its revision, the split, the licence and
the row-level terms, the generator model and revision and the sampling
parameters for generated rows, the scorer's and judge's identities, the seed
and the template hash. A mixture's composition is reported by source with the
counts and the licenses; a claim about "the mixture" is a claim about that
composition, not about instruction data in general. The **distribution view**
is the summary: instruction data is a distribution over (instruction, answer)
pairs, the mixture sets the distribution by its sources' weights, and the
scorer and filters reshape it. The section's question — curated against random
at the same supervised-token budget — is a question about reshaping that
distribution.

The **format** is the template of [Section 24.2](#sec_lm_sft): a source's rows are lists of messages,
the template renders them, and the mask's spans are the assistant turns. A
source whose rows have no assistant turn is not training data for the masked
objective; a source whose turns are all one-turn exchanges gives every token
in the assistant turn the same weight. The **mix** is a concatenation with
weights; the notebook's `lm-sft-mix-v0` is a sample of 40,000 conversations from
smol-smoltalk, and the curated mixture at the A7 budget becomes `lm-sft-mix-v1` with its
`val` and `prompt_pool` splits re-screened for contamination.

### Licences, Provenance and the Terms of Generated Data <a id="instr-licences" name="instr-licences"></a>

The section's licence audit is a live table read from `huggingface.co/api/datasets/<id>`, not copied from a
paper, and the distinction is the first thing it teaches. A dataset's card can
change between the paper and the read; the API's licence field is the current
one, and the notebook records the read's date. The table's rows are the
sources the section uses: smol-smoltalk Apache-2.0, the Tulu 3 mixture ODC-By
with some non-commercial subsets, UltraChat MIT, Dolly CC-BY-SA, OASST1
Apache-2.0 and No Robots CC-BY-NC.

The licences differ in what a use may do. **Apache-2.0** and **MIT** are
permissive with attribution; **CC-BY-SA** requires adaptations of licensed
material to use the same or a compatible licence, while inclusion in a
collection does not automatically relicense the other contents; **CC-BY-NC**
restricts commercial use of the licensed material;
**ODC-By** is the Open Data Commons attribution licence for databases and has
its own attribution and sharing terms. The Tulu 3 mixture's "some
non-commercial subsets" is the row-level problem: the dataset-level licence
does not settle the rows, and the notebook's audit checks row-level terms
against the dataset-level one and reports every row whose terms are stricter.
The section's table is explicit that it is not legal advice: it records what
the sources say, and a deployment's counsel reads the sources.

**Generated data's provenance** includes the generator's licence and terms,
model revision and sampling parameters; the notebook records these with each
row so users can assess the applicable terms for the generator and its outputs.
A row does not automatically inherit the model-weight licence, and the legal
status of model outputs is unsettled in several jurisdictions. The section
records provenance and cites the generator's terms without asserting that those
terms necessarily license every output. The **stricter stance**
is the chapter's switch: if a commercial use wants only the permissive
sources, the pool switches to UltraChat (MIT), and the notebook's arm list
says which arms are available under the strict stance.

The **audit's fields** are: the dataset id, revision, split, licence id from
the API, the date read, the row-level licence column's distinct values for the
rows used, the source kind, the generator id and revision for generated rows,
the sampling parameters, and the template hash. A mixture's **data card** is
the aggregate of these: per-source counts and tokens, licences, generator
revisions and the seeds. The notebook prints the data card with every
comparison table, because an arm's licence restricts what the comparison can
be used for — a non-commercial row in an arm changes what that arm's number
can support.

The **scorer and judge models' terms** are part of the record too: the
generator Qwen3-1.7B (Apache-2.0), the scorer Qwen3.5-2B and the judge
Qwen3.8-27B. They are three different models on purpose — no model grades its
own writing — and their licences and revisions are stored with the scores and
the verdicts. The **reproducibility reason** is the same: a score whose
scorer's revision is unrecorded is not reproducible, and a licence audit whose
date is unrecorded is a claim about a moving target. The section's rule is to
store the revision and the date beside every derived number.

### Rating Models, Expected Ratings and the Scorer <a id="instr-rating" name="instr-rating"></a>

Quality is scored by a small model — Qwen3.5-2B — prompted to rate an example
on a 1-to-5 scale. The scorer does not emit a digit and parse it; `d2l.llm_rating` turns
the scorer's next-token distribution into a **conditional expected rating**: it
sums the probabilities of digit tokens 1, 2, 3, 4 and 5, weighted by their
values, then divides by the total probability mass on those five tokens. When
that mass is positive, the rating lies in [1, 5], is smooth in the digits'
probabilities, and is the statistic the section uses. The check that it is
invariant to batch size to $10^{-3}$ is the check that the computation is a per-item
function of the logits and not an artifact of batching; a scorer whose rating
changes with the batch size is a scorer with a padding or attention-mask bug.

The **prompt** is fixed and recorded: the example is rendered, the rubric is
the 1-to-5 scale, and the scorer's answer is restricted to the digit tokens.
The **conditional expected rating** is read from the distribution over the
five digits at the answer position, after renormalizing their probabilities
to sum to one; the original probability mass on the five digits is the
scorer's probability of producing a valid rating token. Probability on other
tokens is not necessarily a refusal; the notebook reports that mass alongside
the rating. A
rating whose digit mass is low is a rating to distrust; the **calibration**
question — whether an expected rating of 4 means better than 3, and whether
the differences are meaningful — is the check's other half. The notebook
reports the rating's distribution, its correlation with length (the
length-proxy fact the section's length control addresses), and the agreement
between two scorer runs on a sample of items.

**Complexity** is scored the same way with its own prompt — the same digit
distribution, a different rubric — and the **selection score** is quality
times complexity. The product rewards examples that are both well-written and
demanding: a high-quality but trivial example has a moderate product, a
low-quality complex one has a small product, and the top of the product is the
high-quality complex region the curated arm keeps. The **top 30% quality
tier** is the first filter: only examples above the quality tier's threshold
are eligible for the farthest-first selection, so the diversity traversal
operates within the quality tier. The 30 percent number is the notebook's
choice, reported with the tier's rating threshold and the count.

The **scoring cost** is the T2 precompute: 80,000 conversations scored offline
in at most one hour and committed as `lm-ch07-instr-pool` with the quality, the complexity and
a 256-dimensional embedding per item. The compute is counted in the ledger;
the committed pool makes the selection arms reproducible without the scorer.
The **scorer's identity** is the provenance point: the scorer is Qwen3.5-2B,
the generator of the model-written arm is Qwen3-1.7B, the judge is Qwen3.8-27B
— three different models, so no model grades its own writing. The family
overlap (scorer and judge both Qwen) is the section's stated limit: the
conclusions rest on IFEval and GSM8K, and the judged win rate is supporting
evidence only.

The **rating's meaning** is worth a sentence of caution. An expected rating is
an ordinal score averaged with weights; it is not a probability of quality and
its scale is the prompt's. The section uses it to rank and to filter, not to
threshold at an absolute value; the top-30% tier is a rank-based choice, and
the score's absolute value is reported only as a distribution. A reader who
wants a calibrated quality probability would need a different instrument; the
section's instrument is a ranker.

### Selection, Complexity and Length Control in Detail <a id="instr-selection-math" name="instr-selection-math"></a>

The curated arm's selection is a three-stage procedure — score, tier, traverse
— and each stage has a recorded threshold. **Score** each example with the
quality rating and the complexity rating of the previous subsection, and form
the selection score quality times complexity. **Tier**: keep the top 30
percent by quality; the threshold's rating and the tier's count are reported
with the arm. **Traverse**: run farthest-first over the tier in the embedding
space (256-dimensional, from the committed pool's embedding per item) to
choose the subset, then truncate it to the supervised-token budget with `d2l.budget_subset`
within one item.

The **budget unit** is supervised tokens, never example counts. Two candidate
subsets with the same number of examples can differ by a factor in supervised
tokens because the answers' lengths differ; "the same amount of data" in the
section means the same supervised-token budget, and `d2l.budget_subset` truncates a selection
to the budget within one item by dropping the last example or keeping a prefix
of it. The arm table's three budgets — R, R_len and C at three million
supervised tokens — are the same denominator; the comparison is therefore a
comparison of which tokens, not how many.

The **length control** is the design's answer to the scorer's length proxy.
Quality scores correlate with length — a longer answer is often rated higher,
whether because it is more complete or because the rater associates length
with care — so a curated set filtered for quality is also a set of longer
examples. Comparing curated against random would then measure length as much
as curation. The **length-matched arm R_len** is a random subset drawn to
match the curated set's supervised-token length histogram, checked to L1
distance 0.05 by `d2l.length_matched_sample`: the matching draws examples at random within length
strata until the histogram's total variation distance falls below the
tolerance. R_len has the same length distribution as C and a random selection
inside it; C against R_len is the curation effect with the length held fixed,
and R against R_len is the length effect with curation absent.

The three arms therefore separate the two effects. **R against R_len**
measures the length distribution's contribution (the difference between a
random subset and a random subset made longer to match C). **C against R_len**
measures curation beyond length (the quality-complexity-diversity selection at
fixed length). **C against R** measures the total the practitioner sees, the
sum of the two. If C beats R and R_len beats R, the gain is partly length; if
C still beats R_len, the curation adds something beyond length. The notebook's
claim is stated on the C against R_len comparison (with R_len between the
two), and the length-explained share is the difference's decomposition. The
**arms** are R, R_len, C and optional M (C plus 3,000 decontaminated Magpie
pairs from Qwen3-1.7B behind a flag).

The **embedding** used for the traversal is a 256-dimensional vector per item,
from the committed pool's embedding column (from `d2l.embed_texts` of [Section 19.3](03_encoders.md#sec_lm_text_embeddings) or the
Qwen3-Embedding-0.6B model truncated to 256 dimensions). The distance is the
Euclidean distance on the normalized embeddings; the choice of embedding and
dimension is part of the arm's record. The embedding's own length correlation
is a confound the traversal inherits — longer texts are farther apart in the
embedding space if the embedding encodes topic and length together — and the
section's length-matched arm is the control on the outcome side, not on the
embedding side; the exercise asks for a length-controlled embedding.

The **statistics** of the arm comparison are the chapter's: three million
supervised tokens per arm, full fine-tuning at learning rate $10^{-5}$ with cosine
decay, packed rows of 2,048, three seeds if time allows and otherwise one seed
with three evaluation resamples. The claims are paired: C against R on IFEval
prompt-level strict outside the paired interval, R_len between the two, and
GSM8K within noise. The decontamination flag rate is zero on every arm.
Because the scorer and the judge come from one model family (Qwen3.5-2B and
Qwen3.8-27B), the conclusions rest on IFEval and GSM8K, and the 200-pair
judged win rate is supporting evidence only.

### Farthest-First, k-Center and Diversity in Detail <a id="instr-farthest" name="instr-farthest"></a>

Farthest-first traversal is the section's diversity rule, and its properties
are the reason it is used. The **k-center problem** is: given points in a
metric space and a number k, choose k centers to minimize the largest distance
from any point to its nearest center. It is NP-hard in general; the greedy
farthest-first traversal is a 2-approximation — its radius is at most twice
the optimal radius — and the proof is short.

The **argument** is the packing one: let OPT be the radius of the optimal
k-center solution. When the greedy has chosen k centers, consider the last
point added; its distance to the previously selected set was the largest
available, so the k selected points are pairwise at a distance at least that
value (the last point's distance to the set is the minimum over the earlier
points). If the last distance were more than 2 OPT, the k + 1 points — the k
selected plus the next farthest — would be pairwise more than 2 OPT apart,
which is impossible because the optimal k centers' balls of radius OPT cover
all points and each ball contains at most one point of a 2 OPT-separated set.
Hence the greedy's radius is at most 2 OPT. The **bound is tight**: a small
instance makes the greedy pick an outlier and achieve close to twice the
optimum; the exercise constructs one.

The **outlier tendency** is the 2-approximation's price. The farthest point
from the selected set is often an isolated point — an outlier — so the greedy
spends a center on it and the k-center radius it minimizes is the outlier's
distance. In an instruction mixture the outliers are unusual instructions
(very long, very short, garbled, off-domain), and selecting them into the
curated set is the risk the embedding-space check makes visible: the notebook
reports the selected points' distance to their nearest neighbors and the
outlier fraction, and the exercise's cluster-count sweep is the alternative
diversity rule (k-means clusters with a cap per cluster). The exercise's
construction asks for a small example where farthest-first picks an outlier —
the tight instance's proof.

The **implementation** is `d2l.select_diverse`: it starts from a medoid or an arbitrary point
(the notebook's choice is recorded), computes each point's distance to the
selected set, adds the maximum, and repeats until the budget is reached. The
check is the 12-point exhaustive search: the farthest-first radius equals the
exhaustive optimum on the small instance to machine precision. The
**distance** is the Euclidean distance on the normalized 256-d embeddings; the
**tie-breaking** is by index, and the **starting point** is the medoid when
the notebook's default is used, which removes the arbitrary first choice's
variability across seeds.

**Other diversity rules** are worth naming. Clustering (k-means with a cap per
cluster) picks a balanced set without the outlier tendency and without the
2-approximation's guarantee; a determinantal point process samples a diverse
set with a probability model; facility location maximizes a submodular
coverage. The section uses farthest-first because its guarantee is simple and
its implementation is short; the exercise's cluster-count sweep and the open
question of a length-controlled embedding are the alternatives' places in the
section.

### Decontamination, n-Grams and Paraphrase Detection in Detail <a id="instr-decontam-math" name="instr-decontam-math"></a>

Contamination is a test item that appears in the training data, and the check
covers prompts, responses, the validation split and the prompt pool against
every evaluation set. `d2l.ngram_contamination` compares hashed 8-grams of the candidate texts with
those of the evaluation sets; its oracle is `lm-evaluation-harness`'s decontamination, which must
flag an identical set at the same n. The **hash** is a 64-bit rolling hash of
each 8-gram; collisions among a million n-grams are negligible at that width,
and a collision would be a false positive the notebook's false-positive check
would see.

The **detection probability under paraphrase** is the number that says how
much comfort the check gives. With L tokens, n-grams and a token-preserving
paraphrase that keeps each n-gram with probability ρ, the expected number of
surviving n-grams is $(L - n + 1)\rho^n$, and the detection probability — at least one
surviving n-gram — is

$$P(\text{detect}) \approx 1 - \exp\left(-(L - n + 1)\rho^n\right).$$

With L = 60 and n = 8 the expectation is 22.8 survivors at ρ = 0.9 (certain
detection), 3.05 at ρ = 0.7 (P = 0.953) and 0.21 at ρ = 0.5 (P ≈ 0.19, the
text's 19 percent). The exponent n is the filter's memory: a single token
change breaks n n-grams, so the survival falls geometrically with n. The
notebook checks the curve by token-dropout paraphrases of 1,000 GSM8K training
questions, within a few percentage points at ρ ≤ 0.7, and measures false
positives on the development split of [Section 18.5](02_pretrained.md#sec_lm_eval_suites).

The **false positives** come from benign overlap: common phrases, boilerplate
instructions, quoted passages. The n = 8 choice trades them against the
paraphrase sensitivity: a smaller n flags more overlaps, a larger n detects
less. The **planted check** is the calibration: a planted 8-gram in 3 of 1,000
texts is found with zero false positives on a shuffled control — the detector
finds exactly the three planted texts and none of the control — and the
check's margin is the zero false positives. The **oracle** check is `lm-evaluation-harness`'s
decontamination flagging the identical set at the same n.

**Deduplication** is the neighbouring filter: near-duplicate rows in the pool
are removed by `d2l.near_dedup` of [Section 20.3](04_data.md#sec_lm_dedup) before the selection; a duplicate is not a test leak
but inflates the mixture with repeated text. The **funnel figure** shows the
selection's stages: the 80,000-conversation pool, the decontaminated set, the
deduplicated set, the top 30 percent quality tier and the farthest-first
selection; each stage's count and removal fraction is reported. **What the
filter is not** is the section's sentence: an n-gram filter is a useful door,
not a guarantee against paraphrase. A model-generated paraphrase of a test
item can survive every n-gram check; the evaluation's own contamination flag
and the prompt pool's re-screening are the other doors, and none of them is a
proof.

### Magpie, Self-Instruct and Model-Written Data in Detail <a id="instr-magpie-detail" name="instr-magpie-detail"></a>

**Magpie's construction** is one prompt. The generator is given the assistant
template's user-turn opener — `<|im_start|>user\n` — and nothing else; the model continues,
writing a plausible user instruction and then its own answer. The continuation
is parsed into a pair: the text up to the assistant marker is the instruction,
the text after it is the answer. `d2l.magpie_sample` collects pairs this way from Qwen3-1.7B,
with the sampling parameters stored with the rows; every pair is
decontaminated like the human data. Magpie needs no seed tasks and no task
list, which is its appeal: the generator supplies the instruction's
distribution from its own prior, so the data's topics, styles and lengths are
the generator's. The flip side is the same fact: the generator's errors, its
refusals and its biases are the data's.

**Self-Instruct** is the seed-based alternative. A small seed set of tasks — a
few dozen instructions and demonstrations — is shown to the generator, which
writes new instructions, answers them, and the results are filtered by
heuristics (length, keyword overlap with the seeds, deduplication against the
existing set) before being added to the pool for the next round. The bootstrap
is iterative: the seed set grows as the generator's outputs survive the
filters. Self-Instruct's style is anchored to the seeds; Magpie's is the
generator's unanchored prior. The section uses Magpie for the optional arm M
because it needs no seed design and its prompt is the template's own opener —
and because the arm's claim is about the model's own writing, which Magpie
isolates.

The **filtering** of generated pairs is the same instrument as the human
data's: decontamination by hashed 8-grams, near-duplication removal, and the
rating scores when the pair is scored. The notebook's arm M is C plus 3,000
decontaminated Magpie pairs from Qwen3-1.7B behind a flag: the arm is
optional, the count 3,000 is fixed, and the pairs are decontaminated before
they are added. The **provenance** of the generated rows is the generator's
revision and sampling parameters, stored with the rows; the **licence** is the
generator's terms, stored too. The **judge** for the win rate is Qwen3.8-27B,
a different model from the generator Qwen3-1.7B and the scorer Qwen3.5-2B; the
family overlap between the scorer and the judge is why the judged win rate is
supporting evidence only.

The **style transfer** is the arm's known risk: training on a model's own
outputs narrows the distribution — longer answers, the generator's phrasing,
the generator's refusal patterns — and the evaluation must show whether the
narrowing helps on instruction following. The notebook's evaluation is IFEval
prompt-level strict, GSM8K and the judged win rate; the arm M's claim is the
same three metrics as C, with the 3,000 pairs' effect reported. **Magpie for
other models** would be the same prompt with the target model's template; the
opener's marker is template-specific and the section's template is Qwen3's.

### Synthetic Data, Collapse and the Model's Own Output <a id="instr-collapse" name="instr-collapse"></a>

**Synthetic data** is data a model has written. It is cheap, plentiful and
unavoidably shaped by its generator; its use is the section's optional arm and
the literature's active question.

The **collapse** result is the warning. Training a model on its own outputs
across generations narrows the distribution: the tails are lost first, and the
model's outputs become more alike generation over generation. The mechanism is
simple — the generator's mode is sampled more often than the tails, the model
trained on those samples learns the mode more strongly, and the next
generation's mode is stronger still; the parts of the distribution the
generator under-represents are never learned because they never appear in the
data. [Section 20.5](04_data.md#sec_lm_synthetic_data) develops the argument for pretraining data; the instruction
setting's version is the same with a different consequence: a model trained on
its own instruction-answer pairs inherits the generator's style and its
errors, not the generator's knowledge, because the answers are the generator's
own samples from what it knows.

The **mitigations** the section names are: mix human data (the arm M's 3,000
pairs are added to C, not to an empty pool), filter with an external scorer or
judge (the scorer and judge are different models), diversify with the
farthest-first traversal, and refresh the generator's samples. The **claim's
scope** is the arm M's optional status: the section does not claim synthetic
data helps or hurts in general; it claims the arm's three metrics on the
notebook's mixture, with the 3,000 pairs' effect inside its interval. A
negative result for the arm is a result the notebook reports.

The **model self-improvement** view is the constructive side: a model's own
correct outputs can be kept (rejection sampling, [Section 26.3](10_reasoning.md#sec_lm_reasoning_training)), its reasoning distilled
into it ([Section 26.2](10_reasoning.md#sec_lm_onpolicy_distillation)), and the self-written data filtered by a verifier. The
instruction data of this section is the pre-reward version: no verifier, a
scorer for quality and a judge for a win rate. The **verifier's absence** is
the difference between the two settings, and the reason this section's
evaluation rests on IFEval and GSM8K rather than on a reward.

### Worked Cases: Ratings, Detection and Length by Numbers <a id="instr-worked" name="instr-worked"></a>

**The expected rating.** With digit probabilities (0.05, 0.10, 0.20, 0.40,
0.25) over the digits 1 to 5, the expected rating is 1×0.05 + 2×0.10 + 3×0.20
+ 4×0.40 + 5×0.25 = 0.05 + 0.20 + 0.60 + 1.60 + 1.25 = 3.70. The digit mass is
the sum, 1.00; if the scorer puts 0.2 of its mass on other tokens while
preserving the relative probabilities of the five digits, their mass becomes
0.8 and the conditional expected rating remains 3.70. The unnormalized
weighted sum becomes 2.96, while the digit mass is reported separately as
the probability assigned to valid rating tokens. A rating at the extreme of the
scale is a distribution concentrated on 1 or on 5; the expected rating's
smoothness is why the section uses it rather than the mode.

**The detection curve.** The table for L = 60, n = 8, (L − n + 1) = 53: ρ =
0.9 gives 53 × 0.43 = 22.8 expected survivors and detection 1 − e^{−22.8} ≈ 1;
ρ = 0.7 gives 53 × 0.0576 = 3.05 and detection 1 − e^{−3.05} = 0.953; ρ = 0.5
gives 53 × 0.0039 = 0.207 and detection 0.187, the text's 19 percent. At n = 4
the same ρ = 0.5 gives 53 × 0.0625 = 3.3 survivors and detection 0.96; at n =
12 it gives 49 × 0.000244 = 0.012 and detection 0.012. The exponent n sets the
filter's memory: raising n from 8 to 12 collapses the detection at ρ = 0.5
from 19 percent to 1 percent.

**The length matching.** The tolerance is L1 distance 0.05 between the curated
and matched histograms, which is a total variation distance of 0.025: the
matched sample's distribution is within 2.5 percentage points of the curated
one in total variation. The check is the L1 distance of the two
supervised-token histograms after the matching, reported with the sample.

**The budget truncation.** `d2l.budget_subset` truncates the selection to the supervised-token
budget within one item: if the selection's running total is 2,999,400 tokens
and the budget is 3,000,000, the next example is kept if it fits or a prefix
of it fills the remainder, and the truncation differs from the budget by at
most one example's supervised tokens.

**The farthest-first check.** On 12 points the farthest-first radius equals
the exhaustive search optimum; the radius is the largest distance from a point
to its nearest selected center. On the 80,000-item pool's top-30-percent tier
(24,000 candidates) the traversal's first point is the medoid; the selected
set's size is the budget's example count; and the outlier report is the
distance of each selected point to its nearest neighbor among the unselected
points.

**The arms' tokens.** Three million supervised tokens per arm, full
fine-tuning at learning rate $10^{-5}$, packed rows of 2,048, cosine decay, three
seeds if time allows and otherwise one seed with three evaluation resamples.
The judged win rate is over 200 pairs; the IFEval comparison is prompt-level
strict; GSM8K is 200 items for retention.

### Evaluation Protocol and Statistics for Instruction Data <a id="instr-eval-protocol" name="instr-eval-protocol"></a>

The notebook's protocol is the chapter's four-field discipline at the data
question. **Student and recipe.** The student is Qwen3-0.6B-Base with the [Section 24.2](#sec_lm_sft)
recipe; the pool is the 80,000 conversations from smol-smoltalk, scored
offline in a T2 precompute of at most one hour and committed as `lm-ch07-instr-pool` with the
quality, the complexity and a 256-dimensional embedding per item. The arms are
R (random), R_len (random, length-matched) and C (quality times complexity,
farthest-first among the top 30 percent), at a budget of three million
supervised tokens, full fine-tuning at learning rate $10^{-5}$, cosine decay, packed
rows of 2,048, with three seeds if time allows and otherwise one seed with
three evaluation resamples; the optional arm M adds 3,000 decontaminated
Magpie pairs from Qwen3-1.7B behind a flag.

**The checks** are exact where they can be. A planted 8-gram in 3 of 1,000
texts is found with zero false positives on a shuffled control; `llm_rating` lies in
[1, 5] and is batch-size invariant to $10^{-3}$; the farthest-first radius matches
exhaustive search on 12 points; `budget_subset` is within one item of the budget; the
length-matched histogram is within L1 distance 0.05 of the curated one; the
same seed produces byte-identical manifests; and `lm-evaluation-harness`'s decontamination flags
the identical set at the same n. A reader reproducing the section runs the
checks first — they are pure functions and fail fast — then the selection fit
on the committed pool, then the three arms.

**The claims** that survive the noise are: C beats R on instruction following
(IFEval prompt-level strict) outside the paired interval; R_len sits between
the two; GSM8K is within noise; and the decontamination flag rate is zero on
every arm. Because the scorer and the judge come from one model family
(Qwen3.5-2B and Qwen3.8-27B), the conclusions rest on IFEval and GSM8K, and
the 200-pair judged win rate is reported as supporting evidence only. The
**reused pieces** are `d2l.near_dedup` ([Section 20.3](04_data.md#sec_lm_dedup)), `d2l.embed_texts` ([Section 19.3](03_encoders.md#sec_lm_text_embeddings)) or the Qwen3-Embedding-0.6B model
truncated to 256 dimensions, `d2l.judge_pairwise` and `d2l.paired_bootstrap`. The curated mixture at the A7 budget
becomes `lm-sft-mix-v1`, with its `val` and `prompt_pool` splits re-screened for contamination.

**The run tiers** are the chapter's: three runs of at most four minutes and a
two-minute selection fit at T1; the pool scoring is the committed T2
precompute, with a fallback pool of 30,000; and the judge is Qwen3.8-27B in
RedHat's W4A16 build on one whole 24 GB card. The **evaluation resamples** are
the one-seed case's substitute for seeds: with one training seed the three
evaluation resamples quantify the evaluation noise but not the training noise,
and the notebook says which it reports. The **win rate** is the 200-pair
judged comparison of the arms' answers; it is supporting evidence because the
judge shares the scorer's family, not because the pairs are few.

**The reporting fields** are the data card, the arm table with the supervised
token budgets, the three evaluation metrics (IFEval prompt-level strict,
GSM8K, the judged win rate), the decontamination flag rate, the length
histograms, the tier's threshold and count, and the seed or resample rule. A
field missing from the table is a field the claim cannot rely on.

### Related Methods and Contrasts <a id="instr-relations" name="instr-relations"></a>

The section's question is a data question, and its neighbours are the other
data chapters and the other training objectives.

**Against the SFT recipe ([Section 24.2](#sec_lm_sft)).** The recipe is identical across the arms —
the template, the mask, the loss normalization and the packing of Section 24.2
— and the arms differ only in which examples the three-million-token budget
buys. The section's design is the controlled comparison: one recipe, one
budget, three selections. A reader who changes the recipe must re-establish
the arm differences; the comparison is at the fixed recipe.

**Against pretraining data ([Section 20.3](04_data.md#sec_lm_dedup), [Section 20.5](04_data.md#sec_lm_synthetic_data)).** The pretraining chapters'
deduplication and synthetic-data results are the section's reused pieces: `d2l.near_dedup`
filters the pool, the collapse argument governs the Magpie arm, and the n-gram
decontamination is the pretraining-data check applied to instruction data. The
difference is the scale and the target: pretraining data is measured in
trillions of tokens; this section's pool is 80,000 conversations and its
budget is three million supervised tokens.

**Against the RL chapters.** Preference data and reward models are [Chapter 25](09_rl.md#chap_lm_rl);
instruction data is demonstrations. A model-written instruction pair is the
sample-based distillation of its generator, and the rejection-sampling SFT of
[Section 26.3](10_reasoning.md#sec_lm_reasoning_training) is the verifier-filtered version of the same idea. The section's scorer
plays the role the verifier plays there; the scorer's family overlap with the
judge is the difference between a reward and a rating.

**Against evaluation ([Section 18.5](02_pretrained.md#sec_lm_eval_suites)).** The decontamination check is a check against the
evaluation sets: its oracle is the harness's own decontamination, and its
false positives are measured on the development split. The evaluation metrics
themselves — IFEval prompt-level strict and GSM8K — are the suite the section
uses, and the win rate is the judge's pairwise comparison.

**Against prompt engineering and retrieval.** The section's instruction data
is what a prompt with examples is replaced by: a prompt cannot teach the model
a task-mapping error, and a curated demonstration set can. The section's
comparison is inside the fine-tuning regime; the prompt-only baseline is the
base model's zero-shot score, not an arm.

### Limits of the Evidence <a id="instr-limits" name="instr-limits"></a>

The section's evidence is one pool, one student and one recipe.

**The pool.** The 80,000 conversations come from one source family
(smol-smoltalk); the curated selection's gain is measured on it, and the
fallback pool of 30,000 is the smaller instance. A different pool's quality
distribution and length correlation could give a different curated gain; the
length-matched arm's control is on this pool's histogram.

**The student and the budget.** Qwen3-0.6B-Base at three million supervised
tokens is a small run; the student's capacity and the budget's size bound how
much a better selection can show. The three seeds are "if time allows,
otherwise one seed with three evaluation resamples": the one-seed case's
intervals quantify evaluation noise only, and the notebook says which it
reports.

**The scorer and the judge.** Qwen3.5-2B scores and Qwen3.8-27B judges; both
are Qwen models, and the strong claims rest on IFEval and GSM8K, with the
200-pair judged win rate supporting evidence only. A judge from another family
would test the family-overlap concern; the section does not run one.

**The decontamination.** The n-gram filter is a useful door, not a guarantee:
its detection probability at ρ = 0.5 is 19 percent, and a paraphrase that
survives the filter is contamination the notebook's flag rate cannot see. The
planted check and the harness oracle bound the filter's errors on the cases
they test; they do not bound the paraphrase case.

**The rating.** The expected rating is ordinal and prompt-dependent; the top
30 percent tier is a rank-based choice, and its threshold and count are
reported. A different scorer or prompt would change the tier, and the arm
comparison is at this tier's selection.

**The licences.** The audit is a live read with a date and is not legal
advice; the row-level terms of the Tulu 3 mixture's non-commercial subsets and
the unsettled status of model outputs are the reader's counsel's question. The
stricter stance's switch to UltraChat is the section's stated alternative.

**The Magpie arm.** The 3,000-pair arm M is optional and behind a flag; the
section's claims about model-written data are the arm's three metrics on this
mixture, not a general statement about synthetic data.

### Open Questions: Instruction Data <a id="instr-open" name="instr-open"></a>

The section's evidence answers a narrow question — curated against random at
one budget on one pool — and leaves the larger ones open.

The first is the **quality scorer's validity**. The expected rating is a
prompt-dependent ordinal score from a small model, and its correlation with
length is the section's own warning. Whether a scorer from a different family,
a larger scorer or a panel of scorers would select a better subset, and
whether the selection's gain is stable across scorers, is not tested here; the
exercise's cluster and source-stratified variants are the shape of the
follow-up.

The second is the **length question**. The length-matched arm controls for the
length histogram's effect on the outcome, but not for the embedding's length
correlation or for the scorer's length proxy in the selection. A
length-controlled embedding and a length-debiased scorer would make the
"curation beyond length" statement cleaner; the section's decomposition is the
first step.

The third is the **mixture's composition**. The pool is one source family; the
section's mixture is the curated subset of it. A mixture across sources — with
per-source weights, licences and styles — and the question of which source
contributes what at the margin, is the next section's mixture-level question
and the chapter's `lm-sft-mix-v1` pointer. The source-stratified variant of C is the
exercise's first look.

The fourth is **synthetic data and collapse**. The Magpie arm is 3,000 pairs
added to a human selection, not a replacement; whether a larger model-written
share helps, hurts or collapses, and what the mixture ratio should be, is
open. The collapse result says the tails are lost; the instruction setting's
tails are the rare tasks and styles, and measuring them needs a task taxonomy
the section's evaluation does not have.

The fifth is the **decontamination beyond n-grams**. Paraphrase, translation
and re-rendering defeat the n-gram filter; a semantic duplicate detector or an
embedding-based check is the natural alternative, with its own false-positive
problem. The section's flag rate is zero on its arms and its detection curve
is the honest statement of the filter's reach; the stronger detector is open.

The sixth is the **verifier's absence**. This section's data has a scorer and
a judge, not a verifier; the RLVR chapters' data has an exact checker for the
verifiable tasks. Whether the curated instruction data's selection should be
by verifier where a verifier exists, and whether the curated-then-RL pipeline
beats RL alone at the same budget, is the bridge to the reasoning sections.

### A Checklist for Building an Instruction Mixture <a id="instr-checklist" name="instr-checklist"></a>

A reader building an instruction mixture can use the section's protocol as a
checklist.

1. **List the sources with their kind and licence.** Human, templated,
   model-generated or hybrid; read the licence from the Hub API with the date;
   check the row-level terms against the dataset-level licence; store the
   generator's revision and sampling parameters for generated rows.
2. **Store the provenance with the rows.** Dataset id, revision, split,
   licence, generator, scorer, judge, seed, template hash; the data card is
   the aggregate.
3. **Score offline and commit the scored pool.** Quality and complexity by the
   conditional expected rating (in [1, 5] when digit mass is positive, batch-size
   invariant to $10^{-3}$), the embedding per
   item, the scorer's identity; commit `lm-ch07-instr-pool`.
4. **Deduplicate and decontaminate before selection.** Near-duplicate removal
   (`d2l.near_dedup`), hashed 8-grams against every evaluation set, the planted-8-gram
   check (3 of 1,000, zero false positives) and the harness oracle; re-screen
   the validation split and the prompt pool.
5. **Fix the budget unit.** Supervised tokens, not example counts, within one
   item via `d2l.budget_subset`; the same budget for every arm.
6. **Run the three selection arms.** R random, R_len random length-matched (L1
   distance 0.05), C quality times complexity and farthest-first among the top
   30 percent; optional M adds 3,000 decontaminated Magpie pairs.
7. **Keep the recipe fixed.** The Section 24.2 template, mask, loss
   normalization and packing; three million supervised tokens per arm,
   learning rate $10^{-5}$, cosine decay, packed rows of 2,048.
8. **Report the decomposition.** C against R_len (curation beyond length), R
   against R_len (length), C against R (the total); the pairs with paired
   intervals.
9. **State the limit of the judge.** The 200-pair judged win rate is
   supporting evidence when the scorer and the judge share a family; the
   strong claims rest on IFEval and GSM8K.
10. **Carry the licences into the report.** The data card goes with every
    comparison table; the strict stance switches the pool to UltraChat.

### What the Section Establishes <a id="instr-closing" name="instr-closing"></a>

The section's exact content is a selection procedure and a detection
calculation. Instruction data comes from four kinds of source — human,
templated, model-generated and hybrid — and the licence audit reads the Hub
API live and records the date, the generator's terms and the row-level terms.
Quality and complexity are conditional expected ratings over the five digit
tokens of a small scorer's next-token distribution, renormalized to digit mass
and in [1, 5] when that mass is positive;
selection keeps the top 30 percent quality tier and traverses it by
farthest-first, a 2-approximation to k-center with an outlier tendency that
the embedding-space check makes visible. The budget unit is supervised tokens,
and the length-matched arm R_len controls for the quality-length correlation
to L1 distance 0.05: C against R_len is curation beyond length, R against
R_len is length. The decontamination filter's detection probability under
paraphrase is $1 - \exp(-(L - n + 1)\rho^n)$, about 19 percent at L = 60, n = 8, ρ = 0.5 and certain at ρ
= 0.9; it is a useful door, not a guarantee. Magpie writes pairs by letting
the generator continue the user-turn opener, and the model-generated arm is
optional behind a flag.

The notebook compares R, R_len and C at three million supervised tokens and
finds C ahead on IFEval prompt-level strict with R_len between and GSM8K
within noise; the decontamination flag rate is zero on every arm; the scorer
and judge sharing a family keeps the strong claims on IFEval and GSM8K. The
curated mixture becomes `lm-sft-mix-v1`. The reader who wants the larger claim — that
curation beats scale — should read the arm difference as the quantification at
this pool, this student and this budget, with the length-matched arm saying
how much of it is length and the detection curve saying how much of the
evaluation the filter can protect.

### The Selection Funnel, Stage by Stage <a id="instr-funnel" name="instr-funnel"></a>

The funnel figure is the section's picture of the selection: each stage
removes a fraction of the pool, and the figure's widths are the fractions. The
stages, in order, are the pool, the decontaminated set, the deduplicated set,
the top-30-percent quality tier and the farthest-first selection.

The **pool** is the 80,000 conversations from smol-smoltalk, each scored with
the quality and complexity ratings and embedded as a 256-dimensional vector.
The pool's size is the funnel's top; the T2 precompute's one-hour ceiling is
the reason the pool is 80,000 and not a million.

The **decontaminated set** is the pool after `d2l.ngram_contamination` against every evaluation set
(IFEval, GSM8K and the other suites of the chapter): the hashed 8-grams of the
prompts and the responses are compared with the evaluation sets' 8-grams, and
any item sharing an 8-gram is removed or flagged. The stage's removal fraction
is reported; the flag rate is zero on the final arms because the contaminated
items are removed before selection.

The **deduplicated set** is the decontaminated set after `d2l.near_dedup` of [Section 20.3](04_data.md#sec_lm_dedup):
near-duplicate conversations are collapses of the same instruction, and
removing them prevents the selection from spending its budget on copies. The
deduplication's threshold and the removed fraction are the stage's numbers.

The **top-30-percent quality tier** is the deduplicated set's highest-rated 30
percent: the quality rating's threshold is reported with the tier's count, and
the tier is the region the farthest-first traversal operates in. The tier's
size is 30 percent of the deduplicated set by construction; the rating's
threshold is the number a reader would use to reproduce it.

The **farthest-first selection** is the final stage: the traversal over the
tier's embeddings chooses the subset, and `d2l.budget_subset` truncates it to the
three-million-supervised-token budget within one item. The stage's output is
the curated arm C. The **arm M** adds 3,000 decontaminated Magpie pairs on top
of C behind a flag, and the arm's funnel is the same with the generated pairs
added after the traversal.

The **funnel's reading** is the removal fraction at each stage: a stage that
removes a large fraction is a stage that changes the mixture's distribution
substantially. The decontamination's removal is the evaluation-set overlap;
the deduplication's is the pool's redundancy; the tier's is the rating's low
tail; the traversal's is the budget. A reader comparing two pools should
compare their funnels stage by stage, because a pool with more redundancy
removes more at the dedup stage and its final count is smaller for a reason
unrelated to quality.

The **length control's funnel** is a parallel stage on the random arm: R_len
is drawn from the decontaminated, deduplicated pool (not the tier), matched to
C's supervised-token length histogram. The funnel figure's R_len row is
therefore not a path through the same stages; it is the control constructed on
the side. The arm table reports the four arms' counts, token totals and
histogram distances in one place.

### An Annotated Example: Scoring and Selecting a Small Pool <a id="instr-example" name="instr-example"></a>

A toy pool makes the procedure's arithmetic visible. Take eight conversations
with quality ratings and complexity ratings in [1, 5] and lengths in tokens:

| id | quality | complexity | length | score = q × c |
|---|---|---|---|---|
| 1 | 4.2 | 3.0 | 120 | 12.6 |
| 2 | 3.8 | 4.0 | 200 | 15.2 |
| 3 | 4.8 | 2.0 | 90 | 9.6 |
| 4 | 4.0 | 4.5 | 300 | 18.0 |
| 5 | 2.5 | 5.0 | 400 | 12.5 |
| 6 | 4.6 | 3.5 | 150 | 16.1 |
| 7 | 3.0 | 2.5 | 110 | 7.5 |
| 8 | 4.4 | 4.0 | 260 | 17.6 |

The **top-30-percent tier** by quality: 30 percent of 8 is 2.4, so the tier is
the top two (or the top three rounding up — the notebook's rule is stated with
the tier's count); the top two are ids 3 (4.8) and 6 (4.6), and rounding up
adds id 8 (4.4). The example uses the top three: ids 3, 6 and 8. The
**selection score** quality times complexity orders them 17.6 (id 8), 16.1 (id
6) and 9.6 (id 3); the traversal over the tier would pick by the embeddings,
which the toy does not give, so the example uses the score's order as its
stand-in. The **budget** of 300 supervised tokens takes id 8 (260 tokens) and
then a 40-token prefix of id 6, or stops at 260: `d2l.budget_subset` truncates within one
item, so the total is 300 (or 260 if no prefix is kept). The example's
arithmetic: the tier is a rank choice, the budget is a token sum, and the
traversal is the piece the toy leaves out.

The **length-matched arm** for the toy: the curated set's lengths are 260 (and
the 40-token prefix); a random subset of the same size with the same histogram
would need lengths near those values, and with eight items the matching is
exact or fails the L1 0.05 tolerance; the example shows why the control needs
a pool large enough to find the matching lengths.

The **detection arithmetic** on a 60-token item with n = 8 and ρ = 0.5: 53
8-grams, 0.207 expected survivors, 19 percent detection; the same item at ρ =
0.9: 22.8 expected survivors, certain detection. The example's message is the
section's: the filter's power is a function of the paraphrase's preservation
rate, and the same text can be caught or missed depending on the paraphrase,
not the item.

### The Data Card in Practice <a id="instr-datacard" name="instr-datacard"></a>

The data card is the mixture's provenance in one table, and the section's rule
is that it travels with every comparison. The card's fields are: the mixture's
name and version; per-source counts, supervised tokens and licence ids; the
generator's id, revision and sampling parameters for generated rows; the
scorer's and judge's ids; the template hash; the seed; the split names; and
the decontamination's evaluation-set list and date.

The **version names** are the runtime's: `lm-sft-mix-v0` is the 40,000 conversation sample
of [Section 24.2](#sec_lm_sft); `lm-sft-mix-v1` is the curated mixture at the A7 budget with its `val` and `prompt_pool`
splits re-screened for contamination. A run's log names the version and the
card names the sources; a mixture's change is a version bump, and a comparison
across versions is a comparison of mixtures.

The **licence columns** make the card's use restrictions visible: an arm that
includes a CC-BY-NC row cannot support a commercial-use claim, and the card
says so. The **strict stance** is the card's filter: the pool switches to
UltraChat (MIT) and the arm list says which arms are available under the
strict stance. The card's **date** is the licence read's date; a later read
might differ, and a reader can re-read the API.

The **card's use** in a report is to state the licence and provenance beside
every table, as the chapter's tables do. A number without its card is a number
whose terms are unknown; a card without its date is a claim about a moving
target. The notebook's `tab_lm_instr_card` is the machine-readable version, and the
assignment's mixture names are the ones the later sections' runs expect.

### Notation for This Section <a id="instr-notation" name="instr-notation"></a>

The section's symbols are the detection formula's and the rating's. L is the
item's token length, n the n-gram length (8 in the filter), ρ the
token-preserving paraphrase's retention probability, and the expected
survivors $(L - n + 1)\rho^n$; P(detect) is the detection probability $1 - \exp(-(L - n + 1)\rho^n)$. The expected rating is the sum over the five digit tokens of digit value times
probability, divided by the sum of the five probabilities; it is in [1, 5]
when the digit mass is positive. The digit mass is reported separately.
The selection score is quality times complexity; the top 30 percent tier is by
quality; k is the number of centers in the k-center problem and OPT its
optimal radius; the 2-approximation is farthest-first's radius over OPT.

The arm names are R, R_len, C and M; the budget is three million supervised
tokens; the length-matching tolerance is L1 distance 0.05; the embeddings are
256-dimensional. The mixture names are `lm-sft-mix-v0` and `lm-sft-mix-v1`; the committed pool is `lm-ch07-instr-pool`.
A table that reports an arm's accuracy without its budget unit, or a detection
rate without n and ρ, is ambiguous in the way the notation note exists to
prevent.

The committed tables carry the symbols in their headers: the arm table names
the budget unit and the token total, the detection figure names n and ρ and
the evaluation sets, the funnel names each stage's count, and the data card
names the licences and the versions. A reader copying a number from the
chapter should copy its header with it; the same accuracy at a different
budget unit is a different comparison, and the same detection rate at a
different n is a different filter. The notebook's table-printing function
refuses a column without its unit for the same reason, and the assignment's
report template copies the headers from the committed tables rather than
retyping them. A report that retypes a header can mislabel a column, and the
unit check is the cheapest guard against quoting an accuracy for the wrong
budget or a detection rate for the wrong filter. The section's numbers are
small and the traps are the units: a budget in examples instead of tokens, a
detection rate without its n, an accuracy without its metric. The committed
tables avoid all three, and a reader who keeps the headers keeps the units.

### Source-by-Source: What Each Mixture Contributes <a id="instr-sources-detail" name="instr-sources-detail"></a>

The audit table lists the sources; the mixture's composition is the choice of
which of them the three-million-token budget buys, and the sources contribute
different things.

**smol-smoltalk** is the chapter's v0 pool and the section's
80,000-conversation source, Apache-2.0: a curated collection of conversations
assembled for instruction tuning, with the licence permissive enough for the
chapter's use. It is the one source the notebook's arms draw from; the curated
arm C is a subset of it, and `lm-sft-mix-v0` is its 40,000-conversation sample.

**The Tulu 3 mixture** is the audit's large mix: ODC-By with some
non-commercial subsets. Its role in the table is the row-level licence lesson
— a mixture's dataset-level licence can be looser than its rows' terms, and
the audit checks the rows. The section does not draw its arms from it; the mix
is the example of a source whose use is a licence question, not a training
choice.

**UltraChat** is the MIT-licensed dialogue set, a model-generated conversation
collection; the section names it as the **strict stance's switch**, the pool a
commercial use can draw from when the permissive subset is wanted. Its rows'
generator is not the section's generator, and the strict stance's arm list
reads that from the data card.

**Dolly** (CC-BY-SA) and **OASST1** (Apache-2.0) are human-written instruction
sources: Dolly's rows are a small human instruction set, OASST1 is a
crowdsourced, multi-turn, multilingual conversation tree with message-level
quality ratings. **No Robots** (CC-BY-NC) is a human-written instruction set
whose licence forbids commercial use: the row-level constraint the audit
surfaces. **OASST1's** message-level ratings are the human-rating analogue of
the section's model ratings; a mixture that includes OASST1 inherits the human
raters' quality signal.

The **contributions** are the sources' signatures: human sources carry natural
styles and the humans' errors; model-generated sources carry the generator's
style and its errors; multi-turn sources carry the turn structure the mask
handles; single-turn sources carry the many-instruction variety. A mixture's
**weights** set how much of each the budget buys, and the section's pool is
one source's — the per-source weights are the next mixture's question. The
**answer's lengths** differ by source; the length-matched arm's control is on
the pool's histogram, and a cross-source mixture would need the control per
source.

The **reading of the audit table** is therefore two questions: what does the
source contribute (the kind and its signature), and what does the licence
permit (the terms and the row-level check). A source that contributes but is
non-commercial is the strict stance's excluded row; a source that is
commercially fine but model-generated is the strict stance's UltraChat. The
section's table records both columns and the reader's choice is a use
question, not a quality question.

### Costs, Budgets and the Precompute Ledger <a id="instr-costs" name="instr-costs"></a>

The section's costs are a one-hour precompute and minutes of training per arm,
and the ledger that predicts them is worth writing down.

The **pool precompute** is the T2 job: 80,000 conversations scored offline in
at most one hour. Its operations are the quality rating, the complexity rating
and the 256-dimensional embedding per item; the scorer is Qwen3.5-2B, and the
embedding model is the 256-dimensional projection of the embedding model of
[Section 19.3](03_encoders.md#sec_lm_text_embeddings) or Qwen3-Embedding-0.6B truncated to 256 dimensions. The **storage** is
the committed `lm-ch07-instr-pool`: per item the quality, the complexity and the 256-d
embedding; 80,000 × 256 floats at 4 bytes is about 82 MB before compression,
beside the source texts. The commit is what makes the selection arms runnable
on CPU without the scorer.

The **selection fit** is a two-minute CPU job: the top-30-percent tier, the
farthest-first traversal over the tier's embeddings, the budget truncation,
and the length-matched control's sampling. The **arm runs** are three runs of
at most four minutes each — three million supervised tokens, packed rows of
2,048, full fine-tuning at learning rate $10^{-5}$ and cosine decay on
Qwen3-0.6B-Base — the "sized to three minutes" of the section's earlier tier.
The **judge** is Qwen3.8-27B in RedHat's W4A16 build on one whole 24 GB card
for the 200-pair win rate; the judge's calls are charged to the ledger.

The **fallback** is the smaller pool: if the precompute does not complete in
the hour, the pool falls to 30,000 conversations and the selection's tier and
budget are reported at the smaller pool. The **budget unit** in the ledger is
supervised tokens: three million per arm, and the precompute's cost is
amortized over every arm that uses the committed pool. A reader who re-runs
the precompute pays the hour once and then the minutes per arm; a reader who
uses the committed pool pays only the minutes.

The **ledger's fields** are: the precompute's scorer calls and their tokens,
the embedding calls, the storage of the pool, the selection's CPU time, the
arm runs' tokens and steps, and the judge's calls. The notebook's "Paid API
calls" style accounting applies: the precompute is the only large item, and
the arms are small by design so that the comparison's cost is the selection's
quality, not the training's budget.

The **reuse** is the chapter's: the pool's scores and embeddings are reused by
the later mixture's versions; a change of scorer or embedding model is a new
version of the pool (`lm-ch07-instr-pool-v2` style), and the data card records which version an
arm used. The section's rule is that the version travels with the arm table.

### Reading the Section's Claims <a id="instr-reading" name="instr-reading"></a>

The section's claims have the chapter's four-field form: a comparison, a
metric, a paired interval and a seed or resample rule.

The **curation claim** is that C beats R on instruction following (IFEval
prompt-level strict) outside the paired interval. The comparison is the
curated against the random arm at the same supervised-token budget; the metric
is IFEval prompt-level strict; the interval is paired over the evaluation
items; the seed rule is three seeds if time allows and otherwise one seed with
three evaluation resamples. The **length decomposition** is stated as the two
further comparisons: R_len sits between C and R, and C against R_len is the
curation beyond length. The reader who wants the "curated against random"
number should read C against R; the reader who wants the claim the section
defends should read C against R_len.

The **metric claim** is that GSM8K is within noise on every arm: the curation
does not hurt or help the general arithmetic ability at this budget, which is
the retention side of the comparison. The **flag-rate claim** is that the
decontamination flag rate is zero on every arm: the arms' evaluation sets are
uncontaminated after the filter, by the filter's own definition.

The **supporting-evidence claim** is the 200-pair judged win rate. Because the
scorer and the judge come from one model family (Qwen3.5-2B and Qwen3.8-27B),
the win rate is reported as supporting evidence only; the strong claims are on
IFEval and GSM8K. The section's sentence is the boundary: a reader who quotes
the win rate as a strong claim has quoted a claim the notebook does not make.

The **negative claims** are part of the record: the n-gram filter is not a
guarantee against paraphrase (its detection at ρ = 0.5 is 19 percent); the
rating is a ranker, not a probability; the quality score proxies length and
the length-matched arm is the control; the scorer and judge share a family;
and the licence audit is not legal advice. Each has a derivation or a check.

### What the Section Establishes, Continued <a id="instr-closing2" name="instr-closing2"></a>

Two consequences of the section's results are worth writing down. The first is
the **procedure's transfer**: the selection procedure — score, tier, traverse,
truncate to supervised tokens, length-match the control, decontaminate — is
independent of the pool and the student; what transfers is the procedure, and
what does not is the gain's size. A reader on another pool should re-run the
funnel and the length-matched arm; the arm table's numbers are this pool's.

The second is the **cost's shape**: the section's cost is one precompute hour
and minutes per arm, and the precompute is amortized over the arms. The
procedure's economics are therefore favourable to a lab that runs many arms on
one pool and unfavourable to a one-off comparison; the committed pool `lm-ch07-instr-pool` is
the section's answer to the one-off reader, who pays the minutes and not the
hour. The fallback pool of 30,000 is the smaller instance for a reader who
wants to recompute the scores.

A final note on the **evaluation's names**: IFEval prompt-level strict is the
instruction-following metric, GSM8K the arithmetic retention metric, and the
200-pair win rate the judge's supporting measure. A table that reports "the
accuracy" without naming which of the three is not comparable with the
section's tables; the section's tables name the metric in the column header.

### The Decomposition in Practice <a id="instr-decomp" name="instr-decomp"></a>

The three arms' comparison is a decomposition, and a small illustrative
arithmetic shows its reading. Suppose the three arms' IFEval prompt-level
strict scores were R = 0.42, R_len = 0.46 and C = 0.50 (illustrative numbers,
not the committed results). The total gap C against R is 0.08; the length
effect R_len against R is 0.04; the curation effect C against R_len is 0.04;
and the length-explained share is half the total gap. The reading is: half of
the curated arm's advantage comes from its longer examples, which the
length-matched control reproduces, and half is the curation itself — the
quality-complexity ranking and the farthest-first diversity at fixed length.

The **order of the comparisons** matters for the reading. The length effect is
measured by R_len against R, because R_len is the random subset made long to
match C; the curation effect is measured by C against R_len, because both have
C's length distribution; the total is C against R. The three numbers add if
the decomposition is exact by construction: (C − R) = (C − R_len) + (R_len −
R). The intervals are paired on the same evaluation items, so the
decomposition's terms can be quoted with their own intervals; a term whose
interval straddles zero is the term the notebook declines to claim.

The **confounds the decomposition does not remove** are the embedding's length
correlation (the traversal's distances partly encode length) and the scorer's
prompt-dependent length proxy. The length-matched arm controls the outcome
histogram but not these two; the exercise's length-controlled embedding and
second scorer are the next controls. The decomposition is the section's
quantification, not a proof that the remaining half is "quality" in an
absolute sense; it is the part of the gain that survives the length control at
this pool, this student and this budget.

The **reading across metrics** is the same: GSM8K is within noise on every
arm, so the decomposition's curation half is a claim about instruction
following, not about arithmetic retention; the win rate is supporting evidence
and is not decomposed.

### What the Notebook Measures <a id="instr-notebook" name="instr-notebook"></a>

The notebook asks whether, at an equal supervised-token budget, a curated
5,000-example subset beats a random one, and how much of the gap length
explains. The student is Qwen3-0.6B-Base with the [Section 24.2](#sec_lm_sft) recipe; the 80,000
conversation pool comes from smol-smoltalk and is scored offline in a T2
precompute of at most one hour, committed as `lm-ch07-instr-pool` with the
quality, complexity and a 256-dimensional embedding per item. The arms are R
(random), R_len (random, length-matched) and C (curated: quality times
complexity, farthest-first among the top 30%), at a budget of three million
supervised tokens, full fine-tuning, learning rate $10^{-5}$, cosine decay,
packed rows of 2,048, with three seeds if time allows and otherwise one seed
with three evaluation resamples; optional arm M adds 3,000 decontaminated
Magpie pairs from Qwen3-1.7B behind a flag.

The checks are exact where they can be: a planted 8-gram in 3 of 1,000 texts
is found with zero false positives on a shuffled control; `llm_rating` lies in
$[1, 5]$ and is batch-size invariant to $10^{-3}$; the farthest-first radius
matches exhaustive search on 12 points; `budget_subset` is within one item of
the budget; the length-matched histogram is within L1 distance 0.05 of the
curated one; the same seed produces byte-identical manifests; and
`lm-evaluation-harness`'s decontamination flags the identical set at the same
$n$.

The claims that survive the noise are: C beats R on instruction following
(IFEval prompt-level strict) outside the paired interval, R_len sits between
the two, and GSM8K is within noise; the decontamination flag rate is zero on
every arm. Because the scorer and the judge come from one model family
(Qwen3.5-2B and Qwen3.8-27B), the conclusions rest on IFEval and GSM8K, and the
200-pair judged win rate is reported as supporting evidence only. The reused
pieces are `d2l.near_dedup` ([Section 20.3](04_data.md#sec_lm_dedup)), `d2l.embed_texts` ([Section 19.3](03_encoders.md#sec_lm_text_embeddings)) or the
Qwen3-Embedding-0.6B model truncated to 256 dimensions, `d2l.judge_pairwise`
and `d2l.paired_bootstrap`. The curated mixture at the A7 budget becomes
`lm-sft-mix-v1`, with its `val` and `prompt_pool` splits re-screened for
contamination.

Three runs of at most four minutes and a two-minute selection fit at T1; the
pool scoring is the committed T2 precompute, with a fallback pool of 30,000,
and the judge is Qwen3.8-27B in RedHat's W4A16 build on one whole 24 GB card.

<!-- Figure slot: fig_lm_instr_select: the selection funnel: pool, decontaminated, deduplicated, top quality tier, farthest-first. -->
<!-- Figure slot: fig_lm_instr_arms: IFEval, GSM8K and win rate for the three arms with intervals. -->

### Summary <a id="summary-3" name="summary-3"></a>

- Instruction sources are human-written, templated or model-generated
  (Self-Instruct from seed tasks, Magpie from the user-turn opener); licences
  are read live from the Hub API, generator terms are stored with generated
  rows, and the generator, scorer and judge come from different models.
- `d2l.llm_rating` gives a conditional expected rating in $[1, 5]$ by
  renormalizing the probabilities of digit tokens 1 through 5; quality times complexity ranks examples, and farthest-first
  selection within the top 30% is a 2-approximation with an outlier tendency.
- "The same amount of data" means the same supervised-token budget, within one
  item; the length-matched arm R_len controls for the correlation between
  quality and length, so C against R_len isolates curation.
- Decontamination hashes 8-grams of prompts, responses, validation and the
  prompt pool; detection probability is
  $1 - \exp(-(L - n + 1)\rho^n)$, about 19% at $L = 60$, $n = 8$, $\rho = 0.5$,
  and certain at $\rho = 0.9$; it is useful but not a guarantee against
  paraphrase.
- Magpie generates pairs by letting Qwen3-1.7B continue the user-turn opener;
  it is an optional arm and its style and errors transfer with it.
- The notebook compares R, R_len and C at three million supervised tokens and
  finds C ahead on IFEval with R_len between and GSM8K within noise; scorer and
  judge sharing a family keeps the strong claims on IFEval and GSM8K.

- Instruction data comes from four kinds of source — human-written (Tulu 3,
  Dolly, OASST1, No Robots), templated, model-generated (Self-Instruct from
  seeds, Magpie from the user-turn opener) and hybrid; licences are read live
  from the Hub API with the date, row-level terms are checked against the
  dataset-level one, and generator revision and sampling parameters are stored
  with generated rows.
- `d2l.llm_rating` gives a conditional expected rating in $[1, 5]$ by
  renormalizing the digit-token probabilities from a small scorer (batch-size invariant to $10^{-3}$); quality times complexity ranks
  the pool, the top 30 percent quality tier is the filter, and farthest-first
  within it is a 2-approximation to k-center with an outlier tendency.
- "The same amount of data" is the same supervised-token budget within one
  item; R_len is random but matched to C's length histogram to L1 distance
  0.05, so C against R_len is curation beyond length, R against R_len is
  length, and C against R is the total.
- Decontamination hashes 8-grams of prompts, responses, validation and the
  prompt pool against every evaluation set; detection probability is $1 - \exp(-(L - n + 1)\rho^n)$: at L
  = 60, n = 8, 22.8 survivors at ρ = 0.9, 3.05 at ρ = 0.7 and 0.21 at ρ = 0.5
  (about 19 percent); the planted 8-gram in 3 of 1,000 texts is found with
  zero false positives and the harness oracle flags the identical set.
- Magpie generates pairs by continuing the user-turn opener; the optional arm
  M adds 3,000 decontaminated Magpie pairs from Qwen3-1.7B behind a flag, and
  the generator's style and errors transfer with its output; synthetic data
  narrows the distribution, so the arm is optional and reported without a
  direction.
- The notebook compares R, R_len and C at three million supervised tokens on
  Qwen3-0.6B-Base with the Section 24.2 recipe and a committed `lm-ch07-instr-pool` (80,000
  conversations scored offline with quality, complexity and a 256-d
  embedding); C ahead on IFEval prompt-level strict with R_len between and
  GSM8K within noise; flag rate zero on every arm.
- Because the scorer (Qwen3.5-2B) and the judge (Qwen3.8-27B) share a family,
  the strong claims rest on IFEval and GSM8K and the 200-pair judged win rate
  is supporting evidence; the curated mixture becomes `lm-sft-mix-v1` with `val` and `prompt_pool`
  re-screened.
- The checks are exact where they can be (planted 8-gram, rating range and
  batch invariance, farthest-first against exhaustive search on 12 points,
  budget within one item, histogram L1 0.05, byte-identical manifests, the
  harness oracle), and T1 is three runs of at most four minutes plus a
  two-minute selection fit.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(derive) Expected test overlap.** At a given contamination rate and
   evaluation-set size, derive the expected number of test items that appear in
   training, and state how the overlap scales with the set size.
1. **(derive) The farthest-first bound.** Derive the 2-approximation guarantee
   of farthest-first for k-center and construct a small example where it picks
   an outlier.
1. **(measure) Clusters against accuracy.** At a fixed supervised-token
   budget, sweep the number of clusters used for diversity selection and
   measure accuracy on IFEval and GSM8K.
1. **(measure) A source-stratified variant of C.** Stratify the curated
   selection by source and compare it with C at the same budget; report which
   sources the unstratified choice over- and under-weights.
1. **(check) The planted 8-gram and the false-positive control.** Plant an
   8-gram in 3 of 1,000 texts and measure detection and false positives on the
   shuffled control, then repeat at $\rho = 0.5$ under paraphrase.
1. **(open) A difficulty curriculum.** Order the curated set by complexity and
   train with a curriculum against uniform order at the same token budget, and
   state whether the gain exceeds the seed spread.
1. **(derive) The detection curve.** Compute the expected survivors $(L - n + 1)\rho^n$ and
   the detection probability for L = 60, n = 8 at ρ = 0.5, 0.7 and 0.9 (0.21,
   3.05, 22.8; 19 percent, 95 percent, certain); compare n = 4 and n = 12 at ρ
   = 0.5 (3.3 and 0.012) and state the exponent's role.
1. **(derive) The expected rating.** From a digit distribution over 1 to 5,
   compute the conditional expected rating and the digit mass (for example (0.05,
   0.10, 0.20, 0.40, 0.25) gives 3.70 and mass 1.00); show that scaling those
   digit probabilities proportionally to total 0.8 leaves the conditional rating
   unchanged while changing the reported confidence.
1. **(derive) Length matching and total variation.** Show that the L1 distance
   between two histograms is twice their total variation distance, and
   construct a random sample of 20 lengths whose histogram is within L1 0.05
   of a given curated histogram of 20 lengths.
1. **(measure) The diversity rule against clusters.** At a fixed
   supervised-token budget, sweep the number of clusters used for diversity
   selection (a cap per cluster) and measure IFEval and GSM8K; state at which
   cluster count the gain over farthest-first is outside the paired interval.
1. **(measure) The embedding's dimension.** Repeat the curated selection with
   the embedding truncated to 64, 128 and 256 dimensions and report the arm's
   IFEval accuracy; say whether the selection is robust to the dimension and
   whether the outliers' fraction changes.
1. **(measure) A second scorer.** Re-score the pool with a scorer from another
   family and repeat arm C; report whether C's gain over R_len survives and
   whether the selected subsets overlap.
1. **(check) The budget truncation.** Verify `d2l.budget_subset` is within one item of the
   budget on ten random selections, and report the supervised-token totals and
   the truncated last item.
1. **(open) Verifier-filtered instruction data.** On a task with an exact
   verifier, select instruction data by the verifier instead of the scorer and
   compare the IFEval and GSM8K results with the scored selection at the same
   budget; state whether the scorer's ranking and the verifier's agree.

## Low-Rank Adaptation <a id="sec_lm_lora" name="sec_lm_lora"></a>

Take one weight delta from the full fine-tuning of [Section 24.1](#sec_lm_full_finetuning) and look at its singular
values: they fall off within a few dozen directions, so the update could be
written as two thin factors. That is the low-rank update of
[Low-Rank Updates](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-low-rank-updates),
where a rank-$k$ correction $BA$ has $k(m + n)$ parameters, and the
Eckart-Young bound says how much of a general matrix such a correction can
represent. The opening cell wraps one projection in a LoRA layer with $B = 0$,
shows the output is unchanged, trains it for a hundred steps, and merges the
factors back into the weight exactly. The questions are how many of the
weights need to move, how the two factors should be scaled and trained, and
what to do when even the frozen weights do not fit — the last answered by
[Section 24.5](#sec_lm_qlora).

### The Low-Rank Layer <a id="lora-layer" name="lora-layer"></a>

`d2l.LoRALinear` wraps a frozen linear weight $W \in \mathbb{R}^{d\_{\text{out}} \times d\_{\text{in}}}$.
It adds two trainable factors $A \in \mathbb{R}^{r \times d\_{\text{in}}}$ and $B \in \mathbb{R}^{d\_{\text{out}} \times r}$,
with $A$ initialized uniformly and $B$ at zero, so that at the
start the adapted model is exactly the base model. The forward pass is

$$y = W x + \gamma B (A x), \qquad \gamma = \frac{\alpha}{r},$$

and the update is $\Delta W = \gamma B A$. The adapters stay in fp32 on a bf16
base: the frozen weight is cast for the matrix product, while the small
factors keep the precision in which updates are not absorbed. `merge()` folds
the update into the weight in fp32 and casts once; `unmerge()` subtracts the
same product, restoring the original weight to within four ulp and bit-exactly
when the original was kept; `merged_weight` returns the merged tensor for a
quantized base without mutating the checkpoint. `d2l.lora_disabled` is a
context manager that switches every adapter off for a forward pass, which is
the reference policy of [Chapter 25](09_rl.md#chap_lm_rl) at no extra memory: the reference is the same
weights with the adapters turned off, not a second copy of the model. The
state dict stores $A$, $B$, the rank, the alpha, the scaling rule and the
target names, and round-trips.

```python
layer = d2l.LoRALinear(base, r=16, alpha=32)   # B starts at zero
y0 = layer(x)                                  # equals base(x) bitwise
out = layer(x)
layer.merge()                                  # W += (alpha / r) B A
```

The parameter count of one adapted linear layer is $r(m + n)$ for a weight of
shape $m \times n$. On Qwen3-0.6B, adapting every linear layer (the query, key
and value projections with $H\_{kv} = 8$ and $H = 16$, the output projection,
and the three feed-forward matrices including the gate) at rank 16 gives
10.09M trainable parameters, 1.7% of the 596,049,920 total. Targets matter as
much as rank: attention only and attention plus MLP are compared at matched
parameter counts, since adapting all seven linear layers at a small rank can
use fewer parameters than attention alone at a large one. The names differ
between the Hugging Face model and the book's — `q_proj` is `W_q`, `gate_proj`
is `W_g`, and so on — and `d2l.LORA_TARGETS` is the single place that maps them.

### Scale, Rank and Learning Rate <a id="lora-scale" name="lora-scale"></a>

The scaling $\gamma$ decides how large one optimizer step is, and it interacts
with the optimizer. Under SGD, one step from $B = 0$ changes the output by

$$\lVert \Delta y \rVert = \eta \gamma^2 r \sigma^2 |\langle x, x' \rangle| \lVert g \rVert,$$

so rank-independent behavior needs $\gamma \propto 1/\sqrt{r}$. Under Adam the
first step sets $\Delta B = -\eta \mathrm{sign}(\cdot)$ and

$$\lVert \Delta y \rVert \approx \eta \gamma r c \sqrt{d\_{\text{out}}},$$

so rank independence needs $\gamma \propto 1/r$. The default is PEFT's
$\alpha / r$; the rank-stabilized option $\alpha / \sqrt{r}$ is `rslora=True`.
For $d\_{\text{in}} = 1{,}024$ and $d\_{\text{out}} = 512$ over ranks 1 to 256,
the output-change ratio between rank 256 and rank 1 is about 200 at $\gamma = 1$,
about 0.8 under $\alpha / \sqrt{r}$ with SGD, and about 17 under
$\alpha / \sqrt{r}$ with Adam. The notebook checks both closed forms in NumPy.
Changing $r$ at fixed $\alpha / r$ silently changes the scale, and comparing
two ranks at one learning rate compares two different effective step sizes,
because the optimum learning rate moves with rank; under $\alpha / r$ the best
learning rate varies by less than a factor of two across ranks and the first
50 steps nearly coincide.

The two factors also need not learn at the same rate. Under SGD a short
calculation gives the ratio of their coefficient norms after two steps,

$$\frac{\lVert c\_A \rVert}{\lVert c\_B \rVert} \approx \eta\_A \eta\_B \gamma^2 \lVert g \rVert^2 \lVert x \rVert^2,$$

so balancing the factors wants $\eta\_B / \eta\_A$ to grow with the width; the
practical recommendation of LoRA+ is a fixed ratio up to about 16. The best
LoRA learning rate is about ten times the full fine-tuning rate, which the
notebook tests with the ratio {1, 16} at rank 16.

### Merging and Precision <a id="lora-merge" name="lora-merge"></a>

Merging is exact in real arithmetic and lossy in bf16. The absorbed delta is
lost when it falls below half an ulp of the base weight, the same threshold as
in [Section 24.1](#sec_lm_full_finetuning); a delta that is small relative to the large weights of a projection can
therefore vanish if the sum is computed and rounded in bf16. Merge in fp32 and
cast once, or serve unmerged, and check both paths in `eval()`: with dropout
above zero the merged and unmerged outputs agree only in evaluation mode. The
checks are concrete: in fp32 the merged output agrees with the unmerged one
within $10^{-5}$ of $\lVert y \rVert\_\infty$; `unmerge` returns within four
ulp and is bit-exact against the kept original; PEFT's
`LoraConfig(r=16, lora_alpha=32, target_modules='all-linear', use_rslora=...)`
gives logits within $10^{-5}$ relative in fp32 on three prompts; and the same
adapter on the book's own Qwen3 checkpoint agrees within bf16 tolerance with
argmax agreement above 99.9%.

### The PEFT Relatives <a id="lora-relatives" name="lora-relatives"></a>

LoRA is one point in a family of parameter-efficient methods, and the table
records what each changes rather than ranking them.

| method | what it changes | parameters per layer | mergeable |
|---|---|---|---|
| LoRA | adds rank-$r$ factors $BA$ to $W$ | $r(m+n)$ | yes |
| PiSSA | initializes $A, B$ from the top singular directions | $r(m+n)$ | yes |
| DoRA | splits magnitude and direction of $W + \Delta W$ | $r(m+n) + n$ | yes |
| VeRA | shared random factors, trained scaling vectors | small vectors | yes |
| bottleneck adapters | adds a small bottleneck layer | $2dm$ | no |
| prefix and prompt tuning | parameters enter as virtual tokens | depends on prefix | no |
| IA³ | per-channel scaling vectors | $O(n)$ | yes |
| GaLore | optimizer state projected to low rank, all weights trainable | full weights | no |

PiSSA takes the top singular directions as the initialization of the factors,
so training begins from the part of $W$ a rank-$r$ update captures best.
DoRA writes $W + \Delta W$ as a magnitude vector times a direction matrix and
trains both; its direction update is orthogonal to the direction, and a
`detach_norm` option decides whether the norm is held fixed or trained. VeRA
shares random factors across layers and trains only small scaling vectors;
bottleneck adapters and prefix and prompt tuning place their parameters
elsewhere than the weight; IA³ learns per-channel scalings; and GaLore keeps
all weights trainable while projecting the optimizer state to low rank. The
variants share the bookkeeping of the layer — target names, merge rules and the
disabled-adapter context — and the reference to match is PEFT's
implementation.

### Why Low-Rank Updates Work <a id="lora-why" name="lora-why"></a>

The observation behind LoRA is empirical and simple: take the weight delta of
a full fine-tuning run and read its singular values; they fall off within a
few dozen directions, so the delta can be approximated by a low-rank matrix
without losing most of its energy. The mathematical statement is the
Eckart–Young bound of [Low-Rank Updates](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-low-rank-updates): among all matrices of rank at most k, the best
approximation to a matrix with singular values σ₁ ≥ σ₂ ≥ … is the truncation
to its top k singular pairs, and the error is the tail. In the spectral norm
the error is σ_{k+1}; in the Frobenius norm it is the square root of the
tail's squared singular values. If the spectrum decays fast, the top k
directions capture the delta's energy and the tail is small.

The **accounting** is the second half of the argument. A rank-k correction ΔW
= BA to a weight W of shape m × n has B of shape m × k and A of shape k × n:
k(m + n) parameters against the mn of the full weight. The ratio k(m + n)/(mn)
= k(1/m + 1/n) is the fraction of the weight's parameters the correction
needs: for a square 1,024 × 1,024 weight at k = 16 the correction is 2 × 16 ×
1,024 = 32,768 parameters against 1,048,576, three percent; for a rectangular
2,048 × 1,024 weight at the same rank the correction is 49,152 against
2,097,152, 2.3 percent. The full model's count is the sum over the adapted
layers: rank 16 on every linear layer of Qwen3-0.6B is 10.09 million
parameters, 1.7 percent of the model's 596 million.

**Why the delta is low-rank** is not a theorem about every fine-tuning run; it
is the **intrinsic-dimension** view. Fine-tuning a pretrained model on a task
moves the weights in a subspace much smaller than the parameter space, and a
low-rank parameterization of each layer's update restricts the movement to
that kind of subspace — the product BA spans a k-dimensional row space and a
k-dimensional column space, so the update is a linear map of rank at most k
between the two. A full fine-tuning delta is generally full rank, but its
energy is concentrated in the leading directions; the truncation keeps the
energy and drops the tail. The section's opening cell is the direct
measurement: the singular spectrum of a full fine-tuning delta, and a rank-k
truncation's captured energy from the Eckart–Young bound.

**What the restriction costs** is expressivity: a rank-k update cannot
represent a delta with significant energy beyond the k-th direction, and the
one hyperparameter that trades the two is the rank. The chapter's question
"how many of the weights need to move" has the section's answer: the section's
sweeps put attention plus MLP at rank 8 inside the full fine-tuning's
interval, attention-only below it at matched parameters, and the rank's
learning curve flattens where the delta's spectrum flattens. The
**forgetting** of the depth arms has its LoRA analogue: the update's rank
bounds the displacement's directions, and the chapter's servers and merges
([Section 24.7](#sec_lm_merging)) treat the adapters as the small mutable part of a frozen model.

The **low-rank update's structure** is worth one more sentence for the
mathematical reader: ΔW = γBA is a product of two thin matrices, so its column
space is a subspace of B's and its row space a subspace of A's; training finds
the subspaces and the coefficients together. The initialization's choice (B =
0 and A uniform) starts the search at the identity, and the sections that
follow ask how the factors' scale, learning rate and initialization change
where the search lands.

### The Low-Rank Layer in Detail <a id="lora-layer-detail" name="lora-layer-detail"></a>

`d2l.LoRALinear` wraps a frozen linear weight W of shape d_out × d_in. Its trainable state
is the pair A (r × d_in) and B (d_out × r); the forward is

$$y = W x + \gamma B (A x), \qquad \gamma = \alpha / r,$$

and the update is ΔW = γBA. The **shapes** are the accounting: A reduces the
input to the rank r, B expands it back, and the product's rank is at most r.
The **initialization** is A uniform in the kaiming range and B zero, so at the
start ΔW = 0 and the adapted model's output equals the base model's bitwise —
the property the notebook's check tests. With B = 0 the first gradient of A is
zero (the gradient of A is Bᵀ g xᵀ, and B = 0), and the first step moves only
B; the second step onwards moves both. That asymmetry is why the factors are
not simply initialized symmetrically, and why their learning-rate ratio is a
separate question (the LoRA+ subsection).

The **precision policy** is the layer's other definition: the frozen weight is
cast to the compute dtype (bf16) for the matrix product, while A and B stay in
fp32 so that their small updates are not absorbed by the bf16 grid — the
absorption argument of [Section 24.1](#sec_lm_full_finetuning) applied to the adapters. The cast is a cost the
notebook's memory budget pays: a bf16 base with fp32 adapters is the default,
and the T1 slot's 12 GiB is the ceiling. The **forward's order** is the
implementation detail with a performance consequence: computing B(Ax) costs
d_out r + r d_in multiply-adds per token, far less than the full Wx's d_out
d_in when r is small; computing (BA)x first would form the dense update, which
is what `merge()` does at serving time.

The **merge operations** are the layer's lifecycle. `merge()` folds the update into
the weight in fp32 and casts once, setting a merged flag; `unmerge()` subtracts the
same product and restores the original to within four ulp — and bit-exactly
when the original was kept; `merged_weight` returns the merged tensor without mutating the
checkpoint, which is what a quantized base needs. The merged and unmerged
paths must agree; with dropout above zero they agree only in evaluation mode,
because the unmerged path applies the adapter's dropout to the input and the
merged path has no dropout. The notebook's checks compare merged against
unmerged in `eval()`.

The **reference context** `d2l.lora_disabled` switches every adapter off for a forward pass:
the policy without the adapter is the same weights with the adapters disabled,
at no extra memory. That is the reference policy of [Chapter 25](09_rl.md#chap_lm_rl)'s KL term — the
reference is not a second copy of the model but the base weights in the same
tensors — and it is the mechanism that makes the KL's reference free for a
LoRA policy. The check: `lora_disabled` reproduces the base logits exactly.

The **state dict** stores A, B, the rank r, the alpha, the scaling rule and
the target names, and round-trips: saving and loading an adapter reproduces
its outputs. The **target names** are the mapping problem: the Hugging Face
model names the projections `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj`, the book's
names are W_q, W_k, W_v, W_o, W_g, W_u and W_d, and `d2l.LORA_TARGETS` is the single place
that maps them. A target list that misses a projection silently leaves it
frozen; the notebook's parameter-count check catches it by comparing the
trainable count with the expected sum over the named layers.

The **gradients** are the elementary formulas the notebook checks against
autograd on a 4 × 3 example to 10⁻⁶: with the loss's gradient on the output g,
the gradients are ∂L/∂B = γ g (Ax)ᵀ and ∂L/∂A = γ Bᵀ g xᵀ. The check is small
enough to be hand-computable and it confirms the scaling and the factor order.

### Initialization: Zero B, Uniform A and PiSSA <a id="lora-init" name="lora-init"></a>

The **zero B** initialization is more than a convenience: it makes the adapted
model equal to the base at step 0 and it makes the first step's output change
the Adam or SGD formula of the scaling subsection. The **uniform A** is the
other half: A is initialized in the kaiming-uniform range of the layer's
inputs, of order 1/√d_in, which keeps the product Ax's scale comparable to x's
so that B's gradient is well-scaled. A Gaussian A with the same variance and a
zero A both appear in implementations; the uniform range is the default the
notebook's layer uses, and the checks are the output equality at step 0 and
the gradient formulas.

**PiSSA** takes a different initialization: the weight W is decomposed by its
singular values, the top r singular pairs are taken as the initial A and B,
and the residual W minus the captured part is the frozen weights the factors
are attached to. Training then begins from the part of W that a rank-r update
captures best rather than from zero, and the "residual" weight is the matrix
minus the principal part. The **capture ratio** is the energy the top r pairs
hold: Σ_{i≤r} σ_i² over the total Σ σ_i². A random initialization starts with
the captured part zero and learns it; PiSSA starts with it already captured
and learns the correction to it. The exercise asks for the capture ratio's
derivation and a comparison with a random initialization at the same rank.

**Other initializations** are the same idea's variants: OLoRA initializes the
factors from an orthonormal basis of the weight's leading singular vectors,
LoftQ (in [Section 24.5](#sec_lm_qlora)) initializes the factors to absorb the quantization error of the
frozen weight, and LoRA-GA aligns the initial factors with the gradient's
leading directions. The **initialization's check** is the one the notebook
runs: at step 0 the adapted output equals the base's — for zero-B
initializations — and the factor's singular values at step 0 equal the
captured singular values for PiSSA. A PiSSA run's step 0 output is not the
base output; its initial adapter is a real update, and the check is the
capture ratio instead.

### Scaling and Optimizer Interaction in Detail <a id="lora-scale-math" name="lora-scale-math"></a>

The scaling γ = α/r is not a cosmetic: it decides how far one optimizer step
moves the output, and the step's size depends on the optimizer, so the
"rank-independent" scaling is different for SGD and for Adam. The section
derives both from the first step at B = 0 and the derivation is the section's
most directly useful algebra.

**SGD, one step from B = 0.** With the loss's gradient on the output g and the
input x, the gradient of B is γ g (Ax)ᵀ, so one step changes B by −η γ g (Ax)ᵀ
and the output changes by

$$y \mapsto y - \eta \gamma^2\\, (Ax)^{\top} g\\, (Ax),$$

an update whose size is η γ² r σ² times the input's correlation with itself
and the gradient's norm. The factor r is the number of rank components each
contributing a product of the input's coordinates scaled by A's variance σ²;
the output change scales as η γ² r, so making it rank-independent needs γ ∝
1/√r.

**Adam, one step from B = 0.** Adam normalizes the gradient's coordinates to
signs and sets the step to −η sign(·); the first step changes B by −η sign of
the gradient, and the output's change is Δy = γ ΔB (Ax), with r components
each of order η γ c and a sum over them giving a norm of order η γ r c √d_out.
The output change scales as η γ r, so rank independence needs γ ∝ 1/r — the
default α/r. The square root of the dimension and the constant c are the
prefactors; the r in the exponent is the rank dependence the scaling is chosen
for.

**The numbers.** For d_in = 1,024 and d_out = 512 over ranks 1 to 256, the
output-change ratio between rank 256 and rank 1 is about 200 at γ = 1, about
0.8 under α/√r with SGD, and about 17 under α/√r with Adam: the two scalings
each neutralize the optimizer they were derived for and leave the other
optimizer's rank dependence in place. The notebook checks both closed forms in
NumPy: the SGD ratio proportional to γ² r and the Adam ratio to γ r, on the
stated dimensions. The RSLoRA option `rslora=True` implements α/√r; the default is
PEFT's α/r.

**The learning rate moves with rank.** Under α/r the best learning rate varies
by less than a factor of two across ranks and the first 50 steps of the runs
nearly coincide; the notebook measures both. Comparing two ranks at one
learning rate compares two different effective step sizes when the scaling is
α/√r, which is why the section's sweep is at the fixed per-rank optimum. The
**fixed-rate slice** of the notebook — all linear layers, ranks {1, 8, 64}
under both scalings at the rank-4 optimum — is the demonstration: at the fixed
rate α/r stops improving as the rank grows while α/√r keeps improving over
part of the range or diverges at rank 64, whichever the run shows. The
**claim** is one of the four the notebook tests.

The **γ and the optimizer's state** interact through the gradient's scale: the
Adam moments are initialized at zero and their bias correction normalizes the
first steps, so the first-step formula is exact while the later steps depend
on the state; the SGD formula is a first-step statement. A run that changes
the optimizer without re-deriving the scaling changes the effective step size;
the section's advice is to fix the scaling by the optimizer and then tune the
learning rate.

### LoRA+, Factor Learning Rates and the Ratio <a id="lora-plus" name="lora-plus"></a>

The two factors A and B need not learn at the same rate, and the LoRA+ result
says the opposite rate ratio is the better default. The **derivation** is a
two-step SGD calculation. At step 1, B moves and A does not (the gradient of A
is proportional to B = 0); at step 2, A moves with the gradient proportional
to B's new value. The ratio of the two factors' coefficient norms after the
two steps is

$$\frac{\lVert c\_A \rVert}{\lVert c\_B \rVert} \approx \eta\_A \eta\_B \gamma^2 \lVert g \rVert^2 \lVert x \rVert^2,$$

so the factors are balanced when η_B / η_A grows with the width and the
gradient's scale, and the practical recommendation of LoRA+ is a fixed ratio
up to about 16: a larger rate on B (the factor that starts from zero) than on
A. The notebook tests the ratio {1, 16} at rank 16: the two arms at the same
total budget, the claim the paired comparison.

The **symmetry** is the reason the ratio is a free choice: scaling A by s and
B by 1/s leaves the product BA unchanged, so the parameterization has a
redundancy and the two factors' scales are arbitrary up to it. The optimizer's
steps and the initialization break the symmetry; the ratio is the dial that
sets which factor moves faster and hence how the redundancy is used. The
**practical recommendation** of the literature is a ratio of about 16 for B's
rate over A's; the notebook's ratio {1, 16} tests the direction, and the claim
is the paired difference at the same budget.

**What the ratio is not** is a substitute for the learning rate's tuning: the
ratio changes the two rates' relative scale, the absolute scale is still the
sweep's; the notebook's two arms share the A-rate and differ in B's. The **the
best LoRA learning rate is about ten times the full fine-tuning rate** is the
other empirical regularity the notebook tests: with the adapters' small
parameter count, the step size that works for the whole model is too small for
the adapters; the sweep's best adapter rate is about 10× the full fine-tuning
optimum, and the ratio {1, 16} arms are the two ratios at the adapter's rate.

### Target Modules and Parameter Accounting in Detail <a id="lora-targets" name="lora-targets"></a>

Which weights the adapters attach to is the `target_modules` choice, and its accounting is
the section's per-layer arithmetic. The seven linear projections of a Qwen3
block are the query, key and value projections of attention, the output
projection, and the gate, up and down projections of the MLP; the adapters can
be attached to any subset of them.

**The per-layer count on Qwen3-0.6B** makes the choices concrete. The block's
hidden size is 1,024, the attention heads are 16 with head dimension 128 and 8
key-value heads, and the intermediate size is 3,072. The projections' shapes
are: query 2,048 × 1,024; key and value 1,024 × 1,024; output 1,024 × 2,048;
gate and up 3,072 × 1,024; down 1,024 × 3,072. At rank 16 the parameter counts
r(m + n) are: query 16 × 3,072 = 49,152; key 16 × 2,048 = 32,768; value
32,768; output 49,152; gate 16 × 4,096 = 65,536; up 65,536; down 65,536. The
sum per layer is 360,448, and over the 28 blocks 10,092,544 — the 10.09
million, 1.7 percent of the model, the section quotes. The query's shape is
the asymmetric one because the 16 heads of 128 make the output 2,048 against
the input's 1,024; the key and value outputs are the 8 key-value heads' 1,024.

**Attention-only against attention plus MLP.** The four attention projections
at rank 16 are 163,840 parameters per layer, 45.5 percent of the all-linear
rank-16 count; adapting attention-only at rank 16 (4.59 million) and all
linear at rank 8 (5.05 million) are the matched-parameter comparison the
notebook runs: the two are within 10 percent of each other's trainable count,
and the claim is that attention-only underperforms at matched parameters. The
**target set's name** in the notebook's ladder is the set of projections; the
three sets of the full grid are the attention blocks, the attention plus the
MLP, and all-linear with the output projection included.

**The memory arithmetic** follows the ledger of [Section 24.1](#sec_lm_full_finetuning) with the adapters as the
trainable parameters. The frozen base stays in bf16: 596,049,920 × 2 bytes =
1.19 GB. The adapters at rank 16 all linear are 10.09 million at 16 bytes
(fp32 master, gradient, optimizer) = 0.16 GB. The total static is about 1.35
GB — far below the 9.5 GB of the full fine-tuning's ledger — and the T1 slot's
12 GiB is the ceiling for the activations and the logits term. `d2l.ft_memory` gains `lora_r`
and `lora_targets` so the ledger reports the adapter's count without a separate formula.

**The mapping of names** is the last accounting detail: Hugging Face's `q_proj`,
`k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` against the book's W_q, W_k, W_v, W_o, W_g, W_u,
W_d. `d2l.LORA_TARGETS` is the single place the mapping lives; a target list with a missing
projection leaves it frozen silently, and the parameter-count check against
the expected sum is the guard. The **trainable fraction** a run reports is the
adapter count over the model count (1.7 percent at rank 16 all-linear), and
the comparison of two target sets is at matched trainable counts, not matched
ranks.

### Merging, Precision and Serving in Detail <a id="lora-merge-detail" name="lora-merge-detail"></a>

Merging is exact in real arithmetic and lossy in bf16, and the section's
checks are the boundary. The **merge** computes W' = W + γBA in fp32 and casts
the result once to the serving dtype; the **unmerge** subtracts the same
product and restores W to within four ulp — bit-exactly when the original was
kept. The **absorption threshold** is that of [Section 24.1](#sec_lm_full_finetuning): an added delta is lost when
it is below half an ulp of the base weight, and the bf16 grid's spacing near a
base weight of 0.01 is 6.1 × 10⁻⁵, so deltas below about 3 × 10⁻⁵ vanish if
the sum is rounded in bf16. A rank-r delta's entries are γ times the product
of B and A entries; with γ = α/r = 2 at α = 32, r = 16, and factors' entries
of order 10⁻² to 10⁻¹, the product's entries are of order 10⁻³ to 10⁻² — some
above the threshold, some not — so merging in bf16 loses the smaller part of
the delta and fp32 merging keeps it. The **rule** is therefore: merge in fp32
and cast once, or serve unmerged, and check both paths in `eval()`.

The **dropout** is the merged path's subtlety: the unmerged layer applies the
adapter's dropout to its input during training, so the merged and unmerged
outputs agree only in evaluation mode. A merged model served in evaluation
mode is the same as the unmerged one within the merge tolerance; a merged
model evaluated in training mode would differ by the dropout, which is not a
merge error. The **checks** are the section's: fp32 merged against unmerged
within $10^{-5}$ of $\lVert y \rVert\_\infty$; unmerge within four ulp and bit-exact against the kept
original; PEFT's `LoraConfig(r=16, lora_alpha=32, target_modules='all-linear', use_rslora=...)` gives logits within $10^{-5}$ relative in fp32 on three
prompts; and the same adapter on the book's own Qwen3 checkpoint agrees within
bf16 tolerance with argmax agreement above 99.9 percent.

The **serving choice** is merge versus serve-unmerged. Merged, the adapter is
free at inference: the weight is dense and the forward is the base's.
Unmerged, the forward adds d_out r + r d_in multiply-adds per token per
adapted layer — small for r = 16 but not zero — and the adapter's tensors stay
in memory. The merged path is the default for a single adapter; the unmerged
path is what multiple adapters or quantization need. **Serving many adapters**
is [Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving): several adapters can share one frozen base in the unmerged path, and
the committed `lm-lora-r1-demo` — a 150-step rank-8 adapter on the book's checkpoint — is
the demo that section loads. A **quantized base** cannot be merged in bf16;
`merged_weight` returns the merged tensor for a quantized base without mutating the
checkpoint, which is how the merge check runs against a quantized base.

The **checkpoint** rule is that merging does not mutate the checkpoint: the
state dict stores A, B, rank, alpha, scaling rule and target names; the merged
weight is a runtime tensor. A run that saves only the merged weight loses the
adapter's separability and its disabled reference; a run that saves the
adapter keeps them. The notebook saves the adapter.

### DoRA, VeRA, IA³ and the Adapter Family in Detail <a id="lora-variants-detail" name="lora-variants-detail"></a>

The relatives table is a map of what each method changes, and the detail
behind each row is the family's comparison.

**DoRA** splits the updated weight into magnitude and direction. Write W + ΔW
as m times the direction (W + ΔW) normalized column-wise; DoRA trains the
magnitude vector m (one parameter per column, n of them) and the direction
through the low-rank update, so its parameters per layer are r(m + n) + n. The
direction update is orthogonal to the direction — the exercise asks for the
gradient identity — and `detach_norm` decides whether m is held at its initial value or
trained. The variant's question is whether the magnitude-direction split
learns better than the plain update at the same rank; the notebook's claim set
does not include DoRA's accuracy, only its layer's check against PEFT's `use_dora=True`.

**VeRA** shares random frozen factors across layers and trains only small
scaling vectors: the factors A and B are random and shared (one pair, not one
per layer), and each layer trains vectors that scale the shared factors' rows
and columns. Its parameter count is the small vectors, far below LoRA's r(m +
n) per layer, and it is mergeable because the trained vectors fold into the
shared factors. The trade is expressivity: the shared random factors are not
adapted per layer, only their scales are.

**IA³** learns per-channel scaling vectors — one for the key, one for the
value and one for the feed-forward's activation — O(n) parameters per layer,
mergeable, and remarkable for their small count. **Bottleneck adapters** add a
small down-project–nonlinearity–up-project layer at the block's output, 2dm
parameters per layer, and are not mergeable (the nonlinearity sits between).
**Prefix and prompt tuning** add parameters as virtual tokens at the input,
not inside the weights, so their count depends on the prefix's length and they
are not mergeable. **GaLore** leaves all weights trainable and projects the
optimizer's state (the gradient and the moments) into a low-rank subspace
computed from the gradient's singular space: its memory saving is the
optimizer state's, its parameters are the full weights, and it is not
mergeable.

The **shared bookkeeping** is the family's common code: target names, merge
rules, the disabled-adapter context and the parameter accounting. The
**reference** to match is PEFT's implementation of each variant; the notebook
checks DoRA against PEFT's `use_dora=True` in the exercise, and the section's tables reuse
PEFT's configuration names.

**The comparison's axes** are the table's columns: what the method changes,
the parameters per layer, and whether it can merge. A method's rank is not the
only axis — DoRA adds the magnitude vector, VeRA removes the per-layer
factors, IA³ removes the rank entirely — and the section's claim about LoRA's
rank and targets is a claim about the plain LoRA's slice of the family.

### Worked Cases: Rank, Scaling and Merge by Numbers <a id="lora-worked" name="lora-worked"></a>

**The parameter counts on Qwen3-0.6B.** Per layer at rank 16: query 49,152,
key 32,768, value 32,768, output 49,152, gate 65,536, up 65,536, down 65,536;
sum 360,448 per layer; over 28 layers 10,092,544. At rank k the count scales
with k: rank 1 is 630,784; rank 4 is 2,523,136; rank 8 is 5,046,272; rank 64
is 40,370,176. Attention-only at rank 16 is 163,840 per layer and 4,587,520
over the model; all-linear rank 8 is 5,046,272 — within 10 percent, the
matched comparison. The three fractions: all-linear rank 16 is 1.69 percent of
the 596,049,920-parameter model; attention-only rank 16 is 0.77 percent;
all-linear rank 8 is 0.85 percent.

**The scaling ratios.** At d_in = 1,024, d_out = 512, from rank 1 to rank 256:
γ = 1 gives the ratio about 200; α/√r with SGD gives about 0.8; α/√r with Adam
gives about 17. The α/r default neutralizes Adam (ratio 1 in the derivation)
and leaves the SGD's r-dependence. The first-step formulas: SGD's change η γ²
r σ² |⟨x, x'⟩| ‖g‖; Adam's η γ r c √d_out.

**The merge's threshold.** A base weight of 0.01 has bf16 ulp 6.1 × 10⁻⁵ and
half-ulp 3.0 × 10⁻⁵; an added delta below that vanishes in a bf16 sum. At γ =
2 and factor entries of order 0.1 the product's entries are of order 0.02,
well above; at entries of order 0.01 the product is 2 × 10⁻⁴, still above; at
entries of order 10⁻³ the product is 2 × 10⁻⁶, below the threshold and lost.
The fp32 merge keeps all the products and casts once; the bf16 merge loses the
small ones.

**The memory ledger.** Frozen Qwen3-0.6B at bf16: 1.19 GB; rank-16 all-linear
adapters at 16 bytes: 0.16 GB; static total about 1.35 GB against the fully
unfrozen arm's 9.5 GB — a factor of about 7. The T1 slot's 12 GiB holds the
activations and the logits of the 1.5-million-token slice's rows of 1,024.

**The step count.** The 1.5-million-token slice with rows of 1,024 tokens and
8 rows per step is 1.5 × 10⁶/(8 × 1,024) ≈ 183 steps, the notebook's "about
180 steps". Three seeds, 3 percent warm-up and linear decay; the adapter's
learning rate is the sweep's optimum, about ten times the full fine-tuning
rate.

**The demo adapter.** `lm-lora-r1-demo` is a 150-step rank-8 adapter on the book's Qwen3
checkpoint, committed for [Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving) to load.

### Evaluation Protocol and Statistics for LoRA <a id="lora-eval-protocol" name="lora-eval-protocol"></a>

The notebook's protocol is the chapter's four-field discipline at the adapter
setting. **Model and data.** Qwen3-0.6B-Base on a 1.5-million-token slice of
`lm-sft-mix-v0`, rows of 1,024 tokens, 8 rows per step (about 180 steps), 3 percent
warm-up, linear decay, fp32 adapters on a bf16 base, α = 32, seeds {0, 1, 2}.

**The live T1 slice** is the set of runs a reader reproduces: rank {4, 64}
crossed with targets {attention, all} under α/r at three learning rates, full
fine-tuning at two, the learning-rate ratio {1, 16} at rank 16, and the
fixed-rate slice (all linear layers, ranks {1, 8, 64} under both scalings at
the rank-4 optimum). **The full grid** — rank {1, 4, 16, 64} times three
target sets times two scalings times six rates — is committed as `lm-ch07-lora-sweeps`, so the
reader can inspect the surfaces without re-running them. The **budget** is the
same 1.5 million tokens across arms; the learning rate is swept, the rest of
the configuration fixed.

**The checks** are the layer's properties and the reference implementations:
with B = 0 the output equals the base bitwise; the gradient formulas match
autograd on a 4 × 3 example to $10^{-6}$; fp32 merged against unmerged is within $10^{-5}$
of $\lVert y \rVert\_\infty$ and unmerge within four ulp; PEFT's logits agree within $10^{-5}$ relative in
fp32 on three prompts; the book checkpoint's adapter agrees within bf16
tolerance with argmax above 99.9 percent; the state dict round-trips; and `lora_disabled`
reproduces the base logits exactly. A reader reproducing the section runs the
checks first — they are pure functions and fail fast — then the T1 slice, then
reads the committed grid.

**The claims** that survive the noise are four. Attention plus MLP at rank 8
lands inside the interval of [Section 24.1](#sec_lm_full_finetuning)'s full fine-tuning; attention-only
underperforms at matched parameters; under α/r the best learning rate varies
by less than a factor of two across ranks and the first 50 steps nearly
coincide; and at the fixed rate α/r stops improving as rank grows while α/√r
keeps improving over part of the range or diverges at rank 64, whichever the
run shows. Differences count only above twice the across-seed standard
deviation, and the notebook prints "agrees" or "disagrees" against each
source's claim. The **reused pieces** are `d2l.sft_train`, `d2l.render_chat`, `d2l.ft_memory` (which gains `lora_r` and
`lora_targets`) and `d2l.load_qwen3`. A 150-step rank-8 adapter on the book's checkpoint is committed
as `lm-lora-r1-demo` for [Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving).

**The memory slot** is the T1 slot's 12 GiB ceiling: a bf16 base with fp32
adapters pays for the casts, and bf16 adapters with an fp32 master are not
recommended — the adapters' small updates are the absorption argument's
subject, and the fp32 adapters are the default for that reason. The
**reporting fields** are: the rank, the target set, the scaling, the learning
rate, the seed; the validation loss curve; the merged and unmerged agreement;
the parameter count; the memory; and the claim's comparison. A table that
reports a rank without its scaling and learning rate, or a loss without its
seed count, is ambiguous in the way the chapter's other sections' notation
notes exist to prevent.

### Related Methods and Contrasts <a id="lora-relations" name="lora-relations"></a>

LoRA sits between full fine-tuning and the inference-time methods, and its
neighbours differ in where the parameters live.

**Against full fine-tuning ([Section 24.1](#sec_lm_full_finetuning)).** The loRA arm's question is whether a
low-rank update matches the full one within noise; the notebook's claim is
that attention plus MLP at rank 8 lands inside the full fine-tuning's
interval. The full fine-tuning's ledger and absorption arguments carry over:
the adapters are fp32 because of the absorption, the frozen base stays bf16,
and the memory saving is the difference between the fully unfrozen 9.5 GB and
the adapter arm's 1.35 GB. The forgetting question is the same: the adapter's
rank bounds the update's directions, and [Section 24.7](#sec_lm_merging) measures what the merged adapters
do.

**Against QLoRA ([Section 24.5](#sec_lm_qlora)).** QLoRA stores the frozen base in four bits and trains
the adapters in sixteen: the LoRA layer is the same, the base's storage
changes. The adapter's precision policy — fp32 on a bf16 base — is the mirror
of QLoRA's — fp32 adapters on a quantized base.

**Against the PEFT relatives.** The variant table of Section 24.4's relatives
subsection is the family: PiSSA (initialization), DoRA (magnitude-direction),
VeRA (shared factors), bottleneck adapters, prefix and prompt tuning, IA³
GaLore. The shared bookkeeping is the layer's; the differences are what each
changes.

**Against optimization methods.** GaLore projects the optimizer state rather
than the weights; LoRA projects the weight. The two are complementary axes:
GaLore's memory saving is the optimizer's, LoRA's is the whole trainable
state's.

**Against the RL chapters.** A LoRA policy in the RL chapters uses `lora_disabled` as the
reference: the reference policy is the base weights with the adapters off, at
no extra memory. The adapter's rank bounds the policy's displacement from the
base, which is a KL-like constraint in a parameter-space sense.

**Against the low-rank linear algebra ([Section 30.6](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-low-rank-updates)).** The Eckart–Young bound is the
section's mathematical reference: the truncation error is the tail of the
singular spectrum, and the low-rank update is the truncation's trainable
version.

### Limits of the Evidence <a id="lora-limits" name="lora-limits"></a>

The section's evidence is one model, one slice and about 180 steps.

**The scale.** Qwen3-0.6B-Base on a 1.5-million-token slice with rows of 1,024
and about 180 steps is a small run; the claims about rank, targets and scaling
are at this scale. The committed grid is the larger evidence for the
scaling-rule behavior, but the accuracy claims are the slice's.

**The fixed α.** α = 32 throughout; the scaling's ratio γ = α/r is the rule
under test, and a different α would move the effective rate. The claim about
the learning rate's rank variation is under α/r at this α.

**The seeds.** Seeds {0, 1, 2}; differences count only above twice the
across-seed standard deviation, and the notebook prints "agrees" or
"disagrees" against each source's claim. A comparison within the band is
"agrees", not "equal": the notebook's language states the interval's role.

**The checks' tolerances.** The layer's checks are exact (bitwise at B = 0),
the fp32 merge is within $10^{-5}$ of $\lVert y \rVert\_\infty$, PEFT agrees within $10^{-5}$ relative in fp32,
and the book checkpoint within bf16 tolerance with argmax above 99.9 percent.
The bf16 tolerance is the checkpoint comparison's; an adapter run at a
different precision would fail the check for reasons the tolerance does not
cover.

**The scaling derivations.** The one-step formulas are first-step statements;
the Adam moments' state and the later steps depend on the optimizer's
dynamics. The claim about the best learning rate's variation across ranks is
empirical, measured on the sweep, and the first-50-steps coincidence is the
first-step claim's evidence.

**The variants.** The relatives table is a map, not a benchmark: the section's
claims do not include DoRA, VeRA or IA³ accuracy; the exercises' DoRA check
against PEFT is the reference comparison. The family's ranking is not claimed,
and a claim about LoRA's rank is a claim about the plain LoRA's slice of the
family, not about its relatives.

### Open Questions: Low-Rank Adaptation <a id="lora-open" name="lora-open"></a>

The section's claims leave the questions the literature is working on.

The first is **what the rank should adapt to**. The notebook's rank range is
{1, 4, 16, 64} at a fixed budget; the literature's finding is that the useful
rank grows with the task's complexity and the data's size. A scaling law for
the rank — how the best rank moves with the task's intrinsic dimension and the
parameter budget — is not derived here; the grid is the empirical evidence.

The second is **the scaling's generality**. The one-step derivations are for
SGD and Adam at B = 0; the rank-stabilized option, the LoRA+ ratio and the
best learning rate are the section's empirical handles. Whether a scaling rule
exists that is rank-independent for any optimizer, and whether the rank's
effect on the optimum learning rate is a first-step artifact, is open.

The third is **the initialization**. The zero-B start is the section's
default; PiSSA, OLoRA and LoftQ (for quantified bases) start elsewhere. Which
initialization is better at which rank, and whether the initialization's gain
survives the adapter's full training, is the exercise's capture-ratio question
and the active literature's.

The fourth is **the adapters' combination**. Merging two adapters trained on
different tasks — the task-vector arithmetic of [Section 24.7](#sec_lm_merging) — and the question of
which pairs compose and which interfere, is the next section's question. The
low-rank structure suggests that adapters in the same subspace might add and
those in different subspaces might cancel; the section does not test it.

The fifth is **LoRA in the RL loop**. A LoRA policy with `lora_disabled` as its reference
is memory-efficient; whether the adapter's rank bounds the policy's drift from
the base in the KL's sense, and whether the RL optimizer's dynamics with a
low-rank policy differ from the full one's, is the bridge to [Chapter 25](09_rl.md#chap_lm_rl).

The sixth is **quantized bases and the merge**. [Section 24.5](#sec_lm_qlora) puts the base in four
bits; whether the merged weight of a quantized base is meaningful, and how the
adapter's delta interacts with the quantization grid, is the next section's
question and the section's `merged_weight` hook.

### A Checklist for a LoRA Run <a id="lora-checklist" name="lora-checklist"></a>

A reader planning a LoRA run can use the section's protocol as a checklist.

1. **Pick the target set and count the parameters.** The seven projections of
   the block; the count r(m + n) per layer and the trainable fraction; the
   parameter-count check against the expected sum (names mapped by `d2l.LORA_TARGETS`).
2. **Choose the scaling for the optimizer.** α/r (default) or α/√r (`rslora=True`);
   re-derive the first-step scaling for the optimizer in use; remember that
   changing r at fixed α/r changes the effective step size.
3. **Set the adapters' precision.** fp32 adapters on a bf16 base; the
   absorption argument of Section 24.1 is the reason; the T1 slot's 12 GiB is
   the ceiling; bf16 adapters with an fp32 master are not the default.
4. **Initialize as the section does.** A uniform in the kaiming range and B =
   0 so the adapter starts at the base bitwise; the PiSSA and other
   initializations are alternatives with their own checks.
5. **Tune the learning rate at the adapter's scale.** The best LoRA rate is
   about ten times the full fine-tuning rate; sweep it on validation.
6. **Test the factor learning-rate ratio.** The LoRA+ ratio {1, 16} at rank
   16; the paired comparison at the same budget.
7. **Run the checks first.** B = 0 equals the base bitwise; the gradient
   formulas against autograd to $10^{-6}$; PEFT's logits within $10^{-5}$ relative in fp32
   on three prompts; the state dict round-trips; `lora_disabled` reproduces the base
   logits.
8. **Merge in fp32 and cast once, or serve unmerged.** Check the merged and
   unmerged outputs in `eval()` within $10^{-5}$ of $\lVert y \rVert\_\infty$; unmerge within four ulp,
   bit-exact against the kept original.
9. **Keep the adapter separable.** The checkpoint stores A, B, rank, alpha,
   scaling rule and target names; the merged weight is a runtime tensor.
10. **Report the four fields.** Rank, target set, scaling, learning rate and
    seed; the parameter count; the memory; the seed spread against the claim's
    band; the "agrees" or "disagrees" against the source's claim.

The checklist's order is the order of failure: the parameter count and the
scaling come before the training, and the merge and the separable checkpoint
come before the serving. A reader who keeps the four fields of the claims
beside the checks has the section's protocol in a page.

### What the Section Establishes <a id="lora-closing" name="lora-closing"></a>

The section's exact content is a layer and a scaling rule. `d2l.LoRALinear` adds A (r ×
d_in) and B (d_out × r) with B = 0 and A uniform, computes y = Wx + γB(Ax)
with γ = α/r, keeps the adapters fp32 on a bf16 base, and supports merge,
unmerge, `merged_weight` and the `lora_disabled` reference context. A layer costs r(m + n) parameters;
rank 16 on all linear layers of Qwen3-0.6B is 10.09 million, 1.7 percent, with
attention-only at rank 16 and all-linear at rank 8 the matched-parameter
comparison. Under SGD one step scales as η γ² r and needs γ ∝ 1/√r; under Adam
as η γ r and needs γ ∝ 1/r; the default α/r (PEFT) or α/√r (`rslora=True`). The LoRA+
ratio balances the factors (η_B/η_A up to about 16), and the best LoRA
learning rate is about ten times the full fine-tuning's. Merge in fp32 and
cast once, or serve unmerged; bf16 merging loses deltas below half an ulp, and
dropout makes merged and unmerged agree only in evaluation mode. The relatives
table covers PiSSA, DoRA, VeRA, bottleneck adapters, prefix and prompt tuning,
IA³ and GaLore by what each changes and whether it can merge.

The notebook trains the ranks and target sets on the 1.5-million-token slice,
checks the layer against PEFT and the book checkpoint, and reports whether the
scaling rule matters at a fixed learning rate; the four claims are the matched
accuracy, the attention-only underperformance, the learning rate's rank
variation below two and the fixed-rate behavior of the two scalings. The
reader who wants the larger claim — that low-rank adapters match full
fine-tuning — should read the rank-8 claim as the quantification at this
model, this slice and this budget, with the scaling and target choices fixed
as the section fixes them.

### An Annotated Example: One LoRA Layer by Numbers <a id="lora-example" name="lora-example"></a>

A tiny layer makes the definitions concrete. Take W = [[1, 2], [3, 4]] (a 2 ×
2 weight: d_out = 2, d_in = 2), r = 1, α = 2 so γ = α/r = 2, and the factors A
= [[0.1, 0.2]] (1 × 2) and B = [[0.5], [−0.5]] (2 × 1). The product BA =
[[0.05, 0.1], [−0.05, −0.1]], and γBA = [[0.1, 0.2], [−0.1, −0.2]]. The merged
weight is W' = W + γBA = [[1.1, 2.2], [2.9, 3.8]]. For an input x = [1, 1]:
the base output Wx = [3, 7]; the adapter's term γB(Ax): Ax = 0.3, B(Ax) =
[0.15, −0.15], γB(Ax) = [0.3, −0.3], so the adapted output is [3.3, 6.7] — the
merged weight times x gives the same [3.3, 6.7]. That equality is the merge's
definition: the two paths compute the same function.

The **parameter count**: r(m + n) = 1 × (2 + 2) = 4 parameters for a 2 × 2
weight? The weight W has 4 entries and the correction has 4 entries at r = 1 —
the rank is the weight's full rank here, the case where LoRA's saving is nil.
At the real layer sizes — m = 2,048, n = 1,024, r = 16 — the correction is
49,152 against 2,097,152, 2.3 percent.

The **zero-B start**: with B = 0 the product BA is zero and the adapted output
equals the base's bitwise; A's first gradient is zero because B = 0, and the
first step moves only B. The **scaling**: at α = 32 and r = 16, γ = 2; the
update γBA is twice the product; changing r to 8 at the same α would set γ =
4, doubling the step size — the "changing r at fixed α/r silently changes the
scale" of the scaling subsection.

The **absorption check** on the toy: the merged weight's entries are of order
1 to 4; the bf16 ulp near 1 is 0.0078 and near 4 is 0.031; the delta's entries
of order 0.1 are well above the half-ulp, so a bf16 merge keeps them. At a
base weight of 0.01 and a delta of 10⁻⁵ the half-ulp is 3 × 10⁻⁵ and the delta
is lost; the fp32 merge keeps it.

The **unmerge**: subtracting γBA from the merged weight restores [[1, 2], [3,
4]] exactly in real arithmetic; in fp32 within four ulp of the original, and
bit-exact if the original was kept.

### Notation for This Section <a id="lora-notation" name="lora-notation"></a>

The section's symbols are the layer's and the scaling's. W is the frozen
weight with shape d_out × d_in (m × n); A is r × d_in and B is d_out × r; r is
the rank, α the LoRA alpha and γ = α/r (or α/√r) the scaling. The forward is y
= Wx + γB(Ax); the update is γBA. η is the learning rate, η_A and η_B the
factors' rates, g the loss's gradient on the output, x the input, σ the input
scale of the SGD formula, c the Adam formula's constant, c_A and c_B the
factors' coefficient norms. The singular values are σ_i, the rank-k truncation
is the Eckart–Young approximation, k the rank in that statement; the family's
parameters per layer are r(m + n) for LoRA and PiSSA, r(m + n) + n for DoRA,
O(n) for IA³, and 2dm for the bottleneck adapters. The targets are the seven
projections' names, mapped by `d2l.LORA_TARGETS`.

A table that reports a rank without its scaling and learning rate, or a
parameter count without the target set, is ambiguous in the way the notation
note exists to prevent; the committed tables name the rank, the targets, the
scaling and the learning rate in the header, and the adapter's state dict
names them too.

The state dict's fields are the notation's record: A and B are the factors, r
the rank, alpha the α, the scaling rule the string that picks γ = α/r or α/√r,
and target names the projection list. A reader loading an adapter should check
the scaling rule before trusting the numbers: an adapter saved under α/√r
loaded as α/r is a differently scaled update, and the check is the state
dict's own field. The checks' tolerances are the notation's second record:
bitwise at B = 0, $10^{-6}$ for the gradients, the fp32 merge within $10^{-5}$ of the
output's supremum norm, four ulp for unmerge, $10^{-5}$ relative for PEFT, and the
bf16 tolerancece with the argmax above 99.9 percent for the book checkpoint. A
comparison that does not name its tolerance is not the section's check.

### The Sweep Grid and Its Reading <a id="lora-sweeps-detail" name="lora-sweeps-detail"></a>

The committed grid `lm-ch07-lora-sweeps` is rank {1, 4, 16, 64} times three target sets times
two scalings times six learning rates, and reading it is a skill of its own.
The grid's **axes** are the four choices: the rank r, the target set
(attention only, attention plus MLP, all-linear with the output projection),
the scaling (α/r or α/√r) and the learning rate. Each cell holds the
validation loss and the seed spread of three seeds.

**Reading by rank** answers the capacity question: plot the best validation
loss per rank at the best rate. Under α/r the loss's dependence on rank is the
fixed-rate behavior's — stops improving as rank grows — or the optimum rate's
— nearly flat — depending on which rate the curve uses; the notebook reports
both. Under α/√r the loss's dependence on rank is the rank-stabilized one: the
same plot's slope is the claim. The rank-4 three-seed band is the yardstick: a
difference within the band is "agrees".

**Reading by targets** answers the matched-parameter question: the
attention-only arm at rank 16 and the all-linear arm at rank 8 are within 10
percent of each other's parameter count, and the grid's target rows compare
their best losses. Attention-only underperforming at matched parameters is the
claim; a reader who wants the target set's effect at fixed rank should read
the rank rows instead.

**Reading by scaling** answers the fixed-rate question: at the rank-4 optimum
rate, the α/r and α/√r rows' rank curves diverge as rank grows; the grid's two
scalings are the comparison. The scaling's pair is read at the fixed rate and
not at each one's best rate — at each one's own best rate the two can agree.

**Reading by rate** answers the optimum's question: the best rate per arm;
under α/r the best rate varies by less than a factor of two across ranks, and
the first-50-steps coincidence is the rate's rank-stability evidence. The
six-rate grid is coarse enough to see the optimum's movement and not the
optimal value; the claim is about the variation's size.

The **grid's reading in practice** is one comparison at a time: hold three
axes and read the fourth; the claims are the comparisons the notebook states,
and a reader quoting a grid cell should quote its rank, target set, scaling,
rate and seed spread. The committed grid is the surface; the claims are the
lines.

### Memory and Throughput of Adapters in Detail <a id="lora-memory-detail" name="lora-memory-detail"></a>

The adapter's memory advantage is the chapter's ledger with the adapters as
the trainable parameters, and the throughput's trade is the unmerged path's
extra multiply-adds.

**The memory.** The frozen base at bf16 is 596,049,920 × 2 = 1.19 GB for
Qwen3-0.6B. The adapters at rank 16 all-linear are 10.09 million at 16 bytes =
0.16 GB; at rank 64 they are 40.37 million at 16 bytes = 0.65 GB. The static
total is about 1.35 GB at rank 16 and 1.84 GB at rank 64, against the fully
unfrozen arm's 9.5 GB. The **activations** are the same order as the full
arm's for the same row length — the backbone's forward is unchanged — and the
logits term is the language-modeling loss's 6.2 GB at 4,096 tokens if the
budget is the full one; on the SFT slice the rows of 1,024 make the logits
term about 1.5 GB. The **T1 slot's 12 GiB** holds the base, the adapters, the
activations and the logits; the **12 GiB** ceiling is the reason the T1
slice's rows are 1,024.

**The throughput.** The unmerged forward adds d_out r + r d_in multiply-adds
per token per adapted layer. For the seven projections at rank 16 the
per-token extra is the sum of the projections' d_out·r + r·d_in: per layer q
2,048×16 + 16×1,024 = 49,152; k and v 1,024×16 + 16×1,024 = 32,768 each; o
1,024×16 + 16×2,048 = 49,152; gate and up 3,072×16 + 16×1,024 = 65,536 each;
down 1,024×16 + 16×3,072 = 65,536 — the same 360,448 as the parameter count.
Against the full forward's per-token multiply-adds of the projections — the
base weights' mn summed — the extra is a few percent at rank 16 and grows with
the rank. Merged, the extra is zero; unmerged, it is the price of switching
adapters without re-merging.

**The choice** is the deployment's: merged for one adapter, unmerged for
multiple adapters sharing a base ([Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving)), or merged for the memory-constrained
path. The notebook's merged/unmerged checks run in evaluation mode; a serving
stack that merges must do the merge in fp32.

### Deploying Adapters: Merged, Unmerged and Multiple <a id="lora-deploy" name="lora-deploy"></a>

Serving a LoRA model has three shapes, and the section's merge machinery
serves all three.

**One adapter, merged.** The adapter folds into the base weight; the served
model is a dense model identical to the base in shape. The checks: the merged
and unmerged outputs agree within $10^{-5}$ of $\lVert y \rVert\_\infty$ in fp32; the merged weight's bf16
cast keeps the deltas above the half-ulp threshold. The serving system knows
nothing of LoRA.

**One adapter, unmerged.** The base stays frozen and the adapter's factors
stay separate; the forward computes Wx + γB(Ax). The base is shared with other
uses; the adapter is a small state dict that can be loaded and unloaded; the
cost is the extra multiply-adds per token. `lora_disabled` gives the base policy at any
moment.

**Many adapters on one base.** The serving chapter's [Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving) is the section for
this shape: several adapters share the frozen base in the unmerged path, and
the batched forward selects the adapter per request. The committed `lm-lora-r1-demo` — a
150-step rank-8 adapter on the book's checkpoint — is the demo that chapter
loads. The multiple-adapter path's memory is one base plus the adapters' state
dicts; its throughput depends on how many requests share an adapter and how
the serving stack batches them.

**Quantized bases.** A four-bit base cannot merge the adapter in bf16; `merged_weight`
returns the merged tensor for a quantized base without mutating the
checkpoint, and the quantized path of [Section 24.5](#sec_lm_qlora) is the one that dequantizes inside
the matmul. The merge check against a quantized base is the section's hook to
the next.

**The deployment's checklist** is short: the adapter's state dict names its
rank, alpha, scaling rule and targets; the merge is fp32 and casts once; the
merged path is checked against the unmerged in evaluation mode; the adapter is
kept separable in the checkpoint; and the serving stack's configuration names
which shape it runs.

### Reading the Section's Claims <a id="lora-reading" name="lora-reading"></a>

The section's claims have the chapter's four-field form: a comparison, a
metric, a band and a seed rule.

The **matched-accuracy claim** is that attention plus MLP at rank 8 lands
inside the interval of [Section 24.1](#sec_lm_full_finetuning)'s full fine-tuning. The comparison is the adapter
arm against the full fine-tuning arm at the same 1.5-million-token budget; the
metric is the validation loss; the band is "inside the interval"; the seed
rule is three seeds and the "above twice the across-seed standard deviation"
threshold. The claim is a statement about the interval, not about equality: an
arm inside the full fine-tuning's interval "agrees".

The **attention-only claim** is that attention-only underperforms at matched
parameters: attention-only at rank 16 against all-linear at rank 8, within 10
percent of each other's trainable count, compared on the same budget. A reader
who wants the target set's effect at fixed rank reads the rank rows instead;
the claim's comparison is the matched-parameter one.

The **learning-rate claim** is that under α/r the best learning rate varies by
less than a factor of two across ranks and the first 50 steps nearly coincide.
The comparison is the ranks' best rates on the sweep; the metric is the
validation loss; the band is the factor of two; the seed rule is the
three-seed curve. The first-50-steps coincidence is the first-step scaling
derivation's evidence.

The **fixed-rate claim** is that at the fixed rate α/r stops improving as rank
grows while α/√r keeps improving over part of the range or diverges at rank
64, whichever the run shows. The claim's "or" is deliberate: the notebook
reports the direction it measures, and a reader should quote the measured
direction, not the disjunction. The fixed-rate slice's ranks {1, 8, 64} at the
rank-4 optimum rate is the comparison.

The **negative claims** are part of the record: bf16 merging loses deltas
below half an ulp; dropout makes merged and unmerged agree only in evaluation
mode; changing r at fixed α/r changes the effective step size; and the
relatives table is a map, not a benchmark. Each has a derivation or a check.

The **reporting discipline** is the "agrees" or "disagrees" printed against
each source's claim: the notebook compares its interval with the source's
claim and prints the verdict rather than silently reconciling. A reader
quoting a claim should quote the verdict with it.

### What the Section Establishes, Continued <a id="lora-closing2" name="lora-closing2"></a>

Two consequences are worth writing down. The first is the **procedure's
transfer**: the layer, the scaling rule, the checks and the sweep's reading
are independent of the model; what does not transfer is the rank's number. A
reader on another model should recompute the parameter count per layer from
its dimensions and re-run the sweep; the rank-8 claim is Qwen3-0.6B's.

The second is the **cost's shape**: the adapter arm's static memory is 1.35 GB
against the full arm's 9.5 GB, the adapters are 1.7 percent of the parameters
at rank 16, and the merged serving path is free at inference. These are the
quantities a deployment counts: the training cost's savings and the serving
cost's zero for the single-adapter case. The unmerged path's extra
multiply-adds are the price of many adapters.

The **practical rule** is the one the checks suggest: init at zero so the base
is the start, keep the adapters fp32, pick the scaling for the optimizer, tune
the rate at the adapter's scale, merge in fp32 and check in evaluation mode,
and keep the adapter separable. The next section puts the base in four bits
and asks the same questions with a quantized frozen weight; the layer and the
scaling rule are unchanged.

The section's one-sentence rule is the layer's formula: keep the base frozen,
add a rank-r update to each chosen projection with γ = α/r, initialize the
update at zero, keep the factors in fp32, pick the scaling by the optimizer,
merge in fp32 or serve unmerged, and report the rank, targets, scaling, rate
and seed beside every loss. A run that does those has the section's method; a
claim beyond its interval is the reader's to make.

The section's numbers to remember: 10.09 million parameters at rank 16 on all
linear layers, 1.7 percent of Qwen3-0.6B; 1.35 GB of static memory against the
9.5 GB of full fine-tuning; γ = α/r under Adam and α/√r under SGD; the LoRA+
ratio up to 16 and the adapter learning rate about ten times full
fine-tuning's; fp32 merge and a cast once; and the rank-8 matched arm inside
the full fine-tuning's interval. The reader who remembers those has the
section's quantities; the tables have their intervals.

A final reading note: the section's claims are at a small scale — one model, a
1.5-million-token slice, about 180 steps — and the quantities above are the
scale's. The method transfers; the numbers are the instance, and a reader on a
larger model or a larger slice should re-run the sweep before quoting them.
The sweep's grid is committed and the checks are pure functions, so the
re-run's first step costs minutes and its second step the slice's budget. The
checks fail fast on a bug in the layer before any training starts, which is
the section's reason for them, and the reader who runs them first knows which
side of the layer a failure is on, before any of the numbers are trusted.

### Rank, Data and the Intrinsic Dimension <a id="lora-rank-data" name="lora-rank-data"></a>

The rank is the section's capacity dial, and the reason it works is the
intrinsic-dimension view of fine-tuning.

**The intrinsic-dimension hypothesis** is that a pretrained model's adaptation
to a task lives in a subspace much smaller than its parameter space: the task
can be solved by moving the weights along a few directions, and a low-rank
parameterization of each layer's update is a concrete way to restrict the
movement to those directions. The hypothesis is tested by the spectrum: the
section's opening cell takes a full fine-tuning delta, reads its singular
values, and finds that they fall off within a few dozen directions — the
energy the top k directions capture is the Eckart–Young truncation's, and the
rank the sweep needs is that spectrum's knee.

**What the rank bounds** is precise: the update ΔW = γBA has rank at most r,
so its column space lies in B's r-dimensional span and its row space in A's. A
task that needs a rank-k direction of the weight's mapping cannot be
represented at r < k; a task whose delta's spectrum has most energy in a few
directions is well represented at small r. The sweep's curves are the
empirical version of that statement: the validation loss against the rank
flattens where the delta's spectrum flattens.

**The rank's interaction with data** is the open part. The literature reports
that the useful rank grows with the task's complexity and the size of the
training set: more data lets the adapter use more directions, and a simpler
task needs fewer. The notebook's slice is 1.5 million tokens — small enough
that a rank-8 all-linear adapter is the matched arm — and its grid's rank rows
are at that budget. A reader whose task has more data should read the rank
curve as this budget's and sweep the rank on the larger set.

**The rank's interaction with the targets** is the second axis: the rank is
per layer, and the seven projections' spectra differ. A sweep that adapts all
seven at one rank spends the same rank on each; a per-target rank allocation
is a finer instrument the section does not test. The matched-parameter
comparison — attention-only at rank 16 against all-linear at rank 8 — is the
coarse version of the question: where should the parameter budget go, more
rank on fewer projections or less rank on more.

**The rank's cost** is linear in the parameter count: r(m + n) per layer, so
doubling the rank doubles the adapter's parameters and memory. At rank 16
all-linear the adapter is 1.7 percent of the model; at rank 64 it is 6.8
percent; the memory ledger's 0.16 GB becomes 0.65 GB. The cost's side of the
dial is the ledger's, and the benefit's side is the sweep's.

### What the Notebook Measures <a id="lora-notebook" name="lora-notebook"></a>

The notebook asks at which rank and targets LoRA matches full fine-tuning
within noise, and whether the scaling rule matters at a fixed learning rate.
It trains Qwen3-0.6B-Base on a 1.5M-token slice of `lm-sft-mix-v0`, rows of
1,024 tokens, 8 rows per step (about 180 steps), 3% warm-up, linear decay,
fp32 adapters on a bf16 base, $\alpha = 32$, seeds {0, 1, 2}. The live T1 slice
runs rank {4, 64} crossed with targets {attention, all} under $\alpha / r$ at
three learning rates, full fine-tuning at two, the learning-rate ratio {1, 16}
at rank 16, and the fixed-rate slice (all linear layers, rank {1, 8, 64} under
both scalings at the rank-4 optimum); the full grid (rank {1, 4, 16, 64} times
three target sets times two scalings times six rates) is committed as
`lm-ch07-lora-sweeps`.

The checks are the layer's properties: with $B = 0$ the output equals the base
bitwise; the gradient formulas match autograd on a $4 \times 3$ example to
$10^{-6}$; fp32 merged against unmerged is within $10^{-5}$ of
$\lVert y \rVert\_\infty$ and unmerge within four ulp; PEFT's logits agree
within $10^{-5}$ relative in fp32 on three prompts; the book checkpoint's
adapter agrees within bf16 tolerance with argmax above 99.9%; the state dict
round-trips; and `lora_disabled` reproduces the base logits exactly.

The claims that survive the noise are four: attention plus MLP at rank 8
lands inside the interval of [Section 24.1](#sec_lm_full_finetuning); attention-only underperforms at matched
parameters; under $\alpha / r$ the best learning rate varies by less than a
factor of two across ranks and the first 50 steps nearly coincide; and at the
fixed rate $\alpha / r$ stops improving as rank grows while $\alpha / \sqrt{r}$
keeps improving over part of the range or diverges at rank 64, whichever the
run shows. Differences count only above twice the across-seed standard
deviation, and the notebook prints "agrees" or "disagrees" against each
source's claim. The reused pieces are `d2l.sft_train`, `d2l.render_chat`,
`d2l.ft_memory` (which gains `lora_r` and `lora_targets`) and
`d2l.load_qwen3`. A 150-step rank-8 adapter on the book's checkpoint is
committed as `lm-lora-r1-demo` for [Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving) (Serving Many Adapters). The T1 slot
allows at most 12 GiB; a bf16 base with fp32 adapters pays for casts, and bf16
adapters with an fp32 master are not recommended.

<!-- Figure slot: fig_lm_lora_merge: the adapter beside the frozen weight and the merged matrix. -->
<!-- Figure slot: fig_lm_lora_targets: best validation loss against trainable parameters per target set, with full fine-tuning. -->
<!-- Figure slot: fig_lm_lora_fixedlr: validation loss against rank at the fixed rate for both scalings with the rank-4 three-seed band. -->

### Summary <a id="summary-4" name="summary-4"></a>

- `d2l.LoRALinear` adds rank-$r$ factors $A$ and $B$ with $A$ uniform and
  $B = 0$, computes $y = W x + \gamma B (A x)$ with $\gamma = \alpha / r$,
  keeps the adapters fp32 on a bf16 base, and supports merge, unmerge,
  `merged_weight` and the `lora_disabled` reference context.
- A layer costs $r(m + n)$ parameters; rank 16 on all linear layers of
  Qwen3-0.6B is 10.09M, 1.7% of the model; attention-only and attention plus
  MLP are compared at matched parameters.
- Under SGD one step scales as $\eta \gamma^2 r$ and needs
  $\gamma \propto 1/\sqrt{r}$; under Adam it scales as $\eta \gamma r$ and
  needs $\gamma \propto 1/r$. The default is $\alpha / r$; `rslora=True` gives
  $\alpha / \sqrt{r}$.
- The LoRA+ ratio balances the two factors' rates and favors $\eta\_B / \eta\_A$
  up to about 16; the best LoRA learning rate is about ten times full
  fine-tuning's.
- Merge in fp32 and cast once, or serve unmerged; bf16 merging loses deltas
  below half an ulp, and dropout makes merged and unmerged agree only in
  evaluation mode.
- The relatives table covers PiSSA, DoRA, VeRA, bottleneck adapters, prefix and
  prompt tuning, IA³ and GaLore by what each changes and whether it can merge.
- The notebook trains ranks and target sets on a 1.5M-token slice, checks the
  layer against PEFT and the book checkpoint, and reports whether the scaling
  rule matters at a fixed learning rate.

- `d2l.LoRALinear` adds A (r × d_in) and B (d_out × r) with A uniform and B = 0, computes y
  = Wx + γB(Ax) with γ = α/r, keeps the adapters fp32 on a bf16 base, and
  supports merge, unmerge, `merged_weight` and the `lora_disabled` reference context.
- A layer costs r(m + n) parameters; rank 16 on all linear layers of
  Qwen3-0.6B is 10,092,544 (1.7 percent): query 49,152, key and value 32,768
  each, output 49,152, gate, up and down 65,536 each per layer; attention-only
  at rank 16 is 4.59M and all-linear at rank 8 is 5.05M, the matched
  comparison.
- Under SGD one step scales as η γ² r and needs γ ∝ 1/√r; under Adam it scales
  as η γ r and needs γ ∝ 1/r; the default is α/r (PEFT) and `rslora=True` is α/√r; the
  rank-256-to-rank-1 ratio is about 200 at γ = 1, about 0.8 under α/√r with
  SGD and about 17 under α/√r with Adam.
- The LoRA+ ratio η_B/η_A up to about 16 balances the factors, and the best
  LoRA learning rate is about ten times the full fine-tuning's; under α/r the
  best rate varies by less than a factor of two across ranks and the first 50
  steps nearly coincide.
- Merge in fp32 and cast once, or serve unmerged; bf16 merging loses deltas
  below half an ulp, dropout makes merged and unmerged agree only in
  evaluation mode, and the checks are 10⁻⁵ of ‖y‖∞ in fp32, four ulp for
  unmerge, PEFT within 10⁻⁵ relative and the book checkpoint above 99.9
  percent argmax.
- The relatives table covers PiSSA (initialization from top singular
  directions), DoRA (magnitude and direction, r(m+n)+n), VeRA (shared random
  factors, small vectors), bottleneck adapters (2dm), prefix and prompt
  tuning, IA³ (O(n) per channel) and GaLore (optimizer state projected), by
  what each changes and whether it merges.
- The notebook trains ranks and targets on a 1.5M-token slice of `lm-sft-mix-v0` (rows of
  1,024, 8 rows per step, about 180 steps, α = 32, seeds {0, 1, 2}), commits
  the full grid as `lm-ch07-lora-sweeps`, and reports attention+MLP rank 8 inside the full
  fine-tuning interval, attention-only below at matched parameters, and the
  two scaling rules' fixed-rate behavior.
- The T1 slot is at most 12 GiB; a 150-step rank-8 adapter is committed as `lm-lora-r1-demo`
  for Section 30.9.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(derive) The one-step variance argument.** Derive the SGD and Adam
   one-step output changes from $B = 0$ and the scaling rules they imply, and
   evaluate the rank-256-to-rank-1 ratio at the chapter's dimensions.
1. **(derive) The LoRA+ ratio.** Derive $\lVert c\_A \rVert / \lVert c\_B \rVert$
   after two SGD steps and the learning-rate ratio it recommends.
1. **(derive) DoRA's gradient identity.** Show that the direction update is
   orthogonal to the direction, and state what `detach_norm` drops from the
   gradient.
1. **(derive) PiSSA's capture ratio.** Derive the fraction of a weight's
   spectral energy captured by a rank-$r$ PiSSA initialization and compare it
   with a random initialization at the same rank.
1. **(measure) A DoRA layer against PEFT.** Implement `d2l.DoRALinear` and
   compare it with PEFT's `use_dora=True`, recording whether the norm axis and
   the detach conventions agree.
1. **(measure) What survives a bf16 merge.** Measure the fraction of a trained
   delta that survives merging into a bf16 weight, against delta magnitude and
   base weight scale.
1. **(open) GaLore against LoRA.** Compare GaLore's optimizer-state memory
   with LoRA's at matched quality on Qwen3-0.6B, and state the regime in which
   each wins.
1. **(derive) The per-layer parameter count.** For Qwen3-0.6B's dimensions
   (hidden 1,024, head dimension 128, 8 key-value heads, intermediate 3,072,
   28 layers), compute the rank-16 counts of the seven projections (49,152;
   32,768; 32,768; 49,152; 65,536; 65,536; 65,536 per layer), the 360,448
   per-layer sum and the 10,092,544 total, and compare with attention-only at
   rank 16 (4,587,520) and all-linear at rank 8 (5,046,272).
1. **(derive) The one-step scaling rules.** Derive the SGD and Adam one-step
   output changes from B = 0, show that rank independence needs γ ∝ 1/√r under
   SGD and γ ∝ 1/r under Adam, and evaluate the rank-256-to-rank-1 ratio at
   d_in = 1,024, d_out = 512 for γ = 1 and for α/√r with both optimizers
   (about 200, 0.8 and 17).
1. **(derive) Merge equivalence.** Show that (W + γBA)x = Wx + γB(Ax) and that
   unmerging restores W exactly in real arithmetic; compute the 2 × 2 toy (W =
   [[1, 2], [3, 4]], A = [[0.1, 0.2]], B = [[0.5], [−0.5]], r = 1, α = 2) and
   its merged weight [[1.1, 2.2], [2.9, 3.8]].
1. **(derive) The scale of changing r.** Show that changing r from 16 to 8 at
   fixed α = 32 changes γ from 2 to 4, and state what happens to the first
   step's output change under α/r; explain why comparing ranks at one rate at
   fixed α/r is a comparison of two effective step sizes.
1. **(measure) The fixed-rate slice.** On the committed grid `lm-ch07-lora-sweeps`, report
   validation loss against rank for both scalings at the rank-4 optimum (all
   linear layers, ranks {1, 8, 64}); state whether α/r stops improving while
   α/√r keeps improving or diverges at rank 64.
1. **(measure) The LoRA+ ratio.** Compare the learning-rate ratio {1, 16} at
   rank 16 at the same budget, report the paired difference and the seed
   spread, and say whether the experiment supports a larger rate on B.
1. **(check) PEFT equivalence.** Load the same configuration in PEFT (`LoraConfig(r=16, lora_alpha=32, target_modules='all-linear', use_rslora=...)`) and
   compare logits on three prompts within $10^{-5}$ relative in fp32; then check the
   book checkpoint's adapter within bf16 tolerance and argmax agreement above
   99.9 percent.
1. **(open) PiSSA against zero-B initialization.** Compute the capture ratio
   of the top-r singular pairs and run a matched-rank PiSSA arm against the
   zero-B arm; report whether the initialization's gain survives the full
   adapter training and what the rank's effect is.

## Quantized Fine-Tuning <a id="sec_lm_qlora" name="sec_lm_qlora"></a>

Qwen3-8B in bf16 is 16.4 GB of weights, more than a 15 GiB slot before a
single activation, and under [Section 24.4](#sec_lm_lora) those weights
never change: only the adapters train. Quantized fine-tuning stores those
frozen weights at a few bits each and keeps the adapters in sixteen. The
opening cell quantizes one projection to 16 levels, prints the error, and shows
that a block of 64 values with one scale rounds most of a block to zero when a
single outlier sets the scale. The question is how much of the quantization
error the adapter must absorb, which the LoftQ cell answers.

### Integer Grids and the QTensor Layout <a id="qlora-grids" name="qlora-grids"></a>

Two grids cover most of the part. An absmax grid maps each block by one scale
to integer codes; an affine grid stores a scale and a zero point, so a range
that does not straddle zero is not wasted. Per-tensor scales share one range
over the whole matrix; per-block scales give each block of $B$ consecutive
values its own. The book's container is `d2l.QTensor`, whose fields are
`codes`, `scales`, `zeros`, `block_size`, `shape` and `bits`. Its layout is a
contract with the inference chapters: codes pack two per byte along the input
dimension, the even element sits in the high nibble, one scale per block of
64, and the block axis runs along the last dimension. Every Qwen3 projection
width, 1,024 to 12,288, is a multiple of every block size in {16, 32, 64, 128,
256}, and `n % block_size != 0` raises rather than padding silently.

```python
q = d2l.quantize_blockwise(W, block_size=64)   # codes, scales in a QTensor
W_hat = d2l.dequantize(q)                      # measure error against W
assert q.codes.dtype == torch.uint8            # two 4-bit codes per byte
```

Error is reported on three scales: the relative Frobenius error of the
dequantized weight against the original, the signal-to-quantization-noise ratio
that puts it on a decibel scale, and the per-block guarantees — the block's
largest-magnitude element is represented exactly, zero is represented exactly,
and every block's error is bounded by its own range. The uniform error
$\Delta^2 / 12$ and the blockwise absmax error
$(1 - 1/B)\\,\mathbb{E}[a\_B^2] / (12 q\_{\max}^2)$ for a block of range $a\_B$
are restated from the low-precision training section; the variance of the
error grows with the ratio of the outliers to the block's step. Pack and unpack
are checked to be exact.

### NF4 and Double Quantization <a id="qlora-nf4" name="qlora-nf4"></a>

NF4 is a codebook grid rather than a uniform one: its 16 levels sit at the
quantiles of a standard normal distribution, normalized by the block's absolute
maximum, so that each level is used about equally often on Gaussian weights.
The notebook reproduces its 16 values, from $-1$ through $-0.6962$ to $0.7230$
and $1$, from the inverse normal CDF with offset $0.9677$, and compares them
with bitsandbytes' table to $10^{-7}$. NF4 is the answer to a question about
entropy rather than about squared error. Equal-probability bins maximize the
code entropy, $\log\_2 k$ bits, while Lloyd-Max centroids minimize the mean
squared error. For a Gaussian with $k = 16$, the Lloyd-Max grid has error
$0.0095\sigma^2$ and entropy 3.77 bits, while the equal-probability grid with
centroid levels has error $0.0222\sigma^2$ and entropy 4.00 bits. With four
levels on a standard normal, the equal-probability boundaries are at
$\pm 0.674$ with centroids $\pm 0.32$ and $\pm 1.27$, against Lloyd-Max
boundaries at $\pm 0.98$ with levels $\pm 0.45$ and $\pm 1.51$. On Gaussian
blocks of $B = 64$, the measured errors are 0.0116 for int4, 0.0084 for NF4 and
0.0076 for a fitted grid, in units of $\sigma^2$.

The scales are a cost of their own. An fp32 scale per 64 weights adds
$32/64 = 0.5$ bits to the 4-bit code, so NF4 with fp32 scales is 4.5 bits per
parameter. **Double quantization** quantizes the scales themselves: blocks of
256 scales are stored as 8-bit values around their mean, with one fp32 absolute
maximum per 256-scale block. Each 8-bit scale is shared by 64 weights, adding
$8/64 = 0.125$ bits, and the fp32 block scale adds $32/(256 \cdot 64) \approx 0.002$ bits, for 4.127 bits per parameter in all. Integer four-bit weights with
fp16 scales in groups of 128 are $4 + 16/128 = 4.125$ bits. "Four-bit" is
therefore a code width, not a file size: the scales add 0.125 to 0.5 bits, and
the embedding and head stay in bf16.

### Dequantize inside the Matmul <a id="qlora-kernel" name="qlora-kernel"></a>

The memory benefit survives only if the dequantized weight is never
materialized and saved for backward. The forward pass of `QuantLinear` runs a
custom autograd function that receives the packed `QTensor` and the activation
inputs, dequantizes blocks inside the matrix multiply, and saves the codes and
scales for backward rather than a full bf16 weight; gradients flow to the
adapters and never to the codes, so the weight gradient is `None`. If an
ordinary autograd `dequantize` sits in the forward pass, autograd saves the
dequantized weight for its backward and the memory advantage is erased — an
easy mistake that leaves the loss unchanged and the memory higher.

The checks fix the behavior exactly: `QuantLinear`'s forward equals
`F.linear(x, dequantize(q))` bit for bit, its backward agrees to $10^{-5}$ in
fp32, the weight gradient is `None`, the codes are byte-equal after ten
training steps and the adapter gradients stay finite. The custom function's
peak memory is below the naive path's on eight stacked blocks. What stays in
bf16 is the embedding and the output head: on Qwen3-8B they are 1.24 billion
parameters and take 2.48 GB, 41% of the quantized weights' bytes, and that
share is why quantizing the linear layers alone caps the savings. Nibble order
and block axis differ between libraries, so agreement with bitsandbytes is
asserted on bytes, not on reconstructed floats.

### LoftQ and the Three Deployments <a id="qlora-loftq" name="qlora-loftq"></a>

Quantizing a weight introduces an error, and an adapter initialized at zero
begins by learning to correct an error it could have been told about.
**LoftQ** alternates quantization and a rank-$r$ singular value decomposition
of the residual: quantize the weight, take the top-$r$ singular directions of
the difference between the weight and its dequantization as the adapter's
initialization, subtract them, and quantize the rest again, for a handful of
iterations (five in the notebook). The adapter then starts by absorbing the
quantization error; its first-iteration error is at most the plain quantization
error on 20 weights. LoftQ reduces the step-0 loss gap and changes the
learning-rate sensitivity; at the end of training its advantage over ordinary
QLoRA is smaller or absent.

The optimizer states are a smaller version of the same story. AdamW's two
moments are 8 bytes per trainable parameter in fp32; blockwise 8-bit optimizer
states store them in about 2 bytes, with the blocks quantized to 8 bits, and a
paged optimizer moves them to host memory when a spike would overflow the GPU.
Both are one paragraph of the recipe and one flag in the library
(`paged_adamw_8bit`), not a change to the objective.

The result can be deployed in three ways that are three different models.
Keeping the quantized base plus the adapter unmerged uses the least memory, and
dequantizes blocks on the fly in the kernel; merging the adapter into the
dequantized bf16 base produces a bf16 model with the quantization error of the
base frozen in; merging and then requantizing adds a second quantization error
on top. The notebook reports the adapter-on-quantized and merged-bf16 models
separately — never "merge into NF4" — because their weights and their outputs
differ.

### Quantization Basics: Grids, Blockwise and Error <a id="qlora-quant-basics" name="qlora-quant-basics"></a>

A quantizer maps a weight to an integer code in a grid, and the dequantizer
maps the code back; the pair is a rounding to a finite set of levels, and its
error is the difference between the weight and its reconstruction. Two grids
cover most of the part. An **absmax grid** maps a block by one scale to signed
integer codes: with the block's absolute maximum a and a q_max-level integer
range, the scale is a/q_max and the code is w divided by the scale, rounded
and
clamped. An **affine grid** stores a scale and a zero point: the block's range
[min, max] maps onto the integer range [0, 2^b − 1], so a range that does not
straddle zero is not wasted on the signs, and zero is represented exactly. The
**per-tensor** scale shares one range over the whole matrix; the **per-block**
scale gives each block of B consecutive values its own range and step.

The **error's statistics** follow from the step. A uniform grid with step Δ
rounds each weight to the nearest level; the rounding error is uniform on
[-Δ/2, Δ/2] in the ideal model, with variance Δ²/12. The uniform error Δ²/12
is the section's baseline. For the **absmax blockwise** grid the step is the
block's range a_B divided by the q_max levels, so the error's variance is

$$\frac{(1 - 1/B)\\, \mathbb{E}[a\_B^2]}{12 q\_{\max}^2},$$

the section's blockwise formula: the factor (1 − 1/B) accounts for the one
element (the block's maximum) that is represented exactly and contributes no
error, and the variance grows with the ratio of the outliers to the block's
step. The formula's lesson is the opening cell's: a block of 64 values with
one
outlier has its scale set by the outlier, its step is large, and most of the
block's small values round to zero.

**The metrics** are three. The relative Frobenius error ‖W − Ŵ‖_F/‖W‖_F is
the dequantized weight's error against the original; the
signal-to-quantization-
noise ratio puts the same ratio on a decibel scale, 20 log₁₀(‖W‖/‖W − Ŵ‖); and
the per-block guarantees are the statements that hold block by block: the
block's largest-magnitude element is represented exactly (it sets the scale),
zero is represented exactly (its code is 0 on the absmax grid), and every
block's error is bounded by its own range.

**The container** is `d2l.QTensor`, whose fields are `codes`, `scales`,
`zeros`, `block_size`, `shape` and `bits`. Its layout is a contract with the
inference chapters: codes pack two per byte along the input dimension, the
even
element sits in the high nibble, one scale per block of 64, and the block axis
runs along the last dimension. Every Qwen3 projection width, 1,024 to 12,288,
is a multiple of every block size in {16, 32, 64, 128, 256}, and a width that
is
not a multiple raises rather than padding silently. The **packing** is exact:
pack then unpack returns the codes bitwise, checked. The **quantization entry
points** are `d2l.quantize_blockwise(W, block_size=64)` and
`d2l.dequantize(q)`; the cell measures the error against W.

**The block size** trades the scale overhead against the error. A smaller
block
gives each block a narrower range and a smaller step — less error — at the
cost of more scales; a larger block shares one range and one scale over more
values and loses to the outliers. The notebook's error table — `lm-ch07-quant-errors`,
per tensor, on Qwen3-0.6B and 1.7B weights — is the measurement, and the
accounting of the scales is the double-quantization subsection's.

### NF4, Lloyd-Max and Entropy in Detail <a id="qlora-nf4-detail" name="qlora-nf4-detail"></a>

NF4 is a codebook grid rather than a uniform one: its 16 levels sit at the
quantiles of a standard normal distribution, normalized by the block's
absolute
maximum, so that each level is used about equally often on Gaussian weights.
The notebook reproduces its 16 values — from −1 through −0.6962 to 0.7230 and
1 — from the inverse normal CDF with offset 0.9677 and compares them with
bitsandbytes' table to $10^{-7}$.

**The construction** is the normal quantile rule. Divide the standard normal's
mass into 16 equal-probability cells: the cell boundaries are the quantiles at
(i + 0.5)/16 for i = 0, …, 15; take the inverse normal CDF there; and
normalize
so that the largest magnitude is 1 (the offset 0.9677 is the normalization
constant the paper uses). The levels are not the centroids of the cells — the
paper's grid is the quantile grid — and the result is a 16-level codebook
whose
levels cluster near zero (where the normal's mass is) and spread in the tails.
On a Gaussian weight block, the absmax scaling maps the block into [-1, 1] and
NF4's levels are used about equally often, which is the entropy statement.

**Entropy against squared error.** NF4 answers a question about entropy rather
than about mean squared error. The equal-probability bins maximize the code
entropy, log₂ k bits: with 16 equally likely codes the entropy is 4 bits. A
Lloyd-Max quantizer instead minimizes the mean squared error: its levels are
the conditional means of the bins and its boundaries the midpoints between
them, found by iterating. For a Gaussian with k = 16 levels, the Lloyd-Max
grid
has error 0.0095σ² and entropy 3.77 bits, while the equal-probability grid
with
centroid levels has error 0.0222σ² and entropy 4.00 bits: the entropy-maximal
grid pays in distortion, the distortion-minimal grid pays in entropy. With
four levels on a standard normal the difference is visible in the levels: the
equal-probability boundaries are at ±0.674 with centroids ±0.32 and ±1.27,
against the Lloyd-Max boundaries at ±0.98 with levels ±0.45 and ±1.51.

**The measured errors** on Gaussian blocks of B = 64 are 0.0116 for int4,
0.0084 for NF4 and 0.0076 for a fitted grid, in units of σ². The fitted grid's
0.0076 is the Lloyd-Max fit to the actual distribution; NF4's 0.0084 is the
quantile codebook with its levels fixed a priori; int4's 0.0116 is the uniform
grid, the worst of the three. The ordering is the section's error claim: NF4
gives lower weight and output error than int4 at equal storage, with the loss
gap following in direction.

**What NF4 is not** is a Lloyd-Max quantizer: its levels do not minimize the
squared error and the fitted grid does better on the measurement. Its
advantage
is that the levels are fixed, shared across every block and every model, with
no per-block table to store; the codebook is four bits of code and nothing
else. The **asymmetry** of the levels around zero — the grid is not symmetric
—
is the quantile rule's consequence; the grid's maximum magnitude is 1 and the
zero level is exactly 0 (the middle of the 16 values), so the per-block
guarantee that zero is exact holds.

### Scales, Double Quantization and the Bit Accounting in Detail <a id="qlora-scales" name="qlora-scales"></a>

The scales are a cost of their own, and the section's bit accounting is the
arithmetic that turns a code width into a storage size. A block of B weights
carries one scale; an fp32 scale is 32 bits, so the scale's share is 32/B bits
per weight: at B = 64, 0.5 bits, and NF4 with fp32 scales is 4.5 bits per
parameter. The **double quantization** quantizes the scales themselves: blocks
of 256 scales are stored as 8-bit values around their mean, with one fp32
absolute maximum per 256-scale block. Each 8-bit scale is shared by 64
weights, adding 8/64 = 0.125 bits, and the fp32 block scale adds
32/(256 × 64) ≈ 0.002 bits, for 4.127 bits per parameter in all: 4 for the
codes, 0.125 for the quantized scales, 0.002 for the block scales. Integer
four-bit weights with fp16 scales in groups of 128 are 4 + 16/128 = 4.125
bits:
the two formats land within 0.002 bits of each other by different routes.

**The general formula** is bits per parameter = b + s_scale/B + s_block/(B ×
number of scales per block): with b the code width, s_scale the scale's bits
and s_block the block-scale's bits. The table of common formats: int4 with
fp32 per-tensor scales ≈ 4.0000 + 32/(number of weights) ≈ 4; int4 with fp16
group-128 scales 4.125; NF4 with fp32 block-64 scales 4.5; NF4 with double
quantization 4.127; NF4 with 8-bit scales of block-32 groups 4.25. The formula
is the arithmetic the exercise's "bits saved by double quantization" uses:
4.5 − 4.127 = 0.373 bits per parameter, which for the 6.95 billion linear
parameters of Qwen3-8B is 0.373 × 6.95 × 10⁹ / 8 bytes ≈ 0.32 GB.

**"Four-bit" is a code width, not a file size:** the scales add 0.125 to 0.5
bits, and the embedding and head stay in bf16. On Qwen3-8B the embedding and
the tied head are 1.24 billion parameters at 2 bytes = 2.48 GB, 41 percent of
the quantized weights' bytes; the 6.95 billion linear parameters at 4.127 bits
are 3.59 GB (3.34 GiB). The static total is about 5.7 GiB for the headline 8B
run, against the 16.4 GB of the bf16 weights — the difference the 15 GiB slot
turns on. The **share** is why quantizing the linear layers alone caps the
savings: leaving 41 percent of the weights in bf16 means the ceiling is the
3.34 GiB of the quantized part plus the 2.48 GB of the rest, not the 4 bits'
naive 2.05 GB for the whole model.

**The worked tensor.** Qwen3-8B's `down_proj` has 50,331,648 parameters
(shape 4,096 × 12,288? the exercise states the count). In bf16 it is
2 bytes × 50,331,648 = 100.66 MB. In NF4 its codes are 4 bits × 50,331,648 =
25.17 MB, its fp32 scales (one per 64) are 786,432 × 4 = 3.15 MB and the total
is 28.31 MB. With double quantization the scales are 8 bits (0.79 MB) plus a
block scale per 256 (3,072 × 4 = 12 KB), and the total is 25.97 MB: the
exercise's
25.96 MB to rounding. The example is the accounting in one tensor: 100.66 →
28.31 → 25.96 MB.

**The block size's trade**: the scales' share falls as B grows (32/B bits) and
the error rises as the block's range is set by more values; the notebook's
error table and the block-size figure are the two sides. The **`fake_quant_fp4`
row** of the storage table is the MXFP4-like format of
[Section 21.3](05_pretraining.md#sec_lm_low_precision): a
simulated low-precision format for the comparison, not a stored one.

The **embedding's precision** is a choice the section makes: the embedding
lookup and the head's projection stay in bf16 because the head's projection
is the logits' last matrix and the embedding's rows are read once per token;
quantizing them saves the 2.48 GB but the notebook does not. The alternative
is the inference chapters' subject; the headline's accounting is the linear
layers at 4.127 bits and the rest at bf16.

### Fused Dequantization and Autograd in Detail <a id="qlora-kernel-detail" name="qlora-kernel-detail"></a>

The memory benefit survives only if the dequantized weight is never
materialized and saved for backward. The forward pass of `QuantLinear` runs a
custom autograd function that receives the packed `QTensor` and the activation
inputs, dequantizes blocks inside the matrix multiply, and saves the codes and
scales for backward rather than a full bf16 weight; gradients flow to the
adapters and never to the codes, so the weight gradient is `None`.

**The forward** is the composition of the base's linear map and the adapter's
branch. For the frozen base the quantized weight's blocks are dequantized one
at a time — read the 64 codes (32 bytes), multiply by the block's scale (with
the double-quantization's 8-bit scale and block scale applied) — and the
activation's corresponding chunk is multiplied by the dequantized block; the
temporary is a block, not the weight. Then the adapter's branch adds
γB(Ax), with the adapters in fp32, and the output is the sum. The **saved
tensors** are the codes, the scales, the input and the adapter's factors — not
the dequantized weight.

**The backward** recomputes the dequantized blocks from the codes and scales
to
form the gradient with respect to the input (Wᵀ g) and the gradients with
respect to the adapters; there is no gradient with respect to the codes
because the codes are uint8 and frozen — the weight gradient is `None`. The
recomputation costs a second dequantization pass; the alternative — saving the
bf16 weight — is what the naive path does and what the memory check detects.

**The naive path's bug** is worth stating plainly because it leaves the loss
unchanged: if an ordinary autograd `dequantize` sits in the forward pass, the
autograd engine saves the dequantized weight for the backward, and the memory
advantage is erased — the loss history is identical, the model trains the
same,
and `max_memory_allocated` is higher by the weight. The check is the peak
memory's comparison: the custom function's peak memory is below the naive
path's on eight stacked blocks.

**The checks** fix the behavior exactly: `QuantLinear`'s forward equals
`F.linear(x, dequantize(q))` bit for bit — the fused kernel and the
dequantize-then-matmul path are the same arithmetic in a different order, and
the check is bitwise; its backward agrees to $10^{-5}$ in fp32; the weight
gradient is `None`; the codes are byte-equal after ten training steps; and the
adapter gradients stay finite. The **dtype discipline**: the dequantized block
is computed in bf16 (the compute dtype) from the bf16 scale, the activation is
bf16, the adapter branch is fp32 and the sums are promoted — the precision
policy of [Section 24.4](#sec_lm_lora) with the base's storage replaced by the
codes.

**The arithmetic** of the fused path is the base matrix multiply plus a small
dequantization overhead per block; the naive path's arithmetic is the same
multiply plus the dequantized weight's materialization. The fused kernel's
speed is the memory's: the dequantization is a few bit operations per weight
against a bf16 multiply-add; the section's `d2l.Benchmark` with
`d2l.chip_specs` reports the dequantization-cost cell, and the regime in which
the kernel is memory-bound is the exercise's dequantization-bytes question.

**The optimizer states** are the smaller version of the same story. AdamW's
two moments are 8 bytes per trainable parameter in fp32; blockwise 8-bit
optimizer states store them in about 2 bytes, with the blocks quantized to 8
bits, and a paged optimizer moves them to host memory when a spike would
overflow the GPU. Both are one paragraph of the recipe and one flag in the
library (`paged_adamw_8bit`), not a change to the objective. The notebook's
8B run uses the paged 8-bit AdamW; the optimizer-state saving is the ledger's
column beside the weights'.

### LoftQ, Residual Initialization and Optimizer States in Detail <a id="qlora-loftq-detail" name="qlora-loftq-detail"></a>

Quantizing a weight introduces an error, and an adapter initialized at zero
begins by learning to correct an error it could have been told about.
**LoftQ**
alternates quantization and a rank-r singular value decomposition of the
residual: quantize the weight, take the top-r singular directions of the
difference between the weight and its dequantization as the adapter's
initialization, subtract them, and quantize the rest again, for a handful of
iterations — five in the notebook.

**The algorithm**, step by step: start from the weight W. For each of the T
iterations: quantize the current remainder with the chosen quantizer (NF4 with
double quantization in the notebook); dequantize it; form the error E = the
current remainder minus its dequantization; take the rank-r SVD of E and set
the factors B, A to its top-r components; subtract BA from the current
remainder. After the iterations the frozen quantized base is the last
quantization, and the adapter's initialization (B, A) is the accumulated
low-rank part. Training then begins from a point where the adapter already
absorbs most of the quantization error: the first-iteration error is at most
the plain quantization error on 20 weights — the check — and the step-0 loss
gap is reduced.

**Why the initialization helps the start and not the end.** At step 0 the
ordinary QLoRA has a zero adapter and the base's quantization error in full;
LoftQ has an adapter that has absorbed the error's leading directions. The
start's loss gap is therefore smaller, and the first steps of training with
LoftQ are not spent learning the correction. By the end of training, the
adapter has trained for the same number of steps and the ordinary QLoRA has
had time to learn the correction too: the notebook's claim is that LoftQ
reduces the step-0 loss gap with a smaller or no advantage at the end. **The
sensitivity** to the learning rate also changes with LoftQ — the initialized
adapter is a different starting point — and the notebook reports it.

**The residual's spectrum** is the reason a handful of iterations suffices:
each iteration's SVD captures the leading directions of the current residual,
and the residual after subtracting the top r directions shrinks by the
Eckart–Young bound's tail. When the residual after T iterations is small, the
adapter's initialization has absorbed the quantizer's error's leading part;
the
rank that absorbs the error is the exercise's question, and it grows with the
block size's error.

**The optimizer states** are a smaller version of the same story. AdamW's two
moments are 8 bytes per trainable parameter in fp32; blockwise 8-bit optimizer
states store them in about 2 bytes, with the blocks quantized to 8 bits — the
same blockwise grid as the weights, at a lower precision's cost in error — and
a **paged optimizer** moves them to host memory when a spike would overflow
the
GPU. Both are one paragraph of the recipe and one flag in the library
(`paged_adamw_8bit`), not a change to the objective. For the adapter's 10
million parameters the optimizer state is 80 MB in fp32 and about 20 MB in
8-bit — a small share of the ledger — but for a full fine-tuning it is the
row that decides whether a run fits, as [Section 24.1](#sec_lm_full_finetuning)
ledgered.

**The paging mechanism** is the spike's: the optimizer's step's temporary
tensors on the GPU can overflow a slot that the static ledger says fits; the
paged optimizer keeps the moments in host memory and pages them to the GPU for
the step, so the spike's additional memory is bounded. The cost is the page
transfer's time; the notebook's check is the peak memory's report, and the
flag's presence in the 8B run's configuration.

### Three Deployments, Merge and Precision in Detail <a id="qlora-deploy" name="qlora-deploy"></a>

The result can be deployed in three ways that are three different models, and
the section's rule is to report them separately, never "merge into NF4".

**Adapter on the quantized base, unmerged.** The base stays in its codes and
scales; the adapter stays in fp32; the forward dequantizes blocks on the fly
in the kernel. This is the least-memory deployment — the base's 3.34 GiB plus
the rest — and it is the training configuration's serving counterpart. The
base's quantization error is present, and the adapter was trained against it,
so the model is the model the training measured.

**Merged into the dequantized bf16 base.** The base is dequantized to bf16
(the quantization error is frozen in), the adapter is merged in fp32 (the
merge of [Section 24.4](#sec_lm_lora)), and the result is a dense bf16 model.
The output differs from the unmerged deployment's in two ways: the bf16 base
has the quantization error frozen in rather than the codes, and the merge's
rounding. Its memory is the bf16 model's (16.4 GB for 8B before quantization
is undone) and its serving is the dense path's.

**Merged and requantized.** The merged bf16 weight is quantized again: the
second quantization adds a second error on top of the first, and the resulting
codes are a new model. The section's caution about the first error's freeze is
doubled: this deployment carries both errors.

**Why not "merge into NF4".** A merged weight does not fit the NF4 grid: NF4
is a 16-level codebook whose levels approximate Gaussian weights; the merged
weight is not Gaussian's quantile grid's target, and the requantization's
error is a new error. The phrase "merge into NF4" hides the second
quantization; the section's three deployments make it explicit.

**The comparisons.** The notebook reports the adapter-on-quantized and
merged-bf16 models separately, with their outputs checked and their accuracy
compared; the merge check against a quantized base uses `merged_weight` of
[Section 24.4](#sec_lm_lora). A reader comparing a paper's "QLoRA accuracy"
with a deployment's should ask which of the three the paper reported.

### Worked Cases: Error, Bits and Memory by Numbers <a id="qlora-worked" name="qlora-worked"></a>

**The outlier's block.** Take a block of 64 Gaussian values with one outlier
of
magnitude 10. The absmax grid's scale is 10/q_max; for int4 with q_max = 7 the
step is 10/7 = 1.43, and any value below half the step, 0.71, rounds to zero.
A standard normal has about 52 percent of its mass below 0.71 in magnitude, so
about half the block rounds to zero: the opening cell's demonstration. The
blockwise error formula's variance, (1 − 1/64) × 100/(12 × 49) = 0.984 × 0.170
= 0.167, against the uniform grid's σ²/12 = 0.083 for a unit-variance block
without the outlier — the outlier doubles the variance and half the codes are
wasted.

**The errors on Gaussian blocks of B = 64**: 0.0116 for int4, 0.0084 for NF4,
0.0076 for the fitted grid, in units of σ². The scale is the blockwise
Δ²/12: a block of 64 Gaussian values has a range of about 4 to 5 σ over the
15 or 16 levels, a step of about 0.3σ, and Δ²/12 of about 0.007 to 0.008 σ²;
the measured values sit at that order, and the ordering — NF4 below int4, the
fitted grid below NF4 — is the section's error claim.

**The bit accounting.** 32/B at B = 64 is 0.5 bits; NF4 with fp32 scales is
4.5 bits; double quantization's 8/64 = 0.125 plus 32/(256 × 64) ≈ 0.002 gives
4.127; int4 with fp16 group-128 scales is 4.125; the saving of double
quantization is 0.373 bits per parameter, 0.32 GB on 6.95 billion linear
parameters.

**The 8B storage.** Sixteen point four GB in bf16; 6.95 billion linear
parameters at 4.127 bits = 3.59 GB; 1.24 billion embedding and head at bf16 =
2.48 GB; total about 6.07 GB = 5.65 GiB, the section's about 5.7 GiB. The
embedding and head are 41 percent of the quantized weights' bytes:
2.48/(3.59 + 2.48) = 0.409.

**The `down_proj` tensor.** 50,331,648 parameters: bf16 100.66 MB; NF4 codes
25.17 MB plus fp32 scales 3.15 MB = 28.31 MB; with double quantization 25.17 +
0.79 + 0.012 = 25.97 MB, the exercise's 25.96.

**The memory claim.** The 8B QLoRA run's peak memory sits under 15 GiB, a
single deterministic measurement with allocated and reserved both reported; on
1.7B, NF4 with double quantization lands within the three-seed noise of bf16
LoRA on validation loss at about 3.5 times lower linear-layer base memory.
The **codes check**: bitsandbytes' `quantize_4bit(w, blocksize=64,
quant_type='nf4')` produces at least 99.99 percent identical codes and
bit-identical dequantization on identical codes; its double quantization uses
a
dynamic 8-bit map, so with it the relative difference is at most 5 × 10⁻³, to
be calibrated; torchao's `NF4Tensor` is the second oracle.

### Evaluation Protocol and Statistics for QLoRA <a id="qlora-eval-protocol" name="qlora-eval-protocol"></a>

The notebook's protocol is the chapter's four-field discipline at the
quantized setting, and the protocol's first step is the error table.

**The error table first.** The three quantizers — int4 absmax at block 64, NF4
with fp32 scales, NF4 with double quantization — are run on Qwen3-0.6B and
1.7B weights per tensor, committed as `lm-ch07-quant-errors`, before any
training. The table's columns are the relative Frobenius error, the SQNR and
the per-block guarantees; the table says which quantizer errs how much on real
weights, and it is the section's first evidence for its error claim.

**The headline run.** Qwen3-8B-Base in NF4 with double quantization: the 6.95
billion linear parameters at 4.127 bits plus the 1.24 billion bf16 embedding
and head parameters, about 5.7 GiB of static weights, with LoRA rank 16 on all
linear layers, chunked loss, gradient checkpointing, micro-batch 1 to 2,
sequence length 512 to 1,024, a paged 8-bit AdamW, at most 100 steps, and both
`max_memory_allocated` and `max_memory_reserved` recorded. The headline is a
memory measurement — under 15 GiB — a single deterministic measurement with
both numbers reported.

**The comparison.** Qwen3-1.7B-Base is trained for about 180 steps of 8,000
tokens with identical data order and seeds {0, 1, 2}, at the learning rate
chosen in [Section 24.4](#sec_lm_lora): bf16 LoRA, QLoRA NF4 with double
quantization, the same with LoftQ for five iterations, and QLoRA with an int4
absmax grid at block 64. The comparison is the accuracy claim's evidence:
NF4 with double quantization within the three-seed noise of bf16 LoRA on
validation loss at about 3.5 times lower linear-layer base memory.

**The checks** are exact where the format allows: four-bit pack and unpack
round-trip; the per-block guarantees hold on every block of a Gaussian tensor
and of three real Qwen3 weights, with the absmax element and zero exact;
`bitsandbytes.functional.quantize_4bit(w, blocksize=64, quant_type='nf4')`
produces at least 99.99 percent identical codes and bit-identical
dequantization on identical codes (its double quantization uses a dynamic
8-bit map, so with it the relative difference is at most 5 × 10⁻³, to be
calibrated); torchao's `NF4Tensor` is a second oracle; `QuantLinear`'s forward
and backward are checked as above; and LoftQ's first-iteration error is
checked against the plain quantization error on 20 weights.

**The claims** that survive the noise are four: the 8B QLoRA run's peak memory
sits under 15 GiB; on 1.7B, NF4 with double quantization lands within the
three-seed noise of bf16 LoRA on validation loss at about 3.5 times lower
linear-layer base memory; NF4 gives lower weight and output error than int4 at
equal storage, with the loss gap following in direction; and LoftQ reduces the
step-0 loss gap, with a smaller or no advantage at the end. The **reused
pieces** are `d2l.LoRALinear` (`merged_weight` for the quantized base),
`d2l.add_lora`, `d2l.sft_train`, `d2l.ft_memory` (which gains `quant`),
`d2l.fake_quant_fp4` from [Section 21.3](05_pretraining.md#sec_lm_low_precision)
for the MXFP4-like row of the storage table, and `d2l.Benchmark` with
`d2l.chip_specs` for the dequantization-cost cell.

**The fallback.** If no bitsandbytes wheel resolves against the pinned torch,
the oracle and the paged-optimizer demo are skipped and torchao stays as the
oracle; the run's checklist records which oracle was available. The **layout
contract**: the layout of `QTensor` is what [Chapter 28](12_compression.md#chap_lm_compression)
and [Chapter 29](13_inference.md#chap_lm_inference) read; a
chapter needing another nibble order repacks with a documented function rather
than changing the layout here. Nibble order and block axis differ between
libraries, so agreement with bitsandbytes is asserted on bytes, not on
reconstructed floats.

### Related Methods and Contrasts <a id="qlora-relations" name="qlora-relations"></a>

Quantized fine-tuning is LoRA's layer with a smaller frozen base, and its
neighbours are the quantization and low-precision methods of the other
chapters.

**Against LoRA ([Section 24.4](#sec_lm_lora)).** The adapter is the same
layer: A and B, γ = α/r, fp32 on a bf16 base; the base's storage is the
difference — codes and scales instead of bf16 weights. The merge, the
disabled-adapter context and the state dict are shared; the quantized base's
`merged_weight` hook is the one addition.

**Against full fine-tuning ([Section 24.1](#sec_lm_full_finetuning)).** The
ledger is the same arithmetic with the base's bytes per parameter replaced by
the quantized few; the absorption argument explains the fp32 adapters; and the
8-bit AdamW row of the ledger is the optimizer-state saving's origin.

**Against inference quantization ([Chapter 28](12_compression.md#chap_lm_compression)).**
Inference quantization stores all weights at low bits for serving; quantized
fine-tuning stores the frozen base at low bits while the adapters train. The
`QTensor` layout is shared, and the fused dequantize-inside-the-matmul kernel
is the inference chapters' kernel; the training adds the adapter branch and
the backward recomputation.

**Against low-precision training ([Section 21.3](05_pretraining.md#sec_lm_low_precision)).**
Low-precision training keeps the weights in a low-precision format and updates
them; the section's `fake_quant_fp4` row simulates an MXFP4-like format for the
storage table. Quantized fine-tuning's weights never update — the base is
frozen, the adapters are fp32 — which is why the format's error is frozen in
and the adapter must absorb it.

**Against quantization-aware training.** QAT simulates quantization in the
forward and trains the weights to be robust to it; QLoRA freezes the quantized
weights and trains a low-rank correction. The shared object is the
quantization error; QAT trains the full weight to reduce it, QLoRA trains the
adapter to absorb it.

**Against the relatives of Section 24.4.** PiSSA initializes the adapter from
a weight's top singular directions; LoftQ initializes it from the
quantization residual's top singular directions. The two are the same
initialization idea at two objects: the weight itself and the weight's
quantization error.

**Against bitsandbytes and torchao.** The libraries are the section's oracles:
bitsandbytes for the NF4 codebook and the double quantization, torchao for the
second opinion, PEFT for the LoRA configuration. The agreement is asserted on
bytes for the codes and on relative differences for the dequantization.

### Limits of the Evidence <a id="qlora-limits" name="qlora-limits"></a>

The section's evidence is the memory measurement and the 1.7B comparison.

**The 8B memory claim** is a single deterministic measurement — one run, not a
distribution — with both `max_memory_allocated` and `max_memory_reserved`
reported. The under-15-GiB claim is a statement about that measurement and
that configuration: rank 16 all-linear, chunked loss, gradient checkpointing,
micro-batch 1 to 2, sequence length 512 to 1,024, at most 100 steps.

**The 1.7B comparison** is three seeds, about 180 steps of 8,000 tokens and
one
learning rate — the one chosen in Section 24.4. The "within the three-seed
noise" claim is at this budget; a longer run could separate the arms.

**The bitsandbytes agreement** is on bytes: at least 99.99 percent identical
codes; its double quantization's dynamic 8-bit map gives a relative difference
of at most 5 × 10⁻³, "to be calibrated". The calibration is an honest caveat:
the map is the library's, and the notebook's number is a bound to be refined.

**The NF4 error claim** is weight and output error at equal storage, with the
loss gap following in direction; the claim is about these quantizers on these
weights, not about every codebook.

**The LoftQ claim** is the step-0 loss gap reduced and a smaller or no
advantage at the end; the end's equality is a reported result, not a failure.

**The bf16 embedding and head** are the savings' ceiling: 1.24 billion
parameters at bf16 are 41 percent of the quantized weights' bytes, and the
section does not quantize them. A quantized embedding's accuracy is the
inference chapters' question.

**The single model family.** Qwen3's weights are the error table's; another
family's weight distribution could change the codebook's error; NF4's levels
are fixed a priori and the fitted grid beats them on the measurement, which is
the section's own statement that the codebook is a choice.

### Open Questions: Quantized Fine-Tuning <a id="qlora-open" name="qlora-open"></a>

The section's evidence leaves the questions the literature is working on.

The first is the **format's choice**. NF4's levels are the normal quantiles;
the fitted grid beats them on the measured error; the inference chapters
compare MXFP4 and the other float formats. Whether a codebook fitted per model
— the fitted grid — is worth the per-model table, and whether the equal-
probability levels' entropy advantage actually buys accuracy in training, are
open; the section's error table is the first measurement.

The second is the **quantized embedding and head**. The section keeps 1.24
billion parameters in bf16 — 41 percent of the quantized weights' bytes — and
the ceiling on the savings is the reason. Whether quantizing the embedding and
the head at which precision keeps the loss, and whether their quantization
error behaves differently from the linear layers', is the next step the
inference chapters' formats enable.

The third is the **adapter's absorption of the error**. LoftQ's initialization
absorbs the residual's leading directions; whether the trained adapter's rank
and learning-rate sensitivity should be chosen by the quantization error's
size — a larger error needing a larger rank — is the exercise's question. A
scaling law for the rank under quantization, as for the rank under data, is
not derived here.

The fourth is the **kernel's speed**. The section's `d2l.Benchmark` reports the
dequantization-cost cell; the fused kernel's speed against the naive path's
memory is the trade. Whether the dequantization inside the matmul is the
throughput's bottleneck at the training's sequence lengths, and whether a
conservative kernel (blocks on the tensor cores) beats the bit-operations
path, is the kernel literature's question.

The fifth is the **recipe's optimizers**. The 8-bit and paged AdamW shrink the
optimizer state and survive spikes; the adapter's optimizer state is small, so
the saving is the full fine-tuning's. Whether the paged optimizer's page
transfer's time matters at the notebook's step sizes, and whether a different
optimizer for the adapters (the LoRA+ ratio, a different β) changes the
quantized comparison, is open.

The sixth is the **merge's status**. The three deployments are three models;
whether "merge into NF4" can be made meaningful by quantizing the merged
weight with an error-corrected codebook, and how the merged-bf16 model's
accuracy compares with the unmerged quantized one at the long run, is the
deployment question the section leaves.

### A Checklist for a QLoRA Run <a id="qlora-checklist" name="qlora-checklist"></a>

A reader planning a quantized fine-tuning run can use the section's protocol
as a checklist.

1. **Check the quantizer on the weights first.** Run the three quantizers on
the model's weights, the error per tensor (relative Frobenius, SQNR, the
per-block guarantees), and commit the error table before training.
2. **Fix the QTensor layout.** Codes packed two per byte along the input
dimension, even element high nibble, one scale per block of 64, the block
axis last; the width must be a multiple of the block size; pack and unpack
exact.
3. **Account the bits.** b + s_scale/B + s_block/(B × scales per block): 4.127
bits for NF4 with double quantization at B = 64, 4.125 for int4 with fp16
group-128 scales; the embedding and head at bf16 are the savings' ceiling.
4. **Check the codes against an oracle.** bitsandbytes' codes at least 99.99
percent identical, dequantization bit-identical on identical codes;
torchao's `NF4Tensor` the second oracle; agreement on bytes, not floats.
5. **Fuse the dequantization.** `QuantLinear`'s custom autograd saves codes and
scales, not the weight; the forward equals `F.linear(x, dequantize(q))`
bitwise; the weight gradient is `None`; the codes are byte-equal after ten
steps; the peak memory is below the naive path's.
6. **Initialize the adapter for the error.** LoftQ's five iterations of
quantization and residual SVD; the first-iteration error at most the plain
quantization error on 20 weights; the step-0 loss gap smaller.
7. **Use the optimizer flags.** Paged 8-bit AdamW (`paged_adamw_8bit`); the
optimizer state's bytes are the ledger's column.
8. **Report the three deployments separately.** Adapter-on-quantized,
merged-bf16, merged-and-requantized; never "merge into NF4"; the outputs
differ and the accuracy is reported per deployment.
9. **Record both memory numbers.** `max_memory_allocated` and
`max_memory_reserved`; the headline is a single deterministic measurement
with both.
10. **State the claim's scope.** The 8B memory claim is one run's; the 1.7B
accuracy claim is three seeds and about 180 steps; the bitsandbytes
double-quantization bound is to be calibrated.

The checklist's order is the order of failure: the format's checks and the
error table come before the kernel, the kernel before the training, and the
three deployments' reporting comes before the comparison with a paper. A
reader who keeps the four fields of the claims — comparison, metric, band,
seed or measurement rule — beside the checks has the section's protocol in a
page.

### What the Section Establishes <a id="qlora-closing" name="qlora-closing"></a>

The section's exact content is a storage format and a kernel. Frozen weights
can be stored at a few bits while fp32 adapters train; the `QTensor` layout
packs two 4-bit codes per byte along the input dimension, even element in the
high nibble, one scale per block of 64; the blockwise absmax error is
(1 − 1/B)E[a_B²]/(12 q_max²) and the uniform error Δ²/12. NF4 places 16 levels
at normal quantiles and maximizes code entropy; for k = 16, Lloyd-Max has
error 0.0095σ² at 3.77 bits while the equal-probability grid has 0.0222σ² at
4.00 bits; blockwise errors at B = 64 are int4 0.0116, NF4 0.0084 and the
fitted grid 0.0076. Double quantization stores scales in 8 bits around
per-256-block means: 4.5 bits with fp32 scales, 4.127 with double
quantization, 4.125 for int4 with fp16 scales at group 128. `QuantLinear`
dequantizes inside the matmul and saves codes and scales, not the weight;
embeddings and head stay in bf16 (41 percent of the quantized weights' bytes
at 8B). LoftQ initializes the adapter from the residual's top singular
directions — helping the start, with less or no advantage at the end; the
8-bit and paged optimizers shrink the optimizer state and survive spikes. The
three deployments — adapter-on-quantized, merged bf16, merge-then-requantize —
are three different models and are reported separately; the headline 8B QLoRA
run fits in 15 GiB.

The notebook first commits the error table, then runs the headline on 8B and
the four-arm comparison on 1.7B against bf16 LoRA, with the checks of the
format and the kernel before the claims. The reader who wants the larger
claim — that a quantized base loses no accuracy with the adapter — should read
the 1.7B comparison as the quantification at this data, this budget and these
three seeds, with the three deployments' outputs kept apart.

### An Annotated Example: One Block through the Quantizer <a id="qlora-example" name="qlora-example"></a>

A block of eight values makes the grids concrete. Take w = [0.5, −0.3, 0.05,
−0.01, 0.002, 0.7, −0.8, 0.1], a block of B = 8 with absmax 0.8. The
**absmax int4 grid** with q_max = 7 has step 0.8/7 = 0.114: the codes are
round(w/0.114) = [4, −3, 0, 0, 0, 6, −7, 1], the dequantized values [0.457,
−0.343, 0, 0, 0, 0.686, −0.8, 0.114]. The values 0.05, −0.01 and 0.002 all
round to zero — the small values lost to the 0.8 outlier — and the absmax
element 0.7's code is 6, near the top. The **error's variance** on the block:
the rounding errors are up to 0.057 each; the block's mean squared error is
the average of their squares, and the section's formula (1 − 1/8) × 0.64/(12 ×
49) = 0.875 × 0.00109 = 0.00095 — the variance scale the formula predicts.

The **affine grid** at the same block: the range [−0.8, 0.7] maps to [0, 15]
with scale 1.5/15 = 0.1 and zero point 8; the code of 0 is 8 (zero exactly
represented, without a sign), and the small values 0.05 and −0.01 round to
codes 8 and 8 — the affine grid's range does not straddle zero, so it does not
waste the sign on nothing; but the block's zero is not in the range's middle,
and the step is 0.1 against 0.114.

The **NF4 grid**: the block is scaled by its absmax 0.8 to [−1, 0.875]; the
value 0.5/0.8 = 0.625 lies between NF4's levels 0.5626 and 0.7230 and is nearer
to 0.5626 (distance 0.062 against 0.098), so its dequantized value is 0.5626 ×
0.8 = 0.450 and its code is the index of that level among the 16.

The **blockwise guarantees** the example shows: the absmax element 0.7's code
is 6 (the grid's maximum representable is 0.8, which is the block's absmax,
not
an element); zero is represented exactly on the absmax grid (code 0 for
values rounding to zero); and the block's error is bounded by its range's
half-step. The example's message is the opening cell's: in a block with an
outlier most of the small values are lost, and the grid's choice — absmax,
affine or NF4 — decides which values survive.

### The Memory Ledger for QLoRA in Detail <a id="qlora-memory-detail" name="qlora-memory-detail"></a>

The 8B QLoRA run fits in 15 GiB, and the ledger that predicts it is the
chapter's ledger with the base's bytes replaced by the quantized few.

**The static weights.** On Qwen3-8B the 6.95 billion linear parameters at
4.127 bits are 3.59 GB and the 1.24 billion embedding and head parameters at
bf16 are 2.48 GB; the static total is about 6.07 GB, 5.65 GiB. The bf16 model
is 16.4 GB of weights. **The adapters** are rank-16 all-linear at 16 bytes per
parameter; the adapters' share is the trained state of the standard ledger.
**The optimizer state** is the paged 8-bit AdamW's: about 2 bytes per
trainable
parameter against the fp32 moments' 8, and the paged copy in host memory.

**The activations** are the training's largest term, and the section's recipe
controls them with three choices. **Gradient checkpointing** recomputes the
forward in the backward: the activations kept between layers are the layer
boundaries, not every tensor, at the cost of a second forward. **Chunked
loss** (of [Section 24.1](#sec_lm_full_finetuning)) keeps the logits term to
one chunk of positions at a time. **The micro-batch of 1 to 2 and the sequence
length of 512 to 1,024** set the activations' size. The three together are the
difference between the static total's 6.07 GB and the 15 GiB ceiling.

**The measurement's fields** are both `max_memory_allocated` and
`max_memory_reserved`: the first is the tensors' high-water mark, the second
the allocator's reserved pool; a run that fits the first but not the second on
the slot is a run whose allocator needs the fragmentation's headroom. The
headline reports both, and the claim is the single deterministic
measurement's.

**The 1.7B comparison's ledger**: the 1.72 billion parameters at 4.127 bits
for
the linear part plus the bf16 embedding and head, against the 3.44 GB bf16
LoRA
arm's; the claim is about 3.5 times lower linear-layer base memory. The
**8-bit optimizer's saving** is the ledger's other row: for the adapter's
parameters the optimizer state is small against the weights; for a full
fine-tuning it is a tenth of the static ledger, as Section 24.1's 10-byte row
records.

### The Error Table and the Block-Size Trade <a id="qlora-blocktrade" name="qlora-blocktrade"></a>

The error table `lm-ch07-quant-errors` is the section's first measurement, and
its reading is the block-size trade.

**The table's columns** are the relative Frobenius error ‖W − Ŵ‖_F/‖W‖_F, the
SQNR in decibels, and the per-block guarantees' pass/fail per tensor, on
Qwen3-0.6B and 1.7B weights, for the three quantizers — int4 absmax at block
64, NF4 with fp32 scales, NF4 with double quantization. The table's rows are
the tensors (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`,
`down_proj`, the embedding), so a reader sees which projections quantize
badly: the projections with outliers in their weight distributions are the
badly quantized ones.

**The block size's trade** is the arithmetic the table's block-size figure
shows: bits per parameter = b + 32/B for fp32 scales, and the error falls as B
falls because each block's range — and hence the step — is narrower. The
scale's share at the block sizes: B = 16 → 6 bits per parameter; 32 → 5; 64 →
4.5; 128 → 4.25; 256 → 4.125; equivalently, with double quantization the
scale share at B = 64 is 0.127 bits. The error's fall is steepest at the small
blocks and flattens as B grows; the bits' fall is steepest at the small blocks
too. The figure's reading is the crossing: a block size where the error's
marginal improvement equals the bits' marginal cost per the deployment's
constraint.

**The outliers' statistics** explain the error's block-size dependence: a
block of B Gaussian values has an expected maximum of about √(2 ln B) σ; the
step is that maximum over q_max levels, so the step grows with √(ln B) and the
error with ln B — slowly. A block that contains an outlier (a weight several
standard deviations out) has a step set by the outlier and a much larger
error; the chance that a block contains an outlier grows with B. The section's
opening cell is the one-block version.

**The fitted grid** gives the floor: the Lloyd-Max fit to the actual weights
is
0.0076 σ² at B = 64 against NF4's 0.0084 and int4's 0.0116: the codebook is a
free parameter, and NF4's fixed codebook is a compromise that avoids the
per-block table.

**The output error** follows the weight error in direction — NF4's output
error
below int4's at equal storage — and the section's claim is the direction, with
the loss gap following in direction. The claim does not say the output error
is the same as the weight error: a quantized weight's output error depends on
the activations' distribution and the layer's position.

### Reading the Section's Claims <a id="qlora-reading" name="qlora-reading"></a>

The section's claims have the chapter's four-field form, with the memory claim
as the single-measurement exception.

The **memory claim** is that the 8B QLoRA run's peak memory sits under 15 GiB.
The comparison is the run against the slot; the metric is the peak memory with
allocated and reserved both reported; the "interval" is the determinism of the
single measurement; the seed rule is that there is one run. The claim is a
statement about a configuration — rank 16 all-linear, chunked loss, gradient
checkpointing, micro-batch 1 to 2, sequence length 512 to 1,024, at most 100
steps.

The **accuracy claim** is that on 1.7B, NF4 with double quantization lands
within the three-seed noise of bf16 LoRA on validation loss at about 3.5 times
lower linear-layer base memory. The comparison is the quantized arm against
the
bf16 arm at the same data order, budget and seeds; the metric is the
validation
loss; the band is the three-seed noise; the memory ratio is the claim's price.

The **error claim** is that NF4 gives lower weight and output error than int4
at
equal storage, with the loss gap following in direction. The comparison is the
error table's two quantizers; the metric is the relative error and the SQNR;
the direction of the loss gap is the claim's consequence.

The **LoftQ claim** is that it reduces the step-0 loss gap, with a smaller or
no advantage at the end. The comparison is the LoftQ arm against the ordinary
QLoRA arm; the metric is the loss gap at step 0 and at the end; the "smaller
or
no advantage" is the reported result, not a failure.

The **negative claims** are part of the record: the embedding and head stay in
bf16 and are 41 percent of the quantized weights' bytes — the cap; the
bitsandbytes double quantization's relative difference of 5 × 10⁻³ is to be
calibrated; the three deployments are three different models; and "merge into
NF4" is not a deployment the section reports. Each has a check or a sentence.

### The Libraries, Oracles and the Layout Contract <a id="qlora-libraries" name="qlora-libraries"></a>

The section's format is checked against two libraries and its layout is a
contract with the inference chapters; the three relations are worth spelling
out.

**bitsandbytes** is the primary oracle. Its `functional.quantize_4bit(w,
blocksize=64, quant_type='nf4')` returns the packed codes and the scales; the
notebook compares the codes byte by byte and requires at least 99.99 percent
identical codes, and on the identical codes it requires bit-identical
dequantization. The comparison is on bytes because nibble order and block axis
differ between libraries: two libraries can decode the same mathematical grid
with different byte layouts, and comparing the reconstructed floats would hide
a layout difference or invent one. The section's rule: agreement with
bitsandbytes is asserted on bytes, not on reconstructed floats. Its
**double quantization** uses a dynamic 8-bit map, so with it the relative
difference is at most 5 × 10⁻³, a bound to be calibrated — the library's map
is not the notebook's per-256-block mean.

**torchao's `NF4Tensor`** is the second oracle: a different implementation of
the NF4 codebook and its dequantization, used to confirm the codebook and the
dequantized values. Two independent libraries agreeing on the codes is the
format's evidence; when bitsandbytes does not resolve against the pinned torch
— a wheel problem — the oracle and the paged-optimizer demo are skipped and
torchao stays as the oracle, and the run's checklist records it.

**The layout contract.** The `QTensor` fields are `codes`, `scales`, `zeros`,
`block_size`, `shape` and `bits`; the layout is codes two per byte along the
input dimension, even element in the high nibble, one scale per block of 64,
block axis last. The inference chapters ([Chapter 28](12_compression.md#chap_lm_compression),
[Chapter 29](13_inference.md#chap_lm_inference)) read this
layout; a chapter needing another nibble order repacks with a documented
function rather than changing the layout here. The contract's reason is the
kernel: the fused dequantize-inside-the-matmul kernel reads the layout in its
inner loop, and a layout change is a kernel change in every chapter that
shares it.

**The reference implementations** the section compares with are PEFT's LoRA
configuration (from [Section 24.4](#sec_lm_lora)), the two quantizer libraries
above, and the book's own `d2l.QuantLinear`; the checks' tolerances are the
section's (bitwise forward, 10⁻⁵ backward, byte-equal codes after ten steps).
A library's change of default — a different block size, a different scale
format — is a version change the notebook's pinned versions record.

### Notation for This Section <a id="qlora-notation" name="qlora-notation"></a>

The section's symbols are the quantizer's and the ledger's. w is a weight,
W the weight matrix, Ŵ its dequantization; B the block size (64 in the
defaults), b the code width (4), q_max the integer grid's maximum magnitude,
a_B the block's range or absolute maximum, Δ the grid's step. The uniform
error's variance is Δ²/12; the blockwise absmax error is
(1 − 1/B)E[a_B²]/(12 q_max²); SQNR is 20 log₁₀(‖W‖/‖W − Ŵ‖) and the relative
Frobenius error ‖W − Ŵ‖_F/‖W‖_F. The gradients are g for the output's and x
for the input's; the adapters are A, B (the factors — the letter B is the
block size in the quantizer's formulas and the factor's name in the LoRA
layer's; the text writes the block size as B with the subscript where both
could appear, and the factor names with subscripts).

The bits' symbols are s_scale and s_block for the scale and block-scale widths
and the bits-per-parameter formula b + s_scale/B + s_block/(B × number of
scales per block). The precision symbols are fp32, bf16 and NF4; the four-bit
formats' names are int4, NF4 and MXFP4 (the `fake_quant_fp4` row). The kernel's
symbols are the peak memory's `max_memory_allocated` and
`max_memory_reserved`; the deployment names are adapter-on-quantized,
merged-bf16 and merge-then-requantize. A table that reports a quantizer's
error
without the block size, or a memory without the sequence length and the
micro-batch, is ambiguous in the way the notation note exists to prevent.

The committed tables name the format's fields in their headers: the error
table names the quantizer, the block size and the scale format; the memory
table names allocated and reserved; the bit table names the code width and the
scale bits; and the claims name the deployment. A reader copying a number
should copy its header: the same error at a different block size is a
different quantizer, and the same memory at a different sequence length is a
different run.

### What the Section Establishes, Continued <a id="qlora-closing2" name="qlora-closing2"></a>

Two consequences are worth writing down. The first is the **procedure's
transfer**: the format, the kernel, the checks and the bit accounting are
independent of the model; the sizes are the instance. A reader on another
model
should read the linear layers' parameter count, apply the bits formula, add
the embedding and head at their precision, and run the error table on the
weights before the training; the 5.7 GiB is Qwen3-8B's.

The second is the **deployment's decision**: the unmerged quantized base plus
adapter is the least-memory serving shape and the one the training measured;
the merged bf16 model is the dense path with the quantization error frozen in;
the merged-and-requantized model carries both errors. The section reports the
three separately, and a reader comparing a paper's number with a deployment's
should ask which shape the number is.

The **practical rule** is the checklist's: the quantizer's error table first,
the format's checks, the fused kernel, the LoftQ initialization, the paged
8-bit optimizer, the three deployments reported apart, and the memory's two
numbers. The next section carries the recipe to a node of eight GPUs and the
sharded state that fits larger models; the adapter and the quantized base are
the pieces it shards.

### The 8B Run's Recipe by Numbers <a id="qlora-recipe" name="qlora-recipe"></a>

The headline run's configuration is a list of choices that each fit into the
15 GiB slot, and the list is worth reading as a ledger.

**The weights.** 6.95 billion linear parameters at 4.127 bits (3.59 GB) plus
1.24 billion embedding and head parameters at bf16 (2.48 GB): 5.65 GiB of
static weights. This is the run's fixed cost; everything else must fit beside
it.

**The adapters and the optimizer.** LoRA rank 16 on all linear layers: the
adapter count is the linear layers' small share at 16 bytes per parameter; the
paged 8-bit AdamW keeps its moments at about 2 bytes per trainable parameter
and pages them to host memory when a spike would overflow the GPU. The
adapter's parameters are tens of millions against the 8.19 billion total, so
their state is a small share of the ledger; the optimizer flag is there for
the spike, not for the static total.

**The activations.** Micro-batch 1 to 2 and sequence length 512 to 1,024: the
activations' size is the batch times the sequence times the hidden width times
the saved tensors per layer, and the small batch and sequence are what hold it
below the remaining 9 GiB. Gradient checkpointing keeps only the layer
boundaries between the forward and the backward and recomputes the rest: it
trades a second forward pass for the activations' memory. The chunked loss
keeps the vocabulary-sized logits to one chunk of positions at a time.

**The step budget.** At most 100 steps: the run's purpose is the memory
measurement and the recipe's demonstration, not the accuracy claim (the
accuracy claim is the 1.7B comparison's). The step count's bound is the
slot's; a reader continuing training would keep the same recipe and extend the
steps.

**The measurement.** Both `max_memory_allocated` and `max_memory_reserved` are
recorded; the claim is the single deterministic run's peak under 15 GiB. The
**why each choice**: rank 16 all-linear is Section 24.4's matched arm; the
chunked loss is Section 24.1's logits fix; the checkpointing is the
activations' fix; the paged 8-bit optimizer is the spike's fix; the small
micro-batch and the sequence range are the activations' second fix; and the
quantization of the linear layers (not the embedding) is the format's
accounting.

**The comparison's recipe**: the 1.7B arms share the data order, the step
count (about 180 steps of 8,000 tokens), the seeds {0, 1, 2} and the learning
rate of Section 24.4. The four arms — bf16 LoRA, QLoRA NF4 double
quantization, the same with LoftQ for five iterations, and QLoRA with int4
absmax at block 64 — differ only in the base's storage and the adapter's
initialization; the comparison's claim is the validation loss's three-seed
band and the memory ratio.

**The recipe's reading against the ledger**: the static 5.65 GiB plus the
adapter and optimizer state plus the activations and the logits must fit the
15 GiB; the choices — rank 16, micro-batch 1 to 2, sequence length 512 to
1,024, checkpointing, chunked loss, paged 8-bit optimizer — are each a
reduction of one term. The reader who changes one (a larger micro-batch, a
longer sequence) should recompute the ledger's terms before expecting the
fit. The notebook's figure compares the predicted against the measured peak
memory for 1.7B bf16 LoRA, 1.7B QLoRA and 8B QLoRA at three sequence lengths:
the prediction is the ledger, the measurement is the run, and the gap between
them is the allocator's and the checkpointing's overhead.

### What the Section Establishes, Continued (II) <a id="qlora-closing3" name="qlora-closing3"></a>

A reader taking the section's results into a deployment should hold three
sentences. First, the quantized base plus fp32 adapters is a training shape
whose memory is the linear layers at the bits formula plus the embedding and
head at bf16, plus the activations and optimizer state; the 8B run's 5.65 GiB
static and 15 GiB peak are that arithmetic's instance. Second, the memory
advantage survives only if the dequantized weight is never saved: the fused
`QuantLinear` is the kernel condition, and the naive autograd path leaves the
loss unchanged and the memory higher. Third, the accuracy claim is a
three-seed comparison at a fixed budget; the error claim is a direction on the
error table; the LoftQ claim is the start's gap and the end's parity.

The section's limits are the single measurement's 8B memory and the short
budget's 1.7B accuracy; the section's strengths are the exact checks — pack
and unpack, the per-block guarantees, the bitwise forward, the byte-equal
codes — that fail fast on a format mistake before a training run. A reader who
copies the recipe gets the format's arithmetic and the kernel's condition; the
numbers are the instance.

The section's numbers to remember: a code width b plus a scale's share; 4.127
bits for NF4 with double quantization and 4.125 for int4 with fp16 group-128
scales; 6.95 billion linear parameters at 3.59 GB and 1.24 billion embedding
and head at 2.48 GB giving 5.65 GiB of static weights for Qwen3-8B; the errors
int4 0.0116, NF4 0.0084, fitted 0.0076 σ² at B = 64; the per-block guarantees
(absmax exact, zero exact); and the fused kernel whose forward equals the
dequantize-then-matmul path bitwise and whose weight gradient is `None`. A
reader who remembers those has the section's quantities; the tables have the
intervals and the versions.

A final note on the section's scope: the format's arithmetic is model-
independent, the error table is Qwen3's, the memory claim is one run's and the
accuracy claim is three seeds at a short budget. The method is portable; the
numbers are the instance, and the checks are what make the instance
reproducible. A reader on another model should expect the bits formula and the
kernel to hold, the error table's ordering to hold, and the memory and
accuracy numbers to be re-measured on the new weights at the new block sizes.
The checks fail fast when a layout or a scale convention changes, which is the
reason the section runs them before any training, and a reader who changes a
convention—the nibble order or the block axis—should expect the checks to catch
it first.

### Choosing a Quantizer: A Short Decision Table <a id="qlora-choose" name="qlora-choose"></a>

The section's three quantizers differ in the codebook and in the scales, and
the choice between them is the deployment's.

**Int4 absmax at block 64** is the uniform grid: the simplest code, the worst
error at equal storage (0.0116 σ² on Gaussian blocks at B = 64), and the
cheapest to implement. It is the section's baseline; its loss gap against
NF4 is the error claim's evidence. Choose it when the kernel's simplicity or
an
existing implementation's compatibility matters more than the error.

**NF4 with double quantization** is the section's default and the headline's
format: the normal-quantile codebook (0.0084 σ²), the 8-bit scales around
per-256-block means (4.127 bits per parameter), a fixed codebook with no
per-model table. Choose it when the storage budget is the constraint and the
codebook's prior is acceptable — the case the 8B run is.

**The fitted grid** is the Lloyd-Max fit to the model's weights (0.0076 σ²):
the lowest error, at the price of a per-model codebook (16 values per block or
per tensor) that must be stored and loaded with the weights. Choose it when
the error is the constraint and the deployment can carry the table.

**The scales' choice** is orthogonal: fp32 scales at block 64 (4.5 bits),
double quantization (4.127), 8-bit scales with block-scale fp32 (4.127), fp16
group-128 scales on int4 (4.125). The scale format moves the bits by tenths
and
the error's tail by the outlier handling; the section's comparison at equal
storage holds the bits fixed and compares the codebooks.

**The block size** is the third axis: smaller blocks, smaller error, more
scale bits. The decision table's reading is that no single format dominates —
int4 is simple, NF4 is fixed and balanced, the fitted grid is best and
custom — and the section's claim at equal storage is the comparison that
matters when the bits are the budget.

The **rule of thumb** the section's numbers support: at 4 bits per parameter
the codebook's choice moves the error by tens of percent (int4 0.0116 against
NF4 0.0084 is a 28 percent gap; the fitted grid is a further 10 percent below
NF4); the scale format's choice moves the bits by 0.37 of a bit and the error
little; and the block size moves both. A deployment should fix the bits it can
afford, then choose the codebook, then the block size.

### What the Notebook Measures <a id="qlora-notebook" name="qlora-notebook"></a>

The notebook asks whether QLoRA of Qwen3-8B within 15 GiB matches bf16 LoRA of
Qwen3-1.7B on the same data, and what LoftQ changes at the start and at the
end. The three quantizers are first run on Qwen3-0.6B and 1.7B weights with an
error table per tensor (`lm-ch07-quant-errors`). The headline is Qwen3-8B-Base
in NF4 with double quantization: 6.95 billion linear parameters at 4.127 bits
plus 1.24 billion bf16 embedding and head parameters, about 5.7 GiB of static
weights, with LoRA rank 16 on all linear layers, chunked loss, gradient
checkpointing, micro-batch 1 to 2, sequence length 512 to 1,024, a paged 8-bit
AdamW, at most 100 steps, and both `max_memory_allocated` and
`max_memory_reserved` recorded. The comparison trains Qwen3-1.7B-Base for about
180 steps of 8,000 tokens with identical data order and seeds {0, 1, 2}, at the
learning rate chosen in [Section 24.4](#sec_lm_lora): bf16 LoRA, QLoRA NF4 with double quantization, the
same with LoftQ for five iterations, and QLoRA with an int4 absmax grid at
block 64.

The checks are exact where the format allows. Four-bit pack and unpack
round-trip; the per-block guarantees hold on every block of a Gaussian tensor
and of three real Qwen3 weights, with the absmax element and zero exact;
`bitsandbytes.functional.quantize_4bit(w, blocksize=64, quant_type='nf4')`
produces at least 99.99% identical codes and bit-identical dequantization on
identical codes (its double quantization uses a dynamic 8-bit map, so with it
the relative difference is at most $5 \times 10^{-3}$, to be calibrated); and
torchao's `NF4Tensor` is a second oracle. `QuantLinear`'s forward and backward
are checked as above, and LoftQ's first-iteration error is checked against the
plain quantization error on 20 weights.

The claims that survive the noise are four: the 8B QLoRA run's peak memory
sits under 15 GiB, a single deterministic measurement with allocated and
reserved both reported; on 1.7B, NF4 with double quantization lands within the
three-seed noise of bf16 LoRA on validation loss at about 3.5 times lower
linear-layer base memory; NF4 gives lower weight and output error than int4 at
equal storage, with the loss gap following in direction; and LoftQ reduces the
step-0 loss gap, with a smaller or no advantage at the end. The reused pieces
are `d2l.LoRALinear` (`merged_weight` for the quantized base), `d2l.add_lora`,
`d2l.sft_train`, `d2l.ft_memory` (which gains `quant`), `d2l.fake_quant_fp4`
from [Section 21.3](05_pretraining.md#sec_lm_low_precision) for the MXFP4-like row of the storage table, and `d2l.Benchmark` with
`d2l.chip_specs` for the dequantization-cost cell. If no bitsandbytes wheel
resolves against the pinned torch, the oracle and the paged-optimizer demo are
skipped and torchao stays as the oracle. The layout of `QTensor` is the
contract that [Chapter 28](12_compression.md#chap_lm_compression) and [Chapter 29](13_inference.md#chap_lm_inference) read; a chapter needing another nibble order
repacks with a documented function rather than changing the layout here.

<!-- Figure slot: fig_lm_nf4_entropy: NF4's 16 levels beside the Lloyd-Max and int4 grids over a Gaussian. -->
<!-- Figure slot: fig_lm_quant_blocksize: relative error against bits per parameter by block size and scale format. -->
<!-- Figure slot: fig_lm_qlora_memory: predicted against measured peak memory for 1.7B bf16 LoRA, 1.7B QLoRA and 8B QLoRA at three sequence lengths. -->

### Summary <a id="summary-5" name="summary-5"></a>

- Frozen weights can be stored at a few bits while fp32 adapters train; the
  `QTensor` layout packs two 4-bit codes per byte along the input dimension,
  even element in the high nibble, one scale per block of 64, and raises when
  the width is not a multiple of the block size.
- Uniform error is $\Delta^2/12$ and the blockwise absmax error is
  $(1 - 1/B)\mathbb{E}[a\_B^2]/(12 q\_{\max}^2)$; per-block guarantees keep the
  absmax element and zero exact.
- NF4 places 16 levels at normal quantiles and maximizes code entropy; for
  $k = 16$, Lloyd-Max has error $0.0095\sigma^2$ at 3.77 bits while the
  equal-probability grid has $0.0222\sigma^2$ at 4.00 bits. Blockwise errors at
  $B = 64$: int4 0.0116, NF4 0.0084, fitted grid 0.0076.
- Double quantization stores scales in 8 bits around per-256 block means:
  4.5 bits per parameter for NF4 with fp32 scales, 4.127 with double
  quantization, 4.125 for int4 with fp16 scales at group 128.
- `QuantLinear` dequantizes inside the matmul and saves codes and scales, not
  the weight; gradients flow only to the adapters. Embeddings and head stay in
  bf16 (41% of the quantized weights' bytes at 8B).
- LoftQ initializes the adapter from the residual's top singular directions —
  helping the start, with less or no advantage at the end; 8-bit and paged
  optimizers shrink the optimizer state and survive spikes.
- Adapter-on-quantized, merged bf16 and merge-then-requantize are three
  different models and are reported separately; the headline 8B QLoRA run fits
  in 15 GiB.

- Frozen weights can be stored at a few bits while fp32 adapters train; the
`QTensor` layout packs two 4-bit codes per byte along the input dimension,
even element high nibble, one scale per block of 64, block axis last, and
raises when the width is not a multiple of the block size.
- Uniform error is Δ²/12 and the blockwise absmax error is
$(1 - 1/B)\mathbb{E}[a\_B^2]/(12 q\_{\max}^2)$; the per-block guarantees keep
the absmax element and zero exact.
- NF4 places 16 levels at normal quantiles and maximizes code entropy; for
k = 16, Lloyd-Max has error 0.0095σ² at 3.77 bits while the equal-probability
grid has 0.0222σ² at 4.00 bits; blockwise errors at B = 64 are int4 0.0116,
NF4 0.0084, fitted grid 0.0076 in units of σ².
- Double quantization stores scales in 8 bits around per-256-block means:
4.5 bits per parameter with fp32 scales, 4.127 with double quantization,
4.125 for int4 with fp16 scales at group 128; the saving is 0.373 bits per
parameter, 0.32 GB on 8B's 6.95 billion linear parameters.
- `QuantLinear` dequantizes inside the matmul and saves codes and scales, not
the weight; gradients flow only to the adapters and the weight gradient is
`None`; embeddings and head stay in bf16 (1.24 billion parameters, 2.48 GB,
41 percent of the quantized weights' bytes on 8B).
- LoftQ initializes the adapter from the residual's top singular directions
over five iterations — helping the step-0 gap, with less or no advantage at
the end; 8-bit and paged optimizers (`paged_adamw_8bit`) shrink the optimizer
state and survive spikes.
- Adapter-on-quantized, merged bf16 and merge-then-requantize are three
different models reported separately, never "merge into NF4"; the headline
8B QLoRA run (NF4 with double quantization, rank 16 all-linear, chunked loss,
gradient checkpointing, paged 8-bit AdamW, ≤100 steps) fits in 15 GiB at
about 5.7 GiB of static weights.
- The checks are the format's and the kernel's (pack/unpack exact, per-block
guarantees on Gaussian and three real weights, bitsandbytes ≥99.99 percent
identical codes, torchao's `NF4Tensor`, `QuantLinear` bitwise forward and
10⁻⁵ backward); the 1.7B comparison lands NF4 within three-seed noise of bf16
LoRA at about 3.5× lower linear-layer base memory.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(derive) Lloyd-Max for four levels.** Derive the Lloyd-Max boundaries and
   levels for four levels on a standard normal, and compare with the
   equal-probability grid's $\pm 0.674$ boundaries and $\pm 0.32, \pm 1.27$
   centroids.
1. **(derive) The bits saved by double quantization.** Derive the 0.373 bits
   per parameter saved by double quantization and its saving for 8B (about
   0.32 GB).
1. **(derive) Dequantization bytes.** Derive the bytes read by a naive
   dequantize-then-matmul against a fused kernel, and the regime in which each
   is bound.
1. **(measure) Double quantization's saving and error.** Measure the bytes and
   the error of NF4 with and without double quantization on real Qwen3 weights
   and compare both with the accounting.
1. **(check) The `down_proj` of 8B.** For 50,331,648 parameters, check 100.66
   MB in bf16, 28.31 MB in NF4 and 25.96 MB with double quantization against
   the layout.
1. **(open) The rank that absorbs an error.** Find the adapter rank that
   absorbs one layer's quantization error as a function of block size, and state
   where LoftQ's first-iteration gain stops growing.

1. **(derive) The blockwise error formula.** Derive
$(1 - 1/B)\mathbb{E}[a\_B^2]/(12 q\_{\max}^2)$ for the absmax blockwise grid,
and evaluate it for a block with absmax 10 and q_max = 7 (about 0.167) and
compare with the uniform grid's 1/12 on a unit-variance block.
1. **(derive) The bit accounting.** Derive 4.5 bits for NF4 with fp32 scales
   at
B = 64, 4.127 with double quantization (8-bit scales per 256 scales, one
fp32 block scale), and 4.125 for int4 with fp16 group-128 scales; compute the
0.373 bits and 0.32 GB saved on 8B's linear parameters.
1. **(derive) The `down_proj` storage.** For 50,331,648 parameters, compute the
bf16 size (100.66 MB), NF4 codes plus fp32 scales (28.31 MB) and the double
quantization (25.96 MB); check the scale counts (786,432 scales, 3,072 block
scales).
1. **(derive) The 8B static total.** From 6.95 billion linear parameters at
4.127 bits and 1.24 billion embedding and head parameters at bf16, compute
3.59 GB and 2.48 GB and the 5.7 GiB total; compute the embedding's 41 percent
share.
1. **(measure) The block-size trade.** On real Qwen3 weights, measure the
relative error and the bits per parameter for block sizes {16, 32, 64, 128,
256} and both scale formats; report where the bits saved stop paying for the
error.
1. **(check) The kernel's memory.** Compare `QuantLinear`'s peak memory with
the naive dequantize-then-matmul path on eight stacked blocks, and check
the bitwise forward equality and the `None` weight gradient.
1. **(measure) LoftQ's five iterations.** Report the step-0 loss gap after
iterations 1 to 5 and the end-of-training gap against ordinary QLoRA; state
at which iteration the gain saturates.
1. **(open) The rank that absorbs the error.** Find the adapter rank that
absorbs one layer's quantization error as a function of block size, and
state where LoftQ's first-iteration gain stops growing.

## Fine-Tuning at Scale and Toolchains <a id="sec_lm_ft_multi_gpu" name="sec_lm_ft_multi_gpu"></a>

A 27B model is 54 GB of bf16 weights. Sharded over eight 40 GB cards, LoRA
fits with room to spare and full fine-tuning does not fit at all, and a ledger
says so before any GPU is rented. The reader derived ZeRO-3's bytes per rank in [Section 13.7](19_chapter_computational-performance.md#sec_sharding) and ran FSDP in
[Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp);
here the state being sharded is the frozen weights, the quantized codes of
[Section 24.5](#sec_lm_qlora) and the adapters, not a dense training
state. The closing question is what changes when the model fits no node, which
the same ledger answers for a mixture of experts.

### Sharding Frozen Weights and Adapters <a id="ft-scale-ledger" name="ft-scale-ledger"></a>

The FSDP2 recipe wraps each decoder layer with `fully_shard` and then the root,
under `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`, with fp32
adapters. Frozen weights are sharded like any other state and all-gathered for
each layer before that layer runs, so LoRA does not remove the gather traffic:
the weights are still read and exchanged every step even though they do not
change. The adapters are small enough to be sharded or replicated, and their
optimizer state is paid only on their parameters. The per-GPU ledger is

$$M = \frac{b\_w P\_{\text{lin}} + 2 P\_{\text{rest}}}{N}
+ \frac{16 P\_a}{N\_a} + k\_g W\_{\max} + W\_{\text{emb}} + A + \Lambda,$$

where $b\_w$ is the bytes per linear parameter (2 for bf16, 4.127 for NF4 with
double quantization), $P\_{\text{lin}}$ the linear parameters and
$P\_{\text{rest}}$ the embedding and head parameters that stay in bf16 across
$N$ ranks, $P\_a$ the adapter parameters shared over $N\_a$ ranks at 16 bytes
per parameter, $k\_g W\_{\max}$ the gathered working set of the groups in
flight, $W\_{\text{emb}}$ the replicated embedding table, $A$ the boundary
activations and $\Lambda$ the NCCL buffers and allocator. `d2l.min_gpus` solves
the inequality for the card size, and the all-gather and reduce-scatter times
come from the link bandwidth: the gathered working set is read by every layer
every step whatever the rank.

The smallest case makes the ledger concrete. For Qwen3.8-27B at $N = 8$, the
bf16 weight shard is 6.72 GB and the NF4 shard 2.21 GB, the sharded adapters
are 0.23 GB, the gathered working set is 4.84 GB in bf16 or 3.31 GB in NF4, and
the boundary activations are 1.34 GB: totals of 13.1 GB for LoRA and 7.1 GB
for QLoRA before layer internals and NCCL, both inside a 40 GB card. Full
fine-tuning at 16 bytes per parameter would be 60.7 GB on each GPU before any
activation, which is why it does not fit. The notebook checks the ledger
against `max_memory_allocated` per component group at $N = 1$, $N = 2$ and
$N = 8$ within 15%, with the residual explained.

### Quantized Codes under Sharding <a id="ft-scale-quant" name="ft-scale-quant"></a>

Packing four-bit codes into bytes and then sharding them runs into a dtype
problem: the sharder wants a floating-point tensor to view and split, while the
codes must stay bytes. The shard-safe mode of `QuantLinear` views the packed
codes as bf16 for the sharder and re-views them as bytes after the gather, the
quant-storage trick of FSDP-QLoRA; the double-quantization state is replicated.
Weight traffic falls by about three times rather than four, because the
embedding and head stay bf16 and the gathered working set includes them, which
turns QLoRA into a speed argument on PCIe-only nodes as well as a memory
argument. The checks are exact: the shard-safe view round-trips bit-exactly and
gathering the shards then dequantizing equals the single-device `dequantize`.

### Full Fine-Tuning and Offload Arithmetic <a id="ft-scale-full" name="ft-scale-full"></a>

The same arithmetic prices the other two methods. At 16 bytes per parameter,
27B needs 18 cards of 40 GB or 7 of 80 GB for full fine-tuning. ZeRO-3 with
CPU offload of the optimizer state puts 4 bytes per parameter on each GPU and
12 on the host, which for 27B is 323 GB of host memory; it is costed here and
not run. The dense calibration arm is Qwen3-8B-Base full fine-tuning with fp32
sharded parameters, whose peak memory prediction of 19.8 GB per GPU includes
the extra gradient traffic. If the hybrid's kernels fail under FSDP2, the
fallback is Qwen/Qwen3-32B, with its own ledger: bf16 LoRA at 14.3 GB per GPU
at $N = 8$, and full fine-tuning at 72.3 GB.

### Toolchains as Configuration <a id="ft-scale-tools" name="ft-scale-tools"></a>

The recipe scales to a node by being written down once: LoRA rank 16 on all
linear layers, AdamW, linear warm-up and decay, an effective batch of 8 rows of
1,024 tokens, and token-mean loss over the effective batch. PEFT with TRL
expresses it in one configuration, and torchtune expresses the same recipe as a
second; Unsloth, Axolotl and LLaMA-Factory are configuration-driven wrappers
that run from committed scripts, with Axolotl 0.21 named as the active
alternative and Unsloth's patches noted as changing numerics. The effective
batch is $E = b \cdot k \cdot p$ rows with $\lfloor n / E \rfloor$ steps; a
warm-up rounded by one step changes the learning rate by $\eta / S$ per step,
which is 5% when $S = 20$, the kind of off-by-one the bisection below finds.

Library defaults differ from the recipe, and the differences are found rather
than guessed: clipping, warm-up rounding and loss normalization are checked by
bisecting the library against the from-scratch oracle's first 20 losses, and
the defaults and aligned runs are recorded in configuration files as the
experiment record. Throughput differences are attributed to named mechanisms —
fused cross-entropy, attention backend, packing, gradient checkpointing and
compilation — not to the toolchain as a whole. `d2l.train_flops` reproduces the
4:6:6:8 pattern for LoRA, LoRA with checkpointing, full fine-tuning and full
fine-tuning with checkpointing within 5% of `FlopCounterMode` on one layer.

### Past One Node: A Mixture of Experts <a id="ft-scale-moe" name="ft-scale-moe"></a>

When the model fits no node, the same ledger is read from a released
configuration. Qwen3.5-397B-A17B is analogous to the mixture of
[Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel):
attention, shared experts and routed experts are the three groups that could
carry adapters. Adapters on the attention and shared experts are sharded over
FSDP ranks, but adapters on the routed experts multiply adapter memory by the
expert count while each token trains only the experts it reaches; the frozen
routed experts themselves are placed by expert parallelism rather than gathered
by FSDP. QLoRA's bytes and the node count they save follow from the same
formula, and optimizer-state offload is costed. Hosted trainers such as Tinker
run this same recipe and leave the data, the mask, the rank and the learning
rate to the user.

The T0 ledger reads the safetensors header of Qwen3.5-397B-A17B by range
request (no weights are downloaded; about 403B parameters; Apache-2.0), groups
it by module and sums the element counts, and evaluates LoRA on attention only,
on attention plus shared experts, and on every expert, each in bf16 and NF4.
`d2l.min_gpus` gives the 40 GB cards needed for each, and `d2l.fsdp_comm_time`
with the dispatch model of [Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel) gives the per-step communication. The result is a
table, not a run.

### FSDP2, ZeRO-3 and the Sharded Frozen State <a id="fts-sharding-basics" name="fts-sharding-basics"></a>

The multi-GPU section is the chapter's ledger applied to the sharded state,
and the state is unusual in one respect: most of it is frozen. The recipe's
sharding machinery is FSDP2 — the `fully_shard` transform wrapping each decoder layer
and then the root, under `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)` — and its behaviour on frozen weights is the
section's first fact.

**FSDP2's units.** `fully_shard` wraps a module: the module's parameters become
DTensor-sharded across the data-parallel ranks; before the module runs, its
parameters are all-gathered; after the module's backward, they are re-sharded.
The wrapping in the recipe is one unit per decoder layer plus the root for the
remaining parameters (the embedding and the head), and the root also holds the
shared state. **`MixedPrecisionPolicy`** sets the parameters' compute dtype to bf16 and the
reduction dtype to fp32: the all-gathered weights are bf16 in the forward, and
the gradient reductions run in fp32 so the sums are accurate. The **adapters**
stay in fp32 — the precision policy of [Section 24.4](#sec_lm_lora) — and they are small enough to be
sharded or replicated: the ledger's $N\_a$ is the number of ranks over which the
adapters are shared.

**Frozen weights are sharded like any other state.** FSDP does not look at `requires_grad`
to decide what to shard; a frozen parameter is a parameter, and it is sharded,
all-gathered before its layer runs, and re-sharded after. The consequence is
the section's sentence: LoRA does not remove the gather traffic — the weights
are still read and exchanged every step even though they do not change. What
LoRA removes is the gradient, the optimizer state and the master copy of the
frozen parameters; what it does not remove is the parameter's own gather for
the forward. A reader who expects LoRA on eight GPUs to be free of the weight
communication has misread what is frozen: freezing removes the backward's
gradient work and the optimizer's bytes, not the forward's gathers.

**The sharded state's bytes.** A parameter sharded over N ranks has 1/N of its
elements per rank; a bf16 linear weight's shard is 2 P_lin/N bytes; a
quantized weight's is b_w P_lin/N with b_w = 4.127 bits' worth. The embedding
and the head, at the root's unit, are either sharded or replicated; the
recipe's ledger charges them replicated (W_emb) and the formula's second term,
2 P_rest/N, charges their sharded share — the section's ledger is the granular
version, and the two readings agree when the root wraps them. The **working
set** is the gathered parameters of the units in flight: FSDP can prefetch the
next unit's gather while the current unit computes, and the ledger's $k\_g W\_{\max}$ is
the number of groups in flight times the largest group's weight bytes — the
memory the overlap buys is the memory the prefetch costs.

**Meta-device initialization and distributed checkpoints** complete the
recipe: the model is built on the meta device (no memory), then materialized
per rank from the checkpoint — rank 0's loading or sharded loading — and the
distributed checkpoint saves the sharded state without gathering it. The
checks test what the sharding is supposed to preserve: one-rank FSDP2 matches
the plain loop within $10^{-3}$ relative per step, two ranks match one within $10^{-2}$,
an adapter-only checkpoint saved from rank 0 reloads into a single-GPU model
with logits within bf16, and the parameter counts equal `sum(numel)` on the meta
device.

**The dense-state derivation** is [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp)'s: ZeRO-3's bytes per rank divide the
parameter, gradient and optimizer state by N. The section's state is the same
arithmetic with the frozen weights at their storage format — bf16 or NF4 — and
the adapters' state (16 bytes per adapter parameter) as the only trainable
term. `d2l.fsdp_wrap` and `d2l.fsdp_train_step` are the code; `d2l.min_gpus` solves the ledger for the card size.

### The Per-GPU Ledger in Detail <a id="fts-ledger-detail" name="fts-ledger-detail"></a>

The per-GPU ledger is the section's central formula:

$$M = \frac{b\_w P\_{\text{lin}} + 2 P\_{\text{rest}}}{N} + \frac{16 P\_a}{N\_a} + k\_g W\_{\max} + W\_{\text{emb}} + A + \Lambda,$$

and each term is a choice the recipe makes. $b\_w$ is the bytes per linear
parameter — 2 for bf16, 4.127 for NF4 with double quantization — $P\_{\text{lin}}$ the
linear parameters and $P\_{\text{rest}}$ the embedding and head parameters that stay in bf16
across $N$ ranks; $P\_a$ the adapter parameters shared over $N\_a$ ranks at 16 bytes
per parameter; $k\_g W\_{\max}$ the gathered working set of the groups in flight; $W\_{\text{emb}}$ the
replicated embedding table; $A$ the boundary activations; and $\Lambda$ the NCCL
buffers and allocator.

**The first term** is the sharded weights: the linear parameters at their
storage format divided by the ranks, plus the embedding and head at bf16
divided by the ranks. For Qwen3.8-27B at N = 8 the bf16 shard is 6.72 GB and
the NF4 shard 2.21 GB. **The second term** is the adapters: $P\_a$ at 16 bytes
per parameter shared over $N\_a$ ranks — 0.23 GB at N = 8. **The third term** is
the gathered working set: 4.84 GB in bf16 or 3.31 GB in NF4, the layer's
gathered weights while its unit runs. **The fourth** is the replicated
embedding: the embedding table that stays in bf16 on each rank, its term the
price of the vocabulary's lookup. **The fifth** is the boundary activations,
1.34 GB: the activations at the layer boundaries the checkpointing keeps.
**The sixth** is the NCCL buffers and the allocator's overhead, Λ, the term
the notebook's residual explains.

**The totals.** For Qwen3.8-27B at N = 8: 6.72 + 0.23 + 4.84 + 1.34 = 13.1 GB
for bf16 LoRA, and 2.21 + 0.23 + 3.31 + 1.34 = 7.1 GB for QLoRA, before layer
internals and NCCL, both inside a 40 GB card. Full fine-tuning at 16 bytes per
parameter would be 60.7 GB on each GPU before any activation — the section's
figure — which is why it does not fit. The **card size's role**: the two
adapter arms leave 27 GB and 33 GB respectively for the internal activations
and NCCL" the ledger's Λ covers; the fully unfrozen arm's per-GPU state
exceeds the card several times over.

**The ledger's scaling with N.** The first term falls as 1/N; the second falls
as 1/N_a; the gathered working set does not fall with N (the unit's weights
are gathered on every rank); the embedding does not fall; the boundary
activations fall with the data-parallel divisibility of the batch. The ledger
therefore shows a **floor**: as N grows, the sharded terms shrink and the
gathered, replicated and boundary terms stay, so the per-GPU memory approaches
the working set's. A reader adding GPUs beyond the point where the sharded
terms are small buys speed, not memory. `d2l.min_gpus` solves the inequality for the card
size: the smallest N whose ledger fits the card.

**The ledger's checks** are at N = 1, N = 2 and N = 8 against `max_memory_allocated` per
component group within 15 percent, with the residual explained — the residual
is Λ, the term the ledger does not predict exactly. The per-component grouping
is what makes the check informative: the notebook compares the measured memory
per component (weights, adapters, activations) with the ledger's term by term
rather than only the total.

### Communication, Topology and the All-Gather <a id="fts-comm-detail" name="fts-comm-detail"></a>

FSDP's all-gather is the section's cost, and the topology decides whether it
is exposed or hidden. The section's accounting is the volume times the inverse
bandwidth, and the claim is that the exposed communication is small on an
NVSwitch node and large on PCIe pairs — whichever `topo.txt` shows.

**The volume.** Per layer per step, each rank gathers its unit's parameters:
the unit's weight bytes are read by every rank, so the all-gather's total
traffic per rank is of the order of the unit's bytes times (N − 1)/N, and the
sum over the units is the model's weight bytes times (N − 1)/N per step per
rank. In bf16 that is 2 P_lin/N per rank gathered from the shards; in NF4
4.127 P_lin/(8N). The **reduce-scatter** of the gradients follows the
backward: the adapters' gradients are reduced over the ranks that share them;
the frozen weights have no gradients to reduce. The frozen weights'
communication is therefore an all-gather, not a reduce-scatter.

**The bandwidth** is the node's. An NVSwitch node has a full-bisection fabric:
each pair of GPUs communicates at the NVLink bandwidth and the aggregate
bisection is enough that the all-gather is bounded by the per-GPU link. A
PCIe-only node has pairs of GPUs sharing a switch; the all-gather's traffic
crosses the host's PCIe lanes and the bisection shrinks. `nvidia-smi topo -m` records the
topology — the `topo.txt` file of the run — and the notebook's `d2l.fsdp_comm_time` converts the
volume and the topology's bandwidth into the time.

**Exposed against hidden.** The all-gather can overlap with the previous
unit's compute: FSDP2's prefetch starts the next unit's gather while the
current unit computes, and the prefetched unit's weights are the k_g gathered
groups the ledger's working set pays for. The **exposed** communication is the
time the compute does not hide: with compute time per unit from the FLOPs and
the MFU, the exposed time is max(0, comm − compute) per unit plus the
dependencies that cannot overlap. On an NVSwitch node the compute time
dominates and the exposed time is small; on PCIe pairs the gather time exceeds
the compute and the exposed time is the difference. The timeline figure plots
one step's compute and NCCL spans for A1 and A2 from the profiler: the spans
show which overlap held and which exposed.

**The two arms' step times.** A2's (QLoRA) weight shard is about one third of
A1's (bf16 LoRA), so its all-gather volume is about a third: its step time is
within the dequantization overhead of A1's — the dequantization adds
arithmetic — and lower where the step is communication-bound. The claim is
stated with the qualifier: lower where the step is communication-bound, since
where the step is compute-bound the dequantization's overhead can make A2
slightly slower. The notebook's timing reports medians and interquartile
ranges over five repeats and makes no ranking where the ranges overlap.

**The topology's record.** The run records `topo.txt` first, along with the resolved
kernel tier and a rank-0 memory snapshot; the claim about the communication is
conditioned on the topology recorded. A reader on a different node should
re-read the topology and recompute the exposed time; the section's claim is
not a claim about every interconnect.

### Sharding Quantized Codes and the Shard-Safe View <a id="fts-quant-shard-detail" name="fts-quant-shard-detail"></a>

Packing four-bit codes into bytes and then sharding them runs into a dtype
problem: the sharder wants a floating-point tensor to view and split, while
the codes must stay bytes. The section's solution is the **shard-safe mode**
of `QuantLinear`, the quant-storage trick of FSDP-QLoRA.

**The problem.** FSDP2 shards parameters by viewing them as DTensors and
splitting along dimensions; the splitting is defined for floating-point
dtypes, and a uint8 code tensor is not the sharder's object. The quantized
weight's codes are uint8 — two 4-bit codes per byte — and the scales are
separate tensors. A naive sharding of the packed bytes across ranks would cut
a byte's two nibbles apart or split a block's scale from its codes: the block
boundary matters, and the scale tensor's sharding must match the codes'.

**The shard-safe view.** The mode views the packed codes as a bf16 tensor (the
bytes reinterpreted) for the sharder, lets FSDP shard and all-gather them, and
re-views the gathered tensor as bytes after the gather. The re-view is exact —
the same bytes — and the scales are handled consistently: the double
quantization's state is replicated. The kernel then dequantizes from the bytes
as the single-device path does. The check is exact: the shard-safe view
round-trips bit-exactly, and gathering the shards then dequantizing equals the
single-device `dequantize`.

**The weight traffic's factor.** Weight traffic falls by about three times
rather than four, because the embedding and head stay bf16 and the gathered
working set includes them. The arithmetic: the total weight bytes at bf16 are
2P (53.8 GB for 27B); at NF4 with the linear layers quantized and the
embedding and head at bf16 they are 4.127 P_lin/8 plus 2 P_rest — for 27B,
24.4 billion linear parameters at 4.127 bits (12.6 GB) plus 5.1 GB of bf16
embedding and head, about 17.6 GB — a factor of about 3.05, the section's
"about three times". The factor's consequence is the section's: QLoRA is a
speed argument on PCIe-only nodes as well as a memory argument — where the
all-gather is exposed, the third of the traffic is a third of the time.

**The mixed-dtype hazard** is the silent breakage the view exists for: mixed
dtypes in one FSDP unit — a bf16 weight beside an fp32 adapter, or a uint8
code beside a bf16 scale — make the sharder's view and the kernel's
expectation disagree; the shard-safe mode handles the codes' view explicitly
and the adapter's precision policy keeps the adapters in fp32. The notebook's
check is the bit-exact round trip; a run that fails it has a view bug before
it has an accuracy result.

**The double quantization's replication.** The scale's block structure — one
8-bit scale per 64 weights, one fp32 block scale per 256 scales — is small
enough to replicate: the scales are a fraction of the weight bytes, and the
replication keeps the dequantization's block boundaries intact on every rank.
The notebook's ledger charges the effort in b_w's 4.127 bits and the
replication in the gathered working set's term.

### Full Fine-Tuning, Offload and the Node Counts <a id="fts-full-offload" name="fts-full-offload"></a>

The same arithmetic prices the other two methods. **Full fine-tuning** at 16
bytes per parameter — the ledger's fp32-or-bf16-with-master row — needs 18
cards of 40 GB or 7 of 80 GB for 27B; the section's per-GPU figure at N = 8 is
60.7 GB before any activation, and the section reads the node count from it.
The **ZeRO-3 with CPU offload of the optimizer state** moves the optimizer
state to host memory: 4 bytes per parameter on each GPU and 12 on the host,
which for 27B is 323 GB of host memory — 12 × 26.9 billion bytes — and it is
costed here and not run. The offload's arithmetic is the host memory's and the
PCIe transfer's: the optimizer step's moments move over PCIe, and the transfer
time is the price.

**The dense calibration arm** is Qwen3-8B-Base full fine-tuning with fp32
sharded parameters; its peak-memory prediction of 19.8 GB per GPU includes the
extra gradient traffic — the gradient reduction's buffers and the sharded
gradients — the model predicts. The arm is the calibration of the ledger's
dense case: it checks the ledger's prediction for a fully trainable model
against `max_memory_allocated` within 15 percent. **The fallback model** is Qwen/Qwen3-32B with
its own ledger: bf16 LoRA at 14.3 GB per GPU at N = 8 and full fine-tuning at
72.3 GB. A reader comparing the two models' ledgers sees the arithmetic's
scale: the 27B and the 32B differ in the parameter count and the vocabulary,
and the fallback's ledger is the same formula with those numbers.

**The node counts** follow from the per-GPU ledgers: the number of cards is
the smallest N for which the ledger fits the card, `d2l.min_gpus`'s solution. For full
fine-tuning of 27B at 16 bytes per parameter the ledger's first term is 16
P/N; for 40 GB cards the smallest N making it fit is the quoted 18, and for 80
GB cards 7; the adapter arms' ledgers fit eight 40 GB cards with room. The
**GPU-hours** side of the ledger: a LoRA run of 200 million tokens at 30
percent MFU costs 8PD FLOPs — 8 × 26.9 × 10⁹ × 200 × 10⁶ ≈ 4.1 × 10¹⁹ FLOP —
and at A100 bf16's 312 TFLOPs times 30 percent MFU the time is about 122
GPU-hours.

**The arithmetic's reading** is the section's: the ledger prices the three
methods before any GPU is rented, and the node count is the ledger's output. A
reader planning a run reads the ledger for the card, picks the method the card
allows, and runs the notebook's checks before trusting the run.

### Toolchains, Defaults and the Bisection <a id="fts-tools-detail" name="fts-tools-detail"></a>

The recipe scales to a node by being written down once, and the section's
toolchain subsection is about the gap between writing it in a library and
running it from scratch. **The recipe** is: LoRA rank 16 on all linear layers,
AdamW, linear warm-up and decay, an effective batch of 8 rows of 1,024 tokens,
and token-mean loss over the effective batch. PEFT with TRL expresses it in
one configuration; torchtune expresses the same recipe as a second; Unsloth,
Axolotl and LLaMA-Factory are configuration-driven wrappers that run from
committed scripts, with Axolotl 0.21 named as the active alternative and
Unsloth's patches noted as changing numerics.

**The effective batch** is E = b · k · p rows — micro-batch b, accumulation k,
data-parallel p — with floor(n/E) steps for n rows; the warm-up is a number of
steps, and a warm-up rounded by one step changes the learning rate by η/S per
step, which is 5 percent when S = 20. The off-by-one is the kind of difference
the bisection below finds: the recipe's warm-up is a number of steps; the
library's is a number of steps computed from a fraction of the total by its
own rounding, and the two differ by one.

**Library defaults differ from the recipe, and the differences are found
rather than guessed.** Clipping, warm-up rounding and loss normalization are
the named suspects: a library's default gradient clipping may be absent or
1.0; its loss may be summed over tokens or averaged per sequence; its warm-up
may round differently. The **bisection** compares the library against the
from-scratch oracle's first 20 losses step by step: the run is aligned option
by option — the loss normalization first, the warm-up rounding second, the
clipping third — until the first 20 losses match within `rtol=1e-2` per step. The
defaults and the aligned runs are recorded in configuration files as the
experiment record. The check's form is the claim: at least two library
defaults differ from the recipe, and aligning them reproduces the oracle's
trace; the **defaults run diverges at the step the bisection names**.

**Throughput differences** are attributed to named mechanisms — fused
cross-entropy, attention backend, packing, gradient checkpointing and
compilation — not to the toolchain as a whole. The **ablation ladder** on PEFT
with TRL toggles them one at a time: SDPA against flash attention, Liger
kernels, packing, checkpointing, `torch.compile`; the ladder's cells attribute each
throughput gap to its mechanism. A toolchain that is slower because its loss
is unfused is a different finding from one that is slower because its
attention is SDPA; the ladder is how the notebook tells them apart.

**The checks** are the alignment's: `copy_lora_weights` into PEFT gives step-0 logits within
$10^{-3}$ relative; the aligned TRL run's first 20 losses are within `rtol=1e-2` per step of
the oracle; one-rank FSDP2 matches the plain loop within $10^{-3}$ relative per step
and two ranks match one within $10^{-2}$. **The toolchains' positions**: PEFT with
TRL is the primary; torchtune the second, from its committed log; the wrappers
are the active alternatives; Unsloth's patches change the numerics, so its
runs are not the oracle's comparison. The **train_flops check** ties the
toolchains' FLOP accounting to the oracle's: `d2l.train_flops` reproduces the 4:6:6:8
pattern for LoRA, LoRA with checkpointing, full fine-tuning and full
fine-tuning with checkpointing within 5 percent of `FlopCounterMode` on one layer.

### FLOPs, MFU and the 4:6:6:8 Pattern <a id="fts-flops-detail" name="fts-flops-detail"></a>

The section's FLOP accounting is the training ledger's second column, and the
4:6:6:8 pattern is its summary. **FLOPs per token** for a dense model is 6P:
2P in the forward (each parameter times two operations per token) and 4P in
the backward (the activation gradient's 2P and the weight gradient's 2P). The
**LoRA** arm's forward is the full model's 2P — the adapters add a small term
— and its backward does not compute the frozen weights' gradients: 2P for the
input's gradients through the frozen layers (the chain rule still runs through
them) plus the adapters' own; the pattern's 4 is 2P forward plus 2P backward.
**Gradient checkpointing** adds a recomputed forward to the backward: +2P, so
LoRA with checkpointing is 6P and full fine-tuning with checkpointing is 8P.
The pattern 4:6:6:8 is those four numbers in units of P per token: LoRA 4,
LoRA with checkpointing 6, full fine-tuning 6, full with checkpointing 8.

**The pattern's qualifications**: the attention's quadratic term is not in the
6P; it adds with the sequence length; at the section's rows of 1,024 tokens it
is small against the linear terms; the vocabulary's logits term is separate
and the chunked loss keeps it out of the peak memory but not out of the FLOP
count. `d2l.flops_per_token` returns the pattern's number for a configuration, and the check is
its reproduction within 5 percent of `FlopCounterMode` on one layer.

**MFU** — model FLOPs utilization — is the achieved FLOPs per second over the
chip's peak (`d2l.chip_specs`). The MFU is labelled **"matmul-only"** because the
delta-rule kernels of the hybrid model are invisible to the FLOP counter: the
counter's terms are the matmuls' 6P (or the arm's pattern); the Gated
DeltaNet's work does not appear, so the ratio the counter reports is the
matmul's. A reader comparing an MFU across models should check where the label
says; the label is the section's honesty about the counter's scope. `d2l.mfu`
computes it; the chapter's [Section 21.2](05_pretraining.md#sec_lm_reference_model) derived the reference.

**The GPU-hours** follow: FLOPs = 8PD for a full fine-tuning (or the arm's
pattern times PD), and the GPU-hours = FLOPs/(MFU × peak). The exercise's
200-million-token LoRA run: 8PD = 4.1 × 10¹⁹ FLOP (its P is the model's
parameters and D the tokens), at 30 percent MFU on A100's peak the time is
about 122 GPU-hours. The **worked reading** is the section's: the pattern
prices the arms' FLOPs before the run; the MFU's label says what the counter
counts; and the GPU-hours is the product.

### Mixture-of-Experts at Scale and the Header Ledger <a id="fts-moe-detail" name="fts-moe-detail"></a>

When the model fits no node, the same ledger is read from a released
configuration. **Qwen3.5-397B-A17B** — about 403 billion parameters,
Apache-2.0 — is analogous to the mixture of [Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel): attention, shared experts and
routed experts are the three groups that could carry adapters. Adapters on the
attention and shared experts are sharded over FSDP ranks; adapters on the
routed experts multiply adapter memory by the expert count while each token
trains only the experts it reaches; and the frozen routed experts themselves
are placed by expert parallelism rather than gathered by FSDP.

**The three groups' ledger.** Attention and shared experts are dense: their
adapters are the ledger's ordinary second term, 16 P_a/N_a over the FSDP
ranks. Routed experts are sparse: each token reaches a few experts of the
many, so the adapter's parameter count on the routed experts is the expert
count times the per-expert adapter, while the active adapter FLOPs are per
token's reached experts only. The ledger's answer is that adapters on every
expert multiply the adapter memory by the expert count — a term that can
dominate the adapter budget — while the frozen routed experts are the expert
paragraph's placement: expert parallelism places the experts, not FSDP's
gather. **QLoRA's bytes** and the node count they save follow from the same
formula — the quantized weights' bytes per rank, the gathered working set, the
activations — and the **optimizer-state offload** is costed as before.
**Hosted trainers** such as Tinker run this same recipe and leave the data,
the mask, the rank and the learning rate to the user.

**The T0 ledger** is a computation, not a run: it reads the safetensors header
of Qwen3.5-397B-A17B by range request — no weights are downloaded, about 403
billion parameters, Apache-2.0 — groups it by module and sums the element
counts, and evaluates LoRA on attention only, on attention plus shared
experts, and on every expert, each in bf16 and NF4. `d2l.min_gpus` gives the 40 GB cards
needed for each; `d2l.fsdp_comm_time` with the dispatch model of [Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel) gives the per-step
communication.

**The result is a table, not a run**: the header's element counts give the
parameter counts per group; the ledger gives the memory per GPU for each
adapter placement and each precision; the communication model gives the
per-step traffic; and the node count is the smallest N fitting the card. The
section's claim about the mixture is the table's reading: the attention-only
and attention-plus-shared placements fit the node budget; the every-expert
placement is the term to cost; and the expert-parallel placement of the frozen
experts is what makes the mixture's memory feasible at all. **The header
read** is the chapter's [Section 18.1](02_pretrained.md#sec_lm_hf_models) facility (`d2l.safetensors_header`), and the T0 ledger runs without a
GPU.

### Worked Cases: Ledger, Node Counts and Communication by Numbers <a id="fts-worked" name="fts-worked"></a>

The section's numbers are checkable term by term. **The ledger for Qwen3.8-27B
at N = 8.** The model has 26,895,998,464 text-only parameters; at bf16 its
weights are 53.8 GB, and its shard is 6.72 GB. With the linear layers in NF4
and the embedding and head at bf16 the shard is 2.21 GB: 24.4 billion linear
parameters at 4.127 bits are 12.6 GB and the 5.1 GB of embedding and head (2.5
GB each) make 17.7 GB, divided by 8 the 2.21 GB. The adapters at rank 16
all-linear are 0.23 GB per rank; the gathered working set is 4.84 GB in bf16
or 3.31 GB in NF4; the boundary activations are 1.34 GB. The totals: 6.72 +
0.23 + 4.84 + 1.34 = 13.13 GB for bf16 LoRA and 2.21 + 0.23 + 3.31 + 1.34 =
7.09 GB for QLoRA. The full fine-tuning ledger's 16 bytes per parameter is
60.7 GB per GPU at N = 8, before any activation.

**The node counts.** Full fine-tuning at 16 bytes per parameter: 18 cards of
40 GB or 7 of 80 GB for 27B. ZeRO-3 with CPU offload: 4 bytes per parameter on
each GPU and 12 on the host; the host memory is 12 × 26.9 billion = 323 GB.
The dense calibration arm, Qwen3-8B full fine-tuning with fp32 sharded
parameters: 19.8 GB per GPU predicted including the extra gradient traffic.
The fallback Qwen3-32B: bf16 LoRA at 14.3 GB per GPU at N = 8; full
fine-tuning at 72.3 GB.

**The weight traffic.** The bf16 weight bytes are 2P = 53.8 GB for 27B; the
NF4 bytes are 4.127 P_lin/8 + 2 P_rest = 12.6 + 5.1 = 17.7 GB; the ratio is
53.8/17.7 = 3.04 — about three times, not four. The gathered working set's
share (the embedding and head included) is the reason the factor is below the
code width's ratio.

**The communication volume.** Per step per rank the all-gather moves of the
order of the unit's bytes times (N − 1)/N: for a 27B layer unit of 4.84 GB
gathered in bf16 the per-rank traffic per unit is about 4.84 × 7/8 = 4.2 GB;
the time is that over the link bandwidth, the NVLink bandwidth on an NVSwitch
node and the PCIe bandwidth on a PCIe pair. The exposed time is the part the
compute does not hide: on the NVSwitch node the compute per unit exceeds the
gather and the exposed time is small; on PCIe pairs the gather exceeds the
compute and the exposed time is the difference.

**The FLOP pattern.** LoRA 4P per token, LoRA with checkpointing 6P, full
fine-tuning 6P, full with checkpointing 8P. The 4:6:6:8 check is `d2l.train_flops` against
`FlopCounterMode` within 5 percent on one layer.

**The GPU-hours.** 200 million LoRA tokens: 8PD at P = 26.9 billion and D =
200 million is 8 × 26.9 × 10⁹ × 200 × 10⁶ ≈ 4.3 × 10¹⁹ FLOP (the exercise's
4.1 × 10¹⁹ uses its rounded P); at 30 percent MFU of A100's 312 TFLOPs bf16
(93.6 TFLOPs effective) the time is 4.3 × 10¹⁹/9.36 × 10¹³ ≈ 4.6 × 10⁵ s ≈ 127
GPU-hours; the exercise's quoted 122 is the same arithmetic at its rounded
inputs.

**The warm-up off-by-one.** With S = 20 warm-up steps, one step's rounding is
η/20 = 5 percent of the peak learning rate: the size of the difference the
bisection finds between the recipe and a library's rounding.

**The effective batch.** 40,000 rows at the effective batch E = b · k · p = 16
rows (the T3 configuration's global batch of 16 rows of 1,024 tokens) is
40,000/16 = 2,500 steps; the T3 arms are 40 steps each, 10 warm-up and 30
timed.

### Evaluation Protocol and Statistics for the Scale Runs <a id="fts-eval-protocol" name="fts-eval-protocol"></a>

The notebook's protocol is the chapter's four-field discipline at the
multi-GPU setting, with the arms, the tiers and the checks named.

**The T3 run**: 8× A100 40 GB with FSDP2 wrapping each decoder layer and then
the root, `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`, fp32 adapters, meta-device initialization with rank-0 or
sharded loading, distributed checkpoints, `lm-sft-mix-v1`, global batch 16 rows of 1,024
tokens, micro-batch 2 per GPU, activation checkpointing and chunked loss. Its
arms are A1, bf16 LoRA rank 16; A2, QLoRA NF4 with double quantization in
shard-safe mode; and A3, Qwen3-8B-Base full fine-tuning with fp32 sharded
parameters, 40 steps each (10 warm-up, 30 timed), with `nvidia-smi topo -m`, the resolved Gated
DeltaNet kernel tier and a rank-0 memory snapshot recorded first.

**The fallback** is Qwen3-32B with its own ledger. **The T1 reduction** runs
one-rank FSDP2 on `Qwen/Qwen3.5-0.8B-Base` with LoRA and QLoRA against the plain loop, plus the
toolchain cells: the [Section 24.4](#sec_lm_lora) recipe in PEFT with TRL (defaults, then aligned) and
in torchtune from its committed log, 20 steps each, and the ablation ladder on
PEFT with TRL (SDPA against flash attention, Liger kernels, packing,
checkpointing, `torch.compile`). The **T2 pair** checks two-rank correctness and the
measured sharding factor.

**The checks** are the ledger's equalities and the runs' tolerances. Parameter
counts equal `sum(numel)` on the meta device: 26,895,998,464 text-only for Qwen3.8-27B,
the Qwen3.5-0.8B-Base text count from its header, and 8,190,735,360 for 8B.
`train_flops` reproduces the 4:6:6:8 pattern within 5 percent of `FlopCounterMode` on one layer.
One-rank FSDP2 matches the plain loop within $10^{-3}$ relative per step and two
ranks match one within $10^{-2}$; an adapter-only checkpoint saved from rank 0
reloads into a single-GPU model with logits within bf16; the shard-safe view
round-trips and gather-then-dequantize equals the single-device `dequantize`; the Gated
DeltaNet kernel matches the pure-PyTorch reference within bf16 on one layer;
`copy_lora_weights` into PEFT gives step-0 logits within $10^{-3}$ relative; and the aligned TRL
run's first 20 losses are within `rtol=1e-2` per step of the oracle, with the defaults
run diverging at the step the bisection names.

**The claims** that survive the noise are six: per-GPU peak memory is within
15 percent of the ledger for A1 and A2; A2's weight shard is about one third
of A1's and its step time stays within the dequantization overhead of A1,
lower where the step is communication-bound; A3's peak is within 15 percent of
its 19.8 GB prediction with the extra gradient traffic the model predicts;
exposed communication is small on an NVSwitch node and large on PCIe pairs,
whichever `topo.txt` shows; at least two library defaults differ from the recipe, and
aligning them reproduces the oracle's trace; and throughput differences are
explained by the named mechanisms, with medians and interquartile ranges over
five repeats and no ranking where the ranges overlap.

**The hybrid model's kernel tiers** are checked in order — Hub kernels, then
`flash-linear-attention`, then the pure-PyTorch chunked delta rule, which is correct but slow,
memory-hungry and rejects packing, and prints a warning when the fast kernels
were not used. Any failure, a NaN in a delta-rule layer, or a first step far
from the ledger triggers the dense fallback, and the mixed-precision policy
must not cast the fp32 `A_log` and gated-norm parameters. **The silent breakages
to test** are: every rank loading the full checkpoint (eight times 54 GB); `reshard_after_forward=False`
keeping a full extra copy; the embedding and head at vocabulary 248,320 (2.5
GB each) and the logits returning if the loss is not chunked; mixed dtypes in
one FSDP unit, which the shard-safe view exists for; comparing arms with
different masks or batches; one `nvidia-smi` reading instead of `max_memory_allocated`, the snapshot and
the topology; and merging a 27B LoRA, which needs about 54 GB of host RAM out
of band.

**The reused pieces** are `d2l.launch` ([Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs)), `d2l.fsdp_wrap` and `d2l.fsdp_train_step` ([Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp)), `d2l.flops_per_token` and `d2l.mfu` ([Section 21.2](05_pretraining.md#sec_lm_reference_model), with
MFU labelled "matmul-only" because the delta-rule kernels are invisible to the
FLOP counter), `d2l.chip_specs` ([Section 22.1](06_hardware.md#sec_lm_accelerator_design)) and `d2l.safetensors_header` ([Section 18.1](02_pretrained.md#sec_lm_hf_models)).

### Related Methods and Contrasts <a id="fts-relations" name="fts-relations"></a>

The scale section sits on the parallelism chapter's machinery and the
chapter's three fine-tuning methods, and its neighbours differ in what is
sharded.

**Against FSDP's dense state ([Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp)).** The dense-state derivation shards
parameters, gradients and optimizer state of a fully trainable model; the
scale section shards the frozen weights at their storage format and the
adapters' small state. The formula is the same, the terms are the chapter's
ledger's with the frozen weights' bytes and the adapters' 16.

**Against expert parallelism ([Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel)).** The mixture's routed experts are placed
by expert parallelism; the section's header ledger prices adapters on
attention, shared experts and every expert. The dispatch model of that section
gives the per-step communication the `d2l.fsdp_comm_time` calls.

**Against LoRA ([Section 24.4](#sec_lm_lora)).** LoRA's layer and scaling rule are unchanged; the
sharding adds the all-gather and the shard-safe view. The adapter's state dict
is the same; the distributed checkpoint saves it.

**Against QLoRA ([Section 24.5](#sec_lm_qlora)).** The quantized base's codes are the tensor the sharder
cannot split directly; the shard-safe view is the section's addition. The
double quantization's state is replicated.

**Against full fine-tuning ([Section 24.1](#sec_lm_full_finetuning)).** The dense calibration arm is the chapter's
full fine-tuning in the sharded setting, with the extra gradient traffic the
ledger predicts; the node count arithmetic prices the method that does not
fit.

**Against toolchains and hosted trainers.** PEFT with TRL, torchtune, Unsloth,
Axolotl, LLaMA-Factory and the hosted Tinker are the recipe's expressions; the
bisection, the ablation ladder and the checks are how the section tells a
configuration difference from a throughput mechanism.

**Against inference serving ([Chapter 29](13_inference.md#chap_lm_inference)).** The QTensor layout is shared, and the
shard-safe view's byte-level identity is the inference chapters' format's
precondition; serving many adapters is [Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving).

### Open Questions: Fine-Tuning at Scale <a id="fts-open" name="fts-open"></a>

The section's evidence is a ledger, a node's measurements and a header's
arithmetic; the questions it leaves are the scaling literature's.

The first is the **gather traffic of frozen weights**. LoRA does not remove
the all-gather — the frozen weights are gathered for every layer every step —
and the section's ledger shows the gathered working set as the term that does
not fall with N. Whether a different placement (keep the frozen weights
gathered, shard the activations; or tensor-parallel the layers) removes more
of the traffic than the FSDP2 recipe, and at what memory, is the open
question.

The second is the **placement on the mixture**. The header ledger prices
adapters on attention, shared experts and every expert; whether the
every-expert placement is ever worth its adapter memory, or whether
attention-plus-shared is the right default for mixtures, is empirical — the
section's table is arithmetic, not a run.

The third is the **offload's economics**. The ZeRO-3 CPU-offload arithmetic is
costed and not run: 4 bytes on the GPU, 12 on the host, 323 GB for 27B. The
PCIe transfer's time against the card's compute, and whether an offload
schedule with prefetch hides it, is a measurement the section does not make.

The fourth is the **toolchain's alignment**. The bisection finds defaults that
differ; whether the major toolchains converge on a canonical recipe — the same
warm-up rounding, the same loss normalization, the same clipping — or keep
diverging as they add defaults, is the ecosystem's question.

The fifth is the **hybrid kernel tier**. The Gated DeltaNet kernel's tiers —
Hub kernels, flash-linear-attention, the pure-PyTorch delta rule — and the
mixed-precision policy's treatment of the fp32 `A_log` and gated-norm parameters
are the section's handling of a model whose kernels are not the dense
transformer's. Whether the delta-rule kernels' MLX-style or fused
implementations will be counted by the FLOP counter, and whether the MFU
label's "matmul-only" caveat persists, is the kernels' question.

The sixth is the **distributed checkpoint**. The section checks an
adapter-only checkpoint from rank 0 reloading into a single-GPU model; whether
the sharded dense checkpoint's formats standardize — and whether a merged 27B
LoRA, which needs 54 GB of host RAM out of band, should be merged in a
distributed way — is the deployment's open end.

### A Checklist for a Multi-GPU Fine-Tuning Run <a id="fts-checklist" name="fts-checklist"></a>

A reader planning a multi-GPU fine-tuning run can use the section's protocol
as a checklist.

1. **Write the ledger before renting.** The per-GPU formula: (b_w P_lin + 2
   P_rest)/N + 16 P_a/N_a + k_g W_max + W_emb + A + Λ; solve it for the card
   with `d2l.min_gpus`; the node count and the method follow.
2. **Record the topology and the kernels first.** `nvidia-smi topo -m` to `topo.txt`, the resolved
   kernel tier, a rank-0 memory snapshot; the communication claim is
   conditioned on them.
3. **Pick the wrapping.** FSDP2 `fully_shard` per decoder layer and the root; `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`; fp32
   adapters; meta-device initialization and distributed checkpoints.
4. **Check the parameter counts.** `sum(numel)` on the meta device equals the model's
   text-only count; the adapter count equals the target set's sum.
5. **Use the shard-safe view for quantized codes.** View the packed codes as
   bf16 for the sharder, re-view bytes after the gather; the view round-trips
   bit-exactly and gather-then-dequantize equals the single-device path; the
   double-quantization state is replicated.
6. **Write the recipe once.** LoRA rank 16 on all linear layers, AdamW, linear
   warm-up and decay, effective batch 8 rows of 1,024, token-mean loss; the
   effective batch E = b · k · p rows with floor(n/E) steps.
7. **Bisect the library against the oracle.** Align the loss normalization,
   the warm-up rounding and the clipping until the first 20 losses are within
   `rtol=1e-2` per step; record the defaults and the aligned configuration.
8. **Attribute the throughput.** The ablation ladder: attention backend, fused
   cross-entropy, Liger kernels, packing, checkpointing, compilation — one
   mechanism at a time; medians and IQRs over five repeats.
9. **Report the checks' tolerances.** The ledger within 15 percent; one-rank
   FSDP2 within $10^{-3}$ per step and two ranks within $10^{-2}$; the `train_flops` pattern within
   5 percent; the aligned trace within `rtol=1e-2`.
10. **Read the header for the model that fits no node.** The T0 ledger reads
    the safetensors header by range request, groups the parameters, and prices
    the adapter placements — a table, not a run.

The checklist's order is the order of failure: the ledger and the topology
come before the run, the checks' parameter counts and shard-safe round trip
before the training, and the bisection and the ablation ladder before any
throughput claim. A reader who keeps the four fields of the claims —
comparison, metric, band, repeats — beside the checks has the section's
protocol in a page.

### What the Section Establishes <a id="fts-closing" name="fts-closing"></a>

The section's exact content is a ledger and its checks. Frozen weights are
sharded and all-gathered per layer under FSDP2 just like trainable state, so
LoRA does not remove the weight traffic; the per-GPU ledger is M = (b_w P_lin
+ 2 P_rest)/N + 16 P_a/N_a + k_g W_max + W_emb + A + Λ, and `d2l.min_gpus` solves it for
the card size. For Qwen3.8-27B at N = 8 the ledger gives 13.1 GB for bf16 LoRA
and 7.1 GB for QLoRA per GPU, against 60.7 GB for full fine-tuning. QLoRA's
packed codes are viewed as bf16 for the sharder and re-viewed as bytes after
the gather; weight traffic falls about three times, not four, because the
embedding and head stay in bf16. Full fine-tuning of 27B at 16 bytes per
parameter needs 18 cards of 40 GB or 7 of 80 GB; ZeRO-3 with CPU offload puts
4 bytes per parameter on the GPU and 12 on the host (323 GB for 27B). A
toolchain is the recipe in configuration: library defaults that differ —
clipping, warm-up rounding, loss normalization — are found by bisection
against the oracle's first 20 losses, and throughput gaps are attributed to
named mechanisms. Past one node, the mixture-of-experts ledger puts adapters
on attention and shared experts, counts routed-expert adapters by expert
count, and places frozen experts by expert parallelism; it is arithmetic on a
header, not a run. The notebook checks memory within 15 percent of the ledger
for A1 and A2, the 4:6:6:8 FLOP pattern, shard-safe exactness, two-rank
agreement and the aligned TRL trace.

The reader who wants the larger claim — that a 27B model fine-tunes on one
node — should read the ledger as the answer: the adapter arms' 13.1 and 7.1 GB
per GPU fit a 40 GB card, the full fine-tuning's 60.7 GB does not, and the
notebook's checks are the ledger's test against `max_memory_allocated`. The section's
one-sentence rule is the ledger's term by term: know the weight shard's bytes,
the adapter's share, the gathered working set, the embedding's replication,
the boundary activations and the NCCL reserve; make the node count the
inequality's answer; and check the topology and the trace before trusting the
time.

### An Annotated Example: A 27B LoRA Step through the Ledger <a id="fts-example" name="fts-example"></a>

One step of arm A1 — bf16 LoRA rank 16 on Qwen3.8-27B, eight 40 GB cards —
read through the ledger. The **weights' shard** is 6.72 GB: the 26.9 billion
parameters at bf16, 53.8 GB, divided by eight. The **adapters** are 0.23 GB:
the rank-16 adapters at 16 bytes per parameter, their 0.23 GB per rank — about
115 million adapter parameters per eight ranks' budget. The **gathered working
set** is 4.84 GB: the unit in flight's weights gathered in bf16, the largest
layer's share times the groups prefetched. The **embedding** is replicated —
the 2.5 GB table on every rank — and the **boundary activations** are 1.34 GB:
the activations the checkpointing keeps at the layer boundaries for the
micro-batch of two rows of 1,024 tokens. The **NCCL buffers and allocator** Λ
are the residual the notebook explains. The total is 13.1 GB of the 40 GB
card; the rest is the internal activations, the logits' chunk and the
allocator's headroom.

The **step's timeline**: each of the 28 (or more) decoder layers' units is
all-gathered, computed and re-sharded; the prefetch overlaps the next unit's
gather with the current unit's compute; the adapters' gradients are
reduce-scattered over the ranks that share them; the observation of the
timeline figure is that the compute spans dominate and the NCCL spans are
mostly hidden on the NVSwitch node. **The FLOPs per token** are 4P by the
pattern (2P forward plus 2P backward through the frozen layers), times the
tokens per step: the T3 batch of 16 rows × 1,024 tokens = 16,384 tokens → 4 ×
26.9 × 10⁹ × 16,384 = 1.76 × 10¹⁵ FLOP per step; at 30 percent MFU on the
eight A100s (8 × 93.6 TFLOPs = 749 TFLOPs effective) the step's compute is
about 2.3 seconds. The **step's memory** is the ledger's 13.1 GB plus the
internal activations the ledger's Λ covers.

The **comparison's step** for A2 (QLoRA): the weights' shard is 2.21 GB, the
working set 3.31 GB, the rest the same; the total 7.1 GB; the dequantization
adds arithmetic to the compute and removes two-thirds of the all-gather; the
step time is within the dequantization's overhead of A1's, lower where the
step is communication-bound. **The full fine-tuning's step** (A3, 8B): the
dense calibration arm's 19.8 GB per GPU at N = 8 with the extra gradient
traffic, the ledger's first term at 16 bytes per parameter for the 8B model.

The **lesson of the example**: each ledger term is a choice — the wrapping,
the precision, the adapters' replication, the prefetch, the batch — and the
step's fit is the sum's. A reader changing one (a larger micro-batch, a
different rank, a longer sequence) recomputes the corresponding term before
the run; the checks then compare the run's `max_memory_allocated` with the new sum.

### Notation for This Section <a id="fts-notation" name="fts-notation"></a>

The section's symbols are the ledger's and the communication's. N is the
number of ranks; N_a the number of ranks over which the adapters are shared;
b_w the bytes per linear parameter (2 for bf16, 4.127 for NF4 with double
quantization); P_lin the linear parameters; P_rest the embedding and head
parameters that stay in bf16; P_a the adapter parameters; k_g the number of
gather groups in flight and W_max the largest group's weight bytes; W_emb the
replicated embedding table; A the boundary activations; Λ the NCCL buffers and
allocator. M is the per-GPU memory. b_w is the same symbol as the ledger of
[Section 24.1](#sec_lm_full_finetuning) with the frozen weights' value.

The FLOP symbols are P for the model's parameters, D for the tokens, 8PD for
the full fine-tuning's FLOPs, and the pattern in units of P per token: 4 for
LoRA, 6 for LoRA with checkpointing and for full fine-tuning, 8 for full with
checkpointing. MFU is the model FLOPs utilization, labelled "matmul-only" for
the hybrid model.

The communication symbols are the link bandwidth and the exposed time; the
toolchain symbols are the effective batch E = b · k · p (micro-batch,
accumulation, data-parallel ranks) with floor(n/E) steps; the warm-up S and
η/S; the tolerances 15 percent, $10^{-3}$, $10^{-2}$, 5 percent and `rtol=1e-2`. The model names
are Qwen3.8-27B (26,895,998,464 text-only parameters), Qwen3-8B
(8,190,735,360), Qwen3-32B (the fallback), Qwen3.5-0.8B-Base (the T1
reduction) and Qwen3.5-397B-A17B (about 403 billion parameters, Apache-2.0). A
table that reports a memory without N and the sequence length, or a FLOP count
without its pattern, is ambiguous in the way the notation note exists to
prevent.

The committed tables name the fields in their headers: the ledger table names
N and the storage format, the memory figure names allocated and reserved, the
FLOP table names the pattern and the counter, and the toolchain table names
the defaults and the alignment. A reader copying a number should copy its
header: the same memory at a different N is a different ledger, and the same
throughput at a different ladder rung is a different mechanism.

### Reading the Section's Claims <a id="fts-reading" name="fts-reading"></a>

The section's claims have the chapter's four-field form, with the scale run's
tolerances.

The **memory claim** is that per-GPU peak memory is within 15 percent of the
ledger for A1 and A2. The comparison is the measured `max_memory_allocated` against the ledger's
sum; the metric is the per-component memory; the band is 15 percent; the
residual is the ledger's Λ explained. The claim is about the ledger's formula,
not only the total: the per-component groups are compared term by term.

The **shard and step-time claim** is that A2's weight shard is about one third
of A1's and its step time stays within the dequantization overhead of A1,
lower where the step is communication-bound. The comparison is the two arms'
shards and step times; the metric is the sharded weight bytes and the timed
step; the qualifier is the boundary between communication- and compute-bound
steps; the repeats are five, medians and IQRs reported, no ranking where the
ranges overlap.

The **dense calibration claim** is that A3's peak is within 15 percent of its
19.8 GB prediction with the extra gradient traffic the model predicts. The
comparison is the 8B full fine-tuning arm against the ledger's dense case; the
band is 15 percent — the calibration of the ledger's second use.

The **communication claim** is that exposed communication is small on an
NVSwitch node and large on PCIe pairs, whichever `topo.txt` shows. The comparison is
the timeline's exposed spans against the topology; the metric is the exposed
time's share; the record is `topo.txt` first.

The **toolchain claim** is that at least two library defaults differ from the
recipe, and aligning them reproduces the oracle's trace. The comparison is the
library's first 20 losses against the from-scratch oracle's; the metric is the
per-step relative difference; the band is `rtol=1e-2`; the bisection names the step at
which the defaults run diverges.

The **throughput claim** is that differences are explained by the named
mechanisms, with medians and IQRs over five repeats. The comparison is the
ablation ladder's cells; the metric is the throughput; the counter-hypothesis
— the toolchain as a whole — is what the ladder rules out.

The **negative claims** are part of the record: LoRA does not remove the
all-gather; the embedding and head stay bf16 and cap the traffic's factor at
about three; `reshard_after_forward=False` keeps an extra copy; every rank loading the full checkpoint
is eight times 54 GB; and merging a 27B LoRA needs 54 GB of host RAM out of
band. Each has a silent-breakage test or a sentence.

### Topology, Bandwidth and the Exposed Time by Numbers <a id="fts-topo" name="fts-topo"></a>

The exposed communication is a subtraction of times, and the times come from
the topology's bandwidths.

**The topology's record.** `nvidia-smi topo -m` writes the GPU-to-GPU matrix: NVLink's `NV12`, a
PCIe switch's `PIX`, a different CPU socket's `SYS`. The **NVSwitch node** has the
NVLink fabric: every pair communicates at the NVLink bandwidth, and the
bisection is the full node's. The **PCIe pair** shares the host's lanes: the
pair's bandwidth is the PCIe link's, and the all-gather across the pairs
crosses the host.

**The volume per step per rank.** The all-gather moves of the order of the
unit's gathered bytes times (N − 1)/N: with the unit's gathered weight bytes
W_max (the ledger's W_max is the gathered bytes of one group), the traffic per
rank per unit is W_max ′ (N − 1)/N; the sum over the units is the model's
weight bytes times (N − 1)/N per rank per step. In bf16 that is 53.8 GB × 7/8
≈ 47.1 GB per rank per step for 27B at N = 8; in NF4, 17.7 GB × 7/8 ≈ 15.5 GB.
The ratio of the two is the three-times factor.

**The time.** The all-gather time per rank per step is the traffic over the
link's bandwidth: at an NVLink bandwidth of the order of hundreds of GB/s the
bf16 traffic's time is in the tens of milliseconds; at a PCIe bandwidth of the
order of tens of GB/s the same traffic is hundreds of milliseconds. The
**compute time per step** is the FLOPs over the achieved rate: the LoRA step's
1.76 × 10¹⁵ FLOP at 749 TFLOPs effective (30 percent MFU on eight A100s) is
about 2.3 s. The **exposed time** is max(0, comm − compute) per unit plus the
non-overlappable dependencies: the NVSwitch node's gather is a small fraction
of the compute and the exposed time is small; the PCIe pair's gather can
exceed the compute and the exposed time is the difference. The notebook's
figures are the timeline's spans — compute and NCCL — from the profiler, for
A1 and A2, on the recorded topology.

**The prefetch's memory.** The overlap that hides the gather is bought with
the ledger's k_g W_max term: the prefetched groups are gathered but not yet
computed, so they occupy memory. A recipe that turns off prefetch to save the
working set's bytes exposes the communication; the ledger's terms show the
trade. **The recommendation**: record `topo.txt`, compute the volume and the time,
compare with the measured exposed share, and attribute the throughput claims
to the topology — not to the toolchain.

**The A2 comparison** at the topology level: its all-gather is a third of
A1's, so on a PCIe pair its exposed time is correspondingly smaller; on the
NVSwitch node both are hidden and the dequantization's overhead decides. That
is the section's qualifier's meaning: lower where the step is
communication-bound.

### What the Section Establishes, Continued <a id="fts-closing2" name="fts-closing2"></a>

Two consequences follow from the ledger's shape. The first is the **floor**:
as N grows the sharded terms fall as 1/N and the gathered working set, the
embedding and the boundary activations do not; the per-GPU memory approaches
the floor of the terms that are replicated or gathered. Adding GPUs beyond the
point where the sharded terms are small buys speed, not memory; the ledger's
reading is the inequality's answer, and `d2l.min_gpus` returns the smallest N that fits.

The second is the **method's order**: the ledger prices full fine-tuning (60.7
GB per GPU at N = 8 — does not fit), then the two adapter arms (13.1 and 7.1
GB — fit with room), and the node count follows for each. The section's
practical rule is the ledger's term by term: the weight shard's bytes at the
storage format, the adapter's 16 bytes per parameter, the gathered working
set's prefetch, the embedding's replication, the boundary activations, the
NCCL reserve; then the checks — the parameter counts on the meta device, the
ledger within 15 percent, the shard-safe round trip, the two-rank agreement,
the aligned trace.

The **limits** are the single node's measurements and the header's table: the
T3 run is one node of eight A100 40 GB cards, the T1 reduction is one rank,
and the mixture's ledger is arithmetic. A reader on another node, another
model or another topology should recompute the ledger's terms and re-record
the topology before quoting the claims; the formula and the checks are the
portable part.

The section's numbers to remember: 13.1 and 7.1 GB per GPU for the 27B's bf16
LoRA and QLoRA arms at N = 8, against 60.7 GB for full fine-tuning; 6.72 or
2.21 GB of weights, 0.23 GB of adapters, 4.84 or 3.31 GB of working set and
1.34 GB of boundary activations; 53.8 GB of bf16 weights against 17.7 GB of
NF4 weights (a factor of about three); 18 cards of 40 GB or 7 of 80 GB for
full fine-tuning; 4 and 12 bytes per parameter for the offload (323 GB of
host); the 4:6:6:8 pattern; 122 GPU-hours for 200 million tokens at 30 percent
MFU; and the tolerances 15 percent, $10^{-3}$, $10^{-2}$, 5 percent and `rtol=1e-2`.

A final note on the ledger's use: the formula is the section's answer to the
question "does it fit", and its terms are the levers a reader may turn. The
weight shard's bytes fall with N and with the storage format; the adapter's
share falls with the sharing ranks; the gathered working set falls with the
prefetch decisions and the unit size; the boundary activations fall with the
micro-batch and the sequence length; the embedding's replication is the
vocabulary's; and the NCCL reserve is the topology's. The reader with a 40 GB
card and a 27B model reads the ledger at N = 8 as 13.1 or 7.1 GB against 60.7
GB for the dense case — the formula's answer is the method's choice, and the
checks are the answer's verification.

The section's one-line summary for a reader: every tensor's bytes are either
sharded over a set of ranks or replicated on each, the gathered unit is
everyone's, and the activations are the batch's; write the sum, divide by the
card, solve for the ranks, and check the sum against the allocator's
high-water mark. The formula is the chapter's ledger with two additions — the
gathered working set and the quantized storage — and the checks are the
chapter's discipline applied to the distributed run.

A reader taking the section's protocol into a notebook of their own should
reproduce the three ledger checks first — the parameter counts on the meta
device, the N = 1 ledger against the allocator, and the shard-safe round trip
— because they are cheap and they fail before a node is rented. The node-count
arithmetic and the header ledger come next; the T3 run and the toolchain
bisection are the expensive last steps. The numbers in the tables are the
instance — Qwen3.8-27B, eight 40 GB cards, one NVSwitch node — and the
ledger's formula, the checks' tolerances and the bisection's method are what
transfer to another model, another card and another interconnect, which is the
chapter's pattern: the method is the method, the numbers are the instance, and
the checks are the bridge between them. A reader who reproduces the checks on
their own node has the section's method, whatever the model's size and the
card's, and the ledger's inequality is the only arithmetic that has to be
redone before the first step, and the checks are cheap enough to run on the
laptop before the node is rented.

### The Shard Sizes at N = 1, 2, 4 and 8 <a id="fts-shards" name="fts-shards"></a>

The ledger's first term is the model's weights divided by N, and reading it at
four ranks shows how the shard shrinks where the other terms do not.

**The bf16 shard** of Qwen3.8-27B: 53.8 GB at N = 1, 26.9 GB at N = 2, 13.45
GB at N = 4 and 6.72 GB at N = 8. **The NF4 shard**: 17.7 GB at N = 1, 8.84 GB
at N = 2, 4.42 GB at N = 4 and 2.21 GB at N = 8. **The adapters**: 16 P_a over
N_a ranks; if the adapters are shared over all the ranks (N_a = N) the term is
0.23 GB at N = 8 and 1.84 GB at N = 1 (replicated), or 0.46 GB at N = 4. **The
gathered working set** is 4.84 GB in bf16 and 3.31 GB in NF4 at every N: it is
the unit in flight, not the shard. **The boundary activations** are 1.34 GB at
every N: the micro-batch per rank is the same. **The embedding**: the table
that stays bf16, replicated or sharded as the root's unit decides.

**The reading.** At N = 1 the bf16 arm's weights alone (53.8 GB) exceed a 40
GB card — the single-GPU case the chapter's ledger of [Section 24.1](#sec_lm_full_finetuning) told the same story
about; the NF4 arm's 17.7 GB fit. At N = 2 the bf16 shard is 26.9 GB and the
other terms make the ledger tight on a 40 GB card; the NF4 shard is 8.84 GB
and the ledger fits. At N = 8 the two arms' ledgers are the section's 13.1 and
7.1 GB. The **shrink** is the 1/N of the weights' term; the working set, the
boundary activations and the replicated terms stay, which is the floor of the
previous subsection.

**The checks at the three ranks.** The notebook checks the ledger against `max_memory_allocated`
per component group at N = 1, N = 2 and N = 8 within 15 percent, with the
residual explained — the checks' three points are the shard sizes' table's
verification. The **adapters' replication** is the term that changes with the
sharing decision: a reader who replicates the adapters at N = 1 pays 1.84 GB;
one who shards them pays 0.23 GB at N = 8; the ledger's N_a is the decision's
symbol.

The **table's use** is the planning step: a reader with a card size reads the
shards at the candidate N, adds the constants, and picks the smallest N whose
sum, with the reserve, fits the card — `d2l.min_gpus`'s inequality.

### What the Notebook Measures <a id="ft-scale-notebook" name="ft-scale-notebook"></a>

The notebook asks whether LoRA of Qwen3.8-27B on one node follows the predicted
memory and step time, whether QLoRA cuts the weight traffic as the ledger says,
and whether two toolchains reproduce the from-scratch recipe. The T3 run is on
8x A100 40 GB with FSDP2 wrapping each decoder layer and then the root,
`MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`, fp32 adapters,
meta-device initialization with rank-0 or sharded loading, distributed
checkpoints, `lm-sft-mix-v1`, global batch 16 rows of 1,024 tokens, micro-batch
2 per GPU, activation checkpointing and chunked loss. Its arms are A1, bf16
LoRA rank 16; A2, QLoRA NF4 with double quantization in shard-safe mode; and
A3, Qwen3-8B-Base full fine-tuning with fp32 sharded parameters, 40 steps each
(10 warm-up, 30 timed), with `nvidia-smi topo -m`, the resolved Gated DeltaNet
kernel tier and a rank-0 memory snapshot recorded first. The fallback model is
Qwen3-32B with its own ledger. The T1 reduction runs one-rank FSDP2 on
`Qwen/Qwen3.5-0.8B-Base` with LoRA and QLoRA against the plain loop, plus the
toolchain cells: the [Section 24.4](#sec_lm_lora) recipe in PEFT with TRL (defaults, then aligned) and
in torchtune from its committed log, 20 steps each, and the ablation ladder on
PEFT with TRL (SDPA against flash attention, Liger kernels, packing,
checkpointing, `torch.compile`). The T2 pair checks two-rank correctness and
the measured sharding factor.

The checks are the ledger's equalities and the runs' tolerances. Parameter
counts equal `sum(numel)` on the meta device: 26,895,998,464 text-only for
Qwen3.8-27B, the Qwen3.5-0.8B-Base text count from its header, and
8,190,735,360 for 8B. `train_flops` reproduces the 4:6:6:8 pattern within 5% of
`FlopCounterMode` on one layer. One-rank FSDP2 matches the plain loop within
$10^{-3}$ relative per step and two ranks match one within $10^{-2}$; an
adapter-only checkpoint saved from rank 0 reloads into a single-GPU model with
logits within bf16; the shard-safe view round-trips and gather-then-dequantize
equals the single-device `dequantize`; the Gated DeltaNet kernel matches the
pure-PyTorch reference within bf16 on one layer; `copy_lora_weights` into PEFT
gives step-0 logits within $10^{-3}$ relative; and the aligned TRL run's first
20 losses are within `rtol=1e-2` per step of the oracle, with the defaults run
diverging at the step the bisection names.

The claims that survive the noise are six: per-GPU peak memory is within 15% of
the ledger for A1 and A2; A2's weight shard is about one third of A1's and its
step time stays within the dequantization overhead of A1, lower where the step
is communication-bound; A3's peak is within 15% of its 19.8 GB prediction with
the extra gradient traffic the model predicts; exposed communication is small
on an NVSwitch node and large on PCIe pairs, whichever `topo.txt` shows; at
least two library defaults differ from the recipe, and aligning them reproduces
the oracle's trace; and throughput differences are explained by the named
mechanisms, with medians and interquartile ranges over five repeats and no
ranking where the ranges overlap.

For the hybrid model the kernel tiers are checked in order — Hub kernels, then
`flash-linear-attention`, then the pure-PyTorch chunked delta rule, which is
correct but slow, memory-hungry and rejects packing, and prints a warning when
the fast kernels were not used. Any failure, a NaN in a delta-rule layer, or a
first step far from the ledger triggers the dense fallback, and the
mixed-precision policy must not cast the fp32 `A_log` and gated-norm
parameters. The silent breakages to test are: every rank loading the full
checkpoint (eight times 54 GB); `reshard_after_forward=False` keeping a full
extra copy; the embedding and head at vocabulary 248,320 (2.5 GB each) and the
logits returning if the loss is not chunked; mixed dtypes in one FSDP unit,
which the shard-safe view exists for; comparing arms with different masks or
batches; one `nvidia-smi` reading instead of `max_memory_allocated`, the
snapshot and the topology; and merging a 27B LoRA, which needs about 54 GB of
host RAM out of band. The reused pieces are `d2l.launch` ([Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs)),
`d2l.fsdp_wrap` and `d2l.fsdp_train_step` ([Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp)), `d2l.flops_per_token` and
`d2l.mfu` ([Section 21.2](05_pretraining.md#sec_lm_reference_model), with MFU labelled "matmul-only" because the delta-rule kernels
are invisible to the FLOP counter), `d2l.chip_specs` ([Section 22.1](06_hardware.md#sec_lm_accelerator_design)) and
`d2l.safetensors_header` ([Section 18.1](02_pretrained.md#sec_lm_hf_models)).

<!-- Figure slot: fig_lm_ft_fsdp_memory: predicted against measured peak memory per GPU for the three arms and the fallback model, with the 40 GB line. -->
<!-- Figure slot: fig_lm_ft_fsdp_timeline: one step's compute and NCCL spans for A1 and A2 from the profiler. -->
<!-- Figure slot: fig_lm_toolchain_traces: loss against step for the oracle, the default and the aligned library runs, with a relative-difference inset. -->

### Summary <a id="summary-6" name="summary-6"></a>

- Frozen weights are sharded and all-gathered per layer under FSDP2 just like
  trainable state, so LoRA does not remove the weight traffic; the per-GPU
  ledger is
  $M = (b\_w P\_{\text{lin}} + 2 P\_{\text{rest}})/N + 16 P\_a/N\_a + k\_g W\_{\max} + W\_{\text{emb}} + A + \Lambda$,
  and `d2l.min_gpus` solves it for the card size.
- For Qwen3.8-27B at $N = 8$ the ledger gives 13.1 GB for bf16 LoRA and
  7.1 GB for QLoRA per GPU, against 60.7 GB for full fine-tuning.
- QLoRA's packed codes are viewed as bf16 for the sharder and re-viewed as
  bytes after the gather; weight traffic falls about three times, not four,
  because the embedding and head stay in bf16.
- Full fine-tuning of 27B at 16 bytes per parameter needs 18 cards of 40 GB or
  7 of 80 GB; ZeRO-3 with CPU offload puts 4 bytes per parameter on the GPU and
  12 on the host (323 GB for 27B).
- A toolchain is the recipe in configuration: library defaults that differ
  (clipping, warm-up rounding, loss normalization) are found by bisection
  against the oracle's first 20 losses, and throughput gaps are attributed to
  named mechanisms.
- Past one node, the mixture-of-experts ledger puts adapters on attention and
  shared experts, counts routed-expert adapters by expert count, and places
  frozen experts by expert parallelism; it is arithmetic on a header, not a run.
- The notebook checks memory within 15% of the ledger for A1 and A2, the
  4:6:6:8 FLOP pattern, shard-safe exactness, two-rank agreement and the
  aligned TRL trace.

- FSDP2 wraps each decoder layer and the root under `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`; frozen weights are
  sharded and all-gathered per layer like any state, so LoRA removes the
  gradient and optimizer state but not the weight traffic; adapters are fp32
  and sharded or replicated.
- The per-GPU ledger is $M = (b\_w P\_{\text{lin}} + 2 P\_{\text{rest}})/N + 16 P\_a/N\_a + k\_g W\_{\max} + W\_{\text{emb}} + A + \Lambda$; for Qwen3.8-27B at N = 8 the terms are 6.72 GB
  (bf16) or 2.21 GB (NF4) weights, 0.23 GB adapters, 4.84 GB (bf16) or 3.31 GB
  (NF4) gathered working set and 1.34 GB boundary activations: 13.1 GB for
  LoRA, 7.1 GB for QLoRA, against 60.7 GB for full fine-tuning; `d2l.min_gpus` solves it
  for the card.
- Quantized codes are viewed as bf16 for the sharder and re-viewed as bytes
  after the gather (shard-safe mode); the double-quantization state is
  replicated; weight traffic falls about three times, not four, because the
  embedding and head stay bf16 (53.8 GB bf16 against 17.7 GB NF4 for 27B).
- Full fine-tuning of 27B at 16 bytes per parameter needs 18 cards of 40 GB or
  7 of 80 GB; ZeRO-3 with CPU offload puts 4 bytes per parameter on the GPU
  and 12 on the host (323 GB for 27B); the dense calibration arm (8B full
  fine-tuning, fp32 sharded) predicts 19.8 GB per GPU; the Qwen3-32B fallback
  is 14.3 GB per GPU for bf16 LoRA and 72.3 GB for full fine-tuning.
- A toolchain is the recipe in configuration: LoRA rank 16 all-linear, AdamW,
  linear warm-up and decay, effective batch 8 rows of 1,024, token-mean loss;
  E = b · k · p rows with floor(n/E) steps and a one-step warm-up rounding at
  η/S (5 percent at S = 20); defaults differ (clipping, warm-up rounding, loss
  normalization) and are found by bisecting the library against the oracle's
  first 20 losses within `rtol=1e-2`.
- The 4:6:6:8 pattern is FLOPs per token in units of P: LoRA 4, LoRA with
  checkpointing 6, full fine-tuning 6, full with checkpointing 8; `d2l.train_flops` matches
  `FlopCounterMode` within 5 percent on one layer; MFU is labelled "matmul-only" and 200M
  LoRA tokens at 30 percent MFU are about 122 GPU-hours.
- Past one node the mixture Qwen3.5-397B-A17B (about 403 billion parameters,
  Apache-2.0) has three adapter groups — attention, shared experts, routed
  experts — with routed-expert adapters multiplied by the expert count and
  frozen experts placed by expert parallelism; the T0 ledger reads the
  safetensors header by range request and is a table, not a run.
- The checks are the ledger's equalities and the tolerances (15 percent on
  memory, $10^{-3}$ one-rank FSDP2, $10^{-2}$ two ranks, 5 percent on FLOPs, exact
  shard-safe round trip, kernel reference within bf16, step-0 logits within
  $10^{-3}$); the six claims cover memory, the shard ratio, the dense calibration,
  exposed communication, library defaults and attributed throughput.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(derive) Cards for full fine-tuning.** Derive the node count for full
   fine-tuning of 27B at 16, 10 and 6 bytes per parameter on 40 GB and 80 GB
   cards, and compare with the ZeRO-3 offload numbers.
1. **(derive) GPU-hours of an adapter run.** Derive the GPU-hours of 200M LoRA
   tokens at 30% MFU using $8PD = 4.1 \times 10^{19}$ FLOP, and check the
   quoted figure of about 122 GPU-hours.
1. **(measure) Two toolchains at matched settings.** Measure the throughput gap
   between PEFT with TRL and torchtune at matched settings, and attribute it
   with the ablation ladder.
1. **(measure) A single-GPU 27B QLoRA run.** Run QLoRA of the 27B model on one
   T2 card at the ledger's 24.2 GB prediction, and report the largest sequence
   length that fits with checkpointing.
1. **(check) The ledger's arithmetic.** Check the 13.1 GB, 7.1 GB and 60.7 GB
   figures at $N = 8$ term by term, and the shard-safe round trip bit for bit.
1. **(open) Configuration diffs as ablation records.** Diff the defaults of
   the two toolchains and classify each difference as changing the first 20
   losses or only the speed.
1. **(derive) The ledger's terms.** Compute the per-GPU ledger term by term
   for Qwen3.8-27B at N = 8 (weights 6.72 GB bf16 or 2.21 GB NF4, adapters
   0.23 GB, working set 4.84 or 3.31 GB, boundary activations 1.34 GB; totals
   13.1 and 7.1 GB), and state which terms do not fall as N grows.
1. **(derive) The sharding factor.** From 2P = 53.8 GB at bf16 and 4.127
   P_lin/8 + 2 P_rest = 17.7 GB at NF4 for 27B, derive the factor of about
   three and explain why it is not four; give the embedding and head's share.
1. **(derive) Cards for full fine-tuning.** Derive the node count for full
   fine-tuning of 27B at 16, 10 and 6 bytes per parameter on 40 GB and 80 GB
   cards (18 and 7 cards at 16 bytes), and compare with the ZeRO-3 offload's 4
   GPU + 12 host bytes (323 GB).
1. **(derive) GPU-hours of an adapter run.** Using the LoRA pattern 4P per
   token and the full fine-tuning's 8PD, compute the FLOPs of 200 million
   tokens and, at 30 percent MFU on A100's 312 TFLOPs, the GPU-hours (about
   122).
1. **(derive) Effective batch and warm-up rounding.** For E = b · k · p rows
   and n rows, derive the step count floor(n/E); with the T3 batch of 16 rows
   of 1,024 tokens and 40,000 rows give 2,500 steps, and show that a one-step
   warm-up rounding at S = 20 is η/20 = 5 percent.
1. **(check) The shard-safe view.** Check the round trip bit-exactly and that
   gathering the shards then dequantizing equals the single-device `dequantize`; report
   the codes' dtype before and after the view.
1. **(measure) The ablation ladder.** On PEFT with TRL, measure throughput
   with SDPA against flash attention, Liger kernels, packing, checkpointing
   and `torch.compile`, one at a time; attribute each gap to its mechanism with medians
   and IQRs over five repeats.
1. **(open) Configuration diffs as ablation records.** Diff the defaults of
   the two toolchains and classify each difference as changing the first 20
   losses or only the speed; report which defaults the bisection finds first.

## Merging and Retaining Capabilities <a id="sec_lm_merging" name="sec_lm_merging"></a>

Adding two task adapters' deltas gives a model that does both tasks, sometimes.
The opening cell merges a mathematics adapter and a SQL adapter of
Qwen3-0.6B-Base by plain addition and shows one task kept and the other half
lost, with the sign-disagreement rate of the two deltas printed beside it. The
questions are which merge keeps both tasks and the general suite, and how much
interference between the deltas predicts the answer. The closing question is
whether a new fact belongs in the weights at all or in a retrieved passage.

### Task Vectors and the Linearization Residual <a id="merge-vectors" name="merge-vectors"></a>

A fine-tuned checkpoint differs from its base by a **task vector**

$$\tau = \theta\_{\text{ft}} - \theta\_0,$$

and task arithmetic combines several tasks by adding their vectors to the base:

$$\theta = \theta\_0 + \sum\_t \lambda\_t \tau\_t.$$

At $\lambda\_t = 1$ a single task vector recovers the fine-tuned weights
exactly, and the notebook checks that. For several tasks the sum is an
approximation: the loss of the merged model differs from what a linear sum
would predict, and the difference is measured as a linearization residual. The
residual has a cross-curvature term from the second-order interaction between
the vectors; the notebook reports it and uses the interference between the two
deltas as a predictor of whether a merge will lose a task.

Two things cannot be merged. First, ancestry and tokenizer: a task vector is
defined relative to one base, and adding a delta from a different base or a
different tokenizer is meaningless. `d2l.task_vector` refuses a mismatch and
names it, and the ancestry demonstration trains tiny models from different
initializations and plots the loss along the interpolation between them, where
a loss barrier appears on the path between unrelated models and not between
fine-tunes of one base. Second, the merge must be done in fp32 and cast once:
merging in bf16 loses small deltas below half an ulp of the base weight, as in
[Section 24.1](#sec_lm_full_finetuning). And averaging LoRA factors separately is not a merge of their products:
the exact operations are to merge the products or to concatenate the factors.
Choosing $\lambda = 1/k$ out of habit is also wrong for task arithmetic, since
the vectors add rather than average.

### TIES, DARE and SLERP <a id="merge-methods" name="merge-methods"></a>

Three methods change how the entries of task vectors are combined. **TIES**
trims first: keep only the top fraction of each vector's entries by magnitude
(density 0.2 in the notebook), elect a sign per position by the magnitude mass
on each side, and average only the entries that agree with the elected sign.
The observations behind trimming are that a small fraction of the entries
carries most of the energy — the top 20% of Gaussian entries carry about 65% —
and that entries of opposite sign between two task vectors are where the
interference lives. **DARE** drops entries at random and rescales the rest.
With a Bernoulli mask $m$ whose keep probability is $1 - p$,

$$\tilde{\tau} = \frac{m \tau}{1 - p}$$

is unbiased, $\mathbb{E}\tilde{\tau} = \tau$, with variance
$\mathrm{Var}\\,\tilde{\tau} = \tau^2 p / (1 - p)$. A layer's output therefore
keeps its mean $\sum\_i x\_i \tau\_i$ with variance
$(p / (1 - p)) \sum\_i x\_i^2 \tau\_i^2$; at $p = 0.9$ the surviving entries
are multiplied by 10 and the variance by 9. The notebook checks the mean and
the variance within 2% over $10^4$ masks.

```python
mask = torch.bernoulli(torch.full_like(tau, 1 - p))
tau_dare = mask * tau / (1 - p)          # E[tau_dare] = tau
```

**SLERP** is an interpolation on the sphere: it keeps the norm and rotates
between two vectors by an angle. For two fine-tunes of one base the angle
between them is tiny, so SLERP reduces to plain averaging; it is not a better
averaging for that case, and the notebook confirms that SLERP of the weights
equals averaging in direction and reports the small norm difference. SLERP is
also applied to task vectors, where the two vectors are their own pair. The
mergekit YAML and PEFT's `add_weighted_adapter` implement these combinations as
library oracles — `cat`, `ties`, `dare_ties`, `svd` — and the from-scratch
functions agree with them to the conventions each uses.

### Soups, Composition and Forgetting <a id="merge-soups" name="merge-soups"></a>

Averaging checkpoints of one run is a **soup**: the model soup of several
seeds, or of the reference model's branch checkpoints
(`lm-r2-s{4500,4800,5100}`), averages weights that lie in one basin and usually
costs no accuracy while reducing variance. Interpolating toward the base is a
retention dial — as $\lambda$ falls from 1 toward 0 the task advantage fades
and the general suite recovers — and replay is the other dial: mixing 10 to 30%
of `lm-sft-mix-v0` into a task fine-tune reduces forgetting at a small cost in
task accuracy. Forgetting is measured on the evaluation suite (ARC-Challenge
and MMLU-Pro subsets of 500 items with paired intervals), not only on the
format of the training task; a merge that is worse than both single adapters
on its own task is reported plainly.

Composing two LoRA adapters has one exact operation: concatenating their
factors raises the rank to the sum $\sum\_i r\_i$ and represents the exact sum
of the deltas. Averaging $A$ and $B$ separately is not exact, and
`d2l.compose_lora` implements the exact concatenation; PEFT's
`add_weighted_adapter` with `combination_type='cat'` agrees to $10^{-5}$ in
fp32, while averaging factors does not represent the sum of the products.
Merging into a quantized base is lossy, as
[Section 24.5](#sec_lm_qlora) showed: merge in bf16 first.

### Task Vectors and Task Arithmetic in Detail <a id="merge-task-vectors-detail" name="merge-task-vectors-detail"></a>

A fine-tuned checkpoint differs from its base by a **task vector** $\tau = \theta\_{\text{ft}} - \theta\_0$, and
task arithmetic combines several tasks by adding their vectors to the base:
$\theta = \theta\_0 + \sum\_t \lambda\_t \tau\_t$. The definition is elementwise over the parameters, and the weight λ_t
scales the vector: λ = 0 is the base, λ = 1 the fine-tuned checkpoint, and λ
between 0 and 1 an interpolation toward the base. At λ = 1 a single task
vector recovers the fine-tuned weights exactly, and the notebook checks it;
for several tasks the sum is an approximation whose deviation is the
linearization residual.

**Why addition is the natural combination.** The fine-tuned weight is the base
plus a displacement. If two displacements act on nearly disjoint directions —
the hypothesis the sign-conflict diagnostic tests — the sum moves the weights
in both directions and the model does both tasks. If the displacements
conflict — opposite signs on the same coordinates — the sum cancels and one of
the tasks is lost. The sum is the first-order guess; the nonlinearity of the
loss makes the merged model's loss differ from the guess, which is the
residual. **The task arithmetic's inputs** are a set of task vectors with one
shared base; a vector from a different base, a different architecture or a
different tokenizer is not a displacement in the same space, and `d2l.task_vector` refuses a
mismatch and names it.

**The λ's meaning.** At λ = 1 for one task the check is exact; for two tasks
the section's sweep is λ ∈ {0.3, 0.5, 0.7, 1.0}, and the reading is that λ
between 0.5 and 1 keeps most of each gain. **λ = 1/k is not the default**: the
task arithmetic's vectors add — the sum of the two deltas — not average, so
choosing λ = 1/k "to be safe" scales each task's displacement down by k and
loses part of each gain; the section's sentence is that λ = 1/k chosen out of
habit is wrong for task arithmetic. The scaling's role is an interpolation
toward the base, a retention dial, not a normalization.

**The storage.** A task vector has the model's size: for Qwen3-0.6B that is
596 million parameters, 2.4 GB at fp32; a merge of two adapters' deltas is two
vectors and one addition. The **LoRA adapters' vectors** are not stored as
dense vectors but through the factors: the exact merge is to merge the
products γBA into the dense weights, or to concatenate the factors (the rank
sums) — averaging the A factors and the B factors separately is not the merge
of the products. The section's opening cell shows the plain addition's failure
on two adapters of Qwen3-0.6B-Base — a mathematics adapter and a SQL adapter —
with the sign-disagreement rate of the two deltas printed beside it.

**The tied tensors** are part of the vector's definition: the base and the
fine-tuned model share the architecture, and a tied embedding/head counts once
in both, so the vector's tied entry is one number.

**The comparison's reading**: task arithmetic is the baseline merge; TIES,
DARE and SLERP are the refinements that change how the entries are combined;
the soup and the interpolation are the checkpoints' and the retention's
combination; and the exact composition for LoRA is the concatenation. Each
method is a rule on the same vectors.

### The Linearization Residual and Cross-Curvature in Detail <a id="merge-residual-detail" name="merge-residual-detail"></a>

For several tasks the sum of the task vectors is an approximation, and the
section measures the deviation as a **linearization residual**. The Taylor
reading makes the residual's source explicit: for two vectors a and b about
the base θ₀, the loss of the sum is

$$L(\theta\_0 + a + b) = L(\theta\_0) + g^{\top}(a + b) + \tfrac{1}{2}(a + b)^{\top} H (a + b) + \cdots,$$

while the linear prediction from the two single-task losses would add $g^{\top} a + \tfrac{1}{2} a^{\top} H a$ and
$g^{\top} b + \tfrac{1}{2} b^{\top} H b$: the sum's prediction misses the **cross-curvature term** $a^{\top} H b$, the
second-order interaction of the two displacements through the loss's Hessian.
The notebook reports the residual — the measured loss of the merged model
minus the linear prediction — and it uses the interaction between the two
deltas as a predictor of whether a merge will lose a task. The exercise asks
for the expansion and the term's identification.

**The residual's sign** is the cross term's sign: $a^{\top} H b$ positive makes the
merged loss higher than the linear prediction (the two displacements'
interaction hurts), negative makes it lower (an interaction that helps). The
Hessian is not diagonal, and at a local minimum it is positive semidefinite
for the training loss, so the cross term aᵀHb is not sign-constrained by
definiteness alone; the empirical residual is the notebook's measurement.
**The predictor**: the section uses the interaction between the two deltas —
the sign-disagreement rate, the cosine similarity and the elementwise products
— as the predictor of whether a merge loses a task; the diagnostics are the
opening cell's printed numbers and the figure's sparse bars.

**Why the first-order guess fails more with conflict**: if a and b agree in
sign on most coordinates, a + b is nearly a scaled version of each and the
cross term is small relative; if they disagree, the sum cancels the shared
coordinates and the cross term is large. The sign-disagreement rate is the
diagnostic's simplest form: the fraction of coordinates where the two task
vectors' signs differ; the opening cell's rate measures it between the
mathematics and the SQL deltas.

**The linearization residual's use** is the section's claim: the residual and
the interference predict whether a merge keeps both tasks; the figure's
additivity plot is the sparse bars of the two vectors with the sign conflicts
and the trimmed, elected result beside them. **The residual's limit**: the
Taylor expansion is local; the two vectors' size λτ is not infinitesimal, and
the second-order term is an approximation of the interaction, not its exact
value; the notebook reports the measured residual as the check on the
expansion.

### Ancestry, Tokenizers and the Loss Barrier in Detail <a id="merge-ancestry-detail" name="merge-ancestry-detail"></a>

Two things cannot be merged: **ancestry** and the **tokenizer**. A task vector
is defined relative to one base — its displacement is meaningful only in that
base's parameter space — and adding a delta from a different base or a
different tokenizer is meaningless. `d2l.task_vector` refuses a mismatch and names it, and
the ancestry demonstration makes the reason visible.

**The ancestry demonstration**: the notebook trains tiny models from different
initializations and plots the loss along the linear interpolation between
them. Between two fine-tunes of one base — same initialization, same
architecture — the loss stays low across the path: the two points are
connected in one basin, and the merging's premise (that the segment between
them is not high-loss) holds. Between unrelated models — different
initializations — a **loss barrier** appears on the path: the interpolation
passes through a region of high loss, and the two points are not in one basin.
The figure's ancestry panel plots the two curves; the barrier's height is the
ancestry's evidence. The concept is the **linear mode connectivity**: the
fine-tunes of one pretrained model are linearly connected (with the loss's
minimum along the path not far above the endpoints), while independently
initialized models are not; the section's task arithmetic presumes the
connectivity.

**The permutation symmetry**: networks have exact permutation symmetries —
permuting hidden units with the matching permutations of the following layer's
weights gives the same function. Two models from different initializations
could in principle be permutations of one another and still be "unrelated" in
the parameter space's coordinates; the ancestry check is the empirical
interpolation, not a claim that no relation exists. The section's
**tokenizer** case is the practical one: two models with different tokenizers
have different vocabularies and different embedding shapes or rows; even when
the shapes coincide by construction, the token-to-row alignment differs and a
delta from one is not a delta in the other's space. The check raises on keys
or shape mismatches — the exercise's example is the reference model against
Qwen3 — and names the mismatch.

**The merge's precision rule** is ancestry's other side: a task vector is
subtracted and added in fp32 and cast once; merging in bf16 loses small deltas
below half an ulp of the base weight, as [Section 24.1](#sec_lm_full_finetuning) derived. A reader merging a
fine-tune of a quantized base should merge in bf16 first (the quantized base's
merge is lossy, [Section 24.5](#sec_lm_qlora)). **The check for a single task**: the task vector plus
task arithmetic at λ = 1 recovers the fine-tuned weights exactly — the
definition's test, before any multi-task claim.

**The ancestry's use in the notebook**: the merged-arm comparisons are all
between fine-tunes of the same base and tokenizer; a reader bringing a task
vector from another model should expect the check to raise and the merge to be
meaningless, and should use the base the vector was derived from. The **loss
barrier's reading** is the section's: the linear interpolation's low loss
between same-ancestry fine-tunes is the structure the additions exploit; where
the barrier exists, the addition's premise fails, and no λ or trim density
rescues the merge.

### TIES: Trimming, Election and Agreement in Detail <a id="merge-ties-detail" name="merge-ties-detail"></a>

**TIES** changes how the entries of task vectors are combined in three steps:
trim, elect a sign, then merge the agreeing entries. Its observations are two:
a small fraction of the entries carries most of the energy — the top 20
percent of Gaussian entries carry about 65 percent, the section quotes — and
the entries of opposite sign between two task vectors are where the
interference lives.

**Trim** keeps only the top fraction of each vector's entries by magnitude:
the density (0.2 in the notebook) sets how many entries survive, and the rest
are set to zero. The trim's rationale is the energy observation: if the top 20
percent of the entries carries most of the energy, zeroing the rest loses
little of the vector while removing most of the noise and most of the
disagreement. The **trim's threshold** is per vector: the entries above the
vector's (1 − density) quantile of magnitude survive.

**Elect a sign** is per coordinate: at each parameter position, the two (or
more) task vectors' trimmed entries have signs; the elected sign is the one
whose side carries more magnitude mass — the sum of |entries| with positive
sign against the sum with negative sign. The rule deals with the conflict:
when the vectors disagree at a coordinate, the larger-magnitude side wins and
the other side's entry is discarded. The **disagreeing entries** are the ones
the election removes; the section's figure shows the two vectors as sparse
bars with their sign conflicts and the trimmed, elected result.

**Merge the agreeing entries** averages the entries that agree with the
elected sign: the merged vector's coordinate is the average of the surviving
agreeing entries (with the elected sign); the non-agreeing entries are zero.
The result is a sparse task vector that can be added to the base at λ = 1 or
scaled. The **hand check**: TIES on two hand-built vectors reproduces a
six-entry hand-computed table — six coordinates with the two vectors' entries,
the trims, the election and the averaged result — and the notebook's check is
the table's reproduction.

**The interference's diagnostic**: the sign-disagreement rate — the fraction
of coordinates whose task-vector signs differ — is the quantity the opening
cell prints. Where the rate is high the election discards many entries and
TIES's result differs from plain addition; where the rate is low the trim and
the election change little and plain addition is the near-equivalent. The
section's claim is that TIES and DARE with TIES keep both tasks where plain
addition loses one, stated only if the paired interval over 200 items excludes
zero and exceeds the seed spread.

**TIES's place**: it is a combination rule on the task vectors — the trimmed
and elected vectors are the ones added — and it composes with DARE's mask (the
DARE-with-TIES arm), with the task arithmetic's λ, and with the exact
concatenation for LoRA factors (the adapters' factors are the vectors'). The
library oracles are mergekit's YAML and PEFT's `add_weighted_adapter` with `ties`; the from-scratch
function agrees with them to the conventions each uses, and the notebook's
check is `add_weighted_adapter` with `ties` to $10^{-5}$ in fp32.

### DARE: Drop, Rescale and the Variance in Detail <a id="merge-dare-detail" name="merge-dare-detail"></a>

**DARE** drops entries at random and rescales the rest. With a Bernoulli mask
m whose keep probability is 1 − p,

$$\tilde{\tau} = \frac{m \tau}{1 - p}$$

is **unbiased**: $\mathbb{E}[\tilde{\tau}] = \tau$, because each entry survives with probability 1 − p and
is scaled by $1/(1-p)$. Its **variance** is $\mathrm{Var}(\tilde{\tau}) = \tau^2 p/(1-p)$: the entry's second moment is $\tau^2 p/(1-p)$
against the mean's square $\tau^2$. A **layer's output** — the weighted sum $\sum\_i x\_i \tau\_i$ —
therefore keeps its mean $\sum\_i x\_i \tau\_i$ with variance $(p/(1-p)) \sum\_i x\_i^2 \tau\_i^2$: the unbiasedness is per entry
and the variance accumulates over the sum's terms. At p = 0.9 the surviving
entries are multiplied by 10 and the variance is 9 times the no-drop variance:
the mask's price is noise, the rescale's role is the mean's preservation.

**The derivation**, step by step: the mask's entry is Bernoulli(1 − p), so
$\mathbb{E}[m^2] = \mathbb{E}[m] = 1 - p$; then $\mathbb{E}[\tilde\tau^2] = \mathbb{E}[m^2]\tau^2/(1-p)^2 = \tau^2/(1-p)$, and $\mathrm{Var} = \tau^2/(1-p) - \tau^2 = \tau^2 p/(1-p)$. The **notebook's check**: the mean and the variance
agree within 2 percent over $10^4$ masks, at the stated p's. The **layer-output
variance**: with x the layer's input, the output's variance is the sum of the
per-entry variances weighted by x², $(p/(1-p)) \sum\_i x\_i^2 \tau\_i^2$ — the section's formula.

**Why drop and rescale**: the vector is sparsified by the mask, so combining
two masked vectors has fewer conflicts; the rescale keeps the expected delta
the same as the unmasked vector's. DARE is run with task arithmetic (drop,
rescale, add) and with TIES (drop, rescale, then TIES's election) over three
mask seeds; the mask seeds are the variance's sampling. **The seed spread** is
the check's yardstick: the DARE arms' differences must exceed the seed spread
and the paired interval's zero.

**DARE's mask** is shared across the task vectors in the arm (the same mask's
coordinate structure?) — the section's arm is DARE with task arithmetic and
DARE with TIES, and the mask's seeds are the three; the unbiasedness is per
vector either way. **The code**: the mask is `torch.bernoulli(torch.full_like( tau, 1 - p))`, the rescaled vector `mask * tau / (1 - p)`, the
check the mean and variance.

**The reading**: DARE's value is in combining: a masked-and-rescaled vector
interferes less, and the trailing variance is the price. The section's claim
joins TIES's: DARE with TIES keeps both tasks where plain addition loses one.

### SLERP and the Geometry of Averaging in Detail <a id="merge-slerp-detail" name="merge-slerp-detail"></a>

**SLERP** — spherical linear interpolation — interpolates on the sphere: it
keeps the norm and rotates between two vectors by an angle. For two vectors p
and q with angle Ω between them, with cos Ω = ⟨p, q⟩ / (‖p‖ ‖q‖),

$$\mathrm{slerp}(p, q; t) = \frac{\sin((1-t)\Omega)}{\sin\Omega} p + \frac{\sin(t\Omega)}{\sin\Omega} q,$$

which at t = 0 is p and at t = 1 is q, stays on the sphere of the radius if p
and q have equal norms, and rotates the direction linearly in the angle. **For
two fine-tunes of one base the angle between them is tiny**: both sit near the
base, their directions differ by a small angle, and the slerp's formula
reduces to plain averaging to first order in the angle. SLERP is therefore not
a better averaging for that case; the notebook confirms that SLERP of the
weights equals averaging in direction and reports the small norm difference.
**SLERP of task vectors** applies the same formula to the two vectors
themselves: the vectors are their own pair, and the rotation is in the task
space.

**The checks**: `slerp` is checked at t ∈ {0, 1} (endpoints), on antipodal vectors
(Ω = π: the formula's sin Ω is zero and the direction is undefined — the
function's degenerate case) and on colinear vectors (Ω = 0: the limit is the
linear interpolation). The **angle's smallness** is the section's
qualification: for same-base fine-tunes, the interpolation's difference from
averaging is second order in the angle. The exercise expands slerp for a small
angle.

**The geometry's reading**: averaging on the sphere differs from linear
averaging at second order in the angle; for model weights the angle is small
because both fine-tunes are close to the base; for unrelated models the angle
is large and the ancestry barrier is the other reason the interpolation is not
a merge. **SLERP's place**: it is the library's `slerp` option and one of
mergekit's YAML methods, and the section's table lists it among the passes;
the notebook's claim is the equality with averaging for weights, and the SLERP
of the task vectors as an arm of its own.

### Soups, Interpolation and Replay in Detail <a id="merge-soups-detail" name="merge-soups-detail"></a>

Averaging checkpoints of one run is a **soup**, and the section's soup is the
third combination rule beside the task-aware ones. **The observation**: the
checkpoints of one run — the seeds, or the reference model's branch
checkpoints `lm-r2-s{4500,4800,5100}` — lie in one basin, and averaging their weights usually costs
no accuracy while reducing variance: the averaged predictor is the ensemble's
first-order approximation, and in a flat region the average is as good as its
members.

**Why the soup works** is the linear connectivity that the ancestry
demonstration measured: the same-basin checkpoints are connected by low-loss
interpolations, and the average of several of them lies in the basin too. The
soup's **variants**: uniform averaging of the seeds' weights; a weighted soup;
a greedy soup that adds checkpoints one at a time and keeps the addition if
the suite score does not fall. The notebook's soup arm is the uniform average;
the figure's pareto plot shows the soup's marker beside the singles.

**The interpolation toward the base** is the retention dial: as λ falls from 1
toward 0 the task advantage fades and the general suite recovers. The notebook
evaluates the interpolation at five points; the curve is the section's
retention statement: the trade is smooth and the point where the suite
recovers is the deployment's choice. **Replay** is the other dial: mixing 10
to 30 percent of `lm-sft-mix-v0` into a task fine-tune reduces forgetting at a small cost
in task accuracy; the arms mix 0, 10 and 30 percent, and the claim is replay
at 10 to 30 percent reduces forgetting at a small task cost. **The suite** is
the forgetting's metric: ARC-Challenge and MMLU-Pro subsets of 500 items with
paired intervals — the evaluation suite of [Section 24.1](#sec_lm_full_finetuning)'s retention delta, not only the
format of the training task scattered across a few held-out prompts.

**The rule of plain reporting**: a merge that is worse than both single
adapters on its own task is reported plainly. The section's claim's direction
is "which merge keeps both tasks and the general suite", and a variant that
loses a task is a result, not an embarrassment to smooth over. **The
cross-task evaluation**: the two-task matrix — task A's accuracy against task
B's — is the figure's pareto plot: each variant a point, the marker size the
suite score, the interpolation curves drawn; the frontier of the plot is the
merge that keeps both tasks best.

**The soup's relation to the merges**: the soup averages the checkpoints of
one task's run; the task arithmetic and its refinements combine the task
vectors of several tasks; the interpolation and replay are the retention's
dials. The notebook's arm list includes all three kinds and compares them on
the same evaluation — the compare includes the joint-training arm, the
weight-average soup, the task arithmetic at four λ's, TIES, DARE with task
arithmetic and with TIES, SLERP of the weights and of the task vectors, and
the concatenated and factor-averaged adapters.

### Composing LoRA Adapters and Exact Concatenation <a id="merge-lora-compose" name="merge-lora-compose"></a>

Composing two LoRA adapters has one exact operation: **concatenating their
factors** raises the rank to the sum Σᵢ rᵢ and represents the exact sum of the
deltas. The identity is the block form: with two adapters' updates γ₁B₁A₁ and
γ₂B₂A₂, their sum is [γ₁B₁, γ₂B₂] [A₁; A₂] — the factors concatenated along
the rank axis with the scalings folded in — a rank-(r₁ + r₂) update whose
product is the exact sum. **Averaging A and B separately is not exact**: the
product of averages (B₁ + B₂)(A₁ + A₂)/4 contains the cross terms B₁A₂ and
B₂A₁ that the sum of products does not, and misses the scaling; the notebook's
sentence is that averaging the factors does not represent the sum of the
products.

**The functions**: `d2l.compose_lora` implements the exact concatenation; the notebook's
check is its exactness to $10^{-6}$ and PEFT's `add_weighted_adapter` with `combination_type='cat'` agreeing to $10^{-5}$ in fp32.
**The cost**: the concatenated rank is r₁ + r₂, so the composed adapter's
compute and memory grow with the number of composed adapters — the price of
the exactness. The **alternatives**: merge the products into the dense weights
(`d2l.merge_lora`, the dense merge of [Section 24.4](#sec_lm_lora)), which is exact if in fp32 and the weights are
kept; the factor-averaged adapter, which is cheap and lossy; and the weighted
combination with a per-adapter λ. **The merge into a quantized base** is lossy
as [Section 24.5](#sec_lm_qlora) showed: the quantized codes cannot hold the summed delta exactly, so
merge in bf16 first — a merged bf16 weight is a dense model; a
merged-and-requantized weight is a new quantization.

**The relation to task arithmetic**: the task vectors of two LoRA adapters are
their dense updates γ₁B₁A₁ and γ₂B₂A₂; the exact concatenation is the sum of
those vectors, with no approximation; TIES or DARE applied to them are the
combination rules with their trims and masks; the factor-averaged adapter is
an approximation that the notebook compares against. **The reuse**: `d2l.lora_state_dict` and
`d2l.merge_lora` from [Section 24.4](#sec_lm_lora); the checks' tolerances are the section's.

### Worked Cases: Vectors, Variance and Conflicts by Numbers <a id="merge-worked" name="merge-worked"></a>

**TIES on six entries.** Take two trimmed task vectors at density 0.5 (top 3
entries each) on six coordinates: v₁ = [0.5, −0.3, 0.2, 0.8, −0.4, 0.4] and v₂
= [−0.6, 0.2, −0.7, −0.5, 0.3, 0.6]. The trims keep v₁'s top three by
magnitude — 0.8 (position 4), 0.5 (position 1), −0.4 (position 5) — and v₂'s —
−0.7 (position 3), −0.6 (position 1), 0.6 (position 6). The election at each
position: position 1 has +0.5 against −0.6, the negative side's mass larger,
so −0.6 wins and 0.5 is discarded; position 3 has −0.7 alone; position 4 +0.8
alone; position 5 −0.4 alone; position 6 has +0.4 and +0.6 agreeing, their
average 0.5; position 2 has nothing. The merged vector is [−0.6, 0, −0.7, 0.8,
−0.4, 0.5]: one conflict resolved, one agreement averaged, two entries kept
singly. The hand-computed table the notebook reproduces is this arithmetic on
its own six-entry pair.

**DARE's numbers.** At p = 0.9 the surviving entries are multiplied by 1/(1 −
p) = 10 and the variance factor p/(1 − p) = 9. For a layer with inputs x = 1
and deltas τ = 1 over 100 coordinates, the output's mean is 100 and its
variance is 9 × 100 = 900, a standard deviation of 30: the mask's noise is 30
percent of the mean here. At p = 0.5 the factor is 1 and the variance factor
1; at p = 0.1 the factors are 1.11 and 0.11. The check: the mean and the
variance within 2 percent over $10^4$ masks.

**The residual and the cross term.** For two vectors a and b, the linear
prediction of the sum's loss misses $a^{\top} H b$; if a and b are nearly orthogonal in
the Hessian's metric the cross term is small, and the merge behaves
additively. The sign-disagreement rate is the cheap surrogate: the fraction of
coordinates with different signs; the opening cell prints it.

**SLERP's small angle.** For two weights p and q with cos Ω = 0.9999 (Ω ≈
0.014 rad), the slerp's difference from the linear average is of order Ω² ≈ 2
× 10⁻⁴ — the second-order statement the exercise expands.

**The λ and replay arms.** Task arithmetic at λ ∈ {0.3, 0.5, 0.7, 1.0}; the
interpolation toward the base evaluated at five points; replay at 0, 10 and 30
percent of `lm-sft-mix-v0`; DARE over three mask seeds; the three GSM8K seeds of the
cached adapters in `lm-ch07-merge-adapters`.

**The suite's numbers.** ARC-Challenge and MMLU-Pro subsets of 500 items with
paired intervals; the claims' paired interval over 200 items; the half-width
printed; a 200-item evaluation resolves only differences of several points, so
the committed T2 evaluation cache is the fallback for finer claims.

### Evaluation Protocol and Statistics for Merging <a id="merge-eval-protocol" name="merge-eval-protocol"></a>

The notebook's protocol is the chapter's four-field discipline at the merge
question, with the two adapters and the arm list named.

**The adapters**: LoRA rank 16 on all linear layers with α = 32 on
Qwen3-0.6B-Base — one trained on GSM8K training problems for two epochs and
one on a text-to-SQL set with schemas for one epoch, trained offline and
cached in `lm-ch07-merge-adapters` with three GSM8K seeds. **The variants**: the base, each adapter
alone, joint training on both sets, a weight-average soup, task arithmetic at
λ ∈ {0.3, 0.5, 0.7, 1.0}, TIES at density 0.2, DARE with task arithmetic and
with TIES at p = 0.9 over three mask seeds, SLERP of the weights and of the
task vectors, and concatenated and factor-averaged adapters; the replay arms
mix 0, 10 and 30 percent of `lm-sft-mix-v0`, and the interpolation toward the base is
evaluated at five points.

**The checks** are exact where they can be: a task vector plus task arithmetic
at λ = 1 recovers the fine-tuned weights exactly; TIES on two hand-built
vectors reproduces a six-entry hand-computed table; `slerp` is checked at t ∈ {0,
1}, on antipodal and on colinear vectors; concatenation is exact to $10^{-6}$;
PEFT's `add_weighted_adapter` with `cat` and `ties` agrees to $10^{-5}$ in fp32; and key or shape
mismatches, such as the reference model against Qwen3, raise. A reader
reproducing the section runs the checks first — they are pure functions and
fail fast — then the merge arms on the cached adapters.

**The claims** that survive the noise are: task arithmetic with λ between 0.5
and 1 keeps most of each gain with less suite loss than either adapter alone;
TIES and DARE with TIES keep both tasks where plain addition loses one, stated
only if the paired interval over 200 items excludes zero and exceeds the seed
spread, with the interval half-width printed; SLERP of the weights equals
averaging; and replay at 10 to 30 percent reduces forgetting at a small task
cost.

**The resolution.** A 200-item evaluation resolves only differences of several
points, so the committed T2 evaluation cache is the fallback for finer claims;
the notebook prints the half-width beside the claim. **The SQL caveat**: the
SQL split shares schemas across training and test, and that caveat is printed;
a reader should read the SQL arm's accuracy as a within-schema result, not a
generalization's. **The interference caveat**: if the mathematics and SQL
adapters interfere too little for TIES and DARE to show a gain, the notebook
says so and keeps the interference diagnostics. The **reused pieces** are `d2l.lora_state_dict`
and `d2l.merge_lora` ([Section 24.4](#sec_lm_lora)), `d2l.score_choices`, `d2l.EvalSuite`, `d2l.paired_bootstrap` and `d2l.load_reference_model` for the ancestry demo; the exercise uses
`d2l.book_corpus`, `d2l.book_qa`, `d2l.BookRetriever` and `d2l.rag_judge`.

**The reporting fields** are the variant, its λ or density or p or mask seed,
the task-A and task-B accuracies, the suite score, the paired interval and the
half-width. A table that reports a merged accuracy without its λ or its
density is ambiguous; the committed tables name the parameter in the column
header.

### Related Methods and Contrasts <a id="merge-relations" name="merge-relations"></a>

Merging is the chapter's last combination rule, and its neighbours are the
chapter's fine-tuning methods and the inference chapters' serving.

**Against LoRA ([Section 24.4](#sec_lm_lora), [Section 24.5](#sec_lm_qlora)).** `d2l.merge_lora` folds an adapter into the dense weight; the
section composes adapters by concatenation or by averaging; the merge into a
quantized base is lossy. The exact concatenation is the composition rule the
adapters' algebra gives.

**Against full fine-tuning ([Section 24.1](#sec_lm_full_finetuning)).** The retention delta is the suite's
forgetting metric; the interpolation toward the base and replay are the
retention dials; the task arithmetic's λ is the same interpolation applied to
the task vector. The ledger of the dense model is where the task vector's size
comes from.

**Against the model-soup literature.** The soup averages checkpoints in one
basin; the section's soup arm and the branch-checkpoint soup exercise are the
instance. The premise — linear connectivity — is the ancestry demonstration's
measurement.

**Against the task-arithmetic, TIES and DARE literature.** The task vector,
the trims and the election, the mask and the rescale are the literature's
methods, restated here with the checks and the interference diagnostics; the
library oracles are mergekit's YAML and PEFT's `add_weighted_adapter`.

**Against the serving chapters ([Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving)).** Many adapters on one base can be
served unmerged; composing them into one adapter is the merge's alternative
for a single served model. The two approaches trade the adapter-shape memory
for the merge's approximation.

**Against retrieval.** The closing question — a new fact in the weights or in
a passage — is the exercise's four conditions (base, retrieval, a LoRA on the
book's chunks, both) judged by `d2l.rag_judge`; the section's weights-or-passages question
is the same trade as the fine-tune-or-prompt question of the chapter's
opening.

### Limits of the Evidence <a id="merge-limits" name="merge-limits"></a>

The section's evidence is two adapters, one model and a 200-item evaluation.

**The two adapters** are a mathematics adapter and a SQL adapter of
Qwen3-0.6B-Base; the interference between two other tasks could be larger or
smaller, and the section's caveat says so: if the interference is too little
for TIES and DARE to show a gain, the notebook says so and keeps the
diagnostics. **The model** is Qwen3-0.6B-Base; the task vectors' geometry is
this model's.

**The SQL split** shares schemas across training and test: the SQL arm's
accuracy is a within-schema result. **The 200-item evaluation** resolves only
differences of several points; the half-width is printed, and the committed T2
evaluation cache is the fallback for finer claims. **The suite** is the
ARC-Challenge and MMLU-Pro subsets of 500 items with paired intervals.

**The λ, density and p values** are the notebook's: λ ∈ {0.3, 0.5, 0.7, 1.0},
TIES density 0.2, DARE p = 0.9 over three mask seeds; a different grid could
shift the frontier points. **The ancestry demonstration** is on tiny models,
not on the 0.6B model — its role is the barrier's existence, not the 0.6B's
connectivity. **The merged and quantized** case is lossy and reported
separately.

**The merge worse than both singles** is reported plainly; a reader should not
read the claims as "every merge keeps both tasks". The section's claim is the
direction across the arms, with the intervals' discipline.

### Open Questions: Merging and Retaining Capabilities <a id="merge-open" name="merge-open"></a>

The section's evidence leaves the questions the merging literature is working
on.

The first is the **interference's prediction**. The section uses the sign
disagreement and the linearization residual as predictors of whether a merge
loses a task; whether a cheap diagnostic computed before the merge — the
cross-curvature estimate, a few evaluation items — can pick the merge method
per pair of tasks is open. The current practice is to try the variants.

The second is **the merge's scaling**. Two adapters of one model are the
section's setting; whether the combination rules scale to dozens of tasks —
the task-vector sum with the vector norms growing, the trim's threshold moving
— and whether a merged model of many tasks is better than a multi-task
fine-tune, is the literature's open comparison.

The third is **the base's role**. The ancestry demonstration says same-basin
fine-tunes are connected; whether the connectivity holds across model sizes
and across the pretraining's checkpoints, and whether the barrier's height
predicts the merge's failure on a different base, is not tested here.

The fourth is **composition versus routing**. Concatenating adapters is exact
and the rank grows with the task count; serving many adapters unmerged is the
routing alternative ([Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving)); whether a composed adapter beats an unmerged router
at the same compute, and whether the rank's growth is the composition's price,
is the deployment question.

The fifth is **the retention dial's optimum**. The interpolation toward the
base and replay are two retention dials; their joint schedule — how much
replay for which λ, and whether a replay curriculum beats a fixed fraction —
is the retention question the section's arms only sketch (0, 10, 30 percent).

The sixth is **weights or passages**. The closing exercise's four conditions —
base, retrieval, a LoRA on the book's chunks, both — ask whether a new fact
belongs in the weights or in a retrieved passage; the answer depends on the
fact's stability, the query distribution and the retrieval's quality, and it
is the chapter's bridge to retrieval-augmented systems.

### A Checklist for a Merge Experiment <a id="merge-checklist" name="merge-checklist"></a>

A reader planning a merge experiment can use the section's protocol as a
checklist.

1. **Check the ancestry and the tokenizer.** The task vectors share one base
   and one tokenizer; `d2l.task_vector` refuses a mismatch and names it; the merge is in
   fp32 and cast once; the task vector at λ = 1 recovers the fine-tuned
   weights exactly.
2. **Diagnose the interference first.** The sign-disagreement rate, the cosine
   similarity and the elementwise products; the linearization residual; the
   opening cell's printed numbers.
3. **Name the arms.** Task arithmetic at the λ grid; TIES at the density; DARE
   with task arithmetic and with TIES at the p over the mask seeds; SLERP of
   the weights and of the task vectors; the soup; the joint-training arm; the
   replay arms; the interpolation toward the base.
4. **Use the exact composition for LoRA.** Concatenate the factors (rank Σ
   rᵢ), exact to $10^{-6}$; compare with PEFT's `add_weighted_adapter` with `cat` to $10^{-5}$; never average A
   and B separately as "the sum".
5. **Merge into quantized bases only after bf16.** The quantized merge is
   lossy; merge in bf16 first.
6. **Check the combination functions.** TIES on the six-entry hand table; `slerp`
   at t ∈ {0, 1}, antipodal and colinear; DARE's mean and variance within 2
   percent over $10^4$ masks.
7. **Measure on both tasks and the suite.** The two-task matrix and the
   suite's 500-item subsets with paired intervals; the half-width printed; the
   200-item resolution's caveat; the committed T2 evaluation cache fallback.
8. **Report the misses.** A merge worse than both single adapters on its own
   task is reported plainly; the interference caveat is printed when it
   applies; the SQL split's shared-schema caveat is printed.
9. **State the seed and mask rules.** The three GSM8K seeds of the cached
   adapters; the three DARE mask seeds; the seed spread against the claimed
   difference.
10. **Close with the retention question.** The interpolation's five points,
    the replay fractions, the suite; and the weights-or-passages comparison of
    the exercise when the goal is a new fact.

The checklist's order is the order of failure: the ancestry check and the
diagnostics come before the arms, the combination functions' checks before the
merge, and the intervals and caveats before the claims. A reader who keeps the
four fields of the claims beside the checks has the section's protocol in a
page.

### What the Section Establishes <a id="merge-closing" name="merge-closing"></a>

The section's exact content is a vector and three combination rules. A task
vector is τ = θ_ft − θ₀; task arithmetic is θ₀ + Σ λ_t τ_t, exact for one task
at λ = 1 and approximate for several, with the deviation measured as a
linearization residual. Different ancestry or tokenizer cannot be merged, and
a loss barrier appears along the interpolation between unrelated models;
merging is done in fp32 and the factors of two LoRA adapters are never
averaged separately. TIES trims to a density, elects a sign by magnitude mass
and averages the agreeing entries; DARE drops entries with probability p and
rescales by 1/(1 − p), unbiased with variance τ²p/(1 − p) and layer-output
variance (p/(1 − p)) Σ xᵢ²τᵢ²: at p = 0.9 entries scale by 10 and variance by
9. SLERP interpolates on the sphere but reduces to averaging for fine-tunes of
   one base, where the angle is tiny. Soups average checkpoints of one basin;
   interpolation toward the base is a retention dial; replay mixes 10 to 30
   percent general data and reduces forgetting on the suite at a small task
   cost. Concatenating LoRA factors is the exact composition (rank Σ rᵢ);
   averaging A and B separately is not; merging into a quantized base is
   lossy. The notebook compares task arithmetic, TIES, DARE, SLERP, soups,
   joint training and replay on two cached adapters, with suite scores and
   paired intervals, and reports a merge worse than both singles plainly.

The reader who wants the larger claim — that a model can hold several tasks by
adding their vectors — should read the interference diagnostics as the
condition: where the task vectors disagree little the additions keep both
tasks; where they conflict the trim-and-elect and the drop-and-rescale rules
help; where the ancestry differs nothing helps. The section's one-sentence
rule is the vector's: know the base, take the delta, combine the deltas by the
rule the interference allows, measure on both tasks and the suite, and report
what the merge lost.

### An Annotated Example: Two Task Vectors by Numbers <a id="merge-example" name="merge-example"></a>

A five-coordinate toy shows the three rules side by side. Take a base weight's
five entries θ₀ = [1.0, 1.0, 1.0, 1.0, 1.0]; task A's fine-tune is θ_A = [1.2,
0.9, 1.1, 1.0, 0.8] and task B's θ_B = [0.8, 0.9, 1.0, 1.3, 1.2]. The task
vectors are τ_A = [0.2, −0.1, 0.1, 0.0, −0.2] and τ_B = [−0.2, −0.1, 0.0, 0.3,
0.2]. The sign disagreement: coordinate 1 (+0.2 against −0.2) and coordinate 5
(−0.2 against +0.2) disagree; coordinates 2 (−0.1, −0.1) agree in sign;
coordinate 4 is A's zero against B's 0.3 — the disagreement rate over the
non-zero coordinates is 2/4 = 0.5.

**Task arithmetic at λ = 1**: θ₀ + τ_A + τ_B = [1.0, 0.8, 1.1, 1.3, 1.0] — the
first coordinate's deltas cancel (1.2 − 0.2 = 1.0), the fifth's cancel too
(0.8 + 0.2 = 1.0): the two canceling coordinates are where a task could be
lost. **Task arithmetic at λ = 0.5**: θ₀ + 0.5(τ_A + τ_B) = [1.0, 0.9, 1.05,
1.15, 1.0] — a smaller displacement, the retention dial. **TIES at density
0.6** (top 3 of 5 per vector): τ_A's magnitudes sorted 0.2, 0.2, 0.1 (coords
1, 5, 2), and τ_B's 0.3, 0.2, 0.2 (coords 4, 1, 5). Trims: A = [0.2, −0.1, 0,
0, −0.2], B = [−0.2, 0, 0, 0.3, 0.2]. Election: coordinate 1 has +0.2 against
−0.2 — equal mass, a tie (the notebook's tie rule is a stated convention);
coordinate 5 has −0.2 against +0.2, a tie too. With a tie broken toward the
positive side, the merged vector keeps +0.2 and +0.2 where the plain sum
canceled; the trimmed entries that did not survive are zero. **DARE at p =
0.5**: each entry survives with probability 0.5 and is scaled by 2; the
expected vector is the original, the variance factor p/(1 − p) = 1.

**The reading**: the plain addition cancels the conflicting coordinates; the
trim and the election keep one side's entries; the λ = 0.5 shrinks the
displacement; the mask's expectation keeps the vector. The toy's arithmetic is
the section's three rules on one vector pair, and the notebook's six-entry
TIES table is its larger instance.

### Notation for This Section <a id="merge-notation" name="merge-notation"></a>

The section's symbols are the vector's and the combination rules'. θ₀ is the
base weights, θ_ft the fine-tuned, τ = θ_ft − θ₀ the task vector; λ_t the task
arithmetic's weight; a and b the two vectors in the cross-curvature term aᵀHb;
H the loss's Hessian; g its gradient. TIES's density is the kept fraction;
DARE's p is the drop probability, m the Bernoulli mask with keep probability 1
− p, τ̃ the rescaled vector; its variance is τ²p/(1 − p) and the layer-output
variance (p/(1 − p)) Σ xᵢ²τᵢ². SLERP's Ω is the angle between the vectors, t
the interpolation parameter; A, B the LoRA factors and r the rank (Σ rᵢ for
the concatenation).

The suite's symbols are the ARC-Challenge and MMLU-Pro subsets of 500 items
and the paired interval over 200 items; the adapters are rank 16 all-linear
with α = 32 on Qwen3-0.6B-Base; the cache is `lm-ch07-merge-adapters`; the branch checkpoints are
`lm-r2-s{4500,4800,5100}`; the replay fraction is 0, 10 or 30 percent of `lm-sft-mix-v0`. A table that reports a
merged accuracy without its λ, density or p, or a suite score without the
subset, is ambiguous in the way the notation note exists to prevent.

### Reading the Section's Claims <a id="merge-reading" name="merge-reading"></a>

The section's claims have the chapter's four-field form, with the merge arms'
parameters named.

The **task-arithmetic claim** is that task arithmetic with λ between 0.5 and 1
keeps most of each gain with less suite loss than either adapter alone. The
comparison is the merged arm against the two single adapters; the metric is
the two-task accuracies and the suite score; the band is the paired interval
over the evaluation items; the parameter is λ ∈ {0.3, 0.5, 0.7, 1.0}.

The **TIES and DARE claim** is that TIES and DARE with TIES keep both tasks
where plain addition loses one, stated only if the paired interval over 200
items excludes zero and exceeds the seed spread, with the interval half-width
printed. The comparison is the trimmed/elected or masked/rescaled arm against
the plain-addition arm; the metric is the two-task accuracies; the band is the
paired interval and the seed spread; the parameters are the TIES density 0.2,
DARE's p = 0.9 and the three mask seeds.

The **SLERP claim** is that SLERP of the weights equals averaging: the
comparison is slerp against the linear average; the metric is the direction
and the small norm difference; the check is the notebook's confirmation.

The **replay claim** is that replay at 10 to 30 percent reduces forgetting at
a small task cost: the comparison is the replay arms 10 and 30 percent against
the no-replay arm; the metric is the suite score and the task accuracy; the
band is the paired interval.

The **negative claims** are part of the record: different ancestry or
tokenizer cannot be merged; λ = 1/k is wrong for task arithmetic; averaging A
and B separately is not the sum of the products; merging into a quantized base
is lossy; a 200-item evaluation resolves only differences of several points;
the SQL split shares schemas across train and test; and a merge worse than
both single adapters is reported plainly. Each has a check, a caveat or a
sentence.

### Weights or Passages: Retrieval against Fine-Tuning in Detail <a id="merge-rag" name="merge-rag"></a>

The section's closing question is whether a new fact belongs in the weights at
all or in a retrieved passage, and the exercise's four conditions are the
comparison: the base, retrieval, a LoRA trained on the book's chunks, and
both, judged by `d2l.rag_judge` with the part's Qwen3.8-27B judge and a 20-item manual
rubric.

**The weights route**: a LoRA trained on the book's chunks writes the facts
into the adapter's parameters. Its property is that the fact is available to
every query without a retrieval step and its cost is the training and the
possible interference with what the model knew; its weaknesses are staleness
(the weights change when the fact changes), capacity (how many facts fit), and
the attribution (the answer cannot cite its source). **The retrieval route**:
the fact is a passage in an index; the model reads it in the prompt. Its
property is that the fact changes without training and the answer can cite the
passage; its weaknesses are the retrieval's failure (a query that does not
match the passage), the context's length, and the prompt's cost.

**The four conditions** separate the effects: the base alone is the prior; the
retrieval alone tests whether the prompt's passage suffices; the LoRA alone
tests whether the weights can hold the fact; both tests whether the two
compose. **The judge**: `d2l.rag_judge` and the Qwen3.8-27B judge score the answers, with
a 20-item manual rubric as the check on the judge. The **decision's factors**:
the fact's stability (changing weekly → retrieval; fixed for a release →
either), the query distribution (many queries needing the fact → weights may
amortize; one-off → retrieval), the attribution need (cite → retrieval), and
the training cost.

**The link to the section's merge question**: the weights route is a
fine-tuning's task vector — a new capability in the adapter's delta — and the
interference question is the same; the retrieval route is the prompt's route
which the chapter's fine-tuning sections contrast. The exercise's 100
development questions are the comparison's scope; the rubric's 20 items are
the judge's calibration. **The answer's form**: the section does not claim
either route universally; it asks the comparison on the book QA set.

### Additivity, Sparsity and the Energy Observation <a id="merge-additivity" name="merge-additivity"></a>

The section's combination rules rest on two empirical observations, and they
are worth stating as such.

**The energy observation**: the top 20 percent of Gaussian entries carry about
65 percent of the energy, the section quotes. It is the trim's premise: if a
small fraction of the entries carries most of the energy, zeroing the rest
loses little of the vector while removing most of the noise and most of the
disagreement. The observation is about the distribution of the task vectors'
entries; a vector whose entries are heavier-tailed carries even more in its
top fraction, and a vector whose entries are uniform carries less. The
figure's sparse bars are the observation's picture.

**The sign-conflict observation**: the entries of opposite sign between two
task vectors are where the interference lives. It is the election's premise:
the conflicting coordinates are the ones where the plain addition cancels; the
election decides which sign survives, by the magnitude mass. The
**disagreement rate** — the fraction of coordinates with different signs — is
the diagnostic; a high rate means the TIES/DARE rules have much to do, a low
rate means the plain addition is close.

**The residual observation**: the cross-curvature term aᵀHb is the deviation's
source. The **additivity** of a merge is the degree to which the sum's loss
equals the linear prediction; where the vectors are nearly orthogonal in the
Hessian's metric the cross term is small and the merge behaves additively. The
section's prediction is the residual and the interference's use: the metrics
computed before the merge say whether the merge will lose a task.

**The three observations' reading** is the section's method: the trim's
premise (energy), the election's premise (conflict) and the residual's premise
(cross-curvature) are the diagnostics; the notebook's arms are the tests. A
reader applying the rules to their own task vectors should compute the three
diagnostics first — the energy concentration, the disagreement rate and the
residual — and choose the rule accordingly.

### What the Section Establishes, Continued <a id="merge-closing2" name="merge-closing2"></a>

Two consequences are worth writing down. The first is the **method's
portability**: the task vector, the trim-and-elect and the drop-and-rescale
are rules on vectors; the vectors' geometry is the model's, and the
diagnostics — the energy, the disagreement and the residual — are the
measurements that travel. A reader on another model should compute the
diagnostics first and then choose the rule; the section's claims are at
Qwen3-0.6B's two adapters and the 200-item evaluation.

The second is the **report's honesty**: the section's claims carry the caveats
that the merges lost tasks, that the SQL split shares schemas, that the 200
items resolve only several points, and that the notebook reports a merge worse
than both singles plainly. The section's value is the protocol and the
diagnostics as much as the numbers.

The **next chapter** is the preference-based training: the reward models, the
RLHF and the DPO of [Chapter 25](09_rl.md#chap_lm_rl) take the fine-tuned model as their starting policy and
their reference; the task vectors' and adapters' composition is the chapter's
last rule for a model that holds several tasks, and the retention's dials —
replay, interpolation, the KL to the base — are the bridge.

### Notation for This Section, Continued <a id="merge-notation2" name="merge-notation2"></a>

The committed tables' headers carry the notation: the merge variant's
parameter (λ, density, p, mask seed), the two task accuracies, the suite score
and the paired interval's half-width; the diagnostics' columns carry the sign
disagreement rate, the energy concentration and the residual. A reader copying
a number should copy its header: the same accuracy at a different λ is a
different arm, and the same suite score on a different subset is a different
measurement.

The section's notation is the whole chapter's in small: a base model, a delta,
a rule and a measurement. A reader who writes the delta, computes the
diagnostics and prints the table in the section's form has the chapter's
method for the last section as for the first.

The section's tables' columns, restated as a check for a reader's own report:
the variant's name, its parameter, the two task accuracies, the suite score,
the half-width, the diagnostics (sign disagreement, energy concentration,
residual) and the caveats. A report with the columns has the section's form; a
report without the parameter or the half-width is the ambiguous case the
notation note exists to prevent.

The two readings' shorthand: the diagnostics say which row of the table is
worth the try, and the interval says whether the try is a claim. The section's
reader who carries those two sentences carries its method. A last word on the
shortlist: the section's three combination rules and the two retention dials
are the chapter's answer to a model that must hold several tasks, and the
honest report of what a merge lost is the answer's condition. The reader who
has the chapter's ledger, mask, selection, adapters, storage, sharding and
merging — and their checks — has the book's fine-tuning part in hand; the
preference-based training of the next chapter adds the reward to the same
weights. The chapter's methods are the portable part; its numbers are the
instance; its checks are the bridge, and a reader who reproduces the checks on
their own model has the chapter's method whatever the model's size and the
task's choice. The chapter's closing advice is the same as its opening one:
write the ledger, build the mask, select the data, choose the adapter,
quantize the base, shard the state, merge the vectors and measure the
retention — with the checks before the claims and the intervals beside the
numbers. The chapter's figures, tables and exercises are the same advice in
pictures and cells; the committed logs are the evidence that the advice has
been carried out on the chapter's own models, data and cards. The reader who
reads them beside the tables has the chapter in its intended form: the method,
the checks and the instance together, and the chapter's end as its beginning:
the model, the data and the ledger, the checks and the committed logs, and the
exercises that carry the chapter's arithmetic, its method and the chapter's
examples further.

### The Merge Arms Read Across One Table <a id="merge-arms-demo" name="merge-arms-demo"></a>

The notebook's comparison is a table of arms, and reading it across the rows
is the section's practical skill. Each row is one variant: its name, the
parameter that defines it (λ, density, p, the mask seed), the two task
accuracies, the suite score and the paired interval's half-width. The columns
are the same for every variant, so the reading is a comparison of rows.

**Single-task rows** — the base, the mathematics adapter alone, the SQL
adapter alone — set the scale: task A's accuracy for the maths adapter and
task B's for the SQL adapter are the single-task ceilings; the other task's
accuracy in each row is the interference-free floor. The **joint-training
row** is the multi-task reference: a single fine-tune on both data sets at the
same budget; the comparisons of the merges against it answer whether the merge
reaches the multi-task training's result.

**The task-arithmetic rows** at λ = 0.3, 0.5, 0.7 and 1.0 trace the
interpolation: as λ rises the two task accuracies rise, the suite score may
fall, and the frontier's point is the λ the deployment chooses. The **TIES
row** and the **DARE-with-TIES row** are the trimmed/masked arms: their
reading is "keeps both tasks where plain addition loses one", stated only if
the paired interval excludes zero and exceeds the seed spread. The **soup
row** is the checkpoints' average; the **SLERP rows** are the equality check;
the **concatenated adapter** is the exact LoRA composition and the
**factor-averaged adapter** is the lossy comparison.

**The reading's order**: first the singles (the scale), then the joint
training (the reference), then the task-arithmetic λ's (the interpolation),
then the refinements (TIES, DARE), then the exact composition (concatenation)
and the checks (soup, SLERP). A row whose interval's half-width exceeds the
difference it is quoted for is not a claim; the half-width column is the
table's honesty. A reader can rebuild the table's figure — the pareto plot of
task A against task B with the marker size the suite score — from the rows;
the plot's frontier is the arms the deployment would pick.

**The illustrative read** (not the committed numbers): if the singles were A =
0.50 on maths and B = 0.60 on SQL, the plain addition at λ = 1 might give A =
0.48 and B = 0.31 — one task lost — while TIES at density 0.2 might give A =
0.45 and B = 0.55 — both kept — with the suite's score deciding between the
rows. The arithmetic's reading is the section's: the interference diagnostics
before the merge say which row's story applies, and the table's intervals say
whether the difference is a claim.

### What the Section Establishes, Continued (II) <a id="merge-closing3" name="merge-closing3"></a>

The section's numbers to remember: the task vector τ = θ_ft − θ₀; task
arithmetic's λ grid {0.3, 0.5, 0.7, 1.0}; the TIES density 0.2; DARE's p = 0.9
with the entries scaled by 10 and the variance by 9; the SLERP's equality with
averaging for the small angle; the replay fractions 0, 10 and 30 percent; the
suite's ARC-Challenge and MMLU-Pro subsets of 500 items; the paired interval
over 200 items with the half-width printed; the two adapters at rank 16, α =
32, on Qwen3-0.6B-Base; and the cache `lm-ch07-merge-adapters`.

The **practical rule** is the vector's: know the base; take the delta; compute
the diagnostics — the energy concentration, the sign-disagreement rate, the
linearization residual; choose the combination rule the interference allows;
compose the LoRA adapters by concatenation when exactness matters; merge the
weights in fp32; measure on both tasks and the suite; print the interval and
the caveats; and report what the merge lost. The **limits** are the two
adapters and the 200-item evaluation; the **portable part** is the protocol,
the diagnostics and the rules.

The **exercise's closing question** — a new fact in the weights or in a
passage — is the chapter's end: the fine-tuning sections change the weights
for the task, the retention sections measure what the change costs, the
merging sections combine the changes, and the retrieval's passage is the
alternative that changes nothing. The reader who has followed the chapter has
the ledger, the mask, the selection, the adapters, the quantization, the
sharding and the merging; the preference-based training of the next chapter
starts from the model this chapter fine-tuned.

A final note on the section's scope: the merging literature's methods are
restated here with the notebook's checks and diagnostics; the claims are the
notebook's at the two adapters and the model; a reader applying the rules to
their own task vectors should compute the diagnostics and report the intervals
in the section's form. The vector and the rules are the portable part; the
numbers are the instance.

Two readings of the section's claims are worth stating for the careful reader.
The first is that "keeps both tasks" is an interval's statement: the merge
that keeps a task is the arm whose paired interval against the single adapter
excludes zero on that task's evaluation, not the arm whose point estimate is
close. The second is that the interference's prediction is a diagnostic, not a
guarantee: a low sign-disagreement rate is the section's reason to expect the
plain addition to work, and a high rate is the reason to try TIES or DARE; the
notebook's table is the test of both. A reader who takes the diagnostics as
predictions and the intervals as the claim has read the section as it is
written.

The chapter's three combination rules — the soup's average, the task
arithmetic's sum and the adapter's concatenation — are the same operation at
three objects: the checkpoints of one run, the task vectors of several tasks
and the factors of several adapters. Reading them together is the chapter's
summary of what a fine-tune leaves behind: a vector in the base's parameter
space, whose addition is the merge, whose norm is the displacement and whose
interference with the others is the merge's limit. The retention's dials —
replay, interpolation, the KL to the base — are the constraints on the
vector's length and direction, and the next chapter's reward-based training
adds another objective to the same weights.

### The Chapter in One Page <a id="merge-chapter-summary" name="merge-chapter-summary"></a>

The chapter's seven sections are one argument and six tools. **The argument**:
a pretrained model is a set of weights whose continuing text can be turned to
a task by changing some weights on some examples; which weights, in what
precision, on which examples and at what forgetting are the questions; and the
ledger, the mask, the selection, the adapters, the quantization, the sharding
and the merging are the answers' tools.

**24.1 Full fine-tuning** gave the ledger: M = P(b_w + b_g + b_m + s b_s) plus
activations and logits; the bf16 absorption condition and the master copy; the
depth comparison and the retention delta. **24.2 Supervised instruction
tuning** gave the mask: the template renders the conversation, the prefix
invariant ties training and inference, the completion-only mask supervises the
assistant's content and its closing marker, and the loss normalization divides
by the effective batch's supervised-token count. **24.3 Instruction data**
gave the selection: the expected rating, the top-30-percent tier, the
farthest-first traversal and the length-matched control, the n-gram
decontamination and its paraphrase detection curve. **24.4 Low-rank
adaptation** gave the adapter: A and B with γ = α/r, the scaling rules for SGD
and Adam, the merge and the factor learning-rate ratio. **24.5 Quantized
fine-tuning** gave the storage: the QTensor layout, NF4's codebook and double
quantization, the fused dequantize-inside-the-matmul kernel and the three
deployments. **24.6 Fine-tuning at scale** gave the ledger's distributed form:
(b_w P_lin + 2 P_rest)/N + 16 P_a/N_a + k_g W_max + W_emb + A + Λ, the
shard-safe view and the 4:6:6:8 FLOP pattern. **24.7 Merging and retaining**
gave the combination: the task vector, TIES and DARE, SLERP, the soup and
replay, and the exact concatenation of LoRA factors.

The **quantities to remember** are the chapter's constants: 16 bytes per
parameter for the standard ledger (10 with the 8-bit optimizer), the bf16
absorption thresholds 256η and 512η, the 1.7 percent of parameters at rank 16
on Qwen3-0.6B, the 4.127 bits of NF4 with double quantization, the 13.1 and
7.1 GB per GPU of the 27B's adapter arms against 60.7 GB for full fine-tuning,
and the DARE variance factor p/(1 − p). The **tolerances** are the chapter's
discipline: the ledger within 15 percent (3 percent on one device), the loss
10⁻⁶ relative, the mask counts exact, the merged and unmerged 10⁻⁵ of the
output's norm, the aligned trace `rtol=1e-2`.

The **method** the seven sections share is the same four fields: the
comparison, the metric, the interval and the seed or measurement rule; the
checks before the claims; the caveats printed beside the numbers; and the
instance's numbers separated from the portable method. The chapter's reader
who keeps the ledger and the mask, the selection and the adapter, the format
and the sharding, the task vector and the merge — with their checks — has the
chapter's method. The next chapter, preference-based training, takes the
fine-tuned model as its starting policy and its reference; the chapter's
retention's dials are the constraint the reward-based training regularizes.

The **chapter's exercises** carry the method further: the ledger at 8B under
ZeRO-3, the absorption and stochastic rounding, the learning rate and epochs
on validation; the loss-bearing fraction, per-sequence normalization and the
missing end-of-turn token; the expected overlap and the farthest-first bound;
the one-step variance and the LoRA+ ratio; Lloyd-Max for four levels and the
bits saved by double quantization; the cards for full fine-tuning and the
GPU-hours of an adapter run; and DARE's variance, the cross-curvature term and
SLERP around averaging. Each exercise is a cell of the chapter's checks or a
derivation of one of its formulas, and the notebook's committed logs let the
reader check the answers without the GPU.

The **chapter's data and models** are the runner's: the Qwen3 ladder names
Qwen3-0.6B-Base for the T1 notebooks, Qwen3-1.7B-Base for the T2 comparisons,
Qwen3-8B-Base for the QLoRA headline within 15 GiB, and Qwen3.8-27B on the
node of eight 40 GB GPUs; the mixtures `lm-sft-mix-v0` and `lm-sft-mix-v1`; and the adapters and
caches the notebook commits. The reader who reproduces the chapter uses the
same ladder and reads the located numbers from the committed logs.

The **chapter's place in the book** is between pretraining and preference
optimization. The ledger's columns are the pretraining chapters' memory
arithmetic; the mask and the packing reuse the data path's conventions; the
evaluation suite is the evaluation chapter's; the embeddings that select the
instruction data are the encoder chapter's; the low-rank truncation is the
linear algebra chapter's; the quantization formats are the inference chapters'
contract; and the sharding is the parallelism chapter's. The next chapter's
reward-based training starts from the fine-tuned model and its reference, and
the retention's dials — replay, interpolation and the KL to the base — are the
constraints the preference optimization regularizes. A reader who has the
chapter's ledger, mask, selection, adapters, storage, sharding and merging has
the tools the rest of the part assumes; the exercises and the committed logs
are the checks that the tools are in hand.

### What the Notebook Measures <a id="merge-notebook" name="merge-notebook"></a>

The notebook asks which merge keeps both tasks and the suite, and how much
interference predicts it. The two adapters are LoRA rank 16 on all linear
layers with $\alpha = 32$ on Qwen3-0.6B-Base: one trained on GSM8K training
problems for two epochs and one on a text-to-SQL set with schemas for one
epoch, trained offline and cached in `lm-ch07-merge-adapters` with three GSM8K
seeds. The variants are the base, each adapter alone, joint training on both
sets, a weight-average soup, task arithmetic at
$\lambda \in \\{0.3, 0.5, 0.7, 1.0\\}$, TIES at density 0.2, DARE with task
arithmetic and with TIES at $p = 0.9$ over three mask seeds, SLERP of the
weights and of the task vectors, and concatenated and factor-averaged adapters;
the replay arms mix 0, 10 and 30% of `lm-sft-mix-v0`, and the interpolation
toward the base is evaluated at five points.

The checks are exact: a task vector plus task arithmetic at $\lambda = 1$
recovers the fine-tuned weights exactly; TIES on two hand-built vectors
reproduces a six-entry hand-computed table; `slerp` is checked at
$t \in \\{0, 1\\}$, on antipodal and on colinear vectors; concatenation is exact
to $10^{-6}$; PEFT's `add_weighted_adapter` with `cat` and `ties` agrees to
$10^{-5}$ in fp32; and key or shape mismatches, such as the reference model
against Qwen3, raise.

The claims that survive the noise are these: task arithmetic with $\lambda$
between 0.5 and 1 keeps most of each gain with less suite loss than either
adapter alone; TIES and DARE with TIES keep both tasks where plain addition
loses one, stated only if the paired interval over 200 items excludes zero and
exceeds the seed spread, with the interval half-width printed; SLERP of the
weights equals averaging; and replay at 10 to 30% reduces forgetting at a small
task cost. A 200-item evaluation resolves only differences of several points,
so the committed T2 evaluation cache is the fallback for finer claims. The SQL
split shares schemas across train and test, and that caveat is printed; if the
mathematics and SQL adapters interfere too little for TIES and DARE to show a
gain, the notebook says so and keeps the interference diagnostics. The reused
pieces are `d2l.lora_state_dict` and `d2l.merge_lora` ([Section 24.4](#sec_lm_lora)),
`d2l.score_choices`, `d2l.EvalSuite`, `d2l.paired_bootstrap` and
`d2l.load_reference_model` for the ancestry demo; the exercise uses
`d2l.book_corpus`, `d2l.book_qa`, `d2l.BookRetriever` and `d2l.rag_judge`.

<!-- Figure slot: fig_lm_merge_additivity: two task vectors as sparse bars with their sign conflicts and the trimmed, elected result. -->
<!-- Figure slot: fig_lm_merge_pareto: task A accuracy against task B accuracy for every variant, marker size the suite score, the interpolation curves drawn. -->
<!-- Figure slot: fig_lm_merge_ancestry: loss along the interpolation for same and different ancestry. -->

### Summary <a id="summary-7" name="summary-7"></a>

- A task vector is $\tau = \theta\_{\text{ft}} - \theta\_0$; task arithmetic is $\theta\_0 + \sum\_t \lambda\_t \tau\_t$, exact for one task at $\lambda = 1$ and
  approximate for several, with the deviation measured as a linearization
  residual.
- Different ancestry or tokenizer cannot be merged, and a loss barrier appears
  along the interpolation between unrelated models; merging is done in fp32
  and the factors of two LoRA adapters are never averaged separately.
- TIES trims to a density, elects a sign by magnitude mass and averages the
  agreeing entries; DARE drops entries with probability $p$ and rescales by
  $1/(1-p)$, unbiased with variance $\tau^2 p/(1-p)$ and layer-output variance $(p/(1-p)) \sum\_i x\_i^2 \tau\_i^2$: at $p = 0.9$
  entries scale by 10 and variance by 9.
- SLERP interpolates on the sphere but reduces to averaging for fine-tunes of
  one base, where the angle is tiny.
- Soups average checkpoints of one basin; interpolation toward the base is a
  retention dial; replay mixes 10 to 30% general data and reduces forgetting
  on the suite at a small task cost.
- Concatenating LoRA factors is the exact composition (rank $\sum\_i r\_i$); averaging
  $A$ and $B$ separately is not; merging into a quantized base is lossy.
- The notebook compares task arithmetic, TIES, DARE, SLERP, soups, joint
  training and replay on two cached adapters, with suite scores and paired
  intervals, and reports a merge worse than both singles plainly.
- A task vector is $\tau = \theta\_{\text{ft}} - \theta\_0$; task arithmetic is $\theta\_0 + \sum\_t \lambda\_t \tau\_t$, exact for one task at λ = 1
  and approximate for several, with the deviation measured as a linearization
  residual whose second-order source is the cross-curvature term $a^{\top} H b$.
- Different ancestry or tokenizer cannot be merged (the loss barrier appears
  along the interpolation between unrelated models); merging is in fp32 and
  the factors of two LoRA adapters are never averaged separately; λ = 1/k is
  wrong for task arithmetic because the vectors add.
- TIES trims to a density (0.2), elects a sign per coordinate by magnitude
  mass, and averages the agreeing entries; the top 20 percent of Gaussian
  entries carry about 65 percent of the energy, the section quotes, and sign
  conflicts are where the interference lives.
- DARE drops entries with probability p and rescales by 1/(1 − p): unbiased,
  with variance τ²p/(1 − p) and layer-output variance (p/(1 − p)) Σ xᵢ²τᵢ²; at
  p = 0.9 entries scale by 10 and variance by 9; mean and variance checked
  within 2 percent over $10^4$ masks.
- SLERP interpolates on the sphere but reduces to averaging for fine-tunes of
  one base, where the angle is tiny; checks at t ∈ {0, 1}, antipodal and
  colinear vectors.
- Soups average checkpoints of one basin; interpolation toward the base is a
  retention dial (five points); replay mixes 0, 10 or 30 percent of `lm-sft-mix-v0` and
  reduces forgetting on ARC-Challenge and MMLU-Pro subsets of 500 items at a
  small task cost; a merge worse than both singles is reported plainly.
- Concatenating LoRA factors is the exact composition (rank Σ rᵢ, exact to
  $10^{-6}$); averaging A and B separately is not; PEFT's `add_weighted_adapter` with `cat` agrees to $10^{-5}$
  in fp32; merging into a quantized base is lossy.
- The notebook compares the base, the single adapters, joint training, the
  soup, task arithmetic at λ ∈ {0.3, 0.5, 0.7, 1.0}, TIES, DARE with task
  arithmetic and with TIES (p = 0.9, three mask seeds), SLERP, and the
  concatenated and factor-averaged adapters on two cached rank-16 adapters of
  Qwen3-0.6B-Base, with paired intervals over 200 items, the half-width
  printed, the SQL shared-schema caveat, and the committed T2 evaluation cache
  as the finer-resolution fallback.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **(derive) DARE's variance.** Derive the variance of $\tilde{\tau}$ as a
   function of $p$ and the layer-output variance, and check the $p = 0.9$
   values against $10^4$ masks.
1. **(derive) The cross-curvature term.** Expand the loss of the sum of two
   task vectors to second order, identify the cross-curvature term, and relate
   it to the linearization residual measured by the notebook.
1. **(derive) SLERP around averaging.** Expand SLERP for a small angle between
   two vectors and show that its difference from plain averaging is second
   order in the angle.
1. **(measure) A soup of branch checkpoints.** Evaluate a soup of the reference
   model's branch checkpoints (`lm-r2-s{4500,4800,5100}`) on the suite against
   its members, and report whether it costs accuracy.
1. **(measure) Sign conflicts against trim density.** Measure the sign-conflict
   rate between the two task vectors as the TIES trim density varies, and
   check the top-20%-carries-65% energy fact on Gaussian entries.
1. **(open) A new fact in the weights or in a passage.** On 100 development
   questions of the book QA set, compare four conditions — base, retrieval, a
   LoRA trained on the book's chunks, and both — judged by `d2l.rag_judge`
   with the part's Qwen3.8-27B judge and a 20-item manual rubric.
1. **(derive) Task arithmetic's exactness and λ.** Show that a task vector
   plus task arithmetic at λ = 1 recovers the fine-tuned weights exactly, and
   that λ = 1/k scales each task's displacement by 1/k rather than averaging
   the vectors; state the reading for two tasks at λ = 0.5 and 1.0.
1. **(derive) The cross-curvature term.** Expand $L(\theta\_0 + a + b)$ to second order, identify
   $a^{\top} H b$ as the term the linear prediction misses, and explain why a large
   sign-disagreement rate makes it large.
1. **(derive) TIES on six entries.** On the six-entry pair v₁ = [0.5, −0.3,
   0.2, 0.8, −0.4, 0.4], v₂ = [−0.6, 0.2, −0.7, −0.5, 0.3, 0.6] at density
   0.5, reproduce the trims, the election and the merged vector [−0.6, 0,
   −0.7, 0.8, −0.4, 0.5].
1. **(derive) DARE's variance.** Derive the variance $\mathrm{Var}(\tilde{\tau}) = \tau^2 p/(1-p)$ and the layer-output
   variance $(p/(1-p))\sum\_i x\_i^2\tau\_i^2$; evaluate the factors at p = 0.9, 0.5 and 0.1 (10 and 9; 2 and
   1; 1.11 and 0.11) and the 100-coordinate example's mean 100 and standard
   deviation 30 at p = 0.9.
1. **(derive) SLERP near averaging.** Expand SLERP for a small angle Ω between
   two equal-norm vectors and show that its difference from linear averaging
   is second order in Ω; evaluate at cos Ω = 0.9999.
1. **(measure) Concatenation against factor averaging.** Compare `d2l.compose_lora`'s
   concatenation with averaging A and B separately at the same rank, and check
   PEFT's `add_weighted_adapter` with `cat` to $10^{-5}$ in fp32; report the exactness and the rank cost.
1. **(measure) Interference against merge success.** Correlate the sign
   disagreement rate between the two cached adapters with the merged loss or
   accuracy across the λ grid; state whether the rate predicts the merge's
   failure as the section claims.
1. **(open) The retention dials jointly.** Sweep the interpolation toward the
   base (five points) against the replay fraction (0, 10, 30 percent), measure
   the task accuracy and the suite score, and report the frontier of the two
   dials together.
