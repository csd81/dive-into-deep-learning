# Fine-Tuning <a id="chap_lm_finetuning" name="chap_lm_finetuning"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Full Fine-Tuning](#sec_lm_full_finetuning)
- [Supervised Instruction Tuning](#sec_lm_sft)
- [Instruction Data](#sec_lm_instruction_data)
- [Low-Rank Adaptation](#sec_lm_lora)
- [Quantized Fine-Tuning](#sec_lm_qlora)
- [Fine-Tuning at Scale and Toolchains](#sec_lm_ft_multi_gpu)
- [Merging and Retaining Capabilities](#sec_lm_merging)


The reader has a pretrained model that continues text and a task it should do instead: follow an instruction, keep to a format, stop when the answer is complete, classify a message. Changing some weights on a few thousand examples is the oldest route, and the questions that remain are which weights may move, in what precision, on which examples, and what the base model forgets while they move.

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "Chapter 7 Fine-Tuning").
Blueprint: docs/llm/blueprints/ch07_finetuning.md.
The plan is a specification, not book text; this comment is replaced
when the chapter is written.

**Label:** `chap_lm_finetuning` · 7 sections · T1 to T3 (every T2 and T3 notebook carries a T1 flag).
**Hook:** The reader has a pretrained model that continues text and a task it should do instead: follow an instruction, keep to a format, stop when the answer is complete, classify a message. Changing some weights on a few thousand examples is the oldest route, and the questions that remain are which weights may move, in what precision, on which examples, and what the base model forgets while they move.
**Route:** How much of the model should move, and what does each unfrozen block cost in memory and forgetting (7.1)? How does a conversation become a training example whose training prefix equals the inference prompt token for token (7.2)? What makes an example worth training on at a fixed token budget (7.3)? Why does a rank-8 update do most of the work, and how is it scaled, merged and compared with its relatives (7.4)? Can the frozen weights sit in four bits while the adapters train in sixteen (7.5)? How does the same recipe reach a node of eight GPUs, and what does a toolchain change about it (7.6)? Do two adapters add up, and what keeps the sum from forgetting (7.7)?
**Out of scope:** Reward-based training is Chapter 8 (`chap_lm_rl`); retrieval for new facts is 2.5 (`sec_lm_rag`); on-policy distillation is 9.2; pinning, licences and the toolchain landscape are `sec_software_ecosystem`; sharded training itself is 6.2 (`sec_lm_fsdp`), which 7.6 runs and does not re-derive; quantization for inference (activations, calibration, outliers, rotations, kernels) is Chapter 11 and 12.1, while 7.5 owns the weight quantizers the part reuses. Freezing (`subsec_freezing`), the 16-bytes-per-parameter ledger (`sec_memory_precision`, `subsec_adamw-memory`), schedules (`sec_scheduler`), SFT as behaviour cloning (`subsec_il_sft`) and the rank-$r$ parameter count (`subsec_mdl-low-rank-updates`) are restated in one sentence each.
**Writer notes:**
- *Running models.* The chapter works on the Qwen3 dense ladder through `d2l.load_hf` (Apache-2.0, revisions pinned): `Qwen/Qwen3-0.6B-Base` (596,049,920 parameters; 28 layers, hidden 1,024, 16 query and 8 key-value heads of dimension 128, SwiGLU 3,072, vocabulary 151,936, tied head) for every T1 notebook, `Qwen/Qwen3-1.7B-Base` (1,720,574,976; hidden 2,048, SwiGLU 6,144, tied) for 7.1 at T2 and the 7.5 comparison, `Qwen/Qwen3-8B-Base` (8,190,735,360; 36 layers, hidden 4,096, untied) as the QLoRA headline within 15 GiB, and `Qwen/Qwen3.8-27B` (Apache-2.0; a Gated DeltaNet and attention hybrid, the same weights as the part's judge) as the node-scale target of 7.6 with `Qwen/Qwen3-32B` (32,762,123,264, dense) as the fallback if the hybrid's kernels fail under FSDP2. The post-trained `Qwen/Qwen3-0.6B`, `Qwen3-1.7B` and `Qwen3-8B` are ceilings; `Qwen3-1.7B` is also 7.3's Magpie generator. The scorer in 7.3 is `Qwen/Qwen3.5-2B`; the judge everywhere is the part's judge after 1.5, Qwen3.8-27B in RedHat's W4A16 build (`RedHatAI/Qwen3.8-27B-INT4`), text-only, non-thinking, served by vLLM on one whole 24 GB card, with the bf16 weights on OpenRouter (`qwen/qwen3.8-27b`) as the fallback for readers with less memory. The book's own checkpoint (`d2l.load_qwen3`, 1.2) is the parity oracle for LoRA and QLoRA on a model the reader built; the reference model (`d2l.load_reference_model`, 4.2) is the non-Qwen model in 7.2's cross-tokenizer edge case and 7.7's incompatible-merge example; the book corpus and `d2l.book_qa` (2.4, 2.5) are the new-knowledge task of 7.7's exercise. The retention suite is Chapter 1's (`d2l.EvalSuite(['arc_challenge', 'gsm8k', 'mmlu_pro'], n=500, seed=0)`).
- *The chat template.* 7.2 defines the part's template `d2l_chatml_v1` (decided 2026-10-29, blueprint ch07 §7.2 Risks): ChatML as in Qwen, each message rendered as `<|im_start|>{role}\n{content}<|im_end|>\n`, generation prompt exactly `<|im_start|>assistant\n`, no `<think>` block, no default system prompt; `<|im_end|>` (id 151645) is end-of-turn and stop, `<|endoftext|>` (151643) is pad and the packing separator, `<|im_start|>` is 151644; `generation_config.json` carries `eos_token_id=[151645, 151643]` and `pad_token_id=151643`. The loss mask supervises assistant content plus the closing `<|im_end|>` and nothing else (not the role header, not the newline after `<|im_end|>`, no user or system tokens). The same Jinja works for the reference model, where the two role tokens are ids 2 and 3. Chapter 8 renders every pair and rollout with it; one run never mixes templates.
- *Library exports (`#@save`, PyTorch only).* 7.1: `d2l.ft_memory` (the memory ledger; 7.4, 7.5 and 7.6 add arguments and never change defaults), `d2l.freeze_until`, `d2l.layerwise_lr_groups`, `d2l.LastTokenClassifier`. 7.2: `d2l.CHATML_V1`, `d2l.render_chat`, `d2l.sft_loss`, `d2l.pack_examples`, `d2l.block_causal_mask`, `d2l.completion_logprobs`, `d2l.sft_collate`, `d2l.sft_train` (no trainer class; a `loss_fn(model, batch, num_items)` hook that 9.1 fills with a distillation loss). 7.3: `d2l.ngram_contamination`, `d2l.llm_rating`, `d2l.select_diverse`, `d2l.budget_subset`, `d2l.length_matched_sample`, `d2l.magpie_sample`. 7.4: `d2l.LoRALinear` (reserved name), `d2l.add_lora` (alias `d2l.apply_lora`), `d2l.LORA_TARGETS`, `d2l.lora_param_groups`, `d2l.merge_lora`, `d2l.unmerge_lora`, `d2l.lora_state_dict`, `d2l.load_lora_state_dict`, `d2l.lora_disabled`, and from the merged variants `d2l.pissa_init`, `d2l.DoRALinear`, `d2l.peft_param_table`. 7.5: `d2l.quantize_blockwise`, `d2l.quantize_nf4`, `d2l.dequantize` (reserved names), `d2l.QTensor`, `d2l.NF4_CODEBOOK`, `d2l.quantize_codebook`, `d2l.QuantLinear`, `d2l.quantize_model`, `d2l.loftq_init`, `d2l.quant_error_report`. 7.6: `d2l.fixed_batches`, `d2l.copy_lora_weights`, `d2l.compare_loss_traces`, `d2l.defaults_table`, `d2l.throughput`, `d2l.min_gpus`, `d2l.train_flops`, `d2l.fsdp_comm_time`, `d2l.parse_launch_logs`. 7.7: `d2l.task_vector`, `d2l.merge_task_arithmetic`, `d2l.merge_ties`, `d2l.dare`, `d2l.slerp`, `d2l.merge_slerp`, `d2l.compose_lora`, `d2l.interference_stats`. Imported: `d2l.chunked_lm_loss` (4.1), `d2l.flops_per_token` and `d2l.mfu` (4.2), `d2l.fake_quant_fp4` (4.3), `d2l.near_dedup` (3.3), `d2l.launch` (6.1), `d2l.fsdp_wrap` and `d2l.fsdp_train_step` (6.2), `d2l.chip_specs` (5.1), `d2l.safetensors_header` (1.1).
- *Committed artifacts (`DATA_HUB`).* `lm-ch07-banking77-runs` (7.1); `lm-ch07-sft-fixtures`, `lm-sft-mix-v0`, `lm-sft-qwen3-0p6b` (7.2; the checkpoint Chapter 8 and A7 consume); `lm-ch07-instr-pool`, `lm-ch07-decontam-report`, `lm-ch07-magpie-qwen3-1p7b`, `lm-sft-mix-v1`, `lm-sft-qwen3-0p6b-v1` (7.3); `lm-ch07-lora-sweeps`, `lm-lora-r1-demo` (7.4; the latter is the input of 13.9 (serving many adapters)); `lm-ch07-quant-errors`, `lm-ch07-qlora-runs` (7.5); `lm-ch07-toolchain-configs`, `lm-ch07-toolchain-logs`, `lm-ch07-fsdp-27b-logs`, `lm-ch07-fsdp-ledger` (7.6, the last two from the T3 job); `lm-ch07-merge-adapters`, `lm-ch07-merge-evals` (7.7). The contract delivered to Chapter 8 (blueprint ch07 "Contract") is binding: the template, the special tokens, the mask, the `lm-sft-mix-v1` JSONL with `train`, `val` (2,000 conversations) and a disjoint `prompt_pool` of at least 20,000 first-turn prompts with reference answers, the checkpoint layout (bf16 safetensors in `Qwen3ForCausalLM` layout, merged if LoRA was used, with the template, `train_config.yaml`, `train_log.jsonl` and `eval.json` carrying per-item retention arrays), and the six utilities Chapter 8 imports. Chapter 8 must not assume reasoning, tool use, packing or LoRA.
- *Assignment.* The chapter hosts A7 part 1 (`sec_lm_a7_sft`, T1, 8 to 12 student hours) at the end of 7.2: `render_chat` against 14 golden fixtures, the prefix invariant on 200 validation conversations, mask coverage by count, loss normalization under accumulation within `1e-6`, packing equivalence within `1e-4` with the unmasked leak detected above `1e-2`, a validation-loss band around the median of three staff runs (never narrower than 0.05 nats), an end-of-turn rate of at least 98% on 500 greedy completions, retention within the paired-bootstrap half-width, and a checkpoint that loads with `d2l.load_hf`. The token budget (default 8M supervised tokens, calibrated to 15 minutes) is the lever; a 2M-token fast path is allowed with a wider band.
- *Compute.* T1 is one 16 GB GPU at 15 GiB: a 0.6B model at 16 bytes per parameter is 9.5 GB before activations, so full fine-tuning at T1 uses sequence 512, micro-batch 4, fp32 master weights and activation checkpointing, or the 8-bit AdamW arm; LoRA notebooks fit with a bf16 base and fp32 adapters. T2 (7.1) is one A100 40 GB (about 38 GiB usable): 1.7B full fine-tuning needs 27.5 GB static, which leaves 13.3 GB, so the loss is chunked and the micro-batch is 32 rows of 128 tokens. T3 (7.6) is one 8x A100 40 GB node, run once per release. The book environment is `torch==2.15.0` on Python 3.12 with PEFT and TRL pinned together (decided 2026-10-29); Unsloth and Axolotl cap `torch` below 2.15 and torchtune pins `torchdata`, so those toolchains run from committed scripts in their own environments and are read from logs. `flash-attn` wheels may be missing for the pin; SDPA with explicit masks, then FlexAttention, are the fallbacks.
- *Cross-chapter consistency.* `d2l.chunked_lm_loss` is 4.1's and is imported, never redefined; `d2l.sft_loss` divides by the supervised-token count of the whole effective batch, computed before the first backward pass and all-reduced under DDP; the LoRA default scaling is $\alpha / r$ (PEFT's; decided 2026-10-29) with `rslora=True` as the option; the `QTensor` layout (codes packed along `in_features`, even element in the high nibble, one scale per block of 64 along the last axis) is the contract Chapters 11 and 12 read; the retention suite's task ids come from `d2l.EVAL_TASKS`; `d2l.paired_bootstrap` returns a `BootstrapResult` (`.mean`, `.ci`).
**Teaching sources:**
- [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) (Thinking Machines): the experimental protocol for LoRA against full fine-tuning (all layers including the MLP, the learning-rate ratio, capacity limits on large datasets, low rank sufficing for RL); 7.4's sweep design treats its numbers as hypotheses on the book's model and data.
- [Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms) (Sebastian Raschka): rank and alpha experiments with seed-variance caveats; 7.4's exercises.
- [Hugging Face smol course](https://huggingface.co/learn/smol-course/en/unit0/1): the gentlest SFT and LoRA path in TRL for readers who need a library-first on-ramp (7.2, 7.6).
- [PEFT documentation](https://huggingface.co/docs/peft/index), its [LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora) and [quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization): the configuration reference and oracle for 7.4 to 7.6.
- [FSDP-QLoRA](https://www.answer.ai/posts/2024-03-06-fsdp-qlora.html) (Answer.AI): the engineering account of making quantized frozen weights shard; 7.6 and the memory story of 7.5.
- [Hugging Face chat templating](https://huggingface.co/docs/transformers/chat_templating) and the [alignment handbook](https://github.com/huggingface/alignment-handbook): the serialization contract of 7.2 and recipes as configuration files for 7.6.
- [Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA](https://huggingface.co/blog/4bit-transformers-bitsandbytes): the practitioner's account of NF4 and double quantization for 7.5.
- [torchtune](https://github.com/pytorch/torchtune): readable single-device and distributed recipes; its README states it is no longer actively maintained (checked 2026-10-28), so it is cited as a frozen, pinned reference.
- [Tinker](https://thinkingmachines.ai/tinker/) (Thinking Machines): a hosted trainer for models larger than a node, cited in 7.6 and not run.
- [Stanford CS336](https://cs336.stanford.edu/) with [assignment 5](https://github.com/stanford-cs336/assignment5-alignment), [CS224N Winter 2026](https://web.stanford.edu/class/cs224n/) and [CMU 11-711 Spring 2026](https://cmu-l3.github.io/anlp-spring2026): the SFT assignment pattern and the fine-tuning and PEFT lectures this chapter serves.
**Further Reading:** none.
-->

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

- The [Hugging Face smol course](https://huggingface.co/learn/smol-course/en/unit0/1) is the gentlest SFT and LoRA path in TRL for a library-first reader; read it beside [Full Fine-Tuning](#sec_lm_full_finetuning) and [Supervised Instruction Tuning](#sec_lm_sft).
- [Hugging Face chat templating](https://huggingface.co/docs/transformers/chat_templating) documents the serialization contract of [Supervised Instruction Tuning](#sec_lm_sft), and the [alignment handbook](https://github.com/huggingface/alignment-handbook) shows recipes as configuration files for [Fine-Tuning at Scale and Toolchains](#sec_lm_ft_multi_gpu).

**Adapters and quantized fine-tuning**

- The [PEFT documentation](https://huggingface.co/docs/peft/index), its [LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora) and its [quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization) are the configuration reference and oracle for [Low-Rank Adaptation](#sec_lm_lora) through [Fine-Tuning at Scale and Toolchains](#sec_lm_ft_multi_gpu).
- [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) gives the experimental protocol for comparing adapters with full fine-tuning, and [Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms) gives rank, alpha and seed-variance experiments; both accompany [Low-Rank Adaptation](#sec_lm_lora).
- [Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA](https://huggingface.co/blog/4bit-transformers-bitsandbytes) is the practitioner's account of NF4 and double quantization, and [FSDP-QLoRA](https://www.answer.ai/posts/2024-03-06-fsdp-qlora.html) the engineering account of sharding quantized frozen weights; read them with [Quantized Fine-Tuning](#sec_lm_qlora) and [Fine-Tuning at Scale and Toolchains](#sec_lm_ft_multi_gpu).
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
whether every weight must move at all to the low-rank adapters of 7.4.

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
| bf16 weights, fp32 master and fp32 gradient accumulator | 2 | 2 | 4 | 8 | 20 |
| pure bf16 | 2 | 2 | 0 | 4 | 8 |
| bf16 weights, fp32 master, 8-bit optimizer | 2 | 2 | 4 | 2 | 10 |

The fp32 row is the classic ledger of [Memory and Precision](19_chapter_computational-performance.md#sec_memory_precision);
the bf16 rows are the ones that fit a smaller card. Qwen3-1.7B's
$1{,}720{,}574{,}976$ parameters at 16 bytes are 27.5 GB before any activation,
which leaves about 13 GB of a 40 GB card for activations and for the logits
term; Qwen3-0.6B's $596{,}049{,}920$ parameters at the same rate are 9.5 GB;
Qwen3-8B's $8{,}190{,}735{,}360$ parameters are 131 GB and fit no single card.
The 8-bit AdamW arm of `bitsandbytes.optim.AdamW8bit` lowers the two moments to
two bytes in total, about 10 bytes per parameter, and brings 1.7B to 17.2 GB.
The `d2l.ft_memory` function returns the ledger for any shape and scheme, with
arguments for sharding and quantization reserved for 6.2 and 7.5 and with its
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
measured in [Evaluation Suites, Judges and Error Bars](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites);
replacing part of its weights on one task can lower its score on the evaluation
suite. The notebook measures a retention delta: the base model's suite score
minus the fine-tuned model's, paired over the same evaluation items with a
confidence interval from `d2l.paired_bootstrap`. A delta whose interval contains
zero is reported as no change, not as a small loss. The expectation is that
unfreezing more blocks moves the model further from the base, so forgetting
grows with the trainable fraction while task accuracy grows with it too; the
experiment measures where the two curves cross. Replaying the base model's own
text beside the task data is the standard remedy, and 7.7 measures how much
replay restores the suite at what cost in task accuracy.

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
  $\mathrm{ulp}(w) = 2^{\lfloor \log\_2 |w| \rfloor - 7}$, so a pure-bf16 run at
  $\eta = 10^{-5}$ cannot move weights above about $2.6 \times 10^{-3}$; the
  fp32 master copy or stochastic rounding removes the threshold.
- Forgetting is the paired retention delta on the evaluation suite; it grows
  with the trainable fraction, and replay is the remedy measured in 7.7.
- The notebook verifies the ledger within 3%, the chunked loss, pooling masks,
  freezing names and the `Trainer` alignment, and tests accuracy, memory and
  retention over unfreezing depth and data size.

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
   bridge to [Merging and Retaining Capabilities](#sec_lm_merging).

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
[Instruction Data](#sec_lm_instruction_data).

### The Template as Part of the Model <a id="sft-template" name="sft-template"></a>

The part's serializer is `d2l_chatml_v1` and the function `d2l.render_chat`,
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
after `<|im_end|>` is supervised, the model learns to emit it and continue
rather than stop; if neither the newline nor `<|im_end|>` is supervised, the
model never learns to end a turn and does not stop. Supervising the role header
teaches the model to write `<|im_start|>user`, which is not its turn. A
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
computed before the first backward pass and all-reduced under DDP, and divides
the summed token losses by it. The per-sequence alternative — averaging each
sequence's mean loss — is a different objective with its own weighting of long
and short answers; the notebook checks `sft_loss(num_items=N)` against the
gradient of $L$ to $10^{-6}$ in fp32 and prints the naive version's ratio.

### Packing and the Block-Diagonal Mask <a id="sft-packing" name="sft-packing"></a>

Conversations are short and a training row is long, so several conversations
are packed into one row. `d2l.pack_examples` places conversations, longest
first when using best-fit-decreasing, into a row of fixed length;
`d2l.block_causal_mask` builds the attention mask that allows attention within
a conversation only and blocks it across conversation boundaries. The
conventions are those of 4.1: document ids and position ids, with the mask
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

- `d2l_chatml_v1` and `d2l.render_chat` are the only serializer: roles as
  `<|im_start|>{role}\n{content}<|im_end|>\n`, generation prompt
  `<|im_start|>assistant\n`, no think block; `<|im_end|>` (151645) is
  end-of-turn, `<|endoftext|>` (151643) padding and packing, and the stop ids
  live in `generation_config.json`.
- Completion-only masks supervise the assistant's content and the closing
  `<|im_end|>` and nothing else; supervising the trailing newline breaks
  stopping, omitting the end token prevents stopping, and a full-sequence loss
  is a different objective.
- The prefix invariant — the generation-prompt render is an exact prefix of
  the full render — is checked on 200 validation conversations and pinned by
  the 14 fixtures.
- With $K$ micro-batches of $n\_k$ supervised tokens, the intended loss divides
  all token losses by $N = \sum n\_k$, while the mean of means over-weights
  short micro-batches by $N/(K n\_k)$: 5 times and 0.56 times for 10 and 90
  tokens. `d2l.sft_loss` takes `num_items` before the first backward.
- Packing with best-fit-decreasing and a block-diagonal causal mask is exact
  with rotary positions without a position reset; the reset belongs to varlen
  kernels and padding-free paths. An explicit mask blocks cross-document
  attention but does not skip its arithmetic.
- The notebook runs four variants on Qwen3-0.6B-Base and `lm-sft-mix-v0`:
  template C is worse than A, missing end-of-turn supervision D lowers the stop
  rate, and full-sequence loss B against A is reported with an interval and no
  direction.
- Assignment A7 part 1 lives at the end of the section, and the under-trained
  special-token embeddings are a measured risk with a stated fallback.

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
`d2l.llm_rating` turns the scorer's next-token distribution into an expected
rating by summing the probabilities of the digit tokens weighted by their
values. The expected rating lies in $[1, 5]$ and is checked to be invariant to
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
$\rho \le 0.7$, and measures false positives on the Chapter 1 development
split. An $n$-gram filter is a useful door, not a guarantee against
paraphrase; the funnel figure shows what each stage removes.

<!-- Figure slot: fig_lm_ngram_detect: detection probability against preservation rate. -->

### Magpie and Model-Written Data <a id="instr-magpie" name="instr-magpie"></a>

Magpie's construction is one prompt: start a conversation with the assistant
template and the user header, and let the generator continue. The generator
writes a plausible user instruction and then its answer; `d2l.magpie_sample`
collects pairs this way from Qwen3-1.7B, and every pair is decontaminated like
the human data. Training on a model's own outputs narrows the distribution —
the collapse of 3.5 — so generated data is an optional arm M here, not the
pool, and the generator's revision and sampling parameters are stored with the
rows. The style and errors of Qwen3-1.7B are what Magpie transfers; the
evaluation must show whether they help on instruction following, and the judge
that helps decide is not the generator.

### What the Notebook Measures <a id="instr-notebook" name="instr-notebook"></a>

The notebook asks whether, at an equal supervised-token budget, a curated
5,000-example subset beats a random one, and how much of the gap length
explains. The student is Qwen3-0.6B-Base with the 7.2 recipe; the 80,000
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
pieces are `d2l.near_dedup` (3.3), `d2l.embed_texts` (2.3) or the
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
- `d2l.llm_rating` gives an expected rating in $[1, 5]$ from digit-token
  probabilities; quality times complexity ranks examples, and farthest-first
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

## Low-Rank Adaptation <a id="sec_lm_lora" name="sec_lm_lora"></a>

Take one weight delta from the full fine-tuning of 7.1 and look at its singular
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
[Quantized Fine-Tuning](#sec_lm_qlora).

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
the reference policy of Chapter 8 at no extra memory: the reference is the same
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
in 7.1; a delta that is small relative to the large weights of a projection can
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
lands inside 7.1's interval; attention-only underperforms at matched
parameters; under $\alpha / r$ the best learning rate varies by less than a
factor of two across ranks and the first 50 steps nearly coincide; and at the
fixed rate $\alpha / r$ stops improving as rank grows while $\alpha / \sqrt{r}$
keeps improving over part of the range or diverges at rank 64, whichever the
run shows. Differences count only above twice the across-seed standard
deviation, and the notebook prints "agrees" or "disagrees" against each
source's claim. The reused pieces are `d2l.sft_train`, `d2l.render_chat`,
`d2l.ft_memory` (which gains `lora_r` and `lora_targets`) and
`d2l.load_qwen3`. A 150-step rank-8 adapter on the book's checkpoint is
committed as `lm-lora-r1-demo` for 13.9 (serving many adapters). The T1 slot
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

## Quantized Fine-Tuning <a id="sec_lm_qlora" name="sec_lm_qlora"></a>

Qwen3-8B in bf16 is 16.4 GB of weights, more than a 15 GiB slot before a
single activation, and under [Low-Rank Adaptation](#sec_lm_lora) those weights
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
learning rate chosen in 7.4: bf16 LoRA, QLoRA NF4 with double quantization, the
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
from 4.3 for the MXFP4-like row of the storage table, and `d2l.Benchmark` with
`d2l.chip_specs` for the dequantization-cost cell. If no bitsandbytes wheel
resolves against the pinned torch, the oracle and the paged-optimizer demo are
skipped and torchao stays as the oracle. The layout of `QTensor` is the
contract that Chapters 11 and 12 read; a chapter needing another nibble order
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

## Fine-Tuning at Scale and Toolchains <a id="sec_lm_ft_multi_gpu" name="sec_lm_ft_multi_gpu"></a>

A 27B model is 54 GB of bf16 weights. Sharded over eight 40 GB cards, LoRA
fits with room to spare and full fine-tuning does not fit at all, and a ledger
says so before any GPU is rented. The reader derived ZeRO-3's bytes per rank in
advanced data parallel training and ran FSDP in
[Sharded Data Parallelism at Scale](24_chapter_lm-06-parallelism.md#sec_lm_fsdp);
here the state being sharded is the frozen weights, the quantized codes of
[Quantized Fine-Tuning](#sec_lm_qlora) and the adapters, not a dense training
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
[Expert Parallelism](24_chapter_lm-06-parallelism.md#sec_lm_expert_parallel):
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
with 6.6's dispatch model gives the per-step communication. The result is a
table, not a run.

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
toolchain cells: the 7.4 recipe in PEFT with TRL (defaults, then aligned) and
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
host RAM out of band. The reused pieces are `d2l.launch` (6.1),
`d2l.fsdp_wrap` and `d2l.fsdp_train_step` (6.2), `d2l.flops_per_token` and
`d2l.mfu` (4.2, with MFU labelled "matmul-only" because the delta-rule kernels
are invisible to the FLOP counter), `d2l.chip_specs` (5.1) and
`d2l.safetensors_header` (1.1).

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
7.1. And averaging LoRA factors separately is not a merge of their products:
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
[Quantized Fine-Tuning](#sec_lm_qlora) showed: merge in bf16 first.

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
pieces are `d2l.lora_state_dict` and `d2l.merge_lora` (7.4),
`d2l.score_choices`, `d2l.EvalSuite`, `d2l.paired_bootstrap` and
`d2l.load_reference_model` for the ancestry demo; the exercise uses
`d2l.book_corpus`, `d2l.book_qa`, `d2l.BookRetriever` and `d2l.rag_judge`.

<!-- Figure slot: fig_lm_merge_additivity: two task vectors as sparse bars with their sign conflicts and the trimmed, elected result. -->
<!-- Figure slot: fig_lm_merge_pareto: task A accuracy against task B accuracy for every variant, marker size the suite score, the interpolation curves drawn. -->
<!-- Figure slot: fig_lm_merge_ancestry: loss along the interpolation for same and different ancestry. -->

### Summary <a id="summary-7" name="summary-7"></a>

- A task vector is $\tau = \theta\_{\text{ft}} - \theta\_0$; task arithmetic is
  $\theta\_0 + \sum\_t \lambda\_t \tau\_t$, exact for one task at
  $\lambda = 1$ and approximate for several, with the deviation measured as a
  linearization residual.
- Different ancestry or tokenizer cannot be merged, and a loss barrier appears
  along the interpolation between unrelated models; merging is done in fp32 and
  the factors of two LoRA adapters are never averaged separately.
- TIES trims to a density, elects a sign by magnitude mass and averages the
  agreeing entries; DARE drops entries with probability $p$ and rescales by
  $1/(1-p)$, unbiased with variance $\tau^2 p/(1-p)$ and layer-output variance
  $(p/(1-p)) \sum\_i x\_i^2 \tau\_i^2$: at $p = 0.9$ entries scale by 10 and
  variance by 9.
- SLERP interpolates on the sphere but reduces to averaging for fine-tunes of
  one base, where the angle is tiny.
- Soups average checkpoints of one basin; interpolation toward the base is a
  retention dial; replay mixes 10 to 30% general data and reduces forgetting
  on the suite at a small task cost.
- Concatenating LoRA factors is the exact composition (rank $\sum\_i r\_i$);
  averaging $A$ and $B$ separately is not; merging into a quantized base is
  lossy.
- The notebook compares task arithmetic, TIES, DARE, SLERP, soups, joint
  training and replay on two cached adapters, with suite scores and paired
  intervals, and reports a merge worse than both singles plainly.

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
