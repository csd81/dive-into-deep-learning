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
([Frozen Parameters](10_builders-guide.md#subsec_freezing)):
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
whether every weight must move at all to the low-rank adapters of
[Section 24.4](#sec_lm_lora).

### Unfreezing Depth and Layer-Wise Learning Rates <a id="ft-unfreezing" name="ft-unfreezing"></a>

A model has $L$ blocks; `d2l.freeze_until(model, trainable_blocks=k)` sets
`requires_grad` to false on every parameter except those of the last $k$ blocks
and the new task head. Two implementation details are part of the definition.
First, the tied embedding and output head are one tensor: freezing the embedding
also freezes the head, and an untied model is needed if the head is to move
while the embedding stays put. Second, the optimizer holds no state for a frozen
parameter; the ledger below charges optimizer moments only to the trainable
parameters.

The layers that do move need not share one learning rate. A common choice
decays the rate with depth: block $i$ of $L$, counting from the input, trains at

$$\eta\_i = \eta \cdot \gamma^{L - 1 - i},$$

so the last block and the head see $\eta$ while earlier blocks see a fraction
$\gamma$ of the rate of the block after them. Norm scales and biases keep
$\gamma = 1$ because a small multiplicative factor on a scale parameter is not
a displacement of a feature. The geometric schedule is a smooth version of
gradual unfreezing: early layers hold general features, late layers hold the
features closest to the labels, and a lower rate moves the early layers less.
The notebook keeps the schedule as a list of parameter groups from
`d2l.layerwise_lr_groups`.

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
padding and returns $C$ logits. The index of the last non-pad token must come
from the attention mask, never from position $-1$: with left padding the last
position is padding, and a model that indexes $-1$ reads a pad vector as the
sentence. The loss is cross-entropy over the labelled messages, and the head's
learning rate is set ten times the backbone's in the experiments.

The second asks the model to write the answer. The message is rendered into a
prompt with the candidate label words, the model's next-token distribution is
restricted to those words, and the class with the largest probability is the
prediction — the constrained choice of `d2l.score_choices` from the evaluation
chapter. The label mass (probability on all label words) says whether the
choice is a real preference or only the least unlikely word. Generative
answering needs no new head but can fail to produce a valid label at all; the
output-validity rate — the fraction of generated answers that parse to one of
the classes — is reported beside its accuracy, and the arm is disadvantaged
when the labels are not words the model would naturally write.

Which wins depends on how much labelled data there is. With very few examples
the generative arm uses the pretrained model's prior over label words and often
leads; as the labelled set grows the discriminative head learns from every
example and the two meet. The notebook tests the two arms at
$n \in \\{64, 256, 1{,}024, 9{,}000\\}$ labels on the same backbone and reports
the paired difference, with "within noise" printed when its interval contains
zero.

### The Memory Ledger <a id="ft-ledger" name="ft-ledger"></a>

The static memory of a training step is the sum of what must be held per
parameter, plus activations and logits. Write $P$ for the number of parameters
with tied tensors counted once, $b\_w$ and $b\_g$ for the bytes per parameter of
the weight and its gradient, $b\_m$ for the fp32 master copy when the weight is
kept in low precision, and $s b\_s$ for the optimizer state (two moments of
$b\_s$ bytes each for AdamW). The static term is

$$M\_{\text{static}} = P\left(b\_w + b\_g + b\_m + s b\_s\right),$$

and the memory of a step adds the saved activations and the logits term of the
largest micro-batch the loss is computed on. The precision conventions are the
rows of the table below.

| scheme | $b\_w$ | $b\_g$ | $b\_m$ | $s b\_s$ | bytes per parameter |
|---|---|---|---|---|---|
| fp32 | 4 | 4 | 0 | 8 | 16 |
| bf16 weights, fp32 master | 2 | 2 | 4 | 8 | 16 |
| bf16 weights, fp32 master and fp32 gradient accumulator | 2 | 6 | 4 | 8 | 20 |
| pure bf16 | 2 | 2 | 0 | 4 | 8 |
| bf16 weights, fp32 master, 8-bit optimizer | 2 | 2 | 4 | 2 | 10 |

The gradient-accumulator row keeps the bf16 gradient (2 bytes) and an fp32
accumulator (4 bytes), so $b\_g = 6$ and the columns sum to 20. The fp32 row is
the classic ledger of [Section 13.4](05_computational-performance.md#sec_memory_precision);
the bf16 rows fit a smaller card. Qwen3-1.7B's $1{,}720{,}574{,}976$ parameters
at 16 bytes are 27.5 GB before any activation, leaving about 13 GB of a 40 GB
card for activations and logits; Qwen3-0.6B's $596{,}049{,}920$ parameters are
9.5 GB; Qwen3-8B's $8{,}190{,}735{,}360$ parameters are 131 GB and fit no single
card. The 8-bit AdamW arm of `bitsandbytes.optim.AdamW8bit` lowers the two
moments to two bytes in total, about 10 bytes per parameter, bringing 1.7B to
17.2 GB. `d2l.ft_memory` returns the ledger for any shape and scheme, with
arguments for sharding and quantization reserved for
[Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp)
and [Section 24.5](#sec_lm_qlora).

The logits term often surprises. For a micro-batch of $b s$ tokens and
vocabulary $V = 151{,}936$, the logits are $b s V$ numbers; at 4,096 tokens the
logits and their gradient need about 6.2 GB, and Qwen3-1.7B's static state leaves
no room for them beside the weights on a 40 GB card. Computing the loss in
chunks with `d2l.chunked_lm_loss` reduces the live logits to one chunk at a time
and is a condition for the headline run to fit, not an optimization. The
notebook checks `d2l.chunked_lm_loss` against
`F.cross_entropy(reduction='sum')` to $10^{-6}$ relative on three chunk sizes,
and compares the ledger's static count with `max_memory_allocated` within 3%.

### bf16 Absorption <a id="ft-absorption" name="ft-absorption"></a>

Storing weights in bf16 saves the master copy's bytes but loses some updates. A
bf16 number has seven explicit mantissa bits, so the spacing between neighbouring
weights near magnitude $|w|$ is

$$\mathrm{ulp}(w) = 2^{\lfloor \log\_2 |w| \rfloor - 7}.$$

An addition changes a bf16 weight only if its magnitude is at least half that
spacing; a smaller update is rounded back and the weight is frozen by the format
rather than by `requires_grad=False`. With an Adam-sized update
$|\Delta| \approx \eta$, the condition $|\Delta| \ge \frac{1}{2}\mathrm{ulp}(w)$
gives $|w| < 256 \eta$ as a sufficient condition and $|w| < 512 \eta$ as a
necessary one. At $\eta = 10^{-5}$ the thresholds are $2.6 \times 10^{-3}$ and
$5.1 \times 10^{-3}$: a pure-bf16 run at that rate cannot move the larger
weights at all, which is why its loss stalls after the first steps. The fp32
master copy costs four bytes per parameter and removes the threshold; the
alternative is stochastic rounding, which chooses the upper representable value
with probability equal to the fractional part, matching the update in
expectation at the price of noise. The notebook measures the changed fraction of
a real projection's weights against the prediction within one percentage point,
and shows stochastic rounding's mean matching $\Delta$.

### Forgetting and Retention <a id="ft-forgetting" name="ft-forgetting"></a>

Fine-tuning is not free even when it fits. The model came with capabilities
measured in [Section 18.5](02_pretrained.md#sec_lm_eval_suites); replacing part
of its weights on one task can lower its score on the evaluation suite. The
notebook measures a retention delta: the base model's suite score minus the
fine-tuned model's, paired over the same evaluation items with a confidence
interval from `d2l.paired_bootstrap`. A delta whose interval contains zero is
reported as no change, not as a small loss. The expectation is that unfreezing
more blocks moves the model further from the base, so forgetting grows with the
trainable fraction while task accuracy grows with it too; the experiment
measures where the two curves cross. Replaying the base model's own text beside
the task data is the standard remedy, and [Section 24.7](#sec_lm_merging)
measures how much replay restores the suite at what cost in task accuracy.

### What Fine-Tuning Changes <a id="ft-why-finetune" name="ft-why-finetune"></a>

Fine-tuning continues pretrained training on task data with a supervised loss.
Three things can change. The **format** changes: the model learns to follow an
instruction, emit a template, stop at an end-of-turn marker, or answer in one
word instead of continuing the text. The **task mapping** changes: the existing
representation is mapped to labels, either by a new head on frozen features or
by moving the features toward the labels. The **knowledge** may change: training
on in-domain text can add facts the base model lacks, though with a few thousand
labelled examples the change is usually smaller than the practitioner hopes.
[Section 24.2](#sec_lm_sft) targets format and mapping,
[Section 24.3](#sec_lm_instruction_data) asks which examples teach which, and
[Section 24.4](#sec_lm_lora) and [Section 24.5](#sec_lm_qlora) restrict where
the mapping can move.

The **frozen-feature baseline** is the reference point. A linear probe — frozen
features with a linear head — measures how much of the task is already linearly
readable from the pretrained representation; the gap between the linear probe
and the fully fine-tuned model is the part of the task that needs the features to
move. The gap is small when the task is close to the pretraining distribution
(topic, sentiment, well-formed intent classification) and large when the task
needs a computation the pretrained features do not represent (a new output
format, unfamiliar domain terms, structured prediction). The notebook's arms
— {all, top 14, top 4, head only} blocks — trace the gap.

The **objective** is empirical risk on labelled pairs: the model is given the
input and a loss is computed on the target. Classification uses cross entropy on
the $C$ class logits; instruction tuning uses token-level cross entropy on
completion tokens with a mask over the prompt. Both are a per-example loss the
optimizer descends on the training set, with generalization error estimated on a
held-out split. A classifier maps every example to one of $C$ classes and needs
enough examples per class; a generative model spreads supervision over every
completion token and needs fewer examples to learn the format but more to learn
specific content.

**When fine-tuning is the right tool** has three answers: when prompting,
few-shot examples and retrieval already recover the answer and the remaining
error is a task-mapping error the features can fix; when the output format must
be exact for a downstream parser; and when the latency budget cannot afford a
long prompt (a smaller fine-tuned model replaces a larger prompted one). The
opposite cases: a one-off classification with ten labelled examples is better
served by a prompt with examples and a linear probe; a task whose knowledge
changes weekly is better served by retrieval than by fine-tuning, because the
weights are stale as soon as the next document arrives; noisy labels are a case
where fine-tuning fits the noise, and the train-time gain can be real while the
test-time gain is zero.

Two costs are measured on the same axes. The **memory** cost is the static
training state of Section 24.1's ledger. The **forgetting** cost is the loss of
the base model's abilities on the evaluation suite. Both grow with unfreezing
depth: deeper arms raise task accuracy and forgetting and lower the memory saved
by freezing; the section's claim is that the trade-off is monotone over the arms
the notebook runs.

The **data distribution** is the remaining lever. Fine-tuning on the same
distribution as the test set is an i.i.d. supervised problem; fine-tuning on a
narrow distribution and testing on a broad one is a covariate shift the model may
not bridge. The notebook splits by message, not by class; a class that appears
only in training is counted in the training loss and not in test accuracy, and
the per-class accuracy table is reported so a pooled accuracy cannot hide a class
the model lost.

### Unfreezing Depth in Detail <a id="ft-depth-detail" name="ft-depth-detail"></a>

Qwen3-1.7B: 28 blocks, hidden 2,048, 16 heads with 8 KV heads, intermediate
6,144, vocabulary 151,936; a block has ~50.3M parameters (attention 12.6M, gated
MLP 37.7M), so blocks hold ~1.4B of 1.72B. Arms: top-4 201M (11.7%), top-14
705M (41%), head-only 157,773. Static memory: fully unfrozen 27.5 GB; top-4
frozen 1.519B in bf16 (3.04 GB) + 201M trainable at 16 bytes (3.22 GB) = 6.3 GB;
top-14 13.3 GB; head-only 3.44 GB + a few MB. Freezing saves the 14 bytes of
gradient/master/optimizer, not the frozen bf16 bytes. The schedule
$\eta\_i = \eta\gamma^{L-1-i}$ discounts early blocks ($2^{-27}\approx7.5\times10^{-9}$
at $\gamma=0.5$, 0.0024 at 0.8, 0.058 at 0.9); norms/biases keep $\gamma=1$.
Gradual unfreezing is the discrete version. Frozen blocks still run a forward
pass and pass gradients to earlier inputs, so time saved is the backward's share
of trainable blocks, not the parameter fraction.

### The Task Head in Detail <a id="ft-head-detail" name="ft-head-detail"></a>

The head is a linear map from the last non-pad token's hidden state to $C$
logits. The index comes from the attention mask (left padding makes position −1
a pad); last-position pooling is used because a causal model's last position has
seen the whole message. Parameters: $2{,}048\times77+77=157{,}773$. Loss is
cross-entropy averaged over the micro-batch; label smoothing is optional;
head learning rate is ten times the backbone's. With the head-only arm the
task is a linear probe. Initialization is small random or zero; calibration is
measured by `d2l.ece` with temperature scaling fitted on validation. Report
per-class recall, macro-F1 and confusion off-diagonals beside pooled accuracy.
Data sizes: $n=64$ gives 64 examples over 77 classes, $n=1{,}024$ about 13 per
class (crossing point), $n=9{,}000$ about 117 per class.

### Generative Answering in Detail <a id="ft-gen-detail" name="ft-gen-detail"></a>

The arm scores next-token probabilities over candidate label words with
`d2l.score_choices` and takes the argmax. Reported: prediction; label mass (sum
of label-word probabilities); validity rate of free generation (fraction of
outputs parsing to a class). Multi-token labels are scored as products of token
probabilities with length-normalization variants; leading spaces matter, and
candidate order is fixed and reported. The prior is available at zero labels,
so the arm often leads at $n=64$; the head's supervised signal grows with $n$,
the two meet near $n=1{,}024$, and the head leads beyond. Accuracy by
label-mass decile is the calibration diagnostic; low-mass messages are routed
to a human. The scored variant cannot be invalid; validity applies to free
generation reported beside scored accuracy.

### The Memory Ledger in Detail <a id="ft-ledger-detail" name="ft-ledger-detail"></a>

Columns: $b\_w$ 4 (fp32) or 2 (bf16); $b\_g$ 4 fp32, 2 bf16, 6 with an fp32
accumulator; $b\_m$ 4 for a bf16 weight's fp32 master; $s b\_s$ 8 fp32, 4 pure
bf16, 2 for 8-bit AdamW. Tied embedding/head tensors count once (311M
parameters, 4.98 GB at 16 bytes for 1.7B), and freezing a tied embedding freezes
the head. Frozen parameters are charged weight bytes only. Activations are
measured as the gap between static ledger and `max_memory_allocated` (checked
within 3%). The logits term is $2 b s V$ bytes plus the cross-entropy's saved
copy — about 6.2 GB at 4,096 tokens — and `d2l.chunked_lm_loss` reduces live
logits to one chunk, checked against full cross entropy to $10^{-6}$ relative.
Uses: predict fit before a run, detect leaks during, compare arms after.

### Logits, Chunking and the Loss Computation <a id="ft-logits-chunking" name="ft-logits-chunking"></a>

The language-modeling loss is a softmax over the vocabulary for every position,
and the logits tensor is the largest live tensor of the step. The full loss over
$b s$ positions computes $b s V$ logits, normalizes them, and takes the cross
entropy against next-token labels; the gradient flows through the softmax into
the hidden states and back through the model. The unchunked computation is the
reference: `F.cross_entropy` with `reduction='sum'` over the shifted labels. Its
memory is the logits plus the softmax's saved intermediate, the reason for the
6.2 GB number at 4,096 tokens.

**Chunking** splits the $b s$ positions into chunks, computes the logits and loss
for one chunk at a time, accumulates the loss sum and the gradient into the
hidden states, and frees the chunk's logits before the next chunk. The result is
the same loss and gradient — a sum over positions does not depend on order — with
live logits reduced from $b s V$ entries to `chunk` times $V$. The notebook
checks the relative difference against the unchunked loss below $10^{-6}$, and
sweeps chunk sizes showing memory falls while step time rises slightly. The
chunked loss is what the fully unfrozen arm runs with; the top-4 arm fits
without it but uses it for comparable step timing.

The **shift** is the other detail: logits at position $t$ predict token $t + 1$,
so labels are the input tokens shifted by one and the last position's logits
have no label. A label mask restricts the loss to supervised positions — class
logits over the whole example for classification; completion tokens only for
instruction tuning of [Section 24.2](#sec_lm_sft). A mask off by one position
trains the model to predict the last prompt token, a bug the notebook's
one-example hand check catches.

The **numerics** are the same as unchunked: subtract the row maximum, sum the
exponentials, take the log — the log-sum-exp trick — and the chunk boundary does
not change the result because each position's softmax is independent. The
notebook compares the float32 chunked result against a float64 small-batch
computation and reports the maximum absolute difference per chunk size.

The **throughput** trade: the chunked loop runs the logits projection once per
chunk, and small chunks under-use the GPU's matrix units, so the memory saving
is bought with a modest slowdown. The notebook reports step time and peak memory
for two or three chunk sizes; the configured chunk size is the point where memory
fits with the least slowdown. On small models the logits term is not binding and
chunking shows no gain.

### bf16 Arithmetic, the Master Copy and Stochastic Rounding <a id="ft-bf16-math" name="ft-bf16-math"></a>

The formats differ in where they put the bits: fp32 has 1 sign, 8 exponent and
23 mantissa bits; bf16 has 1 sign, 8 exponent and 7 mantissa bits; fp16 has 1
sign, 5 exponent and 10 mantissa bits. bf16 keeps fp32's range and loses
precision; fp16 keeps more precision and loses range. bf16 is the chapter's
default because range is what breaks in fp16 and the eight exponent bits make
conversion a truncation of the mantissa rather than a rescaling.

The **spacing** near a magnitude is
$\mathrm{ulp}(w) = 2^{\lfloor \log\_2 |w| \rfloor - 7}$: seven mantissa bits
give 128 steps per power of two. Near $|w| = 1$ the spacing is $2^{-7} \approx 0.0078$; near $0.001$ it is $2^{-17} \approx 7.6 \times 10^{-6}$; near $0.01$ it
is $2^{-14} \approx 6.1 \times 10^{-5}$. An update changes the weight only if
$|\Delta| \ge \frac{1}{2}\mathrm{ulp}(w)$. With $|\Delta| \approx \eta$ the
weight can change when $|w| < 256\eta$ (sufficient) and cannot when
$|w| \ge 512\eta$ (necessary). At $\eta = 10^{-5}$ the bounds are
$2.56 \times 10^{-3}$ and $5.12 \times 10^{-3}$; a pure-bf16 run at that rate
cannot move weights above about 0.005, and the loss stalls after the first steps.

The **fp32 master copy** costs four bytes per parameter. The weight is stored in
bf16 for forward and backward, but the update is applied to an fp32 master: the
optimizer state and update live in fp32, and the master is rounded back to bf16
once per step. The rounding error is a relative $2^{-8}$ per step, small enough
that the accumulated update is not absorbed. The price is 16 bytes per parameter
instead of 12.

**Stochastic rounding** keeps the 12-byte ledger. A deterministic round maps an
update to the nearer representable value, and absorbed updates round back;
stochastic rounding chooses the upper representable value with probability equal
to the fractional part. Its expectation is the exact update,
$\mathbb{E}[\mathrm{SR}(x)] = x$, so over many steps the average trajectory is
the fp32 one; the price is noise added to gradient noise. The notebook shows the
changed fraction of a real projection's weights against the absorption
prediction within one percentage point and stochastic rounding's mean matching
the update.

The **check's construction** matters: the changed fraction is measured on a real
projection after a step, comparing before and after bf16 weights, and the
prediction is the fraction of weights below $256\eta$ (sufficient bound) or
between the thresholds (ambiguous band). A measured fraction far from the
prediction means the optimizer's update is not the assumed $\eta$-sized Adam
update — for example a weight-decay term adds to it — and the check catches that.

### Forgetting, Replay and Retention in Detail <a id="ft-forgetting-detail" name="ft-forgetting-detail"></a>

The retention delta is base suite score minus fine-tuned score, paired by
evaluation item with `d2l.paired_bootstrap`; an interval containing zero is no
change. Task accuracy and suite score move in opposite directions with
unfreezing depth, and non-monotone points are reported. The mechanism is the
task gradient displacing general features; early blocks hold general features,
late blocks task-specific ones. Learning rate and epochs also move the
retention. Replay mixes base-generated text into task data; the replay fraction
is the share of training tokens that are replay. Weight-space L2 and KL-to-base
regularizers share the same trade. Pitfalls: leaked suite items, noisy suites,
or a base scored with a different template/precision are not comparable; both
models use the same template, decoding settings and items.

### Worked Cases: Ledger, Absorption and Depth by Numbers <a id="ft-worked" name="ft-worked"></a>

**The ledger's base cases.** Qwen3-0.6B's 596,049,920 parameters at 16 bytes are
9.54 GB; Qwen3-1.7B's 1,720,574,976 parameters at 16 bytes are 27.53 GB;
Qwen3-8B's 8,190,735,360 parameters at 16 bytes are 131.05 GB. In the 8-bit
AdamW row, 1.7B at 10 bytes is 17.21 GB and 0.6B is 5.96 GB. In pure bf16 (8
bytes), 1.7B is 13.76 GB.

**The depth arms.** Each block is about 50.3 million parameters: attention
projections $4.19 + 2.10 + 2.10 + 4.19 = 12.58$ million and the gated MLP
$12.58 \times 3 = 37.75$ million. The top-4 arm is 201.3 million trainable,
11.7 percent of 1.7206 billion; its static memory is 3.04 GB of frozen bf16 plus
3.22 GB of trainable at 16 bytes = 6.26 GB. The top-14 arm is 704.6 million
trainable, 41 percent, and $2.03 + 11.27 = 13.30$ GB. The head-only arm is
3.44 GB frozen plus 157,773 head parameters and 2.5 MB of state.

**The absorption thresholds.** At $\eta = 10^{-5}$, $256\eta = 2.56 \times 10^{-3}$ and $512\eta = 5.12 \times 10^{-3}$; at $\eta = 2 \times 10^{-5}$ they
are $5.12 \times 10^{-3}$ and $1.024 \times 10^{-2}$; at $\eta = 5 \times 10^{-5}$, $1.28 \times 10^{-2}$ and $2.56 \times 10^{-2}$. The ulp at 1 is
0.0078; at 0.1 it is $2^{-11} \approx 4.9 \times 10^{-4}$; at 0.001 it is
$7.6 \times 10^{-6}$. A weight of 0.01 has half-ulp $3.0 \times 10^{-5}$, so an
update of $10^{-5}$ is absorbed at $\eta = 10^{-5}$ and an update of
$5 \times 10^{-5}$ is not.

**The layer-wise rates.** With $L = 28$ and $\gamma = 0.5$ the factor on block 0
is $2^{-27} = 7.45 \times 10^{-9}$; at $\eta = 10^{-3}$ block 0's rate is
$7.45 \times 10^{-12}$. With $\gamma = 0.9$ the factor is $0.9^{27} = 0.058$;
with $\gamma = 0.8$ it is $0.8^{27} = 0.0024$.

**The logits term.** 4,096 positions × 151,936 vocabulary = 622,329,856 entries;
at 4 bytes each the logits are 2.49 GB, and the backward's saved copy plus the
cross-entropy intermediate take the total to about 6.2 GB. The chunked loss holds
one chunk of positions at a time. The absorption check's tolerance is one
percentage point of the changed fraction, and the chunked-loss check's tolerance
is $10^{-6}$ relative on three chunk sizes.

### Evaluation Protocol and Statistics for Fine-Tuning <a id="ft-eval-protocol" name="ft-eval-protocol"></a>

The **data split** is fixed before the arms: 10,003 training messages with 1,003
carved out for validation and 3,080 for test, from the 77-intent banking
classification set (CC-BY-4.0, citation printed). The split is by message and by
problem, not by pair or class: a class that appears only in training is counted
in the training loss and reported as zero recall on the test. **Selection** is on
validation: the learning rate is chosen by the sweep over
$\\{5, 10, 20, 50\\} \times 10^{-6}$ on validation, and the test split is used once
for the reported comparison.

The **arms** are the unfreezing depths {all, top 14, top 4, head only} crossed
with {head, generative} at $n \in \\{64, 256, 1{,}024, 9{,}000\\}$ labels, three
seeds, with the head's learning rate ten times the backbone's. The reduced T1
configuration uses Qwen3-0.6B-Base, two seeds, one epoch at $n = 1{,}024$ and the
arms {all, top 4}. The **training settings** are sequence length 128, micro-batch
32, three epochs, cosine decay with 3 percent warm-up, fp32 master weights.

The **statistics** are paired. The accuracy difference between two arms is
computed per test item — the same 3,080 items for both arms — and the interval is
`d2l.paired_bootstrap` over the items; the retention delta is paired the same
way over the suite's items. Three seeds give the seed spread; an interval that
excludes zero in one seed and straddles zero in another is reported as
inconclusive. The **claim rule** is four fields: a comparison, a metric, an
interval and the three-seed sign.

The **memory claim** is not a sampling claim: the ledger predicts a static number
and the measured `max_memory_allocated` checks it within 3 percent. The
**implementation reference** is Transformers' `Trainer` with `bf16=True`,
`optim='adamw_torch_fused'` and gradient checkpointing for 20 steps; it must
reproduce the from-scratch loop's step-0 loss within $10^{-3}$ relative and its
step-20 weights within bf16 tolerance once accumulation normalization, the master
copy and the default weight decay are aligned. The defaults are a trap: `Trainer`
applies weight decay 0.01 to norms and biases, which the from-scratch recipe does
not; the drift table lists the three sources.

The **checks** bind the implementation: `d2l.ft_memory`'s parameter count equals
`sum(numel)` with tied weights counted once; the chunked loss agrees with full
cross entropy to $10^{-6}$ relative; last-token pooling equals manual indexing on
left- and right-padded batches; `d2l.freeze_until` leaves exactly the expected
parameters trainable and the optimizer holds no state for frozen parameters.

### Related Methods and Contrasts <a id="ft-relations" name="ft-relations"></a>

**Against parameter-efficient fine-tuning.** The adapters of
[Section 24.4](#sec_lm_lora) move only a low-rank delta of each projection: fewer
trainable parameters mean small memory and small forgetting, with accuracy
bounded by the rank's capacity. QLoRA of [Section 24.5](#sec_lm_qlora) adds a
four-bit frozen base dequantized inside the matmul, with adapters trained in
sixteen bits. Full fine-tuning is the upper bound these methods are compared
against.

**Against linear probing.** The head-only arm is a linear probe; the gap to the
fully unfrozen arm is the task's feature-adaptation gap, small on the intent task,
with the top-4 arm near the full arm.

**Against instruction tuning.** [Section 24.2](#sec_lm_sft) changes the objective
from class labels to completion tokens with a prompt mask and the data to
instruction–response pairs. The ledger and absorption argument are the same; the
mask and packing are new. The classification head is a special case of the
generative objective with a one-token target.

**Against RL.** Reward-based training is [Chapter 25](09_rl.md#chap_lm_rl): the
objective is a reward and the data are the policy's own samples. Supervised
fine-tuning is its behaviour-cloning special case, and the forgetting measured
here is the phenomenon the KL term of the RL chapter regularizes.

**Against prompting and retrieval.** A prompt with examples changes no weights
and cannot forget, but cannot recover a task-mapping error the features do not
contain, and its latency is the prompt's length. Fine-tuning is the middle path:
it can change the mapping, and it costs weights and forgetting.

**Against memory-efficient training.** [Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp)
derives the sharded training state that [Section 24.6](#sec_lm_ft_multi_gpu)
runs: ZeRO-3 divides the ledger's columns across ranks, and offload is the same
ledger with state on the CPU.

### Limits of the Evidence <a id="ft-limits" name="ft-limits"></a>

The section's evidence is one model, one task and one suite. **The model:**
Qwen3-1.7B-Base is the headline model, with Qwen3-0.6B-Base for the T1 reduction.
The depth numbers (top-4 block count, 6.3 GB, $2.56 \times 10^{-3}$ threshold)
are Qwen3 numbers; another architecture would have different shares. **The
task:** 77-intent banking classification is well-formed and close to the
pretraining distribution; a task further from it would show a larger
feature-adaptation gap and a different depth curve. **The suite:** the retention
delta is measured on the evaluation suite of
[Section 18.5](02_pretrained.md#sec_lm_eval_suites); a different suite or a
leaked item would give a different delta.

**The statistics:** 3,080 test items and three seeds give intervals on paired
differences; the claim is an interval excluding zero with the sign agreeing
across seeds. The 64-label arm is one seed's worth of noise per class, so the
"generative leads at 64" claim is directional only. The learning-rate sweep is on
validation; re-running it on test gives sharper differences that are not the
section's.

**The tolerances:** the ledger within 3 percent, the chunked loss to $10^{-6}$
relative, the pooling exact, the `Trainer` alignment within $10^{-3}$ relative at
step 0 and bf16 tolerance at step 20. A mismatch beyond tolerance is a bug or a
different configuration.

**The absorption** result assumes an Adam-sized update at the given rate: the
thresholds $256\eta$ and $512\eta$ are bounds for an update of size $\eta$; an
optimizer with a different update distribution shifts them. The **stochastic
rounding** result is about the expectation, not the trajectory: the mean matches
the update, the noise is real, and the section does not claim it beats the master
copy — it is the alternative at the smaller ledger.

The **forgetting** measurement is a paired delta on the suite, not a
decomposition of which capability was lost. A score drop caused by answering in
the fine-tuned format is a format effect, not a knowledge effect; the suite
template is fixed across models and the per-suite breakdown exercise is the first
step of decomposition.

### Open Questions: Full Fine-Tuning <a id="ft-open" name="ft-open"></a>

- **Depth's transfer.** Depth is chosen per task on validation; whether a depth
  that works on intent classification works on structured prediction, code
  generation or long context is untested.
- **Schedule and optimizer states.** Whether a schedule tuned jointly with depth
  beats both, and whether the discount should follow depth or parameter type
  (attention versus MLP), is open.
- **Forgetting decomposition.** Which capability is lost — format, language, a
  specific ability, refusal behaviour — is not resolved by a single suite score;
  per-capability probes would turn the delta into a diagnosis.
- **Replay optimality.** The fraction's dependence on depth, task-data size and
  base model is not characterized; an adaptive schedule is the active version.
- **bf16 at large learning rates.** The absorption threshold rises with the
  learning rate; whether pure bf16 at a carefully chosen rate matches the
  master-copy run without the four bytes, and what the noise does to retention,
  is only touched by the notebook.

### A Checklist for a Fine-Tuning Run <a id="ft-checklist" name="ft-checklist"></a>

1. **Fix the split before the arms.** Split by message, carve validation and
   test, and choose the learning rate on validation only.
2. **State the unfreezing arm.** Which blocks move, which are frozen, and
   whether a tied embedding brings the head; print the trainable count.
3. **Predict memory before the run.** The ledger in bytes per parameter (16 fp32
   or bf16+master, 20 with accumulator, 8 pure bf16, 10 8-bit AdamW), the logits
   term $b s V$, and chunked loss when logits do not fit.
4. **Check bf16 absorption.** Pure bf16 cannot move weights above $256\eta$ to
   $512\eta$; pay for the fp32 master copy or choose the rate by the threshold.
5. **Chunk the loss if logits bind.** Check against full cross entropy to
   $10^{-6}$ relative; pick the largest chunk that fits.
6. **Pick the head with the mask.** Last non-pad token from the attention mask,
   never position −1; test left and right padding; head lr ten times backbone.
7. **Compare head and generative answer at each data size.** Report validity
   rate and label mass; the crossing point is the claim.
8. **Measure forgetting, not only accuracy.** Paired retention delta on the
   suite with the same template on both models.
9. **Align the reference implementation.** `Trainer` defaults differ in weight
   decay and accumulation normalization; list the drift sources.
10. **Report the four fields.** Comparison, metric, interval, seed sign; run the
    audit checks (ledger within 3 percent, chunked loss, pooling, freezing names)
    first.

### What the Section Establishes <a id="ft-closing" name="ft-closing"></a>

The section's exact content is the memory ledger, the bf16 absorption condition
and the depth comparison. Static memory is $P(b\_w+b\_g+b\_m+s b\_s)$ plus
activations and logits: 16 bytes per parameter for fp32 or bf16-with-master, 20
with the fp32 gradient accumulator, 8 for pure bf16, 10 with 8-bit AdamW; 0.6B
is 9.5 GB, 1.7B 27.5 GB, 8B 131 GB, and 1.7B's top-4 arm is 6.3 GB. The logits
term at 4,096 tokens and vocabulary 151,936 is about 6.2 GB, removed by chunked
loss. The absorption condition gives the $256\eta$ and $512\eta$ bounds; at
$\eta=10^{-5}$ pure bf16 cannot move weights above about 0.005, and an fp32
master copy or stochastic rounding removes the threshold. Task accuracy rises
with trainable fraction and retention delta falls; the top-4 arm is the notebook's
favoured point.

The four claims: fully unfrozen gains on task and loses on suite vs top-4 (paired
intervals over 3,080 test items, three seeds); memory and forgetting fall
monotonically with frozen depth; head-only underperforms; generative leads at
$n=64$ and the two meet at $n\ge1{,}024$. The ledger is verified within 3
percent, the chunked loss, pooling masks, freezing names and `Trainer`
alignment before claims. Practical rule: freeze what need not move, keep frozen
weights in the smallest format they tolerate, pay the master copy's four bytes
for trainable parameters, and measure forgetting. The 11.7 percent top-4 share is
Qwen3-1.7B's, not a constant; the portable method is to count tied tensors once,
charge frozen weights two bytes and trainable parameters sixteen, add logits and
activations, and check within three percent.

### An Annotated Example: A Top-4 Fine-Tuning Step by the Numbers <a id="ft-example" name="ft-example"></a>

A single step of the top-4 arm makes the ledger and schedule concrete.
Qwen3-1.7B-Base has its last four blocks and a 77-class head trainable: 201.3
million block parameters plus 157,773 head parameters. The data are 1,024
labelled messages of at most 128 tokens, micro-batch 32, three epochs: 32
micro-batches per epoch and 96 steps per seed. The learning rates are the
backbone's $\eta = 2 \times 10^{-5}$ and the head's $2 \times 10^{-4}$; the
optimizer is AdamW with the fp32 master copy (16 bytes per trainable parameter).

**The ledger for this step.** The frozen 1.519 billion parameters are bf16:
3.04 GB. The trainable 201.3 million at 16 bytes: 3.22 GB. The head's 157,773
parameters at 16 bytes are 2.5 MB. The static total is 6.26 GB. Activations are
the forward's saved tensors for 32 messages of 128 tokens through 28 blocks, and
the output is 32 × 77 logits, a few kilobytes. Because the task is
classification, the vocabulary-sized logits term is absent: this step's logits
are the 77 classes.

**The absorption check.** The trainable weights are spread over magnitudes
between 0.001 and 0.1; their ulp runs from $7.6 \times 10^{-6}$ to
$4.9 \times 10^{-4}$. The backbone's update at $\eta = 2 \times 10^{-5}$ is above
half the ulp at 0.001 ($3.8 \times 10^{-6}$) and below half the ulp at 0.01
($3.0 \times 10^{-5}$): the sufficient bound $256\eta = 5.1 \times 10^{-3}$ says
weights below that move, and weights at 0.01 are in the ambiguous band. The fp32
master copy is what makes the update stick; a pure-bf16 arm at the same rate
would leave weights above $5.1 \times 10^{-3}$ unmoved.

**The layer count.** The forward pass runs all 28 blocks for every arm; the
backward runs only the four trainable blocks' parameter gradients, though the
gradient still flows to the frozen blocks' inputs. The top-4 arm's step time is
therefore the forward's 28 blocks plus a backward over the last four — faster
than the full arm by the backward's share, not by the parameter fraction.

**The head's calibration.** After 96 steps the head's validation logits feed
`d2l.ece`: a validation temperature is fitted and ECE reported before and after,
with accuracy unchanged by temperature (it is monotone in the logits and cannot
change an argmax). The head-only arm has the flattest confidence, the fully
unfrozen arm the most confident; temperature corrects the scale in both.

**The generative arm at 64 labels.** The other arm scores label words with
`d2l.score_choices`: the prompt is the message plus the candidate list, the
next-token distribution is restricted to the 77 label words, and the argmax is
the prediction. With 64 labels the head has 64 examples for 77 classes — most
classes have one or none — and the generative arm's prior is the pretrained
model's; its label mass and validity are the diagnostics. The comparison is at
the same labelled data size, not the same step count, and the crossing point is
the claim.

### Notation for This Section <a id="ft-notation" name="ft-notation"></a>

$P$ is the number of parameters with tied tensors counted once; $b\_w$, $b\_g$,
$b\_m$ are the bytes per parameter of the weight, gradient and master copy;
$s b\_s$ is the optimizer's state (two moments of $b\_s$ bytes); the columns' sum
is the bytes per trainable parameter. $V$ is the vocabulary size (151,936),
$b s$ the micro-batch times sequence length — the number of positions whose
logits are computed — and $L$ the number of blocks (28 for Qwen3-1.7B). $k$ is
the number of trainable blocks in an arm, $\eta$ the backbone learning rate,
$\eta\_i$ the rate of block $i$, and $\gamma$ the layer-wise discount.
$\mathrm{ulp}(w)$ is the bf16 spacing at magnitude $|w|$; $\Delta$ the update;
$n$ is the number of labelled examples in the data-size arms (64, 256, 1,024,
9,000). The committed tables carry the row and the arm in their headers so a
memory or accuracy number is never ambiguous.

### What the Notebook Measures <a id="ft-notebook" name="ft-notebook"></a>

Notebook: Qwen3-1.7B-Base on the 77-intent banking set (10,003 training messages,
1,003 validation, 3,080 test, CC-BY-4.0), sequence length 128, micro-batch 32,
three epochs, cosine decay with 3% warm-up, fp32 master weights, learning rate
swept over $\\{5,10,20,50\\}\times10^{-6}$ on validation; arms are depths {all,
top 14, top 4, head only} × {head, generative} at $n\in\\{64,256,1{,}024,9{,}000\\}$
labels, head lr 10× backbone, three seeds. T1 uses Qwen3-0.6B-Base, two seeds,
one epoch at $n=1{,}024$, arms {all, top 4}. Checks: `ft_memory` parameter count,
chunked loss to $10^{-6}$, last-token pooling on both padding sides,
`freeze_until` names, optimizer state for frozen parameters, and `Trainer`
alignment (step-0 loss $10^{-3}$ relative, 20 steps; `Trainer` weight decay 0.01
on norms/biases is the trap). Four claims: fully unfrozen gains on task/loses
on suite vs top-4; memory and forgetting fall with frozen depth; head-only
underperforms; generative leads at $n=64$, the two meet at $n\ge1{,}024$.

### Summary <a id="summary" name="summary"></a>

- `d2l.freeze_until` leaves only chosen top blocks and task head trainable;
  `d2l.layerwise_lr_groups` gives block $i$ of $L$ rate
  $\eta\gamma^{L-1-i}$; norms and biases take no decay, and freezing a tied
  embedding freezes its head.
- A task head on the last non-pad token uses the attention mask; a generative
  answer scores label words with `d2l.score_choices` and reports validity rate
  and label mass; the head wins with more labels, the generative arm can lead
  with very few.
- Static memory is $M=P(b\_w+b\_g+b\_m+s b\_s)$ plus activations and logits: 16
  bytes per parameter for fp32 or bf16 with an fp32 master, 20 with an fp32
  gradient accumulator, 8 pure bf16, about 10 with 8-bit optimizer. 1.7B needs
  27.5 GB, 0.6B 9.5 GB, 8B 131 GB at 16 bytes; 1.7B's top-4 arm is 6.3 GB.
- The logits term is chunked by `d2l.chunked_lm_loss`; at 4,096 tokens and
  vocabulary 151,936, unchunked logits and gradient need about 6.2 GB.
- A bf16 weight changes only if $|\Delta|\ge\frac12\mathrm{ulp}(w)$ with
  $\mathrm{ulp}(w)=2^{\lfloor\log\_2|w|\rfloor-7}$; at $\eta=10^{-5}$ weights
  below about $2.6\times10^{-3}$ are guaranteed changeable and above
  $5.1\times10^{-3}$ cannot change; an fp32 master copy or stochastic rounding
  avoids the fixed representable-update threshold.
- Forgetting is the paired retention delta on the evaluation suite, falling with
  frozen depth; replay of base text and weight-space or KL regularizers trade
  task accuracy for retention, and [Section 24.7](#sec_lm_merging) measures
  merging against replay.
- The protocol fixes the split by message, selects on validation, pairs
  intervals over the 3,080 test items with three seeds, aligns with `Trainer`
  (weight decay, accumulation normalization and master copy are the drift
  sources), and checks the ledger within 3 percent before the four claims.

### Exercises <a id="exercises" name="exercises"></a>

1. **(derive) The ledger at 8B under ZeRO-3.** Derive the memory per GPU for
   full fine-tuning of Qwen3-8B at 16 bytes per parameter under ZeRO-3 on eight
   GPUs, and state which term would make it fail on a 40 GB card.
1. **(derive) Absorption and stochastic rounding.** Derive the absorption
   threshold from $\mathrm{ulp}(w)=2^{\lfloor\log\_2|w|\rfloor-7}$ and
   $|\Delta|\ge\frac12\mathrm{ulp}(w)$ with $|\Delta|\approx\eta$; show the
   $256\eta$ and $512\eta$ bounds, evaluate at $\eta=10^{-5}$, and show
   stochastic rounding's expectation equals $\Delta$ on a uniform grid.
1. **(derive) The layer-wise discount and arm ledger.** For $L=28$ compute the
   first block's factor at $\gamma=0.5,0.8,0.9$ and the rate at $\eta=10^{-3}$;
   using 50.3M parameters per block, compute the trainable fraction and static
   memory of the top-4, top-14 and head-only arms of Qwen3-1.7B (compare 6.3,
   13.3 and 3.44 GB).
1. **(measure) Chunked against unchunked loss.** Measure peak memory at
   vocabulary 151,936 and 4,096 tokens (about 6.2 GB of logits), compare with
   the ledger, and report the relative difference against full cross entropy on
   three chunk sizes (target below $10^{-6}$).
1. **(check) Freezing and last-token pooling.** Show `d2l.freeze_until` leaves
   exactly the expected names trainable and freezing a tied embedding freezes
   the head; compare `d2l.LastTokenClassifier` with manual indexing on both
   padding sides and show the error of indexing position $-1$ under left
   padding.
1. **(open) The replay fraction and the schedule.** Find the replay fraction
   that restores the suite to within its interval of the base at the top-4
   depth and the task accuracy it costs; compare the layer-wise schedule at
   $\gamma=0.5$ with the frozen top-4 arm at the same memory.

## Supervised Instruction Tuning <a id="sec_lm_sft" name="sec_lm_sft"></a>

Base Qwen3-0.6B continues a question with more questions: asked to classify a
message or answer a question, it writes the next thing that looks like text in
the corpus. Instruction tuning changes that by training on conversations where
the assistant's part is written for it. A conversation is one string with role
markers; the opening cell renders a two-turn exchange and shows that the
training prefix of turn two is exactly the inference prompt of turn two. This
section makes that prefix equality exact; where good conversations come from is
[Section 24.3](#sec_lm_instruction_data).

### The Template as Part of the Model <a id="sft-template" name="sft-template"></a>

The serializer is `d2l.CHATML_V1` and `d2l.render_chat`, the only place a
conversation becomes token ids; the library's `apply_chat_template` is only a
cross-check. Each message renders as
`<|im_start|>{role}\n{content}<|im_end|>\n`; the generation prompt is exactly
`<|im_start|>assistant\n`, with no `<think>` block and no default system prompt.
The three special tokens already exist in the 151,936-row vocabulary, so no
embedding resize is needed: `<|im_end|>` (151645) is end-of-turn and stop,
`<|endoftext|>` (151643) is padding and packing separator, and `<|im_start|>` is
151644. `generation_config.json` carries `eos_token_id=[151645, 151643]` and
`pad_token_id=151643`, so stop ids belong to the checkpoint, not the script.

The template was chosen for four reasons: Qwen's own template renders think
blocks only after the last user turn, so its training render is not an
extension of its inference prefix; the three special tokens exist in the
vocabulary; the Jinja compares strings, so the same template works for the
reference model (role ids 2 and 3); and the stop ids live in
`generation_config.json`. A run pins the revision and prints the template hash.
TRL patches templates for known families and needs `{% generation %}` markers
for `assistant_only_loss=True`, so the training template can differ from the
checkpoint's: the notebook diffs token ids on fixtures rather than trusting the
library.

Instruction tuning is behaviour cloning on these strings
([Supervised Fine-Tuning as Behavior Cloning](06_reinforcement-learning-02-exploration.md#subsec_il_sft)):
context is state, next token is action, curated responses are expert
demonstrations, and cross-entropy is the clone's loss.

### Completion-Only Masks <a id="sft-mask" name="sft-mask"></a>

The loss supervises the assistant's content and the closing `<|im_end|>` and
nothing else: not the role header, not the newline after `<|im_end|>`, and no
user or system token. The mask is built from template offsets, not a string
search:

```python
mask = torch.zeros_like(ids, dtype=torch.bool)
for start, end in assistant_spans:        # assistant content plus <|im_end|>
    mask[start:end] = True
labels = torch.where(mask, ids, -100)
```

Supervising the trailing newline adds a teacher-forced target after the end
marker, but generation configured to stop at `<|im_end|>` halts before it can
be emitted; omitting `<|im_end|>` gives no direct training target for ending a
turn; supervising the role header teaches the model to write
`<|im_start|>user`, which is not its turn. A full-sequence loss including the
user's tokens is a different objective, not a worse one, and variant B measures
what it costs on assistant tokens.

Two silent breakages: tokenizing prompt and completion separately lets the
byte-pair tokenizer merge across their boundary, so the prefix is no longer the
prompt's ids; padding with `<|endoftext|>` while treating it as end-of-sequence
teaches the model to stop at padding or includes pad positions in the loss
average; and packing without a mask, or leaving the first label of each segment
unmasked, lets one conversation's tokens become the next one's target — the
first label of each packed segment must be `-100`.

The **prefix invariant** ties this together: for every assistant turn, the
rendering with `add_generation_prompt=True` is an exact prefix of the rendering
that includes the next turn. The notebook checks it on 200 validation
conversations, and fixture tests pin the edge cases.

### Loss Normalization over the Effective Batch <a id="sft-loss" name="sft-loss"></a>

With $K$ micro-batches carrying $n\_k$ supervised tokens each and
$N = \sum\_k n\_k$, the intended loss is

$$L = \frac{1}{N} \sum\_{k=1}^{K} \sum\_{i=1}^{n\_k} \ell\_{ki},$$

whereas the usual mean of per-micro-batch means is

$$L' = \frac{1}{K} \sum\_{k=1}^{K} \frac{1}{n\_k} \sum\_{i=1}^{n\_k} \ell\_{ki}.$$

They agree only when all $n\_k$ are equal; the gradient of $L'$ over-weights
tokens of short micro-batches by $N / (K n\_k)$. With two micro-batches of 10
and 90 tokens, $L'$ weights the short one's tokens 5 times and the long one's
0.56 times. `d2l.sft_loss(model, batch, num_items)` takes `num_items` equal to
the supervised-token count of the whole effective batch, computed before the
first backward and all-reduced under DDP. Because DDP averages gradients across
ranks, each rank scales its local summed token loss by `world_size / num_items`,
producing the gradient of the global token-average objective. The per-sequence
alternative — averaging each sequence's mean loss — is a different objective;
the notebook checks `sft_loss(num_items=N)` against the gradient of $L$ to
$10^{-6}$ in fp32 and prints the naive version's ratio.

### Packing and the Block-Diagonal Mask <a id="sft-packing" name="sft-packing"></a>

Conversations are short and rows long, so several conversations are packed into
one row. `d2l.pack_examples` places conversations, longest first under
best-fit-decreasing, into a fixed-length row; `d2l.block_causal_mask` allows
attention within a conversation only and blocks it across boundaries. The
conventions are those of [Section 21.1](05_pretraining.md#sec_lm_data_path):
document ids and position ids, with the mask computed from the document id.
With rotary positions, resetting positions per document is not needed for
exactness: attention depends on position differences within a document, so a
continuous position sequence gives the same logits under a block-diagonal mask.
Varlen kernels and padding-free paths require the position reset because their
batching semantics use it, not because exactness needs it.

Packing buys tokens per second. No packing pads most of the row; length
bucketing reduces padding; best-fit decreasing reduces it further, and the
notebook plots fill ratio for the three strategies at three row lengths. An
explicit-mask SDPA path still computes attention over the full row width, so
masking prevents cross-document attention but does not skip work over other
documents; only a block-sparse or FlexAttention kernel skips masked blocks. The
notebook checks packed against unpacked logits within $10^{-4}$; without the
mask the leak shows above $10^{-2}$.

### Chat Templates and Tokenization in Detail <a id="sft-chat-template-detail" name="sft-chat-template-detail"></a>

The markers are special tokens that already exist (151644, 151645, 151643), so
the tokenizer recognizes them as single ids; a literal `<|im_end|>` inside
content is text to the renderer, and the "`<|im_end|>` as text" fixture pins how
the tokenizer encodes it (depending on `split_special_tokens`). Special-token
splitting is disabled and markers are added as special tokens; BOS-like and
unicode fixtures check no extra bos token and consistent multi-byte splitting.
`apply_chat_template(..., tokenize=True)` must equal `d2l.render_chat` on all 14
fixtures; TRL's `{% generation %}` markers for `assistant_only_loss=True` mean
the notebook diffs token ids. Truncation is at turn boundaries and its fixture
and length distribution are reported.

### Rendering, Fixtures and the Prefix Invariant in Detail <a id="sft-render-detail" name="sft-render-detail"></a>

`d2l.render_chat` renders messages into the template string and returns
character spans of supervised tokens; `add_generation_prompt=True` appends
`<|im_start|>assistant\n`. The prefix invariant: if `P_t` is the prompt's token
ids at turn t and `F_t` the full render, `P_t` is the first `len(P_t)` ids of
`F_t`. Checked on 200 validation conversations; 14 fixtures pin edge cases
(single/multi-turn, system prompt, empty answer, marker as text, truncation,
consecutive user turns, unicode, leading/trailing newlines, BOS-like string,
generation prompt, three notebook cases). The whole conversation is tokenized
once; `offset_mapping` maps tokens to character ranges so mask spans come from
offsets, not string search; spans ending mid-token round to the containing
token, and counts by role are asserted.

### Building the Mask from Offsets in Detail <a id="sft-mask-detail" name="sft-mask-detail"></a>

Spans cover assistant content and the single closing `<|im_end|>`, not the
header or its newline, not the newline after `<|im_end|>`, and no user/system
token. Including user tokens is variant B; a mask off by one supervises the last
prompt token or misses the first answer token; content without `<|im_end|>` is
variant D (no stop target); a mask on a different tokenization is misaligned.
Pad tokens are `<|endoftext|>` (151643) with labels `-100` and excluded from
attention; the first label of each packed segment must be `-100`. Logits at t
predict token t + 1, so labels are input ids shifted by one and a span
`[start, end)` labels positions start − 1 through end − 2. Empty answer: span is
just `<|im_end|>` (count one); multi-turn: one span per assistant turn; system
prompt: no span.

### Loss Normalization Math in Detail <a id="sft-loss-math" name="sft-loss-math"></a>

A token in micro-batch k has weight $1/N$ under $L$ and $1/(K n\_k)$ under $L'$,
ratio $N/(K n\_k)$; for 10 and 90 tokens (N = 100) weights are 5 and 0.56.
`d2l.sft_loss(model, batch, num_items)` sums token losses and divides once by
$N$; under standard DDP each rank scales its local sum by
`world_size / num_items` (otherwise the global gradient shrinks by world size).
`num_items` is computed before the first backward and all-reduced. The
per-sequence alternative weights a token in a length-S sequence by $1/(K S)$,
the opposite bias. The gradient test matches to $10^{-6}$ relative; the
effective batch is 8,000 packed tokens, and N counts mask-true tokens (less than
8,000 because prompt/system tokens are masked).

### Packing, Masks and Kernels in Detail <a id="sft-packing-detail" name="sft-packing-detail"></a>

The mask is block-diagonal causal: attention allowed if tokens i and j share a
document and j ≤ i; pad tokens excluded and labelled `-100`. Packed against
unpacked logits agree within $10^{-4}$; without the mask the leak exceeds
$10^{-2}$. Rotary positions need no reset for exactness (attention depends on
within-document position differences); varlen kernels require the reset for
their batching semantics. Strategies: no packing, length bucketing,
best-fit-decreasing; fill ratio is conversation tokens over row length averaged
over rows. Explicit-mask SDPA still computes full-row attention; only
block-sparse/FlexAttention skips masked blocks. Packed conversations truncate at
turn boundaries.

### Special Tokens, Embedding Initialization and Stop Behaviour <a id="sft-special-tokens" name="sft-special-tokens"></a>

`<|im_start|>` (151644) and `<|im_end|>` (151645) appear rarely in pretraining,
so their embedding rows and the output rows predicting them have small norms;
the notebook measures the three rows' norms against the others' distribution and
reports the percentile. The **fallback** initializes them from the mean
embedding of the other rows plus noise, and is reported as part of the recipe.

The **end-of-turn rate** is the fraction of completions emitting `<|im_end|>`
within 512 new tokens; the requirement is at least 98 percent on 500 greedy
completions. Below the bar in variant D (no `<|im_end|>` supervision) shows the
stop token must be in the mask; below the bar in an otherwise correct run
signals under-trained special-token embeddings. Pad token 151643 is also an
end-of-sequence stop, so pad positions must be excluded from attention and
labelled `-100`; the stop-rate measurement accepts `<|im_end|>` or
`<|endoftext|>`.

Variant C uses Qwen's shipped template with Qwen's default generation prompt;
its template expects a think block the training render never showed, so its
first-token loss (the loss at the first supervised token) and format-following
are worse than variant A's, measured as a paired difference over 2,000
validation conversations and 300 completions.

### Behaviour Cloning and Compounding Error <a id="sft-behavior-cloning" name="sft-behavior-cloning"></a>

Instruction tuning is behaviour cloning on strings: context is state, next
token is action, curated responses are the expert's demonstrations, and the
cross-entropy on assistant tokens is the behaviour-cloning loss. Tokens outside
assistant turns are state, not action, which is why the mask matters.

**Compounding error**: at training the model conditions on the expert's prefix,
at inference on its own; a mistake early in a response (or an early turn) puts
the model off the demonstration distribution for the rest of the response. The
imitation chapter derives the growth rates — ultimately linear in the horizon
with the right training distribution and quadratic with the naive one
([Section 20.2](06_reinforcement-learning-02-exploration.md#subsec_il_error_bounds))
— so with a per-position mismatch ε the expected error at the end is on the
order of ε T² worst case and ε T benign, where T is the number of supervised
tokens in the assistant's turns (a 300-token answer is a 300-step horizon).

SFT still works because demonstrations are concentrated and the model's mistakes
are rare enough to stay near the expert's distribution. Mitigations are dataset
aggregation
([Section 20.2](06_reinforcement-learning-02-exploration.md#subsec_il_dagger)),
rejection-sampling SFT of
[Section 26.3](10_reasoning.md#sec_lm_reasoning_training), and on-policy
distillation of [Section 26.2](10_reasoning.md#sec_lm_onpolicy_distillation).
The expert's own errors mean ε measures clone-versus-expert, not clone-versus-
truth. The RL policy gradient optimizes reward over the policy's own states;
behaviour cloning optimizes expert actions over the expert's states; SFT is the
starting point of every RLHF and RLVR pipeline.

### Worked Cases: Masks, Loss and Packing by Numbers <a id="sft-worked" name="sft-worked"></a>

**Loss weights.** With micro-batches of 10 and 90 supervised tokens, N = 100; the
naive mean of means gives the short batch's tokens weight 5 and the long batch's
0.56. With 20, 40 and 60 tokens (N = 120), the weights are 2, 1 and 0.67; a
uniform 30-token split would give weight 1.

**Mask counts.** A two-turn conversation with a 10-token system message, a
12-token user turn, an assistant turn of 30 content tokens plus `<|im_end|>`, a
second 8-token user turn and a second assistant turn of 25 content tokens plus
`<|im_end|>` has $31 + 26 = 57$ supervised tokens; a string search for
"assistant" would include headers and give 60.

**Loss-bearing fraction.** In an 8,000-token packed row the assistant spans are
about half — about 4,000 — so the loss is normalized by the smaller share.

**Packing fill.** A 4,096-token row with conversations averaging 300 tokens: no
packing fills $300/4{,}096 = 7.3$ percent; bucketing and best-fit-decreasing fill
more, and raising fill from 7 to 30 percent runs about four times the
conversation tokens per row.

**Checks.** Packed versus unpacked logits agree within $10^{-4}$ and the leak
without the mask is above $10^{-2}$. Variant A's end-of-turn rate is at least 98
percent on 500 greedy completions within 512 new tokens; variant D is below the
bar.

### Evaluation Protocol and Statistics for SFT <a id="sft-eval-protocol" name="sft-eval-protocol"></a>

**Data and model.** Qwen3-0.6B-Base on `lm-sft-mix-v0`, 40,000 conversations
from `HuggingFaceTB/smol-smoltalk` (Apache-2.0, seed recorded), full fine-tuning
at learning rate $10^{-5}$, micro-batch 8,000 packed tokens, about two million
supervised tokens per variant (three minutes each). Validation is a held-out
slice of the mixture; the retention suite measures what the base model knew.

**Variants**: A, the part's template with completion-only loss; B, full-sequence
loss; C, Qwen's shipped template for training with Qwen's default generation
prompt at inference; D, variant A without `<|im_end|>` supervision. Each is a
three-minute run on the same data and steps.

**Checks**: `render_chat` matches `fixtures.json` on the 14 fixtures and
`apply_chat_template(..., tokenize=True)`; the prefix invariant holds on 200
validation conversations; supervised-token counts by role are asserted; packed
and unpacked logits agree within $10^{-4}$ with the unmasked leak above
$10^{-2}$; TRL's `SFTTrainer` with shuffling off reproduces the step-0 loss
within $10^{-3}$ relative at 20 steps, batch 1, accumulation 4; with
`packing=True` the notebook reports whether TRL's per-row normalization matches
`sft_loss(num_items)`.

**Claims**: C's first-token loss and format-following are worse than A's; D's
end-of-turn rate within 512 new tokens is low; B against A is reported with its
paired interval over 2,000 validation conversations and 300 completions with no
direction asserted. Reused pieces: `d2l.PackedStream`, `d2l.chunked_lm_loss`,
`d2l.EvalSuite` on 200 GSM8K items for retention.

**Assignment A7 part 1**: the fixtures, prefix invariant, mask counts, loss
normalization within $10^{-6}$, packing equivalence within $10^{-4}$ (leak above
$10^{-2}$ when unmasked), validation-loss band around the median of three staff
runs (never narrower than 0.05 nats), end-of-turn rate at least 98 percent on
500 greedy completions, retention within the paired-bootstrap half-width, and a
checkpoint loading with `d2l.load_hf`. The default budget is 8M supervised
tokens (calibrated to 15 minutes); a 2M-token fast path has a wider band.
Retention is `EvalSuite` on 200 GSM8K items with `d2l.paired_bootstrap`.

### Related Methods and Contrasts <a id="sft-relations" name="sft-relations"></a>

- **Full fine-tuning ([Section 24.1](#sec_lm_full_finetuning)):** same memory
  ledger and absorption argument; the objective is token-level cross entropy
  over masked assistant spans with the LM head instead of a 77-class classifier.
- **Pretraining ([Section 21.1](05_pretraining.md#sec_lm_data_path)):** its loss
  covers every token; SFT's only assistant tokens. Packing uses the same
  document ids and block-diagonal masks; the mask is the new object.
- **RL chapters:** [Chapter 25](09_rl.md#chap_lm_rl) trains on reward, SFT on
  demonstrations; SFT is the behaviour cloning that starts every RLHF/RLVR
  pipeline, with the on-policy methods of Sections 26.2 and 26.3 as the next
  step.
- **Parameter-efficient tuning ([Section 24.4](#sec_lm_lora)):** the same masked
  objective; only the trainable parameters change.
- **Chat-template libraries:** `apply_chat_template` is the cross-check, not the
  path; TRL patches templates and needs `{% generation %}` markers for
  `assistant_only_loss=True`, so the notebook diffs token ids on fixtures.
- **Instruction data ([Section 24.3](#sec_lm_instruction_data)):** asks where
  conversations come from and what makes one worth training on; the template and
  mask are the same for any mixture.
- **Generative-answer arm of Section 24.1:** scores label words of a prompt; SFT
  scores every token of the answer, the same machinery at more granularity.

### Limits of the Evidence <a id="sft-limits" name="sft-limits"></a>

The evidence is one model, one mixture and a three-minute budget per variant.
About two million supervised tokens per variant is deliberately small; a longer
run could show different gaps, especially for variant B. Qwen3-0.6B-Base and
`d2l.CHATML_V1` are the instance — another family needs its own template, and
four fixtures depending on the tokenizer's special-token behaviour would differ.
The 14 fixtures and 200 validation conversations are a small sample; the list is
meant to grow. TRL's `SFTTrainer` agreement (within $10^{-3}$ relative at step 0
and 20 steps, batch 1, accumulation 4) is about that configuration, and the
notebook reports rather than assumes whether TRL's packing normalization matches
`sft_loss(num_items)`. B against A has a paired interval and no asserted
direction; the end-of-turn rate is on 500 greedy completions (a sampling
temperature would change it); the validation-loss band is never narrower than
0.05 nats; retention is on 200 GSM8K items with a paired-bootstrap half-width.

### Open Questions: Supervised Instruction Tuning <a id="sft-open" name="sft-open"></a>

- **Mask boundary beyond the assistant:** whether supervising a small fraction of
  user or system tokens helps or hurts assistant turns; the optimum between A
  and variant B likely depends on the mixture.
- **Turn weighting:** later turns are conditioned on more context; whether a
  turn-weighted loss improves multi-turn behaviour is open.
- **Template and reasoning models:** with a think block the prefix invariant must
  hold with reasoning tokens included; how to render, mask and train a reasoning
  trace is open.
- **On-policy continuation:** whether mask exactness matters as much after RL,
  and whether the SFT template bounds what RL learns.
- **Length and truncation policy:** a length curriculum or truncation-aware loss
  that does not count truncated turns as complete.
- **Data quality** ([Section 24.3](#sec_lm_instruction_data)): the template and
  mask make an example well-formed, not useful.

### A Checklist for an SFT Run <a id="sft-checklist" name="sft-checklist"></a>

1. **Pin the template and tokenizer.** One serializer (`d2l.render_chat`), one
   template hash, special-token settings recorded; `apply_chat_template` only
   as a cross-check.
2. **Check the 14 fixtures** against `fixtures.json` and
   `apply_chat_template(tokenize=True)`.
3. **Check the prefix invariant** on 200 validation conversations: the
   generation-prompt render is an exact token prefix of the full render.
4. **Tokenize once** on the whole conversation; split by the renderer's offsets,
   not a string search.
5. **Build the mask from offsets.** True on assistant content and closing
   `<|im_end|>`, false on headers, trailing newline, user and system tokens;
   shift with the labels; count true entries by role.
6. **Normalize by the effective batch's supervised-token count.** Sum token
   losses and divide once by N; compute `num_items` before the first backward
   and all-reduce under DDP; each rank scales its sum by
   `world_size / num_items` (10/90 tokens: naive weights 5 and 0.56).
7. **Pack with a block-diagonal causal mask.** Best-fit-decreasing into fixed
   rows, continuous positions, `-100` at each segment's first label; packed
   logits within $10^{-4}$, unmasked leak above $10^{-2}$.
8. **Mind pad-equals-eos.** Pad positions are `<|endoftext|>` with `-100` and
   excluded from attention; stop ids from `generation_config.json`; end-of-turn
   rate at least 98 percent on 500 greedy completions within 512 new tokens.
9. **Measure the special-token embeddings** against the other rows' norms; use
   the mean-plus-noise fallback if weak and report both arms.
10. **Report the four fields and the ledger.** Comparison, metric, paired
    interval, three-seed sign; loss and token count per step; retention delta;
    checkpoint loads with `d2l.load_hf`.

### What the Section Establishes <a id="sft-closing" name="sft-closing"></a>

The section's exact content is a serialization contract and a loss. Each message
renders as `<|im_start|>{role}\n{content}<|im_end|>\n` with generation prompt
`<|im_start|>assistant\n`, special tokens 151644, 151645 and 151643, and stop ids
in `generation_config.json`. The prefix invariant makes the training prefix
equal the inference prompt, pinned by 14 fixtures. The completion-only mask
supervises assistant content and closing `<|im_end|>` and nothing else; a
trailing newline is not emitted because generation stops at `<|im_end|>`;
omitting `<|im_end|>` removes the stop target; a full-sequence loss is a
different objective. The loss divides all token losses by $N=\sum n\_k$, not the
mean of means, whose weights distort short micro-batches by $N/(K n\_k)$ — 5 and
0.56 for 10 and 90 tokens. Packing with best-fit-decreasing and a block-diagonal
causal mask is exact with rotary positions without a position reset; the reset
belongs to varlen kernels.

On Qwen3-0.6B-Base and `lm-sft-mix-v0`, variant C is worse than A on first-token
loss and format-following, variant D lowers the end-of-turn rate, and variant B
against A has an interval and no direction. Assignment A7 part 1 lives at the end
of the section, and under-trained special-token embeddings are a measured risk
with a stated fallback. The practical rule is mask exactness: the training
prefix is the inference prompt token for token, the loss is on assistant tokens
and closing marker, and the token count is the denominator.

### An Annotated Example: One Conversation through the Mask <a id="sft-example" name="sft-example"></a>

A single-turn conversation: system "Be brief." (3 content tokens), user "What
is the capital of France?" (7 content tokens), assistant "The capital is
Paris." (5 content tokens).

`<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\nThe capital is Paris.<|im_end|>\n`

The system header is 3 tokens plus content 3 plus `<|im_end|>\n` 2; the user
header 3 plus 7 plus 2; the assistant header 3 plus 5 content plus 2. The
supervised mask is true on the 5 content tokens and `<|im_end|>` — 6 tokens —
and false elsewhere; the loss is cross entropy on those 6 shifted positions.
The count check is 6, not 9 (header included) and not 2 (content alone). Two
conversations with supervised counts 6 and 20 give N = 26; under $L$ every
token has weight 1/26, while the naive mean-of-means gives 2.17 and 0.65. The
generation-prompt render is the conversation plus
`<|im_start|>assistant\n`, the first tokens of the full render. Packed with
three others into a 256-token row, the block-diagonal mask allows attention
within 34 tokens and blocks across, the first label after each boundary is
`-100`, and positions are continuous.

### Notation for This Section <a id="sft-notation" name="sft-notation"></a>

$K$ is the number of micro-batches, $n\_k$ the supervised-token count of
micro-batch k, $N = \sum\_k n\_k$, $\ell\_{k i}$ the i-th supervised token's
loss, $L$ the token-level objective and $L'$ the naive mean of means. T is the
behaviour-cloning horizon and ε the per-position mismatch
([Section 20.2](06_reinforcement-learning-02-exploration.md#subsec_il_error_bounds)).
Special ids: 151644 (`<|im_start|>`), 151645 (`<|im_end|>`), 151643
(`<|endoftext|>`); vocabulary 151,936 rows. There are 14 fixtures, 200 prefix-check
conversations, 500 greedy completions for the end-of-turn rate, and a paired
interval over 2,000 conversations and 300 completions.

### Multi-Turn Conversations, Turn Boundaries and the Loss Shape <a id="sft-multiturn" name="sft-multiturn"></a>

Each turn renders with its role header and closing marker. The mask has one span
per assistant turn — content and closing `<|im_end|>` — and the loss sums over
spans divided by the total supervised count; user turns and system message are
context. At inference the model gets the conversation through the latest user
turn plus the generation prompt and generates a turn ending in `<|im_end|>`; its
own previous turns are context for its next turn, the compounding-error path.
The mask does not distinguish turns, so a long final assistant turn is weighted
more than a short earlier one; turn weighting is the open exercise (the two
schemes disagree most when early turns are short and the last long, or the
reverse).

The system prompt renders as a `system` message and its tokens are context; a
system prompt present in training but absent at inference shifts the prefix
outside the invariant's protection. Two consecutive user messages render as two
user turns; the template does not enforce alternation, and a conversation with
no assistant turn is dropped. Truncation is at turn boundaries: drop the last
complete turns until the conversation fits; a conversation with all assistant
turns dropped is dropped entirely. The end-of-turn rate is per completion: a
greedy completion emitting `<|im_end|>` within 512 new tokens stops the turn; a
model that stops only at the end of the conversation has the wrong boundary.

### The Training Loop, the Data Loader and the Effective Batch <a id="sft-dataloader" name="sft-dataloader"></a>

The loop is the chapter's full fine-tuning loop with a different loss and a
packed loader. The **data pipeline**: sample 40,000 conversations from
`HuggingFaceTB/smol-smoltalk` (Apache-2.0, recorded seed); render with
`d2l.render_chat`, keeping the string and assistant spans; tokenize once, keeping
ids, mask and document id; cache; pack at load time with `d2l.pack_examples`
(best-fit-decreasing) into fixed-length rows; build the block-diagonal causal
mask from document ids. The loader yields the packed 8,000-token micro-batch.

The **effective batch** is micro-batch times accumulation; its supervised-token
count N is summed over accumulation and all-reduced under DDP before the first
backward (`num_items`); each rank scales its local summed loss by
`world_size / num_items`. The **optimizer** is AdamW with learning rate
$10^{-5}$, the chapter's schedule, and weight decay on matrices only; with about
two million supervised tokens per variant and 8,000 tokens per micro-batch, a
variant is a few hundred steps.

The **validation loss** uses the same mask and normalization; it is the
assistant-token loss, and the band around the median of three staff runs is
never narrower than 0.05 nats. The assignment's **token budget** is 8M
supervised tokens by default (calibrated to 15 minutes), with a 2M-token fast
path and wider band. The **checks** are the step-0 loss against TRL's
`SFTTrainer` (within $10^{-3}$ relative at 20 steps, batch 1, accumulation 4,
shuffling off) and the packing normalization check; `SFTTrainer` with
`packing=True` normalizes per row rather than per effective batch, and the
notebook reports whether that matches `sft_loss(num_items)`.

The run's **memory** is the Section 24.1 ledger: Qwen3-0.6B-Base's 596,049,920
parameters at 16 bytes are 9.5 GB. **Reproducibility** fields: mixture seed,
tokenizer settings, template hash, packing strategy, row length, learning rate,
accumulation, effective-batch token count and checkpoint revision. A validation
loss that falls then rises is overfitting; flat from step 0 is a learning-rate
or mask bug; a step-0 loss far from the reference is a template or tokenization
difference.

### Template Variations: Think Blocks, System Prompts and Role Strings <a id="sft-template-variations" name="sft-template-variations"></a>

The **think block** is the reasoning model's addition: a template may render a
thinking segment after the last user turn, and a reasoning answer may be a
thinking trace plus final answer. Qwen's shipped template renders think blocks
only after the last user turn, so its training render is not an extension of its
inference prefix — why the section's template has no think block and variant C is
the comparison. A reasoning-trace run must choose whether thinking tokens are
supervised (usually they are) and whether the mask spans the whole trace or only
the answer; the prefix invariant is the same test, the spans the difference.

The **system prompt** is the optional third role: a template with a default
system prompt changes the rendered prefix, which training and inference must
both include; the section's template has none and renders an explicit system
message. The **role strings** are the template's tokens: Qwen3's markers are ids
151644 and 151645; another family uses other markers, role keywords and newline
conventions. The reference model's role tokens are ids 2 and 3; the Jinja
compares strings because the same template serves both. The template **hash** is
printed with the run and the revision pinned.

The **post-training prompt** is the inference-side part: the generation prompt
`<|im_start|>assistant\n` is what the model was trained to continue; appending a
space, newline or system-level instruction differs in tokens and breaks the
invariant. The notebook generates through the same `d2l.render_chat` path. The
**no-template baseline** (plain text, instructions as prose) avoids the
special-token problem and loses turn structure and the stop token.

### What the Notebook Measures <a id="sft-notebook" name="sft-notebook"></a>

Notebook: Qwen3-0.6B-Base on `lm-sft-mix-v0` (40,000 smol-smoltalk
conversations, Apache-2.0, seed recorded), full fine-tuning at $10^{-5}$,
micro-batch 8,000 packed tokens, about two million supervised tokens per
variant. Variants: A, part's template with completion-only loss; B,
full-sequence loss; C, Qwen's shipped template with Qwen's default generation
prompt; D, variant A without `<|im_end|>` supervision. Checks: 14 fixtures and
`apply_chat_template(..., tokenize=True)`; prefix invariant on 200 validation
conversations; mask counts by role; packed vs unpacked logits within $10^{-4}$
(unmasked leak above $10^{-2}$); TRL `SFTTrainer` step-0 loss within $10^{-3}$
relative at 20 steps, batch 1, accumulation 4; reports whether TRL packing
normalization matches `sft_loss(num_items)`. Claims: C worse than A on
first-token loss and format-following; D lowers end-of-turn rate; B vs A has a
paired interval over 2,000 conversations and 300 completions with no asserted
direction. Reused: `d2l.PackedStream`, `d2l.chunked_lm_loss`, `d2l.EvalSuite` on
200 GSM8K items; under-trained `<|im_start|>`/`<|im_end|>` embeddings are a
measured risk with the mean-plus-noise fallback.

### Summary <a id="summary-2" name="summary-2"></a>

- `d2l.CHATML_V1` and `d2l.render_chat` are the only serializer: messages render
  as `<|im_start|>{role}\n{content}<|im_end|>\n`, generation prompt
  `<|im_start|>assistant\n`, no think block; `<|im_end|>` (151645) is end-of-turn,
  `<|endoftext|>` (151643) padding and packing; stop ids live in
  `generation_config.json`.
- The prefix invariant — the generation-prompt render is an exact token prefix
  of the full render — is checked on 200 validation conversations and pinned by
  14 fixtures; render the whole conversation and tokenize once.
- Completion-only masks supervise assistant content and closing `<|im_end|>` and
  nothing else; a trailing newline is not emitted because generation stops at
  `<|im_end|>`; omitting the end token removes its stop target; supervising the
  header teaches `<|im_start|>user`; a full-sequence loss is variant B.
- With $K$ micro-batches of $n\_k$ supervised tokens and $N=\sum\_k n\_k$, the
  loss divides all token losses by N, while the mean of means weights tokens by
  $N/(K n\_k)$ — 5 and 0.56 for 10 and 90 tokens, 2, 1 and 0.67 for 20, 40 and
  60; `d2l.sft_loss` takes `num_items` before the first backward and all-reduces
  it under DDP; each rank scales its local sum by `world_size / num_items`.
- Packing with best-fit-decreasing and a block-diagonal causal mask is exact
  with continuous rotary positions; varlen kernels need the reset; an explicit
  mask blocks cross-document attention but does not skip its arithmetic; packed
  vs unpacked logits agree within $10^{-4}$, unmasked leak above $10^{-2}$.
- The notebook runs four variants on Qwen3-0.6B-Base and `lm-sft-mix-v0`: C is
  worse than A on first-token loss and format-following, D lowers the
  end-of-turn rate, and B against A is reported with a paired interval and no
  direction.
- Under-trained `<|im_start|>`/`<|im_end|>` embeddings are a measured risk with a
  mean-plus-noise fallback; end-of-turn rate within 512 new tokens is at least
  98 percent on 500 greedy completions; TRL's `SFTTrainer` aligns at step 0
  within $10^{-3}$ relative.
- SFT is behaviour cloning on masked tokens: context is state, next token the
  action, curated responses the expert; compounding error makes the horizon the
  supervised spans (ε T² worst case, ε T benign).

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(derive) The loss-bearing fraction.** From prompt and completion length
   distributions, derive the fraction of tokens carrying loss under
   completion-only masking and evaluate it for a sample of the mixture.
1. **(derive) Loss normalization.** For micro-batches of 20, 40 and 60
   supervised tokens derive the per-token weights under $L$ and $L'$ (2, 1 and
   0.67) and when they coincide; derive the token weight $1/(K S)$ under
   per-sequence normalization and explain each objective's bias.
1. **(derive) The shift of the mask.** With span [start, end) and logits at t
   predicting token t + 1, show supervised labels sit at positions start − 1
   through end − 2; verify the 6-supervised-token example.
1. **(check) Fixtures, prefix and packing.** On the 14 fixtures assert mask
   counts by role (assistant content plus one `<|im_end|>` per turn); check the
   prefix invariant on 200 validation conversations; check packed against
   unpacked logits within $10^{-4}$ and the leak above $10^{-2}$ without the
   mask.
1. **(measure) Variants D and C.** Train variant D and measure its end-of-turn
   rate within 512 new tokens against A; on 2,000 validation conversations and
   300 completions report variant C's first-token loss and format-following
   against A with a paired interval.
1. **(open) Turn weighting.** Weight later assistant turns more than earlier
   ones against uniform assistant-token weighting, report where losses disagree
   most, and whether multi-turn behaviour improves on the 300-completion check.

## Instruction Data <a id="sec_lm_instruction_data" name="sec_lm_instruction_data"></a>

A public mixture holds a million conversations, and a thousand chosen well can
match it — the LIMA-style claim this section tests. The opening cell samples
80,000 conversations, scores each for quality and complexity with a small model,
and shows the score correlating with length. The questions: whether a curated
subset beats a random one at the same supervised-token budget, how much of the
gap length alone explains, and whether the model can write its own data.

### Sources, Licences and Generators <a id="instr-sources" name="instr-sources"></a>

Instruction data comes from four kinds of source, and the kind decides what
claims about it are allowed. Human-written mixtures — the Tulu 3 mixture,
Dolly, OASST1, No Robots — carry their authors' terms. Templated data is
generated from fixed patterns. Model-generated data comes from a generator:
Self-Instruct bootstraps instructions from a small seed set, while Magpie takes
the user-turn opener `<|im_start|>user\n` and lets the generator continue,
writing both instruction and answer.

The licence audit is a live table read from
`huggingface.co/api/datasets/<id>`, not copied from a paper: smol-smoltalk is
Apache-2.0; the Tulu 3 mixture is ODC-By with some non-commercial subsets;
UltraChat is MIT; Dolly is CC-BY-SA; OASST1 is Apache-2.0; No Robots is
CC-BY-NC. Dataset-level licences are checked against row-level terms, and for
generated data the generator's terms, revision and sampling parameters are
stored with the rows. The table is not legal advice. A stricter commercial
stance switches the pool to UltraChat. The model-generated arm uses Qwen3-1.7B
(Apache-2.0) as generator, Qwen3.5-2B as scorer and Qwen3.8-27B as judge —
three different models, so no model grades its own writing; Magpie transfers
the teacher's style and errors, not its knowledge.

### Rating, Selection and the Length Control <a id="instr-select" name="instr-select"></a>

Quality is scored by a small model rating an example 1 to 5; `d2l.llm_rating`
turns the scorer's next-token distribution into a conditional expected rating:
sum digit-token probabilities weighted by their values, then divide by the
total probability mass on digits 1 through 5. When that mass is positive the
rating lies in $[1, 5]$ and is invariant to batch size to $10^{-3}$. Complexity
is scored the same way, and the selection score is quality times complexity.
Selection keeps the top 30% quality tier and chooses among it by farthest-first
traversal: start from a medoid or arbitrary point, then repeatedly add the
point whose distance to the selected set is largest. Farthest-first is a
2-approximation to k-center and tends to pick outliers, which the
embedding-space check makes visible. `d2l.select_diverse` implements the
traversal, `d2l.budget_subset` truncates to a supervised-token budget within one
item, and "the same amount of data" always means supervised tokens, never
example counts.

Quality scores proxy length, so a curated set filtered for quality is also a set
of longer examples. The length-matched control is a random subset drawn to
match the curated set's supervised-token length histogram, checked to L1
distance 0.05 by `d2l.length_matched_sample`; it isolates curation, and the
difference between random and length-matched arms says how much of the gap
length explains.

| arm | selection |
|---|---|
| R | random subset of the pool |
| R\_len | random, matched to C's length histogram |
| C | quality times complexity, farthest-first among the top 30% |
| M (optional) | C plus 3,000 decontaminated Magpie pairs from Qwen3-1.7B |

### Decontamination by Hashed n-grams <a id="instr-decontam" name="instr-decontam"></a>

Contamination is a test item appearing in training, and the check covers
prompts, responses, the validation split and the prompt pool against every
evaluation set. `d2l.ngram_contamination` compares hashed 8-grams with those of
the evaluation sets; its oracle is `lm-evaluation-harness`'s decontamination,
which must flag an identical set at the same $n$. With $L$ tokens, $n$-grams and
a token-preserving paraphrase keeping each $n$-gram with probability $\rho$, the
expected surviving $n$-grams are $(L - n + 1)\rho^n$, and

$$P(\text{detect}) \approx 1 - \exp\left(-(L - n + 1)\rho^n\right).$$

With $L = 60$ and $n = 8$, the expectation is 22.8 survivors at $\rho = 0.9$
(certain detection), 3.05 at $\rho = 0.7$ and 0.21 at $\rho = 0.5$ (about 19%
detection). The notebook checks the curve by token-dropout paraphrases of 1,000
GSM8K training questions, within a few percentage points at $\rho \le 0.7$, and
measures false positives on the development split of
[Section 18.5](02_pretrained.md#sec_lm_eval_suites). An $n$-gram filter is a
useful door, not a guarantee against paraphrase; the funnel shows what each
stage removes.

<!-- Figure slot: fig_lm_ngram_detect: detection probability against preservation rate. -->

### Magpie and Model-Written Data <a id="instr-magpie" name="instr-magpie"></a>

Magpie's construction is one prompt: start with the assistant template's user
header and let the generator continue, writing a plausible user instruction
and then its answer; `d2l.magpie_sample` collects pairs this way from
Qwen3-1.7B, and every pair is decontaminated like the human data. Training on a
model's own outputs narrows the distribution — the collapse of
[Section 20.5](04_data.md#sec_lm_synthetic_data) — so generated data is an
optional arm M here, not the pool, with the generator's revision and sampling
parameters stored with the rows. The style and errors of Qwen3-1.7B are what
Magpie transfers; the judge deciding whether they help is not the generator.

### The Kinds of Instruction Data in Detail <a id="instr-data-kinds" name="instr-data-kinds"></a>

Four source kinds: **human-written** mixtures (style, length and licence differ;
closest to expert demonstrations, most expensive); **templated** data (fixed
patterns, uniform and cheap, zero-cost provenance floor); **model-generated**
(Self-Instruct from seeds; Magpie continues the user-turn opener `<|im_start|>user\n`
and inherits the generator's style); **hybrid** (model-written, human-selected).
Provenance per row: dataset id, revision, split, licence and row-level terms,
generator revision and sampling parameters, scorer and judge identities, seed,
template hash. Format is the Section 24.2 template; a source with no assistant
turn is not training data for the masked objective. `lm-sft-mix-v0` is the
40,000-conversation sample; the curated mixture becomes `lm-sft-mix-v1` with
`val` and `prompt_pool` re-screened.

### Licences, Provenance and the Terms of Generated Data <a id="instr-licences" name="instr-licences"></a>

The licence audit is a live read with its date recorded, because a dataset card
can change between the paper and the read. Apache-2.0 and MIT are permissive
with attribution; CC-BY-SA requires adaptations to use the same or a compatible
licence while inclusion in a collection does not automatically relicense other
contents; CC-BY-NC restricts commercial use; ODC-By is the Open Data Commons
attribution licence for databases. The Tulu 3 mixture's non-commercial subsets
are the row-level problem: the dataset-level licence does not settle the rows,
and the audit reports every row whose terms are stricter.

**Generated data's provenance** includes the generator's licence and terms,
model revision and sampling parameters; a row does not automatically inherit the
model-weight licence, and the legal status of model outputs is unsettled in
several jurisdictions. The section records provenance and cites the generator's
terms without asserting they license every output. The **stricter stance**
switches the pool to UltraChat (MIT) and says which arms remain.

The **audit's fields**: dataset id, revision, split, API licence id, date read,
distinct row-level licence values, source kind, generator id and revision,
sampling parameters, template hash. A mixture's **data card** aggregates these
with per-source counts, tokens, licences and seeds, and travels with every
comparison table because an arm's licence restricts what its number can
support. Scorer and judge terms — Qwen3.5-2B and Qwen3.8-27B — are stored with
scores and verdicts; a score whose scorer's revision is unrecorded is not
reproducible.

### Rating Models, Expected Ratings and the Scorer <a id="instr-rating" name="instr-rating"></a>

The scorer Qwen3.5-2B is prompted to rate an example on a 1-to-5 scale. The
scorer does not emit a digit and parse it; `d2l.llm_rating` reads the
next-token distribution over digits 1 to 5, weighted by value and renormalized
by their total mass. When the mass is positive the rating lies in [1, 5] and is
smooth in the digits' probabilities; the batch-size invariance check to $10^{-3}$
confirms it is a per-item function of the logits (a rating that changes with
batch size signals a padding or attention-mask bug). The digit mass is the
scorer's probability of producing a valid rating token; a low mass means a
rating to distrust, and the mass is reported alongside the rating.

The **prompt** is fixed and recorded: rendered example, 1-to-5 rubric, answer
restricted to digit tokens. The notebook reports the rating's distribution, its
correlation with length (the length-proxy fact the length control addresses),
and the agreement between two scorer runs on a sample.

**Complexity** is scored the same way with its own prompt; the **selection
score** is quality times complexity, rewarding well-written, demanding examples.
The **top 30% quality tier** is the first filter — only examples above the
tier's threshold are eligible for farthest-first selection. The **scoring cost**
is the T2 precompute: 80,000 conversations scored offline in at most one hour
and committed as `lm-ch07-instr-pool` with quality, complexity and a
256-dimensional embedding per item. The **scorer's identity** is provenance:
Qwen3.5-2B scores, Qwen3-1.7B generates and Qwen3.8-27B judges — three models,
so no model grades its own writing; the family overlap of scorer and judge is a
stated limit, so conclusions rest on IFEval and GSM8K and the judged win rate is
supporting evidence. An expected rating is an ordinal score, not a probability
of quality; the section uses it to rank and filter, not to threshold
absolutely.

### Selection, Complexity and Length Control in Detail <a id="instr-selection-math" name="instr-selection-math"></a>

Selection is score (quality × complexity), tier (top 30% by quality, threshold
reported), traverse (farthest-first over the tier's 256-d embeddings), truncate
to supervised tokens with `d2l.budget_subset` within one item. "Same amount of
data" means supervised tokens, never examples. Length control: **R_len** is a
random subset matched to C's supervised-token length histogram to L1 0.05;
R vs R_len measures length, C vs R_len measures curation beyond length, C vs R
the total. Embedding: 256-d vector per item from the committed pool
(`d2l.embed_texts` or Qwen3-Embedding-0.6B truncated), Euclidean on normalized
vectors; its own length correlation is a confound. Statistics: three million
supervised tokens per arm, full fine-tuning at $10^{-5}$, cosine decay, packed
rows of 2,048, three seeds if time allows else one seed with three evaluation
resamples; paired claims, 200-pair win rate supporting only.

### Farthest-First, k-Center and Diversity in Detail <a id="instr-farthest" name="instr-farthest"></a>

The **k-center problem** chooses k centers minimizing the largest distance to
the nearest center; NP-hard, greedy farthest-first is a 2-approximation. The
packing proof: if the last selected point were more than 2 OPT from the earlier
k − 1, the k selected plus the next farthest would be pairwise more than 2 OPT
apart, impossible because the optimal radius-OPT balls cover all points and each
holds at most one point of a 2 OPT-separated set. The bound is tight, and the
greedy tends to spend centers on outliers (unusually long, short or off-domain
items); the notebook reports selected points' nearest-neighbor distances and
outlier fraction. `d2l.select_diverse` starts from the medoid (default), adds
the farthest point, and repeats; its radius equals exhaustive search on 12
points. Alternative rules (k-means with caps, DPP, facility location) lack the
simple guarantee.

### Decontamination, n-Grams and Paraphrase Detection in Detail <a id="instr-decontam-math" name="instr-decontam-math"></a>

`d2l.ngram_contamination` compares 64-bit hashed 8-grams with the evaluation
sets' (oracle: `lm-evaluation-harness` decontamination, same n). The survival
probability gives $P(\text{detect})\approx1-\exp(-(L-n+1)\rho^n)$: at L = 60,
n = 8, 22.8 survivors at ρ = 0.9, 3.05 at ρ = 0.7 (P = 0.953), 0.21 at ρ = 0.5
(P ≈ 0.19); the exponent is the filter's memory. False positives come from
benign overlap; the planted check puts an 8-gram in 3 of 1,000 texts and finds
exactly those three with zero false positives. `d2l.near_dedup` removes
near-duplicates; the funnel reports each stage's count and removal fraction. An
n-gram filter is a useful door, not a guarantee against paraphrase.

### Magpie, Self-Instruct and Model-Written Data in Detail <a id="instr-magpie-detail" name="instr-magpie-detail"></a>

Magpie gives the generator the user-turn opener `<|im_start|>user\n` and nothing
else; the continuation is parsed at the assistant marker into instruction and
answer, and `d2l.magpie_sample` collects pairs from Qwen3-1.7B with sampling
parameters stored per row. It needs no seed tasks; topics, styles, lengths and
errors are the generator's. Self-Instruct instead bootstraps from seed
instructions, answers, filters heuristically and deduplicates. Arm M is C plus
3,000 decontaminated Magpie pairs behind a flag, added after the traversal;
provenance stores generator revision, sampling parameters and licence. The judge
(Qwen3.8-27B) differs from generator and scorer; style-transfer risk is that
training on a model's outputs narrows the distribution.

### Synthetic Data, Collapse and the Model's Own Output <a id="instr-collapse" name="instr-collapse"></a>

**Synthetic data** is model-written: cheap, plentiful and shaped by its
generator. The **collapse** warning: training a model on its own outputs across
generations narrows the distribution — tails are lost first as the mode is
sampled more often and reinforced, and under-represented parts never appear in
the data ([Section 20.5](04_data.md#sec_lm_synthetic_data) develops this for
pretraining). For instruction data, a model trained on its own pairs inherits
the generator's style and errors, not its knowledge, because the answers are
the generator's own samples.

The **mitigations**: mix human data (arm M adds 3,000 pairs to C, not to an
empty pool), filter with an external scorer or judge, diversify with
farthest-first, and refresh samples. The **claim's scope** is arm M's optional
status: the section does not claim synthetic data helps or hurts in general, only
the arm's three metrics on this mixture, with the 3,000 pairs' effect inside its
interval. The **self-improvement view** is constructive: keep the model's
correct outputs (rejection sampling,
[Section 26.3](10_reasoning.md#sec_lm_reasoning_training)), distill reasoning
([Section 26.2](10_reasoning.md#sec_lm_onpolicy_distillation)), filter by a
verifier. This section is the pre-reward version — a scorer for quality, a
judge for a win rate, no verifier — which is why its evaluation rests on IFEval
and GSM8K rather than a reward.

### Worked Cases: Ratings, Detection and Length by Numbers <a id="instr-worked" name="instr-worked"></a>

**Expected rating.** With digit probabilities (0.05, 0.10, 0.20, 0.40, 0.25)
over digits 1 to 5, the expected rating is
$1\times0.05 + 2\times0.10 + 3\times0.20 + 4\times0.40 + 5\times0.25 = 3.70$
and the digit mass is 1.00. If 0.2 of the scorer's mass goes to other tokens
while preserving the digits' relative probabilities, their mass becomes 0.8 and
the conditional rating stays 3.70; the unnormalized weighted sum is 2.96, and
the digit mass is reported separately.

**Detection curve.** For $L = 60$, $n = 8$, $L - n + 1 = 53$: $\rho = 0.9$ gives
$53 \times 0.43 = 22.8$ survivors and detection $1 - e^{-22.8} \approx 1$;
$\rho = 0.7$ gives $53 \times 0.0576 = 3.05$ and detection 0.953; $\rho = 0.5$
gives $53 \times 0.0039 = 0.207$ and detection 0.187. At $n = 4$ the same
$\rho = 0.5$ gives 3.3 survivors and detection 0.96; at $n = 12$ it gives
$49 \times 0.000244 = 0.012$ and detection 0.012 — raising n from 8 to 12
collapses detection at $\rho = 0.5$ from 19% to 1%.

**Length matching.** L1 distance 0.05 is total variation 0.025: the matched
sample's distribution is within 2.5 percentage points of the curated one in
total variation, checked on the supervised-token histograms.

**Budget truncation.** `d2l.budget_subset` keeps a prefix of the last example
if it fills the remainder, so the total differs from the budget by at most one
example's supervised tokens (e.g. 2,999,400 → 3,000,000 with a 600-token
prefix).

**Farthest-first check.** On 12 points the greedy radius equals the exhaustive
optimum; on the 80,000-item pool's top-30% tier (24,000 candidates) the first
point is the medoid, the set size is the budget's example count, and the
outlier report is each selected point's distance to its nearest unselected
neighbor.

**Arms' tokens.** Three million supervised tokens per arm, full fine-tuning at
$\eta = 10^{-5}$, packed rows of 2,048, cosine decay, three seeds if time
allows and otherwise one seed with three evaluation resamples; judged win rate
over 200 pairs, IFEval prompt-level strict, GSM8K on 200 items for retention.

### Evaluation Protocol and Statistics for Instruction Data <a id="instr-eval-protocol" name="instr-eval-protocol"></a>

**Student and recipe.** Qwen3-0.6B-Base with the [Section 24.2](#sec_lm_sft)
recipe; the pool is 80,000 conversations from smol-smoltalk, scored offline in
a T2 precompute of at most one hour and committed as `lm-ch07-instr-pool` with
quality, complexity and a 256-dimensional embedding per item. Arms: R (random),
R_len (random, length-matched), C (quality times complexity, farthest-first in
the top 30%) at a budget of three million supervised tokens, full fine-tuning,
learning rate $10^{-5}$, cosine decay, packed rows of 2,048, three seeds if
time allows and otherwise one seed with three evaluation resamples; optional M
adds 3,000 decontaminated Magpie pairs from Qwen3-1.7B behind a flag.

**Checks** are exact where they can be: a planted 8-gram in 3 of 1,000 texts is
found with zero false positives; `llm_rating` lies in [1, 5] and is batch-size
invariant to $10^{-3}$; farthest-first matches exhaustive search on 12 points;
`budget_subset` is within one item of the budget; the length-matched histogram
is within L1 0.05; the same seed gives byte-identical manifests; and the
harness's decontamination flags the identical set at the same n.

**Claims**: C beats R on instruction following (IFEval prompt-level strict)
outside the paired interval; R_len sits between the two; GSM8K is within noise;
decontamination flag rate is zero on every arm. Because scorer and judge come
from one family, conclusions rest on IFEval and GSM8K, and the 200-pair judged
win rate is supporting evidence only. Reused pieces: `d2l.near_dedup`,
`d2l.embed_texts` or Qwen3-Embedding-0.6B truncated to 256 dimensions,
`d2l.judge_pairwise`, `d2l.paired_bootstrap`. The curated mixture becomes
`lm-sft-mix-v1` with `val` and `prompt_pool` re-screened.

**Run tiers**: three runs of at most four minutes and a two-minute selection fit
at T1; the T2 precompute has a fallback pool of 30,000; the judge is
Qwen3.8-27B in RedHat's W4A16 build on one 24 GB card. In the one-seed case,
three evaluation resamples quantify evaluation noise only. **Reporting fields**:
data card, arm table with token budgets, the three metrics, flag rate, length
histograms, tier threshold and count, seed or resample rule.

### Related Methods and Contrasts <a id="instr-relations" name="instr-relations"></a>

**Against the SFT recipe ([Section 24.2](#sec_lm_sft)).** The recipe — template,
mask, loss normalization, packing — is identical across arms; the arms differ
only in which examples the three-million-token budget buys. A reader changing
the recipe must re-establish the arm differences.

**Against pretraining data.** The pretraining chapters' deduplication and
synthetic-data results are reused: `d2l.near_dedup`, the collapse argument
governing the Magpie arm, and n-gram decontamination applied to instruction
data. The difference is scale and target: trillions of tokens versus 80,000
conversations and three million supervised tokens.

**Against the RL chapters.** Preference data and reward models are
[Chapter 25](09_rl.md#chap_lm_rl); instruction data is demonstrations. A
model-written pair is sample-based distillation of its generator, and
rejection-sampling SFT of
[Section 26.3](10_reasoning.md#sec_lm_reasoning_training) is the
verifier-filtered version; the section's scorer plays the verifier's role, with
the family overlap as the difference between a reward and a rating.

**Against evaluation ([Section 18.5](02_pretrained.md#sec_lm_eval_suites)).**
The decontamination oracle is the harness's own check; IFEval prompt-level
strict and GSM8K are the suite; the win rate is the judge's pairwise comparison.

**Against prompt engineering and retrieval.** Instruction data replaces a
prompt with examples: a prompt cannot teach a task-mapping error, a curated
demonstration set can. The prompt-only baseline is the base model's zero-shot
score, not an arm.

### Limits of the Evidence <a id="instr-limits" name="instr-limits"></a>

The evidence is one pool, one student and one recipe. **The pool:** 80,000
conversations from smol-smoltalk (fallback 30,000); another pool's quality
distribution and length correlation could give a different curated gain. **The
student and budget:** Qwen3-0.6B-Base at three million supervised tokens is a
small run; with one seed, intervals quantify evaluation noise only. **The scorer
and judge:** Qwen3.5-2B scores and Qwen3.8-27B judges, both Qwen; strong claims
rest on IFEval and GSM8K. **Decontamination:** detection at $\rho = 0.5$ is 19%,
so a paraphrase surviving the filter is contamination the flag rate cannot see;
the planted check and harness oracle do not bound the paraphrase case. **The
rating:** ordinal and prompt-dependent; the top-30% tier is a rank choice, and a
different scorer or prompt would change it. **Licences:** a live read with a
date, not legal advice; row-level terms and model outputs are counsel's
question, with UltraChat as the strict-stance switch. **The Magpie arm:** 3,000
pairs behind a flag, not a general statement about synthetic data.

### Open Questions: Instruction Data <a id="instr-open" name="instr-open"></a>

- **Scorer validity:** whether a scorer from another family, a larger scorer or
  a panel would select a better subset, and whether the gain is stable across
  scorers, is untested.
- **Length:** the matched arm controls the outcome histogram but not the
  embedding's length correlation or the scorer's length proxy; a
  length-controlled embedding and length-debiased scorer would clean up the
  "curation beyond length" claim.
- **Mixture composition:** the pool is one source family; per-source weights,
  licences and styles are the next mixture-level question, and the
  source-stratified variant of C is a first look.
- **Synthetic data and collapse:** whether a larger model-written share helps,
  hurts or collapses, and at what ratio, is open; measuring the lost tails needs
  a task taxonomy the evaluation lacks.
- **Decontamination beyond n-grams:** paraphrase, translation and re-rendering
  defeat the filter; a semantic or embedding-based detector is the alternative,
  with its own false-positive problem.
- **The verifier's absence:** whether selection should use a verifier where one
  exists, and whether curated-then-RL beats RL alone at the same budget, is the
  bridge to the reasoning sections.

### A Checklist for Building an Instruction Mixture <a id="instr-checklist" name="instr-checklist"></a>

1. **List sources with kind and licence.** Human, templated, model-generated or
   hybrid; read the licence from the Hub API with the date; check row-level
   terms against dataset-level; store generator revision and sampling parameters.
2. **Store provenance with the rows.** Dataset id, revision, split, licence,
   generator, scorer, judge, seed, template hash; the data card is the aggregate.
3. **Score offline and commit the pool.** Quality and complexity by the
   conditional expected rating (in [1, 5] when digit mass is positive,
   batch-size invariant to $10^{-3}$), plus the embedding; commit
   `lm-ch07-instr-pool`.
4. **Deduplicate and decontaminate before selection.** `d2l.near_dedup`, hashed
   8-grams against every evaluation set, the planted-8-gram check (3 of 1,000,
   zero false positives) and the harness oracle; re-screen validation and the
   prompt pool.
5. **Fix the budget unit.** Supervised tokens, not example counts, within one
   item via `d2l.budget_subset`; same budget for every arm.
6. **Run the three arms.** R random, R_len length-matched (L1 0.05), C quality
   times complexity and farthest-first in the top 30%; optional M adds 3,000
   decontaminated Magpie pairs.
7. **Keep the recipe fixed.** Section 24.2 template, mask, loss normalization and
   packing; three million supervised tokens per arm, learning rate $10^{-5}$,
   cosine decay, packed rows of 2,048.
8. **Report the decomposition.** C against R_len (curation beyond length), R
   against R_len (length), C against R (total), with paired intervals.
9. **State the judge's limit.** The 200-pair win rate is supporting evidence when
   scorer and judge share a family; strong claims rest on IFEval and GSM8K.
10. **Carry licences into the report.** The data card goes with every comparison
    table; the strict stance switches the pool to UltraChat.

### What the Section Establishes <a id="instr-closing" name="instr-closing"></a>

The section's exact content is a selection procedure and a detection calculation.
Sources are human, templated, model-generated or hybrid; the licence audit reads
the Hub API live and records date, generator terms and row-level terms. Quality
and complexity are conditional expected ratings over the five digit tokens,
renormalized to digit mass and in [1, 5] when positive; selection keeps the top
30% quality tier and traverses it by farthest-first, a 2-approximation to k-center
with an outlier tendency. The budget unit is supervised tokens; R_len controls
the quality-length correlation to L1 0.05, so C vs R_len is curation beyond
length and R vs R_len is length. Detection probability under paraphrase is
$1-\exp(-(L-n+1)\rho^n)$, about 19% at $L=60$, $n=8$, $\rho=0.5$ and certain at
$\rho=0.9$; it is a useful door, not a guarantee. Magpie continues the user-turn
opener; the model-generated arm is optional behind a flag.

The notebook compares R, R_len and C at three million supervised tokens: C ahead
on IFEval prompt-level strict, R_len between, GSM8K within noise, flag rate zero
on every arm; the scorer–judge family overlap keeps strong claims on IFEval and
GSM8K. The curated mixture becomes `lm-sft-mix-v1`. Read the arm difference as
the quantification at this pool, student and budget, with the length-matched arm
saying how much is length and the detection curve saying how much of the
evaluation the filter can protect.

### The Selection Funnel, Stage by Stage <a id="instr-funnel" name="instr-funnel"></a>

The funnel figure shows each stage's count and removal fraction: **pool**
(80,000 smol-smoltalk conversations, scored with quality and complexity, 256-d
embedding; the one-hour T2 ceiling sets the size) → **decontaminated**
(`d2l.ngram_contamination` of prompts and responses against IFEval, GSM8K and
the other suites; contaminated items removed) → **deduplicated**
(`d2l.near_dedup`; threshold and removed fraction reported) → **top-30%
quality tier** (highest-rated 30% of the deduplicated set, threshold reported)
→ **farthest-first selection** over the tier's embeddings, truncated by
`d2l.budget_subset` to three million supervised tokens within one item.

Arm M adds 3,000 decontaminated Magpie pairs after the traversal. A stage
removing a large fraction changes the mixture's distribution substantially;
compare two pools stage by stage, because a pool with more redundancy removes
more at dedup for reasons unrelated to quality. The **length control's funnel**
is parallel: R_len is drawn from the decontaminated, deduplicated pool (not the
tier) matched to C's supervised-token histogram, so its row is not a path
through the same stages.

### An Annotated Example: Scoring and Selecting a Small Pool <a id="instr-example" name="instr-example"></a>

A toy pool of eight conversations with quality, complexity and length:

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

The **top-30% tier** by quality: 30% of 8 is 2.4, so the top two are ids 3
(4.8) and 6 (4.6); rounding up adds id 8 (4.4), and the example uses the top
three. The **selection score** orders them 17.6 (id 8), 16.1 (id 6), 9.6 (id 3);
the traversal would pick by embeddings, which the toy omits, so the score's
order stands in. A **budget** of 300 supervised tokens takes id 8 (260 tokens)
and then a 40-token prefix of id 6 (`d2l.budget_subset` truncates within one
item), for 300 total (or 260 if no prefix is kept): the tier is a rank choice,
the budget a token sum, and the traversal the piece the toy leaves out.

The **length-matched arm** would need a random subset of the same size and
histogram; with eight items matching is exact or fails the L1 0.05 tolerance,
showing why the control needs a large pool. The **detection arithmetic** on a
60-token item at $n = 8$: $\rho = 0.5$ gives 0.207 expected survivors and 19%
detection; $\rho = 0.9$ gives 22.8 and certain detection — the same text can be
caught or missed depending on the paraphrase, not the item.

### The Data Card in Practice <a id="instr-datacard" name="instr-datacard"></a>

The data card is the mixture's provenance in one table and travels with every
comparison. Fields: mixture name and version; per-source counts, supervised
tokens and licence ids; generator id, revision and sampling parameters for
generated rows; scorer and judge ids; template hash; seed; split names; and the
decontamination evaluation-set list and date. `lm-sft-mix-v0` is the 40,000-
conversation sample of [Section 24.2](#sec_lm_sft); `lm-sft-mix-v1` is the
curated mixture at the A7 budget with `val` and `prompt_pool` re-screened. A
mixture's change is a version bump, and comparing across versions compares
mixtures.

The licence columns make use restrictions visible: an arm with a CC-BY-NC row
cannot support a commercial-use claim. The strict stance filters the pool to
UltraChat (MIT) and lists available arms. The card's date is the licence read's
date; a later read might differ. The notebook's `tab_lm_instr_card` is the
machine-readable version; a number without its card has unknown terms, and a
card without its date is a claim about a moving target.

### Notation for This Section <a id="instr-notation" name="instr-notation"></a>

L is the item's token length, n the n-gram length (8 in the filter), $\rho$ the
token-preserving paraphrase's retention probability, $(L - n + 1)\rho^n$ the
expected surviving n-grams, and
$P(\text{detect}) = 1 - \exp(-(L - n + 1)\rho^n)$. The expected rating is the
sum over the five digit tokens of value times probability divided by the digit
mass, in [1, 5] when mass is positive; the digit mass is reported separately.
The selection score is quality times complexity; the top-30% tier is by quality;
k is the number of centers in k-center and OPT its optimal radius. Arm names
are R, R_len, C and M; the budget is three million supervised tokens; the
length-matching tolerance is L1 0.05; embeddings are 256-dimensional. Mixture
names are `lm-sft-mix-v0` and `lm-sft-mix-v1`; the committed pool is
`lm-ch07-instr-pool`. Tables name the budget unit, tokens, n and $\rho$, stage
counts and licences in their headers.

### Source-by-Source: What Each Mixture Contributes <a id="instr-sources-detail" name="instr-sources-detail"></a>

**smol-smoltalk** is the chapter's v0 pool and the section's 80,000-conversation
source, Apache-2.0; the arms draw from it, and C is a subset of it. **The Tulu 3
mixture** (ODC-By with some non-commercial subsets) is the row-level licence
lesson — a dataset-level licence can be looser than its rows' terms; the section
does not draw its arms from it. **UltraChat** (MIT) is the strict stance's
switch, a model-generated dialogue collection. **Dolly** (CC-BY-SA) and
**OASST1** (Apache-2.0) are human-written sources — OASST1 is a crowdsourced
multi-turn, multilingual tree with message-level quality ratings, the
human-rating analogue of the model ratings. **No Robots** (CC-BY-NC) is the
row-level commercial constraint the audit surfaces.

The **contributions** are the sources' signatures: human sources carry natural
styles and human errors; model-generated sources carry the generator's style
and errors; multi-turn sources carry turn structure the mask handles; single-
turn sources carry instruction variety. **Weights** set how much of each the
budget buys — the section's pool is one source's, and per-source weights are the
next mixture's question. Answer lengths differ by source, so a cross-source
mixture needs the length control per source. The audit table answers two
questions: what the source contributes (kind and signature) and what the licence
permits (terms and row-level check); a source that contributes but is
non-commercial is the strict stance's excluded row.

### Costs, Budgets and the Precompute Ledger <a id="instr-costs" name="instr-costs"></a>

The **pool precompute** is the T2 job: 80,000 conversations scored offline in at
most one hour — quality rating, complexity rating and 256-d embedding per item,
with Qwen3.5-2B as scorer and the 256-d projection of
[Section 19.3](03_encoders.md#sec_lm_text_embeddings) or Qwen3-Embedding-0.6B as
embedding model. **Storage** is the committed `lm-ch07-instr-pool`: 80,000 × 256
floats at 4 bytes is about 82 MB before compression, beside the source texts;
the commit makes the selection arms runnable on CPU without the scorer.

The **selection fit** is a two-minute CPU job (tier, farthest-first traversal,
budget truncation, length-matched control). The **arm runs** are three runs of
at most four minutes each — three million supervised tokens, packed rows of
2,048, full fine-tuning at learning rate $10^{-5}$ and cosine decay on
Qwen3-0.6B-Base. The **judge** is Qwen3.8-27B in RedHat's W4A16 build on one
24 GB card for the 200-pair win rate. The **fallback** is a 30,000-conversation
pool if the precompute misses the hour, with tier and budget reported at the
smaller pool. The ledger counts the precompute's scorer and embedding calls and
tokens, the pool storage, selection CPU time, arm tokens and steps, and judge
calls; the precompute is amortized over every arm, and a changed scorer or
embedding model is a new pool version recorded in the data card.

### Reading the Section's Claims <a id="instr-reading" name="instr-reading"></a>

The claims have the chapter's four-field form: comparison, metric, paired
interval, seed or resample rule. The **curation claim**: C beats R on IFEval
prompt-level strict outside the paired interval (curated versus random at the
same supervised-token budget; paired over evaluation items; three seeds if time
allows, else one seed with three evaluation resamples). The **length
decomposition**: R_len sits between C and R, and C against R_len is curation
beyond length; read C against R for the practitioner's total, C against R_len
for the claim the section defends.

The **metric claim**: GSM8K is within noise on every arm — curation neither
helps nor hurts arithmetic at this budget. The **flag-rate claim**: the
decontamination flag rate is zero on every arm by the filter's own definition.
The **supporting-evidence claim**: the 200-pair judged win rate is supporting
only because scorer and judge share a family; the strong claims are on IFEval
and GSM8K. The **negative claims** are part of the record: the n-gram filter is
not a guarantee (19% detection at $\rho = 0.5$); the rating is a ranker, not a
probability; quality proxies length and the length-matched arm is the control;
scorer and judge share a family; the licence audit is not legal advice.

### What the Section Establishes, Continued <a id="instr-closing2" name="instr-closing2"></a>

The procedure — score, tier, traverse, truncate to supervised tokens,
length-match the control, decontaminate — transfers across pools and students;
the gain's size does not. The cost is one precompute hour plus minutes per arm,
amortized over many arms; a one-off reader uses the committed
`lm-ch07-instr-pool` and pays only minutes. Tables must name the metric (IFEval
prompt-level strict, GSM8K, or the 200-pair win rate).

### The Decomposition in Practice <a id="instr-decomp" name="instr-decomp"></a>

Suppose the three arms' IFEval scores were R = 0.42, R_len = 0.46 and C = 0.50
(illustrative). The total gap C against R is 0.08; the length effect R_len
against R is 0.04; the curation effect C against R_len is 0.04; half the gap is
length and half is curation — the quality-complexity ranking and farthest-first
diversity at fixed length. The order matters: (C − R) = (C − R_len) +
(R_len − R), and the intervals are paired on the same evaluation items, so a
term whose interval straddles zero is declined. Confounds the decomposition
does not remove: the embedding's length correlation (distances partly encode
length) and the scorer's prompt-dependent length proxy; the exercise's
length-controlled embedding and second scorer are the next controls. The
curation half is a claim about instruction following, since GSM8K is within
noise on every arm; the win rate is not decomposed.

### What the Notebook Measures <a id="instr-notebook" name="instr-notebook"></a>

Notebook: Qwen3-0.6B-Base with the Section 24.2 recipe; 80,000 smol-smoltalk
conversations scored offline in a T2 precompute of at most one hour and committed
as `lm-ch07-instr-pool` with quality, complexity and a 256-d embedding per item.
Arms R (random), R_len (random, length-matched), C (quality × complexity,
farthest-first in top 30%) at three million supervised tokens, full fine-tuning,
$10^{-5}$, cosine decay, packed rows of 2,048, three seeds if time allows else
one seed with three evaluation resamples; optional M adds 3,000 decontaminated
Magpie pairs from Qwen3-1.7B. Checks: planted 8-gram 3 of 1,000 with zero false
positives; `llm_rating` in [1, 5] and batch-size invariant to $10^{-3}$;
farthest-first equals exhaustive search on 12 points; `budget_subset` within one
item; histogram L1 0.05; byte-identical manifests; harness decontamination.
Claims: C beats R on IFEval prompt-level strict, R_len between, GSM8K within
noise, flag rate zero. Scorer Qwen3.5-2B and judge Qwen3.8-27B share a family,
so strong claims rest on IFEval/GSM8K and the 200-pair win rate is supporting.
Curated mixture becomes `lm-sft-mix-v1` with `val`/`prompt_pool` re-screened.

### Summary <a id="summary-3" name="summary-3"></a>

- Instruction data comes from four source kinds — human-written (Tulu 3, Dolly,
  OASST1, No Robots), templated, model-generated (Self-Instruct from seeds,
  Magpie from the user-turn opener) and hybrid; licences are read live from the
  Hub API with the date, row-level terms checked against dataset-level, and
  generator revision and sampling parameters stored with generated rows.
- `d2l.llm_rating` gives a conditional expected rating in $[1,5]$ by
  renormalizing digit-token probabilities 1–5 (batch-size invariant to
  $10^{-3}$); quality times complexity ranks the pool, the top 30% quality tier
  is the filter, and farthest-first within it is a 2-approximation to k-center
  with an outlier tendency.
- "The same amount of data" means the same supervised-token budget within one
  item; R_len is random but matched to C's length histogram to L1 distance 0.05,
  so C vs R_len is curation beyond length, R vs R_len is length, and C vs R is
  the total.
- Decontamination hashes 8-grams of prompts, responses, validation and the
  prompt pool against every evaluation set; detection probability is
  $1-\exp(-(L-n+1)\rho^n)$: at $L=60$, $n=8$, 22.8 survivors at $\rho=0.9$, 3.05
  at $\rho=0.7$, 0.21 at $\rho=0.5$ (about 19%); the planted 8-gram in 3 of
  1,000 texts is found with zero false positives and the harness oracle flags
  the identical set.
- Magpie generates pairs by continuing the user-turn opener; optional arm M adds
  3,000 decontaminated Magpie pairs from Qwen3-1.7B behind a flag, and the
  generator's style and errors transfer with its output; synthetic data narrows
  the distribution, so the arm is optional and reported without a direction.
- The notebook compares R, R_len and C at three million supervised tokens on
  Qwen3-0.6B-Base with the Section 24.2 recipe and a committed
  `lm-ch07-instr-pool` (80,000 conversations scored offline); C ahead on IFEval
  prompt-level strict with R_len between and GSM8K within noise; flag rate zero
  on every arm.
- Because the scorer (Qwen3.5-2B) and judge (Qwen3.8-27B) share a family, strong
  claims rest on IFEval and GSM8K and the 200-pair judged win rate is supporting
  evidence; the curated mixture becomes `lm-sft-mix-v1` with `val` and
  `prompt_pool` re-screened.
- Checks are exact where they can be (planted 8-gram, rating range and batch
  invariance, farthest-first vs exhaustive search on 12 points, budget within
  one item, histogram L1 0.05, byte-identical manifests, harness oracle), and T1
  is three runs of at most four minutes plus a two-minute selection fit.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(derive) The detection curve and test overlap.** Compute expected survivors
   $(L-n+1)\rho^n$ and detection probability for $L=60$, $n=8$ at
   $\rho=0.5,0.7,0.9$ (0.21, 3.05, 22.8; 19%, 95%, certain); compare $n=4$ and
   $n=12$ at $\rho=0.5$; derive expected test overlap at a given contamination
   rate and evaluation-set size.
1. **(derive) The farthest-first bound.** Derive the 2-approximation guarantee
   for k-center and construct a small instance where farthest-first picks an
   outlier.
1. **(derive) The expected rating and length matching.** From digit
   probabilities (0.05, 0.10, 0.20, 0.40, 0.25) compute 3.70 and mass 1.00; show
   scaling the digits to total 0.8 leaves the conditional rating unchanged;
   show L1 distance is twice total variation and construct a 20-length match
   within L1 0.05.
1. **(check) Planted 8-gram and budget truncation.** Plant an 8-gram in 3 of
   1,000 texts, measure detection and false positives on a shuffled control,
   repeat at $\rho=0.5$; verify `d2l.budget_subset` is within one item of the
   budget on ten selections.
1. **(measure) Selection variants.** Stratify C by source at the same budget and
   report over/under-weighted sources; sweep cluster counts for diversity and
   embedding dimensions 64/128/256; re-score the pool with a second scorer and
   report whether C's gain over R_len survives.
1. **(open) Curriculum and verifier.** Order the curated set by complexity and
   train with a curriculum against uniform order; on a task with an exact
   verifier, compare verifier-filtered selection with scored selection at the
   same budget.

## Low-Rank Adaptation <a id="sec_lm_lora" name="sec_lm_lora"></a>

Take one weight delta from the full fine-tuning of [Section 24.1](#sec_lm_full_finetuning)
and look at its singular values: they fall off within a few dozen directions, so
the update could be written as two thin factors. That is the low-rank update of
[Low-Rank Updates](01_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-low-rank-updates),
where a rank-<span></span>$k$ correction $BA$ has $k(m + n)$ parameters and the Eckart-Young
bound says how much of a general matrix it can represent. The opening cell wraps
one projection in a LoRA layer with $B = 0$, shows the output is unchanged,
trains it for a hundred steps, and merges the factors back exactly. The
questions: how many weights need to move, how the factors should be scaled and
trained, and what to do when even the frozen weights do not fit — answered by
[Section 24.5](#sec_lm_qlora).

### The Low-Rank Layer <a id="lora-layer" name="lora-layer"></a>

`d2l.LoRALinear` wraps a frozen linear weight
$W \in \mathbb{R}^{d\_{\text{out}} \times d\_{\text{in}}}$. It adds two
trainable factors $A \in \mathbb{R}^{r \times d\_{\text{in}}}$ and
$B \in \mathbb{R}^{d\_{\text{out}} \times r}$, with $A$ initialized uniformly
and $B$ at zero, so at the start the adapted model equals the base model. The
forward pass is

$$y = W x + \gamma B (A x), \qquad \gamma = \frac{\alpha}{r},$$

and the update is $\Delta W = \gamma B A$. The adapters stay in fp32 on a bf16
base: the frozen weight is cast for the matrix product, while the small factors
keep the precision in which updates are not absorbed. `merge()` folds the
update into the weight in fp32 and casts once; `unmerge()` subtracts the same
product, restoring the original to within four ulp and bit-exactly when the
original was kept; `merged_weight` returns the merged tensor for a quantized
base without mutating the checkpoint. `d2l.lora_disabled` switches every adapter
off for a forward pass — the reference policy of
[Chapter 25](09_rl.md#chap_lm_rl) at no extra memory: the reference is the same
weights with adapters off, not a second copy. The state dict stores $A$, $B$,
rank, alpha, scaling rule and target names, and round-trips.

```python
layer = d2l.LoRALinear(base, r=16, alpha=32)   # B starts at zero
y0 = layer(x)                                  # equals base(x) bitwise
out = layer(x)
layer.merge()                                  # W += (alpha / r) B A
```

A layer costs $r(m + n)$ parameters for a weight of shape $m \times n$. On
Qwen3-0.6B, adapting every linear layer (query, key and value with $H\_{kv} = 8$
and $H = 16$, output, and the three feed-forward matrices including the gate) at
rank 16 gives 10.09M trainable parameters, 1.7% of the 596,049,920 total.
Targets matter as much as rank: attention only and attention plus MLP are
compared at matched parameter counts, since all seven linear layers at small
rank can use fewer parameters than attention alone at large rank. Names differ
between Hugging Face and the book (`q_proj` is `W_q`, `gate_proj` is `W_g`, and
so on); `d2l.LORA_TARGETS` is the single mapping.

### Scale, Rank and Learning Rate <a id="lora-scale" name="lora-scale"></a>

The scaling $\gamma$ decides how large one optimizer step is and interacts with
the optimizer. Under SGD, one step from $B = 0$ changes the output by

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
Changing $r$ at fixed $\alpha / r$ silently changes the scale, and comparing two
ranks at one learning rate compares two effective step sizes, because the
optimum learning rate moves with rank; under $\alpha / r$ the best learning rate
varies by less than a factor of two across ranks and the first 50 steps nearly
coincide.

The two factors also need not learn at the same rate. Under SGD, after two
steps the ratio of their coefficient norms is

$$\frac{\lVert c\_A \rVert}{\lVert c\_B \rVert} \approx \eta\_A \eta\_B \gamma^2 \lVert g \rVert^2 \lVert x \rVert^2,$$

so balancing the factors wants $\eta\_B / \eta\_A$ to grow with width; LoRA+'s
practical recommendation is a fixed ratio up to about 16. The best LoRA learning
rate is about ten times the full fine-tuning rate, tested with ratio {1, 16} at
rank 16.

### Merging and Precision <a id="lora-merge" name="lora-merge"></a>

Merging is exact in real arithmetic and lossy in bf16. The absorbed delta is
lost when it falls below half an ulp of the base weight, the threshold of
[Section 24.1](#sec_lm_full_finetuning); a delta small relative to a projection's
large weights can vanish if the sum is computed and rounded in bf16. Merge in
fp32 and cast once, or serve unmerged, and check both paths in `eval()`: with
dropout above zero, merged and unmerged outputs agree only in evaluation mode.
The checks: in fp32 the merged output agrees with the unmerged one within
$10^{-5}$ of $\lVert y \rVert\_\infty$; `unmerge` returns within four ulp and is
bit-exact against the kept original; PEFT's
`LoraConfig(r=16, lora_alpha=32, target_modules='all-linear', use_rslora=...)`
gives logits within $10^{-5}$ relative in fp32 on three prompts; and the same
adapter on the book's Qwen3 checkpoint agrees within bf16 tolerance with argmax
agreement above 99.9%.

### The PEFT Relatives <a id="lora-relatives" name="lora-relatives"></a>

LoRA is one point in a family of parameter-efficient methods; the table records
what each changes rather than ranking them.

| method | what it changes | parameters per layer | mergeable |
|---|---|---|---|
| LoRA | adds rank-<span></span>$r$ factors $BA$ to $W$ | $r(m+n)$ | yes |
| PiSSA | initializes $A, B$ from the top singular directions | $r(m+n)$ | yes |
| DoRA | splits magnitude and direction of $W + \Delta W$ | $r(m+n) + n$ | yes |
| VeRA | shared random factors, trained scaling vectors | small vectors | yes |
| bottleneck adapters | adds a small bottleneck layer | $2dm$ | no |
| prefix and prompt tuning | parameters enter as virtual tokens | depends on prefix | no |
| IA³ | per-channel scaling vectors | $O(n)$ | yes |
| GaLore | optimizer state projected to low rank, all weights trainable | full weights | no |

PiSSA takes the top singular directions as initialization, so training begins
from the part of $W$ a rank-<span></span>$r$ update captures best. DoRA writes $W + \Delta W$
as a magnitude vector times a direction matrix and trains both; its direction
update is orthogonal to the direction, and `detach_norm` decides whether the
norm is fixed or trained. VeRA shares random factors across layers and trains
only small scaling vectors; bottleneck adapters and prefix and prompt tuning
place parameters elsewhere; IA³ learns per-channel scalings; GaLore keeps all
weights trainable while projecting the optimizer state to low rank. The variants
share the layer's bookkeeping — target names, merge rules, disabled-adapter
context — and PEFT's implementation is the reference.

### Why Low-Rank Updates Work <a id="lora-why" name="lora-why"></a>

The observation is empirical: take the weight delta of a full fine-tuning run
and read its singular values; they fall off within a few dozen directions, so
the delta can be approximated by a low-rank matrix without losing most of its
energy. The mathematical statement is the Eckart–Young bound of
[Low-Rank Updates](01_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-low-rank-updates):
among matrices of rank at most k, the best approximation to a matrix with
singular values σ₁ ≥ σ₂ ≥ … is the truncation to its top k singular pairs, and
the error is the tail — σ_{k+1} in spectral norm, the square root of the tail's
squared singular values in Frobenius norm. If the spectrum decays fast, the top k
directions capture the delta's energy and the tail is small.

The **accounting**: a rank-k correction ΔW = BA to a weight of shape m × n has
k(m + n) parameters against mn. The ratio $k(m + n)/(mn) = k(1/m + 1/n)$ is the
fraction of the weight's parameters needed: for a 1,024 × 1,024 weight at k = 16
the correction is 32,768 against 1,048,576, three percent; for a rectangular
2,048 × 1,024 weight at k = 16 it is 49,152 against 2,097,152, 2.3 percent.
Rank 16 on every linear layer of Qwen3-0.6B is 10.09 million parameters, 1.7
percent of the model.

**Why the delta is low-rank** is not a theorem about every run but the
**intrinsic-dimension** view: fine-tuning moves weights in a subspace much
smaller than the parameter space, and a low-rank parameterization restricts the
movement to that kind of subspace — BA spans a k-dimensional row space and
column space, a linear map of rank at most k. A full fine-tuning delta is
generally full rank, but its energy concentrates in leading directions; the
truncation keeps the energy and drops the tail. The opening cell measures the
singular spectrum and the captured energy.

**What the restriction costs** is expressivity: a rank-k update cannot represent
a delta with significant energy beyond the k-th direction, and the rank is the
trade-off hyperparameter. The sweep puts attention plus MLP at rank 8 inside the
full fine-tuning's interval, attention-only below it at matched parameters, and
the rank curve flattens where the delta's spectrum flattens. The **forgetting**
analogue: the update's rank bounds the displacement's directions, and
[Section 24.7](#sec_lm_merging) treats adapters as the small mutable part of a
frozen model.

### The Low-Rank Layer in Detail <a id="lora-layer-detail" name="lora-layer-detail"></a>

A (r × d_in) reduces the input to rank r and B (d_out × r) expands it; the
product has rank at most r. A is uniform in the kaiming range, B is zero, so at
step 0 ΔW = 0 and the output equals the base bitwise; A's first gradient is zero
($\partial L/\partial A = \gamma B^{\top} g x^{\top}$), so step 1 moves only B.
Frozen weights are cast to bf16; A and B stay fp32 to avoid absorption.
B(Ax) costs $d\_{\text{out}}r + r d\_{\text{in}}$ multiply-adds per token.
`merge()` folds in fp32; `unmerge()` restores within four ulp; `merged_weight`
does not mutate the checkpoint; `lora_disabled` reproduces base logits; the
state dict stores A, B, r, alpha, scaling rule and target names. Gradients:
$\partial L/\partial B = \gamma g(Ax)^{\top}$, checked against autograd to
$10^{-6}$.

### Initialization: Zero B, Uniform A and PiSSA <a id="lora-init" name="lora-init"></a>

Zero B makes the adapted model equal the base at step 0 and makes the first
step's output change the scaling formula above. Uniform A is in the
kaiming-uniform range of the layer's inputs, of order $1/\sqrt{d\_{\text{in}}}$,
keeping Ax's scale comparable to x's so B's gradient is well-scaled; Gaussian A
and zero A appear in implementations, with uniform the notebook default. The
checks are output equality at step 0 and the gradient formulas.

**PiSSA** takes the singular decomposition of W, uses the top r singular pairs
as initial A and B, and freezes the residual W minus the captured part. Training
begins from the part of W a rank-r update captures best rather than from zero.
The **capture ratio** is the top r pairs' energy $\sum\_{i \le r} \sigma\_i^2 / \sum \sigma\_i^2$; a random initialization starts with captured part zero and
learns it, PiSSA starts with it captured and learns the correction. Other
initializations: OLoRA initializes from an orthonormal basis of the leading
singular vectors; LoftQ ([Section 24.5](#sec_lm_qlora)) absorbs the quantized
base's error; LoRA-GA aligns with the gradient's leading directions. The check:
for zero-B initializations the output equals the base at step 0; for PiSSA the
factor singular values equal the captured singular values, and the step-0 output
is not the base — a real initial update — so the capture ratio is the check.

### Scaling and Optimizer Interaction in Detail <a id="lora-scale-math" name="lora-scale-math"></a>

SGD, one step from B = 0: the output change is
$y \mapsto y - \eta\gamma^2 (Ax)^{\top} g (Ax)$, scaling as $\eta\gamma^2 r$,
so rank independence needs $\gamma\propto1/\sqrt{r}$. Adam normalizes
gradients to signs: the change scales as $\eta\gamma r c\sqrt{d\_{\text{out}}}$,
so rank independence needs $\gamma\propto1/r$. At $d\_{\text{in}}=1{,}024$,
$d\_{\text{out}}=512$, the rank-256-to-rank-1 ratio is about 200 at $\gamma=1$,
0.8 under $\alpha/\sqrt{r}$ with SGD, 17 under $\alpha/\sqrt{r}$ with Adam:
each scaling neutralizes only its optimizer. `rslora=True` selects
$\alpha/\sqrt{r}$; the default is $\alpha/r$. Under $\alpha/r$ the best rate
varies by less than a factor of two across ranks and the first 50 steps nearly
coincide; the fixed-rate slice shows $\alpha/r$ stalling while $\alpha/\sqrt{r}$
keeps improving or diverges at rank 64.

### LoRA+, Factor Learning Rates and the Ratio <a id="lora-plus" name="lora-plus"></a>

The two factors need not learn at the same rate. The **derivation** is two SGD
steps: at step 1 B moves and A does not (A's gradient is proportional to
B = 0); at step 2 A moves proportionally to B's new value. The ratio of
coefficient norms after two steps is

$$\frac{\lVert c\_A \rVert}{\lVert c\_B \rVert} \approx \eta\_A \eta\_B \gamma^2 \lVert g \rVert^2 \lVert x \rVert^2,$$

so balancing wants $\eta\_B / \eta\_A$ to grow with width; LoRA+'s practical
recommendation is a fixed ratio up to about 16, a larger rate on B than A. The
notebook tests ratio {1, 16} at rank 16 with the same total budget, sharing the
A-rate and differing in B's.

The **symmetry** makes the ratio a free choice: scaling A by s and B by $1/s$
leaves BA unchanged, so the factors' scales are arbitrary up to a redundancy
broken by optimizer steps and initialization; the ratio sets which factor moves
faster. The ratio is not a substitute for tuning the absolute rate, and the best
LoRA learning rate is about ten times the full fine-tuning rate because the
adapter's small parameter count needs a larger step.

### Target Modules and Parameter Accounting in Detail <a id="lora-targets" name="lora-targets"></a>

Qwen3-0.6B: hidden 1,024, 16 heads of 128, 8 KV heads, intermediate 3,072. At
rank 16 the per-layer counts are query 49,152; key 32,768; value 32,768; output
49,152; gate 65,536; up 65,536; down 65,536; sum 360,448; over 28 blocks
10,092,544 (1.7% of the model). Attention-only rank 16 is 163,840 per layer
(4.59M) and all-linear rank 8 is 5.05M — the matched-parameter comparison;
attention-only underperforms. Memory: frozen 0.6B bf16 = 1.19 GB, rank-16
all-linear adapters at 16 bytes = 0.16 GB, static total about 1.35 GB against
9.5 GB full fine-tuning, leaving T1's 12 GiB for activations and logits.
`d2l.LORA_TARGETS` maps names; the parameter-count check guards missing
projections.

### Merging, Precision and Serving in Detail <a id="lora-merge-detail" name="lora-merge-detail"></a>

Merge computes $W' = W + \gamma BA$ in fp32 and casts once; unmerge subtracts
and restores W within four ulp (bit-exact when kept). Near a base weight of 0.01
the bf16 ulp is $6.1\times10^{-5}$, so deltas below about $3\times10^{-5}$
vanish in a bf16 sum; with $\gamma=2$ and factor entries of order 0.01–0.1,
product entries $10^{-3}$–<span></span>$10^{-2}$ are partly lost in bf16. Checks: fp32
merged vs unmerged within $10^{-5}$ of $\lVert y\rVert\_\infty$; unmerge within
four ulp; PEFT logits within $10^{-5}$ relative in fp32 on three prompts; the
book checkpoint within bf16 tolerance with argmax above 99.9%. Merged serving is
free at inference; unmerged adds $d\_{\text{out}}r + r d\_{\text{in}}$
multiply-adds per token per layer and is what multiple adapters or quantization
need. Merging does not mutate the checkpoint; save the adapter.

### DoRA, VeRA, IA³ and the Adapter Family in Detail <a id="lora-variants-detail" name="lora-variants-detail"></a>

**DoRA** splits $W + \Delta W$ into magnitude m (n parameters) and a normalized
direction, trained through the low-rank update: $r(m+n)+n$ parameters per layer;
the direction update is orthogonal to the direction and `detach_norm` decides
whether m is trained. **VeRA** shares one random frozen A, B pair across layers
and trains small scaling vectors (mergeable, less expressive). **IA³** learns
per-channel scaling vectors (one for key, value and feed-forward activation),
O(n), mergeable. **Bottleneck adapters** add a down–nonlinearity–up layer at the
block output, 2dm parameters, not mergeable. **Prefix/prompt tuning** adds
virtual tokens at the input, count depending on prefix length, not mergeable.
**GaLore** keeps all weights trainable and projects the optimizer state to low
rank, not mergeable. PEFT is the reference for each variant.

### Worked Cases: Rank, Scaling and Merge by Numbers <a id="lora-worked" name="lora-worked"></a>

**Parameter counts on Qwen3-0.6B.** Per layer at rank 16: query 49,152, key
32,768, value 32,768, output 49,152, gate 65,536, up 65,536, down 65,536; sum
360,448 per layer; over 28 layers 10,092,544. At rank k the count scales: rank 1
is 630,784; rank 4 is 2,523,136; rank 8 is 5,046,272; rank 64 is 40,370,176.
Attention-only at rank 16 is 163,840 per layer, 4,587,520 over the model;
all-linear rank 8 is 5,046,272 — within 10 percent. Fractions of 596,049,920:
all-linear rank 16 is 1.69%, attention-only rank 16 is 0.77%, all-linear rank 8
is 0.85%.

**Scaling ratios.** At $d\_{\text{in}} = 1{,}024$, $d\_{\text{out}} = 512$, from
rank 1 to 256: $\gamma = 1$ gives about 200; $\alpha/\sqrt{r}$ with SGD about
0.8; $\alpha/\sqrt{r}$ with Adam about 17. The $\alpha/r$ default neutralizes
Adam and leaves SGD's r-dependence. First-step formulas: SGD's change
$\eta \gamma^2 r \sigma^2 |\langle x, x' \rangle| \lVert g \rVert$; Adam's
$\eta \gamma r c \sqrt{d\_{\text{out}}}$.

**Merge threshold.** Base weight 0.01 has bf16 ulp $6.1 \times 10^{-5}$ and
half-ulp $3.0 \times 10^{-5}$; a delta below that vanishes in a bf16 sum. At
$\gamma = 2$ and factor entries of order 0.1 the product's entries are order
0.02; at 0.01, $2 \times 10^{-4}$; at $10^{-3}$, $2 \times 10^{-6}$, below the
threshold and lost. FP32 merging keeps all products and casts once.

**Memory ledger.** Frozen Qwen3-0.6B bf16: 1.19 GB; rank-16 all-linear adapters
at 16 bytes: 0.16 GB; static total about 1.35 GB against the fully unfrozen
9.5 GB — about a factor of 7. **Step count:** the 1.5-million-token slice with
rows of 1,024 and 8 rows per step is $1.5 \times 10^6/(8 \times 1,024) \approx 183$ steps ("about 180 steps"); three seeds, 3% warm-up, linear decay; adapter
learning rate the sweep optimum, about ten times full fine-tuning's.

**Demo adapter.** `lm-lora-r1-demo` is a 150-step rank-8 adapter on the book's
Qwen3 checkpoint for
[Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving).

### Evaluation Protocol and Statistics for LoRA <a id="lora-eval-protocol" name="lora-eval-protocol"></a>

**Model and data.** Qwen3-0.6B-Base on a 1.5-million-token slice of
`lm-sft-mix-v0`, rows of 1,024 tokens, 8 rows per step (about 180 steps), 3%
warm-up, linear decay, fp32 adapters on a bf16 base, $\alpha = 32$, seeds
{0, 1, 2}.

**The live T1 slice** is what a reader reproduces: rank {4, 64} crossed with
targets {attention, all} under $\alpha/r$ at three learning rates, full
fine-tuning at two, learning-rate ratio {1, 16} at rank 16, and the fixed-rate
slice (all linear layers, ranks {1, 8, 64} under both scalings at the rank-4
optimum). **The full grid** — rank {1, 4, 16, 64} × three target sets × two
scalings × six rates — is committed as `lm-ch07-lora-sweeps`. The budget is the
same 1.5 million tokens across arms; the learning rate is swept, the rest fixed.

**Checks**: B = 0 equals the base bitwise; gradient formulas match autograd on
a 4 × 3 example to $10^{-6}$; fp32 merged against unmerged within $10^{-5}$ of
$\lVert y \rVert\_\infty$ and unmerge within four ulp; PEFT logits within
$10^{-5}$ relative in fp32 on three prompts; the book checkpoint adapter within
bf16 tolerance with argmax above 99.9%; the state dict round-trips;
`lora_disabled` reproduces the base logits exactly.

**Claims**: attention plus MLP at rank 8 lands inside the interval of
[Section 24.1](#sec_lm_full_finetuning)'s full fine-tuning; attention-only
underperforms at matched parameters; under $\alpha/r$ the best learning rate
varies by less than a factor of two across ranks and the first 50 steps nearly
coincide; and at the fixed rate $\alpha/r$ stops improving as rank grows while
$\alpha/\sqrt{r}$ keeps improving over part of the range or diverges at rank 64,
whichever the run shows. Differences count only above twice the across-seed
standard deviation; the notebook prints "agrees" or "disagrees" against each
source's claim. **Reused pieces**: `d2l.sft_train`, `d2l.render_chat`,
`d2l.ft_memory` (gaining `lora_r` and `lora_targets`), `d2l.load_qwen3`;
`lm-lora-r1-demo` for
[Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving).

**Memory slot**: T1's 12 GiB ceiling; fp32 adapters on a bf16 base are the
default, and bf16 adapters with an fp32 master are not recommended because of
absorption. **Reporting fields**: rank, target set, scaling, learning rate, seed;
validation loss curve; merged/unmerged agreement; parameter count; memory; the
claim's comparison.

### Related Methods and Contrasts <a id="lora-relations" name="lora-relations"></a>

**Against full fine-tuning ([Section 24.1](#sec_lm_full_finetuning)).** The
question is whether a low-rank update matches the full one within noise (rank 8,
attention plus MLP, inside the interval). Its ledger and absorption arguments
carry over: adapters fp32 because of absorption, frozen base bf16, memory saving
from 9.5 GB to 1.35 GB. Forgetting is the same question; the rank bounds the
update's directions.

**Against QLoRA ([Section 24.5](#sec_lm_qlora)).** QLoRA stores the frozen base
in four bits and trains adapters in sixteen: the layer is the same, the base's
storage changes; the adapter's precision policy mirrors QLoRA's.

**Against the PEFT relatives.** PiSSA (initialization), DoRA
(magnitude-direction), VeRA (shared factors), bottleneck adapters, prefix and
prompt tuning, IA³, GaLore — the shared bookkeeping is the layer's, the
differences are what each changes.

**Against optimization methods.** GaLore projects the optimizer state, LoRA the
weight; complementary axes, GaLore saving optimizer memory and LoRA saving the
whole trainable state.

**Against the RL chapters.** A LoRA policy uses `lora_disabled` as its
reference — base weights with adapters off, at no extra memory — and the rank
bounds the policy's displacement from the base, a parameter-space KL-like
constraint.

**Against low-rank linear algebra.** The Eckart–Young bound is the mathematical
reference: truncation error is the tail of the singular spectrum, and the
low-rank update is its trainable version.

### Limits of the Evidence <a id="lora-limits" name="lora-limits"></a>

The evidence is one model, one slice and about 180 steps. **Scale:** Qwen3-0.6B
on 1.5 million tokens; the committed grid is the larger evidence for scaling
behavior, while accuracy claims are the slice's. **Fixed $\alpha$:** 32
throughout; a different $\alpha$ would move the effective rate. **Seeds:**
{0, 1, 2}; differences count only above twice the across-seed standard
deviation, and "agrees" states the interval's role rather than equality.
**Tolerances:** exact (bitwise at B = 0), fp32 merge within $10^{-5}$ of
$\lVert y \rVert\_\infty$, PEFT within $10^{-5}$ relative in fp32, book
checkpoint within bf16 tolerance with argmax above 99.9%; an adapter at another
precision would fail for reasons the tolerance does not cover. **Scaling
derivations** are first-step statements; the best-rate variation and the
first-50-steps coincidence are empirical. **Variants:** the relatives table is a
map, not a benchmark; no DoRA, VeRA or IA³ accuracy claim is made.

### Open Questions: Low-Rank Adaptation <a id="lora-open" name="lora-open"></a>

- **What the rank adapts to:** the useful rank grows with task complexity and
  data size in the literature; a scaling law for rank against intrinsic
  dimension and budget is not derived here.
- **Scaling generality:** the one-step derivations cover SGD and Adam at
  B = 0; whether a rank-independent scaling exists for any optimizer, and
  whether the best rate's rank variation is a first-step artifact, is open.
- **Initialization:** zero-B is the default; PiSSA, OLoRA and LoftQ start
  elsewhere. Which initialization is better at which rank, and whether the gain
  survives training, is the capture-ratio question.
- **Adapter combination:** merging two adapters trained on different tasks (the
  task-vector arithmetic of [Section 24.7](#sec_lm_merging)) — which pairs
  compose and which interfere — is untested.
- **LoRA in the RL loop:** whether the adapter's rank bounds policy drift in the
  KL sense, and whether RL dynamics with a low-rank policy differ, bridges to
  [Chapter 25](09_rl.md#chap_lm_rl).
- **Quantized bases and the merge:** whether a quantized base's merged weight
  is meaningful, and how the delta interacts with the quantization grid, is
  [Section 24.5](#sec_lm_qlora)'s question and the `merged_weight` hook.

### A Checklist for a LoRA Run <a id="lora-checklist" name="lora-checklist"></a>

1. **Pick the target set and count parameters.** Seven projections; r(m + n)
   per layer and trainable fraction; check the expected sum with names mapped by
   `d2l.LORA_TARGETS`.
2. **Choose the scaling for the optimizer.** $\alpha/r$ (default) or
   $\alpha/\sqrt{r}$ (`rslora=True`); re-derive the first-step scaling; remember
   changing r at fixed $\alpha/r$ changes the effective step size.
3. **Set adapter precision.** fp32 adapters on a bf16 base (absorption
   argument); T1's 12 GiB ceiling; bf16 adapters with an fp32 master are not
   default.
4. **Initialize as the section does.** A uniform in the kaiming range, B = 0 so
   the adapter starts at the base bitwise; PiSSA and others are alternatives
   with their own checks.
5. **Tune the learning rate at adapter scale.** About ten times the full
   fine-tuning rate; sweep on validation.
6. **Test the factor learning-rate ratio.** LoRA+ ratio {1, 16} at rank 16; the
   paired comparison at the same budget.
7. **Run the checks first.** B = 0 bitwise; gradients to $10^{-6}$; PEFT logits
   within $10^{-5}$ relative in fp32; state dict round-trip; `lora_disabled`
   reproduces base logits.
8. **Merge in fp32 and cast once, or serve unmerged.** Check in `eval()` within
   $10^{-5}$ of $\lVert y \rVert\_\infty$; unmerge within four ulp, bit-exact
   against the kept original.
9. **Keep the adapter separable.** The checkpoint stores A, B, rank, alpha,
   scaling rule and target names; the merged weight is a runtime tensor.
10. **Report the four fields.** Rank, target set, scaling, learning rate and
    seed; parameter count; memory; seed spread against the claim's band; the
    "agrees" or "disagrees" verdict.

### What the Section Establishes <a id="lora-closing" name="lora-closing"></a>

The section's exact content is a layer and a scaling rule. `d2l.LoRALinear` adds
A (r × d_in) and B (d_out × r) with B = 0 and A uniform, computes
$y=Wx+\gamma B(Ax)$ with $\gamma=\alpha/r$, keeps adapters fp32 on a bf16 base,
and supports merge, unmerge, `merged_weight` and the `lora_disabled` reference
context. A layer costs $r(m+n)$ parameters; rank 16 on all linear layers of
Qwen3-0.6B is 10.09M, 1.7%, with attention-only rank 16 and all-linear rank 8 the
matched comparison. Under SGD one step scales as $\eta\gamma^2 r$ and needs
$\gamma\propto1/\sqrt{r}$; under Adam as $\eta\gamma r$ and needs
$\gamma\propto1/r$; the default $\alpha/r$ or $\alpha/\sqrt{r}$ (`rslora=True`).
The LoRA+ ratio balances the factors ($\eta\_B/\eta\_A$ up to about 16), and the
best LoRA learning rate is about ten times full fine-tuning's. Merge in fp32 and
cast once or serve unmerged; bf16 merging loses deltas below half an ulp, and
dropout makes merged and unmerged agree only in evaluation mode. The relatives
table covers PiSSA, DoRA, VeRA, bottleneck adapters, prefix and prompt tuning,
IA³ and GaLore by what each changes and whether it merges.

The notebook trains ranks and target sets on the 1.5M-token slice, checks the
layer against PEFT and the book checkpoint, and reports the four claims: matched
accuracy, attention-only underperformance, learning-rate rank variation below
two, and fixed-rate behavior of the two scalings. Read the rank-8 claim as the
quantification at this model, slice and budget.

### An Annotated Example: One LoRA Layer by Numbers <a id="lora-example" name="lora-example"></a>

Take $W = [[1, 2], [3, 4]]$, $r = 1$, $\alpha = 2$ so $\gamma = 2$, and
$A = [[0.1, 0.2]]$, $B = [[0.5], [-0.5]]$. Then
$BA = [[0.05, 0.1], [-0.05, -0.1]]$ and
$\gamma BA = [[0.1, 0.2], [-0.1, -0.2]]$. The merged weight is
$W' = W + \gamma BA = [[1.1, 2.2], [2.9, 3.8]]$. For $x = [1, 1]$: base output
$Wx = [3, 7]$; adapter term $Ax = 0.3$, $B(Ax) = [0.15, -0.15]$,
$\gamma B(Ax) = [0.3, -0.3]$, so adapted output is $[3.3, 6.7]$, and the merged
weight times x gives the same $[3.3, 6.7]$. That equality is the merge's
definition.

**Parameter count:** $r(m + n) = 4$ for a 2 × 2 weight — full rank, the case
where LoRA's saving is nil. At real sizes m = 2,048, n = 1,024, r = 16, the
correction is 49,152 against 2,097,152, 2.3 percent.

**Zero-B start:** with B = 0 the product is zero and the output equals the
base's bitwise; A's first gradient is zero because B = 0, so the first step
moves only B. **Scaling:** at $\alpha = 32$, r = 16, $\gamma = 2$; changing r to
8 at the same $\alpha$ sets $\gamma = 4$, doubling the step size.

**Absorption check:** merged entries are order 1 to 4; bf16 ulp near 1 is
0.0078 and near 4 is 0.031; deltas of order 0.1 are well above half-ulp, so a
bf16 merge keeps them. At a base weight of 0.01 and a delta of $10^{-5}$ the
half-ulp is $3 \times 10^{-5}$ and the delta is lost; fp32 merging keeps it.
**Unmerge** restores $[[1, 2], [3, 4]]$ exactly in real arithmetic, within four
ulp in fp32, bit-exact if the original was kept.

### Notation for This Section <a id="lora-notation" name="lora-notation"></a>

W is the frozen weight $d\_{\text{out}} \times d\_{\text{in}}$ (m × n); A is
r × d_in, B is d_out × r; r is rank, $\alpha$ the LoRA alpha, $\gamma = \alpha/r$
or $\alpha/\sqrt{r}$ the scaling. Forward $y = Wx + \gamma B(Ax)$; update
$\gamma BA$. $\eta$ is learning rate, $\eta\_A$, $\eta\_B$ the factors' rates, g
the output gradient, x the input, $\sigma$ the SGD input scale, c the Adam
constant, $c\_A$, $c\_B$ the coefficient norms. Singular values are $\sigma\_i$;
the rank-k truncation is the Eckart–Young approximation. Parameters per layer:
$r(m+n)$ for LoRA and PiSSA, $r(m+n)+n$ for DoRA, O(n) for IA³, 2dm for
bottleneck adapters. Targets are the seven projections mapped by
`d2l.LORA_TARGETS`. The state dict records A, B, r, alpha, scaling rule and
target names; tolerances are bitwise at B = 0, $10^{-6}$ for gradients, $10^{-5}$
of the output supremum norm for fp32 merge, four ulp for unmerge, $10^{-5}$
relative for PEFT, and bf16 tolerance with argmax above 99.9% for the book
checkpoint.

### The Sweep Grid and Its Reading <a id="lora-sweeps-detail" name="lora-sweeps-detail"></a>

The committed grid `lm-ch07-lora-sweeps` is rank {1, 4, 16, 64} times three
target sets times two scalings times six learning rates; each cell holds the
validation loss and three-seed spread. **Reading by rank** answers capacity:
plot best validation loss per rank; under $\alpha/r$ the curve either stops
improving (fixed-rate behavior) or is nearly flat (at the optimum rate), and the
notebook reports both; under $\alpha/\sqrt{r}$ the slope is the claim, with the
rank-4 three-seed band as the yardstick. **Reading by targets** answers the
matched-parameter question: attention-only rank 16 against all-linear rank 8
(within 10 percent parameter count). **Reading by scaling** answers the
fixed-rate question: at the rank-4 optimum, the two scalings' rank curves
diverge as rank grows; read the pair at the fixed rate, not each one's best
rate. **Reading by rate** answers the optimum: the six-rate grid is coarse
enough to see the optimum's movement, not the optimal value; under $\alpha/r$ it
varies by less than a factor of two across ranks. Quote a cell with its rank,
target set, scaling, rate and seed spread.

### Memory and Throughput of Adapters in Detail <a id="lora-memory-detail" name="lora-memory-detail"></a>

Frozen Qwen3-0.6B bf16 is 596,049,920 × 2 = 1.19 GB; rank-16 all-linear
adapters at 16 bytes are 0.16 GB (rank 64: 40.37M = 0.65 GB); static total
about 1.35 GB (1.84 GB at rank 64) against 9.5 GB full fine-tuning. Activations
are the same order as the full arm's for the same row length; the logits term is
about 1.5 GB at rows of 1,024 (6.2 GB at 4,096 tokens). T1's 12 GiB holds base,
adapters, activations and logits. The unmerged forward adds the same 360,448
multiply-adds per token per layer as the parameter count — a few percent at rank
16, growing with rank; merged, it is zero. Merged for one adapter; unmerged for
multiple adapters sharing a base, or memory-constrained serving; merge in fp32.

### Deploying Adapters: Merged, Unmerged and Multiple <a id="lora-deploy" name="lora-deploy"></a>

**One adapter, merged:** the adapter folds into the base weight; the served model
is dense and of base shape; merged and unmerged outputs agree within $10^{-5}$ of
$\lVert y \rVert\_\infty$ in fp32 and the bf16 cast keeps deltas above half-ulp;
the serving system knows nothing of LoRA. **One adapter, unmerged:** base frozen,
factors separate, forward computes $Wx + \gamma B(Ax)$; the base is shared, the
adapter is a small state dict that can be loaded and unloaded, at the cost of
extra multiply-adds; `lora_disabled` gives the base policy at any moment.
**Many adapters on one base:**
[Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving)
is the section for this shape — several adapters share the frozen base in the
unmerged path and the batched forward selects per request; `lm-lora-r1-demo` is
the demo; memory is one base plus adapter state dicts. **Quantized bases:** a
four-bit base cannot merge in bf16; `merged_weight` returns the merged tensor
without mutating the checkpoint, and [Section 24.5](#sec_lm_qlora) dequantizes
inside the matmul. **Deployment checklist:** the state dict names rank, alpha,
scaling rule and targets; merge in fp32 and cast once; check merged against
unmerged in evaluation mode; keep the adapter separable; the serving
configuration names which shape it runs.

### Reading the Section's Claims <a id="lora-reading" name="lora-reading"></a>

The claims have the four-field form: comparison, metric, band, seed rule. The
**matched-accuracy claim**: attention plus MLP at rank 8 lands inside the
interval of [Section 24.1](#sec_lm_full_finetuning)'s full fine-tuning at the
same 1.5-million-token budget, on validation loss, with three seeds and the
"above twice the across-seed standard deviation" threshold — a statement about
the interval, not equality. The **attention-only claim**: attention-only rank 16
underperforms all-linear rank 8 at matched parameters (within 10 percent
trainable count) on the same budget. The **learning-rate claim**: under
$\alpha/r$ the best rate varies by less than a factor of two across ranks and
the first 50 steps nearly coincide. The **fixed-rate claim**: at the fixed rate
$\alpha/r$ stops improving while $\alpha/\sqrt{r}$ keeps improving or diverges
at rank 64, whichever the run shows — quote the measured direction, not the
disjunction.

The **negative claims**: bf16 merging loses deltas below half an ulp; dropout
makes merged and unmerged agree only in evaluation mode; changing r at fixed
$\alpha/r$ changes the effective step size; the relatives table is a map, not a
benchmark. The **reporting discipline** is the "agrees"/"disagrees" printed
against each source's claim; quote the verdict with the claim.

### What the Section Establishes, Continued <a id="lora-closing2" name="lora-closing2"></a>

The layer, scaling rule, checks and sweep reading are model-independent; the
rank's number is not — recompute per-layer counts from the model's dimensions
and re-run the sweep. Costs: 1.35 GB static vs 9.5 GB, adapters 1.7% of
parameters at rank 16, merged serving free; the unmerged path's extra
multiply-adds are the price of many adapters. Practical rule: init at zero so
the base is the start, keep adapters fp32, pick scaling by optimizer, tune rate
at adapter scale, merge in fp32 and check in evaluation mode, keep the adapter
separable. Numbers: 10.09M parameters at rank 16 (1.7%), 1.35 GB vs 9.5 GB,
$\gamma=\alpha/r$ under Adam and $\alpha/\sqrt{r}$ under SGD, LoRA+ ratio up to
16, adapter lr about 10× full fine-tuning, rank-8 matched arm inside the full
interval — all at one model, 1.5M tokens and about 180 steps.

### Rank, Data and the Intrinsic Dimension <a id="lora-rank-data" name="lora-rank-data"></a>

**The intrinsic-dimension hypothesis**: adaptation to a task lives in a subspace
much smaller than the parameter space; a low-rank parameterization restricts
each layer's update to such directions. The opening cell tests it by spectrum:
a full fine-tuning delta's singular values fall off within a few dozen
directions, and the rank the sweep needs is that spectrum's knee.

**What the rank bounds**: ΔW = γBA has rank at most r, so its column space lies
in B's r-dimensional span and its row space in A's. A task needing a rank-k
direction cannot be represented at r < k; a delta whose spectrum concentrates in
a few directions is well represented at small r. The sweep's rank curves flatten
where the delta's spectrum flattens.

**Interaction with data**: the literature reports the useful rank grows with task
complexity and training-set size; more data lets the adapter use more directions,
while simpler tasks need fewer. The notebook's slice is 1.5 million tokens,
small enough that rank-8 all-linear is the matched arm; a reader with more data
should sweep the rank on the larger set.

**Interaction with targets**: the rank is per layer and the seven projections'
spectra differ; a per-target rank allocation is finer than the section's
matched-parameter comparison (attention-only rank 16 against all-linear rank 8,
asking where the budget goes — more rank on fewer projections or less rank on
more). **Rank's cost** is linear: r(m + n) per layer, so doubling rank doubles
adapter parameters and memory: rank 16 is 1.7 percent of the model, rank 64 is
6.8 percent, and the ledger's 0.16 GB becomes 0.65 GB.

### What the Notebook Measures <a id="lora-notebook" name="lora-notebook"></a>

Notebook: Qwen3-0.6B-Base on a 1.5M-token slice of `lm-sft-mix-v0`, rows of
1,024, 8 rows per step (about 180 steps), 3% warm-up, linear decay, fp32
adapters on bf16 base, $\alpha=32$, seeds {0, 1, 2}. Live T1 slice: rank {4, 64}
× targets {attention, all} under $\alpha/r$ at three learning rates, full
fine-tuning at two, ratio {1, 16} at rank 16, and the fixed-rate slice (all
linear, ranks {1, 8, 64} under both scalings at the rank-4 optimum); full grid
committed as `lm-ch07-lora-sweeps`. Checks: B = 0 equals base bitwise; gradients
match autograd on a 4 × 3 example to $10^{-6}$; fp32 merged vs unmerged within
$10^{-5}$ of $\lVert y\rVert\_\infty$, unmerge within four ulp; PEFT logits within
$10^{-5}$ relative in fp32 on three prompts; book checkpoint within bf16
tolerance with argmax above 99.9%; state dict round-trips; `lora_disabled`
reproduces base logits. Claims: attention+MLP rank 8 inside full fine-tuning's
interval; attention-only underperforms at matched parameters; under $\alpha/r$
best lr varies less than 2× across ranks and first 50 steps nearly coincide; at
fixed rate $\alpha/r$ stalls while $\alpha/\sqrt{r}$ improves or diverges at rank
64. `lm-lora-r1-demo` is committed for Section 30.9; T1 allows 12 GiB.

### Summary <a id="summary-4" name="summary-4"></a>

- `d2l.LoRALinear` adds A (r × d_in) and B (d_out × r) with A uniform and B = 0,
  computes $y=Wx+\gamma B(Ax)$ with $\gamma=\alpha/r$, keeps adapters fp32 on a
  bf16 base, and supports merge, unmerge, `merged_weight` and the
  `lora_disabled` reference context.
- A layer costs $r(m+n)$ parameters; rank 16 on all linear layers of Qwen3-0.6B
  is 10,092,544 (1.7 percent): query 49,152, key and value 32,768 each, output
  49,152, gate, up and down 65,536 each per layer; attention-only rank 16 is
  4.59M and all-linear rank 8 is 5.05M, the matched comparison.
- Under SGD one step scales as $\eta\gamma^2 r$ and needs
  $\gamma\propto1/\sqrt{r}$; under Adam as $\eta\gamma r$ and needs
  $\gamma\propto1/r$; the default is $\alpha/r$ and `rslora=True` is
  $\alpha/\sqrt{r}$; the rank-256-to-rank-1 ratio is about 200 at $\gamma=1$,
  0.8 under $\alpha/\sqrt{r}$ with SGD, 17 under $\alpha/\sqrt{r}$ with Adam.
- The LoRA+ ratio $\eta\_B/\eta\_A$ up to about 16 balances the factors, and the
  best LoRA learning rate is about ten times full fine-tuning's; under
  $\alpha/r$ the best rate varies by less than a factor of two across ranks and
  the first 50 steps nearly coincide.
- Merge in fp32 and cast once, or serve unmerged; bf16 merging loses deltas
  below half an ulp, dropout makes merged and unmerged agree only in evaluation
  mode, and the checks are $10^{-5}$ of $\lVert y\rVert\_\infty$ in fp32, four
  ulp for unmerge, PEFT within $10^{-5}$ relative, and the book checkpoint above
  99.9 percent argmax.
- The relatives table covers PiSSA (top singular initialization), DoRA
  (magnitude and direction, $r(m+n)+n$), VeRA (shared random factors, small
  vectors), bottleneck adapters (2dm), prefix and prompt tuning, IA³ (O(n) per
  channel) and GaLore (optimizer state projected).
- The notebook trains ranks and targets on a 1.5M-token slice of `lm-sft-mix-v0`
  (rows of 1,024, 8 rows per step, about 180 steps, $\alpha=32$, seeds {0, 1, 2}),
  commits the grid as `lm-ch07-lora-sweeps`, and reports attention+MLP rank 8
  inside the full fine-tuning interval, attention-only below at matched
  parameters, and the two scalings' fixed-rate behavior; T1 slot is at most
  12 GiB and `lm-lora-r1-demo` is committed for Section 30.9.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(derive) The one-step scaling rules.** Derive the SGD and Adam one-step
   output changes from B = 0, show $\gamma\propto1/\sqrt{r}$ under SGD and
   $\gamma\propto1/r$ under Adam, and evaluate the rank-256-to-rank-1 ratio at
   $d\_{\text{in}}=1{,}024$, $d\_{\text{out}}=512$ (about 200, 0.8 and 17).
1. **(derive) The LoRA+ ratio.** Derive $\lVert c\_A\rVert/\lVert c\_B\rVert$
   after two SGD steps and the learning-rate ratio it recommends.
1. **(derive) DoRA and PiSSA.** Show DoRA's direction update is orthogonal to
   the direction and what `detach_norm` drops; derive PiSSA's capture ratio and
   compare with a random initialization at the same rank.
1. **(derive) Parameters and merge equivalence.** For Qwen3-0.6B's dimensions
   compute the rank-16 counts of the seven projections (49,152; 32,768; 32,768;
   49,152; 65,536; 65,536; 65,536 per layer), the 360,448 sum and 10,092,544
   total; show $(W+\gamma BA)x=Wx+\gamma B(Ax)$ and compute the 2 × 2 toy and
   its merged weight $[[1.1, 2.2], [2.9, 3.8]]$; show changing r from 16 to 8
   at fixed $\alpha=32$ changes $\gamma$ from 2 to 4.
1. **(measure) Fixed-rate slice, LoRA+ and PEFT.** On `lm-ch07-lora-sweeps`
   report validation loss against rank for both scalings at the rank-4 optimum
   (all linear, ranks {1, 8, 64}) and state whether $\alpha/r$ stalls while
   $\alpha/\sqrt{r}$ improves or diverges at rank 64; compare ratio {1, 16} at
   rank 16; check PEFT logits within $10^{-5}$ relative in fp32 and the book
   checkpoint within bf16 tolerance with argmax above 99.9%.
1. **(open) GaLore and PiSSA.** Compare GaLore's optimizer-state memory with
   LoRA's at matched quality; run a matched-rank PiSSA arm against zero-B and
   report whether the initialization's gain survives training.

## Quantized Fine-Tuning <a id="sec_lm_qlora" name="sec_lm_qlora"></a>

Qwen3-8B in bf16 is 16.4 GB of weights, more than a 15 GiB slot before a single
activation, and under [Section 24.4](#sec_lm_lora) those weights never change:
only the adapters train. Quantized fine-tuning stores those frozen weights at a
few bits each and keeps the adapters in sixteen. The opening cell quantizes one
projection to 16 levels, prints the error, and shows that a block of 64 values
with one scale rounds most of the block to zero when a single outlier sets the
scale. The question is how much of the quantization error the adapter must
absorb, which the LoftQ cell answers.

### Integer Grids and the QTensor Layout <a id="qlora-grids" name="qlora-grids"></a>

Two grids cover most of the part. An absmax grid maps each block by one scale to
integer codes; an affine grid stores a scale and a zero point, so a range that
does not straddle zero is not wasted on signs and zero is represented exactly.
Per-tensor scales share one range over the matrix; per-block scales give each
block of $B$ consecutive values its own. The book's container is `d2l.QTensor`,
whose fields are `codes`, `scales`, `zeros`, `block_size`, `shape` and `bits`.
Its layout is a contract with the inference chapters: codes pack two per byte
along the input dimension, the even element in the high nibble, one scale per
block of 64, and the block axis last. Every Qwen3 projection width, 1,024 to
12,288, is a multiple of every block size in {16, 32, 64, 128, 256}, and
`n % block_size != 0` raises rather than padding silently.

```python
q = d2l.quantize_blockwise(W, block_size=64)   # codes, scales in a QTensor
W_hat = d2l.dequantize(q)                      # measure error against W
assert q.codes.dtype == torch.uint8            # two 4-bit codes per byte
```

Error is reported on three scales: the relative Frobenius error
$\lVert W - \hat W \rVert\_F / \lVert W \rVert\_F$, the signal-to-quantization-noise
ratio (SQNR, decibels), and per-block guarantees — the block's
largest-magnitude element is represented exactly, zero is represented exactly,
and each block's error is bounded by its range. The uniform error $\Delta^2/12$
and the blockwise absmax error
$(1 - 1/B)\\,\mathbb{E}[a\_B^2] / (12 q\_{\max}^2)$ for block range $a\_B$ are
restated from the low-precision training section; the variance grows with the
ratio of outliers to the block's step. Pack and unpack are exact.

### NF4 and Double Quantization <a id="qlora-nf4" name="qlora-nf4"></a>

NF4 is a codebook grid: its 16 levels sit at the quantiles of a standard normal,
normalized by the block's absolute maximum, so each level is used about equally
often on Gaussian weights. The notebook reproduces the 16 values, from $-1$
through $-0.6962$ to $0.7230$ and $1$, from the inverse normal CDF with offset
$0.9677$, and compares them with bitsandbytes' table to $10^{-7}$. NF4 answers a
question about entropy rather than squared error. Equal-probability bins
maximize code entropy, $\log\_2 k$ bits, while Lloyd-Max centroids minimize mean
squared error. For a Gaussian with $k = 16$, the Lloyd-Max grid has error
$0.0095\sigma^2$ and entropy 3.77 bits, while the equal-probability grid with
centroid levels has error $0.0222\sigma^2$ and entropy 4.00 bits. With four
levels on a standard normal, equal-probability boundaries are at $\pm 0.674$
with centroids $\pm 0.32$ and $\pm 1.27$, against Lloyd-Max boundaries at
$\pm 0.98$ with levels $\pm 0.45$ and $\pm 1.51$. On Gaussian blocks of $B = 64$,
measured errors are 0.0116 for int4, 0.0084 for NF4 and 0.0076 for a fitted
grid, in units of $\sigma^2$.

The scales cost bits of their own. An fp32 scale per 64 weights adds
$32/64 = 0.5$ bits to the 4-bit code, so NF4 with fp32 scales is 4.5 bits per
parameter. **Double quantization** quantizes the scales: blocks of 256 scales
are stored as 8-bit values around their mean, with one fp32 absolute maximum
per 256-scale block. Each 8-bit scale is shared by 64 weights, adding
$8/64 = 0.125$ bits, and the fp32 block scale adds
$32/(256 \cdot 64) \approx 0.002$ bits, for 4.127 bits per parameter. Integer
four-bit weights with fp16 scales in groups of 128 are $4 + 16/128 = 4.125$
bits. "Four-bit" is a code width, not a file size: scales add 0.125 to 0.5
bits, and the embedding and head stay in bf16.

### Dequantize inside the Matmul <a id="qlora-kernel" name="qlora-kernel"></a>

The memory benefit survives only if the dequantized weight is never materialized
and saved for backward. The forward pass of `QuantLinear` runs a custom autograd
function that receives the packed `QTensor` and activations, dequantizes blocks
inside the matrix multiply, and saves codes and scales for backward rather than
a full bf16 weight; gradients flow to the adapters and never to the codes, so
the weight gradient is `None`. If an ordinary autograd `dequantize` sits in the
forward pass, autograd saves the dequantized weight for backward and the memory
advantage is erased — an easy mistake that leaves the loss unchanged and the
memory higher.

The checks fix the behavior: `QuantLinear`'s forward equals
`F.linear(x, dequantize(q))` bit for bit, backward agrees to $10^{-5}$ in fp32,
the weight gradient is `None`, codes are byte-equal after ten training steps,
and adapter gradients stay finite. The custom function's peak memory is below
the naive path's on eight stacked blocks. The embedding and output head stay in
bf16: on Qwen3-8B they are 1.24 billion parameters = 2.48 GB, 41% of the
quantized weights' bytes, which caps the savings. Nibble order and block axis
differ between libraries, so agreement with bitsandbytes is asserted on bytes,
not reconstructed floats.

### LoftQ and the Three Deployments <a id="qlora-loftq" name="qlora-loftq"></a>

Quantizing a weight introduces an error, and a zero-initialized adapter begins
by learning to correct an error it could have been told about. **LoftQ**
alternates quantization and a rank-<span></span>$r$ SVD of the residual: quantize the weight,
take the top-<span></span>$r$ singular directions of the difference between the weight and
its dequantization as the adapter's initialization, subtract them, and quantize
the rest again, for a handful of iterations (five in the notebook). The adapter
then starts by absorbing the quantization error; its first-iteration error is at
most the plain quantization error on 20 weights. LoftQ reduces the step-0 loss
gap and changes the learning-rate sensitivity; at the end of training its
advantage over ordinary QLoRA is smaller or absent.

The optimizer states are a smaller version of the same story. AdamW's two
moments are 8 bytes per trainable parameter in fp32; blockwise 8-bit optimizer
states store them in about 2 bytes, and a paged optimizer moves them to host
memory when a spike would overflow the GPU. Both are one flag in the library
(`paged_adamw_8bit`), not a change to the objective.

The result can be deployed in three ways that are three different models:
quantized base plus unmerged adapter (least memory, dequantizing blocks on the
fly in the kernel); adapter merged into the dequantized bf16 base (a bf16 model
with the base's quantization error frozen in); and merged then requantized
(adding a second quantization error). The notebook reports adapter-on-quantized
and merged-bf16 separately — never "merge into NF4" — because weights and
outputs differ.

### Quantization Basics: Grids, Blockwise and Error <a id="qlora-quant-basics" name="qlora-quant-basics"></a>

A quantizer maps a weight to an integer code on a grid and the dequantizer maps
it back; the pair is a rounding to finite levels, and its error is the
difference between weight and reconstruction. On an **absmax grid**, with the
block's absolute maximum $a$ and a $q\_{\max}$-level integer range, the scale is
$a/q\_{\max}$ and the code is $w$ divided by the scale, rounded and clamped. An
**affine grid** maps the block's [min, max] onto $[0, 2^b - 1]$, so a range not
straddling zero is not wasted on signs and zero is exact. **Per-tensor** shares
one range; **per-block** gives each block of $B$ values its own.

The **error's statistics** follow from the step: a uniform grid with step
$\Delta$ has rounding error uniform on $[-\Delta/2, \Delta/2]$ in the ideal
model, variance $\Delta^2/12$. For the **absmax blockwise** grid the step is
$a\_B/q\_{\max}$, so the variance is

$$\frac{(1 - 1/B)\\, \mathbb{E}[a\_B^2]}{12 q\_{\max}^2},$$

the factor $(1 - 1/B)$ accounting for the one element (the block maximum)
represented exactly and contributing no error; variance grows with the ratio of
outliers to the block's step. The lesson is the opening cell's: a block of 64
values with one outlier has its scale and step set by the outlier, and most
small values round to zero.

**The metrics** are three: relative Frobenius error
$\lVert W - \hat W \rVert\_F/\lVert W \rVert\_F$; SQNR
$20 \log\_{10}(\lVert W \rVert/\lVert W - \hat W \rVert)$; and per-block
guarantees — the largest-magnitude element is exact (it sets the scale), zero is
exact (code 0 on the absmax grid), and each block's error is bounded by its own
range. **The container** `d2l.QTensor` has fields `codes`, `scales`, `zeros`,
`block_size`, `shape`, `bits` and the layout contract of the first subsection;
packing is exact (pack then unpack returns codes bitwise). The **block size**
trades scale overhead against error: smaller blocks give narrower ranges and
less error at the cost of more scales; larger blocks share one range and lose to
outliers. The error table `lm-ch07-quant-errors`, per tensor on Qwen3-0.6B and
1.7B weights, is the measurement.

### NF4, Lloyd-Max and Entropy in Detail <a id="qlora-nf4-detail" name="qlora-nf4-detail"></a>

**Construction**: divide the standard normal's mass into 16 equal-probability
cells, boundaries at quantiles $(i+0.5)/16$; take the inverse normal CDF;
normalize so the maximum magnitude is 1 (offset 0.9677). The levels are the
quantile grid, not cell centroids, clustering near zero and spreading in the
tails. **Entropy vs squared error**: equal-probability bins maximize code
entropy ($\log\_2 k$ bits; 4 bits for 16 codes); Lloyd-Max minimizes MSE. For a
Gaussian with $k=16$, Lloyd-Max has error $0.0095\sigma^2$ at 3.77 bits; the
equal-probability grid with centroid levels has $0.0222\sigma^2$ at 4.00 bits.
**Measured errors** at $B=64$: int4 0.0116, NF4 0.0084, fitted Lloyd-Max grid
0.0076 $\sigma^2$. NF4's levels are fixed and shared across blocks and models,
with no per-block table; the middle level is 0.

### Scales, Double Quantization and the Bit Accounting in Detail <a id="qlora-scales" name="qlora-scales"></a>

An fp32 scale per $B$ weights adds $32/B$ bits: at $B=64$, 0.5 bits, so NF4 with
fp32 scales is 4.5 bits per parameter. **Double quantization** stores blocks of
256 scales as 8-bit values around their mean, with one fp32 absolute maximum per
block: $8/64=0.125$ bits plus $32/(256\times64)\approx0.002$, for 4.127 bits.
Integer four-bit weights with fp16 scales per 128 are $4+16/128=4.125$ bits.
General formula: $b + s\_{\text{scale}}/B + s\_{\text{block}}/(B\times\text{scales per block})$; common formats: int4 fp32 per-tensor ≈4; int4 fp16 group-128
4.125; NF4 fp32 block-64 4.5; NF4 double quantization 4.127. Saving 0.373 bits
per parameter = 0.32 GB on 8B's 6.95 billion linear parameters. On Qwen3-8B,
6.95B linear at 4.127 bits = 3.59 GB plus 1.24B bf16 embedding/head = 2.48 GB
(41% of quantized weights' bytes), total 5.65 GiB vs 16.4 GB bf16.
`down_proj` (50,331,648 parameters): 100.66 MB bf16 → 28.31 MB NF4 → 25.96 MB
with double quantization. The `fake_quant_fp4` row is the MXFP4-like simulated
format; embedding stays bf16.

### Fused Dequantization and Autograd in Detail <a id="qlora-kernel-detail" name="qlora-kernel-detail"></a>

**Forward**: dequantize blocks one at a time (64 codes = 32 bytes, times the
block scale with double quantization applied), multiply the matching activation
chunk, then add the adapter branch $\gamma B(Ax)$ in fp32; saved tensors are
codes, scales, input and adapter factors — not the weight. **Backward**
recomputes dequantized blocks to form the input gradient ($W^{\top} g$) and
adapter gradients; codes are uint8 and frozen, so the weight gradient is `None`.
**Naive path's bug**: an ordinary autograd `dequantize` saves the bf16 weight and
erases the memory advantage while leaving the loss unchanged; the peak-memory
check on eight stacked blocks catches it. Checks: forward equals
`F.linear(x, dequantize(q))` bitwise, backward to $10^{-5}$ in fp32, weight
gradient `None`, codes byte-equal after ten steps, adapter gradients finite.
Dtype: bf16 dequantized block and activation, fp32 adapter branch. Optimizer:
paged 8-bit AdamW (`paged_adamw_8bit`) stores moments in ~2 bytes and pages them
to host memory on spikes.

### LoftQ, Residual Initialization and Optimizer States in Detail <a id="qlora-loftq-detail" name="qlora-loftq-detail"></a>

**Algorithm**: start from W; for each of five iterations quantize the current
remainder (NF4 with double quantization), dequantize, form error E = remainder −
dequantization, set the factors to the top-r SVD of E, subtract BA from the
remainder. The frozen base is the last quantization; the adapter initializes
from the accumulated low-rank part. First-iteration error is at most the plain
quantization error on 20 weights (the check). **Why the start, not the end**:
at step 0 LoftQ's adapter has absorbed the error's leading directions, so the
step-0 loss gap is smaller; by the end ordinary QLoRA has learned the correction
too, so the advantage is smaller or absent. Learning-rate sensitivity changes.
The residual shrinks by the Eckart–Young tail each iteration; the absorbing rank
grows with block-size error. **Optimizer states**: AdamW's two moments are 8
bytes per trainable parameter in fp32; blockwise 8-bit states use ~2 bytes; a
paged optimizer moves them to host memory on spikes — one flag, not an objective
change (adapter's 10M parameters: 80 MB fp32 vs ~20 MB 8-bit).

### Three Deployments, Merge and Precision in Detail <a id="qlora-deploy" name="qlora-deploy"></a>

**Adapter on quantized base, unmerged**: least memory (3.34 GiB base plus the
rest), dequantizes on the fly, and is the model training measured. **Merged into
the dequantized bf16 base**: quantization error frozen in, adapter merged in
fp32, dense bf16 model (16.4 GB for 8B), output differs by frozen error and merge
rounding. **Merged and requantized**: a second quantization error on top of the
first; a new model. **Why not "merge into NF4"**: NF4 is a 16-level Gaussian
codebook; a merged weight is not its target and requantization adds a new error —
the phrase hides the second quantization. Report the three separately; the merge
check uses `merged_weight`; ask which shape a paper's number is.

### Worked Cases: Error, Bits and Memory by Numbers <a id="qlora-worked" name="qlora-worked"></a>

**The outlier's block.** A block of 64 Gaussian values with one outlier of
magnitude 10: the absmax grid's scale is $10/q\_{\max}$; for int4 with
$q\_{\max} = 7$ the step is $10/7 = 1.43$, and any value below half the step,
0.71, rounds to zero. A standard normal has about 52 percent of its mass below
0.71 in magnitude, so about half the block rounds to zero — the opening cell's
demonstration. The blockwise error variance
$(1 - 1/64) \times 100/(12 \times 49) = 0.984 \times 0.170 = 0.167$, against the
uniform grid's $\sigma^2/12 = 0.083$ for a unit-variance block without the
outlier: the outlier doubles the variance and wastes half the codes.

**Errors on Gaussian blocks of $B = 64$:** 0.0116 int4, 0.0084 NF4, 0.0076
fitted, in units of $\sigma^2$. A block of 64 Gaussian values has range about 4
to 5 σ over 15 or 16 levels, step about 0.3σ, $\Delta^2/12 \approx 0.007$ to
0.008 $\sigma^2$; measured values sit at that order, with NF4 below int4 and the
fitted grid below NF4.

**The bit accounting.** $32/B$ at $B = 64$ is 0.5 bits; NF4 with fp32 scales
4.5; double quantization's $8/64 = 0.125$ plus $32/(256 \times 64) \approx 0.002$
gives 4.127; int4 fp16 group-128 is 4.125; the saving is 0.373 bits per
parameter, 0.32 GB on 6.95 billion linear parameters.

**The 8B storage.** 16.4 GB bf16; 6.95 billion linear parameters at 4.127 bits
= 3.59 GB; 1.24 billion embedding and head at bf16 = 2.48 GB; total about 6.07
GB = 5.65 GiB. Embedding and head are 41 percent of quantized weights' bytes:
$2.48/(3.59 + 2.48) = 0.409$.

**The `down_proj` tensor.** 50,331,648 parameters: bf16 100.66 MB; NF4 codes
25.17 MB plus fp32 scales 3.15 MB = 28.31 MB; double quantization 25.17 + 0.79 +
0.012 = 25.97 MB.

**The memory claim.** The 8B QLoRA run's peak sits under 15 GiB, a single
deterministic measurement with allocated and reserved both reported; on 1.7B,
NF4 with double quantization lands within three-seed noise of bf16 LoRA on
validation loss at about 3.5 times lower linear-layer base memory. **Codes
check:** bitsandbytes' `quantize_4bit(w, blocksize=64, quant_type='nf4')`
produces at least 99.99 percent identical codes and bit-identical dequantization
on identical codes; its double quantization uses a dynamic 8-bit map, so with it
the relative difference is at most $5 \times 10^{-3}$, to be calibrated;
torchao's `NF4Tensor` is the second oracle.

### Evaluation Protocol and Statistics for QLoRA <a id="qlora-eval-protocol" name="qlora-eval-protocol"></a>

**The error table first.** The three quantizers — int4 absmax block 64, NF4 with
fp32 scales, NF4 with double quantization — run on Qwen3-0.6B and 1.7B weights
per tensor, committed as `lm-ch07-quant-errors`, before any training. Columns:
relative Frobenius error, SQNR, per-block guarantees. This is the section's
first evidence for its error claim.

**The headline run.** Qwen3-8B-Base in NF4 with double quantization: 6.95
billion linear parameters at 4.127 bits plus 1.24 billion bf16 embedding and
head parameters, about 5.7 GiB of static weights, LoRA rank 16 on all linear
layers, chunked loss, gradient checkpointing, micro-batch 1 to 2, sequence
length 512 to 1,024, paged 8-bit AdamW, at most 100 steps, both
`max_memory_allocated` and `max_memory_reserved` recorded. The headline is a
memory measurement — under 15 GiB — a single deterministic measurement.

**The comparison.** Qwen3-1.7B-Base trained for about 180 steps of 8,000 tokens
with identical data order and seeds {0, 1, 2}, at the learning rate chosen in
[Section 24.4](#sec_lm_lora): bf16 LoRA, QLoRA NF4 with double quantization, the
same with LoftQ for five iterations, and QLoRA with int4 absmax at block 64. The
accuracy claim: NF4 with double quantization within three-seed noise of bf16
LoRA on validation loss at about 3.5 times lower linear-layer base memory.

**Checks** are exact where the format allows: four-bit pack/unpack round-trip;
per-block guarantees on every block of a Gaussian tensor and three real Qwen3
weights (absmax element and zero exact); bitsandbytes codes at least 99.99
percent identical and bit-identical dequantization on identical codes (double
quantization's dynamic 8-bit map gives at most $5 \times 10^{-3}$ relative, to
be calibrated); torchao's `NF4Tensor` as second oracle; `QuantLinear` forward
and backward as above; LoftQ's first-iteration error at most the plain
quantization error on 20 weights.

**Claims:** the 8B QLoRA run's peak memory sits under 15 GiB; on 1.7B, NF4 with
double quantization lands within three-seed noise of bf16 LoRA at about 3.5 times
lower linear-layer base memory; NF4 gives lower weight and output error than
int4 at equal storage, with the loss gap following in direction; LoftQ reduces
the step-0 loss gap with smaller or no advantage at the end. **Reused pieces**:
`d2l.LoRALinear` (`merged_weight`), `d2l.add_lora`, `d2l.sft_train`,
`d2l.ft_memory` (gaining `quant`), `d2l.fake_quant_fp4` from
[Section 21.3](05_pretraining.md#sec_lm_low_precision), `d2l.Benchmark` with
`d2l.chip_specs`. **Fallback**: if no bitsandbytes wheel resolves against the
pinned torch, the oracle and paged-optimizer demo are skipped and torchao stays
as oracle. **Layout contract**: `QTensor`'s layout is what
[Chapter 28](12_compression.md#chap_lm_compression) and
[Chapter 29](13_inference.md#chap_lm_inference) read; another nibble order
repacks with a documented function rather than changing the layout. Agreement
with bitsandbytes is asserted on bytes.

### Related Methods and Contrasts <a id="qlora-relations" name="qlora-relations"></a>

**Against LoRA ([Section 24.4](#sec_lm_lora)).** The adapter is the same layer —
A and B, $\gamma = \alpha/r$, fp32 on a bf16 base; the base's storage differs:
codes and scales instead of bf16 weights. Merge, disabled-adapter context and
state dict are shared; the quantized base's `merged_weight` hook is the addition.

**Against full fine-tuning ([Section 24.1](#sec_lm_full_finetuning)).** The same
ledger arithmetic with the base's bytes per parameter replaced by the quantized
few; the absorption argument explains fp32 adapters; the 8-bit AdamW row is the
optimizer-state saving's origin.

**Against inference quantization.** Inference quantization stores all weights at
low bits for serving; quantized fine-tuning stores the frozen base at low bits
while adapters train. The `QTensor` layout is shared, and the fused
dequantize-inside-the-matmul kernel is the inference chapters' kernel; training
adds the adapter branch and backward recomputation.

**Against low-precision training
([Section 21.3](05_pretraining.md#sec_lm_low_precision)).** Low-precision
training keeps weights in a low-precision format and updates them; here weights
never update — base frozen, adapters fp32 — so the format's error is frozen in
and the adapter must absorb it. The `fake_quant_fp4` row simulates MXFP4 for the
storage table.

**Against quantization-aware training.** QAT simulates quantization in the
forward and trains the weights to be robust to it; QLoRA freezes quantized
weights and trains a low-rank correction. QAT trains the full weight to reduce
the error, QLoRA trains the adapter to absorb it.

**Against the relatives of Section 24.4.** PiSSA initializes the adapter from a
weight's top singular directions; LoftQ from the quantization residual's top
singular directions — the same idea at two objects.

**Against bitsandbytes and torchao.** The libraries are the oracles: bitsandbytes
for the NF4 codebook and double quantization, torchao for a second opinion, PEFT
for the LoRA configuration; agreement is asserted on bytes for codes and relative
differences for dequantization.

### Limits of the Evidence <a id="qlora-limits" name="qlora-limits"></a>

The evidence is the memory measurement and the 1.7B comparison. **The 8B memory
claim** is a single deterministic measurement — one run, not a distribution —
with both memory numbers reported; the under-15-GiB claim is about that
configuration: rank 16 all-linear, chunked loss, gradient checkpointing,
micro-batch 1 to 2, sequence length 512 to 1,024, at most 100 steps. **The 1.7B
comparison** is three seeds, about 180 steps of 8,000 tokens and one learning
rate; "within the three-seed noise" is at this budget. **The bitsandbytes
agreement** is on bytes (at least 99.99 percent identical codes); double
quantization's dynamic 8-bit map gives at most $5 \times 10^{-3}$ relative, "to
be calibrated" — the map is the library's and the bound is to be refined. **The
NF4 error claim** is about these quantizers on these weights, not every
codebook. **LoftQ** reduces the step-0 gap with smaller or no advantage at the
end — parity is reported, not a failure. **The bf16 embedding and head** cap the
savings at 41 percent of quantized weights' bytes; the section does not quantize
them. **One model family**: Qwen3's weights are the error table's; the fixed
codebook is a choice, and the fitted grid beats it on the measurement.

### Open Questions: Quantized Fine-Tuning <a id="qlora-open" name="qlora-open"></a>

- **Format choice:** whether a per-model fitted codebook is worth the table, and
  whether the equal-probability levels' entropy advantage buys training
  accuracy.
- **Quantized embedding and head:** they are 1.24 billion bf16 parameters (41
  percent of quantized weights' bytes); at which precision quantizing them keeps
  the loss, and whether their error behaves differently, is open.
- **Adapter absorption:** whether the trained adapter's rank and learning-rate
  sensitivity should be chosen by the quantization error's size — a larger error
  needing a larger rank — is the exercise's question.
- **Kernel speed:** whether dequantization inside the matmul is the throughput
  bottleneck at training sequence lengths, and whether a conservative tensor-core
  kernel beats the bit-operations path.
- **Recipe optimizers:** whether paged optimizer page-transfer time matters at
  the notebook's step sizes, and whether a different adapter optimizer (LoRA+
  ratio, different β) changes the quantized comparison.
- **Merge's status:** whether "merge into NF4" can be made meaningful with
  error-corrected codebooks, and how merged-bf16 compares with unmerged
  quantized at longer runs.

### A Checklist for a QLoRA Run <a id="qlora-checklist" name="qlora-checklist"></a>

1. **Check the quantizer on the weights first.** Run the three quantizers per
   tensor (relative Frobenius, SQNR, per-block guarantees) and commit the error
   table before training.
2. **Fix the QTensor layout.** Two codes per byte along the input dimension,
   even element high nibble, one scale per block of 64, block axis last; width a
   multiple of the block size; pack/unpack exact.
3. **Account the bits.** $b + s\_{\text{scale}}/B + s\_{\text{block}}/(B \times \text{scales per block})$: 4.127 for NF4 double quantization at $B = 64$,
   4.125 for int4 fp16 group-128; embedding and head at bf16 are the ceiling.
4. **Check codes against an oracle.** bitsandbytes codes at least 99.99 percent
   identical, dequantization bit-identical on identical codes; torchao's
   `NF4Tensor` second; agreement on bytes.
5. **Fuse the dequantization.** `QuantLinear`'s custom autograd saves codes and
   scales, not the weight; forward equals `F.linear(x, dequantize(q))` bitwise;
   weight gradient `None`; codes byte-equal after ten steps; peak memory below
   the naive path.
6. **Initialize the adapter for the error.** LoftQ's five iterations; first
   error at most the plain quantization error on 20 weights; step-0 loss gap
   smaller.
7. **Use the optimizer flags.** Paged 8-bit AdamW (`paged_adamw_8bit`); the
   optimizer state's bytes are the ledger's column.
8. **Report the three deployments separately.** Adapter-on-quantized,
   merged-bf16, merged-and-requantized; never "merge into NF4".
9. **Record both memory numbers.** `max_memory_allocated` and
   `max_memory_reserved`.
10. **State the claim's scope.** The 8B memory claim is one run's; the 1.7B
    accuracy claim is three seeds and about 180 steps; the bitsandbytes
    double-quantization bound is to be calibrated.

### What the Section Establishes <a id="qlora-closing" name="qlora-closing"></a>

The section's exact content is a storage format and a kernel. Frozen weights can
be stored at a few bits while fp32 adapters train; the `QTensor` layout packs two
4-bit codes per byte along the input dimension, even element high nibble, one
scale per block of 64. The blockwise absmax error is
$(1-1/B)\mathbb{E}[a\_B^2]/(12q\_{\max}^2)$ and the uniform error $\Delta^2/12$.
NF4 places 16 levels at normal quantiles and maximizes code entropy; for
$k=16$, Lloyd-Max has error $0.0095\sigma^2$ at 3.77 bits while the
equal-probability grid has $0.0222\sigma^2$ at 4.00 bits; blockwise errors at
$B=64$ are int4 0.0116, NF4 0.0084, fitted grid 0.0076. Double quantization
stores scales in 8 bits around per-256-block means: 4.5 bits with fp32 scales,
4.127 with double quantization, 4.125 for int4 with fp16 scales at group 128.
`QuantLinear` dequantizes inside the matmul and saves codes and scales, not the
weight; embeddings and head stay in bf16 (41% of quantized weights' bytes at 8B).
LoftQ initializes the adapter from the residual's top singular directions —
helping the start, with less or no advantage at the end; the 8-bit and paged
optimizers shrink optimizer state and survive spikes. The three deployments are
three different models reported separately; the headline 8B QLoRA run fits in
15 GiB.

The notebook first commits the error table, then runs the headline on 8B and the
four-arm comparison on 1.7B against bf16 LoRA, with the format and kernel checks
before the claims. Read the 1.7B comparison as the quantification at this data,
budget and three seeds, with the three deployments kept apart.

### An Annotated Example: One Block through the Quantizer <a id="qlora-example" name="qlora-example"></a>

A block of eight values: $w = [0.5, -0.3, 0.05, -0.01, 0.002, 0.7, -0.8, 0.1]$,
$B = 8$, absmax 0.8. The **absmax int4 grid** with $q\_{\max} = 7$ has step
$0.8/7 = 0.114$: codes $\mathrm{round}(w/0.114) = [4, -3, 0, 0, 0, 6, -7, 1]$,
dequantized values $[0.457, -0.343, 0, 0, 0, 0.686, -0.8, 0.114]$. The values
0.05, −0.01 and 0.002 all round to zero — small values lost to the 0.8 outlier —
and the absmax element 0.7's code is 6, near the top. The **error's variance**:
rounding errors up to 0.057 each; the formula
$(1 - 1/8) \times 0.64/(12 \times 49) = 0.875 \times 0.00109 = 0.00095$ is the
predicted variance scale.

The **affine grid** at the same block: range $[-0.8, 0.7]$ maps to $[0, 15]$
with scale $1.5/15 = 0.1$ and zero point 8; code of 0 is 8 (zero exact, without a
sign), and 0.05 and −0.01 round to code 8; the range does not straddle zero so
it does not waste the sign, but zero is not in the range's middle and the step is
0.1 against 0.114. The **NF4 grid**: the block scaled by 0.8 to $[-1, 0.875]$;
$0.5/0.8 = 0.625$ lies between NF4's levels 0.5626 and 0.7230 and is nearer
0.5626 (distance 0.062 against 0.098), so its dequantized value is
$0.5626 \times 0.8 = 0.450$ and its code is that level's index among 16.

The **blockwise guarantees**: the absmax element 0.7's code is 6 (the grid's
maximum representable is 0.8, the block's absmax, not an element); zero is
represented exactly on the absmax grid; each block's error is bounded by its
range's half-step. The message is the opening cell's: in a block with an
outlier most small values are lost, and the grid — absmax, affine or NF4 —
decides which values survive.

### The Memory Ledger for QLoRA in Detail <a id="qlora-memory-detail" name="qlora-memory-detail"></a>

**Static weights**: Qwen3-8B has 6.95B linear at 4.127 bits = 3.59 GB plus 1.24B
bf16 embedding/head = 2.48 GB, total 6.07 GB (5.65 GiB) against 16.4 GB bf16;
adapters rank-16 all-linear at 16 bytes; paged 8-bit AdamW ~2 bytes per
trainable parameter. **Activations**: gradient checkpointing keeps layer
boundaries and recomputes the rest; chunked loss keeps logits to one chunk;
micro-batch 1–2 and sequence 512–1,024 set the size — together bridging 6.07 GB
static and the 15 GiB ceiling. **Measurement fields**: both
`max_memory_allocated` (high-water mark) and `max_memory_reserved` (allocator
pool). The 1.7B comparison: 1.72B at 4.127 bits plus bf16 embedding/head, against
the 3.44 GB bf16 LoRA arm — about 3.5× lower linear-layer base memory.

### The Error Table and the Block-Size Trade <a id="qlora-blocktrade" name="qlora-blocktrade"></a>

**The table's columns** are relative Frobenius error, SQNR in decibels, and
per-block guarantees per tensor, on Qwen3-0.6B and 1.7B weights, for the three
quantizers — int4 absmax block 64, NF4 with fp32 scales, NF4 with double
quantization. Rows are the tensors (`q_proj`, `k_proj`, `v_proj`, `o_proj`,
`gate_proj`, `up_proj`, `down_proj`, embedding), showing which projections
quantize badly: those with outliers in their weight distributions.

**The block size's trade:** bits per parameter = $b + 32/B$ for fp32 scales, and
error falls as $B$ falls because each block's range and step are narrower. Scale
share at block sizes: $B = 16 \to 6$ bits per parameter; $32 \to 5$; $64 \to 4.5$; $128 \to 4.25$; $256 \to 4.125$; equivalently, with double quantization
the scale share at $B = 64$ is 0.127 bits. Error's fall is steepest at small
blocks and flattens as $B$ grows; bits' fall is steepest at small blocks too.
The crossing is where the error's marginal improvement equals the bits'
marginal cost under the deployment's constraint.

**Outlier statistics** explain the dependence: a block of $B$ Gaussian values
has expected maximum about $\sqrt{2 \ln B}\\,\sigma$; the step is that maximum
over $q\_{\max}$ levels, so the step grows with $\sqrt{\ln B}$ and the error
with $\ln B$ — slowly. A block containing an outlier (several σ out) has its
step set by the outlier and a much larger error; the chance of a block
containing one grows with $B$. **The fitted grid** is the floor: Lloyd-Max fit
to actual weights is $0.0076\sigma^2$ at $B = 64$ against NF4's 0.0084 and
int4's 0.0116 — the codebook is a free parameter, and NF4's fixed codebook is a
compromise avoiding a per-block table. **Output error** follows weight error in
direction; the claim is the direction, with the loss gap following.

### Reading the Section's Claims <a id="qlora-reading" name="qlora-reading"></a>

The claims have the four-field form, with the memory claim as the
single-measurement exception. **The memory claim**: the 8B QLoRA run's peak
memory sits under 15 GiB — run against the slot, peak memory with allocated and
reserved both reported, one run, at the stated configuration (rank 16
all-linear, chunked loss, gradient checkpointing, micro-batch 1 to 2, sequence
length 512 to 1,024, at most 100 steps). **The accuracy claim**: on 1.7B, NF4
with double quantization lands within three-seed noise of bf16 LoRA on
validation loss at about 3.5 times lower linear-layer base memory — same data
order, budget and seeds; memory ratio is the price.

**The error claim**: NF4 gives lower weight and output error than int4 at equal
storage, with the loss gap following in direction. **The LoftQ claim**: it
reduces the step-0 loss gap, with smaller or no advantage at the end — a
reported result, not a failure. **The negative claims**: embedding and head stay
in bf16 and are 41 percent of quantized weights' bytes (the cap); bitsandbytes
double quantization's $5 \times 10^{-3}$ relative difference is to be calibrated;
the three deployments are three different models; "merge into NF4" is not a
deployment the section reports.

### The Libraries, Oracles and the Layout Contract <a id="qlora-libraries" name="qlora-libraries"></a>

**bitsandbytes** is the primary oracle: `functional.quantize_4bit(w,
blocksize=64, quant_type='nf4')` returns packed codes and scales; the notebook
compares codes byte by byte and requires at least 99.99 percent identical codes
and bit-identical dequantization on identical codes. The comparison is on bytes
because nibble order and block axis differ between libraries; comparing
reconstructed floats would hide or invent a layout difference. Its double
quantization uses a dynamic 8-bit map, so with it the relative difference is at
most $5 \times 10^{-3}$, a bound to be calibrated (the library's map is not the
notebook's per-256-block mean).

**torchao's `NF4Tensor`** is the second oracle: a different implementation of the
NF4 codebook and dequantization; two independent libraries agreeing on codes is
the format's evidence. When bitsandbytes does not resolve against the pinned
torch, the oracle and paged-optimizer demo are skipped and torchao remains,
recorded in the run's checklist.

**The layout contract:** `QTensor` fields `codes`, `scales`, `zeros`,
`block_size`, `shape`, `bits`; codes two per byte along the input dimension,
even element high nibble, one scale per block of 64, block axis last.
[Chapter 28](12_compression.md#chap_lm_compression) and
[Chapter 29](13_inference.md#chap_lm_inference) read this layout; a chapter
needing another nibble order repacks with a documented function rather than
changing the layout, because the fused dequantize-inside-the-matmul kernel reads
the layout in its inner loop. **Reference implementations:** PEFT's LoRA
configuration, the two quantizer libraries, and `d2l.QuantLinear`; checks are
bitwise forward, $10^{-5}$ backward, byte-equal codes after ten steps. A
library's changed default is a version change the pinned versions record.

### Notation for This Section <a id="qlora-notation" name="qlora-notation"></a>

w is a weight, W the weight matrix, $\hat W$ its dequantization; B the block size
(64 default), b the code width (4), $q\_{\max}$ the integer grid's maximum
magnitude, $a\_B$ the block's absolute maximum, $\Delta$ the grid's step. Uniform
error variance $\Delta^2/12$; blockwise absmax error
$(1 - 1/B)\mathbb{E}[a\_B^2]/(12 q\_{\max}^2)$; SQNR
$20 \log\_{10}(\lVert W \rVert/\lVert W - \hat W \rVert)$; relative Frobenius
error $\lVert W - \hat W \rVert\_F/\lVert W \rVert\_F$. The block size $B$ and
the LoRA factor $B$ share a letter; the text disambiguates by context.

Bits symbols: $s\_{\text{scale}}$ and $s\_{\text{block}}$ for scale and
block-scale widths, formula $b + s\_{\text{scale}}/B + s\_{\text{block}}/(B \times \text{scales per block})$. Formats: fp32, bf16, int4, NF4, MXFP4
(`fake_quant_fp4`). Kernel symbols: `max_memory_allocated`,
`max_memory_reserved`; deployment names: adapter-on-quantized, merged-bf16,
merge-then-requantize. Tables name the quantizer, block size, scale format,
allocated/reserved and deployment in their headers.

### What the Section Establishes, Continued <a id="qlora-closing2" name="qlora-closing2"></a>

The format, kernel, checks and bit accounting are model-independent; the sizes
are the instance. A reader on another model applies the bits formula to its
linear parameters, adds embedding/head at their precision, and runs the error
table before training; the 5.7 GiB is Qwen3-8B's. Deployment: unmerged quantized
base plus adapter is the least-memory serving shape and the one training
measured; merged bf16 freezes in quantization error; merged-and-requantized
carries both errors. Report the three separately.

### The 8B Run's Recipe by Numbers <a id="qlora-recipe" name="qlora-recipe"></a>

**Weights:** 6.95 billion linear parameters at 4.127 bits (3.59 GB) plus 1.24
billion embedding and head parameters at bf16 (2.48 GB) = 5.65 GiB static — the
run's fixed cost. **Adapters and optimizer:** LoRA rank 16 on all linear layers;
paged 8-bit AdamW keeps moments at about 2 bytes per trainable parameter and
pages them to host memory on a spike; the adapter's tens of millions of
parameters against the 8.19 billion total are a small share — the flag is for the
spike, not the static total.

**Activations:** micro-batch 1 to 2 and sequence length 512 to 1,024 hold the
activations below the remaining 9 GiB; gradient checkpointing keeps only layer
boundaries and recomputes the rest, trading a second forward for memory; the
chunked loss keeps vocabulary-sized logits to one chunk. **Step budget:** at most
100 steps — the run's purpose is the memory measurement and recipe
demonstration, not the accuracy claim (which is the 1.7B comparison's).

**Measurement:** both `max_memory_allocated` and `max_memory_reserved`; the
claim is the single deterministic run's peak under 15 GiB. **Why each choice:**
rank 16 all-linear is Section 24.4's matched arm; chunked loss is Section 24.1's
logits fix; checkpointing is the activations' fix; paged 8-bit optimizer is the
spike's fix; small micro-batch and sequence range are the second activations'
fix; quantizing linear layers (not the embedding) is the format's accounting.

**The comparison's recipe:** the 1.7B arms share data order, step count (about
180 steps of 8,000 tokens), seeds {0, 1, 2} and the learning rate of Section
24.4. The four arms — bf16 LoRA, QLoRA NF4 with double quantization, the same
with LoftQ for five iterations, and QLoRA int4 absmax block 64 — differ only in
base storage and adapter initialization; the claim is the validation loss's
three-seed band and the memory ratio. **Reading against the ledger:** the static
5.65 GiB plus adapter and optimizer state plus activations and logits must fit
15 GiB; the notebook's figure compares predicted against measured peak memory
for 1.7B bf16 LoRA, 1.7B QLoRA and 8B QLoRA at three sequence lengths, with the
gap being the allocator's and checkpointing's overhead.

### What the Section Establishes, Continued (II) <a id="qlora-closing3" name="qlora-closing3"></a>

Three sentences for a deployment: the quantized base plus fp32 adapters costs
the linear layers at the bits formula plus embedding/head at bf16 plus
activations and optimizer state; the memory advantage survives only if the
dequantized weight is never saved (the fused `QuantLinear` is the condition);
and the accuracy claim is a three-seed comparison at a fixed budget, the error
claim a direction on the error table, LoftQ the start's gap and the end's
parity. Limits: single-measurement 8B memory, short-budget 1.7B accuracy.
Numbers: 4.127 bits NF4 double quantization, 4.125 int4 fp16 group-128; 6.95B
linear at 3.59 GB + 1.24B embedding/head at 2.48 GB = 5.65 GiB; errors 0.0116,
0.0084, 0.0076 $\sigma^2$; absmax and zero exact; fused forward bitwise equal
and weight gradient `None`.

### Choosing a Quantizer: A Short Decision Table <a id="qlora-choose" name="qlora-choose"></a>

**Int4 absmax block 64**: uniform grid, simplest, worst error (0.0116 $\sigma^2$
at $B=64$), cheapest — choose for kernel simplicity/compatibility. **NF4 with
double quantization**: section default and headline format; 0.0084 $\sigma^2$,
4.127 bits, fixed codebook with no per-model table — choose when storage is the
constraint. **Fitted grid**: Lloyd-Max fit (0.0076 $\sigma^2$), lowest error but
per-model codebook stored with the weights — choose when error is the constraint.
Scale format is orthogonal (fp32 4.5 bits, double quantization 4.127, int4 fp16
group-128 4.125); block size is the third axis (smaller blocks, less error, more
scale bits). Rule of thumb: fix the affordable bits, then codebook, then block
size; int4 vs NF4 is a 28% error gap and the fitted grid is a further 10% below
NF4.

### What the Notebook Measures <a id="qlora-notebook" name="qlora-notebook"></a>

Notebook: the three quantizers first run on Qwen3-0.6B and 1.7B weights with a
per-tensor error table (`lm-ch07-quant-errors`). Headline: Qwen3-8B-Base in NF4
with double quantization — 6.95B linear at 4.127 bits plus 1.24B bf16
embedding/head, about 5.7 GiB static weights, LoRA rank 16 all-linear, chunked
loss, gradient checkpointing, micro-batch 1–2, sequence 512–1,024, paged 8-bit
AdamW, at most 100 steps, both memory numbers recorded. Comparison: Qwen3-1.7B-
Base for about 180 steps of 8,000 tokens, same data order and seeds {0, 1, 2},
at the Section 24.4 learning rate: bf16 LoRA, QLoRA NF4 double quantization,
the same with LoftQ for five iterations, and QLoRA int4 absmax block 64. Checks:
pack/unpack round-trip; per-block guarantees on Gaussian and three real weights;
bitsandbytes ≥99.99% identical codes and bit-identical dequantization (its
double-quantization dynamic 8-bit map gives at most $5\times10^{-3}$ relative, to
be calibrated); torchao `NF4Tensor` second oracle; `QuantLinear` forward/backward;
LoftQ first-iteration error. Claims: 8B peak under 15 GiB (single deterministic
measurement); 1.7B NF4 within three-seed noise of bf16 LoRA at ~3.5× lower
linear-layer base memory; NF4 lower error than int4 at equal storage; LoftQ
reduces step-0 gap with smaller or no end advantage.

### Summary <a id="summary-5" name="summary-5"></a>

- Frozen weights can be stored at a few bits while fp32 adapters train; the
  `QTensor` layout packs two 4-bit codes per byte along the input dimension,
  even element high nibble, one scale per block of 64, block axis last, and
  raises when the width is not a multiple of the block size.
- Uniform error is $\Delta^2/12$ and blockwise absmax error is
  $(1-1/B)\mathbb{E}[a\_B^2]/(12q\_{\max}^2)$; per-block guarantees keep the
  absmax element and zero exact.
- NF4 places 16 levels at normal quantiles and maximizes code entropy; for
  $k=16$, Lloyd-Max has error $0.0095\sigma^2$ at 3.77 bits while the
  equal-probability grid has $0.0222\sigma^2$ at 4.00 bits; blockwise errors at
  $B=64$ are int4 0.0116, NF4 0.0084, fitted grid 0.0076 in units of $\sigma^2$.
- Double quantization stores scales in 8 bits around per-256-block means: 4.5
  bits per parameter with fp32 scales, 4.127 with double quantization, 4.125
  for int4 with fp16 scales at group 128; the saving is 0.373 bits per
  parameter, 0.32 GB on 8B's 6.95 billion linear parameters.
- `QuantLinear` dequantizes inside the matmul and saves codes and scales, not
  the weight; gradients flow only to adapters and the weight gradient is `None`;
  embeddings and head stay in bf16 (1.24 billion parameters, 2.48 GB, 41 percent
  of quantized weights' bytes on 8B).
- LoftQ initializes the adapter from the residual's top singular directions over
  five iterations — helping the step-0 gap, with less or no advantage at the
  end; 8-bit and paged optimizers (`paged_adamw_8bit`) shrink optimizer state
  and survive spikes.
- Adapter-on-quantized, merged bf16 and merge-then-requantize are three
  different models reported separately, never "merge into NF4"; the headline 8B
  QLoRA run (NF4 with double quantization, rank 16 all-linear, chunked loss,
  gradient checkpointing, paged 8-bit AdamW, ≤100 steps) fits in 15 GiB at about
  5.7 GiB static weights.
- The checks are the format's and kernel's (pack/unpack exact, per-block
  guarantees on Gaussian and three real weights, bitsandbytes ≥99.99 percent
  identical codes, torchao's `NF4Tensor`, `QuantLinear` bitwise forward and
  $10^{-5}$ backward); the 1.7B comparison lands NF4 within three-seed noise of
  bf16 LoRA at about 3.5× lower linear-layer base memory.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(derive) Lloyd-Max for four levels.** Derive the Lloyd-Max boundaries and
   levels on a standard normal and compare with the equal-probability grid's
   $\pm0.674$ boundaries and $\pm0.32,\pm1.27$ centroids.
1. **(derive) Blockwise error and bit accounting.** Derive
   $(1-1/B)\mathbb{E}[a\_B^2]/(12q\_{\max}^2)$ and evaluate for absmax 10,
   $q\_{\max}=7$ (about 0.167); derive 4.5 bits for NF4 fp32 scales at $B=64$,
   4.127 with double quantization and 4.125 for int4 fp16 group-128, plus the
   0.373 bits / 0.32 GB saved on 8B's linear parameters.
1. **(derive) `down_proj` and 8B storage.** For 50,331,648 parameters compute
   100.66 MB bf16, 28.31 MB NF4 and 25.96 MB double quantization (786,432
   scales, 3,072 block scales); from 6.95B linear at 4.127 bits and 1.24B
   embedding/head at bf16 compute 3.59 GB, 2.48 GB, 5.7 GiB and the 41% share.
1. **(check) Kernel and oracles.** Compare `QuantLinear`'s peak memory with the
   naive dequantize-then-matmul path on eight stacked blocks; check the bitwise
   forward equality and `None` weight gradient; check codes against
   bitsandbytes (≥99.99% identical) and torchao `NF4Tensor`.
1. **(measure) Block-size trade and LoftQ.** On real Qwen3 weights measure
   relative error and bits per parameter for block sizes {16, 32, 64, 128, 256}
   and both scale formats; report the step-0 loss gap after LoftQ iterations
   1–5 and the end gap against ordinary QLoRA, stating where the gain saturates.
1. **(open) The rank that absorbs an error.** Find the adapter rank that
   absorbs one layer's quantization error as a function of block size, and
   where LoftQ's first-iteration gain stops growing.

## Fine-Tuning at Scale and Toolchains <a id="sec_lm_ft_multi_gpu" name="sec_lm_ft_multi_gpu"></a>

A 27B model is 54 GB of bf16 weights. Sharded over eight 40 GB cards, LoRA fits
with room to spare and full fine-tuning does not fit at all, and a ledger says
so before any GPU is rented. The reader derived ZeRO-3's bytes per rank in
[Section 13.7](05_computational-performance.md#sec_sharding) and ran FSDP in
[Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp);
here the state being sharded is the frozen weights, the quantized codes of
[Section 24.5](#sec_lm_qlora) and the adapters, not a dense training state. The
closing question is what changes when the model fits no node, which the same
ledger answers for a mixture of experts.

### Sharding Frozen Weights and Adapters <a id="ft-scale-ledger" name="ft-scale-ledger"></a>

The FSDP2 recipe wraps each decoder layer with `fully_shard` and then the root,
under `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`, with fp32
adapters. Frozen weights are sharded like any other state and all-gathered for
each layer before that layer runs, so LoRA does not remove the gather traffic:
the weights are still read and exchanged every step even though they do not
change. The adapters are small enough to be sharded or replicated, and their
optimizer state is paid only on their parameters. The per-GPU ledger is

$$M = \frac{b\_w P\_{\text{lin}} + 2 P\_{\text{rest}}}{N} + \frac{16 P\_a}{N\_a} + k\_g W\_{\max} + W\_{\text{emb}} + A + \Lambda,$$

where $b\_w$ is the bytes per linear parameter (2 for bf16, 4.127 for NF4 with
double quantization), $P\_{\text{lin}}$ the linear parameters and
$P\_{\text{rest}}$ the embedding and head parameters that stay in bf16 across
$N$ ranks, $P\_a$ the adapter parameters shared over $N\_a$ ranks at 16 bytes
per parameter, $k\_g W\_{\max}$ the gathered working set of the groups in
flight, $W\_{\text{emb}}$ the replicated embedding table, $A$ the boundary
activations and $\Lambda$ the NCCL buffers and allocator. `d2l.min_gpus` solves
the inequality for the card size, and the all-gather and reduce-scatter times
come from the link bandwidth.

For Qwen3.8-27B at $N = 8$, the bf16 weight shard is 6.72 GB and the NF4 shard
2.21 GB, the sharded adapters 0.23 GB, the gathered working set 4.84 GB in bf16
or 3.31 GB in NF4, and the boundary activations 1.34 GB: totals of 13.1 GB for
LoRA and 7.1 GB for QLoRA before layer internals and NCCL, both inside a 40 GB
card. Full fine-tuning at 16 bytes per parameter would be 60.7 GB on each GPU
before any activation, which is why it does not fit. The notebook checks the
ledger against `max_memory_allocated` per component group at $N = 1$, $2$ and
$8$ within 15%, with the residual explained.

### Quantized Codes under Sharding <a id="ft-scale-quant" name="ft-scale-quant"></a>

Packing four-bit codes into bytes and then sharding them runs into a dtype
problem: the sharder wants a floating-point tensor to view and split, while the
codes must stay bytes. The shard-safe mode of `QuantLinear` views the packed
codes as bf16 for the sharder and re-views them as bytes after the gather — the
quant-storage trick of FSDP-QLoRA; the double-quantization state is replicated.
Weight traffic falls by about three times rather than four, because the
embedding and head stay bf16 and the gathered working set includes them, which
turns QLoRA into a speed argument on PCIe-only nodes as well as a memory
argument. The checks are exact: the shard-safe view round-trips bit-exactly and
gathering the shards then dequantizing equals the single-device `dequantize`.

### Full Fine-Tuning and Offload Arithmetic <a id="ft-scale-full" name="ft-scale-full"></a>

At 16 bytes per parameter, 27B needs 18 cards of 40 GB or 7 of 80 GB for full
fine-tuning. ZeRO-3 with CPU offload of the optimizer state puts 4 bytes per
parameter on each GPU and 12 on the host, which for 27B is 323 GB of host
memory; it is costed here and not run. The dense calibration arm is Qwen3-8B-Base
full fine-tuning with fp32 sharded parameters, whose peak memory prediction of
19.8 GB per GPU includes the extra gradient traffic. If the hybrid's kernels
fail under FSDP2, the fallback is Qwen/Qwen3-32B, with its own ledger: bf16 LoRA
at 14.3 GB per GPU at $N = 8$, and full fine-tuning at 72.3 GB.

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
bisecting the library against the from-scratch oracle's first 20 losses, and the
defaults and aligned runs are recorded in configuration files as the experiment
record. Throughput differences are attributed to named mechanisms — fused
cross-entropy, attention backend, packing, gradient checkpointing and
compilation — not to the toolchain as a whole. `d2l.train_flops` reproduces the
4:6:6:8 pattern for LoRA, LoRA with checkpointing, full fine-tuning and full
fine-tuning with checkpointing within 5% of `FlopCounterMode` on one layer.

### Past One Node: A Mixture of Experts <a id="ft-scale-moe" name="ft-scale-moe"></a>

When the model fits no node, the same ledger is read from a released
configuration. Qwen3.5-397B-A17B (about 403B parameters, Apache-2.0) is
analogous to the mixture of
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
request (no weights are downloaded), groups it by module and sums the element
counts, and evaluates LoRA on attention only, on attention plus shared experts,
and on every expert, each in bf16 and NF4. `d2l.min_gpus` gives the 40 GB cards
needed for each, and `d2l.fsdp_comm_time` with the dispatch model of
[Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel)
gives the per-step communication. The result is a table, not a run.

### FSDP2, ZeRO-3 and the Sharded Frozen State <a id="fts-sharding-basics" name="fts-sharding-basics"></a>

`fully_shard` wraps a module: its parameters become DTensor-sharded across
data-parallel ranks; before the module runs they are all-gathered, and after
backward they are re-sharded. The recipe wraps one unit per decoder layer plus
the root for the embedding and head. `MixedPrecisionPolicy` sets the compute
dtype to bf16 and the reduction dtype to fp32, so all-gathered weights are bf16
in the forward and gradient reductions run in fp32. Adapters stay fp32 and are
sharded or replicated ($N\_a$ ranks).

**Frozen weights are sharded like any other state.** FSDP does not look at
`requires_grad` to decide what to shard; a frozen parameter is sharded,
all-gathered before its layer runs, and re-sharded after. LoRA removes the
gradient, optimizer state and master copy of frozen parameters; it does not
remove the parameter's own gather for the forward. A bf16 linear weight's shard
is $2 P\_{\text{lin}}/N$ bytes; a quantized weight's is $b\_w P\_{\text{lin}}/N$.
The **working set** is the gathered parameters of the units in flight: $k\_g W\_{\max}$ is the groups in flight times the largest group's weight bytes — the
memory the prefetch buys is the memory the prefetch costs.

**Meta-device initialization and distributed checkpoints**: build the model on
the meta device, materialize per rank from the checkpoint, and save the sharded
state without gathering it. The checks: one-rank FSDP2 matches the plain loop
within $10^{-3}$ relative per step, two ranks match one within $10^{-2}$, an
adapter-only checkpoint from rank 0 reloads into a single-GPU model with logits
within bf16, and parameter counts equal `sum(numel)` on the meta device. The
dense-state derivation is
[Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp)'s:
the same arithmetic with frozen weights at their storage format and the
adapters' 16 bytes per parameter as the only trainable term. `d2l.fsdp_wrap`,
`d2l.fsdp_train_step` and `d2l.min_gpus` are the code.

### The Per-GPU Ledger in Detail <a id="fts-ledger-detail" name="fts-ledger-detail"></a>

Terms at $N=8$ for Qwen3.8-27B: sharded weights 6.72 GB bf16 or 2.21 GB NF4;
adapters 0.23 GB; gathered working set 4.84 GB bf16 or 3.31 GB NF4; replicated
embedding; boundary activations 1.34 GB; $\Lambda$ NCCL/allocator residual.
Totals: $6.72+0.23+4.84+1.34=13.13$ GB bf16 LoRA and
$2.21+0.23+3.31+1.34=7.09$ GB QLoRA; full fine-tuning at 16 bytes per parameter
is 60.7 GB per GPU before activations. With $N$, the first term falls as $1/N$
and the adapters as $1/N\_a$; the gathered working set, embedding and boundary
activations do not fall — a floor beyond which more GPUs buy speed, not memory.
`d2l.min_gpus` returns the smallest $N$ that fits; checks compare per component
within 15 percent.

### Communication, Topology and the All-Gather <a id="fts-comm-detail" name="fts-comm-detail"></a>

**The volume:** per layer per step each rank gathers its unit's parameters, so
per-rank traffic per step is of the order of the model's weight bytes times
$(N - 1)/N$: in bf16 that is 53.8 GB × 7/8 ≈ 47.1 GB for 27B at $N = 8$; in NF4,
17.7 GB × 7/8 ≈ 15.5 GB. The **reduce-scatter** applies only to adapter
gradients; frozen weights have no gradients to reduce, so their communication
is an all-gather.

**Bandwidth** is the node's. An NVSwitch node has a full-bisection fabric with
NVLink bandwidth; on a PCIe-only node pairs share a switch and the all-gather
crosses host PCIe lanes. `nvidia-smi topo -m` records the topology into
`topo.txt`, and `d2l.fsdp_comm_time` converts volume and bandwidth into time.

**Exposed against hidden:** FSDP2 prefetches the next unit's gather while the
current unit computes, and the prefetched groups are the $k\_g$ groups the
ledger pays for. Exposed time is $\max(0, \text{comm} - \text{compute})$ per
unit plus non-overlappable dependencies: small on NVSwitch nodes where compute
dominates, large on PCIe pairs where gather exceeds compute. A2 (QLoRA) has
about a third of A1's all-gather volume, so its step time stays within the
dequantization overhead of A1's — lower where communication-bound — with
medians and interquartile ranges over five repeats and no ranking where ranges
overlap. Record `topo.txt`, the kernel tier and a rank-0 memory snapshot; the
communication claim is conditioned on the topology recorded.

### Sharding Quantized Codes and the Shard-Safe View <a id="fts-quant-shard-detail" name="fts-quant-shard-detail"></a>

**The problem:** FSDP2 shards parameters by viewing them as DTensors and
splitting along dimensions; uint8 code tensors are not the sharder's object, and
naive sharding could cut a byte's two nibbles apart or split a block's scale
from its codes. **The shard-safe view** views packed codes as bf16 for the
sharder, lets FSDP shard and all-gather, and re-views the gathered tensor as
bytes; the re-view is exact. Scales are handled consistently, with the
double-quantization state replicated so block boundaries stay intact on every
rank. The check: the view round-trips bit-exactly and gather-then-dequantize
equals the single-device `dequantize`.

**The traffic factor:** bf16 weight bytes are $2P = 53.8$ GB for 27B; NF4 with
linear layers quantized and embedding/head at bf16 is
$4.127 P\_{\text{lin}}/8 + 2 P\_{\text{rest}} = 12.6 + 5.1 = 17.7$ GB; the ratio
is 3.04 — about three times, not four. The consequence: where the all-gather is
exposed, a third of the traffic is a third of the time. **The mixed-dtype
hazard** — a bf16 weight beside an fp32 adapter, or a uint8 code beside a bf16
scale — is the silent breakage the view exists for; a failed bit-exact round
trip is a view bug before it is an accuracy result.

### Full Fine-Tuning, Offload and the Node Counts <a id="fts-full-offload" name="fts-full-offload"></a>

**Full fine-tuning** at 16 bytes per parameter needs 18 cards of 40 GB or 7 of
80 GB for 27B; at $N = 8$ its per-GPU figure is 60.7 GB before activations.
**ZeRO-3 with CPU offload** of optimizer state puts 4 bytes per parameter on
each GPU and 12 on the host — 323 GB of host memory for 27B — costed, not run;
the price is the PCIe transfer's time. **The dense calibration arm** is
Qwen3-8B-Base full fine-tuning with fp32 sharded parameters, 19.8 GB per GPU
predicted including extra gradient traffic, checking the ledger's dense case
within 15 percent. **The fallback model** Qwen/Qwen3-32B: bf16 LoRA at 14.3 GB
per GPU at $N = 8$, full fine-tuning at 72.3 GB. **Node counts** are the
smallest $N$ whose ledger fits the card; **GPU-hours**: a LoRA run of 200 million
tokens at 30 percent MFU costs 8PD FLOPs — $8 \times 26.9 \times 10^9 \times 200 \times 10^6 \approx 4.1 \times 10^{19}$ FLOP — about 122 GPU-hours at A100
bf16's 312 TFLOPs times 30 percent MFU.

### Toolchains, Defaults and the Bisection <a id="fts-tools-detail" name="fts-tools-detail"></a>

**The recipe:** LoRA rank 16 on all linear layers, AdamW, linear warm-up and
decay, effective batch of 8 rows of 1,024 tokens, token-mean loss. PEFT with
TRL and torchtune express it; Unsloth, Axolotl and LLaMA-Factory are wrappers,
with Axolotl 0.21 the active alternative and Unsloth's patches changing
numerics. **Effective batch** $E = b \cdot k \cdot p$ rows (micro-batch,
accumulation, data-parallel), with $\lfloor n/E \rfloor$ steps; a warm-up
rounded by one step changes the learning rate by $\eta/S$ per step, 5 percent
at $S = 20$.

**Defaults differ and are found, not guessed.** Clipping, warm-up rounding and
loss normalization are the named suspects: a library's default clipping may be
absent or 1.0; its loss may be summed or averaged per sequence; its warm-up may
round differently. **The bisection** compares the library against the
from-scratch oracle's first 20 losses step by step, aligning the loss
normalization first, warm-up rounding second, clipping third, until the first 20
losses match within `rtol=1e-2` per step. The check's form is the claim: at
least two library defaults differ from the recipe, aligning them reproduces the
oracle's trace, and the defaults run diverges at the step the bisection names.

**Throughput differences** are attributed to named mechanisms — fused
cross-entropy, attention backend, packing, gradient checkpointing, compilation —
by an ablation ladder on PEFT with TRL (SDPA against flash attention, Liger
kernels, packing, checkpointing, `torch.compile`), one at a time. **Checks**:
`copy_lora_weights` into PEFT gives step-0 logits within $10^{-3}$ relative; the
aligned TRL run's first 20 losses are within `rtol=1e-2` per step of the
oracle; one-rank FSDP2 matches the plain loop within $10^{-3}$ relative per
step and two ranks match one within $10^{-2}$. `d2l.train_flops` reproduces the
4:6:6:8 pattern within 5 percent of `FlopCounterMode` on one layer.

### FLOPs, MFU and the 4:6:6:8 Pattern <a id="fts-flops-detail" name="fts-flops-detail"></a>

**FLOPs per token** for a dense model is 6P: 2P forward and 4P backward
(activation gradient's 2P and weight gradient's 2P). The **LoRA** arm's forward
is 2P — the adapters add a small term — and its backward does not compute frozen
weights' gradients: 2P for input gradients through frozen layers plus the
adapters' own, giving 4P. **Gradient checkpointing** adds a recomputed forward
(+2P): LoRA with checkpointing 6P, full fine-tuning with checkpointing 8P. The
pattern 4:6:6:8 in units of P per token is: LoRA 4, LoRA with checkpointing 6,
full fine-tuning 6, full with checkpointing 8.

**Qualifications:** attention's quadratic term is not in the 6P (it adds with
sequence length; small at rows of 1,024); the vocabulary's logits term is
separate and chunked loss keeps it out of peak memory but not out of the FLOP
count. `d2l.flops_per_token` returns the pattern's number. **MFU** is achieved
FLOPs per second over chip peak (`d2l.chip_specs`), labelled **"matmul-only"**
because the hybrid model's delta-rule kernels are invisible to the FLOP counter;
the Gated DeltaNet's work does not appear, so the ratio is the matmul's.
**GPU-hours** = FLOPs/(MFU × peak); the 200-million-token LoRA run:
$8PD = 4.1 \times 10^{19}$ FLOP at 30 percent MFU on A100 gives about 122
GPU-hours.

### Mixture-of-Experts at Scale and the Header Ledger <a id="fts-moe-detail" name="fts-moe-detail"></a>

**Qwen3.5-397B-A17B** — about 403 billion parameters, Apache-2.0 — has three
adapter groups: attention, shared experts and routed experts. Attention and
shared-expert adapters are dense and use the ledger's ordinary second term,
$16 P\_a/N\_a$. Routed-expert adapters multiply adapter memory by the expert
count while each token reaches a few experts, so the adapter's parameter count
is the expert count times per-expert adapter, while active adapter FLOPs are
per token's reached experts only. The frozen routed experts are placed by expert
parallelism, not gathered by FSDP. QLoRA's bytes and node counts follow from the
same formula; optimizer-state offload is costed as before; hosted trainers such
as Tinker run the recipe and leave data, mask, rank and learning rate to the
user.

**The T0 ledger** is a computation: it reads the safetensors header by range
request (`d2l.safetensors_header`,
[Section 18.1](02_pretrained.md#sec_lm_hf_models)), groups by module, sums
element counts, and evaluates LoRA on attention only, attention plus shared
experts, and every expert, each in bf16 and NF4. `d2l.min_gpus` gives the cards
needed, `d2l.fsdp_comm_time` with the dispatch model gives per-step
communication. The result is a table, not a run: the attention-only and
attention-plus-shared placements fit the node budget; the every-expert
placement is the term to cost; expert-parallel placement of frozen experts is
what makes the mixture's memory feasible.

### Worked Cases: Ledger, Node Counts and Communication by Numbers <a id="fts-worked" name="fts-worked"></a>

**The ledger for Qwen3.8-27B at $N = 8$.** 26,895,998,464 text-only parameters;
bf16 weights 53.8 GB, shard 6.72 GB. NF4 linear layers with bf16 embedding and
head: 24.4 billion linear parameters at 4.127 bits = 12.6 GB and 5.1 GB of
embedding and head (2.5 GB each) make 17.7 GB, divided by 8 gives 2.21 GB.
Adapters at rank 16 all-linear 0.23 GB per rank; gathered working set 4.84 GB
bf16 or 3.31 GB NF4; boundary activations 1.34 GB. Totals:
$6.72 + 0.23 + 4.84 + 1.34 = 13.13$ GB bf16 LoRA; $2.21 + 0.23 + 3.31 + 1.34 = 7.09$ GB QLoRA; full fine-tuning 60.7 GB per GPU at $N = 8$.

**Node counts.** Full fine-tuning 16 bytes per parameter: 18 cards of 40 GB or
7 of 80 GB. ZeRO-3 CPU offload: 4 bytes per parameter on GPU and 12 on host →
$12 \times 26.9 \times 10^9 = 323$ GB host. Dense calibration arm (8B full
fine-tuning, fp32 sharded): 19.8 GB per GPU. Fallback Qwen3-32B: bf16 LoRA
14.3 GB per GPU at $N = 8$, full fine-tuning 72.3 GB.

**Weight traffic.** bf16 bytes $2P = 53.8$ GB; NF4 bytes
$4.127 P\_{\text{lin}}/8 + 2 P\_{\text{rest}} = 12.6 + 5.1 = 17.7$ GB; ratio
$53.8/17.7 = 3.04$ — about three times, not four, because the embedding and
head stay bf16.

**Communication volume.** Per step per rank the all-gather moves about the
unit's bytes times $(N - 1)/N$: for a 27B layer unit of 4.84 GB gathered in
bf16, per-rank traffic per unit is about $4.84 \times 7/8 = 4.2$ GB; time is
that over link bandwidth — NVLink on an NVSwitch node, PCIe on a pair. Exposed
time is what compute does not hide: small on NVSwitch, the difference on PCIe.

**FLOP pattern.** LoRA 4P per token, LoRA with checkpointing 6P, full
fine-tuning 6P, full with checkpointing 8P; `d2l.train_flops` matches
`FlopCounterMode` within 5 percent on one layer. **GPU-hours:** 200 million
LoRA tokens, $8 \times 26.9 \times 10^9 \times 200 \times 10^6 \approx 4.3 \times 10^{19}$ FLOP; at 30 percent of A100's 312 TFLOPs bf16 (93.6 TFLOPs effective)
the time is about $4.6 \times 10^5$ s ≈ 127 GPU-hours (122 with rounded inputs).
**Warm-up off-by-one:** with $S = 20$, one step's rounding is $\eta/20 = 5$
percent of peak. **Effective batch:** 40,000 rows at $E = 16$ rows gives 2,500
steps; the T3 arms are 40 steps each (10 warm-up, 30 timed).

### Evaluation Protocol and Statistics for the Scale Runs <a id="fts-eval-protocol" name="fts-eval-protocol"></a>

**The T3 run**: 8× A100 40 GB, FSDP2 wrapping each decoder layer and the root,
`MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`, fp32 adapters,
meta-device initialization with rank-0 or sharded loading, distributed
checkpoints, `lm-sft-mix-v1`, global batch 16 rows of 1,024 tokens, micro-batch
2 per GPU, activation checkpointing and chunked loss. Arms: A1, bf16 LoRA rank
16; A2, QLoRA NF4 with double quantization in shard-safe mode; A3, Qwen3-8B-Base
full fine-tuning with fp32 sharded parameters, 40 steps each, with
`nvidia-smi topo -m`, the resolved Gated DeltaNet kernel tier and a rank-0
memory snapshot recorded first. **Fallback:** Qwen3-32B. **The T1 reduction**:
one-rank FSDP2 on `Qwen/Qwen3.5-0.8B-Base` with LoRA and QLoRA against the
plain loop, plus toolchain cells (the [Section 24.4](#sec_lm_lora) recipe in
PEFT with TRL, defaults then aligned, and torchtune from its committed log, 20
steps each; the ablation ladder). **The T2 pair** checks two-rank correctness
and the measured sharding factor.

**Checks**: parameter counts equal `sum(numel)` on the meta device —
26,895,998,464 text-only for Qwen3.8-27B, the Qwen3.5-0.8B-Base text count, and
8,190,735,360 for 8B; `train_flops` reproduces 4:6:6:8 within 5 percent of
`FlopCounterMode` on one layer; one-rank FSDP2 within $10^{-3}$ per step and
two ranks within $10^{-2}$; an adapter-only checkpoint from rank 0 reloads into
a single-GPU model with logits within bf16; the shard-safe view round-trips and
gather-then-dequantize equals single-device `dequantize`; the Gated DeltaNet
kernel matches the pure-PyTorch reference within bf16 on one layer;
`copy_lora_weights` into PEFT gives step-0 logits within $10^{-3}$ relative; the
aligned TRL run's first 20 losses are within `rtol=1e-2` per step of the oracle,
and the defaults run diverges at the step the bisection names.

**Claims (six)**: per-GPU peak memory is within 15 percent of the ledger for A1
and A2; A2's weight shard is about one third of A1's and its step time stays
within the dequantization overhead of A1, lower where communication-bound; A3's
peak is within 15 percent of its 19.8 GB prediction with extra gradient traffic;
exposed communication is small on an NVSwitch node and large on PCIe pairs,
whichever `topo.txt` shows; at least two library defaults differ from the
recipe, and aligning them reproduces the oracle's trace; throughput differences
are explained by named mechanisms, medians and IQRs over five repeats, no
ranking where ranges overlap.

**Hybrid kernel tiers**: Hub kernels, then `flash-linear-attention`, then the
pure-PyTorch chunked delta rule (correct but slow, memory-hungry, rejects
packing, warns when fast kernels were not used). Any failure, a NaN in a
delta-rule layer, or a first step far from the ledger triggers the dense
fallback; the mixed-precision policy must not cast the fp32 `A_log` and
gated-norm parameters. **Silent breakages to test**: every rank loading the full
checkpoint (eight times 54 GB); `reshard_after_forward=False` keeping an extra
full copy; the embedding and head at vocabulary 248,320 (2.5 GB each) and logits
returning if the loss is not chunked; mixed dtypes in one FSDP unit; comparing
arms with different masks or batches; one `nvidia-smi` reading instead of
`max_memory_allocated`, the snapshot and the topology; merging a 27B LoRA needs
about 54 GB of host RAM out of band. **Reused pieces**: `d2l.launch`
([Section 23.1](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_multinode_jobs)),
`d2l.fsdp_wrap`, `d2l.fsdp_train_step`,
`d2l.flops_per_token`, `d2l.mfu`
([Section 21.2](05_pretraining.md#sec_lm_reference_model), MFU sold as
"matmul-only"), `d2l.chip_specs`
([Section 22.1](06_hardware.md#sec_lm_accelerator_design)) and
`d2l.safetensors_header` ([Section 18.1](02_pretrained.md#sec_lm_hf_models)).

### Related Methods and Contrasts <a id="fts-relations" name="fts-relations"></a>

**Against FSDP's dense state
([Section 23.2](07_parallelism-01-multi-node-jobs-and-hang-diagnosis.md#sec_lm_fsdp)).**
The dense derivation shards parameters, gradients and optimizer state of a
fully trainable model; this section shards frozen weights at their storage
format and the adapters' small state — same formula, frozen weights' bytes and
the adapters' 16.

**Against expert parallelism
([Section 23.6](07_parallelism-03-expert-parallelism.md#sec_lm_expert_parallel)).**
Routed experts are placed by expert parallelism; the header ledger prices
adapters on attention, shared experts and every expert, with the dispatch model
giving per-step communication.

**Against LoRA ([Section 24.4](#sec_lm_lora)).** The layer and scaling rule are
unchanged; sharding adds the all-gather and the shard-safe view. **Against
QLoRA ([Section 24.5](#sec_lm_qlora)).** The quantized codes are the tensor the
sharder cannot split directly; the shard-safe view is the addition, and
double-quantization state is replicated.

**Against full fine-tuning ([Section 24.1](#sec_lm_full_finetuning)).** The
dense calibration arm is full fine-tuning in the sharded setting with extra
gradient traffic; the node-count arithmetic prices the method that does not
fit.

**Against toolchains and hosted trainers.** PEFT with TRL, torchtune, Unsloth,
Axolotl, LLaMA-Factory and Tinker are the recipe's expressions; the bisection,
ablation ladder and checks separate a configuration difference from a
throughput mechanism.

**Against inference serving
([Chapter 29](13_inference.md#chap_lm_inference)).** The `QTensor` layout is
shared, and the shard-safe view's byte-level identity is the inference chapters'
precondition; serving many adapters is
[Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving).

### Open Questions: Fine-Tuning at Scale <a id="fts-open" name="fts-open"></a>

- **Gather traffic of frozen weights:** LoRA does not remove the all-gather;
  whether a different placement (keep frozen weights gathered, shard
  activations; tensor-parallel the layers) removes more traffic at what memory
  is open.
- **Placement on the mixture:** whether every-expert adapters are ever worth
  their memory, or attention-plus-shared is the right default, is empirical —
  the table is arithmetic, not a run.
- **Offload economics:** the ZeRO-3 CPU-offload arithmetic (4 GPU, 12 host, 323
  GB) is costed, not run; PCIe transfer time against compute, and whether
  prefetch hides it, is unmeasured.
- **Toolchain alignment:** whether major toolchains converge on a canonical
  recipe or keep diverging as defaults are added.
- **Hybrid kernel tier:** whether delta-rule kernels will be counted by the FLOP
  counter and whether the "matmul-only" MFU caveat persists.
- **Distributed checkpoint:** whether sharded dense formats standardize, and
  whether a merged 27B LoRA (54 GB host RAM out of band) should be merged in a
  distributed way.

### A Checklist for a Multi-GPU Fine-Tuning Run <a id="fts-checklist" name="fts-checklist"></a>

1. **Write the ledger before renting.** $(b\_w P\_{\text{lin}} + 2 P\_{\text{rest}})/N + 16 P\_a/N\_a + k\_g W\_{\max} + W\_{\text{emb}} + A + \Lambda$; solve for the card with `d2l.min_gpus`.
2. **Record topology and kernels first.** `nvidia-smi topo -m` to `topo.txt`,
   resolved kernel tier, rank-0 memory snapshot.
3. **Pick the wrapping.** FSDP2 `fully_shard` per decoder layer and root;
   `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`; fp32 adapters;
   meta-device initialization; distributed checkpoints.
4. **Check parameter counts.** `sum(numel)` on the meta device equals the
   text-only count; the adapter count equals the target set's sum.
5. **Use the shard-safe view for quantized codes.** View codes as bf16 for the
   sharder, re-view bytes after gather; round trip bit-exact; gather-then-
   dequantize equals the single-device path; double-quantization state
   replicated.
6. **Write the recipe once.** LoRA rank 16 all-linear, AdamW, linear warm-up and
   decay, effective batch 8 rows of 1,024, token-mean loss; $E = b \cdot k \cdot p$ rows with $\lfloor n/E \rfloor$ steps.
7. **Bisect the library against the oracle.** Align loss normalization, warm-up
   rounding and clipping until the first 20 losses are within `rtol=1e-2` per
   step; record defaults and aligned configuration.
8. **Attribute throughput.** Ablation ladder — attention backend, fused
   cross-entropy, Liger kernels, packing, checkpointing, compilation — one at a
   time; medians and IQRs over five repeats.
9. **Report tolerances.** Ledger within 15 percent; one-rank FSDP2 within
   $10^{-3}$ per step and two ranks within $10^{-2}$; `train_flops` within 5
   percent; aligned trace within `rtol=1e-2`.
10. **Read the header for the model that fits no node.** The T0 ledger reads
    the safetensors header by range request, groups parameters, and prices
    adapter placements — a table, not a run.

### What the Section Establishes <a id="fts-closing" name="fts-closing"></a>

The section's exact content is a ledger and its checks. Frozen weights are
sharded and all-gathered per layer under FSDP2 just like trainable state, so LoRA
does not remove the weight traffic; the per-GPU ledger is
$M=(b\_w P\_{\text{lin}}+2P\_{\text{rest}})/N+16P\_a/N\_a+k\_g W\_{\max}+W\_{\text{emb}}+A+\Lambda$,
and `d2l.min_gpus` solves it for the card. For Qwen3.8-27B at $N=8$ it gives
13.1 GB for bf16 LoRA and 7.1 GB for QLoRA per GPU, against 60.7 GB for full
fine-tuning. QLoRA's packed codes are viewed as bf16 for the sharder and
re-viewed as bytes after the gather; weight traffic falls about three times, not
four, because embedding and head stay bf16. Full fine-tuning of 27B at 16 bytes
per parameter needs 18 cards of 40 GB or 7 of 80 GB; ZeRO-3 CPU offload puts 4
bytes per parameter on the GPU and 12 on the host (323 GB for 27B). A toolchain
is the recipe in configuration: library defaults that differ — clipping, warm-up
rounding, loss normalization — are found by bisection against the oracle's first
20 losses, and throughput gaps are attributed to named mechanisms. Past one node,
the mixture-of-experts ledger puts adapters on attention and shared experts,
counts routed-expert adapters by expert count, and places frozen experts by
expert parallelism; it is arithmetic on a header, not a run. The notebook checks
memory within 15 percent of the ledger for A1 and A2, the 4:6:6:8 FLOP pattern,
shard-safe exactness, two-rank agreement and the aligned TRL trace.

The larger claim — that a 27B model fine-tunes on one node — is the ledger's
answer: the adapter arms' 13.1 and 7.1 GB per GPU fit a 40 GB card, full
fine-tuning's 60.7 GB does not, and the checks test the ledger against
`max_memory_allocated`. Know the weight shard's bytes, adapter share, gathered
working set, embedding replication, boundary activations and NCCL reserve; make
the node count the inequality's answer; check topology and trace before trusting
the time.

### An Annotated Example: A 27B LoRA Step through the Ledger <a id="fts-example" name="fts-example"></a>

One step of arm A1 — bf16 LoRA rank 16 on Qwen3.8-27B, eight 40 GB cards.
**Weights' shard** 6.72 GB: 26.9 billion parameters at bf16, 53.8 GB, divided by
eight. **Adapters** 0.23 GB per rank at 16 bytes per parameter — about 115
million adapter parameters over the eight ranks' budget. **Gathered working
set** 4.84 GB: the unit in flight's weights gathered in bf16, the largest
layer's share times the groups prefetched. **Embedding** replicated — 2.5 GB on
every rank — and **boundary activations** 1.34 GB: what checkpointing keeps at
layer boundaries for the micro-batch of two rows of 1,024 tokens. **NCCL
buffers and allocator** $\Lambda$ is the residual. Total 13.1 GB of the 40 GB
card, the rest for internal activations, the logits' chunk and allocator
headroom.

**The step's timeline:** each decoder-layer unit is all-gathered, computed and
re-sharded; the prefetch overlaps the next unit's gather with the current
unit's compute; adapter gradients are reduce-scattered over the ranks that share
them; compute spans dominate and NCCL spans are mostly hidden on the NVSwitch
node. **FLOPs per token** are 4P by the pattern (2P forward plus 2P backward
through frozen layers), times the tokens per step: the T3 batch of 16 rows ×
1,024 tokens = 16,384 tokens → $4 \times 26.9 \times 10^9 \times 16{,}384 = 1.76 \times 10^{15}$ FLOP per step; at 30 percent MFU on eight A100s
($8 \times 93.6$ TFLOPs = 749 TFLOPs effective) the step's compute is about
2.3 seconds. The **step's memory** is 13.1 GB plus internal activations.

**The comparison's step** A2 (QLoRA): weights' shard 2.21 GB, working set 3.31
GB, rest the same, total 7.1 GB; dequantization adds arithmetic and removes
two-thirds of the all-gather; step time stays within the dequantization's
overhead of A1's, lower where communication-bound. **The full fine-tuning step**
A3 (8B): the dense calibration arm's 19.8 GB per GPU at $N = 8$. **Lesson:**
each ledger term is a choice — wrapping, precision, adapter replication,
prefetch, batch — and the step's fit is the sum's; changing one term means
recomputing it before the run, and the checks compare `max_memory_allocated`
with the new sum.

### Notation for This Section <a id="fts-notation" name="fts-notation"></a>

$N$ is the number of ranks; $N\_a$ the ranks sharing adapters; $b\_w$ bytes per
linear parameter (2 bf16, 4.127 NF4 with double quantization); $P\_{\text{lin}}$
linear parameters; $P\_{\text{rest}}$ embedding and head parameters in bf16;
$P\_a$ adapter parameters; $k\_g$ gather groups in flight; $W\_{\max}$ the
largest group's weight bytes; $W\_{\text{emb}}$ replicated embedding table; $A$
boundary activations; $\Lambda$ NCCL buffers and allocator; $M$ per-GPU memory.
FLOP symbols: $P$ model parameters, $D$ tokens, $8PD$ full fine-tuning FLOPs,
pattern in units of P per token: 4 LoRA, 6 LoRA with checkpointing and full
fine-tuning, 8 full with checkpointing; MFU labelled "matmul-only" for the
hybrid. Communication symbols: link bandwidth and exposed time; toolchain
symbols: $E = b \cdot k \cdot p$ rows with $\lfloor n/E \rfloor$ steps, warm-up
$S$, $\eta/S$; tolerances 15 percent, $10^{-3}$, $10^{-2}$, 5 percent,
`rtol=1e-2`. Model names: Qwen3.8-27B (26,895,998,464 text-only), Qwen3-8B
(8,190,735,360), Qwen3-32B (fallback), Qwen3.5-0.8B-Base (T1),
Qwen3.5-397B-A17B (about 403 billion, Apache-2.0). Tables name $N$, storage
format, allocated/reserved, FLOP pattern and toolchain defaults in their
headers.

### Reading the Section's Claims <a id="fts-reading" name="fts-reading"></a>

**Memory claim:** per-GPU peak memory is within 15 percent of the ledger for A1
and A2 — measured `max_memory_allocated` against the ledger's sum, per component
group, with $\Lambda$ the explained residual. **Shard and step-time claim:**
A2's weight shard is about one third of A1's and its step time stays within the
dequantization overhead of A1, lower where the step is communication-bound —
sharded weight bytes and timed step, five repeats, medians and IQRs, no ranking
where ranges overlap. **Dense calibration claim:** A3's peak is within 15
percent of its 19.8 GB prediction with extra gradient traffic. **Communication
claim:** exposed communication is small on an NVSwitch node and large on PCIe
pairs, whichever `topo.txt` shows. **Toolchain claim:** at least two library
defaults differ from the recipe, and aligning them reproduces the oracle's trace
(per-step relative difference within `rtol=1e-2`, bisection names the divergence
step). **Throughput claim:** differences are explained by named mechanisms,
medians and IQRs over five repeats.

**Negative claims:** LoRA does not remove the all-gather; the embedding and head
stay bf16 and cap the traffic's factor at about three;
`reshard_after_forward=False` keeps an extra copy; every rank loading the full
checkpoint is eight times 54 GB; merging a 27B LoRA needs 54 GB of host RAM out
of band. Each has a silent-breakage test or a sentence.

### Topology, Bandwidth and the Exposed Time by Numbers <a id="fts-topo" name="fts-topo"></a>

`nvidia-smi topo -m` writes the GPU-to-GPU matrix: NVLink's `NV12`, a PCIe
switch's `PIX`, a different CPU socket's `SYS`. An **NVSwitch node** has an
NVLink fabric with full bisection; a **PCIe pair** shares host lanes, and the
all-gather crosses the host.

**Volume per step per rank:** the all-gather moves of the order of the unit's
gathered bytes times $(N - 1)/N$; summed over units it is the model's weight
bytes times $(N - 1)/N$ per rank per step — in bf16, $53.8 \times 7/8 \approx 47.1$ GB per rank per step for 27B at $N = 8$; in NF4, $17.7 \times 7/8 \approx 15.5$ GB. **Time:** traffic over link bandwidth — at NVLink bandwidth of
hundreds of GB/s the bf16 traffic is tens of milliseconds; at PCIe bandwidth of
tens of GB/s it is hundreds of milliseconds. **Compute per step:** the LoRA
step's $1.76 \times 10^{15}$ FLOP at 749 TFLOPs effective is about 2.3 s.
**Exposed time** is $\max(0, \text{comm} - \text{compute})$ per unit plus
non-overlappable dependencies: small on NVSwitch, the difference on PCIe. The
timeline figures are the profiler's compute and NCCL spans for A1 and A2 on the
recorded topology.

**The prefetch's memory:** overlap is bought with the ledger's $k\_g W\_{\max}$ term — prefetched groups are gathered but not yet computed, so they
occupy memory; turning off prefetch to save working set bytes exposes the
communication. **Recommendation:** record `topo.txt`, compute volume and time,
compare with the measured exposed share, attribute throughput claims to the
topology, not the toolchain. **A2 comparison:** its all-gather is a third of
A1's, so on a PCIe pair its exposed time is correspondingly smaller; on an
NVSwitch node both are hidden and the dequantization's overhead decides — the
qualifier's meaning.

### What the Section Establishes, Continued <a id="fts-closing2" name="fts-closing2"></a>

The sharded terms fall as $1/N$ while gathered, replicated and boundary terms do
not — the ledger has a floor; adding GPUs past it buys speed, not memory. The
ledger prices full fine-tuning (60.7 GB per GPU at $N=8$, does not fit), then
the adapter arms (13.1 and 7.1 GB, fit with room). Portable part: the formula
and the checks; the T3 run is one 8×A100 40 GB node, the T1 reduction one rank,
the mixture ledger arithmetic. Numbers: 53.8 GB bf16 vs 17.7 GB NF4 (factor
about three); 18 cards of 40 GB or 7 of 80 GB for full fine-tuning; 4 and 12
bytes per parameter offload (323 GB host); 4:6:6:8 pattern; 122 GPU-hours for
200M tokens at 30% MFU; tolerances 15%, $10^{-3}$, $10^{-2}$, 5%, `rtol=1e-2`.

### The Shard Sizes at N = 1, 2, 4 and 8 <a id="fts-shards" name="fts-shards"></a>

**The bf16 shard** of Qwen3.8-27B: 53.8 GB at $N = 1$, 26.9 GB at $N = 2$, 13.45
GB at $N = 4$, 6.72 GB at $N = 8$. **The NF4 shard**: 17.7 GB, 8.84 GB, 4.42
GB, 2.21 GB. **Adapters**: $16 P\_a/N\_a$ — shared over all ranks, 0.23 GB at
$N = 8$ and 1.84 GB at $N = 1$; 0.46 GB at $N = 4$. **Gathered working set**:
4.84 GB bf16 and 3.31 GB NF4 at every $N$ — the unit in flight, not the shard.
**Boundary activations** 1.34 GB at every $N$. **Embedding**: bf16 table,
replicated or sharded as the root's unit decides.

**Reading:** at $N = 1$ the bf16 arm's weights alone (53.8 GB) exceed a 40 GB
card; the NF4 arm's 17.7 GB fit. At $N = 2$ the bf16 shard is 26.9 GB and the
other terms make the ledger tight on 40 GB; the NF4 shard is 8.84 GB and fits.
At $N = 8$ the ledgers are 13.1 and 7.1 GB. The shrink is the $1/N$ weight term;
the working set, boundary activations and replicated terms stay — the floor.
**Checks at $N = 1, 2, 8$** compare the ledger with `max_memory_allocated` per
component group within 15 percent; adapter replication changes with the sharing
decision ($N\_a$). **Use:** read the shards at candidate $N$, add constants,
pick the smallest $N$ whose sum with the reserve fits the card —
`d2l.min_gpus`'s inequality.

### What the Notebook Measures <a id="ft-scale-notebook" name="ft-scale-notebook"></a>

Notebook: T3 on 8×A100 40 GB, FSDP2 wrapping each decoder layer and root,
`MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`, fp32 adapters,
meta-device initialization, distributed checkpoints, `lm-sft-mix-v1`, global
batch 16 rows of 1,024 tokens, micro-batch 2 per GPU, activation checkpointing,
chunked loss. Arms: A1 bf16 LoRA rank 16; A2 QLoRA NF4 double quantization in
shard-safe mode; A3 Qwen3-8B-Base full fine-tuning with fp32 sharded
parameters; 40 steps each (10 warm-up, 30 timed), recording `nvidia-smi topo
-m`, Gated DeltaNet kernel tier and a rank-0 memory snapshot. Fallback:
Qwen3-32B. T1: one-rank FSDP2 on `Qwen3.5-0.8B-Base` against the plain loop,
plus PEFT-with-TRL (defaults, aligned) and torchtune toolchain cells and the
ablation ladder. T2: two-rank correctness and sharding factor. Checks:
`sum(numel)` on meta device (26,895,998,464 for 27B; 8,190,735,360 for 8B);
`train_flops` 4:6:6:8 within 5%; one-rank FSDP2 within $10^{-3}$ per step, two
ranks within $10^{-2}$; adapter checkpoint reload within bf16; shard-safe round
trip; Gated DeltaNet vs pure-PyTorch within bf16; `copy_lora_weights` step-0
logits within $10^{-3}$; aligned TRL first 20 losses within `rtol=1e-2`. Claims:
per-GPU memory within 15% of ledger; A2 shard one third of A1's and step time
within dequantization overhead, lower where communication-bound; A3 within 15%
of 19.8 GB; exposed communication small on NVSwitch, large on PCIe; ≥2 library
defaults differ and alignment reproduces the oracle; throughput attributed to
named mechanisms (medians/IQRs over five repeats). Kernel tiers and silent
breakages as above; reused `launch`, `fsdp_wrap`, `fsdp_train_step`,
`flops_per_token`, `mfu` (matmul-only), `chip_specs`, `safetensors_header`.

### Summary <a id="summary-6" name="summary-6"></a>

- FSDP2 wraps each decoder layer and root under
  `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`; frozen weights
  are sharded and all-gathered per layer like any state, so LoRA removes
  gradient and optimizer state but not weight traffic; adapters are fp32 and
  sharded or replicated.
- The per-GPU ledger is
  $M=(b\_w P\_{\text{lin}}+2P\_{\text{rest}})/N+16P\_a/N\_a+k\_g W\_{\max}+W\_{\text{emb}}+A+\Lambda$;
  for Qwen3.8-27B at $N=8$: 6.72 GB (bf16) or 2.21 GB (NF4) weights, 0.23 GB
  adapters, 4.84 or 3.31 GB gathered working set, 1.34 GB boundary activations;
  13.1 GB LoRA, 7.1 GB QLoRA, against 60.7 GB full fine-tuning; `d2l.min_gpus`
  solves for the card.
- Quantized codes are viewed as bf16 for the sharder and re-viewed as bytes
  after the gather (shard-safe mode); double-quantization state is replicated;
  weight traffic falls about three times, not four, because embedding and head
  stay bf16 (53.8 GB bf16 vs 17.7 GB NF4 for 27B).
- Full fine-tuning of 27B at 16 bytes per parameter needs 18 cards of 40 GB or 7
  of 80 GB; ZeRO-3 CPU offload puts 4 bytes per parameter on GPU and 12 on host
  (323 GB for 27B); the dense calibration arm (8B full fine-tuning, fp32
  sharded) predicts 19.8 GB per GPU; the Qwen3-32B fallback is 14.3 GB per GPU
  for bf16 LoRA and 72.3 GB full fine-tuning.
- A toolchain is the recipe in configuration: LoRA rank 16 all-linear, AdamW,
  linear warm-up and decay, effective batch 8 rows of 1,024, token-mean loss;
  $E=b\cdot k\cdot p$ rows with $\lfloor n/E\rfloor$ steps and a one-step warm-up
  rounding at $\eta/S$ (5 percent at $S=20$); defaults differ (clipping, warm-up
  rounding, loss normalization) and are found by bisecting the library against
  the oracle's first 20 losses within `rtol=1e-2`.
- The 4:6:6:8 pattern is FLOPs per token in units of P: LoRA 4, LoRA with
  checkpointing 6, full fine-tuning 6, full with checkpointing 8;
  `d2l.train_flops` matches `FlopCounterMode` within 5 percent on one layer; MFU
  is labelled "matmul-only" and 200M LoRA tokens at 30 percent MFU are about
  122 GPU-hours.
- Past one node the mixture Qwen3.5-397B-A17B (about 403 billion parameters,
  Apache-2.0) has three adapter groups — attention, shared experts, routed
  experts — with routed-expert adapters multiplied by the expert count and
  frozen experts placed by expert parallelism; the T0 ledger reads the
  safetensors header by range request and is a table, not a run.
- The checks are the ledger's equalities and tolerances (15 percent memory,
  $10^{-3}$ one-rank FSDP2, $10^{-2}$ two ranks, 5 percent FLOPs, exact
  shard-safe round trip, kernel reference within bf16, step-0 logits within
  $10^{-3}$); the six claims cover memory, the shard ratio, the dense
  calibration, exposed communication, library defaults and attributed
  throughput.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(derive) The ledger and sharding factor.** Compute the per-GPU ledger term
   by term for Qwen3.8-27B at $N=8$ (weights 6.72 GB bf16 or 2.21 GB NF4,
   adapters 0.23 GB, working set 4.84 or 3.31 GB, boundary activations 1.34 GB;
   totals 13.1 and 7.1 GB) and state which terms do not fall with $N$; derive
   the factor of about three from 53.8 GB bf16 and 17.7 GB NF4.
1. **(derive) Cards and GPU-hours.** Derive the node count for full fine-tuning
   of 27B at 16, 10 and 6 bytes per parameter on 40 GB and 80 GB cards (18 and
   7 at 16 bytes); compute the FLOPs of 200M LoRA tokens and the GPU-hours at
   30 percent MFU on A100's 312 TFLOPs (about 122).
1. **(derive) Effective batch and warm-up rounding.** For $E=b\cdot k\cdot p$
   rows and $n$ rows derive $\lfloor n/E\rfloor$ steps; with the T3 batch of 16
   rows of 1,024 tokens and 40,000 rows give 2,500 steps; show one-step warm-up
   rounding at $S=20$ is $\eta/20=5$ percent.
1. **(check) Ledger arithmetic and shard-safe view.** Check the 13.1, 7.1 and
   60.7 GB figures at $N=8$ term by term; check the shard-safe view round trip
   bit-exactly and that gather-then-dequantize equals the single-device path.
1. **(measure) Ablation ladder and toolchains.** On PEFT with TRL measure
   throughput with SDPA vs flash attention, Liger kernels, packing,
   checkpointing and `torch.compile`, one at a time (medians and IQRs over five
   repeats); compare PEFT with TRL and torchtune at matched settings.
1. **(open) Configuration diffs and a single-GPU 27B QLoRA run.** Diff the two
   toolchains' defaults and classify each as changing the first 20 losses or
   only speed; run QLoRA of 27B on one T2 card at the ledger's 24.2 GB
   prediction and report the largest sequence length that fits with
   checkpointing.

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
[Section 24.1](#sec_lm_full_finetuning). And averaging LoRA factors separately
is not a merge of their products: the exact operations are to merge the
products or to concatenate the factors. Choosing $\lambda = 1/k$ out of habit
is also wrong for task arithmetic, since the vectors add rather than average.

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

Averaging checkpoints of one run is a **soup**: the model soup of several seeds,
or of the reference model's branch checkpoints
(`lm-r2-s{4500,4800,5100}`), averages weights that lie in one basin and usually
costs no accuracy while reducing variance. Interpolating toward the base is a
retention dial — as $\lambda$ falls from 1 toward 0 the task advantage fades and
the general suite recovers — and replay is the other dial: mixing 10 to 30% of
`lm-sft-mix-v0` into a task fine-tune reduces forgetting at a small cost in task
accuracy. Forgetting is measured on the evaluation suite (ARC-Challenge and
MMLU-Pro subsets of 500 items with paired intervals), not only on the format of
the training task; a merge that is worse than both single adapters on its own
task is reported plainly.

Composing two LoRA adapters has one exact operation: concatenating their
factors raises the rank to the sum $\sum\_i r\_i$ and represents the exact sum
of the deltas. Averaging $A$ and $B$ separately is not exact, and
`d2l.compose_lora` implements the exact concatenation; PEFT's
`add_weighted_adapter` with `combination_type='cat'` agrees to $10^{-5}$ in
fp32, while averaging factors does not represent the sum of the products.
Merging into a quantized base is lossy, as [Section 24.5](#sec_lm_qlora) showed:
merge in bf16 first.

### Task Vectors and Task Arithmetic in Detail <a id="merge-task-vectors-detail" name="merge-task-vectors-detail"></a>

$\tau=\theta\_{\text{ft}}-\theta\_0$ is elementwise; $\lambda=0$ is the base,
1 the fine-tuned checkpoint, between them an interpolation. The sum is the
first-order guess; the loss's nonlinearity gives the residual. Inputs share one
base; `d2l.task_vector` refuses another base, architecture or tokenizer. The
sweep is $\lambda\in\\{0.3,0.5,0.7,1.0\\}$; $\lambda$ between 0.5 and 1 keeps most
of each gain. $\lambda=1/k$ is wrong because vectors add, not average — it
scales each displacement down by k. Storage: 596M parameters, 2.4 GB fp32 for
Qwen3-0.6B; LoRA vectors live in their factors — merge products or concatenate
factors, never average A and B separately. Tied embedding/head entries count
once. Task arithmetic is the baseline; TIES, DARE and SLERP refine entry
combination; soup and interpolation are the checkpoint/retention combinations;
concatenation is exact LoRA composition.

### The Linearization Residual and Cross-Curvature in Detail <a id="merge-residual-detail" name="merge-residual-detail"></a>

For two vectors a and b about the base,

$$L(\theta\_0 + a + b) = L(\theta\_0) + g^{\top}(a + b) + \tfrac{1}{2}(a + b)^{\top} H (a + b) + \cdots,$$

while the linear prediction adds the two single-task losses and misses the
**cross-curvature term** $a^{\top} H b$. The residual is measured merged loss
minus linear prediction. Its sign is the cross term's sign; the Hessian is not
diagonal, and positive semidefiniteness at a minimum does not constrain the
cross term's sign. The sign-disagreement rate (fraction of coordinates where
the vectors' signs differ), cosine similarity and elementwise products are the
pre-merge diagnostics; agreeing vectors have small cross terms, disagreeing ones
cancel shared coordinates and have large ones. The Taylor expansion is local
($\lambda\tau$ is not infinitesimal), so the measured residual checks it.

### Ancestry, Tokenizers and the Loss Barrier in Detail <a id="merge-ancestry-detail" name="merge-ancestry-detail"></a>

The **ancestry demonstration** trains tiny models from different
initializations and plots loss along the linear interpolation: same-base
fine-tunes stay in one basin (low loss), unrelated models show a **loss
barrier** — linear mode connectivity. Networks have exact permutation
symmetries, so two initializations could in principle be permutations; the check
is the empirical interpolation. **Tokenizer**: different tokenizers have
different vocabularies and row alignment; a delta from one is not a delta in the
other's space, and the check raises on key or shape mismatches (the exercise's
example is the reference model against Qwen3). **Precision**: merge in fp32 and
cast once; bf16 loses deltas below half an ulp; a quantized base is merged in
bf16 first. The single-task check recovers the fine-tuned weights exactly at
$\lambda=1$.

### TIES: Trimming, Election and Agreement in Detail <a id="merge-ties-detail" name="merge-ties-detail"></a>

**Trim** keeps the top fraction of each vector's entries by magnitude (density
0.2; threshold at the $(1-\text{density})$ quantile): the top 20% of Gaussian
entries carry about 65% of the energy, so zeroing the rest loses little and
removes noise and disagreement. **Elect a sign** per coordinate by magnitude
mass; when vectors disagree, the larger-magnitude side wins and the other entry
is discarded. **Merge agreeing entries** by averaging those that agree with the
elected sign; non-agreeing entries are zero. TIES reproduces a six-entry hand
table. The sign-disagreement rate is the diagnostic: high means TIES differs
from plain addition, low means they nearly agree. The claim that TIES and DARE
with TIES keep both tasks is stated only if the paired interval over 200 items
excludes zero and exceeds the seed spread. Composes with DARE's mask, task
arithmetic's $\lambda$, and LoRA concatenation; PEFT `ties` agrees to $10^{-5}$
in fp32.

### DARE: Drop, Rescale and the Variance in Detail <a id="merge-dare-detail" name="merge-dare-detail"></a>

With Bernoulli mask m keeping each entry with probability $1-p$,
$\tilde{\tau}=m\tau/(1-p)$ is unbiased. Its variance is
$\mathrm{Var}(\tilde{\tau})=\tau^2 p/(1-p)$: the second moment is
$\tau^2/(1-p)$ against mean-square $\tau^2$. A layer's output keeps its mean
with variance $(p/(1-p))\sum\_i x\_i^2\tau\_i^2$; at $p=0.9$ surviving entries
are multiplied by 10 and the variance is 9× the no-drop variance. Derivation:
$\mathbb{E}[m^2]=\mathbb{E}[m]=1-p$, so $\mathbb{E}[\tilde{\tau}^2]=\tau^2/(1-p)$.
The notebook checks mean and variance within 2% over $10^4$ masks. DARE runs
with task arithmetic and with TIES over three mask seeds (the variance's
sampling); differences must exceed the seed spread and the paired interval's
zero. Code: `mask = torch.bernoulli(torch.full_like(tau, 1 - p)); tau_dare =
mask * tau / (1 - p)`. Sparsifying reduces conflicts, and the rescale preserves
the expected delta.

### SLERP and the Geometry of Averaging in Detail <a id="merge-slerp-detail" name="merge-slerp-detail"></a>

For vectors p and q with angle $\Omega$, $\cos\Omega=\langle p,q\rangle/(\lVert p\rVert\lVert q\rVert)$,

$$\mathrm{slerp}(p,q;t)=\frac{\sin((1-t)\Omega)}{\sin\Omega}p+\frac{\sin(t\Omega)}{\sin\Omega}q,$$

which is p at $t=0$, q at $t=1$, stays on the sphere for equal norms, and
rotates direction linearly in angle. For two fine-tunes of one base the angle is
tiny, so SLERP reduces to plain averaging to first order; the notebook confirms
it equals averaging in direction and reports the small norm difference. SLERP of
task vectors applies the formula to the vectors themselves. Checks: endpoints,
antipodal vectors ($\Omega=\pi$, degenerate, $\sin\Omega=0$), colinear vectors
($\Omega=0$, limit is linear interpolation). For same-base fine-tunes the
difference is second order in the angle; for unrelated models the angle is large
and the ancestry barrier applies. SLERP is the library option and a mergekit
method.

### Soups, Interpolation and Replay in Detail <a id="merge-soups-detail" name="merge-soups-detail"></a>

Checkpoints of one run — seeds or branch checkpoints `lm-r2-s{4500,4800,5100}` —
lie in one basin; averaging their weights usually costs no accuracy and reduces
variance (the averaged predictor is the ensemble's first-order approximation in
a flat region). The premise is the ancestry demonstration's linear connectivity.
Variants: uniform average, weighted soup, greedy soup adding checkpoints if the
suite score does not fall; the notebook uses uniform. **Interpolation toward the
base** is the retention dial ($\lambda$ from 1 to 0 fades task advantage and
recovers the suite; five points evaluated). **Replay** mixes 10–30% of
`lm-sft-mix-v0` into a task fine-tune (arms 0, 10, 30%) at a small task cost.
**The suite** is ARC-Challenge and MMLU-Pro subsets of 500 items with paired
intervals. A merge worse than both singles is reported plainly; the two-task
pareto plot is the figure.

### Composing LoRA Adapters and Exact Concatenation <a id="merge-lora-compose" name="merge-lora-compose"></a>

The exact operation is **concatenating the factors**: with updates
$\gamma\_1 B\_1 A\_1$ and $\gamma\_2 B\_2 A\_2$, their sum is
$[\gamma\_1 B\_1, \gamma\_2 B\_2] [A\_1; A\_2]$ — factors concatenated along the
rank axis with scalings folded in — a rank-<span></span>$(r\_1 + r\_2)$ update whose product
is the exact sum. **Averaging A and B separately is not exact**: the product of
averages contains cross terms $B\_1 A\_2$ and $B\_2 A\_1$ that the sum of
products does not, and misses the scaling.

`d2l.compose_lora` implements exact concatenation; the check is exactness to
$10^{-6}$ and PEFT's `add_weighted_adapter` with `combination_type='cat'` to
$10^{-5}$ in fp32. **Cost**: the concatenated rank is $r\_1 + r\_2$, so compute
and memory grow with the number of composed adapters — the price of exactness.
**Alternatives**: merge the products into dense weights (`d2l.merge_lora`, exact
in fp32); factor-averaged adapters (cheap, lossy); weighted combination with a
per-adapter $\lambda$. **Merging into a quantized base** is lossy as
[Section 24.5](#sec_lm_qlora) showed: the codes cannot hold the summed delta
exactly, so merge in bf16 first; merged-and-requantized weight is a new
quantization. **Relation to task arithmetic**: the two LoRA task vectors are
their dense updates $\gamma\_1 B\_1 A\_1$ and $\gamma\_2 B\_2 A\_2$; exact
concatenation sums them; TIES or DARE are combination rules with trims and
masks; factor-averaging is the approximation the notebook compares. Reuse:
`d2l.lora_state_dict` and `d2l.merge_lora` from
[Section 24.4](#sec_lm_lora).

### Worked Cases: Vectors, Variance and Conflicts by Numbers <a id="merge-worked" name="merge-worked"></a>

**TIES on six entries.** Two trimmed task vectors at density 0.5 (top 3 entries
each): $v\_1 = [0.5, -0.3, 0.2, 0.8, -0.4, 0.4]$ and
$v\_2 = [-0.6, 0.2, -0.7, -0.5, 0.3, 0.6]$. The trims keep v₁'s 0.8 (pos 4),
0.5 (pos 1), −0.4 (pos 5) and v₂'s −0.7 (pos 3), −0.6 (pos 1), 0.6 (pos 6).
Election: position 1 has +0.5 against −0.6, the negative side's mass larger, so
−0.6 wins and 0.5 is discarded; position 3 has −0.7 alone; position 4 +0.8
alone; position 5 −0.4 alone; position 6 has +0.4 and +0.6 agreeing, average
0.5; position 2 has nothing. The merged vector is
$[-0.6, 0, -0.7, 0.8, -0.4, 0.5]$: one conflict resolved, one agreement
averaged, two entries kept singly.

**DARE's numbers.** At $p = 0.9$, surviving entries are multiplied by 10 and
the variance factor $p/(1-p) = 9$. For a layer with inputs $x = 1$ and deltas
$\tau = 1$ over 100 coordinates, the output's mean is 100 and variance is
$9 \times 100 = 900$, standard deviation 30 — 30 percent noise. At $p = 0.5$
the factors are 2 and 1; at $p = 0.1$ they are 1.11 and 0.11 (scale factor
$1/(1-p) = 1.11$, variance factor $p/(1-p) = 0.11$). Mean and variance are
checked within 2 percent over $10^4$ masks.

**The residual and the cross term.** For two vectors a, b the linear prediction
misses $a^{\top} H b$; if they are nearly orthogonal in the Hessian's metric the
merge is additive. The sign-disagreement rate is the cheap surrogate, printed
by the opening cell. **SLERP's small angle:** for $\cos\Omega = 0.9999$
($\Omega \approx 0.014$ rad), the difference from the linear average is order
$\Omega^2 \approx 2 \times 10^{-4}$.

**The arms.** Task arithmetic at $\lambda \in \\{0.3, 0.5, 0.7, 1.0\\}$;
interpolation at five points; replay at 0, 10, 30 percent of `lm-sft-mix-v0`;
DARE over three mask seeds; the three GSM8K seeds of the cached adapters in
`lm-ch07-merge-adapters`. **The suite:** ARC-Challenge and MMLU-Pro subsets of
500 items with paired intervals; paired interval over 200 items, half-width
printed; a 200-item evaluation resolves only differences of several points, so
the committed T2 evaluation cache is the fallback for finer claims.

### Evaluation Protocol and Statistics for Merging <a id="merge-eval-protocol" name="merge-eval-protocol"></a>

**The adapters**: LoRA rank 16 on all linear layers with $\alpha = 32$ on
Qwen3-0.6B-Base — one trained on GSM8K training problems for two epochs and one
on a text-to-SQL set with schemas for one epoch, cached in
`lm-ch07-merge-adapters` with three GSM8K seeds. **The variants**: the base,
each adapter alone, joint training on both sets, a weight-average soup, task
arithmetic at $\lambda \in \\{0.3, 0.5, 0.7, 1.0\\}$, TIES at density 0.2, DARE
with task arithmetic and with TIES at $p = 0.9$ over three mask seeds, SLERP of
the weights and of the task vectors, concatenated and factor-averaged adapters;
replay arms mix 0, 10, 30 percent of `lm-sft-mix-v0`; interpolation toward the
base at five points.

**Checks** are exact where they can be: a task vector plus task arithmetic at
$\lambda = 1$ recovers the fine-tuned weights exactly; TIES on two hand-built
vectors reproduces the six-entry table; `slerp` is checked at $t \in \\{0, 1\\}$,
antipodal and colinear; concatenation is exact to $10^{-6}$; PEFT's
`add_weighted_adapter` with `cat` and `ties` agrees to $10^{-5}$ in fp32; key
or shape mismatches (the reference model against Qwen3) raise.

**Claims** that survive the noise: task arithmetic with $\lambda$ between 0.5
and 1 keeps most of each gain with less suite loss than either adapter alone;
TIES and DARE with TIES keep both tasks where plain addition loses one, stated
only if the paired interval over 200 items excludes zero and exceeds the seed
spread, with half-width printed; SLERP of the weights equals averaging; replay
at 10 to 30 percent reduces forgetting at a small task cost.

**Resolution**: a 200-item evaluation resolves only differences of several
points; the committed T2 evaluation cache is the fallback, and the half-width is
printed beside the claim. **The SQL caveat**: the SQL split shares schemas
across train and test; the arm's accuracy is a within-schema result. **The
interference caveat**: if the adapters interfere too little for TIES and DARE to
show a gain, the notebook says so and keeps the diagnostics. **Reused pieces**:
`d2l.lora_state_dict`, `d2l.merge_lora`, `d2l.score_choices`, `d2l.EvalSuite`,
`d2l.paired_bootstrap`, `d2l.load_reference_model` for the ancestry demo; the
exercise uses `d2l.book_corpus`, `d2l.book_qa`, `d2l.BookRetriever`,
`d2l.rag_judge`. **Reporting fields**: variant, its $\lambda$ or density or $p$
or mask seed, task-A and task-B accuracies, suite score, paired interval and
half-width.

### Related Methods and Contrasts <a id="merge-relations" name="merge-relations"></a>

**Against LoRA ([Section 24.4](#sec_lm_lora), [Section 24.5](#sec_lm_qlora)).**
`d2l.merge_lora` folds an adapter into dense weights; the section composes
adapters by concatenation or averaging; merging into a quantized base is lossy;
exact concatenation is the algebraic composition rule.

**Against full fine-tuning ([Section 24.1](#sec_lm_full_finetuning)).** The
retention delta is the suite's forgetting metric; interpolation and replay are
retention dials; task arithmetic's $\lambda$ is the same interpolation applied
to the vector; the dense ledger gives the vector's size.

**Against the model-soup literature.** The soup averages checkpoints in one
basin; the premise — linear connectivity — is the ancestry demonstration's
measurement.

**Against task-arithmetic, TIES and DARE literature.** The vector, trims,
election, mask and rescale are the literature's methods restated with checks
and interference diagnostics; oracles are mergekit's YAML and PEFT's
`add_weighted_adapter`.

**Against serving
([Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving)).**
Many adapters on one base can be served unmerged; composing them into one
adapter is the single-model alternative, trading adapter memory for the merge's
approximation.

**Against retrieval.** The closing question — a fact in the weights or a
passage — is the exercise's four conditions judged by `d2l.rag_judge`; the
same trade as fine-tune-or-prompt.

### Limits of the Evidence <a id="merge-limits" name="merge-limits"></a>

The evidence is two adapters, one model and a 200-item evaluation. **The
adapters** are a mathematics and a SQL adapter of Qwen3-0.6B-Base; other tasks'
interference could be larger or smaller, and the notebook says so if
interference is too little for TIES and DARE to show a gain. **The model** is
Qwen3-0.6B-Base; the vectors' geometry is this model's. **The SQL split** shares
schemas across train and test. **The 200-item evaluation** resolves only
differences of several points; half-widths are printed and the committed T2
cache is the fallback. **The suite** is ARC-Challenge and MMLU-Pro subsets of 500
items with paired intervals. **The parameters** are the notebook's: $\lambda \in \\{0.3, 0.5, 0.7, 1.0\\}$, TIES density 0.2, DARE $p = 0.9$ over three mask seeds;
another grid could shift the frontier. **The ancestry demonstration** is on tiny
models, its role the barrier's existence, not 0.6B connectivity. **The merged
and quantized** case is lossy and reported separately. A merge worse than both
singles is reported plainly; the claims are the direction across arms with the
intervals' discipline.

### Open Questions: Merging and Retaining Capabilities <a id="merge-open" name="merge-open"></a>

- **Interference's prediction:** whether a cheap pre-merge diagnostic — the
  cross-curvature estimate, a few evaluation items — can pick the merge method
  per task pair; current practice tries the variants.
- **Scaling the merge:** whether the rules scale to dozens of tasks (vector
  norms grow, trim thresholds move) and whether a many-task merged model beats
  a multi-task fine-tune.
- **The base's role:** whether connectivity holds across model sizes and
  pretraining checkpoints, and whether barrier height predicts merge failure on
  another base.
- **Composition versus routing:** concatenation is exact and rank grows with
  task count; serving adapters unmerged is the routing alternative
  ([Section 30.9](14_serving-03-prefill-and-decode-disaggregation.md#sec_lm_multi_model_serving));
  which wins at equal compute is open.
- **The retention dial's optimum:** the joint schedule of interpolation and
  replay (how much replay for which $\lambda$, whether a curriculum beats a
  fixed fraction) is sketched only by the 0, 10, 30 percent arms.
- **Weights or passages:** whether a new fact belongs in the weights or a
  retrieved passage depends on stability, query distribution and retrieval
  quality — the bridge to retrieval-augmented systems.

### A Checklist for a Merge Experiment <a id="merge-checklist" name="merge-checklist"></a>

1. **Check ancestry and tokenizer.** Vectors share one base and tokenizer;
   `d2l.task_vector` refuses mismatches and names them; merge in fp32 and cast
   once; the vector at $\lambda = 1$ recovers the fine-tuned weights exactly.
2. **Diagnose interference first.** Sign-disagreement rate, cosine similarity,
   elementwise products, linearization residual.
3. **Name the arms.** Task arithmetic at the $\lambda$ grid; TIES at the
   density; DARE with task arithmetic and TIES at $p$ over mask seeds; SLERP of
   weights and task vectors; soup; joint training; replay; interpolation.
4. **Use exact composition for LoRA.** Concatenate factors (rank $\sum r\_i$),
   exact to $10^{-6}$; compare with PEFT `cat` to $10^{-5}$; never average A and
   B separately as "the sum".
5. **Merge into quantized bases only after bf16.** The quantized merge is lossy.
6. **Check the combination functions.** TIES on the six-entry hand table;
   `slerp` at $t \in \\{0, 1\\}$, antipodal and colinear; DARE's mean and variance
   within 2 percent over $10^4$ masks.
7. **Measure on both tasks and the suite.** Two-task matrix and 500-item
   subsets with paired intervals; half-width printed; 200-item resolution
   caveat; T2 cache fallback.
8. **Report the misses.** A merge worse than both singles is reported plainly;
   print the interference caveat and the SQL shared-schema caveat.
9. **State seed and mask rules.** Three GSM8K seeds; three DARE mask seeds; seed
   spread against the claimed difference.
10. **Close with the retention question.** Interpolation's five points, replay
    fractions, suite; and the weights-or-passages comparison when the goal is a
    new fact.

### What the Section Establishes <a id="merge-closing" name="merge-closing"></a>

The section's exact content is a vector and three combination rules. A task
vector is $\tau=\theta\_{\text{ft}}-\theta\_0$; task arithmetic is
$\theta\_0+\sum\_t\lambda\_t\tau\_t$, exact for one task at $\lambda=1$ and
approximate for several, with deviation measured as a linearization residual.
Different ancestry or tokenizer cannot be merged, and a loss barrier appears
along the interpolation between unrelated models; merging is in fp32 and the
factors of two LoRA adapters are never averaged separately. TIES trims to a
density, elects a sign by magnitude mass and averages agreeing entries; DARE
drops entries with probability $p$ and rescales by $1/(1-p)$, unbiased with
variance $\tau^2 p/(1-p)$ and layer-output variance $(p/(1-p))\sum x\_i^2\tau\_i^2$:
at $p=0.9$ entries scale by 10 and variance by 9. SLERP interpolates on the
sphere but reduces to averaging for fine-tunes of one base, where the angle is
tiny. Soups average checkpoints of one basin; interpolation toward the base is a
retention dial; replay mixes 10 to 30 percent general data and reduces forgetting
on the suite at a small task cost. Concatenating LoRA factors is the exact
composition (rank $\sum r\_i$); averaging A and B separately is not; merging into
a quantized base is lossy. The notebook compares task arithmetic, TIES, DARE,
SLERP, soups, joint training and replay on two cached adapters, with suite
scores and paired intervals, and reports a merge worse than both singles plainly.

Read the interference diagnostics as the condition: where task vectors disagree
little the additions keep both tasks; where they conflict the trim-and-elect and
drop-and-rescale rules help; where ancestry differs nothing helps. The
one-sentence rule: know the base, take the delta, combine the deltas by the rule
the interference allows, measure on both tasks and the suite, and report what
the merge lost.

### An Annotated Example: Two Task Vectors by Numbers <a id="merge-example" name="merge-example"></a>

A five-coordinate toy: base $\theta\_0 = [1.0, 1.0, 1.0, 1.0, 1.0]$; task A's
fine-tune $\theta\_A = [1.2, 0.9, 1.1, 1.0, 0.8]$; task B's
$\theta\_B = [0.8, 0.9, 1.0, 1.3, 1.2]$. Task vectors:
$\tau\_A = [0.2, -0.1, 0.1, 0.0, -0.2]$ and
$\tau\_B = [-0.2, -0.1, 0.0, 0.3, 0.2]$. Sign disagreement at coordinate 1
(+0.2 against −0.2) and coordinate 5 (−0.2 against +0.2); coordinate 2 agrees;
coordinate 4 is A's zero against B's 0.3 — the disagreement rate over non-zero
coordinates is $2/4 = 0.5$.

**Task arithmetic at $\lambda = 1$**:
$\theta\_0 + \tau\_A + \tau\_B = [1.0, 0.8, 1.1, 1.3, 1.0]$ — first and fifth
coordinates cancel (1.2 − 0.2 = 1.0; 0.8 + 0.2 = 1.0), where a task could be
lost. **At $\lambda = 0.5$**: $[1.0, 0.9, 1.05, 1.15, 1.0]$ — a smaller
displacement, the retention dial. **TIES at density 0.6** (top 3 of 5 per
vector): τ_A's magnitudes 0.2, 0.2, 0.1 (coords 1, 5, 2); τ_B's 0.3, 0.2, 0.2
(coords 4, 1, 5). Trims: A = [0.2, −0.1, 0, 0, −0.2], B = [−0.2, 0, 0, 0.3,
0.2]. Election: coordinate 1 has +0.2 against −0.2 — equal mass, a tie (the
notebook's tie rule is a stated convention); coordinate 5 is also a tie. With
ties broken toward the positive side, the merged vector keeps +0.2 and +0.2
where the plain sum canceled; trimmed entries that did not survive are zero.
**DARE at $p = 0.5$**: each entry survives with probability 0.5 and is scaled
by 2; the expected vector is the original, variance factor $p/(1 - p) = 1$.

**The reading**: plain addition cancels conflicting coordinates; trim and
election keep one side's entries; $\lambda = 0.5$ shrinks the displacement; the
mask's expectation keeps the vector. The notebook's six-entry TIES table is the
larger instance.

### Notation for This Section <a id="merge-notation" name="merge-notation"></a>

$\theta\_0$ base weights, $\theta\_{\text{ft}}$ fine-tuned,
$\tau = \theta\_{\text{ft}} - \theta\_0$ the task vector; $\lambda\_t$ task
arithmetic's weight; a, b the two vectors in the cross-curvature term
$a^{\top} H b$; H the loss's Hessian, g its gradient. TIES's density is the kept
fraction; DARE's $p$ is the drop probability, m the Bernoulli mask with keep
probability $1 - p$, $\tilde{\tau}$ the rescaled vector; variance $\tau^2 p/(1 - p)$, layer-output variance $(p/(1 - p)) \sum x\_i^2 \tau\_i^2$.
SLERP's $\Omega$ is the angle, $t$ the interpolation parameter; A, B the LoRA
factors and r the rank ($\sum r\_i$ for concatenation). The suite is
ARC-Challenge and MMLU-Pro subsets of 500 items, paired interval over 200 items;
adapters are rank 16 all-linear with $\alpha = 32$ on Qwen3-0.6B-Base; cache
`lm-ch07-merge-adapters`; branch checkpoints `lm-r2-s{4500,4800,5100}`; replay
fraction 0, 10 or 30 percent of `lm-sft-mix-v0`.

### Reading the Section's Claims <a id="merge-reading" name="merge-reading"></a>

**Task-arithmetic claim:** with $\lambda$ between 0.5 and 1, task arithmetic
keeps most of each gain with less suite loss than either adapter alone —
merged arm against the two singles, two-task accuracies and suite score, paired
interval over evaluation items, $\lambda \in \\{0.3, 0.5, 0.7, 1.0\\}$.

**TIES and DARE claim:** TIES and DARE with TIES keep both tasks where plain
addition loses one, stated only if the paired interval over 200 items excludes
zero and exceeds the seed spread, with half-width printed — trimmed/elected or
masked/rescaled arm against plain addition; density 0.2, $p = 0.9$, three mask
seeds.

**SLERP claim:** SLERP of the weights equals averaging — direction and the
small norm difference, confirmed by the notebook.

**Replay claim:** replay at 10 to 30 percent reduces forgetting at a small task
cost — replay arms against no-replay, suite score and task accuracy, paired
interval.

**Negative claims:** different ancestry or tokenizer cannot be merged;
$\lambda = 1/k$ is wrong for task arithmetic; averaging A and B separately is
not the sum of products; merging into a quantized base is lossy; a 200-item
evaluation resolves only several points; the SQL split shares schemas across
train and test; a merge worse than both single adapters is reported plainly.

### Weights or Passages: Retrieval against Fine-Tuning in Detail <a id="merge-rag" name="merge-rag"></a>

The closing question is weights vs retrieved passages; the exercise compares
base, retrieval, a LoRA trained on the book's chunks, and both, judged by
`d2l.rag_judge` with Qwen3.8-27B and a 20-item manual rubric. **Weights**: facts
in parameters, available without retrieval, but stale when facts change, limited
capacity and no citation, plus training cost and interference. **Retrieval**:
passage in an index read in the prompt, updatable and citable, but depends on
retrieval quality, context length and prompt cost. **Decision factors**: fact
stability (weekly → retrieval; fixed for a release → either), query
distribution, attribution need (cite → retrieval), training cost. The weights
route is a task vector with the same interference question; the section does not
claim either route universally.

### Additivity, Sparsity and the Energy Observation <a id="merge-additivity" name="merge-additivity"></a>

**The energy observation**: the top 20 percent of Gaussian entries carry about
65 percent of the energy — the trim's premise; a heavier-tailed vector carries
more in its top fraction, a uniform vector less. **The sign-conflict
observation**: opposite-sign entries between two task vectors are where
interference lives — the election's premise; the disagreement rate is the
diagnostic: high means TIES/DARE have much to do, low means plain addition is
close. **The residual observation**: the cross-curvature term $a^{\top} H b$ is
the deviation's source; additivity is the degree to which the sum's loss equals
the linear prediction, and where the vectors are nearly orthogonal in the
Hessian's metric the merge behaves additively. Compute the three diagnostics —
energy concentration, disagreement rate, residual — before choosing a rule.

### What the Section Establishes, Continued <a id="merge-closing2" name="merge-closing2"></a>

The task vector, trim-and-elect and drop-and-rescale are rules on vectors; their
geometry is the model's, but the diagnostics — energy concentration,
disagreement rate, residual — travel. A reader on another model computes the
diagnostics first and then chooses the rule; the claims are at Qwen3-0.6B's two
adapters and the 200-item evaluation. The report's honesty: caveats that a merge
lost tasks, the SQL split shares schemas, 200 items resolve only several points,
and a merge worse than both singles is reported plainly. The next chapter,
preference-based training ([Chapter 25](09_rl.md#chap_lm_rl)), takes the
fine-tuned model as starting policy and reference; the retention dials — replay,
interpolation, the KL to the base — are the bridge.

### Notation for This Section, Continued <a id="merge-notation2" name="merge-notation2"></a>

The committed tables' headers carry the variant's parameter ($\lambda$, density,
$p$, mask seed), the two task accuracies, the suite score, the paired interval's
half-width, and the diagnostics (sign disagreement, energy concentration,
residual). Copy the header with the number: the same accuracy at a different
$\lambda$ is a different arm, and the same suite score on a different subset is
a different measurement. The diagnostics say which row is worth trying; the
interval says whether the try is a claim.

### The Merge Arms Read Across One Table <a id="merge-arms-demo" name="merge-arms-demo"></a>

Each row is one variant: name, defining parameter ($\lambda$, density, $p$, mask
seed), two task accuracies, suite score, paired interval half-width. **Singles**
(base, maths adapter, SQL adapter) set the scale — each adapter's task accuracy
is the single-task ceiling, the other task's accuracy the interference-free
floor. **Joint training** is the multi-task reference. **Task-arithmetic rows**
at $\lambda\in\\{0.3,0.5,0.7,1.0\\}$ trace the interpolation; **TIES** and
**DARE-with-TIES** claim to keep both tasks only if the paired interval excludes
zero and exceeds the seed spread; **soup** is the checkpoints' average;
**SLERP** the equality check; **concatenated adapter** exact composition;
**factor-averaged adapter** the lossy comparison. Read singles, joint training,
$\lambda$'s, refinements, composition, checks. Illustrative (not committed): if
singles were A = 0.50 and B = 0.60, plain addition might give A = 0.48, B = 0.31
(one task lost) while TIES gives A = 0.45, B = 0.55 (both kept), with the suite
score deciding.

### What the Section Establishes, Continued (II) <a id="merge-closing3" name="merge-closing3"></a>

Numbers: $\tau=\theta\_{\text{ft}}-\theta\_0$; $\lambda$ grid $\\{0.3,0.5,0.7,1.0\\}$;
TIES density 0.2; DARE $p=0.9$ (entries ×10, variance ×9); SLERP equals averaging
at small angle; replay 0, 10, 30%; suite ARC-Challenge/MMLU-Pro subsets of 500
items; paired interval over 200 items with half-width printed; rank-16 adapters,
$\alpha=32$, Qwen3-0.6B-Base; cache `lm-ch07-merge-adapters`. Practical rule:
know the base, take the delta, compute the diagnostics, choose the rule the
interference allows, concatenate for exact LoRA composition, merge in fp32,
measure on both tasks and the suite, print intervals and caveats, report what was
lost. "Keeps both tasks" is an interval's statement; interference is a diagnostic,
not a guarantee. The chapter's three combination rules — soup's average, task
arithmetic's sum, adapter concatenation — are the same operation at checkpoints,
task vectors and factors; retention dials constrain the vector's length and
direction.

### The Chapter in One Page <a id="merge-chapter-summary" name="merge-chapter-summary"></a>

The chapter's seven sections are one argument and six tools. A pretrained model
can be turned to a task by changing some weights on some examples; which
weights, in what precision, on which examples and at what forgetting are the
questions.

- **24.1 Full fine-tuning**: ledger $M=P(b\_w+b\_g+b\_m+s b\_s)$ plus activations
  and logits; bf16 absorption and master copy; depth vs retention.
- **24.2 Supervised instruction tuning**: template, prefix invariant,
  completion-only mask, loss normalization by supervised-token count.
- **24.3 Instruction data**: expected ratings, top-30% tier, farthest-first with
  length-matched control, n-gram decontamination detection curve.
- **24.4 Low-rank adaptation**: A, B, $\gamma=\alpha/r$, scaling rules for SGD
  and Adam, merge and LoRA+ ratio.
- **24.5 Quantized fine-tuning**: `QTensor` layout, NF4 and double quantization,
  fused dequantize-in-matmul kernel, three deployments.
- **24.6 Fine-tuning at scale**: distributed ledger
  $(b\_w P\_{\text{lin}}+2P\_{\text{rest}})/N+16P\_a/N\_a+k\_g W\_{\max}+W\_{\text{emb}}+A+\Lambda$,
  shard-safe view, 4:6:6:8 FLOP pattern.
- **24.7 Merging and retaining**: task vector, TIES, DARE, SLERP, soup, replay,
  exact LoRA concatenation.

**Constants**: 16 bytes per parameter (10 with 8-bit optimizer); absorption
thresholds $256\eta$ and $512\eta$; 1.7% of parameters at rank 16 on
Qwen3-0.6B; 4.127 bits for NF4 with double quantization; 13.1 and 7.1 GB per GPU
for 27B's adapter arms vs 60.7 GB full fine-tuning; DARE variance factor
$p/(1-p)$. **Tolerances**: ledger 15% (3% single device), loss $10^{-6}$
relative, mask counts exact, merged vs unmerged $10^{-5}$ of output norm,
aligned trace `rtol=1e-2`. **Method**: comparison, metric, interval, seed or
measurement rule; checks before claims; caveats beside numbers; instance numbers
separated from portable method. **Next**: preference-based training
([Chapter 25](09_rl.md#chap_lm_rl)) starts from the fine-tuned model and
reference; retention dials are the constraint the reward regularizes. **Data
ladder**: Qwen3-0.6B-Base (T1), Qwen3-1.7B-Base (T2), Qwen3-8B-Base (QLoRA
within 15 GiB), Qwen3.8-27B (8×40 GB node); mixtures `lm-sft-mix-v0` and
`lm-sft-mix-v1`. **Place in the book**: between pretraining and preference
optimization; ledger from pretraining memory arithmetic, mask/packing from the
data path, suite from evaluation, embeddings from encoders, low-rank truncation
from linear algebra, quantization formats from inference, sharding from
parallelism.

### What the Notebook Measures <a id="merge-notebook" name="merge-notebook"></a>

Notebook: two LoRA rank-16 all-linear adapters ($\alpha=32$) on Qwen3-0.6B-Base
— one on GSM8K training problems for two epochs, one on text-to-SQL with schemas
for one epoch — cached in `lm-ch07-merge-adapters` with three GSM8K seeds.
Variants: base, each adapter alone, joint training, weight-average soup, task
arithmetic at $\lambda\in\\{0.3,0.5,0.7,1.0\\}$, TIES density 0.2, DARE with task
arithmetic and with TIES at $p=0.9$ over three mask seeds, SLERP of weights and
task vectors, concatenated and factor-averaged adapters; replay arms 0, 10, 30%
of `lm-sft-mix-v0`; interpolation at five points. Checks: vector + task
arithmetic at $\lambda=1$ recovers fine-tuned weights; six-entry TIES table;
`slerp` endpoints, antipodal, colinear; concatenation exact to $10^{-6}$; PEFT
`cat`/`ties` to $10^{-5}$ in fp32; key/shape mismatches raise. Claims: task
arithmetic $\lambda$ in 0.5–1 keeps most of each gain with less suite loss than
either adapter alone; TIES and DARE with TIES keep both tasks where plain
addition loses one (paired interval over 200 items excludes zero, exceeds seed
spread, half-width printed); SLERP of weights equals averaging; replay 10–30%
reduces forgetting at small task cost. Caveats: 200 items resolve only several
points (T2 cache fallback); SQL split shares schemas; low interference reported.

### Summary <a id="summary-7" name="summary-7"></a>

- A task vector is $\tau=\theta\_{\text{ft}}-\theta\_0$; task arithmetic is
  $\theta\_0+\sum\_t\lambda\_t\tau\_t$, exact for one task at $\lambda=1$ and
  approximate for several, with deviation measured as a linearization residual
  whose second-order source is the cross-curvature term $a^{\top}H b$.
- Different ancestry or tokenizer cannot be merged (a loss barrier appears along
  the interpolation between unrelated models); merging is in fp32 and the
  factors of two LoRA adapters are never averaged separately; $\lambda=1/k$ is
  wrong for task arithmetic because the vectors add.
- TIES trims to a density (0.2), elects a sign per coordinate by magnitude mass
  and averages agreeing entries; the top 20 percent of Gaussian entries carry
  about 65 percent of the energy, and sign conflicts are where interference
  lives.
- DARE drops entries with probability $p$ and rescales by $1/(1-p)$: unbiased,
  with variance $\tau^2 p/(1-p)$ and layer-output variance
  $(p/(1-p))\sum x\_i^2\tau\_i^2$; at $p=0.9$ entries scale by 10 and variance by
  9; mean and variance checked within 2 percent over $10^4$ masks.
- SLERP interpolates on the sphere but reduces to averaging for fine-tunes of
  one base, where the angle is tiny; checks at $t\in\\{0,1\\}$, antipodal and
  colinear vectors.
- Soups average checkpoints of one basin; interpolation toward the base is a
  retention dial (five points); replay mixes 0, 10 or 30 percent of
  `lm-sft-mix-v0` and reduces forgetting on ARC-Challenge and MMLU-Pro subsets of
  500 items at a small task cost; a merge worse than both singles is reported
  plainly.
- Concatenating LoRA factors is the exact composition (rank $\sum r\_i$, exact
  to $10^{-6}$); averaging A and B separately is not; PEFT's
  `add_weighted_adapter` with `cat` agrees to $10^{-5}$ in fp32; merging into a
  quantized base is lossy.
- The notebook compares base, single adapters, joint training, soup, task
  arithmetic at $\lambda\in\\{0.3,0.5,0.7,1.0\\}$, TIES, DARE with task arithmetic
  and with TIES ($p=0.9$, three mask seeds), SLERP, and concatenated and
  factor-averaged adapters on two cached rank-16 adapters of Qwen3-0.6B-Base,
  with paired intervals over 200 items, half-width printed, the SQL
  shared-schema caveat, and the committed T2 evaluation cache as fallback.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **(derive) Task arithmetic's exactness and $\lambda$.** Show a task vector
   plus task arithmetic at $\lambda=1$ recovers the fine-tuned weights exactly,
   and that $\lambda=1/k$ scales each task's displacement by $1/k$ rather than
   averaging; state the reading for two tasks at $\lambda=0.5$ and 1.0.
1. **(derive) The cross-curvature term and DARE's variance.** Expand
   $L(\theta\_0+a+b)$ to second order, identify $a^{\top}H b$ and why a large
   sign-disagreement rate makes it large; derive
   $\mathrm{Var}(\tilde{\tau})=\tau^2p/(1-p)$ and the layer-output variance
   $(p/(1-p))\sum x\_i^2\tau\_i^2$, evaluating factors at $p=0.9,0.5,0.1$ (10
   and 9; 2 and 1; 1.11 and 0.11) and the mean 100 / sd 30 example.
1. **(derive) TIES on six entries.** On $v\_1=[0.5,-0.3,0.2,0.8,-0.4,0.4]$ and
   $v\_2=[-0.6,0.2,-0.7,-0.5,0.3,0.6]$ at density 0.5 reproduce the trims,
   election and merged vector $[-0.6,0,-0.7,0.8,-0.4,0.5]$.
1. **(derive) SLERP near averaging.** Expand SLERP for a small angle $\Omega$
   between equal-norm vectors and show the difference from linear averaging is
   second order; evaluate at $\cos\Omega=0.9999$.
1. **(measure) Concatenation, conflicts and soups.** Compare `d2l.compose_lora`
   concatenation with averaging A and B separately at the same rank and check
   PEFT `cat` to $10^{-5}$ in fp32; measure the sign-conflict rate against TIES
   trim density and check the top-20%-carries-65% energy fact; evaluate a soup
   of `lm-r2-s{4500,4800,5100}` against its members on the suite.
1. **(open) Weights vs passages and the retention dials.** On 100 development
   questions of the book QA set compare base, retrieval, a LoRA on the book's
   chunks, and both, judged by `d2l.rag_judge` with Qwen3.8-27B and a 20-item
   rubric; sweep interpolation toward the base against replay fraction (0, 10,
   30 percent) and report their frontier.

