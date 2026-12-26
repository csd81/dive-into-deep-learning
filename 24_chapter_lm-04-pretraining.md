# Pretraining <a id="chap_lm_pretraining" name="chap_lm_pretraining"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [The Pretraining Data Path](#sec_lm_data_path)
  - [Two Silent Failures](#two-silent-failures)
  - [Packing with Document Masks](#packing-with-document-masks)
    - [The Corpus as Shards](#the-corpus-as-shards)
    - [Document Ids and Positions](#document-ids-and-positions)
    - [Packed Attention](#packed-attention)
    - [Documents Cut by a Window Boundary](#documents-cut-by-a-window-boundary)
  - [The Token-Weighted Loss](#the-token-weighted-loss)
  - [A Resumable Stream](#a-resumable-stream)
    - [Data Parallelism](#data-parallelism)
  - [Measurements](#measurements)
    - [Throughput of Four Pipelines](#throughput-of-four-pipelines)
    - [Data Wait](#data-wait)
    - [Training with and without the Mask](#training-with-and-without-the-mask)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [The Reference Pretraining Run](#sec_lm_reference_model)
  - [The Reference Model and Its Cost](#the-reference-model-and-its-cost)
    - [The Configuration](#the-configuration)
    - [Parameters](#parameters)
    - [FLOPs per Token and MFU](#flops-per-token-and-mfu)
    - [The Loss at Initialization](#the-loss-at-initialization)
  - [The Training Loop and Its Log](#the-training-loop-and-its-log)
    - [The Schedule and the Parameter Groups](#the-schedule-and-the-parameter-groups)
    - [One Step](#one-step)
    - [The Loop](#the-loop)
    - [Three Seeds of the Small Preset](#subsec_lm_ref_noise)
    - [The Reference Run's Log](#the-reference-run-s-log)
    - [Update Size by Module](#update-size-by-module)
    - [Epsilon Headroom](#epsilon-headroom)
    - [Alarms on a Quiet Run](#alarms-on-a-quiet-run)
  - [Checkpoints and the Ladder](#checkpoints-and-the-ladder)
    - [Checkpoint Scores](#checkpoint-scores)
    - [Adjacent Checkpoints](#adjacent-checkpoints)
    - [Per-Domain Bits per Byte](#per-domain-bits-per-byte)
    - [The Branch Point, Averaging and Selection Bias](#the-branch-point-averaging-and-selection-bias)
    - [The Ladder](#subsec_lm_ref_ladder)
  - [Instabilities](#subsec_lm_ref_instabilities)
    - [The Logit Bound and the Conservation Law](#the-logit-bound-and-the-conservation-law)
    - [Monitors and Remedies](#monitors-and-remedies)
    - [The Stable Learning-Rate Range](#the-stable-learning-rate-range)
    - [Monitors at the Onset of Collapse](#monitors-at-the-onset-of-collapse)
    - [The Largest Logit and Model Size](#the-largest-logit-and-model-size)
    - [Ten Times the Learning Rate](#ten-times-the-learning-rate)
    - [One Bad Batch under Adam](#one-bad-batch-under-adam)
    - [The Repeated N-gram Filter](#the-repeated-n-gram-filter)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Low-Precision Training](#sec_lm_low_precision)
  - [Operands and Formats](#operands-and-formats)
    - [Three GEMMs per Linear Layer](#three-gemms-per-linear-layer)
    - [Casting to fp8](#casting-to-fp8)
  - [Scaling Granularity and the Block-Scaling Error](#scaling-granularity-and-the-block-scaling-error)
    - [Error against Block Size](#error-against-block-size)
    - [A Single Outlier](#a-single-outlier)
  - [Four-Bit Formats](#four-bit-formats)
    - [A Simulator for MXFP4 and NVFP4](#a-simulator-for-mxfp4-and-nvfp4)
    - [Hadamard Rotation](#hadamard-rotation)
    - [Stochastic Rounding for Gradients](#stochastic-rounding-for-gradients)
  - [Low-Precision Linear Layers](#low-precision-linear-layers)
    - [The fp8 Layer](#the-fp8-layer)
    - [The Four-Bit Layer](#the-four-bit-layer)
  - [The Cost Model and the Training Runs](#the-cost-model-and-the-training-runs)
    - [The GEMM Crossover and Amdahl's Bound](#the-gemm-crossover-and-amdahl-s-bound)
    - [Five Arms on One Model](#five-arms-on-one-model)
    - [Loss and Operand Statistics](#loss-and-operand-statistics)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Continued Pretraining and Mid-Training](#sec_lm_continued_pretraining)
  - [Re-Warming a Finished Model](#re-warming-a-finished-model)
  - [Replay and the Forgetting Frontier](#replay-and-the-forgetting-frontier)
    - [A Quadratic Model](#a-quadratic-model)
    - [Replay as a Seeded Mixture](#replay-as-a-seeded-mixture)
    - [Estimates of Gain and Forgetting](#estimates-of-gain-and-forgetting)
  - [Continued Runs of Two Models](#continued-runs-of-two-models)
    - [Base Model and Data](#base-model-and-data)
    - [The Arms](#the-arms)
    - [GSM8K in Two Formats](#gsm8k-in-two-formats)
    - [The Re-Warm Bump](#the-re-warm-bump)
    - [Replay on the Frontier](#replay-on-the-frontier)
    - [Equal-Token Accounting](#equal-token-accounting)
    - [The Cloze Suite](#the-cloze-suite)
    - [Cold Restarts and the Branch Point](#cold-restarts-and-the-branch-point)
  - [Mid-Training Stages](#mid-training-stages)
    - [The SmolLM3 Trajectory](#the-smollm3-trajectory)
    - [Calibration](#calibration)
    - [Stored Results and a Live Check](#stored-results-and-a-live-check)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Long-Context Training](#sec_lm_long_context)
  - [Extension without Training](#extension-without-training)
  - [Schedule and Data](#schedule-and-data)
    - [The Cost of Length](#the-cost-of-length)
    - [Data with Long-Range Dependencies](#data-with-long-range-dependencies)
  - [Three Measurements of Context](#three-measurements-of-context)
    - [Needle Recall by Gap](#needle-recall-by-gap)
    - [Loss by Position and the Long-Context Gain](#loss-by-position-and-the-long-context-gain)
    - [The Baseline without Training](#the-baseline-without-training)
  - [The Trained Arms](#the-trained-arms)
    - [The Length Schedule](#the-length-schedule)
    - [Three Arms at 16K](#three-arms-at-16k)
    - [Retrieval before and after Training](#retrieval-before-and-after-training)
    - [The Gain on Repeated Words](#the-gain-on-repeated-words)
    - [Order of Recovery](#order-of-recovery)
    - [The Cost at Short Context](#the-cost-at-short-context)
    - [Seeds at Small Scale](#seeds-at-small-scale)
  - [Toward a Million Tokens](#toward-a-million-tokens)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Training Budgets beyond the Compute Optimum](#sec_lm_budgets)
  - [The Compute-Optimal Rule and Released Models](#the-compute-optimal-rule-and-released-models)
  - [The Lifetime Objective and Its Optimum](#the-lifetime-objective-and-its-optimum)
    - [The First-Order Condition](#the-first-order-condition)
    - [Cost against Model Size](#cost-against-model-size)
    - [Disagreement between the Two Fits](#disagreement-between-the-two-fits)
  - [Measured Inference Cost](#measured-inference-cost)
    - [A Decode Roofline](#a-decode-roofline)
    - [Measured Decode Rates](#measured-decode-rates)
    - [Anatomy of a Batch-1 Step](#anatomy-of-a-batch-1-step)
    - [The Optimum in GPU-Seconds](#the-optimum-in-gpu-seconds)
  - [Repeated Data](#repeated-data)
  - [Fitting the Law on the Ladder](#fitting-the-law-on-the-ladder)
    - [The Ladder's Points](#the-ladder-s-points)
    - [Fitting the Chinchilla Form](#fitting-the-chinchilla-form)
    - [Recovery of Known Exponents](#recovery-of-known-exponents)
    - [Intervals for the Exponents](#intervals-for-the-exponents)
    - [A Withheld Point](#a-withheld-point)
    - [Plateau Points](#plateau-points)
    - [The Lifetime Optimum under the Ladder's Fit](#the-lifetime-optimum-under-the-ladder-s-fit)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)

The last language model that we trained from nothing was the small GPT of
[Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt). It read a single text file on one GPU, and its training
was over before anything had the time to go wrong. Since then we have
measured models that others trained ([Chapter 18](24_chapter_lm-01-pretrained.md#chap_lm_pretrained)) and
prepared the text that such models learn from, down to the token files on
disk ([Chapter 20](24_chapter_lm-03-data.md#chap_lm_data)). The step from those files to a checkpoint we
have not yet taken. What is there in a pretraining run that so short a run
never shows, and how would we know that each part of it works?

The architecture will not tell us, for it is the transformer that we know.
What is new is the run. It lasts hours or days, so it is interrupted and
must go on with the batch at which it stopped. Nobody watches it, and
whether it went well is decided afterwards, from a log. It may compute in
eight bits where we used sixteen, and long after it has ended it may be
continued on new text or on longer inputs. For years this craft stayed
inside the few laboratories that could afford such runs. Several have since
published theirs whole, with configurations, logs and intermediate
checkpoints, so that it can now be taught from evidence.

We teach it on one run that a single machine can hold. The *reference
model* of this chapter is a decoder with 138 million parameters that reads
three billion tokens of the corpus of [Chapter 20](24_chapter_lm-03-data.md#chap_lm_data). We build this
run and then change one thing at a time. Every section meets the same
difficulty: almost nothing that goes wrong in such a run raises an error. A
faulty run still trains, and it still reports a loss. So we work out what a
quantity should read before we measure it, and we set every difference
between two runs against the difference between two runs that share
everything but their random seed. More than once an expected effect turns
out smaller than this yardstick, and then we say so.

The chapter has three movements. The first is the run itself.
[Section 21.1](#sec_lm_data_path) makes its input exact, so that the batch of any
step can be produced again after a restart.
[Section 21.2](#sec_lm_reference_model) then trains the reference model, reads its
log column by column, and raises the learning rate until training fails,
since a well-tuned run offers no failure to study. The second movement
changes the run. Can its arithmetic drop to eight or four bits
([Section 21.3](#sec_lm_low_precision))? What does a finished model lose of what
it knew when it is continued on a new kind of text, and what can be done
about it ([Section 21.4](#sec_lm_continued_pretraining))? Does a model that was
made to accept a window four times as long also use it
([Section 21.5](#sec_lm_long_context))? The third steps back to the two numbers
that all of this took for granted, the size of the model and the number of
its training tokens. How should they be chosen once the tokens that the
model will generate are counted as well ([Section 21.6](#sec_lm_budgets))?

The ingredients of the recipe are not taught again. We assume AdamW and the
schedule of its learning rate ([Decoupled Weight Decay (AdamW)](15_chapter_optimization-02-adam-and-adamw.md#sec_adamw),
[Section 9.7](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler)), mixed precision
([Section 13.4](19_chapter_computational-performance.md#sec_memory_precision)) and rotary positions
([Rotary Position Embeddings](16_chapter_attention-02-positional-information.md#subsec_pos-rope)). We also assume the rule for dividing a
training budget between parameters and tokens ([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws))
and paired error bars ([Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites)). Each is restated in a
clause where it is used. Everything here happens on one machine:
[Chapter 22](24_chapter_lm-05-hardware.md#chap_lm_hardware) looks at what the machine contributes to the
cost of a token, and [Parallelism Beyond One Node](24_chapter_lm-06-parallelism.md#chap_lm_parallelism) at runs that span many.
Fine-tuning waits for [Fine-Tuning](24_chapter_lm-07-finetuning.md#chap_lm_finetuning), and rounding a finished
model for inference for [Model Compression](24_chapter_lm-11-compression.md#chap_lm_compression).

The machine has four GPUs of 24 GB. The longest job, the reference run,
held all four for an evening, and most of the others took minutes to hours
on one. Each was run once, and its logs, checkpoints and evaluations are
published with the book: nobody should need four GPUs to read a chapter,
timings must come from a GPU that does nothing else, and later sections
must start from the same weights. A notebook downloads the results,
refuses them if their configuration differs from the call on its page, and
repeats what is cheap.
Many of its checks are equalities that run on a CPU in seconds, and the
rest fits on one GPU with 24 GB.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, take build-nanogpt for a run that grows from an empty file, the Smol
Training Playbook for a run of real size as its authors ran it, and How
to Scale Your Model for the arithmetic. The chapter has no notebook of
further reading.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) builds a language model piece by piece and tests every piece. Its [first assignment](https://github.com/stanford-cs336/assignment1-basics) ends in a training loop with checkpoints, the ground that [Section 21.1](#sec_lm_data_path) and [Section 21.2](#sec_lm_reference_model) cover, and its [assignment on scaling](https://github.com/stanford-cs336/assignment3-scaling) has students request small runs from a training service and fit a scaling law to them, the exercise that [Section 21.6](#sec_lm_budgets) carries out on twelve runs of our own.
- [CMU 11-711: Advanced Natural Language Processing](https://cmu-l3.github.io/anlp-spring2026) gives a lecture to pretraining and one to scaling laws, a shorter route through the questions of [Section 21.2](#sec_lm_reference_model) and [Section 21.6](#sec_lm_budgets).

**Training runs in the open**

- Andrej Karpathy's [build-nanogpt](https://github.com/karpathy/build-nanogpt) starts from an empty file and arrives, one commit and one stretch of video at a time, at a reproduction of the 124M-parameter GPT-2, with gradient accumulation, several GPUs and evaluation during training. Watch it beside [Section 21.2](#sec_lm_reference_model). His [nanochat](https://github.com/karpathy/nanochat) carries the same style through a whole small pipeline, from the tokenizer to a model that one can talk to.
- [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) keeps the record of a public contest: who trains a small language model to a fixed validation loss in the shortest time. Its history shows which changes to a recipe shorten a run, the Muon optimizer of [Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon) among them, and it is the place to look before the last exercise of [Section 21.2](#sec_lm_reference_model).
- The [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) tells how the 3B-parameter SmolLM3 was trained, by the people who trained it, including the checks that they made before and during the run. It is a longer companion to [Section 21.2](#sec_lm_reference_model).
- The [SmolLM3 blog post](https://huggingface.co/blog/smollm3) gives the same recipe in short: three stages of pretraining, then two stages that lengthen the window and a stage of training on reasoning traces. The [intermediate checkpoints](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-checkpoints) of these stages are public. [Section 21.4](#sec_lm_continued_pretraining) reads six of them, one per stage, for what each stage gained and what it cost on general text. The two long-context stages are the full-scale counterpart of [Section 21.5](#sec_lm_long_context).
- [OLMo-core](https://github.com/allenai/OLMo-core) is the training code behind the OLMo models, whose reports are the source of the setting of Adam's epsilon and of the repeated n-gram filter in [Section 21.2](#sec_lm_reference_model). Read its data loading and its checkpointing next to the stream of [Section 21.1](#sec_lm_data_path).

**Systems and arithmetic**

- [TorchTitan](https://github.com/pytorch/torchtitan) is PyTorch's platform for pretraining at scale. Its data pipeline, with packing and a state that can be checkpointed, and its training loop are the production counterparts of [Section 21.1](#sec_lm_data_path) and [Section 21.2](#sec_lm_reference_model).
- The [FlexAttention post](https://pytorch.org/blog/flexattention/) introduces the interface through which [Section 21.1](#sec_lm_data_path) hands its document mask to the attention kernel. Document masks are among its examples, and so is the soft cap on attention scores that [Section 21.2](#sec_lm_reference_model) tries as a remedy.
- [Supercharging Training using float8 and FSDP2](https://pytorch.org/blog/training-using-float8-fsdp2/) measures fp8 training with [`torchao`](https://github.com/pytorch/ao), the library that [Section 21.3](#sec_lm_low_precision) uses for two of its runs, on models of 1.8 to 405 billion parameters, and reports a higher throughput at an unchanged loss. Our small model shows the opposite in speed. Read the post after the section and work out what differs, the baseline included.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) counts the operations and the bytes of a transformer in training and in inference and sets them against what an accelerator offers. Its chapters on transformers and on inference go with the FLOP count of [Section 21.2](#sec_lm_reference_model) and the decode roofline of [Section 21.6](#sec_lm_budgets).
- The slides of the tutorial [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/) treat prefill and decode, rooflines and the eight-bit and four-bit number formats from the side of inference, the second of the two costs that [Section 21.6](#sec_lm_budgets) adds up.

## The Pretraining Data Path <a id="sec_lm_data_path" name="sec_lm_data_path"></a>

The GPT of [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt) took its data from one file. We read the file
into a long array, drew random offsets, and cut a window of 128 bytes at
each. Nobody recorded which windows the run had seen, and nobody needed to:
the run was over within a minute on one GPU, and had it died we would simply
have started it again.

A pretraining run cannot be so casual. Its corpus is a collection of
documents, about a hundred thousand of them even in the small corpus of this
chapter, and they range from a paragraph to the length of a short book. The
run lasts hours or days, so sooner or later it is interrupted and has to
continue where it stopped. And several GPUs share every batch. What can go
wrong between the tokens on disk and the batch that a training step sees?

Rather a lot, it turns out, and almost none of it raises an error. If the
documents are laid end to end, as we laid the text of that one file, a
document reads the text of the strangers before it. A restarted run repeats
some of its data and never reaches some of the windows it was meant to see.
Each of these runs trains all the same, and each reports a loss.

The remedy is one requirement, which this section turns into code and into
tests: *the batch at step $t$ is a function of the files, the seed and $t$,
and of nothing else.* It must not depend on how often the run was restarted
or on how many GPUs share the work. The requirement has a second half, which
concerns what is computed from the batch: neither the model's output for a
document nor the loss of the step may depend on how the batch was packed or
divided. A run with both properties can be repeated and resumed, two runs can
be compared on the same batches, and a batch that does harm can be named by
its step and removed.

We begin with two of the failures, in cases small enough to print. Then we
build the path in four parts: the windows that are cut from the token files
of [Chapter 20](24_chapter_lm-03-data.md#chap_lm_data), attention within a window, the loss, and the
stream that delivers the windows and can be stopped at any step. Measurements
of what all this costs come last.

<a id="data-path-imports" name="data-path-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="data-path-the-pretraining-data-path-1" name="data-path-the-pretraining-data-path-1"></a>

```python
%%tab pytorch
import collections
```

### Two Silent Failures <a id="two-silent-failures" name="two-silent-failures"></a>

Documents of unequal length can be put into rows of equal length in two ways.
*Padding* gives every document a row of its own and fills the rest of the row
with a pad token. *Packing* writes the documents one after another, each
closed by an end-of-text token (EOS), and cuts the resulting stream into
windows of $T$ tokens. Packing wastes no position, and pretraining pipelines
usually pack. It also puts unrelated documents into one window, where causal
attention lets each token read everything to its left. A page on beekeeping
gets to consult the end of a page on tax law.

At inference a document stands alone, so packing makes training differ from
use. We know the remedy from [Composing Masks](16_chapter_attention-01-queries-keys-and-values.md#subsec_composing-masks): a *document
mask*, which lets a query see a key only if the key is not later than the
query (the causal rule) and belongs to the same document. The next cell packs
three documents of 5, 4 and 3 tokens into a window of 12. It prints the mask,
with queries as rows, keys as columns and a `1` for every allowed pair. Then
it hands the window to a small, untrained model, the `PackedGPT` that we
build below, which accepts the document index and the position of every token
along with the tokens. The cell compares the logits of the second document in
the window with its logits when it is the model's only input. If the mask
works, the two agree up to rounding.

<a id="data-path-opening-leak" name="data-path-opening-leak"></a>

```python
%%tab pytorch
torch.manual_seed(0)
vocab, lengths = 128, torch.tensor([5, 4, 3])  # three documents, one window
T = int(lengths.sum())
model = d2l.PackedGPT(vocab, num_hiddens=64, num_heads=4, num_kv_heads=2,
                      num_blks=2, max_len=T, backend='sdpa').eval()
X = torch.randint(1, vocab, (1, T))
X[0, lengths.cumsum(0) - 1] = 0  # each document ends in EOS (id 0)
doc = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
same = doc[:, None] == doc[None, :]  # query and key in the same document
causal = torch.ones(T, T, dtype=torch.bool).tril()
print('\n'.join(''.join('1' if m else '.' for m in row)
                for row in same & causal))
pos = torch.cat([torch.arange(n) for n in lengths.tolist()])
doc2 = slice(int(lengths[0]), int(lengths[:2].sum()))  # second document
with torch.no_grad():
    alone = model(X[:, doc2])
    masked = model(X, d2l.PackCtx(doc[None], pos[None]))[:, doc2]
    unmasked = model(X)[:, doc2]  # causal attention across the window
for name, logits in (('masked:  ', masked), ('unmasked:', unmasked)):
    print(f'max |logit change| of doc 2, {name} '
          f'{(logits - alone).abs().max():.1e}')
```

The mask consists of three triangles, one per document. With it, the logits
of the second document agree with its logits alone to about $10^{-7}$, the
rounding error of fp32. Without it they move by about 0.3, in a model that
has not learned anything yet. This is no rounding matter: a logit that rises
by 0.3 multiplies the odds of its token by $e^{0.3} \approx 1.35$. The
document mask is therefore a matter of correctness, and we will test it the
way correctness is tested, with an equality.

The second failure needs no model. A run shuffles its windows with a seeded
permutation and consumes the permutation batch by batch. At step 40 the
process dies. The restart script, like many of its kind, draws a new shuffle
with a new seed and carries on at step 40 of *that* permutation.

The cell plays this through for 10,000 windows in batches of 64 and looks at
the ten steps after the crash. How many of the batches are those that the
uninterrupted run would have used, and how many of their 640 windows had the
run already seen? The second number we can predict. By step 40 the run has
consumed 2,560 of the 10,000 windows, so every window that a fresh shuffle
draws has been seen before with a probability of about one quarter. We expect
some 160 repeats among the 640.

<a id="data-path-opening-restart" name="data-path-opening-restart"></a>

```python
%%tab pytorch
r = d2l.reseeded_restart_overlap(n_seq=10_000, batch=64, crash_step=40,
                                 steps=50)
print(f're-seeded restart: {r.naive_match} of {r.steps} later batches as '
      f'planned, {r.naive_seen} of {r.windows} windows repeated')
print(f'stateless cursor: {r.stateless_match} of {r.steps} later batches as '
      f'planned, {r.stateless_seen} repeated')
```

Not one of the ten batches is the batch that was planned, and 177 of the 640
windows are repeats, close to the predicted quarter (Exercise
[The restart, counted](#ex_lm_data_path-restart-count) asks how close). The second line of
the output belongs to the remedy, a stream that computes each batch from the
step number: all ten batches are as planned, and nothing is repeated.

We can now say what we ask of a data path. [Table: Three levels of exactness for a training run](#tab_lm_pdp_exactness)
distinguishes three levels.

Three levels of exactness for a training run.

<a id="tab_lm_pdp_exactness" name="tab_lm_pdp_exactness"></a>

| Level | Guarantee | Provided by |
|---|---|---|
| Same data | the same tokens in the same order on disk | token files with a hash per file ([The Reference Tokenizer and Its Shards](24_chapter_lm-03-data.md#subsec_lm_tok_reference)) |
| Same batches | the batch at step $t$ depends on the files, the seed and $t$ only, and its loss does not depend on how the batch is packed or divided | this section |
| Same arithmetic | the same bits in every weight after every step | deterministic kernels ([Deterministic Arithmetic](10_chapter_builders-guide.md#subsec_deterministic_arithmetic)), at a cost in speed |

The first level was reached in [Chapter 20](24_chapter_lm-03-data.md#chap_lm_data), and the second is the
work of this section. The third is more than a data path can give. Seeds fix
which numbers a run draws, not the order in which a GPU kernel adds them
([Section 5.8](10_chapter_builders-guide.md#sec_repro)), so two runs on identical batches can still differ in
their last bits. A reproducible dataset does not make a reproducible run.

### Packing with Document Masks <a id="packing-with-document-masks" name="packing-with-document-masks"></a>

Packing takes three decisions: what is read from disk, how a token learns
which document it belongs to, and how attention is told. We take them in
this order and then count what packing does to the documents.

#### The Corpus as Shards <a id="the-corpus-as-shards" name="the-corpus-as-shards"></a>

Nothing is new on disk. The data path reads the token files that
[The Reference Tokenizer and Its Shards](24_chapter_lm-03-data.md#subsec_lm_tok_reference) wrote: every document was tokenized once,
with the reference tokenizer of 32,768 pieces, and stored as its token ids
followed by one EOS, which has id 0. A *shard* is one file of consecutive
documents, a flat array of ids. Beside it lie an index of where each document
starts and a manifest with a SHA-256 hash of every file. The ids are stored
as `uint16`, since sixteen bits suffice for this vocabulary. One detail of
the format is worth remembering: a vocabulary of more than 65,536 pieces
would wrap around in `uint16` without complaint, which is why the format
switches to `uint32` there.

Training never touches text. Extraction, filtering and tokenization were done
once, and what remains at training time is the copying of integers. Even the
reading is left to the operating system. The files are opened as a *memory
map*: the process indexes a file as if it were an array, and the system
fetches only the pages that are touched. This is why the data path will turn
out to be cheap. Production pipelines often leave this part to a library such
as Hugging Face `datasets` in streaming mode or `torchdata`. We write it
ourselves, because it is short and because every decision in it matters
below.

The cell loads the training shard and the validation shard and prints their
sizes.

<a id="data-path-shards" name="data-path-shards"></a>

```python
%%tab pytorch
train, val = d2l.reference_shards('100m'), d2l.reference_shards('val')
for name, shards in (('train', train), ('val', val)):
    print(f'{name}: {shards.n_tokens:,} tokens in {shards.n_docs:,} '
          f'documents ({shards.n_shards} shard, {shards.dtype.name})')
ell = np.diff(train.offsets(0))  # document lengths, EOS included
print(f'mean document length: {ell.mean():.0f} tokens '
      f'(median {np.median(ell):.0f})')
```

The training set is one shard of 100 million tokens in 95,793 documents. The
validation set holds 8.4 million tokens of documents that do not occur in
training. The mean document has 1,044 tokens and the median only 628, so a
minority of long documents holds a large part of the tokens. We will meet
this long tail again when we count the documents that a window cuts.

#### Document Ids and Positions <a id="document-ids-and-positions" name="document-ids-and-positions"></a>

The mask must know, for every token of a window, which document the token
belongs to. The position encoding is told how far into its document the token
is; whether it needs to be told is a question that we settle below. Both
quantities can be read off the EOS tokens, once the conventions of
[Table: Conventions for packed windows](#tab_lm_pdp_conventions) are fixed. They look pedantic. Each of them
prevents a mistake that would never announce itself.

Conventions for packed windows.

<a id="tab_lm_pdp_conventions" name="tab_lm_pdp_conventions"></a>

| Question | Convention | Reason |
|---|---|---|
| Which document owns an EOS? | the document that it ends | the model must learn where documents end, so the EOS is a target like any other token |
| What is predicted from an EOS? | nothing: the target at that position is ignored | the next token begins an unrelated document, and nothing in view predicts it |
| Where do positions start? | at 0 at every document start and at the start of every window | a document then has the same positions in a window as alone, which a learned position table needs and RoPE does not (shown below); a document that a window boundary cut continues as a fragment with positions of its own |
| What if a page contains the name of the EOS token as text? | it is encoded as ordinary text ([The Reference Tokenizer and Its Shards](24_chapter_lm-03-data.md#subsec_lm_tok_reference)) | id 0 occurs only where a document ends |

`doc_ids_from_eos` computes both quantities in a few vectorized lines. The
document index of a token is the number of EOS tokens strictly before it: a
cumulative sum of the EOS indicator, from which the token's own indicator is
subtracted. A document starts wherever this index differs from that of the
token to the left. The position of a token is its index in the window minus
the index at which its document starts, and a running maximum over the start
indices carries the latest start forward to every token.

<a id="data-path-doc-ids" name="data-path-doc-ids"></a>

```python
%%tab pytorch
#@save
def doc_ids_from_eos(tokens, eos_id=0):
    """Document index and position within the document of every token of a
    packed window (last axis); an EOS belongs to the document it ends."""
    is_eos = (tokens == eos_id).int()
    doc_ids = torch.cumsum(is_eos, -1) - is_eos   # EOS strictly before t
    t = torch.arange(tokens.shape[-1], device=tokens.device).expand_as(tokens)
    starts = torch.where(doc_ids != F.pad(doc_ids, (1, 0))[..., :-1], t, 0)
    first = torch.cummax(starts, -1).values       # where t's document starts
    return doc_ids.to(tokens.dtype), (t - first).to(tokens.dtype)
```

A test window of seven tokens covers the cases that go wrong.

<a id="data-path-doc-ids-fixture" name="data-path-doc-ids-fixture"></a>

```python
%%tab pytorch
doc_ids, pos_ids = doc_ids_from_eos(torch.tensor([5, 6, 0, 7, 0, 0, 8]))
print('doc_ids:', doc_ids.tolist())
print('pos_ids:', pos_ids.tolist())
```

The window holds four documents: `5 6 EOS`, then `7 EOS`, then a document
that consists of its EOS alone, then the beginning of a fourth. Two adjacent
EOS tokens are the case that off-by-one errors get wrong. Here the empty
document receives an index of its own and position 0, as it should.

#### Packed Attention <a id="packed-attention" name="packed-attention"></a>

With `doc_ids` in hand the mask is one line: query $i$ may see key $j$ if
both carry the same document index and $j \leq i$.
[Composing Masks](16_chapter_attention-01-queries-keys-and-values.md#subsec_composing-masks) built this mask for six tokens. What is new
is that we need it for every window of a run that lasts hours, so the form
in which the mask reaches the attention kernel matters. `PackedAttention`
offers three forms and calls them backends.

- `'sdpa'` builds the boolean mask in full, $T \times T$ entries per window,
  and passes it to scaled dot-product attention. It runs on any device, and
  the checks on the CPU below use it.
- `'flex'` passes the rule itself, the function `doc_mask_mod`, to
  FlexAttention (Dong et al., 2025). As
  [Section 10.6](16_chapter_attention-02-positional-information.md#sec_windowed-linear-attention) showed, FlexAttention evaluates
  such a rule into a *block mask*, which records which $128 \times 128$
  tiles of the score matrix contain an allowed pair, and its kernel skips
  the other tiles.
- `'math'` computes the scores explicitly. It exists for a later experiment
  that changes the scores before the softmax, and it can be forgotten until
  then.

Of the three, `'flex'` is the one that a training run on a GPU uses. `'sdpa'`
is there because a mask that is written out in full is easy to check, and a
rule about correctness should have one form that anybody can inspect.

The class inherits everything else from the `Qwen3Attention` of
[Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint), its rotary position encoding (RoPE)
included. Its one new argument is `ctx`, the pair of `doc_ids` and `pos_ids`,
and given none the class behaves like its parent. FlexAttention is compiled
for the shapes that it is given. A pretraining stream delivers the same
shapes at every step, so this happens once.

<a id="data-path-packed-attention" name="data-path-packed-attention"></a>

```python
%%tab pytorch
#@save
PackCtx = collections.namedtuple('PackCtx', ['doc_ids', 'pos_ids'])

#@save
def doc_mask_mod(doc_ids):
    """FlexAttention's mask predicate for packed windows."""
    return lambda b, h, q, k: (doc_ids[b, q] == doc_ids[b, k]) & (k <= q)

#@save
class PackedAttention(d2l.Qwen3Attention):
    """Qwen3Attention for packed windows: given ctx (a PackCtx), a query sees
    the earlier keys of its own document only. Backends: 'sdpa' (boolean
    mask), 'flex' (FlexAttention block mask, CUDA), 'math' (explicit scores,
    needed for an attention-logit softcap); 'auto' picks flex on CUDA."""
    def __init__(self, num_hiddens, num_heads, num_kv_heads, *,
                 backend='auto', softcap=None, **kwargs):
        super().__init__(num_hiddens, num_heads, num_kv_heads, **kwargs)
        self.backend, self.softcap = backend, softcap

    def forward(self, X, keys=None, values=None, mask=None, tables=None,
                ctx=None):
        backend = d2l._attn_backend(self, X, ctx)
        if backend == 'causal':  # one document per row: Qwen3Attention
            return super().forward(X, keys, values, mask, tables)
        if mask is None:  # PackedGPT builds the mask once for all blocks
            mask = d2l._doc_mask(ctx, backend, X.shape[1], X.device)
        q, k, v = self.qkv(X, tables=tables)
        gqa = self.num_kv_heads < self.num_heads
        if backend == 'flex':
            Y = d2l._flex_attention()(q, k, v, block_mask=mask,
                                      enable_gqa=gqa)
        elif backend == 'sdpa':
            Y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                               enable_gqa=gqa)
        else:
            Y = d2l._math_attention(q, k, v, mask, self.softcap)
        return self.W_o(Y.transpose(1, 2).flatten(2))
```

The model is `Qwen3GPT` with two additions. The positions that enter RoPE are
the per-document positions `pos_ids`, and the mask is built once per forward
pass and shared by all blocks. For one check below, the model can replace
RoPE by a learned table of absolute positions, indexed by `pos_ids`.

<a id="data-path-packed-gpt" name="data-path-packed-gpt"></a>

```python
%%tab pytorch
#@save
class PackedGPT(d2l.Qwen3GPT):
    """Qwen3GPT for pretraining on packed windows: forward(X, ctx) with
    per-document positions and the document mask, and the final hidden
    states for a chunked loss (return_hidden=True)."""
    def __init__(self, vocab_size, num_hiddens, num_heads, num_kv_heads,
                 num_blks, *, pos='rope', backend='auto', softcap=None,
                 qk_norm=False, rope_theta=1e4, max_len=4096, **kwargs):
        self.packed_options = dict(rope=pos == 'rope', backend=backend,
                                   softcap=softcap)
        super().__init__(vocab_size, num_hiddens, num_heads, num_kv_heads,
                         num_blks, qk_norm=qk_norm, rope_theta=rope_theta,
                         max_len=max_len, **kwargs)
        self.pos = pos
        if pos == 'learned':  # an absolute table, indexed by pos_ids
            self.pos_emb = nn.Embedding(max_len, num_hiddens)
            nn.init.normal_(self.pos_emb.weight, std=0.02)

    def CausalAttention(self, d, H, *, bias, rope, num_kv_heads):
        return PackedAttention(d, H, num_kv_heads, bias=bias,
                               **self.attn_options, **self.packed_options)

    def forward(self, X, ctx=None, return_hidden=False, logits_to_keep=None):
        pos = (ctx.pos_ids if ctx is not None
               else torch.arange(X.shape[1], device=X.device))
        H, tables = self.token_emb(X), None
        if self.pos == 'learned':
            H = H + self.pos_emb(pos.long())
        else:  # RoPE angles of each token's position within its document
            tables = d2l._packed_rope_tables(self, pos)
        mask = d2l._packed_mask(self, ctx, X)  # once for every block
        for blk in self.blks:
            H = blk(H, mask, tables=tables, ctx=ctx)
        if logits_to_keep is not None:
            H = H[:, -logits_to_keep:]
        H = self.norm(H)
        W = self.lm_head.weight if hasattr(self, 'lm_head') else \
            self.token_emb.weight
        return (H, W) if return_hidden else F.linear(H, W)
```

Now we can test the claim of the first cell properly. Two documents of 5 and
9 tokens share a window, and we compare each document's logits in the window
with its logits alone, in five settings: RoPE or a learned table, positions
that restart at each document or run through the window, mask on or off. One
entry deserves a prediction. With RoPE and the mask, does it matter whether
the positions restart? Let us argue it out before we run the cell.

**Proposition.** *In a model with rotary positions and the document mask,
every token of a packed window has the same state at every layer as when its
document is the model's only input, whether or not the positions restart at
each document.*

**Proof.** We proceed by induction over the layers. At the input the claim
holds because the embedding depends on the token only, and RoPE adds nothing
to the embeddings.

Suppose now that the claim holds below some block. The block's attention
gives token $i$ a weighted sum over the keys that the mask allows. These are
the earlier tokens of its own document, the same keys as when the document is
alone. The score of a pair depends on the states of $i$ and $j$, which agree
by assumption, and through RoPE on the difference of the two positions
([Rotary Position Embeddings](16_chapter_attention-02-positional-information.md#subsec_pos-rope)). A difference does not change when both positions
are shifted by the same amount, so it does not care where the counting began.
The normalizations and the feed-forward layer act on each token separately.
Hence the states agree above the block as well. $\blacksquare$

The proof also shows where a learned table differs. It adds a vector for the
absolute position to the embedding, so the base case fails unless the
positions restart.

<a id="data-path-packed-equals-alone" name="data-path-packed-equals-alone"></a>

```python
%%tab pytorch
vocab, lengths = 128, torch.tensor([5, 9])  # two documents, one window
T, n_1 = int(lengths.sum()), int(lengths[0])
torch.manual_seed(0)
X = torch.randint(1, vocab, (1, T))
X[0, lengths.cumsum(0) - 1] = 0  # EOS ends each document
doc_ids = torch.repeat_interleave(torch.arange(2), lengths)[None]
reset = torch.cat([torch.arange(n) for n in lengths.tolist()])[None]
no_reset = torch.arange(T)[None]
settings = {  # name: (position scheme, pos_ids, document mask)
    'RoPE, reset': ('rope', reset, True),
    'RoPE, no reset': ('rope', no_reset, True),
    'RoPE, unmasked': ('rope', no_reset, False),
    'learned, reset': ('learned', reset, True),
    'learned, no reset': ('learned', no_reset, True)}
delta = {}
for name, (pos, pos_ids, masked) in settings.items():
    torch.manual_seed(0)
    net = PackedGPT(vocab, num_hiddens=64, num_heads=4, num_kv_heads=2,
                    num_blks=2, max_len=T, pos=pos, backend='sdpa').eval()
    one_doc = torch.zeros_like(doc_ids)  # unmasked: one document
    ctx = PackCtx(doc_ids if masked else one_doc, pos_ids)
    with torch.no_grad():
        alone = torch.cat([net(X[:, :n_1]), net(X[:, n_1:])], 1)
        delta[name] = (net(X, ctx) - alone).abs().max().item()
print(f'{"setting":<18} max |Δ|')
for name, value in delta.items():
    print(f'{name:<18} {value:.1e}')
exact = ('RoPE, reset', 'RoPE, no reset', 'learned, reset')
assert max(delta[k] for k in exact) <= 1e-5
assert min(delta['RoPE, unmasked'], delta['learned, no reset']) >= 1e-3
```

The output agrees with the argument row by row. With RoPE and the mask, the
logits equal the alone logits to rounding, with and without the restart.
Without the mask they move by about 0.3. The learned table passes with the
restart and fails by about 0.5 without it. The stream delivers per-document
positions in every case: they cost nothing to compute, and they make one and
the same batch correct for both kinds of model.

#### Documents Cut by a Window Boundary <a id="documents-cut-by-a-window-boundary" name="documents-cut-by-a-window-boundary"></a>

One cost of packing is beyond the reach of the mask. The grid of windows
knows nothing about documents, so a window boundary falls into the middle of
most of them. The part of a document after the boundary opens the next window
as a fragment, and its first tokens are predicted from almost no context,
although the document had plenty to offer. How many tokens live in documents
that are cut?

Consider a document of $m$ tokens, its EOS included. It is cut if a boundary
falls into one of the $m - 1$ gaps between its consecutive tokens, and
boundaries are $T$ tokens apart. Assume that the place where the document
starts is uniformly distributed relative to the grid. This looks bold, and we
will test it. A boundary then falls into one of the gaps with probability
$(m - 1)/T$, or with certainty once $m - 1 \geq T$. Counting every document
by its tokens, the share of tokens in cut documents is

$$
f\_{\textrm{cut}}(T) = \frac{\mathbb{E}\left[m \min\left(1, \frac{m - 1}{T}\right)\right]}{\mathbb{E}[m]},
$$

<p align="right">(21.1.1)</p>

<a id="eq_lm_pdp_cut" name="eq_lm_pdp_cut"></a>

where the expectations run over the documents of the corpus. Long documents
enter twice, once because they are more likely to be cut and once because
they hold more tokens. A document of 513 tokens in a window of 1,024 is cut
half of the time, and a document of 2,000 tokens always. Note that the
formula needs the histogram of the lengths and nothing else. The cell
evaluates it for six window lengths, counts the cut documents on the actual
grid of the training shard, and plots the histogram on a logarithmic axis.

<a id="data-path-window-cuts" name="data-path-window-cuts"></a>

```python
%%tab pytorch
offsets = train.offsets(0).astype(np.int64)  # the stream the run packs
ell, starts = np.diff(offsets), offsets[:-1]  # document lengths and starts
print(f'{"T":>5} {"predicted":>10} {"measured":>9}')
for T in (256, 512, 1024, 2048, 4096, 8192):
    predicted = (ell * np.minimum(1, (ell - 1) / T)).sum() / ell.sum()
    cut = starts // T != (starts + ell - 1) // T  # a window boundary inside
    print(f'{T:>5} {predicted:>10.3f} {ell[cut].sum() / ell.sum():>9.3f}')
edges = np.logspace(np.log10(ell.min()), np.log10(ell.max()), 40)
counts, _ = np.histogram(ell, edges)
d2l.plot(np.sqrt(edges[:-1] * edges[1:]), [counts],
         'document length (tokens)', 'documents', xscale='log')
```

Prediction and count agree to within 0.001 at every length, so the uniform
start was a safe assumption. At a window of 1,024 tokens, 86% of all tokens
belong to a document that some boundary cuts. At 4,096 it is still half and
at 8,192 a third, which is the work of the long tail to the right of the
histogram's peak near 600 tokens.

A cut is not an error. Every prediction in a fragment is a valid prediction,
only from a shorter context. What the number measures is how much of the
corpus the model never sees in one piece, and at the window lengths of small
models this is most of it.

Not every cut is forced, however. A document that is longer than the window
must be cut somewhere, whatever we do. A document that would have fitted into
a window is cut only because the grid happened to fall on it, and the tokens
behind the boundary are then predicted from less context than the window had
room for. What this costs in loss we do not measure here. The remedy for cuts
of the second kind is to fit whole documents into windows as parcels are
fitted into boxes and to cut only those that are longer than a window, at the
cost of some padding (Ding et al., 2024) (Exercise
[Cut documents](#ex_lm_data_path-cuts)). We keep the plain grid. It is the common
practice, and it makes a window a function of its index alone, which the
stream below depends on.

### The Token-Weighted Loss <a id="the-token-weighted-loss" name="the-token-weighted-loss"></a>

The loss in [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt) was the mean cross-entropy over all positions
of a batch. Two things have changed since. Some targets are now ignored, so
the number of valid targets differs from window to window. And an optimizer
step no longer sees its batch in one piece: gradient accumulation divides it
into micro-batches that are processed one after another
([Gradient Accumulation](19_chapter_computational-performance.md#subsec_mp-accumulation)), and several GPUs divide it among
themselves.

In our packed windows the pieces of a step differ little in size: a window
loses one target for every EOS in it, and the mean document has about a
thousand tokens. But the same loss function will meet pieces whose counts
differ by large factors, such as padded rows, or rows in which a prompt is
ignored and only the answer is a target. So we settle the rule now, where it
costs nothing.

What the loss of a step should be is not in doubt. It is the sum of the
losses of all valid targets of the step, divided by their number $n$, so that
every target has the weight $1/n$ however the step was divided. Suppose that
micro-batch $k$ has $n\_k$ valid targets with mean loss $\bar\ell\_k$. The
*token-weighted loss* is

$$
\ell = \frac{\sum\_k n\_k \bar\ell\_k}{\sum\_k n\_k}
= \frac{\mathbb{E}\_k[n\_k \bar\ell\_k]}{\bar n}
\quad \textrm{with} \quad \bar n = \mathbb{E}\_k[n\_k].
$$

Here $\mathbb{E}\_k$ stands for a plain average over the micro-batches of one
step. Nothing is random: the second form only divides the numerator and the
denominator by the number of micro-batches, and we will need it in a moment.

The convenient alternative lets each micro-batch report its own mean and
averages the reports, $\tilde\ell = \mathbb{E}\_k[\bar\ell\_k]$. This is the
recipe of [Gradient Accumulation](19_chapter_computational-performance.md#subsec_mp-accumulation), and it is correct when all
$n\_k$ are equal. How far apart are the two otherwise? The weights
$w\_k = n\_k/\bar n$ average to one, and $\ell = \mathbb{E}\_k[w\_k \bar\ell\_k]$.
The mean of a product is the product of the means plus the covariance, so

$$
\tilde\ell - \ell = -\textrm{Cov}\_k\left(\frac{n\_k}{\bar n}, \bar\ell\_k\right).
$$

<p align="right">(21.1.2)</p>

<a id="eq_lm_pdp_cov" name="eq_lm_pdp_cov"></a>

The two losses differ by the covariance between the size of a micro-batch and
its mean loss. They agree when all micro-batches have the same size, or when
size and loss are uncorrelated over the micro-batches of the step. When the
small micro-batches are the hard ones, the covariance is negative and the
mean of means comes out too high. A small case shows by how much. One
micro-batch has 1,024 targets at a mean loss of 3.0 and another has 300
targets at 4.0. The token-weighted loss is
$(1{,}024 \cdot 3.0 + 300 \cdot 4.0)/1{,}324 = 3.23$, and the mean of means
is 3.50. The mean of means has given each of the 300 tokens 3.4 times the
weight of each of the 1,024, in the loss and equally in the gradient.

In code, `token_weighted_loss` returns the summed negative log-likelihood and
the number of valid targets separately and leaves the division to the caller,
who alone knows the count of the whole step. Targets with the value $-100$
are ignored. The stream writes this value into the target that *follows*
every EOS, the first token of the next document, while the EOS itself remains
a target ([Table: Conventions for packed windows](#tab_lm_pdp_conventions)). A data path that masks attention
and forgets this target asks the model to guess the first word of one web
page from the last position of another. The other two functions compute the
same loss in pieces, and we come to them after the check of the weighting.
They also accept a penalty on the squared log-normalizer of the logits, the
$z$-loss of [Section 9.10](15_chapter_optimization-03-batch-size.md#sec_practice), which nothing in this section switches
on.

<a id="data-path-losses" name="data-path-losses"></a>

```python
%%tab pytorch
#@save
def token_weighted_loss(logits, labels, ignore_index=-100):
    """Summed next-token NLL over the valid targets (fp32) and their count."""
    logits = logits.flatten(0, -2)
    sum_nll = F.cross_entropy(logits.to(torch.promote_types(
        logits.dtype, torch.float32)), labels.flatten(),
        ignore_index=ignore_index, reduction='sum')
    return sum_nll, (labels != ignore_index).sum()

#@save
def lm_loss_terms(h, W, y, ignore_index=-100):
    """Summed NLL and summed logsumexp^2 over the valid targets y, from the
    fp32 logits of hidden states h under output weights W."""
    logits = F.linear(h, W)
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
    lse, valid = torch.logsumexp(logits, -1), y != ignore_index
    nll = lse - logits.gather(-1, y.clamp(min=0)[:, None])[:, 0]
    return torch.stack([torch.where(valid, nll, 0.0).sum(),
                        torch.where(valid, lse ** 2, 0.0).sum()])

#@save
def chunked_lm_loss(hidden, weight, labels, chunk=8192, z_loss=0.0,
                    ignore_index=-100):
    """token_weighted_loss(F.linear(hidden, weight), labels), chunk
    positions at a time: each chunk's logits are recomputed in the backward
    pass instead of stored. z_loss adds z_loss * logsumexp^2 per valid
    target (the z-loss of a pretraining run)."""
    H, y = hidden.flatten(0, -2), labels.flatten()
    nll, z = sum(torch.utils.checkpoint.checkpoint(
        lm_loss_terms, H[i:i + chunk], weight, y[i:i + chunk], ignore_index,
        use_reentrant=False) for i in range(0, len(y), chunk))
    return nll + z_loss * z, (y != ignore_index).sum()
```

The next cell first evaluates the small case. It then checks the general
statement on eight micro-batches of unequal size with random logits, in fp64
so that rounding does not blur the comparison. Sums accumulated over the
micro-batches are compared with a single pass over all tokens, and the mean
of means with the prediction of [Eq. 21.1.2](#eq_lm_pdp_cov).

<a id="data-path-token-weighting" name="data-path-token-weighting"></a>

```python
%%tab pytorch
n_k, ell_k = torch.tensor([1024., 300.]), torch.tensor([3.0, 4.0])
print(f'two batches: token-weighted {(n_k * ell_k).sum() / n_k.sum():.2f}, '
      f'mean of means {ell_k.mean():.2f}')
vocab = 128
torch.manual_seed(0)
counts = [1024, 900, 512, 1024, 300, 1000, 700, 1024]  # valid targets
batches = [(torch.randn(n, vocab, dtype=torch.float64),  # fp64: exact checks
            torch.randint(0, vocab, (n,))) for n in counts]
N = sum(counts)
sums = [token_weighted_loss(Z, y)[0] for Z, y in batches]
single = token_weighted_loss(torch.cat([Z for Z, _ in batches]),
                             torch.cat([y for _, y in batches]))[0] / N
accumulated = sum(sums) / N
ell_k = torch.stack(sums) / torch.tensor(counts)  # mean loss per batch
w = torch.tensor(counts, dtype=torch.float64) / (N / len(counts))  # n/n̄
cov = ((w - 1) * (ell_k - ell_k.mean())).mean()
print(f'eight batches: accumulated − single pass = {accumulated - single:.1e}')
print(f'mean of means − single pass = {ell_k.mean() - single:.4f}')
print(f'predicted −Cov(n/n̄, l̄) = {-cov:.4f}')
assert abs(accumulated - single) <= 1e-6
assert abs(ell_k.mean() - single + cov) <= 1e-6
```

Accumulating the sums and dividing once by the global count reproduces the
single pass to the last bits of fp64. The mean of means is off by 0.006 nats,
and the covariance predicts this gap in every printed digit. The gap is small
here because the logits are random, so that size and loss are related by
chance only. In the small case, where the short micro-batch was the hard one,
it was 0.27.

The second concern is memory. The logits of a micro-batch form a matrix with
one row per position and one column per piece of the vocabulary. For 8
windows of 1,024 tokens and 32,768 pieces this is
$8 \cdot 1{,}024 \cdot 32{,}768 \cdot 4$ bytes, or 1 GiB in fp32. That is
about 85 times the hidden states of a layer of width 384, the width of the
small model that we train below, and backpropagation holds several such
matrices at once.

`chunked_lm_loss` applies activation checkpointing
([Activation Checkpointing](19_chapter_computational-performance.md#subsec_mp-checkpointing)), which stores little in the forward pass
and recomputes in the backward pass, to the output layer alone. For this
purpose `PackedGPT` can return its final hidden states and the output matrix
in place of the logits (`return_hidden=True`). The function computes the
logits of `chunk` positions at a time, keeps two sums per chunk
(`lm_loss_terms`) and discards the logits, which the backward pass computes a
second time. The cell measures the peak memory of both ways at the sizes
above, counted above the memory of the inputs, and compares the losses and
the gradients.

<a id="data-path-chunked-memory" name="data-path-chunked-memory"></a>

```python
%%tab pytorch
B, T, d, vocab = 8, 1024, 384, 32768  # t1 widths, the R2 vocabulary
if torch.cuda.is_available():
    torch.manual_seed(0)
    h = torch.randn(B, T, d, device='cuda', requires_grad=True)
    W = (0.02 * torch.randn(vocab, d, device='cuda')).requires_grad_()
    y = torch.randint(0, vocab, (B, T), device='cuda')
    losses = {  # the mean NLL, computed both ways
        'full logits': lambda: F.cross_entropy(F.linear(h, W).flatten(0, 1),
                                               y.flatten()),
        'chunked (1,024 positions)': lambda: chunked_lm_loss(
            h, W, y, chunk=1024)[0] / y.numel()}
    kept = {}

    def forward_backward(name):  # keeps the loss and gradients to compare
        loss = losses[name]()
        kept[name] = (loss.detach(), torch.autograd.grad(loss, (h, W)))
    for name in losses:  # memory above the inputs, forward and backward
        gib = d2l.peak_memory(forward_backward, name) / 2**30
        print(f'{name}: {gib:.1f} GiB peak')
    (l_full, g_full), (l_chunk, g_chunk) = kept.values()
    grad_gap = max((a - b).abs().max() for a, b in zip(g_full, g_chunk))
    print(f'max |Δ| loss / grad: {(l_full - l_chunk).abs():.1e} / '
          f'{grad_gap:.1e}')
else:
    print(f'GPU not available; the full logits alone take '
          f'{B * T * vocab * 4 / 2**30:.1f} GiB (B·T·V·4 bytes)')
```

The full logits need about 3 GiB at the peak and the chunked loss about
0.7 GiB, for the same loss and the same gradient up to the rounding of fp32.
The cost is one more pass through the output layer per step. At a window of
4,096 tokens, every row of a batch adds half a gibibyte per copy of the
logits, and the chunked loss is what keeps the output layer from setting the
limit on the batch.

### A Resumable Stream <a id="a-resumable-stream" name="a-resumable-stream"></a>

We return to the run that died at step 40. Its restart failed because the
order of the run was kept in the wrong place: in a random number generator,
inside the process that died. The repair is to keep the order nowhere and to
compute every batch from the step number.

The construction is simple, almost embarrassingly so. Number the windows of
the corpus from 0. Window $i$ consists of the tokens from $iT$ to
$(i + 1)T$, one more than $T$ because the targets are the inputs shifted by
one. Draw one permutation of the window indices from a generator that is
seeded with the pair of seed and epoch. When the permutation is used up, the
epoch advances and a new permutation is drawn.

A step consumes one slice of the permutation. The *global batch* of step $t$,
the $G$ windows that all GPUs together process in this step, consists of
entries $tG$ to $(t + 1)G - 1$. If several processes share the work, each has
a *rank* $r = 0, 1, \ldots$, and the code calls their number the *world
size*. The process of rank $r$ takes every entry whose place in the slice is
$r$ modulo the world size. For $G = 4$ and two ranks, step 0 uses the first
four entries of the permutation: rank 0 receives the first and the third,
rank 1 the second and the fourth.

Nothing in this recipe remembers anything, and so the stream can do three
things that the restart script could not. It *resumes*: a new process that is
told how many batches were consumed produces the batches that the old process
would have produced. It is *elastic*: the global batch of a step does not
depend on the world size, only its division among the ranks does, so a run
may continue on one, two or four GPUs and still train on the same windows at
every step. And it can *skip*. A batch that turns out to do harm, the case
that [Section 9.10](15_chapter_optimization-03-batch-size.md#sec_practice) treats by rewinding to a checkpoint and leaving
out the offending batches, is removed by its step number. The later steps
move up by one and nothing else changes.

The state of the stream is one integer, the number of batches consumed.
`state_dict` saves it together with the seed, the epoch and the list of
skipped steps. It also saves three values that must not change between saving
and loading: the window length, the global batch and a *layout hash*,
computed from the file hashes of the manifest. With another tokenization or
another window the same step number would name other tokens, and
`load_state_dict` refuses to continue.

The `d2l.DataModule` classes of earlier chapters wrap PyTorch's `DataLoader`,
which was built for worker processes that decode and augment examples in
parallel. Its position sits in iterators and generators, one per worker, and
[Section 5.8](10_chapter_builders-guide.md#sec_repro) showed how easily workers end up with copies of one
generator. Token files need no decoding, so `PackedStream` does without
workers and takes the place of the `DataModule` for pretraining.

<a id="data-path-packed-stream" name="data-path-packed-stream"></a>

```python
%%tab pytorch
#@save
class PackedStream:
    """Windows of seq_len + 1 tokens at offsets i * seq_len of a shard set.
    Step s takes slice s of a permutation seeded by (seed, epoch), with the
    steps in skip removed; rank r takes every world-th window of it.
    Targets after an EOS are -100."""
    def __init__(self, shards, seq_len, global_batch, seed=0, rank=0, world=1,
                 epoch=0, skip=()):
        self.shards, self.seq_len, self.global_batch = (shards, seq_len,
                                                        global_batch)
        self.seed, self.rank, self.world, self.epoch = seed, rank, world, epoch
        self.skipped = tuple(sorted(set(skip)))
        self.n_seq = (shards.n_tokens - 1) // seq_len
        self.steps_per_epoch = self.n_seq // global_batch
        self.layout_hash, self.step = d2l._layout_hash(shards), 0

    def batch(self, step):
        idx = d2l._window_indices(self, step)  # step's permutation slice
        W = torch.from_numpy(d2l._windows(self, idx[self.rank::self.world]))
        X, Y = W[:, :-1].contiguous(), W[:, 1:].clone()
        Y[X == self.shards.eos_id] = -100  # the next token starts a document
        doc_ids, pos_ids = doc_ids_from_eos(X.int(), self.shards.eos_id)
        return dict(input_ids=X, labels=Y, doc_ids=doc_ids, pos_ids=pos_ids)

    def __iter__(self):  # the cursor: step counts the batches consumed
        while True:
            self.step += 1
            yield self.batch(self.step - 1)

    def state_dict(self):
        return dict(version=1, seed=self.seed, epoch=self.epoch,
                    step=self.step, skip=list(self.skipped),
                    layout_hash=self.layout_hash, seq_len=self.seq_len,
                    global_batch=self.global_batch)

    def load_state_dict(self, state):
        for key in ('layout_hash', 'seq_len', 'global_batch'):
            if state[key] != getattr(self, key):
                raise ValueError(f'{key} {getattr(self, key)} != '
                                 f'{state[key]}')
        self.seed, self.epoch, self.step = (state['seed'], state['epoch'],
                                            state['step'])
        self.skipped = tuple(state['skip'])
```

The method `batch` is the whole data path in six lines: the slice of the
permutation, the windows read from the shard, the targets shifted by one with
$-100$ after every EOS, and the document indices and positions. The next cell
checks the three promises and the layout hash on the training shard, with
windows of 1,024 tokens and a global batch of 64. The stream that resumes at
step 37 was created with the wrong seed, on purpose, and the last check
offers `load_state_dict` a state that was saved for another window length.

<a id="data-path-resume" name="data-path-resume"></a>

```python
%%tab pytorch
T, G = 1024, 64  # the t1 window and global batch (sequences)
stream = PackedStream(train, T, G, seed=0)
stream.step = 37  # the run dies here; a fresh process resumes
resumed = PackedStream(train, T, G, seed=1)  # the state restores seed 0
resumed.load_state_dict(stream.state_dict())
identical = sum(torch.equal(stream.batch(37 + s)['input_ids'],
                            b['input_ids'])
                for s, b in zip(range(50), resumed))
print(f'resume at 37: {identical} of 50 batches identical')

def windows(world):  # the windows of steps 0-9 on all ranks, sorted
    ranks = [PackedStream(train, T, G, rank=r, world=world)
             for r in range(world)]
    return sorted(row.numpy().tobytes() for s in range(10) for rank in ranks
                  for row in rank.batch(s)['input_ids'])
one, two, four = windows(1), windows(2), windows(4)
print(f'world sizes 1, 2, 4: {"same" if one == two == four else "different"}'
      f' {len(one)} windows at 10 steps')
skipped = PackedStream(train, T, G, skip=(3,))
physical = next(p for p in range(10) if torch.equal(
    skipped.batch(3)['input_ids'], stream.batch(p)['input_ids']))
print(f'skip=(3,): logical step 3 = physical step {physical}')
try:
    stream.load_state_dict(PackedStream(train, 2 * T, G).state_dict())
except ValueError as e:
    print(f'layout check: ValueError: {e}')
assert identical == 50 and one == two == four and physical == 4
```

All of it holds, and holds as an equality. Fifty of fifty batches are
identical after the resume, where the saved state overrode the wrong seed.
With one, two and four ranks the run processes the same 640 windows in ten
steps. The cell compares the ten steps taken together; that every single step
agrees as well follows from the construction, since the ranks only divide the
slice of their step. Step 3 of the stream that skips is step 4 of the stream
that does not, and the wrong layout raises a `ValueError`. On no machine
should these four lines read otherwise.

#### Data Parallelism <a id="data-parallelism" name="data-parallelism"></a>

With several ranks the question of the loss returns. Under distributed data
parallelism (DDP, [Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise)) every rank computes the
gradient of its own loss, and an allreduce, the operation that sums a tensor
over all ranks and hands every rank the result, averages the gradients. If
each rank divides its summed loss by its own count of valid targets, the
averaged gradient belongs to a mean of means over the ranks, and
[Eq. 21.1.2](#eq_lm_pdp_cov) says by how much that is wrong.

The repair takes one more allreduce, of a single integer per rank. Before the
backward pass the ranks add up their counts to the global count $n$. Let
$s\_r$ be the summed loss of rank $r$ and $R$ the number of ranks. Each rank
backpropagates $R s\_r / n$, and the average that DDP takes over the ranks
gives

$$
\frac{1}{R} \sum\_{r} \nabla \frac{R\\, s\_r}{n} = \nabla \frac{\sum\_r s\_r}{n}.
$$

The factor $R$ cancels against the average, and what remains is the gradient
of the token-weighted loss of the whole step.

The cell simulates two ranks with 1,000 and 300 valid targets inside one
process. The inputs of the second rank are shifted, so that the two ranks
differ systematically in their losses and gradients. Had they been drawn
alike, the two ways of dividing would differ by chance only, as the mean of
means did for the random logits above. The cell compares both ways with the
gradient of a single process that holds all the data.

<a id="data-path-ddp" name="data-path-ddp"></a>

```python
%%tab pytorch
def ddp_loss(sum_loss, n_valid_global, world):
    """One rank's loss: DDP averages the ranks' gradients, so scaling by
    world over the global count of valid targets yields the gradient of
    the global token-weighted mean."""
    return sum_loss * world / n_valid_global

vocab = 128
torch.manual_seed(0)
W = torch.randn(vocab, 16, requires_grad=True)  # logits h W^T
ranks = [(torch.randn(n_r, 16) + r, torch.randint(0, vocab, (n_r,)))
         for r, n_r in enumerate((1000, 300))]  # unequal valid counts
N, world = sum(len(y) for _, y in ranks), len(ranks)

def ddp_grad(loss_of):  # DDP: the mean of the ranks' gradients
    return torch.stack([torch.autograd.grad(loss_of(
        *token_weighted_loss(h @ W.T, y)), W)[0]
        for h, y in ranks]).mean(0)
sum_all, n_all = token_weighted_loss(torch.cat([h for h, _ in ranks]) @ W.T,
                                     torch.cat([y for _, y in ranks]))
single = torch.autograd.grad(sum_all / n_all, W)[0]
glob = ddp_grad(lambda s, n: ddp_loss(s, N, world))
local = ddp_grad(lambda s, n: s / n)  # each rank divides by its own count
print(f'global count: max |Δ grad| = {(glob - single).abs().max():.1e}')
print(f'local count: max |Δ grad| = {(local - single).abs().max():.4f}')
assert (glob - single).abs().max() <= 1e-6
assert (local - single).abs().max() >= 1e-3
```

With the global count the averaged gradient equals the single-process
gradient to rounding. With local counts its largest error is about 0.07,
seven orders of magnitude above the rounding of the first line. No GPU
exchanged anything in this cell. The training loop of the next section
performs the same allreduce between real processes.

### Measurements <a id="measurements" name="measurements"></a>

So far nearly every check was an equality or a count, and such checks read
the same on any machine. Three questions remain that need a stopwatch or a
training run: what packing gains over padding, what the mask and the stream
cost, and whether the mask changes the model.

#### Throughput of Four Pipelines <a id="throughput-of-four-pipelines" name="throughput-of-four-pipelines"></a>

We time training steps of one model under four ways of preparing its input.
The model is the small preset of [Section 21.2](#sec_lm_reference_model), a decoder
of width 384 with 25 million parameters that the code calls `t1`, compiled
and run on one RTX 4090. Every step processes 65,536 positions, either as 64
windows of 1,024 tokens or as 16 windows of 4,096.

- `padded`: one document per row, cut after $T$ tokens, the rest of the row
  padded;
- `packed`: packed windows under plain causal attention, the leaking variant
  of the first cell;
- `sdpa-mask`: packed windows with the dense boolean mask;
- `flex-mask`: packed windows with the block mask of FlexAttention.

What we count is *useful* tokens per second, that is, valid targets only. A
padded position costs as much compute as any other and teaches nothing. The
table gives the median over 50 steps and the interquartile range (IQR), the
range that holds the middle half of the steps, together with the share of
padding and the peak memory. We call two pipelines different only if their
ranges do not overlap. The ranges describe the steps of one session and say
nothing about a second one, so a difference of a few percent is not a
finding.

<a id="data-path-throughput" name="data-path-throughput"></a>

```python
%%tab pytorch
tp = d2l.packing_throughput(
    d2l.r2_config('t1'), pipelines=('padded', 'packed', 'sdpa-mask',
                                    'flex-mask'),
    seq_lens=(1024, 4096), steps=50)
d2l.plot_intervals(
    tp.pipeline.unique(),
    {f'T = {T}': (g.tok_s / 1e3, g.tok_s_q1 / 1e3, g.tok_s_q3 / 1e3)
     for T, g in tp.groupby('T')},
    'pipeline', 'useful tokens/s (thousands)')
print(f'{"pipeline":<10} {"T":>5} {"useful tok/s":>13} {"IQR":>10} '
      f'{"padding":>8} {"peak GiB":>9}')
for r in tp.itertuples():  # tokens/s in thousands: median, quartiles
    iqr = f'{r.tok_s_q1 / 1e3:.0f}-{r.tok_s_q3 / 1e3:.0f}k'
    row = (f'{r.tok_s / 1e3:>12.0f}k {iqr:>10} {r.padding:>8.0%} '
           f'{r.peak_gib:>9.1f}' if r.status == 'ok' else f'{r.status:>13}')
    print(f'{r.pipeline:<10} {r.T:>5} {row}')
```

Consider padding first. At a window of 1,024 tokens, 38% of the positions in
the padded pipeline are padding, and at 4,096 it is 78%, since a median
document of some 600 tokens fills little of such a row. Packing therefore
delivers about 1.6 times the useful tokens per second at the short window and
more than 4 times at the long one. Padding has a second cost, which the table
does not show: whatever a document holds beyond its first $T$ tokens is never
read.

Now the mask. The dense boolean mask costs a quarter of the throughput at
1,024 tokens and more than half at 4,096, and it raises the peak memory from
about 7 GiB to about 10 and 19 GiB. The memory tells us what kind of work was
added. For the same number of positions the extra memory is four times
larger at the long window, which is how a table over all $T^2$ pairs of a
window grows. The kernels of the `packed` and `flex-mask` pipelines never
hold such a table ([Section 10.5](16_chapter_attention-02-positional-information.md#sec_attention-at-scale) showed how a fused
attention kernel avoids it). The block mask costs a few percent at most at
1,024 tokens, 2% in this run. At 4,096 its range overlaps that of the
pipeline without a mask, and at both lengths it needs no more memory than no
mask at all. The mask is nearly free with the right kernel and expensive
with the wrong one.

The advice is short: pack, mask with the block mask on a GPU, and keep the
dense mask for the CPU and for tests, where its simplicity is what we want.
Production code also takes a third route and passes the cumulative document
lengths to an attention kernel for sequences of variable length, such as
`flash_attn_varlen_func` of the FlashAttention package, which treats the
documents of a row as separate sequences.

#### Data Wait <a id="data-wait" name="data-wait"></a>

A GPU that waits for its input is idle at full cost. The time that a step
spends waiting for its batch is called *data wait*. The cell times the stream
for batches of 64 windows of 1,024 tokens and sets the result against the
duration of the `flex-mask` training step from the table above.

<a id="data-path-data-wait" name="data-path-data-wait"></a>

```python
%%tab pytorch
batches = iter(PackedStream(train, 1024, 64))  # the t1 window, batch
t_batch = d2l.Benchmark(lambda: next(batches), warmup=5, repeats=50).time
t_step = tp.set_index(['pipeline', 'T']).step_ms[('flex-mask', 1024)] / 1e3
print(f'stream: {1e3 * t_batch:.1f} ms per batch (64 × 1,024 tokens)')
print(f't1 training step ({tp.gpu.iloc[0]}): {1e3 * t_step:.0f} ms; '
      f'data wait {t_batch / t_step:.1%} of a step')
```

The stream needs well under 1% of a step. The digits of this line change from
run to run, because it is timed live, and the order of magnitude does not.
Reading integers through a memory map is cheap next to a training step, even
for a small model, and the stream does it inside the training process,
without workers. Had the share been large, the place to look would have been
the reading, since packing itself adds only a few comparisons and two
cumulative operations per batch.

#### Training with and without the Mask <a id="training-with-and-without-the-mask" name="training-with-and-without-the-mask"></a>

Does the mask change the model that training produces? We train the small
preset six times for 25 million tokens: with and without the mask, for seeds
0, 1 and 2. The two runs of a seed share their initial weights and, thanks to
the stream, their batches, so they differ only in what attention may see.
Both models are validated under the document mask, so that every document is
read on its own, as it would be at inference. For the three pairs the cell
reports the mean of the paired differences with a 95% $t$ interval. Its
multiplier for two degrees of freedom is 4.3, where a large sample would have
1.96.

<a id="data-path-mask-runs" name="data-path-mask-runs"></a>

```python
%%tab pytorch
runs = d2l.packing_comparison(d2l.r2_config('t1'), tokens=25_000_000,
                              seeds=(0, 1, 2))
for r in runs.table.itertuples():
    print(f'seed {r.seed}: masked {r.masked:.3f}, unmasked {r.unmasked:.3f}')
diff = runs.table.unmasked - runs.table.masked
mean, half = d2l.t_interval(diff)
print(f'paired difference (unmasked − masked): {mean:.3f} ± {half:.3f} '
      f'(95% t, {len(diff) - 1} dof)')
print('no conclusion' if abs(mean) <= half else
      f'unmasked {"higher" if mean > 0 else "lower"}: the interval excludes 0')
```

All six losses lie near 5.2 nats after so short a run. The three differences
have both signs, and their interval runs from about $-0.09$ to $+0.12$ nats.
What the experiment supports is therefore a bound: at 25 million tokens the
mask changes the validation loss by about a tenth of a nat at most, if it
changes it at all. Anything smaller is beyond three seeds, and we cannot say
whether it is there. What the unmasked model does with the strangers in its
window can be measured more directly.

For a query of an unmasked model, call the attention weight that it places
on earlier tokens of *other* documents its *leak*. A softmax gives every
visible key some weight, so the leak is positive in any model whatsoever. The
useful comparison is with the share that uniform attention over all visible
keys would put there. The cell plots the leak of every block of the unmasked
model with seed 0 and draws the uniform share as a dashed line. Both are
averaged over the queries that can see at least one token of another
document, over the heads, and over those of 64 validation windows that hold
more than one document. The intervals are 95% intervals over the windows.

<a id="data-path-leak" name="data-path-leak"></a>

```python
%%tab pytorch
leak = runs.leak
axes = d2l.plot_intervals(leak.layer + 1,
                          {'unmasked, seed 0': (leak.leak, leak.lo, leak.hi)},
                          'block', 'attention mass on other documents',
                          reference=leak.uniform.iloc[0])  # uniform attention
axes.set_ylim(bottom=0)
uniform = leak.uniform.iloc[0]
below = (leak.layer[leak.hi < uniform] + 1).tolist()  # 95% interval below
run = len(below) > 1 and below == list(range(below[0], below[-1] + 1))
names = f'{below[0]}–{below[-1]}' if run else ', '.join(map(str, below))
print(f'uniform-attention share {uniform:.2f}; leak below it in '
      f'{len(below)} of {len(leak)} blocks' + (f' ({names})' if below else ''))
print('leak / uniform share, block 1 to {}: {}'.format(
    len(leak), ' '.join(f'{x:.2f}' for x in leak.leak / uniform)))
```

The uniform share is 0.67. This may look high for a corpus whose mean
document nearly fills a window. But the queries of the first document in a
window see no other document and are not counted, and for every later query
all the tokens before the start of its document belong to others. The first
block attends almost as blindly as uniform attention would and puts about
nine tenths of the uniform share on other documents. From the second block on
the leak lies clearly below the line. It falls to about a seventh of the
uniform share in block 7 and rises somewhat in the last block, which one seed
cannot explain.

It is tempting to conclude that the model, never told to keep to one
document, has learned to look away from its neighbors. The plot does not show
that. The keys of other documents are always the farther ones, and a trained
model tends to prefer near keys whatever document they belong to, so a leak
below the line may be nothing but a taste for recent text. What the plot does
show is that a softmax cannot close its eyes, and the first block hardly
tries. Even the block that leaks least gives other documents a seventh of the
uniform share, which is roughly a tenth of the attention of the queries
counted here. The mask removes all of it in one line. We have one model and
one seed, so the numbers give a direction and no more.

The data path now does what we asked of it, at under one percent of a step.
The other ninety-nine belong to the model and its optimizer, which so far we
have taken on trust.

### Summary <a id="summary" name="summary"></a>

A pretraining run should be able to say which tokens it trained on at every
step, and we obtained this by making the batch at step $t$ a function of the
token files, the seed and $t$. Windows on a fixed grid, a seeded permutation
of their indices and a count of the batches consumed give a stream that
resumes after an interruption, does not depend on the number of GPUs, and
can skip a batch by its step. Documents that are packed into one window are
kept apart by a mask that allows attention within a document only, and with
it a document's logits equal its logits alone. Rotary positions need no
restart per document for this, and a learned table does. The loss of a step
is the sum over all valid targets divided by their global count, across
micro-batches and ranks, and the mean of means differs from it by a
covariance between size and loss. Packing delivered from 1.6 to more than 4
times the useful tokens per second of padding, the document mask was nearly
free as a block mask and expensive as a dense one, and the stream took under
1% of a step. Training without the mask changed the validation loss by about
a tenth of a nat at most, which is all that three seeds at 25 million tokens
can show, and the unmasked model still put between a seventh and nine tenths
of the uniform share of its attention on other documents.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_lm_data_path-weights" name="ex_lm_data_path-weights"></a>**Token weights and sequence weights.**
    1. Show that the gradient of the token-weighted loss with respect to the
       logits of one valid target is
       $(\textrm{softmax}(\mathbf{z}) - \mathbf{e}\_y)/n$, where
       $\mathbf{e}\_y$ is the one-hot vector of the target and $n$ the number
       of valid targets of the step.
    1. A batch holds two rows, one with 1,000 valid targets and one with 10.
       A loss function averages within each row first and then over the two
       rows. By what factor does a token of the short row outweigh a token of
       the long row in the gradient? Which documents of a corpus does a model
       trained in this way fit at the expense of which others?
    1. Show that under DDP the average over the ranks of the gradients of
       `ddp_loss` is the gradient of the token-weighted loss of the step.
       Can the counts be allreduced after the backward pass instead? What
       must each rank backpropagate then, and what must happen to the
       gradient before clipping and the optimizer step?

1. <a id="ex_lm_data_path-restart" name="ex_lm_data_path-restart"></a>**Position restarts.** The proposition of this section showed that RoPE
   needs no restart of the positions, and its proof that a learned table
   does.
    1. Where does the argument fail for the sinusoidal encoding of
       [Sinusoidal Encodings](16_chapter_attention-02-positional-information.md#subsec_pos-sinusoidal), which is added to the embeddings but
       whose inner products depend on position differences?
    1. A model with a learned table is trained on packed windows of 1,024
       tokens without restarts and with the document mask. Which rows of the
       table has a document of 50 tokens at the end of a window used? What
       do you expect when this model is given a prompt of 50 tokens at
       inference?

1. <a id="ex_lm_data_path-cuts" name="ex_lm_data_path-cuts"></a>**Cut documents.**
    1. Evaluate [Eq. 21.1.1](#eq_lm_pdp_cut) at $T = 1{,}024$ for a corpus in which
       half of the documents have 100 tokens and half have 10,000. Why is the
       share of tokens in cut documents so much larger than the share of cut
       documents?
    1. Suppose that documents are fitted whole into windows and only
       documents longer than a window are cut. Derive the share of tokens in
       cut documents under this scheme.
    1. [code] Evaluate your formula on the document lengths of the training
       shard (the array `ell` of the cell that counts the cuts) for the six
       window lengths of the table and compare. Then implement first-fit
       decreasing on the lengths, with every document longer than $T$ divided
       into full windows and a remainder, and report the share of padding at
       $T = 1{,}024$ and $4{,}096$. Is a window still a function of its
       index?

1. <a id="ex_lm_data_path-restart-count" name="ex_lm_data_path-restart-count"></a>**The restart, counted.** A run over $M$ windows with batches of $G$
   crashes at step $c$ and restarts with a fresh permutation.
    1. Derive the expected number of windows among the next $u$ batches that
       the run has already seen, and its standard deviation under a binomial
       approximation. Is the 177 of the cell within two standard deviations
       of the expectation?
    1. A second restart script keeps the seed and starts again at step 0.
       For a run of 50 steps that crashed at step 40, which windows are
       repeated and which are never seen?
    1. A third script keeps the seed, draws 40 batches and discards them.
       Under which conditions does it reproduce the planned batches, and
       why is it still a fragile design once several ranks or a skipped
       batch are involved?

1. <a id="ex_lm_data_path-tiles" name="ex_lm_data_path-tiles"></a>**The tiles of a block mask.** FlexAttention skips every
   $128 \times 128$ tile of the score matrix in which the mask allows no
   pair.
    1. For a window of $T$ tokens that holds documents of equal length $m$,
       with $128 \ll m \ll T$, estimate the share of the tiles of the causal
       triangle that contain an allowed pair.
    1. [code] Build the boolean document mask of the first 64 training
       windows at $T = 4{,}096$ with `doc_ids_from_eos`, cut it into tiles
       and measure this share. Compare it with your estimate for the mean
       document length.
    1. Does your count help to explain why the `flex-mask` pipeline was as
       fast as the `packed` pipeline at this window length? What would you
       measure to make sure?

1. <a id="ex_lm_data_path-uniform" name="ex_lm_data_path-uniform"></a>**The uniform share.** The leak was compared with the share of attention
   that uniform attention puts on other documents, averaged over the queries
   that have at least one such key in view.
    1. A window holds two documents of equal length. Show that the uniform
       share tends to $\ln 2 \approx 0.69$ as the documents grow.
    1. Show that for $D$ documents of equal length it tends to the average of
       $d \ln(1 + 1/d)$ over $d = 1, \ldots, D - 1$, and evaluate it for
       $D = 4$.
    1. The measured share was 0.67 for windows of 1,024 tokens of a corpus
       whose mean document has about a thousand tokens. Why do windows that
       hold a single document not lower this number, and what do the windows
       that hold many short documents do to it?

1. <a id="ex_lm_data_path-feistel" name="ex_lm_data_path-feistel"></a>[code] **A permutation without an array.** `PackedStream` stores a
   permutation of all window indices, 8 bytes per window. For a corpus of
   four trillion tokens at $T = 4{,}096$ this is about 8 GB in every
   process.
    1. Build a keyed bijection on $\\{0, \ldots, M - 1\\}$ from a Feistel
       network on the next power of four, with a keyed hash as its round
       function, and return to the domain by cycle walking: apply the network
       again until the result is below $M$. Check that it is a bijection for
       $M = 10{,}000$ and that two separate processes compute the same order.
       Why may the round function not be Python's built-in `hash`?
    1. Replace the permutation in a copy of `PackedStream` by your bijection
       and repeat the four checks of this section. What is the state of the
       stream now?

1. <a id="ex_lm_data_path-mixture" name="ex_lm_data_path-mixture"></a>**A mixture that stays exact.** A stream is to draw every window from one
   of five sources with fixed probabilities, and the batch at step $t$ is
   still to be a function of the files, the seed and $t$. Where do you keep
   the position within each source, and how do you find it at step $t$
   without replaying the steps before it? Which of the three properties
   (resume, elasticity, skip) is the hardest to keep?
   [Section 21.4](#sec_lm_continued_pretraining) builds such a stream.

## The Reference Pretraining Run <a id="sec_lm_reference_model" name="sec_lm_reference_model"></a>

With the data path of [Section 21.1](#sec_lm_data_path) in place we can start the
job that it was built for. The job will occupy four GPUs for an evening, and
nobody will watch it. Tomorrow morning there will be a file with one row of
numbers per step, and somebody, often not the person who launched the run,
has to decide from it whether the run went well. What should the log
contain? What should each of its columns read while the run is healthy? And
what does the log show when the run is not?

The idea of this section is that the first two questions can be answered
before the run starts. The number of parameters, the arithmetic per token,
the loss at the first step, the size of an AdamW update, the largest score
that an attention head can produce: each has a value that we can work out on
paper, and each can then be checked against the run. A column that departs
from its prediction is the part of a log worth reading, and a departure has a
mechanism. The recipe itself is not new: its ingredients come from the
chapters on optimization and on transformers, and we restate each in a
clause where it is used. What is new is the run as an object of study.

The run trains the *reference model* of this chapter, a decoder with 138
million parameters. We first build the model and count what it costs. Then
we train it and read its log, its checkpoints, and a set of smaller runs
that the end of the chapter will need. Finally we raise the learning rate
until training fails, because the reference run, as we are about to see,
gives us no failure to study.

<a id="reference-model-imports" name="reference-model-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="reference-model-the-reference-pretraining-run-1" name="reference-model-the-reference-pretraining-run-1"></a>

```python
%%tab pytorch
import collections
import dataclasses
import pandas as pd
import tempfile
import time
import warnings
from torch.utils.flop_counter import FlopCounterMode
```

Before we explain anything, let us ask the finished log for the worst moment
of the run: the step whose gradient norm is largest in relation to the
median of the hundred steps before it. Should that event be mild, less than
three times the median, the cell turns to a second run that we meet near
the end of the section: the same model, trained for 500 steps at ten times
the learning rate. For that run it reports the step at which the loss lies
furthest above that of the reference run.

<a id="reference-model-opening" name="reference-model-opening"></a>

```python
%%tab pytorch
MILD, DELTA = 3, 0.3  # a mild event; a loss failure: DELTA above baseline
log = d2l.reference_run_log()
event = d2l.gradient_event(log, mild=MILD, delta=DELTA)
print(f'largest gradient event: step {event.step} (hour {event.hour:.1f}), '
      f'norm {event.ratio:.1f}× its running median'
      + (' (mild)' if event.mild else ''))
print(f'{event.source}, step {event.at}: largest attention logit '
      f'{event.max_logit:.0f} (layer {event.layer})')
change = (f'loss non-finite at step {event.nonfinite}' if event.nonfinite
          else f'loss change over the next 200 steps: {event.dloss:+.3f}')
print(f'{event.source}: {change}')
```

The worst event in 6,000 steps is a gradient norm 2.9 times its recent
median, within the first ten minutes, while the learning rate was still
warming up. Nothing else happened. A healthy run is boring, and its log
should be too.

So the cell went to the run at ten times the learning rate. There the
largest attention logit, the largest score that enters an attention softmax
anywhere in the model, reads 131, about three times the largest value that
the reference run ever logs. Now look at the third line: the mean loss of
the next 200 steps lies 1.8 nats *below* that of the steps before. A reader
of the loss curve sees a run that trains well, and so far it does. Only the
logit column shows a regime that the reference run never enters. Whether it
is harmless we ask in the last part of the section. To ask at all, we need
a log with more columns than the loss, and we need to know what each should
read.

### The Reference Model and Its Cost <a id="the-reference-model-and-its-cost" name="the-reference-model-and-its-cost"></a>

The first three predictions concern the model alone, before any data has
passed through it: its size, its arithmetic and its first loss.

#### The Configuration <a id="the-configuration" name="the-configuration"></a>

The reference model is a decoder of the kind that
[Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint) ported from a released checkpoint: pre-norm
blocks with RMSNorm, rotary positions, SwiGLU feed-forward layers, and
grouped-query attention, in which several query heads share one key head and
one value head. It has $L = 18$ blocks of width $d = 768$. Each block has
$H = 12$ query heads of width $d\_h = 64$, which share $H\_{kv} = 4$ key-value
heads, and a feed-forward layer of width $f = 2{,}048$. The vocabulary is
that of the reference tokenizer of [The Reference Tokenizer and Its Shards](24_chapter_lm-03-data.md#subsec_lm_tok_reference),
$V = 32{,}768$ tokens, and the input embedding and the output layer share one
matrix. A training window holds $T = 4{,}096$ tokens, which we abbreviate as
4K. The size is a compromise: large enough that a window of 4K tokens and
shared key-value heads make sense, and small enough that four GPUs with
24 GB each can train it in one evening.

A run is more than an architecture, and so its description has two parts in
the code. `Arch` holds the numbers above. `PretrainConfig` adds everything
else that determines a run: the batch, the schedule of the learning rate,
the settings of AdamW, and what the run logs and saves. Most of its fields
are options of the log and of the checkpoints. They can be skimmed now and
looked up when a later cell uses one.

<a id="reference-model-config" name="reference-model-config"></a>

```python
%%tab pytorch
#@save
Arch = collections.namedtuple('Arch',
                              'L d H H_kv d_h f vocab T rope_base qk_norm tie')

@dataclasses.dataclass  #@save
class PretrainConfig:
    """One pretraining run: the architecture, the batch (in sequences of
    arch.T tokens), the WSD schedule, AdamW, and what the run saves."""
    preset: str
    arch: Arch
    steps: int
    global_batch: int
    micro_batch: int
    peak_lr: float
    warmup: int
    decay: int
    final_lr: float = 0.0
    betas: tuple = (0.9, 0.95)
    eps: float = 1e-8
    wd: float = 0.1
    clip: float = 1.0           # None: log the gradient norm, never clip
    clip_from: int = None       # clip after this many updates (None: all)
    z_loss: float = 1e-4
    dtype: str = 'bf16'
    compile: bool = True
    ddp: bool = False
    probe_every: int = 50       # update RMS per module
    stats_every: int = 50       # attention logit and entropy, log Z
    val_every: int = 250
    val_tokens: int = 2 ** 21
    ckpt_steps: tuple = ()      # bf16 weights after these steps
    state_steps: tuple = ()     # full training state after these steps
    state_every: int = 0        # and every state_every steps (last two kept)
    branches: tuple = ()        # (from_step, decay_steps) after the main run
    data: str = '100m'
    data_seed: int = 0
    seed: int = 0
    out_dir: str = None

    def accum(self, world):
        """Micro-batches per step on each of world GPUs."""
        if self.global_batch % (self.micro_batch * world):
            raise ValueError(f'{self.global_batch} sequences do not split '
                             f'into {world} x {self.micro_batch}')
        return self.global_batch // (self.micro_batch * world)
```

The models and runs of this chapter are *presets*, rows in two tables, one
of shapes and one of schedules. The function `r2_config` builds the
configuration of a preset, and keyword arguments replace single fields,
which is how later cells change a learning rate or a seed.

<a id="reference-model-preset-tables" name="reference-model-preset-tables"></a>

```python
%%tab pytorch
#@save
R2_ARCHS = {  # L, d, H, H_kv, f, qk_norm, T (head width 64, V = 32,768)
    'r2': (18, 768, 12, 4, 2048, False, 4096),
    'r2_short': (18, 768, 12, 4, 2048, False, 4096),
    't1': (8, 384, 6, 2, 1024, False, 1024),
    'fp8': (8, 768, 12, 4, 2048, True, 1024),
    'ladder-25m': (8, 384, 6, 2, 1024, False, 4096),
    'ladder-54m': (10, 576, 9, 3, 1536, False, 4096),
    'ladder-88m': (10, 768, 12, 4, 2048, False, 4096)}

#@save
R2_SCHEDULES = {  # sequences per step, steps, warmup, decay, peak LR, data
    'r2': (128, 6000, 300, 900, 6e-4, '4b'),
    'r2_short': (128, 2000, 100, 300, 6e-4, '4b'),
    't1': (64, 1526, 76, 229, 1e-3, '100m'),
    'fp8': (16, 1221, 60, 183, 1e-3, '100m'),
    'ladder-25m': (64, 1920, 48, 288, 1e-3, '4b'),
    'ladder-54m': (64, 4141, 104, 621, 8e-4, '4b'),
    'ladder-88m': (64, 6721, 168, 1008, 7e-4, '4b')}

#@save
def r2_config(preset='r2', **overrides):
    """The PretrainConfig of a preset; keyword arguments replace fields."""
    L, d, H, H_kv, f, qk_norm, T = R2_ARCHS[preset]
    arch = Arch(L, d, H, H_kv, d // H, f, 32768, T, 1e4, qk_norm, True)
    B, steps, warmup, decay, lr, data = R2_SCHEDULES[preset]
    # the largest micro-batch that fits a 24 GB card (r2 at 8 does not)
    micro = 16 if T < 4096 else 4 if preset.startswith('r2') else 8
    cfg = PretrainConfig(preset, arch, steps, B, micro_batch=micro,
                         peak_lr=lr, warmup=warmup, decay=decay, data=data,
                         **d2l._preset_saves(preset))
    return dataclasses.replace(cfg, **overrides)
```

<a id="reference-model-presets" name="reference-model-presets"></a>

```python
%%tab pytorch
print(f'{"preset":>10} {"L":>3} {"d":>4} {"heads":>5} {"f":>5} {"T":>5} '
      f'{"batch tokens":>12} {"steps":>5} {"tokens":>13}')
for preset in R2_ARCHS:
    c = r2_config(preset)
    a, B = c.arch, c.global_batch * c.arch.T
    print(f'{preset:>10} {a.L:>3} {a.d:>4} {f"{a.H}/{a.H_kv}":>5} {a.f:>5} '
          f'{a.T:>5} {B:>12,} {c.steps:>5} {B * c.steps:>13,}')
```

Three kinds of rows matter in this section. The first row, `r2`, is the
reference run: 6,000 steps of 128 windows each, about 3.15 billion (3.15B)
tokens in all. Wherever a table below prints `r2`, it means the reference
model. The row `t1` is the *small preset*: a model of 8 blocks and width 384
on windows of 1,024 tokens, trained on 100 million tokens. It trains in
minutes on one GPU, so we can afford to train it many times, with several
seeds and at learning rates that ruin it. The three `ladder` rows are smaller
models on the reference window; they wait until we have read the reference
run. The rows `r2_short` and `fp8` are not used in this section.

#### Parameters <a id="parameters" name="parameters"></a>

How many parameters is that? Counting them term by term is the first
prediction of the section, and the easiest to check. In each block, the
query projection and the output projection of attention are matrices of
size $d \times Hd\_h$, and the key and value projections are
$d \times H\_{kv}d\_h$. SwiGLU has three matrices of size $d \times f$, and
each of the two RMSNorms of a block has a gain vector with $d$ entries. No
layer has a bias. The tied embedding is counted once, and the final RMSNorm
adds another $d$:

$$
N = L\left(2dHd\_h + 2dH\_{kv}d\_h + 3df + 2d\right) + Vd + d.
$$

<p align="right">(21.2.1)</p>

<a id="eq_lm_ref_params" name="eq_lm_ref_params"></a>

With the numbers of the reference model each block holds 6,292,992
parameters and the embedding 25,165,824. The cell evaluates the formula,
builds the model on PyTorch's `meta` device, which keeps shapes and
allocates no memory, and counts. The code calls the count `P`. We write $N$
and keep $P$ for the peak throughput of a GPU, as
[Section 13.1](19_chapter_computational-performance.md#sec_perf_model) does.

<a id="reference-model-param-count" name="reference-model-param-count"></a>

```python
%%tab pytorch
cfg = r2_config('r2')
L, d, H, H_kv, d_h, f, V = (cfg.arch.L, cfg.arch.d, cfg.arch.H,
                            cfg.arch.H_kv, cfg.arch.d_h, cfg.arch.f,
                            cfg.arch.vocab)
P_formula = L * (2 * d * H * d_h + 2 * d * H_kv * d_h + 3 * d * f + 2 * d
                 + 2 * d_h * cfg.arch.qk_norm) + V * d + d
with torch.device('meta'):  # shapes only, no memory
    P = sum(p.numel() for p in d2l.PackedGPT.from_arch(cfg.arch).parameters())
assert P == P_formula
D = cfg.steps * cfg.global_batch * cfg.arch.T
print(f'parameters: {P_formula:,} (formula) = {P:,} (counted)')
print(f'embedding share: {V * d / P:.1%}')
print(f'tokens per parameter: {D / P:.1f}')
```

The formula and the count agree to the last parameter. The embedding holds
18.2% of them; with the 50,257 tokens of GPT-2's vocabulary it would hold a
quarter, which is one reason why a small model is better served by a small
vocabulary. The run reads 22.7 tokens for every parameter.

#### FLOPs per Token and MFU <a id="flops-per-token-and-mfu" name="flops-per-token-and-mfu"></a>

The second prediction is the arithmetic. [Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws) counted
$6N$ floating-point operations (FLOPs) per token of training: a matrix with
$n$ weights costs $2n$ operations per token in the forward pass and $4n$ in
the backward pass. Two refinements make the count exact enough to compare
with a machine. Only matrices that multiply cost anything, so we replace $N$
by $N\_{\textrm{mm}}$, the parameters of the block matrices and of the output
layer, which leaves out the gains. And attention computes scores. For each
token and block, $H$ heads form $T$ inner products of width $d\_h$ with the
keys and then a weighted sum of $T$ values. That is $4Hd\_hT$ operations in
the forward pass and three times as many in training, so the training FLOPs
per token are

$$
F = 6N\_{\textrm{mm}} + 12LHd\_hT.
$$

<p align="right">(21.2.2)</p>

<a id="eq_lm_ref_flops" name="eq_lm_ref_flops"></a>

The embedding matrix shows that parameters and FLOPs are different things.
It enters $N$ once and $N\_{\textrm{mm}}$ once, but for different reasons. As
the input embedding it is a table lookup and costs no arithmetic. As the
output layer it is a matrix product with all $V$ rows, the single largest
product of the model.

The second term follows a convention, that of
Chowdhery (2022): it charges for the full $T \times T$ matrix of
scores, although a causal model needs only the half below the diagonal. An
implementation that skips the masked half does less work, and
`causal_half=True` counts it that way. The choice is not a detail. It
changes $F$ by more than a fifth for the reference model and by a tenth for
the small preset, and every utilization figure changes with it. We state our
convention once, the full matrix, and use the function below everywhere.

Dividing the FLOPs that a run performs per second by the most that the
hardware could perform gives the *model FLOPs utilization* (MFU):

$$
\textrm{MFU} = \frac{(\textrm{tokens per second}) \cdot F}{(\textrm{number of GPUs}) \cdot P}.
$$

Here $P$ is the peak arithmetic throughput of one GPU in the number format
of the run, the compute roof of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model). For an RTX 4090
that multiplies in bf16 it is 165 TFLOP/s. An MFU of one half says that half
of the arithmetic that the GPUs could have done went into the products that
$F$ counts.

<a id="reference-model-flops" name="reference-model-flops"></a>

```python
%%tab pytorch
#@save
def flops_per_token(arch, T=None, causal_half=False):
    """Training FLOPs per token, 6 N_mm + 12 L H d_h T, of an Arch or a
    Transformers config (divide by 3 for a forward pass). N_mm counts the
    matrix parameters (the head once more when untied); T=None leaves out
    the attention scores; causal_half halves them."""
    L, d, H, H_kv, d_h, f, V, tie = d2l._arch_fields(arch)
    N_mm = L * (2 * d * H * d_h + 2 * d * H_kv * d_h + 3 * d * f) + V * d
    N_mm += 0 if tie else V * d
    attn = 0 if T is None else 12 * L * H * d_h * T // (2 if causal_half
                                                        else 1)
    return 6 * N_mm + attn

#@save
def mfu(tokens_per_s, arch, peak_flops, n_gpus=1, *, T=None,
        causal_half=False):
    """Model FLOPs utilization: achieved training FLOP/s over the peak of
    n_gpus; T defaults to the arch's sequence length, if it has one."""
    T = T if T is not None else getattr(arch, 'T', getattr(arch, 'seq_len',
                                                           None))
    F_tok = flops_per_token(arch, T=T, causal_half=causal_half)
    return tokens_per_s * F_tok / (peak_flops * n_gpus)
```

Is the formula right? PyTorch can count the FLOPs of the operations it
executes. We run one forward and one backward pass under its counter, again
on the `meta` device, where nothing is computed.

<a id="reference-model-flops-check" name="reference-model-flops-check"></a>

```python
%%tab pytorch
T = cfg.arch.T
with torch.device('meta'):  # shapes only: no memory, no arithmetic
    model = d2l.PackedGPT.from_arch(cfg.arch)
    X = torch.randint(V, (1, T))
with FlopCounterMode(display=False) as counter:
    logits = model(X)
    F.cross_entropy(logits.flatten(0, 1).float(), X.flatten()).backward()
F_formula = flops_per_token(cfg.arch, T=T)
F_counted = counter.get_total_flops() / T
print(f'formula: {F_formula:,} FLOPs per token')
print(f'counted: {F_counted:,.0f}')
print(f'ratio: {F_counted / F_formula:.3f}')
```

The two numbers are identical, 1.51 GFLOP per token, and this is less
impressive than it looks. PyTorch's counter has formulas only for matrix
products, attention included, and it charges attention for the full square,
which is our convention. The agreement therefore says that no term of the
formula is wrong or missing among the products. It does not say that a step
costs nothing else: normalizations, the softmax and every elementwise
operation are counted by neither side. We will meet their cost shortly, as
part of the distance between the MFU we measure and 1. Note also how the two
terms compare. At a window of 4K tokens the attention scores are 45% of the
arithmetic, so the second term is no small correction to $6N$ here.

#### The Loss at Initialization <a id="the-loss-at-initialization" name="the-loss-at-initialization"></a>

The third prediction is the first number that the log will print. At
initialization the entries of the embedding matrix are independent draws
from a normal distribution with standard deviation $\sigma = 0.02$. The
final RMSNorm hands the output layer a vector $\mathbf{h}$ of unit RMS,
that is, of squared length $d$. The output logit of token $w$ is the inner
product of $\mathbf{h}$ with row $w$ of the embedding matrix, which is also
the output layer, so the logits are independent normal variables with
variance $d\sigma^2$. The loss is the logarithm of the sum of their
exponentials minus the logit of the target. The logit of the target is zero
on average, and a sum of $V$ exponentials of normal variables is close to
$V$ times their mean, $e^{d\sigma^2/2}$. Hence

$$
\ell\_0 \approx \ln V + \frac{d\sigma^2}{2} = 10.40 + 0.15 = 10.55.
$$

The first term is the loss of a uniform guess over the vocabulary. The
second says that the model starts slightly worse than uniform, because
random logits prefer some wrong tokens.

<a id="reference-model-init-loss" name="reference-model-init-loss"></a>

```python
%%tab pytorch
sigma = 0.02  # the initialization's standard deviation
predicted = math.log(V) + d * sigma ** 2 / 2
torch.manual_seed(0)
model = d2l.PackedGPT.from_arch(cfg.arch)
measured = d2l.val_loss(model, cfg, tokens=4 * T)  # four sequences
assert abs(measured - predicted) < 0.1
print(f'predicted: {predicted:.2f}')
print(f'measured: {measured:.2f}')
```

The loss measured on four windows is 10.53. This is the cheapest test in the
section. A new model whose first loss is more than a tenth of a nat away
from its prediction has a fault in its initialization or in its loss, and
one forward pass finds it.

### The Training Loop and Its Log <a id="the-training-loop-and-its-log" name="the-training-loop-and-its-log"></a>

The remaining predictions concern the run, and to check them we need the
loop that trains the model and writes the log. What the loop records is the
answer to the first of our three questions, so we build it before we read
what it wrote.

#### The Schedule and the Parameter Groups <a id="the-schedule-and-the-parameter-groups" name="the-schedule-and-the-parameter-groups"></a>

The learning rate follows the warmup-stable-decay schedule of
[Section 9.7](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler). It rises linearly over the first 300 steps, stays
at its peak of $6 \times 10^{-4}$, and falls linearly to zero over the last
900. We call the three parts *warmup*, the *stable phase* and the *decay*.
Nothing in the stable phase depends on how long the run will be, a property
that we use later to finish one run at several lengths. AdamW applies weight
decay to the matrices only; the embedding and the gains are exempt
([Parameters Exempt from Weight Decay and Optimizer State Memory](15_chapter_optimization-02-adam-and-adamw.md#subsec_adamw-what-not-to-decay)).

We use AdamW throughout and do not race it against other optimizers. Others
have done so with more care than a section could. Against a carefully tuned
AdamW, optimizers that precondition whole matrices, such as Muon
([Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon)), reach the same loss about 1.4 times faster for models
of 0.1 billion parameters, and the advantage shrinks to about 1.1 times at
1.2 billion (Wen et al., 2025). A factor of this size is welcome,
and it changes nothing in what a log should read. An exercise tries Muon on
the small preset.

<a id="reference-model-wsd" name="reference-model-wsd"></a>

```python
%%tab pytorch
#@save
def wsd_lr(step, total, warmup, decay, peak, final=0.0):
    """Warmup-stable-decay: linear warmup, constant peak, linear decay to
    final over the last decay steps."""
    if step < warmup:
        return peak * (step + 1) / warmup
    if step < total - decay:
        return peak
    return final + (peak - final) * (total - step) / decay

#@save
def param_groups(model, wd):
    """AdamW groups: weight decay on the matrices, none on embeddings,
    position tables and gains."""
    decay, rest = [], []
    for name, p in model.named_parameters():
        no_decay = p.ndim < 2 or name.split('.')[0] in ('token_emb', 'pos_emb')
        (rest if no_decay else decay).append((name, p))
    return [dict(params=[p for _, p in g], names=[n for n, _ in g],
                 weight_decay=w) for g, w in ((decay, wd), (rest, 0.0))]
```

<a id="reference-model-groups-check" name="reference-model-groups-check"></a>

```python
%%tab pytorch
groups = param_groups(model, cfg.wd)
n_t, n_p = ([len(g['params']) for g in groups],
            [sum(p.numel() for p in g['params']) for g in groups])
print(f'decayed tensors: {n_t[0]} ({n_p[0]:,} parameters); not decayed: '
      f'{n_t[1]} ({n_p[1]:,})')
steps = (0, cfg.warmup - 1, cfg.steps - cfg.decay,
         cfg.steps - cfg.decay // 2, cfg.steps - 1)
lrs = [wsd_lr(t, cfg.steps, cfg.warmup, cfg.decay, cfg.peak_lr)
       for t in steps]
print(f'lr at steps {", ".join(map(str, steps))}: '
      + ', '.join(f'{lr:.2e}' for lr in lrs))
```

The 126 matrices of the blocks, with 113 million parameters, are decayed.
The 38 other tensors, the embedding and 37 gain vectors, are not. The
learning rate reads as planned at the first step, at the end of warmup, at
the start and the middle of the decay, and at the last step.

#### One Step <a id="one-step" name="one-step"></a>

A step of the reference run does not fit on one GPU at once. Its 128 windows
are spread over four GPUs, and each GPU processes its 32 windows as eight
*micro-batches* of four, accumulating the gradients.
[Section 21.1](#sec_lm_data_path) showed what the accumulated loss must be divided
by: the number of valid targets of the whole step, over all micro-batches
and all GPUs. The gradient is then the token-weighted mean and equals that
of one large batch. The function below receives this count as `n_valid`.

Beyond the accumulation, three things in the step are worth a remark. The
loss includes the z-loss of Chowdhery (2022), a penalty of
$10^{-4}(\ln Z)^2$ on the logarithm of the normalizer
$Z = \sum\_w e^{o\_w}$ of the output softmax over the logits $o\_w$. The
penalty keeps the output logits from drifting as a whole
([Clipping Under AdamW and Operational Spike Recovery](15_chapter_optimization-03-batch-size.md#subsec_practice-spikes)), and the step returns the mean of
$\ln Z$ so that the drift can be watched. The gradient norm is recorded
*before* clipping: clipping at 1.0 rescales every gradient whose norm
exceeds 1, and the clipped norm would hide the growth that a reader of the
log is looking for. And `clip_from` can switch clipping on in the middle of
a run, which an experiment at the end of the section needs.

<a id="reference-model-step" name="reference-model-step"></a>

```python
%%tab pytorch
#@save
def pretrain_step(model, optimizer, micro_batches, cfg, n_valid, step=None):
    """One step on this rank's micro-batches; n_valid is the step's global
    count of valid targets, so the gradient is the token-weighted mean over
    every rank and micro-batch. step counts the updates before this one,
    as state_steps does, so clipping at cfg.clip starts at log step
    cfg.clip_from + 1. Returns loss, pre-clip norm, clipped and the mean
    log-partition log_z of the output softmax."""
    world, nll, lse = d2l._rank_world()[1], 0.0, 0.0
    for k, mb in enumerate(micro_batches):
        ctx = d2l.PackCtx(mb['doc_ids'], mb['pos_ids'])
        with d2l._no_sync(model, k < len(micro_batches) - 1):  # sync last
            with torch.autocast(mb['input_ids'].device.type, torch.bfloat16,
                                enabled=cfg.dtype == 'bf16'):
                H, W = model(mb['input_ids'], ctx, return_hidden=True)
                loss, _, part, part_lse = d2l.chunked_lm_loss_and_nll(
                    H, W, mb['labels'], z_loss=cfg.z_loss, return_lse=True)
            (loss * world / n_valid).backward()  # DDP averages the ranks
        nll, lse = nll + part.detach(), lse + part_lse.detach()
    on = step is None or cfg.clip_from is None or step >= cfg.clip_from
    clip = (cfg.clip if on else None) or math.inf
    params = [p for g in optimizer.param_groups for p in g['params']]
    norm = torch.nn.utils.clip_grad_norm_(params, clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    loss, log_z = d2l._all_reduce_sum(torch.stack([nll, lse])) / n_valid
    return dict(loss=loss, grad_norm=norm, clipped=norm > clip, log_z=log_z)
```

#### The Loop <a id="the-loop" name="the-loop"></a>

The loop sets the learning rate, takes the batch of the step from the
stream of [Section 21.1](#sec_lm_data_path), calls `pretrain_step` and records a
row. In that stream the batch of a step depends on the files, the seed and
the step and on nothing else, so any step of a run can be played again,
which the last part of the section does many times. Here is what the loop
records, and how often.

- Every step: the loss, the gradient norm before clipping, whether the step
  was clipped, tokens per second and the MFU.
- Every 50 steps: for each kind of module, the RMS of the update that it
  has just received.
- Every 50 steps, and every 10 in the reference run: for each block, the
  largest attention logit and the mean entropy of the attention weights,
  which is low when queries attend to few keys, together with the mean
  $\ln Z$ of the output softmax.
- Every 250 steps: the validation loss on about two million held-out
  tokens.

The attention statistics need a remark. Fast attention kernels return the
output of attention and never its scores, so the loop computes the scores
explicitly, on one training sequence per GPU. The monitor therefore sees a
sample of the batch and can miss the largest logit in it.

The loop also writes two kinds of files. A *checkpoint* holds the weights.
A full *state* holds the weights, the moments of the optimizer, the step and
the position in the data, which is everything needed to continue as if
nothing had happened. From a state, a run can be resumed, replayed, or given
a different ending. The `hooks` are functions called after every step; later
cells use them to record batches and to rescale weights. The handling of
several GPUs and of the files is in the library class `_PretrainRun`.

<a id="reference-model-pretrain" name="reference-model-pretrain"></a>

```python
%%tab pytorch
#@save
def pretrain(model, stream, cfg, val_fn=None, hooks=(), resume=None):
    """Train model on stream under cfg, then each of cfg.branches from its
    saved state; one row per step (a DataFrame). resume: a state file, or
    'auto' for the latest one in cfg.out_dir."""
    run = d2l._PretrainRun(model, stream, cfg, val_fn, resume)
    for seg in run.segments():  # the main run, then each branch
        for step in range(seg.start, seg.total):
            lr = wsd_lr(step, seg.total, cfg.warmup, seg.decay, cfg.peak_lr,
                        cfg.final_lr)
            for group in run.optimizer.param_groups:
                group['lr'] = lr
            t0 = time.perf_counter()
            batch, micro, n_valid = run.batch(step)  # this rank's part
            t1 = time.perf_counter()
            before = run.snapshot(step)  # weights before, at probe steps
            out = pretrain_step(run.model, run.optimizer, micro, cfg, n_valid,
                                step)
            row = dict(step=step + 1, tokens=(step + 1) * run.step_tokens,
                       lr=lr, **out)
            run.record(seg, row, batch, before, t1 - t0, t0)
            for hook in hooks:
                hook(step, run.raw, run.optimizer, batch, row)
            if run.stopped(row):  # a non-finite loss ends the segment
                break
    return run.finish()
```

Two properties of the loop can be checked in seconds on a toy model with
two blocks on the CPU. First, accumulation must not change the step: one
micro-batch of eight windows and four micro-batches of two should give the
same losses.

<a id="reference-model-loop-checks" name="reference-model-loop-checks"></a>

```python
%%tab pytorch
train = d2l.reference_shards('100m')
toy = d2l.Arch(L=2, d=32, H=4, H_kv=2, d_h=8, f=64, vocab=V, T=32,
               rope_base=1e4, qk_norm=False, tie=True)

def toy_run(micro, out_dir=None, hooks=(), resume=None):
    c = PretrainConfig('toy', toy, steps=40, global_batch=8, micro_batch=micro,
                       peak_lr=3e-3, warmup=4, decay=8, dtype='fp32',
                       compile=False, probe_every=0, stats_every=0,
                       val_every=0, state_steps=(20,), out_dir=out_dir)
    torch.manual_seed(0)
    model = d2l.PackedGPT.from_arch(toy, backend='sdpa')
    stream = d2l.PackedStream(train, toy.T, c.global_batch)
    return pretrain(model, stream, c, hooks=hooks, resume=resume)

full, micro4 = toy_run(8), toy_run(2)  # one micro-batch of 8, four of 2
assert (full['loss'] - micro4['loss']).abs().max() < 1e-4
print(f'accumulation 1 vs 4: max |Δ loss| = '
      f'{(full["loss"] - micro4["loss"]).abs().max():.1e}')
```

The losses of the two runs differ by $2 \times 10^{-6}$, which is rounding.
Second, a job that is killed must resume onto the same batches. The classic
silent failure here is a resumed run whose schedule starts again at step
zero. Such a run trains, its loss looks plausible, and its learning rate is
wrong until the end. The cell kills a job right after it has written its
state at step 20, starts it again, and compares it with a job that was
never interrupted.

<a id="reference-model-loop-resume" name="reference-model-loop-resume"></a>

```python
%%tab pytorch
seen = collections.defaultdict(dict)  # run: {step: its batch}
def keep(run):
    return lambda step, model, opt, batch, row: seen[run].__setitem__(
        row['step'], batch['input_ids'])

class Crash(Exception):
    pass

def crash_after_20(step, model, opt, batch, row):
    if row['step'] == 20:
        raise Crash  # the job dies after writing its step-20 state

full = toy_run(8, hooks=[keep('full')])
with tempfile.TemporaryDirectory() as job:
    try:
        toy_run(8, job, hooks=[crash_after_20])
    except Crash:
        pass
    resumed = toy_run(8, job, hooks=[keep('resumed')], resume='auto')
same = all(torch.equal(seen['full'][t], b) for t, b in seen['resumed'].items())
assert same and len(seen['resumed']) == 20
print(f'resume at step 20: batches {"identical" if same else "differ"}, '
      f'max |Δ loss| = {(full["loss"] - resumed["loss"]).abs().max():.1e}')
```

The resumed job sees the same 20 batches and, on the CPU in fp32, reports
the same losses to the last bit.

#### Three Seeds of the Small Preset <a id="subsec_lm_ref_noise" name="subsec_lm_ref_noise"></a>

Before we read the reference run we need a yardstick. When two runs end
with losses that differ by 0.02 nats, is that a difference? The answer
depends on how much two runs differ that are meant to be the same, and the
only way to find out is to train one configuration several times. We cannot
afford this for the reference model, so we do it for the small preset: three
seeds, each with its own initialization and its own order of the data.

<a id="reference-model-t1-runs" name="reference-model-t1-runs"></a>

```python
%%tab pytorch
t1 = d2l.launch_pretrain([r2_config('t1', seed=s) for s in (0, 1, 2)],
                         n_gpus=1)
t1_cfg = r2_config('t1')
print(f'{"seed":>4} {"val loss":>8} {"val bits per byte":>17} '
      f'{"tokens/s":>8} {"MFU":>5}')
finals = []
for seed, g in t1[t1['run'] == 't1'].groupby('seed'):
    stable = g[g['step'].between(t1_cfg.warmup + 1,
                                 t1_cfg.steps - t1_cfg.decay)]
    finals.append(g['val_loss'].dropna().iloc[-1])
    bpb = d2l.val_bpb(finals[-1], t1_cfg)
    print(f'{seed:>4} {finals[-1]:8.3f} {bpb:17.3f}'
          f' {stable["tok_s"].median() / 1e3:7.0f}k '
          f'{stable["mfu"].median():5.2f}')
t1_spread = max(finals) - min(finals)
print(f'spread (max − min): {t1_spread:.3f}')
```

The three runs end within 0.012 nats of each other. This *seed spread*, the
largest final loss minus the smallest, is the yardstick for the rest of the
chapter. We call a difference between two runs *resolved* when its 95%
interval excludes zero ([Paired Differences](24_chapter_lm-01-pretrained.md#subsec_lm_eval_paired)). Where we have no
interval, a difference counts only if it is several times the seed spread,
and anything less is noise.

The yardstick comes with two caveats. Three runs give a coarse estimate of
a spread. And we shall hold the reference model, which is more than five
times as large and reads thirty times as many tokens, to the spread of the
small one, for no better reason than that we cannot afford to measure its
own. This is a bold step. The comparisons that rest on it below come out at
nine times the spread and more, so they would survive a spread several
times larger.

The other columns of the table are quickly read. The third expresses the
loss in bits per byte of text, which does not depend on the tokenizer
([Section 18.4](24_chapter_lm-01-pretrained.md#sec_lm_scoring)). The last two say how fast the small model
trains: about 170,000 tokens per second, at an MFU of 0.19. Four fifths of
the arithmetic that the GPU offers goes unused. We return to this number as
soon as we have its counterpart for the reference run.

#### The Reference Run's Log <a id="the-reference-run-s-log" name="the-reference-run-s-log"></a>

Now the run itself. It trained on four RTX 4090 GPUs, with the gradients of
the four averaged at every step as in [Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise). Its
log ships with the book. The function `launch_pretrain` returns the
committed log of a run with the given configuration, as it did for the
three seeds above, and trains only on request.

<a id="reference-model-reference-run" name="reference-model-reference-run"></a>

```python
%%tab pytorch
log = d2l.launch_pretrain(r2_config('r2'), n_gpus=4)
main = log[log['run'] == log['run'].iloc[0]]
run_cfg = r2_config(main['run'].iloc[0])  # t1 while the run is pending
stable = main[main['step'].between(run_cfg.warmup + 1,
                                   run_cfg.steps - run_cfg.decay)]
q1, med, q3 = stable['mfu'].quantile([0.25, 0.5, 0.75])
hours = (main['time'].iloc[-1] - main['time'].iloc[0]
         + main['step_s'].iloc[0]) / 3600
end = main['val_loss'].dropna().iloc[-1]
last = main.filter(like='max_logit_').dropna(how='all').iloc[-1].astype(float)
gpu = main['gpu'].iloc[0].replace('NVIDIA GeForce ', '')
print(f'tokens: {main["tokens"].iloc[-1]:,} in {main["step"].iloc[-1]:,} '
      'steps')
print(f'wall clock: {hours:.1f} h on {main["world"].iloc[0]} × {gpu} '
      f'(restarts: {main["job_start"].nunique() - 1})')
print(f'MFU (stable phase, median [IQR]): {med:.2f} [{q1:.2f}, {q3:.2f}]')
print(f'final val loss: {end:.2f} (bits per byte: '
      f'{d2l.val_bpb(end, run_cfg):.3f})')
print(f'largest attention logit at the end: {last.max():.0f} '
      f'(layer {int(last.idxmax().rsplit("_", 1)[1]) + 1})')
print(f'steps clipped: {main["clipped"].mean():.0%}')
```

The run took 3.8 hours and was never restarted. It ends at a validation
loss of 3.03 nats per token, a little under one bit per byte. The log
computes this loss on two million held-out tokens. Two later cells score the
same final checkpoint on other samples of the validation set, one million
tokens and the whole set, and print 3.031 and 3.015. The third digit belongs
to the sample and not to the model.

The MFU of the run is 0.55: a little more than half of the peak arithmetic
of four GPUs went into the matrix products and attention scores that $F$
counts. Compare this with the 0.19 of the small preset. The hardware is the
same and so is the code. The model differs. A step of the small model
consists of small matrix products on short windows, which run far below the
peak of the GPU ([Section 13.1](19_chapter_computational-performance.md#sec_perf_model)), and a larger part of its time
goes to the operations that the FLOP count leaves out. MFU is a property of
a model and a machine together. Quoted for one model, it says little about
another.

Only 2% of the steps were clipped, and the largest attention logit at the
end is 28. The next cell plots the main columns of the log against the
step. The dashed lines mark the end of warmup and the start of the decay.

<a id="reference-model-dashboard" name="reference-model-dashboard"></a>

```python
%%tab pytorch
boundaries = (run_cfg.warmup, run_cfg.steps - run_cfg.decay)
d2l.plot_run_log(log, ['loss', 'grad_norm', 'rms', 'max_logit', 'mfu'],
                 marks=boundaries)
```

Read the panels from the top. The loss falls from the predicted 10.5 and
bends down once more when the decay begins. The gradient norm starts near
10, falls below 1 during warmup, stays flat through the stable phase and
falls with the learning rate in the decay. It exceeds the clipping
threshold only in the first few hundred steps, which is where the clipped
2% lie. The largest attention logit rises during warmup to a little over
40 and then settles near 30. It does not grow, and we will see later what
growth looks like. The MFU is a flat line with dips in the second half of
the stable phase that have no counterpart in any other panel: whatever
slowed those steps, it was not the model. The middle panel, the size of the
updates, deserves a subsection of its own.

#### Update Size by Module <a id="update-size-by-module" name="update-size-by-module"></a>

How large should an update be? For Adam there is a clean answer in one
extreme case. Adam divides a running mean of the gradient by the square
root of a running mean of its square. Suppose that the gradient of a
coordinate is pure noise: independent from step to step, with mean zero and
a fixed variance. The denominator is then close to the standard deviation
of the gradient. The numerator averages past gradients with weights
$(1-\beta\_1)\beta\_1^k$, and the variance of such an average is the variance
of the gradient times
$(1-\beta\_1)^2\sum\_k \beta\_1^{2k} = (1-\beta\_1)/(1+\beta\_1)$. Measured in
units of the learning rate, the update of a coordinate whose gradient is
noise therefore has the RMS

$$
\sqrt{\frac{1-\beta\_1}{1+\beta\_1}} = 0.229 \quad \textrm{for } \beta\_1 = 0.9.
$$

We call 0.229 the *noise value*. At the other extreme, a gradient that
stays the same from step to step gives an update of one learning rate
([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)). The update RMS per unit learning rate thus says how
much of a module's gradient is consistent from step to step. The loop logs
it for every kind of module, as the median over the blocks and with the
weight decay taken out. The cell below compares the stable phase with the
decay in two units: per unit learning rate, and *absolute*, which means
multiplied by the learning rate of the phase.

<a id="reference-model-update-size-by-module-1" name="reference-model-update-size-by-module-1"></a>

```python
%%tab pytorch
#@save
def update_rms_by_phase(log, cfg, stable_from):
    """Medians per module kind of the logged update RMS (columns rms_<kind>,
    in units of the learning rate) over the stable phase (steps stable_from
    to the decay's start) and the decay; abs_<phase> multiplies them by the
    phase's median learning rate: the size of the update itself."""
    run = log.set_index('step')
    rms = run.filter(like='rms_').dropna(how='all')
    decay_from = cfg.steps - cfg.decay
    out = {}
    for phase, rows in (('stable', rms.loc[stable_from:decay_from]),
                        ('decay', rms.loc[decay_from + 1:])):
        assert len(rows), f'the {phase} phase has no probe steps'
        out[phase] = rows.median()
        out[f'abs_{phase}'] = out[phase] * run.loc[rows.index, 'lr'].median()
    return pd.DataFrame(out).rename(lambda c: c.removeprefix('rms_'))
```

<a id="reference-model-update-rms" name="reference-model-update-rms"></a>

```python
%%tab pytorch
beta1 = run_cfg.betas[0]
noise_floor = math.sqrt((1 - beta1) / (1 + beta1))
STABLE_FROM = run_cfg.steps // 6  # r2: step 1,000, past warmup's transient
MODULES = ['W_q', 'W_k', 'W_v', 'W_o', 'W_g', 'W_1', 'W_2', 'token_emb',
           'norm']
rms = update_rms_by_phase(main, run_cfg, STABLE_FROM).loc[MODULES]
per_lr = rms['decay'] / rms['stable']
absolute = rms['abs_decay'] / rms['abs_stable']
assert (absolute < 1).all(), 'an update grew in the decay'
print(f'update RMS per unit learning rate ({run_cfg.preset} run); '
      'absolute: times the median lr')
print(f'{"module":>9} {"stable":>7} {"decay":>7} '
      f'{f"stable ÷ {noise_floor:.3f}":>15} '
      f'{"decay ÷ stable: per lr":>23} {"absolute":>9}')
for m in MODULES:
    print(f'{m:>9} {rms.at[m, "stable"]:7.3f} {rms.at[m, "decay"]:7.3f} '
          f'{rms.at[m, "stable"] / noise_floor:15.2f} {per_lr[m]:23.2f} '
          f'{absolute[m]:9.2f}')
```

Take the stable phase first, the third column of numbers. Every module sits
a little below the noise value, between 0.83 and 0.94 of it, with one
exception: the value projection `W_v` at 0.73, whose line is still rising
in the plot above. Our model cannot produce a ratio below one, since a
consistent part of the gradient only adds to the update. Which of its
assumptions fails? One candidate is independence. If successive gradients
of a coordinate tend to point in opposite directions, as they do when a
step overshoots along a steep direction, they cancel in the running mean
and the update falls below the noise value. We have not measured this
correlation and leave the shortfall open; an exercise works out how large
it would have to be. The main reading is firm all the same. At a batch of
half a million tokens, the gradient that AdamW sees in each coordinate is
almost entirely noise, and the model trains anyway, on the small consistent
part accumulated over thousands of steps. An update size near 0.23 is what
an optimizer working as designed shows. A value far from it, in either
direction, is the departure to explain.

The decay needs both units, and they say different things. Per unit
learning rate the update rises slightly in the decay, by 2 to 19%, and
stays close to the noise value. The update itself is this number times the
learning rate. Since the learning rate of the decay is about half the peak
on average, the absolute update halves, as the last column shows. The run
slows down in the decay because we slow it down. Its gradients look much as
they did before.

One row must not be read like the others. The RMS of the embedding
averages over all rows of the matrix, including the rows of tokens that do
not occur in the batch of the step. Those rows receive no gradient and move
only by what is left in the running means, so the ratio of the embedding
does not compare noise with signal.

#### Epsilon Headroom <a id="epsilon-headroom" name="epsilon-headroom"></a>

Adam's denominator is not quite the root of the second moment. It is
$\sqrt{\hat v} + \epsilon$, with $\hat v$ the running mean of the squared
gradient and $\epsilon = 10^{-8}$, a constant that prevents a division by
zero and that nobody thinks about. Should we? If $\sqrt{\hat v}$ came down
to the size of $\epsilon$ in many coordinates, their updates would shrink,
and nothing in the loss curve would announce it. At scale this has
happened. Molybog et al. (2023) link loss spikes in models
of 7 to 546 billion parameters to layers whose gradients have fallen to the
size of $\epsilon$. Wortsman et al. (2024) find the gradient RMS
of their largest models near $10^{-8}$ and the updates shrinking with it.
OLMo 2 lowered an $\epsilon$ of $10^{-5}$, the default of some code bases,
to $10^{-8}$ and saw its gradient norm settle sooner (OLMo, 2025).

The check costs one pass over a saved state of the optimizer: read
$\sqrt{\hat v}$ of every coordinate and ask how far above $\epsilon$ it
lies. We do this for two states, the small preset at the end of its stable
phase and the reference run at the start of its decay. Then we test the
mechanism with one more run of the small preset, whose $\epsilon$ is set to
the median $\sqrt{\hat v}$ of its matrices, $5 \times 10^{-5}$, a value
fixed before the run.

<a id="reference-model-epsilon-headroom" name="reference-model-epsilon-headroom"></a>

```python
%%tab pytorch
PAIR_LR = 1e-3  # t1's peak rate; the T1 grid's clip cell at it is eps 1e-8
headroom = d2l.adam_eps_headroom(PAIR_LR)
if len(headroom.pair):  # the new eps: the t1 matrices' median, 1 digit
    assert headroom.eps == float(f'{headroom.matrix_median:.0e}')
    sci = lambda x: f'{x:.0e}'.replace('e-0', 'e-')
    print(f'{"model":>5} {"group":>9} {"median sqrt(v)":>14} '
          f'{"below 1e-5":>10} {"below 1e-7":>10}')
    for r in headroom.readout.itertuples():
        print(f'{r.model:>5} {r.group:>9} {r.median:14.1e} '
              f'{r.below_hi:10.2%} {r.below_lo:10.2%}')
    pair = headroom.pair
    base = pair[pair['eps'] == d2l.EPS_BASE].set_index('seed')
    new = pair[pair['eps'] == headroom.eps].iloc[0]
    print(f't1 pair at lr {sci(PAIR_LR)}: eps {sci(d2l.EPS_BASE)} → val '
          f'{base.at[0, "val_loss"]:.3f} (seed 1: '
          f'{base.at[1, "val_loss"]:.3f}), update RMS ÷ lr '
          f'{base.at[0, "update_rms"]:.3f}')
    print(f'{"":19} eps {sci(new["eps"])} → val {new["val_loss"]:.3f}, '
          f'update RMS ÷ lr {new["update_rms"]:.3f}')
```

Start with the medians. They lie between $2 \times 10^{-5}$ and $10^{-4}$
in the small model (`t1`) and between $5 \times 10^{-6}$ and
$2 \times 10^{-5}$ in the reference model (`r2`), hundreds to thousands of
times above $10^{-8}$. Only the embedding has coordinates below $10^{-7}$,
fewer than 1% of them, which are rows of rare tokens. The default is safe
for both models. An $\epsilon$ of $10^{-5}$ would not have been: most
coordinates of the reference model's matrices lie below it.

The last two lines are the test. The run with the default $\epsilon$ is the
small preset with gradient clipping, taken from a grid of runs that we meet
in the last part of the section. Its two seeds end at 4.07, within the
range of the three seeds above. With $\epsilon$ at the median, the update
per unit learning rate halves, from 0.19 to 0.10, and the validation loss
rises by 0.15 nats, more than ten times the seed spread. This is a large
effect produced on purpose, with an $\epsilon$ five thousand times the
default. It shows the mechanism and is not a tuning result: $\epsilon$ is a
brake on the coordinates whose gradients are small.

The medians of the reference model are several times lower than those of
the small model, so its margin is smaller. We cannot read a law of model
size from two states that also differ in the length of training and in the
phase of the schedule. What we can take away is the readout. For a model or
a batch much larger than anything in this chapter, look at
$\sqrt{\hat v}$ before trusting $10^{-8}$.

#### Alarms on a Quiet Run <a id="alarms-on-a-quiet-run" name="alarms-on-a-quiet-run"></a>

The log has several columns that could warn of trouble: the gradient norm,
the largest attention logit, the loss itself. Which of them warns first is
a question for a run in trouble, and we take it up in
[Instabilities](#subsec_lm_ref_instabilities). A quiet run can answer a more modest
question, and it should be answered first: how often does an alarm ring
when nothing is wrong?

An alarm needs a definition of "moves" that treats every series alike. Ours
compares a series with its own recent trend. A straight line is fitted to
the 200 steps before a chosen step. The series has *moved* when its mean
over 20 steps leaves the prediction of that line by more than three
standard errors, at some point in the 200 steps that follow. Because the
reference is a line, a curve that keeps falling at its old rate does not
count as moving. (The function works on medians over blocks of ten steps,
the interval at which the logit is logged.)

<a id="reference-model-lead-lag" name="reference-model-lead-lag"></a>

```python
%%tab pytorch
#@save
def moved(x, at, before=200, window=20, horizon=200, k=3, grid=10):
    """Steps after `at` until x moves (None within `horizon`): on blocks of
    `grid` steps (medians), the mean residual over `window` steps from the
    line fitted to the `before` steps before `at` leaves k standard errors
    of that line's prediction (residual scatter plus extrapolation)."""
    x = x.dropna()
    b = x.groupby((x.index - at) // grid).median()  # block j: at + grid * j
    ref, after = b.loc[-(before // grid):-1], b.loc[0:horizon // grid - 1]
    j, i = ref.index.to_numpy(float), after.index.to_numpy(float)
    line = np.polyfit(j, ref.to_numpy(), 1)
    s2 = ((ref - np.polyval(line, j)) ** 2).sum() / (len(j) - 2)
    w = max(1, window // grid)
    resid = (after - np.polyval(line, i)).rolling(w).mean()
    mid = pd.Series(i, after.index).rolling(w).mean() - j.mean()
    se = np.sqrt(s2 * (1 / w + 1 / len(j)
                       + mid ** 2 / ((j - j.mean()) ** 2).sum()))
    out = resid[resid.abs() > k * se]
    return int(grid * (out.index[0] + 1)) if len(out) else None
```

We apply the test at the three steps of the run where something could have
happened: the two boundaries of the schedule and the gradient event of the
opening. As a control we apply it at 20 evenly spaced steps of the stable
phase at which nothing happens.

<a id="reference-model-lead-lag-table" name="reference-model-lead-lag-table"></a>

```python
%%tab pytorch
run = main.set_index('step')
series = {'grad norm': run['grad_norm'],
          'largest logit': run.filter(like='max_logit_').max(axis=1),
          'loss': run['loss']}
grid = max(int(np.median(np.diff(x.dropna().index)))  # the coarsest
           for x in series.values())                  # sampling, for all
decay_from = run_cfg.steps - run_cfg.decay
events = {'end of warmup': run_cfg.warmup, 'start of decay': decay_from,
          'gradient event' + (' (mild)' if event.mild else ''): event.step}
null = np.linspace(STABLE_FROM + 200, decay_from - 200, 20).round()
print(f'steps until each series moves ({run_cfg.preset} run)')
print(f'{"event":>23} ' + ' '.join(f'{k:>13}' for k in series))
for name, at in events.items():
    if at - 200 < STABLE_FROM:  # the line would extrapolate warmup's ramp
        print(f'{name:>23} {"(reference in warmup: not read)":>41}')
        continue
    lags = ['—' if m is None else f'+{m}'
            for m in (moved(x, at, grid=grid) for x in series.values())]
    print(f'{name:>23} ' + ' '.join(f'{m:>13}' for m in lags))
cells = []
for x in series.values():  # how often, and how late, each fires at random
    lags = [m for m in (moved(x, int(t), grid=grid) for t in null)
            if m is not None]
    cells.append(f'{len(lags)}/{len(null)}'
                 + (f', +{np.median(lags):.0f}' if lags else ''))
print(f'{"20 stable steps (null)":>23} '
      + ' '.join(f'{c:>13}' for c in cells))
```

Two of the three events lie in or next to warmup, where every series is
bending and a straight line is no reference, so the cell declines to read
them. At the start of the decay no series moves within 200 steps: the
learning rate falls gradually, and so does everything else. The last row is
the number we came for. At steps where nothing happens each series rings
once in 20 tries, about as often as the same test rings on white noise. A
reader who applies such a test to three columns every few hundred steps
will therefore see it ring during a healthy run, and should know this
before believing it during a doubtful one. About the order of the columns
the table says nothing, since this run had nothing to warn of. To learn
which monitor reacts to trouble we shall have to make trouble.

### Checkpoints and the Ladder <a id="checkpoints-and-the-ladder" name="checkpoints-and-the-ladder"></a>

The log says whether the run trained as predicted. It cannot say what the
run produced. For that we turn to the weights and states that the run saved
on its way: we score them, compare neighbours, and use the saved states to
obtain further finished runs at little cost.

#### Checkpoint Scores <a id="checkpoint-scores" name="checkpoint-scores"></a>

The loss is what we can optimize, not what we want from a language model.
Eleven checkpoints of the run were therefore scored twice: on the
validation loss, also expressed in bits per byte, and on five
multiple-choice tasks with all their items, using the evaluation suite of
[Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites). The tasks ask for the plausible continuation
of a short scene (HellaSwag), answers to school science questions (ARC-Easy
and SciQ), everyday physical reasoning (PIQA) and the referent of a pronoun
(Winogrande). They were chosen because a model of this size can be above
chance on them. On harder tasks such as ARC-Challenge or MMLU a model with
138 million parameters would sit near chance from the first checkpoint to
the last, and a column of 25% teaches nothing.

<a id="reference-model-checkpoint-evals" name="reference-model-checkpoint-evals"></a>

```python
%%tab pytorch
STEPS = (500, 1000, 2000, 3000, 4000, 4500, 4800, 5100, 5400, 5700, 6000)
SUITE = ('hellaswag', 'arc_easy', 'piqa', 'sciq', 'winogrande')
ev = d2l.reference_evals(STEPS, tasks=SUITE)
d2l.plot(ev.table['bpb'], ev.table[list(SUITE)].mean(axis=1),
         'validation bits per byte', 'suite mean accuracy', fmts=('o',))
print(f'{"step":>6} {"val loss":>8} {"BPB":>6} '
      + ' '.join(f'{t:>10}' for t in SUITE))
for _, r in ev.table.iterrows():
    print(f'{r["step"]:>6.0f} {r["val_loss"]:8.3f} {r["bpb"]:6.3f} '
          + ' '.join(f'{r[t]:10.3f}' for t in SUITE))
print(f'{"chance":>6} {"":>8} {"":>6} '
      + ' '.join(f'{ev.chance[t]:10.3f}' for t in SUITE))
```

Every column but the last improves with training. HellaSwag rises from 26%
to 31% against a chance level of 25%, ARC-Easy from 34% to 46%, SciQ from
40% to 69%. Winogrande never moves more than four points from 50%, its
chance level, so its column is noise, and we say so instead of reading it.
The plot sets the mean accuracy against the bits per byte. The eleven
points lie close to one curve, with a scatter of about half a point: on
this suite and at this size, a lower validation loss is a better model.
This is convenient and it is not guaranteed, which is why the plot is worth
making for every new run.

The last rows show what the decay does. Between step 5,100, where the
decay begins, and step 6,000 the validation loss falls by 0.11 nats, as
much as in the 2,100 steps before. This is nine times the seed spread of
the small preset.

#### Adjacent Checkpoints <a id="adjacent-checkpoints" name="adjacent-checkpoints"></a>

Is the checkpoint at step 6,000 better on the suite than the one at step
5,700? Their accuracies differ by fractions of a point, and each is
measured on a finite set of items. Both checkpoints answer the same items,
so the right tool is the paired bootstrap of
[Paired Differences](24_chapter_lm-01-pretrained.md#subsec_lm_eval_paired), which resamples items and looks at the
difference of the two scores on each resample.

<a id="reference-model-adjacent" name="reference-model-adjacent"></a>

```python
%%tab pytorch
items = ev.items.sort_values(['task', 'item_id'])
n_items = items[items['step'] == STEPS[-1]].groupby('task').size()

def suite_scores(step):
    """Per-item scores weighted so that their mean is the suite mean."""
    it = items[items['step'] == step]
    w = len(it) / (len(SUITE) * it['task'].map(n_items))
    return (it['score'] * w).to_numpy()

print(f'{"pair":>12} {"Δ accuracy":>10} {"95% CI":>16} {"resolved?":>13}')
for a, b in ((5100, 6000), (5700, 6000), (4000, 5100)):
    r = d2l.paired_bootstrap(suite_scores(b), suite_scores(a))
    lo, hi = r.ci
    resolved = 'yes' if lo > 0 or hi < 0 else 'not resolved'
    print(f'{f"{a} → {b}":>12} {100 * r.mean:+9.1f}p {100 * lo:+7.1f} to '
          f'{100 * hi:+.1f} {resolved:>13}')
```

The decay as a whole is resolved. From step 5,100 to step 6,000 the suite
gains 0.9 points, with an interval from 0.2 to 1.6, and the stretch from
4,000 to 5,100 is resolved as well. The last 300 steps are not: 0.2 points,
with an interval that contains zero. The loss says that those steps helped,
and this suite cannot confirm it. Differences of about a point are at the
limit of what five tasks can see. Readers who compare two checkpoints of
their own run should expect the same.

#### Per-Domain Bits per Byte <a id="per-domain-bits-per-byte" name="per-domain-bits-per-byte"></a>

One validation loss averages over many kinds of text. The next plot splits
it. The validation documents of the training corpus are web pages, and we
group them by the kind of site they came from: Wikipedia, universities
(`edu`), government (`gov`), other sites under `.org`, and the rest. One
text is added that is not from the corpus at all: held-out sections of this
book, the collection that [The Book as a Corpus](24_chapter_lm-02-encoders.md#subsec_lm_book_corpus) assembled.

<a id="reference-model-domains" name="reference-model-domains"></a>

```python
%%tab pytorch
domains = ev.domains.pivot(index='step', columns='domain', values='bpb')
d2l.plot(domains.index.to_numpy(), domains.to_numpy().T, 'step',
         'bits per byte', legend=list(domains), figsize=(5, 3))
```

The five groups of web text lie close together, near one bit per byte at
the end, and improve in parallel, the decay included. Government pages are
the easiest of the five and Wikipedia is the hardest. The book costs about
1.7 bits per byte. It improves throughout as well, but a textbook full of
formulas and code is unlike the training data and remains much harder to
predict. The validation loss describes the model on text like its training
data, and one number for "the" loss of a model hides this.

#### The Branch Point, Averaging and Selection Bias <a id="the-branch-point-averaging-and-selection-bias" name="the-branch-point-averaging-and-selection-bias"></a>

We now use the property of the stable phase noted earlier. At step 5,100
the run wrote a full state. Up to that step nothing in the run depended on
its total length, so this state is a *branch point*: a decay of any length
can be started from it without repeating the 5,100 steps before
([Branching Off the Plateau](15_chapter_optimization-02-adam-and-adamw.md#subsec_scheduler-branching)). The run kept two earlier branch
points as well, at steps 1,275 and 2,550. They will give us shorter
finished runs at the cost of their decays alone.

Is the decay necessary, though? It removes the noise that the last updates
at a high learning rate leave in the weights, and there is a more direct
way to do that: average the weights of several checkpoints of the stable
phase ([Weight Averaging (EMA)](15_chapter_optimization-03-batch-size.md#subsec_practice-weight-averaging)). Let us compare the two.

<a id="reference-model-averaging" name="reference-model-averaging"></a>

```python
%%tab pytorch
AVERAGED, VAL_TOKENS = (4000, 4500, 4800, 5100), 2 ** 20
models = d2l.load_reference_models(AVERAGED + (6000,), dtype=torch.float32)
states = [models[t].state_dict() for t in AVERAGED]
average = models[AVERAGED[0]]  # its weights become the average
average.load_state_dict({k: sum(st[k] for st in states) / len(states)
                         for k in states[0]})
loss = {t: d2l.val_loss(m, run_cfg, VAL_TOKENS) for t, m in (
    ('average', average), (5100, models[5100]), (6000, models[6000]))}
print(f'average of four stable checkpoints: {loss["average"]:.3f} '
      f'(s5100: {loss[5100]:.3f}; s6000 after decay: {loss[6000]:.3f})')
```

Averaging four checkpoints of the stable phase lowers the loss from 3.14 to
3.08 without a single further step. The decay reaches 3.03. Averaging thus
recovers about half of what the decay gives. It is a good way to evaluate a
run that is still in its stable phase, and no replacement for finishing it.

A last warning concerns the choice of a checkpoint. If we pick the best of
eleven checkpoints by its score on the suite and then report that score, we
report the maximum of eleven noisy numbers, which is biased upward. To
measure the bias we split the items into two random halves, choose the best
checkpoint on one half and score it on the other, and repeat this 200
times.

<a id="reference-model-selection-bias" name="reference-model-selection-bias"></a>

```python
%%tab pytorch
scores = items.pivot_table(index=['task', 'item_id'], columns='step',
                           values='score')
task = scores.index.get_level_values('task')
rng, gains, last = np.random.default_rng(0), [], STEPS[-1]
for _ in range(200):  # choose on one half of the items, re-score the other
    half = rng.random(len(scores)) < 0.5
    pick = scores[half].groupby(task[half]).mean().mean()
    other = scores[~half].groupby(task[~half]).mean().mean()
    best = pick.idxmax()
    gains.append((pick[best] - pick[last], other[best] - other[last]))
chosen, held = 100 * np.array(gains).T
print(f'best-of-11 on half the items: {chosen.mean():+.1f} points; on the '
      f'other half: {held.mean():+.1f} (bias {(chosen - held).mean():.1f} '
      f'± {(chosen - held).std():.1f} points)')
```

The bias is 0.1 points with a spread of 0.3: none that we can measure. The
table of scores shows why. The checkpoints improve steadily, the best one
is almost always the last, and choosing it is hardly a choice. Selection
bias needs candidates that are nearly tied. It will appear on the day we
compare eleven runs that differ in a hyperparameter of little effect, and
that is the day to hold out items.

#### The Ladder <a id="subsec_lm_ref_ladder" name="subsec_lm_ref_ladder"></a>

One run gives one point: a model of one size, trained on one number of
tokens, with one final loss. To say how the loss depends on size and on
data we need more points, and branch points make them affordable. The
*ladder* consists of three smaller models of 25, 54 and 88 million
parameters, trained with the same recipe at half the batch. Each is trained
on about 20 tokens per parameter, and two decays branched from its stable
phase finish it at about 10 and 5 tokens per parameter as well. The two
early branch points of the reference run do the same for the reference
model. This gives twelve finished points from four runs and eight short
decays.

<a id="reference-model-ladder" name="reference-model-ladder"></a>

```python
%%tab pytorch
LADDER = ('ladder-25m', 'ladder-54m', 'ladder-88m')
ladder = d2l.launch_pretrain([r2_config(p) for p in LADDER], n_gpus=4)
pts = d2l.ladder_evals(ladder, log, tasks=SUITE)
d2l.plot_ladder_runs(ladder, log)
```

The lines are the validation losses of the four runs against the tokens
read, and the dots are the branched endings. Two things can be read before
any number. At equal tokens a larger model is not always ahead. Early on,
the reference model is behind all three smaller ones (its warmup alone
lasts 157 million tokens), and it is ahead of them only from roughly 600
million tokens on. And every line ends with a bend downward, the decay. A
loss taken from the stable phase must therefore never be compared with the
loss of a finished run.

<a id="reference-model-ladder-table" name="reference-model-ladder-table"></a>

```python
%%tab pytorch
done = pts.points[pts.points['finished'].astype(bool)]
print(f'{"size":>11} {"P":>11}   val loss (tokens per parameter)')
for size, g in done.sort_values(['P', 'tokens']).groupby('size', sort=False):
    print(f'{size:>11} {int(g["P"].iloc[0]):>11,} ' + ' '.join(
        f'{v:6.3f} ({n:4.1f})' for v, n in zip(g['val_loss'],
                                               g['tokens_per_param'])))
```

Read the table along a row and down a column. Along a row, doubling the
tokens lowers the loss by 0.15 to 0.6 nats. Down a column, each step in
size lowers it by at least 0.13 nats, which is more than ten times the seed
spread. The twelve points are ordered by size and by budget beyond doubt.
The points of the reference model lie at slightly more tokens per parameter
than the others, as the table states, and its last entry, 3.015, is the
final checkpoint scored on the whole validation set. What the twelve points
say about the best way to divide a budget between parameters and tokens is
a question for a fit, and [Section 21.6](#sec_lm_budgets) carries it out.

### Instabilities <a id="subsec_lm_ref_instabilities" name="subsec_lm_ref_instabilities"></a>

So far every column has read as predicted, and the last question of the
opening is still open: what does a log show when the run is not healthy? To
see a departure we must produce one. A well-documented failure of a
transformer at a high learning rate begins in the scores of attention
(Wortsman et al., 2024). (The other instability that these
authors describe, a drift of the output logits, is what the z-loss
addresses.) We first show on paper why the scores of attention can grow,
then list the remedies, and then make runs fail on purpose. A second kind
of failure, a single bad batch, comes last.

#### The Logit Bound and the Conservation Law <a id="the-logit-bound-and-the-conservation-law" name="the-logit-bound-and-the-conservation-law"></a>

An *attention logit* is a score that enters the softmax of attention. For a
query at position $i$ and a key at position $j$ of one head it is

$$
s\_{ij} = \frac{\mathbf{x}\_i \mathbf{W}\_Q \mathbf{W}\_K^\top \mathbf{x}\_j^\top}{\sqrt{d\_h}},
$$

where the row vectors $\mathbf{x}\_i$ and $\mathbf{x}\_j$ are the normalized
inputs of the block and $\mathbf{W}\_Q, \mathbf{W}\_K \in \mathbb{R}^{d \times d\_h}$
project them to the head. (Rotary positions rotate queries and keys and
change no length, so we leave them out.) How large can $s\_{ij}$ become?
RMSNorm gives every input a length of at most $g\sqrt{d}$, where $g$ is the
largest entry of its gain. A matrix stretches a vector by at most its
largest singular value, the spectral norm $\\|\mathbf{W}\\|\_2$. The
Cauchy–Schwarz inequality then gives

$$
|s\_{ij}| \le \frac{g^2 d\\, \\|\mathbf{W}\_Q\\|\_2\\, \\|\mathbf{W}\_K\\|\_2}{\sqrt{d\_h}}.
$$

<p align="right">(21.2.3)</p>

<a id="eq_lm_ref_logit_bound" name="eq_lm_ref_logit_bound"></a>

Nothing in the architecture limits an attention logit, then, except the
size of two weight matrices, and the limit grows with their product. Take a
small example: for a width of 256, a head of width 64, unit gains and
spectral norms of 4 and 5, the bound is $256 \cdot 20 / 8 = 640$. (At the
width of the reference model, 768, the same norms would allow 1,920.) A
softmax turns a difference of 640 between two logits into a ratio of
$e^{640}$ between two weights. Long before that, the head attends to a
single key.

QK-norm ([Query--Key Normalization (QK-Norm)](17_chapter_transformers-01-the-transformer-block.md#subsec_qk-norm)) removes the dependence on the weights.
It normalizes every query and every key to unit RMS and multiplies them by
learned gains $\mathbf{g}\_q$ and $\mathbf{g}\_k$, so that
$|s\_{ij}| \le \sqrt{d\_h}\\,\\|\mathbf{g}\_q\\|\_\infty \\|\mathbf{g}\_k\\|\_\infty$
however large the projections become. The cell samples $10^5$ pairs of
random inputs for both cases. For QK-norm it also multiplies the inputs by
1,000.

<a id="reference-model-logit-bound" name="reference-model-logit-bound"></a>

```python
%%tab pytorch
d_x, d_k, n = 256, 64, 10 ** 5  # width, head dimension, samples
torch.manual_seed(0)

def with_norm(W, s):  # W rescaled to spectral norm s
    return W * s / torch.linalg.matrix_norm(W, ord=2)

def unit_rms(v):
    return v / v.pow(2).mean(-1, keepdim=True).sqrt()

W_Q, W_K = with_norm(torch.randn(d_k, d_x), 4), with_norm(
    torch.randn(d_k, d_x), 5)
x_i, x_j = unit_rms(torch.randn(2, n, d_x))  # RMSNorm outputs, gain 1
score = ((x_i @ W_Q.T) * (x_j @ W_K.T)).sum(-1) / math.sqrt(d_k)
bound = d_x * 4 * 5 / math.sqrt(d_k)
g_q, g_k = 1 + torch.rand(d_k), 1 + torch.rand(d_k)  # QK-norm gains
q, k = g_q * unit_rms(1e3 * x_i @ W_Q.T), g_k * unit_rms(1e3 * x_j @ W_K.T)
score_n = (q * k).sum(-1) / math.sqrt(d_k)
bound_n = math.sqrt(d_k) * g_q.max() * g_k.max()
assert score.abs().max() <= bound and score_n.abs().max() <= bound_n
print(f'largest |s| over 1e5 samples: {score.abs().max():.1f} (bound '
      f'{bound:.0f})')
print(f'with QK-norm, inputs scaled by 1e3: largest |s| '
      f'{score_n.abs().max():.1f} (bound √d_h‖g_q‖∞‖g_k‖∞ = {bound_n:.1f})')
```

Both bounds hold, and neither is close. Random inputs reach 42 where 640 is
allowed. The bound is attained only when a query lies along the direction
that $\mathbf{W}\_Q$ stretches most, a key along the corresponding direction
of $\mathbf{W}\_K$, and the two projections are parallel. Random vectors do
none of this. Training can do all of it, and it is rewarded for doing so
whenever a head gains from attending sharply. The bound says what the
weights permit. Why should the weights grow?

Consider the smallest case: one query weight $a$ and one key weight $b$,
so that the logit for unit inputs is $s = ab$. Let
$G = \partial\ell/\partial s$ be the derivative of the loss with respect to
the logit. Gradient descent with a very small step, called *gradient flow*,
changes the two weights at the rates $\dot a = -Gb$ and $\dot b = -Ga$,
where a dot denotes the rate of change. The squares $a^2$ and $b^2$ then
both change at the rate $-2Gab$, so their difference $a^2 - b^2$ never
changes: the two weights can only grow together. The logit itself changes
at the rate

$$
\dot s = \dot a\\, b + a\\, \dot b = -G\\,(a^2 + b^2), \qquad a^2 + b^2 \ge 2|s|.
$$

As long as the loss asks for a larger logit, the logit grows at a rate at
least proportional to its own size. The larger it already is, the faster
the same gradient moves it. This is a positive feedback, and it is built
into every product of two trained matrices.

For matrices the same computation goes through with transposes. Write
$\mathbf{M} = \mathbf{W}\_Q\mathbf{W}\_K^\top$ for the product on which the
logits depend and $\mathbf{G} = \partial\ell/\partial\mathbf{M}$. Then
$\dot{\mathbf{W}}\_Q = -\mathbf{G}\mathbf{W}\_K$ and
$\dot{\mathbf{W}}\_K = -\mathbf{G}^\top\mathbf{W}\_Q$, and

$$
\mathbf{W}\_Q^\top\mathbf{W}\_Q - \mathbf{W}\_K^\top\mathbf{W}\_K = \textrm{const},
\qquad
\dot{\mathbf{M}} = -\mathbf{G}\\,\mathbf{W}\_K\mathbf{W}\_K^\top - \mathbf{W}\_Q\mathbf{W}\_Q^\top\\,\mathbf{G}.
$$

<p align="right">(21.2.4)</p>

<a id="eq_lm_ref_conservation" name="eq_lm_ref_conservation"></a>

The first equation is a conservation law: whatever training does to the
size of the query projection, it does to the key projection too. The second
is the feedback: the product moves at a rate set by
$\mathbf{W}\_Q\mathbf{W}\_Q^\top$ and $\mathbf{W}\_K\mathbf{W}\_K^\top$, which
grow as the product grows. The derivation assumes plain gradient descent
with a small step and no weight decay, and we should say what survives
without these assumptions. Under AdamW the difference is no longer
conserved exactly, and weight decay pulls both matrices back. The feedback
remains: the logit is a product of two trained matrices, and the rate at
which it moves grows with their size. The cell checks the conservation law
on a small bilinear model, trained by gradient descent for 20,000 steps.

<a id="reference-model-conservation" name="reference-model-conservation"></a>

```python
%%tab pytorch
m, w, r, eta = 64, 16, 4, 1e-4  # samples, width, rank, step size
X = torch.randn(m, w, dtype=torch.float64) / math.sqrt(w)
target = torch.randn(m, m, dtype=torch.float64)
A, B = 0.3 * torch.randn(2, w, r, dtype=torch.float64)  # W_Q, W_K
C0, G0 = A.T @ A - B.T @ B, A.T @ A
for _ in range(20_000):  # gradient descent on 1/2 ||X A B^T X^T - target||^2
    grad = X.T @ (X @ A @ B.T @ X.T - target) @ X  # dL/dM, M = A B^T
    A, B = A - eta * grad @ B, B - eta * grad.T @ A
drift = torch.linalg.norm(A.T @ A - B.T @ B - C0) / torch.linalg.norm(C0)
moved_q = torch.linalg.norm(A.T @ A - G0) / torch.linalg.norm(G0)
assert drift < 1e-2
print(f'relative drift of W_Qᵀ W_Q − W_Kᵀ W_K: {drift:.1e} (W_Qᵀ W_Q '
      f'itself moved {moved_q:.0%})')
```

The matrix $\mathbf{W}\_Q^\top\mathbf{W}\_Q$ changes by 68% during training.
Its difference with $\mathbf{W}\_K^\top\mathbf{W}\_K$ changes by one part in
a thousand, the error of taking finite steps.

#### Monitors and Remedies <a id="monitors-and-remedies" name="monitors-and-remedies"></a>

Two columns of the log watch this process, and `attn_logit_stats` computes
both. The largest attention logit of a block is the cause. The *attention
entropy* is the effect. The entropy of one query's attention weights is
$\ln n$ when the query attends evenly to $n$ keys and zero when it attends
to one, and we log its mean over the queries and heads of a block. A mean
near zero says that the heads of the block have locked on to single keys.
We say that a run has *collapsed* when the mean entropy of some block falls
below 0.1 nats, a threshold fixed before any of the runs below.

Four remedies are in use, and each changes one thing.

- *QK-norm* bounds the logit by construction, as above. It is part of the
  architecture and has to be chosen before training.
- *QK-clip* leaves the architecture alone and repairs the weights. After an
  optimizer step, every head whose largest logit $S$ exceeds a threshold
  $\tau$ has its query and key projections multiplied by $\sqrt{\tau/S}$
  each. This multiplies the logits of the head by $\tau/S$ and returns the
  largest to $\tau$. Kimi K2, a model with a trillion parameters, was
  trained in this way with $\tau = 100$, taking $S$ over the whole batch,
  and its authors report a loss curve without spikes
  (Kimi & Team, 2025).
- *Softcap* replaces every logit $s$ by $c\tanh(s/c)$, so that the softmax
  never sees more than $c$. The weights remain free to grow.
- *z-loss* acts on the output softmax and not on attention: it penalizes
  $(\ln Z)^2$ and stops a drift of the output logits. We keep it at
  $10^{-4}$ in every run and do not measure its effect here; an exercise
  does.

When a run has failed in spite of all this, practitioners *rewind*: they
return to a state from before the failure and skip the batches that
preceded it ([Clipping Under AdamW and Operational Spike Recovery](15_chapter_optimization-03-batch-size.md#subsec_practice-spikes)). We come to bad batches at
the end of the section. The next cell also holds two functions that are
used later: one builds a bad batch, and the other condenses a grid of
learning rates into one number.

<a id="reference-model-instability" name="reference-model-instability"></a>

```python
%%tab pytorch
#@save
LogitStats = collections.namedtuple('LogitStats', ['max_logit', 'entropy'])

@torch.no_grad()  #@save
def attn_logit_stats(model, batch, max_seqs=1, chunk=512):
    """Largest attention logit (before a softcap) and mean attention entropy
    (of the softmax the block computes, after its softcap) of every head,
    per block, on the first max_seqs sequences of batch, from explicit
    scores (fused kernels return none); under DDP the maximum is over all
    ranks."""
    X, ctx = d2l._probe_inputs(batch, max_seqs, model)
    stats = {}
    for l, (attn, Y, tables) in enumerate(d2l._attention_inputs(model, X,
                                                                ctx)):
        q, k, _ = attn.qkv(Y, tables=tables)
        k = k.repeat_interleave(attn.num_heads // attn.num_kv_heads, 1)
        m, ent = d2l._chunked_logit_stats(q, k, ctx, chunk,
                                          getattr(attn, 'softcap', None))
        stats[l] = LogitStats(d2l._all_reduce_max(m), ent)
    return stats

#@save
def softcap(x, c):
    """Smoothly cap x to (-c, c)."""
    return c * torch.tanh(x / c)

#@save
def make_bad_batch(batch, kind='random', vocab=32768, seed=0, k=None,
                   period=None, pool=None):
    """A batch shaped like batch of one-document windows, targets shifted
    ids: uniform random ids >= 32 ('random'), one repeated id ('repeat'),
    or ('ngram') k of batch's rows (all if k is None; the others untouched)
    replaced by one n-gram of period of the ids >= 32 of pool (default:
    batch's own), repeated."""
    B, T = batch['input_ids'].shape
    g = torch.Generator().manual_seed(seed)
    pos = torch.arange(T, dtype=torch.int32).expand(B, T).contiguous()
    if kind == 'ngram':  # OLMo 2's spike shape
        pool = (batch['input_ids'] if pool is None else pool).flatten().cpu()
        pool = pool[pool >= 32]
        start = int(torch.randint(len(pool) - period + 1, (), generator=g))
        ids = pool[start:start + period].repeat(T // period + 1)[:T + 1]
        rows = torch.randperm(B, generator=g)[:k]
        bad = {key: v.clone() for key, v in batch.items()}
        for key, v in (('input_ids', ids[:-1]), ('labels', ids[1:]),
                       ('doc_ids', 0), ('pos_ids', pos[0])):
            bad[key][rows] = torch.as_tensor(v).to(bad[key])
        return bad
    if kind not in ('random', 'repeat'):
        raise ValueError(f'unknown bad-batch kind {kind!r}')
    ids = (torch.randint(32, vocab, (B, T + 1), generator=g) if kind ==
           'random' else torch.full((B, T + 1), 32 + seed % (vocab - 32)))
    return dict(input_ids=ids[:, :-1].contiguous(), labels=ids[:, 1:].clone(),
                doc_ids=torch.zeros_like(pos), pos_ids=pos)

#@save
def lr_sensitivity(final_losses, l0):
    """Wortsman et al.'s sensitivity: the mean over learning rates of
    min(loss, l0) - min(losses); a non-finite loss counts as l0."""
    x = torch.tensor([float(v) for v in final_losses], dtype=torch.float64)
    x = torch.where(torch.isfinite(x), x, l0).clamp(max=l0)
    return float((x - x.min()).mean())
```

A first check concerns softcap with $c = 50$: its values, and its derivative
far beyond the cap.

<a id="reference-model-softcap-check" name="reference-model-softcap-check"></a>

```python
%%tab pytorch
logit = torch.linspace(-200, 200, 4001, requires_grad=True)
capped = softcap(logit, 50)
capped.sum().backward()
at_200 = logit.grad[(logit.detach() - 200).abs().argmin()]
assert capped.abs().max() < 50
print(f'softcap(s, 50): max |s| = {capped.abs().max():.2f} over s ∈ [−200, '
      f'200]; gradient at s = 200: {at_200:.1e}')
```

The cap holds, and it has a side effect. At a raw logit of 200 the
derivative of the cap is about one thousandth, so a logit far beyond the
cap receives almost no gradient through it, and the loss has almost no
means of pulling it back. Softcap hides a large logit from the softmax. It
does not shrink it.

QK-clip is a few lines. Grouped-query attention adds one complication: a
key head serves several query heads, and it can be scaled by one factor
only. The function takes the largest logit of the group. The head that set
this maximum returns to $\tau$. The other heads of the group end below
$\tau$, and a head that was below $\tau$ already has its logits reduced as
well, although its own query weights are left alone.

<a id="reference-model-qk-clip" name="reference-model-qk-clip"></a>

```python
%%tab pytorch
#@save
def qk_clip_(model, stats, tau, alpha=0.5):
    """Rescale in place the query and key rows of every head whose largest
    logit S exceeds tau: W_q by (tau/S)^alpha, W_k by (tau/S)^(1-alpha); a
    key head shared by a group of query heads uses the group's maximum.
    Heads at or below tau (a largest logit can be negative) keep factor 1.
    Returns each block's per-head logit factors; {} under QK-norm."""
    import warnings
    raw = d2l._unwrap(model)
    if raw.blks[0].attention.qk_norm:
        warnings.warn('qk_clip_ does nothing under QK-norm')
        return {}
    factors = {}
    with torch.no_grad():
        for l, s in stats.items():
            attn = raw.blks[l].attention
            S = s.max_logit.to(attn.W_q.weight.device).float()
            S_kv = S.view(attn.num_kv_heads, -1).amax(1)  # per key head
            f_q = torch.where(S > tau, tau / S, 1.0) ** alpha
            f_k = torch.where(S_kv > tau, tau / S_kv, 1.0) ** (1 - alpha)
            d_h = attn.head_dim
            attn.W_q.weight.mul_(f_q.repeat_interleave(d_h)[:, None])
            attn.W_k.weight.mul_(f_k.repeat_interleave(d_h)[:, None])
            factors[l] = f_q * f_k.repeat_interleave(S.numel() //
                                                     S_kv.numel())
    return factors
```

The next cell checks the function on a toy model with one block. (With two
blocks, clipping the first would change the inputs of the second.) After a
clip, the head that set its key head's maximum should have a largest logit
of $\tau$, and the query weights of heads below $\tau$ should be untouched.

<a id="reference-model-qk-clip-check" name="reference-model-qk-clip-check"></a>

```python
%%tab pytorch
torch.manual_seed(0)
one_block = d2l.PackedGPT.from_arch(toy._replace(L=1), backend='sdpa').eval()
attn = one_block.blks[0].attention
with torch.no_grad():  # large logits in query heads 0-1 and key head 0
    attn.W_q.weight[:2 * toy.d_h] *= 6
    attn.W_k.weight[:toy.d_h] *= 3
batch = d2l.PackedStream(train, toy.T, 4).batch(0)
S = attn_logit_stats(one_block, batch)[0].max_logit
tau = 0.6 * float(S.max())
W_q0 = attn.W_q.weight.detach().clone()
qk_clip_(one_block, attn_logit_stats(one_block, batch), tau)
S1 = attn_logit_stats(one_block, batch)[0].max_logit
hit = S > tau
owns = hit & (S == S.view(toy.H_kv, -1).amax(1).repeat_interleave(
    toy.H // toy.H_kv))  # the head that sets its key head's maximum
err = float(((S1[owns] - tau).abs() / tau).max())
W_q1 = attn.W_q.weight.detach().clone()
below = torch.equal(W_q1.view(toy.H, toy.d_h, -1)[~hit],
                    W_q0.view(toy.H, toy.d_h, -1)[~hit])
assert err < 1e-5 and below
print(f'after clip: max logit = τ to {err:.1e} relative')
print(f'heads below τ: {"bit-identical" if below else "changed"}')
```

<a id="reference-model-qk-clip-again" name="reference-model-qk-clip-again"></a>

```python
%%tab pytorch
qk_clip_(one_block, attn_logit_stats(one_block, batch), tau)  # again
rounding = float(((attn.W_q.weight.detach() - W_q1).abs() / W_q1.abs()).max())
torch.manual_seed(0)
normed = d2l.PackedGPT.from_arch(toy._replace(L=1, qk_norm=True))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    factors = qk_clip_(normed, attn_logit_stats(normed, batch), tau)
assert factors == {} and caught
print(f'second clip: weights move by at most {rounding:.0e} (rounding)')
print(f'under QK-norm: no layer clipped, {len(caught)} warning')
```

A second clip changes nothing beyond rounding, as it should. And under
QK-norm the function declines to act, with a warning. The normalization
divides out any factor that a clip multiplies in, so the two remedies do
not combine, and one has to choose.

#### The Stable Learning-Rate Range <a id="the-stable-learning-rate-range" name="the-stable-learning-rate-range"></a>

Now we make runs fail. The experiment is a grid on the small preset: six
peak learning rates, from the preset's own $10^{-3}$ upward by factors of
two to $3.2 \times 10^{-2}$, two seeds, and six *arms*. An arm is one of a
set of runs that differ in a single setting; the code and its tables say
`variant`.

- `none`, the baseline, has no bound on the attention logit.
- `qk_norm`, `qk_clip` and `softcap` (with $c = 50$) are the three remedies
  for attention.
- `clip` and `warmup` are baselines with what a practitioner would try
  first, gradient clipping at 1.0 and a warmup four times as long.

All arms except `clip` train without gradient clipping, and every run uses
the full schedule of the preset, 1,526 steps. The two seeds differ in
initialization and in the order of the data. All arms of a seed see the
same batches, so that arms can be compared in pairs. The threshold of
QK-clip follows a rule fixed beforehand: the largest logit of a healthy run
between the end of warmup and step 400, rounded up to a multiple of ten.
This gives $\tau = 30$.

How should a curve of final loss against learning rate be summarized in one
number? Wortsman et al. (2024) propose the *learning-rate
sensitivity*: the mean over the rates of the grid of the final loss minus
the best final loss of the arm, where a loss above the loss at
initialization counts as that loss. A sensitivity of zero means that every
rate works equally well. (We cap at $\ln V = 10.40$, a little below the
10.53 that we measured at initialization; no run of the grid comes near
either.) As a second point of reference we train a model with no blocks at
all, an embedding followed by the output layer. This is a bigram model: it
can learn which token tends to follow which and nothing more.

<a id="reference-model-stable-lr" name="reference-model-stable-lr"></a>

```python
%%tab pytorch
#@save
def tau_rule(log, lo, hi):
    """QK-clip's threshold, fixed before the run that uses it: ten times the
    ceiling of a tenth of the largest logit in log over steps lo to hi."""
    rows = log[log['step'].between(lo, hi)]
    return 10 * math.ceil(rows.filter(like='max_logit_').max().max() / 10)

#@save
def first_collapsed_rate(arms, variant, seed=None, floor=0.1):
    """The smallest learning rate at which an arm of variant (of seed, if
    given) had a layer whose mean attention entropy fell below floor nats
    at some statistics step; None if no rate collapsed."""
    hit = arms[(arms['variant'] == variant) & (arms['min_entropy'] < floor)]
    if seed is not None:
        hit = hit[hit['seed'] == seed]
    return float(hit['lr'].min()) if len(hit) else None

#@save
def departure(x, start, before=200, window=20, k=3):
    """The first step from start + before on at which the rolling median of
    x over window steps leaves k MAD around the median of x over the before
    steps from start (for a paired series, so no trend line); None if it
    never does."""
    x = x[x.index >= start].dropna()
    ref = x[x.index < start + before]
    center = ref.median()
    mad = (ref - center).abs().median()
    roll = x.rolling(window).median()
    out = roll[(roll.index >= start + before)
               & ((roll - center).abs() > k * mad)]
    return int(out.index[0]) if len(out) else None
```

<a id="reference-model-stable-lr-arms" name="reference-model-stable-lr-arms"></a>

```python
%%tab pytorch
LRS = (1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2)
VARIANTS = ('none', 'qk_norm', 'qk_clip', 'softcap', 'clip', 'warmup')
TAU_T1 = tau_rule(t1[t1['seed'] == 0], t1_cfg.warmup, 400)
inst = d2l.instability_arms(r2_config('t1', clip=None), lrs=LRS,
                            variants=VARIANTS, seeds=(0, 1), tau=TAU_T1)
arms = inst.table.assign(  # diverged: ln V, as the sensitivity counts it
    loss=inst.table['val_loss'].fillna(math.inf).clip(upper=math.log(V)))
mean = arms.groupby(['variant', 'lr'])['loss'].mean()  # of the two seeds
top = LRS[-1]
print(f'{"variant":>8} {"best lr":>7} {"sensitivity":>11} '
      f'{f"{top:g} − best":>12} {"largest logit":>13} '
      f'{f"> 1,000 at {top:g}":>21}')  # first step, at the top rate
for v in VARIANTS:
    m, g = mean[v], arms[arms['variant'] == v]
    at_top = g.loc[g['lr'] == top, 'first_logit_1000']  # one per seed
    hit = at_top.dropna()
    alarm = (f'step {int(hit.min()):,} ({len(hit)} of {len(at_top)})'
             if len(hit) else '—')  # the earliest, and how many seeds
    print(f'{v:>8} {m.idxmin():7g} {lr_sensitivity(m, math.log(V)):11.2f} '
          f'{m[top] - m.min():12.2f} {g["max_logit"].max():13,.0f} '
          f'{alarm:>21}')
print(f'zero-layer reference: {inst.zero_layer:.2f}')
print(f'τ (t1) = {inst.tau}')
```

Each row is an arm. Read the sensitivity first. Without a bound on the
logit it is 1.14 nats: averaged over the grid, the baseline loses more than
a nat against its own best rate. With QK-norm it is 0.12 and with QK-clip
0.15. The fourth column says the same for the top rate, where the baseline
ends 2.9 nats above its best, QK-norm 0.2 and QK-clip 0.3. Softcap has a
sensitivity of 0.25, but at the top rate it ends about a nat above its
best.

Now the last two rows, the baselines with what every recipe contains.
Gradient clipping leaves the range where it was, at a sensitivity of 1.10.
A warmup four times as long does a little more: its best rate is
$4 \times 10^{-3}$ where the baseline's is $10^{-3}$, and its sensitivity
is 0.90. At the top rate both fail as the baseline does. Neither of them
bounds the logit, which reaches about a million in all three rows.

The logit column needs care for two arms. For softcap it is the logit
before the cap. The softmax sees at most 50 while the product behind it
reaches $10^5$, which is the objection that the authors of Kimi K2 raise
against softcap. For QK-clip the value 169 lies above $\tau = 30$ because
the monitor reads the logit after the optimizer step and before the clip of
that step, and because monitor and clip each see only one sequence. In the
three arms without a bound the last column shows how early the growth sets
in: at the top rate the baseline's logit passes 1,000 by step 50. The next
cell follows the baseline along the grid.

<a id="reference-model-stable-lr-edge" name="reference-model-stable-lr-edge"></a>

```python
%%tab pytorch
by_seed = arms.pivot_table('loss', 'lr', ['variant', 'seed'])
gap = by_seed['none'] - by_seed['qk_norm']  # paired: same seed, batches
spread = (by_seed['none'][0] - by_seed['none'][1]).abs()
noise = 3 * max(spread[LRS[0]],
                abs(by_seed['qk_norm'][0] - by_seed['qk_norm'][1])[LRS[0]])
clip_gap = mean['clip'] - mean['none']
dead = arms[arms['min_entropy'] < 0.1]
print(f'Δ = baseline − QK-norm (paired); 3 × seed difference at '
      f'{LRS[0]:g}: {noise:.3f}')
print(f'{"lr":>7} {"Δ seed 0":>9} {"Δ seed 1":>9} {"resolved":>9} '
      f'{"clip − none":>11} {"seed diff":>9} {"collapsed":>9}')
for lr in LRS:
    hit = ((dead['variant'] == 'none') & (dead['lr'] == lr)).any()
    print(f'{lr:7g} {gap.loc[lr, 0]:+9.3f} {gap.loc[lr, 1]:+9.3f} '
          f'{"yes" if (gap.loc[lr] > noise).all() else "no":>9} '
          f'{clip_gap[lr]:+11.3f} {spread[lr]:9.3f} '
          f'{"yes" if hit else "no":>9}')
base, low = arms[arms['variant'] == 'none'], dead[dead['variant'] == 'none']
print(f'collapsed baseline cells: {len(low)} of {len(base)}; finite: '
      f'{int(low["first_nonfinite"].isna().sum())}; above the zero-layer '
      f'loss: {int((low["loss"] > inst.zero_layer).sum())}')
print(f'{"":>21}' + ''.join(f'{v:>9}' for v in VARIANTS))
rates = [first_collapsed_rate(arms, v) for v in VARIANTS]
print(f'{"first collapsed rate":>21}'
      + ''.join(f'{"—" if r is None else f"{r:g}":>9}' for r in rates))
print(f'{"smallest entropy":>21}' + ''.join(
    f'{arms.loc[arms["variant"] == v, "min_entropy"].min():9.3f}'
    for v in VARIANTS))
```

The table compares the baseline with its QK-norm pair, the run with the
same seed and the same batches. At the preset's own rate the baseline is
0.03 nats behind in both seeds. That is little, but it is more than 0.023,
three times the larger of the two arms' seed differences at this rate,
which is the test that the column `resolved` applies here in place of an
interval. At $2 \times 10^{-3}$ and $4 \times 10^{-3}$ the gap is between
0.05 and 0.14 nats. At $8 \times 10^{-3}$ it jumps to between 0.9 and 1.6
nats, and at the two highest rates it is 2.3 to 2.8. The usable range of
the baseline ends near $4 \times 10^{-3}$, four times the preset's rate.

The column `clip − none` corrects an expectation, and the column next to
it says how far to trust the correction. Gradient clipping does lower the
final loss of the baseline. At $2 \times 10^{-3}$, $4 \times 10^{-3}$ and
$1.6 \times 10^{-2}$ the gain is about 0.1 nats, well above the difference
between the two seeds. At $8 \times 10^{-3}$ and $3.2 \times 10^{-2}$ the
seeds differ by nearly as much as the gain or by far more, and we conclude
nothing. At the lower rates the clip is active almost only in the first
hundred steps, so what it gains there it gains at the start of training.
What clipping does not do is prevent the collapse. The first collapsed rate
of the clipped arm is one step of the grid later, and from there on it
fails as the baseline does.

The lines below the table describe the failure. Seven of the twelve
baseline runs collapsed, and all seven end with a finite loss. No run of
the grid produced a NaN. The model keeps training with attention that has
stopped attending. Four of the seven end above 6.47, the loss of the bigram
model, which was trained once at one rate and could only do better if
tuned. A model whose attention has collapsed can thus be worse than a model
without attention. This is the reason to log entropies and logits: in its
loss curve a collapsed run looks like a run that learns slowly.

The last two rows of the output say which arms collapsed. They give, for
each arm, the first rate at which it did and the smallest entropy that any
block reached at any step of any of its runs. The baseline and its two
relatives with clipping and long warmup collapsed at some rate. None of the
three arms with a remedy for attention did, and QK-clip comes closest to
the threshold, with 0.105 nats at the top rate.

The table also obliges us to an admission. QK-norm is ahead of the
baseline at every rate that we tested, the preset's own included, and the
released decoder that our model follows uses it. The reference model was
trained without QK-norm for a reason that belongs to this chapter and not
to good practice: with QK-norm there would be no instability to study and
nothing for QK-clip to do. Readers who train a model in order to use it
should turn QK-norm on.

<a id="reference-model-stable-lr-plot" name="reference-model-stable-lr-plot"></a>

```python
%%tab pytorch
end = t1_cfg.steps - t1_cfg.decay  # the last step at the peak rate
end -= end % d2l.INST_STATS_EVERY  # its last statistics step
d2l.plot_lr_grid(arms, {'loss': ('final val loss', inst.zero_layer),
                        'max_logit': ('largest logit', TAU_T1),
                        'peak_entropy': (f'entropy at step {end:,} (nats)',
                                         None)},
                 VARIANTS, logy=['max_logit'])
```

The plot shows the same runs, both seeds as points and a line through
their mean. Read the panels from right to left. The third shows the entropy
of the block with the lowest entropy at one step, the end of the stable
phase, where the table took the smallest of the whole run. It is at or
near zero for the three arms without a bound from $8 \times 10^{-3}$ on,
and between 1.6 and 2.7 nats for QK-norm at every rate. In the second, the
largest logit of those three arms climbs by four orders of magnitude across
the grid, while that of QK-norm stays between 15 and 32. In the first, the
loss departs where the entropy reaches zero, with one exception. At
$8 \times 10^{-3}$ the arm with the long warmup has lost its entropy in
both seeds, and its loss is level with that of QK-norm all the same. One
step up the grid it fails like the others. We have no explanation for a
collapse that costs no loss, and we record it as a warning: a low entropy
says where to look, and it is not yet a verdict on the run.

Softcap is instructive in another way. Its raw logit climbs with the
baseline's, but its entropy never falls below about 0.3 nats, and its loss
stays within a nat of its best. Most of the damage of a large logit is done
through the softmax.

#### Monitors at the Onset of Collapse <a id="monitors-at-the-onset-of-collapse" name="monitors-at-the-onset-of-collapse"></a>

We can now ask the question that the reference log could not answer. Which
column of a log warns of a collapse, and which of them tells a collapse
apart from a run that merely learns more slowly? Take the baseline at the
lowest rate at which it collapsed, $4 \times 10^{-3}$ with seed 0, and its
QK-norm pair. The cell records the first step at which each of four alarms
goes off:

- the largest logit exceeds 1,000;
- the smallest entropy falls below 0.1 nats;
- the gradient norm, taken relative to the pair's, leaves the range that it
  had in the 200 steps after warmup;
- the loss, averaged over 20 steps, lies 0.1 nats above the pair's.

All four thresholds were fixed before the runs. The last line of the output
applies the loss alarm to the two lower rates, at which this seed did not
collapse.

<a id="reference-model-who-moves-first-at-t1" name="reference-model-who-moves-first-at-t1"></a>

```python
%%tab pytorch
lr_c = first_collapsed_rate(arms, 'none', seed=0)
if lr_c is None:  # pre-registered: the claim is dropped
    print('no baseline rate collapsed: every entropy stayed above 0.1 nats')
else:
    start = t1_cfg.warmup  # the grad-norm band: the 200 steps from here
    steps = d2l.collapse_crossings(inst, lr_c, start, seed=0)
    rule = 'loss 0.1 above QK-norm'
    at = steps[rule]
    print(f'baseline at lr {lr_c:g} (first collapsed rate), seed 0')
    for name, s in steps.items():
        lead = ('' if s is None or at is None or s == at else
                f', {abs(at - s)} steps {"before" if s < at else "after"} '
                'the loss')
        never = (f'never (searched from step {start + 200})'
                 if name == 'grad norm moves' else 'never')
        print(f'{name:>22}: ' + (never if s is None else f'step {s:,}')
              + lead)
    calm = arms[(arms['variant'] == 'none') & (arms['seed'] == 0)
                & (arms['min_entropy'] >= 0.1)]  # the same rule, no collapse
    null = [(lr, d2l.collapse_crossings(inst, lr, start)[rule])
            for lr in sorted(calm['lr'])]
    print(f'{"loss rule, no collapse":>22}: ' + ', '.join(
        f'{"never" if s is None else f"step {s:,}"} at {lr:g}'
        for lr, s in null))
    tr = inst.traces[(inst.traces['seed'] == 0) & (inst.traces['lr'] == lr_c)]
    pair = tr[tr['variant'].isin(['none', 'qk_norm'])].copy()
    loss = pair.pivot(index='step', columns='variant', values='loss')
    gap = (loss['none'] - loss['qk_norm']).rolling(20).mean()  # the rule's
    pair['loss − QK-norm'] = pair['step'].map(gap).where(
        pair['variant'] == 'none')  # one line: the baseline's gap
    d2l.plot_traces(pair, ['max_logit', 'min_entropy', 'grad_norm',
                           'loss − QK-norm'],
                    by='variant', logy=['max_logit', 'grad_norm'],
                    dashed=['qk_norm'], refs={'loss − QK-norm': 0.1},
                    figsize=(5, 5), legend=dict(loc='lower right', ncol=2))
```

The loss alarm goes off first, at step 51, and the entropy crosses its
threshold only 309 steps later. Is the loss then the early warning? Look at
the last line: the same alarm also goes off at $10^{-3}$ and at
$2 \times 10^{-3}$, where nothing collapses. It reports that the run with
QK-norm is ahead, after 46 steps at $2 \times 10^{-3}$ and after 564 at
$10^{-3}$, and it cannot tell a collapse from an ordinary deficit. An alarm
that rings in every run is no warning.

The other two alarms fail in the opposite way. The logit alarm never rings:
at this rate the largest logit peaks below 500, and a threshold of 1,000
was too high for it. The gradient-norm test cannot be applied at all,
because its reference window, the 200 steps after warmup, begins after the
run has already changed. By step 90 the entropy is down to about 0.2 nats,
so the test would compare the run with a version of itself that is already
on its way to collapse.

What remains is the plot. The entropy of the baseline falls to about 0.2
nats within the first hundred steps, hovers there, and first dips below 0.1
at step 360, while its QK-norm pair holds about 2 nats. Its largest logit
is more than ten times that of the pair for most of the run. The gradient
norms of the two runs are hard to tell apart, and the loss gap opens in
healthy runs too. The two columns that mean something are therefore the
attention entropy and the largest logit, the latter with a threshold that
suits the model. In which order they cross is of little use at this scale.

Two reservations belong here. This rate is a borderline case: the entropy
of the second seed stopped just above the threshold, and the loss gap is no
larger here than at $2 \times 10^{-3}$. One step further up the grid the
loss fails beyond doubt. And the entropy is specific without being
infallible. In the baseline, every run that ended 0.9 nats or more behind
its pair had collapsed, and no run that kept its entropy lost more than
0.14 nats. But this run and the two runs with the long warmup at
$8 \times 10^{-3}$ collapsed by our definition and lost little.

#### The Largest Logit and Model Size <a id="the-largest-logit-and-model-size" name="the-largest-logit-and-model-size"></a>

A learning rate is usually tuned on a small model and then used on a large
one. Is a rate that is safe for the small model safe for the large one?
Wortsman et al. (2024) found that it is not: without a bound on
the logit, the rate at which their models diverge falls as the models grow.
We can test this with the shapes at hand. Four models, from the small
preset to the shape of the reference model, are trained on windows of 1,024
tokens with the recipe of the grid's baseline, for 300 steps at four rates
and with two seeds. The statistic is the largest logit at step 300. To
make the test a prediction, a line of log logit against log size is
fitted, per rate, to
the three smaller shapes only. Its prediction for the largest shape, with a
95% interval, was stored before that shape was trained. Size here means the
parameters outside the embedding, 12.6 to 113.3 million, since the
embedding takes no part in attention.

<a id="reference-model-the-largest-logit-and-model-size-1" name="reference-model-the-largest-logit-and-model-size-1"></a>

```python
%%tab pytorch
#@save
def logit_fit(runs, at, level=0.95):
    """Per rate: the least-squares line of log largest logit on log N
    through runs (columns lr, seed, N, logit), its slope with a level
    interval (slope_hw, the half-width), and its prediction at N = at with
    a level prediction interval for the mean of log logit over as many
    seeds as runs has, back in logit units. A rate with a non-finite logit
    (a diverged run) gets no line: dropping the point would censor the
    largest logits."""
    rows = []
    for lr, g in runs.groupby('lr'):
        x, y = np.log(g['N'].to_numpy(float)), np.log(g['logit'].to_numpy())
        n, x0 = len(x), math.log(at)
        if n < 3 or not np.isfinite(y).all():  # no interval from two points
            continue
        b, a = np.polyfit(x, y, 1)
        s = math.sqrt(((y - a - b * x) ** 2).sum() / (n - 2))  # residual sd
        sxx, t = ((x - x.mean()) ** 2).sum(), d2l.t_quantile(n - 2, level)
        h = t * s * math.sqrt(1 / g['seed'].nunique() + 1 / n
                              + (x0 - x.mean()) ** 2 / sxx)
        y0 = a + b * x0
        rows.append(dict(lr=lr, slope=b, slope_hw=t * s / math.sqrt(sxx),
                         intercept=a, predicted=math.exp(y0),
                         lo=math.exp(y0 - h), hi=math.exp(y0 + h)))
    return pd.DataFrame(rows, columns=['lr', 'slope', 'slope_hw', 'intercept',
                                       'predicted', 'lo', 'hi'])
```

<a id="reference-model-the-largest-logit-and-model-size-2" name="reference-model-the-largest-logit-and-model-size-2"></a>

```python
%%tab pytorch
SHAPES = ('t1', 'ladder-54m', 'ladder-88m', 'r2')  # the last one held out
xfer = d2l.size_transfer(SHAPES, lrs=(2e-3, 4e-3, 8e-3, 1.6e-2),
                         seeds=(0, 1), steps=300)
runs, held = xfer.table, xfer.table['shape'] == SHAPES[-1]
if xfer.gate == 'no-go':  # the pilot's pre-registered rule
    print(f'pilot: no size trend from {runs["N"].min() / 1e6:.1f}M to '
          f'{runs["N"].max() / 1e6:.1f}M parameters at 300 steps '
          '(gate failed)')
    for lr, g in runs.groupby('lr'):  # a diverged pilot run, if any
        if note := d2l.diverged_note(g):
            print(f'lr {lr:g}: {note}')
elif held.any():  # the full transfer ran
    N = runs.loc[held, 'N'].iloc[0]
    fit = logit_fit(runs[~held], at=N)
    assert np.allclose(fit.to_numpy(float),  # the prediction stored before
                       xfer.fit[fit.columns].to_numpy(float))  # r2 ran
    print(f'{"lr":>6} {"slope ± 95%":>12} '
          f'{f"logit at {N / 1e6:.1f}M, predicted [95%]":>32} '
          f'{"measured":>9}')
    for lr, g in runs.groupby('lr'):
        h = g[g['shape'] == SHAPES[-1]]  # the held-out runs at lr
        if lr not in fit['lr'].values:  # a diverged run at a smaller shape
            print(f'{lr:6g} no fit: {d2l.diverged_note(g.drop(h.index))}')
            continue
        r = fit[fit['lr'] == lr].iloc[0]
        pi = f'{r.predicted:,.0f} [{r.lo:,.0f}–{r.hi:,.0f}]'
        if h['first_nonfinite'].notna().any():
            m = f'diverged (step {h["first_nonfinite"].min():.0f})'
        else:  # the geometric mean of the two seeds
            m = math.exp(np.log(h['logit']).mean())
            m = f'{m:9,.0f} ' + ('inside' if r.lo <= m <= r.hi else 'outside')
        print(f'{lr:6g} {r.slope:5.2f} ± {r.slope_hw:.2f} {pi:>32} {m}')
    d2l.plot_size_transfer(xfer, fit, held=SHAPES[-1])
```

At every rate the slope is positive with an interval clear of zero, and
three of the four slopes are close to 1. At a fixed learning rate and a
fixed step, the largest attention logit grows about in proportion to the
size of the model. The held-out shape, drawn with open markers, agrees
with the fit as far as two seeds can show: its measured logit lies inside
the predicted interval at all four rates. The intervals are wide, up to an
order of magnitude from end to end, and the measured value lies below the
prediction at the three higher rates, so "consistent with the fit" is all
that we may say. The practical consequence is firm enough. In a model nine
times as large, the same rate produces a logit several times as large by
the same step, and about nine times as large where the slope is 1. A rate
that leaves the attention of a small model alone may not leave that of a
large model alone, and the monitor that shows it costs one probe every few
steps.

#### Ten Times the Learning Rate <a id="ten-times-the-learning-rate" name="ten-times-the-learning-rate"></a>

Does the reference model itself fail at a high rate? The last experiment
at full size trains it for 500 steps at $6 \times 10^{-3}$, ten times its
rate, with the reference recipe otherwise unchanged, gradient clipping
included. One arm runs as it is and one with QK-clip, whose threshold
$\tau = 50$ comes from the same rule as before, applied to steps 300 to 500
of the reference log. The first 500 steps of the reference run are the
baseline. This is the run that the opening of the section looked at.

<a id="reference-model-ten-x" name="reference-model-ten-x"></a>

```python
%%tab pytorch
TAU = tau_rule(log, 300, 500)
t2 = d2l.instability_arms(r2_config('r2'), lrs=(6e-3,),
                          variants=('none', 'qk_clip'), steps=500, tau=TAU)
d2l.plot_traces(t2.traces, ['max_logit', 'loss'], by=['lr', 'variant'],
                logy=['max_logit'])
```

<a id="reference-model-ten-x-table" name="reference-model-ten-x-table"></a>

```python
%%tab pytorch
names = {'baseline': 'baseline', 'none': 'no cure', 'qk_clip': '+ QK-clip'}
print(f'τ = {t2.tau}')  # TAU, or the T1 grid's τ while the arms are pending
print(f'{"arm":>18} {"final loss":>10} {"largest logit":>13} '
      f'{"first non-finite step":>21}')
for _, r in t2.table.iterrows():
    first = '—' if pd.isna(r['first_nonfinite']) else int(
        r['first_nonfinite'])
    print(f'{f"{r.lr:g} {names[r.variant]}":>18} {r["final_loss"]:10.3f} '
          f'{r["max_logit"]:13.0f} {first:>21}')
```

The run does not fail. At ten times the learning rate the largest logit
grows about tenfold, to about 400 (the row labelled "no cure"), and the
loss shows none of it. On the contrary, both runs at the high rate are
*ahead* of the baseline at step 500, at 3.97 and 3.95 against 4.18, as one
expects of a higher rate early in training. QK-clip holds the logit between
50 and 70 at a loss within 0.02 nats of the arm without it, so it removes
the growth at no cost that we can see.

We should say plainly what this experiment does not show. Five hundred
steps are not a run, and we do not know what the model without QK-clip
would have done in the 5,500 steps that remain. The question that the
opening left open, whether a logit of this size is harmless, is therefore
not settled at full size. The evidence that logit growth ends in collapse
is the grid on the small preset. The runs at full size add three things:
the reference recipe has margin, a logit can grow tenfold under a loss
curve that looks better than the baseline's, and QK-clip stops the growth.

#### One Bad Batch under Adam <a id="one-bad-batch-under-adam" name="one-bad-batch-under-adam"></a>

The second way for a run to go wrong has nothing to do with attention.
Suppose that somewhere in three billion tokens there is a batch unlike the
others, and that its gradient is many times larger than any gradient before
it. The reference run met no such batch, as we saw: its worst gradient was
2.9 times the median. Other runs have. What does Adam do with it?

Let us compute the step. Suppose that the gradient of a coordinate jumps to
a value far above its history. The running mean of the gradient takes up
the fraction $1 - \beta\_1$ of the new value, the running mean of the square
takes up the fraction $1 - \beta\_2$ of its square, and the history is
negligible in both. The update is the ratio of the first to the root of
the second,

$$
\frac{1-\beta\_1}{\sqrt{1-\beta\_2}} \textrm{ learning rates},
$$

which is 0.45 for $\beta\_2 = 0.95$ and 3.2 for $\beta\_2 = 0.999$. (At step
300, where the bias correction of the second moment is still at work, the
latter is 1.6.) The size of the bad gradient has cancelled. Every
coordinate moves by a fixed multiple of the learning rate in the direction
that the bad batch dictates. Compare this with an ordinary step, 0.23
learning rates in a direction that is mostly noise. Here is the simplest
reason why language models are trained with $\beta\_2 = 0.95$ and not with
Adam's default of 0.999: with a short memory for the squared gradient, the
denominator catches up with a sudden gradient within the same step.

The experiment replays history. From a saved state of the small preset we
continue training twice for 150 steps: once with a bad batch substituted at
one step, and once with the ordinary batch left in its place. Both replays
see identical data before and after that step, so the difference of their
losses, the *excess loss*, is the effect of the one batch.

Four things are varied, as the tuple `ARMS` in the cell lists them:

- $\beta\_2$, 0.95 or 0.999, each on a model that was trained with that
  value up to the saved state;
- the state from which the replay starts: step 76 (the end of warmup), step
  250, or step 1,297 (the end of the stable phase);
- the kind of bad batch: `random` fills the sequences with uniformly random
  tokens, and `n-gram` fills them with one phrase of seven tokens repeated
  to the end of the window, the kind of text that OLMo 2 found in batches
  that preceded its spikes (OLMo, 2025);
- the number of the 64 sequences that are replaced: all of them in a random
  batch, and 1, 8 or 64 in an n-gram batch.

Six arms are run a second time with gradient clipping at 1.0 from the saved
state on. All other replays run without clipping, and all run at a constant
rate of $10^{-3}$.

Two limits should be stated before the results. Replays are not exact to
the bit on this GPU. Two replays of one state with the same batches differ
by up to 0.0025 nats, the *replay floor*, and an excess below about twice
that value means nothing. And every row is a single replay, so we read
directions and round sizes.

<a id="reference-model-spike" name="reference-model-spike"></a>

```python
%%tab pytorch
ARMS = (  # β2, state (step), bad step, batch, sequences of 64, clip twin
    (0.95, 250, 300, 'random', 64, True),
    (0.95, 250, 300, 'ngram', 1, True),
    (0.95, 250, 300, 'ngram', 8, True),
    (0.95, 250, 300, 'ngram', 64, True),
    (0.999, 250, 300, 'random', 64, True),
    (0.999, 250, 300, 'ngram', 8, True),
    (0.95, 76, 80, 'ngram', 8, False),
    (0.95, 1297, 1301, 'ngram', 8, False))
spike = d2l.spike_replay(r2_config('t1', clip=None), ARMS, period=7,
                         source=300)
d2l.plot_spike(spike)
```

<a id="reference-model-spike-table" name="reference-model-spike-table"></a>

```python
%%tab pytorch
def show(v, fmt):  # steps: None (NaN) = not back within the window
    if fmt != 'steps':
        return f'{v:{fmt}}'
    return f'>{d2l.SPIKE_WINDOW}' if pd.isna(v) else f'{v:.0f}'

def pair(r, col, fmt):  # no clip / clip; '—' where there is no clip twin
    twin = not pd.isna(r.peak_clip)
    return (f'{show(getattr(r, col), fmt)} / '
            + (show(getattr(r, col + '_clip'), fmt) if twin else '—'))

if len(spike.table):  # nothing but the label while the result is pending
    print(f'{"β2":>5} {"state":>5} {"batch":>10} {"norm÷med":>8} '
          f'{"peak excess":>15} {"steps < 2×floor":>15} '
          f'{"summed excess":>15}')
    for r in spike.table.itertuples():
        batch = 'random' if r.batch == 'random' else f'n-gram ×{r.k}'
        print(f'{r.beta2:>5g} {r.state:>5} {batch:>10} {r.norm_ratio:8.1f} '
              f'{pair(r, "peak", ".4f"):>15} {pair(r, "recover", "steps"):>15}'
              f' {pair(r, "total", ".2f"):>15}')
    print(f'replay floor (same state, same batches, no bad batch): '
          f'{spike.floor:.1e}')
```

A cell with two numbers reads "without clipping / with clipping". The
column `norm÷med` is the gradient norm of the bad batch over the median
norm of the replay with the ordinary batch. The column `steps < 2×floor`
counts the steps until the excess stays below twice the floor, and `>100`
means that it did not within the window. Take the numbers without clipping
first.

A batch of noise is expensive, and more so under a long memory. The random
batch costs about 0.6 nats at its peak with $\beta\_2 = 0.95$ and about 2
nats with 0.999, where the first step is three and a half times as large.
In neither case has the loss returned to that of the ordinary replay after
100 steps. The plot shows the excess falling quickly at first and then
levelling off far above the floor: a model does not forget one bad step in
a hundred good ones. An exercise asks where the damage is kept. (The two
values of $\beta\_2$ come from two different training runs, so this compares
two models and is not a paired difference. Its direction agrees with the
computation.)

Repeated n-grams cost more the more sequences carry them. One sequence of
64 cannot be detected: its peak, 0.005 nats, is below twice the floor.
Eight sequences give a peak of 0.03 and sixty-four a peak of 0.11, and the
summed excess grows in the same order. A single degenerate document in a
batch is harmless. A batch full of them is not.

The state matters as well. The same batch of eight sequences has its
largest effect on the state at step 250, a smaller one at step 76 and the
smallest at the end of the stable phase. The last is also the only row in
which the run recovers within the window, after 23 steps. The early row
should be read with reserve, since the ordinary batch at its step happened
to be a gradient event of its own.

Now the numbers with clipping. Clipping reduced the summed excess in every
row that had a real excess, by a factor of two to six at
$\beta\_2 = 0.95$ and by a factor of about sixty for the random batch at
0.999. For the peak there is a natural prediction: clipping a gradient of
norm $n \gt  1$ to norm 1 should cut the damage by the factor $n$. The table
prints the norm relative to the median and not $n$ itself, so we quote the
factors from the recorded norms. At $\beta\_2 = 0.999$ the prediction holds.
The gradient of the random batch was scaled down 24-fold and its peak falls
26-fold, and for the n-gram batch both factors are 1.8. At
$\beta\_2 = 0.95$ it does not hold. The gradient of the random batch was
scaled down 14-fold and its peak falls fourfold. With sixty-four bad
sequences the factors are 17 and 1.7, and the peak of the batch with eight
bad sequences does not fall at all.

A likely reason is the computation above. With
$\beta\_2 = 0.95$ a single step puts 5% of the squared bad gradient into the
second moment, which is enough for the denominator to follow the scale of
the gradient. The update then hardly depends on that scale, and scaling
the gradient down changes little. With 0.999 the fraction is 0.1%, the
denominator lags, and the update is proportional to the gradient that
clipping shrinks. We offer this as a reading of two or three rows per
setting; the experiment was not designed to test it.

The gradient norm before clipping, the one that the loop logs, shows every
bad batch but the smallest. It is more than 30 times the median for random
tokens and for sixty-four bad sequences, 2.5 to 5 times for eight, and
nothing unusual for one.

The replays also suggest a procedure, which
[Table: Three causes of a loss that departs from what it should read, how…](#tab_lm_inst_diagnosis) summarizes. When a loss departs from what
it should read, return to a saved state and replay the steps twice, once as
they were and once with the suspected batch replaced by another. If the
departure goes when the batch goes, the cause is the data, and the batch is
skipped. If it returns with ordinary batches, the cause is the state of the
model, and the remedies of this section apply. And if two replays of the
same batches differ from each other, the difference is the arithmetic of
the machine, which sets the floor for everything else. In our replays the
state changed the size of a spike, which was 13 times the floor from step
250 and 4 times from step 1,297. It never produced one. The failure that
needs no bad batch is the collapse that we saw on the grid.

Three causes of a loss that departs from what it should read, how replays tell them apart, and the example measured in this section.

<a id="tab_lm_inst_diagnosis" name="tab_lm_inst_diagnosis"></a>

| Cause | Signature in replays | Measured here |
|---|---|---|
| bad data | the departure follows one batch and is absent when another batch takes its place | eight repeated-n-gram sequences in a batch of 64: a peak excess of 4 to 13 times the floor from three states |
| unstable state | the departure appears with ordinary batches, and a lower rate or a bound on the logit removes it | the baseline of the grid from $4 \times 10^{-3}$ on: an entropy below 0.1 nats with no bad batch, where QK-norm on the same batches does not collapse |
| numerics | two replays of one state with the same batches differ | up to 0.0025 nats on this GPU |

#### The Repeated N-gram Filter <a id="the-repeated-n-gram-filter" name="the-repeated-n-gram-filter"></a>

If bad batches are bad data, the cheapest remedy is to remove the data.
OLMo 2 drops every document that contains 32 or more consecutive
repetitions of an n-gram of 1 to 13 tokens, and reports fewer spikes as a
result, though not none (OLMo, 2025). How many of our training windows
would such a rule flag? We apply it to the windows of 1,024 tokens of the
small preset's training set.

<a id="reference-model-olmo-2-s-repeated-n-gram-rule" name="reference-model-olmo-2-s-repeated-n-gram-rule"></a>

```python
%%tab pytorch
flags = d2l.repeated_ngram_flags(train, T=1024, min_repeats=32, max_n=13)
k, n = len(flags.table), flags.windows
print(f"windows flagged by OLMo 2's rule: {k:,} of {n:,} ({k / n:.3%})")
if k:
    r = flags.table.iloc[0]
    print(f'example: n-gram of length {r["period"]} repeated '
          f'{r["repeats"]} times: {r["text"]}')
```

Six windows in a hundred thousand, and the example is a row of bullets,
which is formatting and not a degenerate document. The training set is
FineWeb-Edu as released, and the pipeline behind it has already applied the
repetition rules of [Section 20.2](24_chapter_lm-03-data.md#sec_lm_quality_filtering), which leave this
rule next to nothing to find. The count also places our replays. With six
flagged windows in 97,656, a batch of 64 windows contains one of them about
once in 250 batches, and one bad sequence in a batch is the case that we
could not even detect. A batch with eight of them belongs to a corpus that
skipped such filtering.

We began with three questions about a log. [Table: The columns of the training log, what each read in the healthy runs…](#tab_lm_ref_log)
collects the answers: the columns that the log contained, what each read
while a run was healthy, and what it read in the failures that we produced.

The columns of the training log, what each read in the healthy runs of this section, and what it read in the failures that were produced on purpose.

<a id="tab_lm_ref_log" name="tab_lm_ref_log"></a>

| Column | Healthy run | Failure and its cause |
|---|---|---|
| loss at the first step | $\ln V + d\sigma^2/2$, here 10.55 | off by more than 0.1: initialization or loss at fault |
| gradient norm before clipping | falls during warmup, then flat; never more than 3 times its recent median | one step at several to 30 times its median: a bad batch |
| update RMS per unit learning rate | a little below 0.229 for every matrix | half of that: $\epsilon$ as large as $\sqrt{\hat v}$ |
| largest attention logit | a few tens, not growing | hundreds and more within a few hundred steps: a rate too high for a model without a bound on the logit |
| smallest attention entropy | at the preset's rate 1.5 nats or more at the end of the stable phase; with QK-norm above 0.6 at every rate and step | below 0.1 nats: collapsed attention |
| validation loss | falls, and the decay adds a last 0.1 nats; differences of less than several seed spreads (0.012 nats) are noise | 1 to 3 nats behind the paired run, finite throughout: collapsed attention |
| MFU | flat, at a value that belongs to this model on this machine | dips that no other column shares: look at the machine |

One setting was never varied in any run that a GPU trained for this
section, healthy or collapsed: every matrix product was computed in
sixteen-bit floating point. The same GPUs also multiply in eight bits, and
newer ones in four. Whether a run survives that arithmetic, and what it
gains, is the next question.

### Summary <a id="summary-2" name="summary-2"></a>

A pretraining run is read through its log, and most columns of a log have
a value that can be computed before the run starts: the parameter count,
the FLOPs per token and with them the MFU, the loss at initialization, the
size of an AdamW update when the gradient is noise. Our reference run, a
decoder with 138M parameters trained on 3.15B tokens, matched each
prediction and did nothing else of note; its checkpoints, weight averaging
and the decay were read against the seed spread of a small preset. Without
a bound on the attention logit the usable range of learning rates is
narrow. Beyond it attention collapses without a NaN or an error, so that
the loss shows only a run that learns slowly, while the attention entropy
and the largest logit show why. QK-norm and QK-clip remove the failure where
gradient clipping and a longer warmup do not, and since the largest logit
grows with model size, a rate tuned on a small model has less margin on a
large one. A single bad batch is a separate failure, against which a short
memory for the squared gradient, clipping and clean data help.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **The embedding in two counts.** The tied embedding enters
   [Eq. 21.2.1](#eq_lm_ref_params) as $Vd$ parameters and
   [Eq. 21.2.2](#eq_lm_ref_flops) as $6Vd$ FLOPs per token.
    1. Explain why the input lookup costs no FLOPs while the output layer
       costs $2Vd$ in the forward pass and $4Vd$ in the backward pass.
    1. How do $N$ and $F$ change if the two matrices are untied?
    1. For the reference model, which share of $F$ is the output layer at
       $T = 4{,}096$, and which at $T = 1{,}024$? What does this say about
       the cost of a larger vocabulary for a small model?

1. **The share of the decay.** A warmup-stable-decay schedule spends the
   last fraction $\delta$ of its steps on a linear decay to zero. Ignore
   the warmup.
    1. Show that the decay holds the fraction $\delta/(2-\delta)$ of the
       sum of all learning rates, about 8% for $\delta = 0.15$.
    1. In the reference run the decay lowered the validation loss by 0.11
       nats, as much as the 2,100 steps before it. Compare the loss gained
       per unit of summed learning rate in the two stretches. What does the
       comparison say about what the decay does?

1. **QK-clip on paper.** A head has largest logit $S \gt  \tau$. QK-clip
   multiplies its query projection by $(\tau/S)^{\alpha}$ and its key
   projection by $(\tau/S)^{1-\alpha}$.
    1. Show that every logit of the head is multiplied by $\tau/S$ for any
       $\alpha$.
    1. What does the clip do to
       $\mathbf{W}\_Q^\top\mathbf{W}\_Q - \mathbf{W}\_K^\top\mathbf{W}\_K$ of
       the head? For which $\alpha$ does a head with
       $\mathbf{W}\_Q^\top\mathbf{W}\_Q = \mathbf{W}\_K^\top\mathbf{W}\_K$ keep
       this property?
    1. After the clip the largest logit on the monitored sequence is
       $\tau$. Does [Eq. 21.2.3](#eq_lm_ref_logit_bound) now bound the logits of
       the next batch by $\tau$? Use your answer to explain the value 169
       in the grid's table.

1. **Adam after one large gradient.** Assume that the gradient of a
   coordinate at step $t$ is so large that the history of both moments is
   negligible, and that all later gradients are negligible.
    1. Derive the update $(1-\beta\_1)/\sqrt{1-\beta\_2}$ in units of the
       learning rate, and show that the bias correction of the second
       moment turns the 3.2 of $\beta\_2 = 0.999$ into 1.6 at $t = 300$.
    1. Show that $k$ steps later the update is smaller by the factor
       $(\beta\_1/\sqrt{\beta\_2})^k$. After how many steps has it fallen
       below the noise value 0.229 for $\beta\_2 = 0.95$, and for
       $\beta\_2 = 0.999$ at $t = 300$?
    1. The measured excess loss lasts for more than 100 steps. Where is the
       damage stored, if not in the state of the optimizer?

1. **Update sizes away from the noise value.** Take the log of one seed of
   the small preset (the DataFrame `t1` above, or a run of your own: build
   the model with `d2l.PackedGPT.from_arch`, the stream with
   `d2l.PackedStream`, and call `pretrain` as the toy check does).
    1. Compute the update RMS per unit learning rate of every kind of
       module during warmup, in the stable phase and in the decay. Which
       modules are furthest from 0.229, and in which direction?
    1. In the plot of the reference run the embedding starts near 0.75. A
       gradient that stays the same from step to step gives an update of
       one learning rate. Explain why an update size close to 1 is to be
       expected in the first steps.
    1. Suppose that the gradients of a coordinate have mean zero, a fixed
       variance, and a correlation of $\rho^{k}$ between two steps that lie
       $k$ apart, with $-1 \lt  \rho \lt  1$. Show that the update RMS is
       $\sqrt{(1-\beta\_1)(1+\beta\_1\rho)/((1+\beta\_1)(1-\beta\_1\rho))}$
       learning rates. Which $\rho$ would account for the 0.85 of the noise
       value that the key projection shows, and how could you measure
       $\rho$ in a run?

1. **Learning rate and the largest logit.** Take the measured column of
   the size-transfer table.
    1. By which factor does the largest logit at step 300 grow when the
       learning rate doubles?
    1. Suppose that under AdamW every entry of $\mathbf{W}\_Q$ and
       $\mathbf{W}\_K$ moves by a fixed multiple of the learning rate per
       step. Which factor would you expect? Name one effect that could
       make the measured factor larger.

1. **Weight decay at a high rate.** PyTorch's AdamW multiplies the weight
   decay by the learning rate, so the baseline at the top rate of the grid
   is decayed 32 times as strongly as at the preset's rate. Predict whether
   this helps or hurts against logit growth, given that decay pulls on
   $\mathbf{W}\_Q$ and $\mathbf{W}\_K$. Then train the baseline of the small
   preset at $3.2 \times 10^{-2}$ without gradient clipping, once with
   `wd=0.1` and once with `wd=0.1 / 32`, and compare the largest logit, the
   smallest entropy and the final loss.

1. **Four ways to finish a run.** Train the small preset with a full state
   saved at step 1,297, the end of its stable phase. From this state,
   finish the run with the preset's decay of 229 steps, with a decay twice
   as long, with an exponential moving average of the weights over the
   stable phase ([Weight Averaging (EMA)](15_chapter_optimization-03-batch-size.md#subsec_practice-weight-averaging)), and with the
   average of four checkpoints. Which differences in validation loss are
   several times the seed spread of 0.012 nats?

1. **A drift of the output logits.** The step function returns `log_z`,
   the mean $\ln Z$ of the output softmax. Train the small preset with
   QK-norm at a peak rate of $8 \times 10^{-3}$ for ten times its steps,
   once with `z_loss=1e-4` and once with `z_loss=0` (about two hours on one
   GPU). Ten times the steps are a billion tokens, so take them from the
   larger token set, `data='4b'`, or accept ten passes over the preset's
   100 million. Does $\ln Z$ drift apart in the two runs, and does the
   validation loss show a difference of several seed spreads?

1. **Muon on the small preset (open).** Replace AdamW by the Muon
   optimizer of [Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon) for the matrices of the small preset and
   tune the learning rate of both optimizers. How many steps does each need
   to reach the final loss of the AdamW runs in this section? Is the ratio
   consistent with the factor of 1.4 that
   Wen et al. (2025) report for models of 0.1 billion
   parameters?

## Low-Precision Training <a id="sec_lm_low_precision" name="sec_lm_low_precision"></a>

Every run of [Section 21.2](#sec_lm_reference_model) computed its matrix products
in sixteen bits, and we did not give the matter a thought. The recipe was
that of [Section 5.5](10_chapter_builders-guide.md#sec_numerics): the weights are kept in fp32 and the
products run in bf16, where an operand takes half the bytes and the tensor
cores multiply at twice the rate ([Section 13.4](19_chapter_computational-performance.md#sec_memory_precision)).

It is natural to ask whether the width of a number can be halved again, and
the hardware suggests that it can. The GPUs that trained the reference model
also multiply eight-bit floating-point numbers, fp8 for short, and their
datasheet lists twice the bf16 rate for them ([Table: Four widely deployed GPUs](19_chapter_computational-performance.md#tab_gpu_specs)). The
generation after them multiplies four-bit numbers. All of this is recent.
The two fp8 formats were proposed in 2022
(Micikevicius et al., 2022), and reports of large models
pretrained in eight and in four bits followed in 2024 and 2025
(Liu et al., 2024; Abecassis et al., 2025).

Two questions stand between us and that factor of two. An eight-bit number
has 256 codes and a four-bit number has 16. Can the activations, weights
and gradients of a transformer be written with so few values without harm
to the loss? And if they can, how much of the factor arrives at the end of
a training step, in which the matrix products are one item among several?

Each answer rests on an idea that we have met before. The first is loss
scaling ([Loss Scaling for fp16](10_chapter_builders-guide.md#subsec_loss_scaling)), which multiplied small gradients
by a constant so that they landed where fp16 has values. A format with
sixteen values needs such a constant for every tensor that it holds. We
call it the *scale* of the tensor, and the format is as good as its scale:
one large entry can stretch the scale so far that the small entries fall
between zero and the first value of the format. The second is the
observation behind Amdahl's law ([Section 13.5](19_chapter_computational-performance.md#sec_multi_gpu)): a faster matrix
product shortens only the part of the step that is a matrix product.

We begin by rounding a single tensor. We end by training one model in
sixteen bits, in eight, and in four bits that we have to simulate because
our GPUs lack them, and by timing it. The format and the datasheet will not
come out of this equally well.

<a id="low-precision-imports" name="low-precision-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

Let us look at the problem before we name its parts. The next cell takes the
input of the feed-forward layer in the middle block of the reference model
([Section 21.2](#sec_lm_reference_model)) for four validation sequences of 1,024
tokens. It rounds this tensor into an eight-bit format called E4M3 and into a
four-bit format called E2M1, each with one scale for the whole tensor and
again with a scale of its own for every small block of values. The two
functions that do the rounding are written out later in this section. For
each case the cell prints the share of non-zero entries that come back as
zero, and the *normalized mean squared error* (NMSE), the squared error of
the rounding divided by the squared size of the tensor.

<a id="low-precision-opening" name="low-precision-opening"></a>

```python
%%tab pytorch
model = d2l.load_reference_models([6000])[6000]  # the reference run's end
X = d2l.mlp_input(model, block=len(model.blks) // 2, n_seqs=4, T=1024)

def dequant(q_scale):  # fp8 values times their scales, back in fp32
    q, scale = q_scale
    return q.float() * scale

casts = [('E4M3', 'one per tensor', dequant(d2l.fp8_quant(X))),
         ('E4M3', 'per 1x128 tile',
          dequant(d2l.fp8_quant(X, granularity='block1x128'))),
         ('E2M1', 'one per tensor',
          d2l.fake_quant_fp4(X.flatten(), X.numel(), scale='fp32')),
         ('E2M1', 'per 16 (NVFP4)', d2l.fake_quant_fp4(X))]
print(f'{"format":>6} {"scale":>15} {"zeroed":>7} {"NMSE":>7}')
for fmt, scale, Q in casts:
    Q = Q.reshape(X.shape)
    zeroed = ((Q == 0) & (X != 0)).float().mean()
    nmse = ((Q - X) ** 2).sum() / (X ** 2).sum()
    print(f'{fmt:>6} {scale:>15} {zeroed:>7.1%} {nmse:>7.4f}')
```

The four-bit rows show the problem. With one scale for the tensor, E2M1
returns more than half of the entries as zero, and its NMSE is 0.14, a
seventh. With one scale per block of 16 values, fewer than a tenth of the
entries are lost and the error is below 1%. Nothing about the format
changed between these two rows, only the places where its few values were
put. The eight-bit rows look different. E4M3 loses almost nothing under
either scale (the share rounds to 0.0%), and its error is below a
thousandth. Eight bits have range to spare on this tensor, and four bits
have none.

### Operands and Formats <a id="operands-and-formats" name="operands-and-formats"></a>

#### Three GEMMs per Linear Layer <a id="three-gemms-per-linear-layer" name="three-gemms-per-linear-layer"></a>

Most of the arithmetic of a transformer is done by its linear layers, and a
linear layer performs three matrix products per training step. The libraries
that compute such a product call it a *GEMM*, for general matrix
multiplication, and we adopt the name. For an input $\mathbf{X}$ with one row
per token and a weight matrix $\mathbf{W}$, the forward pass computes
$\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$. The backward pass receives the
gradient of the loss with respect to $\mathbf{Y}$, which we write
$\textrm{d}\mathbf{Y}$ as the code does, and computes two more products,

$$
\textrm{d}\mathbf{X} = \textrm{d}\mathbf{Y}\\,\mathbf{W}
\qquad\textrm{and}\qquad
\textrm{d}\mathbf{W} = \textrm{d}\mathbf{Y}^\top\mathbf{X}.
$$

The first hands the gradient to the layer below, and the second is the
gradient of the weights. There are three GEMMs, then, and three operands,
$\mathbf{X}$, $\mathbf{W}$ and $\textrm{d}\mathbf{Y}$, each of which enters
two of the products. Low-precision training rounds these three operands into
the narrow format before the products are computed. Such a rounding is
called a *cast*. The products themselves come back in sixteen bits, and
everything else in the step stays as it was.

Which format should each operand get? There are two eight-bit layouts
([Section 13.2](19_chapter_computational-performance.md#sec_hardware)). *E4M3* has four exponent bits and three mantissa
bits. It offers eight values per power of two over about 18 powers of two,
and its largest value is 448. *E5M2* has five exponent bits and two mantissa
bits, hence four values per power of two over about 32 powers of two, up to
57,344. The first is the precise format and the second the wide one. The
proposal that introduced them (Micikevicius et al., 2022)
gives E4M3 to $\mathbf{X}$ and $\mathbf{W}$ and E5M2 to
$\textrm{d}\mathbf{Y}$, on the grounds that the entries of a gradient
spread over many more orders of magnitude than those of an activation.
Swapping the two is an easy mistake to make, and Exercise
[Range and precision](#ex_lm_low_precision-formats) asks what it costs. Not every recipe
follows this assignment, and we return to it as soon as we have said how a
scale is chosen.

The operands are not the only tensors of a training step.
[Table: Formats of the tensors in fp8 training](#tab_lm_lowp_where) lists those that are cast and those that are
not.

Formats of the tensors in fp8 training.

<a id="tab_lm_lowp_where" name="tab_lm_lowp_where"></a>

| Tensor | Format | Reason |
|---|---|---|
| $\mathbf{X}$ and $\mathbf{W}$ of the linear layers in the blocks | E4M3 | precision: eight values per power of two |
| $\textrm{d}\mathbf{Y}$ of the same layers | E5M2, or E4M3 under the finer scales of the next subsection | range: the entries of a gradient differ by orders of magnitude |
| the three products $\mathbf{Y}$, $\textrm{d}\mathbf{X}$, $\textrm{d}\mathbf{W}$ | bf16 | only the operands are narrow |
| embedding, output head, normalization, attention scores and their softmax | bf16 or fp32 | no product with a weight matrix, or found sensitive to rounding |
| loss | fp32 | as in mixed precision |
| master weights and the two moments of AdamW | fp32 | each accumulates increments far smaller than one step of a narrow format |

The last two rows are the mixed-precision recipe of
[Section 13.4](19_chapter_computational-performance.md#sec_memory_precision) with its 16 bytes per parameter, and
low-precision training changes nothing there. The fourth row holds the
operators that the published recipes leave alone
(Liu et al., 2024; Abecassis et al., 2025), and most of them
have a reason that fits into a clause. The embedding is a lookup, and
normalization and the softmax are sums and elementwise operations: none of
them contains a product that a narrow format could speed up. The output
head is a product, and a large one, but its result goes straight into the
loss. For the attention scores the reports offer experience in place of an
argument: the operators of this row were found sensitive to rounding, and
several of them cost so little that nothing would be gained by converting
them.

One confusion should be cleared away here. A checkpoint that is *stored* in
eight bits is a compressed file, and a model that computes its forward pass
in eight bits is a technique for inference. Neither is fp8 training, in
which the three GEMMs of every step run on eight-bit operands while the
optimizer keeps updating fp32 weights.

#### Casting to fp8 <a id="casting-to-fp8" name="casting-to-fp8"></a>

A cast needs a scale, because the values of a format sit at fixed places and
the data does not. Let $Q$ be the largest value of the format, 448 for E4M3.
The cast finds the largest magnitude in the tensor, which the code calls
`amax`, sets the scale to $s = \textrm{amax}/Q$, and rounds $x/s$ to the
nearest value of the format. Two things can go wrong with an entry. If
$|x|/s$ exceeds $Q$, the entry *saturates* at $Q$. This cannot happen when
the scale was computed from the tensor itself, but it can when the scale
comes from somewhere else. And if $|x|/s$ is below half the smallest positive
value of the format, the entry *underflows* to zero. For E4M3 that threshold
is $2^{-10}$, so an entry is lost only if it is some 460,000 times smaller
than the largest entry of its tensor. This is why the opening's tensor lost
next to nothing in eight bits.

Two choices remain. The first is the *granularity* of the scale: one for the
tensor, one per row, or one per tile. DeepSeek-V3, a large model whose fp8
training is documented in the open, scales activations in tiles of
$1 \times 128$ values and weights in blocks of $128 \times 128$
(Liu et al., 2024). Granularity also settles the question of
formats that we left open above. A scale per row or per tile follows the
data closely and so supplies the range that E4M3 lacks. Recipes with such
scales give E4M3 to all three operands, and E5M2 for the gradient is found
where one scale has to serve a whole tensor.

The second choice is when the largest magnitude is measured. *Current
scaling* measures it on the tensor that is being cast, which costs a pass
over the tensor before the pass that rounds it. *Delayed scaling* uses the
largest of the maxima of recent steps, 16 of them in our code. That saves
the extra pass, at the risk that the tensor has grown in the meantime. The
function `fp8_quant` implements both choices. Its helper `d2l._fp8_tiles`
reshapes the tensor into one row per tile, and the conversion `.to(dtype)`
in the line before the return rounds to the nearest value.

<a id="low-precision-fp8-quant" name="low-precision-fp8-quant"></a>

```python
%%tab pytorch
#@save
def fp8_quant(x, fmt='e4m3', granularity='tensor', scale_mode='current',
              state=None):
    """Cast x to fp8: (q, scale) with q.float() * scale ≈ x. One scale per
    tensor, row, 1x128 tile or 128x128 block; current scaling takes the
    amax of x, delayed scaling the largest of the last 16 amaxes kept in
    state (a dict the call updates)."""
    dtype = {'e4m3': torch.float8_e4m3fn, 'e5m2': torch.float8_e5m2}[fmt]
    fmax = torch.finfo(dtype).max  # 448 (E4M3) or 57,344 (E5M2)
    tiles, untile = d2l._fp8_tiles(x.detach().float(), granularity)
    amax = tiles.abs().amax(-1, keepdim=True)  # one per tile
    if scale_mode == 'delayed':  # state: the caller's dict, kept per operand
        if state is None:
            raise ValueError('delayed scaling needs a state dict')
        history = state.get('amax', amax.expand(16, *amax.shape))
        state['amax'] = torch.cat([history[1:], amax[None]])
        amax = history.amax(0)  # from the earlier calls only
    scale = amax.clamp(min=1e-12) / fmax
    q = (tiles / scale).clamp(-fmax, fmax).to(dtype)  # saturate, round
    return untile(q), untile(scale)
```

### Scaling Granularity and the Block-Scaling Error <a id="scaling-granularity-and-the-block-scaling-error" name="scaling-granularity-and-the-block-scaling-error"></a>

How much does a scale per block gain, and how small must a block be? For the
four-bit format the question can be answered on paper, because its grid is
small enough to write down. The answer also explains both halves of the
opening's table.

#### Error against Block Size <a id="error-against-block-size" name="error-against-block-size"></a>

E2M1 has a sign bit, two exponent bits and one mantissa bit. Its
non-negative values are

$$0,\ 0.5,\ 1,\ 1.5,\ 2,\ 3,\ 4,\ 6.$$

There is no 5 and no 2.5; the list is complete. The largest value is
$Q = 6$, and the spacing $\Delta$ between neighbours is 0.5 up to 2, then 1
up to 4, then 2. A block of values receives the scale
$s = \max\_i |x\_i| / Q$, and an entry $x$ of the block lands at $z = |x|/s$
on the grid. Rounding to the nearest grid value makes an error of at most
half the spacing at $z$. If we take the error to be uniformly distributed
over that range, which is reasonable as long as the data is spread over
many grid values, its mean square is that of a uniform distribution of
width $s\Delta(z)$:

$$\mathbb{E}\bigl[(\hat{x} - x)^2\bigr] \approx \frac{s^2\\,\Delta(z)^2}{12}.$$

<p align="right">(21.3.1)</p>

<a id="eq_lm_lowp_uniform" name="eq_lm_lowp_uniform"></a>

In words, the error of an entry is set by the spacing of the grid where the
entry lands, times the scale of its block. The grid has two parts, and they
behave differently.

From $z = 1$ upward the grid is that of a floating-point number with $m$
mantissa bits, here $m = 1$: between a power of two $2^e$ and the next one,
the spacing is $\Delta = 2^{-m}\\,2^e$. For an entry in that range the ratio
$\Delta/z$ lies between $2^{-m}/2$, just below the next power of two, and
$2^{-m}$, at $2^e$ itself. Now $x = sz$, so by [Eq. 21.3.1](#eq_lm_lowp_uniform)
the error is $\Delta^2/(12 z^2)$ times $x^2$, which lies between
$2^{-2m}/48$ and $2^{-2m}/12$. The scale has cancelled. Every entry is wrong
by about the same fraction of itself, wherever the scale puts it, and we
call this the *relative regime*. For E2M1 the fraction of $x^2$ ranges from
0.005 to 0.021.

Below $z = 1$ the spacing no longer shrinks with the entry. It stays at the
smallest spacing of the grid, $\Delta\_{\min} = 0.5$, and the error is
$s^2\Delta\_{\min}^2/12 = s^2/48$ however small the entry. This is the
*absolute regime*, and it is the only place where the scale enters. An
entry far below its scale is charged an error that takes no account of its
size, and most of what goes wrong with four bits goes wrong here.

The formula can be checked against the opening at once. E4M3 has $m = 3$, so
its relative regime predicts an NMSE between 0.0003 and 0.0013. The table
showed 0.0007 and 0.0005. The eight-bit rows were the relative regime and
nothing else.

Now let the block grow. The largest of $K$ Gaussian magnitudes rises slowly
with $K$: on average it is about 2.1 standard deviations for $K = 16$, 2.8
for $K = 128$ and 3.4 for $K = 1{,}024$. A larger maximum means a larger
scale, and a larger scale pushes more of the block into the absolute regime
and charges it more there. The next cell rounds $2^{20}$ Gaussian values in
blocks of 8 to 1,024 with `fake_quant_fp4`, the simulator that we write out
in the next section, here with exact scales. It compares the measured NMSE
with the model, which charges every entry the error
[Eq. 21.3.1](#eq_lm_lowp_uniform) for the spacing at its place. We expect an
error of about 1%, inside the range of the relative regime, that rises
slowly.

<a id="low-precision-block-error" name="low-precision-block-error"></a>

```python
%%tab pytorch
x = torch.randn(2 ** 20, generator=torch.Generator().manual_seed(0))
BLOCKS = [8, 16, 32, 64, 128, 256, 512, 1024]

def model_nmse(x, block):
    """The uniform-error model: each value's error spread over its cell."""
    xb = x.reshape(-1, block)
    s = xb.abs().amax(-1, keepdim=True) / 6  # the block's scale
    z = xb.abs() / s                          # in grid units, 0 to 6
    cell = torch.where(z < 2, 0.5, torch.where(z < 4, 1.0, 2.0))
    return float(((s * cell) ** 2 / 12).sum() / (xb ** 2).sum())

fp32_scales = lambda xb, b: d2l.fake_quant_fp4(xb, b, scale='fp32')
measured = [d2l.block_nmse(x, fp32_scales, b) for b in BLOCKS]
modelled = [model_nmse(x, b) for b in BLOCKS]
ratio = [m / e for m, e in zip(modelled, measured)]
assert 1 < ratio[-1] < ratio[0] < 1.65  # claim 2: the ratio falls toward 1
print(f'{"block":>5} {"measured":>9} {"model":>7} {"ratio":>6}')
for b, e, m, r in zip(BLOCKS, measured, modelled, ratio):
    print(f'{b:>5} {e:>9.4f} {m:>7.4f} {r:>6.2f}')
d2l.plot(BLOCKS, [measured, modelled], 'block size', 'NMSE',
         legend=['measured', 'model'], xscale='log', fmts=('-o', '--s'),
         figsize=(4.5, 3))
```

The error grows from 0.7% for blocks of 8 to 1.3% for blocks of 1,024. It
does not even double while the block grows 128-fold, so Gaussian data is
forgiving about the block size. The model is too pessimistic, by 58% for
the smallest blocks and by 5% for the largest. For small blocks one entry
is responsible. The block's largest entry is stored exactly, since the
scale was chosen to put it on 6, whereas the model charges it for the
widest spacing, $s^2/3$, which is sixteen times the charge of an entry in
the absolute regime. One entry in 8 makes a difference to the average. One
in 1,024 does not, and the few percent that remain for large blocks come
from the top of the grid, between 4 and 6. The Gaussian density falls so
steeply there that the entries are not spread evenly between the two grid
values, as the model assumes.

#### A Single Outlier <a id="a-single-outlier" name="a-single-outlier"></a>

Gaussian blocks are the friendly case. What ruined the four-bit cast of the
opening was a tensor whose largest entry lay far outside the bulk of the
others. Transformers are known for such entries: in large language models a
handful of activations exceed the typical one by several orders of
magnitude (Sun et al., 2024). The smallest instance of the
problem is a block with one outlier. Let the entries of a block have
standard deviation $\sigma$, except for one of size $\rho\sigma$. The
outlier sets the scale, $s = \rho\sigma/Q$. Once $\rho$ is 8 or more,
almost every other entry lies below $2s$, where the spacing is
$s\Delta\_{\min}$, and by [Eq. 21.3.1](#eq_lm_lowp_uniform) each of them has a
mean squared error of $s^2\Delta\_{\min}^2/12$. Divided by their variance
$\sigma^2$ this is

$$
\textrm{NMSE} \approx \frac{\rho^2\\,\Delta\_{\min}^2}{12\\,Q^2} = \frac{\rho^2}{1728}.
$$

<p align="right">(21.3.2)</p>

<a id="eq_lm_lowp_outlier" name="eq_lm_lowp_outlier"></a>

The error of the bystanders grows with the square of the outlier: 0.037 for
$\rho = 8$ and four times as much for $\rho = 16$. A second effect can be
predicted as well. An entry is rounded to zero when it lies below half the
first grid step, $s/4 = \rho\sigma/24$. At $\rho = 24$ this threshold is one
standard deviation, and about two thirds of all Gaussian values lie within
one standard deviation of zero. The cell builds 10,000 blocks of 16 with one
outlier each. It reports the NMSE of the other 15 entries next to
[Eq. 21.3.2](#eq_lm_lowp_outlier), and the share of them that was rounded to zero.

<a id="low-precision-outlier" name="low-precision-outlier"></a>

```python
%%tab pytorch
B, N_BLOCKS = 16, 10_000
gen = torch.Generator().manual_seed(1)

def outlier_blocks(rho):  # blocks of 16 with one rho-sigma outlier each
    xb = torch.randn(N_BLOCKS, B, generator=gen)
    xb[:, 0] = rho
    q = d2l.fake_quant_fp4(xb, B, scale='fp32')
    rest, q = xb[:, 1:], q[:, 1:]  # the values the outlier's scale crushes
    return float(((q - rest) ** 2).sum() / (rest ** 2).sum()), float(
        (q == 0).float().mean())

print(f'{"ρ":>3} {"model":>7} {"measured":>9} {"zeroed":>7}')
for rho in (8, 16, 24, 32):
    nmse, zeroed = outlier_blocks(rho)
    formula = rho ** 2 / 1728  # rho^2 Delta_s^2 / (12 Q^2)
    if rho <= 16:
        assert abs(nmse / formula - 1) < 0.1  # claim 3
    print(f'{rho:>3} {formula:>7.4f} {nmse:>9.4f} {zeroed:>7.0%}')
```

Formula and measurement agree to within 2% up to $\rho = 24$. The zeroed
shares of 26%, 49%, 68% and 82% are the probabilities that a standard normal
variable lies within $\rho/24$ of zero. At $\rho = 32$ the formula
overshoots by 8%, because an entry that has been rounded to zero is wrong by
its own size and by no more, which the uniform model does not know.
Nothing special happens to the error at $\rho = 24$. Typical entries begin
to vanish there, and the error keeps growing beyond it, towards 1.

We can now read the opening's four-bit rows. An NMSE of 0.143 under one
scale is what [Eq. 21.3.2](#eq_lm_lowp_outlier) gives for $\rho \approx 16$: seen
through a single scale, that activation tensor behaved like one block with
an outlier of sixteen standard deviations. In blocks of 16 its NMSE was
0.0087, no worse than that of the Gaussian blocks of 16 in the table above.
Few blocks contain a large entry, and where one does, it harms its fifteen
neighbours and nobody else. A block scale does not remove the damage that
an outlier does. It confines it.

### Four-Bit Formats <a id="four-bit-formats" name="four-bit-formats"></a>

#### A Simulator for MXFP4 and NVFP4 <a id="a-simulator-for-mxfp4-and-nvfp4" name="a-simulator-for-mxfp4-and-nvfp4"></a>

Two four-bit formats are in use. Both store E2M1 values with one scale per
block ([Section 13.2](19_chapter_computational-performance.md#sec_hardware)), and they differ in the size of the block and
in the format of the scale. *MXFP4*, from the microscaling formats of the
Open Compute Project (Rouhani et al., 2023), uses blocks of 32 and
a scale that is a power of two, stored in eight bits. With the scale shared
among 32 values, that comes to 4.25 bits per value. *NVFP4* uses blocks of
16 and a scale in E4M3, under one further fp32 scale for the whole tensor
that brings the block scales into E4M3's range. That comes to 4.5 bits per
value.

The format of the scale matters more than one might expect. A power of two
is the cheapest scale to apply, since it only shifts an exponent, but it is
a coarse one. The usual rule, which our simulator follows, sets it to
$2^{\lfloor\log\_2 \textrm{amax}\rfloor - 2}$. The formula can be forgotten.
Its consequence should not be: the largest entry of a block lands anywhere
between 4 and 8 on a grid that ends at 6, so in some blocks the largest
entry, of all entries, is clipped. An E4M3 scale has three mantissa bits
and misses the intended scale by at most one part in sixteen. We measure
below what the difference costs.

Our GPUs multiply neither format. What any machine can do is *fake
quantization*: round a tensor onto the grid of the format and write the
result back in a wide type. The function `fake_quant_fp4` does this. It
answers questions about numerics, such as the error of a cast and its effect
on a loss. It says nothing about speed or memory, and a model trained
through it is not trained in four bits in any sense that a budget would
notice. Besides rounding to nearest, the function offers *stochastic
rounding*, which rounds up with a probability equal to the position of the
value between its two neighbours on the grid, so that the result is correct
on average. Why anyone would want noise in a rounding rule will become clear
two subsections further on.

<a id="low-precision-fake-quant" name="low-precision-fake-quant"></a>

```python
%%tab pytorch
#@save
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # the non-negative values

#@save
def fake_quant_fp4(x, block=16, scale='e4m3', rounding='rtn', dim=-1,
                   tensor_scale=True, generator=None):
    """x rounded to E2M1 times one scale per `block` values along dim.
    Scales: 'fp32'; 'e4m3' (NVFP4, under an fp32 tensor scale); 'pow2'
    (MXFP4's E8M0). Rounding: to nearest, ties to even ('rtn'), or
    stochastic ('sr')."""
    xt = x.float().movedim(dim, -1)
    xb = xt.reshape(-1, block)
    amax = xb.abs().amax(-1, keepdim=True)
    s = amax / 6  # the block's largest value lands on 6
    if scale == 'e4m3':  # block scales in E4M3, times one fp32 scale
        t = s.amax() / 448 if tensor_scale else s.new_ones(())
        t = torch.where(t > 0, t, 1.0)
        s = (s / t).to(torch.float8_e4m3fn).float() * t
    elif scale == 'pow2':  # 2^(floor(log2 amax) - 2): the top may clip
        s = torch.exp2(torch.floor(torch.log2(amax)) - 2)
    z = torch.where(s > 0, xb.abs() / s, 0.0).clamp(max=6)  # grid units
    grid = torch.tensor(E2M1, device=x.device)
    i = (torch.bucketize(z, grid, right=True) - 1).clamp(max=6)
    lo, hi = grid[i], grid[i + 1]  # the grid values around z
    frac = (z - lo) / (hi - lo)
    if rounding == 'sr':  # up with probability frac: unbiased
        up = frac > torch.rand(z.shape, generator=generator, device=z.device)
    else:  # to nearest; a tie goes to the even code (even index), as in E2M1
        up = (frac > 0.5) | ((frac == 0.5) & (i % 2 == 1))
    q = torch.where(up, hi, lo) * torch.sign(xb) * s
    return q.reshape(xt.shape).movedim(-1, dim).to(x.dtype)

#@save
def block_nmse(x, quantizer, block):
    """||Q(x) - x||^2 / ||x||^2 with Q = quantizer(blocks, block)."""
    xb = x.float().reshape(-1, block)
    return float(((quantizer(xb, block) - xb) ** 2).sum() / (xb ** 2).sum())
```

Later chapters reuse this simulator, so it should be tested. Values that
already lie on the grid must come back unchanged, rounding to nearest
applied twice must equal rounding once, and the mean of many stochastic
roundings must return the input. The cell checks all three and then
compares the three kinds of scale on Gaussian blocks of 16.

<a id="low-precision-fp4-checks" name="low-precision-fp4-checks"></a>

```python
%%tab pytorch
gen = torch.Generator().manual_seed(2)
on_grid = torch.tensor(E2M1 + tuple(-v for v in E2M1)) / 4  # 16 values
exact = all(torch.equal(fake_quant_fp4(on_grid, 16, s), on_grid)
            for s in ('fp32', 'pow2'))
DRAWS = 10 ** 5
v = torch.tensor([0.3, 1.2, 2.5, 4.7])  # between grid values (scale 1)
blocks = torch.cat([v, torch.tensor([6.0]), torch.zeros(11)]).repeat(DRAWS, 1)
mean = fake_quant_fp4(blocks, 16, 'fp32', 'sr', generator=gen)[:, :4].mean(0)
bias = float(((mean - v) / v).abs().max())
x = torch.randn(2 ** 20, generator=gen)
q = fake_quant_fp4(x)
idempotent = torch.equal(fake_quant_fp4(q), q)
n_fp32, n_e4m3, n_pow2 = (  # NMSE per scale format, blocks of 16
    block_nmse(x, lambda xb, b, s=s: fake_quant_fp4(xb, b, s), 16)
    for s in ('fp32', 'e4m3', 'pow2'))
assert exact and idempotent and bias < 0.01  # claim 5
assert n_e4m3 / n_fp32 < 1.06 and 1.3 <= n_pow2 / n_e4m3 <= 2.5  # claim 4
print(f'on-grid: {"exact" if exact else "not exact"}')
print(f'stochastic rounding bias: {bias:.1%} ({DRAWS:,} draws)')
print(f'round-to-nearest idempotent: {idempotent}')
print(f'NMSE fp32 / E4M3 scale / power-of-two (block 16): '
      f'{n_fp32:.4f} / {n_e4m3:.4f} / {n_pow2:.4f}')
print(f'power-of-two vs E4M3: ×{n_pow2 / n_e4m3:.1f}')
```

The checks pass, and the mean of 100,000 stochastic roundings is off by a
small fraction of a percent. An E4M3 scale costs about 2% in error against
an exact scale, 0.0091 against 0.0089, so eight bits per block are enough
for the scale. The power-of-two scale makes the error 1.5 times larger. All
three were measured with blocks of 16, so this is the effect of the scale
alone, and the larger blocks of MXFP4 come on top of it. In their own
training runs, the authors of the NVFP4 recipe found that MXFP4 needed
about a third more tokens to reach the loss of NVFP4
(Abecassis et al., 2025).

#### Hadamard Rotation <a id="hadamard-rotation" name="hadamard-rotation"></a>

If an outlier does the damage, why not remove it before the cast? A rotation
can. Let $\mathbf{H}$ be an orthogonal matrix, $\mathbf{H}\mathbf{H}^\top =
\mathbf{I}$. A matrix product does not change when both operands are rotated
along the dimension that the product sums over, since
$(\mathbf{A}\mathbf{H})(\mathbf{B}\mathbf{H})^\top =
\mathbf{A}\mathbf{B}^\top$. And a rotation that mixes all coordinates
equally spreads one large entry over all of them. The *Hadamard matrix* of
size $n$, whose entries are all $\pm 1/\sqrt{n}$, is such a rotation, and
apart from the factor $1/\sqrt{n}$ applying it takes additions and
subtractions only. It has one weakness. An input that happens to line up
with one of its rows, a constant vector for instance, is turned into a
single spike, the opposite of what we want. Flipping the signs of its
columns at random makes such an accident unlikely, and the result is called
a *random Hadamard transform*. The NVFP4 recipe applies one of size 16 to
the two operands of the weight-gradient GEMM, whose sum runs over the
tokens (Abecassis et al., 2025).

Let us try the idea on the case that we understand, the block of 16 with one
outlier of 16 standard deviations. The cell quantizes the block as it is,
and again after a rotation, which it undoes afterwards. It reports the NMSE
of the outlier, of the other 15 entries and of the whole block. What should
we expect? The rotation turns the outlier into sixteen entries of size
$4\sigma$, to which the rotated small entries add noise of standard
deviation $\sigma$. No entry is near zero any more, so nothing should be
rounded to zero. But every entry now sits in the upper half of the grid,
where the spacing of E2M1 is widest.

<a id="low-precision-hadamard" name="low-precision-hadamard"></a>

```python
%%tab pytorch
gen = torch.Generator().manual_seed(3)
H = d2l._hadamard(16, generator=gen)  # random column signs
orth_err = float((H @ H.T - torch.eye(16)).abs().max())
assert orth_err < 1e-6
xb = torch.randn(10_000, 16, generator=gen)
xb[:, 0] = 16  # one outlier of 16 standard deviations per block
q_plain = fake_quant_fp4(xb)
q_rot = fake_quant_fp4(xb @ H.T) @ H  # rotate, quantize, rotate back

def part_nmse(q, cols):  # the NMSE of the values in columns cols
    return float(((q - xb)[:, cols] ** 2).sum() / (xb[:, cols] ** 2).sum())

print(f'max |H Hᵀ − I| = {orth_err:.0e}')
print(f'{"NMSE of":>14} {"plain":>7} {"rotated":>8}')
for part, cols in (('the outlier', [0]), ('the other 15', slice(1, None)),
                   ('the block', slice(None))):
    print(f'{part:>14} {part_nmse(q_plain, cols):>7.4f} '
          f'{part_nmse(q_rot, cols):>8.4f}')
```

The matrix is orthogonal, and the rotation made the block worse. Its NMSE
rises by about a third, the error on the fifteen small entries rises by a
quarter, and the outlier, which the block scale had stored exactly, now
carries an error of its own. The scale per block had already confined the
outlier to its block. Inside that block the rotation exchanges fifteen
entries in the finely spaced bottom of the grid for sixteen entries in its
coarsely spaced top. What it should remove, by the arithmetic above, is the
zeros, which were half of the small entries of such a block in the previous
table. The cell does not print that share. Nor does it measure whether an
error that is spread evenly over a block harms training less than small
entries that are set to zero again and again.

One block is therefore no evidence for the recipe, and we do not offer it as
any. The test also leaves out two things that the recipe has: the rotated
gradient is rounded stochastically there, and what counts in training is
the error of the product $\textrm{d}\mathbf{W}$, to which both operands
contribute, not the error of one operand. The evidence for the rotation is
its authors' ablation. On their model of 12 billion parameters the loss
becomes worse when the transform is removed from the weight-gradient GEMM.
On the other two GEMMs the transform degraded a model of 1.2 billion
parameters, and the authors suspect that it adds rounding error which
offsets the removal of outliers, the effect that our block shows. They add
that smaller models, trained on fewer tokens, may not need every part of
the recipe (Abecassis et al., 2025). Our four-bit layer
includes the rotation because the recipe does.

#### Stochastic Rounding for Gradients <a id="stochastic-rounding-for-gradients" name="stochastic-rounding-for-gradients"></a>

Rounding to nearest has a blind spot. We met it in [Section 5.5](10_chapter_builders-guide.md#sec_numerics)
as the reason for fp32 master weights: an update smaller than half a grid
step leaves a value where it was, every time. The master weights are safe
in fp32, but in four-bit training the blind spot returns one stage
earlier, in the gradient. A contribution to $\textrm{d}\mathbf{Y}$ that is
small against the scale of its block is rounded to zero before the
products are computed, and it is rounded to zero again in every later step
in which it recurs. The fp32 weights add up faithfully whatever they are
given, and this contribution they are never given. Rounding to nearest
makes the same error every time, and equal errors add up.

Stochastic rounding exchanges this bias for noise. Since a value that lies
a fraction $f$ of the way from one grid value to the next is rounded up
with probability $f$, each rounded value is right on average, the errors of
different steps largely cancel, and the sum arrives. The cell keeps a running sum
on the grid and adds 10,000 contributions of 0.2 grid steps to it, rounding
after every addition, once with each rule. Because the sum is a grid value
at all times, this is the same as rounding each contribution and adding
the results without error, which is what fp32 weights do with a rounded
gradient. The exact sum is 2,000 steps.

<a id="low-precision-sr-sum" name="low-precision-sr-sum"></a>

```python
%%tab pytorch
N_UPDATES, DELTA = 10_000, 0.2  # updates, each 0.2 of a grid step
u = torch.rand(N_UPDATES, generator=torch.Generator().manual_seed(4))
w_rtn, w_sr, rtn, sr = 0.0, 0.0, [], []
for k in range(N_UPDATES):
    w_rtn = round(w_rtn + DELTA)  # to the nearest grid value
    w_sr = math.floor(w_sr + DELTA + float(u[k]))  # up with prob. 0.2
    rtn.append(w_rtn)
    sr.append(w_sr)
exact = [DELTA * (k + 1) for k in range(N_UPDATES)]
assert w_rtn == 0  # claim 5: round-to-nearest loses every update
print(f'sum of {N_UPDATES:,} updates of {DELTA} steps: RTN {w_rtn:.1f}, '
      f'SR {w_sr:.1f} (exact {exact[-1]:,.0f})')
d2l.plot(list(range(1, N_UPDATES + 1)), [exact, sr, rtn], 'updates',
         'sum (grid steps)', legend=['exact', 'stochastic', 'to nearest'],
         fmts=('k:', '-', '--'), figsize=(4.5, 3))
```

Rounding to nearest ends where it started, after ten thousand
contributions. Stochastic rounding arrives within a few steps of 2,000, and
in the plot its line cannot be told from the exact one. What it adds is
noise: Exercise [Stochastic rounding](#ex_lm_low_precision-sr) shows that a deviation of
about 40 steps would have been unremarkable here. This is why the recipe
rounds gradients stochastically and everything in the forward pass to
nearest. A gradient is summed over thousands of steps, in which noise
averages out and a bias does not. The forward pass has no such sum,
stochastic rounding doubles its squared error on average, and the recipe's
authors report that training diverges when activations or weights are
rounded this way (Abecassis et al., 2025).

### Low-Precision Linear Layers <a id="low-precision-linear-layers" name="low-precision-linear-layers"></a>

#### The fp8 Layer <a id="the-fp8-layer" name="the-fp8-layer"></a>

We have casts, and we need layers that use them. `Fp8Linear` is an
`nn.Linear` whose three GEMMs run on fp8 operands. Automatic
differentiation knows nothing about our casts, so the layer brings its own
backward pass in a `torch.autograd.Function`, the tool of
[Section 5.4](10_chapter_builders-guide.md#sec_custom_layer). The forward pass casts $\mathbf{X}$ and
$\mathbf{W}$ to E4M3, multiplies them and keeps the cast operands. The
backward pass casts $\textrm{d}\mathbf{Y}$ to E5M2 and computes the two
gradient products. The rounding itself is treated as the identity, which is
the straight-through estimator of that section.

The products can be computed in two ways, and the distinction runs through
the rest of this section. *Simulated* means that the fp8 operands are
converted back to fp32 and multiplied there. This gives the numerics of fp8
operands on any device, and never a speedup. *Native* means that
`torch._scaled_mm` hands the eight-bit operands and their scales to the
tensor cores, on a GPU that has such cores. The method `stats` reports for
each operand the shares of saturated and of zeroed entries since its last
call. We will need it at the end.

<a id="low-precision-fp8-linear" name="low-precision-fp8-linear"></a>

```python
%%tab pytorch
#@save
class _Fp8Matmul(torch.autograd.Function):
    """Y = X W^T and its two backward GEMMs on fp8 operands."""
    @staticmethod
    def forward(ctx, X, W, lin, training):
        x = lin.quant(X, 'x', training)  # (q, scale), E4M3
        w = lin.quant(W, 'w', training)
        ctx.lin, ctx.dtypes = lin, (X.dtype, W.dtype)
        ctx.save_for_backward(*x, *w)
        return d2l._fp8_mm(x, w, lin.native, d2l._out_dtype(X), tb=True)

    @staticmethod
    def backward(ctx, dY):
        xq, xs, wq, ws = ctx.saved_tensors
        dy, native = ctx.lin.quant(dY, 'dy'), ctx.lin.native  # E5M2
        dX = d2l._fp8_mm(dy, (wq, ws), native, ctx.dtypes[0])  # dY W
        dW = d2l._fp8_mm(dy, (xq, xs), native, ctx.dtypes[1], ta=True)
        return dX, dW, None, None  # dW = dY^T X

#@save
class Fp8Linear(nn.Linear):
    """nn.Linear with fp8 GEMMs: X, W in E4M3, dY in E5M2, fp32
    accumulation; simulated, or native (torch._scaled_mm, Ada or newer).
    While self.track, .stats() reports each training step's casts."""
    def __init__(self, in_features, out_features, bias=False,
                 granularity='tensor', scale_mode='current', native=False):
        super().__init__(in_features, out_features, bias=bias)
        self.granularity, self.scale_mode = granularity, scale_mode
        self.native, self.track, self.records = native, False, []
        self.state = {'x': {}, 'w': {}, 'dy': {}}  # delayed: amax histories

    def quant(self, t, role, training=True):
        """A cast of operand role; outside training (no gradients, e.g. a
        validation pass) the amax history is read but not updated."""
        fmt = 'e5m2' if role == 'dy' else 'e4m3'
        gran = d2l._fp8_granularity(self.granularity, role)
        state = self.state[role] if training else dict(self.state[role])
        q, s = fp8_quant(t, fmt, gran, self.scale_mode, state)
        if self.track and training:
            self.records.append(d2l._fp8_record(t, q, s, fmt, gran, role))
        return q, s

    def forward(self, X):
        Y = _Fp8Matmul.apply(X.reshape(-1, X.shape[-1]), self.weight, self,
                             torch.is_grad_enabled())
        Y = Y.reshape(*X.shape[:-1], -1)
        return Y if self.bias is None else Y + self.bias

    def stats(self):  # the mean per operand since the last call
        table, self.records = d2l._fp8_stats_table(self.records), []
        return table
```

The layer can be checked without training anything, and the checks are
predictions. In the relative regime a cast to E4M3 has an NMSE of about
$2^{-6}/24$, the middle of the range derived above and the value that the
opening measured. The forward product has two rounded operands. Their
errors are independent, so their squared relative errors add, and the
relative error of the product should be about
$\sqrt{2 \cdot 2^{-6}/24} = 0.036$. In the two gradient products one operand
is in E5M2, with two mantissa bits, and the same argument gives
$\sqrt{(2^{-4} + 2^{-6})/24} = 0.057$. The cell compares the simulated layer
with `F.linear` and with its gradients in fp32.

<a id="low-precision-fp8-checks" name="low-precision-fp8-checks"></a>

```python
%%tab pytorch
torch.manual_seed(0)
lin = Fp8Linear(512, 256)  # simulated, on the CPU
Xc = torch.randn(1024, 512, requires_grad=True)
Y, Y_ref = lin(Xc), F.linear(Xc, lin.weight)
dY = torch.randn_like(Y)
dX, dW = torch.autograd.grad(Y, (Xc, lin.weight), dY)
dX_ref, dW_ref = torch.autograd.grad(Y_ref, (Xc, lin.weight), dY)
rel = lambda a, b: float((torch.dist(a, b) / b.norm()).detach())
analytic = math.sqrt(2 * 2 ** -6 / 24)  # two E4M3 casts
assert rel(Y, Y_ref) < 2 * analytic  # claim 6
assert rel(dX, dX_ref) < 0.1 and rel(dW, dW_ref) < 0.1
print(f'forward error: {rel(Y, Y_ref):.1e} (analytic {analytic:.1e})')
print(f'input / weight grad error: {rel(dX, dX_ref):.1e} / '
      f'{rel(dW, dW_ref):.1e}')
```

Both predictions hold to within a few percent. Two checks remain. On a GPU
with fp8 tensor cores, the native product should agree with the simulated
one up to the rounding of its bf16 output. And a delayed scale should fail
in the way that we said it would. We feed the cast sixteen tensors with
entries between $-1$ and 1, which fills its history, and then one with
entries spread evenly between $-6$ and 6. The scale still believes in a
maximum of 1, so every entry beyond 1 should saturate, five sixths of the
tensor.

<a id="low-precision-fp8-native" name="low-precision-fp8-native"></a>

```python
%%tab pytorch
dev = d2l.try_gpu()
if d2l.has_fp8_cores(dev):  # Ada or newer
    sim = Fp8Linear(512, 256).to(dev)
    nat = Fp8Linear(512, 256, native=True).to(dev)
    nat.load_state_dict(sim.state_dict())
    Xg = torch.randn(1024, 512, device=dev, dtype=torch.bfloat16)
    err = rel(nat(Xg).float(), sim(Xg).float())
    assert err < 5e-3  # claim 6: bf16 output rounding, no more
    print(f'native vs simulated ({d2l.device_name(dev)}): {err:.1e}')
else:
    print('native vs simulated: skipped (needs an Ada or newer GPU)')
state = {}  # delayed scaling: a history of 16 amaxes near 1, then a jump
for _ in range(16):
    fp8_quant(2 * torch.rand(4096) - 1, scale_mode='delayed', state=state)
q, _ = fp8_quant(12 * torch.rand(4096) - 6, scale_mode='delayed', state=state)
saturated = float((q.float().abs() == 448).float().mean())
print(f'delayed scaling after a 6× jump: {saturated:.0%} saturated at 448')
```

The native product agrees with the simulation to better than one part in a
thousand, so what we simulate is what the hardware computes. And five
entries in six were clipped, without an error or a warning. This is the
hazard of delayed scaling: when a tensor grows faster than its history the
cast clips it silently, and the only way to know is to count.

#### The Four-Bit Layer <a id="the-four-bit-layer" name="the-four-bit-layer"></a>

The four-bit layer `Fp4Linear` follows the training recipe of the NVFP4
paper (Abecassis et al., 2025). In the forward pass
$\mathbf{X}$ and $\mathbf{W}$ are rounded to nearest, with the weight
scaled in tiles of $16 \times 16$ entries. The reason for the tiles is that
the forward product reads $\mathbf{W}$ along its rows and the
input-gradient product reads it along its columns. With blocks of 16 in one
direction the two would see two different rounded matrices, and the
backward pass would differentiate a function that the forward pass never
computed. In the backward pass the gradients are rounded stochastically,
and the two operands of the weight-gradient product are rotated by a random
Hadamard matrix over groups of 16 tokens.

<a id="low-precision-fp4-linear" name="low-precision-fp4-linear"></a>

```python
%%tab pytorch
#@save
class _Fp4Matmul(torch.autograd.Function):
    """Y = X W^T with NVFP4 operands (the NVFP4 recipe): simulated, or
    on FP4 tensor cores where the GPU has them (d2l._fp4_mm)."""
    @staticmethod
    def forward(ctx, X, W, lin):
        ctx.lin = lin
        ctx.save_for_backward(X, W)
        Wq = d2l._fp4_weight(W, lin.block, lin.weight_block2d,
                             scale=lin.scale)
        Xq = fake_quant_fp4(X, lin.block, lin.scale)
        return d2l._fp4_mm(Xq, Wq.T, lin, d2l._out_dtype(X), raw=(X, W.T))

    @staticmethod
    def backward(ctx, dY):
        (X, W), lin = ctx.saved_tensors, ctx.lin
        q = lambda t, r, dim=-1: fake_quant_fp4(t, lin.block, lin.scale,
                                                rounding=r, dim=dim)
        sr = 'sr' if lin.sr_grads else 'rtn'  # stochastic for gradients
        Wq = d2l._fp4_weight(W, lin.block, lin.weight_block2d, dim=0,
                             scale=lin.scale)
        dX = d2l._fp4_mm(q(dY, sr), Wq, lin, X.dtype, raw=(dY, W))  # dY W
        if lin.H is not None:  # rotate each 16 tokens: dY^T X is unchanged
            X, dY = d2l._rotate_rows(X, lin.H), d2l._rotate_rows(dY, lin.H)
        dW = d2l._fp4_mm(q(dY, sr, 0).T, q(X, 'rtn', 0), lin, W.dtype,
                         raw=(dY.T, X), weight=False)  # not in W's tiles
        return dX, dW, None  # dW = dY^T X, blocks along the tokens

#@save
class Fp4Linear(nn.Linear):
    """nn.Linear with NVFP4 (or MXFP4: block=32, scale='pow2') training
    GEMMs; native=None: on FP4 tensor cores where the GPU has them."""
    def __init__(self, in_features, out_features, bias=False, block=16,
                 weight_block2d=True, hadamard=16, sr_grads=True,
                 scale='e4m3', native=None):
        super().__init__(in_features, out_features, bias=bias)
        self.block, self.weight_block2d = block, weight_block2d
        self.sr_grads, self.scale, self.native = sr_grads, scale, native
        H = (d2l._hadamard(hadamard, torch.Generator().manual_seed(0))
             if hadamard else None)  # a random Hadamard transform
        self.register_buffer('H', H, persistent=False)

    def forward(self, X):
        Y = _Fp4Matmul.apply(X.reshape(-1, X.shape[-1]), self.weight, self)
        Y = Y.reshape(*X.shape[:-1], -1)
        return Y if self.bias is None else Y + self.bias
```

`Fp4Linear` has a native path as well. GPUs of the Blackwell generation have
tensor cores that multiply E2M1 operands, and on such a GPU the layer sends
them the same rounded operands as four-bit codes with their block scales.
The next cell asks the library which path this machine takes.

<a id="low-precision-fp8-and-nvfp4-linear-layers-1" name="low-precision-fp8-and-nvfp4-linear-layers-1"></a>

```python
%%tab pytorch
print(d2l.fp4_backend(d2l.try_gpu()))
```

It is the simulated path, as on every GPU that this chapter ran on. Every
four-bit number in this section is therefore a statement about numerics. The
native path has been tested on a CPU with the hardware call replaced by a
stand-in, where the codes and scales that it hands over reproduce the
simulator's operands exactly. It has not run on a Blackwell GPU. What should
happen there can be stated in advance. Each of the three products should
match the simulated one to a relative difference below $4 \times 10^{-3}$,
which is bf16 rounding: the simulator rounds its operands to bf16 and the
hardware does not. And the final loss of a native run should differ from
that of the simulated run with the same seed by less than the half-width of
the interval for one more seed that we compute below. Until somebody runs
both tests on a Blackwell GPU this is a prediction, and we quote no speed
for four bits. [Table: Where the formats of this section are multiplied natively](#tab_lm_lowp_hardware) summarizes what runs where.

Where the formats of this section are multiplied natively. The GPUs of this chapter are of the Ada generation.

<a id="tab_lm_lowp_hardware" name="tab_lm_lowp_hardware"></a>

| GPU generation | bf16 | fp8 | MXFP4 and NVFP4 |
|---|---|---|---|
| Ampere (A100) | native | simulated | simulated |
| Ada (RTX 40 series) and Hopper (H100) | native | native | simulated |
| Blackwell (B200, RTX 50 series) | native | native | native; the path is written and has not run |

### The Cost Model and the Training Runs <a id="the-cost-model-and-the-training-runs" name="the-cost-model-and-the-training-runs"></a>

#### The GEMM Crossover and Amdahl's Bound <a id="the-gemm-crossover-and-amdahl-s-bound" name="the-gemm-crossover-and-amdahl-s-bound"></a>

We turn to the second question. The datasheet lists fp8 products at twice
the rate of bf16 products, 330 against 165 TFLOP/s on the RTX 4090
([Table: Four widely deployed GPUs](19_chapter_computational-performance.md#tab_gpu_specs)). A training step is not a GEMM, however, and there
are two separate reasons why a ratio of peak rates is not a speedup.

The first reason is the casts. The operands arrive in bf16 and must be cast
before every product, because activations and gradients are new at every
step and the weights have just been updated. A cast is no work for the
tensor cores. It is a pass over memory that reads two bytes per value and
writes one. In the language of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model), fp8 saves time in a
compute-bound kernel and spends time in bandwidth-bound ones. Let us count
both for a layer with a weight matrix of $n \times n$ and a step of $M$
tokens, where $M$ is much larger than $n$.

First the time saved. Each of the three GEMMs runs over $M$ tokens and two
dimensions of size $n$, which takes $2Mn^2$ FLOPs, so the three take
$6Mn^2$. If bf16 reaches a fraction $\eta$ of its peak rate $P$ and fp8 is
$r$ times as fast, fp8 saves the time $(6Mn^2/\eta P)(1 - 1/r)$.

Then the time spent. The casts of $\mathbf{X}$ and $\textrm{d}\mathbf{Y}$
each read $Mn$ values of two bytes and write them in one byte, $6Mn$ bytes
for the two tensors. The weight adds $3n^2$ bytes, which is little as long
as $M$ is much larger than $n$, and we drop it. At a memory bandwidth of
$\beta\_{\textrm{mem}}$, the $\beta$ of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model), a plain
pass over these bytes would take $6Mn/\beta\_{\textrm{mem}}$. Real casts are
slower, and we write $\kappa \geq 1$ for the factor by which they are.

fp8 wins when it saves more than it spends. Dividing both times by $6Mn$
leaves a condition on the width alone:

$$n \gt  n^\ast = \kappa\\,\eta\\,\frac{P}{\beta\_{\textrm{mem}}}\\,\frac{r}{r-1}.$$

<p align="right">(21.3.3)</p>

<a id="eq_lm_lowp_crossover" name="eq_lm_lowp_crossover"></a>

The number of tokens has cancelled. Each token costs $6n$ bytes of casts and
$6n^2$ FLOPs of products, so the width of a layer is the arithmetic
intensity of its casts, in FLOPs per byte. And $P/\beta\_{\textrm{mem}}$ is
the ridge point of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model), about 164 FLOPs per byte for
bf16 on the RTX 4090. With $r = 2$ and $\kappa = \eta = 1$ the crossover
lies at $n^\ast \approx 330$: under ideal casts, fp8 would win for every
layer wider than twice the ridge point. Real casts are less tidy.
The two backward products need $\mathbf{X}$ and $\textrm{d}\mathbf{Y}$ in a
second memory layout, and the two transposed copies read and write another
$4Mn$ bytes, which moves the crossover to $n^\ast \approx 550\kappa$. As for
$\kappa$, we have to measure it.

The cell times the training step of one linear layer, the forward product
and both backward products, for $M = 16{,}384$ tokens, as many as one step
of the runs below has, and for widths from 512 to 4,096. It does so in bf16,
in fp8 with the casts that a step needs, and in fp8 with operands that were
cast beforehand, which is the GEMM alone. The sweep ran in a process of its
own on a GPU that did nothing else, and the notebook loads its stored
result.

<a id="low-precision-gemm-sweep" name="low-precision-gemm-sweep"></a>

```python
%%tab pytorch
cfg = d2l.r2_config('fp8')  # the preset of the arms below
arch = cfg.arch
M = cfg.global_batch * arch.T  # tokens in one step of the arms
SHAPES = [(M, arch.d, n) for n in (arch.d, arch.H_kv * arch.d_h, arch.f)] + [
    (M, arch.f, arch.d)]  # W_q and W_o; W_k and W_v; W_g and W_1; W_2
sweep = d2l.fp8_gemm_sweep(m=M, ns=(512, 768, 1024, 1536, 2048, 3072, 4096),
                           shapes=SHAPES)
t = sweep.table.set_index('n')
ratio, n_max = t['fp8 with casts'] / t['bf16'], t.index[-1]
# claim 7: the crossover, the smallest n from which every larger n wins
wins = [n for n in ratio.index if (ratio[ratio.index >= n] > 1).all()]
if wins:
    print(f'fp8 with casts beats bf16 from n = {wins[0]:,} on '
          f'(n = {n_max:,}: ×{ratio[n_max]:.2f})')
else:
    print(f'fp8 with casts does not beat bf16 at n = {n_max:,} '
          f'(×{ratio[n_max]:.2f})')
print(f'fp8 without casts / bf16 at n = {n_max:,}: '
      f'×{t["fp8 GEMM only"][n_max] / t["bf16"][n_max]:.2f} (datasheet ×2)')
d2l.plot_gemm_sweep(sweep)
```

Without the casts, fp8 runs at 1.99 times the rate of bf16 for the widest
layer. The datasheet tells the truth about the GEMM. With the casts, fp8 is
slower than bf16 up to $n = 2{,}048$ and faster from $n = 3{,}072$, and at
$n = 4{,}096$ it is ahead by 16%, where the datasheet had promised a factor
of two. If we take $\eta = 1$, a crossover between 2,048 and 3,072
corresponds to a $\kappa$ of four to five in
[Eq. 21.3.3](#eq_lm_lowp_crossover): the casts and copies of this sweep took four
to five times as long as their bytes would need at the bandwidth of the
datasheet. A bf16 product that runs below its peak rate would make $\kappa$
larger still. Three things contribute, and the sweep does not separate
them. A cast under current scaling reads its tensor twice, once to find the
largest magnitude and once to round. A transposed copy does not walk
through memory in order. And the sweep ran under a workaround for a
compiler fault, to which we come below, that sends every transposed fp8
copy through a kernel of its own, so a part of the factor belongs to our
tools and not to the format.

For the model that we are about to train this is unwelcome news. Its linear
layers have widths of 768, 2,048 and 256, and all of them lie below the
crossover.

The second reason would remain even if casts cost nothing. It is Amdahl's
law, which we met in [Section 13.5](19_chapter_computational-performance.md#sec_multi_gpu) for GPUs that are added and
which holds unchanged for bits that are removed. If the GEMMs that are cast
take a share $\phi$ of the bf16 step, and they become $r$ times faster while
nothing else changes, the step is faster by the factor

$$\frac{1}{(1 - \phi) + \phi/r}.$$

<p align="right">(21.3.4)</p>

<a id="eq_lm_lowp_amdahl" name="eq_lm_lowp_amdahl"></a>

For $\phi = 1/2$ and $r = 2$ this is $4/3$, and it reaches $r$ only when the
step consists of nothing but GEMMs. Casts can only add time, so
[Eq. 21.3.4](#eq_lm_lowp_amdahl) is an upper bound for any $\kappa$. Its inputs
cannot be read off a datasheet. Nor can $\phi$ be read off a count of FLOPs,
because the kernels between the products perform few FLOPs and take much
time. Both must come from the profile of a run.

#### Five Arms on One Model <a id="five-arms-on-one-model" name="five-arms-on-one-model"></a>

The question about the loss needs runs as well, and more than one per
format: a difference between two runs means nothing until we know how far
apart two runs end that differ only in their seed
([Three Seeds of the Small Preset](#subsec_lm_ref_noise)). The model for the comparison is a decoder
of the same family as the reference model, at a preset of its own.

<a id="low-precision-preset" name="low-precision-preset"></a>

```python
%%tab pytorch
a = cfg.arch  # the preset of the sweep cell
with torch.device('meta'):  # shapes only, no memory
    P = sum(p.numel() for p in d2l.PackedGPT.from_arch(a).parameters())
widths = (a.d, a.f, a.H_kv * a.d_h)
tokens = cfg.steps * cfg.global_batch * a.T
print(f'{P:,} parameters; QK-norm {"on" if a.qk_norm else "off"}; widths '
      f'{", ".join(map(str, widths))}, multiples of 16: '
      f'{all(w % 16 == 0 for w in widths)}')
print(f'{cfg.steps:,} steps × {cfg.global_batch} × {a.T:,} = {tokens:,} '
      f'tokens')
print(f'WSD: warmup {cfg.warmup}, decay from step {cfg.steps - cfg.decay:,} '
      f'over {cfg.decay}; peak learning rate {cfg.peak_lr:g}')
```

The model has 75.5 million parameters in 8 blocks. Its widths are the three
that the sweep placed below the crossover: 768 for the blocks,
2,048 inside the feed-forward layers and 256 for the key and value
projections. All are multiples of 16, which the fp8 kernels require of
every dimension. The model uses QK-norm
([Instabilities](#subsec_lm_ref_instabilities)), so the attention logits are
bounded in every arm. It is trained on 20 million tokens in the manner of
the reference run: AdamW with fp32 master weights, a learning rate that
warms up, stays constant and decays, and a compiled training step.

As in [Section 21.2](#sec_lm_reference_model), an arm is one of a set of runs that
differ in a single setting. There are five here.

- `bf16` is the baseline, with four seeds. Nobody trains in fp32 any more,
  and a speedup against fp32 would be bf16's own.
- `tensorwise` is the fp8 training of the `torchao` library
  (Or et al., 2025) with one current scale per tensor,
  E4M3 for $\mathbf{X}$ and $\mathbf{W}$ and E5M2 for
  $\textrm{d}\mathbf{Y}$, native and inside the compiled step. It has two
  seeds.
- `rowwise` is the same library's recipe with one scale per row and E4M3
  for all three operands, with one seed. Its scales are rounded to powers
  of two, upward in our convention $s = \textrm{amax}/Q$, so that no entry
  saturates.
- `delayed` uses our `Fp8Linear` with delayed scales and records the operand
  statistics at every tenth step. Its products are native but run outside
  the compiled step (`eager` in the table), so no speed is shown for it.
- `nvfp4-mlp` puts the simulated `Fp4Linear` on the three matrices of every
  feed-forward layer and leaves attention in bf16.

The fp8 arms convert every linear layer inside the blocks, the four
projections of attention and the three matrices of the feed-forward layer.
The embedding and the output head stay in bf16 in every arm. Throughput is
the median over steps 200 to 400, after compilation and with the GPU
synchronized, and IQR is the interquartile range over the same steps. The
nine runs take about an hour on one GPU, so the notebook loads their stored
results.

<a id="low-precision-arms" name="low-precision-arms"></a>

```python
%%tab pytorch
ARMS = {  # name: (recipe, seeds)
    'bf16': ('bf16', (0, 1, 2, 3)),
    'tensorwise': ('torchao-tensorwise', (0, 1)),
    'rowwise': ('torchao-rowwise', (0,)),
    'delayed': ('fp8-delayed', (0,)),
    'nvfp4-mlp': ('nvfp4-mlp', (0,))}
runs = d2l.lowp_arms(cfg, ARMS)  # speeds: '—' where fp8 runs outside compile
print(runs.table.to_string(index=False, na_rep='—', formatters={
    'val loss': '{:.3f}'.format, 'tok/s': '{:,.0f}'.format,
    'IQR': '{:,.0f}'.format, '÷bf16': '{:.2f}'.format,
    'GiB': '{:.1f}'.format}))
```

The loss column is quickly read. The three fp8 arms end within 0.006 nats
of bf16, and the four-bit arm ends about 0.04 nats above it. Whether 0.006
nats is the same loss depends on the seeds, to which we come in a moment.
The column that divides the throughput by bf16's holds the surprise: fp8
with one scale per tensor is 7% *slower* than bf16, and with one scale per
row it is 30% slower. The interquartile ranges are below 1% of the medians,
so this is not noise in the measurement. Peak memory, the last column, is
about a tenth lower in these two arms, a saving whose source we did not
trace. A format whose products run twice as fast has made the step slower.
Before we blame anything, let us compute what was possible.

The first bf16 run was profiled for ten steps. The profile sorts the time of
the kernels into the GEMMs of the linear layers in the blocks, which are the
ones that fp8 converts, the GEMMs of the output head, and everything else.
The share $\phi$ is the first of these divided by the whole step. For $r$ we
take the best case, the sweep's speedup without casts at the shapes of this
model's layers. The cell prints the bound [Eq. 21.3.4](#eq_lm_lowp_amdahl) and
the profiles of the bf16 step and the `tensorwise` step side by side. Its
plot shows the validation losses relative to the mean of the bf16 seeds,
with the range of the four seeds shaded, and the three throughputs.

<a id="low-precision-amdahl" name="low-precision-amdahl"></a>

```python
%%tab pytorch
ms = runs.profile.pivot_table('ms', 'kernels', 'arm', sort=False)  # per step
ms.loc['whole step'] = ms.sum()
s = ms.loc['block GEMMs', 'bf16'] / ms.loc['whole step', 'bf16']
COUNTS = [2, 2, 2, 1]  # per block: W_q, W_o | W_k, W_v | W_g, W_1 | W_2
r = float((sweep.shapes['bf16'] * COUNTS).sum() /
          (sweep.shapes['fp8 GEMM only'] * COUNTS).sum())
bound = 1 / ((1 - s) + s / r)  # casts only add time: an upper bound
print(f'GEMM share of a bf16 step: {s:.2f}; fp8 GEMM-only speedup: ×{r:.2f}')
print(f'end-to-end bound: ×{bound:.2f}')
print(ms[['bf16', 'tensorwise']].rename_axis(
    index=None, columns='ms per step').round(1).to_string())
d2l.plot_lowp_runs(runs, bound)
```

The GEMMs that fp8 can reach are one fifth of this model's step. At a width
of 768 and windows of 1,024 tokens, more than half of the step falls into
the row of other kernels. The profile does not break this row down. It
must contain the scores and weighted sums of attention, which are matrix
products that fp8 does not convert, together with normalization, the
elementwise operations and the optimizer. The best speedup of the block
GEMMs at these shapes is 1.86, so by [Eq. 21.3.4](#eq_lm_lowp_amdahl) the step
could have gained 10% at most, with casts that cost nothing. That is the
ceiling, and the dashed line in the plot.

The table of milliseconds shows what happened below it. The GEMMs in the
blocks did become faster, from 31 to 17 ms per step, which is nearly the
whole of what the sweep promised. But the fp8 step also contains 18 ms of
fp8 copies, 8 ms more in the other kernels, which now include the casts
that the compiler fuses into them, and 2 ms more on the host. Fourteen
milliseconds were saved and twenty-eight spent, and a step of 157 ms became
one of 171 ms.

The row of fp8 copies needs an explanation, because it is a fault of our
tools and not a property of the format. The compiler that this book is
built with (PyTorch 2.11 with Triton 3.6) produces a wrong kernel when it
fuses an fp8 cast with stores in two memory layouts. Our runs, like the
sweep above, therefore send every fp8 copy through a kernel of its own, and
in the training step these copies are the 18 ms. Without them the step
would take about 153 ms and be level with bf16 to within a few percent,
which is arithmetic on the table and not a measurement. Even a faultless
compiler would leave the casts, and above them the ceiling of 10%.

The `rowwise` arm fared worse, and for it we can offer a mechanism but no
measurement. A scale can be taken out of a matrix product only if it is
constant along the dimension that the product sums over. Each operand
enters two products that sum over different dimensions, so with one scale
per row it has to be cast twice, once with scales along each dimension.
That makes six casts per layer and step where one scale per tensor needs
three. The profile on this page covers the `tensorwise` arm only, and how
the 30% divide among casts, copies and products we cannot say.

The throughput gains that have been reported for fp8 belong to much larger
models; one group measured up to about a third for a model of 7 billion
parameters on other accelerators (Fishman et al., 2024). The
advice that follows from our own numbers is to profile before converting.
If the products that fp8 would replace are a fifth of the step, or the
layers are narrower than the crossover, the datasheet's factor of two is not
on offer.

#### Loss and Operand Statistics <a id="loss-and-operand-statistics" name="loss-and-operand-statistics"></a>

Is the loss of the fp8 arms the loss of bf16? The four bf16 seeds have a
mean and a standard deviation $\hat\sigma$. If fp8 changed nothing, an fp8
run would be one more draw from the same distribution, and one more draw
falls within $t\_3\\,\hat\sigma\sqrt{1 + 1/4}$ of the mean with a probability
of 95%. Here $t\_3 = 3.18$ is the quantile of Student's distribution for
three degrees of freedom, and the root adds the uncertainty of a mean of
four runs to the spread of a single run.

<a id="low-precision-seed-noise" name="low-precision-seed-noise"></a>

```python
%%tab pytorch
final = runs.losses.dropna(subset=['val_loss']).groupby(
    ['arm', 'seed'])['val_loss'].last()
bf16 = final['bf16'].to_numpy()
m, h = d2l.t_interval(bf16)  # mean, half-width of the 95% interval for it
sd = bf16.std(ddof=1)
half = h * math.sqrt(len(bf16) + 1)  # one more seed: t s sqrt(1 + 1/n)
lo, hi = m - half, m + half
print(f'bf16, {len(bf16)} seeds: {m:.3f} (SD {sd:.3f})')
print(f'95% interval for one more bf16 seed: [{lo:.3f}, {hi:.3f}]')
tw = final['tensorwise']
print(f'tensorwise seeds {", ".join(map(str, tw.index))}: '
      + ', '.join(f'{v:.3f} ({"inside" if lo <= v <= hi else "outside"})'
                  for v in tw))
```

The bf16 seeds scatter with a standard deviation of 0.008 nats, and one more
seed should end between 4.57 and 4.62. Both `tensorwise` runs do, and so do
the `rowwise` and `delayed` runs of the arms table. In its loss, fp8
training of this model cannot be told from another seed of bf16 training.
This agrees with what is reported at scale: under DeepSeek-V3's recipe the
loss stayed within 0.25% of the bf16 loss on two models trained for about a
trillion tokens (Liu et al., 2024). Note what our test cannot do.
A quarter of a percent of our loss is 0.01 nats, and four seeds would not
have noticed a difference of that size. They exclude one about three times
larger. (The band in the plot above is the range of the four seeds, which
is narrower than this interval.)

The `delayed` arm lets us compare the two ways of choosing a scale on the
same tensors. At every tenth step it recorded, for each operand, the share
of entries that saturated and the share that underflowed under its delayed
scale, together with the share that would have underflowed under a current
scale, which cannot saturate. The cell averages these shares over 50 steps
on either side of the two points at which the schedule changes, the end of
warmup and the start of the decay. Shares are in parts per million (ppm),
and the last column divides the delayed underflow by the current one.

<a id="low-precision-scaling-stats" name="low-precision-scaling-stats"></a>

```python
%%tab pytorch
WINDOW = 50  # steps on either side of a phase change
phases = {'warmup end': cfg.warmup, 'decay start': cfg.steps - cfg.decay}
print(f'{"in ppm":>11} {"operand":>7} {"saturated":>9} {"underflow":>9} '
      f'{"(current)":>9} {"ratio":>6}')
for phase, step in phases.items():
    near = runs.stats[(runs.stats['step'] - step).abs() <= WINDOW]
    ppm = 1e6 * near.groupby('role').mean(numeric_only=True)
    for role in ('x', 'w', 'dy'):
        sat, under, cur = ppm.loc[role, ['saturation', 'underflow',
                                         'underflow_current']]
        under_ratio = f'{under / cur:.2f}' if cur > 0 else '—'
        print(f'{phase:>11} {role:>7} {sat:>9.3g} {under:>9.3g} {cur:>9.3g} '
              f'{under_ratio:>6}')  # ratio: delayed / current
d2l.plot_lowp_stats(runs.stats, marks=(cfg.warmup, cfg.steps - cfg.decay))
```

Everything in this table is small. About one entry in a million saturates,
or fewer, and at most a few hundred in a million underflow. Within that, the
operands differ. For the weights the two scales give the same underflow,
since weights change slowly and their history is a good guide. For the
activations the two scales agree at the end of warmup, and the delayed
scale loses about an eighth more entries at the start of the decay. For the
gradient it loses about twice as many at the end of warmup and 1.6 times as
many at the start of the decay. The construction of the scale suggests the
reason. The largest of sixteen recent maxima lies above a typical maximum
whenever the maximum fluctuates from batch to batch, as that of a gradient
does. The scale is then too large, and more small entries fall below the
grid.

The plot shows the same order throughout the run, and a short burst of
saturated activations early in warmup. None of this harmed the run, whose
loss lies inside the interval. The danger of delayed scaling is the jump
that we staged above, which this run did not contain, and a run that uses
delayed scales should log its saturation for that reason.

The four-bit arm remains. The cell expresses its distance from the bf16 mean
in standard deviations of the seeds, and names the path on which it ran.

<a id="low-precision-nvfp4-gap" name="low-precision-nvfp4-gap"></a>

```python
%%tab pytorch
gap = final['nvfp4-mlp'].mean() - m
where = 'inside' if lo <= m + gap <= hi else 'outside'
path = runs.table.set_index('arm').loc['nvfp4-mlp', 'native']
path = {'eager': 'native FP4'}.get(path, path)  # 'simulated' off Blackwell
print(f'NVFP4 ({path}, MLP) − bf16 mean: {gap:+.3f} = {gap / sd:.1f} '
      f'seed SDs, {where} the 95% interval')
```

The simulated four-bit run ends 0.035 nats above bf16. That is more than
four standard deviations of the seeds and outside the interval: one more
bf16 seed would rarely end so high. It is also under 1% of the loss, and it
is the size of gap that the recipe's authors report. For a model of 12
billion parameters trained on 10 trillion tokens, their NVFP4 loss stays
within 1% of an fp8 baseline during the stable phase of the schedule and
drifts to about 1.5% during the decay, with comparable accuracy on
downstream tasks. They recover most of the gap by finishing the run in
higher precision (Abecassis et al., 2025). The larger models of
the Nemotron 3 family were pretrained in NVFP4 on native four-bit hardware
for up to 25 trillion tokens, and in their authors' ablations the loss
stayed within 1% of bf16 (Blakeman et al., 2025). A
later refinement goes back to the widest gap of the grid, the one between 4
and 6 that our rotated block ran into. It scales some blocks so that their
largest entry lands on 4, and reports a loss closer to bf16
(Cook et al., 2025).

[Table: Low-precision training recipes of this section and of three published…](#tab_lm_lowp_recipes) sets the recipes of this section next to those
of the published runs, whose rows were read from the cited reports. Three
things are worth seeing in it. The embedding, the output head and
normalization are left alone by DeepSeek-V3 and by the NVFP4 recipe alike,
in eight bits as in four. The published four-bit recipes also keep whole
blocks at one or both ends of the network in bf16, which neither fp8 recipe
does. And only DeepSeek-V3 guards the sum inside a product, by moving
partial sums to fp32. DeepSeek-V3 and the NVFP4 paper both state that
master weights stay in fp32, and DeepSeek-V3 stores the two moments of
AdamW in bf16.

Low-precision training recipes of this section and of three published runs.

<a id="tab_lm_lowp_recipes" name="tab_lm_lowp_recipes"></a>

| Recipe | Operands and scales | Rounding and additions | Kept in higher precision |
|---|---|---|---|
| `tensorwise` (this section) | $\mathbf{X}$, $\mathbf{W}$ in E4M3, $\textrm{d}\mathbf{Y}$ in E5M2; one current scale per tensor | to nearest | embedding, output head, normalization, attention scores |
| `nvfp4-mlp` (this section, simulated) | NVFP4 in the feed-forward layers: blocks of 16, weights in $16 \times 16$ tiles | to nearest forward, stochastic for gradients; Hadamard rotation of size 16 on the weight-gradient operands | all of the above and the projections of attention |
| DeepSeek-V3 (Liu et al., 2024) | E4M3 for all operands; current scales per $1 \times 128$ tile of activations and per $128 \times 128$ block of weights | rounding mode not stated; partial sums moved to fp32 every 128 elements | embedding, output head, expert gating, normalization, attention operators |
| NVFP4 pretraining (Abecassis et al., 2025) | NVFP4 for all operands; weights in $16 \times 16$ tiles | as `nvfp4-mlp` | the first two and the last eight blocks (16% of the linear layers), embedding, output head, normalization, attention scores and softmax |
| Nemotron 3 (Blakeman et al., 2025) | as the row above, on native four-bit products | as the row above | the last 15% of the network and the projections of attention in bf16; the output projections of its state-space layers in an eight-bit block format |

Our own four-bit run has 75 million parameters and 20 million tokens, four
bits in its feed-forward layers only, and no four-bit hardware. It shows
that the simulated recipe trains stably and what it costs here. It leaves
two questions open, and our GPUs cannot close either. One is whether the
gap in the loss stays below a percent as models grow, as the recipe's
authors report, or needs their remedy of a final phase in higher precision.
The other is what four-bit products gain in time, since none ran here, and
this section has given reasons not to take that number from a datasheet.
Both are questions about training. Once training is over the weights no
longer change and can be rounded once, with more care than a training step
can afford, and [Model Compression](24_chapter_lm-11-compression.md#chap_lm_compression) takes the same formats up
from there. But training is not always over when a run ends. A finished
model can be loaded again and trained on new text, and what it then loses
of what it knew is the next question.

### Summary <a id="summary-3" name="summary-3"></a>

Eight-bit and four-bit formats have so few values that the scale which
places them on the data decides the error. One scale per tensor is enough
for E4M3 on activations and ruins E2M1, where an outlier of $\rho$ standard
deviations leaves the rest of its block with a normalized error of
$\rho^2/1728$; a scale per block of 16 confines that damage to fifteen
neighbours. Only the operands of the three GEMMs of each linear layer are
cast, while master weights, optimizer state, the loss, normalization, the
embedding, the output head and attention scores stay in higher precision.
With gradients rounded stochastically, so that small contributions survive
in the sum over steps, simulated NVFP4 in the feed-forward layers cost
under 1% of the loss, and fp8 training ended with a loss that could not be
told from another bf16 seed. In speed, fp8 made the step of our model of 75
million parameters 7% slower: its GEMMs ran 1.8 times faster, but they were
a fifth of the step, which bounds the gain at 10%, and the casts, together
with the copies of a compiler workaround, cost more than the products
saved. A ratio of peak rates becomes a speedup only for layers wider than a
crossover and for steps that consist mostly of products, and both
conditions are checked with a profile.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_lm_low_precision-blocks" name="ex_lm_low_precision-blocks"></a>**Block sizes.** For Gaussian values the mean largest magnitude in a
   block is about $2.1\sigma$ for $K = 16$ and $2.8\sigma$ for $K = 128$.
    1. Suppose that every entry were in the absolute regime. By what factor
       would the NMSE of E2M1 grow from $K = 16$ to $K = 128$? Compare with
       the measured column of the block-size table, and explain the
       difference with the two regimes.
    1. For a block of 16 with a maximum of $2.1\sigma$, which share of
       Gaussian entries lies in the absolute regime, and which share is
       rounded to zero?
    1. NVFP4 spends 8 bits on the scale of 16 values. How many bits per value
       would blocks of 8 and of 128 cost? Use the same table to argue
       whether the halving from 16 to 8 would be worth its bits.

1. <a id="ex_lm_low_precision-formats" name="ex_lm_low_precision-formats"></a>**Range and precision.**
    1. The smallest positive value is $2^{-9}$ for E4M3, $2^{-16}$ for E5M2
       and 0.5 for E2M1, and an entry underflows when it lies below half of
       that value. The text found that an E4M3 cast with one scale keeps
       entries down to 460,000 times below the largest entry of the tensor.
       Compute this ratio for E5M2 and for E2M1, and express all three in
       decimal orders of magnitude.
    1. In one batch the gradient $\textrm{d}\mathbf{Y}$ of a layer has rows
       whose norms differ by a factor of $10^4$ between tokens. What happens
       to the small rows in E4M3 and in E5M2 with one scale per tensor? What
       happens with one scale per row?
    1. Someone swaps the two formats, E5M2 for $\mathbf{X}$ and
       $\mathbf{W}$ and E4M3 for $\textrm{d}\mathbf{Y}$. Predict the relative
       error of the forward product with the argument of this section, and
       say what the swap risks in the backward pass.

1. <a id="ex_lm_low_precision-sr" name="ex_lm_low_precision-sr"></a>**Stochastic rounding.** A value lies a fraction $f$ of the way between
   two grid values that are one step apart.
    1. Show that stochastic rounding has mean error zero and variance
       $f(1 - f)$, and that rounding to nearest has the squared error
       $\min(f, 1 - f)^2$. Average both over a uniformly distributed $f$.
       By what factor does stochastic rounding increase the mean squared
       error of a single cast?
    1. The cell of this section added 10,000 contributions with $f = 0.2$.
       Compute the standard deviation of the stochastic sum. Was the result
       that the cell printed a typical one?
    1. Use both results to explain why the NVFP4 recipe rounds gradients
       stochastically and activations to nearest.

1. <a id="ex_lm_low_precision-crossover" name="ex_lm_low_precision-crossover"></a>**The crossover at other shapes.**
    1. A layer maps width $k$ to width $n$. Repeat the derivation of
       [Eq. 21.3.3](#eq_lm_lowp_crossover) and show that the harmonic mean
       $2kn/(k + n)$ takes the place of $n$. Evaluate it for the four shapes
       of this section's model (768 to 768, 768 to 256, 768 to 2,048 and
       2,048 to 768), and compare with the measured crossover.
    1. At inference the weights are cast once and only the forward product
       runs. Derive the crossover for this case. Is it above or below that of
       training, without and with the transposed copies?
    1. The derivation assumed that the GEMM is compute-bound. Why does it
       fail for $M = 1$, the decoding of one token, and what does a narrow
       format gain there instead ([Section 13.1](19_chapter_computational-performance.md#sec_perf_model))?

1. <a id="ex_lm_low_precision-amdahl" name="ex_lm_low_precision-amdahl"></a>**Amdahl in reverse.** Use the profile of the bf16 step.
    1. Suppose that at a fixed number of tokens the time of the GEMMs grows
       with $d^2$ and the time of everything else with $d$. Which share
       $\phi$ does a bound of 1.5 need at $r = 1.86$, and at which width is
       it reached, starting from $\phi = 0.2$ at $d = 768$? Name one row of
       the profile for which the assumption is doubtful.
    1. The output head takes 20 ms of the step and was not converted. What
       would the bound be if it were? Give a reason from this section for
       leaving it in bf16.

1. <a id="ex_lm_low_precision-delayed" name="ex_lm_low_precision-delayed"></a>[code] **Delayed scales after a jump.** Runs on a CPU.
    1. A delayed scale with a history of maxima near 1 meets a tensor with
       entries spread evenly between $-a$ and $a$. Predict the saturated
       share as a function of $a$. The cell of this section measured it for
       $a = 6$; check your formula with `fp8_quant` for $a = 2$ and
       $a = 20$.
    1. After a single large tensor the history holds its maximum for 16
       calls. Feed the cast one tensor with $a = 100$ and then Gaussian
       tensors of unit variance. Measure the underflow share in E4M3 and in
       E5M2 over the next 20 calls, and explain why this half of the hazard
       is mild in fp8. What would the same history do to E2M1?
    1. A margin sets the scale to twice the delayed value. What does it
       cost in E4M3, and why is the same margin not affordable in four bits?

1. <a id="ex_lm_low_precision-sweep" name="ex_lm_low_precision-sweep"></a>[code] **Blocks and scales in training.** This needs one GPU for about 40
   minutes. Shorten the preset to 5 million tokens with
   `d2l.r2_config('fp8', steps=305, decay=46)`. Replace the three
   feed-forward matrices of every block (`blk.ffn.W_g`, `W_1` and `W_2` for
   each `blk` in `model.blks`) by an `Fp4Linear` that keeps their weights,
   with blocks of 16 and of 32 and with scales `'e4m3'` and `'pow2'`, and
   train each of the four variants with two seeds through `d2l.pretrain`, as
   [Section 21.2](#sec_lm_reference_model) does. Does the order of the final losses
   follow the order of the NMSE in the simulator's checks? Which of the
   differences are larger than the difference between your two seeds?

1. <a id="ex_lm_low_precision-swiglu" name="ex_lm_low_precision-swiglu"></a>[code] **An outlier from SwiGLU.** In long fp8 runs, instabilities have
   been traced to the SwiGLU feed-forward layer, whose hidden activation is
   a product of two projections of the same input, so that it grows
   quadratically when the two weight vectors align
   (Fishman et al., 2024). Build the smallest version: one
   SwiGLU unit of width 256 with Gaussian inputs, in which a single pair of
   rows of the two projection matrices is made parallel and scaled up by a
   factor $c$. For $c$ from 1 to 1,024, measure the NMSE of an E4M3 cast of
   the product that enters the third matrix, with one scale per tensor and
   with tiles of $1 \times 128$, and the same for E2M1 with blocks of 16.
   At which $c$ does each cast begin to lose the ordinary entries, and how
   do your thresholds compare with the ranges that you computed in Exercise
   [Range and precision](#ex_lm_low_precision-formats)?

## Continued Pretraining and Mid-Training <a id="sec_lm_continued_pretraining" name="sec_lm_continued_pretraining"></a>

We have treated the last checkpoint of a run as a finished model. The run
of [Section 21.2](#sec_lm_reference_model) stopped after 6,000 steps with its
learning rate at zero, and [Section 21.3](#sec_lm_low_precision) changed the
arithmetic of such a run without touching its shape. A released model is
seldom the end of its own training. The people who trained a base model
on web text want it to be better at mathematics, or to read a language of
which the web holds little, or to work through a problem before it
answers. Nobody trains for another month from nothing to get there. One
loads the checkpoint and trains on, with the same loss and the same loop,
on a different stream of text. This is *continued pretraining*, a
practice that already helped encoders on the tasks of a new domain
(Gururangan et al., 2020).

The worry that comes with it is as old as training networks by gradient
descent. In 1989 McCloskey and Cohen taught a small network the sums with
one, from 1 + 1 to 9 + 1, and then the sums with two. After a few passes
over the twos the network had lost most of the ones
(McCloskey & Cohen, 1989). A language model with six hundred million
weights is not that network, but its situation is the same: the gradient
of the new text has no term that remembers the old. What does a new
domain cost in what the model knew, and what can be done about it?

Two decisions are ours. The first is the learning rate. A finished model
sits where a rate of zero left it, and its optimizer state is gone, so
the schedule has to start again. The second is the data, and here lies
the idea of this section. How much a model forgets depends less on how
far it moves than on the directions in which it moves, and a share of old
text in the new stream, called *replay*, is what tells the optimizer
which directions are costly. We work this out for a model with two
weights and test it on four continued runs of a released model. Then we
look at the same operation at full size, in the stages of a production
recipe whose intermediate checkpoints are public. Training on
instructions and on rewards, which follows such stages, is the subject of
[Fine-Tuning](24_chapter_lm-07-finetuning.md#chap_lm_finetuning). Here the loss is next-token prediction on
whole documents throughout.

<a id="continued-pretraining-imports" name="continued-pretraining-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="continued-pretraining-imports-extra" name="continued-pretraining-imports-extra"></a>

```python
%%tab pytorch
import pandas as pd
```

Let us see the effect once before we study it. The base model is
Qwen3-0.6B-Base, which [Section 18.1](24_chapter_lm-01-pretrained.md#sec_lm_hf_models) loaded and
[Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites) evaluated. The new domain is *reasoning
traces*. A trace is a question followed by the long think-aloud solution
of a larger model, written as a conversation between chat markers, the
strings `<|im_start|>` and `<|im_end|>` that open and close each turn
([Chat Templates](24_chapter_lm-01-pretrained.md#subsec_lm_templates)). The cell reads an early evaluation of
one of this section's runs, 15 steps and 3.9 million tokens after its
start. It prints the loss on traces that the run has not trained on, the
loss on general web text, and the mean accuracy on a suite of six
multiple-choice tasks like that of [Section 21.2](#sec_lm_reference_model). The
output calls the run arm A. As in that section, an arm is one of the runs
that an experiment compares.

<a id="continued-pretraining-opening" name="continued-pretraining-opening"></a>

```python
%%tab pytorch
runs = d2l.cpt_qwen_runs()
look = runs.logs.set_index(['arm', 'step']).reindex([('base', 0), ('A', 15)])
suite = d2l.suite_mean(runs.items).reindex([('base', 0), ('A', 15)])
trace, web = look['domain_loss'].to_numpy(), look['general_loss'].to_numpy()
print(f'after {look["tokens"].iloc[1] / 1e6:.1f}M trace tokens (arm A): '
      f'held-out trace loss {trace[0]:.2f} → {trace[1]:.2f} nats/token')
print(f'general web text: {web[0]:.2f} → {web[1]:.2f}')
print(f'suite ({len(d2l.CPT_TASKS)} tasks, mean accuracy): '
      f'{100 * suite.iloc[0]:.1f}% → {100 * suite.iloc[1]:.1f}%')
```

Fifteen steps were enough. The model was pretrained on tens of trillions
of tokens (Yang et al., 2025), and about one ten-millionth of
that amount lowered its loss on traces by 0.17 nats per token and raised
its loss on web text by 0.14. The six tasks did not notice. These are the
three observations that will run through the section: the new domain is
learned quickly, the loss on old text rises at once, and a suite of
multiple-choice tasks is too coarse an instrument to see the damage.

### Re-Warming a Finished Model <a id="re-warming-a-finished-model" name="re-warming-a-finished-model"></a>

In what state does a finished model reach us? Its weights are where the
last step left them. Its learning rate had decayed to zero, or close to
it. And the two running averages of AdamW, the moments from which every
step is computed ([Decoupled Weight Decay (AdamW)](15_chapter_optimization-02-adam-and-adamw.md#sec_adamw)), are not part of a release: the
files of Qwen3 hold weights and no optimizer state. A continued run
therefore begins with an optimizer that knows nothing and a learning rate
that has to come up from zero. Each of the two has a consequence for the
loss on the old data, and neither has anything to do with the new domain.

The first is the cold optimizer. At its first step Adam divides a single
gradient by its own magnitude, so that every weight moves by the full
learning rate in the direction that one batch suggests
([Learning-Rate Warmup](15_chapter_optimization-02-adam-and-adamw.md#subsec_scheduler-warmup)). In the stable phase of the reference
run the typical move was less than a quarter of the rate
([Section 21.2](#sec_lm_reference_model)). At the start of training a first step
of this size disturbs a random initialization, which has nothing to lose.
Here it disturbs a trained model. A few steps of warmup keep the first
moves small until the averages hold more than one batch.

The second is the rate itself. With a constant learning rate $\eta$ the
weights do not settle in a minimum. They fluctuate around it, and
[Section 9.2](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_sgd) showed that for SGD on a quadratic loss the fluctuation
raises the expected loss above the minimum $\ell^\ast$ by an amount
proportional to the rate,

$$\mathbb{E}[\ell] - \ell^\ast \approx \frac{\eta\\,\textrm{tr}\\,\boldsymbol{\Sigma}}{4b},$$

where $\boldsymbol{\Sigma}$ is the covariance of the gradients of single
examples and $b$ the batch size. The decay at the end of a run removes
this excess, and raising the rate again brings it back. The formula will
not give us numbers for AdamW on a transformer, but it makes a prediction
that we can test: early in a continued run the loss on the *old* data
rises, and it rises more at a higher peak rate. We call this rise the
*re-warm bump*.

Raising the rate and decaying it again is nevertheless what one does, and
published experience supports it. Re-warming first raises the loss on old
and new data alike and improves the result on the new data in the longer
run (Gupta et al., 2023). At a larger scale re-warming,
re-decaying and replay together matched training again from scratch on
all the data (Ibrahim et al., 2024). Our runs use 10 steps
of warmup and a cosine decay to a tenth of the peak.

There is one way around both consequences, and it has to be planned. A
run with a constant phase can save its full state there, weights and
moments, and a decay can be started from such a state at any later time
([Branching Off the Plateau](15_chapter_optimization-02-adam-and-adamw.md#subsec_scheduler-branching)). The reference run saved one at
step 5,100. Continuing from it needs no re-warming, since the rate never
went down, and no cold start, since the moments are in the file. Whoever
continues a released model does not have this choice. We therefore take
the released model first and return to the saved state once its results
are in.

### Replay and the Forgetting Frontier <a id="replay-and-the-forgetting-frontier" name="replay-and-the-forgetting-frontier"></a>

Suppose that the schedule is settled. The model still moves away from
where it was, toward weights that suit the new text, and the old loss
rises because of where it goes. To see what governs this rise we need two
numbers per run. The *gain* is the fall of the loss on the new domain,
and the *forgetting* is the rise of the loss on general text, both
against the base model. A run is a point in the plane of the two, and the
question is which points can be reached.

#### A Quadratic Model <a id="a-quadratic-model" name="a-quadratic-model"></a>

Real loss surfaces are difficult to reason about. Let us therefore start
from the simplest case that contains both losses and generalize
afterwards. The model has one weight $\theta$. The base model is at
$\theta = 0$, a minimum of the general loss, and the domain would like
the weight at $\theta = \Delta$:

$$\ell\_{\textrm{g}}(\theta) = \tfrac{1}{2}\\,h\_{\textrm{g}}\\,\theta^2, \qquad \ell\_{\textrm{d}}(\theta) = \tfrac{1}{2}\\,h\_{\textrm{d}}\\,(\theta - \Delta)^2.$$

The curvatures $h\_{\textrm{g}}$ and $h\_{\textrm{d}}$ say how steeply each
loss rises away from its minimum. Wherever training ends, it ends at some
fraction $s$ of the way, $\theta = s\Delta$. There the general loss has
risen by $\tfrac12 h\_{\textrm{g}}\Delta^2 s^2$ and the domain loss has
fallen by $\tfrac12 h\_{\textrm{d}}\Delta^2\\,(1 - (1 - s)^2)$. We write
both as fractions of their values at $s = 1$, where the model has gone
all the way. The forgetting is then $\phi = s^2$ and the gain
$\gamma = 2s - s^2$, and eliminating $s$ leaves a relation in which
neither curvature appears, nor the distance:

$$
\gamma = 2\sqrt{\phi} - \phi.
$$

<p align="right">(21.4.1)</p>

<a id="eq_lm_cpt_frontier" name="eq_lm_cpt_frontier"></a>

For every level of forgetting this curve gives the largest gain that the
model allows, and we call such a curve a *frontier*. It rises steeply
from the origin and flattens. Its slope is $1/\sqrt{\phi} - 1$, infinite
at $\phi = 0$ and zero at $\phi = 1$. A model that moves a tenth of the
way has 19% of the gain for 1% of the forgetting, and one that moves half
the way has 75% for 25%. The reason is that the base model sits at a
minimum of the old loss, where that loss is flat, and far from a minimum
of the new one. The first steps away from a minimum are nearly free. It
is the last ones that are expensive.

How does a run choose its $s$? Replay with a share $r$ of general data
minimizes the mixture $(1 - r)\\,\ell\_{\textrm{d}} + r\\,\ell\_{\textrm{g}}$,
whose minimum lies at

$$s = \frac{(1 - r)\\,h\_{\textrm{d}}}{(1 - r)\\,h\_{\textrm{d}} + r\\,h\_{\textrm{g}}}.$$

The weight stops earlier the larger the share of replay and the steeper
the general loss is against that of the domain. Stopping early, or
training at a lower rate for the same number of steps, also ends at some
$s \lt  1$. With one weight there is a single road from $0$ to $\Delta$, and
every method picks a point of the same curve. Replay is then no better
than stopping early, which is a little disappointing. One dimension is
too few to show what replay is for.

Two are enough. For a weight vector $\boldsymbol{\theta}$ with Hessians
$\mathbf{H}\_{\textrm{g}}$ and $\mathbf{H}\_{\textrm{d}}$, the base at the
origin and the optimum of the domain at
$\boldsymbol{\theta}\_{\textrm{d}}$, the minimum of the mixture is

$$\boldsymbol{\theta}\_r = \bigl((1 - r)\\,\mathbf{H}\_{\textrm{d}} + r\\,\mathbf{H}\_{\textrm{g}}\bigr)^{-1} (1 - r)\\,\mathbf{H}\_{\textrm{d}}\\,\boldsymbol{\theta}\_{\textrm{d}},$$

an average of the two optima in which each is weighted by its share and
its curvature. Take $\mathbf{H}\_{\textrm{g}} = \textrm{diag}(10, 0.1)$,
$\mathbf{H}\_{\textrm{d}} = \mathbf{I}$ and
$\boldsymbol{\theta}\_{\textrm{d}} = (1, 1)$. The general loss is a
hundred times steeper along the first weight than along the second, and
the domain asks for the same move in both. Since both matrices are
diagonal, each weight follows the formula for one weight with its own
curvature, and at $r = 0.25$ the first weight goes 23% of the way and the
second 97%. Training without replay knows nothing of
$\mathbf{H}\_{\textrm{g}}$. Its gradient points straight at
$\boldsymbol{\theta}\_{\textrm{d}}$, because $\mathbf{H}\_{\textrm{d}}$ is
the identity here, and a run that stops early has moved both weights by
the same fraction.

The next cell checks [Eq. 21.4.1](#eq_lm_cpt_frontier) numerically for
$h\_{\textrm{g}} = 10$ and $h\_{\textrm{d}} = 1$ and then follows both
roads in the example with two weights. For four levels of forgetting it
prints the gain that replay reaches and the gain of the straight road.
The forgetting is in the units of the general loss here, which would rise
by 5.05 at $\boldsymbol{\theta}\_{\textrm{d}}$, and the gain is a fraction
of the largest possible, since $\ell\_{\textrm{d}}(\mathbf{0}) = 1$.

<a id="continued-pretraining-quadratic" name="continued-pretraining-quadratic"></a>

```python
%%tab pytorch
r = np.linspace(0, 1, 1001)  # 1-D: theta_g = 0, theta_d = 1, h_g = 10, h_d = 1
th = (1 - r) / ((1 - r) + 10 * r)  # the replay solution at share r
F1, G1 = th ** 2, 1 - (1 - th) ** 2  # normalized forgetting and gain
err = np.abs(G1 - (2 * np.sqrt(F1) - F1)).max()
h, th_d = np.array([10.0, 0.1]), np.array([1.0, 1.0])  # diag(H_g), theta_d
r = np.linspace(0, 1, 200_001)[:, None]
paths = {'replay': (1 - r) * th_d / ((1 - r) + r * h),  # argmin of the mix
         'early stopping': (1 - r) * th_d}  # gradient flow on L_d from 0
forget = {k: 0.5 * (h * th ** 2).sum(1) for k, th in paths.items()}
gain = {k: 1 - 0.5 * ((th - th_d) ** 2).sum(1) for k, th in paths.items()}
at = lambda k, f: np.interp(f, forget[k][::-1], gain[k][::-1])
print(f'1-D frontier identity: max error {err:.1e}')
print('forgetting  replay gain  early-stopping gain')
for f in (0.05, 0.1, 0.2, 0.4):
    print(f'{f:>10}  {at("replay", f):11.3f}  {at("early stopping", f):19.3f}')
assert err < 1e-9
assert (round(at('replay', 0.2), 2), round(at('early stopping', 0.2), 2)) == (
    0.66, 0.36)
keep = {k: forget[k] <= 0.5 for k in paths}
d2l.plot([forget[k][keep[k]] for k in paths],
         [gain[k][keep[k]] for k in paths], 'forgetting', 'domain gain',
         legend=list(paths))
```

The identity holds to rounding. In the table replay gains more at every
level: at a forgetting of 0.2 it reaches 0.66 of the possible gain, and
the straight road 0.36. At that level both roads have moved the first
weight about a fifth of the way, which is all that the forgetting allows.
Replay has moved the second weight almost all the way as well, at next to
no cost, while the straight road has moved it a fifth too. Replay does
not hold the model back. It tells the optimizer in which directions the
old loss is steep, and the model goes far in the others.

Nothing can do better. A point with as little forgetting as a minimum of
the mixture and with more gain would give the mixture a smaller value
than its minimum. The replay solutions are therefore the frontier of the
model with two weights, and the straight road lies below it.

How much of this should we believe of a transformer? The model assumes
two fixed bowls and a run that reaches the bottom of their mixture. Our
runs last 305 steps and reach no minimum, and nobody has measured the
curvatures of two losses in six hundred million dimensions. We take two
things
from it, and no numbers. One is a prediction: a run with replay should
lie above the curve that the runs without replay trace out as their
learning rate or their length varies. The other is the shape of that
curve. The straight road of the cell is concave like the curve for one
weight, and a concave curve lies on or above every chord between two of
its points. This will let us test the prediction with two runs without
replay.

#### Replay as a Seeded Mixture <a id="replay-as-a-seeded-mixture" name="replay-as-a-seeded-mixture"></a>

In the data, replay is a mixture of two streams
([Section 20.4](24_chapter_lm-03-data.md#sec_lm_data_mixtures)): a share $r$ of the windows comes from
general text. The obvious implementation flips a biased coin for every
window, and it destroys a property that [Section 21.1](#sec_lm_data_path) took
pains to establish, namely that the batch of a step is a function of the
files, the seed and the step. After a million flips the position in each
stream depends on all of them, and a run that is interrupted must save
the generator and both positions, or it reads other data than it would
have read without the interruption. An exercise of that section asked
where to keep the positions. The class below gives one answer. At step
$t$ it draws the number of windows that each stream contributes from a
multinomial distribution, with a generator that is seeded by the seed of
the run and by $t$. The counts of a step can thus be computed without the
steps before it. The position of a stream at step $t$ is the sum of its
counts over the earlier steps, and the class keeps these sums in a table,
which it extends when it is asked for a later step. Each stream hands out
its windows in its own shuffled order, whatever the weights of the
mixture.

<a id="continued-pretraining-mixstream" name="continued-pretraining-mixstream"></a>

```python
%%tab pytorch
class MixStream:  #@save
    """Batches of global_batch windows from several streams: step s draws
    each stream's count from a multinomial seeded by (seed, s) and takes
    that stream's next windows; the cursors follow from the seed alone."""
    def __init__(self, streams, weights, global_batch, seed=0, rank=0,
                 world=1):
        self.streams, self.global_batch = streams, global_batch
        self.weights = np.asarray(weights, dtype=float) / np.sum(weights)
        self.seq_len = streams[0].seq_len
        self.eos_id = streams[0].shards.eos_id
        self.seed, self.rank, self.world, self.step = seed, rank, world, 0
        self._cum = np.zeros((1, len(streams)), dtype=np.int64)

    def counts(self, step):
        rng = np.random.default_rng([self.seed, step])
        return rng.multinomial(self.global_batch, self.weights)

    def cursors(self, step):
        """Windows each stream has given before step (prefix sums)."""
        while len(self._cum) <= step:  # extend the table, doubling it
            n = len(self._cum)
            c = np.stack([self.counts(s) for s in range(n - 1, 2 * n - 1)])
            self._cum = np.concatenate([self._cum,
                                        self._cum[-1] + c.cumsum(0)])
        return self._cum[step]

    def batch(self, step):
        W = np.concatenate([d2l._stream_windows(s, int(a), int(k)) for s, a, k
                            in zip(self.streams, self.cursors(step),
                                   self.counts(step))])
        W = W[np.random.default_rng([self.seed, step, 1]).permutation(len(W))]
        return d2l._window_batch(W[self.rank::self.world], self.eos_id)
```

One function builds the stream.

<a id="continued-pretraining-mix-streams" name="continued-pretraining-mix-streams"></a>

```python
%%tab pytorch
def mix_streams(streams, weights, global_batch, seed=0, rank=0,  #@save
                world=1):
    """A MixStream: global_batch windows per step from streams in the
    shares weights (rank's slice of each batch)."""
    return MixStream(streams, weights, global_batch, seed, rank, world)
```

The state of such a stream is its seed and its step, and the library adds
the two methods that save and restore them. Two properties need a test.
We mix two copies of the validation shard of the reference corpus, read
under different seeds, in the proportion 3 to 1 at 128 windows per step.
Over 10,000 steps the share of the second stream should be 0.25 to within
three standard errors of a binomial count, which is 0.0011 here. And a
second stream that is restored from the state of one stopped after 4,321
steps should produce the same next 100 batches.

<a id="continued-pretraining-mix-check" name="continued-pretraining-mix-check"></a>

```python
%%tab pytorch
val = d2l.reference_shards('val')
streams = lambda: [d2l.PackedStream(val, 256, 128, seed=s) for s in (0, 1)]
mix = d2l.mix_streams(streams(), (0.75, 0.25), 128)
counts = np.stack([mix.counts(s) for s in range(10_000)])
share = counts[:, 1].sum() / counts.sum()
se = math.sqrt(0.25 * 0.75 / counts.sum())
print(f'replay share over 10,000 steps: {share:.5f} (target 0.25, '
      f'3 SE = {3 * se:.4f})')
mix.step = 4_321  # a run that stopped here saved mix.state_dict()
resumed = d2l.mix_streams(streams(), (0.75, 0.25), 128)
resumed.load_state_dict(mix.state_dict())
a, b = iter(mix), iter(resumed)
same = all(torch.equal(next(a)['input_ids'], next(b)['input_ids'])
           for _ in range(100))
print(f'resumed at step 4,321: next 100 batches '
      f'{"identical" if same else "DIFFERENT"}')
assert abs(share - 0.25) < 3 * se and same
```

Both hold. Drawing the counts at random realizes any weights without
rounding, at the cost of a share that fluctuates from batch to batch: a
quarter of 128 windows is 32, give or take about 5. Over a run the share
is the one we asked for, and a resumed run reads what it would have read.
One more consequence will matter below. Because a stream keeps its own
order, an arm with a quarter of replay reads the same trace windows as an
arm without replay, in the same order, and gets through three quarters as
many.

#### Estimates of Gain and Forgetting <a id="estimates-of-gain-and-forgetting" name="estimates-of-gain-and-forgetting"></a>

The two coordinates of a run are differences of losses. The gain is the
loss of the base on a held-out set of the domain minus that of the
continued model, and the forgetting is the loss of the continued model on
a general set minus that of the base. Each loss is a sum over tokens
divided by their number, and the tokens of one document are not
independent, so an interval has to resample whole documents, as the
clustered bootstrap of [Clustered Items](24_chapter_lm-01-pretrained.md#subsec_lm_eval_clustered) does. The base
and all arms are scored on the same documents, and the function below
applies the same resamples to all of them, which makes every difference a
paired one.

<a id="continued-pretraining-forgetting-gain" name="continued-pretraining-forgetting-gain"></a>

```python
%%tab pytorch
def forgetting_gain(base, docs, n_boot=2000, seed=0):  #@save
    """Per arm: domain gain (base minus arm loss on the domain set) and
    forgetting (arm minus base loss on the general set), in nats per token,
    with 95% intervals from resampling documents (the same resamples for
    the base and every arm); fg.attrs['draws'] keeps the replicates."""
    draws = {}
    for i, (s, key, sign) in enumerate((('domain', 'gain', 1),
                                        ('general', 'forget', -1))):
        ids = base.loc[base['set'] == s, 'doc_id'].to_numpy()
        if len(ids) == 0:  # a pending result
            continue
        idx = np.stack([*d2l.cluster_resample(ids, n_boot, seed + i),
                        np.arange(len(ids))])  # the point estimate last
        def loss(df):  # token-weighted: summed NLL over scored tokens
            d = df[df['set'] == s].set_index('doc_id').loc[ids]
            nll, n = d['sum_nll'].to_numpy(), d['n_tokens'].to_numpy()
            return nll[idx].sum(1) / n[idx].sum(1)
        for arm, df in docs.groupby('arm', sort=False):
            draws.setdefault(arm, {})[key] = sign * (loss(base) - loss(df))
    rows = [dict(arm=arm, **{f'{k}{q}': v for k, x in d.items() for q, v in
                             zip(('', '_lo', '_hi'), (x[-1], *np.percentile(
                                 x[:-1], [2.5, 97.5])))})
            for arm, d in draws.items()]
    fg = pd.DataFrame(rows, columns=['arm', 'gain', 'gain_lo', 'gain_hi',
                                     'forget', 'forget_lo', 'forget_hi'])
    fg.attrs['draws'] = draws
    return fg
```

Before the estimator meets real runs we try it on data whose answer we
know. We make up 400 documents per set, between 100 and 3,000 tokens long
and with losses around 2.5 nats per token. The arm is better by 0.05 nats
per token on the domain set, with some noise per document, and unchanged
on the general set.

<a id="continued-pretraining-estimator-check" name="continued-pretraining-estimator-check"></a>

```python
%%tab pytorch
rng = np.random.default_rng(0)
n_tok = rng.integers(100, 3000, 800)
per_tok = 2.5 + 0.3 * rng.standard_normal(800)
synth = pd.DataFrame(dict(set=np.repeat(['domain', 'general'], 400),
                          doc_id=np.tile(np.arange(400), 2), n_tokens=n_tok,
                          sum_nll=per_tok * n_tok))
shift = np.where(synth['set'] == 'domain', 0.05, 0.0)
noise = 0.05 * rng.standard_normal(800) * (synth['set'] == 'domain')
arm = synth.assign(arm='X', sum_nll=(per_tok - shift + noise) * n_tok)
est = d2l.forgetting_gain(synth, arm).iloc[0]
print(f'planted 0.050: estimated {est.gain:.3f} '
      f'[{est.gain_lo:.3f}, {est.gain_hi:.3f}]')
assert est.gain_lo < 0.05 < est.gain_hi
```

The estimate is 0.047, and its interval from 0.042 to 0.053 contains the
0.05 that we planted.

### Continued Runs of Two Models <a id="continued-runs-of-two-models" name="continued-runs-of-two-models"></a>

#### Base Model and Data <a id="base-model-and-data" name="base-model-and-data"></a>

The training loop of [Section 21.2](#sec_lm_reference_model) expects a model of
our own class, one that takes the document mask of
[Section 21.1](#sec_lm_data_path) with every batch. `PackedGPT.adopt` wraps the
weights of the released model in that class without copying them. A
wrapper of this kind is a place for silent errors, so the cell checks two
things on four validation sequences of 512 tokens. Without a mask the
wrapped model must return the logits of the original bit for bit. With a
mask that declares each sequence a single document, which sends the
computation through the masked attention kernel, the loss must agree to
within the rounding of bf16.

<a id="continued-pretraining-adopt" name="continued-pretraining-adopt"></a>

```python
%%tab pytorch
qwen = d2l.load_qwen3('Qwen/Qwen3-0.6B-Base', device=d2l.try_gpu())
packed = d2l.PackedGPT.adopt(qwen)
X = d2l.qwen3_val_tokens(n=4, T=512).to(d2l.try_gpu())
one_doc = d2l.PackCtx(torch.zeros_like(X, dtype=torch.int32),
                      torch.arange(512, device=X.device).int().expand_as(X))
with torch.no_grad():
    ref, plain, masked = qwen(X), packed(X), packed(X, one_doc)
nll = lambda z: F.cross_entropy(z[:, :-1].flatten(0, 1).float(),
                                X[:, 1:].flatten())
print(f'adopt, no context: '
      f'{"identical logits" if torch.equal(ref, plain) else "DIFFERENT"}')
print(f'adopt, one-document mask vs causal: loss {nll(masked):.4f} vs '
      f'{nll(plain):.4f} nats/token (bf16)')
assert torch.equal(ref, plain) and abs(nll(masked) - nll(plain)) < 2e-2
del qwen, packed, ref, plain, masked
d2l.lm_free()
```

The logits are identical, and the two losses differ by less than a
thousandth of a nat.

Now the data. A document is one conversation: a question between the
markers of a user turn, then an assistant turn that opens a block with
`<think>`, reasons for hundreds or thousands of tokens, closes the block
with `</think>` and states its answer. Here is one of the shortest
documents of our training stream, with most of its working left out.

```text
<|im_start|>user
Alex has 4 new shirts. Joe has 3 more new shirts than Alex. If Ben has
eight more new shirts than Joe, how many new shirts does Ben have?<|im_end|>
<|im_start|>assistant
<think> Let's break this down step by step.

1. **Alex has 4 new shirts.**
[...]
</think>

$\boxed{15}$<|im_end|>
```

Every document of ours closes its think block, because a model trained on
traces that were cut off learns to write replies that never finish
thinking.

The training stream mixes two kinds of trace. About 60% of its tokens are
long traces from OpenThoughts3-1.2M (Guha et al., 2025), a
public collection of 1.2 million long solutions, sixteen to each of about
75,000 questions, all written by the reasoning model QwQ-32B. We keep
complete traces of at most 8,192 tokens. The other 40% are short worked
solutions that we generated for this section. Qwen3-8B, a model of the
same family with 8 billion parameters, solved the training problems of
three collections: GSM8K (Cobbe et al., 2021), MATH
(Hendrycks et al., 2021) and AQuA-RAT
(Ling et al., 2017). A solution was kept only if its final
answer agreed with the reference, a filter that admits several correct
solutions of one problem (Yuan et al., 2023). Each solution is
wrapped like a trace, with the working inside the think block and the
boxed answer after it, as in the example. Why two kinds? Small models do
not consistently benefit from the long reasoning of a strong teacher, and
a mixture of long and short chains serves them better
(Li et al., 2025).

Anyone who builds training data from generated text has three questions
to answer. Who wrote the problems? For the short solutions people did, in
all three collections. The questions of OpenThoughts3 are of both kinds:
its authors took some from human sources and others from collections that
models had written. Which model wrote the solutions, and under which
licence? QwQ-32B wrote the long ones and Qwen3-8B the short ones, and the
table below lists the licences. And could a test set have slipped in?
This question needs a filter. A document that shares a run of thirteen
words with a test problem of GSM8K or of MATH-500, the two sets on which
we will examine the models, is dropped, and so is every trace whose
question occurs in the held-out set.

That set consists of 500 conversations of OpenThoughts3 whose questions
no training document asks. With sixteen solutions to every question in
the collection, holding out documents would not be enough, so the set is
held out by question. The losses below read the first two million tokens
of the 196 conversations in the table, and thus nearly all of them. The
conversations are long, about 11,000 tokens on average and up to about
15,000, where no training trace has more than 8,192. They are scored in
windows of 2,048 tokens, so most windows begin in the middle of a
solution. The trace loss of this section is for the most part the loss of
continuing a line of reasoning whose beginning is out of sight. The
general set is validation text of FineWeb-Edu
(Penedo et al., 2024), web pages from the same corpus
as the replay stream and from a different file of it. A third set is
neither old nor new domain: the held-out sections of this book
([The Book as a Corpus](24_chapter_lm-02-encoders.md#subsec_lm_book_corpus)), technical prose on which no arm
trains. The cell prints the five streams, with their sizes in tokens of
the Qwen3 tokenizer.

<a id="continued-pretraining-data" name="continued-pretraining-data"></a>

```python
%%tab pytorch
data = d2l.cpt_data('t2')
print(data.table.rename(columns=dict(documents='docs')).to_string(
    index=False, formatters={'docs': '{:,}'.format,
                             'tokens': '{:,}'.format}))  # Qwen tokens
```

The traces amount to 84 million tokens in 75,545 documents, a little more
than one arm reads, so no arm sees a document twice. In the source column
CoT stands for chain of thought, the written-out working of the short
solutions. The licences in the last column are those of the sources:
Apache-2.0 for OpenThoughts3, for AQuA-RAT and for the model that wrote
the short solutions, MIT for GSM8K and MATH, ODC-By for FineWeb-Edu.

#### The Arms <a id="the-arms" name="the-arms"></a>

All four arms start from the same weights and train for 305 steps of
262,144 tokens, that is 128 windows of 2,048, which makes 80 million
tokens. They differ in two settings ([Table: The four continued runs of Qwen3-0.6B-Base](#tab_lm_cpt_arms)). Arm A is
the plain continued run at a peak learning rate of $10^{-4}$. Arm B
replaces a quarter of its windows by replay. Arm C keeps the data of A
and lowers the rate tenfold, which is the simplest way to forget less
and, in the quadratic model, a run that stops early on the straight road.
Arm A′ repeats A with another order of the data. It measures nothing new
and is the most important of the four, because the difference between A
and A′ is the size below which no other difference means anything.

The four continued runs of Qwen3-0.6B-Base. All other settings are shared.

<a id="tab_lm_cpt_arms" name="tab_lm_cpt_arms"></a>

| Arm | Peak learning rate | Replay share | Data order |
|---|---|---|---|
| A | $10^{-4}$ | 0 | seed 0 |
| B | $10^{-4}$ | 0.25 | seed 0 |
| C | $10^{-5}$ | 0 | seed 0 |
| A′ | $10^{-4}$ | 0 | seed 1 |

The shared recipe follows the reference run, without its z-loss: AdamW
with $\beta\_1 = 0.9$, $\beta\_2 = 0.95$ and weight decay 0.1, gradients
clipped at norm 1, products in bf16 with the weights kept in fp32, and
document masks. The schedule is the one announced above, 10 steps of
warmup and a cosine decay to a tenth of the peak, and the moments start
from zero. The losses on half a million tokens of each evaluation set are
recorded every 3 steps for the first 30 steps, where the bump should be,
and every 15 steps after that. At the end each arm is scored on two
million tokens of each set (the book is shorter and is read whole), on
the suite and on a test of arithmetic that we come to shortly. An arm
takes about two hours on one of our GPUs. The cell loads the stored
results, after checking that they were produced by the configuration it
states.

<a id="continued-pretraining-arms" name="continued-pretraining-arms"></a>

```python
%%tab pytorch
ARMS = {'A': dict(peak_lr=1e-4, replay=0.0, data_seed=0),
        'B': dict(peak_lr=1e-4, replay=0.25, data_seed=0),
        'C': dict(peak_lr=1e-5, replay=0.0, data_seed=0),
        'A′': dict(peak_lr=1e-4, replay=0.0, data_seed=1)}
runs = d2l.cpt_arms(ARMS, base='Qwen/Qwen3-0.6B-Base', tokens=80_000_000,
                    seq_len=2048, batch_tokens=262_144, warmup=10,
                    final_frac=0.1)
cols = {'arm': 'arm', 'domain_loss': 'trace loss',
        'general_loss': 'general loss', 'book_loss': 'book loss',
        'suite': 'suite mean', 'gsm8k_chat': 'GSM8K chat'}
percent = lambda v: '–' if pd.isna(v) else f'{100 * v:.1f}%'
print(runs.table[list(cols)].rename(columns=cols).to_string(
    index=False, float_format='{:.3f}'.format,
    formatters={'suite mean': percent, 'GSM8K chat': percent}))
d2l.plot_cpt_curves(runs)
```

The table gives the final losses in nats per token, and the plot shows
how they came about. Without replay the loss on held-out traces falls
from 1.66 to 1.35, and the loss on web text rises from 2.65 to 2.86. (The
opening read the first half million tokens of the traces, on which the
base model stands at 1.63.) At a tenth of the rate the trace loss falls
to 1.40 and the web loss rises to 2.70. More rate gives more of both.
Arms A and A′ agree to within 0.002 in every loss, so these differences
are dozens of times the yardstick.

In the curves the trace loss does most of its falling within the first
ten million tokens. The web loss of arm A jumps in the first steps, comes
part of the way back, and then climbs for the rest of the run. With
replay it rises more slowly, turns around after about a quarter of the
run and ends close to that of arm C.

The book is the surprise of the table. No arm trained on it, and it is
neither web text nor reasoning, yet its loss rises in every arm: by 0.14
nats without replay, by 0.08 with it, and by 0.04 at the low rate.
Forgetting is thus not confined to the text on which we happen to measure
it. And replay protects best what it replays: on web pages arm B is left
with a fifth of arm A's rise, on the 46 sections of the book with more
than half.

#### GSM8K in Two Formats <a id="gsm8k-in-two-formats" name="gsm8k-in-two-formats"></a>

Before we test the prediction about replay, one question about the gain
cannot wait. A lower loss on held-out traces is not yet a skill. The
traces are solutions of problems, so the direct question is whether the
arms solve problems better, and for this we take a test set: 500 problems
of GSM8K, the grade-school word problems of
[Generated Answers](24_chapter_lm-01-pretrained.md#subsec_lm_generative), the same 500 for every model. We ask in
two formats, because the format of the traces is not the one in which a
base model is normally asked.

The *completion* format is the way to ask a base model. The prompt holds
eight worked examples, each a line `Q:` with a question and a line `A:`
with a short solution, then the new question, and the model continues
after the last `A:` ([Example: A Published GSM8K Score](24_chapter_lm-01-pretrained.md#subsec_lm_protocol_example)). Decoding is
greedy, with at most 256 new tokens. The *chat* format is that of the
traces: one user turn with the question and nothing else, after which the
model may think. Here a reply may take 16,384 new tokens, and it is
sampled, because greedy decoding of long reasoning falls into loops that
repeat a passage until the budget is spent. The sampler
([Section 8.6](13_chapter_recurrent-neural-networks.md#sec_decoding)) runs at a temperature of 0.6 with top-p 0.95 and
top-k 20, the settings that the model card of Qwen3 recommends for
thinking, and with a seed per problem. The answer of a chat reply is the
boxed number after its `</think>`. A reply that reaches the budget, or
one that ends without closing its think block, has no answer and counts
as wrong.

Under this rule the chat score depends on the length of the thinking as
well as on its quality, so we add a second reading. For a reply without
an answer we close the think block ourselves, append the words "The final
answer is" and an open box, and let the model write a number. This is
*budget forcing* (Muennighoff et al., 2025). With it every
problem has an answer, and the column `forced` reports the accuracy.

The completion format has a trap. A model that has trained on
chat-formatted documents may end a plain answer the way those documents
end. Our short solutions end with `</think>`, a boxed answer and the
end-of-turn marker `<|im_end|>`, and a model that has read tens of
thousands of them will sometimes finish its answer to the ninth question
with the same tail, and then write on. What happens next is decided by
the evaluation code. If generation stops only at the next `Q:`, the tail
is part of the reply. A scorer that takes the last number of the reply
may still find the right one. A scorer that expects the phrase "The
answer is" near the end may find nothing, and then the model scores zero
on problems that it has solved. The authors of Olmo 3 met the effect at
full strength. With chat markers in the data of a late pretraining stage
their base model wrote the markers at inference, and its GSM8K score fell
from 49 to 0, mostly because the answers could no longer be parsed. They
took the markers out of that data (OLMo3, 2025).

On the side of evaluation the remedy has three parts, and the standard
harnesses implement the first two.

1. Stop generation at the delimiter of the prompt, here the `Q:` that
   would open a tenth problem, at the end-of-document token, and at every
   chat marker that the model may have seen. The GSM8K tasks of
   lm-evaluation-harness stop at the delimiter, at the end-of-document
   token and at `<|im_end|>`
   (Biderman et al., 2024), and OLMES, the
   evaluation standard of [Section 18.4](24_chapter_lm-01-pretrained.md#sec_lm_scoring), adds a blank line
   (Gu et al., 2025). We add the start-of-turn marker
   `<|im_start|>` and the two think markers.
2. Score only the text before the stop.
3. Report how many replies ended at a chat marker. Before blaming a
   change of the score on them, check whether those replies are less
   accurate than the others.

The third part is there because the obvious inference can be wrong. In
runs of ours whose short solutions came from another source, between
about an eighth and a quarter of the arms' completion replies ended at a
chat marker, and yet the arms were not measurably less accurate on those
problems than on the others. The scorer read only the text before the
first marker, so the leak changed no score. Under another scorer it could
have cost everything, as it did for Olmo 3. A leak of chat markers is
therefore an issue to look for, and to report, whenever a model that has
seen chat-formatted text is asked with a plain prompt. What it costs is a
separate question, which the stops and the scorer decide.

The cell prints three tables. The first gives, per model, the accuracy in
the completion format (`8-shot`), in the chat format and with forced
answers. Its last three columns are the share of chat replies cut at the
budget, the share that never close their think block, and the share of
completion replies that ended at a chat marker. The second gives each
arm's change against the base in points, with a 95% interval from
resampling the problems in pairs ([Paired Differences](24_chapter_lm-01-pretrained.md#subsec_lm_eval_paired)). The
third is the check of part 3: per arm the number of replies that ended at
a chat marker, which it calls leaked, and the change against the base on
those problems and on the others.

<a id="continued-pretraining-gsm8k" name="continued-pretraining-gsm8k"></a>

```python
%%tab pytorch
tables = d2l.gsm8k_tables(runs.gsm8k)
if tables is None:  # the T1 stand-in
    print('GSM8K: scored for the Qwen arms only')
else:
    print(tables[0].to_string(index=False))
    print('change against the base, points [95% CI, paired items]')
    print(tables[1].to_string(index=False))
    print(tables[2].to_string(index=False))  # 8-shot: leaked items or not
```

Take the chat columns first. The base model, asked a bare question in the
chat format, gets 12% and runs to the budget in 72% of its replies. Arms
A, B and A′ get 64 to 68%. They close their think block and stop, and 1%
of their replies are cut. This is a gain of more than 50 points from 80
million tokens, and the replay of arm B took nothing from it that 500
problems can show, since B lies between A and A′. Arm C gets 35%, and its
last columns say why. It never runs out of budget, but 27% of its replies
end inside the think block. A tenth of the rate was enough to learn much
of the reasoning and not enough to learn where it ends: with forced
answers arm C reaches 52%.

The completion format gives a more sober answer. The base model gets 60%,
and every arm is 2 to 4 points lower with an interval that contains zero,
which is no measurable change. The training has left its mark on this
format all the same. At the high rate and without replay, about one
8-shot reply in eight now thinks aloud in the manner of the long traces
until its 256 tokens are spent, against about one in thirty for the base
model. A reply that is cut is seldom right. The table has no column for
this share. The share means that the budget is part of the 8-shot score
as well.

What, then, did 80 million tokens teach this model? The arms answer a
chat question somewhat more often than the base model answered with eight
worked examples, 64 to 68% against 60%, under another decoder and with 64
times the budget. With eight examples their own accuracy has not
measurably moved. The tables hold no evidence that the model learned more
arithmetic. What they show it learned is a format in which to use what it
knew.

The third table has little to work on in these runs. Between 1 and 16 of
the 500 replies ended at a chat marker, too few for any estimate in two
arms and for a narrow one in the other two. On the remaining problems the
change is that of the whole set. The check is in place, and this time it
has nothing to find.

#### The Re-Warm Bump <a id="the-re-warm-bump" name="the-re-warm-bump"></a>

We predicted that the loss on old data rises in the first steps of a
continued run, and more at a higher rate. To read this from the logs we
need a definition that separates a bump from the forgetting that follows
it. We take the largest rise of the general loss over its value before
the first update, within the first 40 steps, and call it a bump only if
the loss comes down again by more than 0.01 nats inside those 40 steps. A
loss that just keeps rising has no bump. Its rise is forgetting.

<a id="continued-pretraining-rewarm-bump" name="continued-pretraining-rewarm-bump"></a>

```python
%%tab pytorch
def rewarm_bump(runs, within=40, tol=0.01):  #@save
    """Per arm: the bump, the largest rise of the general loss over the
    arm's own loss at step 0 in the first `within` steps (nats per token);
    the step of that peak; and how much of it the end has healed (peak
    minus final loss; negative if the loss ends above the peak). The peak
    is a transient only if the loss falls more than `tol` below it inside
    the window; otherwise (still rising, or a flat top: forgetting) the
    bump is NaN."""
    rows = []
    logs = runs.logs.dropna(subset=['general_loss'])
    for arm, g in logs[logs['arm'] != 'base'].groupby('arm', sort=False):
        loss = g.set_index('step')['general_loss'].sort_index()
        early = loss.loc[:within]
        if 0 not in loss.index or len(early) < 2:
            continue
        peak = early.iloc[1:].idxmax()
        rise = loss[peak] - early.loc[peak:].min() > tol  # falls again
        rows.append(dict(arm=arm, step=peak,
                         bump=loss[peak] - loss[0] if rise else math.nan,
                         healed=loss[peak] - loss.iloc[-1] if rise
                         else math.nan))
    return pd.DataFrame(rows, columns=['arm', 'bump', 'step', 'healed'])
```

The table adds each arm's peak rate and the step at which its bump peaks.
The column `healed by the end` is the general loss at that peak minus the
final general loss, which is negative for an arm that ends above its
bump.

<a id="continued-pretraining-bump-table" name="continued-pretraining-bump-table"></a>

```python
%%tab pytorch
bump = d2l.rewarm_bump(runs).merge(runs.table[['arm', 'peak_lr']], on='arm')
nats = lambda v, none: none if np.isnan(v) else f'{v:.3f}'
bump['bump'] = bump['bump'].map(lambda v: nats(v, 'no transient'))
bump['healed'] = bump['healed'].map(lambda v: nats(v, '–'))
cols = {'arm': 'arm', 'peak_lr': 'peak lr', 'bump': 'bump (nats)',
        'step': 'step of the peak', 'healed': 'healed by the end'}
print(bump[list(cols)].rename(columns=cols).to_string(
    index=False, formatters={'peak lr': '{:.0e}'.format}))
```

The prediction holds in direction and fails in proportion. At a peak rate
of $10^{-4}$ the web loss rises by 0.17 and 0.19 nats in the two arms,
and at $10^{-5}$ by 0.05. Ten times the rate gives between three and four
times the bump, where the formula for SGD would give ten. A warmup too
short for the noise to build up does not rescue the formula, since it
then predicts a ratio above ten
(Exercise [Warmup and the noise excess](#ex_lm_continued_pretraining-warmup)).

The curves show what the formula leaves out, and it is more than a
factor. A noise excess lasts for as long as the rate is high. The bumps
of arms A and A′ peak at step 6, before the warmup is over, and are past
by step 12, with the rate at its peak. Only a fifth to a quarter of the
rise comes back. The rest stays, and the loss climbs on from there. Now
look at arm B, which has the rate, the warmup and the cold optimizer of
arm A. At step 6 its web loss has risen by a quarter as much. Its first
steps were as large and as cold as those of arm A. They pointed
elsewhere. Most of what we called a bump is therefore neither noise nor a
disturbed optimizer. It is better read as forgetting in a hurry: large
first steps in the direction of the new text, which a quarter of old text
in the batch is enough to turn.

One would still expect that whatever the rate caused heals as the rate
decays. The last column says otherwise. Arms A and A′ end *above* their
bump, by 0.04 and 0.02 nats. Arm C ends a few thousandths of a nat below
its peak, but its loss was lowest between steps 45 and 60, at nearly the
full rate, and has crept up since. In none of the three arms without
replay did the web loss fall during the decay. Arm B has no bump by our
definition. Its web loss was still rising at step 30, the last evaluation
inside the window, which the table therefore lists as its peak. But
recall where its curve went afterwards: it turned around after a quarter
of the run, with the rate still at nine tenths of its peak, and came down
until the end. If the decay gave anything back, the forgetting that went
on beside it used it up. What the data took, only data gives back.

#### Replay on the Frontier <a id="replay-on-the-frontier" name="replay-on-the-frontier"></a>

Now for the two coordinates with their intervals. The cell prints the
gain and the forgetting of every arm, the difference between the two
seeds of arm A, and the gain and forgetting of arm B as fractions of arm
A's. The plot places the arms in the plane of the quadratic model.

<a id="continued-pretraining-frontier" name="continued-pretraining-frontier"></a>

```python
%%tab pytorch
fg = d2l.forgetting_gain(runs.base_docs, runs.docs)
ci = lambda r, k: f'{r[k]:.3f} [{r[k + "_lo"]:.3f}, {r[k + "_hi"]:.3f}]'
w = max([3, *map(len, fg['arm'])])  # the T1 stand-in has longer names
print(f'{"arm":<{w}} {"gain [95% CI]":<23} forgetting [95% CI]')
for r in fg.to_dict('records'):
    print(f'{r["arm"]:<{w}} {ci(r, "gain"):<23} {ci(r, "forget")}')
seed = fg.set_index('arm').reindex(['A', 'A′'])
print(f'seed spread (A vs A′): gain {abs(seed.gain.diff().iloc[-1]):.3f}, '
      f'forgetting {abs(seed.forget.diff().iloc[-1]):.3f}')
pct = lambda e: f'{e.value:.0%} [{e.lo:.0%}, {e.hi:.0%}]'
kept, forgot = d2l.replay_fractions(fg, 'B', of='A')
print(kept.note or f"B: {pct(kept)} of A's gain, {pct(forgot)} of A's "
      'forgetting')
d2l.plot_tradeoff(fg, chord=('C', 'A'))
```

Arm A gains 0.31 nats per token on traces and forgets 0.21 on web text. A
quarter of replay keeps 97% of this gain and leaves 19% of the
forgetting. The intervals are narrow, and the two seeds of arm A differ
by 0.002 at most. A tenfold lower rate also cuts the forgetting to about
a quarter, but arm C gives up more of the gain for it: 0.27 against the
0.30 of arm B. In the plot B lies above C and to its left, which is
better on both axes, and the intervals of the two arms do not overlap in
either coordinate.

The quadratic model predicted that a run with replay lies above the curve
which the runs without replay trace out as their rate varies. We do not
know that curve for runs of this length. We know three of its points, the
base at the origin, C and A, which the plot joins by a dashed line. They
suffice to bound the answer from both sides.

The bound from below needs no model. Among the runs without replay a
higher rate gave more gain and more forgetting. If that holds below the
rate of arm C as well, then a run without replay of the same length that
forgets as little as B gains less than C. Arm B gains 0.035 nats more
than C, so it lies at least that far above the curve.

For the bound from above the concavity of the quadratic model is of use.
If the curve is concave, it lies on or above its chords, and the straight
segments between our three points are the least that runs without replay
reach: what one would get by interpolating between the runs we made. B
forgets less than C, so the segment at its forgetting is the one from the
base to C. The curve passes between this segment and B, and the next cell
measures the whole distance.

<a id="continued-pretraining-frontier-chord" name="continued-pretraining-frontier-chord"></a>

```python
%%tab pytorch
ex = d2l.frontier_excess(fg, 'B', chord=('C', 'A'))
print(ex.note or f'B − no-replay reference ({ex.ref}): {ex.value:+.3f} '
      f'[{ex.lo:+.3f}, {ex.hi:+.3f}] nats/token')
alt = d2l.frontier_excess(fg, 'B', chord=('C', 'A′'))
chord = (f'B − {alt.ref}: {alt.value:+.3f}' if 'chord' in alt.ref else
         'C → A′ chord:' if alt.note else
         'C → A′ chord: none, B forgets less than C')
print(f'seed spread (A vs A′): gain {abs(seed.gain.diff().iloc[-1]):.3f}; '
      + chord)
if alt.note:
    print(f'  {alt.note}')
```

Arm B lies 0.08 nats above the segment, with an interval from 0.07 to
0.09 and a seed spread of the gain that rounds to zero. The second line
of the output would repeat the test with A′ in place of A. Since B
forgets less than C, the segment in use ends at C either way. At equal
forgetting, then, a quarter of replay is worth between 0.035 and 0.08
nats of gain over a run without it, where the whole gain is 0.3. The
quadratic model predicted the direction, which is all we asked of it.

#### Equal-Token Accounting <a id="equal-token-accounting" name="equal-token-accounting"></a>

One objection remains. Arm B gained 3% less than arm A, and it also read
25% fewer trace tokens, 60 million instead of 80. Is the small loss in
gain a cost of replay or of fewer tokens? Replay tokens are not domain
tokens, and a comparison at equal total tokens mixes the two questions.
We can separate them because the streams keep their order. At step 229
arm A had read almost exactly the trace windows that arm B read in its
whole run. Arms A and A′ were given a full evaluation at that step, and
the cell compares it with the end of arm B. Its last line gives the
learning rate of each arm at the point of comparison, as a share of the
peak.

<a id="continued-pretraining-equal-tokens" name="continued-pretraining-equal-tokens"></a>

```python
%%tab pytorch
eq = runs.equal.set_index('arm').reindex(['A', 'A′'])
B = runs.table.set_index('arm').reindex(['B']).iloc[0]
m = eq['domain_tokens'].iloc[0] / 1e6
d, g = eq['domain_loss'].to_numpy(), eq['general_loss'].to_numpy()
print(f'domain loss at {m:.3g}M domain tokens: A {d[0]:.3f} '
      f'(A′ {d[1]:.3f}), B {B.domain_loss:.3f}')
print(f'general loss at the same point: A {g[0]:.3f} (A′ {g[1]:.3f}), '
      f'B {B.general_loss:.3f}')
lr = runs.logs.set_index(['arm', 'step'])['lr'] / B.peak_lr
print(f'learning rate there, share of the peak: A '
      f'{lr.get(("A", eq["step"].iloc[0]), math.nan):.0%}, '
      f'B {lr.get(("B", B.steps), math.nan):.0%}')
```

At 60 million trace tokens the three trace losses are 1.36, and they
differ by about as much as the two seeds do. The tokens account for the
3%. On web text arm B is 0.17 nats lower at this point.

The third line is a warning about the first. Arm A is caught three
quarters into its run, at 24% of its peak rate, whereas arm B has
finished its decay, and the last part of a decay still lowers the loss.
The comparison therefore flatters B. We can bound by how much.
Twenty million more tokens and the rest of the decay lowered the trace
loss of arm A by a further 0.01 nats, so a fully decayed arm A at 60
million tokens would lie at most 0.01 nats below the value that we
measured. Whatever replay costs per domain token, it is at most about a
hundredth of a nat, on a gain of 0.3.

#### The Cloze Suite <a id="the-cloze-suite" name="the-cloze-suite"></a>

The six tasks of the opening are multiple-choice tasks scored by
likelihood. The model never writes. Each option is offered in turn as the
continuation of the question, and we take the one to which the model
gives the highest probability. This is the *cloze* format of
[Likelihood Scores](24_chapter_lm-01-pretrained.md#subsec_lm_loglik), and we call the six tasks the cloze suite.
They test general knowledge, none of it about reasoning traces, and are
thus a third instrument for forgetting beside the two losses. The cell
gives each arm's change of the mean accuracy against the base, every task
weighing the same, with an interval from resampling the items in pairs.

<a id="continued-pretraining-suite-deltas" name="continued-pretraining-suite-deltas"></a>

```python
%%tab pytorch
last = runs.items.groupby('arm')['step'].transform('max')
wide = runs.items[runs.items['step'] == last].pivot_table(
    index=['task', 'item_id'], columns='arm', values='score')
tasks = wide.index.get_level_values('task')
w = 1 / tasks.map(tasks.value_counts()).to_numpy()
w = w / w.mean()  # every task weighs the same in the suite mean
print(f'{"arm":<4} {"Δ suite mean (points)":>22}  95% CI')
for arm in [a for a in ('A', 'B', 'C') if a in wide]:
    r = d2l.paired_bootstrap(wide[arm] * w, wide['base'] * w)
    print(f'{arm:<4} {100 * r.mean:>+22.1f}  [{100 * r.ci[0]:+.1f}, '
          f'{100 * r.ci[1]:+.1f}]')
```

By its interval arm A has *gained* 1.3 points, and the interval excludes
zero. Before we look for an explanation, recall the table of arms. Arm
A′, the same run with another order of the data, stands at 61.7% against
the 61.6% of the base. Two seeds of one configuration differ by as much
as the effect. An interval over items says how well we have measured one
checkpoint. It does not say how much that checkpoint owes to its seed,
and for this there is no substitute for a second run. Arm B shows no
change. Arm C shows a gain of 0.9 points, which we cannot check in the
same way, since it has no second seed.

The suite, then, did not move in any direction that we can stand behind,
while the web loss rose by a fifth of a nat. For forgetting of this size
the loss is by far the finer instrument. Later in the section we will
meet forgetting that is large enough for a suite to register.

#### Cold Restarts and the Branch Point <a id="cold-restarts-and-the-branch-point" name="cold-restarts-and-the-branch-point"></a>

Two claims from the beginning of the section are still untested: that a
cold start harms a trained model, and that a saved state with its moments
avoids the harm. A released model can test neither, because it comes
without moments and without a state from its constant phase. Our
reference model has both. We therefore repeat the experiment on a small
scale, with the reference model of 138 million parameters as the base
(`r2` in the code). Its traces are of the same kind, long ones from
OpenThoughts3 without the short solutions, written as plain text for its
tokenizer. A window has 1,024 tokens, and an arm reads 12 million. The
dictionary `ARMS_T1` holds seven arms.

- A, A′ and A″ start from the final checkpoint with fresh moments, 10
  steps of warmup to a peak of $3 \times 10^{-4}$ and a cosine decay, as
  a continued run of a released model must. Their three orders of the
  data give the yardstick.
- B is A with a quarter of replay.
- `cold` starts from the final checkpoint at $6 \times 10^{-4}$, the peak
  rate of the reference run, from the first step, without warmup and with
  fresh moments. This is what one gets by loading a checkpoint into the
  training script and pressing start.
- `branch` starts from the state saved at step 5,100, moments included,
  and continues at $6 \times 10^{-4}$ with a linear decay to zero.
- `cold-plateau` takes the weights of that state with fresh moments, at
  the same rate and with the same schedule. It differs from `branch` in
  the moments and in nothing else.

The first table gives the bump of each arm and its final losses. The
second gives, for two pairs of arms, the largest gap between their
general losses during the first 40 steps, and for comparison the largest
gap between any two seeds of arm A.

<a id="continued-pretraining-t1-arms" name="continued-pretraining-t1-arms"></a>

```python
%%tab pytorch
ARMS_T1 = {'A': dict(peak_lr=3e-4, replay=0.0, data_seed=0),
           'A′': dict(peak_lr=3e-4, replay=0.0, data_seed=1),
           'A″': dict(peak_lr=3e-4, replay=0.0, data_seed=2),
           'B': dict(peak_lr=3e-4, replay=0.25, data_seed=0),
           # peak_lr None: the base run's own peak (6e-4)
           'cold': dict(peak_lr=None, replay=0.0, data_seed=0, warmup=0),
           'cold-plateau': dict(peak_lr=None, replay=0.0, data_seed=0,
                                warmup=0, start='plateau',
                                schedule='linear', moments='fresh'),
           'branch': dict(peak_lr=None, replay=0.0, data_seed=0, warmup=0,
                          start='plateau', schedule='linear')}
t1 = d2l.cpt_arms(ARMS_T1, base='r2', tokens=12_000_000, seq_len=1024,
                  batch_tokens=65_536)
table = t1.table.merge(d2l.rewarm_bump(t1)[['arm', 'bump']], on='arm',
                       how='left')
cols = dict(arm='arm', bump='bump', domain_loss='trace',
            general_loss='general', book_loss='book')
print(table[list(cols)].rename(columns=cols).to_string(
    index=False, na_rep='–', float_format='{:.3f}'.format))
gaps = d2l.early_gaps(t1, [('cold-plateau', 'branch'), ('cold', 'A')],
                      seeds=['A', 'A′', 'A″'])
print('largest general-loss gap over steps 1-40 (nats/token)')
print(gaps.to_string(index=False, float_format='{:.3f}'.format))
```

The pair that differs only in its moments tests the second claim. With
fresh moments the general loss jumps by 0.6 nats at the very first step,
and with the stored moments there is no bump at all. The largest gap
between the two is seventeen times the largest gap between seeds. It is
the moments in the file that make a branch cheap. The weights alone do
not. The damage also lasts: at the end of the run the arm with fresh
moments is still 0.2 nats worse on web text than its partner, 3.88
against 3.68, and has learned the traces no better.

The cold restart from the final checkpoint, which is the first claim, is
worse still: 0.94 nats in one step, where arm A with its ten steps of
warmup shows no bump. This comparison is less clean, since `cold` also
runs at twice the peak rate of A, but the size of the gap leaves little
doubt about the advice. Never restart a decayed checkpoint at its old
peak rate. Warm up, or branch from a saved state with its moments if
there is one.

A branch avoids the shock, and the table also shows what it does not do.
The state of step 5,100 was saved before the decay of the reference run,
so `branch` started from a worse model than arm A, and it then ran at
twice A's rate. It ended 0.11 nats above arm A on web text, 3.68 against
3.57, and 0.01 nats below it on the traces. A saved state spares a run
the cold start. It does not make the run forget less.

The rest of the table repeats the findings for Qwen3 on a model a quarter
of its size, with another tokenizer and with long traces only. A quarter
of replay leaves about a fifth of the forgetting, 0.1 nats instead of
0.5, at 0.03 nats of trace loss. One column behaves differently. The loss
on the book *falls* in every arm, by 0.3 to 0.5 nats. A likely reason is
that traces full of mathematics and code resemble a textbook on deep
learning more than the pages of this model's corpus did. Whether a text
counts as old or as new domain depends on the model.

### Mid-Training Stages <a id="mid-training-stages" name="mid-training-stages"></a>

What we did to Qwen3-0.6B-Base for two hours, the laboratories that train
base models do for weeks, and several times in a row. Their recipes
divide pretraining into stages that differ in mixture and schedule, and
the later stages have come to be called *mid-training*: after the bulk of
pretraining, and before the supervised stages that turn a base model into
an assistant. The word covers two operations, which are worth keeping
apart.

The first is a late stage on a richer mixture that still contains general
text, with the learning rate decaying. Llama 3 used such a stage as an
instrument. To judge a candidate dataset, its authors *annealed* a
half-trained model: they decayed its learning rate to zero over 40
billion tokens, 30% of them from the candidate and 70% from the default
mixture, and evaluated what came out
(Grattafiori et al., 2024). OLMo 2 calls its second stage
mid-training. The stage takes 5 to 10% of the compute of the whole run.
It trains on 50 to 300 billion tokens, about half of them filtered web
text and the rest papers, encyclopedia articles, instruction data and
mathematics, while the rate decays linearly to zero (OLMo, 2025).
The late stages of Olmo 3, Qwen3 and SmolLM3 are of the same kind
(OLMo3, 2025; Yang et al., 2025; Bakouch et al., 2025),
and [Table: Late pretraining stages of released models and the two arms of this…](#tab_lm_cpt_stages) lists them.

The second operation changes the format and the task. The *reasoning
stage* of SmolLM3 takes the base model after all of the above and trains
it on 35 billion tokens of reasoning traces, among them the collection
from which our arms drew. It reads them four times over, in the chat
format and with no general text at all. In the two properties that
[Table: Late pretraining stages of released models and the two arms of this…](#tab_lm_cpt_stages) lists, it is our arm A with nearly two
thousand times the tokens.

Late pretraining stages of released models and the two arms of this section, by the two properties that decide what a stage costs on general text.

<a id="tab_lm_cpt_stages" name="tab_lm_cpt_stages"></a>

| Stage | Tokens | General text in the mixture | Chat markers in the data |
|---|---|---|---|
| Llama 3, annealing experiments | 40B | 70% default mixture | not stated |
| OLMo 2, stage 2 | 50B to 300B per run | about half web, plus papers and encyclopedia | not stated |
| Qwen3, stage 2 | about 5T | not published | not published |
| Olmo 3, stage 2 | 100B | a third web pages and papers | no: tested and removed |
| SmolLM3, stage 3 | 1.1T | 63% web | not stated |
| SmolLM3, reasoning stage | 140B (4 × 35B) | none | yes |
| This section, arm A | 80M | none | yes |
| This section, arm B | 80M | 25% web | yes |

#### The SmolLM3 Trajectory <a id="the-smollm3-trajectory" name="the-smollm3-trajectory"></a>

A table of recipes says what was done. What each stage did to the model
could long be judged only from the final model. SmolLM3, a model of 3
billion parameters, is among the few releases that let us look. Its
authors published a checkpoint at the end of every stage, with the
configuration and the training logs of each. We read six of them. Three
are the ends of the pretraining stages. Two are the stages that extend
the window from 4K to 32K and then to 64K tokens, LC 32K and LC 64K in
the output. The last is the end of the reasoning stage, which the
repository calls mid-training. The checkpoints of the supervised stages
that follow are no longer base models, and we leave them aside.

Each checkpoint is read with the instruments of the arms.

- `cloze` is the mean accuracy on a cloze suite of six tasks. Five are
  those of the arms, and MMLU takes the place of SciQ.
- GSM8K is asked in the two formats, with the columns of the arms. The
  chat budget is 4,096 new tokens here, a quarter of the arms'.
- Bits per byte ([Likelihood of Running Text](24_chapter_lm-01-pretrained.md#subsec_lm_bpb)) are the loss in bits divided by
  the bytes of the text, a unit that does not depend on the tokenizer.
  They are measured on web text, on scientific papers, on the held-out
  sections of the book, and on the first 2,048 tokens of each of our 500
  held-out traces.
- Three checkpoints also get a harder test: the 376 problems of MATH-500
  (Lightman et al., 2024) whose answer is a number, with
  four worked examples in the completion format
  (Lewkowycz, 2022) and a chat budget of 8,192 tokens.

One caveat belongs to the last column of the output. The reasoning stage
trained on OpenThoughts3, so the held-out traces, which our arms never
saw, are training documents of the last checkpoint. The plot therefore
labels them "traces (seen)". For that checkpoint the column measures the
fit to its own training data. What it has learned must be judged on
GSM8K and MATH-500, which are test sets, with the reservation that both
have been public for years ([Contamination and Perturbed Variants](24_chapter_lm-01-pretrained.md#subsec_lm_eval_contamination)).

The column `tokens` is reconstructed from the published configurations,
as steps times the 2.36 million tokens of a step, plus the 140 billion of
the reasoning stage, and `ctx` is the training window. The second block
of the output is MATH-500.

<a id="continued-pretraining-smollm3" name="continued-pretraining-smollm3"></a>

```python
%%tab pytorch
SMOLLM3_STAGES = ('stage1', 'stage2', 'stage3', 'lc32k', 'lc64k', 'mid')
traj = d2l.smollm3_trajectory(SMOLLM3_STAGES)
pct = lambda v: f'{100 * v:.0f}'
cols = {'cloze': lambda v: f'{100 * v:.1f}',
        **dict.fromkeys(['8-shot', '4-shot', 'chat', 'forced', 'cut'], pct),
        **dict.fromkeys(['web', 'science', 'book', 'traces'], '{:.3f}'.format)}
if len(traj.table):  # nothing but the label while the result is pending
    print(traj.table.to_string(index=False, formatters=cols))
    math500 = d2l.answer_table(traj, 'math500')  # the gate's harder rung
    if len(math500):
        head = f'MATH-500 (n = {math500["n"].max()})'
        print(math500.drop(columns='n').rename(  # Minerva prompt: 4 shots
            columns={'checkpoint': head, '8-shot': '4-shot'})
              .to_string(index=False, formatters=cols))
    d2l.plot_smollm3(traj)
```

Reading down the columns, three things catch the eye. The 8-shot score
climbs through the pretraining stages, the chat score appears from
nothing in the first long-context stage, and at the last checkpoint
almost everything moves at once. Before we interpret differences between
rows we want their intervals. The next cell gives the change between
adjacent checkpoints: in points for the accuracies, with the items
paired, and in percent for the bits per byte, with the documents paired
and a star where the 95% interval excludes zero.

<a id="continued-pretraining-stage-deltas" name="continued-pretraining-stage-deltas"></a>

```python
%%tab pytorch
deltas = d2l.stage_deltas(traj)
ci = lambda r, k, d: (f'{r[k]:+.{d}f} [{r[k + "_lo"]:+.{d}f}, '
                     f'{r[k + "_hi"]:+.{d}f}]')
star = lambda r, k: f'{r[k]:+.1f}' + ('*' if r[k + '_lo'] > 0
                                      or r[k + '_hi'] < 0 else '')
row = lambda name, cells, ws: f'{name:<14}' + ''.join(
    f'{c:<{w}}' for c, w in zip(cells, ws)).rstrip()
gsm = ('gsm8k_completion', 'gsm8k_chat', 'gsm8k_forced')
ws = (21, 15, 15, 15)  # cloze to 0.1 points, GSM8K whole points
print(row('Δ points', ['cloze [95% CI]', 'GSM8K 8-shot', 'GSM8K chat',
                       'chat, forced'], ws))
for r in deltas.to_dict('records'):
    print(row(r['transition'], [ci(r, 'cloze', 1)]
              + [ci(r, k, 0) for k in gsm], ws))
math_deltas = d2l.answer_deltas(traj, 'math500')  # S3 → LC64K, LC64K → mid
if len(math_deltas):
    print(row('Δ points', ['', 'MATH 4-shot', 'MATH chat', 'chat, forced'],
              ws))
    for r in math_deltas.to_dict('records'):
        print(row(r['transition'], [''] + [ci(r, k, 0) for k in (
            'completion', 'chat', 'forced')], ws))
domains = ('web', 'science', 'book', 'traces')
print(row('Δ BPB, %', domains, (10,) * 4) + '  * 95% CI excludes 0')
for r in deltas.to_dict('records'):
    print(row(r['transition'], [star(r, d) for d in domains], (10,) * 4))
```

We go through the stages in order.

*The pretraining stages.* From the first stage to the second the share of
mathematics in the mixture rises from 3% to 10%, and in the third to 13%,
now with instruction and reasoning data
(Bakouch et al., 2025). GSM8K with eight examples
follows: 19%, 41%, 70%. The third stage, the decay, is the only stage
that improves everything. The cloze mean rises by 2.5 points, and the
bits per byte fall on web text, on papers and on the book, by 2 to 7%.

*The long-context stages.* These 100 billion tokens leave the cloze mean
and the 8-shot score of GSM8K where they were: both change by less than
their intervals. The bits per byte on general text rise by tenths of a
percent. On MATH-500 the completion score rises by 5 points, with an
interval that reaches down to 1. The chat column jumps from 0 to 65%, and
this is not a jump in ability. At the end of stage 3 the model answers a
chat question by thinking without end, and 99% of its replies are cut.
One stage later it closes the block and answers. Why should a longer
window teach a model to stop thinking? We cannot tell from outside, but
the window is an unlikely teacher. Both long-context stages also raised
the share of mathematics, code and reasoning data in their mixture
(Bakouch et al., 2025), and reasoning data had entered
the recipe only one stage earlier. In which format it came, the published
description does not say. What we can say is that the format was learned
here, and the 8-shot column shows that the arithmetic was there before.

*The reasoning stage.* On general text the last stage is expensive. The
cloze mean falls by 7 points, and each of the six tasks falls, by about 5
to 10 points (the thin lines of the plot). Bits per byte rise by about
30% on web text and on papers and by about 70% on the book, the same
sections whose loss our arm A raised by 7%. On the traces, which the
stage has shown the model four times, they fall by 30%.

What did the stage give in return? In the completion format GSM8K rises
by 7 points. In the chat format it does not rise: 72% before and 68%
after, a difference whose interval contains zero. The other columns say
why. The median reply has grown from about 800 tokens to about 2,500, and
the share of cut replies from 7% to 30%. Of the replies that do finish,
about 96% are right, against 77% before. With forced answers the accuracy
rises from 83% to 92%, and this change of 9 points is resolved: its
interval excludes zero.

The model has learned to think three times as long. On grade-school
problems and within 4,096 tokens that is of no use, and the model needs
to be told to stop. On the harder problems of MATH-500, with twice the
budget, the longer thinking counts: the chat score rises by 12 points and
the forced score by 14, while the completion score stays where it was.

A budget is therefore part of a score. The same two checkpoints are tied,
or 9 points apart, or 12, depending on the task and on what is done with
a reply that is still thinking when its tokens run out. The decoding
belongs to the score as well. With greedy decoding in place of sampling,
in a run that we do not show, the same comparison on GSM8K came out as a
loss of 15 points with an interval that excluded zero. A comparison of
reasoning models that does not state budget, decoding and the treatment
of cut replies has not said what it measured.

Set beside our four arms, the reasoning stage looks familiar. It is the
one stage of SmolLM3 without general text, and the one whose loss on
general text is more than a fraction of a percent. The third stage, with
63% web text, lost nothing while it added mathematics. Arms A and B
showed the same contrast on a small scale, and they are the evidence for
what replay does, because they differ in nothing else. The trajectory
cannot tell us that replay would have spared SmolLM3 this loss, since
nobody ran the stage twice. Nor is the loss a price of reasoning data as
such. Olmo 3 put thinking traces and instruction data, 8% and 6% of the
tokens, into a stage with a third of general text. Its authors report
that the base model then scored better on every one of their measures
than without them (OLMo3, 2025).

#### Calibration <a id="calibration" name="calibration"></a>

A loss on web text that rises by a third can mean two things. The model
may have lost knowledge, so that the right token no longer ranks high. Or
it may know as much as before and have become too sure of itself, placing
so much probability on its first choice that every miss is costly. The
two call for different repairs, and they can be told apart without any
training.

The tool is the temperature of [Tokenizers and Generation](24_chapter_lm-01-pretrained.md#subsec_lm_hf_generate), a
constant by which the logits are divided before the softmax. A
temperature above one flattens every prediction, and a temperature below
one sharpens it. No temperature changes the order of the tokens, so it can
repair confidence and nothing else. Whether there is confidence to repair
shows in two averages over a text: the loss, which is the surprise that
the model meets, and the entropy of its predictions, which is the
surprise that it expects. With $\lambda$ for one over the temperature,
the two are tied by an identity,

$$\textrm{mean loss} - \textrm{mean entropy} = \lambda\\,\frac{\textrm{d}}{\textrm{d}\lambda}\\,\textrm{mean loss},$$

which Exercise [Entropy, loss and temperature](#ex_lm_continued_pretraining-calibration) derives
in two lines. Read it at temperature one. A model whose entropy equals
its loss sits at a stationary point of the loss, which is its minimum,
since the loss is convex in $\lambda$: no temperature improves it, and we
call the model *calibrated* on that text. A model whose entropy is below
its loss expects less surprise than it meets. The right-hand side is
positive, so a smaller $\lambda$, that is a higher temperature, lowers
its loss.

The cell takes the checkpoints before and after the reasoning stage and
three kinds of text: web pages, the book and the traces. For each it
prints the loss and the mean entropy in nats per token and the share of
tokens on which the most probable prediction was right (`top-1`). Then
come the temperature with the lowest loss on the grid 0.8, 1, 1.25, 1.5
and 2 (`best T`), the loss at that temperature, and under `recovered` the
share of the rise in loss over the stage that this temperature takes
back. The plot shows entropy against loss for all six checkpoints and all
four kinds of text.

<a id="continued-pretraining-smollm3-calibration" name="continued-pretraining-smollm3-calibration"></a>

```python
%%tab pytorch
calib = d2l.smollm3_calibration(traj)
show = calib[calib['checkpoint'].isin(['LC 64K', 'mid-training'])
             & calib['domain'].isin(['web', 'book', 'traces'])]
three = '{:.3f}'.format
if len(show):  # empty while the trajectory is pending
    print(show.to_string(index=False, na_rep='–', formatters={
        'loss': three, 'entropy': three, 'top-1': three,
        'best T': '{:g}'.format, 'loss at best T': three,
        'recovered': lambda v: f'{100 * v:.0f}%'}))
    d2l.plot_smollm3_calibration(calib)
```

Before the reasoning stage the model is calibrated on general text. Its
entropy and its loss agree to within 0.01 nats, at 2.17 on web text and
at 1.71 on the book, and the best temperature is 1. In the plot the five
earlier checkpoints lie on the diagonal for web text, papers and the
book.

After the stage the model expects 1.66 nats of surprise per token of web
text and meets 2.88. On the book it expects 0.98 and meets 2.94. This is
overconfidence on a large scale, and a higher temperature does help: 1.25
on web text and 1.5 on the book. But it takes back only a quarter to a
third of the rise. The rest is beyond the reach of one temperature, and
much of it is ranking. The most probable token is right 46% of the time
on web text, where it was right 52% of the time before, and no
temperature changes which token comes first. Both readings were true,
then, and we can give their sizes. Of the loss that the reasoning stage
cost on general text, a quarter to a third is confidence that a single
number repairs. The larger part is not.

Where does the confidence come from? The last row answers. On the traces
the model has a loss of 0.71 and an entropy of 0.70 after the stage: on
its training text it is calibrated. Traces are far more predictable than
web pages. The stage showed the model nothing else for 140 billion
tokens, and the model learned the confidence that is right for them and
carried it to text where it is wrong.

The diagnostic needs nothing but forward passes, and it applies to any
model that was continued or fine-tuned. Compare entropy with loss on the
old text and find the best temperature before concluding from a higher
loss that something was forgotten.

#### Stored Results and a Live Check <a id="stored-results-and-a-live-check" name="stored-results-and-a-live-check"></a>

Every number of this part came from stored results, since six checkpoints
with thousands of sampled replies each take many hours. Stored results
should be open to checking, so the last cell generates a few of them
again. It loads the two checkpoints around the reasoning stage and
answers the first 32 of the 500 GSM8K problems in both formats under the
stored settings. The 32 are answered in one batch, as they were in the
stored run, and this matters. In bf16 the logits of a reply depend
slightly on the replies that share its batch
([Batch Size as Part of the Convention](24_chapter_lm-01-pretrained.md#subsec_lm_nondeterminism)), and although every problem has its
own sampling seed, a seed fixes the random numbers and not the logits.
One near-tie that falls the other way changes the rest of a reply. The
cell prints the live accuracy with a 95% interval, the stored accuracy on
the same 32 problems, and the stored accuracy on all 500.

<a id="continued-pretraining-smollm3-live" name="continued-pretraining-smollm3-live"></a>

```python
%%tab pytorch
# 32 items in one batch, as the committed run batched them (bf16 decoding
# depends on the batch); two batches would take over 15 minutes
live = d2l.smollm3_gsm8k(['lc64k', 'mid'], n=32)
gsm = traj.answers[traj.answers['task'] == 'gsm8k']
mean = lambda d: d.groupby(['checkpoint', 'format'])['score'].mean()
same = mean(gsm[gsm['item_id'].isin(set(live['item_id']))])
committed, n = mean(gsm), live['item_id'].nunique()
pc = lambda v: '–' if math.isnan(v) else f'{100 * v:.0f}%'  # – : pending
print(f'{"checkpoint":<14}{"format":<8}{f"live (n = {n}) [95% CI]":<24}'
      f'{"committed: same items":<23}all items')
for (name, fmt), g in live.groupby(['checkpoint', 'format'], sort=False):
    lo, hi = d2l.wilson_ci(g['score'].sum(), len(g))
    now = f'{100 * g["score"].mean():.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]'
    then = [pc(c.get((name, fmt), math.nan)) for c in (same, committed)]
    label = {'completion': '8-shot'}.get(fmt, fmt)
    print(f'{name:<14}{label:<8}{now:<24}{then[0]:<23}{then[1]}')
```

On the same problems the live and the stored accuracies agree in all four
rows. This holds on the type of GPU that produced the stored run; on
another type near-ties may fall differently. Three of the four accuracies
on all 500 problems lie inside the interval of the 32, and the chat score
of the last checkpoint lies two points above its interval. Thirty-two
problems give an interval of about 16 points to either side, these 32
happen to be hard ones for that checkpoint, and one near miss among four
intervals of 95% is no cause for alarm. What the cell establishes is
narrower and firmer: the stored replies can be generated again.

One cost of the reasoning stage escaped every instrument of this section.
The authors of SmolLM3 found that the model had become worse at using
long inputs. They traced the loss to the reasoning stage and released a
weighted average of two checkpoints to undo it
(Bakouch et al., 2025). The ability in question was only
one stage old. It came from the 100 billion tokens of the long-context
stages, and [Section 21.5](#sec_lm_long_context) runs such a stage on the
reference model. Of those stages we have measured what they left alone
and the chat format that appeared in them. What they were for, the use of
a window sixteen times as long, we have not tested at all.

### Summary <a id="summary-4" name="summary-4"></a>

A finished model that is continued on new text learns the new domain
quickly and starts to forget general text within its first steps. We
measured the two as gain and forgetting, differences of held-out losses
against the base model with intervals over documents. How much is
forgotten depends on the directions in which the model moves, and replay
tells the optimizer which directions are costly: on Qwen3-0.6B-Base a
quarter of replay kept 97% of the gain on reasoning traces with a fifth
of the forgetting, and did better on both counts than a tenfold lower
learning rate. The schedule matters at the start, where a cold optimizer
needs warmup or its stored moments, but no schedule took back what the
data had caused. What the arms learned was a format in which to use what
the model knew, and it took the right instruments to see that: losses
where a cloze suite moved by no more than two seeds differ, and for
generated answers a stated budget, decoding and list of stops. The public
stages of SmolLM3 show the same trade-off at full size, where the one
stage without general text raised the bits per byte of general text by 30
to 70%, a quarter to a third of it through overconfidence that one
temperature repairs.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **The frontier with one weight.** In the model with one weight the
   normalized gain and forgetting satisfy $\gamma = 2\sqrt{\phi} - \phi$.
    1. Show that the curve is concave. From which $\phi$ on does a further
       unit of forgetting return less than a unit of gain, and how far has
       the model moved at that point?
    1. Gradient flow on $\ell\_{\textrm{d}}$ starts at the base model and is
       stopped at time $u$. Show that it ends on the same curve, and
       express $s$ by $u$. For $h\_{\textrm{g}} = 10\\,h\_{\textrm{d}}$,
       which replay share ends at the same point as a flow stopped at
       $s = 1/2$?
    1. Two runs without replay give the points C and A of a concave curve
       through the origin, C with less forgetting. Show that the chord
       from C to A lies on or below the curve between them, and that the
       line from the origin through C lies on or above the curve beyond
       C. Why is the second line useless as a test for a run with replay?

1. **Curvatures of the same shape.** Consider the quadratic model with
   several weights.
    1. Derive $\boldsymbol{\theta}\_r$ by setting the gradient of the
       mixture to zero.
    1. Show that for $\mathbf{H}\_{\textrm{g}} = c\\,\mathbf{H}\_{\textrm{d}}$
       the replay solutions lie on the straight line from the base to
       $\boldsymbol{\theta}\_{\textrm{d}}$. Conclude that for
       $\mathbf{H}\_{\textrm{d}} = \mathbf{I}$ replay then offers nothing
       over stopping early.
    1. In the example of the text, replace the optimum of the domain by
       $(1, 0)$ and then by $(0, 1)$. What can replay do in each case?
       State in one sentence which property of a domain decides how much
       replay helps.

1. <a id="ex_lm_continued_pretraining-warmup" name="ex_lm_continued_pretraining-warmup"></a>**Warmup and the noise excess.** SGD runs on
   $\tfrac12 h\theta^2$ with gradient noise of variance $\sigma^2/b$. It
   starts at the minimum, and its learning rate rises linearly from zero
   to $\eta$ over $w$ steps.
    1. Derive the recursion
       $v\_{t+1} = (1 - \eta\_t h)^2 v\_t + \eta\_t^2\sigma^2/b$ for the
       variance $v\_t$ of $\theta$.
    1. Show that the excess loss at the end of the warmup is of order
       $\eta^2 w$ when $\eta h w \ll 1$, and approaches the stationary
       value $\eta\sigma^2/4b$, of order $\eta$, when $\eta h w \gg 1$.
    1. Two runs differ tenfold in their peak rate. Which ratio of their
       bumps does each regime predict? We measured between 3 and 4. What
       does this say about the bump of our arms?

1. <a id="ex_lm_continued_pretraining-cold" name="ex_lm_continued_pretraining-cold"></a>**The first step of a cold restart.** AdamW starts with both moments at
   zero and with bias correction.
    1. Show that the first update moves every weight by $\eta$ in the
       direction opposite to the sign of its gradient, as long as the
       gradient is large against $\epsilon$.
    1. In the stable phase of the reference run the RMS of an update was a
       little less than a quarter of the learning rate
       ([Section 21.2](#sec_lm_reference_model)). By which factor is the first
       step of the arm `cold` larger than a step of that phase? Name a
       second property, apart from its size, in which this step differs
       from a step with warm moments.
    1. With $\beta\_2 = 0.95$, after how many steps has the second moment
       reduced the weight of its first gradient to $1/e$? A linear warmup
       of 10 steps multiplies the first step by 0.1. Use both numbers to
       explain why the arms with warmup show no bump in the small-scale
       table while `cold` and `cold-plateau` do.

1. <a id="ex_lm_continued_pretraining-calibration" name="ex_lm_continued_pretraining-calibration"></a>**Entropy, loss and temperature.** A model predicts
   $p\_\lambda(v) \propto \exp(\lambda z\_v)$ from logits $z\_v$, where
   $\lambda$ is one over the temperature.
    1. For one token with target $y$, write the loss and the entropy of
       $p\_\lambda$ in terms of $z$ and $\log\sum\_v \exp(\lambda z\_v)$, and
       show that their difference is $\lambda$ times the derivative of
       the loss with respect to $\lambda$. Averaging over a text gives
       the identity of the text.
    1. Show that the mean loss is convex in $\lambda$. Conclude that at
       the best temperature the mean entropy equals the mean loss.
    1. Before the reasoning stage SmolLM3 has a loss of 1.02 nats and an
       entropy of 0.88 on the traces, yet the best temperature on our
       grid is 1. Is this a contradiction? Estimate from the identity in
       which direction the best temperature lies, and say why the grid
       cannot show it.
    1. Temperature scaling is the standard repair for a miscalibrated
       classifier (Guo et al., 2017). It took back a
       quarter to a third of the loss that the reasoning stage cost on
       general text. Describe a model for which it would take back all of
       it, and one for which it would take back nothing.

1. **Stops and scorers.** A model answers the last question of an 8-shot
   prompt with the text `She has 18 dollars. The answer is 18`, followed
   by a line break, `</think>`, a boxed 18, `<|im_end|>`, and then a new
   line `Q:` with a question that contains the numbers 12 and 5.
    1. What does a scorer extract that takes the last number of the
       reply, if generation stops only at the token budget? What if it
       stops at `Q:`?
    1. A harness applies the pattern `The answer is (\-?[0-9\.\,]+).` and
       takes the first group. What does it extract from the reply above?
       What would it extract if the model had written a full stop after
       the 18? Explain the difference, and repair the pattern.
    1. Write the list of stop strings for a base model that was continued
       on documents in the chat format of this section. Which of them
       would be wrong for the chat format itself?
    1. The share of leaked replies of an arm is 20%, and its accuracy is
       5 points below the base. Describe the table that decides whether
       the leak is the cause, and the two outcomes that it can show.

1. [code] **The replay share.** The quadratic model predicts how gain and
   forgetting move with the replay share $r$.
    1. Before running anything, sketch forgetting and gain against $r$
       for the example with two weights. Where does the first tenth of
       replay take most of its effect?
    1. Run the small-scale experiment at $r \in \\{0, 0.1, 0.25, 0.5\\}$.
       The cell with `ARMS_T1` trains instead of loading stored
       results when the environment variable `D2L_RERUN` is set to
       `cpt-t1`, and it then trains every arm of `ARMS_T1`, so reduce the
       dictionary to arm A and three copies of arm B with their shares.
       Each arm keeps a folder `../data/lm/rerun/ch21/cpt/t1-<arm>` that
       records its configuration, and the library refuses to train
       another configuration into it, so give the new arms names of their
       own, such as `B10` and `B50`.
    1. Compute gain and forgetting with `d2l.forgetting_gain` and plot
       them against $r$ with their intervals. Does the forgetting fall
       fastest at small shares, as the model says? Is the arm at
       $r = 0.5$ still above the chord of the others at equal total
       tokens, and at equal domain tokens? For the second comparison read
       the losses of arm A from `t1.logs` at the step where its
       `domain_tokens` match those of the replay arm at its end. The logs
       hold the three losses of every arm at every fifth step.

1. **A stage for long inputs.** The long-context stages of SmolLM3 left
   its cloze scores unchanged, and its reasoning stage lowered them.
   Design a stage that teaches the reference model windows of 16K tokens
   with the choices of this section.
    1. Which share of the stream should be long documents, and which
       short replay? What would each extreme cost?
    1. From which state would you start, and with which schedule?
    1. Name two measurements that would show within the first tenth of
       the run that the stage damages what the model could do before, and
       one that would show that it uses the longer window.
       [Section 21.5](#sec_lm_long_context) carries out such a stage.

## Long-Context Training <a id="sec_lm_long_context" name="sec_lm_long_context"></a>

The reference model of [Section 21.2](#sec_lm_reference_model) has read three
billion tokens and never more than 4,096 of them at a time, a window that
we abbreviate as 4K. Most of what the model read was shorter still: the
median document of its corpus is a web page of some six hundred tokens. A
novel has eighty thousand or more. Suppose that we want the model to read
a few chapters of a novel at once, say 16K tokens, four times its window.
What has to change?

In the code, almost nothing. The model encodes positions by rotations, and
[Extending a Trained Model's Context](16_chapter_attention-02-positional-information.md#subsec_pos-context-extension) showed that rescaling the rotation
angles lets a trained model accept inputs longer than any it was trained
on. That takes one line, and the model then *accepts* 16K tokens. Whether
it *uses* them is another question, and this section is about telling the
two apart.

Three numbers are easily confused here: the window that a model accepts,
the window on which it was trained, and the distance across which it can
find something that it has read. Model cards state the first. A reader who
hands the model a long document cares about the third. The usual evidence
for a successful extension is a loss that stays low at the new positions,
and the idea of this section is that such a loss speaks only to the first
number. It shows that the model tolerates the positions. Whether the model
draws on distant tokens has to be asked directly, with a task that cannot
be solved without them.

[Section 21.4](#sec_lm_continued_pretraining) continued a finished model on new
data, and it read the long-context stages of a released model for
everything except the use of their length. Here we continue a model at a
new length ourselves, and we go from the cheapest experiment to the most
expensive. First we rescale the positions and train
nothing. Then we ask what training at 16K costs and what data it needs,
and we build three measurements of context, each with a test of the
measurement itself. Finally we train the reference model at 16K in three
ways and read the outcome with all three.

<a id="long-context-imports" name="long-context-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="long-context-imports-extra" name="long-context-imports-extra"></a>

```python
%%tab pytorch
import pandas as pd
```

Let us look at the model before we explain anything. The probe in the next
cell is built later in the section, and for now it is enough to know what
it asks. We hide eight lines of the form `key value` in a stretch of a
book, and after the stretch we name one of the keys. The model is right if,
among the eight values, it gives the highest score to the one that stood
next to this key. A guess is right one time in eight.

The cell asks twice. First it takes the model as it was trained and looks
for values that lie 128 to 256 tokens back and for values 2K to 4K back,
both inside the trained window. Then it applies the simplest rescaling,
position interpolation (PI), which divides every rotation angle by four,
so that the positions of a 16K window produce the angles of a 4K window.
For this model the cell prints the loss in each quarter of a 16K window
and the share of values found 128 to 256 tokens back and 8K to 16K back.

<a id="long-context-opening" name="long-context-opening"></a>

```python
%%tab pytorch
model = d2l.load_reference_model(device=d2l.try_gpu())  # trained at 4K
tok, L, s = d2l.lc_tokenizer(), model.max_len, 4
pct = lambda b: f'{b.rate:.0%} [{b.lo:.0%}, {b.hi:.0%}]'  # Wilson 95%
bins = d2l.recall_by_gap(d2l.needle_recall(
    model, d2l.needle_windows(tok, L, 100)), L).set_index('gap_lo')
print(f'trained window ({L // 1024}K): recall {pct(bins.loc[128])} '
      f'128-256 back, {pct(bins.loc[L // 2])} 2-4K back (chance 12.5%)')
d_head = model.blks[0].attention.head_dim
model.set_rope(d2l.rope_inv_freq(d_head, scheme='pi', s=s, L=L),
               scheme='pi', scale=s)  # model.max_len is now s * L
books = d2l.test_books(32, s * L)
pos = d2l.nll_by_position(model, books, range(0, s * L + 1, L))
print('PI at 16K, no training: loss by position ' + ', '.join(
    f'{b} {v:.2f}' for b, v in zip(pos['bucket'], pos['nll'])))
bins = d2l.recall_by_gap(d2l.needle_recall(
    model, d2l.needle_windows(tok, s * L, 100)), s * L).set_index('gap_lo')
near, far = bins.loc[128], bins.loc[s * L // 2]
print(f'recall at 128-256 back, query at 16K: {pct(near)}')
print(f'recall at 8K-16K back: {pct(far)}')
rising = (pos['lo'].iloc[1:] > pos['hi'].iloc[0]).any()
side = lambda b: 'above' if b.lo > 1 / 8 else 'at'
print(f'reading: loss {"rising" if rising else "flat"} beyond 4K; recall '
      f'{side(near)} chance 128-256 back, {side(far)} chance 8-16K back')
```

The first line is about the model as it was trained. Its brackets are 95%
Wilson intervals, the confidence intervals for a proportion that we used
in [Chapter 20](24_chapter_lm-03-data.md#chap_lm_data). A value a few hundred tokens back is found
about four times in five. A value in the far half of the window is found
less than once in five, not far above the one in eight of a guess. The
model does not retrieve across the window on which it was trained, so the
second of our three numbers already exceeds the third.

The other lines are about the rescaled model. Its loss is the same in all
four quarters of the window, about 4.9 nats, and by the usual reading the
extension has worked, since nothing gets worse beyond 4K. But two things
are wrong. Inside its own window the unchanged model predicts these books
at about 3.5 nats per token, a number that the table of all schemes prints
further down, so the curve is flat at a level 1.4 nats worse than before.
And where the unchanged model found four values in five at the short gap,
the rescaled one finds about one in five. The failure 8K to 16K back
therefore says nothing about distance. Interpolation without training has
broken copying at every distance, and a loss curve can be flat at whatever
level the model has been reduced to.

### Extension without Training <a id="extension-without-training" name="extension-without-training"></a>

Rotary position embeddings (RoPE, [Rotary Position Embeddings](16_chapter_attention-02-positional-information.md#subsec_pos-rope)) split the
queries and keys of a head of width $d\_h$ into $d\_h/2$ pairs of
coordinates and rotate pair $m$ at position $i$ by the angle $i\omega\_m$.
The frequencies $\omega\_m = 10000^{-2m/d\_h}$ fall geometrically from one
radian per token to about $10^{-4}$. An attention score then depends on
the positions $i$ and $j$ only through the angles $(i - j)\\,\omega\_m$.

Let $T\_0$ be the trained window, $T$ the window we want and $s = T/T\_0$
the *scale*; here $T\_0 = 4{,}096$ and $s = 4$. The trouble with a longer
window is confined to the slow pairs. Pair $m$ turns
$r\_m = T\_0\omega\_m/2\pi$ times within the trained window. A fast pair has
been round the circle many times, and no gap can show it an angle that it
has not seen. A pair with $r\_m \lt  1$ has seen only an arc, and a gap longer
than $T\_0$ takes it beyond that arc. The three schemes of
[Extending a Trained Model's Context](16_chapter_attention-02-positional-information.md#subsec_pos-context-extension) differ in which pairs they slow
down.

- *Position interpolation* (Chen et al., 2023) divides every
  frequency by $s$. All gaps up to $T$ then produce angles that occurred
  in training. The fast pairs are slowed with the rest, however, and they
  are the ones that tell neighbouring tokens apart.
- *NTK-aware scaling* raises the base from $10000$ to
  $10000\\,s^{d\_h/(d\_h-2)}$, which multiplies $\omega\_m$ by
  $s^{-2m/(d\_h-2)}$. The fastest pair is unchanged, the slowest is divided
  by $s$, and the others lie on a geometric curve between the two.
- *YaRN* (Peng et al., 2024) decides pair by pair from the
  number of turns. Pairs that turn more than 32 times within $T\_0$ keep
  their frequency, and pairs that turn less than once are divided by $s$.
  For the pairs between, a weight $\gamma\_m$ rises from 0 to 1, linearly
  in the pair index in the common implementations and in ours.

In a formula, YaRN replaces the frequencies by

$$
\omega\_m' = \omega\_m \Bigl(1 - \gamma\_m + \frac{\gamma\_m}{s}\Bigr).
$$

<p align="right">(21.5.1)</p>

<a id="eq_lm_lc_yarn" name="eq_lm_lc_yarn"></a>

A pair with $\gamma\_m = 0$ is left alone, and a pair with $\gamma\_m = 1$
is interpolated. YaRN has a second part. It multiplies queries and keys by
$0.1\ln s + 1$, so every attention logit grows by the square of this
factor, about 1.3 for $s = 4$, and the softmax becomes sharper. We call
this factor the *scale on queries and keys*. Its authors found the formula
by fitting it on models without fine-tuning, and they relate it to the
entropy of attention. Presumably a query in a longer window faces more
keys, its weights spread, and a sharper softmax gathers them again. This
gloss is ours and not theirs, and
Exercise [Temperature and entropy](#ex_lm_long_context-temperature) asks how far it carries.

For the reference model the pairs can be counted by hand. Its heads have
width $d\_h = 64$, hence 32 pairs with $\omega\_m = 10000^{-m/32}$. Solving
$T\_0\omega\_m/2\pi = r$ for the pair index gives

$$
m(r) = \frac{d\_h}{2} \cdot \frac{\ln\bigl(T\_0/(2\pi r)\bigr)}{\ln 10000},
$$

that is, $m(32) = 10.5$ and $m(1) = 22.5$. Pairs 0 to 10 turn more than 32
times and are untouched, pairs 23 to 31 turn less than once and are
interpolated, and the twelve pairs between them are blended. Note what
$m(1)$ says about the model before any scaling: 23 of its 32 pairs
complete a turn inside 4K, and only nine can ever meet a new angle.

The function below returns the frequencies under each scheme. Its argument
`L` is the trained window $T\_0$ (in the text, $L$ counts blocks), and
`alpha` and `beta` are the turn counts 1 and 32 that bound the ramp.

<a id="long-context-rope-inv-freq" name="long-context-rope-inv-freq"></a>

```python
%%tab pytorch
#@save
def rope_inv_freq(d_head, base=10000.0, scheme='none', s=1.0, L=4096,
                  alpha=1.0, beta=32.0):
    """RoPE frequencies of the d_head / 2 pairs for a window s times the
    trained length L: 'none' (the base frequencies), 'pi' (all divided by
    s), 'ntk' (the base raised by s^(d / (d - 2))), or 'yarn' (pairs that
    turn more than beta times within L kept, less than alpha times divided
    by s, a linear ramp over the pair index between)."""
    if scheme not in ('none', 'pi', 'ntk', 'yarn'):
        raise ValueError(f'unknown scheme {scheme!r}')
    if scheme == 'ntk':
        base = base * s ** (d_head / (d_head - 2))
    theta = 1.0 / base ** (torch.arange(0, d_head, 2, dtype=torch.float32,
                                        device='cpu') / d_head)
    if scheme == 'pi':
        return theta / s
    if scheme == 'yarn':  # the pair index m at which a pair turns r times
        m = lambda r: d_head * math.log(L / (2 * math.pi * r)) / (
            2 * math.log(base))
        ramp = ((torch.arange(d_head // 2) - m(beta))
                / (m(alpha) - m(beta))).clamp(0, 1)
        return theta * (ramp / s + 1 - ramp)
    return theta

#@save
def yarn_mscale(s):
    """YaRN's scale of queries and keys, 0.1 ln s + 1 (1 for s <= 1): the
    attention logits grow by its square, the softmax scale stays."""
    return 0.1 * math.log(s) + 1.0 if s > 1 else 1.0
```

The next cell checks the function against what we have just derived. At
scale 1 every scheme must return the base frequencies, interpolation must
be a plain division, and YaRN must give 9 interpolated, 12 blended and 11
untouched pairs. The last check compares our frequencies with the YaRN
initialization of the Transformers library, which rounds the two ends of
the ramp to whole pairs unless it is told otherwise. The plot shows
$\omega\_m'/\omega\_m$ for each pair; the code writes $\theta$ for $\omega$.

<a id="long-context-scheme-checks" name="long-context-scheme-checks"></a>

```python
%%tab pytorch
d_head, L_r2 = 64, 4096  # the reference model's head width and length
theta = d2l.rope_inv_freq(d_head)
same = max((d2l.rope_inv_freq(d_head, scheme=k, s=1) - theta).abs().max()
           for k in ('pi', 'ntk', 'yarn'))
print(f's = 1: max |Δ| {same:.1e}')
pi = d2l.rope_inv_freq(d_head, scheme='pi', s=4)
print(f'PI equals θ/s: {torch.equal(pi, theta / 4)}')
yarn = d2l.rope_inv_freq(d_head, scheme='yarn', s=4, L=L_r2)
ratio = yarn / theta
pairs = [int(m.sum()) for m in (ratio == 1 / 4, (ratio > 1 / 4) & (ratio < 1),
                                ratio == 1)]
print('YaRN pairs: {} interpolated, {} blended, {} untouched'.format(*pairs))
print(f'yarn_mscale(4) = {d2l.yarn_mscale(4):.4f}')
hf, _ = d2l.transformers_yarn(d_head, s=4, L=L_r2, truncate=False)
rounded, _ = d2l.transformers_yarn(d_head, s=4, L=L_r2, truncate=True)
print(f'vs Transformers (truncate=False): {(yarn - hf).abs().max():.1e}; '
      f'truncate=True differs by {(yarn - rounded).abs().max():.1e}')
assert same < 1e-6 and (yarn - hf).abs().max() < 1e-6  # as derived
assert torch.equal(pi, theta / 4) and pairs == [9, 12, 11]
ntk = d2l.rope_inv_freq(d_head, scheme='ntk', s=4)
d2l.plot(torch.arange(d_head // 2), [pi / theta, ntk / theta, ratio],
         'pair index m', 'θ′ / θ', legend=['PI', 'NTK', 'YaRN'],
         ylim=(0, 1.05), figsize=(4, 2.5))
```

All checks pass, and the scale on queries and keys is 1.14. The plot shows
the three schemes side by side. PI is the horizontal line at a quarter,
and YaRN is the ramp from one down to a quarter. NTK-aware scaling runs
between them and is mildly wrong at both ends. It slows fast pairs that
needed no change, and it compresses pairs 23 to 30 by less than $s$, so
that they still leave their trained arc, pair 23 by 43% (Exercise
[Pairs and turns](#ex_lm_long_context-pairs)).

Two warnings for practice. The scheme and the scale are part of the model.
A checkpoint that was extended with one scheme and is served with another
computes angles on which it was never trained, which is why the
checkpoints of this section store both in their configuration. And the
scale on queries and keys must enter once: an implementation that also
lowers the temperature of the softmax sharpens twice.

So far we have only changed which angles the model sees. What the model
does with them is a matter of training and of measurement, and both need
some preparation.

### Schedule and Data <a id="schedule-and-data" name="schedule-and-data"></a>

#### The Cost of Length <a id="the-cost-of-length" name="the-cost-of-length"></a>

A longer window costs more per token. [Section 21.2](#sec_lm_reference_model)
counted the training FLOPs per token as

$$
F(T) = 6N\_{\textrm{mm}} + 12LHd\_hT,
$$

where $N\_{\textrm{mm}}$ is the number of weights in matrices that
multiply, and the second term counts the attention scores of $L$ blocks
with $H$ heads of width $d\_h$. The first term does not depend on the
window and the second grows in proportion to it. We write
$a(T) = 12LHd\_hT/F(T)$ for the *attention share* of the cost. The next
cell evaluates $F$ and $a$ for the reference model at 4K, 8K and 16K.

<a id="long-context-attention-share" name="long-context-attention-share"></a>

```python
%%tab pytorch
arch, lengths = d2l.r2_config('r2').arch, (4096, 8192, 16_384)
F_mm = d2l.flops_per_token(arch)  # the weight matrices, no attention scores
cost = {T: d2l.flops_per_token(arch, T) for T in lengths}  # dense scores
half = {T: d2l.flops_per_token(arch, T, causal_half=True) for T in lengths}
flops = ' / '.join(f'{cost[T] / 1e9:.2f}' for T in lengths)
share = ' / '.join(f'{1 - F_mm / cost[T]:.2f}' for T in lengths)
share_half = ' / '.join(f'{1 - F_mm / half[T]:.2f}' for T in lengths)
print(f'F, dense attention: {flops} GFLOP per token at 4K / 8K / 16K')
print(f'attention share: {share} (causal half: {share_half})')
stage, total = 40e6, 100e6  # tokens at 8K, all tokens of the arm
saving = stage * (cost[8192] - cost[16_384]) / (total * cost[16_384])
print(f'{stage / 1e6:.0f}M of {total / 1e6:.0f}M tokens at 8K: '
      f"{saving:+.0%} of the arm's compute")
ratio = d2l.flop_counter_per_token(arch, 16_384) / cost[16_384]
print(f'FlopCounterMode at 16K (dense scores as well): ratio {ratio:.3f}')
assert abs(ratio - 1) < 0.03  # the count agrees with the profiler
print('16K windows, no document mask: '
      f'×{cost[16_384] / cost[4096]:.2f} the FLOPs of 4K windows')
```

A token in a window of 4K costs 1.51 GFLOP, a little under half of it for
attention scores. In a window of 16K it costs 3.55 GFLOP, which is 2.35
times as much, and three quarters of that are scores. The figures in
parentheses are the shares for a kernel that skips the masked upper half
of the score matrix. We keep the convention of the full matrix, and the
profiler agrees with the formula because it counts the same products.

The first consequence is a schedule. A token at 8K costs 2.19 GFLOP, so a
run that spends 40 of its 100 million tokens at 8K before it moves to 16K
saves $0.4\\,(1 - 2.19/3.55) = 15\\%$ of its compute. Production recipes
lengthen the window in such stages. The largest Llama 3 model went from 8K
to 128K in six of them and moved on whenever short-context evaluations had
recovered and a needle test was solved at the new length
(Grattafiori et al., 2024). Whether a stage at 8K also
changes the result, and not only the cost, is one of the things we
measure below.

#### Data with Long-Range Dependencies <a id="data-with-long-range-dependencies" name="data-with-long-range-dependencies"></a>

The second consequence concerns what fills the window. A kernel that
computes the whole score matrix, as our count assumes, charges the factor
of 2.35 for every token of a 16K window, whatever the window contains.
Consider what it would contain if we packed it from the reference corpus.
The mean document there has about a thousand tokens
([Section 21.1](#sec_lm_data_path); the median of six hundred is smaller because
a few pages are very long). A window therefore holds some sixteen
documents, and under the document mask none of them sees another. Such a
window is sixteen short examples laid end to end. It contains no
dependency longer than a document and teaches nothing about distance, at
more than twice the cost per token. Without the mask the tokens do attend
across documents, and what they find there is unrelated text.

A long window needs long documents, then, and we take books and long
scientific papers. Long documents alone are not the answer either.
Gao et al. (2025) extended a model of 8 billion parameters
to long windows and found that training on long documents only hurt its
scores on long-context tasks. A mixture with about 40% short data was
best, and masking attention between the documents of a window helped as
well. Our runs mix half long documents with half replay, the share of old
text that [Section 21.4](#sec_lm_continued_pretraining) put into a continued run.
Here it consists of short documents, fresh pages of the kind on which the
model was trained, packed under document masks. The two halves are drawn
by the seeded mixture of that section, so the share of a single batch
fluctuates around one half and a resumed run reads what it would have
read. The replay keeps the short-context skills in training while the
long half teaches the new length.

### Three Measurements of Context <a id="three-measurements-of-context" name="three-measurements-of-context"></a>

Why should one measurement not suffice? The loss is an average over all
tokens, and most tokens of a text can be predicted from their immediate
surroundings. Sun et al. (2021) gave
long-range language models more than 2,000 tokens of context and found
that this improved the prediction of a small set of tokens only, chiefly
tokens that could be copied from the distant text. An average over all
tokens is therefore a blunt instrument for the use of distance. The study
of data mixtures cited above makes the same point from the other side: as
its authors raised the share of long documents, perplexity on books kept
improving, while with long documents alone the scores on long-context
tasks fell. So we add two sharper measurements to the loss. One isolates
the tokens for which distant text matters. The other plants the distant
dependency itself, and we begin with it, since the opening has already
used it.

#### Needle Recall by Gap <a id="needle-recall-by-gap" name="needle-recall-by-gap"></a>

A *needle* is a line `key value` of two common words, each a single
token, inserted at a line break of a held-out book. A window receives
eight needles. After the window comes the query, a line break followed by
one of the keys, and the answer is the next token.

We compare the model's scores for the eight values of the window and call
the share of queries on which the right value wins the *recall*. A guess
is right with probability 1/8. No key or value of a window occurs in its
text, so each query has one right answer.

The quantity of interest is the *gap*, the number of tokens from the query
back to the value. Gaps are drawn log-uniformly between 32 tokens and
nearly the whole window, and we report recall in octave bins of the gap:
32 to 64 tokens, 64 to 128, and so on up to the window.

Why index by gap, when needle tests usually report the length of the
window and the depth of the needle in it? Because the gap is what
attention has to bridge. A value 200 tokens before the query poses the
same task in a window of 4K as in one of 16K, and bins of gap put models
with different windows on one axis. The task is the easiest member of the
family of synthetic tasks that RULER (Hsieh et al., 2024)
assembled for measuring context: one step of literal copying. A model that
fails it at some gap has no claim to that distance. A model that passes
has shown that it can copy, and no more.

<a id="long-context-recall-task" name="long-context-recall-task"></a>

```python
%%tab pytorch
#@save
def needle_windows(tokenizer, L, n, seed=0, n_needles=8):
    """n needle windows of L tokens: test-book text with n_needles lines
    '<key> <value>' inserted after line breaks. The prefix holds the first
    L - 2 tokens; the query of needle j is '\\n<key j>' at positions L - 2
    and L - 1, its answer value j. A needle's gap runs from its value to
    the query (L - 1), log-uniform in (32, L - 64]. Returns
    Needles(prefix (n, L - 2), keys (n, k), values (n, k), gaps (n, k), nl)."""
    nl, = d2l._encode(tokenizer, '\n')
    key_pool, value_pool = d2l.needle_pools(tokenizer)
    text = d2l.test_books(n, L - 3 - 3 * n_needles, seed, tokenizer)
    ends, out = d2l._line_ends(tokenizer), ([], [], [], [])
    for i, t in enumerate(text):
        g = torch.Generator().manual_seed(seed * 1_000_003 + L * 1009 + i)
        gaps, at = d2l._needle_slots(ends[t], L, n_needles, g)
        words = d2l._text_words(tokenizer, t)
        keys = d2l._needle_pick(key_pool, words, t, n_needles, g)
        values = d2l._needle_pick(value_pool, words, t, n_needles, g)
        lines = torch.tensor([[k, v, nl] for (_, k), (_, v) in
                              zip(keys, values)])
        parts, prev = [], 0
        for j, a in enumerate(at.tolist()):  # after text token a
            parts += [t[prev:a + 1], lines[j]]
            prev = a + 1
        for x, v in zip(out, (torch.cat(parts + [t[prev:]]), lines[:, 0],
                              lines[:, 1], gaps)):
            x.append(v)
    return d2l.Needles(*map(torch.stack, out), nl)
```

Before any model is measured, the probe itself is tested. An *oracle*
that looks up the last earlier occurrence of the queried key and copies
the token after it must score 100% at every length. Every word of the two
pools must be a single token in the form in which a window uses it. No key
or value may occur in the text of its window, and every needle must sit
where its gap says and be the only one of its kind in the window. These
four are what the output calls the pilot checks. Finally, the octave bins
must partition the queries.

<a id="long-context-task-checks" name="long-context-task-checks"></a>

```python
%%tab pytorch
nd = {n: d2l.needle_windows(tok, n, 20) for n in (4096, 16_384)}
w, (keys, values) = nd[16_384], d2l.needle_pools(tok)
print(f'window: {w.prefix.shape[1] + 2:,} tokens, {w.keys.shape[1]} '
      f'needles, gaps {int(w.gaps.min()):,} to {int(w.gaps.max()):,}; '
      f'{len(keys):,} keys, {len(values):,} values')
oracle = {}
for length, w in nd.items():
    checks = d2l.needle_diagnostics(tok, w)
    assert all(checks.values()), checks  # the pilot's checks of a miss
    rec = d2l.needle_oracle(w)
    assert d2l.recall_by_gap(rec, length)['n'].sum() == len(rec)  # bins
    oracle[length] = rec['correct'].mean()
print('oracle copier: ' + ', '.join(f'{h:.0%}' for h in oracle.values())
      + ' at 4K, 16K; the pilot checks hold at both')
```

Over twenty windows of 16K the gaps range from 34 to 16,000 tokens, the
needles are drawn from 359 keys and 1,829 values, and the oracle is never
wrong.

A probe can still fail for a reason that has nothing to do with context.
Suppose that we had written each needle as a sentence, "The value of amber
anchor is 48213.", and asked with "The value of amber anchor is". This
looks more natural, but it asks for two things: to find a key of two
words, and then to reproduce a number that is several tokens long. The
next table compares this template with our one-step needle (the column
`one-hop`) on the same 200 book windows of 1K tokens, short enough to lie
inside the trained window of every model in it. The rows are the oracle,
the 25M-parameter model of the small preset (`t1`), the reference model
(`r2`) and Qwen3-0.6B-Base, the released base model that
[Section 21.4](#sec_lm_continued_pretraining) continued. The last column is the
difference between the formats, paired by item.

<a id="long-context-format-table" name="long-context-format-table"></a>

```python
%%tab pytorch
probe = d2l.lc_probe_runs(t1_steps=(509, 1017, 1526),
                          r2_steps=(500, 1000, 2000, 3000, 4000, 6000))
d2l.show_lc_format(probe)
```

The two models of this chapter fail the template: the reference model
answers at the guessing rate and the small model below it. (Below is
possible: the queried line sits in the middle of the window, so a model
that returns the value of the latest line, as the small one presumably
does, is almost always wrong.) On the one-step needle the same models, on
the same windows, are right in about seven and about four cases of ten.
Qwen3-0.6B-Base solves both formats almost always, so the template is
solvable. It is too hard for models of our size for reasons of format. Had
we used it, we would have reported that the reference model retrieves
nothing 500 tokens back, which is false. A probe measures a skill of
format and a skill of distance together, and the format should be so easy
that only the distance is left.

We now ask how far a model copies. The plot below shows recall against the
gap for checkpoints of the two runs of [Section 21.2](#sec_lm_reference_model),
each at its trained length: the small preset at 1K and the reference model
at 4K. To summarize such a curve in one number, we define the *reach* of a
model as the upper edge of the largest octave bin up to which every bin
has a lower 95% Wilson bound of at least 0.5. A weaker threshold gives a
second number: recall is *detectable to* the largest bin up to which every
lower bound exceeds 0.25, twice the guessing rate. Both thresholds are
conventions of this section, fixed before the runs. The dotted lines of
the plot mark them, and the dashed line marks the guessing rate.

<a id="long-context-reach-train" name="long-context-reach-train"></a>

```python
%%tab pytorch
d2l.show_reach_train(probe)
```

Copying appears early and abruptly. At step 509 the small model is at the
guessing rate for every gap, and at step 1,017 it finds six values in ten
at the shortest gaps. The reference model finds one value in five at step
500, already above chance, and seven in ten by step 1,000. This is
presumably the formation of induction heads, the two-layer circuit of
[Section 10.7](16_chapter_attention-02-positional-information.md#sec_what-attention-computes) that finds an earlier occurrence of
the current token and copies what followed it. We have not opened the
checkpoints to look for the circuit, but
Olsson et al. (2022) observed the same sudden onset early
in training. Two runs are no basis for a law in steps or in tokens, and we
claim none.

Reach is another matter. Once copying exists, it extends to longer gaps
slowly. Between step 1,000 and step 6,000 the reference model's recall 256
to 1K tokens back rises by 0.1, and its reach, 1,024 tokens at four
checkpoints in a row, is 2,048 only at the last. Even then the far half of
its own window is out of reach, as the opening showed. A likely reason is
the data: under the document mask a token can copy only from its own
document, and few documents of the reference corpus offer anything 2K
tokens back.

The number itself is fragile. The reference model's recall 1K to 2K back
is close to one half, which is where the threshold sits. Its reach
therefore reads 2,048 on the 500 windows used here and 1,024 on the 250
windows of a later table. Reach summarizes a curve. When two models must
be compared, we compare their recall on the same queries.

#### Loss by Position and the Long-Context Gain <a id="loss-by-position-and-the-long-context-gain" name="loss-by-position-and-the-long-context-gain"></a>

The other two measurements use natural text. The *loss by position* is the
mean next-token loss over the positions of a bucket, here the four
quarters of a 16K window. Positions within one book are not independent,
so its intervals resample whole windows.

The *long-context gain* isolates the tokens to which Sun et al. pointed.
Take a rare word, by which we mean a token outside the 2,000 most frequent
that spells a word of three or more letters, and suppose that it has
occurred before in the window, more than 256 tokens back. Score it twice:
once given the whole window before it, and once given a short context that
does not contain the earlier occurrence. For the short context we slide a
window of 256 tokens in steps of 128, so that every token sees its last
128 to 256 tokens. The gain is the second loss minus the first, averaged
over such tokens in bins of the gap. It is positive when the model
predicts the repeated word better for having the whole window.

<a id="long-context-measures" name="long-context-measures"></a>

```python
%%tab pytorch
#@save
def nll_by_position(model, windows, edges, ctx=None):
    """Mean next-token loss (nats) of windows (n, T + 1) in each position
    bucket [edges[k], edges[k + 1]), with a 95% interval from resampling
    whole windows: DataFrame(bucket, nll, lo, hi)."""
    nll = d2l.window_nlls(model, windows, ctx).double()  # (n, T)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        part = nll[:, lo:hi]
        rows.append((d2l.bucket_name(lo, hi), *d2l.window_ci(
            part.sum(1), torch.full((len(part),), float(hi - lo)))))
    return pd.DataFrame(rows, columns=['bucket', 'nll', 'lo', 'hi'])

#@save
def long_context_gain(model, windows, short_len, long_len, min_gap,
                      rare_ids, edges):
    """Loss drop (nats) from seeing the whole window of long_len tokens
    instead of the last short_len / 2 to short_len tokens, on rare tokens
    whose previous occurrence lies at least min_gap back, per gap bucket
    (edges[k], edges[k + 1]]: DataFrame(bucket, gain, lo, hi, n)."""
    windows = torch.as_tensor(windows)[:, :long_len + 1]
    gain = (d2l.sliding_nlls(model, windows, short_len)
            - d2l.window_nlls(model, windows))
    gap = d2l.repeat_gaps(windows, rare_ids)  # 0: no earlier occurrence
    pairs = list(zip(edges[:-1], edges[1:]))
    sums, counts = d2l.gain_sums(gain, gap, pairs, min_gap)
    rows = [(d2l.bucket_name(lo, hi), *d2l.window_ci(sums[:, k],
                                                     counts[:, k]),
             int(counts[:, k].sum())) for k, (lo, hi) in enumerate(pairs)]
    return pd.DataFrame(rows, columns=['bucket', 'gain', 'lo', 'hi', 'n'])
```

Both functions are checked on cases with known answers. The bucket means
must average to the loss over the whole window. For the gain we build a
sequence of 1,024 distinct random tokens from a vocabulary of
$V = 2{,}048$, followed by the same tokens again. A model that copies, the
induction head as an oracle, should gain $\ln V = 7.62$ nats on the second
half, because without the first half every token there is one of $V$
equally likely ones. A model that ignores its context should gain nothing.

<a id="long-context-measure-checks" name="long-context-measure-checks"></a>

```python
%%tab pytorch
edges = range(0, s * L + 1, L)
parts = d2l.nll_by_position(model, books[:4], edges)
whole = d2l.nll_by_position(model, books[:4], [0, s * L])
gap = abs(parts['nll'].mean() - whole['nll'][0])
print(f'bucket means average to the total: |Δ| {gap:.1e}')
assert gap < 1e-6
V, T, short = 2048, 2048, 256  # vocabulary, window, short context
torch.manual_seed(0)
x = torch.stack([torch.randperm(V)[:T // 2] for _ in range(8)])
repeat = torch.cat([x, x, x[:, :1]], 1)  # every token again T / 2 later
gain = {name: d2l.long_context_gain(
            m, repeat, short_len=short, long_len=T, min_gap=short,
            rare_ids=torch.arange(V), edges=[short, T])['gain'][0]
        for name, m in (('oracle', d2l.CopyOracle(V)),
                        ('unigram', d2l.UnigramModel(V)))}
print(f'long-context gain: oracle {gain["oracle"]:+.2f} nats, '
      f'unigram {gain["unigram"]:.3f}')
assert gain['oracle'] > 0.99 * math.log(V) and abs(gain['unigram']) < 1e-3
```

#### The Baseline without Training <a id="the-baseline-without-training" name="the-baseline-without-training"></a>

Before we can measure anything we need text, and the next table lists it.
The first three rows are the training mixture that we asked for above.
Its long half consists of 456 books of the PG-19 collection
(Rae et al., 2019), public-domain texts with a median
length of 80,000 tokens, and of 858 scientific papers of at least 8K
tokens from the peS2o corpus. The short replay consists of web pages from
the same source as the reference corpus, none of which the reference run
has read. The last row holds a hundred further books of PG-19 that no run
reads. Every loss and every needle measurement on books in this section
cuts its windows from them at seeded random offsets, the same for every
model that shares the reference tokenizer.

<a id="long-context-data" name="long-context-data"></a>

```python
%%tab pytorch
long = d2l.long_data('t2')
print(long.table.to_string(index=False, formatters={
    'documents': '{:,}'.format, 'tokens': '{:,}'.format,
    'median length': '{:,.0f}'.format}))
```

We can now complete the experiment of the opening: every scheme at scale
4, without training, on 64 loss windows and 250 needle windows of 16K
tokens. The table asks two things of each scheme. Does the loss stay level
from the first quarter of the window to the last? And does the model still
copy across a short gap, 128 to 256 tokens? The row `none` runs the model
beyond its window with no scaling at all, and the last row is YaRN without
its scale on queries and keys. The entries after `±` are the half-widths
of 95% intervals.

<a id="long-context-zeroshot" name="long-context-zeroshot"></a>

```python
%%tab pytorch
SCHEMES = {'none': dict(scheme='none', s=4), 'PI': dict(scheme='pi', s=4),
           'NTK': dict(scheme='ntk', s=4), 'YaRN': dict(scheme='yarn', s=4),
           'YaRN, mscale 1': dict(scheme='yarn', s=4, mscale=1.0)}
zs = d2l.lc_zeroshot('r2', schemes=SCHEMES, lengths=(4096, 16_384))
d2l.show_lc_zeroshot(zs)
```

Without scaling, the model loses 2.6 nats by the last quarter of the
window. It no longer copies across a short gap either, although RoPE is
relative and a gap of 200 tokens looks the same at position 16K as at
position 300. What has changed is presumably the 12K tokens further back,
whose keys now compete for attention at angles that the slow pairs have
never seen. PI makes the loss flat, at 4.9 nats where the model had 3.55,
and retrieves nothing, as in the opening. NTK-aware scaling keeps the loss
of the first quarter and loses a third of a nat by the last, as one would
expect of a scheme that lets some pairs leave their arc, and it does not
copy either.

YaRN is in another class. Its loss is flat at 3.59, within 0.04 nats of
the unscaled model in its own window, and it finds four values in five at
short gaps. So does the unscaled model at 4K, which is the control in the
line under the table. The last two lines compare YaRN with the other
schemes on the same windows and queries. Their recall is taken over all
gaps of 32 to 512 tokens, which we call *near recall* from here on. They
confirm the order: on near recall by a wide margin, on the loss by more
than a nat against PI and by a resolved 0.03 nats against NTK-aware
scaling. And the scale on queries and keys is no detail: without it recall
at the short gap falls from 0.81 to 0.55 and the reach to zero.

The last column holds the surprise of the table. The reach of YaRN is
8,192 tokens, and the same model without scaling reaches 1,024 inside its
window. How can a rescaling that trains nothing lengthen the distance
across which a model copies?

Here is a reading that fits the numbers. YaRN divides the angles of the
nine slowest pairs by four, so a gap of 6K tokens presents them with the
angles that a gap of 1.5K presented in training. The fast pairs have
turned many times at either gap and tell the two apart no better than they
did before. To the slow pairs, the text has moved four times closer. The
unscaled model finds about half of the values 1K to 2K back and fails 2K
to 4K back. YaRN without training finds two in three 4K to 8K back, an
octave that the table omits, and fails 8K to 16K back. Its curve looks
like the original stretched by four and, if anything, a little raised.

The frequencies are not the whole explanation. The last row of the table
has the same frequencies without the scale on queries and keys, and its
reach is zero. We therefore hold the reading loosely. If it is right,
scaling moves the range that a model has to longer gaps and creates none.
It also joins what we said about the data: the slow pairs never learned
to copy at large angles because few documents asked them to, and YaRN
lends them angles at which they did learn.
Exercise [Scale and reach](#ex_lm_long_context-scale-reach) tests the reading at
other scales.

### The Trained Arms <a id="the-trained-arms" name="the-trained-arms"></a>

#### The Length Schedule <a id="the-length-schedule" name="the-length-schedule"></a>

We now train. There are three arms, runs that differ only in how the window
is extended. Each starts from the final checkpoint of the reference run and
reads 100M tokens, about 3% of what the model had read before. Two arms
train at 16K from the first step, one with PI and one with YaRN. The third
is a progressive YaRN arm that reads its first 40M tokens at 8K with scale
2 and the rest at 16K with scale 4.

The recipe follows from the situation. The model is trained already, so
the learning rate is low: $10^{-4}$, a sixth of the peak of the reference
run, held constant after 20 steps of warmup and decayed linearly to zero
over the last 15% of the steps. The optimizer starts with fresh moments,
since a checkpoint holds weights and no optimizer state, and the warmup is
what such a cold start needs ([Section 21.4](#sec_lm_continued_pretraining)). A
batch holds 262,144 tokens, sixteen windows of 16K, on average half of
them from long documents and half replay. PI and YaRN are run with three
seeds of the data order, and the progressive arm with one.

<a id="long-context-schedule" name="long-context-schedule"></a>

```python
%%tab pytorch
ARMS = {  # stages: (window T, RoPE scale s, share of the tokens)
    'PI': dict(scheme='pi', stages=((16_384, 4, 1.0),), seeds=(0, 1, 2)),
    'YaRN': dict(scheme='yarn', stages=((16_384, 4, 1.0),), seeds=(0, 1, 2)),
    'YaRN-prog': dict(scheme='yarn', stages=((8_192, 2, 0.4),
                                             (16_384, 4, 0.6)), seeds=(0,))}
TOKENS = 100_000_000
print(f'{"arm":<10} {"stage 1":<20} {"stage 2":<20} {"tokens":<7} seeds')
for arm, a in ARMS.items():
    stages = [f'{T // 1024}K × {share * TOKENS / 1e6:.0f}M, s = {sc}'
              for T, sc, share in a['stages']] + ['-']
    print(f'{arm:<10} {stages[0]:<20} {stages[1]:<20} '
          f'{TOKENS / 1e6:<7.0f} {len(a["seeds"])}')
```

#### Three Arms at 16K <a id="three-arms-at-16k" name="three-arms-at-16k"></a>

The next table has one row per arm, averaged over its seeds. It is wide,
so let us say first where the question of this section sits in it: in the
middle column, `16K − 4K ctx`. Do the tokens beyond 4K help? The column
takes the targets in the second half of each window and scores them
twice, once given the whole window and once given less. The lesser
context is a window of 4K that slides in steps of 2K, so that each target
sees only its last 2K to 4K tokens. The column prints the first loss
minus the second, and a negative value means that the context further
back helps. We explain the other columns as we read them.

Two rows serve as references. The row `base` is the reference model scaled
by PI without training, with the validation loss of the unscaled model.
Qwen3-0.6B-Base, whose authors trained it on windows of 32K
(Yang et al., 2025), has recall only, since its losses are in the
tokens of another tokenizer.

<a id="long-context-arms" name="long-context-arms"></a>

```python
%%tab pytorch
lc = d2l.lc_arms(ARMS, base='r2', tokens=TOKENS, seq_len=16_384,
                 batch_tokens=262_144, peak_lr=1e-4, warmup=20,
                 decay_frac=0.15, long_share=0.5)
d2l.show_lc_table(lc)
d2l.plot_lc_train(lc.logs)
```

Let us take the measurements in turn, beginning with the loss. We pass
over the first column, the validation loss inside the old window, until
we ask what the extension cost. The column `NLL 12-16K` is the loss in
the last quarter of 16K windows of the test books. All three arms end
between 3.15 and 3.17 nats there, where PI had begun at 4.9 and YaRN at
3.6. This is below the 3.55 of the unscaled model in its own window, and
we should not credit the length with the difference. The arms have read
fifty million tokens of long documents in the meantime, most of them
books. Their loss in the first quarter of the window, which needs no long
context at all, has fallen to about 3.2 as well.

The column that isolates the length is the one we singled out. Context
beyond the last 2K to 4K tokens now lowers the loss by 0.02 nats, where
in the row of the model without training it raises the loss by about as
much. The sign has turned and the interval is far from zero. The effect
is small.

Recall separates the schemes. The column `near` is near recall, and YaRN
keeps the recall of about 0.8 at short gaps that it had before training,
while PI has come most of the way back from chance, to 0.67. The column
`far` is *far recall*, the recall over all gaps of 4K to 16K, and there
every arm finds about one value in four, twice the guessing rate. This
average covers two octaves that differ, as the curves below will show: the
arms find about two values in five 4K to 8K back and are at the guessing
rate beyond 8K.

The last two columns say the same in thresholds. The reach is 512 tokens
for PI and 4,096 for YaRN, and recall is detectable to 8,192 tokens for
every arm and no further. Qwen3-0.6B-Base finds three values in four
beyond 4K, and its reach is the whole window. The probe can be solved at
16K, then. Our extended model does not solve it.

The line under the table compares the progressive arm with one-shot YaRN
at seed 0 of each, and the two cannot be told apart. On the loss, on near
recall and on far recall the paired differences are at most 0.01, with
intervals that include zero. The plot shows the training loss of each
arm's first seed, with a dotted line where the progressive arm switches to
16K. Its curve coincides with that of one-shot YaRN from the first step,
and there is nothing to see at the switch. The stage at 8K saved 15% of
the compute at no cost that we can measure, with one seed of each arm. The
two reaches, 2,048 and 4,096, look like a difference and are none: they
are thresholded readings of two curves that the paired comparison cannot
separate.

The training curves also show what PI costs. It starts well over a nat
above YaRN and needs about 30M tokens to come down to it, and even then a
sliver stays between the curves. At the end of the run the table shows PI
0.02 nats behind on the test books.

The next two panels show the two loss measurements. On the left is the
loss by position for the three trained arms and for the two schemes
without training. On the right is the loss of the targets in the second
half of each window as a function of the context they are given. A
context of $c$ tokens is again a window that slides by half its length, so
that each target sees its last $c/2$ to $c$ tokens, and the curve is drawn
relative to its value at $c = 256$. Its unit is bits per byte
([Likelihood of Running Text](24_chapter_lm-01-pretrained.md#subsec_lm_bpb)), so that Qwen3-0.6B-Base with its own tokenizer
can be drawn in the same panel. A model that accepts context without using
it gives a flat line on the right. The legend, in which *zero-shot* means
without training, has the colours of the right panel. In the left panel
the models are best told apart by their level: the trained arms lie near
3.2 nats, YaRN without training near 3.6 and PI without training near
4.9.

<a id="long-context-position" name="long-context-position"></a>

```python
%%tab pytorch
d2l.show_lc_loss(lc)
```

On the left, every curve is level or falls slightly with the position.
None of these models, trained or not, has trouble at the new positions as
such, and they differ in their level. On the right, PI without training is
the only model for which more context is worse. YaRN without training
profits from the first 4K tokens of context at least as much as the
trained arms and then turns up slightly, whereas the curves of the trained
arms keep falling to the full window. That last step, from 4K to the whole
window, is what training at 16K added. Most of what context gives, it
gives within the first thousand tokens. Qwen3-0.6B-Base gains more at
every length, with one reservation: the books of PG-19 are public and are
probably among its training data, which flatters its loss. Its needle
recall is not affected, since the needles are random.

#### Retrieval before and after Training <a id="retrieval-before-and-after-training" name="retrieval-before-and-after-training"></a>

We turn to recall against the gap, and we bring one question to it. The
unscaled model lost its recall in the last octave of its window, 2K to 4K
back. Has the extension removed that collapse, or only moved it to the
last octave of the new window? The left panel shows the arms at 16K and
the right panel the same models inside the old window at 4K, with Wilson
bands. The curve named `base` is PI without training on the left and the
unscaled model on the right, and the grey curve is Qwen3-0.6B-Base. The
cell also contains the definition of reach as a function, and it prints
the reach of each arm at seed 0.

<a id="long-context-recall-grid" name="long-context-recall-grid"></a>

```python
%%tab pytorch
#@save
def reach(bins, lo=0.5, strict=False):
    """The upper edge of the largest octave bin of gap up to which every
    bin's lower 95% Wilson bound is at least lo (above lo if strict); 0
    when the first bin fails."""
    b = bins.sort_values('gap_lo')
    ok = (b['lo'] > lo if strict else b['lo'] >= lo).to_numpy()
    k = len(ok) if ok.all() else int(ok.argmin())  # bins that pass
    return int(b['gap_hi'].iloc[k - 1]) if k else 0

d2l.show_lc_recall(lc, reach)
```

At 16K the two YaRN arms lie on top of each other. They find more than
four values in five at gaps up to 256 tokens, about three in five between
512 and 2K and about two in five between 4K and 8K. Beyond 8K they are
back at the guessing rate. PI runs about a tenth below them until the
curves nearly meet between 4K and 8K. The answer to our question is
therefore that the collapse has moved. It sat in the last octave of the
4K window, and it now sits in the last octave of the 16K window.
Qwen3-0.6B-Base shows that it need not be there at all. This model falls
from 0.99 at the shortest gaps to three in four at the longest, so a
model four times the size of ours, given a long-context stage by its
authors, bridges the whole window.

The right panel shows what the extension did inside the old window. At
4K the unscaled model collapses in its last octave and the extended
models do not. The printed differences, `far − base top octave`, put a
number on this. They compare unlike things: an arm's far recall, which is
the mean of its last two octaves at 16K, is set against the unscaled
model's recall in the one last octave of its window at 4K. Each arm finds
7 to 9 points more beyond 4K than the unscaled model found 2K to 4K back.

We should not credit the training with this improvement. YaRN without
training already found about seven values in ten 2K to 4K back in a window
of 4K, and the trained arms' curves in the right panel end below that. So
the comparison that matters is one that the table of arms cannot make,
since its `base` row is the weakest baseline, PI without training. Let us
set the trained YaRN arm against YaRN without training.

Before training, YaRN found about two values in three 4K to 8K back, and
its reach was 8,192 tokens. After 100M tokens of training the curve above
shows about two in five in that octave, and the reach is 4,096. Training
improved every loss in the table, and it took away part of the retrieval
at a distance that the rescaled model had before. Of our own models, the
one that retrieved furthest is the one that we did not train.

We warned against comparing two reaches, so let us make sure of this
pair. The 250 windows of the model without training are the first 250 of
the 500 on which each trained seed is scored, so every query that it
answered was also put to the trained arm. The larger sample favours the
trained arm: more queries narrow the intervals, which makes a threshold
easier to pass, and the trained arm fails the threshold that the model
without training passed. And with some two hundred queries in the octave
even in the smaller sample, two in three and two in five are far apart.
What no cell prints yet is the difference paired by query, and
Exercise [Why did training shorten the reach?](#ex_lm_long_context-reach-lost) begins with it.

We did not expect this, and we have not established its cause. The
evaluations made during training, which the next subsection reads in
full, give one clue. They are coarse, with 50 needle windows each. But in
all three seeds far recall is already lower at the first evaluation,
after 17M tokens, than it was before the first step, and it stays at that
level to the end. Whatever was lost was lost within the first sixth of
the run.

That ranks the candidate explanations. The first is the start of the run.
A learning rate of $10^{-4}$, reached within 20 steps by an optimizer
with fresh moments, may disturb the heads that copy before the loss has
anything to say about it. [Section 21.4](#sec_lm_continued_pretraining) watched
such a start on another model at this rate: without replay the loss on old
text had made most of its rise after six steps, and a quarter of replay
cut that early rise to a quarter. The authors of YaRN fine-tuned at
$2 \times 10^{-5}$, a fifth of our rate.

The second is the data. Books may offer too little reward for literal
copying across thousands of tokens, and replay offers none. The third is
the length of the run. The recipes cited above train at the new length
until retrieval at that length succeeds, and they spend far more tokens
on it than we did. Qwen3 had hundreds of billions, SmolLM3 a hundred
billion ([Section 21.4](#sec_lm_continued_pretraining)) and the largest Llama 3
model about 800 billion, against our hundred million. A hundred million
may simply be too few, with the loss of reach a passing stage, although a
loss that is complete after a sixth of the run and level afterwards does
not look like one. Each of these can be tested
(Exercise [Why did training shorten the reach?](#ex_lm_long_context-reach-lost)).

Until then the result stands as measured: under this recipe, training at
16K improved what the loss measures and did not improve retrieval beyond
4K. The practical consequence does not wait for the cause. Measure recall
by gap before training and after it, because no loss in the table would
have shown what was lost.

#### The Gain on Repeated Words <a id="the-gain-on-repeated-words" name="the-gain-on-repeated-words"></a>

The third measurement is the long-context gain, per octave of the gap
between a rare word and its previous occurrence.

<a id="long-context-gain" name="long-context-gain"></a>

```python
%%tab pytorch
d2l.show_lc_gain(lc)
```

The gain is positive at every gap and for every arm, and the arms do not
differ. A rare word that last occurred some 300 tokens ago is predicted
1.5 nats better with the whole window than with the short context alone.
One that last occurred 10K tokens ago is predicted 0.1 nats better. This
fits the 0.02 nats that the far context gives on average over all tokens:
rare words that return after such a gap are few, and each gains little.

The gain has a limit that the needle does not have. It compares the whole
window with the last 128 to 256 tokens, so everything between
contributes, and not only the previous occurrence. A word last seen 10K
tokens ago may be easier to predict because the last 2K tokens are about
the same subject. The gain at a large gap is therefore an upper bound on
what the model takes from that distance
(Exercise [The gain of the distant occurrence alone](#ex_lm_long_context-gain)). It is positive 8K to 16K
back, where needle recall is at the guessing rate, and by itself that
proves little. The column `16K − 4K ctx` is the better witness, because
its comparison already contains the last 2K to 4K tokens. Together the
two say that the trained model takes a little from text several thousand
tokens back. Whether any of it comes from beyond 8K, where the needle
finds nothing, neither of them can tell.

#### Order of Recovery <a id="order-of-recovery" name="order-of-recovery"></a>

In which order do the three measurements come back? During training, each
arm was evaluated before its first step and then every 64 steps, about
17M tokens, on 50 needle windows and 16 test windows of 16K. The table
gives the number of tokens after which each of four criteria is first
met:

- **loss:** the loss in the last quarter of the window is within 0.05
  nats of the unscaled model's loss in its own window, on the same books;
- **near recall:** its lower Wilson bound is at least 0.5;
- **far recall:** its lower Wilson bound is above 0.25;
- **gain:** the long-context gain beyond 4K has a lower bound above zero.

An entry `at start` means that the criterion held before the first step.
The first stage of the progressive arm is evaluated at 8K and is not
counted.

<a id="long-context-first-steps" name="long-context-first-steps"></a>

```python
%%tab pytorch
MARGIN = 0.05  # nats above the base's loss on its trained window
d2l.show_lc_first_steps(lc, margin=MARGIN)
```

Only PI has an order to read, and it is the same in all three seeds. The
loss and the gain meet their criteria at the first evaluation, after 17M
tokens. Near recall follows after 50M to 67M tokens, and far recall is not
reached within the 100M. Somebody who watched the loss alone would have
declared the extension complete after a sixth of the run, two or three
evaluations before the model could again copy across a few hundred
tokens. The loss criterion is also the most lenient of the four, because
the arms are learning the books while they learn the length.

YaRN meets all four criteria before the first step and so gives no order,
and the progressive arm meets all four at its first evaluation at 16K. A
table of first crossings has a blind spot, however. It cannot show a
measure that falls, and YaRN's far recall, as we saw, was lower at every
later evaluation than at the start.

Where the measurements can be ordered, then, the loss recovers first and
retrieval last. A loss that has recovered overstates what the model can do
with its length.

#### The Cost at Short Context <a id="the-cost-at-short-context" name="the-cost-at-short-context"></a>

An extension should not damage what the model could do before. The next
table gives, for each arm, the change from the base in three quantities.
The first is the validation loss on the reference corpus at 4K, which was
the first column of the table of arms. The second is the mean accuracy on
the five multiple-choice tasks of [Section 21.2](#sec_lm_reference_model), with
at most 2,000 items of each. The third is near recall at 4K. The
intervals are paired by window, by item and by query.

<a id="long-context-short-cost" name="long-context-short-cost"></a>

```python
%%tab pytorch
d2l.show_lc_short(lc)
```

There is a cost, and for YaRN it is small. Its validation loss at 4K is
0.01 nats above the base and that of PI 0.03 nats, both resolved, which
is to say that their intervals exclude zero. On the tasks PI loses about
0.8 points. YaRN loses about half a point, which is at the edge of what
this suite resolves, since its interval reaches zero, and the progressive
arm's loss of similar size is not resolved. PI also loses 8 points of
near recall inside the old window, and YaRN none. The cost has a
counterpart at full scale. The two long-context stages of SmolLM3, which
[Section 21.4](#sec_lm_continued_pretraining) read from its public checkpoints,
raised its bits per byte on web text by about half a percent together,
which is also the order of YaRN's 0.01 nats on a loss of 3.03. Llama 3
left a stage when its short-context evaluations had recovered completely.
By that standard 100M tokens were not quite enough for either scheme.

#### Seeds at Small Scale <a id="seeds-at-small-scale" name="seeds-at-small-scale"></a>

Three seeds bound the difference between two schemes only loosely. We
therefore repeat the comparison where seeds are cheap: on the model of the
small preset, trained at 1K, extended to 4K with 16M tokens per arm and
five seeds of the data order. The rule for reading the differences is
fixed beforehand. Every seed is scored on the same evaluation windows, so
each difference between YaRN and PI gets two intervals, one over the seeds
and one from resampling the windows, and we claim a direction only where
both exclude zero. The output prints the wider of the two and names it.

<a id="long-context-t1" name="long-context-t1"></a>

```python
%%tab pytorch
ARMS_T1 = {  # the t1 checkpoint (trained at 1K) to 4K; seeds: data order
    'PI': dict(scheme='pi', stages=((4096, 4, 1.0),), seeds=(0, 1, 2, 3, 4)),
    'YaRN': dict(scheme='yarn', stages=((4096, 4, 1.0),),
                 seeds=(0, 1, 2, 3, 4)),
    'YaRN-prog': dict(scheme='yarn', stages=((2048, 2, 0.4),
                                             (4096, 4, 0.6)), seeds=(0,))}
t1 = d2l.lc_arms(ARMS_T1, base='t1', tokens=16_000_000, seq_len=4096,
                 batch_tokens=65_536)
d2l.show_lc_seeds(t1, lc, 'YaRN', 'PI')  # T2 never uses the stand-in
```

The table has the columns of the table of arms, with the small model
scaled by PI without training as its `base` row, and one more: recall 32
to 64 tokens back inside the old window of 1K. The small scale repeats
the reference scale in miniature. Training brings the loss at the new
positions from 5.3 to about 4.0 nats, YaRN ends with a reach of 512
tokens and PI with none, and recall beyond the old window is again about
twice the guessing rate. Here the extension has also cost some copying
inside the old window: the small model found 0.76 of the values 32 to 64
tokens back before, and finds 0.69 after YaRN and 0.60 after PI.

The lines under the table carry the comparison, with T1 for the small
scale and T2 for the reference scale. With five seeds YaRN is ahead of PI
on all three measures, by 0.05 nats of loss, 0.10 of near recall and 0.05
of far recall. At the reference scale it is ahead by 0.02 nats and by
0.13 of near recall, and the far recalls differ by less than 0.03.

Between the two schemes, then, the choice is easy. YaRN is better before
training, better after it on the loss and on near recall at both scales,
less costly at short context, and worse on no measure. Use it with its
scale on queries and keys.

### Toward a Million Tokens <a id="toward-a-million-tokens" name="toward-a-million-tokens"></a>

Released models advertise windows of a hundred thousand tokens and of a
million. What separates them from our 16K? In part it is effort, three to
four orders of magnitude more tokens in the long-context stage, as we
have seen. Whether more tokens, a gentler start, a larger model or other
data would close our gap, these runs cannot say. They offer three
observations: reach grew slowly while the model was pretrained at 4K, it
shrank when we continued the training at 16K, and a model four times
larger, with a long-context stage of its authors, reaches 16K.

In part it is arithmetic. By the formula for $F(T)$, a token in a window
of a million costs about 170 GFLOP, more than a hundred times a token at
4K, and nearly all of it is attention scores. The keys and values that
the reference model caches for one sequence ([Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)) take
18,432 bytes per token, which makes about 18 GB at that length. Models
with such windows do not compute dense attention over all of it, and
sparse and linear forms of attention are a subject of
[Advanced Architectures](24_chapter_lm-14-architectures.md#chap_lm_architectures).

The measurement has to grow as well. A needle is the easiest long-context
task there is. Suites such as HELMET (Yen et al., 2025) test
question answering, summarization and retrieval-augmented generation over
long inputs, and their authors report that synthetic tests do not reliably
predict those scores. Whether a model that finds a needle a million tokens
back can also follow an argument across a book is a question that none of
our three measurements answers.

### Summary <a id="summary-5" name="summary-5"></a>

A model has three lengths: the window it accepts, the window on which it
was trained, and the distance across which it retrieves. Rescaling RoPE
changes the first in one line, and of the three schemes YaRN alone left
the reference model intact at 16K without any training. Training at 16K
costs 2.35 times as much per token as at 4K and, by published experience,
needs long documents mixed with short ones; a first stage at 8K saved 15%
of the compute with no measurable difference. We measured context by the
loss at each position, by the gain on rare repeated words and by the
recall of planted needles as a function of their gap. After
100M tokens the loss had recovered first and context beyond the last few
thousand tokens lowered it by 0.02 nats, but retrieval reached 4K at
best, and for YaRN it reached less far than before training. A loss that
is flat across a window shows that the model tolerates the window, and
only a task that needs distant tokens shows whether the model uses them.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_lm_long_context-pairs" name="ex_lm_long_context-pairs"></a>**Pairs and turns.** Let $r\_m = T\_0\omega\_m/2\pi$ be the number of
   turns of RoPE pair $m$ within the trained window.
    1. Derive the pair index $m(r)$ at which a pair turns $r$ times, and
       verify the counts 9, 12 and 11 for $d\_h = 64$ and
       $T\_0 = 4{,}096$. What are the three counts for heads of width 128,
       for which YaRN's bounds of 1 and 32 turns were chosen?
    1. Show that NTK-aware scaling multiplies $\omega\_m$ by
       $s^{-2m/(d\_h-2)}$. For $s = 4$ and $d\_h = 64$, by which factor
       does the largest angle that pair $m$ meets in a window of $sT\_0$
       exceed the largest it met in training? Which pairs leave their
       trained arc, and which pair leaves it furthest?
    1. Which pairs meet a new angle under YaRN, and which under PI? Use
       your answers to explain the order of the last-quarter losses of the
       four schemes in the table of models without training.

1. <a id="ex_lm_long_context-temperature" name="ex_lm_long_context-temperature"></a>**Temperature and entropy.** A query attends to $n$ keys with weights
   $p\_j \propto \exp(\lambda z\_j)$.
    1. Show that the entropy $H$ of the weights satisfies
       $\mathrm{d}H/\mathrm{d}\lambda = -\lambda\\,\textrm{Var}\_p(z)$, so
       that sharpening always lowers it.
    1. For scores of small variance $\sigma^2$ show that
       $H \approx \ln n - \lambda^2\sigma^2/2$. YaRN at $s = 4$ raises
       $\lambda$ by a factor of 1.30. How much entropy does this remove,
       and how does that compare with the $\ln 4$ nats that four times as
       many keys add to a uniform distribution?
    1. In the light of the second part, can the scale on queries and keys
       be meant to hold the entropy of attention constant? Name another
       effect of a longer window on the weights that a sharper softmax
       would offset.

1. **The cost of a schedule.** For the reference model,
   $F(T) = 0.83 + 0.166\\,T/1{,}000$ GFLOP per token.
    1. A schedule reads 20% of its tokens at 4K, 30% at 8K and 50% at 16K.
       How much compute does it save against a run at 16K throughout?
    1. At which window does the attention share reach 0.9, and at which
       0.99? What does a token cost in a window of a million tokens?
    1. A kernel that skips the masked half of the score matrix halves the
       second term. Recompute the saving of the two-stage schedule of this
       section under this count. Does the case for a progressive schedule
       become stronger or weaker with a better kernel?

1. <a id="ex_lm_long_context-scale-reach" name="ex_lm_long_context-scale-reach"></a>[code] **Scale and reach.** The section read the reach of YaRN without
   training as the reach of the base moved to gaps $s$ times as long.
    1. Before running anything, predict from the base's recall by gap at
       which gap YaRN without training falls below one half at $s = 2$ in
       a window of 8K, and at $s = 8$ in a window of 32K.
    1. Test the prediction on 100 needle windows each. Follow the opening
       cell, with `d2l.rope_inv_freq(..., scheme='yarn', s=s)` and with
       `d2l.yarn_mscale(s)` as the `mscale` argument of `model.set_rope`.
    1. Repeat the experiment at $s = 8$ and 32K from the trained YaRN
       arm, `d2l.load_reference_model(preset='r2-16k-yarn')`. Does a
       model that was trained at scale 4 tolerate scale 8 better than the
       base did?

1. [code] **Recall and depth.** Needle tests usually report recall by the
   depth of the needle in the window, and Liu et al. (2024)
   found that models answer best when the relevant text is at the start or
   at the end of the context and worst when it is in the middle. With the
   query at the end of the window, the depth of a needle is one minus its
   gap divided by the window length. The tables `lc.needles` and
   `lc.ref_needles` hold one row per query (model, seed, window length,
   window, needle, gap, correct). Bin the queries at 16K into ten equal
   bins of depth for Qwen3-0.6B-Base and for the YaRN arm. Is there any
   sign of an advantage
   for needles at the very start of the window? Why do equal bins of depth
   hide most of what the bins of gap showed?

1. <a id="ex_lm_long_context-gain" name="ex_lm_long_context-gain"></a>[code] **The gain of the distant occurrence alone.** The long-context
   gain compares the whole window with a context of at most 256 tokens,
   so text between the two occurrences of a rare token contributes to it.
    1. Define a variant in which the short context of a token with gap $g$
       consists of its last $g - 1$ tokens, which is everything after the
       earlier occurrence. What does the difference between the two
       variants measure?
    1. Implement the variant for a few hundred rare tokens with gaps of 4K
       to 8K in the test books, one forward pass per token, for the
       trained YaRN arm. How much of the 0.2 nats reported for this bin is
       left?

1. [code] **Data and scheme at small scale.** The small preset's model
   extends from 1K to 4K with 16M tokens per arm, a short run on one GPU.
   The call of the last code cell trains instead of loading stored results
   when the environment variable `D2L_RERUN` is set to `lc-t1`, and it
   then trains every arm and seed of `ARMS_T1`, so reduce the dictionary
   to what you need. Each run keeps a folder
   `../data/lm/rerun/ch21/lc/t1-<arm>-s<seed>` that records its
   configuration, and the library refuses to train another configuration
   into it: move the folder away between variants.
    1. Train one seed of the YaRN arm with `long_share` at 0, 0.5 and 1.
       Which of the columns of the table respond to the share of long
       documents, and which do not? Compare with the finding that long
       documents alone hurt.
    1. Add an arm with `scheme='ntk'` and compare it with PI and YaRN
       after training. Does the order of the schemes without training
       survive it?

1. <a id="ex_lm_long_context-reach-lost" name="ex_lm_long_context-reach-lost"></a>**Why did training shorten the reach?** After 100M tokens the YaRN arm
   retrieved less far than YaRN without training. The section named three
   candidate causes: the start of the run with its learning rate, the
   data, and the length of the run.
    1. [code] The section compared the two models by their recall 4K to
       8K back without a paired interval. The tables `lc.zs_needles` and
       `lc.needles` hold one row per query (model, seed, window length,
       window, needle, gap, correct), and the first 250 windows are the
       same in both. Compute the difference with `d2l.recall_paired`, for
       each seed, 4K to 8K back and 2K to 4K back. Then read the counts
       `far_k` and `far_n` of the YaRN arms in `lc.timeline`. When was
       the retrieval lost?
    1. For each cause, describe a run that would test it, and say which
       outcome would count for the cause and which against it. How short
       can each run be, given your answer to the first part?
    1. A fourth proposal is to add needles to the training windows. Would
       a rise in needle recall after such training show that the model
       uses long context better? What would you measure in addition?
    1. [code] Carry out the cheapest of your tests on the small preset's
       model, after checking whether YaRN without training outreaches the
       trained arm there as well.

## Training Budgets beyond the Compute Optimum <a id="sec_lm_budgets" name="sec_lm_budgets"></a>

Every section of this chapter has taken two numbers for granted. The
reference model has 138 million parameters, and it was trained on 3.15
billion tokens. We never asked where the two numbers came from, or whether a
model of half the size that reads twice the tokens, at the same expense,
would have served us better.

[Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws) gave a rule for this choice. The loss of a
language model falls as a power law in its parameters and in its training
tokens, and for a fixed amount of training compute the lowest loss is
reached with roughly twenty tokens per parameter. The same section noted
that the small models which people release and run were trained on
hundreds or thousands of tokens per parameter, and it gave the reason in a
sentence. A model is paid for twice, once when it is trained and again for
every token that it generates, and the rule counts the first bill only.
The second bill grows with the size of the model and with the number of
tokens that its users will ask for. When that number is large, a smaller
model that was trained for longer reaches the same loss at a lower total
cost.

How much smaller should the model be, and how far can the answer be
trusted? Both questions were left open. In this section we write the two
bills into one objective and solve it. That is the easy part, and it takes
one line of calculus.

The answer is only as good as three things that enter it, and the rest of
the section examines them in turn. A generated token does not cost what a
count of arithmetic operations suggests, so we measure its cost on a GPU.
Training for longer needs more text, and text that is read again is worth
less each time. And the law has constants, which belong to the corpus and
the tokenizer on which they were fitted. We have twelve finished runs from
[The Ladder](#subsec_lm_ref_ladder), so we fit the law to them and ask how much
twelve runs can tell us. It turns out to be less than one would hope, and
knowing how much less is the most useful result of the section.

<a id="budgets-imports" name="budgets-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="budgets-imports-extra" name="budgets-imports-extra"></a>

```python
%%tab pytorch
import pandas as pd
from scipy import optimize, special
```

### The Compute-Optimal Rule and Released Models <a id="the-compute-optimal-rule-and-released-models" name="the-compute-optimal-rule-and-released-models"></a>

Let us begin with the rule and with our own model.
[Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws) wrote the validation loss of a model with $N$
parameters that was trained on $D$ tokens as

$$
\mathcal{L}(N, D) = L\_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}.
$$

<p align="right">(21.6.1)</p>

<a id="eq_lm_bud_law" name="eq_lm_bud_law"></a>

The first term is a floor that no model reaches. The second is what a model
loses for being of finite size, and the third is what it loses for having
read a finite amount of text. The form is due to
Hoffmann (2022) and is called the Chinchilla law, after the
model that they trained by it. Training costs about $6N$ floating-point
operations (FLOPs) per token, so a budget of $C$ FLOPs admits every pair
with $6ND = C$, and [Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws) gave the pair with the lowest
loss in closed form. Two sets of constants are in use, those published by
Hoffmann et al. and a later refit of the same runs by
Besiroglu et al. (2024). The next cell evaluates the closed
form under both at the compute of the reference run and sets the result
beside what we trained. In the code and in its printed fits the floor
$L\_\infty$ is called `E`, and the reference model goes by the name of its
preset, `r2`. The last line of the output is the model that
[Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws) singled out, Llama 3 8B
(Grattafiori et al., 2024).

<a id="budgets-opening" name="budgets-opening"></a>

```python
%%tab pytorch
FITS = {  # (E, A, B, α, β) of eq_chinchilla_law, as in sec_scaling-laws
    # Hoffmann et al. (2022); d2l.HOFFMANN_FIT (the simulated ladder) too
    'Hoffmann': (1.69, 406.4, 410.7, 0.34, 0.28),
    'Besiroglu': (1.82, 482.0, 2085.4, 0.348, 0.366)}  # their refit (2024)

def train_optimum(C, E, A, B, alpha, beta):
    """(N*, D*) of eq_chinchilla_optimum at training compute C = 6ND."""
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    N = G * (C / 6) ** (beta / (alpha + beta))
    return N, C / (6 * N)

cfg = d2l.r2_config('r2')
D_r2 = cfg.steps * cfg.global_batch * cfg.arch.T  # training tokens
C_r2 = d2l.flops_per_token(cfg.arch) * D_r2  # 6ND, no attention term
N_r2 = C_r2 / (6 * D_r2)
print(f'reference model: {N_r2 / 1e6:.0f}M parameters, {D_r2 / 1e9:.2f}B '
      f'tokens, {D_r2 / N_r2:.1f} tokens per parameter')
train_opt = {k: train_optimum(C_r2, *fit) for k, fit in FITS.items()}
print('training-optimal at its compute: N* = ' + ', '.join(
    f'{N / 1e6:.0f}M ({k})' for k, (N, D) in train_opt.items())
    + '; D*/N* = ' + ', '.join(f'{D / N:.0f}' for N, D in train_opt.values()))
N_llama, D_llama = 8.0e9, 15e12  # Llama 3 8B: parameters, training tokens
print(f'Llama 3 8B: ≈ {D_llama / 1e12:.0f}T tokens / {N_llama / 1e9:.1f}B '
      f'≈ {D_llama / N_llama:,.0f} per parameter')
```

The reference model sits where the rule puts it. At its compute both fits
ask for a model of 124 to 132 million parameters with 25 to 28 tokens per
parameter, and we trained 138 million parameters on 22.7 tokens each. By
the rule there was nothing to gain from another split. Llama 3 8B is a
different matter. With about 15 trillion tokens for 8 billion parameters it
stands at almost 1,900 tokens per parameter, close to a hundred times the
rule's twenty. It is not an exception, as [Table: Training budgets of released models, from their reports and model…](#tab_lm_bud_released)
shows.

Training budgets of released models, from their reports and model cards, sorted by tokens per parameter. The report on Qwen3 states one token count for all sizes of the family.

<a id="tab_lm_bud_released" name="tab_lm_bud_released"></a>

| Model | Parameters $N$ | Training tokens $D$ | $D/N$ |
|---|---|---|---|
| Chinchilla (Hoffmann, 2022) | 70B | 1.4T | 20 |
| reference model (this chapter) | 138M | 3.15B | 23 |
| Llama 3 405B (Grattafiori et al., 2024) | 405B | 15.6T | 39 |
| OLMo 2 7B (OLMo, 2025) | 7B | 4T | 570 |
| Llama 3 8B | 8B | 15T | 1,900 |
| SmolLM2 (BenAllal et al., 2025) | 1.7B | 11T | 6,500 |
| Qwen3-0.6B (Yang et al., 2025) | 0.6B | 36T | 60,000 |

The two largest models of the table keep close to the rule. Below ten
billion parameters every model was trained on hundreds or thousands of
tokens per parameter, and the smallest on tens of thousands. One laboratory
trained Llama 3 405B at 39 tokens per parameter and Llama 3 8B at 1,900, in
the same year. Training compute alone cannot explain the second number. A
small model is small because somebody intends to run it often, and that
intention has to enter the calculation.

### The Lifetime Objective and Its Optimum <a id="the-lifetime-objective-and-its-optimum" name="the-lifetime-objective-and-its-optimum"></a>

#### The First-Order Condition <a id="the-first-order-condition" name="the-first-order-condition"></a>

Suppose that a model, once trained, will generate $D\_{\textrm{inf}}$ tokens
over its life. We call this number the *demand*. A generated token costs a
forward pass, $2N$ FLOPs, where a training token costs $6N$ for the forward
and the backward pass together. (A token that the model reads as part of a
prompt costs the same forward pass and may be counted as demand.) The
lifetime cost of the model in FLOPs is therefore

$$
C\_{\textrm{life}}(N, D) = N\\,(6D + 2D\_{\textrm{inf}}).
$$

<p align="right">(21.6.2)</p>

<a id="eq_lm_bud_cost" name="eq_lm_bud_cost"></a>

This is the objective that Sardana et al. (2024) proposed.
A second change comes with it. The rule of [Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws) fixed
the compute and asked for the lowest loss. A model that is built to be used
has a quality to reach, so we now fix the loss at a target $\ell$ and ask
for the lowest cost. The candidates are the pairs $(N, D)$ on the contour
$\mathcal{L}(N, D) = \ell$ of [Eq. 21.6.1](#eq_lm_bud_law). To move along the
contour it helps to name the two losses,

$$
\Delta\_N = \frac{A}{N^\alpha}, \qquad \Delta\_D = \frac{B}{D^\beta},
\qquad \Delta\_N + \Delta\_D = \ell - L\_\infty.
$$

The contour fixes their sum. A smaller model has a larger $\Delta\_N$ and
must make up for it with more tokens, that is, with a smaller $\Delta\_D$.

Where on the contour is the cost lowest? It is easiest to think in
percentages. With 1% more parameters the power law $A/N^\alpha$ falls by
$\alpha$ percent, so the loss falls by $0.01\\,\alpha\Delta\_N$. Likewise 1%
more tokens lower the loss by $0.01\\,\beta\Delta\_D$. Now the costs of the
two steps. Both bills in [Eq. 21.6.2](#eq_lm_bud_cost) are proportional to $N$,
so 1% more parameters cost 1% more, whatever the demand. Tokens enter the
training bill alone, so 1% more tokens raise the lifetime cost by only
$s$ percent, where $s = 6D / (6D + 2D\_{\textrm{inf}})$ is the share of
training in the lifetime cost. At the optimum the last percent of cost must
lower the loss by the same amount wherever it is spent. Otherwise we could
move cost from one side to the other and reach the target for less. Hence
$\alpha\Delta\_N = \beta\Delta\_D / s$, or

$$
\alpha\\,\Delta\_N = \beta\\,\Delta\_D \left(1 + \frac{D\_{\textrm{inf}}}{3D}\right).
$$

<p align="right">(21.6.3)</p>

<a id="eq_lm_bud_foc" name="eq_lm_bud_foc"></a>

The bracket is the lifetime cost divided by the training cost. Without
demand it equals one, and the condition is the balance
$\alpha\Delta\_N = \beta\Delta\_D$ of the training optimum, which is the
closed form of [Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws) in another guise. With demand the
bracket exceeds one, so $\Delta\_N$ must be larger in relation to
$\Delta\_D$: the optimal model is smaller, concedes more loss to its size,
and recovers it with tokens. This is the whole effect, and everything else
in this section is a question of how large it is. (Exercise
[Lifetime compute optimization with inference demand $D\_{\textrm{inf}}$](17_chapter_transformers-02-scaling-laws.md#ex_scaling-laws-training-for-inference) of
[Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws) reaches the same condition with a Lagrange
multiplier.)

The condition has one solution, and we can say where it lies. Let $N$ grow
along the contour. The left side falls with $\Delta\_N$. On the right,
$\Delta\_D$ rises and $D$ falls, so the right side rises. The two sides
cross once. The crossing lies above the smallest model that can reach the
target at all,

$$
N\_{\min} = \left(\frac{A}{\ell - L\_\infty}\right)^{1/\alpha},
$$

for which $\Delta\_N$ uses up the whole allowance and $\Delta\_D$ must be
zero. Such a model needs infinitely many tokens. A larger demand raises the
right side for every $N$ and moves the crossing to the left, toward
$N\_{\min}$ and never past it. Think of $N\_{\min}$ as a wall: no amount of
text makes a smaller model reach the target.

Let us work one case by hand. Hoffmann et al. published $L\_\infty = 1.69$,
$A = 406.4$, $B = 410.7$, $\alpha = 0.34$ and $\beta = 0.28$. For a target
of $\ell = 2.0$ nats there are 0.31 nats to divide. Without demand the
balance $\alpha\Delta\_N = \beta\Delta\_D$ assigns to $\Delta\_N$ the share
$\beta/(\alpha + \beta)$ of this allowance, so that
$\Delta\_N = 0.31 \cdot 0.28 / 0.62 = 0.14$ and $\Delta\_D = 0.17$. The term
with the larger exponent takes the smaller share, since each percent of
cost removes more of it. Inverting the two power laws gives
$N = (406.4/0.14)^{1/0.34} \approx 15.3$ billion parameters and
$D = (410.7/0.17)^{1/0.28} \approx 1.2$ trillion tokens, or 79 tokens per
parameter. The wall stands at
$N\_{\min} = (406.4/0.31)^{1/0.34} \approx 1.5$ billion parameters.

With demand there is no closed form, since $D$ now enters the bracket of
[Eq. 21.6.3](#eq_lm_bud_foc) as well, and we solve for $\log N$ numerically. In
the code below, `a` and `b` are $\Delta\_N$ and $\Delta\_D$, and
`solve_optimum` looks for the sign change of the condition between the
wall and a point far enough to its right.

<a id="budgets-solve-optimum" name="budgets-solve-optimum"></a>

```python
%%tab pytorch
def lifetime_cost(N, D, D_inf):
    """Training plus inference FLOPs: 6N per training token, 2N per
    generated token."""
    return N * (6 * D + 2 * D_inf)

def contour_tokens(N, loss, E, A, B, alpha, beta):
    """The D at which N parameters reach the loss: L(N, D) = loss."""
    return (B / (loss - E - A * N ** -alpha)) ** (1 / beta)

def log_n_min(loss, E, A, B, alpha, beta):
    """log N_min: there a = A N^-α alone is loss - E, so b = 0 and the
    model needs infinitely many tokens."""
    return math.log(A / (loss - E)) / alpha

def solve_optimum(loss, D_inf, *fit):
    """(N*, D*) minimizing lifetime_cost on the contour L(N, D) = loss: the
    root in log N of α a = β b (1 + D_inf / 3D), a = A N^-α, b = loss-E-a."""
    E, A, B, alpha, beta = fit

    def foc(log_N):  # positive below the optimum, negative above it
        N = math.exp(log_N)
        a = A * N ** -alpha
        b = loss - E - a
        inv_D = (b / B) ** (1 / beta)  # 1/D on the contour: 0 at N_min
        return alpha * a - beta * b * (1 + D_inf * inv_D / 3)

    lo = log_n_min(loss, *fit)
    hi = lo + 1
    while foc(hi) > 0:  # foc falls in N: step up until it changes sign
        hi += 1
    N = math.exp(optimize.brentq(foc, lo + 1e-9, hi, xtol=1e-14, rtol=1e-14))
    return N, contour_tokens(N, loss, *fit)
```

The next cell solves the condition under both fits for three demands: none,
$10^{12}$ generated tokens, which is about as many as the training-optimal
model reads in training, and $10^{13}$. It also makes two checks. Without
demand the root must agree with the closed form, and over a grid of demands
from $10^9$ to $10^{15}$ tokens the optimal size must fall.

<a id="budgets-optimum-checks" name="budgets-optimum-checks"></a>

```python
%%tab pytorch
LOSS, DEMANDS = 2.0, (0, 1e12, 1e13)  # target loss (nats), generated tokens
print(f'{"fit":>9} {"D_inf":>6} {"N*":>7} {"D*":>7} {"D*/N*":>6} '
      f'{"lifetime FLOPs":>15}')
for name, fit in FITS.items():
    for D_inf in DEMANDS:
        N, D = solve_optimum(LOSS, D_inf, *fit)
        print(f'{name:>9} {D_inf:>6g} {N / 1e9:6.1f}B {D / 1e12:6.2f}T '
              f'{D / N:6.0f} {lifetime_cost(N, D, D_inf):15.2e}')
err = 0.0
for fit in FITS.values():  # no demand: the closed form, eq_chinchilla_optimum
    N0, D0 = solve_optimum(LOSS, 0, *fit)
    err = max(err, abs(N0 / train_optimum(6 * N0 * D0, *fit)[0] - 1))
grid = np.logspace(9, 15, 25)  # generated tokens
falls = all(np.all(np.diff([solve_optimum(LOSS, x, *fit)[0] for x in grid])
                   < 0) for fit in FITS.values())
print(f'closed form at D_inf = 0: relative error {err:.1e}; '
      f'N* decreasing in demand: {falls}')
assert err < 1e-8 and falls
```

The first row is our hand calculation. Under Hoffmann's constants a demand
of $10^{12}$ tokens lowers the optimal size from 15.3 to 11.5 billion
parameters, and $10^{13}$ tokens lower it to 6.5 billion, while the tokens
per parameter rise from 79 to 143 to 600. Is the smaller model worth its
longer training? Compare the last column with what the training-optimal
model would cost at the same demand. At $10^{13}$ tokens the model of 15.3
billion parameters has a training bill of $1.1 \times 10^{23}$ FLOPs and an
inference bill of
$2 \cdot 15.3 \times 10^{9} \cdot 10^{13} \approx 3.1 \times 10^{23}$,
together $4.2 \times 10^{23}$. The lifetime optimum costs
$2.8 \times 10^{23}$. It spends over a third more on training and saves
more than half of the inference bill.

Under the refit of Besiroglu et al. the direction is the same and the level
is not. Its optimal models are three times as large and read a quarter of
the tokens per parameter, at every demand in the table.

A reader who was promised twenty tokens per parameter may stop at the 79 of
the first row. Under Hoffmann's own constants the twenty is not a constant
at all. Their two exponents differ, and this lets the optimal ratio drift
upward with the budget: it was 28 at the compute of our reference model and
is 79 at a budget some forty thousand times larger. The exponents of the
refit are nearly equal, and its ratio stays near twenty at every budget.

Neither set of constants describes our model, or any model that the reader
is likely to train. Both were fitted to the same runs of one family of
models on one corpus with one tokenizer. What carries over is the
structure: demand moves the optimum along the contour toward the wall, at a
rate that the exponents set. The numbers of the table illustrate this
structure. They are not properties of real models and should not be quoted
as such.

#### Cost against Model Size <a id="cost-against-model-size" name="cost-against-model-size"></a>

How sharp is the optimum? The question matters because nobody knows the
demand for a model before it is released. The next cell draws the lifetime
cost of every model on the contour for four demands, from a little above
the wall to about twenty billion parameters.

<a id="budgets-lifetime-cost" name="budgets-lifetime-cost"></a>

```python
%%tab pytorch
hoff = FITS['Hoffmann']
N_min = math.exp(log_n_min(LOSS, *hoff))  # the smallest model reaching LOSS
Ns = N_min * np.logspace(0.25, 1.1, 200)  # 1.8 to 12.6 times N_min
Ds = contour_tokens(Ns, LOSS, *hoff)  # their tokens on the contour
levels = (0, 1e11, 1e12, 1e13)  # generated tokens
optima = [solve_optimum(LOSS, x, *hoff) for x in levels]
(N_c, D_c), (N_s, D_s) = optima[0], optima[-1]  # training-optimal, smallest
D_even = 3 * (N_s * D_s - N_c * D_c) / (N_c - N_s)  # equal lifetime cost
costs = {x: lifetime_cost(Ns, Ds, x) for x in (*levels, D_even)}
dots = [(n, lifetime_cost(n, d, x)) for (n, d), x in zip(optima, levels)]
crosses = [(n, lifetime_cost(n, d, D_even)) for n, d in (optima[0],
                                                          optima[-1])]
d2l.plot_lifetime_cost(Ns, costs, dots, crosses)
```

Each curve shows the lifetime cost of the models that reach a loss of 2.0
under Hoffmann's constants, and the dot marks its minimum. Two things can be
read from the shape. The first is that the minima are shallow and lopsided.
On the left all four curves rise steeply and together toward the wall at
1.5 billion parameters, where the training bill grows without bound
whatever the demand. On the right they rise slowly. At a demand of
$10^{13}$ tokens a model of twice the optimal size costs about a third more
over its life, and a model of half the optimal size costs nearly twice as
much. An error toward the larger model is cheap. An error toward the wall is
not.

The second is that a small demand changes nothing. The curve for $10^{11}$
tokens can hardly be told from the curve for none. Demand begins to matter
when the inference bill is comparable with the training bill. Since a
generated token costs a third of a training token, this happens when the
model generates a few times as many tokens as it has read.

The dotted curve answers a question that a planner will ask: from which
demand on is the longer training recovered? Take two finished designs, the
training optimum of 15.3 billion parameters and the optimum for $10^{13}$
tokens, which has 6.5 billion parameters and reads three times the tokens.
The smaller model costs more to train and less per generated token, so at
some demand the two cost the same over their lives. This is the
*break-even demand*, and the dotted curve is drawn for it, with the two
designs marked by crosses at equal height. Here it is about
$2.3 \times 10^{12}$ tokens, roughly twice what the larger model read in
training. Below it the smaller model does not recover its extra training.

One caution belongs here. We have treated the demand as a property of the
task, the same for every model that reaches the loss. A smaller model may
need a longer prompt or more tokens of reasoning for the same task, and
this raises the very demand that made it attractive. Training moves the
demand as well: in [Section 21.4](#sec_lm_continued_pretraining) one stage of
training on reasoning traces tripled the length of a model's median reply
to the same problems.

#### Disagreement between the Two Fits <a id="disagreement-between-the-two-fits" name="disagreement-between-the-two-fits"></a>

We have two sets of constants, and they give different answers. How
different, measured against the decision we are trying to make? The next
cell computes the optimal tokens per parameter for demands from $10^9$ to
$10^{14}$ under both fits. A planner can err in two ways: about the
constants, and about the demand. The cell compares the two errors. At each
demand it sets the gap between the two fits beside the change that a
tenfold larger demand would make under either fit.

<a id="budgets-ratio-band" name="budgets-ratio-band"></a>

```python
%%tab pytorch
demand = np.logspace(9, 14, 41)  # generated tokens, 8 points per decade
ratio = {k: np.array([D / N for N, D in (solve_optimum(LOSS, x, *fit)
                                         for x in demand)])
         for k, fit in FITS.items()}
assert all(np.all(np.diff(r) > 0) for r in ratio.values())  # claim 4
gap = np.abs(np.log(ratio['Hoffmann'] / ratio['Besiroglu']))[:-8]
tenfold = np.max([np.abs(np.log(r[8:] / r[:-8])) for r in ratio.values()], 0)
wide = demand[:-8][gap > tenfold]
if len(wide):  # below the grid a 10x change in demand moves neither curve
    start = 'up to' if wide[0] == demand[0] else (
        f'from {d2l.fmt_power(wide[0])} to')
    print('the fits differ by more than a 10× change in demand moves them:'
          f' every D_inf {start} {d2l.fmt_power(wide[-1])}')
else:
    print(f'the fits differ by at most {np.exp(gap.max()):.1f}× (D_inf = '
          f'{d2l.fmt_power(demand[gap.argmax()])}), less than a 10× change '
          'in demand moves them')
d2l.plot_ratio_band(demand, ratio)
```

The two curves run side by side: at every demand the fits differ by a
factor of about four. Up to about $7 \times 10^{11}$ generated tokens,
misjudging the demand by a factor of ten moves the optimal ratio by less
than the choice between the two fits does. In that range it is worth less
to know how much the model will be used than to know which constants are
right. Beyond it the demand takes over. From $10^{12}$ to $10^{13}$ tokens
the optimal ratio grows fourfold under either fit, while the factor of four
between the fits stays where it was.

For this reason the section names no optimal ratio. When two designs
compare one way under one fit and the other way under the other, the
comparison is undecided, and it is better to say so. Remember also that
the two fits are readings of the same experiment. A new corpus or a new
tokenizer may differ from both by more than they differ from each other,
which is why we will fit our own runs before the section ends. First,
however, the FLOP count itself deserves a second look.

### Measured Inference Cost <a id="measured-inference-cost" name="measured-inference-cost"></a>

The objective [Eq. 21.6.2](#eq_lm_bud_cost) prices a generated token at a third
of a training token, because it counts FLOPs. GPU time, however, is billed
by the second, and a second of decoding performs far fewer FLOPs than a
second of training. [Prefill vs. Decode on the Roofline](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-prefill-decode) gave the
reason: a step that produces one token per sequence reads every weight of
the model from memory in order to do a small amount of arithmetic with it.

#### A Decode Roofline <a id="a-decode-roofline" name="a-decode-roofline"></a>

Let us count the bytes and the operations of one decoding step for a batch
of $b$ sequences, each with $T$ tokens in its key-value cache. The step
reads all $N$ weights once, at $w$ bytes each, whatever the batch. It reads
the cache of every sequence, at $k$ bytes per cached token for the keys and
values of all blocks. And it performs $2N$ FLOPs per sequence. Let
$\beta\_{\textrm{mem}}$ be the memory bandwidth in bytes per second. This is
the $\beta$ of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model), which needs a subscript here
because $\beta$ is taken by the exponent of the law. Let $P$ be the peak
arithmetic rate in FLOPs per second. Then the step cannot take less than
the larger of two times, one for the bytes and one for the arithmetic,

$$
t\_{\textrm{mem}} = \frac{Nw + bTk}{\beta\_{\textrm{mem}}},
\qquad
t\_{\textrm{cmp}} = \frac{2Nb}{P},
$$

and since it produces $b$ tokens, the rate of decoding is at most

$$
r\_{\textrm{dec}} = \frac{b}{\max(t\_{\textrm{mem}},\\, t\_{\textrm{cmp}})}
$$

<p align="right">(21.6.4)</p>

<a id="eq_lm_bud_roofline" name="eq_lm_bud_roofline"></a>

tokens per second. This is the roofline of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model) for a
decoding step, and it adds the arithmetic to the bound of
[Batched Decoding](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-batching).

Which of the two times is larger? Leave the cache aside for a moment. In
bf16 a weight has $w = 2$ bytes, so a step at batch $b$ performs $2Nb$
FLOPs on $2N$ bytes, which is $b$ FLOPs per byte. The RTX 4090 offers
$P = 165$ TFLOP/s in bf16 and, by its datasheet, 1,008 GB/s of bandwidth
([Table: Four widely deployed GPUs](19_chapter_computational-performance.md#tab_gpu_specs)), so it can perform 164 FLOPs in the time that one
byte takes to arrive. At batch 1 the GPU does one operation for every byte
that it reads, and it could have done 164. Decoding at small batch is bound
by memory, and the cache only makes it more so.

As for the cache, the reference model has 18 blocks with 4 key-value heads
of width 64. Keys and values at two bytes per number make
$k = 2 \cdot 18 \cdot 4 \cdot 64 \cdot 2 = 18{,}432$ bytes per cached
token, so a context of 1,024 tokens adds 19 MB to 277 MB of weights. The
cell computes the bound at batch 1 for the reference model and for three
released models of the Qwen3 family, of 0.6, 1.7 and 4 billion parameters.

<a id="budgets-decode-roofline" name="budgets-decode-roofline"></a>

```python
%%tab pytorch
BW = 1008e9  # RTX 4090 memory bandwidth, bytes/s (NVIDIA's specification)
PEAK = d2l.GPU_PEAK_BF16['NVIDIA GeForce RTX 4090']  # dense bf16 FLOP/s
MODELS = ('r2', 'Qwen/Qwen3-0.6B', 'Qwen/Qwen3-1.7B', 'Qwen/Qwen3-4B')
CTX = 1024  # tokens already in each sequence's cache

def decode_roofline(N, w, kv_bytes, ctx, batch, bw=BW, peak=PEAK):
    """Tokens per second of a decode step: the larger of the memory time
    (weights once, every sequence's cache) and the compute time."""
    t_mem = (N * w + batch * ctx * kv_bytes) / bw
    t_cmp = 2 * N * batch / peak
    return batch / np.maximum(t_mem, t_cmp)

arch = cfg.arch
kv_r2 = 2 * arch.L * arch.H_kv * arch.d_h * 2  # keys and values, 2 bytes each
shapes = d2l.decode_shapes(MODELS)  # parameters and cache bytes per token
assert shapes['kv_bytes'][0] == kv_r2
print(f'KV cache per token: {kv_r2:,} bytes (reference model)')
roof = decode_roofline(shapes['params'], 2, shapes['kv_bytes'], CTX, 1)
print('roofline at batch 1, context 1,024 (tok/s): ' + ', '.join(
    f'{m.split("/")[-1]} {r:,.0f}' for m, r in zip(MODELS, roof)))
```

By this bound the reference model could decode about 3,400 tokens per
second for a single sequence, and the 4B model 123. At batch 1 the bound is
little more than the bandwidth divided by the bytes of the weights: thirty
times the weights give about a thirtieth of the rate. So far this is
arithmetic. A roofline is a bound and not a prediction, and the next
question is how close a real decoder comes to it.

#### Measured Decode Rates <a id="measured-decode-rates" name="measured-decode-rates"></a>

The function `d2l.decode_rates` returns measurements that were made once,
on one RTX 4090 with nothing else running on it, and that are distributed
with the book. For each model and for batches of 1, 8, 32 and 128
sequences, a cache of 1,024 positions is filled with random keys and
values, and 128 further tokens are decoded. The time of a step does not
depend on what the cache contains. The time of the 128 steps is divided by
128, and the table reports the median of three repeats.

The step is a plain PyTorch function written for this measurement, and the
output calls it *eager*. The word here means that the operations are those
of the model as written, none of them fused by a compiler. It does not
mean that Python launches them one by one: the step is recorded once as a
CUDA graph and replayed, so that the host does not launch every kernel
separately ([Kernel Replay](19_chapter_computational-performance.md#subsec_comp-overhead)).

The table prints tokens per second, and its last column divides the rate
at batch 1 by the roofline. This roofline differs from the previous cell's
in two details. A step of the measurement reads the whole cache buffer of
$1{,}024 + 128$ positions. And the bandwidth is the 918 GB/s that a large
copy reaches on this card, which we measure in the next subsection, in
place of the datasheet's number.

<a id="budgets-decode-rates" name="budgets-decode-rates"></a>

```python
%%tab pytorch
NEW_TOKENS = 128  # decode steps per timed repeat
dec = d2l.decode_rates(MODELS, batches=(1, 8, 32, 128), ctx=CTX,
                       new_tokens=NEW_TOKENS)
rates, box = dec.rates, dec.box.iloc[0]  # box: the card's constants
BW_ACH = d2l.copy_bandwidth(box, BW)  # what a large copy reaches (next cell)
assert BW_ACH <= BW  # no kernel beats the datasheet
# A step reads the whole cache buffer of CTX + NEW_TOKENS slots
rates['roofline'] = decode_roofline(rates['params'], 2, rates['kv_bytes'],
                                    CTX + NEW_TOKENS, rates['batch'],
                                    bw=BW_ACH)
d2l.show_decode_table(rates)
d2l.plot_decode(rates)
```

Read the last column first. At batch 1 the reference model reaches a
quarter of its roofline, and the 4B model four fifths. The bound is missed,
and it is missed by the most for the smallest model. We devote the next
subsection to this gap.

Then read along a row. Eight sequences decode about six times as many
tokens per second as one. The weights are read once for the whole batch, so
the largest part of a step is shared. Batching is not free, however. A step
at batch 8 takes 1.2 to 1.5 times as long as a step at batch 1, because
eight caches are read where one was read before. The byte count of
[Eq. 21.6.4](#eq_lm_bud_roofline) predicts 1.15 to 1.7. And the gain wears off:
from batch 32 to batch 128 the reference model gains a factor of 1.7 for
four times the sequences. At batch 128 its step reads 2.7 GB of cache and
0.28 GB of weights. A model that was small when we counted its parameters
is no longer small when we count what its users make it remember. This is
why the number of parameters alone is a poor measure of serving cost.

The dash in the last row is a limit of another kind. The 4B model with 128
caches does not fit into the 24 GB of the card. Capacity decides which
batches exist, and bandwidth decides how fast they run. In the plot the
dashed rooflines bend over as the cache grows, and the measured curves of
the three smaller models close in on them. The longer a step takes, the
less its fixed costs matter, and these fixed costs are our next subject.

#### Anatomy of a Batch-1 Step <a id="anatomy-of-a-batch-1-step" name="anatomy-of-a-batch-1-step"></a>

Why does a step at batch 1 take up to four times as long as its bytes
require? A bound that is missed by a factor of four for one model and by a
quarter for another is of little use until we know what it leaves out. It
leaves out two things, and both can be measured.

The first is the bandwidth itself. The 1,008 GB/s of the datasheet is what
the memory interface can deliver. To see what a kernel obtains, we copy a
buffer of 2 GiB from one place in the memory of the GPU to another. A copy
reads every byte and writes it, so it moves twice the size of the buffer.

The second is that a step consists of many operations, a sequence of
several hundred to more than a thousand kernels: matrix products,
normalizations, additions, the rotations of the position encoding, the
copies that write into the cache. [Section 13.1](19_chapter_computational-performance.md#sec_perf_model) showed that an
operation launched from Python costs some ten microseconds before it does
any work, and
[Kernel Replay](19_chapter_computational-performance.md#subsec_comp-overhead) that a CUDA graph removes the part of this
that the host contributes. Something remains, because every kernel must
still start, run and finish on the GPU. We measure the remainder with a
CUDA graph of 1,000 kernels, each of which adds two numbers. Let $c$ be this
cost per kernel and $n\_k$ the number of kernels in a step, counted in a
profiler trace. A step at batch 1 should then take about

$$
t\_{\textrm{step}} \approx \frac{Nw + Tk}{\beta\_{\textrm{mem}}} + n\_k\\,c,
$$

<p align="right">(21.6.5)</p>

<a id="eq_lm_bud_step" name="eq_lm_bud_step"></a>

with the measured bandwidth for $\beta\_{\textrm{mem}}$. The first term
grows with the size of the model. The second grows with the number of its
operations, that is, with its depth and not with its width.

The cell prints the two constants of the card and two tables. The first
table sets the two terms beside the measured step. The second runs the same
step in three ways. *Eager* is the measurement of the previous cell.
*Compiled* passes the step through `torch.compile`, which fuses chains of
element-wise operations into single kernels ([Section 13.3](19_chapter_computational-performance.md#sec_compilation)),
before the graph is recorded. *Dedicated* is a serving engine written for
decoding. We use vLLM (Kwon et al., 2023), the engine that ran
the judge model in [Section 19.5](24_chapter_lm-02-encoders.md#sec_lm_rag), in the version that the output
names. It stands here as one example of its kind, and the column is not a
ranking of engines.

<a id="budgets-anatomy-of-a-batch-1-step" name="budgets-anatomy-of-a-batch-1-step"></a>

```python
%%tab pytorch
one = rates[rates['batch'] == 1].set_index('model')
st = dec.stacks.set_index('model')  # rows by model size
step_bytes = 2 * one['params'] + (CTX + NEW_TOKENS) * one['kv_bytes']
anatomy = pd.DataFrame(dict(
    weights_mb=2 * one['params'] / 1e6,
    kernels=st['eager_ops'],  # GPU operations of one eager step
    bytes_ms=1e3 * step_bytes / BW_ACH,  # bytes over the copy bandwidth
    fixed_ms=1e-3 * st['eager_ops'] * box['kernel_us']))  # n_k · c
anatomy['model_ms'] = anatomy['bytes_ms'] + anatomy['fixed_ms']
anatomy['eager'] = one['ms']  # measured: CUDA graph of the eager step
anatomy['compiled'] = st['compiled_ms']  # fused by torch.compile
anatomy['compiled_kernels'] = st['compiled_ops']  # its GPU operations
anatomy['dedicated'], anatomy['stack'] = st['dedicated_ms'], st['dedicated']
d2l.show_decode_anatomy(anatomy, box, BW)
d2l.plot_decode_anatomy(anatomy)
```

A large copy reaches 918 GB/s, 91% of the datasheet, and the quartiles of
its twenty repeats round to the same number. This is the bandwidth that
belongs in the roofline, and the previous table already used it. A kernel
in a CUDA graph costs 0.85 microseconds even when it has almost nothing to
do. That is less than a tenth of a launch from Python, and it is not zero.

Now the first table. The reference model has 277 MB of weights and launches
770 kernels per step. Reading its bytes takes 0.32 ms, and starting its
kernels takes 0.66 ms. The step spends twice as long on getting kernels
under way as on the memory traffic that the roofline counts. For the 4B
model the weights have grown thirtyfold and the kernels have merely
doubled, so the bytes take 8.9 ms and the kernels 1.35 ms. Along the table
the share of the fixed cost in the measured step falls from about a half to
about an eighth. This is why the smallest model misses its roofline by the
most: a narrower model does not launch fewer kernels. The four models have
18, 28, 28 and 36 blocks, and each launches about 44 kernels per block,
whatever its width.

When are the two terms equal? When the bytes of the weights take as long
as the kernels. For a thousand kernels that is
$0.85\\,\textrm{ms} \times 918\\,\textrm{GB/s} \approx 780$ MB, or 390
million parameters in bf16. Below roughly 400 million parameters a batch-1
decoding step on this card consists mostly of kernels starting.

The two terms do not explain everything. Their sum lies within 15% of the
measured step for the two larger models and falls short by about a quarter
for the two smaller ones, by 0.4 ms for the reference model and 0.7 ms for
Qwen3-0.6B. Divided by the number of kernels, the shortfall is close to
half a microsecond per kernel in every row. It is as if a kernel that does
real work cost more to start and to finish than one that adds two numbers.
That is a guess. The two larger models would show the same shortfall if
their kernels read the weights at less than the bandwidth of a copy, and
we have not measured where this time goes.

The second table shows what can be done. Compilation cuts the number of
kernels to about a third, and the step becomes shorter by half for the
reference model and by a sixth for the 4B model. The compiled step of the
4B model takes 9.4 ms against 8.9 ms for its bytes alone. At this size a
decoder that fuses its kernels runs within a few percent of the bandwidth
bound, and whatever is left to gain must come from moving fewer bytes.

The dedicated engine is faster than the eager step for the three Qwen3
models, by a third for the smallest and a seventh for the largest. For the
two larger ones it matches the compiled step to within a few percent. For
the reference model it is slower than our plain eager step, 1.42 against
1.34 ms. A serving engine does work on the host at every step, such as
scheduling requests and sampling tokens. A likely reason is that this work,
invisible beside the 9 ms of a 4B model, is no longer small beside 0.3 ms
of weights. We did not measure it separately.

In the plot each bar stacks the two terms as shares of the eager step, and
the markers show the three measured steps. What should one choose? For a
model of a few hundred million parameters that decodes one sequence at a
time, the kernels matter more than the bytes, and the step should be
compiled. For a model of several billion parameters the step is its bytes.
There the options are a larger batch and weights that take fewer bytes.

For the budget the anatomy carries a warning. The lifetime objective
charges a generated token in proportion to $N$, so that a model of half
the size generates at half the cost. At batch 1 and below a few hundred
million parameters this is not what the card does. A narrower model
launches as many kernels, and its step is hardly shorter. In that regime
the objective promises a saving from small models that the GPU does not
deliver.

#### The Optimum in GPU-Seconds <a id="the-optimum-in-gpu-seconds" name="the-optimum-in-gpu-seconds"></a>

We can now state both bills in one unit, seconds of an RTX 4090, and solve
the problem again. For training we take the measured throughput of the
reference run, whose model FLOPs utilization (MFU) was 0.55
([Section 21.2](#sec_lm_reference_model)). We assume that a model of another size
trains at the same utilization, so that its seconds per token are
proportional to $N$. For decoding we assume that the model is served at
batch 32 and not at batch 1. A demand that is large enough to matter comes
from many users at once, and a server collects their requests into
batches. Here we cannot use the measurements directly, because the optima
lie between 5 and 15 billion parameters and the largest model that we
could measure on this card has 4 billion. We therefore use the roofline
[Eq. 21.6.4](#eq_lm_bud_roofline) at batch 32, with the cache of the 4B model,
as a formula for the dependence on $N$, and multiply it by the fraction
$\eta$ of this roofline that the 4B model reached. What is left of the
kernel costs at this batch is contained in $\eta$. (A power law through
the four measured rates would do worse. It would continue the slope of the
small models, whose steps at batch 32 are mostly cache, into a range where
the steps are mostly weights.)

Both assumptions are bold. A model of ten billion parameters cannot be
trained on one card with 24 GB of memory at any useful speed, and we price
it as if it could. The calculation is made in the currency of this card,
not on it.

<a id="budgets-measured-optimum" name="budgets-measured-optimum"></a>

```python
%%tab pytorch
log = d2l.reference_run_log()  # r2's training log, or its labelled stand-in
train = d2l.training_rate(log)  # GPU-seconds per token at train.N
big = rates[rates['batch'] == 32].iloc[-1]  # the largest model, batch 32
measured = not math.isnan(big['tok_s'])
eta = big['tok_s'] / big['roofline'] if measured else 1.0  # its efficiency

def decode_seconds(N):  # GPU-seconds per generated token at batch 32
    return 1 / (eta * decode_roofline(N, 2, big['kv_bytes'],
                                      CTX + NEW_TOKENS, 32, bw=BW_ACH))

def gpu_seconds(N, D, D_inf):  # lifetime GPU-seconds on one RTX 4090
    return D * train.seconds * N / train.N + D_inf * decode_seconds(N)

def measured_optimum(loss, D_inf, *fit):
    """N* minimizing gpu_seconds on the contour, searched in log N."""
    def log_cost(log_N):
        N = math.exp(log_N)
        return math.log(gpu_seconds(N, contour_tokens(N, loss, *fit), D_inf))
    lo = log_n_min(loss, *fit)
    return math.exp(optimize.minimize_scalar(
        log_cost, bounds=(lo + 1e-6, lo + 10), method='bounded',
        options=dict(xatol=1e-9)).x)

print(f'{"D_inf":>6} {"N* (FLOPs)":>11} {"N* (GPU-s)":>11} {"ratio":>6}')
for D_inf in (1e11, 1e12, 1e13):
    N_f = solve_optimum(LOSS, D_inf, *hoff)[0]
    N_t = measured_optimum(LOSS, D_inf, *hoff)
    print(f'{d2l.fmt_power(D_inf):>6} {N_f / 1e9:10.1f}B {N_t / 1e9:10.1f}B '
          f'{N_t / N_f:6.2f}')
print(f'training at MFU {train.mfu:.2f}; decode at batch 32: roofline × '
      + (f'{eta:.2f} ({big["model"].split("/")[-1]} measured)' if measured
         else '1 (rates pending)'))
```

The last line explains the table. Training ran at 0.55 of the peak
arithmetic of the card. Decoding at batch 32 reached 0.77 of its roofline
for the 4B model, and that roofline is a bound of memory: 1,684 tokens per
second at $2N$ FLOPs each are about 14 TFLOP/s, less than a tenth of the
peak.

What does this do to the two prices? Take the 4B model. A generated token
costs 1/1,684 of a second, or 0.6 ms. The reference run needed 3.8 hours on
four cards for 3.15 billion tokens ([Section 21.2](#sec_lm_reference_model)),
which is about 17 microseconds of GPU time per token. The 4B model is 29
times as large, so at the same utilization one of its training tokens
would take about 0.5 ms. In seconds of this card a generated token thus
costs about as much as a training token, where the FLOP count said a
third.

The optimum moves accordingly, and by less than one might now expect. At
$10^{12}$ and $10^{13}$ generated tokens the optimal model is about a sixth
and a fifth smaller than under the FLOP count. At $10^{11}$ tokens the two
agree to within 4%, since so small a demand hardly moved the optimum in the
first place. Why is the shift so modest, when the weight of a generated
token has tripled? For two reasons. A part of the decoding time does not
shrink with the model. At batch 32 the step of the 4B model reads about
5 GB of cache beside 8 GB of weights, and the calculation charges the same
cache to a model of any size. Only the part of the price that grows with
$N$ can move the optimum, and this part is about 0.7 of a training token:
twice the third of the FLOP count, not three times. And the optimum
responds gently to demand in any case. We saw above that a tenfold demand
shrinks the optimal model by less than half.

The demand of this calculation counts generated tokens only. A prompt is
processed in one pass over all its positions, which is bound by arithmetic
as training is ([Prefill vs. Decode on the Roofline](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-prefill-decode)). Its tokens
should therefore stay close to the third of a training token that the FLOP
count gave them. We did not measure a prefill here.

The direction of the shift is general. Decoding is bound by memory where
training is mostly arithmetic, so a count of seconds moves the optimum
further toward small models than a count of FLOPs does. The size of the
shift belongs to this card, this batch, this context and this decoder. On
another accelerator the bandwidth, the peak and their ratio are different,
and a large model is spread over several devices. What the rates depend on
is the subject of [Chapter 22](24_chapter_lm-05-hardware.md#chap_lm_hardware).

### Repeated Data <a id="repeated-data" name="repeated-data"></a>

Every optimum of this section asks for more tokens than the rule did: 600
per parameter in place of 79 in the worked case under Hoffmann's constants,
and thousands in [Table: Training budgets of released models, from their reports and model…](#tab_lm_bud_released). Where do they come from?
Good text is finite ([Chapter 20](24_chapter_lm-03-data.md#chap_lm_data)), and a run that needs more
tokens than it has must read some of them again.
[Temperature Sampling and Repetition](24_chapter_lm-03-data.md#subsec_lm_mix_temperature) introduced the estimate of
Muennighoff et al. (2023) for what a repeated token is worth.
If $U$ unique tokens are read for $E$ epochs, that is, with $R = E - 1$
repetitions, the model learns about as much as from

$$
D' = U + U R^\ast \left(1 - e^{-R/R^\ast}\right)
$$

<p align="right">(21.6.6)</p>

<a id="eq_lm_bud_effective" name="eq_lm_bud_effective"></a>

fresh tokens, where $R^\ast \approx 15.4$ is a constant that the authors
fitted to their runs. (The $E$ of this subsection counts epochs, as in
[Temperature Sampling and Repetition](24_chapter_lm-03-data.md#subsec_lm_mix_temperature). It is not the `E` of the code, which
is the floor $L\_\infty$.) The form is a summary of experiments and has no
derivation. Its derivative is what a planner needs. One more epoch at
epoch $E$ adds $dD'/dE = U e^{-(E-1)/R^\ast}$ effective tokens, so the worth
of an epoch, measured in epochs of fresh text, decays exponentially on a
scale of $R^\ast$ epochs. The cell checks `d2l.effective_tokens`, the function
of [Temperature Sampling and Repetition](24_chapter_lm-03-data.md#subsec_lm_mix_temperature), in two ways: one epoch must be
worth $U$, and the derivative must agree with finite differences. Then it
evaluates the derivative at the 4th, the 16th and the 40th epoch.

<a id="budgets-repeated-data" name="budgets-repeated-data"></a>

```python
%%tab pytorch
U, R_star = 1.0, 15.4  # unique tokens (one unit); Muennighoff et al.'s R*
def eff(epochs):  # effective tokens D' of U unique tokens repeated
    return d2l.effective_tokens(U, epochs, r_star=R_star)

print(f'effective tokens at one epoch equal U: {eff(1.0) == U}')
epoch, h = np.array([4.0, 16.0, 40.0]), 1e-5  # epochs, step
fd = (eff(epoch + h) - eff(epoch - h)) / (2 * h)
marginal = U * np.exp(-(epoch - 1) / R_star)  # dD'/dE above one epoch
print(f'derivative vs finite differences: {np.abs(fd - marginal).max():.1e}')
print("marginal value dD'/dE at epoch 4 / 16 / 40: " + ' / '.join(
    f'{m:.2f}' for m in marginal) + ' of a fresh epoch')
epochs = np.linspace(1, 60, 237)
d2l.plot(epochs, [epochs * U, eff(epochs), np.full_like(epochs,
                                                       U * (1 + R_star))],
         'epochs over U unique tokens', "effective tokens D' / U",
         legend=['fresh data', 'repeated', 'limit U(1 + R*)'],
         fmts=('k:', '-', 'k--'), ylim=(0, 25), figsize=(4.5, 3))
```

The fourth epoch is still worth 0.82 of a fresh one. The sixteenth is worth
0.38 and the fortieth 0.08, a twelfth of a fresh epoch. The value keeps
falling, so from the fortieth epoch on it takes about 26 further passes to
learn as much as from one epoch of new text, and all the passes that could
ever follow are worth 1.2 epochs together. In the plot the effective tokens
leave the dotted line of fresh data early and flatten under the dashed
limit $U(1 + R^\ast) = 16.4\\,U$. However often a corpus is read, it is never
worth more than 16.4 corpora of its size read once. The approach to the
limit is expensive, too: the worth of ten epochs of fresh text takes 14.5
epochs of repeated text.

When does this bite? Suppose that a budget like the largest of
[Table: Training budgets of released models, from their reports and model…](#tab_lm_bud_released), 36 trillion tokens, had to be drawn from a
pool of 9 trillion, about the size of the pool described in
[Curricula of Two Released Models](24_chapter_lm-03-data.md#subsec_lm_mix_cases). (The pairing is ours: the budget is one
model's and the pool another's.) That is four epochs, and by
[Eq. 21.6.6](#eq_lm_bud_effective) they are worth 3.7 epochs of fresh text. A
loss of some 7% will cost no planner any sleep. The warning concerns runs
that go into tens of epochs, and those are the runs of people with little
text.

For the budget this means that the $D$ of the contour counts effective
tokens, while the training bill counts the tokens that are processed, $UE$.
With enough fresh text the two agree, and nothing in this section changes.
When text is short, each further reduction of $\Delta\_D$ costs more than
the law says, and below $\Delta\_D = B\\,(16.4\\,U)^{-\beta}$ it cannot be had
at any cost. The wall moves to the right, and the optimum moves back toward
larger models. Exercise [Budgets under repeated data](#ex_lm_budgets-repeated) works this out.

### Fitting the Law on the Ladder <a id="fitting-the-law-on-the-ladder" name="fitting-the-law-on-the-ladder"></a>

All optima so far were computed with constants that somebody else fitted to
other models, on another corpus, with another tokenizer, and the two
published sets disagree by a factor of four. Whoever plans a real run fits
the law to small runs of their own and extrapolates. We are in a position
to try this. [The Ladder](#subsec_lm_ref_ladder) left us the *ladder*: three
smaller models of 25, 54 and 88 million parameters, trained with the recipe
of the reference model at half its batch, and the reference model itself.
Each of the four is finished at about 5, 10 and 20 tokens per parameter.
The two shorter budgets were finished by a decay of the learning rate that
branches from the stable phase of the run, the stretch of constant
learning rate between warmup and decay. Can twelve runs tell us the
constants?

#### The Ladder's Points <a id="the-ladder-s-points" name="the-ladder-s-points"></a>

The cell lists the twelve points. Each is a finished run, with its learning
rate decayed to zero, and all are evaluated on the same held-out tokens.

<a id="budgets-ladder-points" name="budgets-ladder-points"></a>

```python
%%tab pytorch
pts = d2l.ladder_points()  # 21.2's ladder: finished and plateau points
fin = pts[pts['finished']].reset_index(drop=True)
print(f'{"size":>11} {"N":>6} {"tokens":>7} {"D/N":>5} {"val loss":>8}')
for r in fin.itertuples():
    print(f'{r.size:>11} {r.N / 1e6:5.0f}M {r.tokens / 1e9:6.2f}B '
          f'{r.tokens_per_param:5.1f} {r.val_loss:8.3f}')
```

The sizes span a factor of 5.5, from 25 to 138 million parameters, and the
tokens a factor of 25, from 0.13 to 3.15 billion. The losses run from 4.6
down to 3.0 nats. With twelve points and five constants ($L\_\infty$, $A$,
$B$, $\alpha$ and $\beta$) seven degrees of freedom remain. The two spans
will matter below. Note also what $N$ counts here: all parameters, the tied
embedding included. The embedding is 18% of the reference model and half of
the smallest model of the ladder, and an exercise asks what this does to
the fit.

#### Fitting the Chinchilla Form <a id="fitting-the-chinchilla-form" name="fitting-the-chinchilla-form"></a>

We follow the procedure of Hoffmann et al. The law is fitted to the
logarithm of the loss, where the right side of [Eq. 21.6.1](#eq_lm_bud_law)
becomes the logarithm of a sum of three exponentials. The residuals enter
through a Huber loss, which is quadratic for residuals below a threshold,
here $10^{-3}$, and linear beyond it, so that a single bad point cannot
steer the fit. Our residuals will turn out to be more than ten times the
threshold, so for us the fit minimizes absolute deviations for the most
part. The objective has flat directions and several local minima. It is
therefore minimized by L-BFGS (Liu & Nocedal, 1989) from many starting
points, and the best result is kept. The first cell defines the law and the
objective with its gradient, and the second the search.

<a id="budgets-fitting-the-chinchilla-form-1" name="budgets-fitting-the-chinchilla-form-1"></a>

```python
%%tab pytorch
def law(N, D, E, A, B, alpha, beta):  # eq_chinchilla_law
    return E + A / N ** alpha + B / D ** beta

def huber_objective(p, logN, logD, logL, delta=1e-3):
    """Huber loss of the residuals LSE(e, a − α log N, b − β log D) − log L,
    and its gradient in p = (e, a, b, α, β)."""
    e, a, b, alpha, beta = p
    terms = np.stack([np.full_like(logN, e), a - alpha * logN,
                      b - beta * logD])
    lse = np.logaddexp.reduce(terms, axis=0)  # log of the law's loss
    r = lse - logL
    g = np.exp(terms - lse) * np.clip(r, -delta, delta)  # softmax × ψ(r)
    grad = np.r_[g.sum(1), -g[1] @ logN, -g[2] @ logD]
    return special.huber(delta, r).sum(), grad
```

<a id="budgets-fit-law" name="budgets-fit-law"></a>

```python
%%tab pytorch
BOUNDS = [(-2, 3), (-5, 40), (-5, 40), (0, 3), (0, 3)]  # e, a, b, α, β
HOFFMANN_STARTS = np.stack(np.meshgrid(  # e, a, b, α, β: their grid
    np.arange(-1, 1.5, 0.5), np.arange(0, 30, 5), np.arange(0, 30, 5),
    np.arange(0, 2.5, 0.5), np.arange(0, 2.5, 0.5)), -1).reshape(-1, 5)
TOL = dict(ftol=1e-15, gtol=1e-14, maxiter=5000)  # the loss is about 1e-5

def fit_law(N, D, L, init=None, seed=0):
    """(E, A, B, α, β) minimizing huber_objective within BOUNDS (which keep
    exp() finite when a ladder cannot pin an exponent), refined from the 8
    best of HOFFMANN_STARTS, or from the 2 best of init and 7 perturbations
    of it."""
    data = np.log(N), np.log(D), np.log(L)
    if init is None:
        starts, refine = HOFFMANN_STARTS, 8
    else:
        p = np.r_[np.log(init[:3]), init[3:]]
        noise = np.random.default_rng(seed).standard_normal((7, 5))
        starts = np.clip(p + np.r_[np.zeros((1, 5)), 0.1 * noise],
                         *np.array(BOUNDS).T)
        refine = 2
    best = np.argsort([huber_objective(s, *data)[0] for s in starts])
    fit = min((optimize.minimize(huber_objective, starts[i], data, jac=True,
                                 method='L-BFGS-B', bounds=BOUNDS,
                                 options=TOL) for i in best[:refine]),
              key=lambda res: res.fun)
    return (*np.exp(fit.x[:3]), *fit.x[3:])
```

One detail of `fit_law` is easy to miss, and the rest of the section
depends on it. The objective is tiny. A point whose residual is 0.01 in the
logarithm contributes about $10^{-5}$ to it, and all twelve points together
about $10^{-4}$. SciPy's L-BFGS routine stops when no component of the
gradient exceeds $10^{-5}$, or when a step lowers the objective by less
than about $2 \times 10^{-9}$. Neither threshold shrinks with an objective
that is itself so small. With its default settings the routine therefore
declares convergence early, while the fit is still close to its starting
point, and the result depends on where it started. The settings in `TOL`
tighten both rules by many orders of magnitude. The main fit then evaluates
the objective at the 4,500 starting points of Hoffmann et al.'s grid and
refines the eight best. We shall meet the stopping rules again when the
fit is repeated many times.

<a id="budgets-fitting-the-chinchilla-form-2" name="budgets-fitting-the-chinchilla-form-2"></a>

```python
%%tab pytorch
d2l.show_ladder_label(fin)  # a stand-in ladder's numbers carry its label
N, D, L = (fin[c].to_numpy(float) for c in ('N', 'tokens', 'val_loss'))
params = fit_law(N, D, L)
dof = len(L) - len(params)
rms = math.sqrt(np.sum((L - law(N, D, *params)) ** 2) / dof)
print('E = {:.2f}, A = {:.3g}, B = {:.3g}, α = {:.2f}, β = {:.2f}'.format(
    *params))
print(f'residual RMS: {rms:.4f} nats ({dof} degrees of freedom)')
```

The fit puts the floor at 2.89 nats and both exponents near 0.8, more than
twice the published values. Before we make anything of this, look at the
residual and at the floor. The residual is 0.05 nats, several times the
seed spread of 0.012 nats that the small preset showed in
[Three Seeds of the Small Preset](#subsec_lm_ref_noise). The points do not scatter about the fitted
surface by chance alone. Over this range they do not quite have its shape.
Most of the misfit sits in two points, the shortest and the longest budget
of the reference model, which is also the one size that was trained at
twice the batch of the others.

And a floor of 2.89 lies only 0.125 nats below the best model of the ladder.
It says that no model, however large and however long it is trained, could
improve on our 138 million parameters by more than an eighth of a nat. That
is hard to believe. The last step of the ladder alone, from 88 to 138
million parameters at about twenty tokens each, lowered the loss by 0.15
nats. With so high a floor the remaining losses are small, and the
exponents must be steep to produce them. A lower floor with gentler
exponents might describe the twelve points almost as well. Whether it would
is a question that we can put to the procedure itself.

#### Recovery of Known Exponents <a id="recovery-of-known-exponents" name="recovery-of-known-exponents"></a>

Suppose that the law held exactly, with the constants we have just fitted,
and that our runs differed from it by noise of 0.05 nats and nothing else.
Would the procedure find the exponents again? This is a question about the
procedure and about the design, that is, about which sizes and budgets
were run. It can be answered without training anything. The cell simulates
200 ladders at the same twelve pairs $(N, D)$, with Gaussian noise of the
size of the residual, and refits each. A refit does not repeat the search
over the grid. It starts from the fitted constants and from seven random
perturbations of them, and refines the best two.

This is where the stopping rules matter most. All refits start in the
same place. If they stopped early they would all stay near it, and their
spread, which is our measure of uncertainty, would come out far too small.
An optimizer that stops early manufactures confidence.

<a id="budgets-recovery" name="budgets-recovery"></a>

```python
%%tab pytorch
d2l.show_ladder_label(fin)
rng = np.random.default_rng(0)
sims = np.array([fit_law(N, D, law(N, D, *params) + rng.normal(
    0, rms, len(L)), init=params)[3:] for _ in range(200)])
for j, name in enumerate(('α', 'β')):
    lo, med, hi = np.percentile(sims[:, j], [5, 50, 95])
    pinned = '' if hi - lo <= 0.3 else '; the ladder cannot pin this exponent'
    print(f'recovered {name}: median {med:.2f} (true {params[3 + j]:.2f}), '
          f'90% range [{lo:.2f}, {hi:.2f}]{pinned}')
```

In the median the refits return what was put in: 0.74 for $\alpha$ and
0.84 for $\beta$, against 0.74 and 0.82. This is no great feat, since
every refit started at the true constants. And we have one ladder, which
is one draw, and the draws are far apart. Nine in ten of the recovered
values of $\alpha$ lie between 0.04 and 2.44, a factor of sixty. The token
exponent $\beta$ is held between 0.63 and 1.04, which is better and still
a range of 0.4. The cell reports both as not pinned, by its rule that a
90% range should be no wider than 0.3.

The difference between the two exponents has a plain cause. The tokens of
the ladder vary by a factor of 25, and every size is seen at three budgets.
The sizes vary by a factor of 5.5. Over so short a range a constant plus a
power law is nearly a straight line in $\log N$. A line has two parameters,
and the law spends three on it: the floor $L\_\infty$, the constant $A$ and
the exponent $\alpha$. They can be traded against each other with little
change in the fit. Note how generous the test was. The law was true by
construction, the noise was Gaussian, every refit started from the true
constants, and the exponent could still not be recovered.

#### Intervals for the Exponents <a id="intervals-for-the-exponents" name="intervals-for-the-exponents"></a>

The simulation assumed that the law is right. The bootstrap
(Efron, 1979) does not: it resamples the measured points. We keep the
four sizes and draw, within each size, three of its three budgets with
replacement. This is done 1,000 times, with a refit each time, and the
2.5th and 97.5th percentiles of the fitted exponents form a 95% interval.

<a id="budgets-intervals" name="budgets-intervals"></a>

```python
%%tab pytorch
simulated = d2l.show_ladder_label(fin)
RESAMPLES = 1000  # 500 if cells 12-17 exceed 90 s on the committed ladder
rng = np.random.default_rng(1)
by_size = [np.flatnonzero(fin['size'] == s) for s in fin['size'].unique()]
draws = [np.concatenate([rng.choice(i, len(i)) for i in by_size])
         for _ in range(RESAMPLES)]  # budgets resampled within each size
boot = np.array([fit_law(N[i], D[i], L[i], init=params) for i in draws])
inside = {}
print(f'95% intervals from {RESAMPLES:,} resamples')
for j, name in ((3, 'α'), (4, 'β')):
    lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
    inside[name] = [k for k, fit in FITS.items() if lo <= fit[j] <= hi]
    print(f'{name}: {params[j]:.2f} [{lo:.2f}, {hi:.2f}]; ' + ', '.join(
        f'{k} {fit[j]:g}' for k, fit in FITS.items()))
count = {2: 'both fits', 1: 'one fit', 0: 'neither fit'}
if simulated:  # generated from Hoffmann's constants: containment is circular
    print("simulated ladder: generated at Hoffmann's α and β, so no verdict")
else:
    print('published value inside the 95% interval: ' + '; '.join(
        f'{n} {count[len(k)]}' + (f' ({k[0]})' if len(k) == 1 else '')
        for n, k in inside.items()))
```

The bootstrap agrees with the simulation about $\alpha$, whose interval
runs from 0.05 to 2.45, and it is less sure about $\beta$, from 0.18 to
0.99. The last line of the output states that the published exponents lie
inside both intervals. It would be easy to report this as agreement with
Chinchilla, and it would be wrong. The interval for $\alpha$ also contains
0.1 and 2. An interval that contains almost everything confirms nothing:
our ladder is compatible with the published exponents because it is
compatible with nearly any exponents.

#### A Withheld Point <a id="a-withheld-point" name="a-withheld-point"></a>

If the fit cannot tell us its exponents, can it at least predict a loss?
The proper test is a run that the fit has not seen, and the hardest choice
among ours is the corner of the ladder: the reference model at its full
budget, the largest model with the most tokens. We withhold it, fit the
other eleven points with a full search, and predict the twelfth. The
interval comes from the bootstrap resamples that happened not to contain
the point, each with noise of the size of the residual added to its
prediction. It is less clean than the prediction: those refits started
from the fit to all twelve points, and so the interval is not quite blind
to the point that it is meant to cover.

<a id="budgets-withheld" name="budgets-withheld"></a>

```python
%%tab pytorch
d2l.show_ladder_label(fin)
rng = np.random.default_rng(2)
w = int(np.lexsort((D, N))[-1])  # the largest model's largest budget
keep = np.arange(len(L)) != w
p_w = fit_law(N[keep], D[keep], L[keep])  # a full search: no start saw w
pred = law(N[w], D[w], *p_w)
out = [law(N[w], D[w], *p) + rng.normal(0, rms)
       for p, i in zip(boot, draws) if w not in i]
lo, hi = np.percentile(out, [2.5, 97.5])
print(f'predicted {pred:.3f} [{lo:.3f}, {hi:.3f}], measured {L[w]:.3f} '
      f'({len(out)} resamples without it)')
d2l.plot_ladder_fit(fin, lambda n, d: law(n, d, *p_w), w, (pred, lo, hi))
```

The prediction is 3.10 nats, the measurement 3.015, and the interval from
2.96 to 3.25 contains it. So the fit errs by 0.08 nats, on the pessimistic
side, for a run with nearly twice the tokens of any run that it saw. The
same fit could not tell an exponent of 0.1 from an exponent of 2. Both
statements hold at once, and the trade-off between floor, constant and
exponent is the reason. Many combinations of the three describe almost the
same surface over the region of the data. They agree about losses there
and nearby, and they disagree about the constants. A scaling law fitted to
a small ladder is a fair predictor of losses and a poor witness to its own
constants.

We should not make too much of the prediction either. Its interval is
0.14 nats wide on either side, which is the difference between the two
largest sizes of the ladder. And in the plot the fitted curves of the
three larger sizes lie within about a tenth of a nat of each other at the
right edge. The fit expects little from further size, and the withheld run
did better than that. The fit to all twelve points expects no more. We
noted that it misses this very point, and it does so by nearly as much. A
fit that minimizes absolute deviations does not bend toward a single
point, whether it sees the point or not.

#### Plateau Points <a id="plateau-points" name="plateau-points"></a>

One more check concerns the points that may enter a fit at all. Each decay
of the ladder was branched from a state in the stable phase of its run,
where the learning rate was still at its peak. There are eight such states,
two for each size, and the output calls them *plateau points*. It is
tempting to use them: twenty points in place of twelve, at no cost. But a
model whose learning rate has not decayed is not a finished model. In the
reference run the decay alone lowered the loss by about 0.11 nats
([Section 21.2](#sec_lm_reference_model)), nine times the seed spread.

The warning is an old one. Kaplan (2020) read the losses of
their short budgets off the intermediate checkpoints of one long schedule,
and Hoffmann et al. pointed out that such losses are too high and make
data look less useful than it is ([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws)). Later
reanalyses attribute most of the disagreement between the two studies to
other causes, among them whether the embedding was counted and how the
small models were tuned
(Pearce & Song, 2024; Porian et al., 2024). That an
unfinished point is biased is not in dispute. The cell adds the eight
states to the fit.

<a id="budgets-plateau" name="budgets-plateau"></a>

```python
%%tab pytorch
simulated = d2l.show_ladder_label(pts)
plateau = (~pts['finished']).sum()
if simulated:
    print('simulated ladder: no plateau points to add')
else:
    p_all = fit_law(*(pts[c].to_numpy(float) for c in (
        'N', 'tokens', 'val_loss')), init=params)
    shift, sd = np.subtract(p_all[3:], params[3:]), boot[:, 3:].std(0)
    print(f'with {plateau} plateau points: α = {p_all[3]:.2f}, '
          f'β = {p_all[4]:.2f}')
    print(f'shift vs the finished-point fit: Δα = {shift[0]:+.2f} '
          f'({shift[0] / sd[0]:+.1f} bootstrap SDs), Δβ = {shift[1]:+.2f} '
          f'({shift[1] / sd[1]:+.1f} SDs)')
```

With the plateau points $\alpha$ moves from 0.74 to 2.45 and $\beta$ from
0.82 to 0.63. Neither move settles anything. The new $\alpha$ is the upper
end of the bootstrap interval that we computed without the plateau points,
and the new $\beta$ lies well inside its interval. The output counts 2.1
standard deviations for $\alpha$, but for an interval as lopsided as this
one a standard deviation is a poor yardstick. A ladder that cannot name
its exponents cannot show a bias in them either. The case against the
plateau points is the direct one: 0.11 nats between an unfinished model
and a finished one, which is more than twice the residual of the fit. A
point enters a scaling fit as a finished run or not at all.

#### The Lifetime Optimum under the Ladder's Fit <a id="the-lifetime-optimum-under-the-ladder-s-fit" name="the-lifetime-optimum-under-the-ladder-s-fit"></a>

We end where the section began, with the lifetime optimum, now under
constants of our own. The target is the loss that the ladder reached, 3.015
nats. The demands are none, $10^{11}$ and $10^{12}$ tokens, which are large
for a model that read $3 \times 10^9$ tokens in training. Each bootstrap
fit is solved as well, where it can be. A resampled fit whose floor lies
above the target, or whose wall is astronomically far away, has no usable
optimum, and the cell counts the others.

<a id="budgets-ladder-optimum" name="budgets-ladder-optimum"></a>

```python
%%tab pytorch
d2l.show_ladder_label(fin)
target = L[w]  # the loss the ladder reaches: its largest finished point
MAX_LOG = 50  # usable: N_min and D_min between 1 and e^50

def reaches(loss, E, A, B, alpha, beta):  # D_min: N_min, roles swapped
    return (E < loss and min(alpha, beta) > 0
            and 0 < log_n_min(loss, E, A, B, alpha, beta) < MAX_LOG
            and 0 < log_n_min(loss, E, B, A, beta, alpha) < MAX_LOG)

usable = [p for p in boot if reaches(target, *p)]
print(f'{"D_inf":>6} {"N*":>5} {"95% range":>12} {"D*/N*":>6} '
      f'{"95% range":>12}')
for D_inf in (0, 1e11, 1e12):
    N_o, D_o = solve_optimum(target, D_inf, *params)
    sol = np.array([solve_optimum(target, D_inf, *p) for p in usable])
    n_lo, n_hi = np.percentile(sol[:, 0], [2.5, 97.5]) / 1e6
    r_lo, r_hi = np.percentile(sol[:, 1] / sol[:, 0], [2.5, 97.5])
    n_rng = f'[{n_lo:.0f}, {n_hi:.0f}]M'
    r_rng = f'[{d2l.fmt_sig(r_lo)}, {d2l.fmt_sig(r_hi)}]'
    print(f'{d2l.fmt_power(D_inf):>6} {N_o / 1e6:4.0f}M {n_rng:>12} '
          f'{d2l.fmt_sig(D_o / N_o):>6} {r_rng:>12}')
if len(usable) < len(boot):
    print(f'({len(usable)} of {len(boot)} resamples reach the target loss)')
```

Under the fit the optimal model shrinks from 258 to 151 to 123 million
parameters as the demand grows, and the optimal ratio rises from 23 to 100
to 348 tokens per parameter. The direction is as it must be. We showed
above that the optimal size falls with the demand for any positive
exponents, so it does in each of the 946 usable fits. The ladder adds
nothing to this statement and takes nothing away from it. What we wanted
from the ladder is the level, and here the intervals speak plainly. Without
demand the optimal ratio lies between about 5 and 400. At $10^{12}$ tokens
it lies between about 200 and 11,000. Every row spans a factor of more
than forty.

The first row needs a warning. It says that the cheapest route to a loss of
3.015 is a model of 258 million parameters with 23 tokens each, which is
5.9 billion tokens and $9 \times 10^{18}$ FLOPs. The reference run reached
this loss with 138 million parameters and 3.15 billion tokens, for
$2.6 \times 10^{18}$ FLOPs, less than a third of the alleged optimum. In
the loss the fit is not far off, for its residual is 0.05 nats. But the
target lies 0.125 nats above the fitted floor, and 0.05 nats is 40% of that
distance. Close to its floor, a law of this form turns hundredths of a nat
into factors of compute. No verdict on the size of the reference model
follows from this row, and its interval, from 22 to 412 million parameters,
says the same.

What, then, can a small ladder decide? It can check that the form of the
law describes its runs to a few hundredths of a nat, and it can predict the
loss of a run nearby. It cannot name the constants, and so it cannot name
the optimal ratio. For that the runs must span far more than a factor of
five in size. Hoffmann et al. trained more than 400 models over a range of
more than two hundred in size, and two readings of their runs still differ
by a factor of four.

### Summary <a id="summary-6" name="summary-6"></a>

A model is paid for twice, in training and for every token that it
generates. When both bills are counted, the cheapest model that reaches a
given loss is smaller and reads more tokens per parameter than the training
rule prescribes, and the first-order condition
$\alpha\Delta\_N = \beta\Delta\_D\\,(1 + D\_{\textrm{inf}}/3D)$ says by how
much. The minimum is shallow, with a wall on the side of small models, and
the two published sets of constants disagree about its tokens per
parameter by a factor of four. Decoding is bound by memory: in seconds of
our GPU a generated token cost about as much as a training token, not a
third of one, which moved the optimum a further sixth to a fifth toward
small models. Repeated text loses value with every epoch and is never worth
more than about sixteen corpora of fresh text. Fitted to our twelve runs,
the law predicted a withheld loss to 0.08 nats and left its exponents
undetermined: a small ladder can check the form of a scaling law, and it
cannot supply the constants.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_lm_budgets-break-even" name="ex_lm_budgets-break-even"></a>**The break-even demand.** Two finished models reach the same loss, a
   larger one with $(N\_c, D\_c)$ and a smaller one with $(N\_s, D\_s)$, where
   $N\_s \lt  N\_c$ and $N\_sD\_s \gt  N\_cD\_c$.
    1. Show that their lifetime costs [Eq. 21.6.2](#eq_lm_bud_cost) are equal at
       the demand $D\_{\textrm{even}} = 3\\,(N\_sD\_s - N\_cD\_c)/(N\_c - N\_s)$.
    1. Evaluate it for the first and the third row of the table of optima
       and compare with the value in the legend of the plot.
    1. Explain without calculation why the break-even demand of the
       training optimum and the optimum for a demand $D\_{\textrm{inf}}$
       must be smaller than $D\_{\textrm{inf}}$.

1. <a id="ex_lm_budgets-llama" name="ex_lm_budgets-llama"></a>**The demand that justifies a model.** Solve [Eq. 21.6.3](#eq_lm_bud_foc) for
   the demand: a model with $(N, D)$ is lifetime-optimal for its own loss
   at $D\_{\textrm{inf}} = 3D\\,(\alpha\Delta\_N/(\beta\Delta\_D) - 1)$.
    1. Evaluate this for Llama 3 8B, with 8 billion parameters and 15
       trillion tokens, under both sets of constants in `FITS`. How many
       times its training tokens would the model have to generate?
    1. What does the formula return for a model that is larger than the
       training optimum for its loss, and what does that mean?
    1. The two answers of the first part differ by a factor of almost
       three. Relate this to the band between the two fits.

1. <a id="ex_lm_budgets-repeated" name="ex_lm_budgets-repeated"></a>**Budgets under repeated data.** A corpus holds $U$ unique tokens. A
   run reads it for $E \ge 1$ epochs, so it processes $UE$ tokens at
   $6N$ FLOPs each and learns as from the $D'(E)$ fresh
   tokens of [Eq. 21.6.6](#eq_lm_bud_effective).
    1. Repeat the argument that led to [Eq. 21.6.3](#eq_lm_bud_foc) with $E$ in
       place of $D$. Show that the condition becomes
       $\alpha\Delta\_N = \beta\Delta\_D\\,(1 + D\_{\textrm{inf}}/(3UE))\\,\rho(E)$
       with $\rho(E) = UE\\,e^{-(E-1)/R^\ast}/D'(E)$, and that
       $\rho(1) = 1$ and $\rho$ decreases in $E$.
    1. In which direction does $\rho \lt  1$ move the optimal size, and why?
    1. Show that the wall moves to
       $N\_{\min} = (A/(\ell - L\_\infty - B\\,(U(1 + R^\ast))^{-\beta}))^{1/\alpha}$.
       For Hoffmann's constants and $\ell = 2.0$, how many unique tokens
       are needed for the target to be reachable at all?

1. **One point fewer.** Refit the ladder twelve times, each time without
   one of its points, starting each refit with `init=params`.
    1. Which point moves $\alpha$ the most, and which $\beta$? Are they the
       points you expected?
    1. Compare the range of the twelve values of $\alpha$ with its
       bootstrap interval. Why is the leave-one-out range narrower?
    1. $N$ counts all parameters, and the tied embedding holds $Vd$ of
       them, half of the smallest model. Refit with the parameters outside
       the embedding in place of $N$ (the widths and the vocabulary are in
       `d2l.r2_config(size).arch`). How do the floor and $\alpha$ change?
       Which count would you use to extrapolate to a model of several
       billion parameters, and why?
    1. Suppose that you could afford one more run. Use the recovery
       simulation to decide between a fourth budget for the reference
       model and a model of 300 million parameters at one budget: add the
       candidate point to the twelve pairs $(N, D)$, simulate, and compare
       the 90% ranges of $\alpha$.

1. **A premature stop.** Rebind `TOL = dict(maxiter=5000)`, so that
   SciPy's default stopping rules apply, and run the recovery cell again
   without refitting `params`.
    1. How wide are the 90% ranges of the two exponents now? Compare them
       with the ranges in the text.
    1. The simulated ladders are the same as before. Why are the ranges
       narrower, and which of the two results should you believe?
    1. A paper reports a scaling exponent with a narrow bootstrap interval.
       Which details of the fit would you ask for before you believe the
       interval?

1. **The optimum under other prices.** The optimum in GPU-seconds used an
   MFU of 0.55, a serving batch of 32 and $\eta = 0.77$.
    1. Recompute the three ratios of the table for an MFU of 0.3 (rebind
       `train = train._replace(seconds=train.seconds * 0.55 / 0.3)`) and,
       separately, for $\eta = 0.5$. Which of the two matters more, and
       why do they act in opposite directions?
    1. Replace the batch of 32 by 1 and by 128 in `decode_seconds`. Explain
       the direction of the change with the two terms of $t\_{\textrm{mem}}$.
    1. The text states that below about 400 million parameters a batch-1
       step consists mostly of kernels starting. Is this still true of the
       compiled step? Use the second table of the anatomy cell, and say
       what the answer means for the reference model.

1. **Active and total parameters.** In a mixture-of-experts model each
   token passes through a small part of the feed-forward weights, so the
   model has $N\_{\textrm{total}}$ parameters, of which
   $N\_{\textrm{active}}$ take part in the computation for one token.
    1. Which of the two counts enters the training bill, which the
       inference bill in FLOPs, and which the term $Nw$ of the decode
       roofline [Eq. 21.6.4](#eq_lm_bud_roofline) at batch 1 and at batch 128?
    1. Why can the law [Eq. 21.6.1](#eq_lm_bud_law), fitted to dense models, not
       be applied by inserting either count for $N$? Which runs would you
       need in order to fit a law for such models?

1. **A second ladder.** [Five Model Sizes Across Three Data Budgets](17_chapter_transformers-02-scaling-laws.md#subsec_scaling-laws-five-sizes) printed
   the losses of five model sizes at three budgets on WikiText-103, and
   Exercise [Fitting the Chinchilla law to our 15-point grid](17_chapter_transformers-02-scaling-laws.md#ex_scaling-laws-fit-grid) of that section asked for a
   fit.
    1. Fit the fifteen points with `fit_law` and compute bootstrap
       intervals for $\alpha$ and $\beta$ as in this section.
    1. Give three reasons why these exponents cannot be compared with those
       of the ladder, even where the intervals overlap. Consider what each
       of the two fits measured, and how.
