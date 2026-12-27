# Distillation and Reasoning <a id="chap_lm_reasoning" name="chap_lm_reasoning"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Knowledge Distillation](#sec_lm_distillation)
  - [Three Decisions and Two Representatives](#kd-design)
  - [The Chain Rule and a Toy Direction](#kd-directions)
  - [Top-k Logits and Storage](#kd-topk)
  - [The Compute Ledger](#kd-ledger)
  - [What Distillation Transfers: Logits, Features and Samples](#kd-kinds)
  - [Forward KL, the Chain Rule and the Expected Loss](#kd-forward-kl)
  - [Reverse KL, Mode Seeking and the JSD Family](#kd-reverse-jsd)
  - [Temperature, Soft Targets and Logit Scaling](#kd-temperature)
  - [Top-k Compression, Tail Bucketing and Error Bounds](#kd-topk-math)
  - [Distillation Across Tokenizers](#kd-tokenizer)
  - [The Compute Ledger and the Cost of Teachers](#kd-ledger-math)
  - [Data Sources, Teacher Samples and Cache Construction](#kd-data)
  - [Evaluating Distillation: Matched Tokens, Seeds and Claims](#kd-eval)
  - [Offline and Online Distillation; the Relation to RL](#kd-offline-online)
  - [Limits of Distillation: Capacity, Teacher Noise and Evaluation](#kd-limits)
  - [Worked Cases: The Toy, the Top-k and the Ledger](#kd-worked)
  - [Places in the Literature: Distillation's Neighbors](#kd-literature)
  - [Open Questions and Directions](#kd-open)
  - [Practical Choices: Optimizer, Rank, Epochs and Checkpoints](#kd-practice)
  - [What the Notebook Measures](#kd-notebook)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [On-Policy Distillation](#sec_lm_onpolicy_distillation)
  - [The On-Policy Objective](#opd-objective)
  - [Two Estimators and the State-Distribution Term](#opd-estimators)
  - [The DAgger Bound and Compounding Error](#opd-dagger)
  - [Prefixes, Labels and Relatives](#opd-prefix)
  - [The Cost Ledger against RL](#opd-cost)
  - [The Reverse-KL Objective Derived as an MDP](#opd-derivation)
  - [The Dense Reward: Shape, Truncation and Scale](#opd-reward)
  - [Return-to-Go and Discount-Zero Estimators in Detail](#opd-estimators-math)
  - [DAgger, the Soft Teacher and the Error Bounds in Detail](#opd-dagger-detail)
  - [Prefix Mixing, GKD, OPSD and Privileged Teachers](#opd-prefix-detail)
  - [The Cost Ledger: Tokens, FLOPs and Wall-Clock](#opd-cost-detail)
  - [Numerics, Log-Probabilities and the Trainer-Sampler Gap](#opd-numerics)
  - [Evaluating On-Policy Distillation: Splits, Metrics and Claims](#opd-eval)
  - [On-Policy Distillation in the Method Family](#opd-relations)
  - [Worked Cases: The Estimators, the Budget and the Bounds](#opd-worked)
  - [The Practical Protocol: Choosing an Arm and Checking It](#opd-protocol)
  - [Open Problems in On-Policy Distillation](#opd-open)
  - [Checks, Tests and the Toy](#opd-checks)
  - [Variants and Extensions of On-Policy Distillation](#opd-variants)
  - [What the Notebook Measures](#opd-notebook)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Training Reasoning Models](#sec_lm_reasoning_training)
  - [The Staged Pipeline](#reason-pipelines)
  - [What RL from a Base Model Learns](#reason-rl-base)
  - [Rejection-Sampling SFT Is REINFORCE Without a Baseline](#reason-rft)
  - [Prolonged RL, Resets and What Each Stage Changes](#reason-prolonged)
  - [The Staged Pipeline in Detail](#reason-pipelines-detail)
  - [Reasoning Formats and the `<think>` Contract](#reason-format)
  - [The Dynamics of RL from a Base Model](#reason-rl-dynamics)
  - [Rejection-Sampling SFT: Derivation, Variants and Bias](#reason-rft-math)
  - [Matched Compute and the FLOP Grid](#reason-compute)
  - [Evaluation: Seen/Unseen Gaps, pass@k and Seeds](#reason-eval)
  - [Prolonged RL, Entropy Collapse and Reference Resets](#reason-resets)
  - [Trace Data: Teachers, Filtering and Rendering](#reason-data)
  - [Capability versus Sharpening: pass@64 and the Signal](#reason-capability)
  - [Practical Choices and Troubleshooting](#reason-troubleshoot)
  - [The Reasoning Pipeline in Context: Related Methods and Comparisons](#reason-relations)
  - [Worked Cases: Mixed Groups, Resets and the Grid](#reason-worked)
  - [Open Questions: Training Reasoning Models](#reason-open)
  - [Limits of the Section's Evidence](#reason-limits)
  - [A Checklist for a Reasoning Training Run](#reason-checklist)
  - [Reading the Section's Claims](#reason-reading)
  - [What the Notebook Measures](#reason-notebook)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Verifiers and Process Supervision](#sec_lm_verifiers)
  - [Outcome and Process Scorers](#prm-kinds)
  - [Monte Carlo Step Labels](#prm-labels)
  - [Credit Assignment along a Chain](#prm-credit)
  - [Generative Verifiers and Calibration across Generators](#prm-calibration)
  - [Verification as a Decision Problem](#prm-verifier-decision)
  - [Outcome Reward Models in Detail](#prm-orm-detail)
  - [Monte Carlo Label Statistics in Detail](#prm-label-noise)
  - [Aggregating Step Scores](#prm-aggregation)
  - [Training the Process Scorer](#prm-training)
  - [Reranking and the Verifier Cap](#prm-rerank-math)
  - [Generative Verifiers in Detail](#prm-critique)
  - [Calibration across Generators](#prm-crossgen)
  - [Process Supervision beyond Reranking](#prm-search)
  - [Worked Cases: Labels, Aggregation and Reranking](#prm-worked)
  - [Data Engineering and the Protocol](#prm-data-eng)
  - [Limits of the Evidence](#prm-limits)
  - [Open Questions](#prm-open)
  - [Checks and the Toy](#prm-checks)
  - [Scorers, Arms and Ablations](#prm-arms)
  - [Reading the Section's Claims](#prm-reading)
  - [What the Section Establishes](#prm-closing)
  - [What the Notebook Measures](#prm-notebook)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Parallel Test-Time Compute](#sec_lm_parallel_tts)
  - [Answer Classes and Selectors](#tts-methods)
  - [Majority for Independent Samples](#tts-majority)
  - [Correlated Samples and the Beta Model](#tts-correlation)
  - [Coverage, the Verifier Cap and the Frontier](#tts-coverage)
  - [Voting Theory: Binomial Tails, Largest Wrong Class and Ties](#tts-voting-theory)
  - [The Beta-Binomial Model in Detail](#tts-beta-detail)
  - [Sources of Correlation between Samples](#tts-correlation-sources)
  - [Selectors in Detail: From One Sample to the Oracle](#tts-selector-taxonomy)
  - [Imperfect Verifiers and Selection Caps](#tts-verifier-cap-detail)
  - [Costs, Tokens and the Frontier](#tts-cost-frontier)
  - [Coverage, Pass@k and the Power-Law Tail](#tts-coverage-detail)
  - [What the Pools Are Designed to Show](#tts-empirics)
  - [Evaluation Protocol and Statistics in Detail](#tts-eval-protocol)
  - [Worked Cases: Votes, Beta and Coverage by Numbers](#tts-worked)
  - [Related Methods and Contrasts](#tts-relations)
  - [Limits of the Evidence](#tts-limits)
  - [Open Questions: Parallel Test-Time Compute](#tts-open)
  - [A Checklist for a Parallel Sampling Run](#tts-checklist)
  - [What the Section Establishes](#tts-closing)
  - [Votes beyond the Plurality Rule](#tts-vote-variants)
  - [Places in the Literature: Self-Consistency and Test-Time Scaling](#tts-literature)
  - [What the Pools Are Designed to Show, Continued](#tts-design-notes)
  - [An Annotated Example: One Problem through Every Selector](#tts-example)
  - [Notation and Symbols in This Section](#tts-notation)
  - [What the Notebook Measures](#tts-notebook)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Sequential and Adaptive Test-Time Compute](#sec_lm_sequential_tts)
  - [Effort Levels and Budget Forcing](#seq-effort)
  - [Adaptive Allocation by Difficulty](#seq-alloc)
  - [Overthinking and Length Penalties](#seq-overthinking)
  - [Many Samples from a Small Model against One Large Answer](#seq-ladder)
  - [Budget Forcing in Detail](#seq-budget-forcing-math)
  - [Effort Levels and API Mechanics](#seq-effort-api)
  - [Allocation Theory in Detail](#seq-alloc-math)
  - [Policy Fitting, Freezing and the Null Test](#seq-policy-fitting)
  - [Vote-Lead Stopping in Detail](#seq-vote-lead)
  - [Measuring Overthinking](#seq-overthinking-detail)
  - [Length-Penalty Reward Design in Detail](#seq-length-reward-math)
  - [The Size Ladder, FLOPs and Amortization](#seq-ladder-detail)
  - [Evaluation Protocol and Statistics for the Effort Dial](#seq-eval-protocol)
  - [Worked Cases: Allocation, Vote-Lead and Length by Numbers](#seq-worked)
  - [Related Methods and Contrasts](#seq-relations)
  - [Limits of the Evidence](#seq-limits)
  - [Open Questions: Sequential and Adaptive Test-Time Compute](#seq-open)
  - [A Checklist for an Effort-Dial Experiment](#seq-checklist)
  - [What the Section Establishes](#seq-closing)
  - [Notation for This Section](#seq-notation)
  - [An Annotated Example: One Easy and One Hard Problem through the Dial](#seq-example)
  - [Reading the Section's Claims](#seq-reading)
  - [Difficulty Signals and Their Calibration](#seq-signals)
  - [What the Notebook Measures](#seq-notebook)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)

The reader has a 1.7B model that solves the arithmetic family after the reinforcement learning of [Chapter 25](09_rl.md#chap_lm_rl), and a 0.6B model that does not. This chapter moves the capability into the smaller model, and then shows how to buy accuracy at the moment of answering with tokens instead of parameters.

The sections follow the route from distillation to inference-time compute. [Section 26.1](#sec_lm_distillation) asks what a student can learn from the teacher's distribution that samples never show; [Section 26.2](#sec_lm_onpolicy_distillation) scores the student's own samples with the teacher as a dense reward; [Section 26.3](#sec_lm_reasoning_training) compares SFT on traces, RL from a base model and distillation in a reasoning pipeline; [Section 26.4](#sec_lm_verifiers) turns an outcome scorer into a step-level one; [Section 26.5](#sec_lm_parallel_tts) samples many answers and finds where the majority vote saturates; and [Section 26.6](#sec_lm_sequential_tts) sets the reasoning budget with an effort dial or a length penalty. The reward models and the trainer come from [Chapter 25](09_rl.md#chap_lm_rl), and tool calls inside a reasoning trace are [Section 27.3](11_agents.md#sec_lm_agent_loops).

Running examples use Qwen3-0.6B-Base and Qwen3-1.7B-Base as students and Qwen3-1.7B, Qwen3-8B and Qwen3.5-4B as teachers through `d2l.load_hf`: Qwen3-1.7B is the T1 teacher, Qwen3-8B the T2 and T3 teacher, and Qwen3.5-4B in thinking mode generates the traces of [Section 26.3](#sec_lm_reasoning_training). The effort dial of [Section 26.6](#sec_lm_sequential_tts) runs on DeepSeek-V4.1-Flash through the client of [Section 18.7](02_pretrained.md#sec_lm_api), and the judge is the part's Qwen3.8-27B. Every notebook commits its logs, traces and pools to `DATA_HUB` so the analysis cells run without a GPU.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, read Thinking Machines' *On-Policy Distillation*, Lilian Weng's *Why We
Think* and the Hugging Face *search-and-learn* code base. Between them they
cover scoring a student's own samples with a teacher, the map of test-time
compute, and a worked reproduction of verifier-guided search. The chapter has
no notebook of further reading.

**Courses**

- [Stanford CS224N, Winter 2026](https://web.stanford.edu/class/cs224n/) gives two reasoning lectures, [Stanford CS336, Spring 2026](https://cs336.stanford.edu/) gives the assignment on SFT and RL on math behind the verifier experiments, [CMU 11-711, Spring 2026](https://cmu-l3.github.io/anlp-spring2026) covers fine-tuning, distillation and test-time scaling, and [Berkeley CS288, Spring 2026](https://cal-cs288.github.io/sp26) gives the test-time compute and reasoning lecture.

**Distillation**

- Thinking Machines, [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), gives the per-token reverse-KL reward and the cost comparison with RL that [Section 26.2](#sec_lm_onpolicy_distillation) derives.
- The [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) documents the strong-to-weak distillation stages and thinking-budget mechanism of a released family, and [TRL GKD trainer](https://huggingface.co/docs/trl/gkd_trainer) and [verl OPD documentation](https://github.com/verl-project/verl/blob/main/docs/algo/opd.md) are the production counterparts of [Section 26.1](#sec_lm_distillation) and [Section 26.2](#sec_lm_onpolicy_distillation).
- The [RLHF Book](https://rlhfbook.com/) places distillation and reasoning RL next to the objectives of [Chapter 25](09_rl.md#chap_lm_rl).

**Reasoning and test-time compute**

- Lilian Weng, [Why We Think](https://lilianweng.github.io/posts/2025-05-01-thinking/), maps parallel and sequential test-time compute and process and outcome reward models, the vocabulary of [Section 26.4](#sec_lm_verifiers) to [Section 26.6](#sec_lm_sequential_tts).
- Sebastian Raschka, [Reasoning from Scratch](https://github.com/rasbt/reasoning-from-scratch), gives from-scratch inference scaling, self-consistency and GRPO, the code reference for [Section 26.3](#sec_lm_reasoning_training) and the test oracle for the voting code of [Section 26.5](#sec_lm_parallel_tts).
- Jay Alammar, [The Illustrated DeepSeek-R1](https://newsletter.languagemodels.co/p/the-illustrated-deepseek-r1), draws the R1 pipeline, and [Open R1](https://github.com/huggingface/open-r1) gives reproducible SFT and GRPO recipes on `open-r1/OpenR1-Math-220k` for [Section 26.3](#sec_lm_reasoning_training).
- Hugging Face, [Scaling test-time compute with open models](https://huggingface.co/spaces/HuggingFaceH4/blogpost-scaling-test-time-compute), and its code [search-and-learn](https://github.com/huggingface/search-and-learn) (Apache-2.0) are a worked open reproduction of verifier-guided search for [Section 26.4](#sec_lm_verifiers) through [Section 26.6](#sec_lm_sequential_tts).

## Knowledge Distillation <a id="sec_lm_distillation" name="sec_lm_distillation"></a>

In [Chapter 24](08_finetuning.md#chap_lm_finetuning) the reader fine-tuned a 0.6B model on the answers of a 1.7B
model and got a weaker copy of the teacher. A student trained on the teacher's
answers sees one token per position: at each step the target is the single
token the teacher happened to sample. The teacher's distribution at that
position is much richer, holding a probability for every one of the 151,936
entries of the vocabulary, including the alternatives it nearly chose and the
small mass it spread over near-synonyms. One position of one GSM8K solution
makes the gap concrete: the teacher's top five tokens and their probabilities
sit beside the one token that became the training label. The questions of this
section are what those samples never show, and whether it is worth about 300
KB per token to keep what they hide.

### Three Decisions and Two Representatives <a id="kd-design" name="kd-design"></a>

Every distillation method answers three questions. Who generates the prefixes
on which the student is trained — the teacher, a human corpus, or the student
itself? What labels each position — a hard sampled token, the full
distribution over the vocabulary, or a top-k slice of it? And which
divergence between teacher and student is minimized? The first two answers
decide what the student sees; the third decides which mistakes the student is
pushed to make. `d2l.kd_loss` takes the divergence and the temperature; the
parent dataset decides the prefixes and labels.

The two worked representatives sit at opposite corners. Sequence-level
distillation samples complete answers from the teacher and fine-tunes the
student on them as ordinary text, which is SFT with the teacher's samples as
targets: the prefix is the teacher's, the label is a hard token, and the
divergence whose one-sample estimator this realizes is the forward KL. Token-level
distillation instead scores the teacher's distribution at the teacher's own
prefixes and minimizes a divergence between distributions at every position;
the full-vocabulary form is the Rao-Blackwellized version of the same forward
KL, with far less variance at far more storage. The third decision is a choice
among divergences whose behavior is summarized in the table below.

| divergence | behavior | one-sample view | used in |
|---|---|---|---|
| forward KL $D\_{\text{KL}}(P \Vert Q)$ | mass-covering | SFT on teacher samples; logit gradient $q - p$ at κ = 1 | SFT, token-level distillation, GKD |
| reverse KL $D\_{\text{KL}}(Q \Vert P)$ | mode-seeking | score-function gradient on student samples | MiniLLM, on-policy distillation of [Section 26.2](#sec_lm_onpolicy_distillation) |
| generalized JSD, mixing α | interpolates the two | bounded, mass-covering at one limit | GKD |

Temperature here is written κ, not T, since T is the horizon in the
rest of the part. Soft targets with temperature κ are the
distillation objective of
[Knowledge Distillation](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#subsec_mdl-distillation),
restated in one paragraph: divide the logits by κ, take softmaxes for
teacher and student, and minimize the divergence; the gradient carries a
κ² factor, which is why a temperature changes the effective learning
rate of the logits and not only the softness of the targets. The divergences
are not re-derived here; the table records where each is used.

### The Chain Rule and a Toy Direction <a id="kd-directions" name="kd-directions"></a>

Why token-level forward KL on teacher prefixes equals the sequence-level
forward KL is a chain rule. For a teacher P and a student Q over sequences
y,

$$D\_{\text{KL}}(P \Vert Q) = \sum\_t \mathbb{E}\_{y\_{\lt t} \sim P}
\left[D\_{\text{KL}}\left(P(\cdot \mid y\_{\lt t}) \Vert Q(\cdot \mid y\_{\lt t})\right)\right],$$

the expected per-position KL taken under prefixes drawn from the teacher. The
reverse divergence has the same decomposition with the expectation under the
student's prefixes, which is why reverse KL needs samples from the student and
forward KL does not.

A two-symbol vocabulary with sequences of length 2 shows what direction
means. Let the teacher put $P(AA) = 0.7$ and $P(BB) = 0.3$, with zero mass on
$AB$ and $BA$, and let the student be factorized with the same per-position
parameter a at both positions, so $Q(AA) = a^2$,
$Q(AB) = Q(BA) = a(1 - a)$ and $Q(BB) = (1 - a)^2$. The forward KL is minimized
at a = 0.7 — the student's per-position marginal matches the teacher's — and
the forward optimum puts $2 \cdot 0.7 \cdot 0.3 = 0.42$ of its mass on $AB$ and
$BA$, two sequences the teacher never emits. It covers the teacher's mass by
spreading into impossible sequences. The reverse KL is finite only at
$a \in \\{0, 1\\}$, because any interior a puts mass where the teacher has none;
its two values are 0.3567 nats at a = 1 and 1.2040 nats at a = 0, the
two direction numbers of
[Forward and Reverse KL](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-fwd-vs-rev-kl),
reproduced here as a check rather than derived again. The notebook reproduces
the three numbers within $10^{-3}$ and $10^{-4}$.

### Top-k Logits and Storage <a id="kd-topk" name="kd-topk"></a>

Keeping the teacher's whole distribution at every position is expensive. In
bf16, 151,936 entries at 2 bytes each are 303,872 bytes per token, or about
304 GB for a million tokens. A top-32 cache is 32 int32 indices plus 32 fp16
log-probabilities plus one fp16 tail mass: 194 bytes per token, a ratio of
about 1,566 to the full cache. What the smaller cache loses is the question the
section has to answer, and there is a subtlety in how it is compressed.

The tail-bucket representation keeps the top k entries with their
probabilities and groups the remaining vocabulary into one extra cell whose
mass is the rest of the distribution. This is a coarsening of the vocabulary:
several tokens are merged into one cell, and the KL divergence to a coarsening
is a lower bound on the full divergence, monotone in k. Renormalizing the
top-k entries instead — dividing by their sum without the tail cell — is not
a coarsening; it conditions on the top set, and it can over- or under-estimate
the full divergence. A three-token example shows the direction: with
$P = (0.5, 0.3, 0.2)$, $Q = (0.3, 0.5, 0.2)$ and k = 2, the renormalized
loss is $0.25 \ln(5/3) \approx 0.128$ nats against a full KL of
$0.2 \ln(5/3) \approx 0.102$ nats. Alternatively, m sampled tokens per
position give an unbiased estimate of the full divergence with variance $1/m$
times that of one sample. `d2l.topk_compress(logits, k=32)` returns the indices,
probabilities and tail; `d2l.kd_topk_loss` computes the tail-bucket loss, and
the notebook checks that the tail-bucket KL is nondecreasing in k and never
exceeds the full KL, to $10^{-9}$ on a Zipf-like vocabulary of 1,000 entries.

### The Compute Ledger <a id="kd-ledger" name="kd-ledger"></a>

Every comparison in this chapter is made at equal tokens and converted to
FLOPs through one ledger. `d2l.ComputeLedger` counts $2 N\_{\text{ne}}$ FLOPs
per token generated or scored, where $N\_{\text{ne}}$ is the model's
non-embedding parameter count from the scaling-laws chapter, and $6 N\_{\text{ne}}$ FLOPs per token trained, the forward-backward cost of
[Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws).
Attention FLOPs are excluded and the exclusion is stated at every use. The
worked instance: scoring 1,000 teacher tokens on a 1.7B model, with
$N\_{\text{ne}} \approx 1.4 \times 10^9$, costs
$2 \times 1.4 \times 10^9 \times 1{,}000 \approx 2.8 \times 10^{12}$ FLOPs, and
training the 0.6B student on the same 1,000 tokens, with
$N\_{\text{ne}} \approx 0.44 \times 10^9$, costs
$6 \times 0.44 \times 10^9 \times 1{,}000 \approx 2.64 \times 10^{12}$ FLOPs.
Because decode is memory-bound and prefill is compute-bound, every plot with a
token or FLOP axis also reports wall-clock time for the same run, and the text
says when the two orderings disagree. Teacher generation and trace costs are
reported as "amortized" and included in an "all-in" column.

Two boundaries of the white-box method are worth stating once. A teacher behind
an API returns text only, so sequence-level distillation is the only option
there; and mismatched tokenizers forbid logit matching altogether, which the
exercise takes up with a vocabulary-agnostic sorted-probability loss
(`d2l.uld_loss`). A teacher whose tokenizer matches the student's can supply
either samples or distributions; the experiment below asks which is worth its
storage.

### What Distillation Transfers: Logits, Features and Samples <a id="kd-kinds" name="kd-kinds"></a>

Knowledge distillation is the transfer of a teacher model's behaviour to a
smaller student, and the transfer can happen through three kinds of signal.
**Response-based** distillation uses the teacher's output for an input: either
the sampled token sequence or the full distribution over the next token.
**Feature-based** distillation matches intermediate representations — a hidden
layer's activations, an attention map, a similarity matrix — with a projection
when the student's width differs. **Relation-based** distillation matches the
relationships among examples (the teacher's preference ordering or similarity
structure) rather than a per-example label. The chapter's notebooks use the
response-based signals because they need only a forward pass of the teacher
and no architectural pairing; the feature-based forms are named as the
alternative whose cost is an architectural decision (which layer, which
projection, which loss weight) and whose benefit is the denser signal when the
output alone is sparse.

The black-box and white-box distinction is the access the teacher's interface
gives. A teacher behind an API returns text: the student can use the
sequence-level signal (its samples) and any ranking or log-probability the API
exposes, but not the full logit distribution over the vocabulary. A teacher
whose weights and tokenizer are local is a white-box teacher: the student can
score the teacher's distribution at any prefix and use the token-level signals
(top-k logits, full vocabularies, sampled estimates). The chapter's
Qwen3-1.7B teacher is white-box and the Qwen3.5-2B teacher's vocabulary
differs, which is why the younger model's section includes a sequence-level
fallback and a vocabulary-agnostic loss; the API teacher's only signal is the
sample and, when offered, the returned log-probabilities of the sampled
tokens. The teacher's output should be treated as a distribution over the same
tokenization the student will use; when the tokenizers differ, the logit
signal is not directly comparable, and the section's cross-tokenizer
subsection derives the alternatives.

Distillation is also different from RLHF and from ordinary SFT in what the
signal is. SFT on human-written answers is hard-label supervised learning; the
label is a sample from a human's distribution, and the loss is a forward
cross-entropy whose optimum is the human distribution. Sequence-level
distillation on the teacher's samples is SFT with the teacher as the human:
the optimum is the teacher's distribution, and the sampled targets carry that
distribution's noise. Token-level distillation on the teacher's logits is the
same objective with the label distribution supplied exactly rather than
sampled, which is the Rao-Blackwellization of the sequence-level objective:
conditioning on the teacher's prefix, the variance of the label signal falls
and the expectation is unchanged. RL with a reward model is a different
objective with the reward as a scalar at the end of the response;
distillation's signal is a distribution at every position with no scalar
reward. A distillation loss can be written as a per-token KL to the teacher,
which is the same form as an RLHF's KL term with the teacher as the reference
and a zero reward, the link the later subsection makes.

The three decisions of the method's table — who generates the prefixes, what
labels each position, which divergence — are the axes on which the
literature's names sit. *Distillation* very often means the teacher's own
prefixes with full distributions; *sequence-level distillation* means the
teacher's sampled sequences; *data-free* or *generative* distillation samples
prompts and responses from the teacher with no task data; *self-distillation*
makes the teacher and the student the same family (a later checkpoint, a
different temperature, an ensemble's soft targets); *online* distillation
scores with the teacher while the student trains. The chapter's comparison is
at fixed student tokens and fixed prompts, and the axes are named with every
arm so that a result is comparable to the literature's other settings.

The teacher's quality is the ceiling of the student's target. A student's best
fit to a teacher is the teacher's distribution; if the teacher is wrong on a
question, the distillation objective pushes the student toward the teacher's
wrong distribution, and the student's task accuracy can be below SFT on the
human answers. The chapter's notebook includes SFT on human solutions as the
control arm for exactly this reason: the comparison of a distribution arm with
the sample arm at matched tokens is the distillation question, while the
comparison with the human SFT is the teacher-quality question. A stronger
teacher can be a better or a worse signal, and the difference is the teacher's
own accuracy and calibration; the distillation's ceiling is the teacher's, and
the student's capacity is the other ceiling.

### Forward KL, the Chain Rule and the Expected Loss <a id="kd-forward-kl" name="kd-forward-kl"></a>

The forward Kullback-Leibler divergence from a teacher distribution P to a
student Q over the vocabulary at a position is $D\_{\text{KL}}(P \Vert Q) = \sum\_a P(a)\log(P(a)/Q(a))$, which equals the
cross-entropy of Q under P minus the teacher's entropy $H(P)$. The entropy is
a constant of the teacher and the position, so minimizing the forward KL is
minimizing the cross-entropy with soft labels; the gradient with respect to
the student's pre-softmax logit $z\_a$ is $q\_a - p\_a$ at κ = 1: the student's probability
minus the teacher's. The full-vocabulary objective is the sum over positions
and tokens of the per-position divergences with the teacher's prefixes.

The chain rule that makes the token-level loss equal the sequence-level
objective is the decomposition of the sequence KL by the product rule. For
sequences y and the teacher and student distributions over them, $P(y) = \prod\_t P(y\_t \mid y\_{\lt t})$ and
$Q(y) = \prod\_t Q(y\_t \mid y\_{\lt t})$, so the log-ratio telescopes into a sum of per-token log-ratios. Taking
the expectation with respect to P gives $D\_{\text{KL}}(P \Vert Q) = \mathbb{E}\_{y \sim P}[\sum\_t \log P(y\_t\mid y\_{\lt t}) - \log Q(y\_t\mid y\_{\lt t})]$, and pushing the expectation
inside the sum, at position t the prefix is distributed as the teacher's
prefix, so the term is the expected per-position KL $\mathbb{E}\_{y\_{\lt t} \sim P}[D\_{\text{KL}}(P(\cdot\mid y\_{\lt t}) \Vert Q(\cdot\mid y\_{\lt t}))]$. The per-position KL
loss on the teacher's own prefixes with each prefix weighted by the teacher's
likelihood is therefore the sequence KL exactly, and the empirical average
over teacher-sampled prefixes is a Monte Carlo estimate of it.

Two estimates of the same quantity are compared. The **sequence-level**
estimate draws m full sequences from the teacher and evaluates the log-ratio
at those sequences: the estimator is unbiased and its variance is the variance
of the sequence log-ratio, which is a sum of per-token terms and grows with
the sequence length. The **token-level** estimate at the teacher's prefixes
evaluates the per-position KL exactly at every position (the whole vocabulary
is summed) and only the prefixes are sampled; its variance is the variance of
the per-position KL across the teacher's prefixes, which is smaller because
the within-position sum is exact. The Rao-Blackwellization is the difference
between averaging the exact per-position function at sampled prefixes and
averaging a one-sample estimate at sampled full sequences; the former has the
same expectation and lower variance, and its cost is the teacher's forward
pass at the prefix (which the sequence-level method also pays) and the storage
of a distribution per position.

The temperature appears inside the softmax: the teacher's and student's logits
are divided by κ before the softmax and the loss is computed on the scaled
distributions. Scaling the logits by $1/\kappa$ is not a change of the objective's
expectation only; it changes the distribution: the temperature $\kappa > 1$ flattens
the teacher's distribution, exposing the relative probabilities of the
low-probability tokens (the "dark knowledge"), and it changes the gradient
with respect to the student's unscaled logits by the factor $1/\kappa$ from the
softmax's derivative and another $1/\kappa$ from the cross-entropy's derivative with
respect to the scaled logit — the κ² factor of the chapter. The gradient of
the scaled loss with respect to the student's unscaled logits is $(q - p)/\kappa$, and a
common practice multiplies the loss by κ² to restore the gradient's scale,
which is why a temperature changes the effective learning rate of the logits.
The notebook's check compares the gradient with $q - p$ at κ = 1 and the κ² factor
at a small κ against autograd.

The forward KL's mass-covering behavior comes from the expectation over P:
the loss sums over all tokens with the teacher's probabilities, so a token the
teacher assigns probability p but the student assigns a tiny q contributes
$p \log(p/q)$, which is large when p is not tiny and q is tiny; the student is
pushed to give mass to every token the teacher gives mass. If the teacher
assigns mass p to a token the student's factorization cannot represent well
(the toy's impossible-sequences case), the student must place mass there, and
the mass comes from sequences the teacher does not emit. The mode-seeking
reverse KL, by contrast, weights the log-ratio by Q, so it places mass where
the student is, and its cost is coverage.

The full-vocabulary loss's storage is the reason for the top-k compression.
The full forward KL at one position needs the teacher's whole distribution
over the 151,936 vocabulary entries (303,872 bytes per token in bf16); the
storage of a cache of positions is the product of the number of tokens and the
bytes. The top-k and tail-bucket approximations are the next subsection's
subject; the exact forward KL is the reference the approximations bound, and
the chapter's full-vocabulary arm on the T2 host is the reference measurement.

### Reverse KL, Mode Seeking and the JSD Family <a id="kd-reverse-jsd" name="kd-reverse-jsd"></a>

The reverse divergence $D\_{\text{KL}}(Q \Vert P) = \sum\_a Q(a)\log(Q(a)/P(a))$ weights the log-ratio by the student's
probabilities, so a token the student places mass on but the teacher does not
is expensive and a token the teacher has mass on but the student does not is
free. Its optimum is mode-seeking: the student fits a mode of the teacher's
distribution rather than covering all of it. The gradient with respect to the
student's logit is $\partial D\_{\text{KL}}(Q \Vert P)/\partial z\_a = q\_a(\log q\_a - \log p\_a - D)$ in closed form if the student's logits are direct
parameters (with D the divergence's value), or in the score-function form
when the student's distribution is a function of a parameter shared across the
vocabulary; the chapter's `d2l.kd_loss` computes it by autograd through the softmax and
the log-sum, and the score-function form is the one the on-policy distillation
of [Section 26.2](#sec_lm_onpolicy_distillation) uses, since the samples are the student's.

The toy of the earlier subsection is the smallest demonstration. The teacher
puts 0.7 on $AA$ and 0.3 on $BB$; the student with one parameter a puts $a^2$ on
$AA$, $(1-a)^2$ on $BB$ and $a(1-a)$ on $AB$ and $BA$. The forward KL is minimized at a = 0.7
and puts mass 0.42 on the two sequences the teacher never emits. The reverse
KL is infinite at every interior a because the student puts positive mass
on $AB$ and $BA$ where the teacher's probability is zero; the only finite
values are the boundary $a \in \\{0, 1\\}$, where the student's support is contained in the
teacher's: at a = 1 the student puts all mass on $AA$ and the divergence is
$\log(1/0.7) = 0.3567$, at a = 0 the mass on $BB$ gives $\log(1/0.3) = 1.2040$. The reverse-KL optimum picks the
larger mode and matches it; the forward-KL optimum spreads across the modes
and covers the impossible sequences. A student with a mixture parameterization
or a temperature could cover the teacher's two modes without the impossible
sequences; the factorization constraint is what makes the toy's message sharp.

The **generalized Jensen-Shannon divergence** interpolates the two. With
mixing weight $\alpha \in [0, 1]$, the divergence of GKD is $D\_{\text{JSD},\alpha}(P \Vert Q) = \alpha D\_{\text{KL}}(P \Vert M) + (1 - \alpha) D\_{\text{KL}}(Q \Vert M)$ with $M = \alpha P + (1 - \alpha) Q$ (the generalized
JSD). At α = 1 the weighting is on P and the divergence tends to the forward
KL; at α = 0 it tends to the reverse KL; the intermediate values interpolate the
mass-covering and mode-seeking behaviors. The generalized JSD is bounded,
which is a numerical advantage over the unbounded KL when the student's
support misses the teacher's. The gradient with respect to the student's
logits can be computed by autograd through the mixture; the notebook's check
divides the loss by α at α = 10⁻³ to recover the forward KL within 1% and at $1 - 10^{-3}$
to recover the reverse within 1%. The chapter's arms include JSD with α = 0.5; the
choice of the mixing is the objective's design choice, not a consequence of
the derivation.

The divergence's direction is the same direction the RLHF KL penalty of [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo)
discusses. The forward KL is what an SFT on teacher samples realizes in
expectation; the reverse KL is a mode-seeking regularizer whose gradients need
the student's own samples; a loss written with the teacher's logits as the
target (the logit-matching loss of the white-box method) can implement either
direction depending on which distribution is the expectation's. The chapter's
table records the direction of each method's divergence because a naming
convention ("KL distillation") often hides which direction a library's `kl_div`
call computes; the notebook's check of `F.kl_div` argument order is the practical
guard.

### Temperature, Soft Targets and Logit Scaling <a id="kd-temperature" name="kd-temperature"></a>

Soft targets are the teacher's logits at a temperature κ: $p\_\kappa(a) = \mathrm{softmax}(z^{\text{teacher}}/\kappa)\_a$. The partition
function $Z = \sum\_a e^{z\_a/\kappa}$ depends on κ; at κ = 1 the target is the teacher's ordinary
distribution; at $\kappa > 1$ the distribution is flatter, the relative ordering of the
top tokens is preserved but the tail's probabilities rise; at $\kappa < 1$ the
distribution is sharper. The dark knowledge is in the tail: a teacher that
puts 0.6 on the correct token and 0.01 on a near-synonym at κ = 1 puts more
relative mass on the synonym at κ large enough, and the student sees the
teacher's similarity structure among the tokens. The temperature is thus a
target-shaping parameter, and the effective choice is a sweep, not a
derivation.

The gradient's temperature factor is worth deriving for the logit-matching
form. Let the student's logits be $z^s$, the scaled student logits $z^s/\kappa$ and the
cross-entropy of the scaled student against the scaled teacher be $H(p\_\kappa, q\_\kappa) = -\sum\_a p\_\kappa(a)\log q\_\kappa(a)$. The
derivative with respect to $z^s\_a$ is $(q\_\kappa(a) - p\_\kappa(a))/\kappa$; multiplying the loss by κ² (the common
form when the loss is reported as the KL in nats, since the softmax
normalizer's κ contributes the second factor) gives $\kappa (q\_\kappa - p\_\kappa)$, which equals $(q - p)$ at
κ = 1 and scales the gradient's magnitude by κ at larger temperatures. The
κ² factor is what the chapter's summary says: a temperature changes the
effective learning rate of the logits, and a run that raises κ without
rescaling the loss or the learning rate is a run with a different step size.
The notebook's check measures the gradient's norm against the κ factor.

The teacher's entropy under temperature changes with κ: $H(p\_\kappa) = -\sum p\_\kappa\log p\_\kappa$ rises with κ,
and the cross-entropy's decomposition $H(p\_\kappa, q\_\kappa) = H(p\_\kappa) + D\_{\text{KL}}(p\_\kappa \Vert q\_\kappa)$ puts the teacher's entropy as a
constant; the student's fit's gradient depends only on the divergence's part,
and the gradient's scale is the temperature factor. The temperature's sweeps
can also move the target's argmax's support (at κ small the target is nearly
one-hot and the distillation is SFT-like; at κ large the target is
near-uniform and the signal is weak). The teacher's temperature and the
sampling temperature of the sequence-level arm are different knobs: the
sampling temperature selects the samples' diversity, the distillation
temperature shapes the distribution the student fits.

The logits' scaling also matters for the mixed-precision numerics. The
teacher's logits stored in bf16 have a relative error; the softmax of $z/\kappa$ at
small κ amplifies the differences and at large κ compresses them. The
top-k cache's log-probabilities are stored after the softmax at a stated
κ; a loss computed at a different κ must recompute the softmax from the
stored logits or rescale the stored log-probabilities (the latter is
approximate). The chapter's cache stores the top-k logits (not only the
probabilities) so that the temperature sweep can recompute the target; the
notebook's storage accounting charges the logits' bytes, and the top-k table
gives both the probability and the logit fields.

### Top-k Compression, Tail Bucketing and Error Bounds <a id="kd-topk-math" name="kd-topk-math"></a>

The full-vocabulary distribution at every position is the storage bottleneck,
and the top-k representation's error analysis is the section's practical
core. With the teacher's distribution P over V tokens, the **tail-bucket**
representation keeps the top k probabilities $p\_1, \ldots, p\_k$ and a tail cell $p\_{\text{tail}} = 1 - \sum\_{i \le k} p\_i$, and
defines the coarsened distribution $\tilde P$ by merging the tail tokens into one
cell. The coarsening's divergence from the student Q is $\tilde D\_k = \sum\_{i \le k} p\_i \log(p\_i/q\_i) + p\_{\text{tail}}\log(p\_{\text{tail}}/q\_{\text{tail}})$ where $q\_{\text{tail}} = 1 - \sum\_{i \le k} q\_i$ is the
student's tail mass; the full divergence is $\tilde D\_k$ plus the within-tail
contribution, which is nonnegative by Jensen's inequality — the
coarse-graining of a distribution inside the KL is a conditional-expectation
argument. Hence $\tilde D\_k \le D\_{\text{KL}}(P\Vert Q)$ for every k, and the tail-bucket loss is a lower bound
of the full loss; its monotonicity in k follows from the same
data-processing inequality as the tail is split. The lower bound does not mean
the top-k loss is a good training objective at every k: the tail's mass
is aggregated into one cell and the student's gradient is toward the
aggregated tail, not the individual tokens; the monotone bound says the
approximation approaches the full loss as k grows.

Renormalizing the top-k entries is a different operation. Define $\hat P\_k(i) = p\_i / \sum\_{j \le k} p\_j$ for $i \le k$
and zero for the tail; $\hat Q\_k$ similarly. The renormalized KL $\hat D\_k = \sum\_{i \le k} \hat p\_i \log(\hat p\_i/\hat q\_i)$ is a divergence
between conditional distributions given the top set, not between the full
distributions; it can be larger or smaller than the full KL. The three-token
example in the chapter: $P = (0.5, 0.3, 0.2)$, $Q = (0.3, 0.5, 0.2)$, k = 2; the full KL is $0.5\log(5/3) + 0.3\log(3/5) = 0.2\log(5/3) \approx 0.102$ nats; the
renormalized top-2 distributions are $\hat P = (0.625, 0.375)$, $\hat Q = (0.375, 0.625)$, and $\hat D\_2 = 0.25\log(5/3) \approx 0.128$ nats, above the full
KL. A training objective that uses the renormalized form over-penalizes the
top-set mismatch relative to the full loss and ignores the tail entirely; the
tail-bucket form at least accounts for the tail's total mass.

The storage arithmetic follows from the representation. A full bf16
distribution is $2V$ bytes per token: for $V = 151,936$, $303,872$ bytes per token, about 304
GB per million tokens. The top-32 cache's layout in the chapter is 32 int32
indices (128 bytes), 32 fp16 log-probabilities (64 bytes) and one fp16 tail
mass (2 bytes), 194 bytes per token; the ratio to the full cache is about
1,566. The top-k's accuracy curve against the fraction of the full KL
captured is the `fig_lm_kd_topk` figure's data; the curve is measured on the committed
cache, and the error's bound is the monotone one above. The sampling
alternative — m sampled tokens per position to estimate the full divergence
— costs the samples' storage (indices plus a flag) and its variance is $1/m$
times one sample's; the notebook's checks compare the sampled estimate's
variance with the full.

The cache is built once per prompt set and reused by every arm, which makes
the teacher's forward cost a shared cost. The cache's construction requires
the teacher's logits at each position; the teacher's forward pass is 2 N_ne
per token (the ledger's 2 N_ne FLOPs); the storage is the 194 bytes per token;
the cache's integrity (indices sorted, tail mass nonnegative, the top probs
sum ≤ 1) is checked on load. The chapter's top-k arm uses k = 32 as the default
because the curve's captured fraction is high at that k on the committed
cache; the chapter's claims about the distribution arms are on the top-32
cache unless the full-vocabulary T2 arm is noted. The cache's compression also
permits the full-vocabulary arm's memory to be avoided on the T1 host.

The tail-bucket loss's implementation sums the top-k terms and the one tail
term; the student's tail mass is $1 - \sum\_{i \le k} q\_i$, which for a softmax student is computed
from the same logits; the gradient flows to the top-k tokens and to the
tail's aggregate. A top-k token list that is not sorted by the teacher's
probability still works, but the tail cell's definition must be consistent
between the cache and the loss; the notebook's checks assert the probability
sum and the index uniqueness. The "top-k logits" of the cache are stored in
fp16; the log-softmax recomputation at a different temperature uses them; the
rounding error of the fp16 probabilities is part of the cache's fidelity and
is bounded by the 194-byte layout's representation.

### Distillation Across Tokenizers <a id="kd-tokenizer" name="kd-tokenizer"></a>

A teacher and a student with different tokenizers do not share a vocabulary;
the teacher's probability over its token $t\_j$ is a probability over a string,
and the student's probability over its token $s\_i$ is over another string. The
token-level logit-matching loss is not defined across the two: the teacher's
distribution's coordinates and the student's coordinates are different sets.
The chapter's cross-tokenizer case is the Qwen3.5-2B teacher's vocabulary
against the Qwen3-0.6B student's; the figure `fig_lm_kd_tokenizer` reports the fraction of Qwen3
vocabulary strings present in the Qwen3.5 vocabulary, which is high but not
one, and the missing strings are exactly the tokens for which the mapping is
not exact.

Three approximate losses are available. The **sorted-probability loss** (ULD)
sorts the top-k probabilities of each distribution by magnitude and compares
the sorted lists with a loss; it ignores which string each probability belongs
to, so it is vocabulary-agnostic only in the sense of comparing the shapes of
the distributions. The **string-level coarsening** maps both vocabularies to a
shared string space (the byte strings; the subwords of a common
character-level segmentation) and compares the distributions over the shared
units; the coarsening must be consistent (the same string's mass summed) and
the KL is then a lower bound on the full string distribution's. The
**sequence-level** method is tokenizer-agnostic by construction: the teacher's
samples are text, the student is trained on the text; the sample's
tokenization is the student's, and the teacher's internal distribution is not
used. The chapter's ULD arm is the exercise; the sequence-level fallback is
the main comparison and is the only option for an API teacher.

The vocabulary-agnostic loss's trade is the same as the top-k's: the
sorted-probability lists ignore the identity of the tokens, so two
distributions with the same shape but different content are matched, and the
loss can be minimized by a student that learns the teacher's confidence
profile without the teacher's content. The string-level coarsening is more
faithful but requires a mapping and the capacity of the shared space; the
sequence-level method is faithful to the sample's text and loses the dark
knowledge. The notebook's cross-tokenizer exercise reports accuracy, cost and
the coverage fraction; the chapter's claim about the cross-tokenizer
comparison is not asserted, since the shared-vocabulary arms are the main
evidence.

The tokenizer's byte-level boundary is a separate detail. Qwen3's and
Qwen3.5's tokenizers are both byte-pair; a token from one can contain the
bytes of the other's boundary, and the string-level mapping must use byte
strings and not decoded text for the mapping to be exact. The rendering also
differs (the chat template of the student versus the teacher's template): a
teacher's samples rendered with the teacher's template are not the same text
as the student's rendering, which is why the chapter's sequence-level arm
re-renders the teacher's text with the student's template and checks the first
20 tokens' agreement. The template difference is the same prefix-stability
issue as in [Section 27.1](11_agents.md#sec_lm_tool_calling), applied here to the teacher's samples.

### The Compute Ledger and the Cost of Teachers <a id="kd-ledger-math" name="kd-ledger-math"></a>

The compute ledger charges a forward token $2 N\_{\text{ne}}$ FLOPs and a trained token $6 N\_{\text{ne}}$
FLOPs, where $N\_{\text{ne}}$ is the model's non-embedding parameter count. The forward
cost's 2 is one multiply and one add per parameter per token; the trained
cost's 6 is the forward's 2 plus the backward's 4 (two for the input
gradient and two for the weight gradient); the embedding and head parameters
are excluded because their cost is a lookup and a single matrix product that
the scaling chapter's formula treats separately, and attention's pairwise
FLOPs are excluded and the exclusion stated. The ledger is approximate but it
makes the arms' costs comparable: scoring a teacher's logits costs a forward
pass; training the student costs a forward and backward; generating a
teacher's or student's samples costs a decode pass per token whose FLOPs are
the forward's $2 N\_{\text{ne}}$ but whose wall-clock is memory-bound and much slower than
the prefill.

The worked numbers show the balance. Scoring 1,000 tokens on the teacher's
$N\_{\text{ne}} \approx 1.4 \times 10^9$: $2 \cdot 1.4 \cdot 10^9 \cdot 1{,}000 = 2.8 \times 10^{12}$ FLOPs; training the 0.6B student on the same 1,000 tokens with $N\_{\text{ne}} \approx 0.44 \times 10^9$:
$6 \cdot 0.44 \cdot 10^9 \cdot 1{,}000 = 2.64 \times 10^{12}$ FLOPs. The teacher's scoring and the student's training are of the same
order for these sizes; a larger teacher or a smaller student shifts the
balance. The sequence-level distillation's teacher sampling is a decode cost
whose FLOPs per token are $2 N\_{\text{ne}}$ but whose wall-clock may exceed the student's
entire training step per token because of the sequential decode; the chapter's
rule that a token or FLOP axis is accompanied by wall-clock time is what
catches that. The top-k cache's construction is a one-time teacher's scoring
cost amortized over the arms that use the cache; the ledger's "student tokens"
column and its "all-in" column differ by the teacher's amortized cost.

The cost's decomposition across the arms: SFT on the human solutions costs the
student's 6 N_ne per token and no teacher; SFT on the teacher's samples costs
the teacher's sampling (2 N_ne per generated token, memory-bound) plus the
student's 6 N_ne per token; forward KL on the top-32 cache costs the cache's
amortized teacher forward plus the student's 6 N_ne (plus the cache's loss
computation, negligible); reverse KL costs the teacher's forward plus the
student's 6 N_ne if it is computed on teacher prefixes (the two directions at
the same prefixes have the same forward cost); the JSD's mixture adds the
same. The full-vocabulary arm's loss computation is a little more than the
top-k's, and its storage is the 304 GB per million tokens which is why it
runs only on the T2 host. The "all-in" cost including the teacher's generation
is what a practitioner uses to compare distillation with training from the
human data; the "student-only" cost is the algorithm comparison at fixed
targets.

The wall-clock versus FLOPs difference is the decode's memory-bound behavior.
The teacher's generation of a million tokens at batch one is a million
sequential decodes, each reading the model's weights; the ledger's $2 N\_{\text{ne}}$ per
token counts the FLOPs but the time is the bytes over the bandwidth. The
top-k scoring of the same million tokens is a prefill (batch, tokens) which
is compute-bound and much faster per token; the cache's construction is
therefore far cheaper in wall-clock than the teacher's sampling of the same
tokens. The chapter's claims do not compare the two on FLOPs alone; the
wall-clock column is beside the FLOP axis. The ledger's `d2l.ComputeLedger` counts tokens and
FLOPs, and the notebooks append the measured wall-clock from the phase timer.

The memory cost is the second axis the ledger should be read with. The cache's
194 bytes per token for the top-32 is the storage; a million tokens of cache
is 194 MB; the full cache is 304 GB (not feasible on a single host); the
teacher's weights (3.4 GB bf16 for 1.7B) are loaded only in the scoring and
evaluation cells, which is the chapter's memory plan. The student's training
memory is the LoRA run's, the 0.6B model's weights plus activations; the
distillation loss's tensors are per-position distributions of the top-k
size, not the full vocabulary. The ledger's storage column reports the cache's
bytes and the run's peak memory; a distillation's memory is not its FLOPs.

### Data Sources, Teacher Samples and Cache Construction <a id="kd-data" name="kd-data"></a>

The prompt set is the distillation's data, and its choice is a design
decision. The notebook uses 2,000 GSM8K-train prompts plus 1,000 generated `chain`
prompts, trained for two epochs over the same sample file so that every arm
sees identical student tokens. The prompts are the inputs on which the
teacher's distributions are scored and on which the student is trained; the
teacher's samples are the sequence-level arm's targets; the human solutions
are the SFT-gold arm's targets. The mix of real GSM8K prompts and generated
chain prompts is the coverage of the prompt distribution; the generated
prompts are written to add template diversity, and the split by source is the
same as the chapter's other data splits.

The teacher's sampling parameters are part of the sample arm's distribution.
The notebook's teacher samples at temperature 0.7, top-p 0.8 and top-k 20;
the samples are the teacher's mode-ish outputs with some diversity, and the
student's sequence-level arm fits those. A different sampling temperature
changes the sequence-level arm's targets (a lower temperature makes the
samples closer to the teacher's mode, a higher one broadens them) and the
comparison with the distribution arms. The exercise's temperature sweep is the
measurement; the chapter's claim compares the arms at the stated parameters
and says so. The teacher's sampling of the sequence-level arm is a decode
cost, the 2 N_ne per token with the memory-bound wall-clock, and the sample
count is the data.

The cache's construction is one teacher forward pass per prompt position. The
teacher's logits at every position are computed in the scoring cell, the
top-k entries' indices and log-probabilities and the tail mass are stored,
and the cache is written per prompt set. The cache's reproducibility requires
the teacher's revision, its tokenizer's revision and the prompt rendering to
be pinned; the notebook's check that the first 20 tokens of the teacher's and
student's renderings agree is the guard against the template mismatch (Qwen3's
non-thinking template inserts an empty `<think></think>` block that `d2l.CHATML_V1` does not). The
teacher's samples are stored as text and re-rendered by the student's
template; the cache's positions are the student's token positions, and the
teacher's scoring must be computed at the same tokens. The tokenization
equality is the cache's validity condition, and the check is before any arm
trains.

The cache's format is a data structure with integrity checks. The top-k
indices are int32 and sorted or unique, the probabilities are fp16 and sum to
at most one, the tail mass is the remainder; the notebook's load asserts the
shapes, the index uniqueness and the mass bounds. The logits are stored (not
only the probabilities) so that a temperature sweep can recompute the scaled
softmax; the storage accounting counts both fields. The cache is a dataset
artifact with its licence and revision in the manifest, as the chapter's other
datasets are; the prompt set's licence (GSM8K's MIT-like terms and the
generated prompts' book authorship) is recorded. The cache's re-use by the
arms is what makes the teacher's forward cost a shared amortized cost.

The data's leakage and coverage are checked as the chapter's other splits. The
GSM8K test set is the evaluation, the train prompts are the prompts; the 1,000
generated chain prompts are a coverage addition and their evaluation is on the
test sets, not the generated set. The decontamination by the hashed n-grams
of [Section 24.3](08_finetuning.md#sec_lm_instruction_data) is the tool if the prompt set might overlap the test; the notebook's
flags state the public test usage. The templates' split into the
unseen-template test (`test_unseen_templates`) and the harder test (`test_harder`) is the generalization of
the same pattern: the gallery's templates are the training, the unseen
templates are the test.

### Evaluating Distillation: Matched Tokens, Seeds and Claims <a id="kd-eval" name="kd-eval"></a>

The comparison's fairness condition is matched student tokens. Every arm sees
the same prompts, the same number of student tokens and the same optimization
(the AdamW's constant rate after warm-up, chosen once on the SFT-gold arm and
reused). The arms' only differences are the labels and the divergence: SFT on
human solutions, SFT on teacher samples, forward KL, reverse KL and JSD on the
top-32 cache, with the full-vocabulary forward KL on the T2 host. A comparison
at matched tokens is a comparison of the signals; a comparison at matched
GPU-hours would include the teacher's cost and is reported only in the all-in
column. The chapter's claim is at matched student tokens and the all-in FLOPs
are beside it.

The evaluation's metric set has several axes because a distillation's quality
is multi-dimensional. **Accuracy** on GSM8K test is the in-distribution
outcome, greedy decoding on the 1,319 items, flagged public. The
**unseen-template** and **harder** tests are the generalization's
generalization: the accuracy on templates that the training did not have and
on problems that are harder. The **teacher-forced held-out loss** is the fit
to the held-out text's next token, a dense measure; the **reverse KL on
student samples** is the mode-seeking measure of the student's own
distribution's distance from the teacher's; **pass@8** is the sampling-based
accuracy. The **compute ledger** and the wall-clock are the cost. The
chapter's figure plots the accuracy against the all-in FLOPs per arm; the
multiple metrics are the reason a single accuracy could hide a small student's
mode collapse or a loss improvement that does not translate into answers.

The statistical protocol uses three seeds and the paired interval. The seeds
are the training seeds of the student's LoRA and data order; the same three
seeds run for every arm. A distribution arm beats the sample arm only if the
paired interval of the accuracy difference excludes zero and the seed ranges
do not overlap; the ranking among the divergences is reported as "not
resolved" unless the same test passes. A single seed's difference is not a
claim; the three seeds give the between-seed spread. The intervals on the
accuracy are paired over the same 1,319 test items; the template and harder
tests are the 500-item sets. The claim's wording in the summary

The confounders the design controls are the teacher's quality and the
student's capacity. The SFT-gold arm is the human-label control; if a
distillation arm is below the gold SFT with the same student, the teacher's
ceiling or the student's capacity is the reason and the distribution's dark
knowledge did not compensate. The student is the same Qwen3-0.6B-Base with the
same rank-64 LoRA in every arm; the rank and the learning rate are the same,
and the learning rate is chosen on the gold arm. The teacher is the same
Qwen3-1.7B in every distribution arm; the API teacher's comparison is the
exercise's. The pre-registered comparisons are the distribution arm against
the sample arm and the divergences' ranking; the exploratory ones are the
template and harder tests' patterns.

The T1/T2 split is part of the protocol. The T1 configuration is the whole
notebook on the cached teacher: the five arms on the top-32 cache with three
seeds; the T2 host adds only the full-vocabulary arm. The cache is built once
at T2 and committed, so the T1 run reads it rather than scoring the teacher;
the teacher is loaded only in the scoring and evaluation cells. The teacher's
memory (3.4 GB bf16) and the student's (the LoRA run's) are separate cells'
peaks; the notebook's ledger reports each. The repeated runs' seed noise and
the reproducibility of the cached teacher's revs are the manifest's fields.

### Offline and Online Distillation; the Relation to RL <a id="kd-offline-online" name="kd-offline-online"></a>

**Offline** distillation scores the teacher's distributions once and trains
the student on the cache; the teacher's distribution is fixed, and the
student's optimization is a supervised fit. **Online** distillation scores the
teacher while the student trains, with the prefixes drawn from the current
student (the on-policy form of [Section 26.2](#sec_lm_onpolicy_distillation)) or from the teacher (the fixed form this
section's notebooks do). The distinction matters because the prefix
distribution decides the objective's expectation: the forward KL's
decomposition is an expectation under the teacher's prefixes, so the teacher's
prefixes make the per-token loss the exact sequence KL; the student's prefixes
are the reverse-KL/on-policy side. The section's notebooks use the teacher's
prefixes, which is the offline/distillation prefix convention; the on-policy
section takes the student's own prefixes and the DAgger argument.

Distillation is also a KL-regularized objective with the teacher as the
reference and a zero reward. The RLHF's objective of [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo) is $\max\_\pi \mathbb{E}[r] - \beta D\_{\text{KL}}(\pi \Vert \pi\_{\text{ref}})$; set r = 0 and
$\pi\_{\text{ref}} = P$ (the teacher): the objective is $-\beta D\_{\text{KL}}(\pi \Vert P)$, whose optimum is the teacher's
distribution. Distillation's forward KL is the divergence with the teacher's
expectation; the RLHF KL term is the reverse direction (the policy's
expectation). The two are the same regularizer with a different direction and
a different data; this is why the on-policy distillation of the next section
can be written as an RL with a dense reward $\log P(y\_t \mid h\_t)$ and no critic. The chapter's
table in the next section compares the two.

The **GKD** mixing of the teacher's and student's prefixes is the
interpolation. With probability λ the prefix is the teacher's and the loss
is the forward KL at that prefix; with probability $1 - \lambda$ the prefix is the
student's and the loss is the forward KL (or reverse) at the student's prefix.
The paper's scheduling of λ from teacher to student is the curriculum: begin
on the teacher's prefixes (the reliable grading) and move toward the student's
(the on-policy correction); the mixing's choice is the objective's design, and
the chapter's table lists the prefix/label/divergence combinations. The
section's own on-policy method is the λ = 0 endpoint with the reverse
divergence; the sequence-level GKD with teacher prefixes and the forward KL is
this section's.

The **sequence-level distillation** is the black-box form of the same family:
the teacher's samples are the prefixes and the hard labels are the sampled
tokens; its one-sample estimator of the forward KL's expectation is the SFT on
samples. Its relationship to the token-level forward KL is the Monte Carlo's
to the Rao-Blackwellized estimate: same expectation, more variance, less
storage. The chapter's sample arm beats or loses to the distribution arm
depending on the data and the temperature; the notebook's claim is only the
comparison at matched tokens. The offline/online distinction then reappears in
the evaluation: the sample arm's teacher samples are offline (generated once),
and the on-policy arm's samples are online (the student's current policy); the
section's on-policy section owns the online case.

### Limits of Distillation: Capacity, Teacher Noise and Evaluation <a id="kd-limits" name="kd-limits"></a>

The student's capacity is the first ceiling. The target is the teacher's
distribution; the student's fit to it is limited by the student's parameter
count and its architecture's ability to represent the teacher's function. A
tiny student's distillation's accuracy can be far below the teacher's; the gap
is the capacity, not the signal. The chapter's notebooks use a 0.6B student
for a 1.7B teacher's signal; the student's LoRA rank 64 on all linear layers
is the capacity's tuning. A larger student's improvement from the distillation
is larger, and a distillation's scaling is a separate research area; the
chapter's ledger makes the comparison at fixed student tokens, and the
student's size is fixed.

The teacher's errors are the second ceiling. The teacher's distribution is not
the truth; the student's best fit is the teacher, and the teacher's wrong
answers become the student's targets. The chapter's SFT-gold arm is the
control: if a distillation arm is below the gold SFT, the teacher's quality
(or the student's capacity's interaction) is the reason. The teacher's
calibration matters as well: a teacher that is confident on wrong answers
gives a sharp wrong target; the temperature's flattening is a mitigation that
reduces the confidence, not the error's direction. The ensemble of teachers or
a filtered teacher's data is the direction the exercise leaves open.

The data's coverage is the third limit. The teacher's distribution is
available only on the prompts the cache covers; the student's behavior on
prompts outside the cache is whatever generalization it has. The 2,000 GSM8K
prompts plus the 1,000 generated chain prompts are the coverage; the `test_unseen_templates` and
`test_harder` sets measure the generalization's generalization. A distillation with
narrow prompts produces a student with narrow coverage; the sequence-level
arm's teacher samples are also on the same prompts. The data's decontamination
and the test's public-flag are the reporting's part.

The evaluation's limits are the fourth. The accuracy on a public test set can
be memorized; the teacher-forced loss is dense but not the generation's; the
reverse KL on student samples is a noisy Monte Carlo estimate; the pass@8 is a
sampling measure; the all-in FLOPs is an accounting convention that excludes
attention and embeddings. Each of these is a field of the report, and a claim
from one without the others is a narrow claim. The chapter's claim rule uses
the paired interval and the seeds; the ranking's "not resolved" is an honest
outcome.

The method's failure modes are the last limit. A distillation can **collapse**
to the teacher's mode (reverse KL's mode-seeking on the student's samples, in
the on-policy form) or **spread** over the teacher's impossible sequences
(forward KL's mass-covering on the factorization's constraint), the toy's two
failure modes. A distillation can **overfit the cache's prompts**; a
**temperature** chosen on the validation set and reused on the test; a
**teacher's template** mismatched; a **tokenizer's mismatch** silently mapping
the wrong strings. The notebook's checks (the template's first-20 tokens, the
cache's integrity, the toy's three numbers, the F.kl_div order) are the guards
against the failure modes that produce a plausible but wrong number.

### Worked Cases: The Toy, the Top-k and the Ledger <a id="kd-worked" name="kd-worked"></a>

The toy's three numbers are the section's smallest carries. The teacher $P(AA) = 0.7$,
$P(BB) = 0.3$; the student's factorized parameter a: $Q(AA) = a^2$, $Q(AB) = Q(BA) = a(1-a)$, $Q(BB) = (1-a)^2$. The forward KL
$D\_{\text{KL}}(P \Vert Q) = 0.7\log(0.7/a^2) + 0.3\log(0.3/(1-a)^2) = 0.7\log 0.7 + 0.3\log 0.3 - 1.4\log a - 0.6\log(1-a)$, whose derivative in a is $-1.4/a + 0.6/(1-a) = 0 \Rightarrow 0.6a = 1.4(1-a) \Rightarrow a = 1.4/2.0 = 0.7$. At a = 0.7, $Q(AB) = Q(BA) = 0.7 \cdot 0.3 = 0.21$, so the student's mass on
the two impossible sequences is 0.42. The reverse KL: Q's mass on $AB$ or
$BA$ is positive for any $a \in (0, 1)$ while P's is zero, so the divergence is $+\infty$
there; at a = 1 it is $\log(1/0.7) = 0.3567$ nats, at a = 0 it is $\log(1/0.3) = 1.2040$ nats. The check compares
the numbers within $10^{-3}$ and $10^{-4}$.

The top-k's three numbers are the section's smallest divergence check. With
$P = (0.5, 0.3, 0.2)$, $Q = (0.3, 0.5, 0.2)$: the full KL is $0.5\log(5/3) + 0.3\log(3/5) = 0.2\log(5/3) = 0.1022$ nats; the tail-bucket at k = 2 has P's top two
normalized to $(0.625, 0.375)$ and tail 0.2, Q's top two $(0.375, 0.625)$ with tail 0.2; the
renormalized top-2 KL is $0.625\log(5/3) + 0.375\log(3/5) = 0.25\log(5/3) = 0.1277$ nats; the tail-bucket's KL is $\sum\_{i \le 2} p\_i \log(p\_i/q\_i) + 0.2\log(0.2/0.2) = 0.5\log(5/3) + 0.3\log(3/5) = 0.2\log(5/3) = 0.1022$ nats — equal
to the full KL here because the tails match. The example's lesson is that the
renormalized form's 0.1277 exceeds the full 0.1022, while the tail-bucket
equals it when the tail masses agree; in general the tail-bucket is a lower
bound.

The ledger's three numbers: the teacher's scoring of 1,000 tokens $2 \cdot 1.4 \cdot 10^9 \cdot 1{,}000 = 2.8 \cdot 10^{12}$ FLOPs;
the student's training on 1,000 tokens $6 \cdot 0.44 \cdot 10^9 \cdot 1{,}000 = 2.64 \cdot 10^{12}$ FLOPs; the cache's storage at 194
bytes per token is 194 KB for 1,000 tokens, against $303{,}872 \cdot 1{,}000 = 303{,}872{,}000$ bytes for the full
vocabulary. The storage ratio is 1,566. The three numbers are the worked
section's ledger; the chapter's figure's x-axis uses the all-in cost including
the teacher's amortized share.

The temperature's worked factor: at κ = 2, the softmax gradients' κ-factor
multiplies the unscaled-logit gradient by $1/\kappa = 0.5$; the loss's $\kappa^2 = 4$ multiplier
restores the product to $\kappa \cdot (q\_\kappa - p\_\kappa)$ at the scaled distribution. The student's learning
rate's effective change is the factor; the notebook's check measures the
gradient's norm at $\kappa \in \\{1, 2\\}$ against the formula. The number is small but it
explains why a temperature's sweep without the rescaling compares different
effective rates.

### Places in the Literature: Distillation's Neighbors <a id="kd-literature" name="kd-literature"></a>

Knowledge distillation was named by Hinton, Vinyals and Dean (2015), who
trained a small student on a large teacher's softmax outputs with a
temperature and called the small probabilities "dark knowledge". The original
object was a classifier's logits on a fixed data set; the method's two
ingredients — the soft targets and the temperature — are the ones this
section's white-box token-level loss uses. The original paper's loss is the
weighted sum of the soft-target cross-entropy (at temperature κ) and the
hard-label cross-entropy, and the κ² rescaling of the soft part is the same
factor derived here. The classifier's distillation has a fixed input
distribution and a one-shot logit vector; the language-model's distillation
has a per-position distribution and a sequence of positions, which is why the
chain rule's decomposition and the cache's storage become the section's
subject.

**Sequence-level** distillation (Kim and Rush, 2016) trained a student on the
teacher's sampled sequences and showed that the sequence-level objective can
outperform the word-level one in machine translation; it is the black-box form
of this section's sequence-level arm. The **reverse-KL** distillation
(MiniLLM, Gu et al., 2024) replaced the forward divergence with the reverse
one on the student's samples, with the mode-seeking and the coverage behavior
this section's toy illustrates. **GKD** (Agarwal et al., 2024) generalized the
on-policy and offline forms with a mixing of the student's and teacher's
prefixes and the JSD family; the table's interpolation and the prefix mixing
are its. The **ULD** loss (Boizard et al., 2024) is the vocabulary-agnostic
sorted-probability loss of the cross-tokenizer exercise. **DistilBERT** and
**TinyBERT** are the encoder-side applications with feature distillation's
intermediate-layer losses; the decoder-side language-model's feature
distillation is a smaller literature and the chapter names it without running
it.

The **teacher-assistant** literature (the "teacher assistant" and "born-again"
lines) inserts intermediate models between a large teacher and a small
student, or trains a model on its own earlier checkpoint's outputs. The
motivation is the capacity gap: a very large teacher's distribution can be too
sharp or its features too complex for a tiny student; an intermediate
teacher's softened distribution is a better target. The chapter's exercise on
the teacher's temperature and the student's size is the small version of the
question; the teacher-assistant method's own evaluation is on the same axes
(student size, teacher size, matched tokens). The **self-distillation**
setting (the teacher is a later checkpoint, an ensemble or the same model at a
higher temperature) is used for calibration and for ensembling; the chapter's
sequence-level arm's samples are the teacher's, and the self-distillation's
comparison is not in the notebooks.

The **feature-based** distillation's loss is a distance between the student's
intermediate activations or attention maps and the teacher's, typically with a
learned linear projection when the widths differ. Its cost is the
architectural pairing (which layer maps to which, what the projection is) and
its benefit is the denser signal when the output is sparse (a classification's
one-hot label or a language-model's next-token sample). In language models the
hidden-state matching has been used in pretraining-time distillation for
encoders and for some decoder compression; the chapter's white-box method
stays at the response level because the logit distribution is already dense
and the architectural pairing is a different design. The chapter notes
feature-based distillation as the branch the response-based section does not
cover, and the summary names it.

The **data-free** or **generative** distillation samples prompts from the
teacher or a generator rather than using a task data set. The chapter's 1,000
generated `chain` prompts are a small version of the coverage addition; the
data-free literature's methods generate the prompts and responses from the
teacher's own distribution. The link to the synthetic data of [Section 20.5](04_data.md#sec_lm_synthetic_data) is direct: a
teacher's generated data is synthetic data with a known distribution, and its
quality is the teacher's. The API-teacher case is black-box and sequence-level
only; the open-weight white-box case is this section's.

The chapter's own comparison's relation to the literature is the "at matched
student tokens" rule. The original paper compared at matched student training
steps; the GKD and MiniLLM comparisons vary the data and the prefixes; the
chapter's ledger reports student tokens and all-in FLOPs. A literature number
from a different prompt set, teacher, student or tokenizer is not comparable
to this section's numbers; the section's task is the method's comparison on a
controlled setting, and the literature names the neighbors, not a leaderboard.

### Open Questions and Directions <a id="kd-open" name="kd-open"></a>

The first open question is the scaling of distillation. A larger teacher's
distribution gives a better target for a student of fixed size; a larger
student can absorb more of the distribution; the trade between the teacher's
size and the student's is a scaling law whose form is not settled. The
chapter's ledger's 2 N_ne and 6 N_ne are the cost of the two sides, and the
question is the marginal quality per FLOP of a bigger teacher versus a bigger
student versus more student tokens. The section's one teacher-student pair
(1.7B and 0.6B) cannot answer the scaling; the exercise's cross-tokenizer
teacher and the literature's scaling curves are the pointers. A useful scaling
would state the student's accuracy as a function of the teacher's loss, the
student's parameters and the tokens; the chapter's reported axes are the
inputs to such a form.

The second question is the data's distribution. The teacher's distribution is
available only on the prompts the cache covers; the prompts' diversity and
their match to the deployment's distribution decide how far the student
generalizes. The section's GSM8K and chain prompts are a small coverage; the
on-policy prefix's distribution (the student's) is the [Section 26.2](#sec_lm_onpolicy_distillation) answer and the
teacher's prefix is this section's. The open question of which prefix
distribution is the right one for a student's final deployment: the teacher's
prefixes give the exact sequence KL, the student's give the on-policy state
distribution's correction, and the GKD-style mixing is an interpolation. The
evaluation's `test_unseen_templates` and `test_harder` are the initial probes of the generalization.

The third question is the divergence's direction and the capacity's
interaction. The forward KL's mass-covering and the reverse KL's mode-seeking
are the toy's clean extremes; for a real student on a real vocabulary, the
choice interacts with the student's parameterization and the teacher's
calibration. The JSD's interpolation is a knob without a derivation of the
best α; the GKD's α and λ are hyperparameters chosen on development
data. The question of a principled choice, from the student's capacity or the
deployment's loss, is open. The chapter's table lists the directions and does
not resolve them.

The fourth question is the storage's trade. The top-k cache with a tail
bucket is a coarsening lower bound; the alternatives are sampled estimates,
quantized logits, low-rank approximations of the teacher's distribution, or a
re-scoring of the student's own prefixes only. The storage's marginal value at
k is the `fig_lm_kd_topk` curve; the question of the k that is enough for a given
accuracy is a deployment decision, and the chapter's k = 32 default is a choice
on one cache. The top-k distribution's error bound is monotone and loose; a
tighter bound would let a smaller k be certified.

The fifth question is the relation to RL and to test-time compute.
Distillation's teacher is a fixed distribution; RL's reward is a scalar; the
on-policy distillation of the next section uses the teacher as a dense reward.
The chapter's trajectory from SFT to distillation to RL (and to the reasoning
chapters' pipelines) leaves open when a student should imitate a teacher's
distribution, when it should optimize a verifier's reward, and when it should
spend tokens at test time. The on-policy distillation's cost ledger and RL's
cost ledger are the comparison's inputs; the section's claim is a measured
comparison at matched tokens, not the repertoire's ordering.

The last question is the evaluation's. A distillation's accuracy on a public
test set, a dense loss, a reverse KL estimate and a pass@8 are four views; a
student can be better on one and worse on another. The evaluation card of [Section 27.5](11_agents.md#sec_lm_agent_eval)
is the agent's analogue; the distillation's card is the multiple metrics and
the matched-tokens cost. The question of the right summary for a
distillation's quality — the accuracy at the deployment's distribution, the
calibration, the diversity of the student's samples, the compute — is open,
and the chapter's tables state all the axes without a single score. The open
directions are the work beyond the section's measured comparison; the
section's code and the committed cache are the reproducible starting point for
measuring them.

### Practical Choices: Optimizer, Rank, Epochs and Checkpoints <a id="kd-practice" name="kd-practice"></a>

The distillation's hyperparameters are the student's ordinary training
hyperparameters plus the teacher's target's. The student is Qwen3-0.6B-Base
with a rank-64 LoRA on all linear layers; the optimizer is AdamW with a
constant learning rate after a warm-up; the learning rate is chosen once on
the SFT-gold arm from $\\{5 \times 10^{-5}, 10^{-4}, 2 \times 10^{-4}\\}$ by validation loss and then reused for every arm;
the sequence length is 512; the batch is the token-matched batch; three seeds
run per arm. The rank 64 and the full-linear target set are the student's
capacity; the low-rank adapter is a design choice that keeps the student's
memory small and the T1 runs feasible, and the full fine-tune's arms are the
T2 host's option. The learning rate's reuse across arms is what makes the
comparison a comparison of the labels; a per-arm learning-rate sweep would
compare the tuned systems, not the objectives.

The epochs' choice interacts with the distillation's overfitting. Two epochs
over the same sample file means every arm sees the same tokens twice; the
teacher's cache's positions are the same prompts, so the student's second pass
sees the same soft targets. A distillation on the teacher's distribution can
overfit the prompts' distribution faster than the hard labels (the soft target
is a richer signal per token), so the validation's held-out loss is monitored
and the checkpoint chosen by it. The checkpoint's choice is a decision: the
final epoch's weights, the best-validation weights, or a weight-averaged
checkpoint; the chapter's table reports the final-epoch's numbers with the
validation's note. The early-stopping policy is the same for every arm; a
checkpoint selected on the test is a test-tuning, and the notebook does not.

The warm-up and the constant rate are the optimizer's schedule. The constant
rate after a short warm-up is a simple schedule for a small fine-tune; a
cosine decay is the alternative the SFT notebooks use; the choice is fixed
across the arms. The gradient clipping and the weight decay are the same
across the arms; the LoRA's parameters' weight decay is the adapter's. The
temperature's κ is a target's parameter, not the optimizer's; a sweep of κ
at fixed loss scaling changes the effective learning rate, so the sweep's
learning rate is adjusted with the κ² factor or the sweep compares effective
rates. The notebook's check on the κ factor is the guard.

The evaluation's checkpoint choice and the test set's public flag are the
reporting's part. GSM8K's test set is public and flagged; the teacher-forced
held-out loss is on the held-out split of the training distribution; the `test_unseen_templates`
and `test_harder` are the generalization sets. The model's checkpoint's revision and the
tokenizer's revision are pinned; the teacher's revision and its template are
pinned; the cache's hash is recorded. A distillation's result without the
teacher's revision, the cache's k and the student's rank is not comparable;
the section's evaluation card carries those fields.

The computational budget's tiers are the section's practical plan. The T1
configuration is the whole notebook on the cached teacher: the five top-32
arms, three seeds, Qwen3-0.6B with rank-64 LoRA, the training runs sized to
the slot; the T2 host adds the full-vocabulary arm with `full_ft=True`. The cache's
construction is a T2 one-time cost; the T1 run reads the cache. The
sequence-level arm's teacher sampling is the T2's one-time cost; the T1's
sample file is the committed text. The all-in ledger's teacher's cost is
therefore the T2's amortized column; the student-only column is the T1's
number. The split is stated because a T1 reader must know which costs are not
in their run.

The seeds and the claim's discipline are the last practical choice. Three
seeds per arm; the paired interval over the 1,319 test items; the seed ranges'
non-overlap; the claim's wording "not resolved" when the test fails. The three
seeds' spread is the T1 envelope that the claims use; a single seed's
improvement is the exploration's, not the report's. The section's claims are
the distribution arm against the sample arm at matched tokens and the
divergences' ranking; the template and harder tests' patterns are exploratory.
The student's accuracy at the final step and the best-validation step are both
reported; the choice between them is the checkpoint's choice, stated with the
results.

The section's open questions and its practical choices meet in the evaluation
card. A card for a distillation arm carries the student (model, LoRA rank,
target modules, seeds), the teacher (model, revision, sampling parameters,
tokenizer), the data (prompt set, token count, epochs, sequence length), the
cache (k, storage, temperature), the loss (divergence, temperature, scaling),
the optimizer (learning rate, warm-up, schedule, weight decay), the evaluation
(GSM8K test, unseen templates, harder set, held-out loss, student-sample
reverse KL, pass@8), the cost ledger (teacher scoring, student training,
all-in, wall-clock) and the claim's rule (paired interval, three seeds,
non-overlap). A card without the teacher's revision or the cache's k cannot be
compared with another card; a card with a single accuracy cannot show whether
the student's mode-seeking or the loss's improvement is the reason. The
section's figures and tables are the card's numbers, and the worked cases are
the arithmetic a reader can use to check them.

The section's practical rule is to run the section's arms before choosing a
distillation. The five top-32 arms on the cached teacher, at matched student
tokens and three seeds, are cheap enough to answer whether the distribution
signal beats the sample signal for the student at hand, which divergence is
resolvable, and how much of the teacher's distribution the top-k cache must
keep. A reader who stops at the toy's numbers has the mechanism; a reader who
runs the arms has the evidence for a particular student-teacher pair and
prompt set. The evidence's scope is the pair and set; the extrapolation to a
different pair is a new run, not a claim.

The reader's own distillation should state the pair, the prompt set and the
budget before running the arms. The comparison's validity depends on the
student's and teacher's sizes, the tokenizer and template agreement, the
cache's size and the matched token budget; a result reported without these
fields is a result about an unstated system. The section provides the fields,
the worked cases and the code; the report's comparability begins with filling
them in.

The worked numbers are the reader's check: the toy's 0.42, 0.3567 and 1.2040;
the top-k's 0.1022, 0.1277 and the 194-byte cache; the ledger's $2.8 \times 10^{12}$ and $2.64 \times 10^{12}$
FLOPs; the temperature's κ factor. A reported distillation table that
disagrees with one of these arithmetic checks has either a different
convention or an error; the section's tables agree with all of them.

The checklist for a distillation report is therefore: the student and teacher
with revisions, the prompt set and token count, the cache's k and storage,
the divergence and temperature, the matched-token budget, the three seeds and
the paired interval, the cost ledger and the claim's rule. Each field
corresponds to a number in the section's tables, and each number has a worked
check above.

### What the Notebook Measures <a id="kd-notebook" name="kd-notebook"></a>

The notebook asks whether, at matched student tokens, training on the teacher's
distribution beats training on the teacher's samples, and how much of the
distribution must be stored. The student is Qwen3-0.6B-Base with a rank-64
LoRA on all linear layers; the teacher is Qwen3-1.7B in non-thinking mode
(temperature 0.7, top-p 0.8, top-k 20), loaded only in the scoring cell that
builds the top-32 cache and in the evaluation cell, never in the training cell.
The prompts are 2,000 GSM8K-train prompts plus 1,000 generated `chain` prompts,
trained for two epochs over the same sample file so that every arm sees
identical tokens, at sequence length 512; AdamW uses a constant rate after
warm-up, chosen once on the SFT-gold arm from $\\{5 \times 10^{-5}, 10^{-4}, 2 \times 10^{-4}\\}$ by validation loss and then reused.

The arms are SFT on the human solutions, SFT on the teacher's samples
(sequence-level), forward KL on the top-32 logits, reverse KL on the top-32,
and JSD with α = 0.5 on the top-32; full-vocabulary forward KL runs only
on a T2 host with `full_ft=True`. Before any arm trains, a cell checks that the
first 20 tokens of the teacher's and student's renderings agree: Qwen3's
non-thinking template inserts an empty `<think></think>` block that the part's
`d2l.CHATML_V1` does not, and teacher samples are stored as text and re-rendered
by `d2l.render_chat`. `d2l.kd_loss` is checked against `F.kl_div(...,
log_target=True)` to $10^{-6}$ in fp32, its forward-KL gradient at κ = 1
equals $q - p$ to $10^{-6}$, and JSD at α = 10⁻³ divided by α
is within 1% of forward KL while its $\alpha = 1 - 10^{-3}$ limit is within 1%
of reverse KL. The averaged sampled gradient stays within three Monte Carlo
standard errors of the full gradient, and the toy direction cell reproduces
0.42, 0.3567 and 1.2040.

The claims that survive the noise are made with three seeds: a distribution arm
beats the sample arm at matched tokens only if its paired interval excludes
zero and the seed ranges do not overlap, and the ranking among divergences on
teacher prefixes is reported as "not resolved" unless the same test passes.
Every arm reports accuracy with intervals on GSM8K test (greedy, 1,319 items,
flagged public), on `test_unseen_templates` and `test_harder` (500 each),
teacher-forced held-out loss, a reverse-KL estimate on student samples, pass@8,
and the compute ledger with wall-clock time beside the FLOPs. The T1
configuration is the whole notebook on the cached teacher; the T2 host adds
only the full-vocabulary arm.

<!-- Figure slot: fig_lm_kd_modes: the toy four-sequence densities with the forward and reverse fits, and the top-32 arms' answer histograms beside pass@8. -->
<!-- Figure slot: fig_lm_kd_topk: fraction of the full forward KL captured against k, tail-bucket against renormalized, storage on a second axis. -->
<!-- Figure slot: fig_lm_kd_cost: accuracy against all-in FLOPs per arm. -->
<!-- Figure slot: fig_lm_kd_tokenizer: fraction of Qwen3 vocabulary strings present in the Qwen3.5 vocabulary. -->

### Summary <a id="summary" name="summary"></a>

- A distillation method chooses who generates prefixes, what labels each
  position, and which divergence is minimized. Sequence-level distillation is
  SFT on teacher samples; token-level distillation matches the teacher's
  distribution on the teacher's own prefixes.
- Forward KL is mass-covering, with a one-sample view as SFT and logit
  gradient $q - p$ at κ = 1; reverse KL is mode-seeking and needs
  student samples; generalized JSD with mixing α interpolates them.
- The sequence forward KL decomposes into expected per-position KL under
  teacher prefixes, and the reverse one under student prefixes. On the toy,
  forward KL puts 0.42 mass on sequences the teacher never emits; reverse KL
  is finite only at $a \in \\{0, 1\\}$, with values 0.3567 and 1.2040 nats.
- Full-vocabulary bf16 teacher logits cost 303,872 bytes per token (about
  304 GB per million tokens); a top-32 cache is 194 bytes per token, a ratio of
  about 1,566. Tail-bucket coarsening lower-bounds the full divergence and is
  monotone in k; renormalized top-k is not a coarsening.
- The compute ledger charges $2 N\_{\text{ne}}$ FLOPs per scored or generated
  token and $6 N\_{\text{ne}}$ per trained token; scoring 1,000 tokens on 1.7B
  costs about $2.8 \times 10^{12}$ FLOPs and training the 0.6B student on them
  about $2.64 \times 10^{12}$ FLOPs, excluding attention.
- The notebook trains five arms at matched tokens with a cached top-32 teacher,
  tests the divergences and the toy, and reports accuracy, pass@8, held-out
  loss, student-sample reverse KL and all-in FLOPs with wall-clock time.

- A distillation method chooses the prefix source (teacher, human corpus,
  student), the label (hard sample, top-k or full distribution), and the
  divergence (forward KL, reverse KL, generalized JSD); response-based,
  feature-based and relation-based are the three signal kinds, and white-box
  teachers supply distributions while API teachers supply samples.
- Forward KL is mass-covering with logit gradient $q - p$ at κ = 1; the sequence KL
  decomposes into expected per-position KL under teacher prefixes, so
  token-level forward KL on teacher prefixes is the Rao-Blackwellized sequence
  objective; reverse KL is mode-seeking and needs student samples (finite only
  at $a \in \\{0,1\\}$ in the toy, 0.3567 and 1.2040 nats); generalized JSD with mixing α
  interpolates, bounded, with $\alpha \to 1$ forward and $\alpha \to 0$ reverse.
- Temperature divides logits by κ; the gradient of the scaled loss carries a
  $1/\kappa$ (with a κ² rescaling restoring the scale, effectively multiplying by
  κ) so temperature changes the effective learning rate; soft targets expose
  dark knowledge in the tail.
- Tail-bucket top-k coarsening is a lower bound on the full KL, monotone in
  k; renormalized top-k is a different conditional objective and can
  exceed the full KL (0.1277 vs 0.1022 on the toy); a full bf16 distribution
  is 303,872 bytes/token (304 GB per million), the top-32 cache 194
  bytes/token (ratio ≈ 1,566), built once per prompt set and reused across
  arms.
- The ledger charges $2 N\_{\text{ne}}$ per scored/generated token and $6 N\_{\text{ne}}$ per trained token
  (attention excluded): 1,000 teacher tokens on 1.7B cost ≈2.8×10¹² FLOPs,
  1,000 student tokens on 0.6B ≈2.64×10¹²; wall-clock is reported beside FLOPs
  because decode is memory-bound and prefill compute-bound.
- Cross-tokenizer teachers (Qwen3.5-2B vs Qwen3-0.6B) forbid direct logit
  matching; options are sorted-probability ULD, string-level coarsening, or
  sequence-level text with the student's template re-rendering and the
  first-20-token check.
- Dedicated data pipeline: 2,000 GSM8K-train + 1,000 generated chain prompts,
  teacher sampling at temperature 0.7/top-p 0.8/top-k 20, top-32 cache with
  logits stored (for temperature sweeps), integrity checks (unique sorted
  indices, probabilities ≤ 1, tail mass), template/tokenizer equality check,
  public test flagged.
- Evaluation: matched student tokens, three seeds, paired intervals, SFT-gold
  control, GSM8K 1,319 items (greedy), unseen-template and harder 500-item
  sets, held-out teacher-forced loss, student-sample reverse KL, pass@8,
  all-in vs student-only FLOPs and wall-clock; claims require interval
  exclusion and seed non-overlap, otherwise "not resolved"; T1 top-32 arms, T2
  full-vocabulary arm.
- Distillation is the KL-regularized objective with a zero reward and the
  teacher as reference; the forward direction with teacher prefixes differs
  from RLHF's reverse KL; GKD's prefix mixing and the sequence-level black-box
  form are the family's endpoints.

### Exercises <a id="exercises" name="exercises"></a>

1. **(derive) Top-k bias.** Derive the renormalized and full KL on the
   three-token case $P = (0.5, 0.3, 0.2)$, $Q = (0.3, 0.5, 0.2)$, k = 2, and
   find the smallest k that keeps the tail-bucket gap under 1% on the
   committed cache.
1. **(derive) The temperature factor.** Derive the κ² factor in the
   gradient of soft-target distillation and its effect on the gradient norm at
   fixed teacher logits.
1. **(measure) Sampling temperature.** Sweep the teacher's sampling
   temperature and measure student accuracy at fixed student tokens; state
   which temperature makes the sample arm closest to the distribution arms.
1. **(measure) Cross-tokenizer coverage.** Measure the fraction of Qwen3
   vocabulary strings present in the Qwen3.5 vocabulary
   (`fig_lm_kd_tokenizer`) and estimate how much of the teacher's mass a
   vocabulary-agnostic loss could see.
1. **(check) The order of `F.kl_div`.** Call `F.kl_div` with the arguments
   reversed and show the result is reverse KL; compare it with `d2l.kd_loss`.
1. **(check) Tail-bucket monotonicity.** On the Zipf-like vocabulary, check
   that the tail-bucket KL is nondecreasing in k and never exceeds the full
   KL, and that a renormalized top-k loss can exceed it.
1. **(open) Distillation across tokenizers.** Distill from a Qwen3.5-2B
   teacher, whose vocabulary differs, with `d2l.uld_loss` over sorted
   probabilities, and compare its accuracy and cost with sequence-level
   distillation from the same teacher.

1. **(derive) The chain rule for the sequence KL.** Show that $D\_{\text{KL}}(P\Vert Q)$ equals the
   expected sum of per-position KLs under teacher prefixes, and state the
   corresponding expression with student prefixes; explain which direction
   requires sampling from the student.
1. **(derive) The κ² gradient factor.** Differentiate the temperature-scaled
   cross-entropy with respect to the student's unscaled logits and derive the
   κ and κ² factors; evaluate the gradient's norm at κ = 2 against κ = 1.
1. **(derive) Tail-bucket lower bound and renormalized bias.** Prove the
   tail-bucket KL is a lower bound on the full KL and nondecreasing in k;
   compute the three-token example and check the renormalized 0.1277 against
   the full 0.1022.
1. **(measure) The temperature sweep.** Sweep the teacher's sampling
   temperature and the distillation temperature κ on the top-32 arms and
   measure student accuracy and held-out loss at matched tokens; state which
   comparison is the signal's and which is the effective-rate's.
1. **(measure) The top-k storage curve.** Measure the fraction of the full
   forward KL captured by tail-bucket top-k at $k \in \\{4, 8, 16, 32, 64\\}$ on the committed cache
   and fit the storage–accuracy trade.
1. **(check) The cache's integrity and template equality.** Run the cache's
   checks (shape, unique indices, probability sum, tail mass) and the
   first-20-token teacher/student template check; report the failure each is
   designed to catch.
1. **(open) Cross-tokenizer distillation.** Distill from Qwen3.5-2B with the
   ULD sorted-probability loss and with sequence-level text, compare accuracy
   and cost with the shared-vocabulary arms, and report the vocabulary
   coverage fraction.

## On-Policy Distillation <a id="sec_lm_onpolicy_distillation" name="sec_lm_onpolicy_distillation"></a>

The student of [Section 26.1](#sec_lm_distillation) goes wrong at token 40 of a solution and never recovers; the
teacher's samples never show the way back, because the teacher never made that
mistake. The per-position reverse KL of the student's own samples to the
teacher is flat until the first bad token and jumps there (`fig_lm_opd_position_kl`), which is the
diagram of the failure. The teacher is exactly the expert that DAgger asks
for, available at every state the student visits, and its distribution labels
every token rather than one. This section turns that observation into a dense
per-token reward with no critic, measures the two ways to estimate its
gradient, and compares the cost with reinforcement learning from a verifier.
How much cheaper it is, and what it copies that a verifier would not, are the
open questions.

### The On-Policy Objective <a id="opd-objective" name="opd-objective"></a>

Let P be the teacher and Q the student. Sample the response y from the
student, and score each token by

$$r\_t = \log P(y\_t \mid s\_t) - \log \pi\_{\text{ref}}(y\_t \mid s\_t),$$

where $\pi\_{\text{ref}}$ is the fixed reference (the starting student S0 in the notebook, or
the sampling student in the sampled form). The sequence reward $R(y) = \sum\_t r\_t = \log P(y\mid x) - \log \pi\_{\text{ref}}(y\mid x)$ is the
teacher's side of the implicit reward of [Eq. 15.8.3](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#eq_dpo_reward) at β = 1, read as a reward rather
than as a likelihood. The identity

$$D\_{\text{KL}}(Q \Vert P) = D\_{\text{KL}}(Q \Vert \pi\_{\text{ref}}) - \mathbb{E}\_{y\sim Q}\left[R(y)\right]$$

turns minimizing the sequence reverse KL over Q into maximizing $\mathbb{E}\_Q[R] - D\_{\text{KL}}(Q \Vert \pi\_{\text{ref}})$, which
is the KL-regularized objective [Eq. 15.3.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_objective) at β = 1 with reference $\pi\_{\text{ref}}$. Its optimum,
[Eq. 15.3.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_optimum), is $\pi^\ast \propto \pi\_{\text{ref}} e^{R} = P$: the teacher is the fixed point of on-policy distillation. The
reward decomposes per token, so there is a reward at every step and no critic:
the return is the suffix sum of the $r\_t$ over the sampled tokens, and no value
function is learned. The direction is the reverse divergence of [The Direction of the Divergence](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#subsec_kl_direction),
mode-seeking in the table of [Section 26.1](#sec_lm_distillation), which is why the student concentrates on the
teacher's modes instead of covering its whole distribution.

When $\pi\_{\text{ref}}$ is taken as the sampling student, $r\_t$ is the teacher's
log-probability minus the student's at token t. The gradient of the reverse
KL with respect to the student's parameters is

$$\nabla\_\theta D\_{\text{KL}}(Q\_\theta \Vert P) = -\mathbb{E}\_{y\sim Q\_\theta}\left[\sum\_{t=1}^{|y|} G\_t\\, \nabla\_\theta \log Q\_\theta(y\_t \mid s\_t)\right], \qquad G\_t = \sum\_{t'=t}^{|y|} r\_{t'},$$

minus the expectation of the score times the return-to-go. The zero-mean lemma
and reward-to-go decomposition of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) are what make the form valid: rewards
that arrive after token t do not depend on the earlier action except through
the state, and the score at a future token has mean zero given the past.

### Two Estimators and the State-Distribution Term <a id="opd-estimators" name="opd-estimators"></a>

The same gradient has two practical estimators, and they agree only when the
state distribution is held fixed.

| estimator | weight on token t | unbiased for | difference |
|---|---|---|---|
| return-to-go | $G\_t = \sum\_{t'\ge t} r\_{t'}$ | the sequence reverse-KL gradient | includes the state-distribution term |
| discount-zero per-token | $r\_t$ | the gradient at a fixed visited-state distribution | drops the state-distribution term |

The return-to-go form is unbiased for the sequence reverse KL: every future
reward is credited to the tokens that caused it to be reached. The
discount-zero form puts only the token's own $r\_t$ on its score, which is the
gradient of a per-token cross-entropy at fixed states; it is unbiased only if
the states the student visits are held fixed, since it ignores the effect of
an earlier token on the distribution of all later states. The difference is
the state-distribution term. On the tabular toy the two estimators have cosine
about 0.98 and relative difference about 0.3, so the shorter estimator points
in nearly the right direction while missing a third of the magnitude; the
notebook also constructs a finite-difference check of the return-to-go
gradient to $10^{-8}$ and the KL identity to $10^{-10}$ with a random reference.

The comparison of offline and online distillation on the same toy is
confounded: the two arms also differ in sample diversity and in the direction
of the KL (the toy reports both reverse and forward KL). The figure is read
only for its paired count, online lower reverse KL in 16 of 20 seeds in the
author's run, and the count is re-measured rather than assumed. A truncated
response gives no end-of-sequence reward and must be counted; a stale rollout
is partly off-policy and needs the ratio $\rho\_t$, clipped as in [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) ([Eq. 15.2.9](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_ppo_clip)) or
refreshed, before the estimator is used.

### The DAgger Bound and Compounding Error <a id="opd-dagger" name="opd-dagger"></a>

DAgger ([Dataset Aggregation](20_chapter_reinforcement-learning-02-exploration.md#subsec_il_dagger)) asks the expert to label the states the learner visits, which is
exactly the construction above with a teacher distribution in place of an
action. The proposition of [Quadratic and Linear Error Growth](20_chapter_reinforcement-learning-02-exploration.md#subsec_il_error_bounds) has two conditions. Condition (i) bounds the
per-step disagreement on the expert's states and gives a shortfall of at most
$\varepsilon T(T+1)/2 \le \varepsilon T^2$; condition (ii) bounds it on the learner's own states and gives at most
$u\varepsilon T$ when one wrong step costs at most u. Offline distillation estimates the
divergence on the teacher's prefixes, so it controls condition (i); on-policy
distillation takes the expectation under the student's states, so it is
condition (ii), the condition DAgger satisfies.

This does not remove compounding error. For a soft teacher the student can
leave the teacher's path and return, and the quadratic term belongs to the
model in which one deviation irreversibly loses the remaining reward. The
section therefore states which condition each method satisfies and shows the
bound instead of claiming it vanishes. For a terminal reward in $[0, 1]$, the
regret is bounded by the total variation between P and Q, at most $\sqrt{D\_{\text{KL}}(P \Vert Q)/2}$ by
Pinsker, and a hybrid argument over per-step variations gives the condition
(ii) bound of [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation); neither argument is re-proved here. On the toy, gradient
descent reaches the teacher within total variation $10^{-6}$.

### Prefixes, Labels and Relatives <a id="opd-prefix" name="opd-prefix"></a>

Every distillation or reinforcement-learning arm in this part is a choice of
who generates the prefixes and who labels the tokens:

| method | prefix from | token label | divergence or signal |
|---|---|---|---|
| SFT | human corpus | hard human token | cross-entropy ([Section 24.2](08_finetuning.md#sec_lm_sft)) |
| sequence-level KD | teacher P | sampled teacher token | one-sample forward KL ([Section 26.1](#sec_lm_distillation)) |
| forward KL on teacher prefixes | teacher P | teacher distribution, top-k | $D\_{\text{KL}}(P \Vert Q)$ ([Section 26.1](#sec_lm_distillation)) |
| GKD with mixing α | student with probability α, teacher with $1 - \alpha$ | teacher distribution | generalized JSD with mixing α |
| on-policy distillation | student Q | teacher log-probability minus reference at every token | reverse KL $D\_{\text{KL}}(Q \Vert P)$ |
| GRPO | student Q, K samples per prompt | verifier scalar reward | clipped surrogate ([Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)) |
| self-distillation with privileged context (OPSD) | student Q, no hint in its prompt | teacher with privileged context | reverse KL with a privileged teacher |

The first four rows put the state on the teacher's or a human path, which is
the path the student will leave; the on-policy row puts it on the student's
own path. GKD interpolates the prefix source between the student and the
teacher with a mixing coefficient α (the chapter writes GKD's coefficient
α so that β stays the KL coefficient). OPSD keeps the student's prefix but
gives the teacher a privileged context, such as a hint or a solution; the
student prompt must never contain it (`d2l.privileged_prompt` asserts this), evaluation is
question-only, and the teacher may copy an answer the student could not
produce, which is a shortcut rather than a signal. The OPSD arm may be null;
it then stands as the cautionary example and the baseline of the open
exercise.

### The Cost Ledger against RL <a id="opd-cost" name="opd-cost"></a>

The hypothesis of the section is that on-policy distillation buys the same
accuracy as reinforcement learning with a verifier at fewer generated tokens.
At matched generated tokens the accounting differs in two ways. First,
on-policy distillation needs one sample per prompt, while GRPO of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) needs
K (8) per prompt for the group baseline; one arm therefore generates an
eighth as many tokens per prompt at equal steps. Second, per sample, on-policy
distillation needs the teacher to score the student's sampled tokens. That
scoring is a prefill over the whole sampled response, compute-bound at $2 N\_{\text{ne}}$
FLOPs per token, whereas the student's own generation is decode at batch
width, memory-bound until the batch reaches the ridge of the roofline. The
ledger of [Section 26.1](#sec_lm_distillation) charges both models' tokens and reports wall-clock beside the
FLOPs, because the two orderings can disagree: a layout can be cheaper in
FLOPs and slower in wall-clock when the decode batch is small.

The head-to-head is at matched generated tokens, with evaluation on unseen
templates, harder problems and GSM8K, and with the token budget calibrated so
that the GRPO arm takes about one hour on one A100. `tab_lm_opd_cost` reports tokens to
reach 80% of the best arm's final accuracy; equal steps are not equal work,
since on-policy distillation samples 64 responses per step and GRPO 128. The
teacher copies its own errors too, so verifier accuracy is reported, never KL
alone.

### The Reverse-KL Objective Derived as an MDP <a id="opd-derivation" name="opd-derivation"></a>

The section's objective can be derived from the KL-regularized Markov decision
process, and the derivation shows why the teacher's log-probability is a
reward. Let the state be the prompt plus the tokens so far, $s\_t = (x, y\_{\lt t})$; the action is
the next token $y\_t$; the episode ends at the end-of-turn token. The
KL-regularized objective for a policy Q with reference $\pi\_{\text{ref}}$ and the teacher
as the target distribution is

$$\max\_Q\ \mathbb{E}\_{y\sim Q}\left[\log P(y\mid x)\right] - \beta D\_{\text{KL}}\left(Q(\cdot\mid x) \Vert \pi\_{\text{ref}}(\cdot\mid x)\right),$$

with the teacher's sequence log-probability as the reward and the reference
the regularizer's anchor. The objective's optimum is the tilted distribution:
write $R(y) = \log P(y\mid x) - \log \pi\_{\text{ref}}(y\mid x)$ and complete the square, $Q^\ast \propto \pi\_{\text{ref}}\exp(R/\beta) = \pi\_{\text{ref}} \exp((\log P - \log \pi\_{\text{ref}})/\beta) = P^{1/\beta} \pi\_{\text{ref}}^{1-1/\beta}$. At β = 1 the exponent of the reference
is zero and $Q^\ast = P$: the teacher is the fixed point of on-policy distillation, as
the section's earlier equation says. At $\beta \to \infty$ the reward's contribution vanishes
and $Q^\ast \to \pi\_{\text{ref}}$; at β small the optimum sharpens toward the teacher's modes.

The same objective decomposes into the reverse KL when the reward is the
teacher's log-probability minus the reference's. The identity $D\_{\text{KL}}(Q\Vert P) = D\_{\text{KL}}(Q\Vert \pi\_{\text{ref}}) - \mathbb{E}\_Q[R]$ (for the
sequence distributions) follows from $R = \log P - \log \pi\_{\text{ref}}$: $\mathbb{E}\_Q[R] = \mathbb{E}\_Q[\log P] - \mathbb{E}\_Q[\log\pi\_{\text{ref}}]$; add $D\_{\text{KL}}(Q\Vert \pi\_{\text{ref}}) = \mathbb{E}\_Q[\log Q - \log\pi\_{\text{ref}}]$ and the terms give $\mathbb{E}\_Q[\log Q - \log P] = D\_{\text{KL}}(Q\Vert P)$.
The objective is therefore $-\beta D\_{\text{KL}}(Q\Vert P)$ plus the constant β's terms, so minimizing
the reverse KL is the same as maximizing the objective at β = 1. The
score-function gradient of the objective is the expectation of $(R - \beta(\text{the KL's score}))/$; the
per-token form is the section's.

The gradient's per-token derivation is the policy-gradient theorem applied to
the token MDP. With $Q(y) = \prod\_t Q(y\_t\mid s\_t)$ and the reward $R(y) = \sum\_t r\_t$ where $r\_t = \log P(y\_t\mid s\_t) - \log\pi\_{\text{ref}}(y\_t\mid s\_t)$ (the per-token reward),
the score-function gradient of the objective is

$$\nabla\_\theta \left(\mathbb{E}\_{y\sim Q\_\theta}\left[\sum\_t r\_t\right] - D\_{\text{KL}}(Q\_\theta \Vert \pi\_{\text{ref}})\right) = \mathbb{E}\_{Q\_\theta}\left[\sum\_t G\_t \nabla\_\theta \log Q\_\theta(y\_t\mid s\_t)\right] - \mathbb{E}\_{Q\_\theta}\left[\sum\_t \nabla\_\theta \log Q\_\theta(y\_t\mid s\_t)\right] \cdot \text{(...)}.$$

The regularizer's gradient is the score-function term with the per-token
log-ratio $\log Q - \log \pi\_{\text{ref}}$, which is exactly the reward term's negative; the two combine
into the return-to-go $G\_t = \sum\_{t'\ge t} r\_{t'}$ where $r\_t = \log P - \log \pi\_{\text{ref}}$, and the expectation equals $\nabla D\_{\text{KL}}(Q\Vert P)$ up to
sign. The clean statement: $\nabla\_\theta D\_{\text{KL}}(Q\_\theta\Vert P) = -\mathbb{E}\_{Q\_\theta}[\sum\_t G\_t \nabla\_\theta \log Q\_\theta(y\_t\mid s\_t)]$ with $G\_t$ the suffix sum of r. The zero-mean
lemma is what makes the suffix-sum's credit valid: the future rewards'
conditional expectation is the value, and the score's expectation given the
past is zero, so the earlier action's gradient weights the future reward by
how it changes the future's distribution.

The temperature scale is the β of the regularization. At $\beta \ne 1$ the per-token
reward is divided by β (or the log-ratio is scaled), and the optimum
interpolates the teacher and the reference; the notebook's β = 1 is the case
where the optimum is the teacher. A teacher distribution sharper than the
student's (a lower temperature) has the same effect as a smaller β: the
reward's differences are larger and the student follows the teacher's modes
more sharply. The chapter's choice of β = 1 is the natural unit; the exercise's
general-β derivation is the check.

### The Dense Reward: Shape, Truncation and Scale <a id="opd-reward" name="opd-reward"></a>

The per-token reward $r\_t = \log P(y\_t\mid s\_t) - \log\pi\_{\text{ref}}(y\_t\mid s\_t)$ is dense: every sampled token receives a reward, and
the return $G\_t$ sums the suffix. The density is the point — the teacher labels
every state the student visits, which is the DAgger setting — and it is also
the source of the reward's properties. A token the teacher assigns high
probability and the reference low receives a positive reward; a token the
teacher assigns low and the reference high receives a negative reward; a token
both assign alike receives near zero. The sum over a response is the sequence
log-ratio; its expectation under the student is the reverse KL's estimate up
to the reference terms.

Four design points fix the reward's shape. **The reference**: the chapter's
$\pi\_{\text{ref}}$ is the starting student S0 in the notebook's "sampled" mode (the sampling
student) or the fixed reference in the "full" mode; the reward's definition
changes with it. With the reference equal to the sampling student, $r\_t$ is
purely the teacher's log-probability minus the student's, the per-token
reverse KL's increment; with a fixed S0, the reward includes the drift from S0
and the optimum at β=1 is still the teacher but the reward's decomposition
differs. The chapter's identity holds for either as long as the reward's
definition matches the identity's reference. **The end of the episode**: the
final token's reward includes the end-of-sequence structure; a response that
is cut by the length cap has no end token and no terminal reward, so its
return is truncated; the estimator must add the truncation flag and not treat
the truncated suffix as a completed reward, or the reward of a truncated
response is biased. **The normalization**: the per-token rewards are
log-probabilities of order a few nats; their suffix sums grow with the
response length; a length-normalized reward or a fixed β's scaling changes the
effective objective. The chapter uses the raw log-ratio sums at β = 1; the
exercise's per-token scaling is the comparison. **The temperature**: the
teacher's log-probabilities are computed at the same temperature as the
sampling distribution; a teacher scored at a different temperature is a
different target; the notebook's check that the first-token rewards agree with
and without the empty think block is the template-scaling instance.

The reward's variance is the reverse KL's estimator variance. The sequence
log-ratio's variance is $|y|\sigma^2$ for per-token variance $\sigma^2$; the suffix-sum
reward's variance grows with the response length. A response length cap of 512
is also the variance's cap; a longer response's reward is noisier and the
credit assignment's tail is longer. The dense reward's variance is smaller
than the sparse verifier's (the dense reward's per-token terms are bounded
log-probabilities with small variance), which is the method's claimed
advantage; the comparison's matched tokens are the fairness condition.

The first-token dependency is a template detail with a numerical effect. The
teacher's log-probability of the first response tokens depends on the chat
template's rendering: Qwen3's non-thinking template inserts an empty `<think></think>` block
and the part's `d2l.CHATML_V1` does not; the first token's reward computed under the
teacher's template and under the student's template can differ. The notebook's
cell prints the teacher's log-probability of the first 8 response tokens with
and without the empty think block; the template's choice is fixed for the run,
and the check says the difference's size. The same template equality check as
[Section 27.1](11_agents.md#sec_lm_tool_calling) applies: the teacher's scoring must be at the student's tokens under the
same rendering.

The reward's relation to the verifier's reward is the comparison's core. The
teacher's reward is dense and models the teacher's preferences including its
errors; the verifier's reward is sparse and exact on the task but only at the
end. A teacher that is wrong on a problem rewards the student for the wrong
answer; a verifier punishes it. The teacher's accuracy is reported beside the
student's and the verifier's reward's role is the next section's RLVR;
on-policy distillation copies the teacher's errors, which is why the chapter
says verifier accuracy is reported, never KL alone.

### Return-to-Go and Discount-Zero Estimators in Detail <a id="opd-estimators-math" name="opd-estimators-math"></a>

The gradient $\nabla\_\theta D\_{\text{KL}}(Q\Vert P) = -\mathbb{E}\_{Q}[\sum\_t G\_t \nabla\_\theta \log Q\_\theta(y\_t\mid s\_t)]$ is exact with $G\_t$ the suffix sum; the two estimators differ
in which part of $G\_t$ they use. The **return-to-go** estimator uses $G\_t = \sum\_{t' \ge t} r\_{t'}$; the
**discount-zero per-token** estimator uses $r\_t$ only. The difference is the
future reward's effect on the current token's score: the current action
changes the distribution of future states and hence the expected future
rewards, and the return-to-go's weight includes that effect while the
per-token weight does not. In an MDP the effect is the state-distribution
term: changing the action at t changes $P(y\_{t+1}\mid s\_{t+1})$'s state distribution and the
future rewards' expectation. The discount-zero estimator is unbiased only for
the gradient at fixed states (the per-token cross-entropy on a fixed state
distribution), not for the sequence reverse KL.

The bias's size depends on how much the action changes the future. On the
tabular toy the two estimators have cosine about 0.98 and relative difference
about 0.3: the per-token estimator's direction is close to the true gradient's
but its magnitude misses about a third. The magnitude missing is the
state-distribution term's share; the direction's closeness is the reason the
cheap estimator still trains. The exact gradient is checked against finite
differences to $10^{-8}$ on the toy, and the KL identity to $10^{-10}$ with a random
reference. The notebook's `d2l.opd_loss(mode='full')` computes the return-to-go estimator; `mode='sampled'`
computes the sampled-mode version; the exercise's finite-difference check is
the referee.

The score-function estimator's variance is the other half. The gradient's term
$\hat{G}\_t \nabla\log Q$ has the reward's variance times the score's; a baseline $b(s\_t)$ that depends
on the state reduces the variance without changing the expectation (the
zero-mean lemma). On-policy distillation's reward is dense already; the
natural baseline is the average future reward predicted by the teacher or a
learned value, which is the critic the section says it does not need: the
method has no learned value function because the dense reward's variance is
acceptable in the notebook's scale, not because a baseline is useless. The
exercise's baseline comparison is the measurement; a leave-one-out group
baseline could be borrowed from GRPO across samples of the student's response,
but the sample size of the on-policy method is one response per prompt, so a
group baseline would need multiple samples and the method's cheapness's
premise is one sample. This is the trade the cost ledger prices.

The ratio and the off-policy correction apply when the samples are stale. If
the samples come from a policy $\mu \ne Q\_\theta$ (the sampling student is older than the
current student, the asynchronous layout), the importance ratio $\rho\_t = Q\_\theta(y\_t\mid s\_t)/\mu(y\_t\mid s\_t)$ weights
the score; the truncated or clipped ratio of [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) bounds the variance at the
price of the bias. A stale rollout with no ratio is biased by the policy's
drift; the notebook's asynchronous cell reports the ratio's distribution. The
ratio's denominator must be the sampler's log-probability at the sampling
version, not the trainer's recomputation unless the recomputation is on the
same version.

The two estimators' practical cost is the same in the forward pass (both need
the sampled tokens and the teacher's scoring); the difference is the weighting
of the gradient. The return-to-go's suffix sums are computed as an einsum over
the response; the per-token's loss is the token-wise product. The numerical
difference is that the suffix sum grows with the length and the response's
final tokens have the full sum; the per-token's weights are bounded by the
per-token reward. The chapter's claim's direction (on-policy beats offline at
matched tokens) is measured with the return-to-go estimator; a comparison that
mixes estimators is not the claim.

### DAgger, the Soft Teacher and the Error Bounds in Detail <a id="opd-dagger-detail" name="opd-dagger-detail"></a>

The DAgger bound's setup has an expert policy and a learner that is trained on
the expert's labels at the states the learner visits. The two conditions of
the proposition in [Quadratic and Linear Error Growth](20_chapter_reinforcement-learning-02-exploration.md#subsec_il_error_bounds) are: (i) the per-step disagreement ε is bounded on
the expert's states — the classic behavior-cloning bound, whose shortfall over
T steps is at most $\varepsilon T(T+1)/2 \le \varepsilon T^2$; and (ii) the disagreement is bounded by $u\varepsilon$ on the
learner's own states, which gives the linear $u\varepsilon T$. Behavior cloning's training
distribution is the expert's states, so its loss bounds the disagreement on
the expert's states (condition (i)) and leaves condition (ii) unverified; the
compounding error of the learner's own states is the term that can grow
quadratically. DAgger's loss is on the learner's state distribution, so it
bounds condition (ii) directly; the linear bound follows. On-policy
distillation's expectation is under the student's states with the teacher as
the soft expert, so it is the DAgger condition.

The soft teacher's version needs a per-state disagreement definition. For an
action distribution the disagreement can be the total variation between the
teacher's and the student's distributions at the state; the hybrid argument
sums the per-step variations, and the terminal regret for a reward in $[0, 1]$ is
at most the sum's terms, which with the bound $TV(P, Q) \le \sqrt{D\_{\text{KL}}(P\Vert Q)/2}$ (Pinsker) is $\sqrt{D\_{\text{KL}}(P\Vert Q)/2}$ for a
single step and the hybrid argument's sum over steps for the sequence. The
chapter's statement is that the regret is bounded by the total variation, at
most the Pinsker bound, and by the hybrid argument; the proof is [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation)'s and is
not re-proved. The notebook's toy reaches the teacher within total variation
$10^{-6}$ by gradient descent; the toy's horizon is short and the bound's constants
are not the point.

What the bound does not say is as important as what it says. It does not say
that on-policy distillation removes compounding error: the quadratic term
belongs to the model where one deviation irreversibly loses the remaining
reward, and such models exist in language (a wrong bracket ending the answer
is irrecoverable). In that model the per-step disagreement on the learner's
states is unbounded or the future reward's expectation is discontinuous, so
the condition (ii) hypothesis fails and the linear bound does not apply. For a
soft teacher the student can leave the teacher's path and return — the model
of a learner that makes a recoverable slip — and then the DAgger-like bound
holds with the condition (ii) constant. The section's statement — "shows the
bound instead of claiming it vanishes" — is the honest reading: the bound is a
theorem under conditions, and the conditions are the assumptions about the
environment and the teacher.

The offline/on-policy comparison is the two conditions' empirical face.
Offline distillation's prefixes are the teacher's; its loss bounds condition
(i). Its accuracy can be good on the teacher's states and fail on the
student's (the first-bad-token figure's jump). On-policy distillation's
prefixes are the student's; its loss on the student's states bounds condition
(ii) and its accuracy on the student's own failure states is the difference.
The notebook's toy compares offline and online reverse KL over 20 seeds and
reports the paired count (online lower in 16 of 20 in the author's run); the
count is re-measured, not assumed. The figure is read for its paired count;
the individual seeds' curves are noisy.

The bound's use in the evaluation is the reason for the unseen-template and
harder sets: an on-policy method's accuracy on the training distribution can
hide its behavior on the states the student's own errors lead to; the harder
test's problems are the states the student's errors reach. The evaluation's
per-token reverse KL by position (`fig_lm_opd_position_kl`) is the diagnostic: the KL is flat until
the first bad token then jumps; a method whose KL stays flat longer has a
better condition (ii) constant empirically. The figure's threshold is $\log 10^{-3}$ for
the first-bad-token; the notebook's position-KL curve is the diagnostic set.

### Prefix Mixing, GKD, OPSD and Privileged Teachers <a id="opd-prefix-detail" name="opd-prefix-detail"></a>

The prefix/label table is the family's map, and the rows' distinctions are the
design choices. **SFT** uses human prefixes and hard human labels;
**sequence-level KD** uses the teacher's sampled full sequences and the
sampled tokens; **forward KL on the teacher's prefixes** uses the teacher's
prefix at every position and its distribution; **GKD with mixing α** uses
the student's prefix with probability α and the teacher's with 1−α, with the
teacher's distribution as the label and the generalized JSD as the divergence;
**on-policy distillation** uses the student's prefixes and the teacher's
log-probability minus the reference's as the per-token reward; **GRPO** uses
the student's samples and a verifier's scalar reward; **OPSD** uses the
student's prefix and a teacher with a privileged context. The rows' ordering
is by who generates the state distribution: the teacher's path (rows 2–4), the
student's path (rows 5–7), and the human corpus (row 1).

GKD's mixing is the interpolation between the teacher's path and the
student's. With probability α the prefix is the student's, with 1−α the
teacher's; the loss at that prefix is the generalized JSD with mixing
coefficient λ (the chapter's α is the prefix mixing, the JSD's parameter is a
separate λ in the paper; the chapter's notation writes the mixing α and the
JSD's mixing separately to avoid the confusion). The paper's schedule moves α
from the teacher's prefix (α = 0, the offline forward KL) to the student's (α
= 1, the on-policy signal) as training proceeds: the teacher's prefixes give
reliable grading early, the student's prefixes give the on-policy correction
late. The schedule's endpoint α = 1 with the reverse divergence is this
section's on-policy method; the endpoint α = 0 with the forward divergence is
[Section 26.1](#sec_lm_distillation)'s. The interpolation's choice is a hyperparameter; the chapter's table
records the endpoints and the section's notebooks run the on-policy endpoint.

OPSD is the privileged-teacher variant. The student's prompt has no hint; the
teacher's prompt may contain a privileged context — a hint, a solution, a
fuller problem statement — and the teacher's log-probability of the student's
sampled tokens is the reward. The student's prompt must never contain the
hint: `d2l.privileged_prompt` asserts the student's prompt has no privileged content, and the
evaluation is question-only. The method is a way to use a stronger teacher or
a teacher with information the student does not have; the risk is that the
teacher's distribution copies an answer the student could not produce from its
prompt, which is a shortcut rather than a signal. The OPSD arm may be null —
the notebook says so — and it stands as the cautionary example and the open
exercise's baseline. The privileged context's contents are the design's
question: a hint that the student could find is a legitimate teacher; a
solution the student can only copy is a shortcut.

Self-distillation with a privileged context is the same shape with the teacher
being the student with more context (a longer prompt, a hint, its own earlier
reasoning). The student-teacher gap's source is the difference of the
contexts, not the parameters; the method's value is a dense reward from a
model of the same size with the context. The chapter's OPSD arm's teacher is
the chapter's teacher with privileged context; the extension's self-teacher is
the exercise.

The family's rows' divergence choices are the sixth column's content: the
on-policy row's reverse KL, the GKD's JSD, the forward KL row's forward
divergence, the sequence-level's one-sample forward. The direction's
mass-covering or mode-seeking behavior is [Section 26.1](#sec_lm_distillation)'s table; the on-policy method's
reverse KL is mode-seeking and the student concentrates on the teacher's
modes. The prefix's source and the divergence's direction are separate
choices; the table's rows pick one point each in the product of the choices. A
method not in the table (for example a forward KL on student prefixes with a
reverse estimator) is a different cell; the table is a map, not an exhaustive
list.

### The Cost Ledger: Tokens, FLOPs and Wall-Clock <a id="opd-cost-detail" name="opd-cost-detail"></a>

The cost comparison of on-policy distillation and RL has two bookkeeping
differences. The first is the sample count per prompt: on-policy distillation
samples one response per prompt, GRPO samples K = 8, so at equal prompts and
equal steps the GRPO arm generates eight times the tokens. The second is the
teacher's scoring: on-policy distillation scores each sampled response with
the teacher, a full forward pass over the response's tokens (a prefill of the
prefix plus the response, compute-bound at $2 N\_{\text{ne}}$ FLOPs per token), while GRPO
needs no teacher but needs the verifier (cheap) and the group's sampling. The
ledger of [Section 26.1](#sec_lm_distillation) charges $2 N\_{\text{ne}}$ per scored or generated token and $6 N\_{\text{ne}}$ per trained
student token; the on-policy arm's cost is the student's generation (decode,
$2 N\_{\text{ne}}$ FLOPs per token but memory-bound), the teacher's scoring ($2 N\_{\text{ne}}$ per token,
compute-bound), and the student's training ($6 N\_{\text{ne}}$ per token); the GRPO arm's is
the student's K-sample generation, the verifier's time, and the student's
training on the K responses.

The matched-tokens comparison is the claim's axis. At matched generated
tokens, the on-policy arm's one sample per prompt versus GRPO's eight means
the on-policy arm sees more prompts for the same tokens; its teacher scoring
adds teacher FLOPs per token which GRPO does not have. The FLOPs' total: an
on-policy step with 64 prompts and 512-token responses generates $64 \cdot 512 = 32{,}768$ student
tokens; the teacher scoring of the same tokens at $N\_{\text{ne}}(8\text{B}) \approx 6.9 \times 10^9$ is $2 \cdot 6.9 \cdot 10^9 \cdot 32{,}768 \approx 4.52 \times 10^{14}$ FLOPs; the
student's training (1.7B's $N\_{\text{ne}} \approx 1.4 \times 10^9$) is $6 \cdot 1.4 \cdot 10^9 \cdot 32{,}768 \approx 2.75 \times 10^{14}$; the student's generation is $2 \cdot 1.4 \cdot 10^9 \cdot 32{,}768 \approx 9.2 \times 10^{13}$ FLOPs
but its wall-clock is the decode's memory-bound time. The GRPO step with 16
prompts and K = 8 samples of 512 tokens also generates $16 \cdot 8 \cdot 512 = 65{,}536$ tokens, twice the
on-policy step's tokens; ``tab_lm_opd_cost`` normalizes by the generated
tokens to compare the arms' token budgets to reach 80% of the best final
accuracy.

The all-in cost includes the teacher's generation where the teacher's samples
are the arm's data. The on-policy arm's teacher scoring is in the loop; the
offline arm's teacher's top-32 cache is a one-time cost amortized over its
training; the sequence-level arm's teacher samples are generated once. The
chapter's `tab_lm_opd_cost` has the "student tokens" column and the "all-in" column; a
reader comparing an offline arm with an on-policy arm must use the all-in
column, because the offline arm's cheap student tokens hide the teacher's
cache cost. The chapter's `d2l.ComputeLedger` counts the tokens and the FLOPs; the teacher's
FLOPs and the student's are separate columns.

The wall-clock ordering can disagree with the FLOPs ordering. The student's
generation at batch 64 is decode: each token is a forward pass at the batch's
width, memory-bound until the batch reaches the ridge; the teacher's scoring
is a prefill over the response tokens, compute-bound; the student's training
is the forward-backward, compute-bound. The on-policy step's wall-clock is
generation (memory-bound) + teacher's scoring (compute-bound) + training; the
GRPO step's is K times the generation at its batch's width + training over
the K responses. A layout can be cheaper in FLOPs and slower in wall-clock
when the decode batch is small; the chapter's rule is that every FLOP axis has
a wall-clock companion, and the notebook's `d2l.PhaseTimer` records the phase seconds. The
ledger reports both columns; the claims use the tokens axis and report the
wall-clock beside.

The token budget's calibration is the comparison's fairness. The notebook
calibrates the generated-token budget so that the GRPO arm takes about one
hour on one A100; the on-policy arm's budget is the same generated tokens, not
the same steps or the same wall-clock. The `tab_lm_opd_cost` reports the tokens to reach 80%
of the best arm's final accuracy as the budget's measure: a budget normalizes
the comparison's axis, the accuracy threshold normalizes the target. The arms'
step counts differ (the on-policy arm 64 prompts per step, the GRPO 16 prompts
by $K=8$ samples), so equal steps are not equal work; the chapter says so and
the exercise's equal-wall-clock comparison is the complement.

The memory cost is the third axis. The T2 student's weights are 1.7B at 16
bytes per parameter? The adapted LoRA's memory is the base's bf16 plus the
adapters; the teacher's 8B at bf16 is about 16 GB; the notebook's "weights are
23.3 GB resident" is the student plus teacher plus the engine's copy; if the
peak exceeds 38 GiB the scoring's micro-batch and the engine's `gpu_memory_utilization` shrink, the
teacher swaps to Qwen3-4B (8.04 GB bf16, 3.6B non-embedding). The memory plan
is the deployment's T2 constraint; the ledger's memory column is the "23.3 GB"
and the fallback is stated.

### Numerics, Log-Probabilities and the Trainer-Sampler Gap <a id="opd-numerics" name="opd-numerics"></a>

The reward is a difference of two log-probabilities, and its numerics are the
log-probability computations' numerics. The teacher's log-probability of the
sampled token is a log-softmax over 151,936 entries; the student's is the
same; the subtraction's rounding is at the log-probabilities' precision. In
bf16 the log-softmax's error is larger than fp32's, and the reward's
difference at a near-zero per-token KL can be dominated by the error; the
chapter's reward computation uses fp32 log-softmax over the bf16 logits, and
the check `d2l.token_logprobs` against `F.cross_entropy(reduction='none')` to $10^{-6}$ is the fp32 guard. A reward computed in bf16
shows a noisy per-token KL floor; the position-KL figure's flat region's
height is partly the precision's floor.

The trainer-sampler gap is the second numerical fact. The engine that sampled
the response and the trainer that computes its log-probability differ by the
kernels, the precision and the attention backend; even at the same weights the
log-probabilities differ by a bf16 gap. The on-policy reward uses the
teacher's log-probability and the reference's; the student's sampling's
log-probability is not in the reward (it is the score's denominator of the
gradient). The ratio, when the samples are stale, uses the trainer's current
log-probability over the sampler's — and the denominator must be the sampler's
at the sampling version. The notebook's check of the trainer's
log-probabilities of 32 sampled responses against the sampler's within the
staff tolerance is the gap's measurement; the gap is the floor of any
ratio-based correction, as in [Section 25.5](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rl_systems).

The engine's log-probabilities and the trainer's recomputation: vLLM's
log-probabilities differ from the trainer's; the notebook recomputes them
under `no_grad` and charges the recomputation to the ledger. The recomputation is a
student's forward over the sampled response tokens, $2 N\_{\text{ne}}$ per token; the vLLM's
returned log-probability is free but the gap can be larger than the tolerance.
The choice's cost and precision trade is the same as the RL's
old-log-probability choice; the chapter's version uses the trainer's
recomputation for the precision and the ledger's honesty.

The template's first-token effect is the third numerical detail. The teacher's
log-probability of the first response tokens depends on the template: Qwen3's
non-thinking template inserts an empty `<think></think>` block; the part's `d2l.CHATML_V1` does not. The
first-token rewards computed under the teacher's template and the student's
template differ; the notebook's cell prints the teacher's log-probability of
the first 8 response tokens with and without the empty think block. The run
fixes the template for both the teacher's scoring and the student's sampling;
a mismatch's error is a constant offset at the first tokens' rewards that the
per-token KL's figure shows. The template equality is checked for the student
at the same tokens: the teacher's scoring must be at the student's
tokenization of the same rendered text.

The temperature and the reference's log-probabilities. The reward's teacher
log-probability is at the teacher's scoring temperature (which should equal
the distillation's target temperature, not the sampling temperature of the
student's responses); the sampling temperature affects the samples' diversity
but the reward is the teacher's conditional at the sampled tokens, independent
of the sampling's temperature except through the tokens. The reference's
log-probability is the S0 or the sampling student's at the same tokens and
temperature. The notebook's check of the KL identity with a random reference
to $10^{-10}$ is the numerical guard; the `d2l.opd_loss` fixture to $10^{-10}$ is the estimator's.

The truncation's numerics: a response cut by the 512-token cap has no
end-of-sequence token; the teacher's log-probability of the sequence is the
sum over the produced tokens only; the return-to-go's last token's reward is
the last token's log-ratio without an end token's term. The truncated
responses are counted in the logs and the estimator's treatment is stated; a
response's reward that is not the complete sequence is a biased estimate of
the sequence reward, and the bias's direction is the truncation's. The
notebook's truncation-bias exercise is the measurement.

### Evaluating On-Policy Distillation: Splits, Metrics and Claims <a id="opd-eval" name="opd-eval"></a>

The evaluation's data splits are the chapter's: the `chain` train split streamed
for training; 500 problems each of `test_unseen_templates`, `test_harder` and GSM8K test (public) for
evaluation. The unseen-template split's problems use templates not in the
training; the harder split's are harder; the GSM8K test is the in-distribution
public benchmark. The three splits' roles: the unseen templates test the
generalization from the training's templates; the harder set tests the length
and complexity; GSM8K test is the number comparable with the literature. The
three are reported together because a method's advantage on one can be a
template's effect.

The metrics are the vector the section's summary lists: accuracy on the three
splits, mean response length, the per-token reverse KL to the teacher, the
unparsable fraction, generated tokens, teacher tokens, FLOPs and wall-clock.
The accuracy is exact match on the extracted integer (`#### <integer>` format); the
unparsable fraction is the responses without the format (a response the
verifier cannot score); the mean length is the response length; the per-token
reverse KL is the teacher-student divergence estimate on the student's
samples. The KL alone is not the claim: the section says "verifier accuracy is
reported, never KL alone", because the student can have low KL to a wrong
teacher. The teacher's own accuracy is reported beside the student's.

The protocol: eight evenly spaced evaluations over a generated-token budget
calibrated so that the GRPO arm takes about one hour on one A100; three seeds
per arm; AdamW at $10^{-4}$; rollouts at temperature 1.0, responses at most 512
tokens; evaluation greedy. The matched-tokens axis is the generated tokens;
the eight evaluations give the accuracy-versus-tokens curve. The claims:
on-policy distillation reaches the offline arm's accuracy at fewer generated
tokens, stated only if the paired interval excludes zero for at least two of
three seeds and the seed ranges do not overlap; otherwise the table says
"unresolved". The `tab_lm_opd_cost`'s tokens to 80% of the best final accuracy is the
headline's number.

The confounders the design controls: the student S0 is the same for every arm
(a one-epoch SFT on 500 teacher samples teaching the format); the teacher is
the same Qwen3-8B; the prompts and the tokenizer are the same; the data stream
is the same; the optimizer and learning rate are the same; the evaluation is
the same three splits. The arms' differences are the objective (offline
forward KL vs on-policy reverse KL vs GRPO's verifier vs OPSD's privileged
teacher). The teacher's accuracy is the ceiling: the student's accuracy can be
below the teacher's and the on-policy method copies the teacher's errors. The
GRPO arm's verifier is exact on the training problems; its accuracy's ceiling
is the task's, not the teacher's.

The statistical claim rule is the chapter's. A paired interval over the
evaluation items? The three splits' items are the same across arms; the paired
bootstrap over the items gives the difference's interval; the seeds' ranges
give the training's variance. The claim requires both the paired interval
excluding zero and the seed ranges not overlapping, for at least two of the
three seeds. The T1 reduction's claim is limited: the correctness of the
estimator code and a written report, never a gain threshold, because 40 online
steps on a 0.6B model give a change the noise can swamp. The T2's claim is the
accuracy-versus-tokens curve's separation.

The reproducibility fields are the notebook's manifest: the student and
teacher revisions, the tokenizer, the template, the S0 checkpoint (`lm-opd-student-sft0`), the
prompts' split seeds, the sampling temperature, the response cap, the
optimizer and learning rate, the three seeds, the eight evaluations' token
grid, and the wall-clock and FLOPs' ledger. A table without the teacher's
revision or the token grid is not comparable; the section's tables print them.

### On-Policy Distillation in the Method Family <a id="opd-relations" name="opd-relations"></a>

On-policy distillation's relations to the chapter's other methods are the rows
of the prefix table and the cost ledger's comparisons. Against **offline
distillation**, the difference is the state distribution: the offline method's
prefixes are the teacher's and its loss the forward KL; the on-policy method's
prefixes are the student's and its reward the per-token log-ratio. Against
**sequence-level KD**, the difference is the label: the sample arm's label is
the teacher's sampled token and its prefixes are the teacher's sequences; the
on-policy arm's label is the dense log-ratio at the student's own tokens.
Against **SFT**, the on-policy method's teacher is a distribution with the
reference's log-probability subtracted; SFT's is a hard label. Against **GRPO
with a verifier**, the reward is dense and from the teacher, not sparse and
from a checker; the sample count is one per prompt, not K; the critic is
absent in both (GRPO's group baseline is the baseline).

The dense reward's virtue and vice are the teacher's. The dense reward labels
every token the student produces, including the recovery tokens the offline
teacher's samples never contain; that is the DAgger condition (ii) satisfied
and the method's claimed token advantage. The vice is that the teacher is a
model, not a verifier: its reward includes its errors and its biases (length,
format, sycophancy; the reward-model sections' exploits apply to a teacher as
a reward). A teacher's log-probability rewards the teacher's style; a student
distilled from it copies the style. The verifier's reward is exact but sparse;
the chapter's comparison is the token cost of the density versus the
verifier's exactness. The next section's RLVR uses the verifier; the two can
be composed: an RL with a verifier's terminal reward plus a teacher's
per-token KL is the KL-regularized RL where the reference is the teacher, the
RLHF of [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo) with the teacher as the reference.

On-policy distillation as the last stage after RL is the exercise's open
direction. RL with a verifier improves the task accuracy but changes the
distribution; a final on-policy distillation from the teacher can restore the
teacher's style or calibrate; the reverse order (distillation then RL) is the
chapter's staged pipeline's first stage. The direction's evaluation is the
same accuracy-versus-tokens curve plus the general suite; the exercise's
comparison is the study.

The relation to **test-time compute** is the choice of when to spend tokens.
On-policy distillation trains a small student to match a teacher; the
test-time methods of the later sections sample many answers or reason longer.
A distilled student can be the sampler for the test-time methods; the
teacher's advantage may be in the weights or in the test-time tokens, and the
cost ledger's comparison is the currency. The chapter's scope: this section's
teacher is a model distribution; the test-time sections' teachers are the
verifiers and the sample counts.

The method's **temperature's** argument: the reward's log-ratio at temperature
1 versus a scaled temperature is the β's; the method's default is 1. A teacher
at a low temperature's reward is sharp; the student's reverse KL fits the
mode. The temperature's choice is the objective's hyperparameter; the
chapter's table's "reverse KL" row's default is the teacher's ordinary
distribution.

### Worked Cases: The Estimators, the Budget and the Bounds <a id="opd-worked" name="opd-worked"></a>

A worked response of length 3 makes the suffix sums concrete. Let the
per-token rewards be $r\_1 = 0.5$, $r\_2 = -1.0$, $r\_3 = 2.0$ (log-ratio nats). The returns-to-go are
$G\_1 = 0.5 - 1.0 + 2.0 = 1.5$, $G\_2 = -1.0 + 2.0 = 1.0$, $G\_3 = 2.0$; the return-to-go estimator weights the three tokens' scores by
$(1.5, 1.0, 2.0)$, the discount-zero estimator by $(0.5, -1.0, 2.0)$. The sequence reward's sum is 1.5; the
score-function gradient is the sum of $G\_t \nabla\log Q(y\_t)$ times minus one. The difference
between the estimators is the future rewards' contributions to the earlier
tokens' weights: token 1's weight 1.5 includes the future $-1 + 2 = +1$; token 2's
1.0 includes the future $+2$; the discount-zero's weight's missing terms are
the state-distribution effect. The KL identity's check: $\sum\_t r\_t = 1.5$; the sequence
reverse KL's estimate with the reference's log-ratio's terms is the sample's
R; the expectation over many samples approaches the KL, and the notebook's
identity test to $10^{-10}$ is the exact check with a random reference.

The budget's worked numbers: 64 prompts times 512 tokens is 32,768 generated
student tokens per on-policy step; the teacher's scoring at $N\_{\text{ne}} \approx 6.9 \times 10^9$ is $2 \cdot 6.9 \cdot 10^9 \cdot 32{,}768 = 4.52 \times 10^{14}$ FLOPs;
the student's training at $N\_{\text{ne}} \approx 1.4 \times 10^9$ is $2.75 \times 10^{14}$ FLOPs; the student's generation is $2 \cdot 1.4 \cdot 10^9 \cdot 32{,}768 = 9.17 \times 10^{13}$
FLOPs (memory-bound in wall-clock). The GRPO step with 16 prompts and K = 8
samples of 512 tokens generates 65,536 tokens: twice the on-policy step's
tokens; at one-hour calibration the GRPO arm's steps are fewer. The tokens to
80% of the best final accuracy (`tab_lm_opd_cost`) compares the arms on the generated-token
axis: the on-policy arm's one-sample-per-prompt gives it more prompts per
token; the teacher's scoring's FLOPs are its extra cost.

The DAgger bounds' numbers: with per-step disagreement ε = 0.1 and horizon T = 10,
the condition (i) bound $\varepsilon T(T+1)/2 = 0.1 \cdot 55 = 5.5$ versus $\varepsilon T^2 = 10$, the shortfall 's bound at most 10; the
condition (ii) bound $u\varepsilon T = 0.1 \cdot 10 = 1$ if u = 1. The linear bound is 5.5 times smaller than
the quadratic at these numbers; the ratio grows with T. For a soft teacher
the disagreement's per-step total variation is the analogue of ε; the Pinsker
bound $\sqrt{D\_{\text{KL}}/2}$ at $D\_{\text{KL}} = 0.02$ nats is $\sqrt{0.01} = 0.1$; the numbers show the bound's scale, not a
prediction of the language model's accuracy.

The two-estimator toy's numbers: on the tabular toy with vocabulary 3 and
length 3, the return-to-go gradient and the discount-zero gradient have cosine
about 0.98 and relative difference about 0.3; the finite-difference check to
$10^{-8}$ is the exact gradient's referee; the KL identity's $10^{-10}$ is the
expectation's. The position-KL figure's threshold $\log 10^{-3}$ is the first-bad-token
marker: a per-token KL above the threshold at position t marks the first bad
token; the figure's flat-then-jump shape is the offline failure's picture. The
worked cases are the arithmetic a reader checks before trusting the tables;
the section's numbers and the checks agree with them.

### The Practical Protocol: Choosing an Arm and Checking It <a id="opd-protocol" name="opd-protocol"></a>

A reader who wants to run on-policy distillation starts from the student's
checkpoint and the teacher's, and the protocol's first step is the S0 warm-up:
a small SFT on a few hundred teacher samples teaches the response format and
gives the student a non-degenerate starting distribution. The notebook's S0 is
a one-epoch SFT on 500 teacher samples, committed as `lm-opd-student-sft0`; every arm starts
from it. The warm-up matters because the first-token rewards and the
parsable-answer rate at the raw base model are poor; the on-policy reward on
an unparsable response is the teacher's log-probability of gibberish, which is
a poor signal. The warm-up's size and the format's specification are the
protocol's first hyperparameters; the exercise's S0 comparison is the control.

The teacher's scoring's engineering is the second step. The student samples at
temperature 1.0 with at most 512 tokens; the teacher scores the sampled tokens
with a prefill over the full sequence (the prompt plus the response),
computing the log-probability of each sampled token under the teacher's
distribution; the reward is the teacher's log-probability minus the
reference's at the same tokens. The teacher's forward is done at the same
tokenization the student sampled (the template equality check); vLLM's
log-probabilities differ from the trainer's and are recomputed under `no_grad` and
charged to the ledger. The scoring's batch size and the teacher's memory (8B
is 16 GB in bf16) are the T2's constraint; the Qwen3-4B fallback's 8.04 GB is
the swap. On the T1, the teacher Qwen3-1.7B with 32-token response batches
fits the 15 GiB slot.

The arm's training step is one sample per prompt, 64 prompts per step at T2;
the loss is the return-to-go estimator of the reverse KL; the optimizer is
AdamW at $10^{-4}$ with the student's LoRA rank 16 on all linear layers (17,432,576
adapter parameters). The generated-token budget is calibrated so the GRPO arm
takes about one hour; the evaluations are at eight evenly spaced points; three
seeds run per arm. The GRPO arm's K = 8, 16 prompts per step, the verifier's
exact reward and the clipped surrogate of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr); the offline arm's teacher
top-32 forward KL; the OPSD arm's privileged-teacher reward with the assertion
that the student's prompt has no hint.

The protocol's checks are the chapter's tests: the KL identity to $10^{-10}$ with a
random reference; the return-to-go gradient against finite differences to $10^{-8}$
on the toy; the token log-probabilities against `F.cross_entropy(reduction='none')` to $10^{-6}$; the trainer's
log-probabilities of 32 sampled responses against the sampler's within the
staff tolerance; `d2l.opd_loss(mode='full')` against TRL's `GKDTrainer` at β = 1 on identical logits to $10^{-5}$ in
fp32; the first-8-token teacher log-probability with and without the empty
think block. The checks precede the training's claims; a failed check stops
the run.

The run's reporting fields: S0's checkpoint, the teacher's revision, the
student's revision and LoRA settings, the tokenizer and template, the sampling
temperature and response cap, the optimizer and learning rate, the seeds, the
evaluation grid, the three splits, the metrics, and the ledger. The claim's
rule: on-policy distillation reaches the offline arm's accuracy at fewer
generated tokens only if the paired interval excludes zero for at least two of
three seeds and the seed ranges do not overlap; otherwise the table says
"unresolved". The T1's claims are limited to the code's correctness and a
written report; the T2's curve is the headline.

The protocol's variants: the `mode='sampled'` versus `mode='full'` (the sampled mode's one-sample
estimate of the reverse KL versus the full top-32 cache at the student's
tokens); a stale rollout's ratio; a different teacher's size; a temperature's
sweep. The section's arm list and the exercises' variants are the design
space; each variant changes one field of the protocol's report.

### Open Problems in On-Policy Distillation <a id="opd-open" name="opd-open"></a>

The teacher's errors are the first open problem. A teacher is not a verifier;
its distribution can be wrong on a problem, and the student's reverse KL to a
wrong teacher is a wrong answer learned confidently. The remedy is a stronger
or an ensembled teacher, a filtered teacher's data, or a verifier's reward
mixed with the teacher's dense signal. The mixed objective's form is the
KL-regularized RL with the teacher as the reference and a verifier's terminal
reward; its optimum is the tilted distribution toward the verifier's reward
and anchored at the teacher. The chapter's next section (RLVR) is the
verifier's side; the mixed method's evaluation is the open direction. The
teacher's calibration and its errors' structure (systematic on a category) are
the diagnostics.

The variance's reduction is the second. The return-to-go estimator's variance
grows with the response length and the dense reward's terms; the baseline is
the missing piece (the section says no critic, but variance reduction's
baselines are not necessarily learned critics). A baseline that is the
teacher's own expected future reward is computable from the teacher's
distribution; a group baseline over multiple samples per prompt is possible
but multiplies the sampling cost (the one-sample premise). The exercise's
baseline comparison is the measurement; the open question is which baseline is
cheap enough to keep the method's sample advantage.

The teacher scoring's cost is the third. The teacher's forward over the
student's responses is a compute-bound prefill; a larger teacher's scoring can
dominate the ledger. The possible reductions: a smaller teacher, a distilled
teacher (the teacher itself distilled), a cached teacher's representation (the
prefixes' KV caches reused), a teacher's head only (the student's hidden
states with the teacher's head, feature-level). The shared-prefix cache across
the student's prompts is the engineering direction: the teacher's scoring's
prefill includes the prompt, and the prompts' prefix caches can be reused
across the responses of the same prompt (one sample per prompt in this method
makes the prompt's cache reuse less valuable than K samples'). The cost
ledger's all-in column is the number to reduce.

The response length and the long reasoning traces are the fourth. The method's
512-token cap is short; a reasoning model's traces are thousands of tokens,
and the return-to-go's variance grows with the length. The truncation's bias
and the long-horizon's variance are the scaling's open questions; the
on-policy method's advantage (one sample, dense reward) persists, but the
teacher's scoring's cost and the reward's variance scale with the length. The
chapter's later sections' reasoning traces are the test bed; the on-policy
distillation's adaptation to long traces is the work.

The distillation and RL's scaling comparison is the fifth. The section's
hypothesis is the token efficiency; the chapter's scaling curve for RL
(accuracy against compute, the sigmoid of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)) is the RL's side; the on-policy
distillation's scaling curve is the method's. The comparison at the frontier's
scale is the open empirical question: at matched all-in FLOPs, which method's
accuracy is higher, and the accuracy's asymptote differs by how. The chapter's
T2's one-hour budget is small; the scaling's extrapolation is not a claim.

The safety and evaluation's open question is the last. A distilled student
copies the teacher's style and biases; an on-policy student's samples are the
student's own, so the teacher's reward's density labels them, and any exploit
the teacher's reward contains (length, format, sycophancy) is a dense reward's
exploit. The evaluation's unbiased referee is the [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization) machinery; the
distillation's claims should report the referee and the length, as the
reward-model sections do. The open direction is a teacher whose reward is
calibrated and debiased, or a mixed reward with a verifier's exactness.

### Checks, Tests and the Toy <a id="opd-checks" name="opd-checks"></a>

The section's checks are grouped into identity tests, estimator tests,
numerical tests and oracle tests. The **identity** tests: the KL identity $D\_{\text{KL}}(Q\Vert P) = D\_{\text{KL}}(Q\Vert \pi\_{\text{ref}}) - \mathbb{E}\_Q[R]$
to $10^{-10}$ with a random reference; the optimum at β = 1 is the teacher; the β's
general optimum's limits. The **estimator** tests: the return-to-go gradient
against finite differences to $10^{-8}$ on the toy; the discount-zero estimator's
cosine 0.98 and relative difference 0.3; the sampled mode's variance; the
ratio's no-drift limit at lag zero. The **numerical** tests: the token
log-probabilities against `F.cross_entropy(reduction='none')` to $10^{-6}$; the trainer-sampler gap on 32 responses;
the first-8-token teacher log-probabilities with and without the empty think
block; the fp32 log-softmax check. The **oracle** tests: `d2l.opd_loss(mode='full')` against TRL's `GKDTrainer`
at β = 1 on identical logits to $10^{-5}$ fp32; `d2l.token_logprobs` against `F.cross_entropy`; the `d2l.kd_topk_loss` check
from [Section 26.1](#sec_lm_distillation) for the offline arm.

The toy's specification matters for the checks' reproducibility. The tabular
toy's vocabulary is 3, the length 3, the teacher and the student are tables
over the 27 sequences, and the reward is the teacher's log-probability minus
the reference's; the estimator's gradient is a finite difference on the
27-entry distribution. The toy's numbers — cosine 0.98, relative difference
0.3, the finite-difference 0.98 agreement — are the chapter's; the check's
tolerance is $10^{-8}$ for the finite difference and $10^{-10}$ for the identity. The toy's
role is the mechanism's demonstration and the code's test; the toy's numbers
are not the language model's predictions.

The position-KL diagnostic's test is the first-bad-token figure. The per-token
reverse KL of the student's samples to the teacher is computed position by
position; the first position where it exceeds $\log 10^{-3}$ is marked the first bad
token; the figure's flat-then-jump shape is the offline distillation's
failure. The check is that the diagnostic's computation is the per-token KL's
sum's terms (the decomposition's per-position terms), and that the threshold's
choice is stated. The exercise's position-KL curve for the on-policy arm's
student is the diagnostic's comparison.

The checks' cost and precedence: the identity and estimator tests are CPU
fixtures, seconds; the numerical tests need the models, minutes; the oracle
tests need the TRL install; the training's claims come after all. The T1's
checks are the correctness of the estimator code and the two toy checks,
written in the report; the T2's are the full set. The check list is the
section's guard against the plausible-but-wrong: a reward with the wrong sign,
a KL with the reversed argument order, a template's mismatch, a ratio's stale
denominator — each has a test.

The toy's equations are the section's compact form: the sequence reward's sum,
the return-to-go's suffix, the score-function gradient, the optimum's tilted
form, the two estimators' variance and bias, the DAgger conditions' two
bounds. A reader who can reproduce the toy's numbers by hand has the section's
mechanics; the language-model's run is the same mechanics at the model's
scale.

### Variants and Extensions of On-Policy Distillation <a id="opd-variants" name="opd-variants"></a>

The method's variants change one of the four choices: the estimator, the
divergence, the teacher's reward's form, or the data's source. The
**full-distribution** variant scores the teacher's whole top-k distribution
at the student's sampled prefixes and computes the reverse KL's gradient
exactly at those positions (the `mode='full'` of the notebook), against the sampled
variant's one-sample estimate at the sampled tokens; the full mode removes the
sampling variance of the reverse KL at the price of the top-k cache at the
student's prefixes (the cache must be built on the student's samples, which is
the online cost) and of the forward's top-k storage. Its reverse KL's
gradient's expectation is the exact expectation at the visited states; its
variance is the students' prefixes' sampling only.

The **JSD** variant replaces the reverse divergence with the generalized JSD
with mixing α; the mixed divergence interpolates the mass-covering and
mode-seeking behavior; the optimal α is a hyperparameter, chosen on the
development set (the section's default is the reverse KL's α = 0 limit). The
**forward-KL-on-student-prefixes** variant is a different point: the forward
divergence on the student's prefixes is not the sequence forward KL (the
latter's expectation is under the teacher's prefixes) and is not the reverse
KL; it is a hybrid whose optimum is not the teacher unless the prefixes'
distribution is also the teacher's. The table's rows are the well-defined
points; a variant not in the table should be checked against the decomposition
before it is named.

The **teacher's reward's forms** vary: the teacher's log-probability minus the
reference's (the section's), the teacher's log-probability with no reference
(the reference equal to the uniform vocabulary), the length-normalized
log-probability (the per-token mean), or a length penalty added to the reward.
The length normalization changes the objective: the sequence reward's
per-token mean makes the reward of a long response comparable with a short
one's; the length penalty prices the length; and the teacher's distribution's
temperature is the reward's scale (the β). The teacher's reward's form is the
objective's design; the chapter's main arm uses the log-ratio at β = 1.

The **data's source** variants are the on-policy samples (the section's), a
mixture of the student's and the teacher's prefixes (GKD's mixing), a stale
student's samples (the asynchronous variant with the ratio), or the student's
samples with a privileged teacher's context (OPSD). The mixed-prefix variant's
schedule from the teacher's to the student's is the warm-up's alternative; the
stale variant's ratio's correction is the systems section's; the privileged
variant's hint is the data's information. The data's source is the row of the
prefix table's column and the variants' comparisons must match the source.

The **multiple-teacher** variant's reward is a combination of several
teachers' log-ratios (a mean, a minimum, a mixture): a minimum over teachers
is the pessimistic combination the reward-model ensembles of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization) use; a mean
is the average teacher; the teachers' agreement's variance is the uncertainty.
The **self-teacher** variant uses the student's own later checkpoint or its
longer-context version as the teacher; the difference is the context or the
training's improvement. The **verifier-mixed** variant adds a terminal
verifier reward to the dense teacher reward: the objective becomes the
KL-regularized RL with the teacher as the reference and the verifier as the
terminal reward; the KR's optimal tilted distribution is toward the verifier
and anchored at the teacher. The mixed reward's per-token form is the
teacher's reward plus the verifier's reward at the last token, which is the
PPO-RLHF's reward of [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo) with the teacher's log-ratio as the KL's reference;
the section's next section is the verifier's side.

The **implementation** variants concern the teacher's scoring and the weight
sharing. The teacher can score with a full forward over the response's tokens
(the section's), with a cached prefix for the prompt (the prompt's KV cache
reused across the responses of the same prompt), or with the teacher's head on
the student's hidden states (a feature-based approximation). The first is the
exact reward; the second is the same reward with cheaper prefill; the third is
a different (and possibly wrong) reward, because the student's hidden states'
distribution differs from the teacher's. The notebook's ledger charges the
exact scoring; the cache variant's saving is the prompt's prefill's share of
the teacher's cost, which is the `u/(c_0+...)` ratio of [Section 27.3](11_agents.md#sec_lm_agent_loops)'s context arithmetic applied
to the teacher's scoring. A prefix cache is valid only if the template is
prefix-stable, the same condition as the agent's.

The **scale** variants: teacher and student sizes, the response length's cap,
the number of prompts per step, the learning rate's schedule, the LoRA rank,
the seeds. The section's numbers are one point; the scaling's curves are the
open problem. The **safety** variants: the teacher's reward can be debiased
(the length residualization of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization)) or the student's samples filtered; the
distilled student's refusal behavior is the teacher's, which the safety
evaluation of [Section 25.7](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_safety) measures. The variants are the design space; the section's
measured point is the on-policy distillation with the reverse KL at β = 1 on
the student's samples with one sample per prompt.

The section's final summary is a checklist for running the method. Start from
an S0 checkpoint whose format the student can produce; sample once per prompt
from the student at temperature 1.0 with the response cap; score the sampled
tokens with the teacher under the student's template and tokenization, minus
the reference's log-probabilities; form the per-token rewards and the
returns-to-go; take the score-function gradient; compare at matched generated
tokens against the offline arm and GRPO, with the three splits and the three
seeds; report the teacher's accuracy, the student's accuracy, the length, the
KL and the ledger; and state the claim only under the paired interval and
seed-range rule. A run that skips the S0 warm-up, mixes templates, or compares
at matched steps is not the section's comparison; the checklist is what makes
the run comparable.

The worked numbers and the checks make the section's method reproducible at
the notebook's scale. The toy's suffix sums $(1.5, 1.0, 2.0)$ against $(0.5, -1.0, 2.0)$, the
finite-difference agreement, the KL identity, the training step's 32,768
generated tokens, the teacher's $4.52 \times 10^{14}$ FLOPs, the cosine of 0.98 and the relative
difference of 0.3, the two conditions' bounds at ε = 0.1 and T = 10 and the Pinsker
bound at a KL of 0.02 nats are the numbers a reader can check. A reported
on-policy distillation result that contradicts one of them has a different
convention or an error; the section's tables agree with them.

The section's scope is one student-teacher pair and one prompt distribution;
the method's name is broader than the experiment. A reader who applies it
elsewhere should bring the pair, the prompt set, the reference, the
temperature and the matched-token budget into the report, because each changes
the objective or the comparison. The section's claims are the numbers it
measured; the method's general claim — that a dense teacher's reward on the
student's own prefixes is a cheaper signal than a sparse verifier's — is the
hypothesis the cost ledger and the three-split comparison test.

A last note on the section's reading: the worked cases and the checks are the
part a reader can verify without a GPU. The toy's suffix sums, the
finite-difference gradient, the KL identity, the Pinsker bound and the FLOP
arithmetic are all arithmetic on the section's numbers; a reader who
reproduces them by hand can then read the T2's curves with the checks in mind.
The language model's curves are noisy; the arithmetic is not.

The section's numbers and its checklist are the reproducible core of on-policy
distillation: the student's own prefixes, the teacher's dense reward, the
return-to-go gradient, and a comparison at matched generated tokens against
the offline and verifier-reward arms. Everything else in the method's name
refers to its variants, and each variant changes one field of the checklist.

### What the Notebook Measures <a id="opd-notebook" name="opd-notebook"></a>

The notebook asks whether, at matched generated tokens, offline distillation,
on-policy distillation and GRPO compare as the hypothesis predicts on unseen
templates and harder problems, and whether the ranking survives an all-in FLOP
count.

The T2 student is Qwen3-1.7B-Base with a rank-16 LoRA on all linear layers
(17,432,576 adapter parameters) and the teacher is Qwen3-8B in non-thinking
mode. Every arm starts from S0, a one-epoch SFT of the student on 500 teacher
samples that teaches the `#### <integer>` format, committed as `lm-opd-student-sft0`. The `chain` train split is
streamed; evaluation uses 500 problems each of `test_unseen_templates`, `test_harder` and GSM8K test
(public). Rollouts are at temperature 1.0 with responses of at most 512
tokens, evaluation is greedy, and there are eight evenly spaced evaluations
over a generated-token budget calibrated so the GRPO arm takes about one hour
on one A100; three seeds run per arm with AdamW at $10^{-4}$.

The arms are offline distillation (teacher top-32 forward KL with the `d2l.kd_topk_loss` of
[Section 26.1](#sec_lm_distillation)); on-policy distillation (one sample per prompt, 64 prompts per step,
`d2l.OnPolicyDistiller(mode='sampled')`); GRPO (K = 8, 16 prompts per step, `d2l.grpo_train` of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)); and OPSD (one sample per
prompt, `teacher_context='privileged'`). The checks are the KL identity and gradient check above, `d2l.token_logprobs`
against `F.cross_entropy(reduction='none')` to $10^{-6}$, trainer log-probabilities of 32 sampled responses against
the sampler's within the staff tolerance, and `d2l.opd_loss(mode='full')` against TRL's `GKDTrainer` at β = 1
on identical logits to $10^{-5}$ in fp32. A cell also prints the teacher's
log-probability of the first 8 response tokens with and without Qwen's empty
think block, since first-token rewards depend on it.

The claim that survives the noise is: on-policy distillation reaches the
offline arm's accuracy at fewer generated tokens, stated only if the paired
interval excludes zero for at least two of three seeds and the seed ranges do
not overlap; otherwise the table says "unresolved". Each evaluation reports
accuracy on the three splits, mean length, per-token reverse KL to the
teacher, unparsable fraction, generated tokens, teacher tokens, FLOPs and
wall-clock. The reused pieces are `d2l.grpo_train`, `d2l.verify_math`, `d2l.sample_responses`, `d2l.sync_weights`, `d2l.token_logprobs`, `d2l.kd_topk_loss`, `d2l.ComputeLedger`, `d2l.make_problems`, `d2l.sft_train`,
`d2l.add_lora` and `d2l.paired_bootstrap`.

The T1 reduction (`scale='t1'`) uses student Qwen3-0.6B-Base with LoRA and teacher
Qwen3-1.7B, GRPO for 12 steps and on-policy distillation for 40 steps on 100
problems per split, with every plot rebuilt from the committed T2 logs; it
starts from S0 at 0.6B or from the reader's A7 SFT checkpoint with S0's
500-sample warm-up applied in one cell (the default), and states the
parsable-answer rate. The section hosts the optional distillation
mini-assignment. Its checks are the correctness of the estimator code (the `opd_loss`
fixture to $10^{-10}$ and the two toy checks) and a written report, never a gain
threshold, because 40 online steps on a 0.6B model give an accuracy change
that noise can swamp. On T2 the weights are 23.3 GB resident; if the peak
exceeds 38 GiB the scoring micro-batch and the engine's `gpu_memory_utilization` shrink, the
teacher swaps to Qwen3-4B (8.04 GB in bf16, 3.6B non-embedding), and then
teacher and engine share one GPU while the trainer takes the other, with `d2l.sync_weights`
over NVLink. vLLM log-probabilities differ from the trainer's, so they are
recomputed under `no_grad` and charged to the ledger; at T1 the teacher scoring fits
with rollout batches of at most 32 and responses of at most 256 tokens.

<!-- Figure slot: fig_lm_opd_toy: the tabular toy, offline against online reverse and forward KL over 20 seeds. -->
<!-- Figure slot: fig_lm_opd_position_kl: per-position reverse KL of student samples, with the first-bad-token threshold at log 1e-3. -->
<!-- Figure slot: fig_lm_opd_tokens: accuracy against generated tokens for the four arms. -->
<!-- Figure slot: fig_lm_opd_flops: the companion FLOPs panel. -->
<!-- Figure slot: fig_lm_opd_kl: the companion reverse-KL-to-teacher panel. -->

### Summary <a id="summary-2" name="summary-2"></a>

- On-policy distillation samples from the student and scores each token by the
  teacher's log-probability minus the reference's, a dense per-token reward
  with no critic; with $R = \log P - \log \pi\_{\text{ref}}$, $D\_{\text{KL}}(Q \Vert P) = D\_{\text{KL}}(Q \Vert \pi\_{\text{ref}}) - \mathbb{E}\_Q[R]$, so minimizing reverse KL is the
  KL-regularized objective [Eq. 15.3.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_objective) at β = 1, whose optimum is the teacher.
- The gradient is minus the expectation of the score times the return-to-go
  $G\_t = \sum\_{t' \ge t} r\_{t'}$; the discount-zero per-token form drops the state-distribution term and
  is unbiased only with the visited-state distribution held fixed, with cosine
  about 0.98 and relative difference about 0.3 on the toy.
- DAgger with a soft teacher: offline distillation controls condition (i) of
  the compounding-error proposition on the teacher's states, on-policy
  distillation condition (ii) on the student's; the regret for a terminal
  reward in $[0, 1]$ is bounded by total variation, at most $\sqrt{D\_{\text{KL}}(P \Vert Q)/2}$ by Pinsker, and by
  a hybrid argument. It does not remove compounding error, and the quadratic
  term returns when one deviation irreversibly loses the remaining reward.
- The prefix table places SFT, sequence-level KD, forward KL on teacher
  prefixes, GKD with mixing α, on-policy distillation, GRPO and OPSD by who
  generates prefixes and who labels tokens; OPSD's student prompt never
  contains the hint, evaluation is question-only, and the privileged teacher
  may be a shortcut.
- The cost ledger compares one sample per prompt against K = 8, teacher scoring
  as compute-bound prefill against memory-bound student decode, and reports
  tokens and FLOPs beside wall-clock because the two orderings can disagree;
  `tab_lm_opd_cost` reports tokens to 80% of the best arm's final accuracy.
- The notebook starts every arm from S0, runs offline, on-policy, GRPO and
  OPSD on Qwen3-1.7B-Base with a Qwen3-8B teacher, checks the KL identity,
  gradients, token log-probabilities and the TRL oracle, and states a
  difference only under the paired interval and seed-range rule; T1 hosts the
  0.6B reduction and the mini-assignment.

- On-policy distillation samples $y\sim Q$ and rewards each token by $r\_t = \log P(y\_t\mid s\_t) - \log\pi\_{\text{ref}}(y\_t\mid s\_t)$; the
  sequence reward makes the reverse KL a KL-regularized objective whose
  optimum at β = 1 is the teacher, and $Q^\ast \propto \pi\_{\text{ref}}^{1-1/\beta}P^{1/\beta}$ interpolates reference and teacher.
- The exact gradient uses the return-to-go $G\_t = \sum\_{t'\ge t} r\_{t'}$; the discount-zero per-token
  estimator drops the state-distribution term and is unbiased only at fixed
  states (toy: cosine $\approx 0.98$, relative difference $\approx 0.3$); the finite-difference
  check is to $10^{-8}$ and the KL identity to $10^{-10}$; a stale rollout needs the
  clipped ratio.
- DAgger's conditions: offline distillation bounds condition (i) on the
  teacher's states ($\varepsilon T^2$), on-policy distillation condition (ii) on the
  student's states ($u\varepsilon T$); the soft-teacher regret is bounded by total
  variation ($\le \sqrt{D\_{\text{KL}}/2}$ by Pinsker) and the hybrid argument; this does not remove
  compounding error, and the quadratic term returns when one deviation
  irreversibly loses the reward.
- The prefix/label table places SFT, sequence-level KD, teacher-prefix forward
  KL, GKD (prefix mixing α, JSD), on-policy distillation, GRPO and OPSD;
  OPSD's privileged teacher must not leak its hint into the student prompt
  (`d2l.privileged_prompt`), evaluation is question-only, and the privilege can be a shortcut (a
  null arm is a valid result).
- Cost: on-policy distillation uses one sample per prompt against GRPO's $K=8$,
  plus the teacher's compute-bound scoring ($2N\_{\text{ne}}$/token) against student decode
  (memory-bound) and training ($6N\_{\text{ne}}$/token); the all-in column includes the
  teacher's generation/cache; 64 prompts × 512 tokens = 32,768 tokens per
  step, teacher scoring $\approx 4.52\times10^{14}$ FLOPs on 8B; the claim is tokens to 80% of best
  final accuracy, with wall-clock beside FLOPs.
- Numerics: fp32 log-softmax over bf16 logits, log-probability checks to $10^{-6}$,
  trainer-sampler gap measured on 32 responses, template first-token check
  with/without the empty think block, truncation at 512 tokens counted and
  flagged, vLLM log-probabilities recomputed under `no_grad` and charged to the
  ledger.
- Evaluation on 500 each of unseen templates, harder problems and public GSM8K
  test with 8 evaluations over a generated-token budget, three seeds, S0
  warm-up on 500 teacher samples, paired intervals and seed-range rules (a
  claim requires the interval to exclude zero in at least two of three seeds;
  otherwise "unresolved"); T1 is a 0.6B reduction with code-correctness checks
  and a written report.
- The method's position: dense teacher reward (DAgger condition satisfied)
  versus verifier reward's exactness; dense rewards copy the teacher's errors,
  biases and style; the mixed RL with a verifier terminal reward and a teacher
  KL term is the composition; open problems are teacher error, variance
  reduction without a critic, teacher-scoring cost, long traces, scaling
  against RL and the teacher's own biases.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(derive) The DAgger bound for a soft expert.** Reproduce the bound for a
   soft teacher that is a probability distribution rather than an action, and
   identify the model in which the quadratic term returns: when one deviation
   irreversibly loses the remaining reward, which term of the hybrid argument
   becomes order $\varepsilon T^2$?
1. **(derive) The optimum for general β.** Starting from $\max\_Q \mathbb{E}\_Q[R] - \beta D\_{\text{KL}}(Q \Vert \pi\_{\text{ref}})$, show that the
   optimum is $Q^\ast \propto \pi\_{\text{ref}}^{1-1/\beta} P^{1/\beta}$ for $R = \log P - \log \pi\_{\text{ref}}$, and check the limits β = 1 (the teacher) and $\beta \to \infty$ (the
   reference).
1. **(measure) Teacher size against student gain.** Run the on-policy arm with
   teacher Qwen3-4B against Qwen3-8B at the same student and token budget;
   report whether the larger teacher improves the student and at what
   teacher-scoring FLOPs.
1. **(measure) Truncation bias on rewards.** Cut responses at 256 tokens and
   compare the estimator with and without the end-of-sequence reward on the
   truncated prefixes; state the direction of the bias and its size.
1. **(check) The two estimators on the toy.** On the tabular toy of vocabulary
   3 and length 3, verify the return-to-go gradient against finite differences
   to $10^{-8}$ and compare its direction and magnitude with the discount-zero
   per-token gradient; check the KL identity to $10^{-10}$.
1. **(measure) Sampled against full mode.** Compare `mode='sampled'` with `mode='full'` at the same
   budget: report the variance of the reverse-KL estimate, teacher tokens,
   FLOPs and wall-clock, and say which cost the full-distribution mode pays
   for removing sampling noise.
1. **(open) On-policy distillation after RL.** Use on-policy distillation as
   the last stage after an RL run and compare it with the RL start and with
   OPSD; if the OPSD arm is null, use it as the cautionary baseline and state
   what the privilege would have to contain to earn its place.

1. **(derive) The estimator gap.** For a length-3 response with per-token
   rewards $(0.5, -1.0, 2.0)$, compute the suffix sums $G\_t$ and the discount-zero weights, and
   identify the missing state-distribution terms; show the two gradients
   coincide when the future rewards do not depend on earlier actions.
1. **(derive) Pinsker and the hybrid bound.** For a soft teacher's per-step
   total variation bounded by v, sum the hybrid argument over T steps and
   compare with the Pinsker bound $\sqrt{D\_{\text{KL}}/2}$; state which condition of the
   compounding-error proposition each method satisfies.
1. **(derive) The teacher-scoring FLOPs.** For 64 prompts × 512 tokens and
   an 8B teacher ($N\_{\text{ne}} \approx 6.9 \times 10^9$), derive the teacher's scoring FLOPs and compare with
   the student's training FLOPs at 1.7B; compute the all-in FLOPs per
   generated token.
1. **(measure) Sampled against full estimator.** Run `mode='sampled'` and `mode='full'` at the same
   budget and report the reverse-KL estimate's variance, the teacher tokens
   and wall-clock; say what the full-distribution mode pays for the reduced
   variance.
1. **(measure) Teacher size.** Compare Qwen3-4B and Qwen3-8B teachers on the
   on-policy arm at matched student and generated-token budgets; report
   accuracy on the three splits and the teacher screening's FLOPs.
1. **(check) The template and first-token rewards.** Print the teacher's
   log-probability of the first 8 response tokens with and without the empty
   think block, and check the student's tokenization at the same rendering.
1. **(open) On-policy distillation after RL.** Run the RLVR arm of the next
   section and then a final on-policy distillation stage; compare accuracy,
   response length and KL to the RL start and to the OPSD arm, and state what
   the final stage restores or loses.

## Training Reasoning Models <a id="sec_lm_reasoning_training" name="sec_lm_reasoning_training"></a>

After the reinforcement learning on checkable arithmetic of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr), the reader's
base model writes longer traces and its accuracy rises; after supervised
fine-tuning on a stronger model's traces, the `<think>` format appears at once. Two
responses to the same problem from the two checkpoints, with their lengths and
the marker counts of `d2l.behavior_stats` beside them, are the concrete example: the SFT model
imitates the teacher's form from the first token, while the RL model has
learned its form from rewards on problems it could solve. Which of the two
generalizes to templates the training never showed, at the same compute, is
the open question.

### The Staged Pipeline <a id="reason-pipelines" name="reason-pipelines"></a>

A reasoning model is made by a pipeline of stages, and each stage changes
something different and measurable. Cold-start SFT fits a few thousand
verified traces, usually the teacher's reasoning filtered by a verifier; RL
with verifiable rewards adds a scalar correctness reward and a small format
reward; rejection-sampling SFT samples from the policy, keeps the
verified-correct responses and fine-tunes on them; and distillation trains a
smaller student on a larger model's traces or logits, the setting of [Section 26.1](#sec_lm_distillation). The
four pipelines in the sources are:

| pipeline | stages | data | signal |
|---|---|---|---|
| R1-Zero | RL from the base model | prompts and generated responses | verifier scalar, no SFT |
| cold-start SFT then RL | SFT on verified traces, then RL | a few thousand verified traces, then verifier | cross-entropy on traces, then scalar correctness and format |
| SFT, RL, rejection-sampling SFT, RL | four stages | traces, generated verified samples | cross-entropy on selected correct samples and scalar correctness |
| distillation | SFT on a larger teacher's traces | teacher traces | cross-entropy on traces, no RL |

The RL stage is the GRPO objective, the verifier and the checkpoints of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr),
restated here in one paragraph: the policy samples K responses per prompt,
the verifier scores each with the canonical-answer check, the group advantages
replace a critic, and the clipped ratio limits each update. The two stages
added here are the SFT warm start, whose targets are a teacher's traces, and
rejection-sampling SFT, whose targets are the policy's own correct samples.
Each stage's data and signal are those stated by the sources; the notebook
measures what each stage changes and does not assign the change to a method by
assertion.

### What RL from a Base Model Learns <a id="reason-rl-base" name="reason-rl-base"></a>

RL from a base model changes behaviours that can be counted: the length of
responses, the presence of the `<think>` format and the answer line, the rate of
reflection markers counted by `d2l.behavior_stats`, and pass@1. What `pass@k` at large k tests is
capability: a base model may already solve a problem under some sample, and RL
may sharpen the sampling distribution without adding a new ability. A rising
marker count is therefore not evidence of a new internal algorithm; the
responses are inspected. The measured effects of this section are length,
format, marker rate and pass@1, and the capability question is answered by
pass@64.

The signal argument is about the group. For a binary reward with success
probability p, a group of K responses carries a nonzero advantage only
when it is mixed, with probability

$$P(\text{mixed}) = 1 - p^K - (1 - p)^K.$$

At K = 8 this is 0.149 at p = 0.02, 0.337 at 0.05, 0.832 at 0.2 and 0.992 at 0.5:

| p | $P(\text{mixed})$ at K = 8 |
|---|---|
| 0.02 | 0.149 |
| 0.05 | 0.337 |
| 0.20 | 0.832 |
| 0.50 | 0.992 |

A base model with pass rate near zero on `test_harder` produces all-zero groups and no
gradient; the difficulty range is selected from the base model's measured pass
rate (a committed pilot) before blaming the optimizer. The check cell
simulates 200,000 groups for $p \in \\{0.02, 0.05, 0.2, 0.5\\}$ and $K \in \\{4, 8, 16\\}$, matching the formula within three
standard errors.

The group baseline of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#subsec_rl_sequences_group) is the group mean; the leave-one-out baseline of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#subsec_leave_one_out)
removes its $(K-1)/K$ shrinkage; the divisor of [The Loss Divisor](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#subsec_pg_loss_divisor) decides whether each response is
divided by its length, the batch token count or a constant; and the asymmetric
band of [Asymmetric Clipping Bands](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#subsec_ppo_asymmetric) raises only the upper bound so rare tokens can grow. Each is
restated in one sentence and none is re-derived. The format reward `d2l.format_reward` has
weight 0.1 beside the verifier; it is cheap to hack, so the notebook checks
that it saturates before accuracy moves. A truncated response looks like a
failure, so the truncation rate is reported separately, and entropy is tracked
because it falls as the policy narrows.

### Rejection-Sampling SFT Is REINFORCE Without a Baseline <a id="reason-rft" name="reason-rft"></a>

Rejection-sampling fine-tuning samples responses from the current policy,
keeps those the verifier marks correct, and fits them with the ordinary
cross-entropy of supervised fine-tuning. Its expected gradient equals the
policy gradient with the score weighted by the reward: fine-tuning on correct
samples is REINFORCE with no baseline. GRPO differs in three ways: it
subtracts the group mean, keeping the negative evidence that a rejected
response supplies; it divides by the group standard deviation; and for a group
of K its centered update is smaller by $(K-1)/K$ than the uncentered one. The
four-prompt verifier toy of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) checks the identity: the exact RFT gradient
equals the exact policy gradient to $10^{-12}$, and the GRPO-centered update equals
$(K-1)/K$ times it at K = 2.

Supervised fine-tuning itself is behaviour cloning ([Supervised Fine-Tuning as Behavior Cloning](20_chapter_reinforcement-learning-02-exploration.md#subsec_il_sft)), restated in one
sentence: the loss is cross-entropy on the supervised tokens of the kept
traces, with the mask of [Section 24.2](08_finetuning.md#sec_lm_sft). Distillation into smaller models is the setting
of [Section 26.1](#sec_lm_distillation): a larger teacher's traces or top-k logits train the student, and `d2l.ComputeLedger`
counts both models' tokens, since the student-only count would hide the
teacher.

### Prolonged RL, Resets and What Each Stage Changes <a id="reason-prolonged" name="reason-prolonged"></a>

Prolonged RL extends one arm threefold on its own GPU pair with no reset;
accuracy plateaus while the response length keeps growing and the entropy
falls. Reference resets restore the reference every $C/4$ FLOPs through `d2l.grpo_train_with_reset(policy, tasks, cfg, reset_every, reward_fn=None)`,
with the trainer of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) unchanged, and the reset variant runs at the T2
reduction. The stages change different diagnostics:

| stage | data | what changes | diagnostic |
|---|---|---|---|
| base | none | plain continuations, no think format | length, format, marker rate, pass@1 |
| SFT | about 4,000 verified teacher traces | the `<think>` format appears at once; length tracks the teacher | format rate, mean tokens, pass@1 |
| RL | verifier plus format reward | longer traces, reflection markers, pass@1 rises; entropy falls | length, marker rate, pass@1, pass@64, entropy |
| SFT then RL | 500 traces, one epoch, then RL at 10/90 FLOPs | the format comes from SFT, then the RL effects | the same panel |
| RFT | correct samples from the policy | its own correct samples are copied; no negative evidence | pass@1, pass@64, length, entropy |

The comparison is at matched compute. The SFT arm is plotted twice,
student-only and all-in, and the teacher's tokens are counted in the all-in
FLOPs; equal steps or student-only FLOPs hide the teacher. The grid C is set
in FLOPs from the measured ledger of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr), to be measured, and the SFT arm's
student-only curve is the solid one while the all-in curve is dashed.

### The Staged Pipeline in Detail <a id="reason-pipelines-detail" name="reason-pipelines-detail"></a>

The pipeline's four stages are the chapter's most concrete object, and each
stage has a different data source, a different objective, and a different
cost. The **base model** is a pretrained language model; its competences on
the task are the starting point. **Cold-start SFT** fits a few thousand
verified traces, usually a stronger teacher's reasoning filtered by a
verifier; its objective is the cross-entropy on the traces' supervised tokens;
its data are the teacher's traces; its signal is imitation. **Reinforcement
learning with verifiable rewards** samples responses from the policy and gives
them a scalar correctness reward (and optionally a small format reward); its
objective is the clipped GRPO surrogate; its data are the policy's own
samples; its signal is the verifier's verdict. **Rejection-sampling SFT**
samples from the policy, keeps the verified-correct responses and fits them
with cross-entropy; its data are the policy's own correct samples and its
signal is the imitation of itself. **Distillation** trains a smaller student
on a larger model's traces or logits; its data are the teacher's, not the
student's, and its signal is the teacher's distribution.

The R1-Zero pipeline is RL from the base model with no SFT stage: the base's
prompts are the task prompts, its responses are sampled with the think
format's prompt, the verifier scores them, and the group's advantage is the
reward. The cold-start-SFT pipeline runs SFT on the teacher's verified traces
and then RL: the SFT gives the student the format and some reasoning
behaviour; the RL then optimizes the verifier's reward. The four-stage
pipeline adds rejection-sampling SFT between the RL stages: the RL's samples
that pass the verifier become SFT data for the next RL stage. The distillation
pipeline trains the student on the teacher's traces and uses no RL. The four
pipelines are the columns of the table; the section's notebook runs SFT,
RL-from-base, and SFT-then-RL at T3, with rejection-sampling SFT and reference
resets at the T2 reduction.

What each stage changes is measurable and distinct. SFT on verified traces
changes the format first: the `<think>` and `#### answer` markers appear after a few hundred
steps because the traces all have them; the response length tracks the
teacher's; the accuracy improves to the student's imitation ceiling. RL from
the base changes the length (the policy learns to write longer traces because
the verifier's reward correlates with length on the training), the answer
rate, the reflection markers and the pass@1; it does not necessarily add a
capability the base lacked. Rejection-sampling SFT copies the correct samples'
text and removes the negative evidence; it changes the pass@1 toward the
correct samples' distribution and can shorten responses if the filter keeps
the shortest. Distillation's change is the teacher's distribution's imitation,
the Section 26.1 method's.

The **pipeline's compute allocation** is the design's budget question. A
pipeline with a fixed FLOP budget splits it among the stages: how many FLOPs
for the SFT's teacher-trace generation and the SFT's training, how many for
the RL's rollouts and updates, how many for the rejection-sampling's sampling
and SFT. The sources' recipes differ: R1-Zero allocates everything to RL; the
cold-start pipeline allocates a small SFT budget and the rest to RL; the
four-stage pipeline allocates the RL budget in two rounds with the
rejection-sampling in between. The notebook's grid is a split of the total C
FLOPs; the exercise's compute split is the optimization over the split. The
teacher's tokens are counted in the all-in ledger: the SFT's trace generation
is a teacher's cost, and an SFT arm's student-only FLOPs hide it.

The pipeline's **order** matters in ways the diagnostics reveal. The
SFT-before-RL pipeline's format is from the SFT; the RL's format reward is
then redundant or cheap. The RL-from-base pipeline's format is inferred by the
RL: the reward or the prompt's format instruction teaches it; the format's
emergence from the RL is the R1-Zero finding's qualitative result. The
rejection-sampling stage's placement after RL uses the RL's improved samples;
its placement before RL would train on the base's correct samples, which are
rare. The stage's data's distribution is the stage's state; the pipeline's
order is the composition of the stages' distributions. The chapter's staged
table's rows are the order's points; a stage's contribution is measured by the
difference between the pipelines that differ in that stage.

The pipeline's **reproducibility** fields are the recipe's details: the base
model's revision, the teacher's model, the SFT's number of traces, epochs and
learning rate, the RL's GRPO settings, the rejection-sampling's keeping rule,
the verifier's rules and the evaluation's splits. The chapter's table lists
them; a pipeline's report without them is a recipe without quantities. The
stage's data and signal are the table's columns; the notebook's rows are the
stages' measured effects. The source recipes' claimed effects are copied into
the notebook's claims only after the notebook's own measurement; the chapter
does not assign a change to a method by assertion.

### Reasoning Formats and the `<think>` Contract <a id="reason-format" name="reason-format"></a>

A reasoning model's output is a text with a structure: a thinking segment
inside `<think>...</think>`, an answer line after it (for the chapter's arithmetic, `#### <integer>`), and
the end-of-turn token. The **format** is a contract between the prompt, the
model's output and the verifier's extraction. The prompt states the format:
the chapter's SFT and evaluation prompts use `d2l.CHATML_V1`; the RL-from-base arm uses
the plain-text prompt "Show your reasoning in `<think>` tags, then write `#### answer`" with
no chat template. The two prompts differ; the template's equality between
training and evaluation is checked in each arm's own format. The verifier's
extraction reads the `####` line's integer; the format reward pays for the
markers' presence.

The format's components are the markers and the parser's tolerance. The `<think>`
tags open and close the reasoning segment; the `####` marker precedes the answer;
the end-of-turn ends the response. The parser's job is to extract the answer
from the last `####` line (or the last boxed answer in the other chapter's
verifiers) and to score the markers' presence. The marker counts of `d2l.behavior_stats` count
the `<think>` occurrences, the `####` occurrences, the answer's presence and the
reflection markers. The format's contract is the parser's; a response that
omits the end-of-turn is truncated, a response without `####` is answer-missing,
a response with the markers but the wrong answer is a wrong answer. The
diagnostic panel's format rate, answer-missing rate and truncation rate are
the categories.

The **format reward** is a small reward for the markers' presence (the
notebook's weight 0.1 beside the verifier's 0/1 correctness). The format
reward's virtue is the early training's signal: before the policy can solve
any problem, the format reward teaches the format, and the RL's other signals
can then build on it. Its vice is that it is cheap to hack: a response that
emits the markers without the reasoning earns the format reward, and the
format reward's maximum is reached before the accuracy moves. The notebook's
check is that the format reward saturates before the accuracy moves: if the
format reward rises to its maximum in the first steps while the accuracy stays
zero, the reward's role is the format's teaching and the accuracy's rise must
come from the verifier's signal. The exercise's saturation-step comparison is
the measurement.

The format's **first-token** importance is the template's. A response's first
tokens are conditioned on the prompt's end; Qwen3's non-thinking template
inserts an empty `<think></think>` block that `d2l.CHATML_V1` does not; the prompt's format instruction
and the template's rendering decide the first tokens' distribution. The
chapter's notebook prints the teacher's log-probability of the first 8
response tokens with and without the empty think block; the first-token
rewards of a distillation (Section 26.2's configuration) depend on it. The
format's template and the prompt's instruction must agree: an arm trained with
the plain-text prompt and evaluated with the chat template's prompt is a
distribution shift at the first token.

Format's **interaction with the verifier** is the answer extraction's
accuracy. The verifier's canonicalization reads the integer after `####`; a
response with the answer in another form (a boxed number, a prose number) is a
formatting miss even if the reasoning is right. The config news' answer line
is the contract; the extraction's fallback (the last number in the response)
is a lenient rule that the reward-hacking section warns about. The verifier's
exactness is the reason the prompt's format instruction is stated and the
training's responses are formatted; the evaluation's format-following is part
of the metric set (answer-missing rate, format rate).

The format's **safety and legal** dimensions are not this section's; the
truncation and the answer-missing rates are the diagnostic. A model whose
output is a long incoherent trace is not a reasoning model whatever the
markers; the diagnostic's length and marker rate are the surface, and the
capability's pass@64 is the substance. The format's contract is the
observable; the section's claim is about the observable and the accuracy, not
about the internal algorithm.

### The Dynamics of RL from a Base Model <a id="reason-rl-dynamics" name="reason-rl-dynamics"></a>

RL from a base model's dynamics are the section's measured effects: the
length, the format, the marker rate, the answer rate, the entropy, the pass@1
and the pass@64. The **signal** is the group's advantage; for a binary reward
with success probability p, a group of K responses carries a nonzero
advantage only when it is mixed, with probability $P(\text{mixed}) = 1 - p^K - (1-p)^K$. At K = 8 the values are
0.149 at p = 0.02, 0.337 at 0.05, 0.832 at 0.2 and 0.992 at 0.5; the function is
symmetric around 0.5 and falls rapidly at the extremes. A base model whose
pass rate is 0.02 on the harder problems produces a mixed group one time in
seven; the other six groups have no gradient. The difficulty's selection is
therefore the base's measured pass rate's calibration before any optimizer
change is blamed; the check cell's 200,000 groups for the four probabilities
and $K \in \\{4, 8, 16\\}$ is the simulation matching the formula within three standard errors.

The **advantage's sign distribution** is the binary reward's: with m
successes in a group of K, the successes receive the positive standardized
advantage and the failures the negative; the successes' share is $m/K$. The
group's expected advantage for a success is positive and for a failure
negative; the update pushes the success tokens' probabilities up and the
failure tokens' down. The group's mean baseline's $(K-1)/K$ shrinkage, the
leave-one-out's removal and the $(K-1)/K$ factor are the single-turn results
restated in the section; the RL-from-base's own dynamics are the longer
responses' emergence.

**Length growth** is the RL's first dynamical effect. The policy's responses
grow during RL because the verifier's reward's correlation with the correct
traces' length is a signal the policy can learn: a longer trace is more likely
to contain the correct answer's derivation, and the group's positive
advantages reward the longer successful traces. The length's growth is not
necessarily the reasoning's growth; the diagnostic's mean length of correct
and incorrect responses distinguishes them: the incorrect responses' length
grows faster if the policy learns to write longer failures, which the
notebook's length curves test. The position-KL figure's flat-then-jump shape
is the offline failure; the on-policy length's growth is the RL's response.
The max-token cap of 1,024 (2,048 for the teacher) bounds the length; the
truncation rate is the cap's hit rate and is reported separately because a
truncated response looks like a failure.

**Entropy's fall** is the second dynamical effect. The policy's token entropy
falls as the RL sharpens the distribution: the successes' positive advantage
pushes the high-probability tokens up (the covariance formula of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)); the
entropy's decline's rate is the policy's narrowing. The entropy's fall lowers
the sample diversity, which lowers the mixed groups' probability at the
extremes and the pass@64's sampling coverage. The diagnostic's entropy row and
the pass@64's test are the two views of the same narrowing.

The **capability versus sharpening** question is the section's open question.
A base model may already solve a problem under some sample; RL may sharpen the
sampling distribution without adding a new ability. Pass@k at large k
tests capability: the base's pass@64 is the base's sampling's coverage; the
RL's pass@64's change is the ability's change. If the RL improves pass@1 but
leaves pass@64 unchanged, the RL's gain is the sharpening; if pass@64 rises,
the RL added a capability (or the sampling's coverage changed). The notebook
compares pass@1, pass@8 and pass@64 at the three splits with 200 problems and
n = 64; the pass@k estimator of [Section 27.5](11_agents.md#sec_lm_agent_eval) is the estimator's form, and the intervals
account for the problem's clustering. The evaluation's claim is the
seen-unseen gap's difference between the arms; the claim's direction is not
asserted at one seed.

The **reflection markers** are the RL's learned behaviours the notebook
counts: the markers such as "wait", "let me check" or the self-correction's
phrases are counted by `d2l.behavior_stats`; the marker rate's rise is a surface behaviour, not
an internal algorithm's evidence. The responses are inspected: the marker's
correlation with the correctness and the length is the check. The marker
count's rise is a measurement; the claim that the RL learned a new reasoning
algorithm is not made from the count. The section's measured effects are
length, format, marker rate, pass@1 and pass@64; the capability's question is
left to the pass@64.

The **group settings** the dynamics rest on are the GRPO's restatements: the
group mean baseline, the leave-one-out, the divisor, the asymmetric clip and
the format reward's weight; the KL term's coefficient; the sampling
temperature 1.0 (the RL's rollouts) and the response cap. The dynamics'
comparison across the arms is at matched compute; the SFT arm's curve is
plotted twice because the teacher's tokens are a cost. The learning rate, the
batch, the group size and the number of steps are the run's settings; the
exercise's format reward saturation and the length curves are the
measurements.

### Rejection-Sampling SFT: Derivation, Variants and Bias <a id="reason-rft-math" name="reason-rft-math"></a>

Rejection-sampling fine-tuning samples K responses per prompt from the
policy, keeps the responses the verifier marks correct, and fits them with the
ordinary cross-entropy. Its expected gradient is the policy gradient weighted
by the reward: for a response y with reward $R(y) \in \\{0,1\\}$, the loss's gradient is $\mathbb{E}\_{y\sim Q}[\mathbf{1}[R(y) = 1]\nabla\_\theta \log Q\_\theta(y)]$
(up to the sign and the normalizing constant), which is the REINFORCE gradient
without a baseline. The identity is exact when the sampling is from the policy
and the cross-entropy's score equals the log-probability's gradient: the kept
responses' expected score gradient is the policy gradient with the reward as
the weight. The four-prompt verifier toy of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) checks it: the exact RFT
gradient equals the exact policy gradient to $10^{-12}$.

GRPO differs in three ways from the RFT's uncentered REINFORCE: it subtracts
the group mean, keeping the negative evidence (the rejected responses'
negative advantages) that the RFT discards; it divides by the group standard
deviation, normalizing the advantage's scale; and for a group of K its
centered update is smaller by $(K-1)/K$ than the uncentered one (the
self-inclusion's shrinkage). The toy checks the factor $(K-1)/K$ at K = 2: the
GRPO-centered update equals half the uncentered one. The three differences are
the same as the single-turn [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)'s, restated for the reasoning pipeline: the
RFT's positive-only signal is a special case of the RL's centered signal.

The **variants** of the rejection-sampling filter are the design's choices.
The **all-correct** filter keeps every verified-correct response (the
chapter's default); the **best-of-K** filter keeps the single best per
problem (if a scoring's rank exists); the **shortest-correct** filter keeps
the shortest correct response per problem (the exercise's fourth arm); the
**majority** filter keeps the responses whose answer is the group's majority
(Majority-Vote RFT); the **diverse** filter keeps the correct responses with
distinct answers or traces. The filters change the distribution: the
all-correct filter's weight is the success probability's conditioned
distribution; the shortest-correct filter shortens the responses; the
best-of-K filter's distribution is the selected sample's. The exercise's
shortest-first filter is the comparison against the other arms' accuracy,
length and pass@64.

The **bias** of the rejection-sampling's gradient is the sampling's bias.
RFT's expectation is the REINFORCE gradient with the reward's one; the
reward's expectation is the policy's expected reward, so RFT is the policy
gradient's on-policy estimator with the baseline zero. The gradient's variance
is the reward's variability; the group's baseline's absence makes RFT's
variance larger than GRPO's, and the positive-only signal's lack of the
negative evidence makes it slower on the wrong responses. The RFT's data's
distribution is the correct samples' distribution, which is the policy's
conditioned distribution; a policy whose successes are rare produces few RFT
samples, and the filter's yield is the success rate's K-sample's probability
$1 - (1-p)^K$. The yield's arithmetic is the mixed group's complement; the RFT's data
yield at p = 0.02 and K = 8 is $1 - 0.98^8 \approx 0.149$ per problem, the same as the mixed group's
probability.

The **iterative** variants: the rejection-sampling's one round keeps the
current policy's correct samples and fits them; the next round's policy is the
fitted one, and the process iterates. The iteration's fixed point is the
distribution where every correct response is kept; the filter's repeated
application can concentrate on the correct responses' modes (the mode-seeking
direction) or cover (the all-correct filter's). The exercise's "two rounds" at
the T2 reduction is the iteration's measurement; the chapter's pipeline's
four-stage's second RL's data is the first RL's rejection-sampling's.

The **comparison's fairness** at matched compute: the RFT's sampling cost is
K samples' generation per prompt; its training cost is the cross-entropy on
the kept samples; the GRPO's cost is the same K samples' generation plus the
clipped surrogate's training on all K (the reward's baseline). The two arms'
common sampling makes the comparison at matched samples natural; the RFT's
data's yield is the filter's cost; the chapter's grid's compute-matched
comparison is the total FLOPs' matching.

### Matched Compute and the FLOP Grid <a id="reason-compute" name="reason-compute"></a>

The comparisons' axis is matched compute, and the chapter's ledger is the same
as [Section 26.1](#sec_lm_distillation)'s: $2 N\_{\text{ne}}$ FLOPs per generated or scored token, $6 N\_{\text{ne}}$ per trained token,
attention excluded, the teacher's tokens included in the all-in count. The two
accounting conventions — student-only and all-in — differ by the teacher's
trace generation for the SFT arm and the teacher's scoring for the
distillation; the SFT arm is plotted twice (solid student-only, dashed all-in)
because the choice of convention changes the curve's position. The
RL-from-base arm has no teacher; its all-in equals its student-only; the SFT's
all-in is the student's training plus the teacher's trace generation's $2 N\_{\text{ne}}^{\text{teacher}}$ per
generated token; the comparison at the same all-in FLOPs is the fair one.

The FLOP grid C is set from the measured ledger of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr); the evaluations are
every $C/8$ FLOPs on 500 problems per split; the grid's interpolation is
log-linear (`d2l.compute_matched_grid`) and never extrapolates beyond the measured points. The
interpolation's log-linear in FLOPs: between two measured FLOPs' points the
accuracy is linearly interpolated in $\log(\text{FLOPs})$; the accuracy-versus-FLOPs curve's
points are the measurements' evaluations, and the matched-compute comparison
reads the curves at the same FLOPs. The extrapolation's prohibition is the
honest boundary: a curve below the highest measured FLOPs is not used; the
matched-compute's comparison is only within the measured range.

The **compute split** of the pipeline: the total C is split among the stages
(SFT's teacher-trace generation and training, RL's rollouts and updates,
rejection-sampling's sampling and SFT); the exercise's split finds the split
that minimizes the all-in FLOPs for a target unseen accuracy. The split's
optimization is a grid over the splits' fractions; the notebook's committed
grid has the measured points; the exercise's interpolation is the analysis.
The 10/90 split of the SFT-then-RL arm (10% of the budget to SFT, 90% to RL)
is the chapter's chosen split; its comparison with the all-RL and all-SFT arms
is the pipeline's compute trade.

The **matched-step versus matched-compute** difference: the arms' steps differ
in the FLOPs per step (the RL's K samples vs the SFT's training's tokens),
so equal steps are not equal work; the chapter's grid is in FLOPs. The RL's
K = 8 samples per prompt generate eight times the SFT's per-prompt tokens; the
SFT's one pass over its traces has its own cost; the grid's FLOPs normalize
the work. The `d2l.ComputeLedger`'s counts: the RL's generated tokens, its trained tokens, the
teacher's scored tokens (for the SFT's traces' generation) and the training's
six times the parameters; the FLOPs' sum.

The **evaluation grid**: every $C/8$ FLOPs, eight points per arm, on 500
problems per split (the three splits), pass@1 (greedy and sampled), pass@8,
pass@64, length, truncation, answer-missing, marker rate, entropy. The
evaluation's sampling at temperature 1.0 (pass@8, pass@64), the greedy
accuracy; the pass@k estimator at n = 64 on 200 problems for the $k \in \\{1, 8, 64\\}$ claims.
The evaluation's cost is on the same ledger? The evaluation's generated tokens
(pass@64's 64 samples) are the evaluation's cost, not the training's; the
chapter's tables report the evaluation's cost separately.

The **claims' rule** on the grid: the seen-unseen gap's difference between
arms; the difference exceeds twice the maximum seed spread of the T2 reduction
(at T3, one seed); the paired interval clustered by template excludes zero;
otherwise "not resolved at one seed". The grid's interpolation; the
no-extrapolation; the all-in convention; the seed and cluster rule. The table
of claims is the chapter's, and the numbers are the measurement's; the
section's narrative about the RL's sharpening versus capability is qualified
by the grid's comparisons.

### Evaluation: Seen/Unseen Gaps, pass@k and Seeds <a id="reason-eval" name="reason-eval"></a>

The evaluation's splits are three: the seen distribution (the training
templates' problems), the unseen templates (`test_unseen_templates`), and the harder problems
(`test_harder`), plus GSM8K test (public) where the chapter's arithmetic tasks allow.
The seen-unseen gap is the accuracy's difference; the gap's comparison between
the arms (SFT against RL) is the section's hypothesis. The unseen-template
split is the generalization's test because the training's templates are the
seen set; the harder split is the length and difficulty's test; the GSM8K test
is the public benchmark's number. The evaluation runs on 500 problems per
split at the grid's points; the pass@k claims on 200 problems with n = 64
samples.

The **pass@k estimator** is the unbiased estimator of [Section 27.5](11_agents.md#sec_lm_agent_eval)'s reliability
section: with n samples and c correct, $1 - \binom{n-c}{k}/\binom{n}{k}$ for the chance at least one of
k is correct. The evaluation reports pass@1 (greedy and sampled), pass@8 and
pass@64; the pass@64's value's meaning is the sampling's coverage: a base
model with high pass@64 and low pass@1 has the capability under some sample
and a sharpening problem; the RL's pass@1's rise with pass@64's unchanged is
the sharpening's story. The estimator's intervals at n = 64 on 200 problems: the
cluster by problem, the bootstrap; the accuracy at pass@1 is a proportion with
its binomial's interval.

The **seeds**: T3 has one seed per arm; T2 has three seeds. The claim's rule
at T3: a difference exceeds twice the maximum seed spread of the T2 reduction
and the paired interval (clustered by template) excludes zero; otherwise the
table says "not resolved at one seed". The T2 seed spread's role is the noise
scale; the T3's single run's claim is a comparison whose disproof is the T2's
spread. The evaluation's intervals are the paired bootstrap over the problems,
clustered by template, from [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics); the same template's problems are correlated,
and the cluster is the template.

The **confounders**: the templates are part of the arm (the SFT, SFT-then-RL,
RFT and evaluation prompts use `d2l.CHATML_V1`; the RL-from-base uses the plain-text
prompt). The teacher's traces' re-rendering; the teacher's model (Qwen3.5-4B
thinking) and its sampling parameters; the student's size (1.7B at T3, 0.6B at
T2); the trace counts and epochs; the RL's hyperparameters; the optimizer's
bf16 weights and fp32 state. Each arm's table reports its fields; a comparison
only within the same evaluation settings is the claim.

The **report's metrics**: accuracy at 1 (greedy and sampled), pass@8, pass@64,
mean tokens, truncation rate, answer-missing rate, marker rate, entropy; the
compute ledger's FLOPs and wall-clock; the checkpoints' revisions. The paper's
evaluation card of [Section 27.5](11_agents.md#sec_lm_agent_eval) is the agent's analogue; the reasoning's card's fields
are the accuracy at the splits plus the format diagnostics. The table's rows
are the arms; the columns are the metrics; the claim's rule is the table's
reading. The section's summary bullets and the exercise's pass@1 against
pass@64 by stage are the readings.

### Prolonged RL, Entropy Collapse and Reference Resets <a id="reason-resets" name="reason-resets"></a>

Prolonged RL extends an arm threefold on its own GPU pair with no reset, and
the section's measurement is the plateau. The accuracy plateaus while the
response length keeps growing and the policy's entropy falls: the three curves
move apart, and the entropy's fall is the mechanism's. The policy's token
entropy falls because the positive advantages concentrate on high-probability
tokens (the covariance formula of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)); the narrower distribution's samples
agree more, the mixed groups' probability falls at the extremes, and the
accuracy's curve flattens. The length keeps growing because the policy can
extend the trace without an accuracy gain; the verifier's reward's correlation
with length saturates on the easy problems and the policy's length growth is
the reward's side effect. The diagnostic panel's separated curves are the
plateau's picture.

The **reference reset** restores the KL reference every $C/4$ FLOPs through `d2l.grpo_train_with_reset(policy, tasks, cfg, reset_every, reward_fn=None)`.
The trainer is [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)'s unchanged: the per-token KL penalty's reference is reset,
not the policy. The reset's effect is on the KL term: a policy that has
drifted far from the original reference's penalty is relaxed when the
reference becomes the current policy (the KL term's zero point moves), so the
policy's distance from the reference is allow to re-open and the entropy's
fall's constraint is relaxed. The reset's trade: the reference's anchor's
strength's loss; the drift from the original reference can accumulate; the
section's reset is a tool to measure the anchor's effect. The exercise's reset
variant at the T2 reduction is the measurement; the reset's FLOP cadence $C/4$
is the section's choice.

The **reset's mathematics**: the KL penalty in the RL's reward is $\beta(\log\pi\_\theta - \log\pi\_{\text{ref}})$ per
token (or the $k\_3$ loss); resetting $\pi\_{\text{ref}} \leftarrow \pi\_\theta$ zeroes the penalty at the current
policy and measures the drift from the reset point instead of the original. If
the drift's penalty is the entropy collapse's cause, the reset's relaxation
raises the entropy and the length's growth; if the accuracy's plateau is the
task's difficulty, the reset does not move the accuracy. The experiment's
separation is the diagnostic's comparison of the reset and no-reset arms'
entropy, length, accuracy. The reset is not the same as the on-policy
distillation of [Section 26.2](#sec_lm_onpolicy_distillation): the reset's reference is the current policy; the
distillation's teacher is a fixed teacher. The two methods' effects on the
metrics differ.

The **entropy collapse's diagnosis**: the section's entropy is the token-level
entropy of the policy's distribution over the vocabulary at the sampled
states; the collapse is its fall. The remedies the literature names: the
asymmetric clip band (raising only the upper bound lets rare tokens grow), an
entropy bonus (adding $-\beta\_H H$ to the objective), the reference reset, a
temperature's increase, or a stop before the collapse. The chapter's
notebook's reset and the asymmetric clip are the remedies it measures; the
entropy bonus is an exercise's alternative. The diagnostic's entropy and
zero-variance group fraction are the symptoms; the remedy's choice is the
design.

The **prolonged RL's scaling**: the threefold extension's FLOPs, the plateau's
level, the length's growth and the entropy's decline are the prolonged RL's
data. The chapter's claim: no accuracy gain past the plateau; the length's
growth and entropy's fall are not the capability's. The "not resolved at one
seed" rule applies to the prolonged arm's comparisons; the T2's envelope is
the noise scale.

### Trace Data: Teachers, Filtering and Rendering <a id="reason-data" name="reason-data"></a>

The trace data's source is a stronger model's reasoning. The notebook's trace
teacher is Qwen3.5-4B in thinking mode, sampling at temperature 0.6, top-p
0.95 and top-k 20 and never greedy, producing about 4,000 verified traces with
up to four per problem. The teacher's thinking mode is the source of the
reasoning traces; its samples' format is the teacher's own (`<think>` blocks and the
answer line), and its traces are re-rendered through `d2l.CHATML_V1` for the student's
template. The teacher's output is the student's SFT's target; the teacher's
model's revision, its sampling parameters and its template are the data's
provenance fields. The licence table names Qwen3 and OpenR1 as Apache-2.0 and
DeepSeek-R1-Distill-Qwen-1.5B as MIT; derived weights of released reasoning
models are not redistributed.

The **verification** of the traces is the filter's core. The teacher's sample
is verified by the same exact-answer verifier as the RL's reward: the trace's
extracted answer is compared with the gold integer; a correct verdict keeps
the trace, a wrong one discards it. The teacher's 4,000 verified traces are
the kept ones; the teacher's yield's rate is the filter's cost. The verified
traces' distribution is the teacher's correct-reasoning distribution; the
incorrect traces are excluded, which is the data's selection. The `OpenR1-Math-220k` optional
candidate traces have their own provenance; the optional arm's licence and
filter are reported.

The **rendering** is the template's step. The teacher's traces are generated
under the teacher's template (Qwen's template with thinking enabled); the
student's training and evaluation use `d2l.CHATML_V1`; the traces are re-rendered through
the student's template. The re-rendering's tokenization is the student's; the
teacher's original tokenization is discarded. The trace length's cap of 1,024
student tokens (2,048 for the teacher) truncates the long traces; the dropped
fraction is recorded in the all-in ledger. The trace's supervision mask is
[Section 24.2](08_finetuning.md#sec_lm_sft)'s: the assistant content plus the end-of-turn token is supervised; the
prompt is not. The teacher's template's empty think block and the student's
template's difference is the first-token check's subject.

The **data's quality** levers: the teacher's model size (the larger the
better, at a cost); the number of traces (4,000 in the notebook); the trace
length's distribution (capping at 1,024 tokens); the verification's exactness
(the strict verifier's false-negative rate); the problems' coverage (the train
split's templates versus the evaluation's seen/unseen/harder splits); and the
decontamination (the (template, numbers) pairs are disjoint between train and
every test split, asserted by the generator). The data's mixture: the
notebook's traces are from the teacher's verified samples; the SFT-then-RL's
500 traces are a smaller warm-up set. The count's choice is the stage's
compute allocation's; the quality's choice is the teacher's and the filter's.

The **teacher's traces' length and the student's capacity**: a student smaller
than the teacher cannot fit the teacher's full reasoning; the trace cap's
truncation and the student's size are the limitation's two faces. The 1.7B
student's trace cap of 1,024 tokens; the 0.6B student at the T2 reduction; the
teacher's 2,048 tokens' cap. The distillation of [Section 26.1](#sec_lm_distillation) has the same capacity's
trade; the trace data's quality is the teacher's reasoning's quality and the
student's capacity's ceiling.

The **data's place in the pipeline**: the cold-start SFT's data are the
teacher's traces; the RL's data are the policy's samples (no teacher's
traces); the rejection-sampling's data are the policy's correct samples; the
distillation's data are the teacher's traces (and logits). Each stage's data's
source is the prefix table's column; the pipeline's data pipeline is the
sequence of the stages' sources. The data's licence and provenance are the
artifacts' manifest's fields; the checkpoint's table is the licence's.

### Capability versus Sharpening: pass@64 and the Signal <a id="reason-capability" name="reason-capability"></a>

The section's open question — whether RL adds capability or sharpens the
sampling distribution — is answered by pass@k at large k. Pass@1 is the
probability a single sample is correct; pass@64 is the probability at least
one of 64 samples is correct. A base model that solves a problem under some
sample but rarely under a single sample has a high pass@64 and a low pass@1:
the capability is present in the distribution's support, and the sampling's
sharpening is the pass@1's change. If the RL raises pass@1 while pass@64 is
unchanged, the RL has sharpened the sampling distribution; if pass@64 rises,
the RL's sampling coverage has changed — a new ability or a broader mode. The
distinction is the support versus the mass; the estimators at n = 64 measure the
coverage.

The **pass@k estimator's arithmetic**: with n = 64 samples and c correct,
pass@64 is 1 if $c \ge 1$ and 0 otherwise (the indicator of any correct sample);
pass@8 is $1 - \binom{64-c}{8}/\binom{64}{8}$; pass@1 is $c/64$ (the sampled accuracy) or the greedy accuracy.
The estimator's expectation under the sampling distribution is the true
pass@k; the interval is over the 200 problems (the problem's cluster). The
base's and the RL's estimators' comparison: the difference at matched compute,
with the seeds' envelope and the paired interval's rule.

The **capability's ceiling**: the pass@64's maximum is one; a base whose
pass@64 is already high and pass@1 is low leaves the RL little capability to
add and much sharpening to do. The RL's improvement's decomposition: the
pass@1's change can be from the sharpening (the correct samples' mass) or the
capability (the support's expansion). The evaluation's three splits' pass@64's
values; the base's, the SFT's, the RL's; the differences. The notebook's claim
rule is the seen-unseen gap's difference; the pass@64's support is the
capability's diagnostic.

The **marker rate's evidence is weaker**: the reflection markers' count is a
surface behaviour; a rising marker count is not evidence of a new internal
algorithm. The responses are inspected; the markers' correlation with
correctness and length is the check. The section's measured effects are the
length, the format, the marker rate and the pass@1; the capability's question
is the pass@64's. The distinction between the surface's marker and the
capability's support is the section's caution.

The **RL's signal and the capability**: the group's mixed probability's
formula ($1 - p^K - (1-p)^K$) is the RL's signal's probability; a task whose p is near zero
has no signal and no capability's learning; a task whose p is high has
signal but little capability to add. The difficulty's calibration (the base's
pass rate between 0.2 and 0.6) is the signal's design; the capability's
diagnosis at the extremes is the pass@64's. The exercise's pass@1 against
pass@64 by stage is the section's decomposition.

The **evaluation's limits**: pass@64 at 200 problems and 64 samples is the
evaluation's cost (12,800 samples); the sampling's temperature and the cap's
truncation; the base's and the RL's samples' costs' comparison at matched
compute. The evaluation's pass@64's interval is wide at 200 problems; the
claim's rule's "not resolved at one seed" applies. The capability's question's
answer is the section's estimate under the sampling's settings; the sampling's
temperature's change changes the support's measured values.

### Practical Choices and Troubleshooting <a id="reason-troubleshoot" name="reason-troubleshoot"></a>

The section's practical choices are the recipe's hyperparameters, and each has
a diagnostic. **Cold-start SFT**: the traces' count (about 4,000; the
SFT-then-RL's 500 traces), the epochs (two for the SFT arm; one for the
warm-up), the learning rate ($10^{-5}$), the sequence length (1,024 tokens' cap),
the mask (assistant's tokens plus the end of turn). The SFT arm's diagnostics:
the format rate (the `<think>` markers' presence), the mean tokens (the teacher's
length), the pass@1 (the imitation's ceiling). A SFT whose format rate is low
is the template's or the data's problem; a SFT whose length is much longer
than the teacher's is the mask's or the truncation's.

**RL from the base**: the group size K = 8, the prompts per step, the response
cap (1,024 student tokens), the sampling temperature (1.0), the format
reward's weight (0.1), the KL coefficient and the clip's settings; the base's
prompt is the plain-text "Show your reasoning in `<think>` tags, then write `#### answer`".
The arm's diagnostics: the mixed group's fraction (the signal's), the format
reward's saturation's step, the answer-missing rate, the truncation rate, the
entropy's decline, the length's growth and the pass@1 and pass@64. The
troubleshooting table:

| symptom | likely cause | check |
|---|---|---|
| all groups zero-variance from the start | base's pass rate near zero | pilot's pass rate; difficulty's calibration; cold-start SFT |
| format reward saturates before any accuracy move | the format's cheap reward; the accuracy's signal absent | the format reward's weight; the verifier's reward's variance |
| answer-missing rate high | the format's prompt; the extraction's mismatch | the prompt's instruction; the extraction's parser |
| truncation rate high | the length cap; the length's growth | the cap (1,024); the truncation's count; the response's length |
| entropy collapses | the update's size; the high-probability tokens' advantage | the entropy's curve; the asymmetric clip; the reset |
| length grows with no accuracy gain | the length's side effect; the reward's saturation | the length's curves of correct and incorrect; the plateau |
| pass@1 rises but pass@64 flat | the sharpening; no capability's change | the pass@64's value; the evaluation's seeds |

The **troubleshooting's order**: check the signal first (the mixed group's
fraction), then the format (the saturation, the answer-missing), then the
accuracy (the pass@1 and pass@64), then the dynamics (the length and entropy).
A run whose mixed groups are rare has no signal, whatever the optimizer's
settings; a run whose format reward saturates before the accuracy's move needs
the verifier's signal; the diagnostics' order is the checklist.

The **RL's settings' sensitivity**: the group size K's change (4, 8, 16)
changes the signal's probability and the sampling's cost; the format reward's
weight's change changes the format's speed and the hacking; the KL
coefficient's change changes the drift's constraint; the clip's change changes
the update's size; the learning rate's change changes the speed; the prompts
per step changes the batch's size. The exercise's settings' comparison is the
measurement; the defaults are the notebook's.

The **mask and template's checks**: the assistant's tokens' mask (the prompt's
tokens are not supervised); the template's equality between the training and
the evaluation; the think block's empty block's first-token effect; the
end-of-turn's supervision; the truncation's mask's last token's `-100` for the
first of a packed segment. The checks are the SFT's; the errors are silent;
the format's rate is the diagnostic.

The **compute's plan**: the T3's two GPUs per arm (one rollout, one training),
the 1.7B's full fine-tuning's 27.5 GB state, the 38 GiB's cap's fallback (the
response cap 1,024 to 768; the arm to the T2 reduction), the T3's one seed and
the T2's three; the grid's FLOPs; the evaluations' cadence. The plan's choices
are the notebook's; the budget's cut (the RFT arm and the reset variant's T3)
is stated.

### The Reasoning Pipeline in Context: Related Methods and Comparisons <a id="reason-relations" name="reason-relations"></a>

The reasoning pipeline's stages are instances of the chapter's earlier
methods, and placing them together makes the methods' relations visible.
**Cold-start SFT** is supervised instruction tuning on a particular mixture
(the teacher's verified traces), with the completion-only mask of [Section 24.2](08_finetuning.md#sec_lm_sft).
**RLVR** is the GRPO of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) with the arithmetic verifier and the format
reward; its group's baseline, its divisors and its clip are the single-turn
method's. **Rejection-sampling SFT** is the self-training variant of SFT; its
gradient is the policy gradient without a baseline, and its relation to GRPO
is the three differences the toy checks. **Distillation** is [Section 26.1](#sec_lm_distillation)'s and [Section 26.2](#sec_lm_onpolicy_distillation)'s;
the trace-based distillation is the sequence-level/teacher-prefix form, and
the on-policy distillation is the student-prefix dense-reward form. The
pipeline's stages' order is not a hierarchy: the four-stage pipeline's second
RL is the rejection-sampling's data's consumer, and the distillation is the
alternative to the RL.

The **comparisons** the section makes: SFT against RL at matched compute (the
seen-unseen gap); SFT then RL against RL from the base (the format's warm
start's effect); RFT against GRPO (the baseline's effect); the distillation
against the RL (the dense reward's token efficiency, [Section 26.2](#sec_lm_onpolicy_distillation)'s hypothesis); the
reference's reset against the no-reset (the anchor's effect on the plateau);
the prolonged RL against the short (the plateau's existence). Each
comparison's confounders (the templates, the teacher, the seeds, the compute)
are the earlier subsections' checks; the paired interval and the seed rule are
the claims'.

The **related literature**: the reasoning models' reports (R1's R1-Zero and
the cold-start stages; the Qwen3 and other families' post-training) are the
sources of the pipeline's table. The GRPO's origin, the DAPO's aggregation,
the Dr. GRPO's removal of the standard deviation, the GSPO's sequence ratio
and the CISPO's clipping are the RLVR section's relatives; the reasoning
pipeline's RL stage inherits them. Rejection-sampling fine-tuning's relation
to the policy gradient is the chapter's derivation; the "self-training" and
"STaR"-style literatures are the relatives. The distillation's amount's link
to the teacher's traces is the [Section 26.1](#sec_lm_distillation) and [Section 26.2](#sec_lm_onpolicy_distillation) family's. The test-time methods
(the next sections' parallel and sequential compute) are the complements: a
model's capability can be bought with training tokens or with test-time
tokens, and the chapter's comparisons are the cost's trade.

The **differences from the agentic RL of [Section 27.4](11_agents.md#sec_lm_agentic_rl)**: the reasoning's episode is
single-turn (a prompt and a response) with the trace's tokens all the
policy's; the agent's episode is multi-turn with the observations masked. The
reasoning's verifier is the arithmetic checker; the agent's is the hidden
tests. The reasoning's reward is the terminal correctness; the agent's is the
task's outcome. The two sections share the GRPO's core, the mask's (for the
agent), the group's baseline and the clipped surrogate; the reasoning's trace
data and the agent's environment are the differences. The agentic RL's mask
derivation applies to the reasoning's single-turn case trivially (the mask is
all the response's tokens).

The **diagnostic's comparison across the relations**: the entropy's fall is
the RL's; the length's growth is the RL's; the format's rate is the SFT's; the
pass@64's change is the capability's. The on-policy distillation's per-token
KL and the RL's KL penalty are two views of the drift; the resets' and the
distillation's references are different anchors. The cross-section
comparison's metric set is the chapter's common panel: accuracy, pass@k,
length, truncation, entropy, KL, FLOPs. The relations' table is the section's
summary's row; the methods' names and their places.

### Worked Cases: Mixed Groups, Resets and the Grid <a id="reason-worked" name="reason-worked"></a>

The **mixed group's probability** is the first worked number. At p = 0.1 and K = 8:
$1 - 0.1^8 - 0.9^8 = 1 - 10^{-8} - 0.430467 \approx 0.5695$; at K = 32: $0.9^{32} = 0.034337$, $0.1^{32} \approx 0$, so the probability is $\approx 0.9657$; the exercise's check values
0.570 and 0.966 match. At p = 0.5 the probability is $1 - 2 \cdot 0.5^K$: at K = 8, $1 - 2/256 = 0.992$; at K = 4,
0.875. The easy and hard ends of the difficulty range need the larger group or
a curriculum; the section's K = 8 is the single-turn default. The simulation's
200,000 groups at the four probabilities and $K \in \\{4, 8, 16\\}$ matches the formula within
three standard errors.

The **RFT–GRPO factor**: at K = 2 the shrinkage $(K-1)/K = 0.5$; the toy's exact RFT
gradient equals the policy gradient to $10^{-12}$ and the GRPO-centered update equals
half it. The factor's general K: $(K-1)/K$; at K = 8, 0.875. The standard deviation's
normalization's effect: for binary rewards the expected standard deviation is
a function of p (the $w\_K(p)$ weight of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr): 2.33 at p = 0.1, 1.96 at 0.3, 1.86 at
0.5, K = 8); the standardization up-weights the easy and hard prompts. The
RFT's lack of the standardization is its unnormalized REINFORCE's scale.

The **pass@k numbers**: with p = 0.3 and n = 8 samples, the stub's pass@8 equals
$1 - 0.7^8 = 1 - 0.057648 = 0.942352$; the evaluation's pass@8 at 200 problems with n = 64 uses the unbiased
estimator $1 - \binom{n-c}{8}/\binom{n}{8}$. The pass@64 at n = 64 is the indicator of any correct sample; the
base's and the RL's values' difference is the capability's question. The
pass@1 at p = 0.3 is 0.3; the ratio pass@64/pass@1's interpretation: the
sampling's coverage's width.

The **compute's numbers**: the 1.7B student's full fine-tuning state is 27.5
GB (16 bytes per parameter); the T3's two GPUs per arm (one rollout, one
training) leave about 10 GB per training GPU after the state, so gradient
checkpointing and the chunked loss are required; if the peak exceeds 38 GiB
the response cap is shortened from 1,024 to 768 tokens. A step's FLOPs: the 64
prompts by K = 8 samples of 1,024 tokens generate $64 \cdot 8 \cdot 1{,}024 = 524{,}288$ tokens; at $2 N\_{\text{ne}}$ per
generated token with $N\_{\text{ne}} \approx 1.4 \cdot 10^9$ that is about $1.47 \cdot 10^{15}$ FLOPs for the generation, and the
training over the same tokens at $6 N\_{\text{ne}}$ is about $4.4 \cdot 10^{15}$ FLOPs (the attention
excluded). The SFT arm's teacher-trace generation's tokens are in the all-in
ledger; the student-only's curve hides them.

The **evaluation's numbers**: 500 problems per split at each of eight
evaluations; 200 problems with n = 64 for the pass@k claims; the grid's $C/8$
cadence; the log-linear interpolation between measured points; the T3's one
seed and the T2's three; the claim's "twice the maximum seed spread" and the
clustered interval's zero exclusion. The numbers are the chapter's grid's
arithmetic; the reader's check's values are the mixed group's, the factor's,
the pass@8's and the FLOPs'. A table that disagrees with them has a different
convention or a wrong entry.

### Open Questions: Training Reasoning Models <a id="reason-open" name="reason-open"></a>

The pipeline's stage attribution is the first open question. The four-stage
pipeline's gains' attribution to the stages is measured by the arms that
differ in one stage; the interactions (the SFT's format's effect on the RL's
speed, the RL's length's effect on the RFT's data) are the composition's open
question. The chapter's grid's arms are a partial design; the stage's compute
split's optimization is the exercise's; the larger question is which stage's
mechanism is the gain's source. The notebook's claim is a difference's
existence, not the mechanism's explanation.

The RL's capability versus sharpening is the second. The pass@64's evidence
decomposes the change into the support's and the mass's; the base's and the
RL's pass@64's values are the measurement; the mechanism (the RL's reward's
structure, the base's priors) is the open theoretical question. The scaling of
the sharpening (how pass@1 and pass@64 move with the compute) is the
empirical's.

The trace data's source is the third. The teacher's quality (a larger teacher,
a different teacher, a verifier-filtered mixture) and the teacher's errors (a
wrong trace that passes the verifier? the verifier's exactness) bound the
SFT's ceiling. The synthetic traces' diversity and the teacher's coverage are
the data's. The distillation's on-policy form uses the student's prefixes; the
trace SFT uses the teacher's; the prefix's choice's trade is [Section 26.2](#sec_lm_onpolicy_distillation)'s.

The evaluation's claims at one seed is the fourth. The T3's single seed, the
T2's three-seed envelope, the "twice the maximum seed spread" rule and the
clustered interval are the section's compromise with the compute's cost. The
evaluation's pass@64's cost (the 64 samples per problem) and the splits'
coverage; the benchmark's contamination and leakage; the templates'
seen/unseen/unseen-hard categories. The field's benchmarks change; the
chapter's arithmetic's splits are the book's.

The length and entropy's dynamics is the fifth. The plateau, the length's
growth and the entropy's collapse are the prolonged RL's; the remedies (the
reset, the asymmetric clip, the entropy bonus, the temperature) are the
section's measured or the exercise's. The theory, the open question: which
objective's terms cause the collapse and which remedy is the principled one.
The on-policy distillation's reverse KL's mode-seeking and the RL's KL penalty
are the chapter's two anchors; the distillation's and the RL's dynamics'
comparison is the chapter's open direction.

The **fifth's** relation to the chapter's next sections: the process reward
models, the test-time compute and the sequential compute are the complements
to the training-time's pipeline. Whether the capability comes from the
training's tokens, the data's quality or the test-time's sampling is the
chapter's overarching question; the section's pipeline is the training-time's
answer's part. The open questions are the chapter's research's directions; the
section's code and committed logs are the starting point.

### Limits of the Section's Evidence <a id="reason-limits" name="reason-limits"></a>

The section's comparisons are at one scale and one data family, and the
reading must keep their limits. The arithmetic tasks' templates are the
chapter's generated ones; a reasoning task in another domain (code, geometry,
logic) has different verifiers, traces and difficulty distributions. The `test_unseen_templates`
and `test_harder` splits probe the generalization within the arithmetic family; they do
not replace a domain's own evaluation. The T3's one seed and the T2's three
are the compute's compromise; the "not resolved at one seed" rule is the
claim's honesty, not a guarantee that the noise is small. The reader should
read the numbers as the chapter's measurements and the methods' ordering's
evidence at that scale.

The **stage attribution's** limit: the arms differ in more than the stages'
labels. The SFT's traces' teacher, the RL's template (the plain-text prompt)
and the SFT's `d2l.CHATML_V1` differ; the templates are part of the arm, as the section
says, and the SFT-versus-RL comparison's interpretation must include the
template's effect. The teacher-trace generation's cost is in the all-in
ledger; the student-only's curve is the alternative convention. The
comparisons' matched compute is the FLOPs' accounting's; the wall-clock's
ordering can differ because the decode's memory-bound's time is not the FLOPs'
order. The section's rule is the FLOPs' grid with the wall-clock beside.

The **verifier's** limit: the arithmetic checker's exactness is the section's
strength, and the exactness's coverage (the canonical answer forms, the boxed
answers, the hedge) is [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)'s. A task whose verifier is learned or lenient has
the reward hacking's risk; the format reward's 0.1 is cheap to hack, and its
saturation's check is the guard. The truncated responses' reward is zero and
the answer-missing's is zero; the diagnostics separate the two. The RL's
reward's coverage of the task's behaviours is the verifier's design's, not the
section's.

The **data's** limit: the teacher's traces are one teacher's reasoning; the
teacher's errors (a wrong trace passing the verifier?) are the SFT's ceiling;
the teacher's style and biases are copied. The traces' 4,000 count and the
500-trace warm-up are the chapter's numbers; the trace lengths' cap's
truncation's fraction is recorded. The teacher's licences (the checkpoint
table) and the derived weights' redistribution's restriction are the data's
legal's fields. The `OpenR1-Math-220k`'s optional traces' provenance is the optional arm's.

The **evaluation's** limit: the pass@k at n = 64 on 200 problems is the
sampling's coverage's measure; the pass@64's indicator's noise at the base's
low pass rates is the interval's width; the 500-problem splits' accuracy's
intervals are the binomial's plus the cluster's. The sampling's temperature
(1.0) and the response cap (1,024) are the evaluation's settings; the greedy
accuracy is a different number from the sampled's. The chapter's claims are
the differences that pass the rule; the absolute levels are less robust. The
exercise's pass@1 against pass@64 by stage is the section's diagnostic read.

The **generalization's** limit: the section's question — the seen-unseen gap's
difference — is the generalization's test within the arithmetic's templates; a
model's general reasoning's claim needs the domain's evaluations. The
chapter's later sections' test-time compute's methods use the same families;
the chapter's cross-section's comparisons are the book's. The section's open
questions list the directions; the reader's extension to a new domain would
need the verifier, the traces and the splits rebuilt for the domain, and the
template's and the format's contracts re-checked.

### A Checklist for a Reasoning Training Run <a id="reason-checklist" name="reason-checklist"></a>

A reasoning training run's checklist is the section's fields. **The base**:
the model, its revision, its template, the format's contract (the think tags,
the answer marker `####`, the end of turn); the base's pass rate on the training
distribution (the difficulty's pilot); the base's pass@64 on the unseen split
(the capability's baseline). **The traces**: the teacher (model, revision,
thinking mode, temperature 0.6, top-p 0.95, top-k 20, never greedy), the count
(about 4,000; the warm-up's 500), the verification (the exact verifier, the
keep rule), the re-rendering (the student's template), the length's cap
(1,024; the teacher's 2,048), the dropped fraction, the licence. **The SFT**:
the epochs (two; the warm-up's one), the learning rate ($10^{-5}$), the mask (the
assistant's tokens plus the end of turn), the sequence length. **The RL**: the
GRPO's settings (K = 8, the group's baseline, the divisor, the clip), the
format reward's weight (0.1), the sampling's temperature (1.0), the response
cap (1,024), the KL's coefficient, the prompts per step (64 at T3's design),
the learning rate, the optimizer (AdamW, bf16 weights, fp32 state), the
reset's cadence ($C/4$ for the reset arm). **The rejection-sampling**: the
rounds (two at T2), the filter (all-correct; the exercise's shortest-correct),
the SFT's settings. **The evaluation**: the splits (seen, unseen templates,
harder, GSM8K test), the grid ($C/8$ FLOPs), the 500 problems, the 200 problems
with n = 64 for pass@k, the pass@1/8/64, the length, truncation,
answer-missing, marker rate, entropy, the FLOPs ledger (student-only and
all-in), the seeds (T3's one, T2's three), the claim's rule. **The checks**:
the RFT identity, the signal simulation, the format reward's 12 strings, the
stub pass@8, the (template, numbers) disjointness, the task log-probability's
checks. **The licences**: the checkpoint table.

The checklist's order is the run's order: the base's pilot, the traces'
generation and verification, the SFT, the RL, the rejection-sampling, the
evaluations. The section's notebook follows it; the table's arms are the
checklist's variants. A reader who fills the checklist has the run's report;
the claims' rule's tests are the report's reading.

The checklist's common failures: the template's mismatch (the teacher's
re-rendering or the arm's template), the mask's leak (the prompt's tokens in
the SFT's loss), the format reward's saturation (the hacking's check), the
base's pass rate near zero (the mixed group's signal), the length's cap's
truncation (the dropped fraction's report), the seeds' rule (the T3's single
seed's claim), the teacher's tokens' omission (the all-in ledger's
convention). Each failure has its check in the sections' tests; the
checklist's fields are the checks' targets.

The section's place in the chapter: the pipeline is the training-time's
reasoning; the next section's process supervision is the step-level's reward;
the test-time's sections are the sampling's compute. The three are the
capability's three sources (the training's data and reward, the step-level's
signal, the test-time's tokens), and the chapter's cost ledger compares them.
The reasoning training's checklist is the training-time's part; the chapter's
overarching question is the three sources' allocation.

### Reading the Section's Claims <a id="reason-reading" name="reason-reading"></a>

The section's claims are the seen-unseen gap's differences between the arms at
matched compute, under the paired interval clustered by template and the seed
rule. A reader should read them with the following conditions in mind. The
template of each arm is part of the arm: the SFT, SFT-then-RL, RFT and
evaluation prompts use `d2l.CHATML_V1`; the RL-from-base uses the plain-text prompt with
the `<think>` format instruction. The comparison of the SFT arm against the RL arm
therefore includes the template's difference as well as the method's; the
section states this and the reader should not attribute the whole difference
to the method. The `d2l.CHATML_V1` and the plain-text prompt's first-token distributions
differ; the format's contract is the same (the markers and the answer line)
but the rendering is not.

The compute's convention is the second condition: the SFT arm's curve is drawn
twice, student-only and all-in, and the teacher's trace-generation tokens are
in the all-in count. A comparison of the SFT's student-only curve with the
RL's curve is not a comparison at matched all-in compute; the section's claim
uses the all-in. The wall-clock is beside the FLOPs because the decode's
memory-bound's time can reorder the phases; the claims are on the FLOPs' grid
with the wall-clock reported.

The third condition is the evaluation's sampling: the pass@1 is reported both
greedy and sampled; the pass@8 and pass@64 at n = 64 are the pass@k
estimator's; the 200-problem subset is the pass@k claims' sample, the
500-problem splits are the accuracy's. The greedy accuracy and the sampled
accuracy differ; the pass@k's estimator assumes the samples are independent
draws from the policy, and the temperature's 1.0 and the cap's truncation are
the sampling's settings. The seed's rule: at T3 one seed per arm; a difference
is stated only if it exceeds twice the maximum seed spread of the T2 reduction
and the paired interval excludes zero; otherwise the table says "not resolved
at one seed".

The fourth condition is the base's capability: the pass@64's value is the
base's sampling coverage; the RL's pass@1's rise with the pass@64's flatness
is the sharpening. A reader who reads only the pass@1's rise and calls it "the
RL learned reasoning" has skipped the pass@64's check and the marker count's
caution. The section's language is the measured effects' language: length,
format, marker rate, pass@1, pass@64; the internal algorithm is not a measured
object.

The fifth condition is the data's and the teacher's scope: the arithmetic
family's templates, the teacher's verified traces, the 1,024-token cap, the
trace count and the licences. The results are the chapter's at its scale; the
domain's extension needs its own verifier, traces and splits. The section's
claims are the measurement's; the collection's comparisons across sections
(the process supervision and the test-time compute) use the same splits and
the same ledger, which is what makes the chapter's table comparable across the
sections.

A reader who applies the checklist to a reported reasoning training run can
compare it with the section: the fields should match, the diagnose's order
should be the same, and the claims' conditions should be stated. The
checklist's absence is the report's gap; the section's own report fills it,
and the numbers' checks are the worked cases' arithmetic.

The section's closing advice is to read a reasoning result's numbers through
the checklist and the diagnostics before the method's name. Length, format,
marker rate, pass@1 and pass@64 each move for a different reason; the mixed
group's probability measures the signal; the template and the compute
convention decide the comparison; and the stages' data and signals decide what
a difference can mean. A result that reports only an accuracy and a method's
name has the picture's smallest part.

The section's four pipelines, its diagnostic panel and its compute ledger are
one argument: the training-time recipe for reasoning is a sequence of stages
whose effects are separable and measurable, and the reported claims must be
read under the section's conditions. The reader's next section adds the
step-level rewards for the cases where the final verifier's sparse signal is
not enough; the test-time sections then price the tokens spent at inference.

The checklist's fields and the worked numbers are the section's compact form:
a reader who has them can reproduce the comparisons' arithmetic, check a
reported table for consistency and place a new reasoning result within the
chapter's family of methods without re-deriving the stage's design from
scratch.

The section's numbers, its pipelines and its diagnostics form the
training-time recipe for reasoning that the rest of the chapter builds on: the
process supervision's step rewards refine the sparse verifier, and the
parallel and sequential test-time methods spend inference tokens where this
section spends training tokens.

### What the Notebook Measures <a id="reason-notebook" name="reason-notebook"></a>

The notebook asks whether, at matched compute, SFT on teacher traces or RL
from the base generalizes better to unseen templates, and which stage buys
pass@1 against pass@64.

The student is Qwen3-1.7B-Base at T3 and Qwen3-0.6B-Base at the T2 reduction
(three seeds); the trace teacher is Qwen3.5-4B in thinking mode (temperature
0.6, top-p 0.95, top-k 20, never greedy), loaded text-only, producing about
4,000 verified traces (up to four per problem) re-rendered through `d2l.CHATML_V1`. The
`chain` train split is streamed with prompts never repeated, and evaluation runs
every $C/8$ FLOPs on 500 problems per split. Responses are at most 1,024 student
tokens (2,048 for the teacher), and the optimizer is AdamW with bf16 weights
and fp32 optimizer state.

The arms are SFT on traces (two epochs, learning rate $10^{-5}$, with teacher tokens
counted in the all-in ledger); RL from the base (verifier plus 0.1 times `d2l.format_reward`,
GRPO with K = 8 and the configuration of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr), plain-text prompt without a chat
template); and SFT then RL (500 traces, one epoch, then RL with a 10/90 budget
split by FLOPs). At the T2 reduction only there are also rejection-sampling
SFT (two rounds) and a reference-reset variant every $C/4$. The RL arm is
extended threefold on its own GPU pair as prolonged RL with no reset, and
re-evaluated at pass@64 on the harder slice.

The checks are: `d2l.rejection_sample` keeps only verified samples; `d2l.format_reward` is checked on 12
hand-written strings; `d2l.eval_families` with a stub engine at p = 0.3 returns pass@8 equal to
$1 - 0.7^8$ over 2,000 problems; the generator asserts that the (template, numbers)
pairs are disjoint between train and every test split and prints the result;
the RFT gradient identity and the signal simulation match as described above.
Templates are part of the arm: the SFT, SFT-then-RL, RFT and evaluation
prompts use `d2l.CHATML_V1`, while RL from the base uses the plain-text prompt "Show your
reasoning in `<think>` tags, then write `#### answer`" with no chat template. The teacher uses
Qwen's template with thinking enabled, and its traces are re-rendered. If the
teacher yields too few verified traces at the T2 reduction, Qwen3-4B is the
fallback; teacher traces longer than 1,024 student tokens are capped and the
dropped fraction is recorded in the all-in ledger.

The claim that survives the noise is that the seen-unseen gap differs between
arms, with pass@k intervals at $k \in \\{1, 8, 64\\}$ on 200 problems with n = 64. At T3 there is
one seed per arm, so a comparison is stated only if the difference exceeds
twice the maximum seed spread of the T2 reduction and the paired interval
(clustered by template, by the clustered bootstrap of [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics)) excludes zero;
otherwise it says "not resolved at one seed". Each split reports accuracy at 1
(greedy and sampled), pass@8 and pass@64, mean tokens, truncation rate,
answer-missing rate, marker rate and entropy, with `d2l.compute_matched_grid` interpolating the
matched-FLOPs grid log-linearly and never extrapolating.

The reused pieces are `d2l.grpo_train` (through `d2l.grpo_train_with_reset` for the reset arm), `d2l.verify_math`, `d2l.sample_responses`, `d2l.sync_weights`, `d2l.sft_train`,
`d2l.launch` for the T3 job script, `d2l.pass_at_k`, `d2l.extract_answer`, `d2l.chunked_lm_loss` and `d2l.ComputeLedger`. The T1 configuration
rebuilds every table and plot from the committed logs and evaluation JSON; a
live opening cell on 100 problems loads Qwen3-1.7B (thinking and non-thinking)
and DeepSeek-R1-Distill-Qwen-1.5B one at a time, and an optional LoRA SFT
smoke run trains 200 traces for 30 steps.

The T3 job runs once per release through `d2l.launch`: three arms on two GPUs each, one
rollout GPU and one training GPU. Full fine-tuning state of the 1.7B student
is 27.5 GB, leaving about 10 GB per training GPU, so gradient checkpointing
and the chunked loss of [Section 21.1](05_pretraining.md#sec_lm_data_path) are required; if the peak exceeds 38 GiB the
maximum response is shortened from 1,024 to 768, then that arm moves to the T2
reduction, but one arm is never given LoRA while the others use full
fine-tuning. The RFT arm and the reset variant are cut from T3 if the budget
is tight. The licences are those of the released checkpoints: Qwen3 and OpenR1
are Apache-2.0 and DeepSeek-R1-Distill-Qwen-1.5B is MIT, and derived weights
of released reasoning models are not redistributed.

| checkpoint | licence | use |
|---|---|---|
| Qwen3-1.7B, thinking and non-thinking | Apache-2.0 | live opening cell, 100 problems |
| DeepSeek-R1-Distill-Qwen-1.5B | MIT | live opening cell |
| OpenR1-Math-220k | Apache-2.0 | optional candidate traces with provenance |

<!-- Figure slot: fig_lm_reason_pipeline: the four pipelines as stages with their data and signal. -->
<!-- Figure slot: fig_lm_reason_passk: seen against unseen accuracy and pass@k by arm. -->
<!-- Figure slot: fig_lm_reason_flops: accuracy against student-only and all-in FLOPs, with the SFT arm drawn twice. -->

### Summary <a id="summary-3" name="summary-3"></a>

- A reasoning model is a staged pipeline: cold-start SFT on verified traces,
  RL with verifiable rewards and a format reward, rejection-sampling SFT, and
  distillation into smaller models; each stage has its own data and signal,
  stated by the sources and measured by the notebook.
- RL from a base model changes length, format, reflection markers and pass@1;
  pass@k at large k tests capability, and a rising marker count is not
  evidence of a new internal algorithm. A binary group of K carries nonzero
  advantage only when mixed, probability $1 - p^K - (1-p)^K$: at K = 8, 0.149, 0.337, 0.832 and
  0.992 for $p = 0.02, 0.05, 0.2, 0.5$.
- Rejection-sampling SFT is REINFORCE without a baseline; GRPO differs by the
  group-mean subtraction (negative evidence), the standard-deviation division
  and the $(K-1)/K$ shrinkage. The toy checks the RFT gradient identity to $10^{-12}$ and
  the shrinkage at K = 2.
- Group baseline, leave-one-out, divisor and asymmetric clip are restatements
  from [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) and [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences); SFT is behaviour cloning; distillation and the
  compute ledger are those of [Section 26.1](#sec_lm_distillation).
- Prolonged RL plateaus while length grows and entropy falls; reference resets
  run through `d2l.grpo_train_with_reset`, and the SFT arm is plotted student-only and all-in because
  teacher tokens are part of the cost.
- The notebook compares SFT on traces, RL from the base, SFT then RL, plus the
  T2-only RFT and reset arms, checks the rejection sampler, format reward and
  stub pass@8, and states a difference only under the T3 seed-spread and
  clustered-interval rule.

- A reasoning model is a staged pipeline — cold-start SFT on verified traces,
  RLVR with a small format reward, rejection-sampling SFT and distillation —
  with each stage's data and signal; the R1-Zero, cold-start, four-stage and
  distillation pipelines are the table's rows, and a stage's contribution is
  measured by the arms differing in it.
- Reasoning's format is a contract (`<think>` tags, `#### answer`, end of turn) stated by the
  prompt and parsed by the verifier; the format reward of weight 0.1 teaches
  the format early but saturates before accuracy; the template's first-token
  effect and the answer-missing/truncation rates are its diagnostics.
- RL from a base model changes length, format, reflection markers and pass@1;
  a mixed group's probability is $1 - p^K - (1-p)^K$ (0.149, 0.337, 0.832, 0.992 at K = 8 for
  $p = 0.02, 0.05, 0.2, 0.5$), so the difficulty is calibrated to the base's pass rate; pass@64
  separates capability from sharpening and a rising marker count is not
  evidence of a new algorithm.
- Rejection-sampling SFT is REINFORCE without a baseline: its gradient equals
  the policy gradient to $10^{-12}$ on the toy, GRPO differs by the group mean
  (negative evidence), the standardization and the $(K-1)/K$ shrinkage; iterative
  RFT, its yield $1-(1-p)^K$, and the filter variants (all-correct, best-of-K,
  shortest-correct, majority) are the design choices.
- Compute is compared at matched FLOPs via the ledger ($2N\_{\text{ne}}$ per
  generated/scored token, $6N\_{\text{ne}}$ per trained token), with student-only and all-in
  curves (teacher tokens included), a log-linear matched grid $C/8$ with no
  extrapolation, and a 10/90 split for SFT-then-RL.
- Prolonged RL plateaus while length grows and entropy falls; the reference
  reset every $C/4$ through `d2l.grpo_train_with_reset` relaxes the anchor, and the entropy's remedies
  (asymmetric clip, entropy bonus, reset, temperature) are the diagnostics'
  responses.
- Evaluation uses the seen/unseen-templates/harder splits and public GSM8K
  test at 500 problems, pass@1/8/64 at $n=64$ on 200 problems, 200,000-group
  signal simulation, template-clustered paired intervals, the T2 three-seed
  envelope and the T3 single-seed rule ("not resolved at one seed"); claims
  are the seen-unseen gap differences, not the absolute levels.
- Trace data are a thinking teacher's (Qwen3.5-4B, temperature 0.6, top-p
  0.95, top-k 20, never greedy) verified traces, re-rendered through `d2l.CHATML_V1`,
  capped at 1,024 student tokens (2,048 teacher) with the dropped fraction
  recorded, and (template, numbers) disjointness asserted.
- Limitations: one arithmetic family and scale, template confounds in the
  arms, the verifier's coverage, the teacher's errors and licences, the
  pass@64 noise at low pass rates, and the generalization beyond the
  arithmetic templates left to the later sections.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(derive) The compute split of a three-stage pipeline.** On the committed
   FLOPs grid, find the split of SFT, RL and rejection-sampling SFT that
   minimizes all-in FLOPs for a target unseen accuracy, using `d2l.compute_matched_grid`; state where
   the teacher's tokens enter the objective.
1. **(derive) The signal probability.** Evaluate $1 - p^K - (1-p)^K$ at p = 0.1 for K = 8 and K = 32;
   check the values 0.570 and 0.966, and say which group size the easy and
   hard ends of the difficulty range need.
1. **(check) The RFT identity on the toy.** On the four-prompt verifier toy of
   [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences), show that the exact RFT gradient equals the exact policy gradient to
   $10^{-12}$ and that the GRPO-centered update equals $(K-1)/K$ times it at K = 2.
1. **(measure) Trace length against RL steps.** From the committed logs, plot
   mean response length against RL steps for the RL-from-base and SFT-then-RL
   arms and say whether length plateaus before accuracy does.
1. **(measure) Format reward saturation.** Find the step at which `d2l.format_reward`
   saturates and compare it with the first accuracy gain; state whether the
   format reward could be the cause of the gain.
1. **(measure) Pass@1 against pass@64 by stage.** On `test_unseen_templates`, compute the greedy
   accuracy and pass@64 for each stage and say which stage buys pass@1 and
   which buys pass@64.
1. **(open) RFT with a shortest-first filter.** Add a fourth arm at T1 that
   keeps the shortest correct sample per problem in rejection-sampling SFT;
   report accuracy, mean length and pass@64 against the other arms.

1. **(derive) Mixed-group probabilities.** Evaluate $1 - p^K - (1-p)^K$ at p = 0.1 for K = 8 and K = 32
   (check 0.570 and 0.966); say which K the easy and hard ends need.
1. **(derive) The RFT–GRPO factor at general K.** Show the GRPO-centered
   update equals $(K-1)/K$ times the uncentered one; evaluate at K = 2 and K = 8, and
   state the role of the standardization.
1. **(derive) The yield of rejection sampling.** With success probability p
   and K samples per prompt, derive the probability of at least one correct
   sample and evaluate at p = 0.02, K = 8 (compare 0.149).
1. **(measure) Pass@1 against pass@64 by stage.** On `test_unseen_templates`, compute greedy
   accuracy and pass@64 for base, SFT, RL and SFT-then-RL; say which stage
   buys pass@1 and which pass@64.
1. **(measure) Format-reward saturation.** Find the step at which `d2l.format_reward`
   saturates and compare it with the first accuracy gain; say whether the
   format reward could be the cause.
1. **(check) The compute ledger's all-in convention.** For a step with 64
   prompts, K = 8, 1,024-token responses and a 1.7B student, compute the
   generated and trained FLOPs and the teacher's trace-generation FLOPs;
   compare student-only and all-in curves.
1. **(open) A shortest-correct RFT arm.** Add a T1 arm keeping the shortest
   correct sample per problem in rejection-sampling SFT; report accuracy, mean
   length and pass@64 against the other arms.

## Verifiers and Process Supervision <a id="sec_lm_verifiers" name="sec_lm_verifiers"></a>

Two candidate solutions reach the same wrong answer by different routes; an
outcome scorer rates them alike, while a step scorer finds the first wrong
step in each. One `chain` problem with two candidates split into `Step k:` lines, the
Monte Carlo step labels under them, is the concrete example. An outcome reward
model (ORM) reads the whole solution and returns one score for its
correctness; a process reward model (PRM) reads the prefixes and returns a
score at each step, which is what lets it localize the mistake and what makes
its labels expensive. Who pays for those labels, and whether a scorer trained
on one generator's mistakes still works on another's, are the open questions.

### Outcome and Process Scorers <a id="prm-kinds" name="prm-kinds"></a>

A verifier can read the answer, the whole solution, or its steps:

| scorer | what it reads | trained on | what it localizes |
|---|---|---|---|
| outcome reward model | the whole solution | a correctness label, here the verifier's | the outcome only |
| process reward model | each prefix at a `Step k:` boundary | Monte Carlo or human step labels | the first wrong step, if the labels are good |
| generative verifier | the solution and its own critique | critique-then-verdict data, or zero-shot | the step named in the critique |
| exact verifier | the canonical answer | no learning | nothing beyond right or wrong |

The rows are ordered by how much a label costs and how much it localizes. The
exact verifier of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) is free per answer and says nothing about where a wrong
solution went wrong; the ORM adds a learned score for correctness at the same
granularity; the PRM splits the difference by reading prefixes. The scorer
backbone is Qwen3-0.6B with a rank-32 LoRA and a scoring head (`d2l.ProcessScorer`, built on
the pattern of the reward head of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models) and reading several positions), and `d2l.split_steps`
cuts a solution into `Step k:` lines, with blank lines as the fallback when the
generator ignores the instruction.

### Monte Carlo Step Labels <a id="prm-labels" name="prm-labels"></a>

A step label says how likely the solution is to finish correctly from a
prefix. Since the generator does not tell us that probability, it is estimated
by continuing from the prefix. Run K rollouts from each prefix, check each
with the exact verifier, and let V be the true probability that a rollout is
correct. The **soft label** is the fraction of correct rollouts, with mean V
and variance

$$\mathrm{Var}\left(\hat{V}\_K\right) = \frac{V(1 - V)}{K};$$

the **hard label** is the indicator that at least one rollout is correct, with
mean $1 - (1 - V)^K$, which is optimistic whenever $0 \lt V \lt 1$. At K = 8 the hard label has mean 0.337
at V = 0.05 and 0.942 at V = 0.3, against true values of 0.05 and 0.3. One million
simulated labels at $V \in \\{0.05, 0.3\\}$ and $K \in \\{4, 8, 16\\}$ agree with the two formulas within three
standard errors.

| K | S = 3 | S = 6 | S = 10 |
|---|---|---|---|
| 4 | 4 | 10 | 18 |
| 8 | 8 | 20 | 36 |
| 16 | 16 | 40 | 72 |

Labeling costs tokens: K rollouts from each of the $S - 1$ prefixes, each of
length at most L, costs about $K L (S - 1)/2$ tokens (the table gives the factor in
units of L), about 21 times the solution's own cost at S = 6 and K = 8. That
cost dominates the T2 budget, so `d2l.mc_step_labels` charges every rollout to the ledger, and
if the budget does not fit, K drops to 4 and the problem count to 2,000 with
the ledger reported.

The central caution is what a Monte Carlo-trained process scorer learns: the
value of a prefix **under the labeling generator**, not step correctness in
the abstract. The labels are the generator's success rate from that prefix,
and the scorer learns to imitate them. Step boundaries matter too: solutions
with fewer than 2 or more than 12 steps are dropped from PRM training and the
dropped fraction is reported.

### Credit Assignment along a Chain <a id="prm-credit" name="prm-credit"></a>

Write $V(s\_j)$ for the value of the prefix through step j, the probability that
the solution is correct from there, with $V(s\_0)$ the prior success rate and $R = V(s\_S) \in \\{0, 1\\}$
the outcome. Along the chain of prefixes, $V(s\_j)$ is a martingale, $V(s\_j) = \mathbb{E}[V(s\_{j+1}) \mid s\_j]$, so the
increments

$$\Delta\_j = V(s\_j) - V(s\_{j-1})$$

are step advantages: $\mathbb{E}[\Delta\_i \Delta\_j] = 0$ for $i \ne j$, and

$$\mathrm{Var}(R) = \sum\_{j=1}^{S} \mathbb{E}\left[\Delta\_j^2\right].$$

Local credit uses $\Delta\_j$ as the weight on step j's score in place of the
outcome weight R; by the martingale property the two have the same expected
gradient, as does the value baseline. The variance ordering is not general: on
the four-step chain below the ORM-to-local variance ratios are 1.53, 1.12, 0.84
and 0.64 across the steps, so local credit is noisier than the outcome at the
first step and quieter at the last; the notebook measures the ordering rather
than asserting it. A local step reward is the dense-against-terminal case of
[Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized), now with a scorer that supplies the dense signal; and a scorer used as an
RL reward without a guard invites the reward hacking of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#subsec_rl_sequences_hacking), which is why this
section uses its scorers for reranking only.

The smallest case enumerates a chain of four independent steps, each correct
with probability 0.8, R their product, over the 16 outcomes. The martingale
and variance identities hold to $10^{-12}$ and $\mathrm{Var}(R) = 0.2418$; the outcome weight, the value
baseline and the local credit all have expected gradient 0.0819 at every step;
and the ORM-to-local variance ratios are the four numbers above.

### Generative Verifiers and Calibration across Generators <a id="prm-calibration" name="prm-calibration"></a>

A **generative verifier** writes a critique before its verdict: the model
reads the candidate solution, names the step it disagrees with and why, and
only then emits correct or incorrect. The critique is the localization, the
verdict is the label, and the same model does both. In the zero-shot instance
a single prompt asks the part's Qwen3.8-27B judge to critique the solution
step by step and then give a verdict; the critique's first disagreement marks
the step, and the exercise compares this zero-shot verifier with the trained
scorers on MATH-500.

Two numbers summarize a scorer's quality. **AUROC** is the probability that a
randomly chosen correct solution receives a higher score than a randomly
chosen incorrect one, i.e., the area under the receiver operating
characteristic curve; it measures ranking and is what reranking needs.

**ECE** (expected calibration error) is the weighted average gap between predicted
probability and observed frequency across bins of predicted confidence, here
15 bins with reliability diagrams; it measures whether a score of 0.7 means
correct seven times in ten. `d2l.auroc` and `d2l.ece` compute both.

Calibration is tied to the generator that produced the labels. A scorer
trained on the labeling generator π estimates the continuation success rate
under π; on a stronger generator the true rate is higher than the scorer
predicts, so the scorer under-estimates it, and on a weaker generator the true
rate is lower, so it over-estimates. The direction is a prediction of the
section and is tested on the three evaluation pools (Qwen3-0.6B, 1.7B and 4B).
The scorer may also be the right answer only for its own generator: the
process gain at best-of-16 on the training generator and its drop on the other
two is the claim the notebook can state or fail to state.

### Verification as a Decision Problem <a id="prm-verifier-decision" name="prm-verifier-decision"></a>

A verifier is a function s that maps a candidate solution x to a real score.
The task has a hidden binary label $y \in \\{0, 1\\}$: correct or incorrect. An exact
verifier returns y when the candidate's answer can be canonicalized and
compared with the reference; a learned verifier returns an estimate of the
probability that the candidate is correct. The two uses of the score are
different and the section's metrics follow the split. **Ranking** uses only
the order of the scores, to pick a candidate from a pool; it is what reranking
and best-of-n need, and AUROC is its threshold-free measure. **Decision** maps
the score to a label, $\hat{y} = \mathbf{1}[s(x) \ge \tau]$, and needs the score's scale; ECE measures whether
that scale means what it says.

The Bayes-optimal scoring function for a pool of candidates from a generator π
is the conditional probability $V(x) = P(y = 1 \mid x)$ under the joint distribution of solutions
and labels. A scorer trained with a proper scoring rule on a stream of
labelled candidates estimates V; a scorer trained only on pairs $(x, y)$ with a
ranking loss estimates a monotone transform of V, which is all ranking needs
and less than calibration needs. The process scorer's targets are $V(s\_j)$ at each
prefix, not V at the full solution; the outcome scorer's target is $V(s\_S)$. The
two can share a backbone and a loss and still differ in what they localize:
the labels differ, not the machinery.

The selection problem has a simple expression. Let n candidates be drawn
independently from the pool, each correct with probability p, and let a scorer
give each candidate a score. A perfect scorer selects a correct candidate
whenever at least one candidate is correct, so the selection accuracy is the
oracle pass@n of [Section 26.5](#sec_lm_parallel_tts), $1 - (1 - p)^n$. A scorer no better than a coin selects at random
and has accuracy p. A real scorer interpolates between the two, and the
section's question is how far it gets for a given number of labelled solutions
and how the interpolation changes with the generator.

Precision and recall make the threshold explicit. At threshold τ, write $T\_+$
for the candidates with $s(x) \ge \tau$; precision is $P(y = 1 \mid x \in T\_+)$ and recall is $P(x \in T\_+ \mid y = 1)$. A reranker
does not fix a threshold: it ranks, and the pool's size n fixes the operating
point at the top-ranked candidate, which is the threshold at the n-th order
statistic. Per-FLOP reporting is what keeps a scorer that ranks well by
computing a lot from beating a cheaper scorer that ranks almost as well.

AUROC is the probability that a randomly chosen correct candidate receives a
higher score than a randomly chosen incorrect one, with ties counted as one
half, $\mathrm{AUROC} = P(s(X\_+) \gt s(X\_-)) + \frac{1}{2} P(s(X\_+) = s(X\_-))$. The identity makes the metric the Mann–Whitney statistic: over $n\_+$
correct and $n\_-$ incorrect candidates, $\mathrm{AUROC} = (W - n\_+(n\_+ + 1)/2)/(n\_+ n\_-)$, where W is the sum of the ranks of
the correct candidates, and the brute-force pair count of `d2l.auroc` is the
definition. The metric ignores calibration: two scorers related by a strictly
increasing transform have the same AUROC to machine precision, so AUROC cannot
detect the under- and over-estimation the section predicts across generators
even when it is large.

Threshold accuracy and AUROC are related only up to the threshold: for any
scorer there is an optimal threshold, and the area is the accuracy averaged
over all thresholds. A scorer with a high AUROC but a misplaced scale can
still threshold badly; a scorer with a low AUROC cannot threshold well
anywhere. The notebook's reranking uses the ranking, its calibration study
uses the scale, and the two claims are reported separately for that reason.

The verifier's own accuracy matters because labels are never free of it. If an
exact verifier is wrong on a fraction ϵ of the answers it can canonicalize,
and abstains on a fraction a, then a learned scorer trained on its verdicts
learns $P(y = 1 \mid x)$ distorted by the verifier's errors. For the arithmetic and `chain`
families the exact verifier is exact by construction, so ϵ = 0; for
natural-language answers ϵ is not zero and the notebook's report of
disagreements is the only evidence of its size. The section's claims are
limited to the families whose verifier is exact, which is the point of using
them.

### Outcome Reward Models in Detail <a id="prm-orm-detail" name="prm-orm-detail"></a>

An outcome reward model (ORM) reads a full solution and returns one score. The
architecture is a language-model backbone with a scalar head. Two head
placements are common: reading the final position's hidden state, or pooling
several designated positions, which is what `d2l.ProcessScorer` does when it scores every step
boundary. For an ORM on a whole solution the distinction matters only through
what the head sees: the last hidden state has read the whole solution and is
the natural summary; a head that reads an earlier position is looking at a
prefix and becomes a process scorer by accident. The notebook's ORM reads the
final position; the process scorers read the step positions.

The training target is a binary correctness label $\hat{y} \in \\{0, 1\\}$ from the exact verifier.
With a single logit $z(x)$ the natural loss is binary cross entropy, $-\hat{y} \log \sigma(z) - (1 - \hat{y}) \log(1 - \sigma(z))$, which
makes $\sigma(z)$ an estimate of the correctness probability and therefore a
calibrated score if the labels are correct and the model is well specified.
The squared-error loss on the same target, $(\sigma(z) - \hat{y})^2$, has the same minimizer and a
different gradient; the notebook uses cross entropy. A pairwise form is
possible when only comparisons are labelled: the Bradley–Terry loss of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models) on
pairs (correct, incorrect) gives the same ranking with a different scale; the
duel form is what a preference-labelled reward model uses, not what the
verifier-labelled ORM needs.

The labels come from the exact verifier on a solution the generator produced.
The dataset inherits the generator's mistakes and the verifier's mistakes: a
correct answer by an unusual route that the canonicalizer misses gets a wrong
label, and a false-negative rate of one or two percent in the verifier is one
or two percent label noise in the ORM's target. A learned ORM trained on the
labels of one generator on one problem set is an estimate of V evaluated on
that generator's distribution; on a different generator the distribution
shifts and the estimate is an extrapolation. The section's cross-generator
study is precisely the test of whether the extrapolation survives.

Three biases recur in ORMs and are worth separating. The **length bias**: on
math and `chain` problems a longer solution has more chances to include a mistake
and more chances to stumble on the answer; the correlation between length and
correctness in the training set is copied by the scorer, so a scorer trained
on correctness alone can prefer long solutions even when the answer is wrong.
The **format bias**: the exact verifier only checks the answer, but the
solution's format correlates with correctness in the training data, so the
scorer learns to read format cues; a solution whose answer is correct but
whose final line is unusual can be scored low. The **position bias**: the
answer's location in the solution varies, and a scorer reading the last
position can be influenced by tokens near the end independent of the
semantics.

Bias shows up as a calibration failure on the evaluation split. An ORM that
scores every solution 0.8 because 80 percent of the training solutions are
correct has a small loss on the base rate but a useless ranking; a scorer that
ranks perfectly and is shifted by a constant has a perfect AUROC but a bad
ECE. The notebook reports both the ranking and the calibration so that a
scorer good at one use is not credited with the other.

The ORM's localization is the outcome only. Two wrong solutions with different
mistakes receive the same label, and the ORM's gradient cannot distinguish the
mistake at step 2 from the mistake at step 6. This is the outcome scorer's
information limit, not its training limit: more data on the same labels cannot
teach the localization the labels do not contain. The process scorer of the
next subsection is the same architecture with labels at every step boundary,
and the difference between the two scorers in the notebook is the value of
those labels.

An ORM used for reranking is a selection rule: pick the candidate with the
highest score. Its accuracy is bounded by the oracle pass@n and by the
scorer's own accuracy; the interesting quantity is the gap between the ORM and
the process scorer on the same pools and the same verifier tokens. An ORM used
as an RL reward is the reward model of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models) and inherits the overoptimization
of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization); the notebook uses the scorers for reranking only, so it does not spend
its budget on a reward-hacking analysis the process scorer's reward would
need.

### Monte Carlo Label Statistics in Detail <a id="prm-label-noise" name="prm-label-noise"></a>

Fix a prefix s and let $V = P(\text{correct continuation} \mid s)$ under the labeling generator. Draw K independent
rollouts, verify each, and let $Y\_1, \dots, Y\_K$ be the indicators; given the prefix and the
generator's sampling seed, $Y\_i \sim \mathrm{Bernoulli}(V)$ independently. The soft label is the sample
mean $\hat{V}\_K = \frac{1}{K} \sum\_i Y\_i$, unbiased with variance

$$\mathrm{Var}(\hat{V}\_K) = \frac{V(1 - V)}{K}.$$

The worst case is $V = \frac{1}{2}$, where the variance is $\frac{1}{4K}$; to guarantee a standard
error below ϵ for every V one needs $K \ge \frac{1}{4\epsilon^2}$ rollouts: 100 for 0.05 and 400 for
0.025. At the values the section uses the requirement is milder: at V = 0.05
and ϵ = 0.05 the variance is $0.0475/K$, so $K \ge 19$; at V = 0.3 it is $0.21/K$, so $K \ge 84$. The
uniform bound is the safe planning number, the pointwise bound is the one the
table's $K \in \\{4, 8, 16\\}$ is chosen against, and the notebook's accumulator of the empirical
variance across prefixes is the check that the binomial model is the right
one.

The hard label is $H\_K = \mathbf{1}[\sum\_i Y\_i \ge 1]$, an indicator that at least one rollout is correct. Its
mean is $1 - (1 - V)^K$, so its bias is

$$b\_K(V) = 1 - (1 - V)^K - V = (1 - V)\left[1 - (1 - V)^{K-1}\right].$$

The bias is zero at V = 0 and V = 1 and positive in between; it is maximized
where $K(1 - V)^{K-2} = 1$, that is at

$$V^\ast\_K = 1 - K^{-1/(K-1)},$$

with maximum bias $(1 - V^\ast\_K)(K - 1)/K$. At K = 8, $V^\ast\_8 \approx 0.257$ and the bias there is about 0.650; at V =
0.05 the bias is 0.287 and at V = 0.3 it is 0.642, so the bias is largest
where a step is moderately likely to be correct, exactly the regime the
section likes to train on. The hard label's variance is $(1 - (1-V)^K)(1 - V)^K$, which vanishes at
V = 0 and at V = 1: the hard label is a biased but low-variance target near
the boundaries, and the soft label is unbiased with the binomial variance
everywhere. Neither dominates: the hard label's error is bias, the soft
label's is variance, and the notebook's PRM-hard and PRM-soft arms are the
empirical comparison at the same rollout cost.

The estimator's variance has a second effect through training. If a scorer is
fit to labels $\hat{V}$ with square loss, the expected loss decomposes as $\mathbb{E}[(\hat{V} - V)^2] = \mathrm{Var}(\hat{V}) + (\mathbb{E}[\hat{V}] - V)^2$, so
the soft label adds the binomial variance divided by K to the target's noise
while the hard label adds the bias's square. At K = 8 the two contributions
can be comparable, and the K the notebook uses is a compromise between label
quality and the labeling ledger.

Prefix labels from the same rollout are correlated, and the correlation is
easy to miss. If the K rollouts from prefix $s\_j$ are continued all the way to
the end, the same rollouts also provide the labels for the deeper prefixes
$s\_{j+1}, \dots, s\_S$; the labels then share trajectories and their errors are positively
correlated. The section's labeling runs fresh rollouts from each prefix to
keep the binomial calculation exact, and pays the $K L (S-1)/2$ token cost the tables
show. A cheaper tree scheme that branches once and reads several prefixes from
the same leaves is the exercise's trade-off: the variance is no longer the
binomial one, and the notebook's stub engine can measure how much the
correlation inflates it.

Finally, the label's meaning depends on the generator, not on the problem. V
is the success rate of the labeling generator π from the prefix; a prefix
whose continuation succeeds under π with probability 0.2 can have probability
0.5 under a stronger generator. The Monte Carlo label is an estimate of the
pair $(\pi, s)$, not of s. The section's cross-generator study is the direct
consequence: the PRM trained on π's labels is calibrated for π, and the
direction of its miscalibration on a stronger or weaker generator is a
prediction the notebook's three pools test.

### Aggregating Step Scores <a id="prm-aggregation" name="prm-aggregation"></a>

A process scorer returns a score at each step boundary, and a reranker must
turn the sequence into one number per candidate. The section's three
aggregations are minimum, product and last; the exercises add the mean and a
position- weighted variant. Write the scores of a solution with S steps as
$v\_1, \dots, v\_S$, with $v\_S$ the score at the final boundary. **Last** is $v\_S$; **minimum** is
the smallest $v\_j$; **product** is the product of the $v\_j$ over the boundaries
(the notebook includes every boundary after the first line and states the
convention with the table). The three agree on a solution whose steps all
score high and disagree elsewhere.

**Last** is the outcome-level aggregation. It reads one position, the final
boundary, and equals what an ORM with the same backbone would output at that
position. It is the cheapest aggregation and the one that localizes nothing:
the early steps enter only through the hidden state they leave at the end. On
a solution whose first step is wrong and whose answer happens to be right,
last cannot see the mistake; on a solution correct throughout it returns the
highest score in the pool. If last won the comparison, the process labels
would have bought nothing over the outcome labels, which is why the notebook
reports its gap with the other two.

**Minimum** asks whether every step cleared the bar. One low score makes the
whole solution low, whatever the other steps' scores, so the aggregation is
sensitive to a single bad step and to a single noisy low score. The argmin is
the step the scorer blames, which gives the reranker a localization it can
report: the section's first-wrong-step metric reads the argmin of the minimum
aggregation, not a separate head. The cost is false alarms: one step scored
low because its K rollouts failed by chance — a soft label of 0.2 at K = 8 is
consistent with true values from about 0.02 to 0.5 — sinks a candidate whose
other steps are fine. The minimum's variance across resampled pools is the
variance of an extreme order statistic: it is dominated by the lowest score,
so a bootstrap interval on the pool measures the tail rather than an average.

**Product** multiplies the scores, so a low score anywhere lowers the result
multiplicatively and the log of the product is the sum of the log scores. On
the vector (0.9, 0.4, 0.8, 0.7), minimum gives 0.4, product gives 0.2016 and
last gives 0.7; on the vector (0.6, 0.6, 0.6, 0.6) the three give 0.6, 0.1296
and 0.6. The product therefore compares solutions of the same length on a
different scale from the minimum, and it penalizes long solutions twice: more
factors, and each factor in (0, 1), so a smaller product even when the average
score is the same. For a solution of length S with every step at 0.8 the
product is $0.8^S$: 0.41 at S = 4, 0.17 at S = 8 and 0.012 at S = 20, while the
minimum stays 0.8. A product-based reranker that does not normalize by length
will prefer short solutions; the notebook's normalized variant divides the log
product by S (the geometric mean) and reports whether the length bias shrinks.

The product also has an exact reading when the scores are conditional
probabilities. Suppose step k is correct with probability $q\_k$ given the
prefix, independently across steps, and let the score at boundary j be the
value of [Section 26.4](#sec_lm_verifiers)'s labels, $V(s\_j) = q\_{j+1} \cdots q\_S$, with $V(s\_S) = 1$. Then the product of the boundary scores
over j = 1, ..., S is $\prod\_k q\_k^{k-1}$: a step's failure late in the solution is counted
with a higher exponent because it appears in the value of every earlier
boundary. The product is therefore not the probability that the solution is
correct; it is a weighted product that heavily penalizes late mistakes. The
same identity shows that the product of the ratios $V(s\_j)/V(s\_{j-1})$ is the product of the
$q\_k$, which is the joint correctness probability under the independence model —
a distinction the exercise asks the reader to verify on a four-step chain.

A worked comparison shows that the aggregation changes the selected candidate,
not only the score. Consider two candidates of four steps:

| candidate | step scores | minimum | product | last |
|---|---|---|---|---|
| A | 0.9, 0.9, 0.2, 0.9 | 0.2 | 0.1458 | 0.9 |
| B | 0.6, 0.6, 0.6, 0.6 | 0.6 | 0.1296 | 0.6 |

Under minimum B wins, under product A wins, under last A wins. The three
aggregations encode different beliefs: minimum treats one wrong step as fatal,
product accumulates the whole sequence, last ignores everything but the end.
The notebook reports the per-aggregation best-of-16 accuracy for that reason,
and the exercise asks whether the ranking of the three is the same on the
other two generators.

A final caution is scale. All three aggregations produce scores in [0, 1] only
if the per-step outputs are probabilities; a scorer trained with a ranking
loss has an arbitrary scale, and a product of arbitrary positive numbers is
meaningless unless normalized first. The notebook's product takes
probabilities from the cross-entropy-trained head; the ranking-only scorer is
reported with the minimum, which is invariant to monotone transforms.

### Training the Process Scorer <a id="prm-training" name="prm-training"></a>

The process scorer is trained on prefix-label pairs produced by the labeling
pipeline, and the pipeline has five stages: sample solutions, cut them into
steps, label each boundary, filter, and fit. Each stage has a failure mode the
notebook reports. The model is the same backbone as the ORM — Qwen3-0.6B with
a rank-32 LoRA and a scoring head (`d2l.ProcessScorer`) — so the comparison between the two
scorers is a comparison of labels, not of capacity.

The **solution pool** comes from the labeling generator on the training
problems: four solutions per problem, non-thinking mode, one problem set for
GSM8K and one for `chain` in a 1:1 mix. The solutions are cut by `d2l.split_steps` at the `Step k:`
markers the prompt asks for, falling back to blank lines when the generator
ignores the format; a solution with fewer than 2 or more than 12 steps is
dropped and the dropped fraction is reported. The step boundary is the last
token of the step's line: the head reads that position's hidden state, which
has seen the prefix through the step and nothing after it. A causal check in
the notebook permutes the tokens after a boundary and confirms the score at
the boundary is unchanged to $10^{-5}$ in fp32, which is the test that the scorer is
a prefix scorer and not a leaky full-sequence scorer.

The **labels** are the Monte Carlo labels of the soft and hard arms: K
continuations from each boundary, verified by the exact verifier. Soft labels
are pass probabilities; hard labels are indicators of at least one success.
The same K = 8 is used for both, so the two arms differ only in the target.
The loss is binary cross entropy on the head's logit against the label, $\ell = -t \log \sigma(z) - (1 - t)\log(1 - \sigma(z))$
with t the target. For a soft target the minimizer is the conditional mean, so
the head learns the label's expectation; for a hard target with the bias
derived above, the minimizer is the biased probability. The notebook's
comparison of the two arms on the evaluation pools is the test of whether the
bias or the variance matters more at the same cost.

The **positions** are not exchangeable. A boundary early in the solution has a
low value (most of the remaining chain can fail), and a boundary near the end
has a high value, so the target's mean drifts with position. A head shared
across positions must fit both ends of the range; the notebook shares the head
and adds no position embedding beyond the backbone's, and reports the per-
position calibration as a diagnostic. An alternative is one head per position,
which multiplies parameters by S and is not used. The **class balance** is
skewed too: at the training difficulty a boundary is more often wrong than
right, and the labels' mean is far from 0.5; cross entropy handles the skew
but the AUROC is reported per position as well as pooled, because a scorer
that only separates easy from hard positions can look good pooled.

The **leakage** rules are the section's evaluation contract, and the notebook
records a SHA-256 of each problem's text in a split manifest. Training
problems are disjoint from the evaluation problems and from the labeling
problems; the evaluation pool's solutions come from three generators that
never labelled the training data in the same split. Two subtleties remain.
First, the labeling generator is one of the three evaluation generators
(Qwen3-1.7B); the scorer is therefore evaluated on the generator whose labels
it was trained on, which is the training-generator column the claim uses.
Second, the problems are shared across the three generators on purpose — the
comparison is of generators on the same problems, paired by problem — while
the problem sets of training and evaluation stay disjoint. The manifest is the
evidence for both statements.

The **optimization** is small by design: one epoch, learning rate $10^{-4}$, three
seeds, a rank-32 LoRA on the backbone and a fresh linear head. One epoch on
the order of 8,000 problems' boundaries is enough because the labels are
dense: every solution contributes about ten boundaries, so the number of
training examples is the number of boundaries rather than the number of
solutions. The notebook reports loss curves per seed and the AUROC on a
held-out slice of the training distribution; a seed whose held-out AUROC
differs from the others by more than the paired interval is reported as
unstable rather than averaged away.

### Reranking and the Verifier Cap <a id="prm-rerank-math" name="prm-rerank-math"></a>

Reranking with a scorer is a selection rule: given n candidates and a score
for each, pick the highest. The rule's accuracy has two bounds. The **oracle**
bound is pass@n: if the scorer were perfect, the selected candidate would be
correct whenever the pool contains a correct one, with probability $1 - (1 - p)^n$ for
per-candidate accuracy p. The **random** bound is p: a coin-flip scorer
selects uniformly. A simple interpolation between the two models a scorer
that, on pools containing a correct candidate, selects a correct one with
probability q and otherwise behaves like a coin: $\mathrm{acc}(n) = q\left(1 - (1 - p)^n\right) + (1 - q)p$. As n grows the first
term rises toward q and the accuracy saturates at q; the oracle keeps rising
toward 1. The two curves separate as n grows, and the separation is the
verifier cap: a verifier of quality q cannot convert more candidates into
accuracy than q allows, however large the pool.

The notebook's best-of-16 claim is the difference between the process scorer's
curve and the ORM's curve on the same pools. Both curves are measured against
random selection, the majority baseline of [Section 26.5](#sec_lm_parallel_tts) and the oracle; the process
scorer's advantage, if any, is the gap over the ORM at the same n, and the
per-FLOP comparison divides both by the tokens each spent. A scorer that wins
at n = 16 but loses per FLOP is a win the notebook reports as a loss, which is
why the cost ledger charges the scorer's forward passes for every candidate.

The selection's **variance** is measured by a paired bootstrap over problems:
for each problem the pool of 16 candidates and both scorers' selected answers
are fixed, the accuracy is computed, and the problem labels are resampled
1,000 times to get the interval on the difference. The pairing is the point:
the two scorers see the same candidates, so the difference is computed within
a problem and the bootstrap resamples problems, not candidates. A sign test
over the three seeds checks that the sign of the difference agrees; an
interval that excludes zero in one seed and straddles zero in another is
reported as inconclusive. The exact interval formula and the resampling
machinery are those of [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#subsec_mdl-paired-comparisons).

The **cost** side has three terms: labeling FLOPs (the K rollouts per boundary
of Section 26.4's ledger), training FLOPs ($6N$ per example, with N the
backbone's parameters), and inference FLOPs ($2N$ per candidate scored). A
process scorer that reads S boundaries from one forward pass costs one forward
pass per candidate, not S, because the causal model computes the hidden states
of all boundaries in a single pass over the solution; the S head evaluations
are linear layers, negligible against the backbone. The comparison with the
ORM is therefore fair at the backbone level, and the section's per-FLOP table
uses the same $2N$ per candidate for both scorers.

A final bound is worth stating because the notebook's numbers are bounded by
it. If the pool's per-candidate accuracy is p and the scorer is perfect, the
gain of reranking over random selection is $1 - (1 - p)^n - p$, which is maximized in n at
large n and grows with n; at p = 0.3 the gain is 0.21 at n = 2, 0.46 at n = 4,
0.64 at n = 8 and 0.70 at n = 16. An imperfect scorer realizes a fraction of
that gain, and the fraction is what the two scorers are compared on. The
comparison is stated at n = 16 because that is where the gain is largest and
where the ORM's saturation is most visible; the n = 1 row is the no-reranking
baseline and appears in the table at both scorers' cost of zero.

### Generative Verifiers in Detail <a id="prm-critique" name="prm-critique"></a>

A generative verifier writes a critique before its verdict: the model reads
the candidate solution, names a step it disagrees with and why, and only then
emits correct or incorrect. The critique is the localization and the verdict
is the label, and the same model produces both. The zero-shot instance asks
the part's Qwen3.8-27B judge, in one prompt, to critique the solution step by
step and then give a verdict; the first disagreement in the critique marks the
step, and the verdict is the score. The notebook compares this zero-shot
verifier with the trained ORM and PRMs on MATH-500, in both prompt orders:
critique-then- verdict and verdict-then-critique.

The **prompt** needs three parts to be parsable: the solution text with its
step markers, an instruction to name the first step that is wrong (or to say
that no step is wrong), and an output format the parser can read. The parser
looks for the marker line, reads the step index, and reads the verdict from
the last line; a malformed answer is counted as "unparsed" and the unparsed
rate is reported next to the accuracy. A judge that fails to parse on 5
percent of the items is a different instrument from one that parses on 99.9
percent of them. The prompt's wording is part of the instrument too: asking
the judge to "check each step" elicits a longer critique than asking for a
verdict, and the critique's length tracks the accuracy on math problems, so
the prompt is fixed across the comparison and quoted in the notebook.

The **critique-verdict agreement** is the first diagnostic. For each candidate
the parser records two outputs: the step named in the critique and the
verdict. A judge that names a wrong step and then says the solution is correct
is inconsistent; a judge that says the solution is correct and names no wrong
step is consistent. The notebook crosstabulates the two and reports the four
cells. In the zero-shot instance, the critique's localization is compared with
the known first-wrong step of the `chain` family (where the exact checker knows
each step's truth), and the agreement rate is reported; the trained scorers'
argmin localization is compared on the same items. The comparison separates a
verifier that is accurate because its verdicts are good from one whose
critiques are also useful.

Two biases appear in generative verifiers and are measured rather than
assumed. **Position bias**: given two solutions to compare, the judge prefers
the one shown first (or last); the notebook's fix is to present each pair in
both orders and count a winner only if the verdict does not flip. **Self-
preference**: a judge prefers solutions written by its own model family; the
notebook's three evaluation generators include the judge's family only if the
committed pools do, and the per-generator table is reported so the reader can
see the pattern. Both biases are properties of the judge, not of the task, and
they change with the prompt; the pair-order check is the cheap test that makes
them visible.

The **cost** of a generative verifier is its tokens. A critique of a solution
costs hundreds of tokens per candidate, while the trained scorers cost one
forward pass and a head. The section's per-FLOP comparison charges every
verifier token to the ledger, so a zero-shot judge that wins accuracy at ten
times the tokens is reported as losing per FLOP. The comparison's honest
statement is the pair of numbers: the judge's accuracy and its token count
against the trained scorer's accuracy and its token count, per generator and
per n.

A final caveat: a fluent critique is not evidence of accurate verification. A
judge can produce a plausible-looking critique of a correct solution, flagging
a step that is in fact right, and its verdict can then follow the critique
into a wrong answer. The notebook's localization agreement and the verdict
accuracy are the only evidence; the text of the critique is stored for
inspection and for the exercise that reads a handful of failure cases by hand.
The section makes no claim beyond what the committed pools measure.

### Calibration across Generators <a id="prm-crossgen" name="prm-crossgen"></a>

A Monte Carlo label is the success rate of a continuation under the labeling
generator, so the target of a process scorer depends on the generator as well
as on the prefix. Write $V\_\pi(s)$ for the success probability from prefix s under
generator π. A scorer trained on labels from π_mini learns $V\_{\pi\_\text{mini}}$; when it is
evaluated on candidates from a stronger generator π_strong, the true success
rate $V\_{\pi\_\text{strong}}(s)$ is higher than the label it learned, so the scorer
**under-estimates**, and evaluated on a weaker generator it
**over-estimates**. The direction is a prediction of the section and is tested
on the three evaluation pools (Qwen3-0.6B, 1.7B and 4B): a scorer trained on
labels from the 1.7B generator should under-estimate on the 4B candidates and
over-estimate on the 0.6B candidates.

The prediction needs an assumption to be a theorem: that "stronger" means
pointwise domination, $V\_{\pi'}(s) \ge V\_\pi(s)$ for every prefix s. Real generators need not
dominate pointwise — a stronger model can be worse on a particular prefix — so
the direction is a statistical prediction about the average, and the notebook
tests the average calibration gap per generator with an interval. The claim's
form is the sign of the gap and its agreement across the three seeds; a single
generator pair whose gap has the other sign is reported as a counterexample,
not smoothed into the average.

The two metrics split the prediction. AUROC is invariant to any strictly
increasing transform of the score, so a scorer that ranks the same under both
generators has the same AUROC even when its scale is wrong; the calibration
shift appears in ECE, in the reliability diagram and in the sign of the mean
score gap. The notebook's per-generator table therefore reports best-of-n
accuracy, AUROC, ECE and the reliability diagram together, and the exercise
asks which of them moves when the generator changes. A scorer whose AUROC
degrades on the other generator has a ranking problem, not a calibration
problem; a scorer whose AUROC holds and whose ECE grows has a scale problem
that a recalibration can fix.

Recalibration has three standard forms, all needing a few labelled examples
from the target generator: **Platt scaling**, an affine map on the logit fit
by logistic regression, which fixes a shift and a slope; **isotonic
regression**, a monotone step map fit by pool-adjacent-violators, which fixes
any monotone distortion given enough points; and **importance weighting**,
which reweights the source labels by the likelihood ratio of the target and
source distributions. None of the three is free: Platt needs a few hundred
labels, isotonic needs more and can overfit at the tails, and the importance
ratio is hard to estimate in token space. The notebook's cross-generator claim
is made without recalibration, on the raw scorer, because the question is
whether the raw scorer transfers; the recalibrated numbers are reported as the
best case a deployment could reach.

The shift also has a **ranking** side. If the stronger generator makes the
same mistakes less often, the relative order of the candidates can change, and
the scorer's AUROC is measured per generator for that reason. A scorer trained
on the weaker generator sees the strong generator's correct solutions as
surprising and may rank them below the weaker generator's lucky ones; a scorer
trained on the stronger generator sees the weak generator's correct solutions
as unremarkable. The direction of the AUROC change is an empirical question
the three pools answer; the direction of the calibration gap is the section's
prediction.

### Process Supervision beyond Reranking <a id="prm-search" name="prm-search"></a>

The section uses its scorers for reranking only, but the literature uses
process scores in three further ways, and it is worth seeing what each would
need and where each fails.

**Step-level search.** A beam search over steps keeps the top-b partial
solutions at each step, scores each partial solution with the PRM, and expands
the best; a best-first search pops the most promising partial and expands it.
A process scorer is the evaluation function these searches need, and the
search turns the scorer's localization into a decoding-time procedure. The
cost is the number of scorer evaluations: a beam of width b over S steps needs
b times S evaluations, which is more than the n candidate scores a reranker
needs, and the gain is bounded by the same verifier cap as reranking. The
notebook does not run the search; the exercise asks for the beam's evaluation
count.

**Tree search with a value model.** The prefix value $V(s\_j)$ is exactly a value
function in the sense of [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized): it is the probability of eventual success from
the state. A search that uses the PRM as the value in a Monte Carlo tree
search or a best-first tree search is therefore using the scorer as the critic
of a planning problem, and the search's backup is the average of the values of
the children. The section's martingale identity says the values are consistent
with the outcome in expectation; an approximate scorer makes them
inconsistent, and the search inherits the approximation's bias. The tree's
branching multiplies the scorer evaluations by the branching factor, which is
the cost the section avoids.

**Dense reward in RL.** A process scorer can supply a per-step reward, $r\_t = \text{score}(s\_t) - \text{score}(s\_{t-1})$ or
the advantage Δ_j of Section 26.4, in place of the outcome reward of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr). When
the scorer is exact — it returns the true $V(s\_j)$ — the shaped reward is
potential-based shaping: adding $\gamma V(s\_{t+1}) - V(s\_t)$ to the outcome reward leaves the optimal
policy unchanged, and the per-step advantage Δ_j has the same expected
gradient as the outcome weight (the martingale identity of this section). When
the scorer is approximate, the promise is gone: the policy optimizes the
scorer's errors, the errors are exactly the reward hacking of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization), and a
learned reward model is the easiest thing for a policy to fool. The section's
decision to use the scorers for reranking only is the conservative response;
the literature's use of PRMs as dense rewards is the optimistic one, and the
gap between the two is the guard the deployment needs.

**Step-level credit for agents.** The same structure applies to an agent's
trajectory: the value at a state is the probability that the episode ends
successfully, and a process scorer over states gives a dense signal where the
outcome gives one bit per episode. The section's `chain` family is the controlled
instance; the agentic setting changes the state (a context, not a chain) and
the generator (a harness, not a single model), and the label's
generator-dependence is stronger because the harness has its own randomness.
The exercise connects the identity to [Section 27.4](11_agents.md#sec_lm_agentic_rl).

**Localization for diagnosis.** The simplest non-reranking use is diagnostic:
the argmin step on a failed solution tells the evaluation which step failed,
and across many failures the position of the argmin gives a histogram of where
the generator goes wrong. The histogram is a cheap evaluation of the generator
that needs no search and no new training; the notebook reports it beside the
accuracy table, and it is the use of the process scorer the section would keep
first if it had to drop the others.

### Worked Cases: Labels, Aggregation and Reranking <a id="prm-worked" name="prm-worked"></a>

The section's numbers are easiest to check in three small tables. The first is
the label table at K = 8: for each true continuation probability V it gives
the soft label's standard error and the hard label's mean and bias.

| V | soft SE | hard mean | hard bias |
|---|---|---|---|
| 0.05 | 0.077 | 0.337 | 0.287 |
| 0.10 | 0.106 | 0.569 | 0.469 |
| 0.257 | 0.155 | 0.907 | 0.650 |
| 0.30 | 0.162 | 0.942 | 0.642 |
| 0.50 | 0.177 | 0.996 | 0.496 |

The row at 0.257 is the maximum-bias point of the hard label (V = 1 −
8^{−1/7}); the bias there, 0.650, is the worst the hard label does at this K.
The soft standard error at V = 0.05 is 0.077, larger than the mean itself: a
single soft label of a rarely-succeeding prefix is nearly useless on its own,
and only averaging over many prefixes makes it precise. The three claims the
section makes about the labels — unbiased soft label, optimistic hard label,
cost growing with K — are all visible in the table.

The second is the labeling cost. The factor K(S − 1)/2 in units of the
solution length cap L is

| K | S = 3 | S = 6 | S = 10 |
|---|---|---|---|
| 4 | 4 | 10 | 18 |
| 8 | 8 | 20 | 36 |
| 16 | 16 | 40 | 72 |

so at K = 8 and S = 6 the labeling bill is 20 times the length cap L, twice
the bill at K = 4 and half the bill at K = 16. K and S move the bill
multiplicatively, which is why the notebook fixes K = 8 and drops to K = 4
only when the budget does not fit.

The third is the four-step chain of independent steps, each correct with
probability 0.8. The value at the prefixes is $V(s\_0) = 0.4096$, $V(s\_1) = 0.512$, $V(s\_2) = 0.64$, $V(s\_3) = 0.8$, $V(s\_4) = 1$; the
increments are 0.1024, 0.128, 0.16 and 0.2. The expected squared increments,
$\mathbb{E}[\Delta\_j^2]$, are 0.0419, 0.0524, 0.0655 and 0.0819 and sum to 0.2418, which is Var(R)
for $R = 0.8^4$; the martingale identity $\mathrm{Var}(R) = \sum\_j \mathbb{E}[\Delta\_j^2]$ holds to $10^{-12}$ in the notebook. The
ORM-to-local variance ratios quoted in the text (1.53, 1.12, 0.84, 0.64) are
the notebook's finite-sample measurements on this chain, not the increments
above; the exercise asks the reader to reproduce both.

The reranking numbers follow from pass@n. At p = 0.3 the oracle best-of-n
accuracy is 0.51 at n = 2, 0.76 at n = 4, 0.94 at n = 8 and 0.997 at n = 16,
and the gain over random selection is 0.21, 0.46, 0.64 and 0.70. An imperfect
scorer with q = 0.8 in the interpolation model gives 0.30 at n = 1, 0.468 at n
= 2, 0.668 at n = 4, 0.814 at n = 8 and 0.857 at n = 16, saturating at 0.86;
the gap to the oracle at n = 16 is 0.14, which is the verifier cap's price for
q = 0.8. A scorer whose q falls with the generator change will show that fall
in the same table.

### Data Engineering and the Protocol <a id="prm-data-eng" name="prm-data-eng"></a>

The section's artifacts are three: the label cache, the candidate pools and
the committed results. The **label cache** (`lm-prm-mc-labels-v1`) stores one row per boundary:
a problem identifier, the solution's identifier, the boundary index and step
count, the prefix's last token position and a hash of the prefix text, K, the
number of successful rollouts, the soft label, the hard label, the generator's
name and revision, and the verifier's verdict per rollout. The hash is what
makes the cache auditable: a row can be recomputed from the problem and the
generator and compared with the stored label, and the notebook's stub engine
does exactly that on 2,000 rows.

The **candidate pools** store, per problem and per generator, 16 solutions
with their tokens and step splits, the exact-verifier label, and the scorer
scores computed once. Pools are keyed by problem, generator and sampling
settings (temperature, top-p, max tokens) so that a reranking trial draws the
same candidates for every scorer; the pairing of the comparison depends on
that shared pool, and the notebook checks that both scorers read the same 16
candidates in the same order.

The **protocol tiers** are the notebook's cost ladder. T0 is analysis only:
the committed label tables, the pools and the results, with no live model
beyond a small stub engine. T1 is one live scorer training run and one
labeling demonstration: one ORM and one PRM-soft on 2,000 solutions, one seed,
and 20 solutions for the step-by-step labeling demonstration. T2 is the full
PRM training grid over $n\_{\text{train}}$ and seeds with the labeling budget of the table; T3
is the full three-generator evaluation with the three seeds. The committed
results stand for the three-seed tables; a reader with a single GPU reproduces
T0 and T1 and can check the claims' signs on the committed results without
retraining.

The **reporting fields** are the protocol's contract: for each generator, the
best-of-n accuracy per n and per scorer; AUROC, ECE and the reliability
diagram; the unparsed rate and the first-wrong-step agreement for the
generative verifier; the token ledger of labeling, training and inference; the
dropped- solution fraction from the step filter; and the seed-by-seed signs. A
field missing from the table is a field the claim cannot rely on; the
notebook's report function refuses to print a claim row with a missing field.

### Limits of the Evidence <a id="prm-limits" name="prm-limits"></a>

The section's claims are bounded by what the notebook can vary. The
**cross-generator direction** is tested on three pools from three generators
of one family; the claim that a stronger generator leads to under-estimation
is supported on these pools and not established as a theorem about generators
in general, because the domination assumption V(s) orderings is not tested.
The **training-generator gain** is the claim the design is powered for — the
scorer is trained on the 1.7B generator's labels and evaluated on the 1.7B
pool — and the drops on the other two pools are the evidence that the gain is
tied to the generator. Neither the gain nor the drop is a statement about a
different task family or a different verifier.

The **labels** are noisy at K = 8, as the table shows: the soft standard error
at V = 0.3 is 0.16, and a scorer trained on such labels absorbs the noise into
its output. A larger K would sharpen the labels at a linear cost in tokens;
the notebook's budget buys K = 8 and 2,000 training problems, and the
comparison at that budget is the section's contribution. The **step filter**
drops solutions outside 2 to 12 steps; the dropped fraction is reported, and
the claims do not extend to the very short or very long solutions the filter
removes.

The **localization metric** rests on the `chain` family, where the first wrong
step is known exactly. On GSM8K there is no exact step-level label, so the
localization agreement cannot be computed there, and the section reports the
critique's step only as a descriptive statistic. The **zero-shot generative
verifier** is one prompt, one judge and one pass; its comparison with the
trained scorers is a comparison at that setting, and a better prompt or an
ensemble could move it. The **per-FLOP** comparisons charge inference at twice
the parameters per candidate for every scorer, which ignores the step-count
difference; the assumption is favorable to the process scorer only in the head
cost, which is negligible.

The **negative controls** are what let the reader trust the positive result: a
scorer trained on shuffled labels should have AUROC 0.5, and a scorer run on
solutions with their steps shuffled should lose its advantage over the ORM.
The notebook reports both; a positive claim without the two controls is
reported as uncontrolled. Finally, the section's **claims are signs and
intervals**, not point estimates: the paired interval excluding zero and the
sign agreeing across the three seeds are the conditions, and an arm whose
interval straddles zero is reported as no evidence rather than as a small
effect.

### Open Questions <a id="prm-open" name="prm-open"></a>

The section's evidence leaves several questions open, and the literature's
recent work suggests where they go. The first is the **labeling generator's
role**: labels from one generator are calibrated for that generator, and the
natural fix — label each prefix with rollouts from the generator under
evaluation — is expensive if the evaluation generator is large. A cheaper
scheme is to learn a correction from a small set of labels on the target
generator (the recalibration of Section 26.4's cross-generator discussion),
and whether a few hundred labels suffice is an open empirical question.

The second is **step granularity**. The section cuts solutions at `Step k:` markers,
and the labels are boundary values. A solution can be cut more coarsely or
more finely, and the value at a boundary is the same object regardless of the
cut; the localization metric, however, is defined relative to the cut. Whether
a fine grid of boundaries is worth the labeling cost, and whether a scorer
trained on one cut transfers to another, is not settled.

The third is **the dense reward's safety**. A process scorer used as an RL
reward is a learned reward model and inherits the overoptimization of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization); the
potential- based reading of the value function is exact only for an exact
scorer. Whether a KL-regularized objective with a process reward can keep the
policy within the region where the scorer is calibrated, and whether the
scorer's own uncertainty can be used as the guard, are the active questions.

The fourth is **generative verifiers and self-improvement**. A judge that
writes a critique can generate new training data for a scorer (the critique is
a rationale), and the loop is only as good as the judge's verdicts; the
self-preference bias and the position bias are the known failure modes. The
loop's stability across iterations, and its interaction with the verifier's
own errors, are questions the section's single-pass protocol does not touch.

### Checks and the Toy <a id="prm-checks" name="prm-checks"></a>

The notebook's checks are the reproducible part of the section. They are: the
verifier-credit cell of the four-step chain (the martingale and variance
identities to $10^{-12}$, the equal expected gradient 0.0819 at every step); a stub
engine reproducing 2,000 labelings within three standard errors of the
binomial formulas; a causal check that the score at a boundary does not depend
on later tokens to $10^{-5}$ in fp32; `d2l.ece` of 20,000 calibrated draws below 0.02; `d2l.auroc`
equal to the brute-force pair count; and `d2l.select_by_score` with a perfect scorer equal to
$1 - C(m - c, n)/C(m, n)$ against `d2l.pass_at_k` of [Section 18.4](02_pretrained.md#sec_lm_scoring) to $10^{-9}$.

A reader reproducing the section should run them in this order. First the
brute-force AUROC and the ECE on simulated draws; both are pure functions and
fail fast if the metrics are defined differently from the text. Second the
stub engine: it generates the labels of 2,000 short chains without a model, so
the binomial identities are checked without GPU time. Third the causal check:
it needs one forward pass of the scorer and is the test that the scorer is a
prefix scorer. Fourth the selection identity with the perfect scorer, which
checks the reranking code against the pass@k code. Only then the scorer
training, whose loss curve and held-out AUROC are reported per seed.

The toy's numbers for reference: soft labels at V = 0.3 and K = 8 have
standard error 0.162; the hard label at V = 0.3 has mean 0.942 and bias 0.642;
the labeling cost at S = 6 and K = 8 is 20 L; the four-step chain's increments
square to expected values that sum to 0.2418; and the interpolation model at q
= 0.8, p = 0.3 saturates at 0.86. A reader who can reproduce these five
numbers on the toy has the section's arithmetic, and the exercises take the
rest.

### Scorers, Arms and Ablations <a id="prm-arms" name="prm-arms"></a>

The notebook's comparison is a table of arms, and each arm is there to make
one comparison interpretable. The **exact verifier** is the label source and
the oracle: its verdict defines correctness for every candidate, and its
pass@n is the oracle row. The **ORM** is the backbone with the outcome label
at the final position; the **PRM-hard** and **PRM-soft** arms have the same
backbone with the Monte Carlo labels at every boundary. The **random** row
selects a candidate uniformly, which is the no-information baseline for
reranking, and the **majority** row is the self-consistency baseline of [Section 26.5](#sec_lm_parallel_tts),
which uses no scorer at all. The **oracle** row is knowable only in the
labelled pools; it would be unavailable in a real deployment and is drawn
dashed in the figure.

The arms control different things. Comparing PRM against ORM at the same
backbone, the same training tokens and the same evaluation pools isolates the
value of the step-level labels: the architecture is the same, the difference
is the target. Comparing PRM-hard against PRM-soft isolates the choice of
label target at the same K: the difference is the bias-variance trade of
Section 26.4's label statistics. Comparing either PRM against majority
isolates the value of the learned scorer over self-consistency on the same
candidates: the majority vote is the no-training baseline the section's claim
has to beat. Comparing against random isolates the value of ranking at all,
and the oracle brackets what any scorer could achieve on the pool.

The **ablations** are negative controls. A scorer trained on **shuffled
labels** — the labels permuted across boundaries within the training set —
should have AUROC 0.5 on the held-out pool; if it does better, the training
pipeline leaks the label through a feature (for example the boundary's
position or the solution's length) and the positive result is suspect. A
scorer evaluated on solutions with their **steps shuffled** should lose its
localization advantage: the minimum aggregation's argmin becomes meaningless
and the process scores no longer track the true step order, so the comparison
with the ORM should collapse toward the ORM's. A scorer trained on **truncated
solutions** (prefixes cut after the first step) tests whether the step labels
carry information beyond the outcome: if a prefix-only scorer performs as well
as the full process scorer, the extra boundaries add nothing.

The **position analysis** is a diagnostic, not an arm: for each boundary index
the notebook reports the label mean, the scorer's calibration and its AUROC. A
scorer whose AUROC is high on the last boundary and low on the early ones has
learned the outcome and not the intermediate values; a scorer whose
calibration drifts with position is a candidate for a per-position offset. The
analysis is reported because the aggregations use all boundaries, and a
product or minimum that looks good could be carried by one position.

The **statistics** are paired and seeded: both scorers read the same 16
candidates per problem, the difference is computed per problem and
bootstrapped over problems, the same three seeds train and evaluate every arm,
and the sign of the difference is checked across seeds. An arm whose interval
excludes zero in one seed and not in another is reported as inconclusive
rather than pooled. The committed tables carry the per-seed rows so that a
reader can recompute the count of agreeing signs.

### Reading the Section's Claims <a id="prm-reading" name="prm-reading"></a>

The section's claims are stated in a fixed form: a comparison, a metric, an
interval and a sign test. The main claim is *the process scorer's best-of-16
accuracy on the training generator exceeds the ORM's, and the difference
shrinks or reverses on the two other generators*. The comparison is the paired
difference within problem; the metric is best-of-16 accuracy; the interval is
the paired bootstrap of [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#subsec_mdl-paired-comparisons); the sign test is the agreement of the three
seeds. A result that satisfies all four is reported as supporting the claim; a
result that satisfies the first three but not the fourth is reported as noisy;
a result whose interval contains zero is no evidence.

Two readings of the claim are ruled out by the way it is stated. It is not a
claim that process supervision is better than outcome supervision in general:
the comparison is at the same backbone, the same budget and the same pools,
and it does not speak to a larger model or a different task. It is also not a
claim that the process scorer wins per FLOP: the per-FLOP table charges the
labeling cost and the verifier tokens, and the section explicitly allows the
ORM to win that table. The text's sentence that "the ORM may win per FLOP" is
a consequence of the cost structure, not a hedge.

The **negative claims** are also part of the record. The section claims that
the outcome-only scorer cannot localize the first wrong step by construction,
that the Monte Carlo label measures the labeling generator and not the task,
and that the hard label is biased at any finite K while the soft label is not.
Each of these has a derivation in the text and a check in the notebook; a
reader who disagrees with one can point at the derivation or the check rather
than at the empirical result.

The **evidence hierarchy** is worth stating once: derivations in the text are
exact statements about the section's model (the binomial labels, the
martingale identities, the aggregation identities at independence, the
reranking bounds); the notebook's simulations confirm the derivations; the
empirical claims are the arms' differences on the committed pools. A reader
can accept the derivations and reject the empirical claim, or vice versa, and
the text is written so that the two can be checked separately.

### What the Section Establishes <a id="prm-closing" name="prm-closing"></a>

The section stands on three results that need no data: the binomial label
statistics, the martingale credit identity along a chain of prefixes, and the
convex reranking bound between random selection and the oracle. Around them it
builds one empirical question: does a process scorer trained on the Monte
Carlo labels of one generator beat the outcome scorer at the same backbone and
the same budget, and does the advantage survive a change of generator? The
answer is not asserted by the text; it is the paired difference the notebook
computes on the committed pools, with the interval, the three seeds and the
sign test stated beside it.

The section also states the terms on which the answer would fail. The scorer
cannot localize more than its labels contain; the Monte Carlo labels measure
the labeling generator; the hard label is biased at any finite K and the soft
label is noisy at K = 8; the product and minimum aggregations change which
candidate wins; the generative verifier's critique is not evidence without the
localization check; and the calibration shift across generators is a
prediction under an assumption the three pools can only partly test. Each of
these is a place the reader can check, and the section's confidence in its
main claim is exactly the confidence in the notebook's numbers.

The practical instruction for a reader is the same as for the other
verification sections: start from the exact verifier and the correctness
label; train the outcome scorer as the baseline; spend the labeling budget on
step-level labels only if the notebook's reranking gain over the outcome
scorer clears the interval; and report the per-generator table, the per-FLOP
table and the negative controls together. A process scorer that wins one table
and is silent on the others has not been shown to be worth its labels.

The section's object is therefore narrow on purpose: one backbone, one label
budget, three generators and one question. A reader who wants the broader
claim — that process supervision beats outcome supervision — should read the
narrow result as the unit the broader claim is built from, and ask of any
larger study the same four fields: the same candidates, the same budget, a
paired interval, and a sign that survives the seeds.

### What the Notebook Measures <a id="prm-notebook" name="prm-notebook"></a>

The notebook asks whether, on the same candidate pools, step-level reranking
beats outcome reranking per labeled solution and per FLOP, and whether the
gain survives a change of generator.

The scorer backbone is Qwen3-0.6B with a rank-32 LoRA and a scoring head
(`d2l.ProcessScorer`). Training solutions come from Qwen3-1.7B in non-thinking mode on GSM8K
train and `chain` train in a 1:1 mix, four solutions per problem, with $n\_{\text{train}} \in \\{500, 2000, 8000\\}$
problems; labels are ORM, PRM-hard and PRM-soft at K = 8; training is one epoch
at learning rate $10^{-4}$ with three seeds. Evaluation pools hold 16 samples per
problem from each of three generators (Qwen3-0.6B, 1.7B, 4B) on 500 problems
per test split.

Reranking uses $n \in \\{1, 2, 4, 8, 16\\}$ candidates with `d2l.select_by_score` over 200 trials, against random
selection, the majority baseline of [Section 26.5](#sec_lm_parallel_tts) and the oracle pass@n; the three PRM
aggregations over steps are minimum, product and last. Cost is labeling FLOPs
plus $6N$ training and $2N$ inference per candidate, and every comparison
charges verifier inference tokens.

The checks are: the verifier-credit cell of the four-step chain; a stub engine
reproducing 2,000 labelings within three standard errors; a causal check that
an earlier step's score does not depend on later tokens (to $10^{-5}$ in fp32); `d2l.ece`
of 20,000 calibrated draws below 0.02; `d2l.auroc` equal to the brute-force pair
count; and `d2l.select_by_score` with a perfect scorer equal to $1 - C(m - c, n)/C(m, n)$ against `d2l.pass_at_k` (of [Section 18.4](02_pretrained.md#sec_lm_scoring)) to $10^{-9}$.

The claims that survive the noise are: the process scorer's gain at best-of-16
on the training generator and its drop on the other two, stated only if the
paired interval (with a common random seed across scorers, the paired
comparisons of [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#subsec_mdl-paired-comparisons) and the bootstrap of that section) excludes zero and the
sign agrees in all three seeds; the ORM may win per FLOP and the notebook is
allowed to find so. Reported per generator are best-of-n accuracy, AUROC,
ECE and reliability diagrams. The reused pieces are `d2l.score_choices`, `d2l.pass_at_k`, `d2l.extract_answer`, `d2l.verify_math`, `d2l.sample_responses`,
`d2l.add_lora`, `d2l.paired_bootstrap` and `d2l.ComputeLedger`.

The T1 configuration uses the committed labels `lm-prm-mc-labels-v1` and the pools; one live ORM
and PRM-soft scorer run on 2,000 solutions with one seed, a labeling
demonstration runs on 20 solutions, and the three-seed tables come from the
committed results. Problems are never shared between labeling, training and
evaluation; the generator for labeling runs under the rollout engine and never
concurrently with scorer training.

<!-- Figure slot: fig_lm_prm_labels: step labels on one trace, soft and hard, with the rollouts that produced them. -->
<!-- Figure slot: fig_lm_prm_rerank: best-of-n accuracy by scorer and generator, with the oracle dashed. -->
<!-- Figure slot: fig_lm_verifier_calibration: reliability diagrams, 15 bins, per generator. -->

### Summary <a id="summary-4" name="summary-4"></a>

- An outcome scorer reads the whole solution and localizes only the outcome; a
  process scorer reads each prefix and localizes the first wrong step; a
  generative verifier writes a critique before its verdict; an exact verifier
  is free and says only right or wrong.
- Monte Carlo step labels run K rollouts from each prefix: the soft label
  has mean V and variance $V(1-V)/K$, the hard label is optimistic with mean $1 - (1-V)^K$
  (0.337 at V = 0.05 and 0.942 at V = 0.3 for K = 8), and labeling costs about $K L (S-1)/2$ tokens,
  roughly 21 times the solution at S = 6 and K = 8.
- A Monte Carlo-trained PRM learns the value under the labeling generator, not
  step correctness; the calibration direction is therefore a prediction:
  under-estimate on a stronger generator and over-estimate on a weaker one.
- Value is a martingale along the chain of prefixes, the increments $\Delta\_j$ have
  zero cross-correlation, $\mathrm{Var}(R) = \sum\_j \mathbb{E}[\Delta\_j^2]$, and local credit has the same expected gradient
  as the outcome weight and the value baseline; the variance ordering is not
  general (ORM-to-local ratios 1.53, 1.12, 0.84 and 0.64 on the four-step
  chain).
- AUROC measures ranking and ECE measures calibration; the notebook trains
  ORM, PRM-hard and PRM-soft scorers, reranks with minimum, product and last
  aggregation, and compares against random, majority and oracle, with verifier
  tokens charged.
- The claim is the process gain at best-of-16 on the training generator and
  its drop on the other two, under a paired interval and a three-seed sign
  test; the ORM may win per FLOP and the notebook is allowed to report that.

- A verifier is a score on a candidate: ranking uses only the order of the
  scores and is measured by AUROC (the Mann–Whitney probability that a correct
  candidate outscores an incorrect one); thresholding uses the scale and is
  measured by ECE; selection accuracy interpolates between random ($p$) and
  the oracle pass@$n$, $1 - (1 - p)^n$.
- An outcome reward model reads the final position with a cross-entropy head
  on the verifier's label; it inherits the labels' noise and learns the
  length, format and position biases of the training solutions, and it cannot
  localize a step because its label contains no step.
- The soft label is unbiased with variance $V(1 - V)/K$ per prefix (uniformly, $K \ge 1/(4\epsilon^2)$ for
  standard error $\epsilon$); the hard label has bias $b\_K(V) = (1 - V)[1 - (1 - V)^{K-1}]$, largest at $V^\ast\_K = 1 - K^{-1/(K-1)}$ with value
  0.650 at K = 8, and its error is bias where the soft label's is variance.
- The three aggregations encode different beliefs: minimum blames the worst
  step (its argmin is the section's localization), product penalizes long
  solutions and, under independent steps with scores $V(s\_j)$, weights step k's
  failure by $q\_k^{k-1}$, and last is the ORM's outcome score; they can select
  different candidates.
- The process scorer is the same backbone with a shared head reading every
  boundary's hidden state from one causal pass; its positions are unbalanced
  in value, its class balance is skewed, and its splits are recorded by a
  problem-level manifest with hashes and no overlap between labeling, training
  and evaluation.
- Reranking with a scorer of quality $q$ is modeled by $\mathrm{acc}(n) = q(1 - (1 - p)^n) + (1 - q)p$, which saturates at
  $q + (1 - q)p$ — the verifier cap — while the oracle keeps rising; at $q = 0.8$ and $p = 0.3$ the
  saturation is 0.86 and the gap at $n = 16$ is 0.14.
- A generative verifier writes a critique before its verdict; its biases are
  position (tested by presenting pairs in both orders), self-preference, and
  critique–verdict inconsistency, and its tokens are charged in the ledger.
- The cross-generator direction — under-estimate on a stronger generator,
  over-estimate on a weaker — is a prediction under pointwise domination of
  the values; AUROC is transform-invariant and unchanged by a misplaced scale,
  so the shift appears in ECE and the reliability diagram, and recalibration
  (Platt, isotonic, importance weighting) needs labels from the target
  generator.
- Beyond reranking, a process scorer is a value function for beam, best-first
  and tree search and a dense reward in RL only when it is exact (potential-
  based shaping); an approximate scorer as a reward is the overoptimization of
  Section 25.6, which is why the notebook reranks and reports the claim's
  limits, negative controls and sign tests.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(derive) Rollouts for a target confidence.** Show that the soft label
   with K rollouts has standard error $\sqrt{V(1 - V)/K}$, and find the number of rollouts
   needed for a standard error of at most 0.05 at V = 0.05, 0.3 and 0.5.
1. **(derive) The worst hard-label bias.** Show that the bias of the hard
   label, $1 - (1 - V)^K - V$, is maximized at $V = 1 - K^{-1/(K-1)}$, evaluate it at K = 8 (about 0.26) and
   compare the bias there with the bias at V = 0.05 and 0.3.
1. **(check) The martingale identities.** On the four-step chain of
   independent 0.8 steps, enumerate the 16 outcomes and verify the martingale
   property, the zero cross-correlation of the increments, $\mathrm{Var}(R) = 0.2418$ and the equal
   expected gradient 0.0819 at every step to $10^{-12}$.
1. **(measure) The three step aggregations.** On the committed score tables,
   compare minimum, product and last-step aggregation for best-of-16 per
   generator; state which aggregation wins and whether the ordering is the
   same on the other two generators.
1. **(measure) The verifier on `chain`.** Check that `d2l.verify_math` agrees with exact integer
   matching on the `chain` family across all canonical forms, and report every
   disagreement with its response and canonical answer.
1. **(measure) Calibration across generators.** Using the committed score
   tables, report AUROC and ECE for the ORM and both PRMs on each of the three
   generators; test the direction of the under- and over-estimation claim and
   plot the reliability diagrams.
1. **(open) A generative verifier.** Prompt the part's Qwen3.8-27B judge to
   write a critique before its verdict, score it zero-shot, and compare it
   with the trained ORM and PRM on MATH-500 in both orders; report the
   localization agreement and whether the critique names the same first wrong
   step.
1. **(derive) The product identity.** For a chain of independent steps with
   conditional probabilities $q\_k$ and value scores
   $V(s\_j) = q\_{j+1} \cdots q\_S$, show that the product of the boundary
   scores over j = 1, ..., S equals $\prod\_k q\_k^{k-1}$, verify it on the
   four-step chain with $q\_k = 0.8$, and confirm that the product of the
   ratios $V(s\_j)/V(s\_{j-1})$ equals the joint correctness probability.
1. **(derive) Rollouts for a target standard error.** From the soft label's
   variance $V(1 - V)/K$, derive the uniform requirement
   $K \ge 1/(4\epsilon^2)$ for a standard error at most ε, evaluate it at
   ε = 0.05 (100) and ε = 0.025 (400), and compare with the pointwise
   requirement at V = 0.05 (K = 19) and V = 0.3 (K = 84).
1. **(derive) The worst hard-label bias.** Differentiate
   $b\_K(V) = 1 - (1 - V)^K - V$, show the maximizer is
   $V^\ast = 1 - K^{-1/(K-1)}$, evaluate the maximum bias
   $(1 - V^\ast)(K - 1)/K$ at K = 8 (0.650) and contrast it with the biases at
   V = 0.05 and 0.3.
1. **(derive) The verifier cap.** For the interpolation model
   $\mathrm{acc}(n) = q(1 - (1 - p)^n) + (1 - q)p$, show acc(1) = p, that
   acc(n) increases to $q + (1 - q)p$, and evaluate the n = 4, 8, 16 rows at
   q = 0.8, p = 0.3; compare with the oracle at the same n and state the gap.
1. **(measure) The product's length bias.** On the committed score tables
   regress the product aggregation against solution length, report the slope,
   and redo the comparison with the geometric mean (log product divided by the
   step count); state whether the length bias shrinks and whether the ranking
   of the scorers changes.
1. **(check) AUROC, ECE and the selection identity.** Recompute `d2l.auroc`
   against the brute-force pair count, compute `d2l.ece` by hand on two bins of
   the committed score table and compare, and check that `d2l.select_by_score`
   with a perfect scorer equals $1 - C(m - c, n)/C(m, n)$ and `d2l.pass_at_k`.
1. **(measure) The negative controls.** Train the scorer on labels shuffled
   across boundaries and report its held-out AUROC (expected 0.5); evaluate the
   trained scorer on solutions with their steps shuffled and report whether its
   advantage over the ORM collapses; state what each control rules out.
1. **(open) Recalibration across generators.** Fit Platt scaling on a few
   hundred labelled prefixes from the target generator, report the ECE before
   and after and the AUROC (which should not move), and repeat with isotonic
   regression; state how many labels the recalibration needed and whether the
   predicted under- or over-estimation direction is confirmed.

## Parallel Test-Time Compute <a id="sec_lm_parallel_tts" name="sec_lm_parallel_tts"></a>

The reader samples 16 answers to a problem and takes the majority, and
accuracy rises; at 256 samples it stops rising while pass@256 keeps climbing.
One `chain` problem with its 16 answers grouped into equivalence classes, the
majority wrong by one vote, is the concrete example. A single reasoning trace
can be wrong at one step or right by accident; the vote over many samples buys
accuracy by averaging errors, and its ceiling is set by the correlation
between samples rather than by the sampler's per-token probability. Why the
vote stops paying, and whether one longer trace would have been the better
purchase, are the open questions.

### Answer Classes and Selectors <a id="tts-methods" name="tts-methods"></a>

Self-consistency takes N sampled answers, maps each to its
answer-equivalence class (`d2l.answer_classes`), and returns the modal class, breaking ties
uniformly (`d2l.majority_vote`). Two responses are in the same class when they have the same
canonical answer under the verifier of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr): `1/2`, `0.5` and `\frac{1}{2}` are one class,
while integers use exact strings. Voting over strings instead of classes would
count those three as separate answers, so the check cell tests the three
forms. **Weighted voting** gives each sample the weight of a scorer instead of
one; **best-of-n** with a scorer picks the highest-scoring response; the
scorers are the ORM, the PRM with its minimum aggregation and the zero-shot
generative verifier of [Section 26.4](#sec_lm_verifiers), with the score tables built there. The **oracle
pass@n** picks a correct sample when one exists; it is a diagnostic, never
deployable, and every plot draws it dashed and labelled so. Its value is the
pass@n estimate of [Eq. 18.4.4](02_pretrained.md#eq_lm_passk), restated in one sentence: with n samples and
c correct, $1 - \binom{n-c}{k}/\binom{n}{k}$ estimates the chance that at least one of k samples is
correct. Every discarded sample and every verifier token is charged, and the
frontier is accuracy against generated tokens with wall-clock beside it; N
here is the number of test-time samples, distinct from the training group
K.

The sampling parameters are those of [Section 8.6](13_chapter_recurrent-neural-networks.md#sec_decoding): the non-thinking pools use
temperature 0.7, top-p 0.8 and top-k 20, and the thinking pool uses the
model card's temperature 0.6, top-p 0.95, top-k 20 and min-p 0. Tokens
convert to FLOPs at $2 N\_{\text{ne}}$ per generated token ([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws)), but decode time is not
proportional to FLOPs because decode is memory-bound ([Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)); the frontier
therefore reports both.

### Majority for Independent Samples <a id="tts-majority" name="tts-majority"></a>

In the ideal model the N samples for one problem are independent with class
probabilities p for the correct answer and $q\_1, q\_2, \ldots$ for wrong ones. With one
wrong class $q = 1 - p$ and odd N, majority accuracy is the binomial tail

$$M\_N(p) = \sum\_{k=(N+1)/2}^{N} \binom{N}{k} p^k (1 - p)^{N - k},$$

which at N = 3 is $3p^2 - 2p^3$. As N grows, $M\_N(p)$ tends to 1 if p exceeds the largest
wrong class, to 0 if it does not, and a tie among modal classes is split by
the rule, so the limit is the reciprocal of the number of modal classes when
the correct class is among them. The binary Chernoff bound decays as $(2\sqrt{p(1-p)})^N = e^{N\log(2\sqrt{p(1-p)})}$; it
dominates the exact error for all N up to 33, and its slope between N = 257 and
N = 513 at p = 0.6 is within 10% of $\log(2\sqrt{0.24})$.

| case | $N=1$ | $N=3$ | $N=5$ | $N=9$ | $N=15$ |
|---|---|---|---|---|---|
| binary, p = 0.6 | 0.6 | 0.648 | 0.6826 | 0.7334 | 0.7869 |
| p = 0.4 against two wrong classes at 0.3 | 0.4 | 0.424 | 0.447 | 0.4887 | 0.5341 |
| p = 0.3 against $(0.5, 0.1, 0.1)$ | 0.3 | 0.282 | 0.2738 | 0.2362 | 0.1871 |

The last row is the case in which voting reduces accuracy: the wrong class at
0.5 wins the vote more often as N grows, and the correct class fades to the
limit 0. The first row is the ordinary gain, and the second shows that two
wrong classes at 0.3 together do not beat a correct class at 0.4; the limit
depends on the largest wrong class, not on the total wrong mass.

### Correlated Samples and the Beta Model <a id="tts-correlation" name="tts-correlation"></a>

Independent samples are the ideal, not the observed case. Draw a per-problem
success rate $p\_i \sim \mathrm{Beta}(a, b)$ and, given $p\_i$, draw N outcomes independently with
probability $p\_i$. The majority's limit is then $\Pr[p\_i \gt 1/2]$, and it is reached slowly:
samples from the same problem share the same $p\_i$, with correlation $\rho = 1/(a + b + 1)$ between
any two of them. The empirical rate over N samples has variance inflated by
the factor $1 + (N - 1)\rho$,

$$\mathrm{Var}(\hat{p}) = \frac{\bar{p}(1 - \bar{p})}{N}\left(1 + (N - 1)\rho\right),$$

so the effective sample count $N/(1 + (N - 1)\rho)$ tends to $a + b + 1$ rather than growing without
bound. For $\mathrm{Beta}(2, 1)$, where $\rho = 1/4$, the two regimes separate:

| N | independent, fixed $p = 2/3$ | Beta-binomial | limit |
|---|---|---|---|
| 1 | 0.6667 | 0.6667 | |
| 3 | 0.7407 | 0.7000 | |
| 9 | 0.8552 | 0.7273 | |
| 33 | 0.9765 | 0.7429 | |
| 129 | 1.0 | 0.7481 | 0.75 |

The independence curve reaches 1 because $2/3 \gt 1/2$; the correlated curve stops at
$\Pr[p \gt 1/2] = 0.75$. Low-temperature or prefix-shared samples are not independent, and the
independence formula is a per-problem statement, not a population prediction;
voted accuracy is compared with a sampled single answer at the same
temperature, never with greedy.

### Coverage, the Verifier Cap and the Frontier <a id="tts-coverage" name="tts-coverage"></a>

Coverage is the other curve. Under the Beta model, the probability that at
least one of N samples is correct is

$$C(N) = 1 - \mathbb{E}\left[(1 - p)^N\right],$$

whose uncovered fraction is a power law with exponent a in N. For $\mathrm{Beta}(0.3, 2)$
exact coverage at $N = 1, 10, 100, 1000$ is 0.1304, 0.4415, 0.7084 and 0.8532, and the asymptotic form agrees
within $10^{-3}$ from N = 100. Coverage keeps climbing while the majority saturates at a
constant: the gap is the headroom no deployable selector reaches.

A selector is capped by an imperfect verifier. If the verifier accepts a
correct solution with probability α and a wrong one with probability β,
the fraction of accepted solutions that are correct is

$$\frac{\alpha p}{\alpha p + \beta(1 - p)},$$

which is 0.794 at α = 0.9, β = 0.1 and p = 0.3. The cost of selecting the best of N
answers is bounded by the analytic KL of best-of-n, $\log N - (N - 1)/N$, from [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models), and that
is an upper bound, not an exact divergence. The frontier plots accuracy
against generated tokens for every method, with the oracle dashed and labelled
"diagnostic, not deployable"; `tab_lm_tts_headroom` records the gap between majority and
pass@n at each n, and `tab_lm_tts_wallclock` reports wall-clock at $N \in \\{1, 4, 16\\}$.

### Voting Theory: Binomial Tails, Largest Wrong Class and Ties <a id="tts-voting-theory" name="tts-voting-theory"></a>

The vote's behavior follows from the sampling distribution, and the section's
analytic rows are three special cases of one rule: with N samples and a class
distribution over answers, the plurality vote selects the class with the
largest sample count, and as N grows the sample proportions converge to the
true class probabilities. The rule's consequence is that the **largest class
wins**, whether it is the correct one or not. If the correct class has
probability p and the largest wrong class has probability q_max, the vote's
accuracy tends to 1 when p > q_max, to 0 when p < q_max, and to a value
between when the top classes tie. The table in Section 26.5 is the finite-N
view of this limit: the row p = 0.3 against wrong classes 0.5, 0.1, 0.1 decays
toward 0, and the row p = 0.4 against two classes at 0.3 rises toward 1.

In the binary case with N odd there is one wrong class and no tie; the
majority accuracy is the binomial tail

$$M\_N(p) = \sum\_{k=(N+1)/2}^{N} \binom{N}{k} p^k (1 - p)^{N - k},$$

which at N = 3 equals $3p^2 - 2p^3$. The formula is symmetric under p → 1 − p, so $M\_N(1/2) = 1/2$
for every N, and it is increasing in p. Near p = 1/2, writing p = 1/2 + δ, the
normal approximation gives $M\_N(1/2 + \delta) \approx \Phi(2\delta\sqrt{N})$: the vote amplifies a small edge by a factor of
about $2\sqrt{N}$. At N = 9 and p = 0.6 (δ = 0.1) the approximation gives Φ(0.6) =
0.7257 against the exact 0.7334; the gap is the normal approximation's error
at small N. The approximation is the reason a small per-sample edge is worth
many samples: to turn p = 0.55 into accuracy 0.9 needs about (0.9's z-score
1.28 divided by 2δ = 0.1) squared, N ≈ 164, and the exact tail at N = 163 is
close to 0.9.

The **Chernoff bound** for the error is the large-deviation rate. For the
binary vote the exact error decays exponentially in N at the rate D(1/2 || p),
the Kullback–Leibler divergence of the fair coin from the true coin; the
Chernoff form of the bound is $\Pr[X \le N/2] \le \exp(-N D(1/2 \Vert p))$ with $D(1/2 \Vert p) = -\log(2\sqrt{p(1-p)})$, so the bound is the geometric
decay $(2\sqrt{p(1-p)})^N$ the text quotes. At p = 0.6 that factor is 0.9798, a very slow
decay; the bound is valid but loose at moderate N, and the text's check that
its slope between N = 257 and N = 513 is within 10 percent of the log factor
is a check of the bound's asymptotic slope, not of its tightness. The exact
error at p = 0.6 and N = 513 is about $2 \times 10^{-6}$ against the bound's $3 \times 10^{-5}$: the bound
is the right rate and a constant factor above the exact tail. The exercise's N
= 101, p = 0.55 case makes the same point: exact error about 0.156, bound
0.60.

**Ties** matter for even N and for the multi-class boundary. For the binary
vote at p = 1/2 and even N, a tie has probability $\binom{N}{N/2}/2^N$, which is about $\sqrt{2/(\pi N)}$:
0.246 at N = 6 and 0.079 at N = 100. A tie broken uniformly gives accuracy 1/2
in the symmetric case, and the tie probability decays as $N^{-1/2}$, slower than the
error's exponential decay: the tie is the leading correction to the limit for
nearly balanced classes. The notebook avoids the issue by evaluating odd N in
the analytic rows and by breaking ties uniformly in the real-pool vote; the
tie count is reported.

The **multi-class** case has no short formula in general: the accuracy is a
sum of multinomial probabilities over the region where the correct class has
the largest count, and `d2l.maj_accuracy_indep` evaluates it by enumerating the multinomial terms
for the three-class rows. The limit rule is the same: the largest class wins,
and the finite-N error is dominated by the gap between the largest two
probabilities. The row with p = 0.4 against two classes at 0.3 is the boundary
case: the correct class leads by 0.1, the limit is 1, and the approach is slow
because the gap is small — 0.4 at N = 1, 0.424 at N = 3, 0.447 at N = 5, 0.489
at N = 9 and 0.534 at N = 15. A tie among two wrong classes can also displace
the correct one only if one of them exceeds it, which the limit rule excludes.

### The Beta-Binomial Model in Detail <a id="tts-beta-detail" name="tts-beta-detail"></a>

The independent-samples model treats p as a fixed property of the problem; the
observed case is that problems vary. The Beta-binomial model puts a $\mathrm{Beta}(a, b)$ prior
on the per-problem success rate p_i and draws the N samples independently
given p_i. The mean of p_i is $a/(a+b)$ and its variance is $ab/((a+b)^2(a+b+1))$. Two samples from
the same problem are correlated through the shared p_i:

$$\rho = \frac{\mathrm{Var}(p\_i)}{\bar{p}(1 - \bar{p})} = \frac{1}{a + b + 1},$$

the intraclass correlation of the exchangeable Bernoulli indicators. The
sample mean's variance is then the binomial variance inflated by the design
effect,

$$\mathrm{Var}(\hat{p}) = \frac{\bar{p}(1 - \bar{p})}{N}\left(1 + (N - 1)\rho\right),$$

and the effective sample count $N/(1 + (N-1)\rho)$ increases to $a + b + 1$ as N grows: after that
many samples the estimate's standard error is $\sqrt{\bar{p}(1-\bar{p})\rho}$, the same as the standard
deviation of the prior, and more samples from the same problem do not shrink
it. That is the quantitative content of "the vote stops paying": the problem
itself, not the sampler, is the limit.

The majority's limit under the Beta model follows from the conditional law of
large numbers: given p_i the vote picks the correct class if p_i > 1/2, so the
accuracy converges to $\Pr[p\_i \gt 1/2] = 1 - I\_{1/2}(a, b)$, the incomplete beta function. For Beta(2, 1) that
is $1 - (1/2)^2 = 0.75$, the table's limit; for Beta(2, 3) it is 0.3125 (the exercise), and for
Beta(1, 1) it is 0.5. The finite-N rows approach the limit from below at a
rate set by the density of p_i near 1/2: when a is small, mass piles at p near
0 and the approach is slow.

**Coverage** has the parallel closed form. With p_i ~ Beta(a, b), the
probability that all N samples fail is $\mathbb{E}[(1 - p\_i)^N]$, which is the ratio of beta
functions $B(a, b+N)/B(a, b)$; so the uncovered fraction is $(b)\_N/(a+b)\_N$, a ratio of rising factorials.
As N grows the ratio behaves as $\Gamma(a+b)/\Gamma(b) \\, N^{-a}$: the uncovered fraction is a power law in
N with exponent a, the shape parameter of the prior. For Beta(0.3, 2) the
constant is $\Gamma(2.3)/\Gamma(2) \approx 1.1667$ and the power law gives $1.1667 \times 100^{-0.3} = 0.293$ at N = 100, a coverage of 0.707
against the exact 0.7084; the exact and asymptotic values agree within $10^{-3}$
from N = 100 in the text's table. The small exponent a = 0.3 is what makes the
coverage curve crawl: halving the uncovered fraction needs N multiplied by
$2^{1/a} = 2^{3.33} \approx 10$.

The Beta model is fit, not assumed: `d2l.fit_beta_mle` estimates a and b from the per-problem
counts of success among N ≤ 16 samples, and the notebook's check is that the
fit predicts coverage at N = 64 within its bootstrap interval. The fit's two
parameters separate the two phenomena: the mean a/(a+b) is the per-sample
accuracy, and the sum a + b + 1 is the effective sample count. A dataset whose
MLE has a + b + 1 equal to 20 is telling the reader that about 20 samples from
one problem carry the information of one independent one; a larger sum means
the samples are more diverse.

### Sources of Correlation between Samples <a id="tts-correlation-sources" name="tts-correlation-sources"></a>

The Beta model is a summary of several mechanisms, and the section's design
tries to name the ones the pools exhibit. The **problem effect** is the
dominant one: the same problem with the same model has a probability p_i of
success that is far from uniform across problems, and the Beta prior is its
stand-in. The **shared prefix** is the second: samples from one prompt share
the system prompt, the question text, the few-shot examples and the decoding
configuration, so even before any token is generated they are not independent
draws from a common source. A prefix-shared pair of samples — two
continuations of the same partial reasoning trace — is correlated more
strongly than two independent samples from the same problem, and the exercise
asks the reader to measure the gap.

**Temperature and sampling** set the diversity. Higher temperature moves mass
to lower-probability tokens, which lowers the per-sample accuracy and usually
lowers the correlation: the samples cover more of the answer space. Lower
temperature raises accuracy and concentration, and the table's independence
row is the idealization in which temperature does neither. The model's
**modes** are a third mechanism: if a problem has two plausible answers, the
samples come from two basins, and the empirical rate's variance is set by the
basin probabilities, not by the token sampler. A problem whose model has a
strong attractor wrong answer is exactly the case the p = 0.3 row of the
majority table describes: the wrong class at 0.5 is the attractor and the vote
concentrates on it as N grows.

The **measurement** of correlation from data is the intraclass correlation
coefficient: with n samples per problem, one-way random-effects ANOVA gives
$\hat\rho = (MSB - MSW)/(MSB + (n - 1)MSW)$, with MSB the between-problem mean square and MSW the within-problem mean
square of the 0/1 correctness indicators; the Beta-binomial MLE is the
alternative estimator and the notebook reports both. The two agree when n is
large; with n = 16 the ANOVA estimate is biased downward slightly, which is
why the fit is the reported one and the ANOVA the check.

The practical consequence is an **effective sample size** argument for
spending compute: a budget of B samples split across many problems gives more
diversity than the same B concentrated on few problems, and the vote's
accuracy over a problem draw is an average of p_i-weighted outcomes. The
notebook's comparison of single-sample accuracy with voted accuracy at the
same temperature is the operational form of the statement: the vote is
compared with a sampled single answer, never with greedy, because greedy is
not a draw from the same distribution.

### Selectors in Detail: From One Sample to the Oracle <a id="tts-selector-taxonomy" name="tts-selector-taxonomy"></a>

A selector is a rule that maps the N sampled responses (their texts, their
answer classes and any scores) to one answer. The section compares eight of
them, and it helps to see each as a choice of what it reads and what it
aggregates. The **single sample** reads one response and returns its answer:
its accuracy is the mean per-sample accuracy and it ignores the other N − 1
samples entirely. It is the baseline every other selector must beat, and it is
the cheapest to compute: no verifier, no vote.

The **majority vote** reads the answer classes of all N samples and returns
the modal class, breaking ties uniformly. Its inputs are the classes, not the
texts or the scores; its cost is one canonicalization per sample and no model
call. A **weighted vote** replaces the unit weight of each sample by a score
from a scorer, sums the scores within each class, and returns the class with
the largest sum: the ORM's correctness probability, the PRM's minimum step
score or the generative verifier's verdict. The weighted vote is the
majority's generalization, and the ORM-weighted row of the notebook is exactly
it. Its failure mode is a single high-scoring wrong answer whose weight
exceeds the sum of several low-scoring correct ones.

**Best-of-n with a scorer** returns the highest-scoring response rather than a
class aggregate. It reads the response texts through the scorer; for the ORM
that is one forward pass per sample, for the PRM one pass per sample plus the
step boundaries, for the zero-shot verifier a critique of each sample. Its
scoring rule is a projection and its failure mode is the same as the weighted
vote's: the pool's top score can be a wrong answer the scorer over-rates.

The **oracle pass@n** reads the exact verifier's label of every sample and
returns a correct one if any exists. It is not a selector a deployment can run
— the exact verifier's label is the answer — and the notebook draws it dashed
and labelled "diagnostic, not deployable". Its role is to bound the pool: the
gap between the best deployable selector and the oracle is the headroom the
scorer or the vote fails to capture. The **oracle pass@k estimator** is the
unbiased estimator of the same quantity for k < n, the stage of the section
for comparing pools of different sizes.

Two **hybrids** are worth naming even though the notebook reports only the
deployable rows. A **thresholded vote** first keeps the samples whose scorer
score exceeds a threshold and then takes the majority of the kept classes: it
combines the scorer's filtering with the vote's aggregation. A
**scorer-weighted majority with the samples' own likelihood** replaces the
external scorer by the mean log-probability of the response, the model's own
confidence: it is cheap and it is biased toward fluent wrong answers. The
exercise asks for one of the two as an extension.

The **comparison is paired by construction**. All selectors read the same
committed pool per problem, the same N responses drawn with a shared RNG, so
the accuracy difference between two selectors is computed within a problem and
the uncertainty is the across-problem variation. Two selector rows drawn from
different pools would confound the selector with the sampling luck; the
notebook's pairing is what makes the comparison meaningful.

A selector's **cost** is the number of generated tokens (N times the mean
response length, capped by the per-sample limit) plus the verifier's tokens.
The single sample and the majority cost only the N samples; a scorer's
best-of-n adds one forward pass per sample; the generative verifier adds a
critique per sample. The frontier in the notebook plots accuracy against
generated tokens, and a selector that wins on accuracy but costs ten times the
tokens is a point on the right of the chart, not a win.

### Imperfect Verifiers and Selection Caps <a id="tts-verifier-cap-detail" name="tts-verifier-cap-detail"></a>

A verifier that is not exact has two error rates, and the section's cap
formula makes both operative. Suppose the verifier accepts a correct solution
with probability α and a wrong solution with probability β: α is the true
positive rate and β the false positive rate. Among the accepted solutions the
fraction correct is

$$\frac{\alpha p}{\alpha p + \beta(1 - p)},$$

by Bayes' rule: the numerator is the joint probability of correct and
accepted, the denominator of accepted. At α = 0.9, β = 0.1 and p = 0.3 the
fraction is 0.27/(0.27 + 0.07) = 0.794, the number the text quotes. Raising β
toward α makes the fraction tend to p: a verifier that accepts wrong answers
as readily as right ones carries no information. Lowering β at fixed α
improves the precision without changing the recall, which is why the notebook
reports both rates and not just the accuracy of the verdicts.

In the **best-of-n** setting the verifier's role is to choose among the
samples, and its cap is the highest accuracy the selection can reach. Under a
simple model in which the verifier selects a correct sample whenever one
exists with probability q and otherwise selects uniformly, the selection
accuracy obeys the interpolation formula of [Section 26.4](#sec_lm_verifiers): q times the oracle pass@n
plus (1 − q) times the random baseline. As n grows the oracle rises toward 1
and the selection saturates at q. The gap between the selector curve and the
oracle at n = 16 is therefore the measure of q on the pool, and the notebook's
best-of-n gap is that measurement.

A different cap is the **KL price** of the selection. The best-of-n
distribution — the distribution of the selected sample when the samples are
drawn from a reference distribution and the selection is by the exact verifier
— is at Kullback–Leibler divergence at most $\log N - (N-1)/N$ from the reference, the
analytic bound of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models): the selection cannot drift further from the sampler
than that bound allows, and the bound grows like log N. The text is explicit
that this is an upper bound, not an exact divergence: the actual divergence
depends on the score distribution, and the bound's role is to rule out the
hope that unbounded reranking yields unbounded improvement.

The two caps answer different questions and the notebook reports them side by
side: the **verifier cap** limits accuracy at fixed n by the verifier's
quality; the **KL cap** limits how far selection can move the distribution. A
selector with a perfect verifier would still be bounded by the KL cap; a
selector with a weak verifier is bounded far below it. The exercise asks the
reader to compute the fraction for a second (α, β) pair and to explain the two
limits in one paragraph.

### Costs, Tokens and the Frontier <a id="tts-cost-frontier" name="tts-cost-frontier"></a>

The frontier's x-axis is generated tokens, and the charge is deliberately
literal: N samples cost N times the mean response length in generated tokens,
capped by the per-sample limit of the pool. The non-thinking pools cap at
1,024 new tokens per sample; the thinking pool caps at 6,144; a thinking trace
that exceeds its cap is counted wrong and reported separately, and the cap is
part of the pool's name. The charges are the reason the frontier's theoretical
curves are drawn only over the range the pools cover: the 0.6B generator goes
to N = 256 and the two larger generators stop at N = 64.

Verifier tokens are charged too. An ORM or a PRM scores a sample with one
forward pass at $2N\_{\text{ne}}$ FLOPs per candidate; the zero-shot generative verifier
writes a critique of a few hundred tokens per candidate, an order of magnitude
more than the scored output. The tools record both, and the frontier's caption
says whether the last point includes the verifier or not: a curve that hides
the verifier's tokens makes the scorer look cheaper than the vote, which is
exactly the comparison the frontier exists to make.

**Wall-clock** is reported beside the tokens because decode time is not
proportional to FLOPs. A decode step reads the weights and the KV cache from
memory and computes one token; it is memory-bound, so the time per token is
set by the bytes moved at the GPU's bandwidth (the roof of [Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)), and a batch
of N samples shares the weight read and costs about the same per step as one
sample until the batch is large. The wall-clock table reports N = 1, 4 and 16,
and the ratio of time to tokens falls with batching; the big-model single
sample is therefore not comparable to the small model's many samples by tokens
alone.

To compare **equal FLOPs** across model sizes, convert: N samples of a model
with P parameters and mean length L cost about $2 \cdot P \cdot L \cdot N$ FLOPs per problem, so the
number of 0.6B samples that matches one 4B sample at the same length is about
4B/0.6B ≈ 6.7; at equal FLOPs the many-sample arm is six or seven times
smaller in N than the equal-length comparison suggests. Equivalently, the
question "is 64 samples of the 0.6B model better than one 4B answer" is a
question about two points on the same FLOP axis, and the notebook reports
accuracy at both the equal-token and equal-FLOP cuts. The exercise's size
ladder is exactly this comparison.

Reading the **frontier** has three operations. A point is **dominated** if
another method reaches at least its accuracy at no more tokens; the dominance
frontier is the set of undominated points. The **headroom** at a token count
is the vertical distance from the best deployable selector to the oracle; and
the **cost of the gap** is the horizontal distance, the number of extra tokens
the deployable selector would need to match the oracle if its curve kept its
slope. The frontier's figure draws the oracle dashed and labelled and places
the majority, the weighted vote, the three best-of-n scorers and the single
sample on the deployable side; a selector that is dominated is still drawn,
because its failure to reach the frontier is part of the result.

A final cost note is **pairing**. The notebook draws 200 random subsets of the
pool per problem with a shared RNG so that every selector sees the same
subsets; the subset noise is then below the problem noise, verified with 1,000
trials on one panel. The paired difference is what the intervals are computed
on, and the frontier's points are accurate for their token counts because the
same subset is used at every N; a frontier built from independent subsets
would show a jagged line that is the sampling noise, not the method.

### Coverage, Pass@k and the Power-Law Tail <a id="tts-coverage-detail" name="tts-coverage-detail"></a>

Coverage is the probability that at least one of N samples is correct, and it
is the other curve of the section because it behaves so differently from the
vote. For a fixed per-problem probability p it is $1 - (1 - p)^N$: an exponential approach
to 1 with rate −log(1 − p). Under the Beta model the average is $\mathbb{E}[1 - (1 - p)^N]$, which is
$1 - (b)\_N/(a+b)\_N$ with rising factorials, and the uncovered fraction decays as a power law
$\Gamma(a+b)/\Gamma(b) \\, N^{-a}$. The exponent is the Beta model's shape a: the same number that sets how
much mass sits near p = 0.

The difference between the two curves is the section's "voting stops paying"
observation stated as a fact about coverage: the majority's limit is a
constant below 1 (the Beta probability of p > 1/2), while coverage tends to 1
for every a > 0, however slowly. The **gap** between them, coverage minus
majority accuracy, is the headroom no deployable selector reaches: the pass@n
estimator of [Section 18.4](02_pretrained.md#sec_lm_scoring) estimates coverage for any k = n, and the oracle draws it
dashed. At Beta(2, 1) the majority limit is 0.75 and the coverage at N = 129
is 1 minus about 1.1667 × 129^{−0.3} = 0.77; the two are close there, but the
majority has converged while the coverage still climbs.

The power law has an operational reading. To halve the uncovered fraction at
exponent a, N must be multiplied by $2^{1/a}$: at a = 0.3, by a factor of about 10;
at a = 1, by 2; at a = 2, by 1.41. The Beta(0.3, 2) row of the text therefore
climbs from 0.13 at N = 1 to 0.44 at N = 10, 0.71 at N = 100 and 0.85 at N =
1000: each order of magnitude in N buys about 0.29 of coverage, and the tail
is heavy because a small a means many problems have tiny p. The constant $\Gamma(a+b)/\Gamma(b)$
shifts the curve but not its slope; the text's check that the asymptotic form
agrees with exact coverage within $10^{-3}$ from N = 100 is the end of the
pre-asymptotic region.

The **pass@k estimator** is the unbiased finite-pool version: $1 - \binom{n-c}{k}/\binom{n}{k}$ is the
probability that a random k-subset of the n samples contains a correct one,
given c of the n are correct. Its expectation over the pool is the coverage
for k = n and it is the oracle pass@n at k = n. The estimator's variance is
small when k is small and the pool is large, which is why the section reports
pass@k for several k rather than only pass@n: the curve of pass@k against k is
the coverage curve viewed through the pooled sample.

The **half-coverage** calculation is the simplest planning number. For a fixed
p, the N at which coverage reaches 1/2 solves (1 − p)^N = 1/2, so N = ln
2/(−ln(1 − p)); at p = 0.01 that is 69, the exercise's value. For a Beta prior
the same equation is (b)_N/(a+b)_N = 1/2 solved numerically, and the answer is
larger than the fixed-mean calculation because the mass near p = 0 needs
disproportionately many samples. The notebook's `d2l.fit_beta_mle` uses the per-problem
counts to put the Beta parameters into this equation, and the prediction at N
= 64 is checked against the measured coverage.

### What the Pools Are Designed to Show <a id="tts-empirics" name="tts-empirics"></a>

The committed pools `lm-tts-pools-v1` are the evidence base, and their design is part of the
claim. There are three non-thinking generators — Qwen3-0.6B, 1.7B and 4B,
temperature 0.7, top-p 0.8, top-k 20, at most 1,024 new tokens per sample —
and one thinking generator, Qwen3-1.7B, at temperature 0.6, top-p 0.95, top-k
20, min-p 0, at most 6,144 new tokens and N at most 16. The 0.6B generator is
the T2-reduced checkpoint of [Section 26.3](#sec_lm_reasoning_training) and its pools run to N = 256, while the
larger generators stop at 64. The asymmetry is a compute decision, not a
scientific one: the 0.6B pool to N = 256 is the costliest addition and its
cost is the first thing to measure, with the fallback of N = 32 for the 4B
generator and MATH-500 stated in the plots.

The problems span four splits: `chain` unseen and harder (500 each, clean), a
seeded 500-problem subset of GSM8K test, MATH-500, and AIME 2024 plus 2025 (60
problems, thinking only), the last three flagged public. "Clean" means the
problems are generated from the task family and cannot have leaked into the
models' training data; "public" means the problems are contest or textbook
material that could have. The flag travels with every table. Scorers exist
only for GSM8K and `chain` — the sections that trained them — so MATH-500 and AIME
use majority, oracle and the zero-shot generative verifier only.

The **three predictions** the notebook compares on the real pools are the
section's use of the theory. The **single-rate independence** prediction takes
the mean per-sample accuracy and applies the binomial tail: it ignores the
problem effect and it is the null the other two are judged against. The
**per-problem independence** prediction fits the independence model to each
problem separately using the held-out samples 33 to 64 and votes on samples 1
to 32: it allows p_i to vary across problems but not the correlation. The
**measured curve** is the pool's actual accuracy by N. The gap between the
measured curve and the second prediction is the correlation's size; the gap
between the second prediction and the first is the problem effect's size. The
notebook reports which prediction is closer and by how much.

The **checks** bind the pool numbers to the derivations. The three analytic
cells are recomputed; `d2l.maj_accuracy_indep` is compared with the closed form to $10^{-10}$; one million
Monte Carlo draws are compared with the formulas within three standard errors;
`d2l.fit_beta_mle` fitted on N ≤ 16 is asked to predict coverage at N = 64 within its
bootstrap interval, and the report says pass or fail. The real-pool comparison
of the three predictions is the last cell. A failure of the Beta check would
not refute the section's claim about the majority, which is an inequality
rather than a model, but it would tell the reader that the Beta summary is
misspecified for the pool.

The **thinking pool** is the one place where the token cap matters most. A
thinking trace that exceeds 6,144 tokens is counted wrong and reported
separately; the cap is part of the pool's name. With N at most 16 the thinking
pool cannot show the N = 256 saturation the non-thinking pool shows, and the
section makes no claim from it beyond coverage at the N it has. That
limitation is stated with the pool rather than discovered by the reader.

### Evaluation Protocol and Statistics in Detail <a id="tts-eval-protocol" name="tts-eval-protocol"></a>

The protocol is built to make the comparison **paired** and the interval
**clustered**. Per problem, the pools hold N_max samples; the notebook draws
200 random subsets of size n without replacement for each n in $\\{1, 2, 4, 8, 16, 32, 64, 128, 256\\}$ where the
pool allows, using a shared random-number generator so that every selector and
every n sees the same subsets. The number 200 is chosen so that subset noise
is below problem noise, verified with 1,000 trials on one panel; the subsets
are the unit of resampling within a problem and the problems are the unit of
the interval.

The **interval** is the clustered bootstrap over problems: resample the
problems with replacement, keep each problem's paired data intact, recompute
the statistic, and take the central interval over 1,000 resamples. The
clustered bootstrap is the right one because the samples within a problem are
correlated — the very correlation the Beta model measures — and an unclustered
bootstrap over samples would treat them as independent and give intervals too
narrow. The procedure is the bootstrap of [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics) with `cluster=problem_id`; the earlier section's
interval rules apply without change.

The **claim** that survives the noise is narrow on purpose: the majority's
accuracy saturates below pass@k, with intervals per n from the clustered
bootstrap. The notebook makes no ranking claim on AIME's 60 problems: with 60
clustered units the intervals are too wide to order the selectors, and the
table prints the accuracy without an interval claim. The larger splits (500
problems each) are the ones the ranking is read from. A comparison whose
interval straddles zero is reported as no evidence.

The **cost ledger** completes the protocol: every discarded sample and every
verifier token is charged, the token count is the x-axis of the frontier, and
the wall-clock table reports N = 1, 4 and 16. The T1 configuration is the full
configuration: CPU analysis of the committed pools plus a live mini-run of
Qwen3-0.6B at N = 16 on 100 MATH-500 problems (at most 768 new tokens, no
scorer resident). Pool generation is one T2 job outside the notebook (`gen_pools.py`,
committed with `%%writefile`), and the pool names carry the token cap.

The **licences and provenance** are recorded with the pools. MATH-500 has no
Hub licence tag, so the run records "MIT upstream", PRM800K and MATH, and
downloads at run time with attribution; AIME problems are MAA material, loaded
at run time, with the pool storing per-sample correctness only. The 0.6B
checkpoint is the T2-reduced checkpoint of Section 26.3, whose provenance is
recorded there. A reader who cannot regenerate the pools can still run the CPU
analysis and the checks on the committed parquet files, which is what T1 is
designed for.

### Worked Cases: Votes, Beta and Coverage by Numbers <a id="tts-worked" name="tts-worked"></a>

The section's arithmetic is small enough to check by hand, and the five worked
cases below are the ones the exercises and the checks refer to.

**The binomial tail at N = 3 and N = 5.** At N = 3 the majority accuracy is
$3p^2 - 2p^3$; at p = 0.6 it is 3 × 0.36 − 2 × 0.216 = 1.08 − 0.432 = 0.648, the table's
row. At N = 5 the tail is $10p^3(1-p)^2 + 5p^4(1-p) + p^5$; at p = 0.6 it is 10 × 0.216 × 0.16 + 5 × 0.1296
× 0.4 + 0.07776 = 0.3456 + 0.2592 + 0.07776 = 0.68256, the table's 0.6826. The
normal approximation at N = 9 gives Φ(2 × 0.1 × 3) = Φ(0.6) = 0.7257 against
the exact 0.7334; the approximation underestimates the vote's accuracy at this
N by about 0.008.

**The wrong-attractor row.** With the correct class at 0.3 and wrong classes
at 0.5, 0.1 and 0.1, the limit is 0 because 0.5 > 0.3, and the finite-N values
fall: 0.3 at N = 1, 0.282 at N = 3, 0.2738 at N = 5, 0.2362 at N = 9 and
0.1871 at N = 15. The lessons are the limit rule and the non-monotonicity:
voting makes the accuracy worse from the start, because the largest wrong
class already leads. At the boundary case p = 0.4 against two classes at 0.3
the limit is 1 but the approach is slow: 0.4, 0.424, 0.447, 0.489, 0.534 at
the same N. The two rows together say that the vote's direction is set by the
largest-class comparison and its speed by the gap.

**The tie probability.** For the binary vote at p = 1/2 and N = 6, $\binom{6}{3}/2^6 = 20/64 = 0.3125$; the
asymptotic $\sqrt{2/(\pi N)}$ gives 0.326. At N = 100 the exact central probability is about
0.0796 and the asymptotic 0.0798. A uniformly broken tie leaves the symmetric
case's accuracy at 1/2 and reduces the symmetric race's variance; the tie
count is reported for the real-pool votes.

**The Beta numbers.** Beta(2, 1) has ρ = 1/(2 + 1 + 1) = 1/4, effective sample
count 4, and majority limit 0.75. Its finite-N accuracies are the table's
second column: at N = 3, $\mathbb{E}[3p^2 - 2p^3]$ with density 2p is $\int\_0^1 2p(3p^2 - 2p^3)\\,dp = 6/4 - 4/5 = 0.7$, the row's 0.7000. With ρ
= 0.25 the variance inflation at N = 16 is 1 + 15 × 0.25 = 4.75, so 16
correlated samples carry the information of 16/4.75 = 3.37 independent ones.
Beta(2, 3) has ρ = 1/6 and majority limit $\Pr[p \gt 1/2] = 0.3125$: with density $12p(1-p)^2$ the integral
from 1/2 to 1 is 0.3125, the exercise's check. Beta(0.3, 2) has ρ = 1/3.3 =
0.303 and coverage 0.1304, 0.4415, 0.7084 and 0.8532 at N = 1, 10, 100 and
1000; the asymptotic uncovered fraction $1.1667 N^{-0.3}$ gives 0.293 at N = 100 (coverage
0.707) and 0.147 at N = 1000 (coverage 0.853), matching the table within $10^{-3}$
at the larger N.

**The cap and the KL numbers.** At α = 0.9, β = 0.1, p = 0.3 the accepted
fraction correct is 0.27/0.34 = 0.794; raising β to 0.2 gives 0.27/0.41 =
0.659 and lowering α to 0.8 gives 0.24/0.31 = 0.774. The best-of-n KL bound
$\log N - (N-1)/N$ is 0.193 at N = 2, 0.636 at N = 4 and 1.835 at N = 16. The half-coverage
sample count at p = 0.01 is ln 2/0.01005 = 69. The equal-FLOP ratio of a 4B
sample to a 0.6B sample is 4/0.6 = 6.67, so one 4B answer is about seven 0.6B
samples at equal length and equal FLOPs.

### Related Methods and Contrasts <a id="tts-relations" name="tts-relations"></a>

Parallel test-time compute is one of several ways to spend compute on a
trained model, and the section's curves are easiest to read against the
alternatives.

**Against training-time RL.** Reinforcement learning changes the policy so
that its per-sample accuracy p rises; the vote changes nothing and relies on
the model's existing p and on its diversity. The two compose: a policy whose
samples are more often correct shifts the whole majority curve up, and a
policy whose samples are more diverse lowers the correlation ρ. The section's
Beta parameters are the summary of both: the mean a/(a+b) is the policy's
accuracy and a + b + 1 is its sample diversity on the pool. A training run
that raises the mean without changing the sum moves the curve up; one that
collapses the diversity lowers the sum and makes the vote cheaper to saturate.

**Against best-of-n with RL.** The best-of-n distribution is a policy
improvement operator: with the exact verifier it is the KL-regularized optimum
of [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo) as the KL coefficient goes to zero, and the analytic divergence $\log N - (N-1)/N$ of
[Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models) is its price. RL with a reward model optimizes the same direction by
gradient steps on the weights rather than by resampling, and it inherits the
reward model's errors; the reranking section's warning about overoptimization
([Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization)) is a warning about the same failure.

**Against process supervision.** Reranking with a PRM or a generative verifier
is the section 26.4 method: a scorer per sample instead of a vote. The
comparison is the same pool and the same N, and the difference is whether the
selector reads correctness information (the scorer) or only the class
frequencies (the vote). The majority is the verifier-free selector; the
best-of-n rows are the verifier-dependent ones; the oracle is the cap both
approximate.

**Against sequential and adaptive test-time compute.** The parallel spend is N
independent traces of the same length; the sequential spend of [Section 26.6](#sec_lm_sequential_tts) is one
trace that is made longer, or several attempts that are stopped when a vote
lead or a confidence threshold is reached. Parallel sampling buys accuracy by
averaging independent errors; sequential sampling buys accuracy by letting the
model reflect. The two frontiers meet at the same token axis, and the
section's frontier is the parallel one; the reader should compare the two
chapters' figures at equal generated tokens.

**Against distillation.** Distillation of [Section 26.1](#sec_lm_distillation) trains a small student on a
teacher's samples and then serves it without a vote; the voting section's
small generator is the student-side analogue at inference time. The 0.6B pool
to N = 256 is the T2-reduced checkpoint of Section 26.3, so the two chapters
share the student; what differs is whether the compute is spent on its samples
at inference or on its weights in training.

### Limits of the Evidence <a id="tts-limits" name="tts-limits"></a>

The section's claims are bounded by the pools it committed and the generators
it can afford. The three non-thinking generators come from one family, three
sizes and one sampling configuration per pool; the thinking generator is one
model at N at most 16. The claims about saturation are therefore claims about
these pools: a different family or a different temperature could change the
correlation ρ and with it the saturation point. The Beta model is a summary,
not a law: its power-law coverage is exact under the assumed prior and only
approximate for a real pool whose per-problem rates may not be beta
distributed. The notebook's check that the MLE predicts coverage at N = 64 is
the test that the summary is adequate, and it is reported pass or fail.

The **independence predictions** are analytic and they are wrong by
construction — the problem effect guarantees that single-rate independence
understates the variance. They enter as reference points: the gap between the
measured curve and the per-problem independence prediction measures
correlation, and the gap between that prediction and the single-rate one
measures the problem effect. Neither gap is a claim about the generators
beyond the pools.

The **statistics** rest on the clustered bootstrap over problems. With 500
problems per split the intervals are informative; with AIME's 60 problems the
section explicitly makes no ranking claim. The 200 subsets make subset noise
smaller than problem noise (checked with 1,000 trials on one panel), but the
clustered bootstrap assumes the problems are exchangeable within a split — an
assumption the split's construction supports and a different split might not.

The **costs** are charged as generated tokens with the wall-clock table
beside; the equal-FLOP comparison of small-model many samples against a
large-model single sample is a planning calculation (the 4/0.6 ratio), not a
committed result. The T1 live mini-run is 100 MATH-500 problems at N = 16, one
model and one temperature: it is a smoke test of the pipeline, not a second
measurement of the claim. The committed results are the evidence; T1 is the
reader's access to it.

### Open Questions: Parallel Test-Time Compute <a id="tts-open" name="tts-open"></a>

The section's results leave the questions the literature is actively working
on, and each has a precise obstacle in the notebook's design.

The first is the **shape of the per-problem rate distribution**. The Beta
model is a convenient two-parameter summary; a real pool's p_i distribution
may be bimodal (problems the model can solve and problems it cannot), in which
case the coverage exponent and the majority limit behave differently. A
mixture of a point mass at 0 and a Beta is the minimal alternative, and the
exponent of coverage for the mixture is set by the Beta component's mass and
shape. Fitting a mixture to the per-problem counts and comparing its
predictions with the Beta MLE's is a direct extension the committed pools
support.

The second is **diversity as a controllable quantity**. The Beta model's sum a
+ b + 1 is the effective sample count; the sampling temperature moves the sum
and the mean together, and a decoding intervention that raised the sum without
lowering the mean would be worth more than any selector. Whether such an
intervention exists — entropy bonuses, diverse beam search, prefix-diversified
sampling, temperature schedules per problem — and what it costs is unresolved.
The exercise's prefix-shared comparison is the diagnostic half of the
question.

The third is **adaptive parallel allocation**. The section's pools spend N
samples on every problem; a deployment with a budget could stop sampling a
problem when the vote is decisive and spend the remaining samples on the
problems where the vote is near a tie. The tie probability is computable from
the running counts, and the sequential stopping rule of [Section 26.6](#sec_lm_sequential_tts) is the natural
relative. The question is how much of the frontier's gap closes when the
budget is allocated across problems rather than fixed per problem.

The fourth is **verifier-free selection beyond the vote**. The majority uses
only the class frequencies; the weighted vote a scorer. Between them are
selectors that use the model's own log-probabilities, the response lengths,
the agreement between partial traces, or a reward model too weak to be trusted
alone. Whether any of them reads signal beyond the class count, and whether it
stays calibrated when the classes are unbalanced, is open.

The fifth is **contamination and the public splits**. MATH-500 and AIME are
public and could have leaked into training; the pools flag them, and the
section makes no ranking claim on AIME's 60 problems. A dated benchmark —
problems released after the model's training cutoff — removes the flag but not
the cost: pool generation on a fresh benchmark is a T2 job, and the notebook's
exercise asks for a LiveCodeBench subset as an example. The field's benchmark
hygiene and its test-time-compute claims are tied together.

### A Checklist for a Parallel Sampling Run <a id="tts-checklist" name="tts-checklist"></a>

A reader planning a parallel test-time-compute experiment can use the
section's protocol as a checklist. Each item corresponds to a failure the
section's design was built to avoid.

1. **Fix the pool before the selectors.** Generate the N samples per problem
   once, at fixed sampling parameters, and store them with the exact
   verifier's label and the answer class. Every selector reads the same pool:
   the comparison is paired or it is not a comparison.
2. **Canonicalize answers into classes.** Run the verifier's canonicalization
   (`d2l.canonical_answer`, `d2l.verify_math`) before the vote; test `1/2`, `0.5` and `\frac{1}{2}` in one class. A vote over
   strings counts the same answer three times.
3. **Report per-problem counts, not only per-split accuracy.** The Beta fit,
   the problem effect and the clustered bootstrap all need the per-problem
   vector of successes out of N.
4. **Cluster the intervals by problem.** Use the bootstrap of [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics) with `cluster=problem_id`;
   draw paired subsets with a shared RNG.
5. **Draw the oracle dashed and say it is not deployable.** The pass@n oracle
   needs the exact verifier on every sample; it bounds the pool and it is not
   a method.
6. **Charge all tokens.** Generated tokens include the discarded samples;
   verifier tokens include the critiques; the frontier's caption says what the
   last point includes. Report wall-clock beside tokens because decode is
   memory-bound.
7. **State the token cap and count capped traces wrong.** A thinking trace
   that exceeds the cap is wrong and reported separately; the cap belongs in
   the pool's name.
8. **Test the predictions before the claim.** Compare the measured curve with
   single-rate independence and with the per-problem independence fit; fit the
   Beta on N ≤ 16 and check its prediction at N = 64; report pass or fail.
9. **Check the analytic cells.** Recompute the binomial tail, the Beta limit,
   the coverage formula and the cap fraction; verify `d2l.maj_accuracy_indep` against the closed
   form to 10^-10 and the Monte Carlo draws within three standard errors.
10. **Flag contamination and state the licence.** Public problems are flagged
    and carry their attribution; the T1 live mini-run is a smoke test, not a
    result.

### What the Section Establishes <a id="tts-closing" name="tts-closing"></a>

The section's exact content is small and durable: the vote's limit is the
largest class; the binomial tail governs the independent binary case; the Beta
model turns per-problem variation into a correlation ρ = 1/(a + b + 1), an
effective sample count of a + b + 1 and a majority limit of Pr[p > 1/2];
coverage follows a power law whose exponent is the prior's shape; an imperfect
verifier's accepted-fraction correct is αp/(αp + β(1 − p)); and the best-of-n
divergence is capped by log N − (N − 1)/N. Around these, the notebook compares
eight selectors on committed pools from three generators and four splits, with
paired subsets, clustered intervals, charged tokens and three predictions.

The claim that survives the noise is narrower than the folklore: majority
accuracy saturates below pass@k on these pools, the gap is the correlation's
work, and no deployable selector in the comparison reaches the oracle. A
reader who wants the larger claim — that test-time compute cannot substitute
for training — should read the saturation as the quantification of the
substitute: the vote keeps the model's p and spends tokens on averaging, and
the averaging stops where the samples stop being independent. Whether a
different generator, a different decoding temperature or an adaptive
allocation would move the saturation point is the open end of the section.

### Votes beyond the Plurality Rule <a id="tts-vote-variants" name="tts-vote-variants"></a>

The section's vote is plurality over answer classes with uniform tie breaking.
Other voting rules appear in the literature and it is worth saying what they
change; the notebook does not run them, and the exercise asks the reader to
argue about them.

The **weighted vote** with weights w_i replaces the count of a class by the
sum of the weights of its members. With unit weights it is the plurality vote.
With a scorer's probabilities it is the ORM-weighted row: a class accumulates
evidence from every sample that proposes it. Two choices matter: whether the
score is used as a weight or as a threshold, and whether the class sum is
compared with the class's count by averaging the weights instead. A sum lets a
large class of low-confidence samples beat a small class of high-confidence
ones; an average would let a singleton with the top score dominate. The
notebook's weighted vote uses the sum, matching the "self-consistency with
weights" formulation.

The **log-probability-weighted vote** replaces the external score by the
model's own log-probability of the response, summed or averaged over tokens.
The weight is cheap — no extra model calls — but it is not a correctness
probability: a model can be confidently wrong, and the weight then
concentrates the vote on the wrong class. The exercise's extension is to run
it and compare its accuracy with the unweighted majority on the same pool.

The **elimination vote** (instant runoff) repeatedly removes the class with
the fewest votes and transfers its votes in the order the samples rank
answers; the ranking is the sample's order of preference, which for free-form
answers must be imputed (for example by the scorer's scores). It can change
the outcome when the plurality vote elects a class with less than half the
votes, but unlike the plurality rule it needs a preference profile the answers
do not supply. The **approval vote** counts every class that appears at least
once in a sample's answer list — also needing lists.

The **vote over pairs** is the pairwise majority rule: class A beats class B
if more samples rank A above B. It satisfies a different set of axioms from
the plurality rule and it is harder to compute; for answer classes the ranking
is again imputed. For any of these rules the theoretical facts of this section
are replaced by their analogues: the consensus of independent samples under a
general scoring rule converges to the class whose true probability is largest
if the rule is consistent, and the finite-N behavior is the multinomial
sampling distribution. The plurality rule is used because its limit is the
single largest class and its computation is a count.

A final rule is not a vote at all: **select by minimum disagreement**, in
which the returned answer is the sample closest to the others in some metric
(for example the median-length response). It is a medoid rule and it is robust
to one outlier; it needs a distance on texts and it has no answer-class
interpretation. The notebook's selectors stay in the class-count family.

### Places in the Literature: Self-Consistency and Test-Time Scaling <a id="tts-literature" name="tts-literature"></a>

The section's main object — sampling several answers and voting — is the
**self-consistency** procedure, and its literature has three strands that this
section takes apart.

The first strand is the **empirical scaling** result: on arithmetic and
commonsense benchmarks, majority accuracy rises with the number of samples and
the curve is often log-linear before decelerating. The section's re-reading is
the deceleration: the curve's flattening is the correlation of the samples,
and the Beta model makes the saturation point a parameter (a + b + 1) instead
of a plot observation. The same literature reports the coverage curve (pass@k)
as an upper bound, which the section keeps as its diagnostic oracle.

The second strand is **verifier-guided selection**: best-of-n with a reward
model, a process reward model, or a generative judge. Its results are the
best-of-n rows of the notebook, and the section's cap formula αp/(αp + β(1 −
p)) is the reading of the verifier's error rates. The verifier-guided strand
overlaps with the reranking of Section 26.4; the parallel-sampling
contribution is the n-axis and the cost accounting.

The third strand is **what the vote cannot fix**: the divergence between the
majority and pass@k, the effect of the problem-level correlation, and the
observation that sampling diversity and per-sample accuracy trade off through
the temperature. The Beta model's two parameters name exactly those two
levers, and the effective sample count a + b + 1 is the quantity the
literature calls the number of "independent" samples.

The section's own place in that map is the analytic skeleton plus a protocol:
the binomial tail, the largest-class limit, the Beta correlation, the
power-law coverage, the cap fraction and the KL bound are restated here in a
single notation so that they can be checked against the pools. The
literature's empirical regularity becomes, in this section, a prediction with
an interval and a bias term.

### What the Pools Are Designed to Show, Continued <a id="tts-design-notes" name="tts-design-notes"></a>

Two design notes about the pools are easy to miss and worth writing down. The
first is the **N = 256 pool**. Only the 0.6B generator has N that large, and
the choice is the section's one asymmetric cost: the high-N tail is where the
saturation of the vote is visible, and a 4B pool to N = 256 would cost about
seven times as many FLOPs per problem as the 0.6B pool. The section's claim
about saturation is therefore established on the small generator and
cross-checked at N up to 64 on the larger ones. The exercise's fallback — the
maximum N falls to 32 for the 4B generator and MATH-500 when the cost is too
high — is the same trade written as an option.

The second is the **split's role**. The `chain` unseen and harder splits are
generated and clean; GSM8K test is a seeded 500-problem subset; MATH-500 is
public and AIME is tiny and public. The clean splits have no contamination
question and the public splits carry the flag; the notebook's claim is made on
the splits where it can be, and the public splits' tables are descriptive on
AIME. The 60-problem AIME split is reported without an interval claim because
60 clustered units cannot support a ranking.

The third is the **checkpoint's provenance**. The 0.6B generator is the
T2-reduced checkpoint of Section 26.3: its training is the reasoning pipeline
of that section, and its provenance (base model, data, training) is recorded
there. A reader reproducing the section needs the checkpoint and the pools
together; neither alone reproduces a row of the tables. This is why the T1
configuration runs a live mini-run on MATH-500 with the 0.6B model: it is the
smallest complete instance of the pool-and-selector pipeline.

### An Annotated Example: One Problem through Every Selector <a id="tts-example" name="tts-example"></a>

A single problem read through every selector makes the differences concrete.
Take a `chain` problem with 16 samples whose answer classes are A (the correct
answer), B, C and D, with counts 7, 5, 3 and 1. The per-sample accuracy on
this problem is 7/16 = 0.4375; the majority vote reads the class counts and
returns A, which is correct. The oracle pass@16 also returns A, because at
least one sample is correct. The single-sample baseline would have been right
about 44 times in 100 problems like this one, and the majority is right for
this problem; the two numbers are not in conflict, because the single-sample
accuracy is an average over the problem's draws and the majority is a function
of the draw.

Now give the samples scores from an ORM. Within class A the seven scores are
0.88, 0.81, 0.79, 0.75, 0.70, 0.66 and 0.58; within B the five are 0.91, 0.77,
0.68, 0.60 and 0.52; within C the three are 0.72, 0.63 and 0.55; and the
single D sample is 0.40. The class table is

| class | count | ORM sum | ORM top |
|---|---|---|---|
| A | 7 | 5.17 | 0.88 |
| B | 5 | 3.48 | 0.91 |
| C | 3 | 1.90 | 0.72 |
| D | 1 | 0.40 | 0.40 |

Three selectors read this table differently. **ORM best-of-n** picks the
highest score, 0.91, which is the B sample: the selector is wrong even though
14 of the 16 samples are in A or C and the majority class is correct. **ORM
weighted vote** sums the scores within each class and returns A (5.17 > 3.48 >
1.90 > 0.40): the weighted vote is right because it reads the mass of the
correct class rather than the single most confident sample. And **majority**
returns A because 7 is the largest count. The three rules disagree on the same
pool, and the disagreement is the reason the notebook reports them separately.

The **PRM-minimum** and **generative verifier** rows read other scores on the
same samples. Suppose the PRM's minimum aggregation gives its highest value
0.93 to an A sample and 0.85 to the top B sample: the PRM best-of-n picks A
and is right. Suppose the zero-shot generative verifier's critique names the
first wrong step in the top B sample and its verdict rejects it, while the top
A sample passes: the generative best-of-n picks A. The example's lesson is not
that the scorers are reliable — the ORM single score at 0.91 was wrong — but
that the selectors' failures are different functions of the same pool.

The **cap arithmetic** applies to this pool too. If the verifier has α = 0.9
and β = 0.1 and the pool's per-sample accuracy is p = 0.3 by assumption, the
fraction of accepted answers that are correct is 0.794; with the table's 16
samples the best-of-16 oracle is 1, and the best-of-16 with the imperfect
verifier cannot exceed the cap model's q. The example is small enough to check
by hand; the notebook's pools are the statistical version of the same table.

A final reading of the example is about the **mean per-problem accuracy and
the voted accuracy**. Averaged over a population of problems, the
single-sample accuracy is the mean of p_i; if all p_i were 0.4375, the vote at
N = 16 would have accuracy equal to the binomial tail at 0.4375 — 0.224 for a
strict majority, plus half the tie probability 0.173, 0.31 in all — below the
single-sample accuracy, because 0.4375 is below one half. The example's
majority is right because the problem happened to draw 7 correct samples out
of 16, not because the vote raises a below-half problem's long-run accuracy.
The Beta model is what makes the distinction: the vote's limit is the
probability that p_i exceeds 1/2, not the probability that the majority of a
particular draw is correct.

### Notation and Symbols in This Section <a id="tts-notation" name="tts-notation"></a>

The section uses two sample counts that must not be confused: N is the number
of test-time samples per problem (the parallel sampling budget), while K is
the training-time group size of [Section 26.3](#sec_lm_reasoning_training) and of the RL chapters. The vote is over N
samples; the group advantage is over K responses. The pass@k estimator uses n
for the pool size and k for the subset size; in the committed pools n is the
pool's N_max and k is the K of the estimator, so the same letter names
different objects across sections — the text writes N for the sampling budget
and k for the pass@k estimate, and the table's columns follow that convention.

The probability symbols are p for the per-sample accuracy of a fixed problem
(the binary correct-class probability), p_i for the per-problem rate in the
Beta model (random, with mean a/(a+b)), q for a wrong class's probability and
q_max for the largest wrong class, ρ = 1/(a + b + 1) for the intraclass
correlation, and a, b for the Beta prior's two shape parameters. The binomial
tail is written M_N(p) for the majority accuracy at N; the coverage at N is
C(N) = 1 − E[(1 − p)^N]; the effective sample count is N/(1 + (N − 1)ρ); and
the cap fraction is αp/(αp + β(1 − p)) with α the true positive rate and β the
false positive rate of the verifier.

The cost symbols are L for the mean response length in generated tokens, P for
the model's parameter count, and $N\_{\text{ne}}$ for the non-embedding parameter count
used in the FLOP charge $2N\_{\text{ne}}$ per token. The weighted vote's weights are w_i
(the i-th sample's score); the selectors are named in words rather than
symbols: single sample, majority (plurality), ORM-weighted vote, ORM
best-of-n, PRM-minimum best-of-n, generative-verifier best-of-n and the oracle
pass@n. The oracle is always drawn dashed and labelled "diagnostic, not
deployable", and its value is the coverage C(n) of the pool.

The protocol symbols are the bootstrap count (1,000 resamples), the subset
count (200), and the seed (shared across subsets and selectors). A symbol that
appears in a table's caption but not in the text is defined in the notebook's
data dictionary; the chapter keeps one symbol per object and notes the one
collision above (K in the RL sense versus k in the pass@k sense).

Reading the tables with these symbols, the analytic rows of Section 26.5 are
functions of N and p alone, the Beta rows add a and b, the cap rows add α and
β, and the cost rows use L, P and the $2N\_{\text{ne}}$ per-token charge. A row that reports
an accuracy without saying which of the four families it is in cannot be
compared with the others: the independence rows and the Beta rows answer
different questions, and the frontier's caption names the family of every
curve it draws. A row that reports a cost without saying whether the
verifier's tokens are included is the same kind of ambiguity for the x-axis:
the frontier's caption states it, and a table that leaves it out is not
comparable with a table that does.

### What the Notebook Measures <a id="tts-notebook" name="tts-notebook"></a>

The notebook asks how accuracy scales with generated tokens for majority vote,
scorer reranking and the oracle, and where each saturates.

The committed pools `lm-tts-pools-v1` (Parquet) come from Qwen3-0.6B, 1.7B and 4B in
non-thinking mode (temperature 0.7, top-p 0.8, top-k 20, at most 1,024 new
tokens) and Qwen3-1.7B in thinking mode (temperature 0.6, top-p 0.95,
top-k 20, min-p 0, at most 6,144 new tokens, N at most 16); the 0.6B
generator is the T2-reduced checkpoint of [Section 26.3](#sec_lm_reasoning_training) with pools up to N = 256, while the
larger generators stop at 64. The problems are `chain` unseen and harder (500
each, clean), a seeded 500-problem subset of GSM8K test, MATH-500 and AIME
2024 plus 2025 (60 problems, thinking only), the last three flagged public.

The methods are single sample, majority, weighted by ORM, best-of-n by ORM,
best-of-n by PRM-minimum, best-of-n by the zero-shot generative verifier,
and the oracle, with $n \in \\{1, 2, 4, 8, 16, 32, 64, 128, 256\\}$ where the pool allows and 200 random subsets without
replacement drawn with a shared RNG so that comparisons are paired. Every
discarded sample and every verifier token is charged. The checks are the three
derivation cells above; `d2l.maj_accuracy_indep` against the closed form to $10^{-10}$; one million Monte
Carlo draws within three standard errors; `d2l.fit_beta_mle` on $N \le 16$ predicting coverage at
N = 64 within the bootstrap interval (reported pass or fail); and the real-pool
comparison of three predictions: single-rate independence, per-problem
independence fitted on held-out samples 33 to 64 and voted on samples 1 to 32,
and the measured curve.

The claim that survives the noise is that the majority saturates below
pass@k, with intervals per n from a clustered bootstrap over problems
(`cluster=problem_id`, the bootstrap of [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics)); 200 trials are chosen so that subset noise is
below problem noise, verified with 1,000 trials on one panel, and there is no
ranking claim on AIME's 60 problems. The reused pieces are `d2l.pass_at_k`, `d2l.extract_answer`, `d2l.verify_math` and
`d2l.canonical_answer` for equivalence classes, `d2l.select_by_score`, `d2l.ece`, `d2l.auroc`, `d2l.paired_bootstrap` and `sample_next` from [Section 8.6](13_chapter_recurrent-neural-networks.md#sec_decoding).

T1 is the full configuration: CPU analysis of the committed pools plus a live
mini-run of Qwen3-0.6B at N = 16 on 100 MATH-500 problems (at most 768 new
tokens, no scorer resident). Pool generation is one T2 job outside the
notebook (`gen_pools.py`, committed with `%%writefile`). A thinking trace that exceeds its cap is
counted wrong and reported separately, and the cap is part of the pool name.
MATH-500 has no Hub licence tag, so the run records "MIT upstream", PRM800K
and MATH, and downloads at run time with attribution; AIME problems are MAA
material, loaded at run time, with the pool storing per-sample correctness
only. If pool cost is too high, the maximum N falls to 32 for the 4B
generator and MATH-500 and the plots state the actual maximum; the 0.6B pool
to N = 256 is the costliest addition and its cost is the first thing to measure.
Scorers exist only for GSM8K and `chain`; MATH-500 and AIME use majority, oracle
and the zero-shot generative verifier.

<!-- Figure slot: fig_lm_tts_majority_theory: the three analytic cases with the Chernoff bound dashed. -->
<!-- Figure slot: fig_lm_tts_frontier: accuracy against generated tokens per method, the oracle dashed and labelled "diagnostic, not deployable". -->
<!-- Figure slot: fig_lm_tts_coverage: coverage against N with the fitted Beta prediction. -->

### Summary <a id="summary-5" name="summary-5"></a>

- Self-consistency votes over answer-equivalence classes, not strings;
  weighted voting and best-of-n use the scorers of [Section 26.4](#sec_lm_verifiers); oracle
  pass@n is a diagnostic only, and every discarded sample and verifier token
  is charged.
- For independent samples, majority accuracy is the binomial tail ($3p^2 - 2p^3$ at
  N = 3), tending to 1 if the correct class is the largest and to 0 otherwise,
  with ties split; the binary Chernoff bound decays as $(2\sqrt{p(1-p)})^N$, and a wrong class
  at 0.5 beats a correct class at 0.3.
- Under the Beta model, per-problem success rates share $\rho = 1/(a + b + 1)$, the variance
  carries $1 + (N - 1)\rho$, the effective sample count tends to $a + b + 1$, the majority limit is
  $\Pr[p \gt 1/2]$, and Beta(2, 1) stops at 0.75 instead of 1.
- Coverage $C(N) = 1 - \mathbb{E}[(1-p)^N]$ grows as a power law with exponent a in the uncovered
  fraction; an imperfect binary verifier caps selection at $\alpha p/(\alpha p + \beta(1 - p))$ (0.794 at 0.9,
  0.1, 0.3); the best-of-n KL $\log N - (N-1)/N$ is an upper bound.
- The notebook compares single sample, majority, weighted voting, ORM and PRM
  best-of-n, the zero-shot generative verifier and the oracle on committed
  pools from three generators and three splits, with accuracy against
  generated tokens and wall-clock beside it.
- The claim is that majority saturates below pass@k, with
  clustered-bootstrap intervals over problems, 200 paired subsets and no
  ranking claim on AIME's 60 problems; T1 is CPU analysis plus a live 0.6B
  mini-run.

- A selector maps the N samples to one answer: single sample, plurality
majority over answer classes, weighted vote, best-of-$n$ with the ORM, PRM or
generative verifier, or the oracle pass@$n$ (a diagnostic, never deployable);
the comparison is paired on the same committed pool, and verifier tokens are
charged.
- For independent samples the vote's limit is the largest class: the correct
class wins as N grows only if its probability exceeds the largest wrong
class; the binary tail is $3p^2 - 2p^3$ at N = 3, $\Phi(2\delta\sqrt{N})$ near
p = 1/2, and the Chernoff decay is $(2\sqrt{p(1-p)})^N$; ties decay as
$N^{-1/2}$.
- Under the Beta model the samples share $\rho = 1/(a + b + 1)$, the variance is
inflated by $1 + (N-1)\rho$, the effective sample count tends to $a + b + 1$,
and the majority limit is $\Pr[p \gt 1/2]$ — 0.75 for Beta(2, 1) and 0.3125
for Beta(2, 3).
- Coverage is $1 - (b)\_N/(a+b)\_N$, a power law with exponent a: Beta(0.3, 2)
climbs 0.1304, 0.4415, 0.7084, 0.8532 at N = 1, 10, 100, 1000, and halving
the uncovered fraction multiplies N by $2^{1/a}$.
- An imperfect verifier caps selection at $\alpha p/(\alpha p + \beta(1-p))$
(0.794 at α = 0.9, β = 0.1, p = 0.3), and the best-of-n divergence is
bounded by $\log N - (N-1)/N$ as an upper bound.
- The frontier charges generated tokens (N times the capped response length),
verifier tokens and wall-clock; decode is memory-bound, and the equal-FLOP
comparison of a 4B sample to 0.6B samples is the ratio 4/0.6 = 6.67.
- The pools are three non-thinking generators plus one thinking generator on
four splits; the 0.6B pool reaches N = 256, the others 64, the thinking pool
16; the three predictions (single-rate, per-problem independence and
measured) separate the problem effect from the correlation; intervals are
clustered by problem over 200 shared subsets, and AIME's 60 problems support
no ranking claim.
- The claim that survives the noise is that majority accuracy saturates below
pass@k on these pools, with the gap explained by the correlation and the
Beta effective sample count; no deployable selector in the comparison
reaches the oracle.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(derive) The vote formula at N = 5 and two wrong modes.** Write the
   majority formula at N = 5 and evaluate it at p = 0.6; and show that p = 0.35 against
   the wrong classes $(0.4, 0.15, 0.1)$ has limit 0, because the largest wrong class
   exceeds the correct one.
1. **(derive) Samples for half coverage.** At a per-problem success rate of
   p = 0.01, find the N at which coverage reaches 50%; check the value of about
   69.
1. **(derive) A Beta majority limit.** For $\mathrm{Beta}(2, 3)$, compute $\Pr[p \gt 1/2]$ and check the
   value 0.3125; compare it with the independence curve as N grows.
1. **(derive) Exact error against the bound.** At p = 0.55 and N = 101, compute the
   exact majority error and the Chernoff bound; check the values of about
   0.156 against 0.60.
1. **(measure) Temperature against coverage.** On the live mini-run, vary the
   sampling temperature and report coverage and single-sample accuracy; say
   whether lower temperature raises or lowers coverage at fixed N.
1. **(measure) Prefix-shared samples.** Compare coverage and majority accuracy
   of prefix-shared samples with independent ones at the same N, and
   estimate the correlation ρ from the variance of the empirical rate.
1. **(check) Answer equivalence.** Check that `d2l.answer_classes` puts `1/2`, `0.5` and `\frac{1}{2}` in one
   class, and test three more pairs that differ only in formatting with the
   canonical-answer rules of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr).
1. **(open) The size ladder and dated code.** Compare 64 samples from the 0.6B
   model against one Qwen3-4B answer at equal FLOPs and at equal wall-clock;
   and add a LiveCodeBench subset with contest dates after the model's cutoff,
   downloaded at run time only because the Hub licence tag is ambiguous.

1. **(derive) The normal approximation near p = 1/2.** Show that
$M\_N(1/2 + \delta) \approx \Phi(2\delta\sqrt{N})$, check it at N = 9,
p = 0.6 (Φ(0.6) = 0.7257 against the exact 0.7334), and find the N that
gives accuracy 0.9 at p = 0.55 (about 164) and compare with the exact tail.
1. **(derive) The tie probability.** For the binary vote at p = 1/2 and even
N, show the tie probability is $\binom{N}{N/2}/2^N$ and that it is about
$\sqrt{2/(\pi N)}$; evaluate both at N = 6 and N = 100 and say why the tie
decays slower than the error.
1. **(derive) The Beta variance inflation.** Derive
$\mathrm{Var}(\hat{p}) = \bar{p}(1-\bar{p})[1 + (N-1)\rho]/N$ for the
exchangeable Bernoulli model, compute ρ for Beta(2, 1) (1/4) and the
effective sample count at N = 16 (3.37), and evaluate ρ for Beta(2, 3) and
Beta(0.3, 2).
1. **(derive) The coverage power law.** From $(b)\_N/(a+b)\_N$, show the
uncovered fraction decays as $\Gamma(a+b)/\Gamma(b)\\,N^{-a}$; check
Beta(0.3, 2) at N = 100 and N = 1000, and compute the factor by which N
must grow to halve the uncovered fraction ($2^{1/a}$).
1. **(derive) The cap fraction.** Evaluate $\alpha p/(\alpha p + \beta(1-p))$
at p = 0.3 for (α, β) = (0.9, 0.1) (0.794), (0.8, 0.1) (0.774) and
(0.9, 0.2) (0.659), and explain in one sentence why a verifier with β = α
carries no information.
1. **(derive) The KL bound.** Evaluate $\log N - (N-1)/N$ at N = 2, 4 and 16
(0.193, 0.636, 1.835), show it grows like log N, and explain why it is an
upper bound and not the exact divergence.
1. **(measure) The equal-FLOP ladder.** Compute the 4B-to-0.6B ratio (6.67)
and use the committed token counts to say which cut of the 0.6B pool is the
equal-FLOP counterpart of one 4B answer at the same length; report both
accuracies and the wall-clock from the table.
1. **(open) A log-probability-weighted vote.** Weight each sample by the
model's own mean log-probability of its response, run the weighted vote on
the committed pools, and report whether it adds accuracy over the unweighted
majority; state whether the model's confidence carries signal beyond the
class count.

## Sequential and Adaptive Test-Time Compute <a id="sec_lm_sequential_tts" name="sec_lm_sequential_tts"></a>

DeepSeek-V4.1-Flash at low effort answers a `chain` problem in a few hundred
tokens and at high effort in a few thousand, and on the easy problems the
answers agree. One easy and one hard problem at the three effort levels, with
their token counts and correctness, are the concrete example. A reasoning
budget is a dial: it is set by an effort level at inference or by a length
penalty at training, and the right setting is a frontier of accuracy against
tokens by difficulty, not a single point. When is the long trace paying for
anything, and can a model be trained to stop earlier without losing the hard
problems? The closing points to a tool call in the middle of a trace, the
interleaved thinking of [Section 27.3](11_agents.md#sec_lm_agent_loops).

### Effort Levels and Budget Forcing <a id="seq-effort" name="seq-effort"></a>

The deployed forms of the dial are effort levels. DeepSeek-V4.1-Flash takes a
`reasoning` field through the API, a named level or a reasoning-token budget, and its
release encodes effort numerically in the prompt; gpt-oss sets one of three
levels in the system prompt; Qwen3.8 exposes `reasoning_effort` with `preserve_thinking`, which keeps earlier
reasoning across turns. The mechanism underneath is **budget forcing**:
truncate the thinking block at B tokens and let the model answer, or extend
it by stripping the end-of-thinking marker and appending a wait token up to
m times. The effort dial of the notebook runs through the `d2l.ChatAPI` of [Section 18.7](02_pretrained.md#sec_lm_api), whose
effort cell reports tokens and latency only; accuracy against effort lives
here.

Tokens are not all the cost. Reasoning tokens are counted from the API `usage`,
and they sit inside the completion tokens and inside `max_tokens`, so a trace cut by
the cap is a missing answer and is counted separately. Latency through an API
includes queueing, so the cost axis is tokens and latency is reported, not
fitted. Budget forcing shifts the distribution: an extended trace can fall
into repeated n-gram loops, a truncated trace followed by a forced answer can
still be empty, and extension may not help a model that was not trained for
it; a null result is taught through the flip-rate exercise rather than hidden.

### Adaptive Allocation by Difficulty <a id="seq-alloc" name="seq-alloc"></a>

More samples help less as there are more of them. With n samples already
drawn for problem i, the marginal gain of one more is

$$p\_i (1 - p\_i)^n,$$

which is decreasing in n, so the objective is separable and concave and
greedy allocation is optimal for a fixed total: at each step give the next
sample to the problem with the largest marginal gain. Small budgets therefore
fund the easiest problems first, and nothing goes to a problem whose $p\_i$ is
near zero. The continuous solution spends on the set $p\_i \ge \lambda$ with

$$n\_i = \frac{\ln(\lambda / p\_i)}{\ln(1 - p\_i)},$$

and a uniform budget is optimal only when the $p\_i$ are equal. On four problems
with $p = (0.05, 0.2, 0.5, 0.8)$ and a budget of 10 samples, exhaustive search equals the greedy heap
to $10^{-12}$; with 300 problems whose $p\_i$ come from $\mathrm{Beta}(0.5, 1)$ and a budget of 600, greedy
coverage is 0.532 against 0.474 for two samples each (seeded, to be re-measured).

In practice $p\_i$ is unknown, so the rule uses a difficulty signal: agreement
among four pilot samples, or their mean ORM score. The policy is fitted on the
500-problem validation split, frozen, and evaluated once on the 500-problem
test split; the pilot tokens that compute the signal are charged to every
problem. `d2l.AllocationPolicy` is immutable after `freeze()`, with `to_json` and `from_json`; `d2l.fit_allocation` asserts that no
test id is in the validation data; `d2l.evaluate_policy` raises on reuse unless `force_reuse=True`, and logs
the reuse. The quiet version of test-set reuse is evaluating several variants
on the test split, so the notebook uses repeated validation splits instead; a
policy fitted on shuffled validation labels must be no better than the best
fixed configuration in at least 90% of 50 seeds. The `difficulty` field of `d2l.make_problems` is an
oracle-like signal, reported but never selected by the fit.

The sequential form is a vote-lead rule: sample until one answer class leads
by a fixed margin, then stop and return the leader. At $p\_A = 0.8$, $p\_B = 0.2$ and a lead of
3, the rule errs with probability 0.0154 and stops after 4.85 samples on average;
`d2l.vote_lead_stop` implements it. The greedy allocation on the four problems, with the oracle
dashed and labelled "needs correctness, not deployable", is the toy of the
section.

### Overthinking and Length Penalties <a id="seq-overthinking" name="seq-overthinking"></a>

A long trace can spend most of its tokens after the answer was already
determined. The **first-correct-position** is where the answer first becomes
correct, and the **tail fraction** is the share of the trace after it; `d2l.first_correct_position` and
`d2l.overthinking_stats` compute both. The hand test fixes the segmentation for `chain`; for free-form
math the extractor agreement is reported on 20 traces, and the position
depends on the extractor and on the `Step` segmentation.

Training can price length directly: add $-\mu l$ to the reward, where μ is the
exchange rate between accuracy and tokens, the slope of the frontier. A linear
penalty on all answers rewards short wrong answers, so the shipped schemes
gate the penalty by correctness (`scheme='kimi'` and `scheme='correct_only'`), and identical lengths in a
group give reward 0.5 for all (a guard). Length is measured in tokens, never
characters; accuracy is reported on fixed-weight strata with non-attempts
counted as failures; a single penalty weight is a product decision, so the
deliverable is the frontier, and the extra training steps are controlled by a
continued baseline. The checkpoint of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) may already be short; then the gain is
small and the notebook says so, or the editor adds the SFT-then-RL checkpoint
of [Section 26.3](#sec_lm_reasoning_training) as a second baseline. A length reward on wrong answers is the
reward-hacking loophole of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#subsec_rl_sequences_hacking). The KL-regularized optimum of [Eq. 15.3.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_objective) and [Eq. 15.3.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_optimum)
tilts the policy by $e^{-\mu l/\beta}$ beside the reward tilt, with μ acting as the
multiplier of [Section 35.6](32_chapter_mdl-optimization-06-constrained-optimization.md#sec_mdl-constrained-optimization-duality).

The length-penalty case makes the abandoned tail concrete. With $a\_\tau(l) = 1 - e^{-l/\tau}$ and μ = 0.004,
the optimum of $a\_\tau(l) - \mu l$ is $l^\star = \tau\ln(1/(\mu\tau))$ when $\mu\tau \lt 1$ and 0 otherwise; $\tau \in \\{10, 30, 100, 300\\}$ gives 32, 64, 92
and 0 tokens with accuracies 0.959, 0.882, 0.601 and 0. Problems harder
than $1/\mu$ are abandoned. `d2l.length_reward` reproduces the paper's example (group lengths
100, 200, 300 give 0.5, 0, -0.5 for correct and 0, 0, -0.5 for
wrong) and is permutation-invariant.

### Many Samples from a Small Model against One Large Answer <a id="seq-ladder" name="seq-ladder"></a>

A second frontier compares many samples from a small model with one answer
from a larger one, at equal FLOPs and at equal wall-clock, along the size
ladder from 0.6B to 8B on the clean splits. Whether the small model wins
depends on difficulty and on the memory-bound decode of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model) and [Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache):
FLOP-matched is not time-matched, because decode time is memory-bound rather
than FLOP-proportional. The break-even query count for amortizing a training
cost is $Q^\star = C\_{\text{train}}/(2 N\_{\text{ne}} \Delta l)$, which at $C\_{\text{train}} = 10^{17}$, $N\_{\text{ne}} = 1.4 \times 10^9$ and 300 tokens saved is $1.19 \times 10^5$ queries
(arithmetic, not data); `d2l.amortized_breakeven` computes it. The Qwen3-8B pool extension is
optional; its fallback drops 8B and uses 4B as the larger model. `d2l.match_budget` matches
budgets within 2%, `d2l.stratified_frontier` builds the panels, and `d2l.pareto_front` marks dominated points
hollow; the latter is the base on which [Section 27.5](11_agents.md#sec_lm_agent_eval) builds `d2l.agent_pareto`.

### Budget Forcing in Detail <a id="seq-budget-forcing-math" name="seq-budget-forcing-math"></a>

Budget forcing is the mechanical version of the effort dial, and it has two
directions. **Truncation** cuts the thinking block at B tokens, forces the
end-of-thinking marker, and lets the model answer from the truncated prefix:
the model is asked to give its best answer without the reasoning it would have
written, and the answer is measured. **Extension** strips the end-of-thinking
marker, appends a wait token, and lets the model continue thinking; doing that
up to m times extends the budget beyond what the model chose for itself. The
two directions are different interventions on the same trace: truncation tests
how much the model needs to answer; extension tests whether the model can do
better with more time than it took.

The truncation curve is the section's effort frontier in miniature. At B small
the forced answer is often wrong because the model has not reached the answer;
at B equal to the model's natural length the forced answer equals the model's
own; and beyond that, accuracy is flat because the model has already finished.
The curve is measured on committed thinking traces of Qwen3-1.7B (`lm-tts-budget-v1`) with B
in {256, 512, 1024, 2048, 4096} and m in {0, 1, 2, 4}; the traces are up to
6,144 thinking tokens, with offsets, so a truncation at B is a prefix cut of a
stored trace and needs no regeneration for the truncation arm. The
forced-answer completions for each B and each m are the committed records; the
notebook replays them and charges the tokens.

Three failure modes are part of the budget-forcing record. **Empty forced
answers**: a truncated trace followed by an immediate forced answer can
produce no answer at all, because the model's next token after the marker is
not an answer; these count as wrong and are reported separately from wrong
answers. **Extension loops**: an extended trace can fall into repeated n-gram
loops — the model repeats a phrase rather than reasoning — and the loop rate
is counted by an n-gram detector and reported with the flip rate. **Extension
without training**: a model that was not trained with a wait token may not
respond to the extension at all; the extra tokens then change the answer
distribution without improving it, and a null result is reported rather than
hidden. The exercise's flip-rate analysis counts the answers that change from
right to wrong and back under extension: a positive flip rate is extension
helping, a negative one hurting.

The **statistical** design of the budget sweep is a paired comparison on the
same traces: for each B the forced answer is compared with the model's own
answer at its natural budget on the same problem, and the difference is paired
by problem. The claims that survive the noise are stated with the paired
interval per item and the three-seed spread where the seed applies; the budget
sweep's trace source is a committed pool, so the seed dimension is the pool's
own seeds, not a new generation per B. The section's sweeps also report
accuracy per difficulty stratum, because the truncation curve is flat on easy
problems and steep on hard ones: on the easy stratum the forced answer at B =
256 equals the natural answer; on the hard stratum the gap is the measure of
what the trace buys.

Budget forcing is also the **comparison arm** for the length-penalized
training. The truncated baseline is the policy's own answers with the budget
forced to B (via `d2l.budget_force` at B in {64, ..., 1024}); the penalized arm is the policy
trained to stop earlier. They answer different questions — the truncation is
inference-time and changes no weights; the penalty is training-time and
changes the policy — and the notebook plots both against tokens on the same
frontier, with the strata as panels, so the reader can see whether the learned
stopping point beats the forced one at the same budget.

### Effort Levels and API Mechanics <a id="seq-effort-api" name="seq-effort-api"></a>

The deployed effort dial is an API field, and its mechanics differ across
providers in ways the notebook has to handle. DeepSeek-V4.1-Flash takes a `reasoning`
field: a named level or a reasoning-token budget, and its release encodes
effort numerically in the prompt. gpt-oss sets one of three levels in the
system prompt. Qwen3.8 exposes `reasoning_effort` with `preserve_thinking`, which keeps earlier reasoning
across turns — a multi-turn setting the single problem sweeps here do not
exercise. The notebook's effort dial runs through the `d2l.ChatAPI` of [Section 18.7](02_pretrained.md#sec_lm_api), whose effort
cell reports tokens and latency only; the accuracy against effort is the
section's measurement.

The **token accounting** is subtle because reasoning tokens sit inside the
API's completion tokens and inside `max_tokens`. A trace cut by the cap is a missing
answer: the API returns a truncated completion with no final answer, and the
notebook counts it separately from a wrong answer. The reasoning tokens are
read from the `usage` field and recorded per item; the answer tokens are the
remainder. The section's T1 arm is about 4,500 calls at effort settings low,
medium and high on `chain` unseen and harder (500 each) and MATH-500 (public), `max_tokens`
16,384, recorded once and replayed at T0 from `lm-effort-api-v1`. A replayed row is a stored
response; the analysis is CPU work.

The **latency** through an API includes queueing and batching on the
provider's side. The notebook reports latency but does not fit it: the cost
axis is tokens, and latency is reported beside it in the wall-clock table with
the provider and served model per response. The **served id and provider** are
recorded for every response because a router can silently substitute a model;
the pinned model is recorded with the served id, and if the release's numeric
effort does not pass through the router, the levels low, medium and high are
used instead. That substitution is a documented fallback, not an error: the
notebook's effort rows are the levels the provider actually serves.

**Reproducibility** of an API sweep has three sources the notebook controls:
the stored responses (the replay), the prompt and sampling settings (fixed per
arm and recorded with the pool), and the routing (pinned model and one
provider). A provider-side change of the served model between recording and
replay is visible in the served id; the replayed analysis uses the stored
response regardless, so the tables are reproducible even if the service
changes. The paid-call budget is recorded in the notebook's "Paid API calls"
section, and the T1 arm's cost is the cost of the recorded calls; a reader who
cannot pay runs T0 on the committed responses.

### Allocation Theory in Detail <a id="seq-alloc-math" name="seq-alloc-math"></a>

The adaptive-allocation problem is a small concave resource-allocation problem
and its solution is the section's greedy rule. Allocate n_i samples to problem
i, with total budget sum_i n_i = B, to maximize expected coverage sum_i [1 −
(1 − p_i)^{n_i}]. The i-th problem's n-th sample has marginal gain p_i(1 −
p_i)^n, which is decreasing in n: the gain of a sample decays geometrically at
the problem's failure rate. A separable objective with decreasing marginals is
discrete-concave, and the greedy rule — at each step give the next sample to
the problem with the largest marginal gain — is optimal by the standard
exchange argument: if an allocation differs from the greedy one, swapping a
sample from a problem with a smaller marginal to one with a larger marginal
improves the objective, so the greedy allocation is the unique optimum up to
ties.

The continuous relaxation makes the threshold explicit. The Lagrangian of
sum_i [1 − (1−p_i)^{n_i}] with budget multiplier λ sets each marginal gain
equal to λ: p_i(1 − p_i)^{n_i} = λ, so the funded problems are those with p_i
≥ λ and

$$n\_i = \frac{\ln(\lambda/p\_i)}{\ln(1 - p\_i)}.$$

The formula is the water-filling solution: larger budget to the problems with
the larger marginal gain, none to the problems whose p_i is below the
threshold, and the threshold λ chosen so that the n_i sum to B. A uniform
budget n_i = B/m equalizes the n_i but not the marginals; it is optimal only
when the p_i are equal, where the symmetric allocation is the symmetric
solution. The convexity of the coverage in the p_i — the function 1 − (1−p)^n
has a positive second derivative in p — is why a plan built on the mean p is
optimistic: with a fixed budget, spreading across problems of different p
beats a uniform allocation only if the allocation follows the marginal.

The four-problem toy checks the greedy rule against exhaustive search. With p
= (0.05, 0.2, 0.5, 0.8) and a budget of 10 samples, the exhaustive search over
all allocations sums to 10 and the greedy heap agree to $10^{-12}$; the greedy
sequence spends first on the 0.8 problem, then on the 0.5, then on the 0.2,
and reaches the smallest p only when the others' marginals fall below it. In
the 300-problem simulation with p_i drawn from Beta(0.5, 1) and a budget of
600, the greedy coverage is 0.532 against 0.474 for two samples each; the
seeded numbers are to be re-measured on the committed pools. The simulation is
the toy the section draws with the oracle dashed and labelled "needs
correctness, not deployable": the greedy allocation uses the true p_i, which a
deployment does not have.

In practice p_i is unknown and the rule uses a **difficulty signal** from the
pilot: agreement among four pilot samples, or their mean ORM score. The policy
is fitted on the 500-problem validation split — the signal is the feature, the
realised success of the pilot samples is the training target of the
per-problem rate — then frozen and evaluated once on the 500-problem test
split. The pilot tokens that compute the signal are charged to every problem,
because a deployment pays them; the pilot's cost is part of the budget, not an
overhead the analysis ignores. The signal is noisy at four pilot samples,
which is why the policy is fitted on the validation split rather than derived
from a single estimate.

The **estimation error** of the signal has two consequences: the p_i ordering
the policy uses is not the true ordering, and the greedy's advantage over a
uniform allocation shrinks with the noise. The notebook reports the fitted
policy's cost-accuracy point against the best fixed configuration at the same
average cost, so the reader sees how much of the oracle's gain the signal
keeps. The `difficulty` field of `d2l.make_problems` is an oracle-like signal — it is the generator's
difficulty parameter — and it is reported but never selected by the fit: using
it would be using the answer.

The **knapsack's boundary** has one more case the exercise names. If a
problem's p_i is near zero, its marginal gain stays below the threshold for
any affordable n_i and it receives no samples; if p_i is near one, its first
sample already has marginal near one and it is funded first. This is why a
small budget funds the easiest problems first and why nothing goes to a
problem whose p_i is near zero. The continuous threshold λ makes that
statement quantitative: the funded set is $\\{i : p\_i \ge \lambda\\}$ and the budget decides λ.

### Policy Fitting, Freezing and the Null Test <a id="seq-policy-fitting" name="seq-policy-fitting"></a>

The allocation policy is the section's one trained object at inference time,
and the notebook treats it with the same discipline as a model: fit on
validation, freeze, evaluate once, and test the null. The **features** are the
pilot's difficulty signals: agreement among the four pilot samples (the class
of the modal pilot answer and the fraction agreeing with it) and the mean ORM
score of the pilot responses. Both are computed from the pilot tokens, which
are charged to every problem; the policy's budget is the remaining samples
after the pilot is paid for, not the nominal total.

The **fit** uses the 500-problem validation split: for each problem the pilot
feature predicts the per-problem success rate p_i (the target is the
validation samples' success fraction), and the greedy rule of Section 26.6 is
applied with the predicted p_i to produce an allocation. The policy is
represented by `d2l.AllocationPolicy`, which becomes immutable after `freeze()`, serializes with `to_json` and
`from_json`, and records the validation split's digest. `d2l.fit_allocation` asserts that no test id is
in the validation data — a test id leaking into the validation split would let
the policy fit the test set — and `d2l.evaluate_policy` raises on a second evaluation unless
`force_reuse=True`, in which case it logs the reuse. These guards are the section's answer to
the quiet version of test-set reuse: evaluating several variants on the test
split and reporting the best one. The notebook instead uses repeated
validation splits — five — and reports the sign agreement across them.

The **null test** is a shuffled-label control. Fitting the policy on shuffled
validation labels destroys the signal; such a policy must be no better than
the best fixed configuration in at least 90 percent of 50 seeds. If the
shuffled-label policy beat the best fixed configuration in more than 10
percent of the seeds, the pipeline would be reporting noise as signal, and the
null test would fail. The best fixed configuration is the best uniform budget
per stratum chosen on validation; the comparison is at the same average cost.

The **oracle-like difficulty field** of `d2l.make_problems` — the generator's own difficulty
parameter — is reported in the diagnostics but never selected by the fit: a
feature that is the answer would make the policy look good for a reason a
deployment cannot reproduce. The notebook's claim is the fitted policy's
cost-accuracy point against the best fixed configuration at the same average
cost on the test split, evaluated once per frozen policy, with the five
validation splits' sign agreement reported; the oracle's allocation is drawn
separately as the dashed "needs correctness, not deployable" line.

### Vote-Lead Stopping in Detail <a id="seq-vote-lead" name="seq-vote-lead"></a>

The vote-lead rule is the sequential form of the majority vote: sample until
one answer class leads the runner-up by a fixed margin L, then stop and return
the leader. In the binary case with p the leader's per-sample probability and
q = 1 − p the runner-up's, the lead is a random walk from 0 with steps +1
(probability p) and −1 (probability q), and the rule stops when it reaches +L
or −L. The probability that the leader wins — the walk reaches +L before −L —
is the gambler's-ruin probability

$$P\_+ = \frac{p^L}{p^L + q^L},$$

and the probability that the runner-up wins, the rule's error, is $q^L/(p^L + q^L)$. At p =
0.8, q = 0.2 and L = 3 the error is 0.008/(0.512 + 0.008) = 0.0154, the text's
value. The formula's two limits are the useful readings: as L grows the error
falls geometrically at the likelihood ratio q/p, and as p approaches 1/2 the
error approaches 1/2 for every L — the vote-lead rule cannot manufacture a
decision where the classes are equally likely, it only decides faster when
they are not.

The **expected stopping time** is the gambler's-ruin duration. Starting at 0
with boundaries ±L, the walk's expected number of steps to absorption is

$$E[T] = \frac{1}{q - p}\left[L - 2L \frac{1 - (q/p)^L}{1 - (q/p)^{2L}}\right],$$

which at p = 0.8, q = 0.2, L = 3 evaluates to 4.85 samples, the text's
average. With a third outcome (other answers) of probability s = 1 − p − q,
the stays do not change which boundary is hit — they only slow the walk — so
the error probability keeps its formula with the effective p' = p/(p + q), q'
= q/(p + q), and the expected time is divided by (p + q). The exercise's case
p_A = 0.7, p_B = 0.2, L = 2: the error is 0.04/(0.49 + 0.04) = 0.0755 and the
expected stopping time, with the stay factor 0.9, is 3.40 samples. The two
numbers show the trade the rule offers: a smaller margin decides faster but
errs more often; a larger margin is more accurate and slower.

The rule is the **sequential counterpart** of the parallel majority of [Section 26.5](#sec_lm_parallel_tts):
the majority fixes N and votes at the end; the vote-lead stops when the
evidence reaches a boundary. Its expected cost under the model is the E[T]
above; its error probability is the boundary crossing. Its disadvantage is
that the stopping rule is itself a selection: stopping early when the lead is
large drains the sample of hard problems (the ones that need more samples),
and a deployed rule conditions on the running counts, which the analysis of
the fixed-N majority does not. The notebook's `d2l.vote_lead_stop` implements the rule on the
committed pools, and the exercise's derivation is the boundary-crossing
calculation above.

### Measuring Overthinking <a id="seq-overthinking-detail" name="seq-overthinking-detail"></a>

**Overthinking** is the share of a trace that is spent after the answer was
already determined. The section measures it with two statistics. The
**first-correct-position** is the position in the trace at which the answer
first becomes correct — the earliest prefix of the trace whose extracted
answer is correct — expressed as a token index or as a fraction of the length.
The **tail fraction** is the share of the trace after that position, 1 minus
the ratio of the first-correct-position to the total length; a trace whose
answer is determined at its last token has tail fraction 0, and a trace that
gives the answer early and then keeps reasoning has a large tail fraction. `d2l.first_correct_position`
and `d2l.overthinking_stats` compute both from a trace and its gold answer.

The **segmentation** matters. For the `chain` family the trace is a sequence of
`Step k:` lines and the hand test fixes the segmentation: the position is the end of
the step whose answer is first correct, and the section's worked example shows
the `chain` trace with its first-correct line marked. For free-form math the
position depends on the extractor: the first prefix containing a parseable
final answer is a different token index for a regex extractor than for a
boxed-answer extractor. The notebook reports the extractor agreement on 20
traces — the number of traces on which the two extractors'
first-correct-positions agree — and states that the position is extractor- and
segmentation-dependent. A statistic that flips with the extractor is a
diagnostic, not a label; the notebook uses it as a diagnostic.

The **population reading** is the distribution of the tail fraction by
difficulty stratum: easy problems have their answer early and then a long
tail; hard problems find the answer late or not at all. The section reports
the mean tail fraction and the mean tail length per stratum, and the
correlation of the tail fraction with the total length. A trace that spends
half its tokens after the answer is the "abandoned tail" the length penalty
prices; a trace whose answer is only at the end is the "late answer" that the
penalty should not punish. The two are separated by whether the answer was
determined early — the first-correct-position is the separator.

A **guard** matters for the statistic's use: the first-correct-position needs
the gold answer, so it can be computed on benchmarks with labels but not on a
deployed problem. The exercise's "overthinking from the trace alone" asks for
a detector that does not use the gold answer — for example a repeated
solution-round detector or a confidence-change detector — and reports its
precision and recall against the gold-label statistic. The honest reading is
that the statistic measures the phenomenon on labelled data, and a deployed
detector would be a different, weaker instrument.

The **strata weights** are fixed across arms: accuracy on fixed-weight strata
with non-attempts counted as failures, so a policy that shortens the trace by
cutting off the hard problems cannot win by skipping them. A trace that
terminates without an answer is a non-attempt and counts as wrong; the
notebook's stratum tables carry the non-attempt count beside the accuracy.

### Length-Penalty Reward Design in Detail <a id="seq-length-reward-math" name="seq-length-reward-math"></a>

The length penalty is a reward term that prices tokens at a fixed exchange
rate μ: the reward of a correct answer becomes $1 - \mu l$, with l the answer's length
in tokens, and the question is what to do with wrong answers and how to choose
μ. The section's answer is the frontier: μ is the slope of the accuracy-tokens
frontier, a product decision, so the deliverable is the frontier over μ and
not a single weight.

The **gating** question is the first design choice. A linear penalty on all
answers — correct or wrong — makes a short wrong answer cost less than a long
wrong answer and can be exploited: the policy can learn to answer briefly and
wrongly to avoid the penalty. The shipped schemes therefore gate the penalty
by correctness (`scheme='kimi'` and `scheme='correct_only'` in `d2l.length_reward`): the penalty applies to the correct
answers, and wrong answers are not rewarded for being short. The paper's
example is the check: group lengths 100, 200, 300 receive rewards 0.5, 0 and
−0.5 for correct answers and 0, 0 and −0.5 for wrong ones, so the correct row
is linear with slope 1/200 per token and the wrong row is flat until the
length passes the free allowance 1/μ = 200 tokens and then falls with the same
slope. The notebook reproduces the example and checks that `d2l.length_reward` is
permutation-invariant: the reward of an answer depends on its length and
correctness, not on its position in the group.

The **group guard** is the second design choice. With group-relative
advantages, a group whose lengths are all identical has zero length variance,
so the length term contributes nothing to any advantage; the guard sets the
reward to 0.5 for all members of such a group, which gives every member the
same advantage 0 and makes the degenerate group carry no signal. Without the
guard a degenerate group could still move the mean and inflate the length
term's effect in other groups.

The **KL reading** is the third. The KL-regularized optimum of [Eq. 15.3.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_objective) and [Eq. 15.3.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_optimum)
with a length penalty tilts the policy by $e^{-\mu l/\beta}$ beside the reward tilt: the
length term acts as a multiplier on length, exactly the dual variable of the
constrained problem of [Section 35.6](32_chapter_mdl-optimization-06-constrained-optimization.md#sec_mdl-constrained-optimization-duality). The reading says what μ is: the price of a token
in reward units, and β converts it to a change in log-probability per token. A
large μ is a strong preference for short answers; the constrained form chooses
μ so that the average length meets a target.

The **abandoned-difficulty** case makes the trade concrete. Model a problem's
accuracy as a function of the length it is allowed, $a\_\tau(l) = 1 - e^{-l/\tau}$, with τ the difficulty
scale: easy problems (small τ) reach high accuracy quickly; hard problems
(large τ) need long traces. Maximizing $a\_\tau(l) - \mu l$ gives the first-order condition
$e^{-l/\tau}/\tau = \mu$, so $l^\star = \tau \ln(1/(\mu\tau))$ when $\mu\tau \lt 1$ and 0 otherwise. The trace is abandoned when μτ ≥ 1, that
is when τ ≥ 1/μ: at μ = 0.004 the threshold is τ = 250. The longest trace any
problem gets is the maximum of l* over τ, at τ = 1/(eμ), giving $l^\star = 1/(e\mu) \approx 92$ tokens.
The table's four cases: τ = 10, 30, 100, 300 with μ = 0.004 give l* = 32, 64,
92 and 0, and accuracies 1 − μτ = 0.96, 0.88, 0.60 and 0 — the text's 0.959,
0.882, 0.601 and 0 to rounding. The example is the argument against a single
penalty weight applied to a mixed-difficulty distribution: at μ = 0.004 the τ
= 300 problems are abandoned entirely, which is the frontier's statement that
the penalty trades easy accuracy for hard coverage.

The **measurement choices** finish the design. Length is measured in tokens,
never characters — a token count is the unit the FLOP accounting uses and the
one the API reports. Accuracy is reported on fixed-weight strata with
non-attempts counted as failures. The extra training steps are controlled by a
continued baseline: the penalized arm's continuation is compared with the same
number of steps without the penalty, so a gain cannot be the extra steps. The
baseline checkpoint of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) may already be short; if so the gain is small and
the notebook says so, or the editor adds the SFT-then-RL checkpoint of [Section 26.3](#sec_lm_reasoning_training) as
a second baseline. The warning that a length reward on wrong answers is the
reward-hacking loophole of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#subsec_rl_sequences_hacking) is why the gating exists.

### The Size Ladder, FLOPs and Amortization <a id="seq-ladder-detail" name="seq-ladder-detail"></a>

The second frontier compares many samples from a small model with one answer
from a larger one. Its two axes are equal FLOPs and equal wall-clock, and the
reason they differ is the decode's memory-boundness: a decode step reads the
weights and the KV cache and produces one token, so the time per token is set
by the bytes moved at the GPU's bandwidth rather than by the arithmetic of [Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)
and the roofline of [Section 13.1](19_chapter_computational-performance.md#sec_perf_model). FLOP-matched is therefore not time-matched: a small
model's many samples can be FLOP-equal to a large model's single answer and
much slower in wall-clock (a small model's per-token read is smaller, so it
may also be faster per token), and the ordering can flip between the two axes.

The **FLOP accounting** is the ledger's: a sample of length L from a model
with $N\_{\text{ne}}$ non-embedding parameters costs about $2N\_{\text{ne}}L$ FLOPs per token; N samples
cost $2N\_{\text{ne}}LN$. The **amortization** question is separate: if a training
intervention costs $C\_{\text{train}}$ FLOPs and saves Δl tokens per query, the break-even
number of queries is

$$Q^\star = \frac{C\_{\text{train}}}{2N\_{\text{ne}}\Delta l}.$$

At $C\_{\text{train}} = 10^{17}$, $N\_{\text{ne}} = 1.4 \times 10^{9}$ and Δl = 300 tokens, $Q^\star = 10^{17}/(2 \times 1.4 \times 10^9 \times 300)$ = $1.19 \times 10^5$ queries. The number is arithmetic,
not data: it says how many queries amortize the training, and whether the
deployment reaches that many is a separate question. The notebook reports the
break-even so that a training investment can be compared with an
inference-time one on the same footing.

The **ladder** runs from 0.6B to 8B on the clean splits, with the 8B pool
extension optional and the fallback dropping 8B and using 4B as the larger
model. `d2l.match_budget` matches budgets within 2 percent on the two axes; `d2l.stratified_frontier` builds the
panels by strata; `d2l.pareto_front` marks dominated points hollow. The latter is the base on
which [Section 27.5](11_agents.md#sec_lm_agent_eval) builds `d2l.agent_pareto`. The stratum where the ordering flips between the two
axes is the exercise's report: it is the place where FLOP-matched and
time-matched disagree, and the section's claim is that the disagreement exists
and is visible on the committed pools.

A **caveat** is the cache and batching. Batching N samples shares the weight
read, so the small model's many samples may run nearly as fast as one sample
until the batch is full; the wall-clock table reports N = 1, 4 and 16 and the
tokens-per-second table of the generation paths (`tab_lm_seq_speed`) is the measurement. The
ladder's conclusion is accordingly conditional on the batching: a single
stream with no batching would slow the many-sample arm, and a batched server
would speed it up. The notebook reports the batch configuration with the
table.

### Evaluation Protocol and Statistics for the Effort Dial <a id="seq-eval-protocol" name="seq-eval-protocol"></a>

The section's two arms are different models and the protocol keeps them apart.
The **T1 arm** is the effort dial: DeepSeek-V4.1-Flash-1017 through `d2l.ChatAPI` at
three effort settings on `chain` unseen and harder (500 each) and MATH-500
(public), with reasoning tokens, latency and correctness per item, recorded
once (about 4,500 calls, `max_tokens` 16,384) and replayed at T0 from `lm-effort-api-v1`. The pinned
model and one provider are recorded with the served id and provider per
response; if the release's numeric effort does not pass through the router,
low, medium and high are used. The **budget sweep** uses the committed
thinking traces of Qwen3-1.7B (`lm-tts-budget-v1`): traces up to 6,144 thinking tokens with
offsets, and forced-answer completions at B in {256, 512, 1024, 2048, 4096}
and m in {0, 1, 2, 4} extensions. The **allocation policy** is fitted on the
500-problem validation split and evaluated once on the 500-problem test split
(`lm-alloc-policy-v1`, frozen), and a live budget-forcing demonstration runs on 20 problems.
`tab_lm_seq_policy` reports the frozen policy and `tab_lm_seq_speed` the tokens-per-second table of the
generation paths.

The **dial and the T2 arm are different models**, so their frontiers are
compared stratum by stratum and never read as one model's curve. The **T2
arm** is a length-penalized continuation of the GRPO checkpoint of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) (`lm-grpo-qwen3-1p7b-base`)
with `d2l.length_reward(scheme='kimi')` for S steps, with S set from the ledger of that section so that one
arm costs a stated fraction of that training's FLOPs. It is compared with a
control continued for the same S steps without the penalty and with the
truncated baseline produced by `d2l.budget_force` at B in {64, ..., 1024}. A shortest-of-8
SFT arm and a concision self-distillation arm (the teacher is the same weights
under `d2l.concise_prompt`, through the `d2l.OnPolicyDistiller` of [Section 26.2](#sec_lm_onpolicy_distillation)) are optional second measurements on
committed logs.

The **checks** are the allocation, vote-lead and length-penalty cells of the
derivations above: `d2l.budget_force` on a stub engine emitting exactly B thinking tokens
when bound and at most B with two wait insertions; `d2l.length_reward` reproducing the paper's
example and permutation-invariant; the shuffled-label null test; and `d2l.match_budget`
within 2 percent. The **claims** that survive the noise are three: tokens rise
with effort on every item while accuracy rises on hard items only, with paired
intervals per item; the fitted policy beats the best fixed configuration at
the same average cost on the test split, evaluated once per frozen policy,
with five repeated validation splits reporting sign agreement; and for the T2
arm the penalized frontier dominates the truncated baseline on the easy and
medium strata and loses on the harder stratum, stated only if the
matched-budget paired interval excludes zero and the T2 difference exceeds
twice the T1 seed spread. `tab_lm_effic_summary` reports that matched-budget comparison.

The **T1 reduction** for the T2 arm (`scale='t1'`) is the Qwen3-0.6B GRPO checkpoint
(`lm-grpo-qwen3-0p6b`) with a LoRA continuation of 30 steps, 100 problems per stratum and three
seeds, the yardstick for the T2 single seed; the plots are rebuilt from the
committed T2 logs (`lm-effic-logs-v1`). The **reused pieces** are `d2l.load_tts_pool`, `d2l.answer_classes`, `d2l.majority_vote` and `d2l.accuracy_vs_cost` from
[Section 26.5](#sec_lm_parallel_tts), `d2l.ProcessScorer` scores from [Section 26.4](#sec_lm_verifiers), `d2l.behavior_stats`, `d2l.eval_families` and `d2l.compute_matched_grid` from [Section 26.3](#sec_lm_reasoning_training), `d2l.grpo_train` and `d2l.verify_math` from
[Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr), `d2l.OnPolicyDistiller` from [Section 26.2](#sec_lm_onpolicy_distillation), `d2l.Benchmark` for tokens per second, `d2l.ChatAPI` and `d2l.chat_batch` from [Section 18.7](02_pretrained.md#sec_lm_api), and
`d2l.paired_bootstrap`; the GRPO reward closure passes `group_ids` derived from prompt-major order
(`idx // cfg.K`).

### Worked Cases: Allocation, Vote-Lead and Length by Numbers <a id="seq-worked" name="seq-worked"></a>

The section's arithmetic fits in a few small tables. **The greedy allocation
on the four problems.** With p = (0.05, 0.2, 0.5, 0.8) the marginal gains of
the successive samples are: for 0.8, 0.8, 0.16, 0.032 and then under 0.01; for
0.5, 0.5, 0.25, 0.125, 0.0625 and 0.03125; for 0.2, 0.2, 0.16, 0.128, 0.1024
and 0.08192; for 0.05, 0.05, 0.0475 and 0.0451. The greedy order over a budget
of 10 samples picks the ten largest marginals: 0.8, 0.5, 0.25, 0.2, the two
0.16s, 0.128, 0.125, 0.1024 and 0.08192, which gives the allocation (0, 5, 3,
2): two samples to the 0.8 problem, three to the 0.5, five to the 0.2 and none
to the 0.05. The coverage is 0 + 0.6723 + 0.875 + 0.96 = 2.5073, against
2.3533 for 2.5 samples to each (the uniform relaxation); the 0.05 problem
receives nothing because its first sample's marginal 0.05 is below the ten
selected marginals. The exhaustive search over all allocations that sum to 10
agrees with the heap, and the heap equals the greedy rule to $10^{-12}$; the tie
between the two 0.16 marginals is broken by problem index and does not change
the coverage.

**The Beta simulation.** With 300 problems whose p_i are drawn from Beta(0.5,
1) and a budget of 600 samples, the greedy coverage is 0.532 against 0.474 for
two samples each. The numbers are seeded and to be re-measured on the
committed pools; their role is to show the size of the oracle's gain over a
uniform split when the p_i are spread over a Beta shape with heavy mass near
zero. The 0.05 problem in the toy is the phenomenon in one problem: the heavy
tail near zero gets no budget under a greedy rule and little under a uniform
one.

**The vote-lead numbers.** At p = 0.8, q = 0.2 and L = 3, the error
probability is 0.008/(0.512 + 0.008) = 0.0154 and the expected stopping time
is 4.85 samples. At p = 0.7, q = 0.2 and L = 2, the error is 0.04/(0.49 +
0.04) = 0.0755, and the expected stopping time with the 0.9 the stay factor is
3.40 samples: the boundary calculation without stays gives 3.056, divided by p
+ q = 0.9 gives 3.396. A smaller margin decides about one and a half samples
sooner and errs about five times more often; the comparison is the rule's own
frontier.

**The length cases.** With μ = 0.004 the four difficulty scales of the table
behave as

| τ | μτ | l* | accuracy |
|---|---|---|---|
| 10 | 0.04 | 32 | 0.959 |
| 30 | 0.12 | 64 | 0.882 |
| 100 | 0.40 | 92 | 0.601 |
| 300 | 1.20 | 0 | 0 |

where l* = τ ln(1/(μτ)) for μτ < 1 and 0 otherwise, and the accuracy is $a\_\tau(l^\star) = 1 - \mu\tau$.
The threshold τ = 1/μ = 250 is where the accuracy falls to zero; the largest
l* over τ is 1/(eμ) = 92 at τ = 1/(eμ). The arithmetic behind the table: at τ
= 10, ln(1/0.04) = 3.22 so l* = 32; at τ = 100, ln(2.5) = 0.916 so l* = 92; at
τ = 300 the product μτ exceeds 1 and the problem is abandoned.

**The amortization and FLOP numbers.** The break-even count is $Q^\star = 10^{17}/(2 \times 1.4 \times 10^9 \times 300)$ = $1.19 \times 10^5$
queries. The FLOP ratio of a 4B to a 0.6B sample at equal length is 6.67, and
of an 8B to a 0.6B sample 13.3. The reward example: lengths 100, 200, 300 with
μ = 1/200 give the correct row 0.5, 0, −0.5 and the wrong row 0, 0, −0.5.

### Related Methods and Contrasts <a id="seq-relations" name="seq-relations"></a>

The sequential and adaptive budget is one of several test-time knobs, and the
section's curves are best read against the alternatives.

**Against parallel sampling.** [Section 26.5](#sec_lm_parallel_tts) fixes the number of samples N and votes at
the end; the sequential arm fixes a stopping rule and lets the number of
samples (or the length of one trace) follow it. The vote-lead rule of this
section is the sequential form of the majority vote: it stops when a lead
reaches a boundary instead of sampling a fixed N. The two frontiers meet on
the same token axis; the parallel arm's Beta correlation and the sequential
arm's stopping rule answer different questions — the parallel one averages
errors, the sequential one spends by difficulty.

**Against RL on length.** The length penalty is a reward term inside a GRPO
continuation of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr); the budget forcing is an inference-time truncation. The
two are the training and inference faces of the same dial: the penalty changes
the policy's stopping point, the forcing changes the budget given to an
unchanged policy. The section's T2 arm compares them on the same frontier.

**Against prompt instructions.** "Answer concisely" is a prompt-level effort
dial, cheap to apply and uncontrolled; the API's effort field is a model-card
setting; budget forcing is a hard budget. The section uses the effort field
and budget forcing because they are measurable, and leaves the prompt-level
instruction to the concision self-distillation arm, where the concise prompt
is a teacher prompt for the same weights.

**Against constrained optimization.** The choice of μ is a Lagrangian
multiplier: minimizing length at a fixed accuracy is a constrained problem and
μ is its dual variable, the multiplier of [Section 35.6](32_chapter_mdl-optimization-06-constrained-optimization.md#sec_mdl-constrained-optimization-duality). The frontier is the primal-dual
picture: the slope of the accuracy-tokens frontier is the multiplier.

**Against agents.** The interleaved thinking of [Section 27.3](11_agents.md#sec_lm_agent_loops) puts a tool call in the
middle of a trace: the trace is not only reasoning tokens but also tool
observations, and the effort dial then prices both. The budget forcing here
assumes a self-contained thinking block; the agent setting adds observation
tokens the stopping rule cannot truncate.

### Limits of the Evidence <a id="seq-limits" name="seq-limits"></a>

The section's claims are bounded by the models and the recording the notebook
has. The **API arm** is one model family (DeepSeek-V4.1-Flash-1017) through
one provider at three settings, recorded once; latency is reported but not
fitted because it includes queueing; the served id and provider are recorded
per response, but a changed deployment behind the same name is visible only in
the served id. The **budget sweep** is one trace source (Qwen3-1.7B), with B
up to 4096 and m up to 4; a different model's thinking trace may respond
differently to truncation and extension.

The **allocation policy** is fitted on the 500-problem validation split and
evaluated once on the 500-problem test split. Its gain over the best fixed
configuration is the claim at the same average cost; the policy's features are
noisy pilot signals, the pilot tokens are charged, and the oracle allocation
uses the true p_i, which a deployment does not have. The null test is over 50
seeds, and the repeated validation splits are five; a different split would
give a different sign agreement. The **vote-lead** analysis is exact in the
binary model and simulated for more classes; the multi-class stopping rule is
a simulation, not a closed form.

The **T2 arm** is a single-seed training run at full scale; the T1 reduction
(Qwen3-0.6B, 30 steps, three seeds) is the yardstick, and the difference is
claimed only if it exceeds twice the T1 seed spread. The matched-budget
comparison is the contract: the penalized arm and the truncated baseline are
compared at matched budgets within 2 percent of each other, with the paired
interval excluding zero. The **strata** are fixed-weight with non-attempts
counted as failures; a policy that truncates hard problems cannot win by
skipping them.

The **overthinking statistics** depend on the extractor and the segmentation;
the extractor agreement on 20 traces is reported, and the position is a
diagnostic. The **size ladder**'s 8B extension is optional and may fall back
to 4B; the wall-clock comparison depends on batching, and the tokens-per-
second table is the measurement. The two arms are different models and their
frontiers are compared stratum by stratum, never as one model's curve.

### Open Questions: Sequential and Adaptive Test-Time Compute <a id="seq-open" name="seq-open"></a>

The section's evidence leaves several questions open, and each has a precise
obstacle in the notebook's design.

The first is **online allocation**. The notebook's policy is fitted on
validation and frozen; a deployment would update the per-problem difficulty
estimate as samples arrive. The running counts give a posterior for p_i that
the allocation could use, and the sequential stopping rule is the natural
relative. Whether an online policy beats the frozen one, and how much of the
oracle's gain it keeps, is unmeasured here; the pilot's four samples are a
point estimate, not a posterior.

The second is **better difficulty signals**. The notebook uses pilot agreement
and the mean ORM score; a learned confidence head, a self-critique, or an
ensemble of small models are alternatives. The obstacle is the cost of the
signal: a signal that costs a full forward pass is a sample by another name.
The section's accounting charges pilot tokens to every problem for exactly
this reason.

The third is **stopping rules beyond the vote lead**. The vote-lead rule is a
boundary crossing on the class counts; a sequential probability ratio test on
the likelihood ratio of the two leading classes would be the statistically
optimal version, and a rule that also stops when the lead is unlikely to
appear within the budget would combine the boundary with the budget. The
theory of sequential tests gives the error-rate guarantee; the section's
binary calculation is the first step, not the last.

The fourth is **the overthinking detector without the gold answer**. The
statistic is defined by the first-correct-position, which needs the gold
answer; a deployed detector must use the trace alone. Candidate signals are
repeated solution rounds, the collapse of the model's confidence, and the
agreement of the extracted answer with an earlier prefix. Their precision and
recall against the gold statistic would tell a deployment whether it can
detect overthinking in the wild.

The fifth is **the interaction with training**. The length penalty changes the
policy; the allocation and the stopping rules change the inference budget.
Whether a policy trained to be concise is also easier to stop, and whether the
penalty's frontier composes with the allocation's frontier, are open. The
section's two arms are compared on the same frontier but not combined.

The sixth is **the cross-model transfer**. The effort dial is one model
family; the budget sweep is one trace source. Whether the ordering of effort
levels transfers across families, and whether the truncation curve's shape
does, is not tested by the notebook.

### A Checklist for an Effort-Dial Experiment <a id="seq-checklist" name="seq-checklist"></a>

A reader planning an effort-dial or adaptive-budget experiment can use the
section's protocol as a checklist.

1. **Pin the model and record the served id.** Record the model revision, the
   provider and the served id per response; if the release's numeric effort
   does not pass through the router, record the levels actually served.
2. **Count the tokens inside the API's usage.** Reasoning tokens sit inside
   the completion tokens and inside `max_tokens`; a trace cut by the cap is a missing
   answer and is counted separately from a wrong answer.
3. **Report latency but do not fit it.** The cost axis is tokens; latency
   includes queueing and is reported beside the tokens.
4. **Store the responses and replay.** The API sweep is recorded once (about
   4,500 calls at 16,384 `max_tokens`) and replayed at T0 from the committed file; a
   reader without the budget runs the replay.
5. **Pair the comparisons.** The budget sweep compares the forced answer with
   the model's own answer at its natural budget on the same problem; intervals
   are paired by problem.
6. **Count the failures of budget forcing.** Empty forced answers, n-gram
   loops after extension and extension without training are counted and
   reported separately.
7. **Freeze the allocation policy and evaluate once.** Fit on validation,
   assert no test id is in the validation data, serialize with `to_json`/`from_json`, raise
   on reuse unless `force_reuse=True`, and use repeated validation splits instead of
   re-testing.
8. **Run the null test.** A policy fitted on shuffled validation labels must
   be no better than the best fixed configuration in at least 90 percent of 50
   seeds.
9. **Control the training steps.** The length-penalized arm is compared with a
   control continued for the same S steps without the penalty, and with the
   truncated baseline at matched budgets within 2 percent.
10. **Keep the strata fixed.** Accuracy is reported on fixed-weight strata
    with non-attempts counted as failures; a policy that skips hard problems
    cannot win by skipping them.

### What the Section Establishes <a id="seq-closing" name="seq-closing"></a>

The section's exact content is a small set of statements about a dial and a
budget. The effort dial is budget forcing: truncation forces an answer at B
tokens, extension appends wait tokens up to m times, and the truncation curve
is flat on easy problems and steep on hard ones. The adaptive allocation is a
concave knapsack solved by greedy: the marginal gain p_i(1 − p_i)^n is
decreasing, the continuous solution funds p_i ≥ λ with n_i = ln(λ/p_i)/ln(1 −
p_i), and a uniform budget is optimal only when the p_i are equal. The
vote-lead rule errs with probability q^L/(p^L + q^L) and stops in the
gambler's-ruin time; p = 0.8, q = 0.2 and L = 3 give 0.0154 and 4.85 samples.
The length penalty prices tokens at μ, gated by correctness, tilts the KL
optimum by e^{−μ l/β}, and with accuracy a_τ(l) = 1 − e^{−l/τ} abandons
problems with τ ≥ 1/μ and caps the funded trace at 1/(eμ). The size ladder
compares many small-model samples with one large answer at equal FLOPs and
equal wall-clock, and the break-even query count Q* = C_train/(2 N_ne Δl) is
arithmetic, not data.

Around these the notebook runs the API effort dial, the Qwen3-1.7B budget
sweep, the frozen allocation policy and the length-penalized GRPO continuation
against its control and truncated baselines, with T1 reductions on Qwen3-0.6B
and plots rebuilt from committed logs. The claims are narrow: tokens rise with
effort on every item while accuracy rises on hard items only; the fitted
policy beats the best fixed configuration at the same average cost on the test
split, evaluated once; the penalized frontier dominates the truncated baseline
on easy and medium strata and loses on the harder stratum. The open end is the
online allocation and the better signals — the direction the section names but
does not measure.

The reader who takes one thing from the section should take the dial's two
sides: the effort dial is a budget, and a budget is a frontier only when the
difficulty is known. The section's allocation theory and its policy protocol
are the machinery for using the difficulty; the vote-lead rule and the length
penalty are the machinery for spending the budget without asking. A deployment
that uses both spends its tokens where the marginal gain is largest and stops
where the answer is already determined, which is the frontier the section's
figures draw.

### Notation for This Section <a id="seq-notation" name="seq-notation"></a>

The section's symbols are mostly shared with the neighbouring test-time
sections and one is new. N is the number of samples in the parallel section;
here it names the allocation's sample budget n_i per problem and the total
budget B, with the greedy rule written over n_i and the total over B. The
effort dial's token budget is B in the budget-forcing sense (B in {256, 512,
1024, 2048, 4096} for truncation; B in {64, ..., 1024} for the truncated
baseline), so the same letter names the per-problem budget in the allocation
and the token budget in the forcing; the tables state which one is meant.

The accuracy symbols are p_i for the per-problem success rate (the same p_i as
the Beta model of Section 26.5), p and q for the leading and runner-up class
probabilities in the vote-lead analysis, L for the lead margin, μ for the
exchange rate between accuracy and tokens, l for length in tokens, τ for the
difficulty scale, and λ for the allocation's threshold. The sizes are $N\_{\text{ne}}$ for
the non-embedding parameters, $C\_{\text{train}}$ for the training cost, Δl for the tokens
saved per query and $Q^\star$ for the break-even query count. The effort levels are
named in words (low, medium, high) or by the API's field; the schemes are the
string values `scheme='kimi'` and `scheme='correct_only'` of `d2l.length_reward`.

### An Annotated Example: One Easy and One Hard Problem through the Dial <a id="seq-example" name="seq-example"></a>

The section's opening example is one easy and one hard `chain` problem at the
three effort levels, with token counts and correctness. The illustrative
numbers below follow the pattern the notebook's tables are built to show; they
are a worked example, not committed results, and the committed rows are the
measurement.

| effort | easy tokens | easy correct | hard tokens | hard correct |
|---|---|---|---|---|
| low | 180 | yes | 300 | no |
| medium | 520 | yes | 1,200 | no |
| high | 2,400 | yes | 4,500 | yes |

Reading the table by the section's claims: tokens rise with effort on both
problems — 180 to 520 to 2,400 on the easy one and 300 to 1,200 to 4,500 on
the hard one — while accuracy rises only on the hard one (the easy one is
correct at every level). The easy problem's answer is the same at all three
effort levels; the high-effort trace spends 2,400 tokens to return an answer
the low-effort trace returned in 180. The difference, 2,220 tokens, is the
tail the first-correct-position metric makes visible: the easy trace's answer
is already determined at the low-effort budget, and the rest is overthinking.
The hard problem's answer is determined only at the high-effort budget: the
low and medium traces are not overthinking, they are insufficient reasoning.
The same two statistics separate the two cases — tail fraction high for the
easy problem, first-correct-position late for the hard one.

The **cost reading** is the reason tokens are the axis. The high-effort row
costs about 13 times the low-effort row on the easy problem and 15 times on
the hard one; an accuracy-vs-tokens frontier puts the easy problem's three
points on a horizontal line (same accuracy, more tokens) and the hard
problem's points on a rising line (more accuracy, more tokens). A single
difficulty-blind choice of effort is therefore either too expensive on the
easy problems or too inaccurate on the hard ones, which is the case for
adaptive allocation: spend the budget by difficulty, not uniformly.

The **truncation reading** is the same table read downward. The committed
budget sweep forces answers at B in {256, 512, 1024, 2048, 4096}. A forced
answer at B = 256 on the easy problem would equal the low-effort answer; a
forced answer at B = 256 on the hard problem would be wrong, as the low row is
— the two rows of the table are the two strata of the truncation curve. The
section's strata are exactly this split, drawn as separate panels, so that the
flat easy curve and the steep hard curve are not averaged into one misleading
line.

The **length-penalty reading** completes the picture. The easy problem's
2,400-token high-effort trace is the case a length penalty should shorten: the
reward of the correct answer is $1 - \mu l$, which at μ = 0.004 falls by 9.6 points at
2,400 tokens against the 180-token answer; the model trained with the penalty
learns to stop the easy trace early. The hard problem's 4,500-token trace is
the case the penalty must not shorten to zero: its accuracy $a\_\tau(l)$ needs the long
trace, and the penalty's τ-scale calculation decides whether the long trace
survives. The two problems together are the frontier's two ends, and the
frontier is the deliverable for the reason the table shows: no single μ is
right for both.

A final reading is about **what the table cannot show**. A handful of items is
an illustration; the claims are averages over 500-problem strata with paired
intervals and three seeds. The table's role is to make the direction of the
three effects — tokens, accuracy, tail — visible in one screen; the committed
tables are the evidence.

### Reading the Section's Claims <a id="seq-reading" name="seq-reading"></a>

The section's claims have the same four-field form as the earlier sections: a
comparison, a metric, an interval and a sign test. The **effort claim** is
that tokens rise with effort on every item while accuracy rises on hard items
only, with paired intervals per item. The comparison is within item across
effort levels; the metric is the per-item accuracy and token count; the
interval is paired by item; the direction is that the easy stratum's accuracy
is flat and the hard stratum's rises.

The **policy claim** is that the fitted policy beats the best fixed
configuration at the same average cost on the test split, evaluated once per
frozen policy, with five repeated validation splits reporting sign agreement.
The comparison is against the best uniform budget per stratum chosen on
validation; the metric is the cost-accuracy point; the interval is over the
test problems; the sign test is across the five validation splits and the
shuffled-label null.

The **T2 claim** is that the penalized frontier dominates the truncated
baseline on the easy and medium strata and loses on the harder stratum, stated
only if the matched-budget paired interval excludes zero and the T2 difference
exceeds twice the T1 seed spread. The comparison is at matched budgets within
2 percent; the metric is accuracy against tokens; the interval is paired by
problem; the threshold is the T1 seed spread, the yardstick from the
three-seed reduction.

Two readings are ruled out by the form of the claims. The section does not
claim that a small model's many samples beat a large model's one answer in
general: the size-ladder result is stratified and conditional on FLOPs and
wall-clock, and the two axes can disagree. The section also does not claim
that the effort dial is a universal ordering: the dial and the T2 arm are
different models, compared stratum by stratum, and the API arm is one model
family.

The **negative claims** are part of the record as well: a linear penalty on
wrong answers rewards guessing; the first-correct-position depends on the
extractor; the oracle allocation needs correctness and is not deployable; the
policy trained on shuffled labels must fail the null test; and extension
without training may do nothing. Each has a derivation or a check, so a reader
can disagree with the derivation or the check and know where to look.

The claims' scope note closes the section: the numbers in the committed tables
are the results at the stated strata and seeds; the illustrative table of the
annotated example is a worked example, not a measurement; and the frontier
figures are drawn from the committed logs (`lm-effic-logs-v1`). A reader quoting a number
should quote its stratum, its arm and its seed rule: an accuracy without a
stratum is an average of a flat easy curve and a steep hard one, and a
difference without its interval is not one of the section's claims. The two
frontiers, the allocation toy and the three figure slots are the section's
summary in pictures: accuracy against tokens by stratum, the effort dial's
flat and steep panels, and the greedy allocation with its oracle dashed.

### Difficulty Signals and Their Calibration <a id="seq-signals" name="seq-signals"></a>

The allocation's practical value depends on how well the pilot's difficulty
signal predicts the per-problem success rate p_i, and the signal deserves the
section's numbers. The **pilot agreement** is the fraction of the four pilot
samples that give the modal answer class: with four samples the agreement is
one of 1, 0.75, 0.5, 0.5 or 0.25 depending on the split of the counts. Its
relation to p_i is the majority's relation: if the per-sample accuracy is p
and the answers are binary, agreement of all four has probability $p^4 + (1-p)^4$, and the
agreement is a noisy monotone signal of p. The **mean ORM score** is the other
feature: the average correctness probability the outcome reward model assigns
the pilot responses. Both features are computed from the pilot tokens, and
both are charged.

The **calibration** of the feature to p_i is fitted on the validation split: a
small monotone model — isotonic or logistic — maps the feature to the
predicted p_i, and the fit is checked by the agreement between predicted and
observed validation rates by feature bin. The calibration's error is the
policy's real cost: the greedy allocation uses the predicted p_i, and a
feature that over-rates a problem's p_i misallocates the budget toward it. The
section reports the calibration table with the policy's results; a feature
that is monotone but miscalibrated is a feature the fit can correct, and one
that is not monotone is not.

The **pilot's noise** sets a floor on the signal's quality. Four samples
estimate p_i with standard error $\sqrt{p\_i(1-p\_i)/4}$: at p_i = 0.5 that is 0.25, so the
pilot's estimate is coarse and the policy's allocation is based on a coarse
ordering. The pilot's **cost** is the budget argument: four pilot samples per
problem is a fixed overhead, and if a problem's allocation is about ten
samples the pilot is 40 percent of the budget. The notebook charges the pilot
to every problem and reports the policy at the same average cost as its
competitors; the overhead is the reason the pilot is four samples and not
sixteen.

Three alternatives to the pilot are worth naming and were not used. A
**learned confidence head** attached to the model would estimate p_i from the
prompt in one forward pass — cheaper than four samples and available for every
problem before sampling. A **self-critique** from the model is a sample by
another name and does not save tokens. An **ensemble of small models** voting
on the prompt's difficulty is a third model call. Each would need the same
calibration and the same accounting, which is why the notebook stays with the
pilot and leaves the alternatives to the reader.

The **oracle difficulty field** of `d2l.make_problems` is the limit of any signal: the
generator's difficulty parameter predicts p_i exactly, and the oracle
allocation using it is the upper bound drawn dashed. The gap between the
fitted policy and the oracle is what a better signal could close; the gap
between the policy and the best fixed configuration is what it already closes.
Both gaps are reported, and the pilot's cost is charged in both.

Finally, the **signal's transfer** across strata: the validation split and the
test split are drawn from the same problem distribution, and the pilot
feature's calibration is fitted on the validation distribution. A deployment
on a different difficulty mix would need the calibration refitted; the
section's claim is on the same-distribution split and is stated that way.

### What the Notebook Measures <a id="seq-notebook" name="seq-notebook"></a>

The notebook asks how accuracy and tokens move with the effort dial by
difficulty, and whether a length penalty in training shifts the frontier the
dial traces.

The T1 arm is the effort dial: DeepSeek-V4.1-Flash-1017 through the `d2l.ChatAPI` of [Section 18.7](02_pretrained.md#sec_lm_api)
at three effort settings on `chain` unseen and harder (500 each) and MATH-500
(public), with reasoning tokens, latency and correctness per item, recorded
once (about 4,500 calls, `max_tokens` 16,384; see "Paid API calls") and replayed at T0
from `lm-effort-api-v1`. The pinned model and one provider are recorded with the served id
and provider per response; if the release's numeric effort does not pass
through the router, low, medium and high are used. The budget sweep uses the
committed thinking traces of Qwen3-1.7B (`lm-tts-budget-v1`): traces up to 6,144 thinking
tokens with offsets, and forced-answer completions at $B \in \\{256, 512, 1024, 2048, 4096\\}$ and $m \in \\{0, 1, 2, 4\\}$ extensions.
The allocation policy is fitted on the 500-problem validation split and
evaluated once on the 500-problem test split (`lm-alloc-policy-v1`, frozen), and a live
budget-forcing demonstration runs on 20 problems. `tab_lm_seq_policy` reports the frozen
policy, `tab_lm_seq_speed` the tokens-per-second table of the generation paths, and the dial
and the T2 arm are different models, so their frontiers are compared stratum
by stratum, never read as one model's curve.

The T2 arm is a length-penalized continuation of the GRPO checkpoint of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)
(`lm-grpo-qwen3-1p7b-base`) with `d2l.length_reward(scheme='kimi')` for S steps, with S set from the ledger of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) so
that one arm costs a stated fraction of that training's FLOPs. It is compared
with a control continued for the same S steps without the penalty and with
the truncated baseline produced by `d2l.budget_force` at $B \in \\{64, \ldots, 1024\\}$. A shortest-of-8 SFT arm and a
concision self-distillation arm (the teacher is the same weights under `d2l.concise_prompt`,
through the `d2l.OnPolicyDistiller` of [Section 26.2](#sec_lm_onpolicy_distillation)) are optional second measurements on committed logs.

The checks are the allocation, vote-lead and length-penalty cells above; `d2l.budget_force`
on a stub engine emitting exactly B thinking tokens when bound and at most
B with two wait insertions; `d2l.length_reward` reproducing the paper's example and
permutation-invariant; the shuffled-label null test; and `d2l.match_budget` within 2%. The
claims that survive the noise are: tokens rise with effort on every item while
accuracy rises on hard items only, with paired intervals per item; the fitted
policy beats the best fixed configuration at the same average cost on the test
split, evaluated once per frozen policy, with five repeated validation splits
reporting sign agreement; and for the T2 arm the penalized frontier dominates
the truncated baseline on the easy and medium strata and loses on the harder
stratum, stated only if the matched-budget paired interval excludes zero and
the T2 difference exceeds twice the T1 seed spread. `tab_lm_effic_summary` reports that
matched-budget comparison.

The reused pieces are `d2l.load_tts_pool`, `d2l.answer_classes`, `d2l.majority_vote` and `d2l.accuracy_vs_cost` from [Section 26.5](#sec_lm_parallel_tts), `d2l.ProcessScorer` scores from [Section 26.4](#sec_lm_verifiers),
`d2l.behavior_stats`, `d2l.eval_families` and `d2l.compute_matched_grid` from [Section 26.3](#sec_lm_reasoning_training), `d2l.grpo_train` and `d2l.verify_math` from [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr), `d2l.OnPolicyDistiller` from [Section 26.2](#sec_lm_onpolicy_distillation), `d2l.Benchmark` for
tokens per second, `d2l.ChatAPI` and `d2l.chat_batch` from [Section 18.7](02_pretrained.md#sec_lm_api), and `d2l.paired_bootstrap`. The GRPO reward closure
passes `group_ids` derived from prompt-major order (`idx // cfg.K`).

The T1 reduction for the T2 arm (`scale='t1'`) is the Qwen3-0.6B GRPO checkpoint (`lm-grpo-qwen3-0p6b`)
with a LoRA continuation of 30 steps, 100 problems per stratum and three
seeds, the yardstick for the T2 single seed; the plots are rebuilt from the
committed T2 logs (`lm-effic-logs-v1`).

<!-- Figure slot: fig_lm_seq_budget: accuracy and tokens against effort level and against forced budget, by difficulty stratum. -->
<!-- Figure slot: fig_lm_effic_frontier: accuracy against tokens for the dial, the truncated baseline and the penalized arm, dominated points hollow, strata as panels. -->
<!-- Figure slot: fig_lm_seq_alloc_toy: the greedy allocation on four problems, with the oracle dashed and labelled "needs correctness, not deployable". -->

### Summary <a id="summary-6" name="summary-6"></a>

- Effort levels are the deployed form of budget forcing: the `reasoning` field of
  DeepSeek-V4.1-Flash, the three gpt-oss levels, Qwen3.8's `reasoning_effort` with `preserve_thinking`;
  budget forcing truncates the thinking block at B tokens or extends it with
  wait tokens up to m times, and tokens rather than latency are the cost
  axis.
- Adaptive allocation is a concave knapsack: the marginal gain $p\_i(1-p\_i)^n$ is
  decreasing, greedy is optimal, the continuous solution funds $p\_i \ge \lambda$ with $n\_i = \ln(\lambda/p\_i)/\ln(1-p\_i)$,
  and a uniform budget is optimal only when the $p\_i$ are equal; the practical
  policy uses a pilot difficulty signal, is frozen after validation and
  charged the pilot tokens.
- The vote-lead stopping rule at $p\_A = 0.8$, $p\_B = 0.2$ and lead 3 errs with probability 0.0154
  and stops after 4.85 samples on average.
- Overthinking is measured by first-correct-position and tail fraction; a
  length penalty $R - \mu l$ gates by correctness because a linear penalty on wrong
  answers rewards guessing, tilts the KL optimum by $e^{-\mu l/\beta}$, and with $a\_\tau(l)=1-e^{-l/\tau}$ and $\mu=0.004$
  gives $l^\star = \tau\ln(1/(\mu\tau))$ for $\mu\tau \lt 1$ and 0 otherwise.
- Many samples from a small model against one large answer depend on
  difficulty and on memory-bound decode: FLOP-matched is not time-matched, and
  the break-even query count is $Q^\star = C\_{\text{train}}/(2 N\_{\text{ne}} \Delta l)$.
- The notebook runs the API effort dial, the Qwen3-1.7B budget sweep, the
  frozen allocation policy and the length-penalized GRPO continuation against
  control and truncated baselines, with T1 reductions on Qwen3-0.6B and plots
  rebuilt from committed logs.

- The effort dial is budget forcing: truncation at B thinking tokens forces
an answer, extension strips the end-of-thinking marker and appends wait
tokens up to m times; failure modes are empty forced answers, n-gram loops
and extension without training, and tokens (reasoning tokens inside the
API's `usage`) are the cost axis, with latency reported and not fitted.
- Adaptive allocation is a concave knapsack: the marginal gain of the next
sample is $p\_i(1-p\_i)^n$, greedy is optimal, the continuous solution funds
$p\_i \ge \lambda$ with $n\_i = \ln(\lambda/p\_i)/\ln(1-p\_i)$, and a uniform
budget is optimal only when the $p\_i$ are equal; the four-problem toy
allocates (0, 5, 3, 2) with coverage 2.507 against 2.353 uniform.
- The policy is fitted on the validation split from pilot features (pilot
agreement or mean ORM score), frozen with `to_json`/`from_json`, evaluated
once on the test split, guarded against reuse, and tested against a
shuffled-label null (no better than the best fixed configuration in 90
percent of 50 seeds); the oracle difficulty field is never selected.
- The vote-lead rule errs with probability $q^L/(p^L + q^L)$ and stops in the
gambler's-ruin time: at p = 0.8, q = 0.2 and L = 3 the error is 0.0154 and
the expected stopping time 4.85 samples; at p = 0.7, q = 0.2 and L = 2 they
are 0.0755 and 3.40.
- The length penalty $R - \mu l$ is gated by correctness (a linear penalty on
wrong answers rewards guessing), tilts the KL optimum by $e^{-\mu l/\beta}$,
and with $a\_\tau(l) = 1 - e^{-l/\tau}$ gives $l^\star = \tau\ln(1/(\mu\tau))$
for $\mu\tau \lt 1$ and 0 otherwise; problems with $\tau \ge 1/\mu$ are
abandoned and the longest funded trace is $1/(e\mu)$ (32, 64, 92 and 0 at
τ = 10, 30, 100, 300 for μ = 0.004).
- The size ladder compares many small-model samples with one large answer at
equal FLOPs and equal wall-clock; decode is memory-bound, so FLOP-matched is
not time-matched; the break-even query count is
$Q^\star = C\_{\text{train}}/(2N\_{\text{ne}}\Delta l) = 1.19 \times 10^5$,
and $2N\_{\text{ne}}L$ per token is the FLOP charge.
- The notebook runs the API effort dial (three settings, about 4,500 calls
replayed at T0), the Qwen3-1.7B budget sweep at B and m, the frozen
allocation policy, and the length-penalized GRPO continuation against a
continued control and the truncated baseline, with a three-seed T1
reduction as the yardstick and strata drawn as separate panels.
- The claims are: tokens rise with effort on every item while accuracy rises
on hard items only; the fitted policy beats the best fixed configuration at
the same average cost on the test split, evaluated once; the penalized
frontier dominates the truncated baseline on easy and medium strata and
loses on the harder stratum, only under matched-budget paired intervals
exceeding twice the T1 seed spread.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(derive) The knapsack allocation.** Derive the greedy allocation from the
   concavity of $a\_i(n) = 1 - (1 - p\_i)^n$ and the continuous solution $n\_i = \ln(\lambda/p\_i)/\ln(1-p\_i)$; show with the Jensen
   second derivative $n(1-p)^{n-2}((n+1)p-2)$ when a uniform budget is optimal.
1. **(derive) The vote-lead stopping rule.** At $p\_A = 0.7$, $p\_B = 0.2$ and a lead of 2,
   derive the error probability and the expected stopping time; check the
   values 0.0755 and about 3.40.
1. **(derive) Abandoned difficulty.** With μ = 0.004, find the τ at which a
   problem is abandoned ($\tau \ge 250$) and the longest funded trace $1/(e\mu)$; check the
   threshold of the length-penalty cases.
1. **(derive) The break-even query count.** Show that $Q^\star = C\_{\text{train}}/(2 N\_{\text{ne}} \Delta l)$ and evaluate it at
   $C\_{\text{train}} = 10^{17}$, $N\_{\text{ne}} = 1.4 \times 10^9$ and $\Delta l = 300$ tokens, checking $1.19 \times 10^5$; state why this is arithmetic, not
   data.
1. **(measure) Budget forcing against the effort dial.** On the same items,
   compare `d2l.budget_force` at B with the API effort levels; report accuracy, tokens,
   missing answers and the flip rate after extension.
1. **(measure) Flip-rate analysis of extension.** For extended traces, count
   answers that change from right to wrong and back, and repeated n-gram
   loops; say whether extension helps or hurts at each effort level.
1. **(measure) The size ladder at equal wall-clock.** Compare 64 samples from
   the 0.6B model with one answer from the 4B and 8B models at equal FLOPs and
   at equal wall-clock; report the stratum where the ordering flips.
1. **(check) The null test.** Fit the allocation policy on shuffled validation
   labels and compare it with the best fixed configuration across 50 seeds;
   confirm the null is no better in at least 90% of the seeds.
1. **(open) Overthinking from the trace alone.** Detect redundant solution
   rounds from the trace without the gold answer, using first-correct-position
   and tail fraction on the committed traces; report precision and recall
   against the gold labels and say what a deployed detector could use instead.
1. **(derive) Greedy optimality and the threshold.** Show by the exchange
argument that the greedy allocation is optimal for the concave
separable objective, derive the continuous solution
$n\_i = \ln(\lambda/p\_i)/\ln(1-p\_i)$ with funded set $p\_i \ge \lambda$,
and evaluate the greedy allocation and coverage of the four-problem toy
(p = (0.05, 0.2, 0.5, 0.8), budget 10): (0, 5, 3, 2) and 2.5073 against
2.3533 uniform.
1. **(derive) The vote-lead error and stopping time.** Derive
$\Pr[A \text{ wins}] = p^L/(p^L + q^L)$ and the expected duration of the
gambler's-ruin walk from 0 with boundaries ±L; check 0.0154 and 4.85 at
p = 0.8, q = 0.2, L = 3, and 0.0755 and 3.40 at p = 0.7, q = 0.2, L = 2
with the stay probability 0.1.
1. **(derive) The length-penalty optimum.** Maximize $a\_\tau(l) - \mu l$
for $a\_\tau(l) = 1 - e^{-l/\tau}$; show
$l^\star = \tau\ln(1/(\mu\tau))$ for $\mu\tau \lt 1$ and 0 otherwise,
evaluate the τ = 10, 30, 100, 300 rows at μ = 0.004 (32, 64, 92, 0 and
accuracies 0.959, 0.882, 0.601, 0), and show that problems with
$\tau \ge 1/\mu = 250$ are abandoned.
1. **(derive) The longest funded trace.** Maximize
$\tau\ln(1/(\mu\tau))$ over τ; show the maximum is $1/(e\mu) = 92$ at
$\tau = 1/(e\mu)$, and explain why the abandoned threshold and the longest
trace are two different statements about the same frontier.
1. **(derive) The break-even query count.** Show
$Q^\star = C\_{\text{train}}/(2N\_{\text{ne}}\Delta l)$, evaluate it at
$C\_{\text{train}} = 10^{17}$, $N\_{\text{ne}} = 1.4 \times 10^9$ and
Δl = 300 tokens (1.19 × 10^5), and compute the 4B-to-0.6B and 8B-to-0.6B
FLOP ratios (6.67 and 13.3) at equal length.
1. **(check) Wait insertions and the stub engine.** Run `d2l.budget_force` on
the stub engine: confirm it emits exactly B thinking tokens when bound and
at most B with two wait insertions, and that the committed budget sweep's
forced-answer rows are reproduced from the stored traces.
1. **(measure) Stratum-by-stratum T2 against the truncated baseline.** On the
committed T2 logs compare the penalized arm with the control and the
truncated baseline at matched budgets within 2 percent; report the paired
interval per stratum and whether the T2 difference exceeds twice the T1
seed spread.
1. **(open) A sequential probability ratio test stopping rule.** Replace the
vote-lead boundary with an SPRT on the likelihood ratio of the two leading
classes at the same error tolerance; compare the error rate and the
expected stopping time with the vote-lead rule on the committed pools.

