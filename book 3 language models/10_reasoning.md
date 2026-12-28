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

In [Chapter 24](08_finetuning.md#chap_lm_finetuning) the reader fine-tuned a 0.6B model on the answers of a 1.7B model and got a weaker copy. A student trained on the teacher's answers sees one token per position: the single token the teacher happened to sample. The teacher's distribution is richer, holding a probability for every one of the 151,936 vocabulary entries, including near-ties and near-synonyms. This section asks what those samples never show, and whether it is worth about 300 KB per token to keep what they hide.

### Three Decisions and Two Representatives <a id="kd-design" name="kd-design"></a>

Every distillation method answers three questions: who generates the prefixes (teacher, human corpus, student), what labels each position (hard token, top-k slice, or full distribution), and which divergence is minimized. `d2l.kd_loss` takes the divergence and temperature; the dataset decides the rest.

Sequence-level distillation samples answers from the teacher and fine-tunes the student on them as text: SFT with teacher samples, the one-sample estimator of forward KL. Token-level distillation scores the teacher's distribution at its prefixes and minimizes a divergence at every position; the full-vocabulary form is the Rao-Blackwellized forward KL, lower variance at far more storage. The divergences are:

| divergence | behavior | one-sample view | used in |
|---|---|---|---|
| forward KL $D\_{\text{KL}}(P \Vert Q)$ | mass-covering | SFT on teacher samples; logit gradient $q - p$ at κ = 1 | SFT, token-level distillation, GKD |
| reverse KL $D\_{\text{KL}}(Q \Vert P)$ | mode-seeking | score-function gradient on student samples | MiniLLM, on-policy distillation of [Section 26.2](#sec_lm_onpolicy_distillation) |
| generalized JSD, mixing α | interpolates the two | bounded, mass-covering at one limit | GKD |

Temperature is κ, not T (the horizon). Soft targets divide logits by κ, take teacher and student softmaxes and minimize the divergence; the gradient carries a κ² factor, so temperature changes the effective learning rate of the logits, not only their softness. Derivations are in [Knowledge Distillation](05_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#subsec_mdl-distillation).

### The Chain Rule and a Toy Direction <a id="kd-directions" name="kd-directions"></a>

Token-level forward KL on teacher prefixes equals sequence-level forward KL by a chain rule:

$$D\_{\text{KL}}(P \Vert Q) = \sum\_t \mathbb{E}\_{y\_{\lt t} \sim P}
\left[D\_{\text{KL}}\left(P(\cdot \mid y\_{\lt t}) \Vert Q(\cdot \mid y\_{\lt t})\right)\right],$$

the expected per-position KL under teacher prefixes. The reverse divergence decomposes with the expectation under student prefixes, which is why reverse KL needs student samples.

A two-symbol vocabulary of length 2 shows what direction means: $P(AA) = 0.7$, $P(BB) = 0.3$, zero on $AB$ and $BA$; the factorized student has $Q(AA) = a^2$, $Q(AB) = Q(BA) = a(1 - a)$, $Q(BB) = (1 - a)^2$. Forward KL is minimized at a = 0.7 and puts $2 \cdot 0.7 \cdot 0.3 = 0.42$ of its mass on $AB$ and $BA$, which the teacher never emits. Reverse KL is finite only at $a \in \\{0, 1\\}$ (0.3567 nats at a = 1, 1.2040 at a = 0, the direction numbers of [Forward and Reverse KL](05_mdl-information-theory-03-f-divergences.md#sec_mdl-fwd-vs-rev-kl)), reproduced within $10^{-3}$ and $10^{-4}$.

### Top-k Logits and Storage <a id="kd-topk" name="kd-topk"></a>

In bf16, 151,936 entries at 2 bytes are 303,872 bytes per token, about 304 GB per million. A top-32 cache is 32 int32 indices plus 32 fp16 log-probabilities plus one fp16 tail mass: 194 bytes per token, a ratio of about 1,566.

The tail-bucket representation keeps the top k entries and groups the rest into one cell whose mass is the remainder — a coarsening, whose KL lower-bounds the full divergence and is monotone in k. Renormalizing the top-k entries (dividing by their sum without the tail) conditions on the top set and can over- or under-estimate: with $P = (0.5, 0.3, 0.2)$, $Q = (0.3, 0.5, 0.2)$ and k = 2, the renormalized loss is $0.25 \ln(5/3) \approx 0.128$ nats against a full KL of $0.2 \ln(5/3) \approx 0.102$ nats. Sampling m tokens per position gives an unbiased estimate with variance $1/m$ of one sample's. `d2l.topk_compress(logits, k=32)` returns indices, probabilities and tail; `d2l.kd_topk_loss` computes the tail-bucket loss, and the notebook checks the bound is nondecreasing in k and never exceeds the full KL to $10^{-9}$ on a Zipf-like vocabulary of 1,000 entries.

### The Compute Ledger <a id="kd-ledger" name="kd-ledger"></a>

Every comparison is at equal tokens converted to FLOPs through one ledger. `d2l.ComputeLedger` counts $2 N\_{\text{ne}}$ FLOPs per token generated or scored ($N\_{\text{ne}}$ the non-embedding parameter count) and $6 N\_{\text{ne}}$ per token trained, the forward-backward cost of [Section 11.6](03_transformers-02-scaling-laws.md#sec_scaling-laws); attention FLOPs are excluded and the exclusion stated at every use. Scoring 1,000 teacher tokens on 1.7B ($N\_{\text{ne}} \approx 1.4 \times 10^9$) costs $2.8 \times 10^{12}$ FLOPs; training the 0.6B student ($N\_{\text{ne}} \approx 0.44 \times 10^9$) on them costs $2.64 \times 10^{12}$. Decode is memory-bound and prefill compute-bound, so every FLOP axis reports wall-clock too; teacher generation is "amortized" in the "all-in" column.

An API teacher returns text only, so sequence-level distillation is the only option; mismatched tokenizers forbid logit matching, which the exercise addresses with the vocabulary-agnostic sorted-probability loss `d2l.uld_loss`.

### What Distillation Transfers: Logits, Features and Samples <a id="kd-kinds" name="kd-kinds"></a>

Distillation transfers behaviour through three signal kinds: **response-based** (the sampled sequence or full next-token distribution), **feature-based** (intermediate activations, attention maps or similarity matrices, with a projection when widths differ), and **relation-based** (relationships among examples). The notebooks use response-based signals — one forward pass, no architectural pairing; feature-based forms cost an architectural decision and give a denser signal when the output is sparse.

The black-box/white-box distinction is interface access. An API teacher returns text, so the student can use the sequence-level signal and any exposed ranking or log-probability, not the full distribution; a local white-box teacher lets it score the distribution at any prefix and use token-level signals. Qwen3-1.7B is white-box; Qwen3.5-2B has a different vocabulary, hence its sequence-level fallback and vocabulary-agnostic loss.

Distillation differs from SFT and RLHF in its signal. SFT is hard-label supervised learning; sequence-level distillation is SFT with the teacher as the human, its sampled targets carrying the distribution's noise. Token-level distillation supplies the label distribution exactly — the Rao-Blackwellization of the sequence-level objective, same expectation and lower variance. RL with a reward model has a scalar at the end; distillation's signal is a distribution at every position, a per-token KL to the teacher, the RLHF KL term with teacher reference and zero reward.

The literature's names sit on the three axes: *distillation* usually means teacher prefixes with full distributions, *sequence-level distillation* teacher-sampled sequences, *data-free* or *generative* distillation sampling from the teacher with no task data, *self-distillation* teacher and student in the same family, and *online* distillation scoring with the teacher while the student trains.

The teacher's quality is the ceiling: a wrong teacher pushes the student toward its wrong distribution, and the student can fall below SFT on human answers. SFT on human solutions is the control arm — distribution vs sample at matched tokens is the distillation question; comparison with human SFT is the teacher-quality question. The two ceilings are teacher accuracy/calibration and student capacity.

### Forward KL, the Chain Rule and the Expected Loss <a id="kd-forward-kl" name="kd-forward-kl"></a>

The forward KL from teacher P to student Q at a position is $D\_{\text{KL}}(P \Vert Q) = \sum\_a P(a)\log(P(a)/Q(a))$, the cross-entropy of Q under P minus the teacher's entropy $H(P)$. The entropy is constant, so minimizing forward KL is minimizing cross-entropy with soft labels; the gradient with respect to the student's pre-softmax logit $z\_a$ is $q\_a - p\_a$ at κ = 1. The full-vocabulary objective sums per-position divergences over teacher prefixes.

The chain rule is the product-rule decomposition of the sequence KL. With $P(y) = \prod\_t P(y\_t \mid y\_{\lt t})$ and $Q(y) = \prod\_t Q(y\_t \mid y\_{\lt t})$, the log-ratio telescopes into per-token log-ratios. Taking the expectation under P gives $D\_{\text{KL}}(P \Vert Q) = \mathbb{E}\_{y \sim P}[\sum\_t \log P(y\_t\mid y\_{\lt t}) - \log Q(y\_t\mid y\_{\lt t})]$; at position t the prefix is the teacher's, so the term is $\mathbb{E}\_{y\_{\lt t} \sim P}[D\_{\text{KL}}(P(\cdot\mid y\_{\lt t}) \Vert Q(\cdot\mid y\_{\lt t}))]$. Per-position KL on teacher prefixes weighted by teacher likelihood is the sequence KL; the average over teacher-sampled prefixes is its Monte Carlo estimate.

The **sequence-level** estimate draws m full sequences and evaluates the log-ratio at them: unbiased, with variance of the sequence log-ratio, a sum of per-token terms growing with length. The **token-level** estimate evaluates the per-position KL exactly at every position (whole vocabulary summed) and samples only prefixes; its variance is the per-position KL across teacher prefixes. Rao-Blackwellization — the exact per-position function at sampled prefixes instead of a one-sample estimate at sequences — has the same expectation and lower variance, at the cost of the teacher's forward pass and a distribution per position.

Temperature enters inside the softmax: logits divide by κ and the loss is computed on scaled distributions. Scaling by $1/\kappa$ flattens the distribution when $\kappa > 1$, exposing low-probability tokens (the "dark knowledge"). The gradient with respect to unscaled logits gains $1/\kappa$ from the softmax and $1/\kappa$ from the cross-entropy — the κ² factor; it equals $(q - p)/\kappa$, and multiplying the loss by κ² restores the scale, so temperature changes the effective learning rate of the logits. The notebook checks the gradient against $q - p$ at κ = 1 and the κ² factor against autograd.

Forward KL's mass-covering comes from the expectation over P: a token the teacher gives probability p and the student a tiny q contributes $p \log(p/q)$, so the student is pushed to give mass to every token the teacher gives mass. If the teacher's mass sits on a token the factorization cannot represent well, the student places mass there, taking it from sequences the teacher does not emit. Reverse KL weights by Q and places mass where the student is, at the cost of coverage. The full-vocabulary loss's storage is why top-k compression exists; the exact forward KL is the reference the approximations bound.

### Reverse KL, Mode Seeking and the JSD Family <a id="kd-reverse-jsd" name="kd-reverse-jsd"></a>

The reverse divergence $D\_{\text{KL}}(Q \Vert P) = \sum\_a Q(a)\log(Q(a)/P(a))$ weights the log-ratio by student probabilities: student mass where the teacher has none is expensive; teacher mass where the student has none is free. Its optimum is mode-seeking. The gradient with respect to the student's logit is $\partial D\_{\text{KL}}(Q \Vert P)/\partial z\_a = q\_a(\log q\_a - \log p\_a - D)$ in closed form for direct logit parameters, or in score-function form for a shared parameter; `d2l.kd_loss` uses autograd, and the on-policy distillation of [Section 26.2](#sec_lm_onpolicy_distillation) uses the score-function form because the samples are the student's.

On the toy, reverse KL is infinite at every interior a and finite only at the boundary (0.3567 at a = 1, 1.2040 at a = 0): it picks the larger mode, while forward KL spreads across modes and covers the impossible sequences.

The **generalized Jensen-Shannon divergence** interpolates: $D\_{\text{JSD},\alpha}(P \Vert Q) = \alpha D\_{\text{KL}}(P \Vert M) + (1 - \alpha) D\_{\text{KL}}(Q \Vert M)$ with $M = \alpha P + (1 - \alpha) Q$, $\alpha \in [0, 1]$. At α = 1 it tends to forward KL, at α = 0 to reverse KL, interpolating mass-covering and mode-seeking; it is bounded, an advantage when the student's support misses the teacher's. The notebook divides the loss by α at α = 10⁻³ to recover forward KL within 1% and at $1 - 10^{-3}$ for reverse KL; the arms include α = 0.5. The mixing is a design choice.

The direction is the one the RLHF KL penalty of [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo) discusses: forward KL is what SFT on teacher samples realizes in expectation, reverse KL a mode-seeking regularizer needing student samples. The table records each method's direction because a naming convention hides which direction `kl_div` computes; the check of `F.kl_div` argument order is the guard.

### Temperature, Soft Targets and Logit Scaling <a id="kd-temperature" name="kd-temperature"></a>

Soft targets are $p\_\kappa(a) = \mathrm{softmax}(z^{\text{teacher}}/\kappa)\_a$. At κ = 1 the target is the teacher's distribution, at $\kappa > 1$ flatter (top-token ordering preserved, tail probabilities raised), at $\kappa < 1$ sharper. Dark knowledge is in the tail: 0.6 on the correct token and 0.01 on a near-synonym at κ = 1 become more equal at large κ, exposing the teacher's similarity structure. Temperature is a target-shaping parameter chosen by a sweep.

For the logit-matching form, with scaled student logits $z^s/\kappa$ and $H(p\_\kappa, q\_\kappa) = -\sum\_a p\_\kappa(a)\log q\_\kappa(a)$, the derivative with respect to $z^s\_a$ is $(q\_\kappa(a) - p\_\kappa(a))/\kappa$; multiplying by κ² gives $\kappa (q\_\kappa - p\_\kappa)$, which equals $(q - p)$ at κ = 1 and scales by κ at larger temperatures. Raising κ without rescaling the loss or learning rate gives a different step size; the notebook measures the gradient's norm against the κ factor.

The teacher's entropy rises with κ, and $H(p\_\kappa, q\_\kappa) = H(p\_\kappa) + D\_{\text{KL}}(p\_\kappa \Vert q\_\kappa)$ leaves the gradient depending only on the divergence's part, with the temperature factor. Small κ makes the target nearly one-hot (SFT-like); large κ makes it near-uniform (weak signal). The teacher's temperature and the sequence-level sampling temperature are different knobs — one shapes the fitted distribution, the other the samples' diversity. The softmax of $z/\kappa$ at small κ amplifies bf16 logit differences; the cache stores top-k logits, not only probabilities, so a sweep can recompute the target.

### Top-k Compression, Tail Bucketing and Error Bounds <a id="kd-topk-math" name="kd-topk-math"></a>

With teacher P over V tokens, the **tail-bucket** representation keeps $p\_1, \ldots, p\_k$ and a tail cell $p\_{\text{tail}} = 1 - \sum\_{i \le k} p\_i$, merging the tail tokens into one cell. The coarsened divergence is $\tilde D\_k = \sum\_{i \le k} p\_i \log(p\_i/q\_i) + p\_{\text{tail}}\log(p\_{\text{tail}}/q\_{\text{tail}})$ with $q\_{\text{tail}} = 1 - \sum\_{i \le k} q\_i$; the full divergence adds the nonnegative within-tail term (Jensen). Hence $\tilde D\_k \le D\_{\text{KL}}(P\Vert Q)$ and the tail-bucket loss is a lower bound, monotone in k as the tail is split. It is not a good objective at every k: the tail's mass is aggregated and the gradient goes toward the aggregate; monotonicity says it approaches the full loss as k grows.

Renormalizing is different: $\hat P\_k(i) = p\_i / \sum\_{j \le k} p\_j$ for $i \le k$, zero for the tail, $\hat Q\_k$ similarly; $\hat D\_k = \sum\_{i \le k} \hat p\_i \log(\hat p\_i/\hat q\_i)$ is a conditional divergence given the top set and can lie either side of the full KL. With $P = (0.5, 0.3, 0.2)$, $Q = (0.3, 0.5, 0.2)$, k = 2: full KL $0.2\log(5/3) \approx 0.102$ nats; $\hat P = (0.625, 0.375)$, $\hat Q = (0.375, 0.625)$, $\hat D\_2 = 0.25\log(5/3) \approx 0.128$ nats, above the full KL. Storage: a full bf16 distribution is $2V$ bytes per token ($303,872$ at $V = 151,936$, about 304 GB per million); the top-32 layout is 32 int32 indices (128 bytes), 32 fp16 log-probs (64 bytes) and one fp16 tail (2 bytes) — 194 bytes per token, ratio ~1,566. The accuracy curve is `fig_lm_kd_topk`; sampling m tokens per position has variance $1/m$ of one sample's.

The cache is built once per prompt set and reused by every arm. It stores 194 bytes per token and its integrity (sorted indices, nonnegative tail, top probabilities at most one) is checked on load. k = 32 is the default on the committed cache; claims use top-32 unless the full-vocabulary T2 arm is noted. The implementation sums the top-k terms and the one tail term; the student's tail mass is $1 - \sum\_{i \le k} q\_i$ from the same logits, and the gradient flows to the top-k tokens and the tail aggregate. An unsorted list works if the tail cell is consistent; the notebook asserts probability sum and index uniqueness, and stored fp16 rounding error is part of the cache's fidelity.

### Distillation Across Tokenizers <a id="kd-tokenizer" name="kd-tokenizer"></a>

Different tokenizers do not share a vocabulary, so token-level logit matching is undefined. The case is Qwen3.5-2B teacher vs Qwen3-0.6B student; `fig_lm_kd_tokenizer` reports the fraction of Qwen3 vocabulary strings present in Qwen3.5, high but not one; the missing strings are where the mapping is not exact.

Three approximate losses: the **sorted-probability loss** (ULD) sorts top-k probabilities by magnitude and compares the lists, ignoring string identity (shape only); **string-level coarsening** maps both vocabularies to a shared string space (byte strings) and compares distributions over shared units, a consistent coarsening (same string's mass summed) giving a lower bound; **sequence-level** is tokenizer-agnostic by construction, teacher samples being text. ULD is the exercise; sequence-level is the fallback and the only option for an API teacher.

The trade mirrors the top-k's: sorted lists ignore token identity, so a student can learn the teacher's confidence profile without its content; string-level coarsening is more faithful but needs a mapping; sequence-level loses the dark knowledge. The cross-tokenizer exercise reports accuracy, cost and coverage; no claim is asserted since the shared-vocabulary arms are the main evidence.

Both tokenizers are byte-pair; tokens can cross the other's boundaries, so the mapping must use byte strings, not decoded text. The chat template also differs: teacher samples rendered with the teacher's template are not the same text, so the sequence-level arm re-renders with the student's template and checks the first 20 tokens, the prefix-stability issue of [Section 27.1](11_agents.md#sec_lm_tool_calling).

### The Compute Ledger and the Cost of Teachers <a id="kd-ledger-math" name="kd-ledger-math"></a>

The 2 in $2 N\_{\text{ne}}$ is one multiply and one add per parameter per token; the 6 in $6 N\_{\text{ne}}$ is the forward's 2 plus the backward's 4 (two for the input gradient, two for the weight gradient). Embeddings and head are excluded as a lookup and single matrix product treated separately in the scaling chapter, and attention's pairwise FLOPs are excluded and stated. Scoring teacher logits costs a forward pass, training the student a forward and backward, and generating samples a decode pass per token with $2 N\_{\text{ne}}$ FLOPs but memory-bound wall-clock much slower than prefill.

The worked numbers balance: scoring 1,000 tokens on 1.7B is $2.8 \times 10^{12}$ FLOPs and training the 0.6B student on them $2.64 \times 10^{12}$; a larger teacher or smaller student shifts the balance. Sequence-level teacher sampling's wall-clock may exceed the student's training step per token; the wall-clock column catches that. The cache's construction is a one-time scoring cost amortized over arms; "student tokens" and "all-in" differ by the amortized teacher cost.

Across arms: SFT on human solutions costs $6 N\_{\text{ne}}$ and no teacher; SFT on teacher samples costs teacher sampling ($2 N\_{\text{ne}}$ per generated token, memory-bound) plus the student's $6 N\_{\text{ne}}$; forward KL on the top-32 cache costs the amortized teacher forward plus $6 N\_{\text{ne}}$; reverse KL and JSD add the same teacher forward at the same prefixes. The full-vocabulary arm's 304 GB per million tokens is why it runs only on T2. All-in compares distillation with training on human data; student-only is the algorithm comparison at fixed targets.

Decode's memory-bound behavior separates wall-clock from FLOPs: a million tokens at batch one is a million sequential decodes reading the weights — bytes over bandwidth — while top-k scoring of the same tokens is a compute-bound prefill, so the cache costs far less wall-clock than teacher sampling. The wall-clock column sits beside the FLOP axis. Memory: top-32 is 194 MB per million tokens, full cache 304 GB (not feasible on one host), teacher weights 3.4 GB bf16 loaded only in scoring and evaluation cells; the student's memory is the LoRA run's and loss tensors are top-k sized.

### Data Sources, Teacher Samples and Cache Construction <a id="kd-data" name="kd-data"></a>

The notebook uses 2,000 GSM8K-train prompts plus 1,000 generated `chain` prompts, two epochs over the same sample file so every arm sees identical student tokens. Prompts are where teacher distributions are scored and the student trained; teacher samples are the sequence-level targets; human solutions are the SFT-gold targets. Generated prompts add template diversity.

Teacher sampling uses temperature 0.7, top-p 0.8, top-k 20: mode-ish outputs with some diversity. A different temperature changes the targets and the comparison; the exercise sweeps it, and the claim states the parameters. Teacher sampling is a memory-bound decode cost of $2 N\_{\text{ne}}$ per token; the sample count is the data.

The cache's construction is one teacher forward per prompt position: logits, top-k indices, log-probabilities and tail mass stored per prompt set. Reproducibility pins teacher revision, tokenizer revision and prompt rendering; the first-20-token check guards the template mismatch (Qwen3's non-thinking template inserts an empty `<think></think>` block that `d2l.CHATML_V1` does not). Teacher samples are text re-rendered with the student's template; cache positions are the student's token positions, and tokenization equality is checked before training.

Integrity checks: int32 indices sorted or unique, fp16 probabilities summing to at most one, tail the remainder; load asserts shapes, uniqueness and mass bounds. Logits are stored, not only probabilities, so a temperature sweep can recompute the softmax. The cache is a dataset artifact with licence and revision in the manifest (GSM8K's MIT-like terms, generated prompts' authorship recorded). GSM8K test is evaluation, train prompts are prompts; the 1,000 generated chain prompts are coverage evaluated on the test sets. Decontamination by hashed n-grams of [Section 24.3](08_finetuning.md#sec_lm_instruction_data) is the tool if prompts might overlap the test; the notebook flags public test usage. `test_unseen_templates` and `test_harder` are the generalization sets.

### Evaluating Distillation: Matched Tokens, Seeds and Claims <a id="kd-eval" name="kd-eval"></a>

Fairness is matched student tokens: same prompts, same student tokens, same optimization (AdamW constant rate after warm-up, chosen once on SFT-gold and reused). Arms differ only in labels and divergence: SFT on human solutions, SFT on teacher samples, forward KL, reverse KL and JSD on the top-32 cache, full-vocabulary forward KL on T2. Matched tokens compares signals; matched GPU-hours includes the teacher and is reported only all-in.

Metrics have several axes. **Accuracy** on GSM8K test is in-distribution (greedy, 1,319 items, flagged public); `test_unseen_templates` and `test_harder` test generalization on unseen templates and harder problems; **teacher-forced held-out loss** is the dense fit; **reverse KL on student samples** is the mode-seeking measure; **pass@8** is sampling-based accuracy; the **compute ledger** and wall-clock are cost. Multiple metrics are needed because accuracy alone can hide mode collapse or a loss improvement that does not translate into answers.

Three seeds and paired intervals: the seeds are the LoRA training seed and data order, the same three for every arm. A distribution arm beats the sample arm only if the paired interval of the accuracy difference excludes zero and seed ranges do not overlap; divergence ranking is "not resolved" otherwise. Intervals pair over the same 1,319 items; template and harder tests are 500-item sets. SFT-gold controls teacher quality; the shared rank-64 LoRA and learning rate control student capacity. Pre-registered comparisons are distribution vs sample and the divergence ranking; template and harder patterns are exploratory.

T1 is the whole notebook on the cached teacher (five arms, top-32 cache, three seeds); T2 adds only the full-vocabulary arm. The cache is built once at T2 and committed; the T1 run reads it, and the teacher loads only in scoring and evaluation cells. Teacher (3.4 GB bf16) and student (LoRA) memory are separate peaks; the manifest records seed noise and cached teacher revisions.

### Offline and Online Distillation; the Relation to RL <a id="kd-offline-online" name="kd-offline-online"></a>

**Offline** distillation scores the teacher once and trains on the cache: fixed distribution, supervised fit. **Online** distillation scores while the student trains, with prefixes from the current student (the on-policy form of [Section 26.2](#sec_lm_onpolicy_distillation)) or the teacher (the fixed form here). The prefix distribution decides the expectation: forward KL's decomposition is under teacher prefixes (exact sequence KL); student prefixes are the reverse-KL/on-policy side. The notebooks use teacher prefixes.

Distillation is also a KL-regularized objective with teacher reference and zero reward. The RLHF objective of [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo), $\max\_\pi \mathbb{E}[r] - \beta D\_{\text{KL}}(\pi \Vert \pi\_{\text{ref}})$, with r = 0 and $\pi\_{\text{ref}} = P$ is $-\beta D\_{\text{KL}}(\pi \Vert P)$, whose optimum is the teacher's distribution. Distillation's forward KL uses the teacher's expectation; the RLHF KL term is the reverse direction. This is why on-policy distillation is RL with a dense reward $\log P(y\_t \mid h\_t)$ and no critic.

The **GKD** mixing interpolates: with probability λ the prefix is the teacher's and the loss is forward KL there; with probability $1 - \lambda$ the prefix is the student's and the loss is forward (or reverse) KL there. Scheduling λ from teacher to student is the curriculum: reliable grading first, then on-policy correction. The λ = 0 endpoint with reverse divergence is the next section's method; sequence-level GKD with teacher prefixes and forward KL is this section's.

**Sequence-level** distillation is the black-box form: teacher samples are prefixes, sampled tokens hard labels; its one-sample estimator of the forward KL expectation is SFT on samples. It is Monte Carlo to token-level forward KL's Rao-Blackwellized estimate: same expectation, more variance, less storage. Which arm wins depends on data and temperature; the claim is at matched tokens.

### Limits of Distillation: Capacity, Teacher Noise and Evaluation <a id="kd-limits" name="kd-limits"></a>

The student's capacity is the first ceiling: the target is the teacher's distribution, and the student's fit is limited by parameter count and architecture. The notebooks use a 0.6B student for a 1.7B teacher, rank-64 LoRA as the capacity tuning; a larger student gains more. The teacher's errors are the second ceiling: its distribution is not the truth, the student's best fit is the teacher, and wrong answers become targets. SFT-gold is the control; if a distillation arm is below gold SFT, teacher quality or its interaction with capacity is the reason. A confident teacher on wrong answers gives a sharp wrong target; temperature flattening reduces confidence, not the error's direction.

The data's coverage is the third limit: the teacher's distribution exists only on cache prompts; outside is generalization. 2,000 GSM8K plus 1,000 generated chain prompts are the coverage; unseen-template and harder tests measure generalization. The evaluation's limits are the fourth: public-test memorization; held-out loss is dense but not generation; student-sample reverse KL is a noisy Monte Carlo estimate; pass@8 is a sampling measure; all-in FLOPs excludes attention and embeddings.

Failure modes: **collapse** to the teacher's mode (reverse KL mode-seeking) or **spread** over impossible sequences (forward KL mass-covering under the factorization constraint), the toy's two failures; overfitting cache prompts; a temperature tuned on validation and reused on test; mismatched teacher template; tokenizer mismatch mapping wrong strings. The checks (template first-20 tokens, cache integrity, the toy's three numbers, `F.kl_div` order) guard the plausible-but-wrong number.

### Worked Cases: The Toy, the Top-k and the Ledger <a id="kd-worked" name="kd-worked"></a>

The toy's three numbers. With $P(AA) = 0.7$, $P(BB) = 0.3$ and the factorized student $Q(AA) = a^2$, $Q(AB) = Q(BA) = a(1-a)$, $Q(BB) = (1-a)^2$, the forward KL is $0.7\log(0.7/a^2) + 0.3\log(0.3/(1-a)^2) = 0.7\log 0.7 + 0.3\log 0.3 - 1.4\log a - 0.6\log(1-a)$, whose derivative is $-1.4/a + 0.6/(1-a) = 0 \Rightarrow a = 1.4/2.0 = 0.7$. At a = 0.7, $Q(AB) = Q(BA) = 0.21$, so the mass on the two impossible sequences is 0.42. The reverse KL is $+\infty$ for any $a \in (0, 1)$; at a = 1 it is $\log(1/0.7) = 0.3567$ nats, at a = 0 it is $\log(1/0.3) = 1.2040$ nats. The check compares within $10^{-3}$ and $10^{-4}$.

The top-k's three numbers: with $P = (0.5, 0.3, 0.2)$, $Q = (0.3, 0.5, 0.2)$, the full KL is $0.2\log(5/3) = 0.1022$ nats; the renormalized top-2 KL is $0.25\log(5/3) = 0.1277$ nats; the tail-bucket KL is $\sum\_{i \le 2} p\_i \log(p\_i/q\_i) + 0.2\log(0.2/0.2) = 0.1022$ nats, equal to the full KL here because the tails match. The renormalized form's 0.1277 exceeds the full 0.1022, while the tail-bucket is a lower bound in general.

The ledger's three numbers: teacher scoring of 1,000 tokens $2 \cdot 1.4 \cdot 10^9 \cdot 1{,}000 = 2.8 \cdot 10^{12}$ FLOPs; student training $6 \cdot 0.44 \cdot 10^9 \cdot 1{,}000 = 2.64 \cdot 10^{12}$ FLOPs; cache storage at 194 bytes per token is 194 KB for 1,000 tokens against $303{,}872{,}000$ bytes for the full vocabulary, a ratio of 1,566. The figure's x-axis uses the all-in cost including the teacher's amortized share.

The temperature's worked factor: at κ = 2, the softmax gradient's κ-factor multiplies the unscaled-logit gradient by $1/\kappa = 0.5$; the loss's $\kappa^2 = 4$ multiplier restores the product to $\kappa \cdot (q\_\kappa - p\_\kappa)$. The notebook measures the gradient's norm at $\kappa \in \\{1, 2\\}$, explaining why a sweep without rescaling compares different effective rates.

### Places in the Literature: Distillation's Neighbors <a id="kd-literature" name="kd-literature"></a>

Knowledge distillation was named by Hinton, Vinyals and Dean (2015): a small student trained on a large teacher's softmax outputs with a temperature, the small probabilities called "dark knowledge". The original loss weights soft-target cross-entropy (at temperature κ) and hard-label cross-entropy with the same κ² rescaling derived here. A classifier has one fixed logit vector; a language model has a per-position distribution over a sequence, which is why the chain rule and cache storage matter.

**Sequence-level** distillation (Kim and Rush, 2016) trained on teacher-sampled sequences and beat word-level distillation in machine translation. **Reverse-KL** distillation (MiniLLM, Gu et al., 2024) replaced forward with reverse KL on student samples, with the behavior the toy illustrates. **GKD** (Agarwal et al., 2024) generalized offline and on-policy forms with prefix mixing and the JSD family. **ULD** (Boizard et al., 2024) is the vocabulary-agnostic sorted-probability loss. **DistilBERT** and **TinyBERT** are encoder-side feature distillation.

**Teacher-assistant** literature inserts intermediate models between a large teacher and small student, or trains a model on its own earlier checkpoint ("born-again"); the motivation is the capacity gap, where a softened intermediate distribution is a better target. **Self-distillation** (later checkpoint, ensemble, or higher temperature) is used for calibration and ensembling.

**Feature-based** distillation matches intermediate activations or attention maps with a learned projection; its cost is the architectural pairing, its benefit denser signal when output is sparse; the chapter stays response-level because logit distributions are dense.

**Data-free** or **generative** distillation samples prompts from the teacher or a generator; the 1,000 generated `chain` prompts are a small version, linking to the synthetic data of [Section 20.5](04_data.md#sec_lm_synthetic_data). Comparisons are at matched student tokens: the original matched student steps, GKD and MiniLLM vary data and prefixes, the chapter reports student tokens and all-in FLOPs. A number from another prompt set, teacher, student or tokenizer is not comparable.

### Open Questions and Directions <a id="kd-open" name="kd-open"></a>

- **Scaling.** The trade between teacher size, student size and student tokens is a scaling law whose form is not settled; one pair (1.7B and 0.6B) cannot answer it.
- **Data and prefixes.** Which prefix distribution is right — teacher (exact sequence KL), student (on-policy correction), or GKD mixing — is open; unseen-template and harder tests are probes.
- **Direction and capacity.** JSD's α and GKD's α and λ are chosen on development data; a principled choice from capacity or deployment loss is open.
- **Storage trade.** Alternatives to the tail-bucket cache are sampled estimates, quantized logits, low-rank approximations, or re-scoring only student prefixes; the bound is monotone and loose.
- **Relation to RL and test-time compute.** When to imitate a distribution, optimize a verifier, or spend tokens at test time is open.
- **Evaluation.** Accuracy, dense loss, reverse KL estimate and pass@8 are four views; the right summary is open.

### Practical Choices: Optimizer, Rank, Epochs and Checkpoints <a id="kd-practice" name="kd-practice"></a>

The student is Qwen3-0.6B-Base with rank-64 LoRA on all linear layers; AdamW with a constant rate after warm-up; the learning rate is chosen once on SFT-gold from $\\{5 \times 10^{-5}, 10^{-4}, 2 \times 10^{-4}\\}$ by validation loss and reused for every arm; sequence length 512; token-matched batch; three seeds. Rank 64 is the capacity choice, keeping memory small and T1 feasible; full fine-tuning is T2. Reusing the learning rate makes the comparison one of labels.

Two epochs over the same sample file shows every arm the same tokens and soft targets twice. Distillation can overfit prompts faster than hard labels, so validation held-out loss selects the checkpoint; the table reports final-epoch numbers with the validation note. Early stopping is shared; no test-selected checkpoint. Schedule constant after warm-up; clipping and weight decay shared. Temperature κ is a target parameter; a κ sweep at fixed loss scaling changes the effective learning rate, so adjust with κ² or compare effective rates.

Reporting pins checkpoint, tokenizer and teacher revisions and template, and the cache hash; GSM8K test is public and flagged. A result without teacher revision, cache k and student rank is not comparable.

T1 is the whole notebook on the cached teacher (five top-32 arms, three seeds, rank-64 LoRA); T2 adds the full-vocabulary arm with `full_ft=True`. Cache construction and teacher sampling are T2 one-time costs; T1 reads committed artifacts. All-in carries the amortized teacher cost, student-only the T1 number. Three seeds, paired intervals over 1,319 items, non-overlapping ranges and "not resolved" wording are the claim discipline; final and best-validation accuracies are reported.

The evaluation card carries student (model, LoRA rank, target modules, seeds), teacher (model, revision, sampling, tokenizer), data (prompt set, tokens, epochs, sequence length), cache (k, storage, temperature), loss (divergence, temperature, scaling), optimizer (learning rate, schedule, weight decay), evaluation (GSM8K, unseen templates, harder set, held-out loss, student-sample reverse KL, pass@8), cost ledger (teacher scoring, student training, all-in, wall-clock) and claim rule (paired interval, three seeds, non-overlap). A card missing teacher revision or cache k is incomparable; one accuracy cannot show whether mode-seeking or loss improvement is the reason.

Run the section's arms before choosing a distillation: five top-32 arms at matched tokens and three seeds answer whether distribution beats samples, which divergence is resolvable, and how much cache is needed; extrapolation to another pair is a new run. The worked numbers are the check: 0.42, 0.3567, 1.2040; 0.1022, 0.1277; 194 bytes; $2.8 \times 10^{12}$ and $2.64 \times 10^{12}$; the κ factor.

The checklist: student and teacher with revisions; prompt set and token count; cache k and storage; divergence and temperature; matched-token budget; three seeds and paired interval; cost ledger and claim rule.

### What the Notebook Measures <a id="kd-notebook" name="kd-notebook"></a>

The notebook asks whether, at matched student tokens, the teacher's distribution beats its samples, and how much of the distribution must be stored. The student is Qwen3-0.6B-Base with rank-64 LoRA; the teacher is Qwen3-1.7B in non-thinking mode (temperature 0.7, top-p 0.8, top-k 20), loaded only in the scoring and evaluation cells. The prompts are 2,000 GSM8K-train plus 1,000 generated `chain` prompts, two epochs at sequence length 512, learning rate chosen once on SFT-gold and reused.

The arms are SFT on human solutions, SFT on teacher samples, forward KL, reverse KL and JSD with α = 0.5 on the top-32 logits; full-vocabulary forward KL runs only on T2 with `full_ft=True`. Before training, a cell checks the first 20 tokens of teacher and student renderings agree (Qwen3's non-thinking template inserts an empty `<think></think>` block that `d2l.CHATML_V1` does not; teacher samples are stored as text and re-rendered by `d2l.render_chat`). `d2l.kd_loss` matches `F.kl_div(..., log_target=True)` to $10^{-6}$; its forward-KL gradient at κ = 1 equals $q - p$; JSD limits recover forward and reverse KL within 1%; the sampled gradient stays within three Monte Carlo standard errors; the toy cell reproduces 0.42, 0.3567 and 1.2040.

Claims use three seeds: a distribution arm beats the sample arm only if its paired interval excludes zero and seed ranges do not overlap; divergence ranking is "not resolved" otherwise. Every arm reports accuracy on GSM8K test (greedy, 1,319 items, flagged public), `test_unseen_templates` and `test_harder` (500 each), held-out loss, student-sample reverse KL, pass@8, and the ledger with wall-clock.

<!-- Figure slot: fig_lm_kd_modes: the toy four-sequence densities with the forward and reverse fits, and the top-32 arms' answer histograms beside pass@8. -->
<!-- Figure slot: fig_lm_kd_topk: fraction of the full forward KL captured against k, tail-bucket against renormalized, storage on a second axis. -->
<!-- Figure slot: fig_lm_kd_cost: accuracy against all-in FLOPs per arm. -->
<!-- Figure slot: fig_lm_kd_tokenizer: fraction of Qwen3 vocabulary strings present in the Qwen3.5 vocabulary. -->

### Summary <a id="summary" name="summary"></a>

- A distillation method chooses prefix source (teacher, human corpus, student), labels (hard sample, top-k or full distribution), divergence (forward KL, reverse KL, generalized JSD) and signal kind (response-, feature- or relation-based); white-box teachers give distributions, API teachers samples.
- Sequence-level distillation is SFT on teacher samples, the one-sample estimator of forward KL; token-level distillation on teacher prefixes is the Rao-Blackwellized sequence objective. Forward KL is mass-covering (logit gradient $q - p$ at κ = 1); the sequence KL decomposes into expected per-position KL under teacher prefixes; reverse KL is mode-seeking and needs student samples.
- On the toy, forward KL puts 0.42 mass on sequences the teacher never emits; reverse KL is finite only at $a \in \\{0, 1\\}$ (0.3567, 1.2040 nats). Generalized JSD with mixing α interpolates and is bounded.
- Temperature divides logits by κ; the scaled-loss gradient carries $1/\kappa$ (a κ² rescaling restores the scale, effectively multiplying by κ), so temperature changes the effective learning rate; soft targets expose dark knowledge.
- Full-vocabulary bf16 logits cost 303,872 bytes per token (about 304 GB per million); a top-32 cache is 194 bytes per token (ratio ≈ 1,566). Tail-bucket coarsening lower-bounds the full divergence and is monotone in k; renormalized top-k can exceed the full KL (0.1277 vs 0.1022 on the toy).
- The ledger charges $2 N\_{\text{ne}}$ FLOPs per scored or generated token and $6 N\_{\text{ne}}$ per trained token (attention excluded): 1,000 teacher tokens on 1.7B cost about $2.8 \times 10^{12}$ FLOPs and 1,000 student tokens on 0.6B about $2.64 \times 10^{12}$; wall-clock is reported beside FLOPs.
- Cross-tokenizer teachers forbid logit matching: use sorted-probability ULD, string-level coarsening, or sequence-level text re-rendered with the student's template (first-20-token check).
- The pipeline is 2,000 GSM8K-train plus 1,000 generated chain prompts, teacher sampling 0.7/0.8/20, and a top-32 cache storing logits with integrity checks. Evaluation uses matched student tokens, three seeds, paired intervals, SFT-gold control, 1,319 GSM8K items, 500-item generalization sets, held-out loss, student-sample reverse KL, pass@8, and all-in vs student-only FLOPs. Claims require interval exclusion and seed non-overlap, else "not resolved"; T1 top-32 arms, T2 full-vocabulary.
- Distillation is the KL-regularized objective with zero reward and teacher reference; its forward direction with teacher prefixes differs from RLHF's reverse KL. GKD's prefix mixing and the sequence-level black-box form are the family's endpoints.

### Exercises <a id="exercises" name="exercises"></a>

1. **(derive) The chain rule for the sequence KL.** Show that $D\_{\text{KL}}(P\Vert Q)$ equals the expected sum of per-position KLs under teacher prefixes, and state the expression with student prefixes; explain which direction requires sampling from the student.
1. **(derive) The κ² gradient factor.** Differentiate the temperature-scaled cross-entropy with respect to the student's unscaled logits, derive the κ and κ² factors, and evaluate the gradient's norm at κ = 2 against κ = 1.
1. **(derive) Tail-bucket lower bound and renormalized bias.** Prove the tail-bucket KL is a lower bound on the full KL and nondecreasing in k; compute the three-token example and check 0.1277 against 0.1022.
1. **(measure) The temperature sweep.** Sweep the teacher's sampling temperature and the distillation temperature κ on the top-32 arms; measure student accuracy and held-out loss at matched tokens and state which comparison is the signal's and which the effective-rate's.
1. **(measure) The top-k storage curve.** Measure the fraction of the full forward KL captured by tail-bucket top-k at $k \in \\{4, 8, 16, 32, 64\\}$ on the committed cache and fit the storage–accuracy trade.
1. **(measure) Cross-tokenizer coverage.** Measure the fraction of Qwen3 vocabulary strings present in the Qwen3.5 vocabulary (`fig_lm_kd_tokenizer`) and estimate how much of the teacher's mass a vocabulary-agnostic loss could see.
1. **(check) The cache's integrity and template equality.** Run the cache's checks (shape, unique indices, probability sum, tail mass) and the first-20-token template check; report the failure each is designed to catch.
1. **(check) The order of `F.kl_div`.** Call `F.kl_div` with the arguments reversed, show the result is reverse KL, and compare it with `d2l.kd_loss`.
1. **(open) Cross-tokenizer distillation.** Distill from a Qwen3.5-2B teacher with `d2l.uld_loss` over sorted probabilities and with sequence-level text; compare accuracy and cost with the shared-vocabulary arms and report the coverage fraction.
## On-Policy Distillation <a id="sec_lm_onpolicy_distillation" name="sec_lm_onpolicy_distillation"></a>

The student of [Section 26.1](#sec_lm_distillation) goes wrong at token 40 of a solution and never recovers; the teacher's samples never show the way back, because the teacher never made that mistake. The per-position reverse KL of the student's own samples to the teacher is flat until the first bad token and jumps there (`fig_lm_opd_position_kl`). The teacher is exactly the expert DAgger asks for, available at every state the student visits, and its distribution labels every token rather than one. This section turns that observation into a dense per-token reward with no critic, measures two estimators of its gradient, and compares the cost with reinforcement learning from a verifier.

### The On-Policy Objective <a id="opd-objective" name="opd-objective"></a>

Let P be the teacher and Q the student. Sample the response y from the student and score each token by

$$r\_t = \log P(y\_t \mid s\_t) - \log \pi\_{\text{ref}}(y\_t \mid s\_t),$$

where $\pi\_{\text{ref}}$ is the fixed reference (the starting student S0 in the notebook, or the sampling student in the sampled form). The sequence reward $R(y) = \sum\_t r\_t = \log P(y\mid x) - \log \pi\_{\text{ref}}(y\mid x)$ is the teacher's side of the implicit reward of [Eq. 15.8.3](07_deep-reinforcement-learning-02-deep-q-networks.md#eq_dpo_reward) at β = 1, read as a reward rather than a likelihood. The identity

$$D\_{\text{KL}}(Q \Vert P) = D\_{\text{KL}}(Q \Vert \pi\_{\text{ref}}) - \mathbb{E}\_{y\sim Q}\left[R(y)\right]$$

turns minimizing the sequence reverse KL over Q into maximizing $\mathbb{E}\_Q[R] - D\_{\text{KL}}(Q \Vert \pi\_{\text{ref}})$, the KL-regularized objective [Eq. 15.3.2](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_objective) at β = 1 with reference $\pi\_{\text{ref}}$. Its optimum, [Eq. 15.3.3](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_optimum), is $\pi^\ast \propto \pi\_{\text{ref}} e^{R} = P$: the teacher is the fixed point. The reward is per token, so there is a reward at every step and no critic, and the return is the suffix sum of $r\_t$. The direction is the reverse divergence of [The Direction of the Divergence](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#subsec_kl_direction), mode-seeking in the table of [Section 26.1](#sec_lm_distillation).

When $\pi\_{\text{ref}}$ is the sampling student, $r\_t$ is the teacher's log-probability minus the student's at token t. The gradient of the reverse KL is

$$\nabla\_\theta D\_{\text{KL}}(Q\_\theta \Vert P) = -\mathbb{E}\_{y\sim Q\_\theta}\left[\sum\_{t=1}^{|y|} G\_t\\, \nabla\_\theta \log Q\_\theta(y\_t \mid s\_t)\right], \qquad G\_t = \sum\_{t'=t}^{|y|} r\_{t'},$$

minus the expectation of the score times the return-to-go. The zero-mean lemma and reward-to-go decomposition of [Section 14.8](06_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) make the form valid: rewards after token t depend on earlier actions only through the state, and a future score has mean zero given the past.

### Two Estimators and the State-Distribution Term <a id="opd-estimators" name="opd-estimators"></a>

| estimator | weight on token t | unbiased for | difference |
|---|---|---|---|
| return-to-go | $G\_t = \sum\_{t'\ge t} r\_{t'}$ | the sequence reverse-KL gradient | includes the state-distribution term |
| discount-zero per-token | $r\_t$ | the gradient at a fixed visited-state distribution | drops the state-distribution term |

The return-to-go form is unbiased for the sequence reverse KL: every future reward is credited to the tokens that caused it to be reached. The discount-zero form puts only the token's own $r\_t$ on its score, the gradient of per-token cross-entropy at fixed states; it is unbiased only if the visited states are held fixed. The difference is the state-distribution term. On the tabular toy the two estimators have cosine about 0.98 and relative difference about 0.3: the shorter estimator points nearly right while missing a third of the magnitude. The notebook checks the return-to-go gradient against finite differences to $10^{-8}$ and the KL identity to $10^{-10}$ with a random reference.

Offline and online distillation on the toy also differ in sample diversity and KL direction, so the figure is read only for its paired count: online lower reverse KL in 16 of 20 seeds in the author's run, re-measured rather than assumed. A truncated response has no end-of-sequence reward and must be counted; a stale rollout is partly off-policy and needs the ratio $\rho\_t$, clipped as in [Section 15.2](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) ([Eq. 15.2.9](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_ppo_clip)) or refreshed.

### The DAgger Bound and Compounding Error <a id="opd-dagger" name="opd-dagger"></a>

DAgger ([Dataset Aggregation](06_reinforcement-learning-02-exploration.md#subsec_il_dagger)) asks the expert to label the states the learner visits — exactly this construction with a teacher distribution in place of an action. The proposition of [Quadratic and Linear Error Growth](06_reinforcement-learning-02-exploration.md#subsec_il_error_bounds) has two conditions: (i) per-step disagreement on the expert's states, shortfall at most $\varepsilon T(T+1)/2 \le \varepsilon T^2$; (ii) disagreement on the learner's own states, at most $u\varepsilon T$ when one wrong step costs at most u. Offline distillation estimates divergence on the teacher's prefixes, controlling (i); on-policy distillation takes the expectation under the student's states, condition (ii).

This does not remove compounding error: the quadratic term belongs to the model where one deviation irreversibly loses the remaining reward. The section states which condition each method satisfies and shows the bound instead of claiming it vanishes. For a terminal reward in $[0, 1]$, regret is bounded by the total variation between P and Q, at most $\sqrt{D\_{\text{KL}}(P \Vert Q)/2}$ by Pinsker, and a hybrid argument over per-step variations gives the condition (ii) bound of [Section 14.5](06_reinforcement-learning-02-exploration.md#sec_imitation); neither argument is re-proved. On the toy, gradient descent reaches the teacher within total variation $10^{-6}$.

### Prefixes, Labels and Relatives <a id="opd-prefix" name="opd-prefix"></a>

Every arm is a choice of who generates the prefixes and who labels the tokens:

| method | prefix from | token label | divergence or signal |
|---|---|---|---|
| SFT | human corpus | hard human token | cross-entropy ([Section 24.2](08_finetuning.md#sec_lm_sft)) |
| sequence-level KD | teacher P | sampled teacher token | one-sample forward KL ([Section 26.1](#sec_lm_distillation)) |
| forward KL on teacher prefixes | teacher P | teacher distribution, top-k | $D\_{\text{KL}}(P \Vert Q)$ ([Section 26.1](#sec_lm_distillation)) |
| GKD with mixing α | student with probability α, teacher with $1 - \alpha$ | teacher distribution | generalized JSD with mixing α |
| on-policy distillation | student Q | teacher log-probability minus reference at every token | reverse KL $D\_{\text{KL}}(Q \Vert P)$ |
| GRPO | student Q, K samples per prompt | verifier scalar reward | clipped surrogate ([Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)) |
| self-distillation with privileged context (OPSD) | student Q, no hint in its prompt | teacher with privileged context | reverse KL with a privileged teacher |

The first four rows put the state on the teacher's or a human path, which the student will leave; the on-policy row puts it on the student's own path. GKD interpolates the prefix source with mixing coefficient α (the chapter writes α so β stays the KL coefficient). OPSD keeps the student's prefix but gives the teacher a privileged context such as a hint or a solution; the student prompt must never contain it (`d2l.privileged_prompt` asserts this), evaluation is question-only, and the teacher may copy an answer the student could not produce — a shortcut rather than a signal. The OPSD arm may be null and then stands as the cautionary example and baseline.

### The Cost Ledger against RL <a id="opd-cost" name="opd-cost"></a>

The hypothesis is that on-policy distillation buys the same accuracy as RL with a verifier at fewer generated tokens. At matched generated tokens the accounting differs in two ways. First, on-policy distillation needs one sample per prompt, while GRPO of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) needs K (8) per prompt for the group baseline, so one arm generates an eighth as many tokens per prompt at equal steps. Second, per sample it needs the teacher to score the student's sampled tokens: a prefill over the whole response, compute-bound at $2 N\_{\text{ne}}$ FLOPs per token, whereas student generation is memory-bound decode until the batch reaches the roofline ridge. The ledger of [Section 26.1](#sec_lm_distillation) charges both models' tokens and reports wall-clock beside FLOPs, because a layout can be cheaper in FLOPs and slower in wall-clock.

The head-to-head is at matched generated tokens, with evaluation on unseen templates, harder problems and GSM8K, the budget calibrated so the GRPO arm takes about one hour on one A100. `tab_lm_opd_cost` reports tokens to reach 80% of the best arm's final accuracy; equal steps are not equal work (64 responses per step vs GRPO's 128). The teacher copies its own errors too, so verifier accuracy is reported, never KL alone.

### The Reverse-KL Objective Derived as an MDP <a id="opd-derivation" name="opd-derivation"></a>

Let the state be $s\_t = (x, y\_{\lt t})$; the action is the next token $y\_t$; the episode ends at the end-of-turn token. The KL-regularized objective for policy Q with reference $\pi\_{\text{ref}}$ and the teacher as target is

$$\max\_Q\ \mathbb{E}\_{y\sim Q}\left[\log P(y\mid x)\right] - \beta D\_{\text{KL}}\left(Q(\cdot\mid x) \Vert \pi\_{\text{ref}}(\cdot\mid x)\right).$$

With $R(y) = \log P(y\mid x) - \log \pi\_{\text{ref}}(y\mid x)$, completing the square gives $Q^\ast \propto \pi\_{\text{ref}}\exp(R/\beta) = P^{1/\beta} \pi\_{\text{ref}}^{1-1/\beta}$. At β = 1 the reference exponent is zero and $Q^\ast = P$; at $\beta \to \infty$, $Q^\ast \to \pi\_{\text{ref}}$; at small β the optimum sharpens toward the teacher's modes.

The identity $D\_{\text{KL}}(Q\Vert P) = D\_{\text{KL}}(Q\Vert \pi\_{\text{ref}}) - \mathbb{E}\_Q[R]$ follows from $R = \log P - \log \pi\_{\text{ref}}$: adding $D\_{\text{KL}}(Q\Vert \pi\_{\text{ref}}) = \mathbb{E}\_Q[\log Q - \log\pi\_{\text{ref}}]$ gives $\mathbb{E}\_Q[\log Q - \log P] = D\_{\text{KL}}(Q\Vert P)$. Minimizing reverse KL is maximizing the objective at β = 1.

The per-token gradient is the policy-gradient theorem applied to the token MDP. With $Q(y) = \prod\_t Q(y\_t\mid s\_t)$ and $R(y) = \sum\_t r\_t$, $r\_t = \log P(y\_t\mid s\_t) - \log\pi\_{\text{ref}}(y\_t\mid s\_t)$, the regularizer's score-function term combines with the reward term's negative into the return-to-go $G\_t = \sum\_{t'\ge t} r\_{t'}$, and $\nabla\_\theta D\_{\text{KL}}(Q\_\theta\Vert P) = -\mathbb{E}\_{Q\_\theta}[\sum\_t G\_t \nabla\_\theta \log Q\_\theta(y\_t\mid s\_t)]$. The zero-mean lemma makes the suffix-sum credit valid: a future score has mean zero given the past.

The temperature scale is β: at $\beta \ne 1$ the per-token reward is divided by β, and the optimum interpolates teacher and reference. β = 1 is the natural unit; a sharper teacher has the same effect as smaller β. The exercise's general-β derivation is the check.

### The Dense Reward: Shape, Truncation and Scale <a id="opd-reward" name="opd-reward"></a>

The per-token reward $r\_t = \log P(y\_t\mid s\_t) - \log\pi\_{\text{ref}}(y\_t\mid s\_t)$ is dense: every sampled token receives a reward, and $G\_t$ sums the suffix. The teacher's high-probability, reference's low-probability token gets a positive reward; the reverse gets a negative reward; a token both assign alike gets near zero. The sum is the sequence log-ratio; its expectation under the student is the reverse KL estimate up to reference terms.

Four design points fix the reward's shape. **The reference**: $\pi\_{\text{ref}}$ is the sampling student (the "sampled" mode, so $r\_t$ is the per-token reverse KL increment) or a fixed S0 (the "full" mode, where the reward includes drift from S0). **The end of the episode**: a response cut by the length cap has no end token and no terminal reward, so its return is truncated; the estimator must add the truncation flag or the reward is biased. **The normalization**: suffix sums grow with length; a length-normalized reward or β's scaling changes the effective objective, and the chapter uses raw sums at β = 1. **The temperature**: the teacher's log-probabilities are at the target temperature; the first-token check with and without the empty think block is the template-scaling instance.

The reward's variance is the reverse KL estimator's variance: the sequence log-ratio's variance is $|y|\sigma^2$ for per-token variance $\sigma^2$, so suffix sums grow with length and the 512-token cap is the variance's cap. The dense reward's variance is smaller than the sparse verifier's because per-token log-probabilities are bounded with small variance. Template detail: Qwen3's non-thinking template inserts an empty `<think></think>` block that `d2l.CHATML_V1` does not, so first-token rewards differ; the cell prints the teacher's log-probability of the first 8 response tokens with and without the block, and the template equality check of [Section 27.1](11_agents.md#sec_lm_tool_calling) applies.

The reward's relation to the verifier's is the comparison's core: the teacher's reward is dense and includes its errors; the verifier's is sparse and exact. A wrong teacher rewards a wrong answer; a verifier punishes it. The teacher's accuracy is reported beside the student's, and verifier accuracy is reported, never KL alone.

### Return-to-Go and Discount-Zero Estimators in Detail <a id="opd-estimators-math" name="opd-estimators-math"></a>

The gradient is exact with $G\_t$ the suffix sum; the two estimators differ in which part of $G\_t$ they use. The **return-to-go** estimator uses $G\_t = \sum\_{t' \ge t} r\_{t'}$; the **discount-zero per-token** estimator uses $r\_t$ only. The current action changes the distribution of future states and hence expected future rewards; the return-to-go's weight includes that effect, the per-token weight does not. In the MDP this is the state-distribution term. The discount-zero estimator is unbiased only for the gradient at fixed states, not for the sequence reverse KL.

On the tabular toy the two estimators have cosine about 0.98 and relative difference about 0.3: the cheap estimator's direction is close but its magnitude misses the state-distribution term's share. The exact gradient is checked against finite differences to $10^{-8}$ and the KL identity to $10^{-10}$ with a random reference; `d2l.opd_loss(mode='full')` computes the return-to-go estimator, `mode='sampled'` the sampled version.

The score-function term $\hat G\_t \nabla\log Q$ has reward variance times score variance; a baseline $b(s\_t)$ reduces variance without changing the expectation. The natural baseline is the teacher's predicted future reward or a learned value — the critic the section says it does not need, because dense-reward variance is acceptable at notebook scale. A group baseline borrowed from GRPO would need multiple samples, but the method samples one response per prompt. When samples come from a stale policy $\mu \ne Q\_\theta$, the ratio $\rho\_t = Q\_\theta(y\_t\mid s\_t)/\mu(y\_t\mid s\_t)$ weights the score, clipped as in [Section 15.2](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) ([Eq. 15.2.9](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_ppo_clip)); the denominator must be the sampler's log-probability at the sampling version.

### DAgger, the Soft Teacher and the Error Bounds in Detail <a id="opd-dagger-detail" name="opd-dagger-detail"></a>

The DAgger setup has an expert and a learner trained on the expert's labels at the learner's states. Condition (i) bounds the per-step disagreement ε on the expert's states — behavior cloning's bound, shortfall at most $\varepsilon T(T+1)/2 \le \varepsilon T^2$; condition (ii) bounds it by $u\varepsilon$ on the learner's states, giving $u\varepsilon T$. Behavior cloning trains on expert states and leaves (ii) unverified; DAgger's loss is on the learner's state distribution and bounds (ii) directly. On-policy distillation's expectation is under the student's states with the teacher as soft expert, so it is the DAgger condition.

For a soft teacher, per-state disagreement can be total variation between the distributions; the hybrid argument sums per-step variations, and for a terminal reward in $[0, 1]$ the regret is bounded by the sum, with $TV(P, Q) \le \sqrt{D\_{\text{KL}}(P\Vert Q)/2}$ by Pinsker. The proof is [Section 14.5](06_reinforcement-learning-02-exploration.md#sec_imitation)'s and is not re-proved; the toy reaches the teacher within total variation $10^{-6}$.

What the bound does not say matters: it does not remove compounding error. The quadratic term belongs to the model where one deviation irreversibly loses the remaining reward (a wrong bracket ending an answer), where condition (ii) fails. For a soft teacher the student can leave and return, and the DAgger-like bound holds. Offline bounds (i) and can fail on the student's states (the first-bad-token jump); on-policy bounds (ii). The toy compares offline and online reverse KL over 20 seeds (online lower in 16 of 20 in the author's run, re-measured). The unseen-template and harder sets test the states the student's errors reach; the per-position KL (`fig_lm_opd_position_kl`) is the diagnostic, with the first-bad-token threshold $\log 10^{-3}$.

### Prefix Mixing, GKD, OPSD and Privileged Teachers <a id="opd-prefix-detail" name="opd-prefix-detail"></a>

The prefix/label table is the family's map: **SFT** human prefixes and hard labels; **sequence-level KD** teacher-sampled sequences and sampled tokens; **forward KL on teacher prefixes** the teacher's prefix and distribution; **GKD with mixing α** the student's prefix with probability α and the teacher's with 1−α, teacher distribution as label, generalized JSD as divergence; **on-policy distillation** student prefixes and the teacher's log-probability minus the reference's as reward; **GRPO** student samples and a verifier scalar; **OPSD** the student's prefix and a teacher with privileged context.

GKD's mixing interpolates: with probability α the prefix is the student's, with 1−α the teacher's; the loss is the generalized JSD with a separate mixing λ in the paper. The schedule moves α from the teacher's prefix (α = 0, offline forward KL) to the student's (α = 1, on-policy signal): reliable grading early, on-policy correction late. The endpoint α = 1 with reverse divergence is this section's method; α = 0 with forward divergence is [Section 26.1](#sec_lm_distillation)'s.

OPSD is the privileged-teacher variant: the student's prompt has no hint while the teacher's may contain one, a solution, or a fuller statement, and the teacher's log-probability of the student's tokens is the reward. `d2l.privileged_prompt` asserts the student's prompt has no privileged content, and evaluation is question-only. The risk is that the teacher copies an answer the student could not produce — a shortcut rather than a signal; the arm may be null and then stands as the cautionary example. Self-distillation with privileged context uses the student as its own teacher with more context.

The divergence choices are the table's last column. Prefix source and divergence direction are separate choices; the rows pick one point each in the product, and a method not in the table is a different cell.

### The Cost Ledger: Tokens, FLOPs and Wall-Clock <a id="opd-cost-detail" name="opd-cost-detail"></a>

Two bookkeeping differences: on-policy distillation samples one response per prompt while GRPO samples K = 8, so at equal prompts and steps GRPO generates eight times the tokens; and on-policy distillation scores each response with the teacher — a compute-bound prefill at $2 N\_{\text{ne}}$ FLOPs per token — while GRPO needs the verifier (cheap) and the group's sampling. The ledger charges $2 N\_{\text{ne}}$ per scored or generated token and $6 N\_{\text{ne}}$ per trained student token.

At matched generated tokens, one sample per prompt means on-policy sees more prompts for the same tokens; teacher scoring adds teacher FLOPs GRPO lacks. Worked step: 64 prompts × 512 tokens = 32,768 student tokens; teacher scoring at $N\_{\text{ne}}(8\text{B}) \approx 6.9 \times 10^9$ is $4.52 \times 10^{14}$ FLOPs; student training (1.7B, $N\_{\text{ne}} \approx 1.4 \times 10^9$) is $2.75 \times 10^{14}$; generation is $9.2 \times 10^{13}$ FLOPs, memory-bound. A GRPO step with 16 prompts and K = 8 of 512 tokens generates 65,536 tokens, twice the on-policy step; `tab_lm_opd_cost` compares tokens to 80% of the best final accuracy.

The all-in cost includes the teacher's generation where teacher samples are the data: on-policy teacher scoring is in the loop, the offline arm's top-32 cache is amortized, the sequence-level arm's samples are generated once. Comparing offline with on-policy must use the all-in column; `d2l.ComputeLedger` counts tokens and FLOPs, with teacher and student FLOPs in separate columns.

Wall-clock can disagree with FLOPs: student generation at batch 64 is memory-bound decode, teacher scoring compute-bound prefill, student training compute-bound forward-backward. Every FLOP axis has a wall-clock companion, and `d2l.PhaseTimer` records phase seconds.

The token budget is calibrated so GRPO takes about one hour on one A100; the on-policy arm uses the same generated tokens, not the same steps or wall-clock. Steps differ (on-policy 64 prompts per step, GRPO 16 prompts × K = 8). Memory: the 8B teacher at bf16 is about 16 GB; 23.3 GB resident is student plus teacher plus engine copy; above 38 GiB the micro-batch and `gpu_memory_utilization` shrink, or the teacher swaps to Qwen3-4B (8.04 GB bf16).

### Numerics, Log-Probabilities and the Trainer-Sampler Gap <a id="opd-numerics" name="opd-numerics"></a>

The reward is a difference of two log-probabilities, so its numerics are the log-probability computations' numerics. Teacher and student log-probabilities are log-softmaxes over 151,936 entries; in bf16 the log-softmax's error can dominate a near-zero per-token KL. The chapter computes the reward's log-softmax in fp32 over bf16 logits, and `d2l.token_logprobs` is checked against `F.cross_entropy(reduction='none')` to $10^{-6}$.

The trainer-sampler gap is the second fact: the engine that sampled the response and the trainer that computes its log-probability differ by kernels, precision and attention backend, so even at the same weights the log-probabilities differ by a bf16 gap. The on-policy reward uses the teacher's and reference's log-probabilities; the student's sampling log-probability is the score's denominator. A stale-sample ratio uses the trainer's current log-probability over the sampler's, and the denominator must be the sampler's at the sampling version. The notebook checks 32 sampled responses' trainer log-probabilities against the sampler's; the gap is the floor of any ratio-based correction, as in [Section 25.5](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rl_systems). vLLM's log-probabilities are recomputed under `no_grad` and charged to the ledger.

Template: Qwen3's non-thinking template inserts an empty `<think></think>` block and `d2l.CHATML_V1` does not, so first-token rewards differ; the cell prints the teacher's log-probability of the first 8 response tokens with and without the block, and teacher scoring must be at the student's tokenization of the same rendered text. The teacher's log-probability is at the target temperature, not the sampling temperature; the reference is at the same tokens and temperature. The KL identity check with a random reference to $10^{-10}$ and the `d2l.opd_loss` fixture to $10^{-10}$ are the numerical guards. Truncation: a response cut at 512 tokens has no end token, so its return omits an end term; truncated responses are counted and the truncation-bias exercise measures it.

### Evaluating On-Policy Distillation: Splits, Metrics and Claims <a id="opd-eval" name="opd-eval"></a>

The splits are the chapter's: the `chain` train split streamed for training; 500 problems each of `test_unseen_templates`, `test_harder` and GSM8K test (public). Unseen templates test generalization from training templates; the harder set tests length and complexity; GSM8K is the in-distribution number comparable with the literature.

Metrics: accuracy on the three splits (exact match on the extracted integer), mean length, per-token reverse KL to the teacher, unparsable fraction, generated tokens, teacher tokens, FLOPs and wall-clock. The KL is the teacher-student divergence estimate on student samples; KL alone is not the claim — the student can have low KL to a wrong teacher — so the teacher's accuracy is reported beside the student's.

Protocol: eight evenly spaced evaluations over a generated-token budget calibrated so GRPO takes about one hour on one A100; three seeds; AdamW at $10^{-4}$; rollouts at temperature 1.0, responses at most 512 tokens; greedy evaluation. The claim: on-policy distillation reaches the offline arm's accuracy at fewer generated tokens only if the paired interval excludes zero for at least two of three seeds and seed ranges do not overlap; otherwise "unresolved". `tab_lm_opd_cost`'s tokens to 80% of the best final accuracy is the headline.

Confounders controlled: the same S0 student (one-epoch SFT on 500 teacher samples), the same Qwen3-8B teacher, same prompts, tokenizer, data stream, optimizer, learning rate and splits. Arms differ only in the objective. The teacher's accuracy is the ceiling; the GRPO verifier is exact on training problems. The claim rule is paired bootstrap over the same items plus seed ranges; T1 claims are limited to code correctness and a written report, because 40 online steps on a 0.6B model give a change noise can swamp; T2's claim is the curve's separation. The manifest records revisions, tokenizer, template, S0 checkpoint (`lm-opd-student-sft0`), split seeds, sampling temperature, response cap, optimizer, seeds, token grid, and wall-clock and FLOPs.

### On-Policy Distillation in the Method Family <a id="opd-relations" name="opd-relations"></a>

Against **offline distillation**, the difference is the state distribution: offline uses teacher prefixes and forward KL; on-policy uses student prefixes and the per-token log-ratio. Against **sequence-level KD**, the difference is the label: the sample arm's label is the teacher's sampled token on teacher sequences; the on-policy arm's is the dense log-ratio at the student's own tokens. Against **SFT**, the on-policy teacher is a distribution with the reference's log-probability subtracted, SFT's a hard label. Against **GRPO with a verifier**, the reward is dense and from the teacher, not sparse and from a checker; the sample count is one per prompt, not K; neither has a critic.

The dense reward's virtue and vice are the teacher's: it labels every token the student produces, including recovery tokens the offline teacher's samples never contain, satisfying the DAgger condition and giving the token advantage; but the teacher is a model, not a verifier, so its reward includes its errors and biases (length, format, sycophancy), and a student distilled from it copies the teacher's style. The verifier's reward is exact but sparse; an RL with a verifier terminal reward plus a teacher per-token KL is the KL-regularized RL with the teacher as reference — the RLHF of [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo) with the teacher as reference. On-policy distillation as a final stage after RL can restore the teacher's style or calibrate; the reverse order is the staged pipeline's first stage. A distilled student can be the sampler for the test-time methods, and the cost ledger's comparison is the currency.

Temperature: the reward's log-ratio at temperature 1 versus a scaled temperature is β's; the default is 1, and a low-temperature teacher gives a sharp reward and a mode-seeking student.

### Worked Cases: The Estimators, the Budget and the Bounds <a id="opd-worked" name="opd-worked"></a>

A worked response of length 3: per-token rewards $r\_1 = 0.5$, $r\_2 = -1.0$, $r\_3 = 2.0$ (log-ratio nats). The returns-to-go are $G\_1 = 1.5$, $G\_2 = 1.0$, $G\_3 = 2.0$; the return-to-go estimator weights scores by $(1.5, 1.0, 2.0)$, the discount-zero estimator by $(0.5, -1.0, 2.0)$. The sequence reward's sum is 1.5; the score-function gradient is minus the sum of $G\_t \nabla\log Q(y\_t)$. Token 1's weight includes the future $-1 + 2 = +1$; token 2's includes $+2$; the discount-zero weights miss those state-distribution terms. The KL identity's check: $\sum\_t r\_t = 1.5$, and the identity test to $10^{-10}$ with a random reference is exact.

Budget: 64 prompts × 512 tokens = 32,768 generated student tokens per on-policy step; teacher scoring at $N\_{\text{ne}} \approx 6.9 \times 10^9$ is $4.52 \times 10^{14}$ FLOPs; student training at $N\_{\text{ne}} \approx 1.4 \times 10^9$ is $2.75 \times 10^{14}$ FLOPs; generation is $9.17 \times 10^{13}$ FLOPs (memory-bound wall-clock). A GRPO step with 16 prompts and K = 8 samples of 512 tokens generates 65,536 tokens, twice the on-policy step's. `tab_lm_opd_cost` compares tokens to 80% of the best final accuracy: one sample per prompt gives the on-policy arm more prompts per token; teacher scoring is its extra FLOPs.

DAgger bounds' numbers: with ε = 0.1 and T = 10, condition (i) bound $\varepsilon T(T+1)/2 = 5.5$ versus $\varepsilon T^2 = 10$; condition (ii) bound $u\varepsilon T = 1$ for u = 1; the linear bound is 5.5 times smaller at these numbers and the ratio grows with T. For a soft teacher, per-step total variation is the analogue of ε; Pinsker at $D\_{\text{KL}} = 0.02$ nats gives $\sqrt{0.01} = 0.1$. The two-estimator toy: cosine about 0.98, relative difference about 0.3, finite-difference check to $10^{-8}$, identity to $10^{-10}$. The position-KL threshold $\log 10^{-3}$ marks the first bad token.

### The Practical Protocol: Choosing an Arm and Checking It <a id="opd-protocol" name="opd-protocol"></a>

Start from the student's and teacher's checkpoints; first warm up S0: a one-epoch SFT on 500 teacher samples, committed as `lm-opd-student-sft0`, teaches the response format and gives a non-degenerate starting distribution. The raw base model's first-token rewards and parsable-answer rate are poor, and the on-policy reward on an unparsable response is the teacher's log-probability of gibberish.

Teacher scoring: the student samples at temperature 1.0 with at most 512 tokens; the teacher scores the sampled tokens with a prefill over the full sequence, computing each token's log-probability; the reward is teacher minus reference at the same tokens. The teacher's forward uses the same tokenization the student sampled; vLLM's log-probabilities are recomputed under `no_grad` and charged to the ledger. The teacher's memory (8B is 16 GB bf16) is the T2 constraint; the Qwen3-4B fallback is 8.04 GB; at T1 the Qwen3-1.7B teacher with 32-token response batches fits the 15 GiB slot.

Training: one sample per prompt, 64 prompts per step at T2; the loss is the return-to-go estimator; AdamW at $10^{-4}$; LoRA rank 16 on all linear layers (17,432,576 adapter parameters). The generated-token budget is calibrated so GRPO takes about one hour; eight evaluations; three seeds. The GRPO arm: K = 8, 16 prompts per step, the verifier's exact reward and the clipped surrogate of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr); the offline arm: teacher top-32 forward KL; OPSD: privileged-teacher reward with the no-hint assertion.

Checks before claims: KL identity to $10^{-10}$ with a random reference; return-to-go gradient against finite differences to $10^{-8}$ on the toy; token log-probabilities against `F.cross_entropy(reduction='none')` to $10^{-6}$; trainer log-probabilities of 32 responses against the sampler's; `d2l.opd_loss(mode='full')` against TRL's `GKDTrainer` at β = 1 on identical logits to $10^{-5}$ in fp32; first-8-token teacher log-probability with and without the empty think block. A failed check stops the run. Variants: `mode='sampled'` vs `mode='full'`, a stale rollout's ratio, a different teacher size, a temperature sweep.

### Open Problems in On-Policy Distillation <a id="opd-open" name="opd-open"></a>

- **Teacher errors.** A teacher is not a verifier; a wrong teacher's reverse KL is a wrong answer learned confidently. Remedies are a stronger or ensembled teacher, filtered data, or a verifier's reward mixed with the teacher's dense signal — KL-regularized RL with the teacher as reference and a verifier terminal reward, optimal toward the verifier and anchored at the teacher.
- **Variance reduction.** The return-to-go variance grows with length; a teacher-predicted or group baseline could reduce it, but the one-sample premise makes multi-sample baselines costly.
- **Teacher scoring cost.** A larger teacher's prefill can dominate the ledger; reductions are a smaller or distilled teacher, cached prefix KV, or a teacher head on student hidden states. The all-in column is the number to reduce.
- **Long traces.** The 512-token cap is short; reasoning traces are thousands of tokens, and variance and teacher scoring scale with length.
- **Scaling against RL.** At matched all-in FLOPs, which method is higher, and how do the asymptotes differ? The T2 one-hour budget is small; extrapolation is not a claim.
- **Safety and evaluation.** A distilled student copies the teacher's style and biases, and dense reward exploits (length, format, sycophancy) carry over; use the [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization) referee and report length, or mix a verifier's exactness.

### Checks, Tests and the Toy <a id="opd-checks" name="opd-checks"></a>

Checks group into identity, estimator, numerical and oracle tests. **Identity**: the KL identity to $10^{-10}$ with a random reference; the β = 1 optimum is the teacher; the general-β limits. **Estimator**: return-to-go gradient against finite differences to $10^{-8}$ on the toy; discount-zero cosine 0.98 and relative difference 0.3; sampled-mode variance; ratio's no-drift limit. **Numerical**: token log-probabilities against `F.cross_entropy(reduction='none')` to $10^{-6}$; trainer-sampler gap on 32 responses; first-8-token teacher log-probabilities with and without the empty think block; fp32 log-softmax. **Oracle**: `d2l.opd_loss(mode='full')` against TRL's `GKDTrainer` at β = 1 on identical logits to $10^{-5}$; `d2l.token_logprobs` against `F.cross_entropy`; `d2l.kd_topk_loss` from [Section 26.1](#sec_lm_distillation).

The tabular toy has vocabulary 3 and length 3, tables over 27 sequences, teacher log-probability minus reference as reward; the gradient is checked by finite differences on the 27-entry distribution. Tolerances are $10^{-8}$ for the finite difference and $10^{-10}$ for the identity. The position-KL diagnostic marks the first position exceeding $\log 10^{-3}$ as the first bad token; the flat-then-jump shape is offline distillation's failure. Identity and estimator tests are CPU fixtures; numerical tests need the models; oracle tests need the TRL install; training claims come after all. The list guards plausible-but-wrong results: a reward with the wrong sign, a reversed KL argument order, a template mismatch, a stale ratio's denominator.

### Variants and Extensions of On-Policy Distillation <a id="opd-variants" name="opd-variants"></a>

Variants change one of four choices. **Full-distribution** (`mode='full'`) scores the teacher's top-k distribution at the student's sampled prefixes and computes the reverse KL's gradient exactly there, removing sampling variance at the price of a top-k cache at the student's prefixes. **JSD** replaces reverse divergence with generalized JSD with mixing α (optimal α a hyperparameter; default is the reverse-KL α = 0 limit). **Forward-KL-on-student-prefixes** is a hybrid whose optimum is not the teacher unless the prefixes are the teacher's.

**Teacher reward forms**: the log-ratio (the section's), a uniform reference, a length-normalized (per-token mean) log-probability, or a length penalty; the teacher's temperature sets the reward's scale (β). The main arm uses the log-ratio at β = 1.

**Data source**: on-policy samples, mixed student/teacher prefixes (GKD), stale samples (with the ratio), or student samples with a privileged teacher (OPSD). **Multiple teachers**: a mean, a minimum (pessimistic, like reward-model ensembles of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization)), or a mixture. **Self-teacher** uses a later checkpoint or longer context. **Verifier-mixed** adds a terminal verifier reward — KL-regularized RL with the teacher as reference anchored toward the verifier, the PPO-RLHF reward of [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo) with the teacher's log-ratio as KL reference.

**Implementation**: a full forward over the response, a cached prompt prefix, or the teacher's head on the student's hidden states (feature-based, possibly wrong). A prefix cache is valid only if the template is prefix-stable. **Scale**: sizes, response cap, prompts per step, schedule, LoRA rank, seeds. **Safety**: debiased teacher reward (length residualization of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization)) or filtered samples; refusal behavior is the teacher's ([Section 25.7](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_safety)). The measured point is reverse KL at β = 1, one sample per prompt.

The final checklist: start from an S0 whose format the student can produce; sample once per prompt at temperature 1.0 with a response cap; score with the teacher under the student's template and tokenization, minus the reference; form per-token rewards and returns-to-go; take the score-function gradient; compare at matched generated tokens against offline and GRPO with three splits and three seeds; report teacher accuracy, student accuracy, length, KL and ledger; state the claim only under the paired-interval and seed-range rule. Worked numbers: suffix sums $(1.5, 1.0, 2.0)$ vs $(0.5, -1.0, 2.0)$, 32,768 generated tokens, $4.52 \times 10^{14}$ teacher FLOPs, cosine 0.98, relative difference 0.3, bounds at ε = 0.1 and T = 10, Pinsker at KL 0.02. The scope is one student-teacher pair and one prompt distribution.

### What the Notebook Measures <a id="opd-notebook" name="opd-notebook"></a>

The notebook asks whether, at matched generated tokens, offline distillation, on-policy distillation and GRPO compare as predicted on unseen templates and harder problems, and whether the ranking survives an all-in FLOP count. The T2 student is Qwen3-1.7B-Base with rank-16 LoRA (17,432,576 adapter parameters); the teacher is Qwen3-8B in non-thinking mode. Every arm starts from S0, a one-epoch SFT on 500 teacher samples teaching the `#### <integer>` format (`lm-opd-student-sft0`). Evaluation uses 500 problems each of `test_unseen_templates`, `test_harder` and GSM8K test (public); rollouts at temperature 1.0, at most 512 tokens, greedy eval; eight evaluations where GRPO takes about one hour on one A100; three seeds, AdamW at $10^{-4}$.

The arms are offline distillation (teacher top-32 forward KL with `d2l.kd_topk_loss`); on-policy distillation (one sample per prompt, 64 prompts per step, `d2l.OnPolicyDistiller(mode='sampled')`); GRPO (K = 8, 16 prompts per step, `d2l.grpo_train`); and OPSD (`teacher_context='privileged'`). Checks are the KL identity, `d2l.token_logprobs` against `F.cross_entropy(reduction='none')` to $10^{-6}$, the 32-response trainer-sampler comparison, `d2l.opd_loss(mode='full')` against TRL's `GKDTrainer`, and the first-8-token template check.

The claim: on-policy distillation reaches the offline arm's accuracy at fewer generated tokens only if the paired interval excludes zero for at least two of three seeds and seed ranges do not overlap; otherwise "unresolved". Each evaluation reports accuracy on the three splits, mean length, per-token reverse KL, unparsable fraction, generated and teacher tokens, FLOPs and wall-clock. Reused pieces include `d2l.grpo_train`, `d2l.verify_math`, `d2l.sample_responses`, `d2l.sync_weights`, `d2l.token_logprobs`, `d2l.kd_topk_loss`, `d2l.ComputeLedger`, `d2l.make_problems`, `d2l.sft_train`, `d2l.add_lora` and `d2l.paired_bootstrap`.

The T1 reduction (`scale='t1'`) uses student Qwen3-0.6B-Base with LoRA and teacher Qwen3-1.7B, GRPO 12 steps and on-policy 40 steps on 100 problems per split, rebuilding plots from the committed T2 logs. Its checks are the `opd_loss` fixture and two toy checks plus a written report — no gain threshold, because 40 online steps on a 0.6B model give a change noise can swamp. Above 38 GiB the teacher swaps to Qwen3-4B (8.04 GB bf16).

<!-- Figure slot: fig_lm_opd_toy: the tabular toy, offline against online reverse and forward KL over 20 seeds. -->
<!-- Figure slot: fig_lm_opd_position_kl: per-position reverse KL of student samples, with the first-bad-token threshold at log 1e-3. -->
<!-- Figure slot: fig_lm_opd_tokens: accuracy against generated tokens for the four arms. -->
<!-- Figure slot: fig_lm_opd_flops: the companion FLOPs panel. -->
<!-- Figure slot: fig_lm_opd_kl: the companion reverse-KL-to-teacher panel. -->

### Summary <a id="summary-2" name="summary-2"></a>

- On-policy distillation samples y from the student and rewards each token by $r\_t = \log P(y\_t\mid s\_t) - \log\pi\_{\text{ref}}(y\_t\mid s\_t)$; the sequence reward makes reverse KL the KL-regularized objective at β = 1, whose optimum is the teacher ($Q^\ast \propto \pi\_{\text{ref}}^{1-1/\beta}P^{1/\beta}$).
- The exact gradient uses the return-to-go $G\_t = \sum\_{t'\ge t} r\_{t'}$; the discount-zero estimator drops the state-distribution term (toy: cosine ≈ 0.98, relative difference ≈ 0.3); finite-difference check $10^{-8}$, KL identity $10^{-10}$; stale rollouts need the clipped ratio.
- DAgger: offline bounds condition (i) on teacher states ($\varepsilon T^2$), on-policy condition (ii) on student states ($u\varepsilon T$); soft-teacher regret $\le \sqrt{D\_{\text{KL}}/2}$ by Pinsker plus the hybrid argument; compounding error remains when one deviation irreversibly loses the reward.
- The prefix/label table places SFT, sequence-level KD, teacher-prefix forward KL, GKD (prefix mixing α, JSD), on-policy distillation, GRPO and OPSD; OPSD's privileged teacher must not leak its hint, evaluation is question-only, and the privilege can be a shortcut.
- Cost: one sample per prompt vs GRPO's K = 8, plus teacher scoring ($2N\_{\text{ne}}$/token, compute-bound) vs student decode and training ($6N\_{\text{ne}}$/token); 64 prompts × 512 tokens = 32,768 tokens per step, teacher scoring ≈ $4.52\times10^{14}$ FLOPs on 8B; the claim is tokens to 80% of best final accuracy, wall-clock beside FLOPs.
- Numerics: fp32 log-softmax over bf16 logits, checks to $10^{-6}$, trainer-sampler gap on 32 responses, template first-token check, truncation at 512 tokens counted, vLLM log-probabilities recomputed and charged.
- Evaluation: 500 each of unseen templates, harder problems and public GSM8K, eight evaluations over a generated-token budget, three seeds, paired intervals and seed-range rules (interval excludes zero in two of three seeds, else "unresolved"); T1 is a 0.6B reduction with code-correctness checks.
- Position: dense teacher reward vs verifier exactness; dense rewards copy the teacher's errors, biases and style; mixed RL with a verifier terminal reward and a teacher KL term is the composition; open problems include teacher error, variance reduction, scoring cost, long traces, scaling and biases.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(derive) The estimator gap.** For a length-3 response with per-token rewards $(0.5, -1.0, 2.0)$, compute the suffix sums $G\_t$ and the discount-zero weights, identify the missing state-distribution terms, and show the gradients coincide when future rewards do not depend on earlier actions.
1. **(derive) The optimum for general β.** Starting from $\max\_Q \mathbb{E}\_Q[R] - \beta D\_{\text{KL}}(Q \Vert \pi\_{\text{ref}})$, show that the optimum is $Q^\ast \propto \pi\_{\text{ref}}^{1-1/\beta} P^{1/\beta}$ for $R = \log P - \log \pi\_{\text{ref}}$, and check the limits β = 1 (the teacher) and $\beta \to \infty$ (the reference).
1. **(derive) The DAgger bound for a soft expert.** Reproduce the bound for a soft teacher that is a probability distribution rather than an action, and identify the model in which the quadratic term returns: which term of the hybrid argument becomes order $\varepsilon T^2$ when one deviation irreversibly loses the reward?
1. **(derive) The teacher-scoring FLOPs.** For 64 prompts × 512 tokens and an 8B teacher ($N\_{\text{ne}} \approx 6.9 \times 10^9$), derive the teacher's scoring FLOPs, compare with the student's training FLOPs at 1.7B, and compute the all-in FLOPs per generated token.
1. **(check) The two estimators on the toy.** On the tabular toy of vocabulary 3 and length 3, verify the return-to-go gradient against finite differences to $10^{-8}$, compare its direction and magnitude with the discount-zero gradient, and check the KL identity to $10^{-10}$.
1. **(measure) Sampled against full mode.** Run `mode='sampled'` and `mode='full'` at the same budget; report the reverse-KL estimate's variance, teacher tokens, FLOPs and wall-clock, and say what the full mode pays for removing sampling noise.
1. **(measure) Teacher size and truncation bias.** Compare Qwen3-4B and Qwen3-8B teachers at matched student and generated-token budgets; separately cut responses at 256 tokens and compare the estimator with and without the end-of-sequence reward; state the bias's direction and size.
1. **(open) On-policy distillation after RL.** Run the RLVR arm of the next section and then a final on-policy distillation stage; compare accuracy, response length and KL to the RL start and to the OPSD arm, and state what the final stage restores or loses.
## Training Reasoning Models <a id="sec_lm_reasoning_training" name="sec_lm_reasoning_training"></a>

After the reinforcement learning on checkable arithmetic of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr), the base model writes longer traces and its accuracy rises; after supervised fine-tuning on a stronger model's traces, the `<think>` format appears at once. Two responses to the same problem from the two checkpoints, with their lengths and the marker counts of `d2l.behavior_stats`, are the concrete example: the SFT model imitates the teacher's form from the first token, while the RL model has learned its form from rewards on problems it could solve. Which generalizes to templates the training never showed, at the same compute, is the open question.

### The Staged Pipeline <a id="reason-pipelines" name="reason-pipelines"></a>

A reasoning model is made by a pipeline of stages, each changing something different and measurable. Cold-start SFT fits a few thousand verified traces, usually a teacher's reasoning filtered by a verifier; RL with verifiable rewards adds a scalar correctness reward and a small format reward; rejection-sampling SFT samples from the policy, keeps verified-correct responses and fine-tunes on them; and distillation trains a smaller student on a larger model's traces or logits, the setting of [Section 26.1](#sec_lm_distillation). The four pipelines in the sources are:

| pipeline | stages | data | signal |
|---|---|---|---|
| R1-Zero | RL from the base model | prompts and generated responses | verifier scalar, no SFT |
| cold-start SFT then RL | SFT on verified traces, then RL | a few thousand verified traces, then verifier | cross-entropy on traces, then scalar correctness and format |
| SFT, RL, rejection-sampling SFT, RL | four stages | traces, generated verified samples | cross-entropy on selected correct samples and scalar correctness |
| distillation | SFT on a larger teacher's traces | teacher traces | cross-entropy on traces, no RL |

The RL stage is the GRPO objective, verifier and checkpoints of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr): the policy samples K responses per prompt, the verifier scores each with the canonical-answer check, the group advantages replace a critic, and the clipped ratio limits each update. The two stages added here are the SFT warm start (teacher traces) and rejection-sampling SFT (the policy's own correct samples). Each stage's data and signal are stated by the sources; the notebook measures what each stage changes.

### What RL from a Base Model Learns <a id="reason-rl-base" name="reason-rl-base"></a>

RL from a base model changes behaviours that can be counted: response length, the `<think>` format and answer line, the reflection-marker rate of `d2l.behavior_stats`, and pass@1. Large-k pass@k tests capability: a base may solve a problem under some sample, and RL may sharpen the sampling distribution without adding an ability. A rising marker count is therefore not evidence of a new internal algorithm; responses are inspected. The measured effects are length, format, marker rate and pass@1; pass@64 tests capability.

The signal is the group. For a binary reward with success probability p, a group of K responses carries a nonzero advantage only when mixed, with probability

$$P(\text{mixed}) = 1 - p^K - (1 - p)^K.$$

At K = 8 this is 0.149 at p = 0.02, 0.337 at 0.05, 0.832 at 0.2 and 0.992 at 0.5:

| p | $P(\text{mixed})$ at K = 8 |
|---|---|
| 0.02 | 0.149 |
| 0.05 | 0.337 |
| 0.20 | 0.832 |
| 0.50 | 0.992 |

A base model with pass rate near zero on `test_harder` produces all-zero groups and no gradient; difficulty is selected from the base's measured pass rate (a committed pilot) before blaming the optimizer. The check cell simulates 200,000 groups for $p \in \\{0.02, 0.05, 0.2, 0.5\\}$ and $K \in \\{4, 8, 16\\}$, matching the formula within three standard errors.

The group baseline of [Section 15.8](07_deep-reinforcement-learning-02-deep-q-networks.md#subsec_rl_sequences_group) is the group mean; leave-one-out of [Section 14.8](06_reinforcement-learning-04-baselines-and-variance-reduction.md#subsec_leave_one_out) removes its $(K-1)/K$ shrinkage; the divisor of [The Loss Divisor](06_reinforcement-learning-04-baselines-and-variance-reduction.md#subsec_pg_loss_divisor) decides length vs batch-token normalizing; the asymmetric band of [Asymmetric Clipping Bands](07_deep-reinforcement-learning-02-deep-q-networks.md#subsec_ppo_asymmetric) raises only the upper bound so rare tokens can grow. None is re-derived. `d2l.format_reward` has weight 0.1 beside the verifier; it is cheap to hack, so the notebook checks it saturates before accuracy moves. Truncation rate is reported separately, and entropy is tracked because it falls as the policy narrows.

### Rejection-Sampling SFT Is REINFORCE Without a Baseline <a id="reason-rft" name="reason-rft"></a>

Rejection-sampling fine-tuning samples responses from the current policy, keeps those the verifier marks correct, and fits them with the ordinary cross-entropy of SFT. Its expected gradient equals the policy gradient weighted by the reward: fine-tuning on correct samples is REINFORCE with no baseline. GRPO differs in three ways: it subtracts the group mean, keeping the negative evidence a rejected response supplies; it divides by the group standard deviation; and for a group of K its centered update is smaller by $(K-1)/K$ than the uncentered one. The four-prompt verifier toy of [Section 15.8](07_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) checks the identity: the exact RFT gradient equals the exact policy gradient to $10^{-12}$, and the GRPO-centered update equals $(K-1)/K$ times it at K = 2.

SFT is behaviour cloning ([Supervised Fine-Tuning as Behavior Cloning](06_reinforcement-learning-02-exploration.md#subsec_il_sft)): cross-entropy on the supervised tokens of kept traces, with the mask of [Section 24.2](08_finetuning.md#sec_lm_sft). Distillation is [Section 26.1](#sec_lm_distillation)'s: a teacher's traces or top-k logits train the student, and `d2l.ComputeLedger` counts both models' tokens.

### Prolonged RL, Resets and What Each Stage Changes <a id="reason-prolonged" name="reason-prolonged"></a>

Prolonged RL extends one arm threefold on its own GPU pair with no reset; accuracy plateaus while response length keeps growing and entropy falls. Reference resets restore the reference every $C/4$ FLOPs through `d2l.grpo_train_with_reset(policy, tasks, cfg, reset_every, reward_fn=None)`, with the trainer of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) unchanged; the reset variant runs at the T2 reduction. The stages change different diagnostics:

| stage | data | what changes | diagnostic |
|---|---|---|---|
| base | none | plain continuations, no think format | length, format, marker rate, pass@1 |
| SFT | about 4,000 verified teacher traces | the `<think>` format appears at once; length tracks the teacher | format rate, mean tokens, pass@1 |
| RL | verifier plus format reward | longer traces, reflection markers, pass@1 rises; entropy falls | length, marker rate, pass@1, pass@64, entropy |
| SFT then RL | 500 traces, one epoch, then RL at 10/90 FLOPs | the format comes from SFT, then the RL effects | the same panel |
| RFT | correct samples from the policy | its own correct samples are copied; no negative evidence | pass@1, pass@64, length, entropy |

Comparisons are at matched compute. The SFT arm is plotted twice, student-only and all-in, with the teacher's tokens counted in all-in FLOPs; equal steps or student-only FLOPs hide the teacher. Grid C is set in FLOPs from the measured ledger of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr); the SFT student-only curve is solid and the all-in curve dashed.

### The Staged Pipeline in Detail <a id="reason-pipelines-detail" name="reason-pipelines-detail"></a>

Each stage has a different data source, objective and cost: the **base** is a pretrained LM; **cold-start SFT** fits a few thousand verified teacher traces with cross-entropy (imitation); **RLVR** samples from the policy with scalar correctness and small format rewards, optimizing the clipped GRPO surrogate (verifier verdict); **rejection-sampling SFT** samples from the policy, keeps verified-correct responses and fits cross-entropy (imitation of itself); **distillation** trains a smaller student on a larger model's traces or logits (teacher distribution).

R1-Zero is RL from the base with no SFT: task prompts, responses sampled with the think-format prompt, verifier scoring, group advantage. The cold-start pipeline runs SFT on verified traces then RL. The four-stage pipeline adds rejection-sampling SFT between RL stages: passing RL samples become SFT data for the next RL stage. Distillation uses teacher traces and no RL. The notebook runs SFT, RL-from-base and SFT-then-RL at T3, with rejection-sampling SFT and reference resets at T2.

SFT changes the format first: `<think>` and `#### answer` markers appear after a few hundred steps, length tracks the teacher, accuracy reaches the imitation ceiling. RL from the base changes length (the reward correlates with length on training), answer rate, reflection markers and pass@1; it does not necessarily add capability the base lacked. Rejection-sampling SFT copies correct samples' text and drops negative evidence, and can shorten responses if the filter keeps the shortest. Compute allocation splits total C among SFT trace generation and training, RL rollouts and updates, and rejection-sampling sampling and SFT; R1-Zero allocates everything to RL, the cold-start pipeline a small SFT budget, the four-stage pipeline two RL rounds. Order matters: SFT-then-RL gets format from SFT, making the format reward redundant; RL-from-base learns format from the reward or prompt. Reproducibility fields are base and teacher revisions, SFT trace count, epochs and learning rate, RL GRPO settings, rejection-sampling rule, verifier rules and evaluation splits.

### Reasoning Formats and the `<think>` Contract <a id="reason-format" name="reason-format"></a>

A reasoning model's output is text with a structure: a thinking segment in `<think>...</think>`, an answer line (`#### <integer>` for the chapter's arithmetic), and the end-of-turn token. This **format** is a contract between prompt, output and verifier extraction. SFT and evaluation prompts use `d2l.CHATML_V1`; RL-from-base uses the plain-text prompt "Show your reasoning in `<think>` tags, then write `#### answer`" with no chat template. Template equality is checked in each arm; the verifier extracts the integer on the `####` line and the format reward pays for markers.

Format components are markers and parser tolerance: `<think>` tags open and close the reasoning, `####` precedes the answer, end-of-turn ends the response. The parser extracts the answer from the last `####` line and scores marker presence; `d2l.behavior_stats` counts `<think>`, `####`, answer presence and reflection markers. Missing end-of-turn is truncated; without `####`, answer-missing; with markers but a wrong answer, wrong. The diagnostic panel reports format rate, answer-missing rate and truncation rate.

The **format reward** has weight 0.1 beside the verifier's 0/1 correctness. Its virtue is early signal: before the policy can solve anything, it teaches the format. Its vice is hackability: emitting markers without reasoning earns it, and its maximum is reached before accuracy moves. The check is that it saturates before accuracy moves; if so, accuracy's rise must come from the verifier.

First tokens depend on the template: Qwen3's non-thinking template inserts an empty `<think></think>` block that `d2l.CHATML_V1` does not; the notebook prints the teacher's log-probability of the first 8 response tokens with and without the block, first-token rewards of a distillation depend on it, and training with the plain-text prompt while evaluating with the chat template is a distribution shift at the first token. The verifier's canonicalization reads the integer after `####`; a boxed or prose answer is a formatting miss even with correct reasoning, and the fallback (last number) is a lenient rule. Format-following is part of the metric set; a long incoherent trace is not reasoning whatever the markers, and pass@64 is the capability's substance.

### The Dynamics of RL from a Base Model <a id="reason-rl-dynamics" name="reason-rl-dynamics"></a>

RL from a base model's dynamics are the measured effects: length, format, marker rate, answer rate, entropy, pass@1 and pass@64. The **signal** is the group's advantage: for a binary reward with success probability p, a group of K carries a nonzero advantage only when mixed, $P(\text{mixed}) = 1 - p^K - (1 - p)^K$; at K = 8 the values are 0.149 at p = 0.02, 0.337 at 0.05, 0.832 at 0.2 and 0.992 at 0.5. A base with pass rate 0.02 on harder problems produces a mixed group one time in seven; the others have no gradient.

The **advantage's sign distribution** is the binary reward's: with m successes in K, successes get positive standardized advantage and failures negative; the successes' share is m/K, pushing success tokens' probabilities up and failure tokens' down. The $(K-1)/K$ shrinkage, leave-one-out and divisor are single-turn results restated.

**Length growth** is the first dynamical effect: responses grow because the verifier's reward correlates with correct traces' length, and positive advantages reward longer successful traces. Length growth is not necessarily reasoning growth; the mean length of correct and incorrect responses distinguishes them (incorrect length grows faster if the policy learns longer failures). The cap of 1,024 (2,048 for the teacher) bounds length; truncation rate is reported separately.

**Entropy's fall** is the second: token entropy falls as RL sharpens the distribution (the covariance formula of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)); lower entropy lowers sample diversity, the mixed-group probability at the extremes and pass@64 coverage.

**Capability versus sharpening** is the open question: a base may solve a problem under some sample, and RL may sharpen the distribution without adding ability. Pass@k at large k tests capability: the base's pass@64 is its coverage; the RL's pass@64 change is the ability change. If pass@1 rises while pass@64 is unchanged, the gain is sharpening; if pass@64 rises, capability or coverage changed. The notebook compares pass@1, pass@8 and pass@64 on the three splits with 200 problems and n = 64, using the pass@k estimator of [Section 27.5](11_agents.md#sec_lm_agent_eval) with problem-clustered intervals.

**Reflection markers** are counted by `d2l.behavior_stats`; a rising marker rate is surface behaviour, not evidence of an internal algorithm — responses are inspected, and the marker's correlation with correctness and length is the check. Group settings are GRPO's restatements (group mean, leave-one-out, divisor, asymmetric clip, format reward weight 0.1, KL coefficient, temperature 1.0, response cap); comparisons are at matched compute.

### Rejection-Sampling SFT: Derivation, Variants and Bias <a id="reason-rft-math" name="reason-rft-math"></a>

Rejection-sampling fine-tuning samples K responses per prompt from the policy, keeps those the verifier marks correct, and fits them with cross-entropy. Its expected gradient is the policy gradient weighted by the reward: for a response y with reward $R(y) \in \\{0,1\\}$, the loss's gradient is $\mathbb{E}\_{y\sim Q}[\mathbf{1}[R(y) = 1]\nabla\_\theta \log Q\_\theta(y)]$, the REINFORCE gradient without a baseline. The identity is exact when sampling is from the policy; the four-prompt toy of [Section 15.8](07_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) checks it to $10^{-12}$.

GRPO differs in three ways from RFT's uncentered REINFORCE: it subtracts the group mean, keeping the negative evidence RFT discards; it divides by the group standard deviation; and for a group of K its centered update is smaller by $(K-1)/K$ (the self-inclusion shrinkage).

**Filter variants**: **all-correct** keeps every verified-correct response (default); **best-of-K** the single best per problem; **shortest-correct** the shortest correct response; **majority** responses matching the group's majority answer; **diverse** correct responses with distinct answers or traces. The filters change the distribution: all-correct weights the conditioned distribution, shortest-correct shortens responses, best-of-K selects the sampled maximum.

**Bias and yield**: RFT's expectation is the REINFORCE gradient with reward one, the on-policy policy gradient with baseline zero. Its variance is the reward's variability; the missing baseline makes it larger than GRPO's, and the lack of negative evidence slows learning on wrong responses. Its data is the policy's conditioned distribution: rare successes yield few samples, with filter yield $1 - (1-p)^K$; at p = 0.02 and K = 8 this is $1 - 0.98^8 \approx 0.149$ per problem.

**Iterative** rejection sampling keeps the policy's correct samples and fits them, then iterates; repeated application can concentrate on modes or cover, depending on the filter. The T2 reduction's two rounds measure the iteration. **Fairness**: both RFT and GRPO pay K samples' generation per prompt; RFT trains on cross-entropy over kept samples, GRPO on the clipped surrogate over all K; the grid compares matched total FLOPs.

### Matched Compute and the FLOP Grid <a id="reason-compute" name="reason-compute"></a>

Comparisons use matched compute, with the ledger of Section 26.1: $2 N\_{\text{ne}}$ FLOPs per generated or scored token, $6 N\_{\text{ne}}$ per trained token, attention excluded, teacher tokens in the all-in count. Student-only and all-in differ by the teacher's trace generation for SFT and the teacher's scoring for distillation; the SFT arm is plotted twice (solid student-only, dashed all-in). RL-from-base has no teacher; SFT's all-in adds teacher trace generation at $2 N\_{\text{ne}}^{\text{teacher}}$ per generated token.

The FLOP grid C is set from the measured ledger of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr); evaluations occur every $C/8$ FLOPs on 500 problems per split; interpolation is log-linear (`d2l.compute_matched_grid`) and never extrapolates beyond measured points. Between measured points accuracy is linear in $\log(\text{FLOPs})$; comparisons read curves at the same FLOPs within the measured range.

**Compute split**: total C splits among SFT trace generation and training, RL rollouts and updates, and rejection-sampling sampling and SFT; the exercise minimizes all-in FLOPs for a target unseen accuracy. The 10/90 SFT-then-RL split (10% SFT, 90% RL) is the chapter's choice. Equal steps are not equal work: RL's K = 8 samples per prompt generate eight times the SFT's per-prompt tokens; the grid's FLOPs normalize the work. `d2l.ComputeLedger` counts generated tokens, trained tokens, teacher-scored tokens and training's $6 N\_{\text{ne}}$.

**Evaluation grid**: every $C/8$ FLOPs, eight points per arm, 500 problems per split, pass@1 (greedy and sampled), pass@8, pass@64, length, truncation, answer-missing, marker rate, entropy. Sampling at temperature 1.0 for pass@8/pass@64, greedy accuracy; pass@k at n = 64 on 200 problems for $k \in \\{1, 8, 64\\}$. Evaluation's tokens are evaluation cost, reported separately. **Claim rule**: the seen-unseen gap's difference must exceed twice the maximum seed spread of the T2 reduction (T3 has one seed) and the paired interval clustered by template must exclude zero; otherwise "not resolved at one seed".

### Evaluation: Seen/Unseen Gaps, pass@k and Seeds <a id="reason-eval" name="reason-eval"></a>

The splits are three: the seen distribution (training templates' problems), unseen templates (`test_unseen_templates`), and harder problems (`test_harder`), plus GSM8K test (public). The seen-unseen gap is the accuracy difference; its comparison between SFT and RL arms is the hypothesis. The unseen-template split tests generalization, the harder split length and difficulty, GSM8K the public benchmark number. Evaluation runs on 500 problems per split; pass@k claims on 200 problems with n = 64.

**Pass@k estimator**: with n samples and c correct, $1 - \binom{n-c}{k}/\binom{n}{k}$ is the chance at least one of k is correct ([Section 27.5](11_agents.md#sec_lm_agent_eval)). The evaluation reports pass@1 (greedy and sampled), pass@8 and pass@64; pass@64 is sampling coverage: high pass@64 with low pass@1 means the capability is in the support and sharpening is the issue. Intervals at n = 64 on 200 problems use the problem cluster and bootstrap; pass@1 accuracy is a proportion with a binomial interval.

**Seeds**: T3 has one seed per arm, T2 three. At T3 a difference is stated only if it exceeds twice the maximum seed spread of the T2 reduction and the paired interval (clustered by template) excludes zero; otherwise "not resolved at one seed". Intervals are the paired bootstrap over problems clustered by template from [Section 36.5](04_mdl-probability-statistics-05-statistics.md#sec_mdl_statistics). **Confounders**: templates are part of the arm (SFT, SFT-then-RL, RFT and evaluation use `d2l.CHATML_V1`; RL-from-base uses the plain-text prompt), teacher model and sampling parameters, student size (1.7B at T3, 0.6B at T2), trace counts and epochs, RL hyperparameters, optimizer. Claims compare only within the same evaluation settings.

**Metrics**: accuracy at 1 (greedy and sampled), pass@8, pass@64, mean tokens, truncation rate, answer-missing rate, marker rate, entropy; ledger FLOPs and wall-clock; checkpoint revisions. The table's rows are arms and columns metrics, read under the claim rule.

### Prolonged RL, Entropy Collapse and Reference Resets <a id="reason-resets" name="reason-resets"></a>

Prolonged RL extends an arm threefold on its own GPU pair with no reset; accuracy plateaus while length keeps growing and token entropy falls. Entropy falls because positive advantages concentrate on high-probability tokens (the covariance formula of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)); narrower samples agree more, the mixed-group probability at the extremes falls, and accuracy flattens. Length grows because the policy can extend the trace without accuracy gain.

The **reference reset** restores the KL reference every $C/4$ FLOPs through `d2l.grpo_train_with_reset(policy, tasks, cfg, reset_every, reward_fn=None)`; the trainer of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) is unchanged — the per-token KL penalty's reference is reset, not the policy. With penalty $\beta(\log\pi\_\theta - \log\pi\_{\text{ref}})$ per token (or the $k\_3$ loss), resetting $\pi\_{\text{ref}} \leftarrow \pi\_\theta$ zeroes the penalty at the current policy and measures drift from the reset point. If the drift penalty causes the collapse, the reset raises entropy and length growth; if the plateau is task difficulty, accuracy does not move. The reset differs from on-policy distillation: its reference is the current policy, the distillation's teacher is fixed.

**Entropy collapse** is the fall of token-level entropy over the vocabulary at sampled states. Remedies: asymmetric clip band, entropy bonus ($-\beta\_H H$), reference reset, higher temperature, or stopping before collapse. The notebook measures the reset and asymmetric clip; the entropy bonus is an exercise. The diagnostic's entropy and zero-variance group fraction are the symptoms; the claim is no accuracy gain past the plateau.

### Trace Data: Teachers, Filtering and Rendering <a id="reason-data" name="reason-data"></a>

The trace data's source is a stronger model's reasoning. The notebook's trace teacher is Qwen3.5-4B in thinking mode, sampling at temperature 0.6, top-p 0.95 and top-k 20, never greedy, producing about 4,000 verified traces with up to four per problem. Its samples are re-rendered through `d2l.CHATML_V1` for the student. Teacher revision, sampling parameters and template are provenance fields. Qwen3 and OpenR1 are Apache-2.0, DeepSeek-R1-Distill-Qwen-1.5B is MIT; derived weights of released reasoning models are not redistributed.

**Verification**: each sample is checked by the same exact-answer verifier as the RL reward; a correct verdict keeps the trace, a wrong one discards it. The 4,000 kept traces are the verified ones; the teacher's yield is the filter's cost. `OpenR1-Math-220k` optional traces have their own provenance and filter.

**Rendering**: teacher traces are generated under Qwen's thinking template; student training and evaluation use `d2l.CHATML_V1`, so traces are re-rendered and the student's tokenization replaces the teacher's. The length cap is 1,024 student tokens (2,048 teacher); the dropped fraction is recorded in the all-in ledger. The supervision mask is [Section 24.2](08_finetuning.md#sec_lm_sft)'s: assistant content plus end-of-turn is supervised, the prompt is not.

**Quality levers**: teacher size; trace count (4,000; 500 for the warm-up); length distribution (cap 1,024); verification exactness; problem coverage (train templates vs seen/unseen/harder splits); decontamination ((template, numbers) pairs disjoint between train and every test split, asserted by the generator). A student smaller than the teacher cannot fit its full reasoning. Stage data sources: cold-start SFT and distillation use teacher traces, RL uses the policy's samples, rejection-sampling the policy's correct samples; licences and provenance are manifest fields.

### Capability versus Sharpening: pass@64 and the Signal <a id="reason-capability" name="reason-capability"></a>

The open question — whether RL adds capability or sharpens the sampling distribution — is answered by pass@k at large k. Pass@1 is the probability one sample is correct; pass@64 is the probability at least one of 64 is correct. A base that solves a problem under some sample but rarely under one has high pass@64 and low pass@1: capability is in the support, and sharpening is the pass@1 change. If RL raises pass@1 while pass@64 is unchanged, RL sharpened the distribution; if pass@64 rises, sampling coverage changed.

**Estimator arithmetic**: with n = 64 samples and c correct, pass@64 is 1 if $c \ge 1$ and 0 otherwise; pass@8 is $1 - \binom{64-c}{8}/\binom{64}{8}$; pass@1 is $c/64$ (sampled) or greedy accuracy. The estimator's expectation is the true pass@k; intervals are over 200 problems (the problem cluster). Base vs RL compares differences at matched compute with the seed envelope and paired interval.

**Capability's ceiling**: pass@64's maximum is one; a base whose pass@64 is already high and pass@1 low leaves little capability to add and much sharpening to do. The pass@1 change can come from sharpening (correct samples' mass) or capability (support expansion); the three splits' pass@64 values for base, SFT and RL are the comparison.

**Marker rate is weaker evidence**: reflection markers are surface behaviour; a rising count is not evidence of a new internal algorithm. Responses are inspected, and the marker's correlation with correctness and length is the check. **Signal and capability**: p near zero gives no signal, high p gives signal but little capability to add; difficulty is calibrated to the base's pass rate (0.2–0.6). **Limits**: pass@64 at 200 problems and 64 samples costs 12,800 samples; the interval is wide, so "not resolved at one seed" applies.

### Practical Choices and Troubleshooting <a id="reason-troubleshoot" name="reason-troubleshoot"></a>

**Cold-start SFT**: about 4,000 traces (500 for SFT-then-RL), two epochs (one for warm-up), learning rate $10^{-5}$, 1,024-token cap, assistant mask. Diagnostics: format rate, mean tokens, pass@1; low format rate points to template or data, long length to mask or truncation.

**RL from the base**: K = 8, response cap 1,024, temperature 1.0, format reward weight 0.1, KL coefficient and clip; plain-text "Show your reasoning in `<think>` tags, then write `#### answer`". Diagnostics: mixed-group fraction, format-reward saturation, answer-missing, truncation, entropy, length, pass@1, pass@64. Troubleshooting:

| symptom | likely cause | check |
|---|---|---|
| all groups zero-variance from the start | base's pass rate near zero | pilot's pass rate; difficulty's calibration; cold-start SFT |
| format reward saturates before any accuracy move | the format's cheap reward; the accuracy's signal absent | the format reward's weight; the verifier's reward's variance |
| answer-missing rate high | the format's prompt; the extraction's mismatch | the prompt's instruction; the extraction's parser |
| truncation rate high | the length cap; the length's growth | the cap (1,024); the truncation's count; the response's length |
| entropy collapses | the update's size; the high-probability tokens' advantage | the entropy's curve; the asymmetric clip; the reset |
| length grows with no accuracy gain | the length's side effect; the reward's saturation | the length's curves of correct and incorrect; the plateau |
| pass@1 rises but pass@64 flat | the sharpening; no capability's change | the pass@64's value; the evaluation's seeds |

**Order**: signal first (mixed-group fraction), then format (saturation, answer-missing), then accuracy, then dynamics (length, entropy); rare mixed groups mean no signal whatever the optimizer. **Compute**: T3 two GPUs per arm; 1.7B fine-tuning state 27.5 GB; the 38 GiB fallback drops the cap to 768 and moves the arm to T2; RFT and reset are T2-only.

### The Reasoning Pipeline in Context: Related Methods and Comparisons <a id="reason-relations" name="reason-relations"></a>

The pipeline's stages are instances of earlier methods. **Cold-start SFT** is instruction tuning on the teacher's verified traces with the completion-only mask of [Section 24.2](08_finetuning.md#sec_lm_sft). **RLVR** is the GRPO of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) with the arithmetic verifier and format reward. **Rejection-sampling SFT** is self-training SFT whose gradient is policy gradient without a baseline; its relation to GRPO is the three differences the toy checks. **Distillation** is Section 26.1's and 26.2's: trace-based is sequence-level/teacher-prefix, on-policy is student-prefix dense reward. The stages are not a hierarchy: the four-stage pipeline's second RL consumes rejection-sampling data.

**Comparisons**: SFT vs RL at matched compute (seen-unseen gap); SFT-then-RL vs RL-from-base (warm start); RFT vs GRPO (baseline); distillation vs RL (dense reward's token efficiency, Section 26.2's hypothesis); reset vs no-reset (anchor's effect); prolonged vs short RL (plateau). Confounders are the earlier checks; the paired interval and seed rule are the claims'.

**Literature**: reasoning-model reports (R1-Zero, cold-start, Qwen3 post-training) are the pipeline table's sources; GRPO, DAPO, Dr. GRPO, GSPO and CISPO are the RLVR section's relatives; STaR-style self-training is rejection-sampling's relative; test-time methods are complements — capability bought with training or inference tokens. Against the agentic RL of [Section 27.4](11_agents.md#sec_lm_agentic_rl): reasoning's episode is single-turn with all tokens the policy's, the agent's multi-turn with observations masked; reasoning's verifier is the arithmetic checker, the agent's hidden tests; both share GRPO's core, group baseline and clipped surrogate. The common panel is accuracy, pass@k, length, truncation, entropy, KL, FLOPs.

### Worked Cases: Mixed Groups, Resets and the Grid <a id="reason-worked" name="reason-worked"></a>

**Mixed group's probability**: at p = 0.1 and K = 8, $1 - 0.1^8 - 0.9^8 \approx 0.5695$; at K = 32, $0.9^{32} = 0.034337$, $0.1^{32} \approx 0$, so $\approx 0.9657$; the check values 0.570 and 0.966 match. At p = 0.5, $1 - 2 \cdot 0.5^K$: 0.992 at K = 8, 0.875 at K = 4. Easy and hard ends need the larger group or a curriculum; the 200,000-group simulation matches within three standard errors.

**RFT–GRPO factor**: at K = 2, $(K-1)/K = 0.5$; the toy's exact RFT gradient equals policy gradient to $10^{-12}$ and the GRPO-centered update equals half it (general K: $(K-1)/K$, 0.875 at K = 8). Standardization: for binary rewards the expected standard deviation is the $w\_K(p)$ weight of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) (2.33 at p = 0.1, 1.96 at 0.3, 1.86 at 0.5, K = 8); standardization up-weights easy and hard prompts.

**Pass@k numbers**: with p = 0.3 and n = 8, pass@8 is $1 - 0.7^8 = 0.942352$; the evaluation at 200 problems with n = 64 uses the unbiased estimator $1 - \binom{n-c}{8}/\binom{n}{8}$. Pass@64 at n = 64 is the indicator of any correct sample; pass@1 at p = 0.3 is 0.3.

**Compute numbers**: the 1.7B student's full fine-tuning state is 27.5 GB; T3's two GPUs per arm leave about 10 GB per training GPU, so gradient checkpointing and the chunked loss are required; above 38 GiB the cap drops from 1,024 to 768 tokens. A step: 64 prompts × K = 8 × 1,024 tokens = 524,288 generated tokens; at $2 N\_{\text{ne}}$ with $N\_{\text{ne}} \approx 1.4 \cdot 10^9$ that is about $1.47 \cdot 10^{15}$ FLOPs for generation, and training at $6 N\_{\text{ne}}$ is about $4.4 \cdot 10^{15}$ FLOPs (attention excluded). SFT's teacher-trace tokens are in the all-in ledger. **Evaluation numbers**: 500 problems per split at eight evaluations; 200 problems with n = 64 for pass@k; $C/8$ cadence; log-linear interpolation; T3 one seed, T2 three.

### Open Questions: Training Reasoning Models <a id="reason-open" name="reason-open"></a>

- **Stage attribution.** Attribution is by arms differing in one stage; interactions (SFT's format affecting RL speed, RL's length affecting RFT data) are open; the claim is a difference's existence, not the mechanism.
- **Capability vs sharpening.** Pass@64 decomposes the change into support and mass; mechanism and scaling with compute are open.
- **Trace data source.** Teacher quality and errors bound the SFT ceiling; on-policy distillation uses student prefixes, trace SFT teacher prefixes — Section 26.2's trade.
- **One-seed claims.** T3's single seed, T2's envelope and the clustered interval are a compromise with compute; pass@64's cost, contamination and leakage limit the evaluation.
- **Length and entropy dynamics.** Which objective terms cause collapse and which remedy is principled is open; on-policy distillation's reverse KL and RL's KL penalty are the chapter's two anchors.
- **Complements.** Process reward models, test-time and sequential compute are the complements; whether capability comes from training tokens, data quality or test-time sampling is the chapter's overarching question.

### Limits of the Section's Evidence <a id="reason-limits" name="reason-limits"></a>

The comparisons are at one scale and one data family: generated arithmetic templates. Another domain (code, geometry, logic) has different verifiers, traces and difficulty distributions; `test_unseen_templates` and `test_harder` probe within arithmetic and do not replace a domain's own evaluation. T3's one seed and T2's three are a compute compromise; "not resolved at one seed" is honesty, not a guarantee the noise is small.

**Stage attribution**: arms differ in more than stage labels. The SFT's traces' teacher, the RL's plain-text prompt and the SFT's `d2l.CHATML_V1` differ; templates are part of the arm, so SFT-vs-RL includes a template effect. Teacher-trace generation cost is in the all-in ledger; matched compute is FLOPs accounting, and wall-clock ordering can differ because decode is memory-bound. **Verifier**: the arithmetic checker's exactness is the strength; coverage is [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)'s. A lenient verifier risks reward hacking; the format reward's 0.1 is cheap to hack and its saturation is the guard. Truncated and answer-missing responses both reward zero; diagnostics separate them.

**Data**: one teacher's reasoning; its errors bound the SFT ceiling; its style and biases are copied. 4,000 traces and the 500-trace warm-up are the chapter's numbers; the trace cap's dropped fraction is recorded; licences and redistribution restrictions are manifest fields. **Evaluation**: pass@64 at n = 64 on 200 problems is sampling coverage; its indicator is noisy at low pass rates; 500-problem intervals are binomial plus cluster. Greedy and sampled accuracy differ; claims are differences passing the rule, not absolute levels. **Generalization**: the seen-unseen gap is within arithmetic templates; a new domain needs verifier, traces and splits rebuilt.

### A Checklist for a Reasoning Training Run <a id="reason-checklist" name="reason-checklist"></a>

A reasoning training run's checklist is the section's fields. **Base**: model, revision, template, format contract (think tags, `####`, end of turn); base pass rate on the training distribution (difficulty pilot); base pass@64 on the unseen split. **Traces**: teacher (model, revision, thinking mode, temperature 0.6, top-p 0.95, top-k 20, never greedy), count (about 4,000; 500 warm-up), verification (exact verifier, keep rule), re-rendering, length cap (1,024; teacher 2,048), dropped fraction, licence. **SFT**: epochs, learning rate ($10^{-5}$), mask, sequence length. **RL**: GRPO settings (K = 8, group baseline, divisor, clip), format reward weight 0.1, temperature 1.0, response cap 1,024, KL coefficient, prompts per step, learning rate, optimizer, reset cadence ($C/4$). **Rejection sampling**: rounds (two at T2), filter, SFT settings. **Evaluation**: splits (seen, unseen templates, harder, GSM8K test), grid ($C/8$ FLOPs), 500 problems, 200 problems with n = 64 for pass@k, pass@1/8/64, length, truncation, answer-missing, marker rate, entropy, FLOPs ledger (student-only and all-in), seeds (T3 one, T2 three), claim rule. **Checks**: RFT identity, signal simulation, format reward on 12 strings, stub pass@8, (template, numbers) disjointness. **Licences**: checkpoint table.

Common failures: template mismatch, mask leak (prompt tokens in SFT loss), format-reward saturation, base pass rate near zero (no mixed groups), length-cap truncation, single-seed claims, omitted teacher tokens in the all-in ledger. Each has a check. The pipeline is the training-time source of capability; process supervision and test-time compute are the chapter's other two.

### Reading the Section's Claims <a id="reason-reading" name="reason-reading"></a>

The claims are seen-unseen gap differences between arms at matched compute, under the template-clustered paired interval and the seed rule. **Template**: SFT, SFT-then-RL, RFT and evaluation use `d2l.CHATML_V1`; RL-from-base uses the plain-text prompt. The SFT-vs-RL comparison includes the template difference; first-token distributions differ though the format contract is the same. **Compute convention**: the SFT curve is student-only and all-in, with teacher trace-generation tokens in all-in; comparing student-only SFT with RL is not matched all-in compute. Wall-clock is beside FLOPs because memory-bound decode can reorder phases. **Evaluation sampling**: pass@1 is greedy and sampled; pass@8 and pass@64 at n = 64 use the pass@k estimator on 200 problems; the 500-problem splits give accuracy. Pass@k assumes independent samples. **Seed rule**: T3 one seed; a difference needs more than twice the maximum T2 seed spread and a zero-excluding paired interval; otherwise "not resolved at one seed". **Capability**: pass@64 is coverage; a pass@1 rise with flat pass@64 is sharpening. The measured language is length, format, marker rate, pass@1, pass@64, not internal algorithm. **Scope**: arithmetic templates, one teacher, 1,024-token cap, trace count, licences.

### What the Notebook Measures <a id="reason-notebook" name="reason-notebook"></a>

The notebook asks whether, at matched compute, SFT on teacher traces (about 4,000 verified Qwen3.5-4B thinking-mode traces) or RL from the base generalizes better to unseen templates, and which stage buys pass@1 against pass@64. The T3 student is Qwen3-1.7B-Base; T2 uses Qwen3-0.6B-Base with three seeds. The arms are SFT (two epochs, learning rate $10^{-5}$), RL (GRPO K = 8, verifier plus 0.1 × `d2l.format_reward`, plain-text prompt) and SFT-then-RL (500 traces, 10/90 FLOP split); T2 adds rejection-sampling SFT and a reset variant every $C/4$. Comparisons use student-only and all-in FLOPs, the log-linear $C/8$ grid on 500 problems per split, template-clustered paired intervals and the T2 seed envelope; T3 states a difference only if it exceeds twice the maximum T2 seed spread, else "not resolved at one seed". Checks include the RFT identity, the 200,000-group signal simulation, the stub pass@8 ($1 - 0.7^8$ at p = 0.3) and the (template, numbers) disjointness assertion; traces over 1,024 student tokens (2,048 teacher) are capped with the dropped fraction recorded all-in.

| checkpoint | licence | use |
|---|---|---|
| Qwen3-1.7B, thinking and non-thinking | Apache-2.0 | live opening cell, 100 problems |
| DeepSeek-R1-Distill-Qwen-1.5B | MIT | live opening cell |
| OpenR1-Math-220k | Apache-2.0 | optional candidate traces with provenance |

<!-- Figure slot: fig_lm_reason_pipeline: the four pipelines as stages with their data and signal. -->
<!-- Figure slot: fig_lm_reason_passk: seen against unseen accuracy and pass@k by arm. -->
<!-- Figure slot: fig_lm_reason_flops: accuracy against student-only and all-in FLOPs, with the SFT arm drawn twice. -->

### Summary <a id="summary-3" name="summary-3"></a>

- A reasoning model is a staged pipeline — cold-start SFT on verified traces, RLVR with a small format reward, rejection-sampling SFT, distillation — with each stage's data and signal, and a contribution measured by arms differing in it.
- Format is a contract (`<think>`, `#### answer`, end turn); the 0.1 format reward teaches it early but saturates before accuracy; template first-token effects and answer-missing/truncation rates are diagnostics.
- RL from a base model changes length, format, markers and pass@1; mixed-group probability $1 - p^K - (1-p)^K$ (0.149, 0.337, 0.832, 0.992 at K = 8) calibrates difficulty; pass@64 separates capability from sharpening.
- Rejection-sampling SFT is REINFORCE without a baseline (identity to $10^{-12}$); GRPO differs by the group mean, standardization and $(K-1)/K$ shrinkage.
- Compute uses matched FLOPs ($2N\_{\text{ne}}$ per generated/scored, $6N\_{\text{ne}}$ per trained token), student-only and all-in curves, a log-linear $C/8$ grid with no extrapolation, and a 10/90 split.
- Prolonged RL plateaus while length grows and entropy falls; resets every $C/4$ relax the anchor; entropy remedies are asymmetric clip, entropy bonus, reset, temperature.
- Evaluation: 500 problems per split, pass@1/8/64 at n = 64 on 200 problems, template-clustered intervals, T2 three-seed envelope and T3 single-seed rule; trace data are Qwen3.5-4B verified traces re-rendered through `d2l.CHATML_V1`, capped at 1,024 tokens, disjointness asserted.
- Limitations: one arithmetic family, template confounds, verifier coverage, teacher errors and licences, pass@64 noise.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(derive) The signal probability.** Evaluate $1 - p^K - (1-p)^K$ at p = 0.1 for K = 8 and K = 32; check 0.570 and 0.966, and say which group size the easy and hard ends need.
1. **(derive) The RFT–GRPO factor at general K.** Show the GRPO-centered update equals $(K-1)/K$ times the uncentered one; evaluate at K = 2 and K = 8, and state the role of the standardization.
1. **(derive) The yield of rejection sampling.** Derive the probability of at least one correct sample in K and evaluate at p = 0.02, K = 8 (compare 0.149).
1. **(derive) The compute split.** On the committed FLOPs grid, find the split of SFT, RL and rejection-sampling SFT minimizing all-in FLOPs for a target unseen accuracy, using `d2l.compute_matched_grid`.
1. **(check) The RFT identity on the toy.** On the four-prompt verifier toy of [Section 15.8](07_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences), show the exact RFT gradient equals the policy gradient to $10^{-12}$ and the GRPO-centered update equals $(K-1)/K$ times it at K = 2.
1. **(check) The all-in ledger.** For 64 prompts, K = 8, 1,024-token responses and a 1.7B student, compute generated and trained FLOPs and the teacher's trace-generation FLOPs; compare student-only and all-in curves.
1. **(measure) Pass@1 against pass@64 by stage.** On `test_unseen_templates`, compute greedy accuracy and pass@64 for base, SFT, RL and SFT-then-RL; say which stage buys pass@1 and which pass@64.
1. **(measure) Saturation and trace length.** Find the step at which `d2l.format_reward` saturates and compare with the first accuracy gain; plot mean length against RL steps and say whether length plateaus before accuracy.
1. **(open) A shortest-correct RFT arm.** Add a T1 arm keeping the shortest correct sample per problem; report accuracy, mean length and pass@64 against the other arms.

## Verifiers and Process Supervision <a id="sec_lm_verifiers" name="sec_lm_verifiers"></a>

Two candidate solutions reach the same wrong answer by different routes; an outcome scorer rates them alike, while a step scorer finds the first wrong step in each. One `chain` problem with two candidates split into `Step k:` lines, and the Monte Carlo step labels under them, is the concrete example. An outcome reward model (ORM) reads the whole solution and returns one score; a process reward model (PRM) reads prefixes and scores each step, localizing the mistake at expensive labels. Who pays for those labels, and whether a scorer trained on one generator's mistakes works on another's, are the open questions.

### Outcome and Process Scorers <a id="prm-kinds" name="prm-kinds"></a>

A verifier can read the answer, the whole solution, or its steps:

| scorer | what it reads | trained on | what it localizes |
|---|---|---|---|
| outcome reward model | the whole solution | a correctness label, here the verifier's | the outcome only |
| process reward model | each prefix at a `Step k:` boundary | Monte Carlo or human step labels | the first wrong step, if the labels are good |
| generative verifier | the solution and its own critique | critique-then-verdict data, or zero-shot | the step named in the critique |
| exact verifier | the canonical answer | no learning | nothing beyond right or wrong |

The rows are ordered by label cost and localization. The exact verifier of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) is free per answer and says nothing about where a solution went wrong; the ORM adds a learned correctness score at the same granularity; the PRM reads prefixes. The backbone is Qwen3-0.6B with rank-32 LoRA and a scoring head (`d2l.ProcessScorer`, reading several positions, on the pattern of [Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models)); `d2l.split_steps` cuts at `Step k:` lines, falling back to blank lines.

### Monte Carlo Step Labels <a id="prm-labels" name="prm-labels"></a>

A step label estimates how likely the solution is to finish correctly from a prefix. Run K rollouts from each prefix, check each with the exact verifier, and let V be the true probability a rollout is correct. The **soft label** is the fraction correct, mean V, variance

$$\mathrm{Var}\left(\hat{V}\_K\right) = \frac{V(1 - V)}{K};$$

the **hard label** is the indicator that at least one rollout is correct, mean $1 - (1 - V)^K$, optimistic whenever $0 \lt V \lt 1$. At K = 8 its mean is 0.337 at V = 0.05 and 0.942 at V = 0.3; one million simulated labels at $V \in \\{0.05, 0.3\\}$ and $K \in \\{4, 8, 16\\}$ agree within three standard errors.

| K | S = 3 | S = 6 | S = 10 |
|---|---|---|---|
| 4 | 4 | 10 | 18 |
| 8 | 8 | 20 | 36 |
| 16 | 16 | 40 | 72 |

Labeling costs K rollouts from each of the $S - 1$ prefixes of length at most L: about $K L (S - 1)/2$ tokens (the table gives the factor in units of L), about 21 times the solution at S = 6 and K = 8. That dominates the T2 budget, so `d2l.mc_step_labels` charges every rollout to the ledger; if the budget does not fit, K drops to 4 and the problem count to 2,000.

A Monte Carlo-trained scorer learns the prefix's value **under the labeling generator**, not step correctness in the abstract. Step boundaries matter: solutions with fewer than 2 or more than 12 steps are dropped from PRM training, and the dropped fraction is reported.

### Credit Assignment along a Chain <a id="prm-credit" name="prm-credit"></a>

Write $V(s\_j)$ for the value of the prefix through step j, $V(s\_0)$ the prior success rate, $R = V(s\_S) \in \\{0, 1\\}$ the outcome. Along the chain, $V(s\_j) = \mathbb{E}[V(s\_{j+1}) \mid s\_j]$, a martingale, so the increments

$$\Delta\_j = V(s\_j) - V(s\_{j-1})$$

are step advantages: $\mathbb{E}[\Delta\_i \Delta\_j] = 0$ for $i \ne j$, and

$$\mathrm{Var}(R) = \sum\_{j=1}^{S} \mathbb{E}\left[\Delta\_j^2\right].$$

Local credit uses $\Delta\_j$ as the weight on step j's score instead of R; by the martingale property both, and the value baseline, have the same expected gradient. The variance ordering is not general: on the four-step chain the ORM-to-local variance ratios are 1.53, 1.12, 0.84 and 0.64 across steps, so local credit is noisier at the first and quieter at the last. A local step reward is the dense-against-terminal case of [Section 15.3](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized); a scorer used as an RL reward without a guard invites the hacking of [Section 15.8](07_deep-reinforcement-learning-02-deep-q-networks.md#subsec_rl_sequences_hacking), which is why this section reranks only.

The smallest case is four independent steps each correct with probability 0.8 over 16 outcomes: the identities hold to $10^{-12}$, $\mathrm{Var}(R) = 0.2418$, and the outcome weight, value baseline and local credit all have expected gradient 0.0819 at every step.

### Generative Verifiers and Calibration across Generators <a id="prm-calibration" name="prm-calibration"></a>

A **generative verifier** writes a critique before its verdict: it reads the candidate, names the step it disagrees with and why, then emits correct or incorrect. The critique is the localization, the verdict the label, one model does both. In the zero-shot instance one prompt asks the part's Qwen3.8-27B judge to critique step by step and then give a verdict; the first disagreement marks the step, and the exercise compares this with the trained scorers on MATH-500.

Two numbers summarize quality. **AUROC** is the probability a randomly chosen correct solution outscores a randomly chosen incorrect one; it measures ranking, which reranking needs. **ECE** (expected calibration error) is the weighted average gap between predicted probability and observed frequency across 15 confidence bins with reliability diagrams; it measures whether a score of 0.7 means correct seven times in ten. `d2l.auroc` and `d2l.ece` compute both.

Calibration is tied to the labeling generator. A scorer trained on labels from π estimates the continuation success rate under π; on a stronger generator the true rate is higher, so it under-estimates, and on a weaker generator it over-estimates. The direction is a prediction, tested on the three evaluation pools (Qwen3-0.6B, 1.7B, 4B). The process gain at best-of-16 on the training generator and its drop on the other two is the claim the notebook can state or fail to state.

### Verification as a Decision Problem <a id="prm-verifier-decision" name="prm-verifier-decision"></a>

A verifier maps a candidate x to a score s(x); the hidden label is $y \in \\{0, 1\\}$. An exact verifier returns y when the answer canonicalizes; a learned verifier estimates correctness probability. **Ranking** uses only score order to pick from a pool (AUROC). **Decision** maps the score to a label, $\hat{y} = \mathbf{1}[s(x) \ge \tau]$, and needs the score's scale (ECE).

The Bayes-optimal score is $V(x) = P(y = 1 \mid x)$. A proper scoring rule estimates V; a ranking loss estimates a monotone transform — enough for ranking, less than calibration. The process scorer targets $V(s\_j)$ at each prefix, the outcome scorer $V(s\_S)$; they can share a backbone and loss and differ only in labels.

For selection, n candidates each correct with probability p: a perfect scorer's accuracy is oracle pass@n, $1 - (1 - p)^n$; a coin's is p; a real scorer interpolates. At threshold τ, precision is $P(y = 1 \mid s(x) \ge \tau)$ and recall $P(s(x) \ge \tau \mid y = 1)$; a reranker ranks, the pool size fixing the operating point at the top-ranked candidate. Per-FLOP reporting keeps an expensive scorer from beating a cheaper one that ranks almost as well.

AUROC is the probability a correct candidate outscores an incorrect one, ties half: $\mathrm{AUROC} = P(s(X\_+) \gt s(X\_-)) + \frac{1}{2} P(s(X\_+) = s(X\_-))$. It is the Mann–Whitney statistic: $\mathrm{AUROC} = (W - n\_+(n\_+ + 1)/2)/(n\_+ n\_-)$ with W the sum of correct candidates' ranks; `d2l.auroc`'s brute-force pair count is the definition. The metric ignores calibration: scorers related by a strictly increasing transform have the same AUROC, so it cannot detect the predicted cross-generator shift. Threshold accuracy and AUROC relate only up to the threshold; the area is accuracy averaged over thresholds. Reranking uses ranking, the calibration study uses scale.

Verifier errors matter: if an exact verifier is wrong on a fraction ϵ of answers it canonicalizes and abstains on a fraction a, a scorer trained on its verdicts learns $P(y = 1 \mid x)$ distorted. For arithmetic and `chain`, ϵ = 0; for natural-language answers the disagreement report is the only evidence of its size, and claims are limited to families whose verifier is exact.

### Outcome Reward Models in Detail <a id="prm-orm-detail" name="prm-orm-detail"></a>

An ORM reads a full solution and returns one score: a language-model backbone with a scalar head. The head can read the final position's hidden state or pool designated positions, as `d2l.ProcessScorer` does. A head reading an earlier position sees a prefix and becomes a process scorer by accident; the notebook's ORM reads the final position.

The target is a binary correctness label $\hat{y} \in \\{0, 1\\}$ from the exact verifier. With one logit $z(x)$, binary cross entropy makes $\sigma(z)$ a calibrated correctness-probability estimate; squared error has the same minimizer, and the notebook uses cross entropy. A pairwise Bradley–Terry loss ([Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models)) gives the same ranking at a different scale; it is for preference-labelled reward models.

Labels come from the exact verifier on generator solutions, inheriting both the generator's and the verifier's mistakes: an unusual correct route the canonicalizer misses gets a wrong label, and a 1–2% false-negative rate is 1–2% label noise. A scorer trained on one generator's labels extrapolates on another — what the cross-generator study tests.

Three biases recur. **Length**: the training length–correctness correlation is copied, so a scorer trained on correctness alone can prefer long solutions even when wrong. **Format**: format correlates with correctness in training, so the scorer reads format cues. **Position**: the answer's location varies, and a last-position scorer can be influenced by tokens near the end.

Bias appears as calibration failure: a scorer outputting 0.8 for every solution has small loss but useless ranking; a perfectly ranking scorer shifted by a constant has perfect AUROC and bad ECE. Both ranking and calibration are reported.

An ORM's localization is the outcome only: two wrong solutions with different mistakes get the same label, and more data on the same labels cannot teach localization. A process scorer is the same architecture with labels at every boundary. Used for reranking, the ORM is a selection rule bounded by oracle pass@n and its own accuracy; used as an RL reward it inherits the overoptimization of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization) — the notebook reranks only.

### Monte Carlo Label Statistics in Detail <a id="prm-label-noise" name="prm-label-noise"></a>

Fix a prefix s and let $V = P(\text{correct continuation} \mid s)$ under the labeling generator. K independent rollouts give indicators $Y\_1, \dots, Y\_K \sim \mathrm{Bernoulli}(V)$; the soft label is $\hat{V}\_K = \frac{1}{K} \sum\_i Y\_i$, unbiased with variance

$$\mathrm{Var}(\hat{V}\_K) = \frac{V(1 - V)}{K}.$$

The worst case is $V = \frac{1}{2}$, variance $\frac{1}{4K}$; a uniform guarantee of standard error below ϵ needs $K \ge \frac{1}{4\epsilon^2}$ — 100 for 0.05, 400 for 0.025. Pointwise at V = 0.05, $K \ge 19$; at V = 0.3, $K \ge 84$.

The hard label is $H\_K = \mathbf{1}[\sum\_i Y\_i \ge 1]$, mean $1 - (1 - V)^K$, bias

$$b\_K(V) = 1 - (1 - V)^K - V = (1 - V)\left[1 - (1 - V)^{K-1}\right].$$

The bias is zero at V = 0 and 1 and positive between; it is maximized at

$$V^\ast\_K = 1 - K^{-1/(K-1)},$$

with maximum bias $(1 - V^\ast\_K)(K - 1)/K$. At K = 8, $V^\ast\_8 \approx 0.257$, bias about 0.650; at V = 0.05 the bias is 0.287 and at V = 0.3 it is 0.642 — largest where a step is moderately likely correct. The hard variance $(1 - (1-V)^K)(1-V)^K$ vanishes at the boundaries: hard error is bias, soft error is variance; PRM-hard and PRM-soft are compared at the same rollout cost.

Under square loss, $\mathbb{E}[(\hat{V} - V)^2] = \mathrm{Var}(\hat{V}) + (\mathbb{E}[\hat{V}] - V)^2$; soft adds $V(1-V)/K$ to target noise, hard adds the bias squared. At K = 8 the two can be comparable.

Prefix labels from shared rollouts are correlated: K rollouts from $s\_j$ run to the end also label deeper prefixes. The section runs fresh rollouts from each prefix to keep the binomial calculation exact, paying $K L (S-1)/2$ tokens. Label meaning depends on the generator: the label estimates $(\pi, s)$, not s; a PRM trained on π's labels is calibrated for π, and its miscalibration on stronger or weaker generators is the prediction the three pools test.

### Aggregating Step Scores <a id="prm-aggregation" name="prm-aggregation"></a>

A process scorer returns a score at each step boundary; the three aggregations are minimum, product and last. With scores $v\_1, \dots, v\_S$ and $v\_S$ the final boundary: **last** is $v\_S$; **minimum** is the smallest $v\_j$; **product** is the product over boundaries (every boundary after the first line).

**Last** is the outcome-level aggregation: one position, equal to an ORM with the same backbone, cheapest and localizing nothing; if last won, process labels would have bought nothing.

**Minimum** asks whether every step cleared the bar: one low score sinks the solution, so it is sensitive to a single bad or noisy step. Its argmin is the blamed step and the localization metric; a soft label of 0.2 at K = 8 is consistent with true values 0.02 to 0.5. Its variance is that of an extreme order statistic.

**Product** multiplies scores, so the log product is a sum of log scores. On (0.9, 0.4, 0.8, 0.7): minimum 0.4, product 0.2016, last 0.7; on (0.6, 0.6, 0.6, 0.6): 0.6, 0.1296, 0.6. It penalizes long solutions twice: at 0.8 per step the product is $0.8^S$ (0.41 at S = 4, 0.17 at S = 8, 0.012 at S = 20) while minimum stays 0.8; the normalized variant is the geometric mean.

The product has an exact reading when scores are conditional probabilities: if step k is correct with probability $q\_k$ independently and $V(s\_j) = q\_{j+1} \cdots q\_S$ with $V(s\_S) = 1$, the product of boundary scores is $\prod\_k q\_k^{k-1}$ — a late failure gets a higher exponent because it appears in every earlier boundary's value. The product of ratios $V(s\_j)/V(s\_{j-1})$ is $\prod\_k q\_k$, the joint correctness probability.

A worked comparison shows the aggregation changes the selected candidate:

| candidate | step scores | minimum | product | last |
|---|---|---|---|---|
| A | 0.9, 0.9, 0.2, 0.9 | 0.2 | 0.1458 | 0.9 |
| B | 0.6, 0.6, 0.6, 0.6 | 0.6 | 0.1296 | 0.6 |

Minimum picks B; product and last pick A. All three lie in [0, 1] only if outputs are probabilities; a ranking-loss scorer has arbitrary scale and is reported with minimum, invariant to monotone transforms.

### Training the Process Scorer <a id="prm-training" name="prm-training"></a>

The process scorer is trained on prefix-label pairs from a five-stage pipeline — sample, cut, label, filter, fit. The model is the ORM's backbone, Qwen3-0.6B with rank-32 LoRA and a scoring head (`d2l.ProcessScorer`), so the comparison is of labels.

The **solution pool** comes from the labeling generator: four solutions per problem, non-thinking mode, GSM8K and `chain` in a 1:1 mix. `d2l.split_steps` cuts at `Step k:` markers, falling back to blank lines; solutions outside 2–12 steps are dropped and the fraction reported. A boundary is the last token of the step's line; a causal check permutes tokens after a boundary and confirms the score is unchanged to $10^{-5}$ fp32.

The **labels** are the soft and hard Monte Carlo labels at K = 8 for both, so the arms differ only in target. The loss is binary cross entropy on the logit against target t: the soft minimizer is the conditional mean, the hard one the biased probability.

The **positions** are not exchangeable: early boundaries have low value, late ones high, so the target's mean drifts; the shared head fits both ends, and per-position calibration is reported. Class balance is skewed; cross entropy handles it, and AUROC is reported per position and pooled.

The **leakage** contract: a SHA-256 of each problem's text in a split manifest; training problems disjoint from evaluation and labeling problems. The labeling generator is one of the three evaluation generators (Qwen3-1.7B), so the scorer is evaluated on the generator whose labels it trained on. Problems are shared across the three generators on purpose, while train and evaluation sets stay disjoint.

The **optimization** is small: one epoch, learning rate $10^{-4}$, three seeds, rank-32 LoRA and a fresh linear head; about 8,000 problems give about ten boundaries per solution. Held-out AUROC is reported per seed; a seed differing by more than the paired interval is unstable, not averaged away.

### Reranking and the Verifier Cap <a id="prm-rerank-math" name="prm-rerank-math"></a>

Reranking picks the highest-scoring of n candidates. Its accuracy has two bounds: the **oracle** pass@n, $1 - (1 - p)^n$ for per-candidate accuracy p, and the **random** bound p. A simple interpolation for a scorer that selects a correct candidate with probability q when one exists and otherwise behaves like a coin is $\mathrm{acc}(n) = q\left(1 - (1 - p)^n\right) + (1 - q)p$. As n grows this saturates at q; the oracle keeps rising toward 1. The separation is the verifier cap: a scorer of quality q cannot convert more candidates into accuracy than q allows.

The notebook's best-of-16 claim is the difference between the process scorer's curve and the ORM's on the same pools, against random, the majority baseline of [Section 26.5](#sec_lm_parallel_tts) and the oracle; the per-FLOP comparison divides by tokens spent. A scorer winning at n = 16 but losing per FLOP is reported as a loss.

Selection variance uses a paired bootstrap over problems: the pool of 16 and both scorers' selections are fixed per problem and problem labels are resampled 1,000 times. Both scorers see the same candidates, so the difference is within-problem. A sign test over three seeds checks agreement; a split interval across seeds is inconclusive.

Cost has three terms: labeling FLOPs (K rollouts per boundary), training FLOPs ($6N$ per example), and inference FLOPs ($2N$ per candidate scored). A process scorer reading S boundaries costs one causal forward pass per candidate, not S; head evaluations are negligible, so the per-FLOP table uses $2N$ for both.

A final bound: with pool accuracy p and a perfect scorer, the gain over random is $1 - (1 - p)^n - p$; at p = 0.3 it is 0.21 at n = 2, 0.46 at n = 4, 0.64 at n = 8 and 0.70 at n = 16. An imperfect scorer realizes a fraction of that gain. n = 16 shows the largest gain and the ORM's saturation; n = 1 is the no-reranking baseline.

### Generative Verifiers in Detail <a id="prm-critique" name="prm-critique"></a>

A generative verifier writes a critique before its verdict: it reads the solution, names a step it disagrees with and why, then emits correct or incorrect. The critique is the localization, the verdict the label. The zero-shot instance asks the part's Qwen3.8-27B judge, in one prompt, to critique step by step then give a verdict; the first disagreement marks the step. The notebook compares this with the trained ORM and PRMs on MATH-500 in both prompt orders: critique-then-verdict and verdict-then-critique.

The **prompt** needs the solution with step markers, an instruction to name the first wrong step (or say none), and a readable output format. The parser reads the step index and last-line verdict; malformed answers count as "unparsed", with the rate reported next to accuracy. Prompt wording is part of the instrument; the prompt is fixed across the comparison and quoted.

**Critique-verdict agreement**: naming a wrong step then saying correct is inconsistent; saying correct with no wrong step is consistent. The four cells are crosstabulated. On `chain` the critique's localization is compared with the known first-wrong step, and the trained scorers' argmin localization on the same items.

Two biases are measured: **position bias** (the judge prefers the solution shown first or last; each pair is presented in both orders and a winner counted only if the verdict does not flip) and **self-preference** (the per-generator table shows the pattern). Both are properties of the judge and change with the prompt.

Cost is tokens: a critique costs hundreds of tokens per candidate, a trained scorer one forward pass and a head. The per-FLOP comparison charges every verifier token, so a zero-shot judge winning accuracy at ten times the tokens loses per FLOP. A fluent critique is not evidence of accurate verification; localization agreement and verdict accuracy are the only evidence.

### Calibration across Generators <a id="prm-crossgen" name="prm-crossgen"></a>

A Monte Carlo label is a continuation's success rate under the labeling generator, so the target depends on the generator as well as the prefix. Write $V\_\pi(s)$ for the success probability under π. A scorer trained on labels from π_mini learns $V\_{\pi\_\text{mini}}$; on a stronger generator the true rate is higher, so it **under-estimates**, and on a weaker generator it **over-estimates**. The direction is a prediction, tested on the three pools (Qwen3-0.6B, 1.7B, 4B): a 1.7B-trained scorer should under-estimate on 4B and over-estimate on 0.6B candidates.

The prediction needs pointwise domination, $V\_{\pi'}(s) \ge V\_\pi(s)$ for every prefix, to be a theorem; real generators need not dominate pointwise, so it is a statistical prediction about the average, tested with an interval; a pair with the other sign is a counterexample.

AUROC is invariant to strictly increasing transforms, so a scorer that ranks the same under both generators has the same AUROC even when its scale is wrong; the shift appears in ECE, the reliability diagram and the mean score gap. AUROC degrading is a ranking problem; AUROC holding with ECE growing is a scale problem recalibration can fix.

Recalibration needs a few labelled examples from the target generator: **Platt scaling** (affine map on the logit), **isotonic regression** (monotone step map), **importance weighting** by the likelihood ratio. Platt needs a few hundred labels, isotonic more and can overfit the tails, and the ratio is hard to estimate in token space. The claim is on the raw scorer without recalibration; recalibrated numbers are the best case a deployment could reach.

The shift has a **ranking** side: a stronger generator's correct solutions can look surprising to a scorer trained on the weaker one, so AUROC is measured per generator; the direction is empirical.

### Process Supervision beyond Reranking <a id="prm-search" name="prm-search"></a>

The notebook uses scorers for reranking only, but the literature uses process scores further.

**Step-level search.** A beam of width b over S steps keeps the top-b partial solutions, scores each with the PRM and expands the best; best-first search pops the most promising partial. The cost is the scorer evaluations (bS, more than a reranker's n) and the gain is bounded by the same cap.

**Tree search with a value model.** The prefix value $V(s\_j)$ is a value function in the sense of [Section 15.3](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized): the probability of eventual success from the state. MCTS or best-first search using the PRM as value uses the scorer as a planning critic; exact values are consistent with the outcome by the martingale identity, an approximate scorer makes them inconsistent, and branching multiplies evaluations.

**Dense reward in RL.** A process scorer can supply $r\_t = \text{score}(s\_t) - \text{score}(s\_{t-1})$ or the advantage $\Delta\_j$ in place of the outcome reward of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr). When exact this is potential-based shaping — adding $\gamma V(s\_{t+1}) - V(s\_t)$ leaves the optimal policy unchanged, and $\Delta\_j$ has the same expected gradient as the outcome weight. When approximate, the policy optimizes the scorer's errors — the reward hacking of [Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization). Reranking only is the conservative response.

**Step-level credit for agents.** State value is episode success probability; a process scorer over states gives a dense signal where the outcome gives one bit. The `chain` family is the controlled instance; agentic settings change the state and add harness randomness, strengthening generator-dependence ([Section 27.4](11_agents.md#sec_lm_agentic_rl)).

**Localization for diagnosis.** The argmin step on a failed solution tells evaluation which step failed, and across failures its position gives a histogram of where the generator goes wrong — a cheap evaluation needing no search or training.

### Worked Cases: Labels, Aggregation and Reranking <a id="prm-worked" name="prm-worked"></a>

The label table at K = 8:

| V | soft SE | hard mean | hard bias |
|---|---|---|---|
| 0.05 | 0.077 | 0.337 | 0.287 |
| 0.10 | 0.106 | 0.569 | 0.469 |
| 0.257 | 0.155 | 0.907 | 0.650 |
| 0.30 | 0.162 | 0.942 | 0.642 |
| 0.50 | 0.177 | 0.996 | 0.496 |

The row at 0.257 is the hard label's maximum-bias point ($V = 1 - 8^{-1/7}$), bias 0.650. The soft standard error at V = 0.05 is 0.077, larger than the mean itself: one soft label of a rarely succeeding prefix is nearly useless alone.

The labeling cost factor $K(S - 1)/2$ in units of L:

| K | S = 3 | S = 6 | S = 10 |
|---|---|---|---|
| 4 | 4 | 10 | 18 |
| 8 | 8 | 20 | 36 |
| 16 | 16 | 40 | 72 |

At K = 8 and S = 6 the bill is 20L, twice K = 4 and half K = 16; K and S move it multiplicatively, which is why the notebook fixes K = 8.

The four-step chain of independent 0.8 steps: $V(s\_0) = 0.4096$, $V(s\_1) = 0.512$, $V(s\_2) = 0.64$, $V(s\_3) = 0.8$, $V(s\_4) = 1$; increments 0.1024, 0.128, 0.16, 0.2; $\mathbb{E}[\Delta\_j^2] = 0.0419, 0.0524, 0.0655, 0.0819$, summing to 0.2418 = Var(R); the identity holds to $10^{-12}$. The ORM-to-local ratios (1.53, 1.12, 0.84, 0.64) are finite-sample measurements on this chain.

Reranking follows from pass@n. At p = 0.3 the oracle accuracy is 0.51, 0.76, 0.94, 0.997 at n = 2, 4, 8, 16, gains over random 0.21, 0.46, 0.64, 0.70. With q = 0.8 the scores are 0.30, 0.468, 0.668, 0.814, 0.857, saturating at 0.86; the gap to the oracle at n = 16 is 0.14.

### Data Engineering and the Protocol <a id="prm-data-eng" name="prm-data-eng"></a>

The section's artifacts are three. The **label cache** (`lm-prm-mc-labels-v1`) stores one row per boundary: problem and solution identifiers, boundary index and step count, prefix last-token position and text hash, K, successful rollouts, soft and hard labels, generator revision and per-rollout verdicts. The hash makes it auditable; the stub engine recomputes 2,000 rows.

The **candidate pools** store, per problem and generator, 16 solutions with tokens and step splits, the exact-verifier label and scores computed once, keyed by problem, generator and sampling settings (temperature, top-p, max tokens) so every scorer reads the same candidates in the same order.

The **protocol tiers**: T0 analysis only (committed tables, pools, results, stub engine); T1 one live ORM and PRM-soft on 2,000 solutions, one seed, plus a 20-solution labeling demonstration; T2 the full PRM grid over $n\_{\text{train}}$ and seeds; T3 the three-generator evaluation with three seeds. A single GPU reproduces T0 and T1 and checks signs without retraining.

**Reporting fields**: per generator, best-of-n accuracy per n and scorer; AUROC, ECE, reliability diagram; unparsed rate and first-wrong-step agreement for the generative verifier; labeling, training and inference token ledger; dropped-solution fraction; seed-by-seed signs. A missing field is a field the claim cannot rely on.

### Limits of the Evidence <a id="prm-limits" name="prm-limits"></a>

The claims are bounded by what the notebook can vary. The **cross-generator direction** is tested on three pools from one family, not established as a theorem because the domination assumption is untested. The **training-generator gain** is what the design is powered for; drops on the other two show the gain is tied to the generator.

The **labels** are noisy at K = 8 (soft standard error 0.16 at V = 0.3); a larger K sharpens linearly in tokens, and the budget buys K = 8 and 2,000 problems. The **step filter** drops solutions outside 2–12 steps; claims do not extend to very short or very long solutions.

The **localization metric** rests on `chain`, where the first wrong step is known exactly; GSM8K has no exact step label. The **zero-shot generative verifier** is one prompt, one judge, one pass. The **per-FLOP** comparison charges $2N$ per candidate for every scorer, ignoring step count, favorable only in negligible head cost.

The **negative controls** let the reader trust the positive result: shuffled-label training should give AUROC 0.5, and shuffled steps should lose the advantage over the ORM; a positive claim without them is uncontrolled. Claims are **signs and intervals**: paired interval excluding zero and sign agreeing across three seeds; a straddling interval is no evidence.

### Open Questions <a id="prm-open" name="prm-open"></a>

The **labeling generator's role**: labels from one generator are calibrated for it; labelling with rollouts from the evaluation generator is expensive if it is large. Learning a correction from a few hundred target labels is the cheap alternative; whether that suffices is open. **Step granularity**: localization is relative to the cut; whether a finer grid is worth the cost, and whether a scorer transfers across cuts, is unsettled. **Dense reward safety**: a process scorer as RL reward inherits overoptimization ([Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization)); potential-based reading is exact only for an exact scorer; whether a KL-regularized objective keeps the policy calibrated is open. **Generative verifiers and self-improvement**: a critique-writing judge can generate scorer data, but the loop is only as good as its verdicts, with self-preference and position bias as failure modes.

### Checks and the Toy <a id="prm-checks" name="prm-checks"></a>

The checks: the four-step chain's martingale and variance identities to $10^{-12}$ and equal expected gradient 0.0819; a stub engine reproducing 2,000 labelings within three standard errors; a causal check that a boundary score does not depend on later tokens to $10^{-5}$ fp32; `d2l.ece` of 20,000 calibrated draws below 0.02; `d2l.auroc` equal to brute-force pair count; `d2l.select_by_score` with a perfect scorer equal to $1 - C(m - c, n)/C(m, n)$ against `d2l.pass_at_k` of [Section 18.4](02_pretrained.md#sec_lm_scoring) to $10^{-9}$. Run pure-function AUROC/ECE first, then the stub labels, the causal check, the selection identity, then scorer training.

Toy numbers: soft standard error 0.162 at V = 0.3 and K = 8; hard mean 0.942 and bias 0.642; labeling cost 20L at S = 6 and K = 8; squared increments sum to 0.2418; the interpolation model at q = 0.8, p = 0.3 saturates at 0.86.

### Scorers, Arms and Ablations <a id="prm-arms" name="prm-arms"></a>

The **exact verifier** is label source and oracle; the **ORM** puts the outcome label at the final position; **PRM-hard** and **PRM-soft** have the same backbone with Monte Carlo labels at every boundary; **random** selects uniformly; **majority** is self-consistency ([Section 26.5](#sec_lm_parallel_tts)) with no scorer; **oracle** is knowable only in the labelled pools and drawn dashed.

The arms isolate comparisons: PRM vs ORM at the same backbone, tokens and pools isolates the step-level labels; PRM-hard vs PRM-soft isolates the label target at the same K; PRM vs majority isolates the learned scorer over self-consistency; random and oracle bracket ranking. The **ablations**: shuffled labels should give AUROC 0.5; shuffled steps should collapse the localization advantage; truncated prefixes test whether step labels carry information beyond the outcome. The **position analysis** reports per-boundary label mean, calibration and AUROC. **Statistics** are paired and seeded: same 16 candidates, per-problem difference, bootstrap over problems, three seeds, sign across seeds.

### Reading the Section's Claims <a id="prm-reading" name="prm-reading"></a>

Claims have a fixed form: comparison, metric, interval, sign test. The main claim is *the process scorer's best-of-16 accuracy on the training generator exceeds the ORM's, and the difference shrinks or reverses on the other two generators*. Comparison: paired difference within problem; metric: best-of-16 accuracy; interval: paired bootstrap of [Section 36.5](04_mdl-probability-statistics-05-statistics.md#subsec_mdl-paired-comparisons); sign test: agreement of three seeds. All four supports the claim; first three only is noisy; an interval containing zero is no evidence.

Two readings are ruled out: it is not a claim that process supervision beats outcome supervision in general (same backbone, budget and pools), nor that the process scorer wins per FLOP — the ORM may win that table.

The **negative claims**: the outcome-only scorer cannot localize by construction; the Monte Carlo label measures the labeling generator, not the task; the hard label is biased at any finite K while the soft label is not.

The **evidence hierarchy**: derivations are exact statements about the section's model; simulations confirm derivations; empirical claims are arm differences on the committed pools.

### What the Section Establishes <a id="prm-closing" name="prm-closing"></a>

Three results need no data: the binomial label statistics, the martingale credit identity along a prefix chain, and the convex reranking bound between random selection and the oracle. Around them one empirical question: does a process scorer trained on one generator's Monte Carlo labels beat the outcome scorer at the same backbone and budget, and does the advantage survive a generator change? The answer is the paired difference on the committed pools.

The terms on which the answer would fail: the scorer cannot localize more than its labels contain; Monte Carlo labels measure the labeling generator; the hard label is biased at any finite K and the soft label noisy at K = 8; product and minimum change which candidate wins; a critique is not evidence without the localization check; the calibration shift is a prediction the three pools only partly test.

The practical instruction: start from the exact verifier and correctness label; train the outcome scorer as baseline; spend labeling budget on step labels only if the reranking gain clears the interval; report per-generator, per-FLOP and negative controls together. A broader claim should ask any larger study for the same four fields: same candidates, same budget, paired interval, sign surviving the seeds.

### What the Notebook Measures <a id="prm-notebook" name="prm-notebook"></a>

The notebook asks whether, on the same candidate pools, step-level reranking beats outcome reranking per labeled solution and per FLOP, and whether the gain survives a change of generator.

The scorer backbone is Qwen3-0.6B with rank-32 LoRA and a scoring head (`d2l.ProcessScorer`). Training solutions come from Qwen3-1.7B non-thinking on GSM8K train and `chain` train in a 1:1 mix, four solutions per problem, $n\_{\text{train}} \in \\{500, 2000, 8000\\}$; labels are ORM, PRM-hard and PRM-soft at K = 8; one epoch at learning rate $10^{-4}$, three seeds. Evaluation pools hold 16 samples per problem from three generators (Qwen3-0.6B, 1.7B, 4B) on 500 problems per split. Reranking uses $n \in \\{1, 2, 4, 8, 16\\}$ with `d2l.select_by_score` over 200 trials against random, the majority baseline of [Section 26.5](#sec_lm_parallel_tts) and oracle pass@n; cost is labeling FLOPs plus $6N$ training and $2N$ inference per candidate, with verifier tokens charged.

Checks: the four-step chain, the 2,000-labeling stub, the causal check to $10^{-5}$, `d2l.ece` below 0.02 on 20,000 draws, `d2l.auroc` against brute force, and the perfect-scorer selection identity to $10^{-9}$. Claims require the paired interval excluding zero and sign agreement in all three seeds; per generator are reported best-of-n accuracy, AUROC, ECE and reliability diagrams. T1 uses committed labels `lm-prm-mc-labels-v1` and the pools; problems are never shared between labeling, training and evaluation. Reused pieces: `d2l.score_choices`, `d2l.pass_at_k`, `d2l.extract_answer`, `d2l.verify_math`, `d2l.sample_responses`, `d2l.add_lora`, `d2l.paired_bootstrap`, `d2l.ComputeLedger`.

<!-- Figure slot: fig_lm_prm_labels: step labels on one trace, soft and hard, with the rollouts that produced them. -->
<!-- Figure slot: fig_lm_prm_rerank: best-of-n accuracy by scorer and generator, with the oracle dashed. -->
<!-- Figure slot: fig_lm_verifier_calibration: reliability diagrams, 15 bins, per generator. -->

### Summary <a id="summary-4" name="summary-4"></a>

- An outcome scorer reads the whole solution and localizes only the outcome; a process scorer reads each prefix and localizes the first wrong step; a generative verifier writes a critique before its verdict; an exact verifier is free and says only right or wrong.
- Monte Carlo step labels run K rollouts from each prefix: soft has mean V and variance $V(1 - V)/K$; hard is optimistic with mean $1 - (1 - V)^K$ (0.337 at V = 0.05, 0.942 at V = 0.3 for K = 8); labeling costs about $K L (S-1)/2$ tokens, 21 times the solution at S = 6, K = 8.
- A Monte Carlo-trained PRM learns the value under the labeling generator, not step correctness; calibration direction is a prediction: under-estimate on a stronger generator, over-estimate on a weaker.
- Value is a martingale along prefixes, increments $\Delta\_j$ uncorrelated, $\mathrm{Var}(R) = \sum\_j \mathbb{E}[\Delta\_j^2]$; local credit has the same expected gradient as the outcome weight and value baseline (ORM-to-local ratios 1.53, 1.12, 0.84, 0.64).
- AUROC measures ranking and ECE calibration; the notebook trains ORM, PRM-hard and PRM-soft, reranks with minimum, product and last, compares against random, majority and oracle; the claim is the process gain at best-of-16 on the training generator and its drop on the other two, under a paired interval and three-seed sign test.
- A verifier's score supports ranking (AUROC, the Mann–Whitney probability a correct candidate outscores an incorrect one) and thresholding (ECE); selection interpolates between random ($p$) and oracle pass@<span></span>$n$, $1 - (1 - p)^n$.
- An ORM reads the final position with a cross-entropy head on the verifier's label; it inherits label noise, learns length, format and position biases, and cannot localize a step.
- Soft label unbiased, hard bias $b\_K(V) = (1 - V)[1 - (1 - V)^{K-1}]$, largest at $V^\ast\_K = 1 - K^{-1/(K-1)}$ (0.650 at K = 8); hard error is bias, soft error variance.
- Minimum blames the worst step, product penalizes long solutions and under independence weights step k's failure by $q\_k^{k-1}$, last is the ORM's score; they can select different candidates.
- Reranking with quality q: $\mathrm{acc}(n) = q(1 - (1 - p)^n) + (1 - q)p$, saturating at $q + (1 - q)p$ (0.86 at q = 0.8, p = 0.3); at n = 16 the gap to the oracle is 0.14; cross-generator shift appears in ECE, not AUROC.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(derive) Rollouts for a target standard error.** From $V(1 - V)/K$, derive $K \ge 1/(4\epsilon^2)$ uniformly, evaluate at ε = 0.05 (100) and ε = 0.025 (400), and compare with the pointwise requirement at V = 0.05 (K = 19) and V = 0.3 (K = 84).
1. **(derive) The worst hard-label bias.** Show $b\_K(V)$ is maximized at $V^\ast = 1 - K^{-1/(K-1)}$, evaluate the maximum bias at K = 8 (0.650), and contrast with V = 0.05 and 0.3.
1. **(check) The martingale identities.** On the four-step 0.8 chain, enumerate 16 outcomes and verify the martingale property, zero cross-correlation, $\mathrm{Var}(R) = 0.2418$ and equal expected gradient 0.0819 to $10^{-12}$.
1. **(derive) The product identity.** For $V(s\_j) = q\_{j+1} \cdots q\_S$, show the product of boundary scores equals $\prod\_k q\_k^{k-1}$, verify at $q\_k = 0.8$, and confirm the product of ratios equals the joint correctness probability.
1. **(derive) The verifier cap.** Show acc(1) = p and acc(n) increases to $q + (1 - q)p$; evaluate n = 4, 8, 16 at q = 0.8, p = 0.3 and compare with the oracle.
1. **(measure) The three step aggregations.** On the committed score tables, compare minimum, product and last for best-of-16 per generator; state which wins and whether the ordering holds on the other two generators.
1. **(measure) Calibration across generators.** Report AUROC and ECE for the ORM and both PRMs on each generator; test the under-/over-estimation direction and plot reliability diagrams.
1. **(measure) Product length bias and negative controls.** Regress the product against solution length and redo with the geometric mean; train on shuffled labels (expected AUROC 0.5) and evaluate on shuffled steps; state what each control rules out.
1. **(check) AUROC, ECE and the selection identity.** Recompute `d2l.auroc` against brute-force pairs, compute `d2l.ece` by hand on two bins, and check `d2l.select_by_score` with a perfect scorer equals $1 - C(m - c, n)/C(m, n)$ and `d2l.pass_at_k`.
1. **(open) A generative verifier.** Prompt the Qwen3.8-27B judge to critique before its verdict, score it zero-shot, and compare with the trained ORM and PRM on MATH-500 in both orders; report localization agreement.
1. **(open) Recalibration across generators.** Fit Platt scaling on a few hundred target-generator prefixes, report ECE before and after and AUROC, repeat with isotonic regression, and state whether the predicted direction is confirmed.

## Parallel Test-Time Compute <a id="sec_lm_parallel_tts" name="sec_lm_parallel_tts"></a>

The reader samples 16 answers to a problem and takes the majority, and accuracy rises; at 256 samples it stops rising while pass@256 keeps climbing. One `chain` problem with its 16 answers grouped into equivalence classes, the majority wrong by one vote, is the concrete example. A single trace can be wrong at one step or right by accident; the vote buys accuracy by averaging errors, and its ceiling is set by the correlation between samples rather than the sampler's per-token probability. Why the vote stops paying, and whether one longer trace would have been better, are the open questions.

### Answer Classes and Selectors <a id="tts-methods" name="tts-methods"></a>

Self-consistency takes N sampled answers, maps each to its answer-equivalence class (`d2l.answer_classes`), and returns the modal class, breaking ties uniformly (`d2l.majority_vote`). Two responses are in the same class when they have the same canonical answer under the verifier of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr): `1/2`, `0.5` and `\frac{1}{2}` are one class, integers use exact strings. **Weighted voting** gives each sample a scorer's weight; **best-of-n** picks the highest-scoring response; the scorers are the ORM, the PRM with minimum aggregation and the zero-shot generative verifier of [Section 26.4](#sec_lm_verifiers). The **oracle pass@n** picks a correct sample when one exists — a diagnostic, never deployable, drawn dashed and labelled. Its value is the pass@n estimate of [Eq. 18.4.4](02_pretrained.md#eq_lm_passk): $1 - \binom{n-c}{k}/\binom{n}{k}$. Every discarded sample and verifier token is charged; the frontier is accuracy against generated tokens with wall-clock beside it. N is the test-time sample count, distinct from the training group K.

Sampling parameters follow [Section 8.6](13_recurrent-neural-networks.md#sec_decoding): non-thinking pools use temperature 0.7, top-p 0.8, top-k 20; the thinking pool temperature 0.6, top-p 0.95, top-k 20, min-p 0. Tokens convert to FLOPs at $2 N\_{\text{ne}}$ per generated token ([Section 11.6](03_transformers-02-scaling-laws.md#sec_scaling-laws)), but decode is memory-bound ([Section 11.3](03_transformers-01-the-transformer-block.md#sec_kv-cache)); the frontier reports both.

### Majority for Independent Samples <a id="tts-majority" name="tts-majority"></a>

In the ideal model the N samples are independent with class probability p for the correct answer. With one wrong class $q = 1 - p$ and odd N, majority accuracy is the binomial tail

$$M\_N(p) = \sum\_{k=(N+1)/2}^{N} \binom{N}{k} p^k (1 - p)^{N - k},$$

which at N = 3 is $3p^2 - 2p^3$. As N grows it tends to 1 if p exceeds the largest wrong class, else to 0; a tie among modal classes is split. The binary Chernoff bound decays as $(2\sqrt{p(1-p)})^N = e^{N\log(2\sqrt{p(1-p)})}$; it dominates the exact error up to N = 33, and its slope between N = 257 and 513 at p = 0.6 is within 10% of $\log(2\sqrt{0.24})$.

| case | $N=1$ | $N=3$ | $N=5$ | $N=9$ | $N=15$ |
|---|---|---|---|---|---|
| binary, p = 0.6 | 0.6 | 0.648 | 0.6826 | 0.7334 | 0.7869 |
| p = 0.4 against two wrong classes at 0.3 | 0.4 | 0.424 | 0.447 | 0.4887 | 0.5341 |
| p = 0.3 against $(0.5, 0.1, 0.1)$ | 0.3 | 0.282 | 0.2738 | 0.2362 | 0.1871 |

The last row is where voting reduces accuracy: the wrong class at 0.5 wins as N grows. The second shows two wrong classes at 0.3 together do not beat a correct class at 0.4 — the limit depends on the largest wrong class, not the total wrong mass.

### Correlated Samples and the Beta Model <a id="tts-correlation" name="tts-correlation"></a>

Draw a per-problem success rate $p\_i \sim \mathrm{Beta}(a, b)$ and N outcomes independently given $p\_i$. The majority's limit is $\Pr[p\_i \gt 1/2]$; samples share $p\_i$ with correlation $\rho = 1/(a + b + 1)$. The empirical rate's variance is inflated by $1 + (N - 1)\rho$,

$$\mathrm{Var}(\hat{p}) = \frac{\bar{p}(1 - \bar{p})}{N}\left(1 + (N - 1)\rho\right),$$

so the effective sample count $N/(1 + (N - 1)\rho)$ tends to $a + b + 1$. For $\mathrm{Beta}(2, 1)$, $\rho = 1/4$:

| N | independent, fixed $p = 2/3$ | Beta-binomial | limit |
|---|---|---|---|
| 1 | 0.6667 | 0.6667 | |
| 3 | 0.7407 | 0.7000 | |
| 9 | 0.8552 | 0.7273 | |
| 33 | 0.9765 | 0.7429 | |
| 129 | 1.0 | 0.7481 | 0.75 |

The independence curve reaches 1 because $2/3 \gt 1/2$; the correlated curve stops at $\Pr[p \gt 1/2] = 0.75$. Voted accuracy is compared with a sampled single answer at the same temperature, never with greedy.

### Coverage, the Verifier Cap and the Frontier <a id="tts-coverage" name="tts-coverage"></a>

Under the Beta model the probability at least one of N samples is correct is

$$C(N) = 1 - \mathbb{E}\left[(1 - p)^N\right],$$

whose uncovered fraction is a power law with exponent a. For $\mathrm{Beta}(0.3, 2)$ exact coverage at $N = 1, 10, 100, 1000$ is 0.1304, 0.4415, 0.7084, 0.8532, the asymptotic form agreeing within $10^{-3}$ from N = 100. Coverage keeps climbing while the majority saturates — the gap is the headroom no deployable selector reaches.

An imperfect verifier accepting a correct solution with probability α and a wrong one with probability β gives accepted-fraction correct

$$\frac{\alpha p}{\alpha p + \beta(1 - p)},$$

0.794 at α = 0.9, β = 0.1, p = 0.3. The cost of selecting the best of N answers is bounded by the analytic KL of best-of-n, $\log N - (N-1)/N$ ([Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models)) — an upper bound, not an exact divergence. The frontier plots accuracy against generated tokens, the oracle dashed and labelled; `tab_lm_tts_headroom` records the majority–pass@n gap, and `tab_lm_tts_wallclock` wall-clock at $N \in \\{1, 4, 16\\}$.

### Voting Theory: Binomial Tails, Largest Wrong Class and Ties <a id="tts-voting-theory" name="tts-voting-theory"></a>

The plurality vote selects the largest sample count, and as N grows the **largest class wins**, correct or not: accuracy tends to 1 if p > q_max, to 0 if p < q_max, and to a value between when the top classes tie. The table above is the finite-N view.

For binary odd N the tail is symmetric under p → 1 − p ($M\_N(1/2) = 1/2$) and increasing in p. Near p = 1/2, p = 1/2 + δ gives $M\_N(1/2 + \delta) \approx \Phi(2\delta\sqrt{N})$: the vote amplifies a small edge by about $2\sqrt{N}$. At N = 9, p = 0.6 the approximation gives Φ(0.6) = 0.7257 against exact 0.7334; turning p = 0.55 into accuracy 0.9 needs N ≈ 164.

The **Chernoff bound** is the large-deviation rate: $\Pr[X \le N/2] \le \exp(-N D(1/2 \Vert p))$ with $D(1/2 \Vert p) = -\log(2\sqrt{p(1-p)})$, giving $(2\sqrt{p(1-p)})^N$ — at p = 0.6 the factor 0.9798, slow and loose at moderate N. The exact error at p = 0.6, N = 513 is about $2 \times 10^{-6}$ against the bound's $3 \times 10^{-5}$; the exercise's N = 101, p = 0.55: exact about 0.156, bound 0.60.

**Ties**: at p = 1/2 and even N, a tie has probability $\binom{N}{N/2}/2^N \approx \sqrt{2/(\pi N)}$ — 0.246 at N = 6, 0.079 at N = 100. A uniform tie break gives accuracy 1/2; the tie decays as $N^{-1/2}$, slower than the error's exponential decay, and is the leading correction. The notebook evaluates odd N analytically and breaks ties uniformly in the real vote, reporting the tie count.

The **multi-class** case has no short formula; `d2l.maj_accuracy_indep` enumerates multinomial terms. The limit rule is the same and finite-N error is dominated by the gap between the largest two probabilities: p = 0.4 against two classes at 0.3 rises slowly — 0.4, 0.424, 0.447, 0.489, 0.534.

### The Beta-Binomial Model in Detail <a id="tts-beta-detail" name="tts-beta-detail"></a>

With p_i ~ Beta(a, b), mean $a/(a+b)$ and variance $ab/((a+b)^2(a+b+1))$, the intraclass correlation of two samples is

$$\rho = \frac{\mathrm{Var}(p\_i)}{\bar{p}(1 - \bar{p})} = \frac{1}{a + b + 1},$$

the sample mean's variance is the binomial variance inflated by the design effect,

$$\mathrm{Var}(\hat{p}) = \frac{\bar{p}(1 - \bar{p})}{N}\left(1 + (N - 1)\rho\right),$$

and the effective sample count $N/(1 + (N-1)\rho)$ tends to $a + b + 1$: beyond a + b + 1 samples the standard error is $\sqrt{\bar{p}(1-\bar{p})\rho}$, the prior's standard deviation. "The vote stops paying" means the problem, not the sampler, is the limit.

The majority limit is $\Pr[p\_i \gt 1/2] = 1 - I\_{1/2}(a, b)$: 0.75 for Beta(2, 1), 0.3125 for Beta(2, 3), 0.5 for Beta(1, 1). The approach from below is slow when a is small and mass piles near 0.

**Coverage** has a parallel closed form: $\mathbb{E}[(1 - p\_i)^N] = B(a, b+N)/B(a, b)$, so the uncovered fraction is $(b)\_N/(a+b)\_N$, behaving as $\Gamma(a+b)/\Gamma(b) \\, N^{-a}$. For Beta(0.3, 2), the constant is $\Gamma(2.3)/\Gamma(2) \approx 1.1667$; the power law gives $1.1667 \times 100^{-0.3} = 0.293$ at N = 100, coverage 0.707 against exact 0.7084. Halving the uncovered fraction needs N multiplied by $2^{1/a} = 2^{3.33} \approx 10$.

The Beta model is fit: `d2l.fit_beta_mle` estimates a and b from per-problem counts among N ≤ 16 samples, and the fit must predict coverage at N = 64 within its bootstrap interval. The mean a/(a+b) is per-sample accuracy; a + b + 1 is the effective sample count (an MLE of 20 means about 20 samples carry the information of one).

### Sources of Correlation between Samples <a id="tts-correlation-sources" name="tts-correlation-sources"></a>

The **problem effect** is dominant: p_i varies far from uniform across problems, and the Beta prior is its stand-in. The **shared prefix** is second: samples share the system prompt, question text, few-shot examples and decoding configuration; a prefix-shared pair is more correlated than two independent samples from the same problem. **Temperature and sampling** set diversity: higher temperature lowers per-sample accuracy and usually correlation; lower temperature raises both accuracy and concentration. The model's **modes** are a third mechanism: two plausible answers give two basins, and the variance is set by basin probabilities; a strong attractor wrong answer is the p = 0.3 row.

The **measurement** is the intraclass correlation: one-way random-effects ANOVA gives $\hat\rho = (MSB - MSW)/(MSB + (n - 1)MSW)$; the Beta-binomial MLE is the alternative, and the notebook reports both (agreeing for large n; ANOVA biased slightly downward at n = 16, so the fit is reported and ANOVA is the check).

The consequence is an **effective sample size** argument: a budget of B samples split across many problems gives more diversity than B concentrated on few. Single-sample accuracy is compared with voted accuracy at the same temperature — never greedy, which is not a draw from the same distribution.

### Selectors in Detail: From One Sample to the Oracle <a id="tts-selector-taxonomy" name="tts-selector-taxonomy"></a>

A selector maps the N responses (texts, answer classes, scores) to one answer. The **single sample** returns one answer: mean per-sample accuracy, ignoring the other N − 1 samples, the baseline and the cheapest.

The **majority vote** returns the modal class of all N, breaking ties uniformly; cost is one canonicalization per sample and no model call. A **weighted vote** replaces unit weights by a scorer's score and returns the class with the largest score sum (ORM probability, PRM minimum step score or generative verdict); it is the majority's generalization, and its failure mode is a single high-scoring wrong answer outweighing several low-scoring correct ones. **Best-of-n with a scorer** returns the highest-scoring response (one forward pass per sample for the ORM, plus step boundaries for the PRM, a critique per sample for the zero-shot verifier); its failure mode is the same. The **oracle pass@n** returns a correct sample if any exists, is not deployable, and bounds the pool — the gap to the best deployable selector is the headroom. The **oracle pass@k estimator** handles k < n.

Two **hybrids** (not reported): a **thresholded vote** keeps samples above a scorer threshold then votes; a **scorer-weighted majority with the samples' own likelihood** weights by mean log-probability, cheap and biased toward fluent wrong answers.

The **comparison is paired by construction**: all selectors read the same committed pool per problem, the same N responses with a shared RNG, so the difference is within-problem. A selector's **cost** is generated tokens (N times mean length, capped) plus verifier tokens; single sample and majority cost only the N samples, a scorer adds forward passes per sample, the generative verifier a critique per sample. A selector that wins accuracy at ten times the tokens is a point on the right of the frontier, not a win.

### Imperfect Verifiers and Selection Caps <a id="tts-verifier-cap-detail" name="tts-verifier-cap-detail"></a>

An imperfect verifier's accepted-fraction correct is

$$\frac{\alpha p}{\alpha p + \beta(1 - p)},$$

0.27/0.34 = 0.794 at α = 0.9, β = 0.1, p = 0.3. Raising β toward α makes it tend to p (no information); lowering β at fixed α improves precision without changing recall, which is why both rates are reported. Under the interpolation model of [Section 26.4](#sec_lm_verifiers), selection accuracy is q times oracle pass@n plus (1 − q) times random; as n grows the oracle rises toward 1 and selection saturates at q, so the gap at n = 16 measures q.

The **KL price**: the best-of-n distribution is at KL at most $\log N - (N-1)/N$ from the reference ([Section 25.1](09_rl-01-reward-models.md#sec_lm_reward_models)) — an upper bound growing like log N, ruling out unbounded improvement from reranking. The verifier cap limits accuracy at fixed n by verifier quality; the KL cap limits how far selection can move the distribution.

### Costs, Tokens and the Frontier <a id="tts-cost-frontier" name="tts-cost-frontier"></a>

The x-axis is generated tokens: N samples cost N times mean response length, capped per sample. Non-thinking pools cap at 1,024 new tokens, the thinking pool at 6,144; an over-cap thinking trace is counted wrong and reported, and the cap is in the pool's name. Theoretical curves are drawn only over the pools' range (0.6B to N = 256, larger to N = 64). Verifier tokens are charged: an ORM or PRM uses one forward pass at $2N\_{\text{ne}}$ per candidate; the zero-shot generative verifier writes a critique of a few hundred tokens, an order of magnitude more. The caption says whether the last point includes the verifier.

**Wall-clock** is reported because decode is memory-bound: time per token is bytes over bandwidth ([Section 11.3](03_transformers-01-the-transformer-block.md#sec_kv-cache)), and a batch shares the weight read until large. The table reports N = 1, 4, 16; the ratio of time to tokens falls with batching, so a big-model single sample is not comparable to many small-model samples by tokens alone.

For **equal FLOPs**, N samples of a model with P parameters and mean length L cost about $2 \cdot P \cdot L \cdot N$ FLOPs per problem, so the 0.6B samples matching one 4B sample at equal length are about 4B/0.6B ≈ 6.7; the notebook reports accuracy at both equal-token and equal-FLOP cuts.

Reading the **frontier**: **dominated** points have another method at no more tokens and at least the accuracy; **headroom** is the vertical distance from the best deployable selector to the oracle; **cost of the gap** is the horizontal distance. The oracle is drawn dashed; dominated selectors are still drawn.

**Pairing**: 200 random subsets of the pool per problem with a shared RNG, so every selector sees the same subsets; subset noise is below problem noise (verified with 1,000 trials on one panel), and the paired difference is what intervals use.

### Coverage, Pass@k and the Power-Law Tail <a id="tts-coverage-detail" name="tts-coverage-detail"></a>

For fixed p, coverage is $1 - (1 - p)^N$; under the Beta model it is $\mathbb{E}[1 - (1 - p)^N] = 1 - (b)\_N/(a+b)\_N$, with uncovered fraction $\Gamma(a+b)/\Gamma(b) \\, N^{-a}$ — exponent a, the shape that also sets mass near p = 0.

The majority's limit is a constant below 1 while coverage tends to 1 for every a > 0; the **gap** is the headroom no deployable selector reaches (the pass@n estimator of [Section 18.4](02_pretrained.md#sec_lm_scoring) estimates coverage for k = n; the oracle is dashed). To halve the uncovered fraction, N multiplies by $2^{1/a}$ — about 10 at a = 0.3, 2 at a = 1, 1.41 at a = 2. Beta(0.3, 2) climbs 0.13, 0.44, 0.71, 0.85 at N = 1, 10, 100, 1000: each order of magnitude buys about 0.29.

The **pass@k estimator** $1 - \binom{n-c}{k}/\binom{n}{k}$ is the unbiased finite-pool version, equal to coverage at k = n; its variance is small for small k and large pools.

The **half-coverage** count for fixed p solves $(1 - p)^N = 1/2$, so $N = \ln 2/(-\ln(1 - p))$; at p = 0.01, 69. For a Beta prior, $(b)\_N/(a+b)\_N = 1/2$ is solved numerically and is larger because mass near p = 0 needs many samples. `d2l.fit_beta_mle` puts the fitted parameters into this equation, checked at N = 64.

### What the Pools Are Designed to Show <a id="tts-empirics" name="tts-empirics"></a>

The committed pools `lm-tts-pools-v1` have three non-thinking generators — Qwen3-0.6B, 1.7B, 4B, temperature 0.7, top-p 0.8, top-k 20, at most 1,024 new tokens — and one thinking generator, Qwen3-1.7B, at temperature 0.6, top-p 0.95, top-k 20, min-p 0, at most 6,144 new tokens and N at most 16. The 0.6B generator is the T2-reduced checkpoint of [Section 26.3](#sec_lm_reasoning_training) and runs to N = 256; larger generators stop at 64 — a compute decision, with the 4B fallback of N = 32 and MATH-500 stated in the plots.

Problems span four splits: `chain` unseen and harder (500 each, clean), a seeded 500-problem GSM8K test subset, MATH-500, and AIME 2024 plus 2025 (60 problems, thinking only), the last three flagged public. "Clean" means generated from the task family and unable to have leaked into training; "public" means contest or textbook material that could have. Scorers exist only for GSM8K and `chain`, so MATH-500 and AIME use majority, oracle and the zero-shot generative verifier only.

The **three predictions**: **single-rate independence** applies the binomial tail to the mean accuracy (the null); **per-problem independence** fits per problem on held-out samples 33–64 and votes on 1–32 (allows p_i variation, not correlation); the **measured curve** is the pool's accuracy by N. Measured-minus-second is the correlation's size; second-minus-first is the problem effect's size.

The **checks** bind pool numbers to derivations: analytic cells recomputed; `d2l.maj_accuracy_indep` against closed form to $10^{-10}$; one million Monte Carlo draws within three standard errors; `d2l.fit_beta_mle` on N ≤ 16 predicting coverage at N = 64 within its bootstrap interval (pass or fail). A failed Beta check would not refute the majority claim (an inequality, not a model) but would show the summary is misspecified. The **thinking pool**'s cap is part of its name; with N at most 16 it cannot show N = 256 saturation, and no claim is made beyond its N.

### Evaluation Protocol and Statistics in Detail <a id="tts-eval-protocol" name="tts-eval-protocol"></a>

The comparison is **paired** and the interval **clustered**. Per problem the pools hold N_max samples; the notebook draws 200 random subsets of size n without replacement for each n in $\\{1, 2, 4, 8, 16, 32, 64, 128, 256\\}$ where allowed, with a shared RNG so every selector sees the same subsets. Two hundred keeps subset noise below problem noise (verified with 1,000 trials on one panel); subsets are the resampling unit within a problem, problems the interval unit.

The **interval** is a clustered bootstrap over problems: resample problems with replacement, keep each problem's paired data intact, recompute, take the central interval over 1,000 resamples. Clustering is right because samples within a problem are correlated; an unclustered bootstrap would give intervals too narrow. It is [Section 36.5](04_mdl-probability-statistics-05-statistics.md#sec_mdl_statistics)'s bootstrap with `cluster=problem_id`.

The **claim** is narrow: majority accuracy saturates below pass@k, with intervals per n from the clustered bootstrap. No ranking claim is made on AIME's 60 problems; the 500-problem splits carry the ranking. An interval straddling zero is no evidence.

The **cost ledger**: every discarded sample and verifier token is charged, tokens are the x-axis, wall-clock reports N = 1, 4, 16. T1 is the full configuration: CPU analysis of the committed pools plus a live mini-run of Qwen3-0.6B at N = 16 on 100 MATH-500 problems (at most 768 new tokens, no scorer resident). Pool generation is a T2 job (`gen_pools.py`), and pool names carry the token cap.

**Licences**: MATH-500 has no Hub licence tag, so the run records "MIT upstream", PRM800K and MATH, downloading at run time with attribution; AIME is MAA material loaded at run time, storing per-sample correctness only. The 0.6B provenance is in Section 26.3; a reader can run the CPU analysis and checks on the committed parquet files.

### Worked Cases: Votes, Beta and Coverage by Numbers <a id="tts-worked" name="tts-worked"></a>

**Binomial tail.** At N = 3, $3p^2 - 2p^3$; at p = 0.6, 0.648. At N = 5, $10p^3(1-p)^2 + 5p^4(1-p) + p^5$; at p = 0.6, 0.68256 (table 0.6826). The normal approximation at N = 9 gives Φ(0.6) = 0.7257 against exact 0.7334.

**Wrong attractor.** Correct 0.3 against wrong classes 0.5, 0.1, 0.1: limit 0, values 0.3, 0.282, 0.2738, 0.2362, 0.1871 at N = 1, 3, 5, 9, 15 — voting hurts from the start. At p = 0.4 against two classes at 0.3 the limit is 1 but slow: 0.4, 0.424, 0.447, 0.489, 0.534.

**Tie probability.** At p = 1/2 and N = 6, $\binom{6}{3}/2^6 = 0.3125$; asymptotic 0.326. At N = 100 exact about 0.0796, asymptotic 0.0798.

**Beta numbers.** Beta(2, 1): ρ = 1/4, effective count 4, limit 0.75; at N = 3, $\mathbb{E}[3p^2 - 2p^3]$ with density 2p is $6/4 - 4/5 = 0.7$; at N = 16 variance inflation 4.75, so 16 samples carry 16/4.75 = 3.37 independent ones. Beta(2, 3): ρ = 1/6, limit 0.3125. Beta(0.3, 2): ρ = 0.303, coverage 0.1304, 0.4415, 0.7084, 0.8532 at N = 1, 10, 100, 1000; $1.1667 N^{-0.3}$ gives 0.293 at N = 100 (coverage 0.707) and 0.147 at N = 1000 (coverage 0.853).

**Cap and KL.** At α = 0.9, β = 0.1, p = 0.3: 0.794; β = 0.2 gives 0.659, α = 0.8 gives 0.774. Best-of-n KL bound: 0.193 at N = 2, 0.636 at N = 4, 1.835 at N = 16. Half-coverage at p = 0.01: 69 samples. Equal-FLOP ratio 4/0.6 = 6.67.

### Related Methods and Contrasts <a id="tts-relations" name="tts-relations"></a>

**Training-time RL.** RL raises per-sample accuracy p; the vote relies on p and diversity; they compose. The Beta parameters summarize both: a/(a+b) is accuracy, a + b + 1 is diversity. **Best-of-n with RL**: with the exact verifier, best-of-n is the KL-regularized optimum of [Section 25.2](09_rl-01-reward-models.md#sec_lm_rlhf_ppo) as the KL coefficient vanishes, priced by $\log N - (N-1)/N$; RL optimizes the same direction by gradient steps and inherits reward-model errors ([Section 25.6](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_overoptimization)). **Process supervision**: reranking with a PRM or generative verifier is Section 26.4's method — a scorer per sample instead of a vote, same pool and N; majority is verifier-free, best-of-n verifier-dependent, oracle the cap. **Sequential and adaptive compute**: the parallel spend is N independent traces; [Section 26.6](#sec_lm_sequential_tts) makes one trace longer or stops several attempts at a vote lead or threshold. **Distillation**: Section 26.1 trains a small student and serves it without a vote; the small generator shares the student checkpoint — compute on samples at inference vs weights in training.

### Limits of the Evidence <a id="tts-limits" name="tts-limits"></a>

The claims are bounded by the pools: three non-thinking generators from one family, one sampling configuration per pool, one thinking model at N at most 16. Saturation claims are about these pools; the Beta model is a summary, not a law — its power-law coverage is exact under the prior and approximate for a real pool, and the MLE check at N = 64 is the adequacy test.

The **independence predictions** are analytic and wrong by construction; they are reference points (measured-minus-per-problem = correlation; per-problem-minus-single-rate = problem effect). The **statistics** rest on the clustered bootstrap: 500 problems give informative intervals, AIME's 60 no ranking claim, and 200 subsets keep subset noise small. The **costs** are generated tokens with wall-clock beside; the equal-FLOP comparison is a planning calculation. T1's live mini-run (100 MATH-500 problems, N = 16) is a pipeline smoke test, not a second measurement.

### Open Questions: Parallel Test-Time Compute <a id="tts-open" name="tts-open"></a>

- **Rate distribution shape.** A real pool may be bimodal (solvable/unsolvable); a mixture with a point mass at 0 is the minimal alternative, and its coverage exponent and majority limit differ from Beta.
- **Diversity as a controllable quantity.** Temperature moves sum and mean together; whether entropy bonuses, diverse beam search, prefix-diversified sampling or per-problem temperature schedules raise a + b + 1 without lowering a/(a+b) is unresolved.
- **Adaptive parallel allocation.** A budget could stop when the vote is decisive and spend the rest near ties; the running counts give the tie probability, and [Section 26.6](#sec_lm_sequential_tts)'s stopping rule is the natural relative.
- **Verifier-free selection beyond the vote.** Model log-probabilities, lengths, partial-trace agreement or a weak reward model: whether any reads signal beyond the class count and stays calibrated when classes are unbalanced is open.
- **Contamination and public splits.** MATH-500 and AIME could have leaked; a dated benchmark removes the flag but not the pool-generation cost.

### A Checklist for a Parallel Sampling Run <a id="tts-checklist" name="tts-checklist"></a>

1. **Fix the pool before the selectors.** Generate N samples per problem once at fixed sampling parameters with the exact label and class; every selector reads the same pool.
2. **Canonicalize answers into classes.** Test `1/2`, `0.5` and `\frac{1}{2}` in one class.
3. **Report per-problem counts.** The Beta fit, problem effect and clustered bootstrap need the per-problem success vector.
4. **Cluster intervals by problem.** Use [Section 36.5](04_mdl-probability-statistics-05-statistics.md#sec_mdl_statistics)'s bootstrap with `cluster=problem_id`; draw paired subsets with a shared RNG.
5. **Draw the oracle dashed and call it non-deployable.**
6. **Charge all tokens.** Include discarded samples and verifier critiques; say what the last point includes; report wall-clock beside tokens.
7. **State the token cap and count capped traces wrong.**
8. **Test the predictions before the claim.** Compare measured with single-rate and per-problem independence; fit Beta on N ≤ 16 and check N = 64; report pass or fail.
9. **Check the analytic cells.** `d2l.maj_accuracy_indep` to $10^{-10}$; Monte Carlo within three standard errors.
10. **Flag contamination and state the licence.** The T1 mini-run is a smoke test.

### What the Section Establishes <a id="tts-closing" name="tts-closing"></a>

The exact content: the vote's limit is the largest class; the binomial tail governs the independent binary case; the Beta model gives correlation ρ = 1/(a + b + 1), effective count a + b + 1 and majority limit $\Pr[p \gt 1/2]$; coverage is a power law with exponent a; an imperfect verifier's accepted-fraction correct is αp/(αp + β(1 − p)); the best-of-n divergence is capped by $\log N - (N - 1)/N$. Around these, the notebook compares selectors on committed pools, paired, clustered, token-charged, with three predictions.

The claim that survives the noise is narrower than the folklore: majority accuracy saturates below pass@k on these pools, the gap is the correlation's work, and no deployable selector reaches the oracle. The saturation quantifies how far test-time compute substitutes for training: the vote keeps p and averages, and averaging stops where samples stop being independent.

### Votes beyond the Plurality Rule <a id="tts-vote-variants" name="tts-vote-variants"></a>

The section's vote is plurality over answer classes with uniform tie breaking; other rules appear in the literature though the notebook does not run them. A **weighted vote** with weights w_i replaces a class's count by the sum of its members' weights; sum versus average matters (a sum lets a large low-confidence class beat a small high-confidence one; an average lets a singleton with the top score dominate); the notebook uses the sum. A **log-probability-weighted vote** uses the model's own log-probability — cheap but not a correctness probability, since a confidently wrong model concentrates the vote on the wrong class.

An **elimination vote** (instant runoff) repeatedly removes the fewest-votes class and transfers votes by the samples' ranking of answers, which must be imputed; it can change the outcome when plurality elects a class with under half the votes. An **approval vote** counts classes appearing in an answer list. A **vote over pairs** is pairwise majority; it satisfies different axioms and is harder to compute. For any consistent rule, consensus of independent samples converges to the largest true-probability class; plurality is used because its limit is the largest class and its computation is a count. **Select by minimum disagreement** returns the sample closest to the others (a medoid rule robust to one outlier, needing a text distance).

### Places in the Literature: Self-Consistency and Test-Time Scaling <a id="tts-literature" name="tts-literature"></a>

The main object is **self-consistency**, with three strands: **empirical scaling** — majority accuracy rises with samples, often log-linearly before decelerating, which the section re-reads as correlation with the Beta saturation point a + b + 1; **verifier-guided selection** — best-of-n with a reward model, PRM or generative judge, the notebook's best-of-n rows, with the cap formula reading the verifier's error rates (overlapping Section 26.4's reranking); and **what the vote cannot fix** — the majority–pass@k divergence, problem-level correlation and the diversity/accuracy trade through temperature, which the Beta parameters name. The section's place is the analytic skeleton plus a protocol, in one notation checkable against the pools.

### What the Pools Are Designed to Show, Continued <a id="tts-design-notes" name="tts-design-notes"></a>

Three notes. The **N = 256 pool**: only the 0.6B generator has it, the one asymmetric cost; saturation is established on the small generator and cross-checked to N = 64 on larger ones, and a 4B pool to 256 would cost about seven times the FLOPs per problem. The **split's role**: `chain` unseen/harder clean, GSM8K seeded, MATH-500 and AIME public; claims are made where possible, and AIME's 60 problems are descriptive. The **checkpoint's provenance**: the 0.6B generator is the T2-reduced checkpoint of Section 26.3; a reader needs checkpoint and pools together, and the T1 mini-run on MATH-500 is the smallest complete instance.

### An Annotated Example: One Problem through Every Selector <a id="tts-example" name="tts-example"></a>

A `chain` problem with 16 samples: classes A (correct), B, C, D with counts 7, 5, 3, 1. Per-sample accuracy 7/16 = 0.4375; majority returns A; oracle pass@16 returns A. The single-sample baseline is right about 44 times in 100 such problems while the majority is right here — single-sample accuracy averages over draws.

ORM scores: within A, 0.88, 0.81, 0.79, 0.75, 0.70, 0.66, 0.58; B, 0.91, 0.77, 0.68, 0.60, 0.52; C, 0.72, 0.63, 0.55; D, 0.40. The class table:

| class | count | ORM sum | ORM top |
|---|---|---|---|
| A | 7 | 5.17 | 0.88 |
| B | 5 | 3.48 | 0.91 |
| C | 3 | 1.90 | 0.72 |
| D | 1 | 0.40 | 0.40 |

**ORM best-of-n** picks 0.91 from B and is wrong even though 14 of 16 samples are in A or C and the majority is correct. **ORM weighted vote** sums within classes and returns A (5.17 > 3.48 > 1.90 > 0.40). **Majority** returns A. The three rules disagree on the same pool, which is why the notebook reports them separately.

The **PRM-minimum** and **generative verifier** rows read other scores: if the PRM's minimum gives 0.93 to an A sample and 0.85 to the top B sample, PRM best-of-n picks A; if the judge's critique rejects the top B sample and passes the top A, generative best-of-n picks A. The lesson is not that scorers are reliable — the ORM's 0.91 was wrong — but that the selectors' failures are different functions of the same pool.

The **cap arithmetic** applies: with α = 0.9, β = 0.1, p = 0.3 the accepted-fraction correct is 0.794; with 16 samples the oracle is 1 and best-of-16 with an imperfect verifier cannot exceed the cap's q.

A final reading: if all p_i were 0.4375, the vote at N = 16 would have accuracy equal to the binomial tail at 0.4375 — 0.224 for a strict majority plus half the tie probability 0.173, 0.31 in all — below the single-sample accuracy. The example's majority is right because the draw happened to contain 7 correct samples; the Beta limit is $\Pr[p\_i \gt 1/2]$, not the probability a particular draw's majority is correct.

### Notation and Symbols in This Section <a id="tts-notation" name="tts-notation"></a>

N is the number of test-time samples per problem (parallel budget), while K is the training-time group size of [Section 26.3](#sec_lm_reasoning_training) and the RL chapters. The pass@k estimator uses n for pool size and k for subset size; in the pools n is N_max and k is the pass@k estimate. The text writes N for the sampling budget and k for the estimate.

Probability symbols: p for a fixed problem's per-sample accuracy, p_i for the Beta per-problem rate (mean a/(a+b)), q for a wrong class, q_max for the largest wrong class, ρ = 1/(a + b + 1), a and b for Beta shapes. The binomial tail is M_N(p); coverage is $C(N) = 1 - E[(1 - p)^N]$; effective sample count $N/(1 + (N - 1)\rho)$; cap fraction αp/(αp + β(1 − p)). Cost: L mean response length, P parameter count, $N\_{\text{ne}}$ non-embedding count in $2N\_{\text{ne}}$. Selectors are named in words; the oracle is always dashed and labelled "diagnostic, not deployable". Protocol: 1,000 bootstrap resamples, 200 subsets, shared seed.

Reading tables: analytic rows are functions of N and p alone; Beta rows add a and b; cap rows add α and β; cost rows use L, P and $2N\_{\text{ne}}$. An accuracy row without its family cannot be compared with the others; a cost without saying whether verifier tokens are included is the same ambiguity.

### What the Notebook Measures <a id="tts-notebook" name="tts-notebook"></a>

The notebook asks how accuracy scales with generated tokens for majority vote, scorer reranking and the oracle, and where each saturates. The committed pools `lm-tts-pools-v1` come from Qwen3-0.6B, 1.7B, 4B non-thinking (temperature 0.7, top-p 0.8, top-k 20, at most 1,024 new tokens) and Qwen3-1.7B thinking (temperature 0.6, top-p 0.95, top-k 20, min-p 0, at most 6,144 new tokens, N at most 16); the 0.6B generator is the T2-reduced checkpoint of [Section 26.3](#sec_lm_reasoning_training) with pools to N = 256, larger generators to 64. Problems: `chain` unseen and harder (500 each, clean), a seeded 500-problem GSM8K test subset, MATH-500 and AIME 2024 plus 2025 (60 problems, thinking only), the last three flagged public.

The methods are single sample, majority, ORM-weighted vote, ORM best-of-n, PRM-minimum best-of-n, zero-shot generative-verifier best-of-n and the oracle, with $n \in \\{1, 2, 4, 8, 16, 32, 64, 128, 256\\}$ where the pool allows and 200 random subsets without replacement drawn with a shared RNG so comparisons are paired. Every discarded sample and verifier token is charged. Checks: the analytic cells; `d2l.maj_accuracy_indep` against the closed form to $10^{-10}$; one million Monte Carlo draws within three standard errors; `d2l.fit_beta_mle` on $N \le 16$ predicting coverage at N = 64 within its bootstrap interval; and the real-pool comparison of single-rate independence, per-problem independence and the measured curve.

The claim: majority saturates below pass@k, with intervals per n from a clustered bootstrap over problems (`cluster=problem_id`); no ranking claim on AIME's 60 problems. Reused pieces: `d2l.pass_at_k`, `d2l.extract_answer`, `d2l.verify_math`, `d2l.canonical_answer`, `d2l.select_by_score`, `d2l.ece`, `d2l.auroc`, `d2l.paired_bootstrap` and `sample_next` of [Section 8.6](13_recurrent-neural-networks.md#sec_decoding). T1 is CPU analysis of the committed pools plus a live mini-run of Qwen3-0.6B at N = 16 on 100 MATH-500 problems; pool generation is a T2 job (`gen_pools.py`). MATH-500 is "MIT upstream" (PRM800K and MATH), AIME is MAA material loaded at run time; scorers exist only for GSM8K and `chain`.

<!-- Figure slot: fig_lm_tts_majority_theory: the three analytic cases with the Chernoff bound dashed. -->
<!-- Figure slot: fig_lm_tts_frontier: accuracy against generated tokens per method, the oracle dashed and labelled "diagnostic, not deployable". -->
<!-- Figure slot: fig_lm_tts_coverage: coverage against N with the fitted Beta prediction. -->

### Summary <a id="summary-5" name="summary-5"></a>

- A selector maps the N samples to one answer: single sample, plurality majority over answer classes, weighted vote, best-of-<span></span>$n$ with the ORM, PRM or generative verifier, or the oracle pass@<span></span>$n$ (a diagnostic, never deployable); comparisons are paired on the same pool, and verifier tokens are charged.
- For independent samples the vote's limit is the largest class: the binary tail is $3p^2 - 2p^3$ at N = 3, $\Phi(2\delta\sqrt{N})$ near p = 1/2, and Chernoff decay $(2\sqrt{p(1-p)})^N$; ties decay as $N^{-1/2}$.
- Under the Beta model samples share $\rho = 1/(a + b + 1)$, variance inflates by $1 + (N-1)\rho$, effective sample count tends to $a + b + 1$, and the majority limit is $\Pr[p \gt 1/2]$ (0.75 for Beta(2, 1), 0.3125 for Beta(2, 3)).
- Coverage is $1 - (b)\_N/(a+b)\_N$, a power law with exponent a: Beta(0.3, 2) climbs 0.1304, 0.4415, 0.7084, 0.8532 at N = 1, 10, 100, 1000; halving the uncovered fraction multiplies N by $2^{1/a}$.
- An imperfect verifier caps selection at $\alpha p/(\alpha p + \beta(1-p))$ (0.794 at α = 0.9, β = 0.1, p = 0.3); the best-of-n divergence is bounded by $\log N - (N-1)/N$.
- The frontier charges generated tokens, verifier tokens and wall-clock; decode is memory-bound, and the equal-FLOP compare of a 4B sample to 0.6B samples is 4/0.6 = 6.67.
- The pools are three non-thinking generators plus one thinking generator on four splits (0.6B to N = 256, others 64, thinking 16); the three predictions separate problem effect from correlation; intervals are clustered over 200 shared subsets, and AIME's 60 problems support no ranking claim.
- The claim: majority accuracy saturates below pass@k on these pools, the gap is the correlation's work, and no deployable selector reaches the oracle.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(derive) The vote formula at N = 5 and two wrong modes.** Write the majority formula at N = 5 and evaluate at p = 0.6; show p = 0.35 against (0.4, 0.15, 0.1) has limit 0.
1. **(derive) Samples for half coverage.** At p = 0.01, find the N at which coverage reaches 50%; check about 69.
1. **(derive) A Beta majority limit.** For $\mathrm{Beta}(2, 3)$, compute $\Pr[p \gt 1/2]$ and check 0.3125; compare with the independence curve.
1. **(derive) Exact error against the bound.** At p = 0.55 and N = 101, compute the exact majority error and the Chernoff bound; check 0.156 against 0.60.
1. **(derive) The tie probability.** For the binary vote at p = 1/2 and even N, show the tie probability is $\binom{N}{N/2}/2^N \approx \sqrt{2/(\pi N)}$; evaluate at N = 6 and 100 and explain why ties decay slower than the error.
1. **(derive) Beta variance and coverage power law.** Derive $\mathrm{Var}(\hat{p}) = \bar{p}(1-\bar{p})[1 + (N-1)\rho]/N$, compute ρ for Beta(2, 1) (1/4) and the effective count at N = 16 (3.37); show $(b)\_N/(a+b)\_N$ decays as $\Gamma(a+b)/\Gamma(b)\\,N^{-a}$, check Beta(0.3, 2) at N = 100 and 1000, and the halving factor $2^{1/a}$.
1. **(derive) The cap fraction and KL bound.** Evaluate $\alpha p/(\alpha p + \beta(1-p))$ at p = 0.3 for (0.9, 0.1), (0.8, 0.1), (0.9, 0.2); evaluate $\log N - (N-1)/N$ at N = 2, 4, 16 (0.193, 0.636, 1.835) and explain why it is an upper bound.
1. **(measure) Temperature and prefix-shared samples.** Vary sampling temperature and report coverage and single-sample accuracy; compare prefix-shared with independent samples at the same N and estimate ρ from the variance.
1. **(check) Answer equivalence.** Check `d2l.answer_classes` puts `1/2`, `0.5` and `\frac{1}{2}` in one class, and test three more formatting-only pairs under [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr).
1. **(measure) Equal-FLOP ladder and weighted vote.** Compute the 4B-to-0.6B ratio (6.67) and say which 0.6B cut matches one 4B answer at equal FLOPs; separately weight samples by mean log-probability and report whether the weighted vote adds accuracy.
1. **(open) Size ladder and dated code.** Compare 64 samples from 0.6B against one Qwen3-4B answer at equal FLOPs and equal wall-clock; add a LiveCodeBench subset with contest dates after the model's cutoff, downloaded at run time because the licence tag is ambiguous.
## Sequential and Adaptive Test-Time Compute <a id="sec_lm_sequential_tts" name="sec_lm_sequential_tts"></a>

DeepSeek-V4.1-Flash at low effort answers a `chain` problem in a few hundred tokens and at high effort in a few thousand; on easy problems the answers agree. One easy and one hard problem at three effort levels, with token counts and correctness, are the example. A reasoning budget is a dial — set by an effort level at inference or a length penalty at training — and the right setting is a frontier of accuracy against tokens by difficulty, not a single point. When is the long trace paying for anything, and can a model be trained to stop earlier without losing hard problems? The closing points to a tool call inside a trace, the interleaved thinking of [Section 27.3](11_agents.md#sec_lm_agent_loops).

### Effort Levels and Budget Forcing <a id="seq-effort" name="seq-effort"></a>

Deployed effort levels are the dial's form: DeepSeek-V4.1-Flash takes a `reasoning` field (named level or reasoning-token budget) and encodes effort numerically in the prompt; gpt-oss sets one of three system-prompt levels; Qwen3.8 exposes `reasoning_effort` with `preserve_thinking`. The mechanism is **budget forcing**: truncate the thinking block at B tokens and let the model answer, or extend it by stripping the end-of-thinking marker and appending a wait token up to m times. The notebook's dial runs through `d2l.ChatAPI` of [Section 18.7](02_pretrained.md#sec_lm_api), whose effort cell reports tokens and latency only; accuracy against effort lives here.

Reasoning tokens are counted from `usage` and sit inside completion tokens and `max_tokens`; a trace cut by the cap is a missing answer counted separately. Latency includes queueing, so tokens are the cost axis and latency is reported, not fitted. Budget forcing shifts the distribution: extension can fall into repeated n-gram loops, a truncated trace can yield an empty forced answer, and extension may not help an untrained model; a null result is taught through the flip-rate exercise.

### Adaptive Allocation by Difficulty <a id="seq-alloc" name="seq-alloc"></a>

With n samples drawn for problem i, the marginal gain of one more is

$$p\_i (1 - p\_i)^n,$$

decreasing in n, so the objective is separable and concave and greedy allocation is optimal for a fixed total. Small budgets fund the easiest problems first; nothing goes to a problem with $p\_i$ near zero. The continuous solution funds $p\_i \ge \lambda$ with

$$n\_i = \frac{\ln(\lambda / p\_i)}{\ln(1 - p\_i)},$$

and a uniform budget is optimal only when the $p\_i$ are equal. On four problems with $p = (0.05, 0.2, 0.5, 0.8)$ and budget 10, exhaustive search equals greedy to $10^{-12}$; on 300 problems with $p\_i \sim \mathrm{Beta}(0.5, 1)$ and budget 600, greedy coverage is 0.532 against 0.474 for two samples each (seeded, to be re-measured).

Since $p\_i$ is unknown, the rule uses a difficulty signal: agreement among four pilot samples, or their mean ORM score. The policy is fitted on the 500-problem validation split, frozen, and evaluated once on the 500-problem test split; pilot tokens are charged. `d2l.AllocationPolicy` is immutable after `freeze()` with `to_json`/`from_json`; `d2l.fit_allocation` asserts no test id is in validation data; `d2l.evaluate_policy` raises on reuse unless `force_reuse=True`. Repeated validation splits replace test reuse; a shuffled-label policy must be no better than the best fixed configuration in at least 90% of 50 seeds. The oracle-like `difficulty` field is reported but never selected.

The sequential form is vote-lead: sample until one answer class leads by a fixed margin, then stop and return the leader. At $p\_A = 0.8$, $p\_B = 0.2$, lead 3, it errs with probability 0.0154 and stops after 4.85 samples on average (`d2l.vote_lead_stop`). The greedy toy, oracle dashed and labelled "needs correctness, not deployable", is drawn.

### Overthinking and Length Penalties <a id="seq-overthinking" name="seq-overthinking"></a>

A long trace can spend most tokens after the answer was determined. The **first-correct-position** is where the answer first becomes correct; the **tail fraction** is the share after it (`d2l.first_correct_position`, `d2l.overthinking_stats`). A hand test fixes segmentation for `chain`; for free-form math, extractor agreement is reported on 20 traces, and position depends on extractor and segmentation.

Training can price length: add $-\mu l$ to the reward, μ the exchange rate between accuracy and tokens (the frontier's slope). A linear penalty on all answers rewards short wrong answers, so schemes gate by correctness (`scheme='kimi'`, `scheme='correct_only'`), and identical group lengths give reward 0.5 for all (a guard). Length is in tokens, never characters; accuracy is on fixed-weight strata with non-attempts as failures; a single weight is a product decision, so the deliverable is the frontier, with extra steps controlled by a continued baseline. The checkpoint of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) may already be short (gain small, stated), or the SFT-then-RL checkpoint of [Section 26.3](#sec_lm_reasoning_training) is a second baseline. A length reward on wrong answers is the hacking loophole of [Section 15.8](07_deep-reinforcement-learning-02-deep-q-networks.md#subsec_rl_sequences_hacking). The KL-regularized optimum of [Eq. 15.3.2](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_objective) tilts the policy by $e^{-\mu l/\beta}$ beside the reward tilt, μ the multiplier of [Section 35.6](03_mdl-optimization-06-constrained-optimization.md#sec_mdl-constrained-optimization-duality).

With $a\_\tau(l) = 1 - e^{-l/\tau}$ and μ = 0.004, the optimum of $a\_\tau(l) - \mu l$ is $l^\star = \tau\ln(1/(\mu\tau))$ when $\mu\tau \lt 1$ and 0 otherwise; $\tau \in \\{10, 30, 100, 300\\}$ gives 32, 64, 92, 0 tokens with accuracies 0.959, 0.882, 0.601, 0. Problems harder than $1/\mu$ are abandoned. `d2l.length_reward` reproduces the paper's example (lengths 100, 200, 300: 0.5, 0, -0.5 correct; 0, 0, -0.5 wrong) and is permutation-invariant.

### Many Samples from a Small Model against One Large Answer <a id="seq-ladder" name="seq-ladder"></a>

A second frontier compares many samples from a small model with one answer from a larger one, at equal FLOPs and equal wall-clock, on the 0.6B–8B ladder. Whether the small model wins depends on difficulty and memory-bound decode ([Section 13.1](05_computational-performance.md#sec_perf_model), [Section 11.3](03_transformers-01-the-transformer-block.md#sec_kv-cache)): FLOP-matched is not time-matched. The break-even query count is $Q^\star = C\_{\text{train}}/(2 N\_{\text{ne}} \Delta l)$, which at $C\_{\text{train}} = 10^{17}$, $N\_{\text{ne}} = 1.4 \times 10^9$ and 300 tokens saved is $1.19 \times 10^5$ queries (arithmetic, not data); `d2l.amortized_breakeven` computes it. The 8B pool extension is optional with 4B fallback; `d2l.match_budget` matches budgets within 2%, `d2l.stratified_frontier` builds panels, `d2l.pareto_front` marks dominated points hollow (base for [Section 27.5](11_agents.md#sec_lm_agent_eval)'s `d2l.agent_pareto`).

### Budget Forcing in Detail <a id="seq-budget-forcing-math" name="seq-budget-forcing-math"></a>

**Truncation** cuts the thinking block at B tokens, forces the end-of-thinking marker, and lets the model answer from the prefix. **Extension** strips the marker, appends a wait token, and continues up to m times. Truncation tests how much the model needs to answer; extension whether it can do better with more time.

The truncation curve is the effort frontier in miniature: at small B the forced answer is often wrong; at B equal to the natural length it equals the model's own; beyond, accuracy is flat. It is measured on Qwen3-1.7B thinking traces (`lm-tts-budget-v1`) with B in {256, 512, 1024, 2048, 4096} and m in {0, 1, 2, 4}; traces have up to 6,144 thinking tokens with offsets, so truncation is a prefix cut needing no regeneration; forced-answer completions are committed records.

Three failure modes: **empty forced answers** (counted as wrong, reported separately), **extension loops** (repeated n-grams, reported with the flip rate), and **extension without training** (may do nothing; a null result is reported). The flip-rate exercise counts answers changing from right to wrong and back.

**Statistics** are paired on the same traces: each B's forced answer against the model's natural-budget answer on the same problem, per-item paired intervals and the pool's seeds. Accuracy is reported per difficulty stratum because the curve is flat on easy problems and steep on hard ones: at B = 256 the easy stratum equals the natural answer, while the hard stratum's gap measures what the trace buys. Budget forcing is the **comparison arm** for length-penalized training: truncated baseline `d2l.budget_force` at B in {64, ..., 1024}; penalized arm trains the policy to stop earlier. Truncation changes no weights, the penalty changes the policy; both are plotted against tokens with strata as panels.

### Effort Levels and API Mechanics <a id="seq-effort-api" name="seq-effort-api"></a>

The deployed dial is an API field with provider-specific mechanics: DeepSeek-V4.1-Flash takes `reasoning` and encodes effort numerically in the prompt; gpt-oss sets one of three system-prompt levels; Qwen3.8 exposes `reasoning_effort` with `preserve_thinking`. The notebook runs through `d2l.ChatAPI` of [Section 18.7](02_pretrained.md#sec_lm_api); its effort cell reports tokens and latency only, and accuracy against effort is the section's measurement.

**Token accounting**: reasoning tokens sit inside completion tokens and `max_tokens`; a capped trace is a missing answer, counted separately. Reasoning tokens come from `usage`. The T1 arm is about 4,500 calls at effort low, medium, high on `chain` unseen and harder (500 each) and MATH-500 (public), `max_tokens` 16,384, recorded once and replayed at T0 from `lm-effort-api-v1`.

**Latency** includes queueing; reported, not fitted — the cost axis is tokens, with provider and served model per response. **Served id** is recorded because a router can silently substitute a model; if numeric effort does not pass the router, low/medium/high are used — a documented fallback. **Reproducibility** rests on stored responses, fixed prompts and sampling settings, and one pinned provider; a changed deployment is visible in the served id while replay uses stored responses.

### Allocation Theory in Detail <a id="seq-alloc-math" name="seq-alloc-math"></a>

Allocate n_i samples to problem i with total B to maximize expected coverage sum_i [1 − (1 − p_i)^{n_i}]. The n-th sample's marginal gain p_i(1 − p_i)^n decreases in n; a separable objective with decreasing marginals is discrete-concave, and greedy is optimal by the exchange argument.

The continuous relaxation: multiplier λ sets each marginal to λ, p_i(1 − p_i)^{n_i} = λ, so funded problems have p_i ≥ λ and

$$n\_i = \frac{\ln(\lambda/p\_i)}{\ln(1 - p\_i)}.$$

This is water-filling: more budget to larger marginal gain, none below the threshold, λ chosen so n_i sum to B. Uniform n_i = B/m equalizes n_i but not marginals; optimal only when p_i are equal. Convexity of 1 − (1−p)^n in p makes a plan built on mean p optimistic: spreading beats uniform only if allocation follows the marginal.

The four-problem toy: with p = (0.05, 0.2, 0.5, 0.8) and budget 10, greedy equals exhaustive search to $10^{-12}$, spending on 0.8, then 0.5, then 0.2, reaching 0.05 only when the others' marginals fall below it. In the 300-problem Beta(0.5, 1) simulation with budget 600, greedy coverage is 0.532 against 0.474 for two samples each. Greedy uses true p_i, which a deployment lacks (oracle dashed, "needs correctness, not deployable").

In practice the signal comes from four pilot samples — agreement, or mean ORM score. The policy is fitted on validation (signal as feature, pilot success as target), frozen, and evaluated once on test; pilot tokens are charged to every problem. The signal is noisy at four samples, so greedy's advantage over uniform shrinks with noise; the fitted policy is reported against the best fixed configuration at the same average cost. The `difficulty` field is the generator's parameter, never selected. At the boundary, p_i near zero gets no samples and p_i near one is funded first: the funded set is $\\{i : p\_i \ge \lambda\\}$.

### Policy Fitting, Freezing and the Null Test <a id="seq-policy-fitting" name="seq-policy-fitting"></a>

The allocation policy is the section's one trained inference-time object, treated like a model: fit on validation, freeze, evaluate once, test the null. **Features** are pilot agreement (modal class fraction among four samples) and mean ORM score, computed from pilot tokens charged to every problem; the policy budget is what remains after the pilot.

The **fit** uses the 500-problem validation split: the pilot feature predicts p_i and greedy uses predicted p_i. `d2l.AllocationPolicy` is immutable after `freeze()`, serializes with `to_json`/`from_json`, and records the validation digest; `d2l.fit_allocation` asserts no test id is in validation data; `d2l.evaluate_policy` raises on a second evaluation unless `force_reuse=True`. The notebook uses five repeated validation splits and reports sign agreement.

The **null test**: fitting on shuffled validation labels destroys the signal; such a policy must be no better than the best fixed configuration in at least 90% of 50 seeds. The best fixed configuration is the best uniform budget per stratum on validation at the same average cost. The oracle-like difficulty field is reported but never selected. The claim is the fitted policy's cost-accuracy point against the best fixed configuration on test, evaluated once per frozen policy, with sign agreement across five validation splits.

### Vote-Lead Stopping in Detail <a id="seq-vote-lead" name="seq-vote-lead"></a>

Sample until one answer class leads the runner-up by margin L, then stop and return the leader. In the binary case with leader probability p and runner-up q = 1 − p, the lead is a random walk from 0 with steps +1 (p) and −1 (q), stopping at ±L. The leader wins with

$$P\_+ = \frac{p^L}{p^L + q^L},$$

so the error is $q^L/(p^L + q^L)$: at p = 0.8, q = 0.2, L = 3, 0.0154. As L grows the error falls geometrically at q/p; as p approaches 1/2 the error approaches 1/2 for every L — the rule cannot manufacture a decision when classes are equally likely, only decide faster when they are not.

The **expected stopping time** is the gambler's-ruin duration:

$$E[T] = \frac{1}{q - p}\left[L - 2L \frac{1 - (q/p)^L}{1 - (q/p)^{2L}}\right],$$

4.85 samples at p = 0.8, q = 0.2, L = 3. With a third outcome of probability s = 1 − p − q, stays only slow the walk: use p' = p/(p + q), q' = q/(p + q), and divide E[T] by (p + q). At p_A = 0.7, p_B = 0.2, L = 2, error 0.0755 and E[T] with stay factor 0.9 is 3.40 samples: a smaller margin decides faster and errs more often.

The rule is the **sequential counterpart** of the parallel majority: the majority fixes N and votes at the end; vote-lead stops when evidence reaches a boundary. Its disadvantage is that stopping early when the lead is large drains the sample of hard problems. `d2l.vote_lead_stop` implements it on the committed pools.

### Measuring Overthinking <a id="seq-overthinking-detail" name="seq-overthinking-detail"></a>

**Overthinking** is the share of a trace spent after the answer was determined. The **first-correct-position** is the position where the answer first becomes correct (earliest prefix whose extracted answer is correct), as a token index or fraction of length. The **tail fraction** is 1 minus the ratio of first-correct-position to total length. `d2l.first_correct_position` and `d2l.overthinking_stats` compute both.

**Segmentation** matters: for `chain` the trace is `Step k:` lines and the hand test fixes segmentation; for free-form math the position depends on the extractor (regex vs boxed-answer). Extractor agreement is reported on 20 traces — a diagnostic, not a label.

The **population reading** is tail fraction by difficulty stratum: easy problems have an early answer and long tail; hard ones find the answer late or not at all. A half-tokens-after-answer trace is the "abandoned tail" the penalty prices; a last-token answer is the "late answer" the penalty should not punish.

A **guard**: the statistic needs the gold answer, so it works on benchmarks but not deployed problems; the exercise asks for a trace-only detector with precision/recall against the gold statistic. **Strata weights** are fixed across arms with non-attempts as failures.

### Length-Penalty Reward Design in Detail <a id="seq-length-reward-math" name="seq-length-reward-math"></a>

The length penalty prices tokens at rate μ: a correct answer's reward becomes $1 - \mu l$, l in tokens; μ is the slope of the accuracy-tokens frontier, a product decision, so the deliverable is the frontier over μ.

**Gating**: a linear penalty on all answers rewards a short wrong answer, so schemes gate by correctness (`scheme='kimi'`, `scheme='correct_only'`): the penalty applies to correct answers. The paper's example: lengths 100, 200, 300 get 0.5, 0, −0.5 for correct and 0, 0, −0.5 for wrong; the correct row is linear at slope 1/200 per token, the wrong row flat until 1/μ = 200 tokens then falling. The notebook reproduces it and checks permutation invariance.

The **group guard**: identical group lengths give zero length variance; the guard sets reward 0.5 for all members, giving equal advantage 0 and no signal from a degenerate group.

The **KL reading**: the KL-regularized optimum of [Eq. 15.3.2](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_objective) and [Eq. 15.3.3](07_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_optimum) tilts by $e^{-\mu l/\beta}$ beside the reward tilt — μ is the price of a token in reward units, β converts it to log-probability per token, the dual variable of [Section 35.6](03_mdl-optimization-06-constrained-optimization.md#sec_mdl-constrained-optimization-duality).

The **abandoned-difficulty** case: with $a\_\tau(l) = 1 - e^{-l/\tau}$, maximizing $a\_\tau(l) - \mu l$ gives $l^\star = \tau \ln(1/(\mu\tau))$ when $\mu\tau \lt 1$ and 0 otherwise. Problems with τ ≥ 1/μ are abandoned: at μ = 0.004, τ = 250. The longest funded trace is $1/(e\mu) \approx 92$ at τ = 1/(eμ). At μ = 0.004, τ = 10, 30, 100, 300 give l* = 32, 64, 92, 0 and accuracies 0.959, 0.882, 0.601, 0.

**Measurement choices**: length in tokens, never characters; accuracy on fixed-weight strata with non-attempts as failures; extra training steps controlled by a continued baseline. A length reward on wrong answers is the hacking loophole of [Section 15.8](07_deep-reinforcement-learning-02-deep-q-networks.md#subsec_rl_sequences_hacking).

### The Size Ladder, FLOPs and Amortization <a id="seq-ladder-detail" name="seq-ladder-detail"></a>

The second frontier's axes are equal FLOPs and equal wall-clock, differing because decode is memory-bound ([Section 11.3](03_transformers-01-the-transformer-block.md#sec_kv-cache), [Section 13.1](05_computational-performance.md#sec_perf_model)). FLOP-matched is not time-matched; a small model's many samples can be FLOP-equal to a large model's one answer and much slower, and the ordering can flip.

**FLOP accounting**: a sample of length L costs about $2N\_{\text{ne}}L$ FLOPs; N samples $2N\_{\text{ne}}LN$. **Amortization**: if training costs $C\_{\text{train}}$ and saves Δl tokens per query, the break-even query count is

$$Q^\star = \frac{C\_{\text{train}}}{2N\_{\text{ne}}\Delta l}.$$

At $C\_{\text{train}} = 10^{17}$, $N\_{\text{ne}} = 1.4 \times 10^{9}$, Δl = 300, $Q^\star = 1.19 \times 10^5$ queries — arithmetic, not data. The **ladder** runs 0.6B to 8B on clean splits, 8B optional with 4B fallback; `d2l.match_budget` matches budgets within 2%, `d2l.stratified_frontier` builds panels, `d2l.pareto_front` marks dominated points hollow. A **caveat** is batching: batched N samples share the weight read, so the conclusion is conditional on batching, with `tab_lm_seq_speed` the measurement.

### Evaluation Protocol and Statistics for the Effort Dial <a id="seq-eval-protocol" name="seq-eval-protocol"></a>

The two arms are different models, kept apart. The **T1 arm** is the effort dial: DeepSeek-V4.1-Flash-1017 through `d2l.ChatAPI` at three effort settings on `chain` unseen and harder (500 each) and MATH-500 (public), with reasoning tokens, latency and correctness per item, recorded once (about 4,500 calls, `max_tokens` 16,384) and replayed at T0 from `lm-effort-api-v1`; pinned model, one provider, served id per response, low/medium/high if numeric effort does not pass the router. The **budget sweep** uses Qwen3-1.7B traces (`lm-tts-budget-v1`), up to 6,144 thinking tokens, forced answers at B in {256, 512, 1024, 2048, 4096}, m in {0, 1, 2, 4}. The **allocation policy** is fitted on the 500-problem validation split, evaluated once on test (`lm-alloc-policy-v1`, frozen); a live budget-forcing demonstration runs on 20 problems. `tab_lm_seq_policy` reports the frozen policy, `tab_lm_seq_speed` the tokens-per-second table. The dial and T2 arm are compared stratum by stratum.

The **T2 arm** is a length-penalized continuation of the GRPO checkpoint of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) (`lm-grpo-qwen3-1p7b-base`) with `d2l.length_reward(scheme='kimi')` for S steps (S from that ledger), compared with a same-steps control and the truncated baseline of `d2l.budget_force` at B in {64, ..., 1024}; optional shortest-of-8 SFT and concision self-distillation arms.

**Checks**: `d2l.budget_force` on a stub engine; `d2l.length_reward` reproducing the paper's example; the shuffled-label null test; `d2l.match_budget` within 2%. **Claims**: tokens rise with effort on every item while accuracy rises on hard items only, paired per item; the fitted policy beats the best fixed configuration at the same average cost on test, evaluated once, with five validation splits' sign agreement; for T2, the penalized frontier dominates the truncated baseline on easy and medium strata and loses on harder, stated only if the matched-budget paired interval excludes zero and the T2 difference exceeds twice the T1 seed spread (`tab_lm_effic_summary`).

The **T1 reduction** (`scale='t1'`) is the Qwen3-0.6B GRPO checkpoint (`lm-grpo-qwen3-0p6b`) with a 30-step LoRA continuation, 100 problems per stratum, three seeds; plots rebuild from `lm-effic-logs-v1`. **Reused pieces**: `d2l.load_tts_pool`, `d2l.answer_classes`, `d2l.majority_vote`, `d2l.accuracy_vs_cost`, `d2l.ProcessScorer`, `d2l.behavior_stats`, `d2l.eval_families`, `d2l.compute_matched_grid`, `d2l.grpo_train`, `d2l.verify_math`, `d2l.OnPolicyDistiller`, `d2l.Benchmark`, `d2l.ChatAPI`, `d2l.chat_batch`, `d2l.paired_bootstrap`; the GRPO reward closure passes `group_ids` from prompt-major order (`idx // cfg.K`).

### Worked Cases: Allocation, Vote-Lead and Length by Numbers <a id="seq-worked" name="seq-worked"></a>

**Greedy allocation on four problems.** With p = (0.05, 0.2, 0.5, 0.8), successive marginal gains: 0.8: 0.8, 0.16, 0.032; 0.5: 0.5, 0.25, 0.125, 0.0625, 0.03125; 0.2: 0.2, 0.16, 0.128, 0.1024, 0.08192; 0.05: 0.05, 0.0475, 0.0451. The ten largest give allocation (0, 5, 3, 2) — two to 0.8, three to 0.5, five to 0.2, none to 0.05. Coverage is 0 + 0.6723 + 0.875 + 0.96 = 2.5073 against 2.3533 for 2.5 samples each (uniform relaxation); the 0.05 problem gets nothing because its first marginal 0.05 is below the ten selected. Exhaustive search agrees with the heap to $10^{-12}$.

**Beta simulation.** 300 problems, p_i ~ Beta(0.5, 1), budget 600: greedy coverage 0.532 against 0.474 for two samples each (seeded, to be re-measured).

**Vote-lead numbers.** At p = 0.8, q = 0.2, L = 3: error 0.008/(0.512 + 0.008) = 0.0154, time 4.85. At p = 0.7, q = 0.2, L = 2: error 0.04/(0.49 + 0.04) = 0.0755, time 3.056/0.9 = 3.396 with stay factor 0.9. A smaller margin decides about one and a half samples sooner and errs about five times more often.

**Length cases.** With μ = 0.004:

| τ | μτ | l* | accuracy |
|---|---|---|---|
| 10 | 0.04 | 32 | 0.959 |
| 30 | 0.12 | 64 | 0.882 |
| 100 | 0.40 | 92 | 0.601 |
| 300 | 1.20 | 0 | 0 |

l* = τ ln(1/(μτ)) for μτ < 1, else 0; accuracy $a\_\tau(l^\star) = 1 - \mu\tau$. τ = 1/μ = 250 is where accuracy falls to zero; the largest l* is 1/(eμ) = 92 at τ = 1/(eμ). At τ = 10, ln(1/0.04) = 3.22 so l* = 32; at τ = 100, ln(2.5) = 0.916 so l* = 92.

**Amortization and FLOP numbers.** $Q^\star = 10^{17}/(2 \times 1.4 \times 10^9 \times 300) = 1.19 \times 10^5$ queries. 4B-to-0.6B FLOP ratio 6.67, 8B-to-0.6B 13.3. Reward example: lengths 100, 200, 300 with μ = 1/200 give correct 0.5, 0, −0.5 and wrong 0, 0, −0.5.

### Related Methods and Contrasts <a id="seq-relations" name="seq-relations"></a>

**Parallel sampling** ([Section 26.5](#sec_lm_parallel_tts)) fixes N and votes; the sequential arm fixes a stopping rule and lets the number of samples or trace length follow. Vote-lead is the sequential form of the majority vote; the two frontiers meet on the same token axis — parallel averages errors, sequential spends by difficulty. **RL on length**: the length penalty is a reward term in a GRPO continuation ([Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr)), budget forcing is inference-time truncation — the training and inference faces of the dial, compared on one frontier. **Prompt instructions**: "answer concisely" is cheap and uncontrolled, the API effort field a model-card setting, budget forcing a hard budget; the notebook uses the field and forcing, leaving the prompt to the concision self-distillation arm. **Constrained optimization**: μ is a Lagrangian multiplier (dual of [Section 35.6](03_mdl-optimization-06-constrained-optimization.md#sec_mdl-constrained-optimization-duality)); the frontier's slope is the multiplier. **Agents**: interleaved thinking ([Section 27.3](11_agents.md#sec_lm_agent_loops)) puts tool observations in the trace that the stopping rule cannot truncate.

### Limits of the Evidence <a id="seq-limits" name="seq-limits"></a>

The **API arm** is one model family through one provider at three settings, recorded once; latency includes queueing and is not fitted; a changed deployment is visible only in the served id. The **budget sweep** is one trace source (Qwen3-1.7B), B up to 4096, m up to 4. The **allocation policy** is fitted on validation and evaluated once on test; features are noisy pilot signals, pilot tokens are charged, and the oracle uses true p_i. The null test is over 50 seeds and repeated validation splits are five. **Vote-lead** is exact in the binary model and simulated for more classes. **T2** is single-seed at full scale with the T1 three-seed reduction as yardstick; differences are claimed only past twice the T1 seed spread, with matched budgets within 2% and paired intervals. **Strata** are fixed-weight with non-attempts as failures. **Overthinking statistics** depend on extractor and segmentation; the **size ladder**'s 8B extension is optional, wall-clock depends on batching, and the two arms are compared stratum by stratum.

### Open Questions: Sequential and Adaptive Test-Time Compute <a id="seq-open" name="seq-open"></a>

- **Online allocation.** The policy is fitted and frozen; a deployment would update p_i as samples arrive. Whether an online policy beats the frozen one is unmeasured.
- **Better difficulty signals.** A learned confidence head, self-critique or ensemble could replace pilot agreement; a signal costing a full forward pass is a sample by another name.
- **Stopping rules beyond vote-lead.** An SPRT on the likelihood ratio of the leading classes would be optimal; a rule also stopping when a lead is unlikely within budget would combine boundary and budget.
- **Overthinking detector without the gold answer.** Repeated solution rounds, confidence collapse or agreement with an earlier prefix; precision/recall against the gold statistic would show deployability.
- **Interaction with training.** Whether a concise policy is easier to stop, and whether the penalty's frontier composes with the allocation's, is open.
- **Cross-model transfer.** The effort dial is one family and the budget sweep one trace source; whether orderings and curve shapes transfer is untested.

### A Checklist for an Effort-Dial Experiment <a id="seq-checklist" name="seq-checklist"></a>

1. **Pin the model and record the served id** per response; record levels actually served if numeric effort does not pass the router.
2. **Count tokens inside the API's usage.** Reasoning tokens sit inside completion tokens and `max_tokens`; a capped trace is a missing answer, counted separately.
3. **Report latency but do not fit it.** The cost axis is tokens.
4. **Store the responses and replay.** The API sweep is recorded once (about 4,500 calls) and replayed at T0.
5. **Pair the comparisons** on the same problem.
6. **Count budget-forcing failures** — empty forced answers, n-gram loops, extension without training.
7. **Freeze the allocation policy and evaluate once.** Fit on validation, assert no test id, raise on reuse unless `force_reuse=True`, use repeated validation splits.
8. **Run the null test** (no better than the best fixed configuration in 90% of 50 seeds).
9. **Control the training steps** with a same-steps control and truncated baseline at matched budgets within 2%.
10. **Keep the strata fixed** with non-attempts as failures.

### What the Section Establishes <a id="seq-closing" name="seq-closing"></a>

The exact content: the effort dial is budget forcing — truncation forces an answer at B tokens, extension appends wait tokens up to m times, and the truncation curve is flat on easy problems and steep on hard ones. Adaptive allocation is a concave knapsack solved by greedy: marginal gain p_i(1 − p_i)^n is decreasing, the continuous solution funds p_i ≥ λ with n_i = ln(λ/p_i)/ln(1 − p_i). Vote-lead errs with probability q^L/(p^L + q^L) and stops in the gambler's-ruin time (0.0154 and 4.85 at p = 0.8, q = 0.2, L = 3). The length penalty prices tokens at μ, gated by correctness, tilts the KL optimum by e^{−μl/β}, abandons τ ≥ 1/μ and caps funded traces at 1/(eμ). The size ladder compares many small samples with one large answer at equal FLOPs and wall-clock; Q* = C_train/(2N_ne Δl) is arithmetic.

The claims are narrow: tokens rise with effort on every item while accuracy rises on hard items only; the fitted policy beats the best fixed configuration at the same average cost on test, evaluated once; the penalized frontier dominates on easy and medium strata and loses on harder. A budget is a frontier only when difficulty is known.

### Notation for This Section <a id="seq-notation" name="seq-notation"></a>

N is the parallel section's sample count; here n_i is the allocation budget per problem and B the total budget (and B the token budget in forcing: {256, ..., 4096} for truncation, {64, ..., 1024} for the baseline) — the tables state which. Accuracy symbols: p_i per-problem success rate, p and q leading and runner-up class probabilities in vote-lead, L lead margin, μ accuracy-token exchange rate, l length in tokens, τ difficulty scale, λ allocation threshold. Sizes: $N\_{\text{ne}}$, $C\_{\text{train}}$, Δl tokens saved per query, $Q^\star$ break-even count. Effort levels are named in words; schemes are `scheme='kimi'` and `scheme='correct_only'` of `d2l.length_reward`.

### An Annotated Example: One Easy and One Hard Problem through the Dial <a id="seq-example" name="seq-example"></a>

The opening example: one easy and one hard `chain` problem at three effort levels (illustrative, not committed results).

| effort | easy tokens | easy correct | hard tokens | hard correct |
|---|---|---|---|---|
| low | 180 | yes | 300 | no |
| medium | 520 | yes | 1,200 | no |
| high | 2,400 | yes | 4,500 | yes |

Tokens rise with effort on both (180 → 520 → 2,400; 300 → 1,200 → 4,500), while accuracy rises only on the hard one. The easy answer is the same at all levels; high effort spends 2,400 tokens to return an answer low effort returned in 180. The difference, 2,220 tokens, is the tail the first-correct-position metric makes visible: the easy answer is determined at low effort and the rest is overthinking; the hard answer is determined only at high effort, so low and medium are insufficient reasoning. Tail fraction is high for easy, first-correct-position late for hard.

**Cost reading**: high effort costs about 13 times low on easy and 15 times on hard; the easy points lie on a horizontal accuracy-vs-tokens line, the hard points on a rising line. **Truncation reading**: a forced answer at B = 256 on easy equals the low-effort answer; on hard it is wrong — the table's rows are the truncation curve's strata, drawn as separate panels. **Length-penalty reading**: the easy 2,400-token trace is what the penalty should shorten (reward at μ = 0.004 falls by 9.6 points against the 180-token answer); the hard 4,500-token trace must not be shortened to zero. No single μ is right for both.

### Reading the Section's Claims <a id="seq-reading" name="seq-reading"></a>

Claims have the four-field form: comparison, metric, interval, sign test. The **effort claim**: tokens rise with effort on every item while accuracy rises on hard items only — within item across effort levels, paired by item.

The **policy claim**: the fitted policy beats the best fixed configuration at the same average cost on test, evaluated once per frozen policy, with five validation splits' sign agreement — comparison against the best uniform budget per stratum on validation, metric cost-accuracy point, interval over test problems, sign test across validation splits and the shuffled-label null.

The **T2 claim**: the penalized frontier dominates the truncated baseline on easy and medium strata and loses on harder, only if the matched-budget paired interval excludes zero and the T2 difference exceeds twice the T1 seed spread.

Ruled out: small-model many samples do not beat a large model's one answer in general (the ladder is stratified and conditional on FLOPs and wall-clock); the dial is not a universal ordering (dial and T2 arm are different models, compared stratum by stratum). The **negative claims**: a linear penalty on wrong answers rewards guessing; first-correct-position depends on the extractor; the oracle allocation is not deployable; the shuffled-label policy must fail the null. Quote a number with its stratum, arm and seed rule.

### Difficulty Signals and Their Calibration <a id="seq-signals" name="seq-signals"></a>

The allocation's value depends on how well the pilot's signal predicts p_i. **Pilot agreement** is the fraction of four pilot samples giving the modal class (1, 0.75, 0.5, 0.5 or 0.25); for binary answers, agreement of all four has probability $p^4 + (1-p)^4$, a noisy monotone signal. The **mean ORM score** is the average correctness probability of the pilot responses. Both are computed from pilot tokens and charged.

**Calibration** to p_i is fitted on validation by a small monotone model (isotonic or logistic), checked by predicted vs observed validation rates by feature bin: monotone but miscalibrated is correctable, non-monotone is not.

**Pilot noise**: four samples estimate p_i with standard error $\sqrt{p\_i(1-p\_i)/4}$ — 0.25 at p_i = 0.5 — so the ordering is coarse. **Pilot cost**: four samples per problem is fixed overhead; if allocation is about ten samples, the pilot is 40 percent of the budget, which is why it is four and not sixteen.

Alternatives not used: a **learned confidence head** (one forward pass, cheaper), a **self-critique** (a sample by another name), an **ensemble of small models** (a third call). The **oracle difficulty field** is the limit: the gap to the oracle is what a better signal could close; the gap to the best fixed configuration is what the policy already closes, both with the pilot charged. **Transfer**: validation and test share the problem distribution; a different difficulty mix needs recalibration.

### What the Notebook Measures <a id="seq-notebook" name="seq-notebook"></a>

The notebook asks how accuracy and tokens move with the effort dial by difficulty, and whether a length penalty shifts the frontier. The T1 arm is the effort dial: DeepSeek-V4.1-Flash-1017 through `d2l.ChatAPI` at three effort settings on `chain` unseen and harder (500 each) and MATH-500 (public), recording reasoning tokens, latency and correctness, about 4,500 calls with `max_tokens` 16,384, replayed at T0 from `lm-effort-api-v1`; pinned model and one provider with the served id per response. The budget sweep uses Qwen3-1.7B traces (`lm-tts-budget-v1`), up to 6,144 thinking tokens, forced answers at $B \in \\{256, 512, 1024, 2048, 4096\\}$, $m \in \\{0, 1, 2, 4\\}$. The allocation policy is fitted on the 500-problem validation split, evaluated once on test (`lm-alloc-policy-v1`, frozen); a live budget-forcing demonstration runs on 20 problems. `tab_lm_seq_policy` reports the frozen policy, `tab_lm_seq_speed` the tokens-per-second table; the dial and T2 arm are compared stratum by stratum.

The T2 arm is a length-penalized continuation of the GRPO checkpoint of [Section 25.4](09_rl-02-rl-with-verifiable-rewards.md#sec_lm_rlvr) (`lm-grpo-qwen3-1p7b-base`) with `d2l.length_reward(scheme='kimi')` for S steps, compared with a same-steps control and the truncated baseline of `d2l.budget_force` at $B \in \\{64, \ldots, 1024\\}$; optional shortest-of-8 SFT and concision self-distillation arms.

Checks: the allocation, vote-lead and length-penalty cells; `d2l.budget_force` on a stub engine; `d2l.length_reward` reproducing the paper's example; the shuffled-label null test; `d2l.match_budget` within 2%. Claims: tokens rise with effort on every item while accuracy rises on hard items only, with paired intervals; the fitted policy beats the best fixed configuration at the same average cost on test, evaluated once, with five validation splits' sign agreement; the T2 penalized frontier dominates the truncated baseline on easy and medium strata and loses on harder, only under matched-budget paired intervals excluding zero and past twice the T1 seed spread (`tab_lm_effic_summary`). Reused pieces: `d2l.load_tts_pool`, `d2l.answer_classes`, `d2l.majority_vote`, `d2l.accuracy_vs_cost`, `d2l.ProcessScorer`, `d2l.behavior_stats`, `d2l.eval_families`, `d2l.compute_matched_grid`, `d2l.grpo_train`, `d2l.verify_math`, `d2l.OnPolicyDistiller`, `d2l.Benchmark`, `d2l.ChatAPI`, `d2l.chat_batch`, `d2l.paired_bootstrap`. The T1 reduction (`scale='t1'`) is the Qwen3-0.6B GRPO checkpoint (`lm-grpo-qwen3-0p6b`) with a 30-step LoRA continuation, 100 problems per stratum, three seeds; plots rebuild from `lm-effic-logs-v1`.

<!-- Figure slot: fig_lm_seq_budget: accuracy and tokens against effort level and against forced budget, by difficulty stratum. -->
<!-- Figure slot: fig_lm_effic_frontier: accuracy against tokens for the dial, the truncated baseline and the penalized arm, dominated points hollow, strata as panels. -->
<!-- Figure slot: fig_lm_seq_alloc_toy: the greedy allocation on four problems, with the oracle dashed and labelled "needs correctness, not deployable". -->

### Summary <a id="summary-6" name="summary-6"></a>

- The effort dial is budget forcing: truncation at B thinking tokens forces an answer, extension appends wait tokens up to m times; failure modes are empty forced answers, n-gram loops and extension without training; tokens are the cost axis, latency reported and not fitted.
- Adaptive allocation is a concave knapsack: marginal gain $p\_i(1-p\_i)^n$, greedy optimal, continuous solution funds $p\_i \ge \lambda$ with $n\_i = \ln(\lambda/p\_i)/\ln(1-p\_i)$; the four-problem toy allocates (0, 5, 3, 2) with coverage 2.507 against 2.353 uniform.
- The policy is fitted on validation from pilot features, frozen with `to_json`/`from_json`, evaluated once on test, and tested against a shuffled-label null (no better than the best fixed configuration in 90% of 50 seeds); the oracle difficulty field is never selected.
- Vote-lead errs with probability $q^L/(p^L + q^L)$ and stops in the gambler's-ruin time: at p = 0.8, q = 0.2, L = 3, error 0.0154 and time 4.85; at p = 0.7, q = 0.2, L = 2, 0.0755 and 3.40.
- The length penalty $R - \mu l$ is gated by correctness, tilts the KL optimum by $e^{-\mu l/\beta}$, and with $a\_\tau(l) = 1 - e^{-l/\tau}$ gives $l^\star = \tau\ln(1/(\mu\tau))$ for $\mu\tau \lt 1$ else 0; τ ≥ 1/μ is abandoned and the longest funded trace is $1/(e\mu)$ (32, 64, 92, 0 at τ = 10, 30, 100, 300 for μ = 0.004).
- The size ladder compares many small samples with one large answer at equal FLOPs and wall-clock; decode is memory-bound, so FLOP-matched is not time-matched; break-even is $Q^\star = C\_{\text{train}}/(2N\_{\text{ne}}\Delta l) = 1.19 \times 10^5$.
- The notebook runs the API effort dial (about 4,500 calls replayed at T0), the Qwen3-1.7B budget sweep, the frozen allocation policy, and the length-penalized GRPO continuation against control and truncated baselines, with a three-seed T1 reduction.
- Claims: tokens rise with effort on every item while accuracy rises on hard items only; the fitted policy beats the best fixed configuration at the same average cost on test; the penalized frontier dominates on easy and medium strata and loses on harder, under matched-budget paired intervals exceeding twice the T1 seed spread.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(derive) Greedy optimality and the threshold.** Show by exchange that greedy is optimal; derive $n\_i = \ln(\lambda/p\_i)/\ln(1-p\_i)$ with funded set $p\_i \ge \lambda$; evaluate the four-problem toy (budget 10): allocation (0, 5, 3, 2), coverage 2.5073 against 2.3533 uniform.
1. **(derive) The vote-lead error and stopping time.** Derive $\Pr[A \text{ wins}] = p^L/(p^L + q^L)$ and the gambler's-ruin duration; check 0.0154 and 4.85 at p = 0.8, q = 0.2, L = 3, and 0.0755 and 3.40 at p = 0.7, q = 0.2, L = 2 (stay 0.1).
1. **(derive) The length-penalty optimum and longest trace.** Show $l^\star = \tau\ln(1/(\mu\tau))$ for $\mu\tau \lt 1$ else 0; evaluate τ = 10, 30, 100, 300 at μ = 0.004 (32, 64, 92, 0; 0.959, 0.882, 0.601, 0); show τ ≥ 1/μ = 250 is abandoned and max l* = $1/(e\mu) = 92$.
1. **(derive) The break-even count and FLOP ratios.** Show $Q^\star = C\_{\text{train}}/(2N\_{\text{ne}}\Delta l)$, evaluate at $C\_{\text{train}} = 10^{17}$, $N\_{\text{ne}} = 1.4 \times 10^9$, Δl = 300 (1.19 × 10^5), and compute 4B/0.6B and 8B/0.6B ratios (6.67, 13.3).
1. **(check) Wait insertions and the stub engine.** Confirm `d2l.budget_force` emits exactly B thinking tokens when bound and at most B with two wait insertions; reproduce the committed forced-answer rows from stored traces.
1. **(measure) Budget forcing against the effort dial.** Compare `d2l.budget_force` at B with the API effort levels on the same items; report accuracy, tokens, missing answers and flip rate after extension.
1. **(measure) Flip rate and the size ladder.** Count answers changing right-to-wrong and back and n-gram loops; compare 64 samples from 0.6B with one answer from 4B and 8B at equal FLOPs and wall-clock, reporting the flip stratum.
1. **(check) The null test.** Fit the allocation policy on shuffled validation labels and compare with the best fixed configuration across 50 seeds; confirm the null is no better in at least 90%.
1. **(measure) T2 against the truncated baseline by stratum.** Compare the penalized arm with control and truncated baseline at matched budgets within 2%; report paired intervals per stratum and whether the T2 difference exceeds twice the T1 seed spread.
1. **(open) Overthinking from the trace alone.** Detect redundant solution rounds without the gold answer; report precision and recall against gold labels.
1. **(open) An SPRT stopping rule.** Replace vote-lead with an SPRT on the likelihood ratio of the two leading classes at the same error tolerance; compare error rate and expected stopping time.

