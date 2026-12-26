# Distillation and Reasoning <a id="chap_lm_reasoning" name="chap_lm_reasoning"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Knowledge Distillation](#sec_lm_distillation)
- [On-Policy Distillation](#sec_lm_onpolicy_distillation)
- [Training Reasoning Models](#sec_lm_reasoning_training)
- [Verifiers and Process Supervision](#sec_lm_verifiers)
- [Parallel Test-Time Compute](#sec_lm_parallel_tts)
- [Sequential and Adaptive Test-Time Compute](#sec_lm_sequential_tts)

The reader has a 1.7B model that solves the arithmetic family after the reinforcement learning of [Chapter 25](24_chapter_lm-08-rl.md#chap_lm_rl), and a 0.6B model that does not. This chapter moves the capability into the smaller model, and then shows how to buy accuracy at the moment of answering with tokens instead of parameters.

The sections follow the route from distillation to inference-time compute. [Section 26.1](#sec_lm_distillation) asks what a student can learn from the teacher's distribution that samples never show; [Section 26.2](#sec_lm_onpolicy_distillation) scores the student's own samples with the teacher as a dense reward; [Section 26.3](#sec_lm_reasoning_training) compares SFT on traces, RL from a base model and distillation in a reasoning pipeline; [Section 26.4](#sec_lm_verifiers) turns an outcome scorer into a step-level one; [Section 26.5](#sec_lm_parallel_tts) samples many answers and finds where the majority vote saturates; and [Section 26.6](#sec_lm_sequential_tts) sets the reasoning budget with an effort dial or a length penalty. The reward models and the trainer come from [Chapter 25](24_chapter_lm-08-rl.md#chap_lm_rl), and tool calls inside a reasoning trace are [Section 27.3](24_chapter_lm-10-agents.md#sec_lm_agent_loops).

Running examples use Qwen3-0.6B-Base and Qwen3-1.7B-Base as students and Qwen3-1.7B, Qwen3-8B and Qwen3.5-4B as teachers through `d2l.load_hf`: Qwen3-1.7B is the T1 teacher, Qwen3-8B the T2 and T3 teacher, and Qwen3.5-4B in thinking mode generates the traces of [Section 26.3](#sec_lm_reasoning_training). The effort dial of [Section 26.6](#sec_lm_sequential_tts) runs on DeepSeek-V4.1-Flash through the client of [Section 18.7](24_chapter_lm-01-pretrained.md#sec_lm_api), and the judge is the part's Qwen3.8-27B. Every notebook commits its logs, traces and pools to `DATA_HUB` so the analysis cells run without a GPU.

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
- The [RLHF Book](https://rlhfbook.com/) places distillation and reasoning RL next to the objectives of [Chapter 25](24_chapter_lm-08-rl.md#chap_lm_rl).

**Reasoning and test-time compute**

- Lilian Weng, [Why We Think](https://lilianweng.github.io/posts/2025-05-01-thinking/), maps parallel and sequential test-time compute and process and outcome reward models, the vocabulary of [Section 26.4](#sec_lm_verifiers) to [Section 26.6](#sec_lm_sequential_tts).
- Sebastian Raschka, [Reasoning from Scratch](https://github.com/rasbt/reasoning-from-scratch), gives from-scratch inference scaling, self-consistency and GRPO, the code reference for [Section 26.3](#sec_lm_reasoning_training) and the test oracle for the voting code of [Section 26.5](#sec_lm_parallel_tts).
- Jay Alammar, [The Illustrated DeepSeek-R1](https://newsletter.languagemodels.co/p/the-illustrated-deepseek-r1), draws the R1 pipeline, and [Open R1](https://github.com/huggingface/open-r1) gives reproducible SFT and GRPO recipes on `open-r1/OpenR1-Math-220k` for [Section 26.3](#sec_lm_reasoning_training).
- Hugging Face, [Scaling test-time compute with open models](https://huggingface.co/spaces/HuggingFaceH4/blogpost-scaling-test-time-compute), and its code [search-and-learn](https://github.com/huggingface/search-and-learn) (Apache-2.0) are a worked open reproduction of verifier-guided search for [Section 26.4](#sec_lm_verifiers) through [Section 26.6](#sec_lm_sequential_tts).

## Knowledge Distillation <a id="sec_lm_distillation" name="sec_lm_distillation"></a>

In [Chapter 24](24_chapter_lm-07-finetuning.md#chap_lm_finetuning) the reader fine-tuned a 0.6B model on the answers of a 1.7B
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
distribution over the vocabulary, or a top-$k$ slice of it? And which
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
| forward KL $D\_{\text{KL}}(P \Vert Q)$ | mass-covering | SFT on teacher samples; logit gradient $q - p$ at $\kappa = 1$ | SFT, token-level distillation, GKD |
| reverse KL $D\_{\text{KL}}(Q \Vert P)$ | mode-seeking | score-function gradient on student samples | MiniLLM, on-policy distillation of [Section 26.2](#sec_lm_onpolicy_distillation) |
| generalized JSD, mixing $\alpha$ | interpolates the two | bounded, mass-covering at one limit | GKD |

Temperature here is written $\kappa$, not $T$, since $T$ is the horizon in the
rest of the part. Soft targets with temperature $\kappa$ are the
distillation objective of
[Knowledge Distillation](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#subsec_mdl-distillation),
restated in one paragraph: divide the logits by $\kappa$, take softmaxes for
teacher and student, and minimize the divergence; the gradient carries a
$\kappa^2$ factor, which is why a temperature changes the effective learning
rate of the logits and not only the softness of the targets. The divergences
are not re-derived here; the table records where each is used.

### The Chain Rule and a Toy Direction <a id="kd-directions" name="kd-directions"></a>

Why token-level forward KL on teacher prefixes equals the sequence-level
forward KL is a chain rule. For a teacher $P$ and a student $Q$ over sequences
$y$,

$$D\_{\text{KL}}(P \Vert Q) = \sum\_t \mathbb{E}\_{y\_{\lt t} \sim P}
\left[D\_{\text{KL}}\left(P(\cdot \mid y\_{\lt t}) \Vert Q(\cdot \mid y\_{\lt t})\right)\right],$$

the expected per-position KL taken under prefixes drawn from the teacher. The
reverse divergence has the same decomposition with the expectation under the
student's prefixes, which is why reverse KL needs samples from the student and
forward KL does not.

A two-symbol vocabulary with sequences of length 2 shows what direction
means. Let the teacher put $P(AA) = 0.7$ and $P(BB) = 0.3$, with zero mass on
$AB$ and $BA$, and let the student be factorized with the same per-position
parameter $a$ at both positions, so $Q(AA) = a^2$,
$Q(AB) = Q(BA) = a(1 - a)$ and $Q(BB) = (1 - a)^2$. The forward KL is minimized
at $a = 0.7$ — the student's per-position marginal matches the teacher's — and
the forward optimum puts $2 \cdot 0.7 \cdot 0.3 = 0.42$ of its mass on $AB$ and
$BA$, two sequences the teacher never emits. It covers the teacher's mass by
spreading into impossible sequences. The reverse KL is finite only at
$a \in \\{0, 1\\}$, because any interior $a$ puts mass where the teacher has none;
its two values are $0.3567$ nats at $a = 1$ and $1.2040$ nats at $a = 0$, the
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

The tail-bucket representation keeps the top $k$ entries with their
probabilities and groups the remaining vocabulary into one extra cell whose
mass is the rest of the distribution. This is a coarsening of the vocabulary:
several tokens are merged into one cell, and the KL divergence to a coarsening
is a lower bound on the full divergence, monotone in $k$. Renormalizing the
top-$k$ entries instead — dividing by their sum without the tail cell — is not
a coarsening; it conditions on the top set, and it can over- or under-estimate
the full divergence. A three-token example shows the direction: with
$P = (0.5, 0.3, 0.2)$, $Q = (0.3, 0.5, 0.2)$ and $k = 2$, the renormalized
loss is $0.25 \ln(5/3) \approx 0.128$ nats against a full KL of
$0.2 \ln(5/3) \approx 0.102$ nats. Alternatively, $m$ sampled tokens per
position give an unbiased estimate of the full divergence with variance $1/m$
times that of one sample. `d2l.topk_compress(logits, k=32)` returns the indices,
probabilities and tail; `d2l.kd_topk_loss` computes the tail-bucket loss, and
the notebook checks that the tail-bucket KL is nondecreasing in $k$ and never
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
(top-$k$ logits, full vocabularies, sampled estimates). The chapter's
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

The forward Kullback-Leibler divergence from a teacher distribution $P$ to a
student $Q$ over the vocabulary at a position is $D\_{\text{KL}}(P \Vert Q) = \sum\_a P(a)\log(P(a)/Q(a))$, which equals the
cross-entropy of $Q$ under $P$ minus the teacher's entropy $H(P)$. The entropy is
a constant of the teacher and the position, so minimizing the forward KL is
minimizing the cross-entropy with soft labels; the gradient with respect to
the student's pre-softmax logit $z\_a$ is $q\_a - p\_a$ at $\kappa = 1$: the student's probability
minus the teacher's. The full-vocabulary objective is the sum over positions
and tokens of the per-position divergences with the teacher's prefixes.

The chain rule that makes the token-level loss equal the sequence-level
objective is the decomposition of the sequence KL by the product rule. For
sequences $y$ and the teacher and student distributions over them, $P(y) = \prod\_t P(y\_t \mid y\_{<t})$ and
$Q(y) = \prod\_t Q(y\_t \mid y\_{<t})$, so the log-ratio telescopes into a sum of per-token log-ratios. Taking
the expectation with respect to $P$ gives $D\_{\text{KL}}(P \Vert Q) = \mathbb{E}\_{y \sim P}[\sum\_t \log P(y\_t\mid y\_{<t}) - \log Q(y\_t\mid y\_{<t})]$, and pushing the expectation
inside the sum, at position $t$ the prefix is distributed as the teacher's
prefix, so the term is the expected per-position KL $\mathbb{E}\_{y\_{<t} \sim P}[D\_{\text{KL}}(P(\cdot\mid y\_{<t}) \Vert Q(\cdot\mid y\_{<t}))]$. The per-position KL
loss on the teacher's own prefixes with each prefix weighted by the teacher's
likelihood is therefore the sequence KL exactly, and the empirical average
over teacher-sampled prefixes is a Monte Carlo estimate of it.

Two estimates of the same quantity are compared. The **sequence-level**
estimate draws $m$ full sequences from the teacher and evaluates the log-ratio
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
are divided by $\kappa$ before the softmax and the loss is computed on the scaled
distributions. Scaling the logits by $1/\kappa$ is not a change of the objective's
expectation only; it changes the distribution: the temperature $\kappa > 1$ flattens
the teacher's distribution, exposing the relative probabilities of the
low-probability tokens (the "dark knowledge"), and it changes the gradient
with respect to the student's unscaled logits by the factor $1/\kappa$ from the
softmax's derivative and another $1/\kappa$ from the cross-entropy's derivative with
respect to the scaled logit — the $\kappa^2$ factor of the chapter. The gradient of
the scaled loss with respect to the student's unscaled logits is $(q - p)/\kappa$, and a
common practice multiplies the loss by $\kappa^2$ to restore the gradient's scale,
which is why a temperature changes the effective learning rate of the logits.
The notebook's check compares the gradient with $q - p$ at $\kappa = 1$ and the $\kappa^2$ factor
at a small $\kappa$ against autograd.

The forward KL's mass-covering behavior comes from the expectation over $P$:
the loss sums over all tokens with the teacher's probabilities, so a token the
teacher assigns probability $p$ but the student assigns a tiny $q$ contributes
$p \log(p/q)$, which is large when $p$ is not tiny and $q$ is tiny; the student is
pushed to give mass to every token the teacher gives mass. If the teacher
assigns mass $p$ to a token the student's factorization cannot represent well
(the toy's impossible-sequences case), the student must place mass there, and
the mass comes from sequences the teacher does not emit. The mode-seeking
reverse KL, by contrast, weights the log-ratio by $Q$, so it places mass where
the student is, and its cost is coverage.

The full-vocabulary loss's storage is the reason for the top-$k$ compression.
The full forward KL at one position needs the teacher's whole distribution
over the 151,936 vocabulary entries (303,872 bytes per token in bf16); the
storage of a cache of positions is the product of the number of tokens and the
bytes. The top-$k$ and tail-bucket approximations are the next subsection's
subject; the exact forward KL is the reference the approximations bound, and
the chapter's full-vocabulary arm on the T2 host is the reference measurement.

### Reverse KL, Mode Seeking and the JSD Family <a id="kd-reverse-jsd" name="kd-reverse-jsd"></a>

The reverse divergence $D\_{\text{KL}}(Q \Vert P) = \sum\_a Q(a)\log(Q(a)/P(a))$ weights the log-ratio by the student's
probabilities, so a token the student places mass on but the teacher does not
is expensive and a token the teacher has mass on but the student does not is
free. Its optimum is mode-seeking: the student fits a mode of the teacher's
distribution rather than covering all of it. The gradient with respect to the
student's logit is $\partial D\_{\text{KL}}(Q \Vert P)/\partial z\_a = q\_a(\log q\_a - \log p\_a - D)$ in closed form if the student's logits are direct
parameters (with $D$ the divergence's value), or in the score-function form
when the student's distribution is a function of a parameter shared across the
vocabulary; the chapter's `d2l.kd_loss` computes it by autograd through the softmax and
the log-sum, and the score-function form is the one the on-policy distillation
of [Section 26.2](#sec_lm_onpolicy_distillation) uses, since the samples are the student's.

The toy of the earlier subsection is the smallest demonstration. The teacher
puts 0.7 on $AA$ and 0.3 on $BB$; the student with one parameter $a$ puts $a^2$ on
$AA$, $(1-a)^2$ on $BB$ and $a(1-a)$ on $AB$ and $BA$. The forward KL is minimized at $a = 0.7$
and puts mass 0.42 on the two sequences the teacher never emits. The reverse
KL is infinite at every interior $a$ because the student puts positive mass
on $AB$ and $BA$ where the teacher's probability is zero; the only finite
values are the boundary $a \in \\{0, 1\\}$, where the student's support is contained in the
teacher's: at $a = 1$ the student puts all mass on $AA$ and the divergence is
$\log(1/0.7) = 0.3567$, at $a = 0$ the mass on $BB$ gives $\log(1/0.3) = 1.2040$. The reverse-KL optimum picks the
larger mode and matches it; the forward-KL optimum spreads across the modes
and covers the impossible sequences. A student with a mixture parameterization
or a temperature could cover the teacher's two modes without the impossible
sequences; the factorization constraint is what makes the toy's message sharp.

The **generalized Jensen-Shannon divergence** interpolates the two. With
mixing weight $\alpha \in [0, 1]$, the divergence of GKD is $D\_{\text{JSD},\alpha}(P \Vert Q) = \alpha D\_{\text{KL}}(P \Vert M) + (1 - \alpha) D\_{\text{KL}}(Q \Vert M)$ with $M = \alpha P + (1 - \alpha) Q$ (the generalized
JSD). At $\alpha = 1$ the weighting is on $P$ and the divergence tends to the forward
KL; at $\alpha = 0$ it tends to the reverse KL; the intermediate values interpolate the
mass-covering and mode-seeking behaviors. The generalized JSD is bounded,
which is a numerical advantage over the unbounded KL when the student's
support misses the teacher's. The gradient with respect to the student's
logits can be computed by autograd through the mixture; the notebook's check
divides the loss by $\alpha$ at $\alpha = 10^{-3}$ to recover the forward KL within 1% and at $1 - 10^{-3}$
to recover the reverse within 1%. The chapter's arms include JSD with $\alpha = 0.5$; the
choice of the mixing is the objective's design choice, not a consequence of
the derivation.

The divergence's direction is the same direction the RLHF KL penalty of [Section 25.2](24_chapter_lm-08-rl.md#sec_lm_rlhf_ppo)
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

Soft targets are the teacher's logits at a temperature $\kappa$: $p\_\kappa(a) = \mathrm{softmax}(z^{\text{teacher}}/\kappa)\_a$. The partition
function $Z = \sum\_a e^{z\_a/\kappa}$ depends on $\kappa$; at $\kappa = 1$ the target is the teacher's ordinary
distribution; at $\kappa > 1$ the distribution is flatter, the relative ordering of the
top tokens is preserved but the tail's probabilities rise; at $\kappa < 1$ the
distribution is sharper. The dark knowledge is in the tail: a teacher that
puts 0.6 on the correct token and 0.01 on a near-synonym at $\kappa = 1$ puts more
relative mass on the synonym at $\kappa$ large enough, and the student sees the
teacher's similarity structure among the tokens. The temperature is thus a
target-shaping parameter, and the effective choice is a sweep, not a
derivation.

The gradient's temperature factor is worth deriving for the logit-matching
form. Let the student's logits be $z^s$, the scaled student logits $z^s/\kappa$ and the
cross-entropy of the scaled student against the scaled teacher be $H(p\_\kappa, q\_\kappa) = -\sum\_a p\_\kappa(a)\log q\_\kappa(a)$. The
derivative with respect to $z^s\_a$ is $(q\_\kappa(a) - p\_\kappa(a))/\kappa$; multiplying the loss by $\kappa^2$ (the common
form when the loss is reported as the KL in nats, since the softmax
normalizer's $\kappa$ contributes the second factor) gives $\kappa (q\_\kappa - p\_\kappa)$, which equals $(q - p)$ at
$\kappa = 1$ and scales the gradient's magnitude by $\kappa$ at larger temperatures. The
$\kappa^2$ factor is what the chapter's summary says: a temperature changes the
effective learning rate of the logits, and a run that raises $\kappa$ without
rescaling the loss or the learning rate is a run with a different step size.
The notebook's check measures the gradient's norm against the $\kappa$ factor.

The teacher's entropy under temperature changes with $\kappa$: $H(p\_\kappa) = -\sum p\_\kappa\log p\_\kappa$ rises with $\kappa$,
and the cross-entropy's decomposition $H(p\_\kappa, q\_\kappa) = H(p\_\kappa) + D\_{\text{KL}}(p\_\kappa \Vert q\_\kappa)$ puts the teacher's entropy as a
constant; the student's fit's gradient depends only on the divergence's part,
and the gradient's scale is the temperature factor. The temperature's sweeps
can also move the target's argmax's support (at $\kappa$ small the target is nearly
one-hot and the distillation is SFT-like; at $\kappa$ large the target is
near-uniform and the signal is weak). The teacher's temperature and the
sampling temperature of the sequence-level arm are different knobs: the
sampling temperature selects the samples' diversity, the distillation
temperature shapes the distribution the student fits.

The logits' scaling also matters for the mixed-precision numerics. The
teacher's logits stored in bf16 have a relative error; the softmax of $z/\kappa$ at
small $\kappa$ amplifies the differences and at large $\kappa$ compresses them. The
top-$k$ cache's log-probabilities are stored after the softmax at a stated
$\kappa$; a loss computed at a different $\kappa$ must recompute the softmax from the
stored logits or rescale the stored log-probabilities (the latter is
approximate). The chapter's cache stores the top-$k$ logits (not only the
probabilities) so that the temperature sweep can recompute the target; the
notebook's storage accounting charges the logits' bytes, and the top-$k$ table
gives both the probability and the logit fields.

### Top-k Compression, Tail Bucketing and Error Bounds <a id="kd-topk-math" name="kd-topk-math"></a>

The full-vocabulary distribution at every position is the storage bottleneck,
and the top-$k$ representation's error analysis is the section's practical
core. With the teacher's distribution $P$ over $V$ tokens, the **tail-bucket**
representation keeps the top $k$ probabilities $p\_1, \ldots, p\_k$ and a tail cell $p\_{\text{tail}} = 1 - \sum\_{i \le k} p\_i$, and
defines the coarsened distribution $\tilde P$ by merging the tail tokens into one
cell. The coarsening's divergence from the student $Q$ is $\tilde D\_k = \sum\_{i \le k} p\_i \log(p\_i/q\_i) + p\_{\text{tail}}\log(p\_{\text{tail}}/q\_{\text{tail}})$ where $q\_{\text{tail}} = 1 - \sum\_{i \le k} q\_i$ is the
student's tail mass; the full divergence is $\tilde D\_k$ plus the within-tail
contribution, which is nonnegative by Jensen's inequality — the
coarse-graining of a distribution inside the KL is a conditional-expectation
argument. Hence $\tilde D\_k \le D\_{\text{KL}}(P\Vert Q)$ for every $k$, and the tail-bucket loss is a lower bound
of the full loss; its monotonicity in $k$ follows from the same
data-processing inequality as the tail is split. The lower bound does not mean
the top-$k$ loss is a good training objective at every $k$: the tail's mass
is aggregated into one cell and the student's gradient is toward the
aggregated tail, not the individual tokens; the monotone bound says the
approximation approaches the full loss as $k$ grows.

Renormalizing the top-$k$ entries is a different operation. Define $\hat P\_k(i) = p\_i / \sum\_{j \le k} p\_j$ for $i \le k$
and zero for the tail; $\hat Q\_k$ similarly. The renormalized KL $\hat D\_k = \sum\_{i \le k} \hat p\_i \log(\hat p\_i/\hat q\_i)$ is a divergence
between conditional distributions given the top set, not between the full
distributions; it can be larger or smaller than the full KL. The three-token
example in the chapter: $P = (0.5, 0.3, 0.2)$, $Q = (0.3, 0.5, 0.2)$, $k = 2$; the full KL is $0.5\log(5/3) + 0.3\log(3/5) = 0.2\log(5/3) \approx 0.102$ nats; the
renormalized top-2 distributions are $\hat P = (0.625, 0.375)$, $\hat Q = (0.375, 0.625)$, and $\hat D\_2 = 0.25\log(5/3) \approx 0.128$ nats, above the full
KL. A training objective that uses the renormalized form over-penalizes the
top-set mismatch relative to the full loss and ignores the tail entirely; the
tail-bucket form at least accounts for the tail's total mass.

The storage arithmetic follows from the representation. A full bf16
distribution is $2V$ bytes per token: for $V = 151,936$, $303,872$ bytes per token, about 304
GB per million tokens. The top-32 cache's layout in the chapter is 32 int32
indices (128 bytes), 32 fp16 log-probabilities (64 bytes) and one fp16 tail
mass (2 bytes), 194 bytes per token; the ratio to the full cache is about
1,566. The top-$k$'s accuracy curve against the fraction of the full KL
captured is the `fig_lm_kd_topk` figure's data; the curve is measured on the committed
cache, and the error's bound is the monotone one above. The sampling
alternative — $m$ sampled tokens per position to estimate the full divergence
— costs the samples' storage (indices plus a flag) and its variance is $1/m$
times one sample's; the notebook's checks compare the sampled estimate's
variance with the full.

The cache is built once per prompt set and reused by every arm, which makes
the teacher's forward cost a shared cost. The cache's construction requires
the teacher's logits at each position; the teacher's forward pass is 2 N_ne
per token (the ledger's 2 N_ne FLOPs); the storage is the 194 bytes per token;
the cache's integrity (indices sorted, tail mass nonnegative, the top probs
sum ≤ 1) is checked on load. The chapter's top-k arm uses $k = 32$ as the default
because the curve's captured fraction is high at that $k$ on the committed
cache; the chapter's claims about the distribution arms are on the top-32
cache unless the full-vocabulary T2 arm is noted. The cache's compression also
permits the full-vocabulary arm's memory to be avoided on the T1 host.

The tail-bucket loss's implementation sums the top-$k$ terms and the one tail
term; the student's tail mass is $1 - \sum\_{i \le k} q\_i$, which for a softmax student is computed
from the same logits; the gradient flows to the top-$k$ tokens and to the
tail's aggregate. A top-$k$ token list that is not sorted by the teacher's
probability still works, but the tail cell's definition must be consistent
between the cache and the loss; the notebook's checks assert the probability
sum and the index uniqueness. The "top-$k$ logits" of the cache are stored in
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
sorts the top-$k$ probabilities of each distribution by magnitude and compares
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

The vocabulary-agnostic loss's trade is the same as the top-$k$'s: the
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
issue as in [Section 27.1](24_chapter_lm-10-agents.md#sec_lm_tool_calling), applied here to the teacher's samples.

### The Compute Ledger and the Cost of Teachers <a id="kd-ledger-math" name="kd-ledger-math"></a>

The compute ledger charges a forward token $2 N\_{\text{ne}}$ FLOPs and a trained token $6 N\_{\text{ne}}$
FLOPs, where $N\_{\text{ne}}$ is the model's non-embedding parameter count. The forward
cost's $2$ is one multiply and one add per parameter per token; the trained
cost's $6$ is the forward's $2$ plus the backward's $4$ (two for the input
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
$N\_{\text{ne}} \approx 1.4 \times 10^9$: $2 \cdot 1.4 \cdot 10^9 \cdot 1{,}000 = 2.8 \times 10^{12}$ FLOPs; training the $0.6$B student on the same 1,000 tokens with $N\_{\text{ne}} \approx 0.44 \times 10^9$:
$6 \cdot 0.44 \cdot 10^9 \cdot 1{,}000 = 2.64 \times 10^{12}$ FLOPs. The teacher's scoring and the student's training are of the same
order for these sizes; a larger teacher or a smaller student shifts the
balance. The sequence-level distillation's teacher sampling is a decode cost
whose FLOPs per token are $2 N\_{\text{ne}}$ but whose wall-clock may exceed the student's
entire training step per token because of the sequential decode; the chapter's
rule that a token or FLOP axis is accompanied by wall-clock time is what
catches that. The top-$k$ cache's construction is a one-time teacher's scoring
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
top-$k$'s, and its storage is the 304 GB per million tokens which is why it
runs only on the T2 host. The "all-in" cost including the teacher's generation
is what a practitioner uses to compare distillation with training from the
human data; the "student-only" cost is the algorithm comparison at fixed
targets.

The wall-clock versus FLOPs difference is the decode's memory-bound behavior.
The teacher's generation of a million tokens at batch one is a million
sequential decodes, each reading the model's weights; the ledger's $2 N\_{\text{ne}}$ per
token counts the FLOPs but the time is the bytes over the bandwidth. The
top-$k$ scoring of the same million tokens is a prefill (batch, tokens) which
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
distillation loss's tensors are per-position distributions of the top-$k$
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
The notebook's teacher samples at temperature 0.7, top-$p$ 0.8 and top-$k$ 20;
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
top-$k$ entries' indices and log-probabilities and the tail mass are stored,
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

The cache's format is a data structure with integrity checks. The top-$k$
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
test sets, not the generated set. The decontamination by the hashed $n$-grams
of [Section 24.3](24_chapter_lm-07-finetuning.md#sec_lm_instruction_data) is the tool if the prompt set might overlap the test; the notebook's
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
reference and a zero reward. The RLHF's objective of [Section 25.2](24_chapter_lm-08-rl.md#sec_lm_rlhf_ppo) is $\max\_\pi \mathbb{E}[r] - \beta D\_{\text{KL}}(\pi \Vert \pi\_{\text{ref}})$; set $r = 0$ and
$\pi\_{\text{ref}} = P$ (the teacher): the objective is $-\beta D\_{\text{KL}}(\pi \Vert P)$, whose optimum is the teacher's
distribution. Distillation's forward KL is the divergence with the teacher's
expectation; the RLHF KL term is the reverse direction (the policy's
expectation). The two are the same regularizer with a different direction and
a different data; this is why the on-policy distillation of the next section
can be written as an RL with a dense reward $\log P(y\_t \mid h\_t)$ and no critic. The chapter's
table in the next section compares the two.

The **GKD** mixing of the teacher's and student's prefixes is the
interpolation. With probability $\lambda$ the prefix is the teacher's and the loss
is the forward KL at that prefix; with probability $1 - \lambda$ the prefix is the
student's and the loss is the forward KL (or reverse) at the student's prefix.
The paper's scheduling of $\lambda$ from teacher to student is the curriculum: begin
on the teacher's prefixes (the reliable grading) and move toward the student's
(the on-policy correction); the mixing's choice is the objective's design, and
the chapter's table lists the prefix/label/divergence combinations. The
section's own on-policy method is the $\lambda = 0$ endpoint with the reverse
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
$P(BB) = 0.3$; the student's factorized parameter $a$: $Q(AA) = a^2$, $Q(AB) = Q(BA) = a(1-a)$, $Q(BB) = (1-a)^2$. The forward KL
$D\_{\text{KL}}(P \Vert Q) = 0.7\log(0.7/a^2) + 0.3\log(0.3/(1-a)^2) = 0.7\log 0.7 + 0.3\log 0.3 - 1.4\log a - 0.6\log(1-a)$, whose derivative in $a$ is $-1.4/a + 0.6/(1-a) = 0 \Rightarrow 0.6a = 1.4(1-a) \Rightarrow a = 1.4/2.0 = 0.7$. At $a = 0.7$, $Q(AB) = Q(BA) = 0.7 \cdot 0.3 = 0.21$, so the student's mass on
the two impossible sequences is $0.42$. The reverse KL: $Q$'s mass on $AB$ or
$BA$ is positive for any $a \in (0, 1)$ while $P$'s is zero, so the divergence is $+\infty$
there; at $a = 1$ it is $\log(1/0.7) = 0.3567$ nats, at $a = 0$ it is $\log(1/0.3) = 1.2040$ nats. The check compares
the numbers within $10^{-3}$ and $10^{-4}$.

The top-$k$'s three numbers are the section's smallest divergence check. With
$P = (0.5, 0.3, 0.2)$, $Q = (0.3, 0.5, 0.2)$: the full KL is $0.5\log(5/3) + 0.3\log(3/5) = 0.2\log(5/3) = 0.1022$ nats; the tail-bucket at $k = 2$ has $P$'s top two
normalized to $(0.625, 0.375)$ and tail $0.2$, $Q$'s top two $(0.375, 0.625)$ with tail $0.2$; the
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

The temperature's worked factor: at $\kappa = 2$, the softmax gradients' $\kappa$-factor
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
weighted sum of the soft-target cross-entropy (at temperature $\kappa$) and the
hard-label cross-entropy, and the $\kappa^2$ rescaling of the soft part is the same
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
teacher's own distribution. The link to the synthetic data of [Section 20.5](24_chapter_lm-03-data.md#sec_lm_synthetic_data) is direct: a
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
best $\alpha$; the GKD's $\alpha$ and $\lambda$ are hyperparameters chosen on development
data. The question of a principled choice, from the student's capacity or the
deployment's loss, is open. The chapter's table lists the directions and does
not resolve them.

The fourth question is the storage's trade. The top-$k$ cache with a tail
bucket is a coarsening lower bound; the alternatives are sampled estimates,
quantized logits, low-rank approximations of the teacher's distribution, or a
re-scoring of the student's own prefixes only. The storage's marginal value at
$k$ is the `fig_lm_kd_topk` curve; the question of the $k$ that is enough for a given
accuracy is a deployment decision, and the chapter's $k = 32$ default is a choice
on one cache. The top-$k$ distribution's error bound is monotone and loose; a
tighter bound would let a smaller $k$ be certified.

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
student can be better on one and worse on another. The evaluation card of [Section 27.5](24_chapter_lm-10-agents.md#sec_lm_agent_eval)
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
temperature's $\kappa$ is a target's parameter, not the optimizer's; a sweep of $\kappa$
at fixed loss scaling changes the effective learning rate, so the sweep's
learning rate is adjusted with the $\kappa^2$ factor or the sweep compares effective
rates. The notebook's check on the $\kappa$ factor is the guard.

The evaluation's checkpoint choice and the test set's public flag are the
reporting's part. GSM8K's test set is public and flagged; the teacher-forced
held-out loss is on the held-out split of the training distribution; the `test_unseen_templates`
and `test_harder` are the generalization sets. The model's checkpoint's revision and the
tokenizer's revision are pinned; the teacher's revision and its template are
pinned; the cache's hash is recorded. A distillation's result without the
teacher's revision, the cache's $k$ and the student's rank is not comparable;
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
resolvable, and how much of the teacher's distribution the top-$k$ cache must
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
the top-$k$'s 0.1022, 0.1277 and the 194-byte cache; the ledger's $2.8 \times 10^{12}$ and $2.64 \times 10^{12}$
FLOPs; the temperature's $\kappa$ factor. A reported distillation table that
disagrees with one of these arithmetic checks has either a different
convention or an error; the section's tables agree with all of them.

The checklist for a distillation report is therefore: the student and teacher
with revisions, the prompt set and token count, the cache's $k$ and storage,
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
and JSD with $\alpha = 0.5$ on the top-32; full-vocabulary forward KL runs only
on a T2 host with `full_ft=True`. Before any arm trains, a cell checks that the
first 20 tokens of the teacher's and student's renderings agree: Qwen3's
non-thinking template inserts an empty `<think></think>` block that the part's
`d2l.CHATML_V1` does not, and teacher samples are stored as text and re-rendered
by `d2l.render_chat`. `d2l.kd_loss` is checked against `F.kl_div(...,
log_target=True)` to $10^{-6}$ in fp32, its forward-KL gradient at $\kappa = 1$
equals $q - p$ to $10^{-6}$, and JSD at $\alpha = 10^{-3}$ divided by $\alpha$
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
  gradient $q - p$ at $\kappa = 1$; reverse KL is mode-seeking and needs
  student samples; generalized JSD with mixing $\alpha$ interpolates them.
- The sequence forward KL decomposes into expected per-position KL under
  teacher prefixes, and the reverse one under student prefixes. On the toy,
  forward KL puts $0.42$ mass on sequences the teacher never emits; reverse KL
  is finite only at $a \in \\{0, 1\\}$, with values 0.3567 and 1.2040 nats.
- Full-vocabulary bf16 teacher logits cost 303,872 bytes per token (about
  304 GB per million tokens); a top-32 cache is 194 bytes per token, a ratio of
  about 1,566. Tail-bucket coarsening lower-bounds the full divergence and is
  monotone in $k$; renormalized top-$k$ is not a coarsening.
- The compute ledger charges $2 N\_{\text{ne}}$ FLOPs per scored or generated
  token and $6 N\_{\text{ne}}$ per trained token; scoring 1,000 tokens on 1.7B
  costs about $2.8 \times 10^{12}$ FLOPs and training the 0.6B student on them
  about $2.64 \times 10^{12}$ FLOPs, excluding attention.
- The notebook trains five arms at matched tokens with a cached top-32 teacher,
  tests the divergences and the toy, and reports accuracy, pass@8, held-out
  loss, student-sample reverse KL and all-in FLOPs with wall-clock time.

- A distillation method chooses the prefix source (teacher, human corpus,
  student), the label (hard sample, top-$k$ or full distribution), and the
  divergence (forward KL, reverse KL, generalized JSD); response-based,
  feature-based and relation-based are the three signal kinds, and white-box
  teachers supply distributions while API teachers supply samples.
- Forward KL is mass-covering with logit gradient $q - p$ at $\kappa = 1$; the sequence KL
  decomposes into expected per-position KL under teacher prefixes, so
  token-level forward KL on teacher prefixes is the Rao-Blackwellized sequence
  objective; reverse KL is mode-seeking and needs student samples (finite only
  at $a \in \\{0,1\\}$ in the toy, 0.3567 and 1.2040 nats); generalized JSD with mixing $\alpha$
  interpolates, bounded, with $\alpha \to 1$ forward and $\alpha \to 0$ reverse.
- Temperature divides logits by $\kappa$; the gradient of the scaled loss carries a
  $1/\kappa$ (with a $\kappa^2$ rescaling restoring the scale, effectively multiplying by
  $\kappa$) so temperature changes the effective learning rate; soft targets expose
  dark knowledge in the tail.
- Tail-bucket top-$k$ coarsening is a lower bound on the full KL, monotone in
  $k$; renormalized top-$k$ is a different conditional objective and can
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
   three-token case $P = (0.5, 0.3, 0.2)$, $Q = (0.3, 0.5, 0.2)$, $k = 2$, and
   find the smallest $k$ that keeps the tail-bucket gap under 1% on the
   committed cache.
1. **(derive) The temperature factor.** Derive the $\kappa^2$ factor in the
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
   that the tail-bucket KL is nondecreasing in $k$ and never exceeds the full
   KL, and that a renormalized top-$k$ loss can exceed it.
1. **(open) Distillation across tokenizers.** Distill from a Qwen3.5-2B
   teacher, whose vocabulary differs, with `d2l.uld_loss` over sorted
   probabilities, and compare its accuracy and cost with sequence-level
   distillation from the same teacher.

1. **(derive) The chain rule for the sequence KL.** Show that $D\_{\text{KL}}(P\Vert Q)$ equals the
   expected sum of per-position KLs under teacher prefixes, and state the
   corresponding expression with student prefixes; explain which direction
   requires sampling from the student.
1. **(derive) The $\kappa^2$ gradient factor.** Differentiate the temperature-scaled
   cross-entropy with respect to the student's unscaled logits and derive the
   $\kappa$ and $\kappa^2$ factors; evaluate the gradient's norm at $\kappa = 2$ against $\kappa = 1$.
1. **(derive) Tail-bucket lower bound and renormalized bias.** Prove the
   tail-bucket KL is a lower bound on the full KL and nondecreasing in $k$;
   compute the three-token example and check the renormalized 0.1277 against
   the full 0.1022.
1. **(measure) The temperature sweep.** Sweep the teacher's sampling
   temperature and the distillation temperature $\kappa$ on the top-32 arms and
   measure student accuracy and held-out loss at matched tokens; state which
   comparison is the signal's and which is the effective-rate's.
1. **(measure) The top-$k$ storage curve.** Measure the fraction of the full
   forward KL captured by tail-bucket top-$k$ at $k \in \\{4, 8, 16, 32, 64\\}$ on the committed cache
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

Let $P$ be the teacher and $Q$ the student. Sample the response $y$ from the
student, and score each token by

$$r\_t = \log P(y\_t \mid s\_t) - \log \pi\_{\text{ref}}(y\_t \mid s\_t),$$

where $\pi\_{\text{ref}}$ is the fixed reference (the starting student S0 in the notebook, or
the sampling student in the sampled form). The sequence reward $R(y) = \sum\_t r\_t = \log P(y\mid x) - \log \pi\_{\text{ref}}(y\mid x)$ is the
teacher's side of the implicit reward of [Eq. 15.8.3](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#eq_dpo_reward) at $\beta = 1$, read as a reward rather
than as a likelihood. The identity

$$D\_{\text{KL}}(Q \Vert P) = D\_{\text{KL}}(Q \Vert \pi\_{\text{ref}}) - \mathbb{E}\_{y\sim Q}\left[R(y)\right]$$

turns minimizing the sequence reverse KL over $Q$ into maximizing $\mathbb{E}\_Q[R] - D\_{\text{KL}}(Q \Vert \pi\_{\text{ref}})$, which
is the KL-regularized objective [Eq. 15.3.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_objective) at $\beta = 1$ with reference $\pi\_{\text{ref}}$. Its optimum,
[Eq. 15.3.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_optimum), is $\pi^\ast \propto \pi\_{\text{ref}} e^{R} = P$: the teacher is the fixed point of on-policy distillation. The
reward decomposes per token, so there is a reward at every step and no critic:
the return is the suffix sum of the $r\_t$ over the sampled tokens, and no value
function is learned. The direction is the reverse divergence of [The Direction of the Divergence](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#subsec_kl_direction),
mode-seeking in the table of [Section 26.1](#sec_lm_distillation), which is why the student concentrates on the
teacher's modes instead of covering its whole distribution.

When $\pi\_{\text{ref}}$ is taken as the sampling student, $r\_t$ is the teacher's
log-probability minus the student's at token $t$. The gradient of the reverse
KL with respect to the student's parameters is

$$\nabla\_\theta D\_{\text{KL}}(Q\_\theta \Vert P) = -\mathbb{E}\_{y\sim Q\_\theta}\left[\sum\_{t=1}^{|y|} G\_t\\, \nabla\_\theta \log Q\_\theta(y\_t \mid s\_t)\right], \qquad G\_t = \sum\_{t'=t}^{|y|} r\_{t'},$$

minus the expectation of the score times the return-to-go. The zero-mean lemma
and reward-to-go decomposition of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) are what make the form valid: rewards
that arrive after token $t$ do not depend on the earlier action except through
the state, and the score at a future token has mean zero given the past.

### Two Estimators and the State-Distribution Term <a id="opd-estimators" name="opd-estimators"></a>

The same gradient has two practical estimators, and they agree only when the
state distribution is held fixed.

| estimator | weight on token $t$ | unbiased for | difference |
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
about $0.98$ and relative difference about $0.3$, so the shorter estimator points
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
$u\varepsilon T$ when one wrong step costs at most $u$. Offline distillation estimates the
divergence on the teacher's prefixes, so it controls condition (i); on-policy
distillation takes the expectation under the student's states, so it is
condition (ii), the condition DAgger satisfies.

This does not remove compounding error. For a soft teacher the student can
leave the teacher's path and return, and the quadratic term belongs to the
model in which one deviation irreversibly loses the remaining reward. The
section therefore states which condition each method satisfies and shows the
bound instead of claiming it vanishes. For a terminal reward in $[0, 1]$, the
regret is bounded by the total variation between $P$ and $Q$, at most $\sqrt{D\_{\text{KL}}(P \Vert Q)/2}$ by
Pinsker, and a hybrid argument over per-step variations gives the condition
(ii) bound of [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation); neither argument is re-proved here. On the toy, gradient
descent reaches the teacher within total variation $10^{-6}$.

### Prefixes, Labels and Relatives <a id="opd-prefix" name="opd-prefix"></a>

Every distillation or reinforcement-learning arm in this part is a choice of
who generates the prefixes and who labels the tokens:

| method | prefix from | token label | divergence or signal |
|---|---|---|---|
| SFT | human corpus | hard human token | cross-entropy ([Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft)) |
| sequence-level KD | teacher $P$ | sampled teacher token | one-sample forward KL ([Section 26.1](#sec_lm_distillation)) |
| forward KL on teacher prefixes | teacher $P$ | teacher distribution, top-$k$ | $D\_{\text{KL}}(P \Vert Q)$ ([Section 26.1](#sec_lm_distillation)) |
| GKD with mixing $\alpha$ | student with probability $\alpha$, teacher with $1 - \alpha$ | teacher distribution | generalized JSD with mixing $\alpha$ |
| on-policy distillation | student $Q$ | teacher log-probability minus reference at every token | reverse KL $D\_{\text{KL}}(Q \Vert P)$ |
| GRPO | student $Q$, $K$ samples per prompt | verifier scalar reward | clipped surrogate ([Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr)) |
| self-distillation with privileged context (OPSD) | student $Q$, no hint in its prompt | teacher with privileged context | reverse KL with a privileged teacher |

The first four rows put the state on the teacher's or a human path, which is
the path the student will leave; the on-policy row puts it on the student's
own path. GKD interpolates the prefix source between the student and the
teacher with a mixing coefficient $\alpha$ (the chapter writes GKD's coefficient
$\alpha$ so that $\beta$ stays the KL coefficient). OPSD keeps the student's prefix but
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
on-policy distillation needs one sample per prompt, while GRPO of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr) needs
$K$ (8) per prompt for the group baseline; one arm therefore generates an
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
`d2l.OnPolicyDistiller(mode='sampled')`); GRPO ($K = 8$, 16 prompts per step, `d2l.grpo_train` of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr)); and OPSD (one sample per
prompt, `teacher_context='privileged'`). The checks are the KL identity and gradient check above, `d2l.token_logprobs`
against `F.cross_entropy(reduction='none')` to $10^{-6}$, trainer log-probabilities of 32 sampled responses against
the sampler's within the staff tolerance, and `d2l.opd_loss(mode='full')` against TRL's `GKDTrainer` at $\beta = 1$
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
  KL-regularized objective [Eq. 15.3.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_objective) at $\beta = 1$, whose optimum is the teacher.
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
  prefixes, GKD with mixing $\alpha$, on-policy distillation, GRPO and OPSD by who
  generates prefixes and who labels tokens; OPSD's student prompt never
  contains the hint, evaluation is question-only, and the privileged teacher
  may be a shortcut.
- The cost ledger compares one sample per prompt against $K = 8$, teacher scoring
  as compute-bound prefill against memory-bound student decode, and reports
  tokens and FLOPs beside wall-clock because the two orderings can disagree;
  `tab_lm_opd_cost` reports tokens to 80% of the best arm's final accuracy.
- The notebook starts every arm from S0, runs offline, on-policy, GRPO and
  OPSD on Qwen3-1.7B-Base with a Qwen3-8B teacher, checks the KL identity,
  gradients, token log-probabilities and the TRL oracle, and states a
  difference only under the paired interval and seed-range rule; T1 hosts the
  0.6B reduction and the mini-assignment.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **(derive) The DAgger bound for a soft expert.** Reproduce the bound for a
   soft teacher that is a probability distribution rather than an action, and
   identify the model in which the quadratic term returns: when one deviation
   irreversibly loses the remaining reward, which term of the hybrid argument
   becomes order $\varepsilon T^2$?
1. **(derive) The optimum for general $\beta$.** Starting from $\max\_Q \mathbb{E}\_Q[R] - \beta D\_{\text{KL}}(Q \Vert \pi\_{\text{ref}})$, show that the
   optimum is $Q^\ast \propto \pi\_{\text{ref}}^{1-1/\beta} P^{1/\beta}$ for $R = \log P - \log \pi\_{\text{ref}}$, and check the limits $\beta = 1$ (the teacher) and $\beta \to \infty$ (the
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

## Training Reasoning Models <a id="sec_lm_reasoning_training" name="sec_lm_reasoning_training"></a>

After the reinforcement learning on checkable arithmetic of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr), the reader's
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

The RL stage is the GRPO objective, the verifier and the checkpoints of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr),
restated here in one paragraph: the policy samples $K$ responses per prompt,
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
reflection markers counted by `d2l.behavior_stats`, and pass@1. What `pass@k` at large $k$ tests is
capability: a base model may already solve a problem under some sample, and RL
may sharpen the sampling distribution without adding a new ability. A rising
marker count is therefore not evidence of a new internal algorithm; the
responses are inspected. The measured effects of this section are length,
format, marker rate and pass@1, and the capability question is answered by
pass@64.

The signal argument is about the group. For a binary reward with success
probability $p$, a group of $K$ responses carries a nonzero advantage only
when it is mixed, with probability

$$P(\text{mixed}) = 1 - p^K - (1 - p)^K.$$

At $K = 8$ this is $0.149$ at $p = 0.02$, $0.337$ at $0.05$, $0.832$ at $0.2$ and $0.992$ at $0.5$:

| $p$ | $P(\text{mixed})$ at $K = 8$ |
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
of $K$ its centered update is smaller by $(K-1)/K$ than the uncentered one. The
four-prompt verifier toy of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) checks the identity: the exact RFT gradient
equals the exact policy gradient to $10^{-12}$, and the GRPO-centered update equals
$(K-1)/K$ times it at $K = 2$.

Supervised fine-tuning itself is behaviour cloning ([Supervised Fine-Tuning as Behavior Cloning](20_chapter_reinforcement-learning-02-exploration.md#subsec_il_sft)), restated in one
sentence: the loss is cross-entropy on the supervised tokens of the kept
traces, with the mask of [Section 24.2](24_chapter_lm-07-finetuning.md#sec_lm_sft). Distillation into smaller models is the setting
of [Section 26.1](#sec_lm_distillation): a larger teacher's traces or top-$k$ logits train the student, and `d2l.ComputeLedger`
counts both models' tokens, since the student-only count would hide the
teacher.

### Prolonged RL, Resets and What Each Stage Changes <a id="reason-prolonged" name="reason-prolonged"></a>

Prolonged RL extends one arm threefold on its own GPU pair with no reset;
accuracy plateaus while the response length keeps growing and the entropy
falls. Reference resets restore the reference every $C/4$ FLOPs through `d2l.grpo_train_with_reset(policy, tasks, cfg, reset_every, reward_fn=None)`,
with the trainer of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr) unchanged, and the reset variant runs at the T2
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
FLOPs; equal steps or student-only FLOPs hide the teacher. The grid $C$ is set
in FLOPs from the measured ledger of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr), to be measured, and the SFT arm's
student-only curve is the solid one while the all-in curve is dashed.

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
GRPO with $K = 8$ and the configuration of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr), plain-text prompt without a chat
template); and SFT then RL (500 traces, one epoch, then RL with a 10/90 budget
split by FLOPs). At the T2 reduction only there are also rejection-sampling
SFT (two rounds) and a reference-reset variant every $C/4$. The RL arm is
extended threefold on its own GPU pair as prolonged RL with no reset, and
re-evaluated at pass@64 on the harder slice.

The checks are: `d2l.rejection_sample` keeps only verified samples; `d2l.format_reward` is checked on 12
hand-written strings; `d2l.eval_families` with a stub engine at $p = 0.3$ returns pass@8 equal to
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
arms, with pass@$k$ intervals at $k \in \\{1, 8, 64\\}$ on 200 problems with $n = 64$. At T3 there is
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
and the chunked loss of [Section 21.1](24_chapter_lm-04-pretraining.md#sec_lm_data_path) are required; if the peak exceeds 38 GiB the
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
  pass@$k$ at large $k$ tests capability, and a rising marker count is not
  evidence of a new internal algorithm. A binary group of $K$ carries nonzero
  advantage only when mixed, probability $1 - p^K - (1-p)^K$: at $K = 8$, 0.149, 0.337, 0.832 and
  0.992 for $p = 0.02, 0.05, 0.2, 0.5$.
- Rejection-sampling SFT is REINFORCE without a baseline; GRPO differs by the
  group-mean subtraction (negative evidence), the standard-deviation division
  and the $(K-1)/K$ shrinkage. The toy checks the RFT gradient identity to $10^{-12}$ and
  the shrinkage at $K = 2$.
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

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **(derive) The compute split of a three-stage pipeline.** On the committed
   FLOPs grid, find the split of SFT, RL and rejection-sampling SFT that
   minimizes all-in FLOPs for a target unseen accuracy, using `d2l.compute_matched_grid`; state where
   the teacher's tokens enter the objective.
1. **(derive) The signal probability.** Evaluate $1 - p^K - (1-p)^K$ at $p = 0.1$ for $K = 8$ and $K = 32$;
   check the values 0.570 and 0.966, and say which group size the easy and
   hard ends of the difficulty range need.
1. **(check) The RFT identity on the toy.** On the four-prompt verifier toy of
   [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences), show that the exact RFT gradient equals the exact policy gradient to
   $10^{-12}$ and that the GRPO-centered update equals $(K-1)/K$ times it at $K = 2$.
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
exact verifier of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr) is free per answer and says nothing about where a wrong
solution went wrong; the ORM adds a learned score for correctness at the same
granularity; the PRM splits the difference by reading prefixes. The scorer
backbone is Qwen3-0.6B with a rank-32 LoRA and a scoring head (`d2l.ProcessScorer`, built on
the pattern of the reward head of [Section 25.1](24_chapter_lm-08-rl.md#sec_lm_reward_models) and reading several positions), and `d2l.split_steps`
cuts a solution into `Step k:` lines, with blank lines as the fallback when the
generator ignores the instruction.

### Monte Carlo Step Labels <a id="prm-labels" name="prm-labels"></a>

A step label says how likely the solution is to finish correctly from a
prefix. Since the generator does not tell us that probability, it is estimated
by continuing from the prefix. Run $K$ rollouts from each prefix, check each
with the exact verifier, and let $V$ be the true probability that a rollout is
correct. The **soft label** is the fraction of correct rollouts, with mean $V$
and variance

$$\mathrm{Var}\left(\hat{V}\_K\right) = \frac{V(1 - V)}{K};$$

the **hard label** is the indicator that at least one rollout is correct, with
mean $1 - (1 - V)^K$, which is optimistic whenever $0 \lt V \lt 1$. At $K = 8$ the hard label has mean $0.337$
at $V = 0.05$ and $0.942$ at $V = 0.3$, against true values of $0.05$ and $0.3$. One million
simulated labels at $V \in \\{0.05, 0.3\\}$ and $K \in \\{4, 8, 16\\}$ agree with the two formulas within three
standard errors.

| $K$ | $S = 3$ | $S = 6$ | $S = 10$ |
|---|---|---|---|
| 4 | 4 | 10 | 18 |
| 8 | 8 | 20 | 36 |
| 16 | 16 | 40 | 72 |

Labeling costs tokens: $K$ rollouts from each of the $S - 1$ prefixes, each of
length at most $L$, costs about $K L (S - 1)/2$ tokens (the table gives the factor in
units of $L$), about 21 times the solution's own cost at $S = 6$ and $K = 8$. That
cost dominates the T2 budget, so `d2l.mc_step_labels` charges every rollout to the ledger, and
if the budget does not fit, $K$ drops to 4 and the problem count to 2,000 with
the ledger reported.

The central caution is what a Monte Carlo-trained process scorer learns: the
value of a prefix **under the labeling generator**, not step correctness in
the abstract. The labels are the generator's success rate from that prefix,
and the scorer learns to imitate them. Step boundaries matter too: solutions
with fewer than 2 or more than 12 steps are dropped from PRM training and the
dropped fraction is reported.

### Credit Assignment along a Chain <a id="prm-credit" name="prm-credit"></a>

Write $V(s\_j)$ for the value of the prefix through step $j$, the probability that
the solution is correct from there, with $V(s\_0)$ the prior success rate and $R = V(s\_S) \in \\{0, 1\\}$
the outcome. Along the chain of prefixes, $V(s\_j)$ is a martingale, $V(s\_j) = \mathbb{E}[V(s\_{j+1}) \mid s\_j]$, so the
increments

$$\Delta\_j = V(s\_j) - V(s\_{j-1})$$

are step advantages: $\mathbb{E}[\Delta\_i \Delta\_j] = 0$ for $i \ne j$, and

$$\mathrm{Var}(R) = \sum\_{j=1}^{S} \mathbb{E}\left[\Delta\_j^2\right].$$

Local credit uses $\Delta\_j$ as the weight on step $j$'s score in place of the
outcome weight $R$; by the martingale property the two have the same expected
gradient, as does the value baseline. The variance ordering is not general: on
the four-step chain below the ORM-to-local variance ratios are $1.53$, $1.12$, $0.84$
and $0.64$ across the steps, so local credit is noisier than the outcome at the
first step and quieter at the last; the notebook measures the ordering rather
than asserting it. A local step reward is the dense-against-terminal case of
[Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized), now with a scorer that supplies the dense signal; and a scorer used as an
RL reward without a guard invites the reward hacking of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#subsec_rl_sequences_hacking), which is why this
section uses its scorers for reranking only.

The smallest case enumerates a chain of four independent steps, each correct
with probability $0.8$, $R$ their product, over the 16 outcomes. The martingale
and variance identities hold to $10^{-12}$ and $\mathrm{Var}(R) = 0.2418$; the outcome weight, the value
baseline and the local credit all have expected gradient $0.0819$ at every step;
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
trained on the labeling generator $\pi$ estimates the continuation success rate
under $\pi$; on a stronger generator the true rate is higher than the scorer
predicts, so the scorer under-estimates it, and on a weaker generator the true
rate is lower, so it over-estimates. The direction is a prediction of the
section and is tested on the three evaluation pools (Qwen3-0.6B, 1.7B and 4B).
The scorer may also be the right answer only for its own generator: the
process gain at best-of-16 on the training generator and its drop on the other
two is the claim the notebook can state or fail to state.

### What the Notebook Measures <a id="prm-notebook" name="prm-notebook"></a>

The notebook asks whether, on the same candidate pools, step-level reranking
beats outcome reranking per labeled solution and per FLOP, and whether the
gain survives a change of generator.

The scorer backbone is Qwen3-0.6B with a rank-32 LoRA and a scoring head
(`d2l.ProcessScorer`). Training solutions come from Qwen3-1.7B in non-thinking mode on GSM8K
train and `chain` train in a 1:1 mix, four solutions per problem, with $n\_{\text{train}} \in \\{500, 2000, 8000\\}$
problems; labels are ORM, PRM-hard and PRM-soft at $K = 8$; training is one epoch
at learning rate $10^{-4}$ with three seeds. Evaluation pools hold 16 samples per
problem from each of three generators (Qwen3-0.6B, 1.7B, 4B) on 500 problems
per test split.

Reranking uses $n \in \\{1, 2, 4, 8, 16\\}$ candidates with `d2l.select_by_score` over 200 trials, against random
selection, the majority baseline of [Section 26.5](#sec_lm_parallel_tts) and the oracle pass@$n$; the three PRM
aggregations over steps are minimum, product and last. Cost is labeling FLOPs
plus $6N$ training and $2N$ inference per candidate, and every comparison
charges verifier inference tokens.

The checks are: the verifier-credit cell of the four-step chain; a stub engine
reproducing 2,000 labelings within three standard errors; a causal check that
an earlier step's score does not depend on later tokens (to $10^{-5}$ in fp32); `d2l.ece`
of 20,000 calibrated draws below 0.02; `d2l.auroc` equal to the brute-force pair
count; and `d2l.select_by_score` with a perfect scorer equal to $1 - C(m - c, n)/C(m, n)$ against `d2l.pass_at_k` (of [Section 18.4](24_chapter_lm-01-pretrained.md#sec_lm_scoring)) to $10^{-9}$.

The claims that survive the noise are: the process scorer's gain at best-of-16
on the training generator and its drop on the other two, stated only if the
paired interval (with a common random seed across scorers, the paired
comparisons of [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#subsec_mdl-paired-comparisons) and the bootstrap of that section) excludes zero and the
sign agrees in all three seeds; the ORM may win per FLOP and the notebook is
allowed to find so. Reported per generator are best-of-$n$ accuracy, AUROC,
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
- Monte Carlo step labels run $K$ rollouts from each prefix: the soft label
  has mean $V$ and variance $V(1-V)/K$, the hard label is optimistic with mean $1 - (1-V)^K$
  ($0.337$ at $V = 0.05$ and $0.942$ at $V = 0.3$ for $K = 8$), and labeling costs about $K L (S-1)/2$ tokens,
  roughly 21 times the solution at $S = 6$ and $K = 8$.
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

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(derive) Rollouts for a target confidence.** Show that the soft label
   with $K$ rollouts has standard error $\sqrt{V(1 - V)/K}$, and find the number of rollouts
   needed for a standard error of at most 0.05 at $V = 0.05$, $0.3$ and $0.5$.
1. **(derive) The worst hard-label bias.** Show that the bias of the hard
   label, $1 - (1 - V)^K - V$, is maximized at $V = 1 - K^{-1/(K-1)}$, evaluate it at $K = 8$ (about 0.26) and
   compare the bias there with the bias at $V = 0.05$ and $0.3$.
1. **(check) The martingale identities.** On the four-step chain of
   independent $0.8$ steps, enumerate the 16 outcomes and verify the martingale
   property, the zero cross-correlation of the increments, $\mathrm{Var}(R) = 0.2418$ and the equal
   expected gradient $0.0819$ at every step to $10^{-12}$.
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

Self-consistency takes $N$ sampled answers, maps each to its
answer-equivalence class (`d2l.answer_classes`), and returns the modal class, breaking ties
uniformly (`d2l.majority_vote`). Two responses are in the same class when they have the same
canonical answer under the verifier of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr): `1/2`, `0.5` and `\frac{1}{2}` are one class,
while integers use exact strings. Voting over strings instead of classes would
count those three as separate answers, so the check cell tests the three
forms. **Weighted voting** gives each sample the weight of a scorer instead of
one; **best-of-$n$** with a scorer picks the highest-scoring response; the
scorers are the ORM, the PRM with its minimum aggregation and the zero-shot
generative verifier of [Section 26.4](#sec_lm_verifiers), with the score tables built there. The **oracle
pass@$n$** picks a correct sample when one exists; it is a diagnostic, never
deployable, and every plot draws it dashed and labelled so. Its value is the
pass@$n$ estimate of [Eq. 18.4.4](24_chapter_lm-01-pretrained.md#eq_lm_passk), restated in one sentence: with $n$ samples and
$c$ correct, $1 - \binom{n-c}{k}/\binom{n}{k}$ estimates the chance that at least one of $k$ samples is
correct. Every discarded sample and every verifier token is charged, and the
frontier is accuracy against generated tokens with wall-clock beside it; $N$
here is the number of test-time samples, distinct from the training group
$K$.

The sampling parameters are those of [Section 8.6](13_chapter_recurrent-neural-networks.md#sec_decoding): the non-thinking pools use
temperature 0.7, top-$p$ 0.8 and top-$k$ 20, and the thinking pool uses the
model card's temperature 0.6, top-$p$ 0.95, top-$k$ 20 and min-$p$ 0. Tokens
convert to FLOPs at $2 N\_{\text{ne}}$ per generated token ([Section 11.6](17_chapter_transformers-02-scaling-laws.md#sec_scaling-laws)), but decode time is not
proportional to FLOPs because decode is memory-bound ([Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)); the frontier
therefore reports both.

### Majority for Independent Samples <a id="tts-majority" name="tts-majority"></a>

In the ideal model the $N$ samples for one problem are independent with class
probabilities $p$ for the correct answer and $q\_1, q\_2, \ldots$ for wrong ones. With one
wrong class $q = 1 - p$ and odd $N$, majority accuracy is the binomial tail

$$M\_N(p) = \sum\_{k=(N+1)/2}^{N} \binom{N}{k} p^k (1 - p)^{N - k},$$

which at $N = 3$ is $3p^2 - 2p^3$. As $N$ grows, $M\_N(p)$ tends to $1$ if $p$ exceeds the largest
wrong class, to $0$ if it does not, and a tie among modal classes is split by
the rule, so the limit is the reciprocal of the number of modal classes when
the correct class is among them. The binary Chernoff bound decays as $(2\sqrt{p(1-p)})^N = e^{N\log(2\sqrt{p(1-p)})}$; it
dominates the exact error for all $N$ up to 33, and its slope between $N = 257$ and
$N = 513$ at $p = 0.6$ is within 10% of $\log(2\sqrt{0.24})$.

| case | $N=1$ | $N=3$ | $N=5$ | $N=9$ | $N=15$ |
|---|---|---|---|---|---|
| binary, $p = 0.6$ | 0.6 | 0.648 | 0.6826 | 0.7334 | 0.7869 |
| $p = 0.4$ against two wrong classes at 0.3 | 0.4 | 0.424 | 0.447 | 0.4887 | 0.5341 |
| $p = 0.3$ against $(0.5, 0.1, 0.1)$ | 0.3 | 0.282 | 0.2738 | 0.2362 | 0.1871 |

The last row is the case in which voting reduces accuracy: the wrong class at
$0.5$ wins the vote more often as $N$ grows, and the correct class fades to the
limit $0$. The first row is the ordinary gain, and the second shows that two
wrong classes at $0.3$ together do not beat a correct class at $0.4$; the limit
depends on the largest wrong class, not on the total wrong mass.

### Correlated Samples and the Beta Model <a id="tts-correlation" name="tts-correlation"></a>

Independent samples are the ideal, not the observed case. Draw a per-problem
success rate $p\_i \sim \mathrm{Beta}(a, b)$ and, given $p\_i$, draw $N$ outcomes independently with
probability $p\_i$. The majority's limit is then $\Pr[p\_i \gt 1/2]$, and it is reached slowly:
samples from the same problem share the same $p\_i$, with correlation $\rho = 1/(a + b + 1)$ between
any two of them. The empirical rate over $N$ samples has variance inflated by
the factor $1 + (N - 1)\rho$,

$$\mathrm{Var}(\hat{p}) = \frac{\bar{p}(1 - \bar{p})}{N}\left(1 + (N - 1)\rho\right),$$

so the effective sample count $N/(1 + (N - 1)\rho)$ tends to $a + b + 1$ rather than growing without
bound. For $\mathrm{Beta}(2, 1)$, where $\rho = 1/4$, the two regimes separate:

| $N$ | independent, fixed $p = 2/3$ | Beta-binomial | limit |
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
least one of $N$ samples is correct is

$$C(N) = 1 - \mathbb{E}\left[(1 - p)^N\right],$$

whose uncovered fraction is a power law with exponent $a$ in $N$. For $\mathrm{Beta}(0.3, 2)$
exact coverage at $N = 1, 10, 100, 1000$ is $0.1304$, $0.4415$, $0.7084$ and $0.8532$, and the asymptotic form agrees
within $10^{-3}$ from $N = 100$. Coverage keeps climbing while the majority saturates at a
constant: the gap is the headroom no deployable selector reaches.

A selector is capped by an imperfect verifier. If the verifier accepts a
correct solution with probability $\alpha$ and a wrong one with probability $\beta$,
the fraction of accepted solutions that are correct is

$$\frac{\alpha p}{\alpha p + \beta(1 - p)},$$

which is $0.794$ at $\alpha = 0.9$, $\beta = 0.1$ and $p = 0.3$. The cost of selecting the best of $N$
answers is bounded by the analytic KL of best-of-$n$, $\log N - (N - 1)/N$, from [Section 25.1](24_chapter_lm-08-rl.md#sec_lm_reward_models), and that
is an upper bound, not an exact divergence. The frontier plots accuracy
against generated tokens for every method, with the oracle dashed and labelled
"diagnostic, not deployable"; `tab_lm_tts_headroom` records the gap between majority and
pass@$n$ at each $n$, and `tab_lm_tts_wallclock` reports wall-clock at $N \in \\{1, 4, 16\\}$.

### What the Notebook Measures <a id="tts-notebook" name="tts-notebook"></a>

The notebook asks how accuracy scales with generated tokens for majority vote,
scorer reranking and the oracle, and where each saturates.

The committed pools `lm-tts-pools-v1` (Parquet) come from Qwen3-0.6B, 1.7B and 4B in
non-thinking mode (temperature 0.7, top-$p$ 0.8, top-$k$ 20, at most 1,024 new
tokens) and Qwen3-1.7B in thinking mode (temperature 0.6, top-$p$ 0.95,
top-$k$ 20, min-$p$ 0, at most 6,144 new tokens, $N$ at most 16); the 0.6B
generator is the T2-reduced checkpoint of [Section 26.3](#sec_lm_reasoning_training) with pools up to $N = 256$, while the
larger generators stop at 64. The problems are `chain` unseen and harder (500
each, clean), a seeded 500-problem subset of GSM8K test, MATH-500 and AIME
2024 plus 2025 (60 problems, thinking only), the last three flagged public.

The methods are single sample, majority, weighted by ORM, best-of-$n$ by ORM,
best-of-$n$ by PRM-minimum, best-of-$n$ by the zero-shot generative verifier,
and the oracle, with $n \in \\{1, 2, 4, 8, 16, 32, 64, 128, 256\\}$ where the pool allows and 200 random subsets without
replacement drawn with a shared RNG so that comparisons are paired. Every
discarded sample and every verifier token is charged. The checks are the three
derivation cells above; `d2l.maj_accuracy_indep` against the closed form to $10^{-10}$; one million Monte
Carlo draws within three standard errors; `d2l.fit_beta_mle` on $N \le 16$ predicting coverage at
$N = 64$ within the bootstrap interval (reported pass or fail); and the real-pool
comparison of three predictions: single-rate independence, per-problem
independence fitted on held-out samples 33 to 64 and voted on samples 1 to 32,
and the measured curve.

The claim that survives the noise is that the majority saturates below
pass@$k$, with intervals per $n$ from a clustered bootstrap over problems
(`cluster=problem_id`, the bootstrap of [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics)); 200 trials are chosen so that subset noise is
below problem noise, verified with 1,000 trials on one panel, and there is no
ranking claim on AIME's 60 problems. The reused pieces are `d2l.pass_at_k`, `d2l.extract_answer`, `d2l.verify_math` and
`d2l.canonical_answer` for equivalence classes, `d2l.select_by_score`, `d2l.ece`, `d2l.auroc`, `d2l.paired_bootstrap` and `sample_next` from [Section 8.6](13_chapter_recurrent-neural-networks.md#sec_decoding).

T1 is the full configuration: CPU analysis of the committed pools plus a live
mini-run of Qwen3-0.6B at $N = 16$ on 100 MATH-500 problems (at most 768 new
tokens, no scorer resident). Pool generation is one T2 job outside the
notebook (`gen_pools.py`, committed with `%%writefile`). A thinking trace that exceeds its cap is
counted wrong and reported separately, and the cap is part of the pool name.
MATH-500 has no Hub licence tag, so the run records "MIT upstream", PRM800K
and MATH, and downloads at run time with attribution; AIME problems are MAA
material, loaded at run time, with the pool storing per-sample correctness
only. If pool cost is too high, the maximum $N$ falls to 32 for the 4B
generator and MATH-500 and the plots state the actual maximum; the 0.6B pool
to $N = 256$ is the costliest addition and its cost is the first thing to measure.
Scorers exist only for GSM8K and `chain`; MATH-500 and AIME use majority, oracle
and the zero-shot generative verifier.

<!-- Figure slot: fig_lm_tts_majority_theory: the three analytic cases with the Chernoff bound dashed. -->
<!-- Figure slot: fig_lm_tts_frontier: accuracy against generated tokens per method, the oracle dashed and labelled "diagnostic, not deployable". -->
<!-- Figure slot: fig_lm_tts_coverage: coverage against N with the fitted Beta prediction. -->

### Summary <a id="summary-5" name="summary-5"></a>

- Self-consistency votes over answer-equivalence classes, not strings;
  weighted voting and best-of-$n$ use the scorers of [Section 26.4](#sec_lm_verifiers); oracle
  pass@$n$ is a diagnostic only, and every discarded sample and verifier token
  is charged.
- For independent samples, majority accuracy is the binomial tail ($3p^2 - 2p^3$ at
  $N = 3$), tending to 1 if the correct class is the largest and to 0 otherwise,
  with ties split; the binary Chernoff bound decays as $(2\sqrt{p(1-p)})^N$, and a wrong class
  at 0.5 beats a correct class at 0.3.
- Under the Beta model, per-problem success rates share $\rho = 1/(a + b + 1)$, the variance
  carries $1 + (N - 1)\rho$, the effective sample count tends to $a + b + 1$, the majority limit is
  $\Pr[p \gt 1/2]$, and Beta(2, 1) stops at 0.75 instead of 1.
- Coverage $C(N) = 1 - \mathbb{E}[(1-p)^N]$ grows as a power law with exponent $a$ in the uncovered
  fraction; an imperfect binary verifier caps selection at $\alpha p/(\alpha p + \beta(1 - p))$ (0.794 at 0.9,
  0.1, 0.3); the best-of-$n$ KL $\log N - (N-1)/N$ is an upper bound.
- The notebook compares single sample, majority, weighted voting, ORM and PRM
  best-of-$n$, the zero-shot generative verifier and the oracle on committed
  pools from three generators and three splits, with accuracy against
  generated tokens and wall-clock beside it.
- The claim is that majority saturates below pass@$k$, with
  clustered-bootstrap intervals over problems, 200 paired subsets and no
  ranking claim on AIME's 60 problems; T1 is CPU analysis plus a live 0.6B
  mini-run.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(derive) The vote formula at $N = 5$ and two wrong modes.** Write the
   majority formula at $N = 5$ and evaluate it at $p = 0.6$; and show that $p = 0.35$ against
   the wrong classes $(0.4, 0.15, 0.1)$ has limit $0$, because the largest wrong class
   exceeds the correct one.
1. **(derive) Samples for half coverage.** At a per-problem success rate of
   $p = 0.01$, find the $N$ at which coverage reaches 50%; check the value of about
   69.
1. **(derive) A Beta majority limit.** For $\mathrm{Beta}(2, 3)$, compute $\Pr[p \gt 1/2]$ and check the
   value $0.3125$; compare it with the independence curve as $N$ grows.
1. **(derive) Exact error against the bound.** At $p = 0.55$ and $N = 101$, compute the
   exact majority error and the Chernoff bound; check the values of about
   0.156 against 0.60.
1. **(measure) Temperature against coverage.** On the live mini-run, vary the
   sampling temperature and report coverage and single-sample accuracy; say
   whether lower temperature raises or lowers coverage at fixed $N$.
1. **(measure) Prefix-shared samples.** Compare coverage and majority accuracy
   of prefix-shared samples with independent ones at the same $N$, and
   estimate the correlation $\rho$ from the variance of the empirical rate.
1. **(check) Answer equivalence.** Check that `d2l.answer_classes` puts `1/2`, `0.5` and `\frac{1}{2}` in one
   class, and test three more pairs that differ only in formatting with the
   canonical-answer rules of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr).
1. **(open) The size ladder and dated code.** Compare 64 samples from the 0.6B
   model against one Qwen3-4B answer at equal FLOPs and at equal wall-clock;
   and add a LiveCodeBench subset with contest dates after the model's cutoff,
   downloaded at run time only because the Hub licence tag is ambiguous.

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
interleaved thinking of [Section 27.3](24_chapter_lm-10-agents.md#sec_lm_agent_loops).

### Effort Levels and Budget Forcing <a id="seq-effort" name="seq-effort"></a>

The deployed forms of the dial are effort levels. DeepSeek-V4.1-Flash takes a
`reasoning` field through the API, a named level or a reasoning-token budget, and its
release encodes effort numerically in the prompt; gpt-oss sets one of three
levels in the system prompt; Qwen3.8 exposes `reasoning_effort` with `preserve_thinking`, which keeps earlier
reasoning across turns. The mechanism underneath is **budget forcing**:
truncate the thinking block at $B$ tokens and let the model answer, or extend
it by stripping the end-of-thinking marker and appending a wait token up to
$m$ times. The effort dial of the notebook runs through the `d2l.ChatAPI` of [Section 18.7](24_chapter_lm-01-pretrained.md#sec_lm_api), whose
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

More samples help less as there are more of them. With $n$ samples already
drawn for problem $i$, the marginal gain of one more is

$$p\_i (1 - p\_i)^n,$$

which is decreasing in $n$, so the objective is separable and concave and
greedy allocation is optimal for a fixed total: at each step give the next
sample to the problem with the largest marginal gain. Small budgets therefore
fund the easiest problems first, and nothing goes to a problem whose $p\_i$ is
near zero. The continuous solution spends on the set $p\_i \ge \lambda$ with

$$n\_i = \frac{\ln(\lambda / p\_i)}{\ln(1 - p\_i)},$$

and a uniform budget is optimal only when the $p\_i$ are equal. On four problems
with $p = (0.05, 0.2, 0.5, 0.8)$ and a budget of 10 samples, exhaustive search equals the greedy heap
to $10^{-12}$; with 300 problems whose $p\_i$ come from $\mathrm{Beta}(0.5, 1)$ and a budget of 600, greedy
coverage is $0.532$ against $0.474$ for two samples each (seeded, to be re-measured).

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
3, the rule errs with probability $0.0154$ and stops after $4.85$ samples on average;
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

Training can price length directly: add $-\mu l$ to the reward, where $\mu$ is the
exchange rate between accuracy and tokens, the slope of the frontier. A linear
penalty on all answers rewards short wrong answers, so the shipped schemes
gate the penalty by correctness (`scheme='kimi'` and `scheme='correct_only'`), and identical lengths in a
group give reward $0.5$ for all (a guard). Length is measured in tokens, never
characters; accuracy is reported on fixed-weight strata with non-attempts
counted as failures; a single penalty weight is a product decision, so the
deliverable is the frontier, and the extra training steps are controlled by a
continued baseline. The checkpoint of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr) may already be short; then the gain is
small and the notebook says so, or the editor adds the SFT-then-RL checkpoint
of [Section 26.3](#sec_lm_reasoning_training) as a second baseline. A length reward on wrong answers is the
reward-hacking loophole of [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#subsec_rl_sequences_hacking). The KL-regularized optimum of [Eq. 15.3.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_objective) and [Eq. 15.3.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#eq_kl_optimum)
tilts the policy by $e^{-\mu l/\beta}$ beside the reward tilt, with $\mu$ acting as the
multiplier of [Section 35.6](32_chapter_mdl-optimization-06-constrained-optimization.md#sec_mdl-constrained-optimization-duality).

The length-penalty case makes the abandoned tail concrete. With $a\_\tau(l) = 1 - e^{-l/\tau}$ and $\mu = 0.004$,
the optimum of $a\_\tau(l) - \mu l$ is $l^\star = \tau\ln(1/(\mu\tau))$ when $\mu\tau \lt 1$ and $0$ otherwise; $\tau \in \\{10, 30, 100, 300\\}$ gives $32$, $64$, $92$
and $0$ tokens with accuracies $0.959$, $0.882$, $0.601$ and $0$. Problems harder
than $1/\mu$ are abandoned. `d2l.length_reward` reproduces the paper's example (group lengths
100, 200, 300 give $0.5$, $0$, $-0.5$ for correct and $0$, $0$, $-0.5$ for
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
hollow; the latter is the base on which [Section 27.5](24_chapter_lm-10-agents.md#sec_lm_agent_eval) builds `d2l.agent_pareto`.

### What the Notebook Measures <a id="seq-notebook" name="seq-notebook"></a>

The notebook asks how accuracy and tokens move with the effort dial by
difficulty, and whether a length penalty in training shifts the frontier the
dial traces.

The T1 arm is the effort dial: DeepSeek-V4.1-Flash-1017 through the `d2l.ChatAPI` of [Section 18.7](24_chapter_lm-01-pretrained.md#sec_lm_api)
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

The T2 arm is a length-penalized continuation of the GRPO checkpoint of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr)
(`lm-grpo-qwen3-1p7b-base`) with `d2l.length_reward(scheme='kimi')` for $S$ steps, with $S$ set from the ledger of [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr) so
that one arm costs a stated fraction of that training's FLOPs. It is compared
with a control continued for the same $S$ steps without the penalty and with
the truncated baseline produced by `d2l.budget_force` at $B \in \\{64, \ldots, 1024\\}$. A shortest-of-8 SFT arm and a
concision self-distillation arm (the teacher is the same weights under `d2l.concise_prompt`,
through the `d2l.OnPolicyDistiller` of [Section 26.2](#sec_lm_onpolicy_distillation)) are optional second measurements on committed logs.

The checks are the allocation, vote-lead and length-penalty cells above; `d2l.budget_force`
on a stub engine emitting exactly $B$ thinking tokens when bound and at most
$B$ with two wait insertions; `d2l.length_reward` reproducing the paper's example and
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
`d2l.behavior_stats`, `d2l.eval_families` and `d2l.compute_matched_grid` from [Section 26.3](#sec_lm_reasoning_training), `d2l.grpo_train` and `d2l.verify_math` from [Section 25.4](24_chapter_lm-08-rl.md#sec_lm_rlvr), `d2l.OnPolicyDistiller` from [Section 26.2](#sec_lm_onpolicy_distillation), `d2l.Benchmark` for
tokens per second, `d2l.ChatAPI` and `d2l.chat_batch` from [Section 18.7](24_chapter_lm-01-pretrained.md#sec_lm_api), and `d2l.paired_bootstrap`. The GRPO reward closure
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
  budget forcing truncates the thinking block at $B$ tokens or extends it with
  wait tokens up to $m$ times, and tokens rather than latency are the cost
  axis.
- Adaptive allocation is a concave knapsack: the marginal gain $p\_i(1-p\_i)^n$ is
  decreasing, greedy is optimal, the continuous solution funds $p\_i \ge \lambda$ with $n\_i = \ln(\lambda/p\_i)/\ln(1-p\_i)$,
  and a uniform budget is optimal only when the $p\_i$ are equal; the practical
  policy uses a pilot difficulty signal, is frozen after validation and
  charged the pilot tokens.
- The vote-lead stopping rule at $p\_A = 0.8$, $p\_B = 0.2$ and lead 3 errs with probability $0.0154$
  and stops after $4.85$ samples on average.
- Overthinking is measured by first-correct-position and tail fraction; a
  length penalty $R - \mu l$ gates by correctness because a linear penalty on wrong
  answers rewards guessing, tilts the KL optimum by $e^{-\mu l/\beta}$, and with $a\_\tau(l)=1-e^{-l/\tau}$ and $\mu=0.004$
  gives $l^\star = \tau\ln(1/(\mu\tau))$ for $\mu\tau \lt 1$ and $0$ otherwise.
- Many samples from a small model against one large answer depend on
  difficulty and on memory-bound decode: FLOP-matched is not time-matched, and
  the break-even query count is $Q^\star = C\_{\text{train}}/(2 N\_{\text{ne}} \Delta l)$.
- The notebook runs the API effort dial, the Qwen3-1.7B budget sweep, the
  frozen allocation policy and the length-penalized GRPO continuation against
  control and truncated baselines, with T1 reductions on Qwen3-0.6B and plots
  rebuilt from committed logs.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(derive) The knapsack allocation.** Derive the greedy allocation from the
   concavity of $a\_i(n) = 1 - (1 - p\_i)^n$ and the continuous solution $n\_i = \ln(\lambda/p\_i)/\ln(1-p\_i)$; show with the Jensen
   second derivative $n(1-p)^{n-2}((n+1)p-2)$ when a uniform budget is optimal.
1. **(derive) The vote-lead stopping rule.** At $p\_A = 0.7$, $p\_B = 0.2$ and a lead of 2,
   derive the error probability and the expected stopping time; check the
   values $0.0755$ and about $3.40$.
1. **(derive) Abandoned difficulty.** With $\mu = 0.004$, find the $\tau$ at which a
   problem is abandoned ($\tau \ge 250$) and the longest funded trace $1/(e\mu)$; check the
   threshold of the length-penalty cases.
1. **(derive) The break-even query count.** Show that $Q^\star = C\_{\text{train}}/(2 N\_{\text{ne}} \Delta l)$ and evaluate it at
   $C\_{\text{train}} = 10^{17}$, $N\_{\text{ne}} = 1.4 \times 10^9$ and $\Delta l = 300$ tokens, checking $1.19 \times 10^5$; state why this is arithmetic, not
   data.
1. **(measure) Budget forcing against the effort dial.** On the same items,
   compare `d2l.budget_force` at $B$ with the API effort levels; report accuracy, tokens,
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
